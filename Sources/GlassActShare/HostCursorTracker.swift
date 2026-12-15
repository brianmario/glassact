import AppKit
public import CoreGraphics
public import Foundation

/// Rasterized BGRA32 cursor bitmap and hotspot ready for `CURSOR_IMAGE` (§3.5).
public struct RasterizedCursor: Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let hotspotX: Int
    public let hotspotY: Int
    public let scale: Int
    public let bgra: [UInt8]

    public init(width: Int, height: Int, hotspotX: Int, hotspotY: Int, scale: Int, bgra: [UInt8]) {
        self.width = width
        self.height = height
        self.hotspotX = hotspotX
        self.hotspotY = hotspotY
        self.scale = scale
        self.bgra = bgra
    }
}

/// Reads the system-wide pointer shape for `HostCursorImageTracker`.
public protocol SystemCursorProvider: AnyObject {
    var isAvailable: Bool { get }
    func currentCursor() -> RasterizedCursor?
}

/// Default macOS system cursor provider using `NSCursor.currentSystem` and
/// `CursorImageSelection` (filtering out oversized Accessibility-zoom reps).
public final class AppKitSystemCursorProvider: SystemCursorProvider {
    public init() {}

    public var isAvailable: Bool {
        NSCursor.currentSystem != nil
    }

    public func currentCursor() -> RasterizedCursor? {
        // No fallback to NSCursor.current: that is THIS app's cursor, not
        // the one on screen.
        guard let cursor = NSCursor.currentSystem else { return nil }
        let image = cursor.image
        guard image.size.width > 0, image.size.height > 0 else { return nil }
        let bitmapReps = image.representations.compactMap { $0 as? NSBitmapImageRep }
        let rep: NSBitmapImageRep
        let w: Int
        let h: Int
        let scale: Int
        if let choice = CursorImageSelection.pick(
            pointWidth: image.size.width,
            representations: bitmapReps.map { ($0.pixelsWide, $0.pixelsHigh) }
        ) {
            rep = bitmapReps[choice.index]
            w = choice.width
            h = choice.height
            scale = choice.scale
        } else if let fallback = bitmapReps.max(by: { $0.pixelsWide < $1.pixelsWide }) ?? Self.tiffRep(of: image),
                  let target = CursorImageSelection.fallbackTargetSize(pointSize: image.size) {
            rep = fallback
            w = target.width
            h = target.height
            scale = target.scale
        } else {
            return nil
        }
        var bgra = [UInt8](repeating: 0, count: w * h * 4)
        let ok = bgra.withUnsafeMutableBytes { buf -> Bool in
            guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
                  let ctx = CGContext(data: buf.baseAddress, width: w, height: h,
                                      bitsPerComponent: 8, bytesPerRow: w * 4,
                                      space: colorSpace,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                                        | CGBitmapInfo.byteOrder32Little.rawValue),
                  let cg = rep.cgImage else { return false }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
            return true
        }
        guard ok else { return nil }
        let hx = Int((cursor.hotSpot.x * CGFloat(w) / image.size.width).rounded())
        let hy = Int((cursor.hotSpot.y * CGFloat(h) / image.size.height).rounded())
        return RasterizedCursor(width: w, height: h, hotspotX: hx, hotspotY: hy, scale: scale, bgra: bgra)
    }

    private static func tiffRep(of image: NSImage) -> NSBitmapImageRep? {
        guard let tiff = image.tiffRepresentation else { return nil }
        return NSBitmapImageRep(data: tiff)
    }
}

/// Zero-allocation cursor position & visibility tracker (`encodeQueue` only, §8.8).
///
/// Tracks per-session metadata activation and suppresses duplicate `(x, y, visible)`
/// reports so the 10 ms tick loop emits `CURSOR` only when the pointer moves.
public struct HostCursorPositionTracker: Sendable {
    public private(set) var metadataActive = false
    public private(set) var lastX = Int.min
    public private(set) var lastY = Int.min
    public private(set) var lastVisible = false

    public init() {}

    /// Resets per-session cursor state (must be called whenever a fresh engine
    /// starts for a new viewer session so the new viewer receives the initial
    /// cursor image and position).
    public mutating func reset() {
        metadataActive = false
        lastX = Int.min
        lastY = Int.min
        lastVisible = false
    }

    /// Evaluates the pointer position for one tick and invokes callbacks only on
    /// transitions. Zero allocations.
    public mutating func tick(
        cursorNegotiated: Bool,
        pointerLocation: CGPoint?,
        scope: CaptureScopeState.Snapshot,
        mappingScale: CGFloat,
        frameWidth: Int,
        frameHeight: Int,
        onEnableMetadata: () -> Void,
        onPublishPosition: (_ x: Int, _ y: Int, _ visible: Bool) -> Void
    ) {
        guard cursorNegotiated else { return }
        if !metadataActive {
            metadataActive = true
            onEnableMetadata()
        }
        guard let loc = pointerLocation else { return }
        let x = Int((loc.x - scope.contentOrigin.x) * mappingScale)
        let y = Int((loc.y - scope.contentOrigin.y) * mappingScale)
        let visible = x >= 0 && y >= 0 && x < frameWidth && y < frameHeight
        if x != lastX || y != lastY || visible != lastVisible {
            lastX = x
            lastY = y
            lastVisible = visible
            onPublishPosition(max(0, x), max(0, y), visible)
        }
    }
}

/// Main-thread system cursor image watcher with hash deduplication and a
/// minimum send interval safety valve against flapping cursor shapes.
/// Main-thread confined; `@unchecked Sendable` for main-thread timers and host coordinators.
public final class HostCursorImageTracker: @unchecked Sendable {
    private let provider: any SystemCursorProvider
    private let pollInterval: TimeInterval
    private let minSendInterval: TimeInterval
    private let nowProvider: () -> Date
    private var timer: Timer?
    private var lastHash = 0
    private var lastSend = Date.distantPast
    private var onImage: ((RasterizedCursor) -> Void)?

    public init(
        provider: any SystemCursorProvider = AppKitSystemCursorProvider(),
        pollInterval: TimeInterval = 1.0 / 30.0,
        minSendInterval: TimeInterval = 0.05,
        now: @escaping () -> Date = Date.init
    ) {
        self.provider = provider
        self.pollInterval = pollInterval
        self.minSendInterval = minSendInterval
        self.nowProvider = now
    }

    deinit {
        stop()
    }

    /// Enables cursor-as-metadata: verifies the system cursor provider is
    /// available, turns off burned-in capture cursor via `setShowsCursor(false)`,
    /// resets per-session dedupe state, starts the 30 Hz shape poll, and
    /// immediately publishes the current shape. Returns `false` if unavailable
    /// (leaving the cursor burned into pixels).
    @discardableResult
    public func enable(
        setShowsCursor: (Bool) -> Void,
        onStatus: (String) -> Void,
        onImage: @escaping (RasterizedCursor) -> Void
    ) -> Bool {
        guard provider.isAvailable else {
            onStatus("system cursor image unavailable — cursor stays in the pixels")
            return false
        }
        setShowsCursor(false)
        onStatus("cursor-as-metadata active (showsCursor off)")
        lastHash = 0
        lastSend = .distantPast
        self.onImage = onImage
        timer?.invalidate()
        timer = Timer.scheduledTimer(withTimeInterval: pollInterval, repeats: true) { [weak self] _ in
            self?.pollIfChanged()
        }
        pollIfChanged()
        return true
    }

    /// Polls the system cursor shape once and emits `onImage` if the rasterized
    /// shape changed and at least `minSendInterval` has elapsed since the last send.
    public func pollIfChanged() {
        guard let cursor = provider.currentCursor() else { return }
        var hasher = Hasher()
        hasher.combine(cursor.width)
        hasher.combine(cursor.height)
        hasher.combine(cursor.scale)
        hasher.combine(cursor.bgra)
        let hash = hasher.finalize()
        let now = nowProvider()
        guard hash != lastHash, now.timeIntervalSince(lastSend) > minSendInterval else { return }
        lastHash = hash
        lastSend = now
        onImage?(cursor)
    }

    /// Stops polling and releases the image callback.
    public func stop(restoreShowsCursor: (() -> Void)? = nil) {
        timer?.invalidate()
        timer = nil
        onImage = nil
        restoreShowsCursor?()
    }
}
