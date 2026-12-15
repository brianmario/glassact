public import CoreGraphics
import Foundation
public import GlassActCore

/// Thread-safe mirror of the active capture target, scope generation, display/window
/// coordinate geometry, and live transport identity.
///
/// Written on `main` (and transport teardown queues for `liveTransportID`) and read
/// concurrently from `encodeQueue`, AX/UI-tree worker threads, and `TextFocusWatch`.
/// Bundling geometry (`contentOrigin`, `pixelScale`, `captureWidth`, `captureHeight`)
/// under the same lock eliminates cross-queue races between `main` capture rebuilds
/// and `encodeQueue` input/cursor mapping.
public final class CaptureScopeState: @unchecked Sendable {
    public struct Snapshot: Sendable, Equatable {
        public var singleWindowID: UInt32
        public var sharedDisplayID: CGDirectDisplayID
        public var virtualDisplayID: CGDirectDisplayID
        public var captureActive: Bool
        public var generation: UInt64
        public var contentOrigin: CGPoint
        public var pixelScale: CGFloat
        public var captureWidth: Int
        public var captureHeight: Int
        public var liveTransportID: ObjectIdentifier?

        public init(
            singleWindowID: UInt32 = 0,
            sharedDisplayID: CGDirectDisplayID = 0,
            virtualDisplayID: CGDirectDisplayID = 0,
            captureActive: Bool = false,
            generation: UInt64 = 0,
            contentOrigin: CGPoint = .zero,
            pixelScale: CGFloat = 1,
            captureWidth: Int = 0,
            captureHeight: Int = 0,
            liveTransportID: ObjectIdentifier? = nil
        ) {
            self.singleWindowID = singleWindowID
            self.sharedDisplayID = sharedDisplayID
            self.virtualDisplayID = virtualDisplayID
            self.captureActive = captureActive
            self.generation = generation
            self.contentOrigin = contentOrigin
            self.pixelScale = pixelScale
            self.captureWidth = captureWidth
            self.captureHeight = captureHeight
            self.liveTransportID = liveTransportID
        }

        /// Active display ID (virtual display when capture runs on one, else physical).
        public var activeDisplayID: CGDirectDisplayID {
            virtualDisplayID != 0 ? virtualDisplayID : sharedDisplayID
        }

        /// Canvas pixels per display point, for input, cursor reports, and UI
        /// tree rects. Full-display capture measures the display's CURRENT
        /// point width every time (when macOS refuses a mode switch at the lock
        /// screen, the stored `pixelScale` would drift). Window capture uses
        /// the stored `pixelScale`.
        public func mappingScale(
            displayWidthAtPoint: (CGPoint) -> CGFloat = CaptureScopeState.defaultDisplayWidthAtPoint
        ) -> CGFloat {
            guard singleWindowID == 0, captureWidth > 0 else { return pixelScale }
            let probe = CGPoint(x: contentOrigin.x + 1, y: contentOrigin.y + 1)
            let w = displayWidthAtPoint(probe)
            return w > 0 ? CGFloat(captureWidth) / w : pixelScale
        }
    }

    public static func defaultDisplayWidthAtPoint(_ probe: CGPoint) -> CGFloat {
        var display = CGMainDisplayID()
        var count: UInt32 = 0
        if CGGetDisplaysWithPoint(probe, 1, &display, &count) != .success || count == 0 {
            display = CGMainDisplayID()
        }
        return CGDisplayBounds(display).width
    }

    private let lock = NSLock()
    private var state = Snapshot()

    public init() {}

    /// Atomic snapshot of all capture scope and geometry fields.
    public func snapshot() -> Snapshot {
        lock.withLock { state }
    }

    public var singleWindowID: UInt32 {
        lock.withLock { state.singleWindowID }
    }

    public var captureActive: Bool {
        lock.withLock { state.captureActive }
    }

    public var generation: UInt64 {
        lock.withLock { state.generation }
    }

    public var liveTransportID: ObjectIdentifier? {
        lock.withLock { state.liveTransportID }
    }

    public func isLiveTransport(_ id: ObjectIdentifier) -> Bool {
        lock.withLock { state.liveTransportID == id }
    }

    /// Updates `captureActive` and bumps `generation`.
    public func setCaptureActive(_ active: Bool) {
        lock.withLock {
            state.captureActive = active
            state.generation &+= 1
        }
    }

    /// Updates `singleWindowID`, bumping `generation` if it changed. Returns whether it changed.
    @discardableResult
    public func setSingleWindowID(_ id: UInt32) -> Bool {
        lock.withLock {
            let changed = state.singleWindowID != id
            state.singleWindowID = id
            if changed { state.generation &+= 1 }
            return changed
        }
    }

    /// Updates `sharedDisplayID`, bumping `generation` if it changed. Returns whether it changed.
    @discardableResult
    public func setSharedDisplayID(_ id: CGDirectDisplayID) -> Bool {
        lock.withLock {
            let changed = state.sharedDisplayID != id
            state.sharedDisplayID = id
            if changed { state.generation &+= 1 }
            return changed
        }
    }

    /// Updates `virtualDisplayID`, bumping `generation` if it changed. Returns whether it changed.
    @discardableResult
    public func setVirtualDisplayID(_ id: CGDirectDisplayID) -> Bool {
        lock.withLock {
            let changed = state.virtualDisplayID != id
            state.virtualDisplayID = id
            if changed { state.generation &+= 1 }
            return changed
        }
    }

    /// Bumps `generation` without changing target IDs (e.g. display mode or resolution change).
    public func bumpGeneration() {
        lock.withLock { state.generation &+= 1 }
    }

    /// Updates capture geometry atomically.
    public func setGeometry(origin: CGPoint, pixelScale: CGFloat, captureWidth: Int, captureHeight: Int) {
        lock.withLock {
            state.contentOrigin = origin
            state.pixelScale = pixelScale
            state.captureWidth = captureWidth
            state.captureHeight = captureHeight
        }
    }

    /// Updates only `contentOrigin` (e.g. display arrangement shifted).
    public func setContentOrigin(_ origin: CGPoint) {
        lock.withLock { state.contentOrigin = origin }
    }

    /// Updates only `captureWidth` / `captureHeight`.
    public func setCaptureSize(width: Int, height: Int) {
        lock.withLock {
            state.captureWidth = width
            state.captureHeight = height
        }
    }

    /// Sets the active transport identity (or `nil` on teardown).
    public func setLiveTransportID(_ id: ObjectIdentifier?) {
        lock.withLock { state.liveTransportID = id }
    }

    /// Clears `liveTransportID` only if it still matches `expected`.
    public func clearLiveTransportID(ifMatching expected: ObjectIdentifier) {
        lock.withLock {
            if state.liveTransportID == expected { state.liveTransportID = nil }
        }
    }

    /// Stops capture and clears virtual display (plus optionally `liveTransportID`), bumping `generation`.
    public func resetCapture(clearLiveTransport: Bool) {
        lock.withLock {
            state.captureActive = false
            state.virtualDisplayID = 0
            if clearLiveTransport { state.liveTransportID = nil }
            state.generation &+= 1
        }
    }

    /// Any thread: global-point bounds of the currently captured display plus
    /// its capture-scope generation (virtual display when capture runs on one,
    /// else the shared physical display). Nil when capture is inactive/revoked
    /// or its target display is unknown/offline — failing closed so AX queries
    /// never inspect an unshared physical display.
    public func displayBoundsAndGeneration(
        displayIsOnline: (CGDirectDisplayID) -> Bool = { CGDisplayIsOnline($0) != 0 },
        displayBounds: (CGDirectDisplayID) -> CGRect = CGDisplayBounds
    ) -> (bounds: CGRect, generation: UInt64)? {
        let s = snapshot()
        guard s.captureActive else { return nil }
        let display = s.activeDisplayID
        guard display != 0, displayIsOnline(display) else { return nil }
        let bounds = displayBounds(display)
        guard bounds.width > 0, bounds.height > 0 else { return nil }
        return (bounds, s.generation)
    }

    /// Any thread: active capture scope and scope generation for
    /// `UI_TREE_REQUEST`, or nil when capture is inactive/revoked or its target
    /// display is unknown. Comparing both scope and generation at delivery
    /// rejects an in-flight read that spanned a capture detach/reattach even
    /// when the display bounds match.
    public func uiTreeScopeSnapshot(
        displayIsOnline: (CGDirectDisplayID) -> Bool = { CGDisplayIsOnline($0) != 0 },
        displayBounds: (CGDirectDisplayID) -> CGRect = CGDisplayBounds
    ) -> (scope: UITreeAccessScope, generation: UInt64)? {
        let s = snapshot()
        guard s.captureActive else { return nil }
        if s.singleWindowID != 0 { return (.window(s.singleWindowID), s.generation) }
        let display = s.activeDisplayID
        guard display != 0, displayIsOnline(display) else { return nil }
        let bounds = displayBounds(display)
        guard bounds.width > 0, bounds.height > 0 else { return nil }
        return (.display(minX: bounds.minX, minY: bounds.minY, width: bounds.width, height: bounds.height), s.generation)
    }
}
