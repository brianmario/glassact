public import CoreGraphics
public import Dispatch
import Foundation
public import GlassActCore
import GlassActTransport
import GlassActWire
public import IOSurface

/// View-independent §5 present coordinator (main-thread driven, blit on the
/// engine's apply queue).
///
/// Owns the double-buffered `SurfacePresenter` flip pool, generation counter
/// for in-place in-session resize (§4.10), single-blit-in-flight gate, and
/// present/glass-to-glass/first-picture telemetry reporting. Both the macOS
/// and iPadOS canvas views (and custom renderers) drive `step()` from a
/// display link and flip their layer/texture in `onFrame`.
///
/// Concurrency (§8.8): driven on the main thread; blits hop explicitly via
/// `queue.async` onto the engine's serial apply queue and back via
/// `DispatchQueue.main.async` — never actors or `await` in the pixel path.
@MainActor
public final class CanvasPresenter {
    public private(set) var grid: TileGrid?
    public private(set) var generation: Int = 0
    public private(set) var blitInFlight: Bool = false
    /// Most recently landed surface for the current generation, or nil until
    /// a blit lands (or right after `reconfigure(grid:)`).
    public private(set) var currentSurface: IOSurface?
    /// When true, `step()` adopts the engine's initial grid (if `grid` starts
    /// nil) and automatically reconfigures when the engine's grid dimensions
    /// change mid-session. Apps that already drive `reconfigure(grid:)` from
    /// `onGeometryChanged` can set this to `false` to avoid a redundant flip
    /// pool allocation during an in-session resize.
    public var autoAdoptGrid: Bool

    /// Fired on the main thread when a fresh blit has finished for the current
    /// generation. Flip `layer.contents = frame.surface` (or import into a
    /// texture) here; main never copies pixels or waits on the engine queue.
    public var onFrame: ((SurfacePresenter.Frame) -> Void)?
    /// Fired on the main thread whenever `grid` changes via `reconfigure(grid:)`
    /// or `autoAdoptGrid`.
    public var onGridChanged: ((TileGrid) -> Void)?

    private let engine: ViewerEngine
    private let queue: DispatchQueue
    private weak var controller: ViewerController?
    /// Blit state, engine-queue confined; replaced (never mutated) on main.
    private var surfacePresenter: SurfacePresenter?

    /// Creates a presenter backed by a `ViewerController` (recording first-picture,
    /// blit/flip-delay, and glass-to-glass telemetry automatically).
    public init(controller: ViewerController, grid: TileGrid? = nil, autoAdoptGrid: Bool? = nil) {
        self.controller = controller
        self.engine = controller.engine
        self.queue = controller.queue
        self.grid = grid
        self.surfacePresenter = grid.map { SurfacePresenter(grid: $0) }
        self.autoAdoptGrid = autoAdoptGrid ?? (grid == nil)
    }

    /// Creates a presenter directly over a `ViewerSession` (for embedders using
    /// `ViewerSession` without `ViewerController`'s telemetry/clipboard layer).
    public convenience init(session: ViewerSession, grid: TileGrid? = nil, autoAdoptGrid: Bool? = nil) {
        self.init(engine: session.engine, queue: session.queue, grid: grid, autoAdoptGrid: autoAdoptGrid)
    }

    /// Creates a presenter directly over a `ViewerEngine` and its apply queue.
    public init(engine: ViewerEngine, queue: DispatchQueue, grid: TileGrid? = nil, autoAdoptGrid: Bool? = nil) {
        self.controller = nil
        self.engine = engine
        self.queue = queue
        self.grid = grid
        self.surfacePresenter = grid.map { SurfacePresenter(grid: $0) }
        self.autoAdoptGrid = autoAdoptGrid ?? (grid == nil)
    }

    /// In-session resize (§4.10): adopt a new canvas grid in place — fresh flip
    /// surfaces, bumped generation so any in-flight blit for the old grid is
    /// discarded when it lands.
    public func reconfigure(grid newGrid: TileGrid) {
        grid = newGrid
        surfacePresenter = SurfacePresenter(grid: newGrid)
        generation += 1
        currentSurface = nil
        onGridChanged?(newGrid)
    }

    /// Starts at most one asynchronous blit on the engine's queue (called once
    /// per display-link tick). Returns `true` when work was dispatched, `false`
    /// when a blit is already in flight or no grid is available to blit.
    @discardableResult
    public func step() -> Bool {
        guard !blitInFlight else { return false }
        let presenter = surfacePresenter
        if presenter == nil && !autoAdoptGrid {
            return false
        }
        blitInFlight = true
        let gen = generation
        let engine = self.engine
        let controller = self.controller
        let shouldCheckGrid = autoAdoptGrid
        queue.async { [weak self] in
            guard let presenter else {
                let discovered = engine.grid
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        self?.gridDiscoveryLanded(discovered, generation: gen)
                    }
                }
                return
            }
            let frame = presenter.blit(from: engine)
            let resizedGrid: TileGrid?
            if frame == nil, shouldCheckGrid, let eg = engine.grid,
               eg.width != presenter.grid.width || eg.height != presenter.grid.height {
                resizedGrid = eg
            } else {
                resizedGrid = nil
            }
            let first = frame == nil ? nil : controller?.takeFirstPicture()
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    self?.blitLanded(frame, resizedGrid: resizedGrid, generation: gen)
                    if let first, let controller {
                        controller.logFirstPicture(first, presentedUS: MonotonicClock.nowUS)
                    }
                }
            }
        }
        return true
    }

    private func gridDiscoveryLanded(_ discovered: TileGrid?, generation: Int) {
        blitInFlight = false
        guard generation == self.generation, surfacePresenter == nil, let discovered else { return }
        reconfigure(grid: discovered)
    }

    private func blitLanded(_ frame: SurfacePresenter.Frame?, resizedGrid: TileGrid?, generation: Int) {
        blitInFlight = false
        guard generation == self.generation else { return }
        if let resizedGrid {
            reconfigure(grid: resizedGrid)
            return
        }
        guard let frame else { return }
        currentSurface = frame.surface
        onFrame?(frame)
        if let controller {
            let flippedUS = SurfacePresenter.uptimeUS()
            controller.recordPresent(
                blitUS: frame.blitUS,
                flipDelayUS: flippedUS > frame.completedUptimeUS ? flippedUS - frame.completedUptimeUS : 0
            )
            if !frame.captureTimestampsUS.isEmpty {
                controller.recordGlassToGlass(
                    captureTimestampsUS: frame.captureTimestampsUS,
                    presentedUS: MonotonicClock.nowUS
                )
            }
        }
    }
}

/// Local cursor echo (§5): while the user moves or clicks the local pointer,
/// draw it immediately at the local canvas coordinates rather than waiting a
/// round trip for the host's echo. After `holdDuration` seconds of rest, the
/// host's reported cursor position takes over again (so host-side warps show).
public struct LocalCursorEcho: Sendable, Equatable {
    public static let defaultHoldDuration: Double = 1.0

    public let holdDuration: Double
    public private(set) var position: (x: Int, y: Int)?
    public private(set) var lastUpdatedAt: Double = 0

    public init(holdDuration: Double = LocalCursorEcho.defaultHoldDuration) {
        self.holdDuration = holdDuration
    }

    public static func == (lhs: LocalCursorEcho, rhs: LocalCursorEcho) -> Bool {
        lhs.holdDuration == rhs.holdDuration
            && lhs.lastUpdatedAt == rhs.lastUpdatedAt
            && lhs.position?.x == rhs.position?.x
            && lhs.position?.y == rhs.position?.y
    }

    @discardableResult
    public mutating func note(x: Int, y: Int, at now: Double) -> Double {
        position = (x, y)
        lastUpdatedAt = now
        return now
    }

    public func activePosition(at now: Double) -> (x: Int, y: Int)? {
        guard let position, now - lastUpdatedAt < holdDuration else { return nil }
        return position
    }

    public mutating func clear() {
        position = nil
        lastUpdatedAt = 0
    }
}

/// Aspect-fit placement for a pixel canvas inside a point-sized view: scale
/// factor and whole-device-pixel bottom-left/top-left inset origin.
///
/// Layout and input mapping share this calculation so a click lands on the
/// exact pixel drawn under it.
public struct CanvasFitPlacement: Equatable, Sendable {
    public let fit: CGFloat
    public let origin: CGPoint
    public let canvasPoints: CGSize

    /// Nearest at 1:1 and whole-number zoom (each received pixel becomes an
    /// exact block of screen pixels); smooth linear at any fractional upscale
    /// so text stays even.
    public var usesNearestMagnification: Bool {
        abs(fit - fit.rounded()) < 0.001
    }

    public static func compute(
        bounds: CGSize,
        gridWidth: Int,
        gridHeight: Int,
        backingScale: CGFloat
    ) -> CanvasFitPlacement? {
        guard bounds.width > 0, bounds.height > 0, gridWidth > 0, gridHeight > 0 else { return nil }
        let s = max(backingScale, 1)
        let cp = CGSize(width: CGFloat(gridWidth) / s, height: CGFloat(gridHeight) / s)
        let fitW = bounds.width / cp.width
        let fitH = bounds.height / cp.height
        var fit = min(fitW, fitH)
        // Never a black sliver: when covering the window crops no more than a
        // point and a half (window sizes round to whole points), cover instead.
        let cover = max(fitW, fitH)
        if cp.width * cover - bounds.width <= 1.5 && cp.height * cover - bounds.height <= 1.5 {
            fit = cover
        }
        // Within 1 % of the window and covering it: show 1:1 and crop the point
        // or two instead of resampling every pixel at 99.9 %.
        if abs(fit - 1) < 0.01 && cp.width >= bounds.width && cp.height >= bounds.height {
            fit = 1
        }
        // Snap origin to whole device pixels so a 1:1 picture lands on pixels.
        let w = cp.width * fit
        let h = cp.height * fit
        let origin = CGPoint(
            x: ((bounds.width - w) / 2 * s).rounded() / s,
            y: ((bounds.height - h) / 2 * s).rounded() / s
        )
        return CanvasFitPlacement(fit: fit, origin: origin, canvasPoints: cp)
    }
}

/// Click counting for taps and pointer presses: a press soon after the last
/// one, near it, with the same button, advances a double or triple click
/// (matching macOS click cadence).
public struct ClickCounter: Sendable {
    public static let interval: Double = 0.4
    private var last: (point: CGPoint, button: Int, time: Double, count: Int)?

    public init() {}

    /// `slop`: how far apart (canvas px) presses can be and still count.
    public mutating func press(at point: CGPoint, button: Int, time: Double, slop: CGFloat) -> Int {
        var count = 1
        if let last, last.button == button, time - last.time < Self.interval,
           hypot(point.x - last.point.x, point.y - last.point.y) <= slop {
            count = last.count % 3 + 1
        }
        last = (point, button, time, count)
        return count
    }
}

/// Internal bridge allowing `GlassActCanvasView` to work seamlessly with either
/// a full `ViewerController` (the shipping apps) or a lightweight `ViewerSession`
/// (embedders bringing their own transport without telemetry/clipboard UI).
@MainActor
final class CanvasSessionBinding {
    let presenter: CanvasPresenter
    private let controller: ViewerController?
    private let session: ViewerSession

    // Direct-session fallback state (used only when `controller == nil`).
    private var sessionCursorX = 0
    private var sessionCursorY = 0
    private var sessionCursorVisible = false
    private var sessionCursorImage: CGImage?
    private var sessionCursorHotspot = CGPoint.zero
    private var sessionCursorScale: CGFloat = 1
    private var sessionHeld = HeldInput()
    private var sessionLastScalePct = -1
    private var installedSessionCursorHook = false
    private var installedSessionTextFocusHook = false

    var onCursorUpdate: (() -> Void)? {
        didSet { installCursorHook() }
    }

    var onTextFocus: ((WireTextFocus) -> Void)? {
        didSet { installTextFocusHook() }
    }

    init(controller: ViewerController, grid: TileGrid?, autoAdoptGrid: Bool?) {
        self.controller = controller
        self.session = controller.session
        self.presenter = CanvasPresenter(controller: controller, grid: grid, autoAdoptGrid: autoAdoptGrid)
    }

    init(session: ViewerSession, grid: TileGrid?, autoAdoptGrid: Bool?) {
        self.controller = nil
        self.session = session
        self.presenter = CanvasPresenter(session: session, grid: grid, autoAdoptGrid: autoAdoptGrid)
    }

    var cursorX: Int { controller?.cursorX ?? sessionCursorX }
    var cursorY: Int { controller?.cursorY ?? sessionCursorY }
    var cursorVisible: Bool { controller?.cursorVisible ?? sessionCursorVisible }
    var cursorImage: CGImage? { controller?.cursorImage ?? sessionCursorImage }
    var cursorHotspot: CGPoint { controller?.cursorHotspot ?? sessionCursorHotspot }
    var cursorScale: CGFloat { controller?.cursorScale ?? sessionCursorScale }
    var sharedDisplayPointBounds: CGRect? { controller?.sharedDisplayPointBounds }

    var lastInputPosition: (x: Int, y: Int)? {
        controller?.lastInputPosition ?? sessionHeld.position
    }

    func isKeyHeld(_ keyCode: Int) -> Bool {
        if let controller { return controller.held.keys.contains(keyCode) }
        return sessionHeld.keys.contains(keyCode)
    }

    func sendInput(kind: UInt8, x: Int, y: Int, a: Int, b: Int) {
        if let controller {
            controller.sendInput(kind: kind, x: x, y: y, a: a, b: b)
        } else {
            sessionHeld.sent(kind: kind, x: x, y: y, b: b)
            session.sendInput(kind: kind, x: x, y: y, a: a, b: b)
        }
    }

    func releaseHeldInput() {
        if let controller {
            controller.releaseHeldInput()
        } else {
            for e in sessionHeld.releaseAll() {
                session.sendInput(kind: e.kind, x: e.x, y: e.y, a: e.a, b: e.b)
            }
        }
    }

    func releaseStaleModifiers(modifierFlags: UInt) {
        if let controller {
            controller.releaseStaleModifiers(modifierFlags: modifierFlags)
        } else {
            for e in sessionHeld.releaseStaleModifiers(modifierFlags: modifierFlags) {
                session.sendInput(kind: e.kind, x: e.x, y: e.y, a: e.a, b: e.b)
            }
        }
    }

    func updatePresentedScale(_ pct: Int) {
        if let controller {
            controller.updatePresentedScale(pct)
        } else {
            guard pct != sessionLastScalePct else { return }
            sessionLastScalePct = pct
            let engine = session.engine
            session.queue.async {
                engine.sendQualityPolicy(presentedScalePct: pct, floor: 0,
                                         preferSharpness: false, preferSmoothness: false)
            }
        }
    }

    private func installCursorHook() {
        if let controller {
            controller.onCursorUpdate = { [weak self] in
                MainActor.assumeIsolated { self?.onCursorUpdate?() }
            }
            return
        }
        guard !installedSessionCursorHook else { return }
        installedSessionCursorHook = true
        let priorPos = session.onCursorPos
        session.onCursorPos = { [weak self] x, y, visible in
            priorPos?(x, y, visible)
            MainActor.assumeIsolated {
                guard let self else { return }
                self.sessionCursorX = x
                self.sessionCursorY = y
                self.sessionCursorVisible = visible
                self.onCursorUpdate?()
            }
        }
        let priorImage = session.onCursorImage
        session.onCursorImage = { [weak self] image, hotspot, scale in
            priorImage?(image, hotspot, scale)
            MainActor.assumeIsolated {
                guard let self else { return }
                self.sessionCursorImage = image
                self.sessionCursorHotspot = hotspot
                self.sessionCursorScale = CGFloat(scale)
                self.onCursorUpdate?()
            }
        }
    }

    private func installTextFocusHook() {
        if let controller {
            controller.onTextFocus = { [weak self] focus in
                MainActor.assumeIsolated { self?.onTextFocus?(focus) }
            }
            return
        }
        guard !installedSessionTextFocusHook else { return }
        installedSessionTextFocusHook = true
        let prior = session.onTextFocus
        session.onTextFocus = { [weak self] focus in
            prior?(focus)
            MainActor.assumeIsolated { self?.onTextFocus?(focus) }
        }
    }
}
