public import CoreGraphics
public import Dispatch
import Foundation
public import GlassActCore
import GlassActSync
import GlassActTransport
public import GlassActWire
public import IOSurface
import QuartzCore

/// Preallocated 8-slot timestamp ring (> `CAMetalLayer`'s 3-drawable swapchain) so asynchronous
/// `drawable.addPresentedHandler` vsync callbacks never share CoW storage with `MetalCanvasRenderer.captureTimestampsUS`
/// across overlapping frames (`INV-7`).
package final class PresentTimestampRing: @unchecked Sendable {
    public struct Ticket: Sendable, Equatable {
        public let slot: Int
        public let tag: UInt64
    }

    private struct State {
        var buffers: [[UInt64]] = (0..<8).map { _ in [] }
        var tags = [UInt64](repeating: 0, count: 8)
        var nextTag: UInt64 = 0
    }

    private let state = Mutex(State())

    package init() {}

    package func store(_ source: [UInt64]) -> Ticket? {
        guard !source.isEmpty else { return nil }
        return state.withLock { s in
            s.nextTag &+= 1
            let tag = s.nextTag
            let slot = Int(tag & 7)
            if s.buffers[slot].capacity < source.count {
                s.buffers[slot].reserveCapacity(max(256, source.count))
            }
            s.buffers[slot].removeAll(keepingCapacity: true)
            s.buffers[slot].append(contentsOf: source)
            s.tags[slot] = tag
            return Ticket(slot: slot, tag: tag)
        }
    }

    package func consume(_ ticket: Ticket, _ body: (UnsafeBufferPointer<UInt64>) -> Void) {
        state.withLock { s in
            guard ticket.slot >= 0, ticket.slot < s.tags.count,
                  s.tags[ticket.slot] == ticket.tag else { return }
            s.tags[ticket.slot] = 0
            s.buffers[ticket.slot].withUnsafeBufferPointer(body)
            s.buffers[ticket.slot].removeAll(keepingCapacity: true)
        }
    }
}

/// §5 present coordinator. The Mac and iPad display links attach a Metal
/// target. Standalone presenters, manual headless ticks and devices without
/// Metal use the IOSurface flip pool and onFrame. Both routes share the
/// single-flight gate, resize generation and presentation telemetry.
///
/// Main drives step(). The engine queue prepares pixels and main only
/// presents a completed frame. Neither queue waits for a drawable or GPU.
@MainActor
public final class CanvasPresenter {
    public private(set) var grid: TileGrid?
    public private(set) var colorMode: ColorMode = .sRGB8
    public private(set) var generation: Int = 0
    public private(set) var blitInFlight: Bool = false
    /// Most recently landed surface for the current generation, or nil until
    /// a blit lands (or right after `reconfigure(grid:)`). Metal display
    /// links present drawables directly and leave this nil.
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
    private var metal: MetalCanvasTarget?
    private var renderer: MetalCanvasRenderer?
    private var pendingFirstPicture: SessionMilestones?
    private var pendingStepAfterBlit = false
    private var displayLinkActive = false
    private var drawablesPendingPresent = 0
    private var pendingEngineWake = false
    private let presentTimestamps = PresentTimestampRing()

    /// Enables or disables event-driven mid-VSync wakeups from `ViewerEngine` while a
    /// `GlassActCanvasView` display link is running (`0` idle timers / `0` work when stopped, `INV-10`).
    package func setDisplayLinkActive(_ active: Bool) {
        guard displayLinkActive != active else { return }
        displayLinkActive = active
        if !active {
            pendingEngineWake = false
        }
        let ownerID = ObjectIdentifier(self)
        let queue = self.queue
        let engine = self.engine
        if active {
            queue.async { [weak self] in
                engine.onPresentNeededOwner = ownerID
                engine.onPresentNeeded = { [weak self] in
                    DispatchQueue.main.async {
                        MainActor.assumeIsolated {
                            self?.stepFromEngineWake()
                        }
                    }
                }
            }
        } else {
            queue.async {
                if engine.onPresentNeededOwner == ownerID {
                    engine.onPresentNeeded = nil
                    engine.onPresentNeededOwner = nil
                }
            }
        }
    }

    private func stepFromEngineWake() {
        guard displayLinkActive else { return }
        guard !blitInFlight, drawablesPendingPresent == 0 else {
            pendingEngineWake = true
            return
        }
        _ = step()
    }

    deinit {
        let ownerID = ObjectIdentifier(self)
        let queue = self.queue
        let engine = self.engine
        queue.async {
            if engine.onPresentNeededOwner == ownerID {
                engine.onPresentNeeded = nil
                engine.onPresentNeededOwner = nil
            }
        }
    }

    /// Called by the views when they start a display link. Defer allocating
    /// the IOSurface pair until a caller actually takes the fallback path.
    func attachMetal(to parent: CALayer) {
        if let metal {
            metal.redraw = true
            return
        }
        guard let target = MetalCanvasTarget(parent: parent, colorMode: colorMode) else { return }
        target.setGeneration(generation)
        metal = target
        surfacePresenter = nil
        currentSurface = nil
        let queue = self.queue
        queue.async { [engine] in engine.enableNativeVideo(on: queue) }
    }

    func layoutMetal(in parent: CALayer, scale: CGFloat) {
        guard let grid else { return }
        metal?.layout(in: parent, grid: grid, scale: scale)
    }

    private func fallBack() {
        metal?.layer.removeFromSuperlayer()
        metal = nil
        renderer = nil
        drawablesPendingPresent = 0
        pendingEngineWake = false
    }

    /// Creates a presenter backed by a `ViewerController` (recording first-picture,
    /// blit/flip-delay, and glass-to-glass telemetry automatically).
    public init(controller: ViewerController, grid: TileGrid? = nil,
                colorMode: ColorMode? = nil, autoAdoptGrid: Bool? = nil) {
        self.controller = controller
        self.engine = controller.engine
        self.queue = controller.queue
        self.grid = grid
        self.colorMode = colorMode ?? controller.colorMode
        self.autoAdoptGrid = autoAdoptGrid ?? (grid == nil)
    }

    /// Creates a presenter directly over a `ViewerSession` (for embedders using
    /// `ViewerSession` without `ViewerController`'s telemetry/clipboard layer).
    public convenience init(session: ViewerSession, grid: TileGrid? = nil,
                            colorMode: ColorMode = .sRGB8, autoAdoptGrid: Bool? = nil) {
        self.init(engine: session.engine, queue: session.queue, grid: grid,
                  colorMode: colorMode, autoAdoptGrid: autoAdoptGrid)
    }

    /// Creates a presenter directly over a `ViewerEngine` and its apply queue.
    public init(engine: ViewerEngine, queue: DispatchQueue, grid: TileGrid? = nil,
                colorMode: ColorMode = .sRGB8, autoAdoptGrid: Bool? = nil) {
        self.controller = nil
        self.engine = engine
        self.queue = queue
        self.grid = grid
        self.colorMode = colorMode
        self.autoAdoptGrid = autoAdoptGrid ?? (grid == nil)
    }

    /// In-session resize (§4.10): adopt a new canvas grid in place — fresh flip
    /// surfaces, bumped generation so any in-flight blit for the old grid is
    /// discarded when it lands.
    public func reconfigure(grid newGrid: TileGrid) {
        reconfigure(grid: newGrid, colorMode: colorMode, notifyGrid: true)
    }

    /// In-session resize or color-mode change (§3.2, §4.10): adopt the new canvas
    /// grid and color space in place — fresh renderer/flip surfaces, bumped generation
    /// so any in-flight blit for the old configuration is discarded when it lands.
    public func reconfigure(grid newGrid: TileGrid, colorMode newColorMode: ColorMode, notifyGrid: Bool = true) {
        generation += 1
        metal?.setGeneration(generation)
        grid = newGrid
        colorMode = newColorMode
        surfacePresenter = nil
        renderer = nil
        metal?.configure(colorMode: newColorMode)
        metal?.redraw = true
        pendingStepAfterBlit = false
        drawablesPendingPresent = 0
        pendingEngineWake = false
        currentSurface = nil
        if notifyGrid { onGridChanged?(newGrid) }
    }

    /// Starts at most one asynchronous blit on the engine's queue (called once
    /// per display-link tick). Returns `true` when work was dispatched, `false`
    /// when a blit is already in flight or no grid is available to blit.
    @discardableResult
    public func step() -> Bool {
        guard !blitInFlight else {
            pendingStepAfterBlit = true
            return false
        }
        pendingStepAfterBlit = false
        pendingEngineWake = false
        guard grid != nil || autoAdoptGrid else { return false }
        if let grid, let metal {
            if renderer == nil { renderer = MetalCanvasRenderer(grid: grid, colorMode: colorMode) }
            if let renderer {
                stepMetal(metal, renderer: renderer)
                return true
            }
            fallBack()
        }
        if surfacePresenter == nil, let grid { surfacePresenter = SurfacePresenter(grid: grid, colorMode: colorMode) }
        let presenter = surfacePresenter
        blitInFlight = true
        let gen = generation
        let engine = self.engine
        let controller = self.controller
        let shouldCheckGrid = autoAdoptGrid
        queue.async { [weak self] in
            guard let presenter else {
                let discovered = engine.grid
                let discoveredColor = engine.colorMode
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        self?.gridDiscoveryLanded(discovered, colorMode: discoveredColor, generation: gen)
                    }
                }
                return
            }
            let frame = presenter.blit(from: engine)
            let resizedGrid: TileGrid?
            let changedColor: ColorMode?
            if frame == nil, let eg = engine.grid {
                resizedGrid = shouldCheckGrid && (eg.width != presenter.grid.width || eg.height != presenter.grid.height) ? eg : nil
                changedColor = engine.colorMode != presenter.colorMode ? engine.colorMode : nil
            } else {
                resizedGrid = nil
                changedColor = nil
            }
            let first = frame == nil ? nil : controller?.takeFirstPicture()
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    if let first { self?.pendingFirstPicture = first }
                    self?.blitLanded(frame, resizedGrid: resizedGrid, changedColor: changedColor, generation: gen)
                }
            }
        }
        return true
    }

    private func releaseBlitAndDrainPending() {
        blitInFlight = false
        drainPending()
    }

    /// Starts the present held back by the one that just finished. The drawable can reach the
    /// display before its GPU completion reaches main, so whichever comes last must pick up a
    /// held engine wake: the engine doesn't wake again until its dirty tiles are drained.
    private func drainPending() {
        if pendingStepAfterBlit {
            pendingStepAfterBlit = false
            _ = step()
        } else if pendingEngineWake, displayLinkActive, !blitInFlight, drawablesPendingPresent == 0 {
            pendingEngineWake = false
            _ = step()
        }
    }

    private func stepMetal(_ target: MetalCanvasTarget, renderer: MetalCanvasRenderer) {
        blitInFlight = true
        drawablesPendingPresent += 1
        let gen = generation
        var drawRetired = false
        let retireDraw: @MainActor () -> Void = { [weak self] in
            guard !drawRetired else { return }
            drawRetired = true
            guard let self, self.generation == gen else { return }
            if self.drawablesPendingPresent > 0 {
                self.drawablesPendingPresent -= 1
            }
            if self.pendingEngineWake, self.displayLinkActive, !self.blitInFlight, self.drawablesPendingPresent == 0 {
                self.pendingEngineWake = false
                _ = self.step()
            }
        }
        let redraw = target.redraw
        target.redraw = false
        let shouldCheckGrid = autoAdoptGrid
        queue.async { [weak self, engine, controller, presentTimestamps] in
            let start = SurfacePresenter.uptimeUS()
            switch renderer.prepare(from: engine, redraw: redraw) {
            case .idle:
                let resized = shouldCheckGrid && engine.grid != renderer.grid ? engine.grid : nil
                let changedColor = engine.colorMode != renderer.colorMode ? engine.colorMode : nil
                DispatchQueue.main.async {
                    retireDraw()
                    self?.blitLanded(nil, resizedGrid: resized, changedColor: changedColor, generation: gen)
                }
            case .failed:
                DispatchQueue.main.async {
                    retireDraw()
                    guard let self else { return }
                    self.releaseBlitAndDrainPending()
                    if self.generation == gen { self.fallBack() }
                }
            case .ready:
                let done = SurfacePresenter.uptimeUS()
                let blitUS = done >= start ? done - start : 0
                if let first = controller?.takeFirstPicture() {
                    DispatchQueue.main.async { [weak self] in
                        if self?.pendingFirstPicture == nil {
                            self?.pendingFirstPicture = first
                        }
                    }
                }
                let videoCapUS = renderer.latestVideoCaptureUS
                let tsTicket = controller == nil ? nil : presentTimestamps.store(renderer.captureTimestampsUS)
                target.draw(renderer, generation: gen, onPresented: { [weak self] presentedUS in
                    DispatchQueue.main.async {
                        defer { retireDraw() }
                        guard let presentedUS, let self, self.generation == gen else {
                            if let tsTicket { presentTimestamps.consume(tsTicket) { _ in } }
                            return
                        }
                        self.recordPresent(blitUS: blitUS, completedUS: done,
                                           timestampTicket: tsTicket,
                                           videoCaptureUS: videoCapUS,
                                           presentedUSOverride: presentedUS)
                    }
                }, completion: { [weak self] result in
                    DispatchQueue.main.async {
                        guard let self else { return }
                        switch result {
                        case .completed:
                            self.releaseBlitAndDrainPending()
                        case .stale:
                            retireDraw()
                            if let tsTicket { presentTimestamps.consume(tsTicket) { _ in } }
                            self.releaseBlitAndDrainPending()
                        case .retry:
                            retireDraw()
                            if let tsTicket { presentTimestamps.consume(tsTicket) { _ in } }
                            if self.generation == gen { target.redraw = true }
                            self.releaseBlitAndDrainPending()
                        case .failed:
                            retireDraw()
                            if let tsTicket { presentTimestamps.consume(tsTicket) { _ in } }
                            let hadPending = self.pendingStepAfterBlit
                            self.blitInFlight = false
                            self.pendingStepAfterBlit = false
                            if self.generation == gen {
                                self.fallBack()
                                if hadPending { _ = self.step() }
                            }
                        }
                    }
                })
            }
        }
    }

    private func gridDiscoveryLanded(_ discovered: TileGrid?, colorMode discoveredColor: ColorMode, generation: Int) {
        blitInFlight = false
        guard generation == self.generation, grid == nil, let discovered else {
            if pendingStepAfterBlit {
                pendingStepAfterBlit = false
                _ = step()
            }
            return
        }
        reconfigure(grid: discovered, colorMode: discoveredColor)
        if displayLinkActive {
            _ = step()
        }
    }

    private func blitLanded(_ frame: SurfacePresenter.Frame?, resizedGrid: TileGrid?,
                            changedColor: ColorMode?, generation: Int) {
        blitInFlight = false
        guard generation == self.generation else {
            if pendingStepAfterBlit {
                pendingStepAfterBlit = false
                _ = step()
            }
            return
        }
        if let resizedGrid {
            reconfigure(grid: resizedGrid, colorMode: changedColor ?? colorMode)
            if displayLinkActive { _ = step() }
            return
        }
        if let changedColor, let grid {
            reconfigure(grid: grid, colorMode: changedColor, notifyGrid: false)
            if displayLinkActive { _ = step() }
            return
        }
        if let frame {
            currentSurface = frame.surface
            onFrame?(frame)
            recordPresent(blitUS: frame.blitUS, completedUS: frame.completedUptimeUS,
                          timestamps: frame.captureTimestampsUS,
                          videoCaptureUS: frame.latestVideoCaptureUS)
        }
        drainPending()
    }

    private func recordPresent(
        blitUS: UInt64,
        completedUS: UInt64,
        timestamps: [UInt64] = [],
        timestampTicket: PresentTimestampRing.Ticket? = nil,
        videoCaptureUS: UInt64 = 0,
        presentedUSOverride: UInt64? = nil
    ) {
        if let controller {
            let nowUS = presentedUSOverride ?? MonotonicClock.nowUS
            let flippedUS = presentedUSOverride ?? SurfacePresenter.uptimeUS()
            if let first = pendingFirstPicture {
                pendingFirstPicture = nil
                controller.logFirstPicture(first, presentedUS: nowUS)
            }
            controller.recordPresent(
                blitUS: blitUS,
                flipDelayUS: flippedUS > completedUS ? flippedUS - completedUS : 0
            )
            if videoCaptureUS > 0 {
                controller.recordVideoPresent(captureUS: videoCaptureUS, presentedUS: nowUS)
            }
            if let timestampTicket {
                presentTimestamps.consume(timestampTicket) { buf in
                    controller.recordGlassToGlass(
                        captureTimestampsUS: buf,
                        presentedUS: nowUS
                    )
                }
            } else if !timestamps.isEmpty {
                controller.recordGlassToGlass(
                    captureTimestampsUS: timestamps,
                    presentedUS: nowUS
                )
            }
        } else if let timestampTicket {
            presentTimestamps.consume(timestampTicket) { _ in }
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
    private var sessionLastLiveModifierCheckUptime: TimeInterval = 0
    private var sessionLastScalePct = -1
    private var installedSessionCursorHook = false
    private var installedSessionTextFocusHook = false

    var onCursorUpdate: (() -> Void)? {
        didSet { installCursorHook() }
    }

    var onTextFocus: ((WireTextFocus) -> Void)? {
        didSet { installTextFocusHook() }
    }

    var onHeldModifiersChanged: ((Bool) -> Void)? {
        didSet { installHeldModifiersHook() }
    }

    init(controller: ViewerController, grid: TileGrid?, colorMode: ColorMode? = nil, autoAdoptGrid: Bool?) {
        self.controller = controller
        self.session = controller.session
        self.presenter = CanvasPresenter(controller: controller, grid: grid,
                                         colorMode: colorMode, autoAdoptGrid: autoAdoptGrid)
    }

    init(session: ViewerSession, grid: TileGrid?, colorMode: ColorMode = .sRGB8, autoAdoptGrid: Bool?) {
        self.controller = nil
        self.session = session
        self.presenter = CanvasPresenter(session: session, grid: grid,
                                         colorMode: colorMode, autoAdoptGrid: autoAdoptGrid)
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

    var hasHeldModifiers: Bool {
        controller?.held.hasHeldModifiers ?? sessionHeld.hasHeldModifiers
    }

    var lastLiveModifierCheckUptime: TimeInterval {
        controller?.lastLiveModifierCheckUptime ?? sessionLastLiveModifierCheckUptime
    }

    func sendInput(kind: UInt8, x: Int, y: Int, a: Int, b: Int) {
        if let controller {
            controller.sendInput(kind: kind, x: x, y: y, a: a, b: b)
        } else {
            let had = sessionHeld.hasHeldModifiers
            sessionHeld.sent(kind: kind, x: x, y: y, b: b)
            session.sendInput(kind: kind, x: x, y: y, a: a, b: b)
            let now = sessionHeld.hasHeldModifiers
            if now != had { onHeldModifiersChanged?(now) }
        }
    }

    func releaseHeldInput() {
        if let controller {
            controller.releaseHeldInput()
        } else {
            let had = sessionHeld.hasHeldModifiers
            sessionLastLiveModifierCheckUptime = max(sessionLastLiveModifierCheckUptime,
                                                     ProcessInfo.processInfo.systemUptime)
            for e in sessionHeld.releaseAll() {
                session.sendInput(kind: e.kind, x: e.x, y: e.y, a: e.a, b: e.b)
            }
            let now = sessionHeld.hasHeldModifiers
            if now != had { onHeldModifiersChanged?(now) }
        }
    }

    func releaseStaleModifiers(modifierFlags: UInt) {
        if let controller {
            controller.releaseStaleModifiers(modifierFlags: modifierFlags)
        } else {
            let had = sessionHeld.hasHeldModifiers
            for e in sessionHeld.releaseStaleModifiers(modifierFlags: modifierFlags) {
                session.sendInput(kind: e.kind, x: e.x, y: e.y, a: e.a, b: e.b)
            }
            let now = sessionHeld.hasHeldModifiers
            if now != had { onHeldModifiersChanged?(now) }
        }
    }

    func releaseStaleLiveModifiers(
        modifierFlags: UInt,
        atUptime: TimeInterval = ProcessInfo.processInfo.systemUptime
    ) {
        if let controller {
            controller.releaseStaleLiveModifiers(modifierFlags: modifierFlags, atUptime: atUptime)
        } else {
            sessionLastLiveModifierCheckUptime = max(sessionLastLiveModifierCheckUptime, atUptime)
            releaseStaleModifiers(modifierFlags: modifierFlags)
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

    private func installHeldModifiersHook() {
        guard let controller else { return }
        controller.onHeldModifiersChanged = { [weak self] armed in
            self?.onHeldModifiersChanged?(armed)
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
