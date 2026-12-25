#if os(macOS)
public import AppKit
import CoreGraphics
public import Foundation
public import GlassActCore
import GlassActSync
public import GlassActWire
import QuartzCore

/// Embeddable AppKit view presenting a Glass Act shared screen (§5, #42).
///
/// The display link drives the shared Metal presenter and its IOSurface
/// fallback. The cursor remains a separate sublayer above the picture.
///
/// Two presentation modes share one content layer (so the cursor sublayer and
/// input mapping are mode-agnostic):
/// - **fit** — the whole canvas scaled into the view (Scale / Client
///   Resolution / Virtual Display).
/// - **pan** — the canvas at 1:1 with an edge-driven pan viewport (Native,
///   where the canvas is larger than the view).
///
/// Set `isInputEnabled = false` for view-only embeds (e.g. meeting screen
/// shares): keyboard focus stays untouched, the local cursor stays visible, and
/// no pointer/scroll/keyboard events are sent to the host.
open class GlassActCanvasView: NSView {
    /// View-independent present coordinator (flip pool, generation gating, telemetry).
    public var presenter: CanvasPresenter { binding.presenter }
    /// Currently configured canvas grid, or nil before `HELLO` arrives.
    public var grid: TileGrid? { binding.presenter.grid }

    /// Opened as a 1:1 pan viewport (Native on a smaller screen). It pans only
    /// while the picture is bigger than the view (`panning`): a picture that
    /// shrank (auto-scale) fits instead of sitting in a corner.
    public var panMode: Bool {
        didSet {
            guard panMode != oldValue else { return }
            panX = 0
            panY = 0
            layoutContent()
            updateCursorLayer()
            reportPresentedScale()
        }
    }

    /// When true, mouse, scroll, and keyboard events are forwarded to the host
    /// and the local macOS cursor is hidden over the picture (replaced by the
    /// host's cursor metadata layer). When false (view-only), input is not
    /// forwarded, keyboard focus is not claimed, and the local cursor remains
    /// visible.
    public var isInputEnabled: Bool {
        didSet {
            guard isInputEnabled != oldValue else { return }
            if !isInputEnabled {
                binding.releaseHeldInput()
                setModifierWatchdogArmed(false)
                localCursor.clear()
                updateCursorLayer()
                if window?.firstResponder === self {
                    window?.makeFirstResponder(nil)
                }
            } else if binding.hasHeldModifiers {
                setModifierWatchdogArmed(true)
            }
            window?.invalidateCursorRects(for: self)
        }
    }

    /// True while the display link is actively driving presents.
    public var isPresenting: Bool {
        cleanup.withLock { $0.link != nil }
    }

    /// The view's size settled (a drag ended, or a resize that wasn't a drag:
    /// zoom, tiling, full screen). Virtual Display sizes the host's display
    /// from it. Fired from the view itself: window-delegate notifications can
    /// miss live drags.
    public var onSizeSettled: ((CGSize) -> Void)?

    /// Fired asynchronously on main when this view gains or loses first
    /// responder (e.g. to gate system-shortcut capture).
    public var onFirstResponderChanged: (() -> Void)?

    /// Current physical/HID modifier flags from WindowServer (`kCGEventSourceStateHIDSystemState`),
    /// unaffected by stale queued `NSEvent` snapshots or local `.privateState` injection sources.
    nonisolated public static func currentHIDModifierFlags() -> UInt {
        UInt(truncatingIfNeeded: CGEventSource.flagsState(.hidSystemState).rawValue)
    }

    static let defaultModifierWatchdogInterval: DispatchTimeInterval = .milliseconds(50)

    /// Testability hooks for deterministic unit testing of live-HID cross-checks and the armed watchdog.
    var liveHIDModifierFlags: () -> UInt = GlassActCanvasView.currentHIDModifierFlags
    var currentUptime: () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
    var modifierWatchdogInterval: DispatchTimeInterval = GlassActCanvasView.defaultModifierWatchdogInterval {
        didSet {
            if isModifierWatchdogArmed {
                setModifierWatchdogArmed(false)
                setModifierWatchdogArmed(true)
            }
        }
    }

    var isModifierWatchdogArmed: Bool {
        cleanup.withLock { $0.modifierWatchdog != nil }
    }

    private struct CleanupState {
        var link: CADisplayLink?
        var windowObservers: [any NSObjectProtocol] = []
        var workspaceObserver: (any NSObjectProtocol)?
        var modifierWatchdog: (any DispatchSourceTimer)?
    }

    private let binding: CanvasSessionBinding
    private let cleanup = Mutex(CleanupState())

    // The canvas lives in its own layer so fit-scaling and panning are just its
    // frame; the cursor is a sublayer of it, positioned in canvas-point space,
    // so it scales and pans for free.
    private let contentLayer = CALayer()
    private let cursorLayer = CALayer()

    // Pan state (canvas pixels): top-left of the visible viewport.
    private var panX: CGFloat = 0
    private var panY: CGFloat = 0
    private var lastMouseView: CGPoint? // nil when the pointer is outside
    private static let edgeZone: CGFloat = 40      // points
    private static let maxPanSpeed: CGFloat = 25   // canvas px per present tick

    // Local cursor echo (§5).
    private var localCursor = LocalCursorEcho()

    private static let blankCursor: NSCursor = {
        let img = NSImage(size: NSSize(width: 1, height: 1))
        return NSCursor(image: img, hotSpot: .zero)
    }()

    private var backingScale: CGFloat { window?.backingScaleFactor ?? 2 }
    /// The content layer's scale to the view (fit mode; 1 when panning): the
    /// pointer is sized against it, so it keeps its own size on screen.
    private var contentZoom: CGFloat = 1

    private var lastSettledSize = CGSize.zero

    // Fractional scroll carried to the next event (a slow trackpad swipe
    // is mostly sub-point deltas; rounding each alone drops them).
    private var scrollRemainderX: CGFloat = 0
    private var scrollRemainderY: CGFloat = 0

    /// Creates a canvas view backed by a `ViewerController` (full telemetry,
    /// cursor metadata, display picker, clipboard sync, held input tracking).
    public init(controller: ViewerController, grid: TileGrid? = nil,
                colorMode: ColorMode? = nil,
                panMode: Bool = false, isInputEnabled: Bool = true,
                autoAdoptGrid: Bool? = nil) {
        self.binding = CanvasSessionBinding(controller: controller, grid: grid,
                                            colorMode: colorMode, autoAdoptGrid: autoAdoptGrid)
        self.panMode = panMode
        self.isInputEnabled = isInputEnabled
        super.init(frame: .zero)
        configureView()
    }

    /// Creates a canvas view backed directly by a `ViewerSession` (for
    /// embedders bringing their own transport without `ViewerController`).
    public init(session: ViewerSession, grid: TileGrid? = nil,
                colorMode: ColorMode = .sRGB8,
                panMode: Bool = false, isInputEnabled: Bool = true,
                autoAdoptGrid: Bool? = nil) {
        self.binding = CanvasSessionBinding(session: session, grid: grid,
                                            colorMode: colorMode, autoAdoptGrid: autoAdoptGrid)
        self.panMode = panMode
        self.isInputEnabled = isInputEnabled
        super.init(frame: .zero)
        configureView()
    }

    @available(*, unavailable)
    public required init?(coder: NSCoder) { fatalError("not used") }

    deinit {
        let (link, winObs, wsObs, watchdog) = cleanup.withLock { state
            -> (CADisplayLink?, [any NSObjectProtocol], (any NSObjectProtocol)?, (any DispatchSourceTimer)?) in
            let l = state.link
            let w = state.windowObservers
            let ws = state.workspaceObserver
            let wd = state.modifierWatchdog
            state.link = nil
            state.windowObservers = []
            state.workspaceObserver = nil
            state.modifierWatchdog = nil
            return (l, w, ws, wd)
        }
        link?.invalidate()
        watchdog?.cancel()
        for observer in winObs {
            NotificationCenter.default.removeObserver(observer)
        }
        if let wsObs {
            NSWorkspace.shared.notificationCenter.removeObserver(wsObs)
        }
    }

    private func configureView() {
        wantsLayer = true
        layer?.masksToBounds = true // clip the panned content to the window
        layer?.backgroundColor = NSColor.black.cgColor
        contentLayer.magnificationFilter = .nearest // per layout: whole-number zoom only
        contentLayer.minificationFilter = .linear   // smooth downsample in fit
        contentLayer.contentsGravity = .resize
        contentLayer.actions = ["contents": NSNull(), "frame": NSNull(),
                                "position": NSNull(), "bounds": NSNull()]
        layer?.addSublayer(contentLayer)
        cursorLayer.isHidden = true
        cursorLayer.magnificationFilter = .nearest
        cursorLayer.actions = ["position": NSNull(), "bounds": NSNull(),
                               "hidden": NSNull(), "contents": NSNull()]
        contentLayer.addSublayer(cursorLayer)

        binding.presenter.onFrame = { [weak self] frame in
            guard let self else { return }
            self.contentLayer.contents = frame.surface
            self.layoutContent()
            self.updateCursorLayer()
        }
        binding.presenter.onGridChanged = { [weak self] _ in
            guard let self else { return }
            self.panX = 0
            self.panY = 0
            self.layoutContent()
            self.updateCursorLayer()
            self.reportPresentedScale()
        }
        binding.onCursorUpdate = { [weak self] in self?.updateCursorLayer() }
        binding.onHeldModifiersChanged = { [weak self] hasModifiers in
            self?.setModifierWatchdogArmed(hasModifiers)
        }
        if binding.hasHeldModifiers {
            setModifierWatchdogArmed(true)
        }
    }

    /// Arms a lightweight main-queue timer strictly while at least one chord modifier
    /// (⌘, ⇧, ⌥, ⌃) is held on the Host, and cancels it immediately once all chord
    /// modifiers are released (`0` idle timers / `0` idle traffic, `INV-10`).
    /// Heals `flagsChanged(up)` events swallowed by non-activating overlays (Spotlight,
    /// canceled local ⌘-Tab, Screenshot HUD, Mission Control, window-tiling hotkeys).
    private func setModifierWatchdogArmed(_ shouldArm: Bool) {
        let wantArmed = shouldArm && isInputEnabled && binding.hasHeldModifiers
        if wantArmed {
            let alreadyArmed = cleanup.withLock { $0.modifierWatchdog != nil }
            guard !alreadyArmed else { return }
            let timer = DispatchSource.makeTimerSource(queue: .main)
            timer.schedule(deadline: .now() + modifierWatchdogInterval,
                           repeating: modifierWatchdogInterval,
                           leeway: .milliseconds(10))
            timer.setEventHandler { [weak self] in
                MainActor.assumeIsolated { self?.pollHeldModifiers() }
            }
            cleanup.withLock { $0.modifierWatchdog = timer }
            timer.resume()
        } else {
            let old: (any DispatchSourceTimer)? = cleanup.withLock { state in
                let current = state.modifierWatchdog
                state.modifierWatchdog = nil
                return current
            }
            old?.cancel()
        }
    }

    private func pollHeldModifiers() {
        guard isInputEnabled, binding.hasHeldModifiers else {
            setModifierWatchdogArmed(false)
            return
        }
        binding.releaseStaleLiveModifiers(modifierFlags: liveHIDModifierFlags(),
                                          atUptime: currentUptime())
        if !binding.hasHeldModifiers {
            setModifierWatchdogArmed(false)
        }
    }

    /// In-session resize (§4.10): adopt a new canvas grid IN PLACE — fresh flip
    /// surfaces, reset present state — without recreating the view. Swapping a
    /// window's contentView mid-transaction crashes AppKit's window animation
    /// (over-release in _NSWindowTransformAnimation); reconfiguring keeps the
    /// view, its display link, and the window untouched. Main thread; a
    /// blit still running for the old presenter is dropped when it lands.
    public func reconfigure(grid newGrid: TileGrid) {
        binding.presenter.reconfigure(grid: newGrid)
    }

    public func reconfigure(grid newGrid: TileGrid, colorMode: ColorMode) {
        binding.presenter.reconfigure(grid: newGrid, colorMode: colorMode)
    }

    /// Starts the display link driving asynchronous blits on the engine queue.
    public func startPresenting() {
        let alreadyRunning = cleanup.withLock { $0.link != nil }
        guard !alreadyRunning else { return }
        binding.presenter.attachMetal(to: contentLayer)
        binding.presenter.setDisplayLinkActive(true)
        layoutContent()
        let link = displayLink(target: self, selector: #selector(present))
        link.preferredFrameRateRange = CAFrameRateRange(minimum: 30, maximum: 120, preferred: 120)
        link.add(to: .main, forMode: .common)
        cleanup.withLock { $0.link = link }
    }

    /// Stops the display link.
    public func stopPresenting() {
        let link: CADisplayLink? = cleanup.withLock { state in
            let current = state.link
            state.link = nil
            return current
        }
        link?.invalidate()
        binding.presenter.setDisplayLinkActive(false)
    }

    /// Runs one present tick manually (useful for deterministic testing without
    /// waiting on a real display link).
    @discardableResult
    public func stepPresent() -> Bool {
        advanceForPresent()
        return binding.presenter.step()
    }

    private func advanceForPresent() {
        if panning {
            advanceAutoPan()
            layoutContent()
            updateCursorLayer()
        }
    }

    /// Releases any keys or mouse buttons currently held on the host.
    public func releaseHeldInput() {
        binding.releaseHeldInput()
    }

    // MARK: - Geometry

    /// Canvas size in points at the current backing scale (1 px → 1/s points).
    private var canvasPoints: CGSize {
        guard let grid else { return .zero }
        let s = max(backingScale, 1)
        return CGSize(width: CGFloat(grid.width) / s, height: CGFloat(grid.height) / s)
    }

    /// Reposition the content layer for the current mode + pan offset. In fit
    /// mode the layer is an aspect-fit rect (canvas scaled to the window); in
    /// pan mode it's 1:1 with the viewport offset by the pan.
    private func layoutContent() {
        // No implicit animations: the layer's actions turn off contents,
        // frame, position and bounds, but not the fit transform, and on an
        // in-session resize (auto-scale halving the capture) the new bounds
        // applied at once while the doubled transform animated in, so the
        // picture grew out of the lower-left corner for a quarter second.
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        defer { CATransaction.commit() }
        guard let grid, grid.width > 0, grid.height > 0, bounds.width > 0, bounds.height > 0 else {
            contentLayer.bounds = .zero
            contentLayer.transform = CATransform3DIdentity
            contentZoom = 1
            return
        }
        defer { binding.presenter.layoutMetal(in: contentLayer, scale: backingScale * contentZoom) }
        let cp = canvasPoints
        contentLayer.bounds = CGRect(origin: .zero, size: cp)
        contentLayer.contentsScale = backingScale
        if panning {
            clampPan()
            let s = max(backingScale, 1)
            // Bottom-left view coords: canvas row panY (viewport top) sits at
            // the window top (y = bounds.height).
            contentLayer.anchorPoint = .zero
            contentLayer.position = CGPoint(x: -panX / s,
                                            y: bounds.height - cp.height + panY / s)
            contentLayer.transform = CATransform3DIdentity
            contentZoom = 1
            contentLayer.magnificationFilter = .nearest // the pan viewport is 1:1
            return
        }
        guard let place = fitPlacement() else { return }
        contentLayer.anchorPoint = .zero
        contentLayer.bounds = CGRect(x: 0, y: 0, width: place.canvasPoints.width, height: place.canvasPoints.height)
        contentLayer.position = place.origin
        // Scale the layer to the fit rect via its transform so the cursor
        // sublayer (in canvas-point space) scales with it.
        contentLayer.transform = CATransform3DMakeScale(place.fit, place.fit, 1)
        contentZoom = place.fit
        // Nearest at 1:1 and whole-number zoom, where each received pixel
        // becomes an exact block of screen pixels. Smooth at any other
        // upscale (a half-size auto-scaled picture filling the window,
        // a window grown past the picture): at 1.9× nearest doubles some
        // pixels and triples others, and text goes uneven.
        contentLayer.magnificationFilter = place.usesNearestMagnification ? .nearest : .linear
    }

    /// The pan viewport is in use: opened as one, and the picture is bigger
    /// than the view.
    private var panning: Bool {
        guard grid != nil else { return false }
        let cp = canvasPoints
        return panMode && (cp.width > bounds.width || cp.height > bounds.height)
    }

    /// Where a fit picture goes: its scale and bottom-left corner (whole
    /// device pixels). Layout and input both use it, so a click lands on
    /// the pixel drawn under it.
    private func fitPlacement() -> CanvasFitPlacement? {
        guard let grid else { return nil }
        return CanvasFitPlacement.compute(
            bounds: bounds.size,
            gridWidth: grid.width,
            gridHeight: grid.height,
            backingScale: backingScale
        )
    }

    private func clampPan() {
        guard let grid else { return }
        let s = max(backingScale, 1)
        let visW = min(CGFloat(grid.width), bounds.width * s)
        let visH = min(CGFloat(grid.height), bounds.height * s)
        panX = max(0, min(panX, CGFloat(grid.width) - visW))
        panY = max(0, min(panY, CGFloat(grid.height) - visH))
    }

    open override func layout() {
        super.layout()
        layoutContent()
        updateCursorLayer()
        reportPresentedScale()
    }

    open override func setFrameSize(_ newSize: NSSize) {
        super.setFrameSize(newSize)
        if !inLiveResize { noteSizeSettled() }
    }

    open override func viewDidEndLiveResize() {
        super.viewDidEndLiveResize()
        noteSizeSettled()
    }

    private func noteSizeSettled() {
        guard bounds.size != lastSettledSize, bounds.width > 0 else { return }
        lastSettledSize = bounds.size
        onSizeSettled?(bounds.size)
    }

    /// Presented scale = displayed pixels ÷ canvas pixels (pan mode is 1:1 =
    /// 100%; fit mode downscales). Drives the host's quality policy — detail
    /// the viewer can't show is free to shed.
    private func reportPresentedScale() {
        guard let grid, grid.width > 0, bounds.width > 0 else { return }
        let pct: Int
        if panning {
            pct = 100
        } else {
            let s = max(backingScale, 1)
            pct = min(100, Int((bounds.width * s / CGFloat(grid.width)) * 100))
        }
        binding.updatePresentedScale(max(1, pct))
    }

    // MARK: - Present

    @objc private func present() {
        advanceForPresent()
        binding.presenter.displayLinkTicked()
    }

    private func advanceAutoPan() {
        guard let m = lastMouseView, bounds.width > 0 else { return }
        let z = Self.edgeZone
        func speed(_ d: CGFloat) -> CGFloat { d < z ? (z - d) / z * Self.maxPanSpeed : 0 }
        // View is bottom-left: top edge is high y.
        panX -= speed(m.x)                     // near left → reveal left
        panX += speed(bounds.width - m.x)      // near right → reveal right
        panY -= speed(bounds.height - m.y)     // near top → reveal up
        panY += speed(m.y)                     // near bottom → reveal down
        clampPan()
    }

    // MARK: - Cursor composite (cursor as metadata, §5)

    private func noteLocalCursor(_ x: Int, _ y: Int) {
        let at = localCursor.note(x: x, y: y, at: CACurrentMediaTime())
        updateCursorLayer()
        // Hand the pointer back to the host's latest position once idle.
        DispatchQueue.main.asyncAfter(deadline: .now() + localCursor.holdDuration) { [weak self] in
            MainActor.assumeIsolated {
                guard let self, self.localCursor.lastUpdatedAt == at else { return }
                self.updateCursorLayer()
            }
        }
    }

    private func updateCursorLayer() {
        let local = isInputEnabled ? localCursor.activePosition(at: CACurrentMediaTime()) : nil
        // Moving the mouse shows the pointer (as macOS does after typing)
        // without waiting a round trip for the host to say so.
        guard grid != nil, binding.cursorVisible || local != nil, let image = binding.cursorImage else {
            cursorLayer.isHidden = true
            return
        }
        // Positioned in the content layer's canvas-point space (bottom-left), so it follows
        // the picture in fit and pan mode. Sized as a pointer is, though: its own points
        // (the image's pixels over its scale) on screen, whatever the picture's zoom. Sized
        // in canvas space it shrank with the picture, and the host's scale was ignored, so a
        // 1x arrow came out half size (an arrow a few points tall on a large host display).
        let s = max(backingScale, 1)
        let k = 1 / (max(binding.cursorScale, 1) * max(contentZoom, 0.01)) // image pixels → canvas points
        let w = CGFloat(image.width) * k
        let h = CGFloat(image.height) * k
        let hx = binding.cursorHotspot.x * k
        let hy = binding.cursorHotspot.y * k
        let cx = CGFloat(local?.x ?? binding.cursorX) / s - hx
        let cyTop = CGFloat(local?.y ?? binding.cursorY) / s - hy
        let ch = canvasPoints.height
        cursorLayer.contents = image
        // (exact pixels where the image's scale is the screen's; smooth where it's scaled)
        cursorLayer.magnificationFilter = binding.cursorScale == s ? .nearest : .linear
        cursorLayer.frame = CGRect(x: cx, y: ch - cyTop - h, width: w, height: h)
        cursorLayer.isHidden = false
    }

    // MARK: - Input capture (viewer → host)

    open override var acceptsFirstResponder: Bool { isInputEnabled }
    open override func acceptsFirstMouse(for event: NSEvent?) -> Bool { isInputEnabled }

    open override func becomeFirstResponder() -> Bool {
        guard isInputEnabled else { return false }
        let ok = super.becomeFirstResponder()
        if ok {
            DispatchQueue.main.async { [weak self] in
                MainActor.assumeIsolated { self?.onFirstResponderChanged?() }
            }
        }
        return ok
    }

    open override func resignFirstResponder() -> Bool {
        let ok = super.resignFirstResponder()
        if ok {
            binding.releaseHeldInput()
            DispatchQueue.main.async { [weak self] in
                MainActor.assumeIsolated { self?.onFirstResponderChanged?() }
            }
        }
        return ok
    }

    /// Keys held on the Host are released when this window stops being key, miniaturizes,
    /// enters/exits full screen, becomes occluded, or when macOS switches active Spaces:
    /// their releases go to whichever app, overlay, or Space has the keyboard then.
    open override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        let (oldWinObs, oldWsObs) = cleanup.withLock { state -> ([any NSObjectProtocol], (any NSObjectProtocol)?) in
            let w = state.windowObservers
            let ws = state.workspaceObserver
            state.windowObservers = []
            state.workspaceObserver = nil
            return (w, ws)
        }
        for obs in oldWinObs { NotificationCenter.default.removeObserver(obs) }
        if let oldWsObs { NSWorkspace.shared.notificationCenter.removeObserver(oldWsObs) }
        guard let window else {
            binding.releaseHeldInput()
            setModifierWatchdogArmed(false)
            return
        }
        let nc = NotificationCenter.default
        var winObs: [any NSObjectProtocol] = []
        for name in [
            NSWindow.didResignKeyNotification,
            NSWindow.willMiniaturizeNotification,
            NSWindow.willEnterFullScreenNotification,
            NSWindow.willExitFullScreenNotification,
        ] {
            winObs.append(nc.addObserver(forName: name, object: window, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.binding.releaseHeldInput() }
            })
        }
        winObs.append(nc.addObserver(
            forName: NSWindow.didChangeOcclusionStateNotification, object: window, queue: .main
        ) { [weak self, weak window] _ in
            MainActor.assumeIsolated {
                guard let window, !window.occlusionState.contains(.visible) else { return }
                self?.binding.releaseHeldInput()
            }
        })
        let wsObs = NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.activeSpaceDidChangeNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated { self?.binding.releaseHeldInput() }
        }
        cleanup.withLock { state in
            state.windowObservers = winObs
            state.workspaceObserver = wsObs
        }
    }

    open override func resetCursorRects() {
        if isInputEnabled {
            addCursorRect(bounds, cursor: Self.blankCursor)
        }
    }

    /// View point → canvas pixel, honoring the current mode's mapping.
    public func canvasPoint(forViewPoint p: CGPoint) -> (Int, Int)? {
        guard let grid, bounds.width > 0, bounds.height > 0 else { return nil }
        let s = max(backingScale, 1)
        let cx: Int
        let cy: Int
        if panning {
            cx = Int((panX + p.x * s).rounded())
            cy = Int((panY + (bounds.height - p.y) * s).rounded())
        } else {
            guard let place = fitPlacement() else { return nil }
            let top = place.origin.y + place.canvasPoints.height * place.fit // the picture's top edge
            cx = Int(((p.x - place.origin.x) / place.fit * s).rounded())
            cy = Int(((top - p.y) / place.fit * s).rounded())
        }
        guard cx >= 0, cy >= 0, cx < grid.width, cy < grid.height else { return nil }
        return (cx, cy)
    }

    private func canvasPoint(_ event: NSEvent) -> (Int, Int)? {
        guard bounds.width > 0 else { return nil }
        let p = convert(event.locationInWindow, from: nil)
        lastMouseView = p
        return canvasPoint(forViewPoint: p)
    }

    private func sendMouse(_ event: NSEvent, kind: UInt8, button: Int) {
        guard isInputEnabled else { return }
        binding.releaseStaleModifiers(modifierFlags: event.modifierFlags.rawValue)
        // (a release outside the picture still goes, at the last position: dropped, the Host
        // would keep the button down)
        guard let (cx, cy) = canvasPoint(event) ?? (kind == 3 ? binding.lastInputPosition : nil) else { return }
        noteLocalCursor(cx, cy)
        // Buttons carry this Mac's click count (its double-click speed and
        // slop decide), so the host posts a real double or triple click.
        let clicks = kind == 2 || kind == 3 ? event.clickCount : 0
        binding.sendInput(kind: kind, x: cx, y: cy, a: clicks, b: button)
    }

    open override func mouseMoved(with event: NSEvent) {
        if isInputEnabled {
            sendMouse(event, kind: 1, button: 0)
        } else if panning {
            lastMouseView = convert(event.locationInWindow, from: nil)
        }
    }

    open override func mouseDragged(with event: NSEvent)      { sendMouse(event, kind: 1, button: 0) }
    open override func rightMouseDragged(with event: NSEvent) { sendMouse(event, kind: 1, button: 0) }
    open override func otherMouseDragged(with event: NSEvent) { sendMouse(event, kind: 1, button: 0) }

    open override func mouseDown(with event: NSEvent) {
        guard isInputEnabled else { super.mouseDown(with: event); return }
        window?.makeFirstResponder(self)
        sendMouse(event, kind: 2, button: 0)
    }

    open override func mouseUp(with event: NSEvent) {
        guard isInputEnabled else { super.mouseUp(with: event); return }
        sendMouse(event, kind: 3, button: 0)
    }

    open override func rightMouseDown(with event: NSEvent) {
        guard isInputEnabled else { super.rightMouseDown(with: event); return }
        sendMouse(event, kind: 2, button: 1)
    }

    open override func rightMouseUp(with event: NSEvent) {
        guard isInputEnabled else { super.rightMouseUp(with: event); return }
        sendMouse(event, kind: 3, button: 1)
    }

    open override func otherMouseDown(with event: NSEvent) {
        guard isInputEnabled else { super.otherMouseDown(with: event); return }
        sendMouse(event, kind: 2, button: 2)
    }

    open override func otherMouseUp(with event: NSEvent) {
        guard isInputEnabled else { super.otherMouseUp(with: event); return }
        sendMouse(event, kind: 3, button: 2)
    }

    open override func mouseExited(with event: NSEvent) { lastMouseView = nil }

    /// Precise devices (trackpad, Magic Mouse) report points → input kind 7
    /// (host posts pixel units); a wheel mouse reports lines → kind 4. Sent
    /// as lines, a trackpad swipe would scroll ~10× too far.
    open override func scrollWheel(with event: NSEvent) {
        guard isInputEnabled else { super.scrollWheel(with: event); return }
        binding.releaseStaleModifiers(modifierFlags: event.modifierFlags.rawValue)
        guard let (cx, cy) = canvasPoint(event) else { return }
        scrollRemainderX += event.scrollingDeltaX
        scrollRemainderY += event.scrollingDeltaY
        let dx = scrollRemainderX.rounded(.towardZero)
        let dy = scrollRemainderY.rounded(.towardZero)
        scrollRemainderX -= dx
        scrollRemainderY -= dy
        guard dx != 0 || dy != 0 else { return }
        binding.sendInput(kind: event.hasPreciseScrollingDeltas ? 7 : 4,
                          x: cx, y: cy, a: Int(dx), b: Int(dy))
    }

    /// Key equivalents (⌘C, ⌘Q…) belong to the remote Mac while this view
    /// has focus: claim them before the menu bar does and forward as keys.
    open override func performKeyEquivalent(with event: NSEvent) -> Bool {
        guard isInputEnabled, event.type == .keyDown, window?.firstResponder === self else {
            return super.performKeyEquivalent(with: event)
        }
        keyDown(with: event)
        // AppKit swallows the key-up of a ⌘ combination; without this the
        // host would hold the key down.
        if event.modifierFlags.contains(.command) { keyUp(with: event) }
        return true
    }

    open override func keyDown(with event: NSEvent) {
        guard isInputEnabled else { super.keyDown(with: event); return }
        binding.releaseStaleModifiers(modifierFlags: event.modifierFlags.rawValue)
        binding.sendInput(kind: 5, x: Int(event.keyCode), y: 0, a: flags(event), b: 0)
    }

    open override func keyUp(with event: NSEvent) {
        guard isInputEnabled else { super.keyUp(with: event); return }
        binding.releaseStaleModifiers(modifierFlags: event.modifierFlags.rawValue)
        binding.sendInput(kind: 6, x: Int(event.keyCode), y: 0, a: flags(event), b: 0)
    }

    open override func flagsChanged(with event: NSEvent) {
        guard isInputEnabled else { super.flagsChanged(with: event); return }
        binding.releaseStaleModifiers(modifierFlags: event.modifierFlags.rawValue)
        guard let down = KeyModifiers.isDown(keyCode: event.keyCode, modifierFlags: event.modifierFlags.rawValue)
        else { return }
        // System-shortcut capture or stale-modifier reconciliation may already
        // have updated a chord modifier; skip duplicate downs (which the Host
        // would stamp as autorepeat) and redundant ups.
        if KeyModifiers.isChordModifier(event.keyCode) {
            let held = binding.isKeyHeld(Int(event.keyCode))
            if down == held { return }
            // SystemShortcutTap delivers captured keyDown/keyUp on DispatchQueue.main.async,
            // which can drain ahead of AppKit's preceding flagsChanged(down). If an out-of-band
            // live-HID reconciliation already ran at or after this event's timestamp and the
            // modifier is physically up in HID state, drop the stale press.
            if down,
               binding.lastLiveModifierCheckUptime > 0,
               event.timestamp > 0,
               event.timestamp <= binding.lastLiveModifierCheckUptime,
               KeyModifiers.isDown(keyCode: event.keyCode, modifierFlags: liveHIDModifierFlags()) != true {
                return
            }
        }
        binding.sendInput(kind: down ? 5 : 6, x: Int(event.keyCode), y: 0, a: flags(event), b: 0)
    }

    private func flags(_ event: NSEvent) -> Int {
        Int(Int32(bitPattern: KeyModifiers.forwarded(event.modifierFlags.rawValue)))
    }

    open override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(
            rect: bounds,
            options: [.activeInKeyWindow, .mouseMoved, .mouseEnteredAndExited, .inVisibleRect],
            owner: self, userInfo: nil))
    }
}
#endif
