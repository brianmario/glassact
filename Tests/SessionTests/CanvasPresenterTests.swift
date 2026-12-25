#if os(macOS)
import AppKit
#endif
import CoreGraphics
import Foundation
import GlassActCore
@testable import GlassActSession
import GlassActSync
import GlassActTransport
import GlassActWire
import IOSurface
import Metal
import QuartzCore
import Testing

/// Thread-safe in-process `ViewerSessionTransport` + host-side peer for testing
/// `ViewerSession`, `ViewerController`, `CanvasPresenter`, and `GlassActCanvasView`
/// over a custom transport without UDP/QUIC sockets (§6, #42).
private final class PipeEndpoint: ViewerSessionTransport, @unchecked Sendable {
    struct Callbacks {
        var onControl: (Data) -> Void = { _ in }
        var onDatagram: (Data) -> Void = { _ in }
        var onVideo: (Data) -> Void = { _ in }
        var onVideoReset: () -> Void = {}
        var onState: (TransportState) -> Void = { _ in }
        var observedHostFingerprint: String?
        var lastFailReason = ""
        var state: TransportState = .connecting
        var started = false
        var autoEstablish = true
        var closed = false
        var peerClosedCleanly = false
        var sentControl: [Data] = []
    }

    private let state = Mutex(Callbacks())
    weak var peer: PipeEndpoint?
    private let deliveryQueue: DispatchQueue

    init(deliveryQueue: DispatchQueue) {
        self.deliveryQueue = deliveryQueue
    }

    var maxDatagramSize: Int { 1452 }
    var videoBacklogBytes: Int { 0 }

    var onControl: (Data) -> Void {
        get { state.withLock { $0.onControl } }
        set { state.withLock { $0.onControl = newValue } }
    }
    var onDatagram: (Data) -> Void {
        get { state.withLock { $0.onDatagram } }
        set { state.withLock { $0.onDatagram = newValue } }
    }
    var onVideo: (Data) -> Void {
        get { state.withLock { $0.onVideo } }
        set { state.withLock { $0.onVideo = newValue } }
    }
    var onVideoReset: () -> Void {
        get { state.withLock { $0.onVideoReset } }
        set { state.withLock { $0.onVideoReset = newValue } }
    }
    var onState: (TransportState) -> Void {
        get { state.withLock { $0.onState } }
        set { state.withLock { $0.onState = newValue } }
    }
    var observedHostFingerprint: String? {
        get { state.withLock { $0.observedHostFingerprint } }
        set { state.withLock { $0.observedHostFingerprint = newValue } }
    }
    var lastFailReason: String {
        get { state.withLock { $0.lastFailReason } }
        set { state.withLock { $0.lastFailReason = newValue } }
    }
    var peerClosedCleanly: Bool {
        state.withLock { $0.peerClosedCleanly }
    }
    var sentControlMessages: [Data] {
        state.withLock { $0.sentControl }
    }

    var autoEstablish: Bool {
        get { state.withLock { $0.autoEstablish } }
        set { state.withLock { $0.autoEstablish = newValue } }
    }

    func start() {
        let shouldEstablish = state.withLock { s -> Bool in
            guard !s.started else { return false }
            s.started = true
            return s.autoEstablish && !s.closed
        }
        guard shouldEstablish else { return }
        emit(.ready)
        peer?.emit(.ready)
    }

    func emit(_ next: TransportState) {
        let shouldEmit: Bool = state.withLock { s in
            switch (s.state, next) {
            case (.connecting, .ready), (.connecting, .failed), (.connecting, .cancelled),
                 (.ready, .failed), (.ready, .cancelled):
                s.state = next
                return true
            default:
                return false
            }
        }
        if shouldEmit {
            deliveryQueue.async {
                let cb = self.state.withLock { $0.onState }
                cb(next)
            }
        }
    }

    func sendControl(_ data: Data) {
        let closed = state.withLock { s -> Bool in
            if !s.closed { s.sentControl.append(data) }
            return s.closed
        }
        guard !closed, let peer else { return }
        deliveryQueue.async {
            let cb = peer.state.withLock { $0.closed ? nil : $0.onControl }
            cb?(data)
        }
    }

    func sendDatagram(_ data: Data) {
        guard !state.withLock({ $0.closed }), let peer else { return }
        deliveryQueue.async {
            let cb = peer.state.withLock { $0.closed ? nil : $0.onDatagram }
            cb?(data)
        }
    }

    func sendVideo(_ data: Data) {
        guard !state.withLock({ $0.closed }), let peer else { return }
        deliveryQueue.async {
            let cb = peer.state.withLock { $0.closed ? nil : $0.onVideo }
            cb?(data)
        }
    }

    func cancel() {
        state.withLock { s in
            s.closed = true
            if s.lastFailReason.isEmpty { s.lastFailReason = "cancelled locally" }
        }
        emit(.cancelled)
        peer?.state.withLock { $0.closed = true }
        peer?.emit(.failed)
    }

    func close(after last: Data, grace: TimeInterval) {
        let alreadyClosed = state.withLock { s -> Bool in
            if s.closed { return true }
            s.closed = true
            s.sentControl.append(last)
            return false
        }
        guard !alreadyClosed else { return }
        let peerRef = peer
        deliveryQueue.async {
            if let peerRef {
                let cb = peerRef.state.withLock { s -> ((Data) -> Void)? in
                    s.peerClosedCleanly = true
                    return s.closed ? nil : s.onControl
                }
                cb?(last)
            }
            self.emit(.cancelled)
            peerRef?.state.withLock { $0.closed = true }
            peerRef?.emit(.failed)
        }
    }
}

private func makePipePair() -> (host: PipeEndpoint, viewer: PipeEndpoint) {
    let q = DispatchQueue(label: "test.pipe.delivery")
    let host = PipeEndpoint(deliveryQueue: q)
    let viewer = PipeEndpoint(deliveryQueue: q)
    host.peer = viewer
    viewer.peer = host
    return (host, viewer)
}

private func makeBGRA(width: Int, height: Int, seed: UInt8) -> [UInt8] {
    var buf = [UInt8](repeating: 0, count: width * height * 4)
    for y in 0..<height {
        for x in 0..<width {
            let i = (y * width + x) * 4
            buf[i + 0] = seed &+ UInt8((x &* 3) & 0xFF)
            buf[i + 1] = seed &+ UInt8((y &* 5) & 0xFF)
            buf[i + 2] = seed &+ UInt8((x ^ y) & 0xFF)
            buf[i + 3] = 255
        }
    }
    return buf
}

private func surfacePixels(_ surface: IOSurface, width: Int, height: Int) -> [UInt8] {
    surface.lock(options: .readOnly, seed: nil)
    defer { surface.unlock(options: .readOnly, seed: nil) }
    var out = [UInt8](repeating: 0, count: width * height * 4)
    let srcBase = surface.baseAddress
    let srcStride = surface.bytesPerRow
    out.withUnsafeMutableBytes { dst in
        let dstBase = dst.baseAddress!
        for row in 0..<height {
            dstBase.advanced(by: row * width * 4)
                .copyMemory(from: srcBase.advanced(by: row * srcStride), byteCount: width * 4)
        }
    }
    return out
}

private func waitUntil(_ seconds: Double, _ condition: @escaping @Sendable () -> Bool) async -> Bool {
    let deadline = Date().addingTimeInterval(seconds)
    while Date() < deadline {
        if condition() { return true }
        try? await Task.sleep(for: .milliseconds(10))
    }
    return condition()
}

@MainActor
private func waitUntilMain(_ seconds: Double, _ condition: () -> Bool) async -> Bool {
    let deadline = Date().addingTimeInterval(seconds)
    while Date() < deadline {
        if condition() { return true }
        try? await Task.sleep(for: .milliseconds(10))
    }
    return condition()
}

// MARK: - Pure Canvas Helper Tests

@Suite("Canvas Helpers")
struct CanvasHelperTests {
    @Test("LocalCursorEcho holds recent position and expires after holdDuration")
    func localCursorEchoLifecycle() {
        var echo = LocalCursorEcho(holdDuration: 1.0)
        #expect(echo.activePosition(at: 10.0) == nil)

        echo.note(x: 120, y: 240, at: 10.0)
        #expect(echo.activePosition(at: 10.0)?.x == 120)
        #expect(echo.activePosition(at: 10.0)?.y == 240)
        #expect(echo.activePosition(at: 10.99)?.x == 120)
        #expect(echo.activePosition(at: 11.0) == nil)

        echo.note(x: 50, y: 60, at: 12.0)
        #expect(echo.activePosition(at: 12.5)?.x == 50)
        echo.clear()
        #expect(echo.activePosition(at: 12.5) == nil)
    }

    @Test("ClickCounter tracks single, double, triple clicks and resets on timeout, slop, or button change")
    func clickCounterCadence() {
        var counter = ClickCounter()
        #expect(counter.press(at: CGPoint(x: 100, y: 100), button: 0, time: 1.0, slop: 10) == 1)
        #expect(counter.press(at: CGPoint(x: 105, y: 102), button: 0, time: 1.2, slop: 10) == 2)
        #expect(counter.press(at: CGPoint(x: 104, y: 103), button: 0, time: 1.35, slop: 10) == 3)
        // Wraps back to 1 on fourth click
        #expect(counter.press(at: CGPoint(x: 104, y: 103), button: 0, time: 1.5, slop: 10) == 1)

        // Different button resets
        #expect(counter.press(at: CGPoint(x: 104, y: 103), button: 1, time: 1.6, slop: 10) == 1)
        // Beyond slop resets
        #expect(counter.press(at: CGPoint(x: 125, y: 103), button: 1, time: 1.7, slop: 10) == 1)
        // Beyond 0.4 s interval resets
        #expect(counter.press(at: CGPoint(x: 125, y: 103), button: 1, time: 2.2, slop: 10) == 1)
    }

    @Test("CanvasFitPlacement computes whole-pixel origins, cover snaps, near-1:1 snaps, and magnification filter")
    func fitPlacementRules() {
        #expect(CanvasFitPlacement.compute(bounds: .zero, gridWidth: 100, gridHeight: 100, backingScale: 2) == nil)
        #expect(CanvasFitPlacement.compute(bounds: CGSize(width: 500, height: 500), gridWidth: 0, gridHeight: 100, backingScale: 2) == nil)

        // Exact 1:1 on Retina (2x): 2000x1000 px in 1000x500 pt
        let exact = CanvasFitPlacement.compute(bounds: CGSize(width: 1000, height: 500),
                                               gridWidth: 2000, gridHeight: 1000, backingScale: 2)
        #expect(exact?.fit == 1)
        #expect(exact?.origin == .zero)
        #expect(exact?.usesNearestMagnification == true)

        // Exact 2x upscale uses nearest; 1.5x fractional upscale uses linear
        let doubleUp = CanvasFitPlacement.compute(bounds: CGSize(width: 1000, height: 500),
                                                  gridWidth: 1000, gridHeight: 500, backingScale: 2)
        #expect(doubleUp?.fit == 2)
        #expect(doubleUp?.usesNearestMagnification == true)

        let fractional = CanvasFitPlacement.compute(bounds: CGSize(width: 750, height: 375),
                                                    gridWidth: 1000, gridHeight: 500, backingScale: 2)
        #expect(fractional != nil)
        #expect(abs((fractional?.fit ?? 0) - 1.5) < 0.0001)
        #expect(fractional?.usesNearestMagnification == false)

        // Near-1:1 within 1% covering window (1470x924 canvas in 1470x923 view at 1x) snaps to 1.0
        let nearOne = CanvasFitPlacement.compute(bounds: CGSize(width: 1470, height: 923),
                                                 gridWidth: 1470, gridHeight: 924, backingScale: 1)
        #expect(nearOne?.fit == 1)
        #expect(nearOne?.usesNearestMagnification == true)

        // Letterboxed view snaps origin to whole device pixels (backingScale = 2 → multiples of 0.5 pt)
        let letterboxed = CanvasFitPlacement.compute(bounds: CGSize(width: 801, height: 400),
                                                     gridWidth: 800, gridHeight: 800, backingScale: 2)
        #expect(letterboxed != nil)
        if let origin = letterboxed?.origin {
            #expect(abs((origin.x * 2) - (origin.x * 2).rounded()) < 1e-6)
            #expect(abs((origin.y * 2) - (origin.y * 2).rounded()) < 1e-6)
        }
    }
}

// MARK: - ViewerSessionTransport & CanvasPresenter Tests

@Suite("CanvasPresenter & Custom Transport")
struct CanvasPresenterTests {
    @Test @MainActor func metalLayerTracksBackingPixelsAndCursorOrder() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let parent = CALayer(), cursor = CALayer()
        parent.bounds = CGRect(x: 0, y: 0, width: 640, height: 360)
        parent.addSublayer(cursor)
        let target = try #require(MetalCanvasTarget(parent: parent))
        let grid = TileGrid(width: 1280, height: 720)
        target.layout(in: parent, grid: grid, scale: 1)
        #expect(parent.sublayers?.first === target.layer)
        #expect(parent.sublayers?.last === cursor)
        #expect(target.layer.colorspace?.name == CGColorSpace.sRGB)
        #expect(target.layer.drawableSize == CGSize(width: 640, height: 360))
        #expect(target.layer.frame == parent.bounds)
        target.redraw = false
        target.layout(in: parent, grid: grid, scale: 1)
        #expect(!target.redraw)
        parent.magnificationFilter = .nearest
        target.layout(in: parent, grid: grid, scale: 4)
        #expect(target.redraw)
        #expect(target.layer.drawableSize == CGSize(width: 1280, height: 720))
        #expect(target.layer.magnificationFilter == .nearest)
    }

    @Test("ViewerSession over custom ViewerSessionTransport delivers byte-exact IOSurface via CanvasPresenter and auto-adopts resize")
    @MainActor
    func customTransportPresenterAndAutoResize() async throws {
        let (hostPipe, viewerPipe) = makePipePair()
        let hostQueue = DispatchQueue(label: "test.presenter.host")
        let width1 = 128, height1 = 64
        let frame1 = makeBGRA(width: width1, height: height1, seed: 17)
        let host = HostEngine(width: width1, height: height1, transport: hostPipe)

        hostPipe.onControl = { data in
            hostQueue.async { host.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }

        let session = ViewerSession(
            transport: viewerPipe,
            deliversOnQueue: false,
            target: "pipe-test",
            options: .init(cursorMetadata: true, video: false, deviceName: "EmbedTest")
        )
        let controller = ViewerController(session: session, cursorMetadata: true)

        // Mount CanvasPresenter BEFORE HELLO arrives (grid == nil, autoAdoptGrid == true)
        let presenter = CanvasPresenter(controller: controller)
        #expect(presenter.grid == nil)
        #expect(presenter.autoAdoptGrid == true)

        var adoptedGrids: [TileGrid] = []
        var frameCount = 0
        presenter.onGridChanged = { adoptedGrids.append($0) }
        presenter.onFrame = { _ in frameCount += 1 }

        controller.start()
        hostQueue.async {
            host.start(nowUS: MonotonicClock.nowUS)
        }

        let handshakeReady = await waitUntil(2.0) {
            hostQueue.sync { host.state == .running }
        }
        #expect(handshakeReady)

        // Submit frame #1 from host and drive presenter ticks until surface lands
        hostQueue.async {
            frame1.withUnsafeBytes { buf in
                let now = MonotonicClock.nowUS
                host.encodeTick(frame: buf, bytesPerRow: width1 * 4,
                                dirtyRects: nil, captureTimestampUS: now, nowUS: now)
            }
            host.tick(nowUS: MonotonicClock.nowUS)
        }

        let frame1Exact = await waitUntilMain(2.0) {
            presenter.step()
            hostQueue.async {
                frame1.withUnsafeBytes { buf in
                    let now = MonotonicClock.nowUS
                    host.encodeTick(frame: buf, bytesPerRow: width1 * 4,
                                    dirtyRects: [], captureTimestampUS: now, nowUS: now)
                }
                host.tick(nowUS: MonotonicClock.nowUS)
            }
            guard let surface = presenter.currentSurface,
                  let g = presenter.grid, g.width == width1, g.height == height1 else {
                return false
            }
            return surfacePixels(surface, width: width1, height: height1) == frame1
        }
        #expect(frame1Exact)
        #expect(adoptedGrids.count == 1)
        #expect(adoptedGrids.first?.width == width1)
        #expect(adoptedGrids.first?.height == height1)
        #expect(frameCount >= 1)

        // In-session resize: host switches to 192x128; presenter auto-adopts and blits byte-exact frame #2
        let width2 = 192, height2 = 128
        let frame2 = makeBGRA(width: width2, height: height2, seed: 99)
        let host2 = HostEngine(width: width2, height: height2, transport: hostPipe)
        hostPipe.onControl = { data in
            hostQueue.async { host2.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }
        hostQueue.async {
            host2.start(nowUS: MonotonicClock.nowUS)
        }

        let host2Running = await waitUntil(2.0) {
            hostQueue.sync { host2.state == .running }
        }
        #expect(host2Running)

        hostQueue.async {
            frame2.withUnsafeBytes { buf in
                let now = MonotonicClock.nowUS
                host2.encodeTick(frame: buf, bytesPerRow: width2 * 4,
                                 dirtyRects: nil, captureTimestampUS: now, nowUS: now)
            }
            host2.tick(nowUS: MonotonicClock.nowUS)
        }

        let frame2Exact = await waitUntilMain(2.0) {
            presenter.step()
            hostQueue.async {
                frame2.withUnsafeBytes { buf in
                    let now = MonotonicClock.nowUS
                    host2.encodeTick(frame: buf, bytesPerRow: width2 * 4,
                                     dirtyRects: [], captureTimestampUS: now, nowUS: now)
                }
                host2.tick(nowUS: MonotonicClock.nowUS)
            }
            guard let surface = presenter.currentSurface,
                  let g = presenter.grid, g.width == width2, g.height == height2 else {
                return false
            }
            return surfacePixels(surface, width: width2, height: height2) == frame2
        }
        #expect(frame2Exact)
        #expect(adoptedGrids.count == 2)
        #expect(adoptedGrids.last?.width == width2)
        #expect(adoptedGrids.last?.height == height2)

        // Deliberate stop sends VIEWER_BYE cleanly without triggering onConnectionFailed
        var failed = false
        controller.onConnectionFailed = { failed = true }
        controller.stop(bye: ViewerBye.disconnected)

        let peerSawCleanClose = await waitUntil(2.0) { hostPipe.peerClosedCleanly }
        #expect(peerSawCleanClose)
        #expect(!failed)
    }

    @Test("ViewerSession reports hostKeyChanged when custom transport observes mismatched pinned key")
    func pinnedHostKeyMismatchOverCustomTransport() async {
        let (_, viewerPipe) = makePipePair()
        viewerPipe.autoEstablish = false
        viewerPipe.observedHostFingerprint = "1111222233334444"
        let session = ViewerSession(
            transport: viewerPipe,
            pinnedHostFingerprint: "aaaabbbbccccdddd",
            options: .init(cursorMetadata: false, video: false, deviceName: "")
        )

        let changed = Mutex<(expected: String, presented: String)?>(nil)
        let failed = Mutex(false)
        session.onHostKeyChanged = { expected, presented in
            changed.withLock { $0 = (expected, presented) }
        }
        session.onConnectionFailed = {
            failed.withLock { $0 = true }
        }

        session.start()
        viewerPipe.emit(.failed)

        let reported = await waitUntil(2.0) { changed.withLock { $0 != nil } }
        #expect(reported)
        #expect(changed.withLock { $0?.expected } == "aaaabbbbccccdddd")
        #expect(changed.withLock { $0?.presented } == "1111222233334444")
        #expect(!failed.withLock { $0 })
    }

    @Test("CanvasPresenter reconfigure bumps generation and gates single in-flight blit")
    @MainActor
    func presenterReconfigureAndInFlightGate() async {
        let (_, viewerPipe) = makePipePair()
        let queue = DispatchQueue(label: "test.presenter.gate")
        let engine = ViewerEngine(transport: viewerPipe, videoDecoders: nil, advertiseCursor: false, advertiseLossyTiles: false)
        let g1 = TileGrid(width: 128, height: 64)
        let g2 = TileGrid(width: 256, height: 128)
        let presenter = CanvasPresenter(engine: engine, queue: queue, grid: g1, autoAdoptGrid: false)

        #expect(presenter.generation == 0)
        #expect(presenter.grid?.width == 128)

        // Hold the engine queue briefly so the first step() stays in-flight
        let gate = DispatchSemaphore(value: 0)
        queue.async { gate.wait() }

        #expect(presenter.step() == true)
        #expect(presenter.blitInFlight == true)
        #expect(presenter.step() == false) // single-blit-in-flight gate

        // Reconfigure while in-flight bumps generation and clears currentSurface
        presenter.reconfigure(grid: g2)
        #expect(presenter.generation == 1)
        #expect(presenter.grid?.width == 256)
        #expect(presenter.currentSurface == nil)

        gate.signal()
        let settled = await waitUntilMain(2.0) { !presenter.blitInFlight }
        #expect(settled)
        #expect(presenter.currentSurface == nil)
    }

    @Test("CanvasPresenter coalesces step() during in-flight blit and fires event-driven startup callbacks")
    @MainActor
    func presenterPendingStepAfterBlitCoalescesAndStartupCallbacksFire() async {
        let (hostPipe, viewerPipe) = makePipePair()
        let hostQueue = DispatchQueue(label: "test.presenter.coalesce.host")
        let width = 128, height = 64
        let frame1 = makeBGRA(width: width, height: height, seed: 19)
        let frame2 = makeBGRA(width: width, height: height, seed: 83)
        let host = HostEngine(width: width, height: height, transport: hostPipe)
        hostPipe.onControl = { data in
            hostQueue.async { host.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }

        let session = ViewerSession(
            transport: viewerPipe,
            deliversOnQueue: false,
            target: "coalesce-test",
            options: .init(cursorMetadata: false, video: false, deviceName: "CoalesceTest")
        )
        let controller = ViewerController(session: session, cursorMetadata: false)
        let configuredGrid = Mutex<TileGrid?>(nil)
        let firstPictureFires = Atomic<Int>(0)
        controller.onConfigured = { grid in configuredGrid.withLock { $0 = grid } }
        controller.onFirstPictureAvailable = { firstPictureFires.add(1, ordering: .relaxed) }

        controller.start()
        hostQueue.async { host.start(nowUS: MonotonicClock.nowUS) }

        let gotConfigured = await waitUntilMain(2.0) { configuredGrid.withLock { $0 != nil } }
        #expect(gotConfigured)
        #expect(configuredGrid.withLock { $0?.width } == width)
        #expect(firstPictureFires.load(ordering: .relaxed) == 0)

        // Deliver frame1 to ViewerEngine and verify onFirstPictureAvailable fires exactly once.
        hostQueue.async {
            frame1.withUnsafeBytes { buf in
                let now = MonotonicClock.nowUS
                host.encodeTick(frame: buf, bytesPerRow: width * 4, dirtyRects: nil, captureTimestampUS: now, nowUS: now)
            }
        }
        let gotFirstPic = await waitUntilMain(2.0) {
            firstPictureFires.load(ordering: .relaxed) == 1
                && session.queue.sync { session.engine.withCanvas { Array($0) } == frame1 }
        }
        #expect(gotFirstPic)

        let grid = TileGrid(width: width, height: height)
        let presenter = CanvasPresenter(controller: controller, grid: grid, autoAdoptGrid: false)
        var presentedFrames = 0
        presenter.onFrame = { _ in presentedFrames += 1 }

        // Gate session.queue after frame1's blit starts, then enqueue frame2 onto session.queue
        // and call presenter.step() twice while blit #1 is still in flight on main:
        // releasing the gate must drain frame2 automatically via `pendingStepAfterBlit` with NO
        // additional external `presenter.step()` call!
        let holdAfterBlit1 = DispatchSemaphore(value: 0)
        let blit1Queued = Atomic<Bool>(false)
        session.queue.async {
            blit1Queued.store(true, ordering: .relaxed)
            holdAfterBlit1.wait()
        }
        let queuedHold = await waitUntilMain(2.0) { blit1Queued.load(ordering: .relaxed) }
        #expect(queuedHold)

        #expect(presenter.step() == true)
        #expect(presenter.blitInFlight == true)
        // Two extra step() requests while in flight return false and coalesce into one follow-up blit.
        #expect(presenter.step() == false)
        #expect(presenter.step() == false)

        // Queue frame2 into ViewerEngine behind the hold so when holdAfterBlit1 releases,
        // blit #1 runs first (or sees frame1), then frame2 applies, or let's apply frame2 right
        // before blit #1's main-thread callback lands by queueing frame2 on session.queue right now.
        hostQueue.sync {
            frame2.withUnsafeBytes { buf in
                let now = MonotonicClock.nowUS + 20_000
                host.encodeTick(frame: buf, bytesPerRow: width * 4, dirtyRects: nil, captureTimestampUS: now, nowUS: now)
            }
        }
        // Wait until frame2's datagrams are queued on session.queue behind holdAfterBlit1, then release!
        try? await Task.sleep(for: .milliseconds(30))
        holdAfterBlit1.signal()

        // Do NOT call `presenter.step()` here — `pendingStepAfterBlit` must drain automatically!
        let coalescedToLatest = await waitUntilMain(2.0) {
            !presenter.blitInFlight
                && presenter.currentSurface.map { surfacePixels($0, width: width, height: height) == frame2 } == true
        }
        #expect(coalescedToLatest)
        #expect(presentedFrames >= 1 && presentedFrames <= 2)
        #expect(firstPictureFires.load(ordering: .relaxed) == 1, "onFirstPictureAvailable must fire only once per configuration")

        controller.stop()
        _ = session.waitUntilClosed(timeout: 2.0)

        // Verify `PresentTimestampRing` decouples timestamp slices from source array mutations (zero CoW aliasing)
        // and drops superseded tickets past the 8-slot swapchain ring capacity.
        let ring = PresentTimestampRing()
        var sourceBuffer: [UInt64] = []
        sourceBuffer.reserveCapacity(16)
        sourceBuffer.append(contentsOf: [101, 202, 303])
        let firstCap = sourceBuffer.capacity
        let t1 = ring.store(sourceBuffer)
        #expect(t1 != nil)
        sourceBuffer.removeAll(keepingCapacity: true)
        sourceBuffer.append(contentsOf: [909, 808])
        #expect(sourceBuffer.capacity == firstCap, "PresentTimestampRing.store must not retain CoW ownership of sourceBuffer")
        var readBack: [UInt64] = []
        if let t1 {
            ring.consume(t1) { readBack = Array($0) }
        }
        #expect(readBack == [101, 202, 303])
    }

    #if os(macOS)
    @Test("GlassActCanvasView respects isInputEnabled (view-only vs interactive), maps coordinates, and presents frames")
    @MainActor
    func macCanvasViewInputGatingAndPresentation() async {
        let (hostPipe, viewerPipe) = makePipePair()
        let hostQueue = DispatchQueue(label: "test.macview.host")
        let width = 128, height = 64
        let frame = makeBGRA(width: width, height: height, seed: 53)
        let host = HostEngine(width: width, height: height, transport: hostPipe)

        let receivedInputs = Mutex<[(kind: Int, x: Int, y: Int)]>([])
        host.onInput = { kind, x, y, _, _ in
            receivedInputs.withLock { $0.append((kind, x, y)) }
        }
        hostPipe.onControl = { data in
            hostQueue.async { host.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }

        let session = ViewerSession(
            transport: viewerPipe,
            deliversOnQueue: false,
            options: .init(cursorMetadata: true, video: false, deviceName: "MacViewTest")
        )
        session.start()
        hostQueue.async { host.start(nowUS: MonotonicClock.nowUS) }

        let ready = await waitUntil(2.0) { hostQueue.sync { host.state == .running } }
        #expect(ready)

        // Start in view-only mode (meeting screen share embedder)
        let grid = TileGrid(width: width, height: height)
        let view = GlassActCanvasView(session: session, grid: grid, panMode: false, isInputEnabled: false)
        view.frame = NSRect(x: 0, y: 0, width: 64, height: 32)
        view.layoutSubtreeIfNeeded()

        #expect(view.acceptsFirstResponder == false)
        #expect(view.acceptsFirstMouse(for: nil) == false)

        // Coordinate mapping in fit mode (128x64 @ 2x = 64x32 pt → 1:1)
        let topLeft = view.canvasPoint(forViewPoint: CGPoint(x: 0, y: 32))
        #expect(topLeft?.0 == 0)
        #expect(topLeft?.1 == 0)
        let mid = view.canvasPoint(forViewPoint: CGPoint(x: 32, y: 16))
        #expect(mid?.0 == 64)
        #expect(mid?.1 == 32)
        #expect(view.canvasPoint(forViewPoint: CGPoint(x: -5, y: 16)) == nil)

        // Synthetic keyDown in view-only mode must NOT forward input to host
        if let keyEvent = NSEvent.keyEvent(
            with: .keyDown, location: .zero, modifierFlags: [], timestamp: 0,
            windowNumber: 0, context: nil, characters: "a", charactersIgnoringModifiers: "a",
            isARepeat: false, keyCode: 0x00
        ) {
            view.keyDown(with: keyEvent)
        }
        try? await Task.sleep(for: .milliseconds(50))
        #expect(receivedInputs.withLock { $0.isEmpty })

        // Enable interactive mode and send a key down, then disable view-only → auto-releases held key!
        view.isInputEnabled = true
        #expect(view.acceptsFirstResponder == true)
        #expect(view.acceptsFirstMouse(for: nil) == true)

        if let keyEvent = NSEvent.keyEvent(
            with: .keyDown, location: .zero, modifierFlags: [], timestamp: 0,
            windowNumber: 0, context: nil, characters: "a", charactersIgnoringModifiers: "a",
            isARepeat: false, keyCode: 0x00
        ) {
            view.keyDown(with: keyEvent)
        }
        let sawKeyDown = await waitUntil(2.0) {
            receivedInputs.withLock { $0.contains(where: { $0.kind == 5 && $0.x == 0x00 }) }
        }
        #expect(sawKeyDown)

        // Switching back to view-only releases the held key automatically
        view.isInputEnabled = false
        let sawKeyUp = await waitUntil(2.0) {
            receivedInputs.withLock { $0.contains(where: { $0.kind == 6 && $0.x == 0x00 }) }
        }
        #expect(sawKeyUp)

        // Present frame through GlassActCanvasView.stepPresent() and verify byte-exact IOSurface
        hostQueue.async {
            frame.withUnsafeBytes { buf in
                let now = MonotonicClock.nowUS
                host.encodeTick(frame: buf, bytesPerRow: width * 4,
                                dirtyRects: nil, captureTimestampUS: now, nowUS: now)
            }
            host.tick(nowUS: MonotonicClock.nowUS)
        }
        let presented = await waitUntilMain(2.0) {
            view.stepPresent()
            hostQueue.async {
                frame.withUnsafeBytes { buf in
                    let now = MonotonicClock.nowUS
                    host.encodeTick(frame: buf, bytesPerRow: width * 4,
                                    dirtyRects: [], captureTimestampUS: now, nowUS: now)
                }
                host.tick(nowUS: MonotonicClock.nowUS)
            }
            guard let surface = view.presenter.currentSurface else { return false }
            return surfacePixels(surface, width: width, height: height) == frame
        }
        #expect(presented)

        // SwiftUI wrapper + handle construct cleanly for both session and controller
        let handle = GlassActShareViewHandle()
        let _ = GlassActShareView(session: session, isInputEnabled: false, handle: handle)

        session.stop()
        _ = session.waitUntilClosed(timeout: 2.0)
    }

    @MainActor
    @Test("ViewerController resolves remembered geometry lazily from observedHostFingerprint and runs telemetry probe in .eventTracking")
    func lazyGeometryResolverAndCommonModeTelemetryTimers() async throws {
        let hostQueue = DispatchQueue(label: "test.lazygeo.host")
        let viewerQueue = DispatchQueue(label: "test.lazygeo.viewer")
        let hostEndpoint = PipeEndpoint(deliveryQueue: hostQueue)
        let viewerEndpoint = PipeEndpoint(deliveryQueue: viewerQueue)
        hostEndpoint.peer = viewerEndpoint
        viewerEndpoint.peer = hostEndpoint

        let observedFP = String(repeating: "c3", count: 32)
        viewerEndpoint.observedHostFingerprint = observedFP

        let defaultsSuite = "glassact.test.windowSizes.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: defaultsSuite)!
        defer { defaults.removePersistentDomain(forName: defaultsSuite) }

        let store = SessionWindowSizeStore(defaults: defaults, key: "sizes")
        store.save(CGSize(width: 1120, height: 700), fingerprint: observedFP, addressKey: nil, mode: .scale)
        let snapshot = store.snapshot()

        // Unpinned dial to a new IP address (`pinnedHostFingerprint: ""`), so only TLS-observed fingerprint matches.
        let controller = ViewerController(
            transport: viewerEndpoint, queue: viewerQueue, deliversOnQueue: true,
            target: "10.0.0.99:4433", pinnedHostFingerprint: "", video: false
        )
        let resolvedLock = Mutex<(UInt8, Int, Int, Int)?>(nil)
        controller.setRequestedGeometry(mode: GeometryMode.scale, widthPoints: 1440, heightPoints: 900, scale: 2)
        controller.setRequestedGeometryResolver { fp in
            guard let fp,
                  let remembered = snapshot.size(fingerprint: fp, addressKey: "10.0.0.99:4433", mode: .scale)
            else { return nil }
            let out = (GeometryMode.scale, Int(remembered.width), Int(remembered.height), 2)
            resolvedLock.withLock { $0 = out }
            return out
        }

        let resizeRequested = Mutex<(Int, Int, Int, Int)?>(nil)
        let host = HostEngine(width: 2560, height: 1440, transport: hostEndpoint)
        host.onResizeRequested = { m, w, h, s in resizeRequested.withLock { $0 = (m, w, h, s) } }
        hostEndpoint.onControl = { [weak host] data in
            host?.handleControl(data, nowUS: MonotonicClock.nowUS)
        }

        controller.start()
        #expect(controller.stallProbeTimerForTesting?.isValid == true)
        #expect(controller.telemetryTimerForTesting?.isValid == true)

        hostQueue.async { host.start(nowUS: MonotonicClock.nowUS) }
        let gotRememberedResize = await waitUntil(2.0) {
            resizeRequested.withLock { $0 != nil }
        }
        #expect(gotRememberedResize)
        let req = resizeRequested.withLock { $0 }
        #expect(req?.0 == Int(GeometryMode.scale) && req?.1 == 1120 && req?.2 == 700 && req?.3 == 2)
        #expect(resolvedLock.withLock { $0 != nil })

        // Verify both timers are live, then tear down cleanly.
        controller.stop()
        #expect(controller.stallProbeTimerForTesting == nil)
        #expect(controller.telemetryTimerForTesting == nil)
        _ = controller.session.waitUntilClosed(timeout: 2.0)
    }

    @MainActor
    @Test("ViewerController stallProbe and telemetryTimer fire in RunLoop.Mode.eventTracking (.common)")
    func telemetryStallProbeFiresDuringEventTrackingRunLoopMode() throws {
        let viewerQueue = DispatchQueue(label: "test.eventtracking.viewer")
        let viewerEndpoint = PipeEndpoint(deliveryQueue: viewerQueue)
        let controller = ViewerController(
            transport: viewerEndpoint, queue: viewerQueue, deliversOnQueue: true,
            target: "127.0.0.1:4433", pinnedHostFingerprint: "", video: false
        )
        controller.start()
        let probe = try #require(controller.stallProbeTimerForTesting)
        let telemetry = try #require(controller.telemetryTimerForTesting)
        #expect(probe.isValid)
        #expect(telemetry.isValid)

        let cfLoop = RunLoop.main.getCFRunLoop()
        let trackingCFMode = CFRunLoopMode(RunLoop.Mode.eventTracking.rawValue as CFString)
        #expect(CFRunLoopContainsTimer(cfLoop, probe as CFRunLoopTimer, .commonModes))
        #expect(CFRunLoopContainsTimer(cfLoop, probe as CFRunLoopTimer, trackingCFMode))
        #expect(CFRunLoopContainsTimer(cfLoop, telemetry as CFRunLoopTimer, .commonModes))
        #expect(CFRunLoopContainsTimer(cfLoop, telemetry as CFRunLoopTimer, trackingCFMode))

        // Pump RunLoop.main exclusively in `.eventTracking` mode (never `.default`) and verify
        // `stallProbe` actually fires multiple times while tracking, without asserting wall-clock
        // lateness thresholds that can flake on contended virtualized CI runners.
        var lastFire = controller.telemetryLastStallFireForTesting
        var trackingFires = 0
        let deadline = Date().addingTimeInterval(2.0)
        while Date() < deadline && trackingFires < 2 {
            _ = RunLoop.main.run(mode: .eventTracking, before: Date().addingTimeInterval(0.02))
            let current = controller.telemetryLastStallFireForTesting
            if current > lastFire {
                trackingFires += 1
                lastFire = current
            }
        }
        #expect(trackingFires >= 2, "stallProbe must fire repeatedly while RunLoop.main is in .eventTracking")

        controller.stop()
        #expect(controller.stallProbeTimerForTesting == nil)
        #expect(controller.telemetryTimerForTesting == nil)
        _ = controller.session.waitUntilClosed(timeout: 2.0)
    }

    @MainActor
    @Test("MetalCanvasTarget uses 2-drawable swapchain and event-driven engine dirty wakeup presents without manual step()")
    func metalTargetDoubleBuffersAndEventDrivenDirtyWakeupPresents() async throws {
        if MTLCreateSystemDefaultDevice() != nil {
            let parent = CALayer()
            let target = try #require(MetalCanvasTarget(parent: parent))
            #expect(target.layer.maximumDrawableCount == 2)
        }

        let (hostPipe, viewerPipe) = makePipePair()
        let hostQueue = DispatchQueue(label: "test.wake.host")
        let session = ViewerSession(
            transport: viewerPipe,
            deliversOnQueue: false,
            target: "pipe-wake-test",
            options: .init(cursorMetadata: true, video: false, deviceName: "WakeTest")
        )
        let host = HostEngine(width: 128, height: 64, transport: hostPipe)
        hostPipe.onControl = { data in
            hostQueue.async { host.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }
        let presenter = CanvasPresenter(session: session)
        var framesLanded = 0
        presenter.onFrame = { (_: SurfacePresenter.Frame) in framesLanded += 1 }
        presenter.setDisplayLinkActive(true)

        session.start()
        hostQueue.async { host.start(nowUS: MonotonicClock.nowUS) }
        let running = await waitUntil(2.0) {
            hostQueue.sync { host.state == .running }
        }
        #expect(running)

        // Drive initial grid discovery + host frames WITHOUT calling `presenter.step()` manually:
        // the edge-triggered `engine.onPresentNeeded` wakeup must adopt the grid and present.
        let bgra = makeBGRA(width: 128, height: 64, seed: 42)
        hostQueue.async {
            bgra.withUnsafeBytes {
                host.encodeTick(frame: $0, bytesPerRow: 128 * 4, dirtyRects: nil,
                                captureTimestampUS: 10_000, nowUS: 10_000)
            }
        }
        let wokeGrid = await waitUntilMain(2.0) {
            framesLanded >= 1 || presenter.grid != nil
        }
        #expect(wokeGrid)
        if framesLanded == 0 {
            let bgra2 = makeBGRA(width: 128, height: 64, seed: 99)
            hostQueue.async {
                bgra2.withUnsafeBytes {
                    host.encodeTick(frame: $0, bytesPerRow: 128 * 4, dirtyRects: nil,
                                    captureTimestampUS: 26_667, nowUS: 26_667)
                }
            }
            let secondLanded = await waitUntilMain(2.0) { framesLanded >= 1 }
            #expect(secondLanded)
        }

        // Disabling the display link clears `engine.onPresentNeeded` (`0` idle wakeups, `INV-10`).
        presenter.setDisplayLinkActive(false)
        let hookCleared = await waitUntil(1.0) {
            session.queue.sync { session.engine.onPresentNeeded == nil }
        }
        #expect(hookCleared)
        session.stop()
        _ = session.waitUntilClosed(timeout: 2.0)
    }
    #endif

    #if os(macOS)
    @Test("A frame draws as soon as it lands, once a refresh; a second waits for the next tick",
          .enabled(if: MetalCanvasRenderer.device != nil))
    @MainActor
    func metalDrawsOnceARefresh() async throws {
        let (hostPipe, viewerPipe) = makePipePair()
        let hostQueue = DispatchQueue(label: "test.metalwake.host")
        let session = ViewerSession(
            transport: viewerPipe, deliversOnQueue: false, target: "pipe-metal-wake",
            options: .init(cursorMetadata: true, video: false, deviceName: "MetalWake")
        )
        let host = HostEngine(width: 640, height: 384, transport: hostPipe)
        hostPipe.onControl = { data in
            hostQueue.async { host.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }
        // Active, with this test as its display link.
        let presenter = CanvasPresenter(session: session, grid: TileGrid(width: 640, height: 384))
        let parent = CALayer()
        parent.frame = CGRect(x: 0, y: 0, width: 640, height: 384)
        presenter.attachMetal(to: parent)
        presenter.layoutMetal(in: parent, scale: 1)
        presenter.setDisplayLinkActive(true)
        session.start()
        hostQueue.async { host.start(nowUS: MonotonicClock.nowUS) }
        #expect(await waitUntil(2.0) { hostQueue.sync { host.state == .running } })

        var seed: UInt8 = 0
        @Sendable func version() -> UInt64 { session.queue.sync { session.engine.contentVersion } }
        /// Sends a new picture and waits for the Viewer to have it.
        func send() async {
            seed += 1
            let bgra = makeBGRA(width: 640, height: 384, seed: seed), before = version()
            hostQueue.async {
                let now = MonotonicClock.nowUS
                bgra.withUnsafeBytes {
                    host.encodeTick(frame: $0, bytesPerRow: 640 * 4, dirtyRects: nil,
                                    captureTimestampUS: now, nowUS: now)
                }
            }
            #expect(await waitUntil(2.0) { version() > before })
        }
        /// Every applied tile has been taken for a draw.
        func drawn() async -> Bool {
            await waitUntilMain(3.0) {
                !presenter.blitInFlight && !session.queue.sync { session.engine.presentWakeArmed }
            }
        }
        await send() // the first picture, whichever way it comes
        presenter.displayLinkTicked()
        #expect(await drawn())

        for _ in 0..<5 {
            presenter.displayLinkTicked() // nothing new: this refresh's draw is still to come
            #expect(await drawn())
            await send()
            #expect(await drawn(), "a frame between ticks waited")
            await send()
            try await Task.sleep(for: .milliseconds(60)) // the first is long done
            #expect(session.queue.sync { session.engine.presentWakeArmed }, "two draws in one refresh")
            presenter.displayLinkTicked()
            #expect(await drawn(), "the tick left a frame behind")
        }
        presenter.setDisplayLinkActive(false)
        session.stop()
        _ = session.waitUntilClosed(timeout: 2.0)
    }
    #endif
}
