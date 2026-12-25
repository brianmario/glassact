// present — the Viewer's real canvas view on the real display (§5): a small host in this process
// changes part of its picture at --fps, and each change is timed from its capture to the refresh
// that shows it (the drawable's presentedTime). The codec, network and decoder are left out, so
// what's measured is when CanvasPresenter draws and what the window server adds.
// Opens a window without taking the keyboard. A locked screen shows nothing, so it can't be timed.
import AppKit
import GlassActCore
import GlassActSession
import GlassActSync
import GlassActTransport
import GlassActWire

let presentCommand = Command(
    name: "present",
    summary: "frame arrival → glass through the Viewer's canvas view, in a window on this Mac's display (unlocked)",
    flags: [
        .int("fps", "<n>", 1...240, "changes a second (default 60)"),
        .int("jitter", "<ms>", 0...50, "each change up to this much late, at random (default 5; seed 1)"),
        .int("seconds", "<n>", 1...60, "how long (default 4)"),
        .int("width", "<px>", 640...8192, "canvas width (default 3528)"),
        .int("height", "<px>", 256...8192, "canvas height (default 2142)"),
    ],
    run: { opts in try MainActor.assumeIsolated { try runPresent(opts) } }
)

/// An in-process link that delivers at once, in order.
private final class DirectLink: ViewerSessionTransport, @unchecked Sendable {
    private struct Hooks {
        var control: (Data) -> Void = { _ in }, datagram: (Data) -> Void = { _ in }
        var video: (Data) -> Void = { _ in }, reset: () -> Void = {}
        var state: (TransportState) -> Void = { _ in }
    }
    private let hooks = Mutex(Hooks())
    private let queue: DispatchQueue
    weak var peer: DirectLink?
    init(queue: DispatchQueue) { self.queue = queue }

    var onControl: (Data) -> Void { get { hooks.withLock { $0.control } } set { hooks.withLock { $0.control = newValue } } }
    var onDatagram: (Data) -> Void { get { hooks.withLock { $0.datagram } } set { hooks.withLock { $0.datagram = newValue } } }
    var onVideo: (Data) -> Void { get { hooks.withLock { $0.video } } set { hooks.withLock { $0.video = newValue } } }
    var onVideoReset: () -> Void { get { hooks.withLock { $0.reset } } set { hooks.withLock { $0.reset = newValue } } }
    var onState: (TransportState) -> Void { get { hooks.withLock { $0.state } } set { hooks.withLock { $0.state = newValue } } }
    var maxDatagramSize: Int { 1452 }
    var videoBacklogBytes: Int { 0 }
    func start() { queue.async { self.onState(.ready) } }
    func cancel() {}
    func close(after last: Data, grace: TimeInterval) {}
    func sendControl(_ data: Data) { queue.async { [peer] in peer?.onControl(data) } }
    func sendDatagram(_ data: Data) { queue.async { [peer] in peer?.onDatagram(data) } }
    func sendVideo(_ data: Data) { queue.async { [peer] in peer?.onVideo(data) } }
}

@MainActor
private func runPresent(_ opts: Options) throws {
    let fps = opts.int("fps", 60), jitterMS = opts.int("jitter", 5), seconds = opts.int("seconds", 4)
    let width = opts.int("width", 3528), height = opts.int("height", 2142)
    let app = NSApplication.shared
    app.setActivationPolicy(.accessory)
    guard let screen = NSScreen.main else { throw BenchError("no display") }

    let wire = DispatchQueue(label: "bench.present.wire", qos: .userInteractive)
    let hostQueue = DispatchQueue(label: "bench.present.host", qos: .userInteractive)
    let hostEnd = DirectLink(queue: wire), viewerEnd = DirectLink(queue: wire)
    hostEnd.peer = viewerEnd
    viewerEnd.peer = hostEnd
    let controller = ViewerController(transport: viewerEnd, video: false, deviceName: "bench")
    let host = HostEngine(width: width, height: height, transport: hostEnd)
    hostEnd.onControl = { data in hostQueue.async { host.handleControl(data, nowUS: MonotonicClock.nowUS) } }

    var shown: [(captureUS: UInt64, presentedUS: UInt64)] = []
    controller.onPresentedCaptures = { captures, presentedUS in
        if let newest = captures.max(), newest != shown.last?.captureUS { shown.append((newest, presentedUS)) }
    }
    let view = GlassActCanvasView(controller: controller, grid: TileGrid(width: width, height: height))
    let size = NSSize(width: CGFloat(width) / screen.backingScaleFactor, height: CGFloat(height) / screen.backingScaleFactor)
    let window = NSWindow(contentRect: NSRect(origin: NSPoint(x: 80, y: 80), size: size),
                          styleMask: [.titled], backing: .buffered, defer: false)
    window.isReleasedWhenClosed = false
    window.title = "glassact-bench present"
    window.contentView = view
    window.orderFrontRegardless()
    view.startPresenting()
    controller.start()
    hostQueue.async { host.start(nowUS: MonotonicClock.nowUS) }

    let pixels = UnsafeMutableRawBufferPointer.allocate(byteCount: width * height * 4, alignment: 64)
    defer { pixels.deallocate() }
    memset(pixels.baseAddress!, 0x50, pixels.count)
    nonisolated(unsafe) let frame = pixels
    // A 512×256 patch steps through close greys: one datagram's worth, and nothing flashes.
    @Sendable func change(_ i: Int, whole: Bool = false) {
        hostQueue.async {
            for y in 512..<min(768, height) {
                memset(frame.baseAddress! + (y * width + 64) * 4, Int32(0x50 + i % 16), 512 * 4)
            }
            let now = MonotonicClock.nowUS
            host.encodeTick(frame: UnsafeRawBufferPointer(frame), bytesPerRow: width * 4,
                            dirtyRects: whole ? nil : [DirtyRect(x: 64, y: 512, width: 512, height: 256)],
                            captureTimestampUS: now, nowUS: now)
        }
    }
    func run(_ s: Double) { RunLoop.main.run(until: Date(timeIntervalSinceNow: s)) }
    run(0.5)
    change(0, whole: true)
    run(1.0)
    guard hostQueue.sync(execute: { host.state == HostEngine.EngineState.running }) else { throw BenchError("the session didn't start") }
    shown.removeAll()

    // The host's clock runs 0.3 % off ours, as real ones drift, so changes walk through the refresh.
    srand48(1)
    let count = fps * seconds, period = 1 / (Double(fps) * 0.997), start = CACurrentMediaTime() + 0.05
    for i in 1...count {
        let late = jitterMS == 0 ? 0 : drand48() * Double(jitterMS) / 1000
        let timer = Timer(fire: Date(timeIntervalSinceNow: start + Double(i) * period + late - CACurrentMediaTime()),
                          interval: 0, repeats: false) { _ in change(i) }
        timer.tolerance = 0
        RunLoop.main.add(timer, forMode: .common)
    }
    run(Double(count) * period + 0.4)
    view.stopPresenting()
    window.orderOut(nil)
    guard shown.count > 10 else { throw BenchError("nothing reached the display: is the screen locked?") }
    let ms = shown.dropFirst(5).map { Double($0.presentedUS - $0.captureUS) / 1000 }.sorted()
    let gaps = zip(shown.dropFirst(), shown).map { Double($0.presentedUS - $1.presentedUS) / 1000 }
    print(String(format: "present %dx%d, %d fps, jitter %d ms: capture → glass p50 %.1f p95 %.1f max %.1f ms, shown %d of %d, longest gap %.0f ms",
                 width, height, fps, jitterMS, ms[ms.count / 2], ms[ms.count * 95 / 100], ms.last!,
                 shown.count, count, gaps.max() ?? 0))
}
