import Foundation
import GlassActCore
import GlassActGSCDecode
import GlassActTransport
import GlassActWire
import Metal

/// replay --present-frames: isolate §5 from encode, networking and display
/// cadence. InProc delivers one whole TLV per send. Keep a bounded prefix
/// of the region stream, then feed the identical bytes to both presenters.
/// For 2-region tandem streams, consecutive frames for disjoint regions
/// (region 0 + region 1) are submitted together so hardware HEVC and AV1
/// decode concurrently before one 2-slot Metal render pass.
/// No datagrams or lossless keyframes in this video-only comparison.
final class ReplayPresentation {
    private let limit: Int
    private var frames = 0
    private var messages: [(data: Data, frame: Bool, region: UInt8)] = []
    private var sawRegions: Set<UInt8> = []
    private var sawGSC4 = false

    init(limit: Int) { self.limit = limit }

    func observe(_ data: Data) {
        guard frames < limit, let type = data.first, type != 0x04 else { return }
        let frame = type == 0x02
        var deframer = VideoDeframer()
        deframer.append(data)
        var region: UInt8 = 0
        if case let .message(msg) = deframer.next() {
            switch msg {
            case let .start(r, _, _, _, _, _, codec, _):
                region = r
                if codec == VideoCodec.gsc4 { sawGSC4 = true }
            case let .frame(r, _, _, _, _, _, _),
                 let .stop(r, _, _),
                 let .reveal(r, _, _):
                region = r
            case .keyframe:
                return
            }
        }
        messages.append((data, frame, region))
        if frame {
            sawRegions.insert(region)
            frames += 1
        }
    }

    /// `everyMS` (--present-every): the native path only, back to back and then on that clock.
    func measure(width: Int, height: Int, colorMode: ColorMode = .sRGB8, everyMS: Double? = nil) throws {
        guard frames > 2 else { throw BenchError("--present-frames needs at least three delivered video frames") }
        let grid = TileGrid(width: width, height: height)
        guard let device = MetalCanvasRenderer.device,
              let renderer = MetalCanvasRenderer(grid: grid, colorMode: colorMode) else {
            throw BenchError("Metal presentation unavailable")
        }
        let targetFormat: MTLPixelFormat = switch colorMode {
        case .sRGB8, .p3_8: .bgra8Unorm
        case .p3_10: .bgr10a2Unorm
        case .p3HDR10: .rgba16Float
        }
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: targetFormat, width: width,
                                                            height: height, mipmapped: false)
        desc.usage = .renderTarget
        desc.storageMode = .private
        guard let target = device.makeTexture(descriptor: desc) else { throw BenchError("no render target") }

        let tandem = sawRegions.count >= 2
        // Group messages into presentation steps: in single-region mode each
        // step contains one FRAME; in tandem mode a step batches any STARTs and
        // consecutive FRAMEs for distinct regions (e.g. region 0 + region 1) so
        // both hardware decoders execute in parallel before one Metal draw.
        var steps: [(batch: [Data], frameCount: Int)] = []
        var i = 0
        while i < messages.count {
            var batch: [Data] = []
            var stepFrames = 0
            var regionsInStep: Set<UInt8> = []
            while i < messages.count {
                let m = messages[i]
                if m.frame {
                    if !tandem && stepFrames == 1 { break }
                    if tandem && regionsInStep.contains(m.region) { break }
                    regionsInStep.insert(m.region)
                    stepFrames += 1
                    batch.append(m.data)
                    i += 1
                    if !tandem { break }
                    if regionsInStep.count == sawRegions.count { break }
                } else {
                    if stepFrames > 0 { break }
                    batch.append(m.data)
                    i += 1
                }
            }
            if stepFrames > 0 {
                steps.append((batch, stepFrames))
            }
        }
        guard steps.count > 2 else { throw BenchError("--present-frames needs at least three presentation steps") }

        let frameBytes = messages.filter(\.frame).map(\.data.count)
        print(String(format: "  presented stream: %d frames, mean %.1f KB, largest %.1f KB", frameBytes.count,
                     Double(frameBytes.reduce(0, +)) / Double(frameBytes.count) / 1000, Double(frameBytes.max() ?? 0) / 1000))

        let queue = DispatchQueue(label: "bench.viewer.apply", qos: .userInteractive)
        let vtDecoders = ViewerVideoDecoders.videoToolbox(av1: true)
        let gscInUse = GSCDecoderBox()
        let decoders = ViewerVideoDecoders(
            caps: vtDecoders.caps | (!colorMode.is10Bit ? WireCaps.videoGSC4 : 0)
        ) { codec in
            if codec == VideoCodec.gsc4 {
                let decoder = GSCRegionDecoder(backend: .auto)
                gscInUse.decoder = decoder
                return decoder
            }
            return vtDecoders.decoder(forCodec: codec)
        }
        func makeViewer(_ link: InProcLink, native: Bool) -> ViewerEngine {
            let viewer = ViewerEngine(transport: link.b, videoDecoders: decoders)
            viewer.requestedColorCaps = colorMode.requiredCaps
            let helloCaps = colorMode.requiredCaps | (tandem ? WireCaps.videoMultiRegion : 0)
            let hello = ControlMessage.hello(ver: WireVersion.current, width: UInt16(width), height: UInt16(height),
                                             tileSize: 64, pixfmt: colorMode.pixelFormat, caps: helloCaps)
            queue.sync {
                if native { viewer.enableNativeVideo(on: queue) }
                viewer.handleControl(Data(hello.encoded()), nowUS: MonotonicClock.nowUS)
            }
            return viewer
        }
        for native in everyMS == nil ? [false, true] : [true] {
            let link = InProcLink()
            let viewer = makeViewer(link, native: native)
            let surface = native ? nil : SurfacePresenter(grid: grid, colorMode: colorMode)
            var expectedApplied = 0
            var stepIndex = 0
            var decodeUS: UInt64 = 0, prepareUS: UInt64 = 0, gpuUS: UInt64 = 0
            var maxNativeSlots = 0
            var totals: [UInt64] = []
            for step in steps {
                stepIndex += 1
                expectedApplied += step.frameCount
                let start = MonotonicClock.nowUS
                queue.sync {
                    let now = MonotonicClock.nowUS
                    for data in step.batch {
                        viewer.handleVideo(data, nowUS: now)
                    }
                }
                // The asynchronous measurement includes the polling delay.
                // Wait on the bench thread only. Never hold the engine queue.
                while queue.sync(execute: { viewer.stats.videoFramesApplied < expectedApplied }) {
                    guard MonotonicClock.nowUS - start < 2_000_000,
                          queue.sync(execute: { viewer.stats.videoDecodeFailures == 0 }) else {
                        throw BenchError("present replay failed at step \(stepIndex)")
                    }
                    usleep(50)
                }
                let decoded = MonotonicClock.nowUS
                try queue.sync {
                    if let surface {
                        guard surface.blit(from: viewer) != nil else { throw BenchError("no surface frame") }
                    } else {
                        guard renderer.prepare(from: viewer, redraw: true) == .ready, renderer.hasNativeVideo else {
                            throw BenchError(sawGSC4 ? "no native GSC4 frame" : "no native VT frame")
                        }
                        maxNativeSlots = max(maxNativeSlots, renderer.activeNativeVideoSlots)
                    }
                }
                let prepared = MonotonicClock.nowUS
                if native {
                    guard let command = renderer.encode(into: target) else { throw BenchError("Metal encode failed") }
                    command.commit()
                    command.waitUntilCompleted()
                    guard command.status == .completed else { throw BenchError("Metal render failed") }
                }
                let done = MonotonicClock.nowUS
                guard stepIndex > 2 else { continue } // prime the flip pool and GPU
                decodeUS += decoded - start
                prepareUS += prepared - decoded
                gpuUS += done - prepared
                totals.append(done - start)
            }
            totals.sort()
            let n = totals.count
            func mean(_ us: UInt64) -> Double { Double(us) / Double(n) / 1000 }
            let slotTag = native && tandem ? " [\(maxNativeSlots)-slot tandem]" : (tandem ? " [tandem]" : "")
            let codecLabel = sawGSC4 ? "GSC4" : "VT"
            let name = (native ? "native \(codecLabel) + Metal" : "BGRA \(codecLabel) + IOSurface") + slotTag
            print(String(format: "  %@ (%d warm): decode + apply %.3f ms, prepare %.3f ms, render %.3f ms, total mean %.3f ms p50 %.3f p95 %.3f",
                         name, n, mean(decodeUS), mean(prepareUS), mean(gpuUS), mean(totals.reduce(0, +)),
                         Double(totals[n / 2]) / 1000, Double(totals[n * 95 / 100]) / 1000))
        }
        guard let everyMS else { return }
        let link = InProcLink()
        let viewer = makeViewer(link, native: true)
        guard let paced = MetalCanvasRenderer(grid: grid, colorMode: colorMode) else {
            throw BenchError("Metal presentation unavailable")
        }
        let run = PacedPresentation(steps: steps, viewer: viewer, renderer: paced, target: target, queue: queue)
        try run.play(everyMS: everyMS, codec: sawGSC4 ? "GSC4" : "VT", gsc: gscInUse)
        withExtendedLifetime(link) {}
    }
}

/// The GSC4 decoder the Viewer under test last asked for, for its per-stage times.
private final class GSCDecoderBox: @unchecked Sendable {
    var decoder: GSCRegionDecoder?
}

/// replay --present-every: the same bytes on a fixed clock, whether or not the last frame has
/// decoded, as a live link delivers them. Back to back hides two things: the queue in front of a
/// decoder slower than the stream, and clocks that drop between frames. Each frame is drawn off
/// screen as soon as it lands. Marks are confined to the Viewer's queue.
private final class PacedPresentation: @unchecked Sendable {
    private let steps: [(batch: [Data], frameCount: Int)]
    private let expected: [Int]
    private let viewer: ViewerEngine
    private let renderer: MetalCanvasRenderer
    private let target: any MTLTexture
    private let queue: DispatchQueue
    private var decodedUS: [UInt64] = []
    private var drawnUS: [UInt64] = []
    private var drawFailed = false

    init(steps: [(batch: [Data], frameCount: Int)], viewer: ViewerEngine, renderer: MetalCanvasRenderer,
         target: any MTLTexture, queue: DispatchQueue) {
        self.steps = steps
        var total = 0
        expected = steps.map { total += $0.frameCount; return total }
        (self.viewer, self.renderer, self.target, self.queue) = (viewer, renderer, target, queue)
    }

    private func noteDecoded() {
        let now = MonotonicClock.nowUS
        while decodedUS.count < expected.count, viewer.stats.videoFramesApplied >= expected[decodedUS.count] {
            decodedUS.append(now)
        }
    }

    private func draw() {
        noteDecoded()
        let landed = decodedUS.count
        guard renderer.prepare(from: viewer, redraw: true) == .ready, renderer.hasNativeVideo,
              let command = renderer.encode(into: target) else {
            drawFailed = true
            return
        }
        command.addCompletedHandler { [self] _ in
            let now = MonotonicClock.nowUS
            queue.async { [self] in
                while drawnUS.count < landed { drawnUS.append(now) }
            }
        }
        command.commit()
    }

    private func send(_ step: Int) -> UInt64 {
        let now = MonotonicClock.nowUS
        let batch = steps[step].batch
        queue.async { [self] in
            for data in batch { viewer.handleVideo(data, nowUS: now) }
        }
        return now
    }

    private func waitForDrawn(_ count: Int) throws {
        let start = MonotonicClock.nowUS
        while true {
            let (drawn, failed) = queue.sync { (drawnUS.count, drawFailed || viewer.stats.videoDecodeFailures > 0) }
            if drawn >= count { return }
            guard !failed, MonotonicClock.nowUS - start < 5_000_000 else {
                throw BenchError("paced present replay failed at step \(drawn + 1)")
            }
            usleep(200)
        }
    }

    func play(everyMS: Double, codec: String, gsc: GSCDecoderBox) throws {
        queue.sync {
            viewer.onPresentNeeded = { [self] in
                noteDecoded()
                queue.async { [self] in draw() }
            }
        }
        defer { queue.sync { viewer.onPresentNeeded = nil } }
        // The key frame, the flip pool and the GPU's first work, one at a time.
        let warm = 3
        var arrivedUS: [UInt64] = []
        for step in 0..<warm {
            arrivedUS.append(send(step))
            try waitForDrawn(step + 1)
        }
        let before = queue.sync { gsc.decoder?.stats }
        let startUS = MonotonicClock.nowUS + UInt64(everyMS * 1000)
        for step in warm..<steps.count {
            let dueUS = startUS + UInt64(Double(step - warm) * everyMS * 1000)
            while case let now = MonotonicClock.nowUS, now < dueUS { usleep(UInt32(min(dueUS - now, 1000))) }
            arrivedUS.append(send(step))
        }
        try waitForDrawn(steps.count)
        let (decoded, drawn, after) = queue.sync { (decodedUS, drawnUS, gsc.decoder?.stats) }

        func spread(_ landedUS: [UInt64]) -> String {
            let ms = (warm..<steps.count).map { Double(landedUS[$0] - arrivedUS[$0]) / 1000 }.sorted()
            return String(format: "p50 %.1f p95 %.1f max %.1f ms", ms[ms.count / 2], ms[ms.count * 95 / 100], ms.last!)
        }
        // How many frames were still undecoded as each one arrived.
        let waiting = (warm..<steps.count).map { step in (0..<step).count { decoded[$0] > arrivedUS[step] } }
        print("  paced \(codec) every \(everyMS) ms (\(steps.count - warm)): arrival to decoded \(spread(decoded))"
            + " · to drawn \(spread(drawn)) · frames waiting: most \(waiting.max() ?? 0), at the end \(waiting.last ?? 0)")
        if codec == "GSC4", let before, let after, after.framesShown > before.framesShown {
            func mean(_ a: UInt64, _ b: UInt64) -> Double { Double(a - b) / Double(after.framesShown - before.framesShown) / 1e6 }
            print(String(format: "  paced GSC4 decoder, ms a frame: parse %.2f + gpu %.2f, total %.2f",
                         mean(after.cpuParseNS, before.cpuParseNS), mean(after.gpuExecNS, before.gpuExecNS),
                         mean(after.totalNS, before.totalNS)))
        }
    }
}
