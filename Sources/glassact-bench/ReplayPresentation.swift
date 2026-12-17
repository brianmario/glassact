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

    func measure(width: Int, height: Int, colorMode: ColorMode = .sRGB8) throws {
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

        let queue = DispatchQueue(label: "bench.viewer.apply", qos: .userInteractive)
        let vtDecoders = ViewerVideoDecoders.videoToolbox(av1: true)
        let decoders = ViewerVideoDecoders(
            caps: vtDecoders.caps | (!colorMode.is10Bit ? WireCaps.videoGSC4 : 0)
        ) { codec in
            if codec == VideoCodec.gsc4 {
                return GSCRegionDecoder(backend: .auto)
            }
            return vtDecoders.decoder(forCodec: codec)
        }
        for native in [false, true] {
            let link = InProcLink()
            let viewer = ViewerEngine(transport: link.b, videoDecoders: decoders)
            viewer.requestedColorCaps = colorMode.requiredCaps
            let surface = native ? nil : SurfacePresenter(grid: grid, colorMode: colorMode)
            let helloCaps = colorMode.requiredCaps | (tandem ? WireCaps.videoMultiRegion : 0)
            let hello = ControlMessage.hello(ver: WireVersion.current, width: UInt16(width), height: UInt16(height),
                                             tileSize: 64, pixfmt: colorMode.pixelFormat, caps: helloCaps)
            queue.sync {
                if native { viewer.enableNativeVideo(on: queue) }
                viewer.handleControl(Data(hello.encoded()), nowUS: MonotonicClock.nowUS)
            }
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
    }
}
