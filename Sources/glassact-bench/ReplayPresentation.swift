import Foundation
import GlassActCore
import GlassActTransport
import GlassActWire
import Metal

/// replay --present-frames: isolate §5 from encode, networking and display
/// cadence. InProc delivers one whole TLV per send. Keep a bounded prefix
/// of the region stream, then feed the identical bytes to both presenters.
/// No datagrams or lossless keyframes in this video-only comparison.
final class ReplayPresentation {
    private let limit: Int
    private var frames = 0
    private var messages: [(data: Data, frame: Bool)] = []

    init(limit: Int) { self.limit = limit }

    func observe(_ data: Data) {
        guard frames < limit, let type = data.first, type != 0x04 else { return }
        let frame = type == 0x02
        messages.append((data, frame))
        if frame { frames += 1 }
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

        let queue = DispatchQueue(label: "bench.viewer.apply", qos: .userInteractive)
        for native in [false, true] {
            let link = InProcLink()
            let viewer = ViewerEngine(transport: link.b, videoDecoders: .videoToolbox(av1: true))
            viewer.requestedColorCaps = colorMode.requiredCaps
            let surface = native ? nil : SurfacePresenter(grid: grid, colorMode: colorMode)
            let hello = ControlMessage.hello(ver: WireVersion.current, width: UInt16(width), height: UInt16(height),
                                             tileSize: 64, pixfmt: colorMode.pixelFormat, caps: colorMode.requiredCaps)
            queue.sync {
                if native { viewer.enableNativeVideo(on: queue) }
                viewer.handleControl(Data(hello.encoded()), nowUS: MonotonicClock.nowUS)
            }
            var count = 0, decodeUS: UInt64 = 0, prepareUS: UInt64 = 0, gpuUS: UInt64 = 0
            var totals: [UInt64] = []
            for (data, frame) in messages {
                let start = MonotonicClock.nowUS
                queue.sync { viewer.handleVideo(data, nowUS: MonotonicClock.nowUS) }
                guard frame else { continue }
                count += 1
                // The asynchronous measurement includes the polling delay.
                // Wait on the bench thread only. Never hold the engine queue.
                while queue.sync(execute: { viewer.stats.videoFramesApplied != count }) {
                    guard MonotonicClock.nowUS - start < 2_000_000,
                          queue.sync(execute: { viewer.stats.videoDecodeFailures == 0 }) else {
                        throw BenchError("present replay failed at frame \(count)")
                    }
                    usleep(50)
                }
                let decoded = MonotonicClock.nowUS
                try queue.sync {
                    if let surface {
                        guard surface.blit(from: viewer) != nil else { throw BenchError("no surface frame") }
                    } else {
                        guard renderer.prepare(from: viewer, redraw: true) == .ready, renderer.hasNativeVideo else {
                            throw BenchError("no native VT frame")
                        }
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
                guard count > 2 else { continue } // prime the flip pool and GPU
                decodeUS += decoded - start
                prepareUS += prepared - decoded
                gpuUS += done - prepared
                totals.append(done - start)
            }
            totals.sort()
            let n = totals.count
            func mean(_ us: UInt64) -> Double { Double(us) / Double(n) / 1000 }
            let name = native ? "native VT + Metal" : "BGRA VT + IOSurface"
            print(String(format: "  %@ (%d warm): decode + apply %.3f ms, prepare %.3f ms, render %.3f ms, total mean %.3f ms p50 %.3f p95 %.3f",
                         name, n, mean(decodeUS), mean(prepareUS), mean(gpuUS), mean(totals.reduce(0, +)),
                         Double(totals[n / 2]) / 1000, Double(totals[n * 95 / 100]) / 1000))
        }
    }
}
