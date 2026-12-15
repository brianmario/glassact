import Foundation
import GlassActAV1
import GlassActAV1Decode
@testable import GlassActCore
import GlassActHybridVideo
import GlassActTransport
import GlassActWire
import Metal
import Testing

/// End-to-end real-codec tandem integration: Host `VTHEVCRegionEncoder` (top half)
/// + `HybridRegionEncoder` (bottom half) -> `ViewerEngine` 2-slot concurrent native
/// `VTRegionDecoder` -> `MetalCanvasRenderer` (8-bit sRGB NV12 and 10-bit PQ HDR P010),
/// followed by lossless dissolve settling byte-exact (INV-8).
@Suite(.serialized, .enabled(if: AV1ShaderSource.hasCapableGPU && VTRegionDecoder.canDecodeAV1,
                             "needs Apple-silicon GPU + hardware AV1 decode"))
struct TandemIntegrationTests {
    private final class DirectTransport: GlassActTransport, @unchecked Sendable {
        var maxDatagramSize: Int { 1452 }
        var videoBacklogBytes: Int { 0 }
        var onControl: ((Data) -> Void)?
        var onDatagram: ((Data) -> Void)?
        var onVideo: ((Data) -> Void)?
        weak var peer: DirectTransport?

        func sendControl(_ data: Data) { peer?.onControl?(data) }
        func sendDatagram(_ data: Data) { peer?.onDatagram?(data) }
        func sendVideo(_ data: Data) { peer?.onVideo?(data) }
    }

    @Test(arguments: [ColorMode.sRGB8, ColorMode.p3HDR10])
    func realHEVCAndHybridAV1TandemNativeMetalAndExactSettle(mode: ColorMode) throws {
        if mode.is10Bit && !VTRegionDecoder.canDecodeAV1_10Bit { return }
        guard MTLCreateSystemDefaultDevice() != nil else { return }

        let ready = DispatchSemaphore(value: 0)
        HybridRegionEncoder.prepare { _ in ready.signal() }
        ready.wait()
        try #require(HybridRegionEncoder.isReady)

        // 512×320 = 8×5 tiles -> top half 512×128 (HEVC) + bottom half 512×192 (Hybrid AV1).
        let width = 512, height = 320
        let grid = TileGrid(width: width, height: height)
        let hostQueue = DispatchQueue(label: "test.tandem.host", qos: .userInteractive)
        let viewerQueue = DispatchQueue(label: "test.tandem.viewer", qos: .userInteractive)
        let hostSide = DirectTransport()
        let viewerSide = DirectTransport()
        hostSide.peer = viewerSide
        viewerSide.peer = hostSide

        let hostEncoders = HostVideoEncoders(choice: .glassAct, callbackQueue: hostQueue)
        let host = HostEngine(
            width: width, height: height, transport: hostSide,
            videoEncoderFactory: { hostEncoders.encoder(forCodec: $0) },
            videoCodecPreference: hostEncoders.preference,
            videoAV1FromGlassAct: hostEncoders.av1FromGlassAct,
            colorMode: mode
        )
        host.extraHelloCaps |= WireCaps.highRefresh
        host.tandemMinPixels = 0
        host.crispLANMotionGating = false
        host.assumeFastLinkForTests()

        let viewer = ViewerEngine(transport: viewerSide, videoDecoders: .glassAct(av1: true))
        viewer.requestedColorCaps = mode.requiredCaps
        viewer.requestHighRefresh = true
        let renderer = try #require(MetalCanvasRenderer(grid: grid, colorMode: mode))

        hostSide.onControl = { data in hostQueue.async { host.handleControl(data, nowUS: MonotonicClock.nowUS) } }
        viewerSide.onControl = { data in viewerQueue.async { viewer.handleControl(data, nowUS: MonotonicClock.nowUS) } }
        viewerSide.onDatagram = { data in viewerQueue.async { viewer.handleDatagram(data, nowUS: MonotonicClock.nowUS) } }
        viewerSide.onVideo = { data in viewerQueue.async { viewer.handleVideo(data, nowUS: MonotonicClock.nowUS) } }

        viewerQueue.sync { viewer.enableNativeVideo(on: viewerQueue) }
        hostQueue.sync { host.start(nowUS: MonotonicClock.nowUS) }

        func waitUntil(_ timeoutS: Double = 8.0, _ pred: @escaping @Sendable () -> Bool) -> Bool {
            let end = DispatchTime.now() + .milliseconds(Int(timeoutS * 1000))
            while DispatchTime.now() < end {
                if pred() { return true }
                Thread.sleep(forTimeInterval: 0.005)
            }
            return pred()
        }

        try #require(waitUntil { hostQueue.sync { host.state == .running } && viewerQueue.sync { viewer.state == .running } })
        #expect(hostQueue.sync { host.multiRegionNegotiated && host.highRefreshNegotiated })

        // Build test frame with distinct top & bottom patterns.
        var frame = [UInt8](repeating: 0, count: width * height * 4)
        func fillFrame(_ step: Int) {
            if mode.is10Bit {
                let topWord: UInt32 = (3 << 30) | (UInt32(700 + step * 5) << 20) | (UInt32(600) << 10) | 500
                let botWord: UInt32 = (3 << 30) | (UInt32(594) << 20) | (UInt32(580 + step * 5) << 10) | 594
                frame.withUnsafeMutableBytes { raw in
                    let w = raw.bindMemory(to: UInt32.self)
                    for y in 0..<height {
                        let word = (y < 128 ? topWord : botWord).littleEndian
                        for x in 0..<width { w[y * width + x] = word }
                    }
                }
            } else {
                for y in 0..<height {
                    let top = y < 128
                    let r = UInt8(top ? (200 + step * 3) & 0xFF : 40)
                    let g = UInt8(top ? 80 : (180 + step * 3) & 0xFF)
                    let b = UInt8(top ? 40 : 220)
                    for x in 0..<width {
                        let o = (y * width + x) * 4
                        frame[o] = b; frame[o + 1] = g; frame[o + 2] = r; frame[o + 3] = 255
                    }
                }
            }
        }

        for step in 0..<4 {
            fillFrame(step)
            let snap = frame
            hostQueue.sync {
                let now = MonotonicClock.nowUS
                snap.withUnsafeBytes { raw in
                    host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: now, nowUS: now)
                }
            }
            Thread.sleep(forTimeInterval: 0.02)
        }

        #expect(hostQueue.sync { host.activeVideoRegionCount == 2 && host.isVideoTandem })

        // Wait for both native VT decoders (HEVC slot 0 + AV1 slot 1) to apply frames.
        try #require(waitUntil(10.0) {
            viewerQueue.sync { viewer.stats.videoFramesApplied >= 2 && viewer.activeVideoRegionCount == 2 }
        }, "both tandem regions must decode natively")

        try viewerQueue.sync {
            #expect(renderer.prepare(from: viewer, redraw: true) == .ready)
            #expect(renderer.activeNativeVideoSlots == 2, "MetalCanvasRenderer must hold 2 active native slots")
            #expect(renderer.uploadedTiles == 0, "zero CPU tile uploads while both halves show native video")
            let device = try #require(MetalCanvasRenderer.device)
            let fmt: MTLPixelFormat = mode.isHDR ? .rgba16Float : .bgra8Unorm
            let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: fmt, width: width, height: height, mipmapped: false)
            desc.storageMode = .private
            desc.usage = .renderTarget
            let target = try #require(device.makeTexture(descriptor: desc))
            let cmd = try #require(renderer.encode(into: target))
            cmd.commit()
            cmd.waitUntilCompleted()
            #expect(cmd.status == .completed)
        }

        // Force dissolve and settle losslessly to exact frame (INV-8).
        let finalFrame = frame
        hostQueue.sync { host.dissolveRegion(nowUS: MonotonicClock.nowUS) }
        try #require(waitUntil(8.0) {
            let now = MonotonicClock.nowUS
            hostQueue.sync {
                finalFrame.withUnsafeBytes { raw in
                    host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: now, nowUS: now)
                }
                host.tick(nowUS: now)
            }
            viewerQueue.sync { viewer.tick(nowUS: now) }
            return hostQueue.sync { host.activeVideoRegionCount == 0 && host.pendingRepaintTiles == 0 && host.stats.lastTickQualifiedTiles == 0 }
                && viewerQueue.sync { viewer.overlayVisibleTileCount == 0 }
        })

        let exact = viewerQueue.sync {
            viewer.withCanvas { canvas in
                finalFrame.withUnsafeBytes { expected in
                    canvas.count == expected.count && memcmp(canvas.baseAddress!, expected.baseAddress!, canvas.count) == 0
                }
            } == true
        }
        #expect(exact, "tandem dissolve + lossless settle must be byte-exact (\(mode))")
        hostQueue.sync { host.revokeMedia() }
    }
}
