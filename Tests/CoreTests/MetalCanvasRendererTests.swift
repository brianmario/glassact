import CoreMedia
import CoreVideo
import Foundation
import GlassActSync
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import Metal
import Testing
import VideoToolbox
@testable import GlassActCore

@Suite struct MetalCanvasRendererTests {
    private static let grid = TileGrid(width: 192, height: 128)
    private static let hello = Data(ControlMessage.hello(
        ver: WireVersion.current, width: 192, height: 128, tileSize: 64, pixfmt: PixelFormat.bgra8sRGB, caps: 0).encoded())

    // Real parameter sets also let the deterministic backend exercise the
    // complete START/FRAME path without a special case in VTRegionDecoder.
    private static let encoded: (config: [UInt8], data: [UInt8])? = {
        let encoder = VTHEVCRegionEncoder(callbackQueue: DispatchQueue(label: "test.metal.encoder"))
        let ready = DispatchSemaphore(value: 0)
        let result = Mutex<([UInt8], [UInt8])?>(nil)
        guard encoder.start(width: grid.width, height: grid.height, onFrame: { bytes, _, config in
            if let config { result.withLock { $0 = (config, bytes) } }
            ready.signal()
        }) else { return nil }
        defer { encoder.stop() }
        let pixels = [UInt32](repeating: 0xffcc6633, count: grid.width * grid.height)
        pixels.withUnsafeBytes { encoder.encode(bgra: $0, forceSync: true, timeUS: 1) }
        guard ready.wait(timeout: .now() + 5) == .success else { return nil }
        return result.withLock { $0 }
    }()

    private final class Handle: VTDecodeSessionHandle {}

    private final class Backend: VTDecodeBackend, @unchecked Sendable {
        let entered = DispatchSemaphore(value: 0)
        let gate = DispatchSemaphore(value: 0)
        let invalidated = DispatchSemaphore(value: 0)
        let full: Bool

        init(full: Bool = false) { self.full = full }

        func createSession(formatDescription: CMVideoFormatDescription, width: Int, height: Int,
                           scalesToRegion: Bool) -> (any VTDecodeSessionHandle)? { Handle() }
        func invalidate(session: any VTDecodeSessionHandle) { invalidated.signal() }

        func decodeFrame(session: any VTDecodeSessionHandle, formatDescription: CMVideoFormatDescription,
                         data: [UInt8]) -> VTDecodeOutcome {
            if data.first == 1 {
                entered.signal()
                guard gate.wait(timeout: .now() + 5) == .success else { return .error(-1) }
            }
            if data.first == 2 { return .dropped(status: 0, infoFlags: .frameDropped) }
            if data.first == 3 { return .error(-1) }
            if data.first == 4 {
                return .rawPixels(bytes: [UInt8](repeating: 123, count: grid.width * grid.height * 4),
                                  bytesPerRow: grid.width * 4)
            }
            let format = full ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
                                         kCVPixelBufferMetalCompatibilityKey: true]
            var image: CVPixelBuffer?
            guard CVPixelBufferCreate(nil, grid.width, grid.height, format, attrs as CFDictionary, &image) == 0,
                  let image, CVPixelBufferLockBaseAddress(image, []) == 0 else { return .error(-1) }
            defer { CVPixelBufferUnlockBaseAddress(image, []) }
            for plane in 0...1 {
                let value = plane == 0 ? data.last! : 128
                CVPixelBufferGetBaseAddressOfPlane(image, plane)!.initializeMemory(
                    as: UInt8.self, repeating: value, count: CVPixelBufferGetHeightOfPlane(image, plane)
                        * CVPixelBufferGetBytesPerRowOfPlane(image, plane))
            }
            return .image(image)
        }
    }

    private final class Session {
        let queue = DispatchQueue(label: "test.metal.apply")
        let viewer: ViewerEngine
        let decoder: VTRegionDecoder

        init(_ backend: Backend? = nil) throws {
            let config = try #require(encoded?.config)
            decoder = backend.map { VTRegionDecoder(backend: $0) } ?? VTRegionDecoder()
            let viewer = ViewerEngine(transport: CaptureTransport(), videoDecoderFactory: { [decoder] in decoder })
            self.viewer = viewer
            queue.sync {
                viewer.enableNativeVideo(on: queue)
                viewer.handleControl(hello, nowUS: MonotonicClock.nowUS)
                let start = VideoMessage.start(region: 0, generation: 1, x: 0, y: 0, width: 192, height: 128,
                                               codec: VideoCodec.hevc, config: config)
                viewer.handleVideo(Data(start.encoded()), nowUS: MonotonicClock.nowUS)
            }
        }

        func send(_ message: VideoMessage) {
            queue.sync { viewer.handleVideo(Data(message.encoded()), nowUS: MonotonicClock.nowUS) }
        }

        func frame(_ seq: UInt32, _ data: [UInt8], sync: Bool = true, claims: VideoClaims = .all) {
            send(.frame(region: 0, generation: 1, seq: seq, sync: sync, captureUS: UInt64(seq), claims: claims, data: data))
        }

        func waitUntil(_ done: (ViewerStats) -> Bool) throws {
            let end = DispatchTime.now() + .seconds(3)
            while DispatchTime.now() < end {
                if queue.sync(execute: { done(viewer.stats) }) { return }
                Thread.sleep(forTimeInterval: 0.001)
            }
            try #require(queue.sync { done(viewer.stats) })
        }
    }

    /// Read a real render pass, including the shader's sampling and channel order.
    private func render(_ renderer: MetalCanvasRenderer, width: Int = 192, height: Int = 128) throws -> [UInt8] {
        let device = try #require(MetalCanvasRenderer.device)
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width,
                                                           height: height, mipmapped: false)
        desc.storageMode = .private
        desc.usage = .renderTarget
        let texture = try #require(device.makeTexture(descriptor: desc))
        let stride = (width * 4 + 255) & ~255
        let bytes = try #require(device.makeBuffer(length: stride * height, options: .storageModeShared))
        let command = try #require(renderer.encode(into: texture))
        let blit = try #require(command.makeBlitCommandEncoder())
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(),
                  sourceSize: .init(width: width, height: height, depth: 1), to: bytes, destinationOffset: 0,
                  destinationBytesPerRow: stride, destinationBytesPerImage: stride * height)
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        var out: [UInt8] = []
        for row in 0..<height {
            out.append(contentsOf: UnsafeRawBufferPointer(start: bytes.contents() + row * stride, count: width * 4))
        }
        return out
    }

    @Test func edgeTilesDirtyUploadsIdleAndIntegerZoom() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let grid = TileGrid(width: 67, height: 65)
        let renderer = try #require(MetalCanvasRenderer(grid: grid))
        let (viewer, _) = makeRunningViewer(width: grid.width, height: grid.height)
        for tile in 0..<grid.count {
            let rect = grid.rect(of: tile)
            let payload = [UInt8](repeating: UInt8(10 + tile), count: rect.tw * rect.th * 4)
            viewer.handleDatagram(makeDatagram(seq: UInt32(tile + 1), records: [(UInt16(tile), payload)]), nowUS: 1)
        }
        #expect(renderer.prepare(from: viewer) == .ready)
        #expect(renderer.uploadedTiles == 4)
        #expect(renderer.prepare(from: viewer) == .idle)
        viewer.handleDatagram(makeDatagram(seq: 8, records: [(3, [UInt8](repeating: 99, count: 12))]), nowUS: 2)
        #expect(renderer.prepare(from: viewer) == .ready)
        #expect(renderer.uploadedTiles == 1)
        let pixels = try render(renderer, width: 134, height: 130)
        for y in 0..<130 {
            let row = pixels[(y * 134 * 4)..<((y + 1) * 134 * 4)]
            #expect(row.enumerated().allSatisfy { i, byte in
                if i % 4 == 3 { return byte == 255 }
                return byte == (y < 128 ? (i < 128 * 4 ? 10 : 11) : (i < 128 * 4 ? 12 : 99))
            })
        }
        #expect(renderer.prepare(from: viewer, redraw: true) == .ready)
        #expect(renderer.uploadedTiles == 0)
    }

    @Test func fourTapDownscaleAveragesFootprint() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let renderer = try #require(MetalCanvasRenderer(grid: TileGrid(width: 64, height: 64)))
        let (viewer, _) = makeRunningViewer(width: 64, height: 64)
        // Four quadrants of each 4×4 footprint. A single bilinear sample
        // at the centre would see black. The four taps see 1/4 white.
        var tile = [UInt8](repeating: 0, count: 64 * 64 * 4)
        for y in 0..<64 where y % 4 == 0 || y % 4 == 3 {
            for x in 0..<64 where x % 4 == 0 || x % 4 == 3 {
                tile[(y * 64 + x) * 4] = 255
            }
        }
        viewer.handleDatagram(makeDatagram(seq: 1, records: [(0, tile)]), nowUS: 0)
        #expect(renderer.prepare(from: viewer) == .ready)
        let pixels = try render(renderer, width: 16, height: 16)
        #expect(stride(from: 0, to: pixels.count, by: 4).allSatisfy { abs(Int(pixels[$0]) - 64) <= 1 })
    }

    @Test(arguments: [false, true]) func nativeMaskLWWRevealStopAndFallback(full: Bool) throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let backend = Backend(full: full)
        let s = try Session(backend)
        defer { backend.gate.signal() }
        let viewer = s.viewer
        let renderer = try #require(MetalCanvasRenderer(grid: Self.grid))
        s.frame(10, [1, 235])
        try #require(backend.entered.wait(timeout: .now() + 2) == .success)
        // Tile 0 crosses a blocked decode, REVEAL follows it in stream order.
        let tile = [UInt8](repeating: 43, count: 64 * 64 * 4)
        s.queue.sync { viewer.handleDatagram(makeDatagram(seq: 11, records: [(0, tile)]), nowUS: 1) }
        s.send(.reveal(region: 0, generation: 1, tiles: [2]))
        #expect(s.queue.sync { viewer.stats.videoFramesApplied } == 0)
        backend.gate.signal()
        try s.waitUntil { $0.videoFramesApplied == 1 }
        try s.queue.sync {
            #expect(viewer.overlayVisibleTileCount == 4)
            #expect(renderer.prepare(from: viewer) == .ready)
            #expect(renderer.uploadedTiles == 2)
            #expect(renderer.captureTimestampsUS == [0, 10])
            let image = try render(renderer)
            #expect(image[0] == 43 && image[64 * 4] == 0 && image[128 * 4] == (full ? 235 : 255))
            // At x=84 of 127 the two horizontal taps land at source
            // x=127.37 and 128.13. Bilinear filtering across the mask
            // mixes the black canvas and white video (31.3% video).
            let fit = try render(renderer, width: 127, height: 85)
            #expect(abs(Int(fit[84 * 4]) - (full ? 74 : 80)) <= 2)
            #expect(viewer.withCanvas { $0[0] == 43 && $0[128 * 4] == 0 } == true)
            #expect(viewer.withMetalSources { _, overlay, native, _ in overlay == nil && native != nil } == true)
        }
        s.frame(12, [0, 16], sync: false, claims: .runs([]))
        s.send(.stop(region: 0, generation: 1, reveal: [4]))
        try s.waitUntil { $0.videoStops == 1 }
        try s.queue.sync {
            #expect(viewer.overlayVisibleTileCount == 3)
            #expect(renderer.prepare(from: viewer) == .ready)
            #expect(renderer.uploadedTiles == 1)
            let image = try render(renderer)
            #expect(image[0] == 43 && image[64 * 4] == 0 && image[128 * 4] == 0)
            #expect(image[192 * 64 * 4] == (full ? 16 : 0))
            #expect(viewer.withPresentSources { _, overlay, shows in
                shows(3) && !shows(0) && overlay?[192 * 64 * 4] == (full ? 16 : 0)
            } == true)
            #expect(viewer.withCanvas { $0[0] == 43 && $0[192 * 64 * 4] == 0 } == true)
        }
    }

    @Test func watchdogUnblocksQueuedSyncAndRejectsLateImage() throws {
        let backend = Backend()
        let s = try Session(backend)
        defer { backend.gate.signal() }
        s.frame(10, [1, 235])
        try #require(backend.entered.wait(timeout: .now() + 2) == .success)
        s.frame(11, [0, 90], sync: false)
        s.frame(12, [0, 80])
        s.queue.sync { s.viewer.tick(nowUS: MonotonicClock.nowUS + 501_000) }
        try s.waitUntil { $0.videoFramesApplied == 1 }
        backend.gate.signal()
        try #require(backend.invalidated.wait(timeout: .now() + 2) == .success)
        s.queue.sync {
            #expect(s.decoder.stats.stalls == 1)
            #expect(s.decoder.stats.delivered == 1)
            #expect(s.viewer.stats.videoDecoderStalls == 1)
            #expect(s.viewer.stats.videoSyncRequests == 1)
            #expect(s.viewer.stats.videoDecodeFailures == 2)
            #expect(s.viewer.withPresentSources { _, overlay, _ in (73...76).contains(overlay?[0] ?? 0) } == true)
        }
    }

    @Test func streamResetAndResizeRejectPendingCallbacks() throws {
        let backend = Backend()
        let s = try Session(backend)
        for reset in [true, false] {
            s.frame(1, [1, 235])
            try #require(backend.entered.wait(timeout: .now() + 2) == .success)
            s.queue.sync {
                if reset { s.viewer.resetVideoStream() }
                else { s.viewer.handleControl(Self.hello, nowUS: MonotonicClock.nowUS) }
            }
            backend.gate.signal()
            try #require(backend.invalidated.wait(timeout: .now() + 2) == .success)
            #expect(s.queue.sync { s.viewer.stats.videoFramesApplied } == 0)
        }
    }

    @Test func droppedFramePacesSyncAndRecoversNatively() throws {
        let s = try Session(Backend())
        s.frame(1, [2])
        try s.waitUntil { $0.videoDecoderStalls == 1 }
        s.frame(2, [0, 90], sync: false)
        s.frame(3, [0, 190])
        try s.waitUntil { $0.videoFramesApplied == 1 }
        s.queue.sync {
            #expect(s.viewer.stats.videoSyncRequests == 1)
            #expect(s.viewer.stats.videoDecodeFailures == 2)
            #expect(s.decoder.stats.submitted == 2)
            #expect(s.decoder.nativeOutput)
        }
    }

    @Test func nativeFormatRefusalFallsBackToBGRA() throws {
        let s = try Session(Backend())
        s.frame(1, [3])
        try s.waitUntil { $0.videoDecodeFailures == 1 }
        s.frame(2, [4])
        s.queue.sync {
            #expect(s.viewer.stats.videoFramesApplied == 1)
            #expect(!s.decoder.nativeOutput)
            #expect(s.viewer.withPresentSources { _, overlay, shows in shows(0) && overlay?[0] == 123 } == true)
        }
    }

    @Test func sameSizeResizeDiscardsQueuedStartAndSeedsFromDisplayedVideo() throws {
        let backend = Backend()
        let s = try Session(backend)
        defer { backend.gate.signal() }
        s.frame(1, [0, 235])
        try s.waitUntil { $0.videoFramesApplied == 1 }
        s.frame(2, [1, 16])
        try #require(backend.entered.wait(timeout: .now() + 2) == .success)
        let config = try #require(Self.encoded?.config)
        s.send(.start(region: 0, generation: 2, x: 0, y: 0, width: 192, height: 128,
                      codec: VideoCodec.hevc, config: config))
        s.queue.sync {
            s.viewer.handleControl(Self.hello, nowUS: MonotonicClock.nowUS)
            #expect(s.viewer.state == .running)
            #expect(s.viewer.activeVideoCodec == nil)
            #expect(s.viewer.overlayVisibleTileCount == 0)
            #expect(s.viewer.withCanvas { $0[0] == 255 } == true)
        }
    }

    @Test func realHEVCNativeDecodeAndColour() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let s = try Session()
        s.frame(1, try #require(Self.encoded?.data))
        try s.waitUntil { $0.videoFramesApplied + $0.videoDecodeFailures > 0 }
        try s.queue.sync {
            try #require(s.viewer.stats.videoFramesApplied == 1)
            let renderer = try #require(MetalCanvasRenderer(grid: Self.grid))
            #expect(renderer.prepare(from: s.viewer) == .ready)
            #expect(renderer.uploadedTiles == 0)
            let image = try render(renderer)
            let bgra = VTRegionDecoder()
            let encoded = try #require(Self.encoded)
            try #require(bgra.start(codec: VideoCodec.hevc, config: encoded.config, width: 192, height: 128))
            var reference: [UInt8] = []
            bgra.decode(encoded.data, sync: true) { pixels, _ in reference = Array(pixels.prefix(4)) }
            // Compare *the same coded frame* against the original BGRA
            // path. HEVC is lossy and VT infers a 601 matrix at SD sizes.
            try #require(reference.count == 4)
            for (i, expected) in reference.enumerated() {
                #expect(abs(Int(image[i]) - Int(expected)) <= 2)
            }
        }
    }
}
