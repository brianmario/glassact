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
            #expect(viewer.withMetalSources { _, overlay, native0, native1, _ in
                overlay == nil && native0 != nil && native1 == nil
            } == true)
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
            #expect(s.viewer.stats.videoResyncDrops == 1)
            #expect(s.viewer.diagnosticsSnapshot().videoResyncDrops == 1)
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
            #expect(s.viewer.stats.videoResyncDrops == 1)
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

    private static func f16ToFloat(_ bits: UInt16) -> Float {
        let sign: UInt32 = (UInt32(bits) & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let frac = UInt32(bits & 0x03FF)
        if exp == 0 {
            if frac == 0 { return Float(bitPattern: sign) }
            var f = frac
            var e = 127 - 14
            while (f & 0x0400) == 0 { f <<= 1; e -= 1 }
            f &= 0x03FF
            return Float(bitPattern: sign | (UInt32(e) << 23) | (f << 13))
        }
        if exp == 31 {
            return Float(bitPattern: sign | 0x7F80_0000 | (frac << 13))
        }
        let e = UInt32(exp + (127 - 15))
        return Float(bitPattern: sign | (e << 23) | (frac << 13))
    }

    private func renderRGBA16Float(_ renderer: MetalCanvasRenderer, width: Int, height: Int) throws -> [SIMD4<Float>] {
        let device = try #require(MetalCanvasRenderer.device)
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width,
                                                           height: height, mipmapped: false)
        desc.storageMode = .private
        desc.usage = .renderTarget
        let texture = try #require(device.makeTexture(descriptor: desc))
        let stride = (width * 8 + 255) & ~255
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
        var out: [SIMD4<Float>] = []
        out.reserveCapacity(width * height)
        for row in 0..<height {
            let ptr = (bytes.contents() + row * stride).assumingMemoryBound(to: UInt16.self)
            for col in 0..<width {
                let i = col * 4
                out.append(SIMD4(Self.f16ToFloat(ptr[i]), Self.f16ToFloat(ptr[i + 1]),
                                 Self.f16ToFloat(ptr[i + 2]), Self.f16ToFloat(ptr[i + 3])))
            }
        }
        return out
    }

    private final class SizedNativeBackend: VTDecodeBackend, @unchecked Sendable {
        let width: Int
        let height: Int
        let tenBit: Bool
        let fullRange: Bool
        let bt2020PQ: Bool
        let entered = DispatchSemaphore(value: 0)
        let gate = DispatchSemaphore(value: 0)

        init(width: Int, height: Int, tenBit: Bool = false, fullRange: Bool = false, bt2020PQ: Bool = false) {
            self.width = width
            self.height = height
            self.tenBit = tenBit
            self.fullRange = fullRange
            self.bt2020PQ = bt2020PQ
        }

        func createSession(formatDescription: CMVideoFormatDescription, width: Int, height: Int,
                           scalesToRegion: Bool) -> (any VTDecodeSessionHandle)? { Handle() }
        func invalidate(session: any VTDecodeSessionHandle) {}

        func decodeFrame(session: any VTDecodeSessionHandle, formatDescription: CMVideoFormatDescription,
                         data: [UInt8]) -> VTDecodeOutcome {
            if data.first == 1 {
                entered.signal()
                guard gate.wait(timeout: .now() + 5) == .success else { return .error(-1) }
            }
            let format: OSType
            if tenBit {
                format = fullRange
                    ? kCVPixelFormatType_420YpCbCr10BiPlanarFullRange
                    : kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
            } else {
                format = fullRange
                    ? kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                    : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            }
            let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
                                         kCVPixelBufferMetalCompatibilityKey: true]
            var image: CVPixelBuffer?
            guard CVPixelBufferCreate(nil, width, height, format, attrs as CFDictionary, &image) == 0,
                  let image, CVPixelBufferLockBaseAddress(image, []) == 0 else { return .error(-1) }
            defer { CVPixelBufferUnlockBaseAddress(image, []) }
            if tenBit {
                let y10 = UInt16(data[1]) | (UInt16(data[2]) << 8)
                let y16 = y10 << 6
                let uv16: UInt16 = 512 << 6
                let yBase = CVPixelBufferGetBaseAddressOfPlane(image, 0)!.assumingMemoryBound(to: UInt16.self)
                let yWords = CVPixelBufferGetBytesPerRowOfPlane(image, 0) / 2
                for r in 0..<height {
                    for c in 0..<width { yBase[r * yWords + c] = y16 }
                }
                let uvBase = CVPixelBufferGetBaseAddressOfPlane(image, 1)!.assumingMemoryBound(to: UInt16.self)
                let uvWords = CVPixelBufferGetBytesPerRowOfPlane(image, 1) / 2
                for r in 0..<(height / 2) {
                    for c in 0..<width { uvBase[r * uvWords + c] = uv16 }
                }
                if bt2020PQ {
                    CVBufferSetAttachment(image, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_P3_D65, .shouldPropagate)
                    CVBufferSetAttachment(image, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ, .shouldPropagate)
                    CVBufferSetAttachment(image, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_2020, .shouldPropagate)
                }
            } else {
                for plane in 0...1 {
                    let value = plane == 0 ? data.last! : 128
                    CVPixelBufferGetBaseAddressOfPlane(image, plane)!.initializeMemory(
                        as: UInt8.self, repeating: value, count: CVPixelBufferGetHeightOfPlane(image, plane)
                            * CVPixelBufferGetBytesPerRowOfPlane(image, plane))
                }
            }
            return .image(image)
        }
    }

    @Test func twoSlotConcurrentNativeDecodeMetalCompositeAndPerRegionReveal() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let config = try #require(Self.encoded?.config)
        let queue = DispatchQueue(label: "test.metal.tandem8")
        // Slot 0: top half 192×64 video-range; Slot 1: bottom half 192×64 full-range.
        let b0 = SizedNativeBackend(width: 192, height: 64, fullRange: false)
        let b1 = SizedNativeBackend(width: 192, height: 64, fullRange: true)
        defer { b0.gate.signal(); b1.gate.signal() }
        let dec0 = VTRegionDecoder(backend: b0)
        let dec1 = VTRegionDecoder(backend: b1)
        let nextSlot = Mutex(0)
        let decoders = ViewerVideoDecoders(caps: WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.videoMultiRegion) { _ in
            let idx = nextSlot.withLock { v -> Int in defer { v += 1 }; return v }
            return idx == 0 ? dec0 : dec1
        }
        let viewer = ViewerEngine(transport: CaptureTransport(), videoDecoders: decoders)
        let renderer = try #require(MetalCanvasRenderer(grid: Self.grid))
        queue.sync {
            viewer.enableNativeVideo(on: queue)
            viewer.handleControl(Self.hello, nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.start(region: 0, generation: 1, x: 0, y: 0, width: 192, height: 64,
                                                       codec: VideoCodec.hevc, config: config).encoded()), nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.start(region: 1, generation: 2, x: 0, y: 64, width: 192, height: 64,
                                                       codec: VideoCodec.hevc, config: config).encoded()), nowUS: MonotonicClock.nowUS)
            // Submit BOTH gated frames back-to-back in one video stream burst:
            // slot 0 and slot 1 must enter decodeFrame concurrently without serializing!
            viewer.handleVideo(Data(VideoMessage.frame(region: 0, generation: 1, seq: 10, sync: true,
                                                       captureUS: 10, claims: .all, data: [1, 235]).encoded()), nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.frame(region: 1, generation: 2, seq: 11, sync: true,
                                                       captureUS: 11, claims: .all, data: [1, 128]).encoded()), nowUS: MonotonicClock.nowUS)
        }
        try #require(b0.entered.wait(timeout: .now() + 2) == .success, "slot 0 must start decoding")
        try #require(b1.entered.wait(timeout: .now() + 2) == .success, "slot 1 must decode concurrently while slot 0 is in flight")
        b1.gate.signal()
        b0.gate.signal()

        let end = DispatchTime.now() + .seconds(3)
        while DispatchTime.now() < end && queue.sync(execute: { viewer.stats.videoFramesApplied < 2 }) {
            Thread.sleep(forTimeInterval: 0.001)
        }
        try #require(queue.sync { viewer.stats.videoFramesApplied == 2 })

        try queue.sync {
            #expect(viewer.overlayVisibleTileCount == 6)
            #expect(renderer.prepare(from: viewer) == .ready)
            #expect(renderer.activeNativeVideoSlots == 2)
            #expect(renderer.uploadedTiles == 0, "both halves composite natively with zero CPU upload")
            #expect(viewer.withMetalSources { _, overlay, n0, n1, _ in
                overlay == nil && n0 != nil && n1 != nil
            } == true)

            let image = try render(renderer)
            // Top half (slot 0, video-range Y=235 -> 255)
            #expect(image[(10 * 192 + 10) * 4] == 255)
            // Bottom half (slot 1, full-range Y=128 -> 128)
            #expect(abs(Int(image[(74 * 192 + 10) * 4]) - 128) <= 1)

            // Non-integer downscale across the y=63/64 seam blends slot 0 and slot 1 cleanly.
            let down = try render(renderer, width: 127, height: 85)
            #expect(down[(5 * 127 + 10) * 4] == 255)
            #expect(abs(Int(down[(70 * 127 + 10) * 4]) - 128) <= 2)

            // REVEAL on region 0 must not disturb region 1's tiles (even if bit 3 is set in bitmap).
            viewer.handleVideo(Data(VideoMessage.reveal(region: 0, generation: 1, tiles: [0b0000_1001]).encoded()),
                               nowUS: MonotonicClock.nowUS)
            #expect(viewer.overlayVisibleTileCount == 5, "only tile 0 (slot 0) revealed; tile 3 (slot 1) kept")
            #expect(renderer.prepare(from: viewer) == .ready)
            let afterReveal = try render(renderer)
            #expect(afterReveal[0] == 0, "tile 0 back to lossless black canvas")
            #expect(abs(Int(afterReveal[(74 * 192 + 10) * 4]) - 128) <= 1, "tile 3 still shows slot 1 video")

            // STOP both slots and verify CPU fallback materializes both frames at their exact origins.
            viewer.handleVideo(Data(VideoMessage.stop(region: 0, generation: 1, reveal: []).encoded()), nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.stop(region: 1, generation: 2, reveal: []).encoded()), nowUS: MonotonicClock.nowUS)
            #expect(viewer.withPresentSources { _, overlay, shows in
                !shows(0) && shows(1) && shows(3)
                    && overlay?[(10 * 192 + 70) * 4] == 255
                    && abs(Int(overlay?[(74 * 192 + 10) * 4] ?? 0) - 128) <= 1
            } == true)
        }
    }

    @Test func twoSlotNativeP010PQHDRComposite() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let config = try #require(Self.encoded?.config)
        let queue = DispatchQueue(label: "test.metal.tandem10")
        // Slot 0: P010 video-range BT.2020 PQ (~1000 nits -> Y10 ≈ 725 -> ~4.9 EDR)
        // Slot 1: P010 full-range BT.2020 PQ (~203 nits SDR white -> Y10 = 594 -> ~1.0 EDR)
        let b0 = SizedNativeBackend(width: 192, height: 64, tenBit: true, fullRange: false, bt2020PQ: true)
        let b1 = SizedNativeBackend(width: 192, height: 64, tenBit: true, fullRange: true, bt2020PQ: true)
        let dec0 = VTRegionDecoder(backend: b0)
        let dec1 = VTRegionDecoder(backend: b1)
        let nextSlot = Mutex(0)
        let decoders = ViewerVideoDecoders(caps: WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.videoMultiRegion) { _ in
            let idx = nextSlot.withLock { v -> Int in defer { v += 1 }; return v }
            return idx == 0 ? dec0 : dec1
        }
        let viewer = ViewerEngine(transport: CaptureTransport(), videoDecoders: decoders)
        viewer.requestedColorCaps = WireCaps.colorAll
        let renderer = try #require(MetalCanvasRenderer(grid: Self.grid, colorMode: .p3HDR10))
        let helloHDR = Data(ControlMessage.hello(
            ver: WireVersion.current, width: 192, height: 128, tileSize: 64,
            pixfmt: PixelFormat.rgb10a2, caps: WireCaps.colorAll | WireCaps.videoMultiRegion).encoded())

        // Video-range P010 Y for PQ 0.7518 (1000 nits): 64 + 876 * 0.7518 ≈ 723.
        let y0: UInt16 = 723
        // Full-range P010 Y for PQ 0.5807 (203 nits): 1023 * 0.5807 ≈ 594.
        let y1: UInt16 = 594
        queue.sync {
            viewer.enableNativeVideo(on: queue)
            viewer.handleControl(helloHDR, nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.start(region: 0, generation: 1, x: 0, y: 0, width: 192, height: 64,
                                                       codec: VideoCodec.hevc, config: config).encoded()), nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.start(region: 1, generation: 2, x: 0, y: 64, width: 192, height: 64,
                                                       codec: VideoCodec.hevc, config: config).encoded()), nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.frame(region: 0, generation: 1, seq: 10, sync: true, captureUS: 10,
                                                       claims: .all, data: [0, UInt8(y0 & 0xFF), UInt8(y0 >> 8)]).encoded()), nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.frame(region: 1, generation: 2, seq: 11, sync: true, captureUS: 11,
                                                       claims: .all, data: [0, UInt8(y1 & 0xFF), UInt8(y1 >> 8)]).encoded()), nowUS: MonotonicClock.nowUS)
        }
        let end = DispatchTime.now() + .seconds(3)
        while DispatchTime.now() < end && queue.sync(execute: { viewer.stats.videoFramesApplied < 2 }) {
            Thread.sleep(forTimeInterval: 0.001)
        }
        try #require(queue.sync { viewer.stats.videoFramesApplied == 2 })

        try queue.sync {
            #expect(renderer.prepare(from: viewer) == .ready)
            #expect(renderer.activeNativeVideoSlots == 2)
            #expect(renderer.uploadedTiles == 0)
            let hdr = try renderRGBA16Float(renderer, width: 192, height: 128)
            let topPx = hdr[20 * 192 + 20]
            let botPx = hdr[90 * 192 + 20]
            #expect(topPx.x > 4.4 && topPx.x < 5.4, "slot 0 PQ 1000-nit highlight should render ~4.93 EDR, got \(topPx.x)")
            #expect(abs(botPx.x - 1.0) < 0.05, "slot 1 PQ 203-nit white should render ~1.0 EDR, got \(botPx.x)")
        }
    }

    private final class BGRANativeBackend: VTDecodeBackend, @unchecked Sendable {
        let width: Int
        let height: Int

        init(width: Int, height: Int) {
            self.width = width
            self.height = height
        }

        func createSession(formatDescription: CMVideoFormatDescription, width: Int, height: Int,
                           scalesToRegion: Bool) -> (any VTDecodeSessionHandle)? { Handle() }
        func invalidate(session: any VTDecodeSessionHandle) {}

        func decodeFrame(session: any VTDecodeSessionHandle, formatDescription: CMVideoFormatDescription,
                         data: [UInt8]) -> VTDecodeOutcome {
            guard data.count >= 3 else { return .error(-1) }
            let attrs: [CFString: Any] = [
                kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
                kCVPixelBufferMetalCompatibilityKey: true,
            ]
            var image: CVPixelBuffer?
            guard CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA,
                                      attrs as CFDictionary, &image) == kCVReturnSuccess,
                  let image,
                  CVPixelBufferLockBaseAddress(image, []) == kCVReturnSuccess,
                  let base = CVPixelBufferGetBaseAddress(image)
            else { return .error(-1) }
            defer { CVPixelBufferUnlockBaseAddress(image, []) }
            let stride = CVPixelBufferGetBytesPerRow(image)
            let b = data[0], g = data[1], r = data[2]
            for row in 0..<height {
                let rowPtr = base.advanced(by: row * stride).assumingMemoryBound(to: UInt8.self)
                for col in 0..<width {
                    rowPtr[col * 4] = b
                    rowPtr[col * 4 + 1] = g
                    rowPtr[col * 4 + 2] = r
                    rowPtr[col * 4 + 3] = 255
                }
            }
            return .image(image)
        }
    }

    @Test func nativeBGRA8SlotRGBMaskCompositeAndMaterialization() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let config = try #require(Self.encoded?.config)
        let queue = DispatchQueue(label: "test.metal.bgra8")
        // Slot 0: right 128×64 top strip in native BGRA8 at non-zero origin (64, 0)
        // Slot 1: full 192×64 bottom half in native BGRA8 at origin (0, 64)
        let b0 = BGRANativeBackend(width: 128, height: 64)
        let b1 = BGRANativeBackend(width: 192, height: 64)
        let dec0 = VTRegionDecoder(backend: b0)
        let dec1 = VTRegionDecoder(backend: b1)
        let nextSlot = Mutex(0)
        let decoders = ViewerVideoDecoders(caps: WireCaps.videoHEVC | WireCaps.videoMultiRegion) { _ in
            let idx = nextSlot.withLock { v -> Int in defer { v += 1 }; return v }
            return idx == 0 ? dec0 : dec1
        }
        let viewer = ViewerEngine(transport: CaptureTransport(), videoDecoders: decoders)
        let renderer = try #require(MetalCanvasRenderer(grid: Self.grid))

        var tile0 = [UInt8](repeating: 255, count: 64 * 64 * 4)
        for p in 0..<(64 * 64) {
            tile0[p * 4] = 17      // B
            tile0[p * 4 + 1] = 91  // G
            tile0[p * 4 + 2] = 203 // R
        }

        queue.sync {
            viewer.enableNativeVideo(on: queue)
            viewer.handleControl(Self.hello, nowUS: MonotonicClock.nowUS)
            viewer.handleDatagram(makeDatagram(seq: 1, records: [(0, tile0)]), nowUS: 1)
            viewer.handleVideo(Data(VideoMessage.start(
                region: 0, generation: 1, x: 64, y: 0, width: 128, height: 64,
                codec: VideoCodec.hevc, config: config).encoded()), nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.start(
                region: 1, generation: 2, x: 0, y: 64, width: 192, height: 64,
                codec: VideoCodec.hevc, config: config).encoded()), nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.frame(
                region: 0, generation: 1, seq: 10, sync: true, captureUS: 10,
                claims: .all, data: [33, 144, 222]).encoded()), nowUS: MonotonicClock.nowUS)
            viewer.handleVideo(Data(VideoMessage.frame(
                region: 1, generation: 2, seq: 11, sync: true, captureUS: 11,
                claims: .all, data: [210, 55, 88]).encoded()), nowUS: MonotonicClock.nowUS)
        }

        let end = DispatchTime.now() + .seconds(3)
        while DispatchTime.now() < end && queue.sync(execute: { viewer.stats.videoFramesApplied < 2 }) {
            Thread.sleep(forTimeInterval: 0.001)
        }
        try #require(queue.sync { viewer.stats.videoFramesApplied == 2 })

        try queue.sync {
            #expect(renderer.prepare(from: viewer) == .ready)
            #expect(renderer.activeNativeVideoSlots == 2)
            // Initial prime uploads only tile 0 (lossless canvas); the 5 native BGRA8 video tiles upload 0 bytes.
            #expect(renderer.uploadedTiles == 1)
            let image = try render(renderer)

            // Tile 0 (lossless canvas): exact (17, 91, 203, 255)
            let pCanvas = (10 * 192 + 10) * 4
            #expect(Array(image[pCanvas..<(pCanvas + 4)]) == [17, 91, 203, 255])

            // Slot 0 native BGRA8 at (x=64, y=0): exact (33, 144, 222, 255)
            let pSlot0 = (10 * 192 + 100) * 4
            #expect(Array(image[pSlot0..<(pSlot0 + 4)]) == [33, 144, 222, 255])

            // Slot 1 native BGRA8 at (x=0, y=64): exact (210, 55, 88, 255)
            let pSlot1 = (90 * 192 + 100) * 4
            #expect(Array(image[pSlot1..<(pSlot1 + 4)]) == [210, 55, 88, 255])

            // Materialize both native BGRA8 slots into CPU overlay via `withPresentSources` (`copyPixels`).
            #expect(viewer.withPresentSources { _, overlay, shows in
                guard let overlay else { return false }
                return !shows(0) && shows(1) && shows(3)
                    && overlay[pSlot0] == 33 && overlay[pSlot0 + 1] == 144 && overlay[pSlot0 + 2] == 222
                    && overlay[pSlot1] == 210 && overlay[pSlot1 + 1] == 55 && overlay[pSlot1 + 2] == 88
            } == true)
        }
    }
}
