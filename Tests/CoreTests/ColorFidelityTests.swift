import CoreGraphics
import CoreVideo
import Foundation
import GlassActSync
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import IOSurface
import Metal
import Testing
import VideoToolbox
@testable import GlassActCore

@Suite struct ColorFidelityTests {
    /// Pack 10-bit channels (0...1023) into little-endian RGB10A2 ('l10r': A[31:30] R[29:20] G[19:10] B[9:0]).
    private static func packRGB10A2(r: UInt32, g: UInt32, b: UInt32, a: UInt32 = 3) -> UInt32 {
        ((a & 0x3) << 30) | ((r & 0x3FF) << 20) | ((g & 0x3FF) << 10) | (b & 0x3FF)
    }

    private static func unpackRGB10A2(_ word: UInt32) -> (r: Int, g: Int, b: Int, a: Int) {
        (Int((word >> 20) & 0x3FF), Int((word >> 10) & 0x3FF), Int(word & 0x3FF), Int((word >> 30) & 0x3))
    }

    /// Portable IEEE 754 binary16 -> Float32 (works on both arm64 and x86_64).
    private static func float16ToFloat(_ h: UInt16) -> Float {
        let sign = UInt32(h & 0x8000) << 16
        let exp = Int((h >> 10) & 0x1F)
        let mant = UInt32(h & 0x03FF)
        if exp == 0 {
            if mant == 0 { return Float(bitPattern: sign) }
            let val = Float(mant) / 1024.0 * powf(2.0, -14.0)
            return (h & 0x8000) != 0 ? -val : val
        }
        if exp == 31 {
            return Float(bitPattern: sign | 0x7F80_0000 | (mant << 13))
        }
        let bits = sign | (UInt32(exp + 112) << 23) | (mant << 13)
        return Float(bitPattern: bits)
    }

    /// Fill a buffer with packed 10-bit RGB10A2 smooth gradients + distinct non-8-bit values.
    private static func make10BitFrame(width: Int, height: Int, variant: Int = 0) -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        bytes.withUnsafeMutableBytes { raw in
            let words = raw.bindMemory(to: UInt32.self)
            for y in 0..<height {
                for x in 0..<width {
                    let r = UInt32((x * 1023 / max(1, width - 1) + variant * 17) & 0x3FF)
                    let g = UInt32((y * 1023 / max(1, height - 1) + variant * 29) & 0x3FF)
                    let b = UInt32(((x + y) * 1023 / max(1, width + height - 2) + variant * 7) & 0x3FF)
                    words[y * width + x] = packRGB10A2(r: r, g: g, b: b).littleEndian
                }
            }
        }
        return bytes
    }

    /// 10-bit PSNR on RGB10A2 ('l10r') buffers (peak = 1023).
    private static func psnr10Bit(_ a: [UInt8], _ b: [UInt8]) -> Double {
        precondition(a.count == b.count && a.count.isMultiple(of: 4))
        var sumSq = 0.0
        var n = 0
        a.withUnsafeBytes { ar in
            b.withUnsafeBytes { br in
                let aw = ar.bindMemory(to: UInt32.self)
                let bw = br.bindMemory(to: UInt32.self)
                for i in 0..<aw.count {
                    let pa = unpackRGB10A2(UInt32(littleEndian: aw[i]))
                    let pb = unpackRGB10A2(UInt32(littleEndian: bw[i]))
                    let dr = Double(pa.r - pb.r)
                    let dg = Double(pa.g - pb.g)
                    let db = Double(pa.b - pb.b)
                    sumSq += dr * dr + dg * dg + db * db
                    n += 3
                }
            }
        }
        let mse = sumSq / Double(n)
        return mse == 0 ? .infinity : 10.0 * log10(1023.0 * 1023.0 / mse)
    }

    // MARK: - Handshake negotiation & legacy compatibility

    @Test func legacyAndHeadlessPeersStaySRGBAndDoNotHoldHandshake() {
        // Older/headless Viewer (requestedColorCaps = 0) connecting to HDR-capable Host stays sRGB8.
        let link = InProcLink()
        let host = HostEngine(width: 256, height: 128, transport: link.a, colorMode: .sRGB8)
        host.offeredColorCaps = WireCaps.colorAll
        var colorUpgradeRequested: ColorMode?
        host.onColorModeRequested = { colorUpgradeRequested = $0 }
        let viewer = ViewerEngine(transport: link.b)
        #expect(viewer.requestedColorCaps == 0)

        link.a.onControl = { host.handleControl($0, nowUS: link.nowUS) }
        link.b.onControl = { viewer.handleControl($0, nowUS: link.nowUS) }
        host.start(nowUS: 0)
        link.advance(toUS: 200_000)

        #expect(host.state == .running)
        #expect(viewer.state == .running)
        #expect(host.negotiatedColorMode == .sRGB8)
        #expect(viewer.colorMode == .sRGB8)
        #expect(colorUpgradeRequested == nil)
        #expect(viewer.hostOfferedColorCaps == WireCaps.colorAll)

        // Older Host (offeredColorCaps = 0) with HDR-requesting Viewer stays sRGB8.
        let link2 = InProcLink()
        let oldHost = HostEngine(width: 256, height: 128, transport: link2.a, colorMode: .sRGB8)
        let newViewer = ViewerEngine(transport: link2.b)
        newViewer.requestedColorCaps = WireCaps.colorAll
        link2.a.onControl = { oldHost.handleControl($0, nowUS: link2.nowUS) }
        link2.b.onControl = { newViewer.handleControl($0, nowUS: link2.nowUS) }
        oldHost.start(nowUS: 0)
        link2.advance(toUS: 200_000)

        #expect(oldHost.state == .running)
        #expect(newViewer.state == .running)
        #expect(newViewer.colorMode == .sRGB8)
        #expect(newViewer.hostOfferedColorCaps == 0)
    }

    @Test func preFinalizationOfferTracksHostCapabilitiesAcrossFinalizedHello() {
        // Simulate real Mac/iPad Viewer with Automatic (Display P3) and native geometry
        // connecting to an HDR-capable Host: initial HELLO offers colorAll with pixfmt=1,
        // final HELLO runs p3_8 (requiredCaps = colorP3 only), yet viewer.hostOfferedColorCaps
        // must still remember colorAll so launcher badges/settings know the Host supports 10-bit/HDR.
        let link = InProcLink()
        var host = HostEngine(width: 256, height: 128, transport: link.a, colorMode: .sRGB8)
        host.offeredColorCaps = WireCaps.colorAll

        let viewer = ViewerEngine(transport: link.b)
        viewer.requestedColorCaps = WireCaps.colorP3
        viewer.requestedGeometry = (mode: GeometryMode.native, widthPoints: 256, heightPoints: 128, scale: 1)

        var seenColorModes: [ColorMode] = []
        viewer.onColorModeChanged = { seenColorModes.append($0) }

        host.onResizeRequested = { _, _, _, _ in
            let negotiated = host.negotiatedColorMode
            #expect(negotiated == .p3_8)
            let rebuilt = HostEngine(width: 256, height: 128, transport: link.a, colorMode: negotiated)
            rebuilt.extraHelloCaps = WireCaps.geometryFinal
            host = rebuilt
            link.a.onControl = { host.handleControl($0, nowUS: link.nowUS) }
            host.start(nowUS: link.nowUS)
        }
        link.a.onControl = { host.handleControl($0, nowUS: link.nowUS) }
        link.b.onControl = { viewer.handleControl($0, nowUS: link.nowUS) }

        host.start(nowUS: 0)
        link.advance(toUS: 300_000)

        #expect(host.state == .running)
        #expect(viewer.state == .running)
        #expect(viewer.colorMode == .p3_8)
        #expect(seenColorModes == [.p3_8])
        #expect(viewer.hostCaps & WireCaps.colorAll == WireCaps.colorP3)
        #expect(viewer.hostOfferedColorCaps == WireCaps.colorAll)
    }

    @Test func colorUpgradeWithoutGeometryRequestHoldsAndReoffersPixfmt2() {
        let link = InProcLink()
        var host = HostEngine(width: 256, height: 128, transport: link.a, colorMode: .sRGB8)
        host.offeredColorCaps = WireCaps.colorAll

        let viewer = ViewerEngine(transport: link.b)
        viewer.requestedColorCaps = WireCaps.colorAll

        var requestedUpgrade: ColorMode?
        var viewerModes: [ColorMode] = []
        viewer.onColorModeChanged = { viewerModes.append($0) }

        host.onColorModeRequested = { mode in
            requestedUpgrade = mode
            let rebuilt = HostEngine(width: 256, height: 128, transport: link.a, colorMode: mode)
            rebuilt.extraHelloCaps = WireCaps.geometryFinal
            host = rebuilt
            link.a.onControl = { host.handleControl($0, nowUS: link.nowUS) }
            host.start(nowUS: link.nowUS)
        }
        link.a.onControl = { host.handleControl($0, nowUS: link.nowUS) }
        link.b.onControl = { viewer.handleControl($0, nowUS: link.nowUS) }

        host.start(nowUS: 0)
        link.advance(toUS: 300_000)

        #expect(requestedUpgrade == .p3HDR10)
        #expect(host.state == .running)
        #expect(viewer.state == .running)
        #expect(viewer.colorMode == .p3HDR10)
        #expect(viewerModes == [.p3_8, .p3HDR10])
    }

    @Test func unnegotiatedPixfmt2FailsViewerCleanly() {
        let transport = CaptureTransport()
        let viewer = ViewerEngine(transport: transport)
        viewer.requestedColorCaps = WireCaps.colorP3 // did not request color10Bit
        let badHello = ControlMessage.hello(
            ver: WireVersion.current, width: 128, height: 128, tileSize: 64,
            pixfmt: PixelFormat.rgb10a2, caps: WireCaps.colorP3 | WireCaps.color10Bit
        )
        viewer.handleControl(Data(badHello.encoded()), nowUS: 0)
        #expect(viewer.state == .failed)
    }

    // MARK: - Lossless convergence (INV-8), codec gating, resize & mid-session switches

    @Test(arguments: [ColorMode.p3_8, ColorMode.p3_10, ColorMode.p3HDR10])
    func fullLoopConvergesBitExactUnderLossWithDeltaCacheAndScroll(mode: ColorMode) throws {
        var faults = FaultConfig()
        faults.dropPermille = 50
        faults.dupPermille = 10
        faults.reorderPermille = 100
        faults.latencyMinUS = 20_000
        faults.latencyMaxUS = 80_000
        faults.seed = 42
        let h = Harness(width: 320, height: 256, faults: faults, colorMode: mode, fastLink: true)
        #expect(h.viewer.colorMode == mode)

        // Frame 1: full 10-bit or 8-bit frame.
        h.frame.bytes = Self.make10BitFrame(width: 320, height: 256, variant: 1)
        h.encodeFrame()
        #expect(h.settle(), "initial frame must converge bit-exact in \(mode)")
        #expect(h.canvasMatchesFrame())

        // Frame 2: small sub-rect mutation to exercise DELTA on 10-bit words.
        var mutated = h.frame.bytes
        mutated.withUnsafeMutableBytes { raw in
            let words = raw.bindMemory(to: UInt32.self)
            for y in 70..<88 {
                for x in 70..<102 {
                    words[y * 320 + x] = Self.packRGB10A2(r: 513, g: 771, b: 1021).littleEndian
                }
            }
        }
        h.frame.bytes = mutated
        h.encodeFrame(dirtyRects: [DirtyRect(x: 70, y: 70, width: 32, height: 18)])
        #expect(h.settle(), "DELTA sub-rect must converge bit-exact in \(mode)")
        #expect(h.canvasMatchesFrame())

        // Frame 3: shift content vertically by 16 px to exercise SCROLL on 10-bit words.
        var scrolled = [UInt8](repeating: 0, count: 320 * 256 * 4)
        for y in 0..<(256 - 16) {
            let srcOff = (y + 16) * 320 * 4
            let dstOff = y * 320 * 4
            scrolled[dstOff..<(dstOff + 320 * 4)] = h.frame.bytes[srcOff..<(srcOff + 320 * 4)]
        }
        // Newly exposed bottom strip with distinct non-8-bit values.
        scrolled.withUnsafeMutableBytes { raw in
            let words = raw.bindMemory(to: UInt32.self)
            for y in (256 - 16)..<256 {
                for x in 0..<320 {
                    words[y * 320 + x] = Self.packRGB10A2(r: UInt32(x * 3 & 0x3FF), g: 615, b: 129).littleEndian
                }
            }
        }
        h.frame.bytes = scrolled
        h.encodeFrame()
        #expect(h.settle(), "scrolled frame must converge bit-exact in \(mode)")
        #expect(h.canvasMatchesFrame())

        // Frame 4: revert back to Frame 1 to exercise CACHE REF hits on 10-bit words.
        h.frame.bytes = Self.make10BitFrame(width: 320, height: 256, variant: 1)
        h.encodeFrame()
        #expect(h.settle(), "cache-hit frame must converge bit-exact in \(mode)")
        #expect(h.canvasMatchesFrame())

        if mode.is10Bit {
            #expect(h.host.stats.webpProbes == 0, "VP8L probes must be skipped in 10-bit mode")
        }
    }

    @Test func tenBitGatesOffVP8LLossyTilesLossyFirstPaintAndAV1WhileP38KeepsThem() {
        let av1ViewerDecoders = ViewerVideoDecoders(
            caps: WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoReducedFrames,
            decoder: { _ in MockVideoDecoder() }
        )
        // 10-bit session with AV1 + HEVC offered, WITHOUT `videoAV1_10Bit` (released Viewer):
        // AV1, lossy tiles, reduced frames, VP8L all gated off.
        let h10 = Harness(
            width: 320, height: 256, video: true,
            hostCodecs: [VideoCodec.av1, VideoCodec.hevc],
            encoderFactory: { MockVideoEncoder(codecID: $0) },
            viewerDecoders: av1ViewerDecoders,
            hostAV1FromGlassAct: true,
            colorMode: .p3_10,
            fastLink: true
        )
        #expect(h10.host.negotiatedVideoCodecs == [VideoCodec.hevc])
        #expect(h10.host.allowedVideoCodecs == [VideoCodec.hevc])
        #expect(!h10.host.lossyTilesNegotiated)
        #expect(!h10.host.reducedFramesNegotiated)

        // With `videoAV1_10Bit` advertised by the Viewer: Glass Act's hybrid Host negotiates
        // 10-bit AV1 ahead of HEVC in both `.p3_10` and `.p3HDR10`, while keeping reduced frames
        // and lossy VP8 tiles disabled.
        let av1TenBitDecoders = ViewerVideoDecoders(
            caps: WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct
                | WireCaps.videoReducedFrames | WireCaps.videoAV1_10Bit,
            decoder: { _ in MockVideoDecoder() }
        )
        for mode in [ColorMode.p3_10, .p3HDR10] {
            let h10AV1 = Harness(
                width: 320, height: 256, video: true,
                hostCodecs: [VideoCodec.av1, VideoCodec.hevc],
                encoderFactory: { MockVideoEncoder(codecID: $0) },
                viewerDecoders: av1TenBitDecoders,
                hostAV1FromGlassAct: true,
                colorMode: mode,
                fastLink: true
            )
            #expect(h10AV1.host.negotiatedVideoCodecs == [VideoCodec.av1, VideoCodec.hevc], "\(mode)")
            #expect(h10AV1.host.allowedVideoCodecs == [VideoCodec.av1, VideoCodec.hevc], "\(mode)")
            #expect(!h10AV1.host.lossyTilesNegotiated)
            #expect(!h10AV1.host.reducedFramesNegotiated)
        }

        // Video-less 10-bit cold start must skip lossy first paint (codec 3) and never emit WEBPL/WEBP tiles.
        let cap10 = CaptureTransport()
        let host10 = HostEngine(width: 128, height: 128, transport: cap10, colorMode: .p3_10)
        host10.assumeFastLinkForTests()
        host10.coldStartKeyframes = true
        host10.start(nowUS: 0)
        let ok10 = ControlMessage.helloOK(
            ver: WireVersion.current,
            caps: WireCaps.colorP3 | WireCaps.color10Bit | WireCaps.lossyTiles,
            geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 0
        )
        host10.handleControl(Data(ok10.encoded()), nowUS: 1_000)
        #expect(!host10.lossyTilesNegotiated)
        let f10 = Self.make10BitFrame(width: 128, height: 128, variant: 3)
        f10.withUnsafeBytes {
            host10.encodeTick(frame: $0, bytesPerRow: 128 * 4, dirtyRects: nil,
                              captureTimestampUS: 2_000, nowUS: 2_000)
        }
        #expect(host10.stats.webpProbes == 0)
        var vDeframer = VideoDeframer()
        for chunk in cap10.sentVideo { vDeframer.append(chunk) }
        while let event = vDeframer.next() {
            if case let .message(.keyframe(_, _, _, _, _, codec, _)) = event {
                #expect(codec != KeyframeCodec.webpLossyStriped, "10-bit cold start must not emit lossy WebP first paint")
            }
        }
        for d in cap10.sentDatagrams {
            _ = d.withUnsafeBytes { raw in
                Datagram.parse(raw) { _, rec in
                    #expect(rec.opcode != Opcode.webpl && rec.opcode != Opcode.webp)
                }
            }
        }

        // Display P3 8-bit keeps AV1, reduced frames, and lossy tiles active.
        let hP3 = Harness(
            width: 320, height: 256, video: true,
            hostCodecs: [VideoCodec.av1, VideoCodec.hevc],
            encoderFactory: { MockVideoEncoder(codecID: $0) },
            viewerDecoders: av1ViewerDecoders,
            hostAV1FromGlassAct: true,
            colorMode: .p3_8,
            fastLink: true
        )
        #expect(hP3.host.negotiatedVideoCodecs == [VideoCodec.av1, VideoCodec.hevc])
        #expect(hP3.host.lossyTilesNegotiated)
        #expect(hP3.host.reducedFramesNegotiated)
    }

    @Test func tenBitResizeSeedPreservesPackedWordsAndMidSessionModeSwitchesConverge() throws {
        let h = Harness(width: 128, height: 128, colorMode: .p3HDR10, viewerColorCaps: WireCaps.colorAll, fastLink: true)
        // Fill uniform 10-bit word whose 8-bit bytes are distinct (so 8-bit interpolation would corrupt it if scaled).
        let word = Self.packRGB10A2(r: 594, g: 769, b: 311).littleEndian
        h.frame.bytes.withUnsafeMutableBytes { raw in
            let w = raw.bindMemory(to: UInt32.self)
            for i in 0..<w.count { w[i] = word }
        }
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())

        // In-session 10-bit resize (128x128 -> 256x192): before any new tiles arrive,
        // the temporary resize seed must preserve exact packed 10-bit words via nearest-neighbor.
        h.reconfigure(width: 256, height: 192, colorMode: .p3HDR10)
        #expect(h.viewer.colorMode == .p3HDR10)
        let seedPreserved = h.viewer.withCanvas { canvas -> Bool in
            let words = canvas.bindMemory(to: UInt32.self)
            return words.count == 256 * 192 && words.allSatisfy { $0 == word }
        }
        #expect(seedPreserved == true, "10-bit resize seed must preserve packed RGB10A2 words")

        // New 256x192 frame converges exact.
        h.frame.bytes = Self.make10BitFrame(width: 256, height: 192, variant: 2)
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())

        // Mid-session step-down across all tiers: p3HDR10 -> p3_10 -> p3_8 -> sRGB8.
        for nextMode in [ColorMode.p3_10, .p3_8, .sRGB8] {
            h.reconfigure(width: 256, height: 192, colorMode: nextMode)
            #expect(h.viewer.colorMode == nextMode)
            h.frame.bytes = Self.make10BitFrame(width: 256, height: 192, variant: Int(nextMode.rawValue) + 5)
            h.encodeFrame()
            #expect(h.settle(), "mid-session switch to \(nextMode) must converge bit-exact")
            #expect(h.canvasMatchesFrame())
        }
    }

    // MARK: - Real Hardware VideoToolbox Main10 -> P010 & 'l10r' round-trip

    @Test(arguments: [ColorMode.p3_10, ColorMode.p3HDR10])
    func videoToolboxMain10RoundTripCPUAndNativeP010(mode: ColorMode) throws {
        let width = 320
        let height = 192
        let queue = DispatchQueue(label: "test.vt.main10.\(mode.rawValue)")
        let encoder = VTHEVCRegionEncoder(callbackQueue: queue)
        encoder.setColorMode(mode)

        let delivered = Mutex<[(data: [UInt8], sync: Bool, config: [UInt8]?)]>([])
        let frameCount = 4
        let done = DispatchSemaphore(value: 0)
        let started = encoder.start(width: width, height: height) { data, sync, config in
            let count = delivered.withLock { list -> Int in
                list.append((data, sync, config))
                return list.count
            }
            if count == frameCount { done.signal() }
        }
        try #require(started, "VT HEVC Main10 must start for \(mode)")
        defer { encoder.stop() }

        let frames = (0..<frameCount).map { Self.make10BitFrame(width: width, height: height, variant: $0) }
        for (i, frame) in frames.enumerated() {
            frame.withUnsafeBytes { encoder.encode(bgra: $0, forceSync: i == 0, timeUS: UInt64(i) * 16_667) }
        }
        try #require(done.wait(timeout: .now() + 15) == .success)
        let packets = delivered.withLock { $0 }
        let config = try #require(packets.first?.config)
        #expect(packets[0].sync)

        // 1. CPU 'l10r' decode path.
        let cpuDecoder = VTRegionDecoder()
        cpuDecoder.setColorMode(mode)
        try #require(cpuDecoder.start(codec: VideoCodec.hevc, config: config, width: width, height: height))
        defer { cpuDecoder.stop() }
        var lastPSNR = 0.0
        for (i, pkt) in packets.enumerated() {
            var decoded = false
            #expect(cpuDecoder.decode(pkt.data, sync: pkt.sync) { pixels, stride in
                decoded = true
                let tight = tightPixels(pixels, bytesPerRow: stride, width: width, height: height)
                lastPSNR = Self.psnr10Bit(frames[i], tight)
            })
            #expect(decoded)
        }
        #expect(lastPSNR > 28.0, "Main10 CPU 'l10r' PSNR too low for \(mode): \(lastPSNR) dB")

        // 2. Native P010 decode path + VUI color tags + CPU copyPixels materialization.
        let nativeDecoder = VTRegionDecoder()
        nativeDecoder.setColorMode(mode)
        nativeDecoder.setNativeOutput(true)
        try #require(nativeDecoder.start(codec: VideoCodec.hevc, config: config, width: width, height: height))
        defer { nativeDecoder.stop() }

        let nativeQueue = DispatchQueue(label: "test.vt.main10.native.\(mode.rawValue)")
        let gotNative = DispatchSemaphore(value: 0)
        let nativeHolder = Mutex<NativeVideoFrame?>(nil)
        let submitted = nativeDecoder.submitNative(packets[0].data, sync: true, nowUS: MonotonicClock.nowUS,
                                                   callbackQueue: nativeQueue) { frame in
            nativeHolder.withLock { $0 = frame }
            gotNative.signal()
        }
        try #require(submitted)
        try #require(gotNative.wait(timeout: .now() + 5) == .success)
        let nativeFrame = try #require(nativeHolder.withLock { $0 })
        #expect(nativeFrame.is10Bit, "Main10 native decode must output 10-bit P010")
        #expect(nativeFrame.isPQ == mode.isHDR, "HEVC VUI PQ transfer tag must match \(mode)")

        // Materialize P010 -> 'l10r' overlay and verify 10-bit accuracy.
        let grid = TileGrid(width: width, height: height)
        var overlay = [UInt8](repeating: 0, count: width * height * 4)
        let copied = overlay.withUnsafeMutableBytes { nativeFrame.copyPixels(into: $0, grid: grid, colorMode: mode) }
        #expect(copied)
        let p010PSNR = Self.psnr10Bit(frames[0], overlay)
        #expect(p010PSNR > 28.0, "P010 -> RGB10A2 copyPixels PSNR too low for \(mode): \(p010PSNR) dB")
    }

    // MARK: - Real Metal GPU readback: 10-bit SDR & PQ->linear EDR + 4-tap downscale

    private func renderUInt32(_ renderer: MetalCanvasRenderer, pixelFormat: MTLPixelFormat,
                              width: Int, height: Int) throws -> [UInt32] {
        let device = try #require(MetalCanvasRenderer.device)
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: pixelFormat, width: width,
                                                            height: height, mipmapped: false)
        desc.storageMode = .private
        desc.usage = .renderTarget
        let texture = try #require(device.makeTexture(descriptor: desc))
        let stride = (width * 4 + 255) & ~255
        let buffer = try #require(device.makeBuffer(length: stride * height, options: .storageModeShared))
        let cmd = try #require(renderer.encode(into: texture))
        let blit = try #require(cmd.makeBlitCommandEncoder())
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(),
                  sourceSize: .init(width: width, height: height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: stride,
                  destinationBytesPerImage: stride * height)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        try #require(cmd.status == .completed)
        var out: [UInt32] = []
        out.reserveCapacity(width * height)
        for row in 0..<height {
            let ptr = (buffer.contents() + row * stride).assumingMemoryBound(to: UInt32.self)
            out.append(contentsOf: UnsafeBufferPointer(start: ptr, count: width))
        }
        return out
    }

    private func renderRGBA16Float(_ renderer: MetalCanvasRenderer, width: Int, height: Int) throws -> [SIMD4<Float>] {
        let device = try #require(MetalCanvasRenderer.device)
        let desc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba16Float, width: width,
                                                            height: height, mipmapped: false)
        desc.storageMode = .private
        desc.usage = .renderTarget
        let texture = try #require(device.makeTexture(descriptor: desc))
        let stride = (width * 8 + 255) & ~255
        let buffer = try #require(device.makeBuffer(length: stride * height, options: .storageModeShared))
        let cmd = try #require(renderer.encode(into: texture))
        let blit = try #require(cmd.makeBlitCommandEncoder())
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(),
                  sourceSize: .init(width: width, height: height, depth: 1),
                  to: buffer, destinationOffset: 0, destinationBytesPerRow: stride,
                  destinationBytesPerImage: stride * height)
        blit.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        try #require(cmd.status == .completed)
        var out: [SIMD4<Float>] = []
        out.reserveCapacity(width * height)
        for row in 0..<height {
            let ptr = (buffer.contents() + row * stride).assumingMemoryBound(to: UInt16.self)
            for x in 0..<width {
                out.append(SIMD4(
                    Self.float16ToFloat(ptr[x * 4]),
                    Self.float16ToFloat(ptr[x * 4 + 1]),
                    Self.float16ToFloat(ptr[x * 4 + 2]),
                    Self.float16ToFloat(ptr[x * 4 + 3])
                ))
            }
        }
        return out
    }

    @Test func metalTenBitSDRPreserves10BitPrecisionOnMacAndIPadTargets() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let grid = TileGrid(width: 64, height: 64)
        let renderer = try #require(MetalCanvasRenderer(grid: grid, colorMode: .p3_10))
        let viewer = ViewerEngine(transport: CaptureTransport())
        viewer.requestedColorCaps = WireCaps.colorP3 | WireCaps.color10Bit
        let hello = ControlMessage.hello(
            ver: WireVersion.current, width: 64, height: 64, tileSize: 64,
            pixfmt: PixelFormat.rgb10a2, caps: WireCaps.colorP3 | WireCaps.color10Bit
        )
        viewer.handleControl(Data(hello.encoded()), nowUS: 0)
        try #require(viewer.colorMode == .p3_10)

        // Pick 10-bit values that fall strictly between 8-bit steps (e.g. 513, 257, 771).
        let word = Self.packRGB10A2(r: 513, g: 257, b: 771).littleEndian
        var tile = [UInt8](repeating: 0, count: 64 * 64 * 4)
        tile.withUnsafeMutableBytes { raw in
            let w = raw.bindMemory(to: UInt32.self)
            for i in 0..<w.count { w[i] = word }
        }
        viewer.handleDatagram(makeDatagram(seq: 1, records: [(0, tile)]), nowUS: 1)
        #expect(renderer.prepare(from: viewer) == .ready)

        // macOS target: .bgr10a2Unorm -> exact 10-bit codewords preserved.
        let macPixels = try renderUInt32(renderer, pixelFormat: .bgr10a2Unorm, width: 64, height: 64)
        let pMac = Self.unpackRGB10A2(UInt32(littleEndian: macPixels[0]))
        #expect(pMac.r == 513 && pMac.g == 257 && pMac.b == 771)

        // iPadOS target: .rgba16Float (decodePQ must stay 0 for .p3_10 SDR!).
        let ipadPixels = try renderRGBA16Float(renderer, width: 64, height: 64)
        let pIPad = ipadPixels[0]
        #expect(abs(pIPad.x - 513.0 / 1023.0) < 0.002)
        #expect(abs(pIPad.y - 257.0 / 1023.0) < 0.002)
        #expect(abs(pIPad.z - 771.0 / 1023.0) < 0.002)
    }

    @Test func metalHDRDecodesPQToLinearEDRUncappedAndAverages4TapDownscale() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let grid = TileGrid(width: 128, height: 64)
        let renderer = try #require(MetalCanvasRenderer(grid: grid, colorMode: .p3HDR10))
        let viewer = ViewerEngine(transport: CaptureTransport())
        viewer.requestedColorCaps = WireCaps.colorAll
        let hello = ControlMessage.hello(
            ver: WireVersion.current, width: 128, height: 64, tileSize: 64,
            pixfmt: PixelFormat.rgb10a2, caps: WireCaps.colorAll
        )
        viewer.handleControl(Data(hello.encoded()), nowUS: 0)
        try #require(viewer.colorMode == .p3HDR10)

        // Tile 0 (left 64x64): Apple canonical 203-nit SDR white -> PQ 0.580692 -> code 594/1023 -> linear EDR ~1.0.
        // Tile 1 (right 64x64): ~1000-nit HDR highlight -> PQ 0.751827 -> code 769/1023 -> linear EDR ~4.93.
        let sdrWhiteWord = Self.packRGB10A2(r: 594, g: 594, b: 594).littleEndian
        let hdrPeakWord = Self.packRGB10A2(r: 769, g: 769, b: 769).littleEndian
        func fillTile(_ word: UInt32) -> [UInt8] {
            var bytes = [UInt8](repeating: 0, count: 64 * 64 * 4)
            bytes.withUnsafeMutableBytes { raw in
                let w = raw.bindMemory(to: UInt32.self)
                for i in 0..<w.count { w[i] = word }
            }
            return bytes
        }
        viewer.handleDatagram(makeDatagram(seq: 1, records: [(0, fillTile(sdrWhiteWord))]), nowUS: 1)
        viewer.handleDatagram(makeDatagram(seq: 2, records: [(1, fillTile(hdrPeakWord))]), nowUS: 2)
        #expect(renderer.prepare(from: viewer) == .ready)

        // 1:1 readback into rgba16Float.
        let full = try renderRGBA16Float(renderer, width: 128, height: 64)
        let left = full[32 * 128 + 32]
        let right = full[32 * 128 + 96]
        #expect(abs(left.x - 1.0) < 0.02, "PQ 594/1023 must map to ~1.0 EDR (203 nits), got \(left.x)")
        #expect(abs(left.y - 1.0) < 0.02 && abs(left.z - 1.0) < 0.02)
        #expect(abs(right.x - 4.93) < 0.15, "PQ 769/1023 must map to ~4.93 EDR (~1000 nits) unclamped, got \(right.x)")
        #expect(abs(right.y - 4.93) < 0.15 && abs(right.z - 4.93) < 0.15)

        // 4-tap downscale (128x64 -> 32x16): both regions remain unclamped and accurate in linear EDR.
        let down = try renderRGBA16Float(renderer, width: 32, height: 16)
        let downLeft = down[8 * 32 + 4]
        let downRight = down[8 * 32 + 24]
        #expect(abs(downLeft.x - 1.0) < 0.03)
        #expect(abs(downRight.x - 4.93) < 0.15)
    }

    @Test func metalHDRNativeP010VideoAndLosslessCanvasComposite() throws {
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let width = 128
        let height = 64
        let grid = TileGrid(width: width, height: height)

        // Encode a real HEVC Main10 PQ frame: bright ~1000-nit highlight (PQ 769/1023) across the frame.
        let encoder = VTHEVCRegionEncoder(callbackQueue: DispatchQueue(label: "test.metal.hdr.enc"))
        encoder.setColorMode(.p3HDR10)
        let encoded = Mutex<([UInt8], [UInt8])?>(nil)
        let encReady = DispatchSemaphore(value: 0)
        try #require(encoder.start(width: width, height: height) { data, _, config in
            if let config { encoded.withLock { $0 = (config, data) } }
            encReady.signal()
        })
        defer { encoder.stop() }

        let hdrWord = Self.packRGB10A2(r: 769, g: 769, b: 769).littleEndian
        var hdrFrame = [UInt8](repeating: 0, count: width * height * 4)
        hdrFrame.withUnsafeMutableBytes { raw in
            let w = raw.bindMemory(to: UInt32.self)
            for i in 0..<w.count { w[i] = hdrWord }
        }
        hdrFrame.withUnsafeBytes { encoder.encode(bgra: $0, forceSync: true, timeUS: 1) }
        try #require(encReady.wait(timeout: .now() + 10) == .success)
        let (config, frameBytes) = try #require(encoded.withLock { $0 })

        // Feed into ViewerEngine with native P010 decoding enabled.
        let applyQueue = DispatchQueue(label: "test.metal.hdr.apply")
        let viewer = ViewerEngine(transport: CaptureTransport(), videoDecoderFactory: { VTRegionDecoder() })
        viewer.requestedColorCaps = WireCaps.colorAll
        let renderer = try #require(MetalCanvasRenderer(grid: grid, colorMode: .p3HDR10))

        applyQueue.sync {
            viewer.enableNativeVideo(on: applyQueue)
            let hello = ControlMessage.hello(
                ver: WireVersion.current, width: UInt16(width), height: UInt16(height), tileSize: 64,
                pixfmt: PixelFormat.rgb10a2, caps: WireCaps.colorAll
            )
            viewer.handleControl(Data(hello.encoded()), nowUS: MonotonicClock.nowUS)
            let start = VideoMessage.start(region: 0, generation: 1, x: 0, y: 0,
                                           width: UInt16(width), height: UInt16(height),
                                           codec: VideoCodec.hevc, config: config)
            viewer.handleVideo(Data(start.encoded()), nowUS: MonotonicClock.nowUS)
            let vframe = VideoMessage.frame(region: 0, generation: 1, seq: 10, sync: true,
                                            captureUS: 10, claims: .all, data: frameBytes)
            viewer.handleVideo(Data(vframe.encoded()), nowUS: MonotonicClock.nowUS)
        }

        // Wait for async native P010 decode to land.
        let deadline = DispatchTime.now() + .seconds(5)
        while DispatchTime.now() < deadline {
            if applyQueue.sync(execute: { viewer.stats.videoFramesApplied == 1 }) { break }
            Thread.sleep(forTimeInterval: 0.002)
        }
        try #require(applyQueue.sync { viewer.stats.videoFramesApplied == 1 })

        // Overwrite tile 0 with newer lossless SDR-white (594/1023) so tile 0 shows canvas (~1.0 EDR)
        // and tile 1 shows native P010 HDR video (~4.93 EDR).
        let sdrWord = Self.packRGB10A2(r: 594, g: 594, b: 594).littleEndian
        var sdrTile = [UInt8](repeating: 0, count: 64 * 64 * 4)
        sdrTile.withUnsafeMutableBytes { raw in
            let w = raw.bindMemory(to: UInt32.self)
            for i in 0..<w.count { w[i] = sdrWord }
        }
        try applyQueue.sync {
            viewer.handleDatagram(makeDatagram(seq: 11, records: [(0, sdrTile)]), nowUS: MonotonicClock.nowUS)
            #expect(renderer.prepare(from: viewer) == .ready)
            #expect(renderer.hasNativeVideo)
            let out = try renderRGBA16Float(renderer, width: width, height: height)
            let canvasPx = out[32 * width + 32]
            let videoPx = out[32 * width + 96]
            #expect(abs(canvasPx.x - 1.0) < 0.03, "lossless SDR white tile must render ~1.0 EDR, got \(canvasPx.x)")
            #expect(videoPx.x > 4.0 && videoPx.x < 5.6, "native P010 PQ highlight tile must render ~4.93 EDR, got \(videoPx.x)")
        }
    }

    // MARK: - SurfacePresenter 10-bit & color space tags

    @Test(arguments: [ColorMode.p3_8, ColorMode.p3_10, ColorMode.p3HDR10])
    func surfacePresenterConfiguresPixelFormatAndColorSpace(mode: ColorMode) throws {
        let expectedFormat: UInt32 = mode.is10Bit
            ? kCVPixelFormatType_ARGB2101010LEPacked
            : UInt32(0x4247_5241)
        let expectedSpace: CFString = mode.isHDR ? CGColorSpace.displayP3_PQ : CGColorSpace.displayP3
        let grid = TileGrid(width: 128, height: 64)
        let h = Harness(width: 128, height: 64, colorMode: mode, fastLink: true)
        h.frame.bytes = Self.make10BitFrame(width: 128, height: 64, variant: 4)
        h.encodeFrame()
        #expect(h.settle())

        let presenter = SurfacePresenter(grid: grid, colorMode: mode)
        let frame = try #require(presenter.blit(from: h.viewer))
        #expect(frame.surface.pixelFormat == expectedFormat)
        let tag = try #require(IOSurfaceCopyValue(frame.surface, kIOSurfaceColorSpace))
        let space = try #require(CGColorSpace(propertyListPlist: tag))
        #expect(space.name == expectedSpace)

        // Verify bit-exact 10-bit/8-bit blit into the IOSurface.
        frame.surface.lock(options: .readOnly, seed: nil)
        defer { frame.surface.unlock(options: .readOnly, seed: nil) }
        let matched = h.frame.bytes.withUnsafeBytes { src in
            (0..<64).allSatisfy { y in
                memcmp(frame.surface.baseAddress.advanced(by: y * frame.surface.bytesPerRow),
                       src.baseAddress!.advanced(by: y * 128 * 4), 128 * 4) == 0
            }
        }
        #expect(matched)

        // Mismatched colorMode presenter returns nil.
        let wrong = SurfacePresenter(grid: grid, colorMode: .sRGB8)
        #expect(wrong.blit(from: h.viewer) == nil)
    }

    // MARK: - I420_10Converter SIMD round-trip & incremental rect parity

    @Test(arguments: I420_10Converter.Colour.allCases)
    func i420TenBitConverterRoundTripAndIncrementalRectParity(colour: I420_10Converter.Colour) {
        let conv = I420_10Converter(colour)

        // 1. Neutral gray ramp 0...1023 must round-trip with exact zero chroma drift (Cb == Cr == 512)
        //    and <= 1 LSB luma error (0 LSB on full range).
        let gw = 1024, gh = 2
        var graySrc = [UInt32](repeating: 0, count: gw * gh)
        for x in 0..<gw {
            let v = UInt32(x)
            let w = Self.packRGB10A2(r: v, g: v, b: v).littleEndian
            graySrc[x] = w
            graySrc[gw + x] = w
        }
        var gy = [UInt16](repeating: 0, count: gw * gh)
        var gu = [UInt16](repeating: 0, count: (gw / 2) * (gh / 2))
        var gv = [UInt16](repeating: 0, count: (gw / 2) * (gh / 2))
        let okGray = graySrc.withUnsafeBytes { raw in
            gy.withUnsafeMutableBufferPointer { yp in
                gu.withUnsafeMutableBufferPointer { up in
                    gv.withUnsafeMutableBufferPointer { vp in
                        conv.convert(rgb10a2: raw, width: gw, height: gh,
                                     y: yp.baseAddress!, u: up.baseAddress!, v: vp.baseAddress!)
                    }
                }
            }
        }
        #expect(okGray)
        #expect(gu.allSatisfy { $0 == 512 }, "\(colour): neutral gray U must stay 512")
        #expect(gv.allSatisfy { $0 == 512 }, "\(colour): neutral gray V must stay 512")
        var grayOut = [UInt32](repeating: 0, count: gw * gh)
        let okInv = gy.withUnsafeBytes { yp in
            gu.withUnsafeBytes { up in
                gv.withUnsafeBytes { vp in
                    grayOut.withUnsafeMutableBytes { dst in
                        conv.convertToRGB10A2(y: yp.baseAddress!, yByteStride: gw * 2,
                                              u: up.baseAddress!, uByteStride: (gw / 2) * 2,
                                              v: vp.baseAddress!, vByteStride: (gw / 2) * 2,
                                              width: gw, height: gh,
                                              dst: dst.baseAddress!, dstBytesPerRow: gw * 4)
                    }
                }
            }
        }
        #expect(okInv)
        var maxGrayErr = 0
        for x in 0..<gw {
            let p = Self.unpackRGB10A2(UInt32(littleEndian: grayOut[x]))
            let err = max(abs(Int(p.r) - x), max(abs(Int(p.g) - x), abs(Int(p.b) - x)))
            maxGrayErr = max(maxGrayErr, err)
        }
        #expect(maxGrayErr <= (colour.isFullRange ? 0 : 1), "\(colour): gray ramp max err \(maxGrayErr)")

        // 2. 2×2 uniform color blocks across SIMD + scalar tail widths (including large parallel size):
        //    convert vs tiled convertRect must be bit-exact and round-trip within <= 2 LSB.
        for (w, h) in [(2, 2), (6, 4), (10, 6), (18, 12), (640, 448)] {
            let cw = w / 2, ch = h / 2
            var src = [UInt32](repeating: 0, count: w * h)
            for by in 0..<ch {
                for bx in 0..<cw {
                    let r = UInt32((bx * 17 + by * 31) & 0x3FF)
                    let g = UInt32((bx * 23 + by * 13 + 111) & 0x3FF)
                    let b = UInt32((bx * 7 + by * 29 + 333) & 0x3FF)
                    let word = Self.packRGB10A2(r: r, g: g, b: b).littleEndian
                    src[(by * 2) * w + (bx * 2)] = word
                    src[(by * 2) * w + (bx * 2 + 1)] = word
                    src[(by * 2 + 1) * w + (bx * 2)] = word
                    src[(by * 2 + 1) * w + (bx * 2 + 1)] = word
                }
            }
            var yFull = [UInt16](repeating: 0, count: w * h)
            var uFull = [UInt16](repeating: 0, count: cw * ch)
            var vFull = [UInt16](repeating: 0, count: cw * ch)
            let okFull = src.withUnsafeBytes { raw in
                yFull.withUnsafeMutableBufferPointer { yp in
                    uFull.withUnsafeMutableBufferPointer { up in
                        vFull.withUnsafeMutableBufferPointer { vp in
                            conv.convert(rgb10a2: raw, width: w, height: h,
                                         y: yp.baseAddress!, u: up.baseAddress!, v: vp.baseAddress!)
                        }
                    }
                }
            }
            #expect(okFull)

            // Tiled convertRect parity (bit-exact with full-frame convert).
            var yTile = [UInt16](repeating: 0, count: w * h)
            var uTile = [UInt16](repeating: 0, count: cw * ch)
            var vTile = [UInt16](repeating: 0, count: cw * ch)
            let step = w >= 64 ? 64 : 2
            let okTiled = src.withUnsafeBytes { raw in
                yTile.withUnsafeMutableBufferPointer { yp in
                    uTile.withUnsafeMutableBufferPointer { up in
                        vTile.withUnsafeMutableBufferPointer { vp in
                            var allOK = true
                            for ry in stride(from: 0, to: h, by: step) {
                                let rh = min(step, h - ry)
                                for rx in stride(from: 0, to: w, by: step) {
                                    let rw = min(step, w - rx)
                                    allOK = allOK && conv.convertRect(
                                        rgb10a2: raw, frameWidth: w, frameHeight: h,
                                        x: rx, y: ry, rectWidth: rw, rectHeight: rh,
                                        yDst: yp.baseAddress!, uDst: up.baseAddress!, vDst: vp.baseAddress!
                                    )
                                }
                            }
                            return allOK
                        }
                    }
                }
            }
            #expect(okTiled)
            #expect(yFull == yTile && uFull == uTile && vFull == vTile, "\(colour) \(w)×\(h): convertRect mismatch")

            // Round-trip back to RGB10A2.
            var dst = [UInt32](repeating: 0, count: w * h)
            let okBack = yFull.withUnsafeBytes { yp in
                uFull.withUnsafeBytes { up in
                    vFull.withUnsafeBytes { vp in
                        dst.withUnsafeMutableBytes { out in
                            conv.convertToRGB10A2(y: yp.baseAddress!, yByteStride: w * 2,
                                                  u: up.baseAddress!, uByteStride: cw * 2,
                                                  v: vp.baseAddress!, vByteStride: cw * 2,
                                                  width: w, height: h,
                                                  dst: out.baseAddress!, dstBytesPerRow: w * 4)
                        }
                    }
                }
            }
            #expect(okBack)
            var maxErr = 0
            for i in 0..<(w * h) {
                let s = Self.unpackRGB10A2(UInt32(littleEndian: src[i]))
                let d = Self.unpackRGB10A2(UInt32(littleEndian: dst[i]))
                maxErr = max(maxErr, max(abs(Int(s.r) - Int(d.r)), max(abs(Int(s.g) - Int(d.g)), abs(Int(s.b) - Int(d.b)))))
            }
            #expect(maxErr <= 3, "\(colour) \(w)×\(h): 10-bit RGB->YUV->RGB max channel err \(maxErr)")
        }

        // 3. Odd dimensions in inverse `convertToRGB10A2` (e.g. 13×9) work safely without overrun.
        let (ow, oh) = (13, 9)
        let (ocw, och) = ((ow + 1) / 2, (oh + 1) / 2)
        let oy = [UInt16](repeating: 512, count: ow * oh)
        let ou = [UInt16](repeating: 512, count: ocw * och)
        let ov = [UInt16](repeating: 512, count: ocw * och)
        var odst = [UInt32](repeating: 0, count: ow * oh)
        let okOdd = oy.withUnsafeBytes { yp in
            ou.withUnsafeBytes { up in
                ov.withUnsafeBytes { vp in
                    odst.withUnsafeMutableBytes { out in
                        conv.convertToRGB10A2(y: yp.baseAddress!, yByteStride: ow * 2,
                                              u: up.baseAddress!, uByteStride: ocw * 2,
                                              v: vp.baseAddress!, vByteStride: ocw * 2,
                                              width: ow, height: oh,
                                              dst: out.baseAddress!, dstBytesPerRow: ow * 4, parallel: false)
                    }
                }
            }
        }
        #expect(okOdd)
        #expect(odst.allSatisfy { ($0 >> 30) == 3 })
    }
}
