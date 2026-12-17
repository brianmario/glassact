import CoreGraphics
import CoreVideo
import Foundation
import GlassActCodec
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
            #expect(h.host.webpl10Negotiated, "10-bit mode with capable Viewer must negotiate webpl10 via WireCaps.color10Bit")
            #expect(h.host.stats.webpProbes > 0, "10-bit mode must probe 8+2 bit-split VP8L")
        }
    }

    @Test func tenBitGatesOffVP8LLossyTilesLossyFirstPaintAndAV1WhileP38KeepsThem() {
        let av1ViewerDecoders = ViewerVideoDecoders(
            caps: WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoReducedFrames,
            supportsAV1_10Bit: false,
            decoder: { _ in MockVideoDecoder() }
        )
        // 10-bit session with AV1 + HEVC offered, WITHOUT 10-bit AV1 decoder support:
        // AV1, lossy tiles, and reduced frames are all gated off.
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

        // With `color10Bit` + `videoAV1` / `videoAV1GlassAct` advertised by a 10-bit AV1 Viewer:
        // Glass Act's hybrid Host negotiates 10-bit AV1 ahead of HEVC in both `.p3_10` and `.p3HDR10`,
        // while keeping reduced frames and lossy VP8 tiles disabled.
        let av1TenBitDecoders = ViewerVideoDecoders(
            caps: WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct
                | WireCaps.videoReducedFrames,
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

        // Video-less 10-bit cold start with `webpl10Enabled = false` must skip WebP keyframes
        // and never emit WEBPL/WEBP/WEBPL10 tiles.
        let cap10 = CaptureTransport()
        let host10 = HostEngine(width: 128, height: 128, transport: cap10, colorMode: .p3_10)
        host10.assumeFastLinkForTests()
        host10.coldStartKeyframes = true
        host10.webpl10Enabled = false
        host10.start(nowUS: 0)
        let ok10 = ControlMessage.helloOK(
            ver: WireVersion.current,
            caps: WireCaps.colorP3 | WireCaps.color10Bit | WireCaps.lossyTiles,
            geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 0
        )
        host10.handleControl(Data(ok10.encoded()), nowUS: 1_000)
        #expect(!host10.lossyTilesNegotiated)
        #expect(!host10.webpl10Negotiated)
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
                #expect(codec != KeyframeCodec.webpLossyStriped
                        && codec != KeyframeCodec.webpLossy10Striped
                        && codec != KeyframeCodec.webpl10Striped,
                        "legacy 10-bit cold start without webpl10 cap must not emit 10-bit WebP keyframes")
            }
        }
        for d in cap10.sentDatagrams {
            _ = d.withUnsafeBytes { raw in
                Datagram.parse(raw) { _, rec in
                    #expect(rec.opcode != Opcode.webpl && rec.opcode != Opcode.webp && rec.opcode != Opcode.webpl10)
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

    // MARK: - 10-bit 8+2 bit-split VP8L (Opcode.webpl10 & Keyframes)

    /// Builds a diverse 10-bit RGB10A2 canvas (`width × height`) exercising:
    /// - `msbTop2` (`lsbMode = 4`, 0 B): 8-bit-origin SDR pixels `(c8 << 2) | (c8 >> 6)`;
    /// - `const` (`lsbMode = 0`, 1 B): uniform non-msbTop2 6-bit LSB + varying 2-bit alpha (`0...3`);
    /// - `packed6` (`packed6Raw`/`packed6LZ4`/`packed6LZBITMAP`): true 10-bit gradients + varying 2-bit alpha
    ///   including `alpha == 0` with non-zero RGB (`exact = 1`).
    private static func makeDiverse10BitCanvas(width: Int, height: Int, variant: Int = 0) -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        bytes.withUnsafeMutableBytes { raw in
            let words = raw.bindMemory(to: UInt32.self)
            for y in 0..<height {
                for x in 0..<width {
                    let tc = x / TileGrid.tileSize
                    let tr = y / TileGrid.tileSize
                    let word: UInt32
                    switch (tc + tr) % 3 {
                    case 0:
                        // 8-bit-origin SDR (`msbTop2`, 0 LSB bytes) with smooth 2D gradient.
                        let r8 = UInt32((x * 3 + y + variant * 11) & 0xFF)
                        let g8 = UInt32((y * 4 + x + variant * 7) & 0xFF)
                        let b8 = UInt32(((x + y) * 2 + variant * 5) & 0xFF)
                        let r10 = (r8 << 2) | (r8 >> 6)
                        let g10 = (g8 << 2) | (g8 >> 6)
                        let b10 = (b8 << 2) | (b8 >> 6)
                        let a2: UInt32 = (x == y) ? 0 : 3 // includes alpha == 0 with non-zero RGB
                        word = packRGB10A2(r: r10, g: g10, b: b10, a: a2)
                    case 1:
                        // Constant non-msbTop2 6-bit LSB (`const`, 1 LSB byte) + varying 2-bit alpha.
                        let r8 = UInt32((x * 4 + variant * 13) & 0xFF)
                        let g8 = UInt32((y * 3 + variant * 19) & 0xFF)
                        let b8 = UInt32(((x ^ y) * 2 + variant * 3) & 0xFF)
                        let r10 = (r8 << 2) | 1
                        let g10 = (g8 << 2) | 2
                        let b10 = (b8 << 2) | 3
                        let a2 = UInt32((x / 8 + y / 8 + variant) & 3)
                        word = packRGB10A2(r: r10, g: g10, b: b10, a: a2)
                    default:
                        // True 10-bit gradient with structured varying 6-bit LSBs (`packed6*`) + varying alpha.
                        let r10 = UInt32((x * 13 + y * 5 + variant * 23) & 0x3FF)
                        let g10 = UInt32((y * 11 + x * 3 + variant * 17) & 0x3FF)
                        let b10 = UInt32(((x + y) * 7 + variant * 29) & 0x3FF)
                        let a2 = UInt32((x / 4 + y / 4) & 3)
                        word = packRGB10A2(r: r10, g: g10, b: b10, a: a2)
                    }
                    words[y * width + x] = word.littleEndian
                }
            }
        }
        return bytes
    }

    @Test(arguments: [ColorMode.p3_10, ColorMode.p3HDR10])
    func webpl10FullPartialEdgeCacheDeltaModesVaryingAlphaAndAllLSBModesUnderLoss(mode: ColorMode) throws {
        // Odd dimensions: 220×150 -> 4×3 = 12 tiles (6 full 64×64 + 6 partial right/bottom edge tiles).
        let width = 220, height = 150

        // 1. Inspect emitted wire payloads from a standalone running 10-bit HostEngine to confirm
        //    Opcode.webpl10, CACHE STORE_APPLY/REF, DELTA modes 0/1, and all LSB modes appear on the wire.
        let (host, cap) = makeRunningHost(width: width, height: height, keyframes: false, deltas: true,
                                          colorMode: mode, webpl10: true)
        #expect(host.webpl10Negotiated)
        var now: UInt64 = 10_000
        func encodeAndAck(_ bytes: [UInt8], dirtyRects: [DirtyRect]? = nil) -> [Data] {
            let start = cap.sentDatagrams.count
            bytes.withUnsafeBytes { raw in
                host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: dirtyRects,
                                captureTimestampUS: now, nowUS: now)
            }
            let sent = Array(cap.sentDatagrams[start...])
            for ack in fullAcks(for: sent) {
                host.handleControl(ack, nowUS: now + 2_000)
            }
            now += 50_000
            return sent
        }

        let frame1 = Self.makeDiverse10BitCanvas(width: width, height: height, variant: 1)
        let d1 = encodeAndAck(frame1)
        var seenTopWebPL10 = false
        var seenCacheStoreWebPL10 = false
        var seenLSBModes = Set<UInt8>()
        for d in d1 {
            _ = d.withUnsafeBytes { raw in
                Datagram.parse(raw) { _, rec in
                    guard rec.fragIdx == 0 && rec.fragCnt == 1 else { return }
                    if rec.opcode == Opcode.webpl10 {
                        seenTopWebPL10 = true
                        if let p = WebPL10Payload.parse(rec.payload) { seenLSBModes.insert(p.lsbMode) }
                    } else if rec.opcode == Opcode.cache,
                              case let .storeApply(_, inner, payload)? = CachePayload.parse(rec.payload),
                              inner == Opcode.webpl10 {
                        seenCacheStoreWebPL10 = true
                        if let p = WebPL10Payload.parse(payload) { seenLSBModes.insert(p.lsbMode) }
                    }
                }
            }
        }
        #expect(seenTopWebPL10, "\(mode): expected top-level Opcode.webpl10 on partial edge tiles")
        #expect(seenCacheStoreWebPL10, "\(mode): expected CACHE STORE_APPLY with inner Opcode.webpl10 on full tiles")
        #expect(seenLSBModes.contains(WebPL10LSBMode.msbTop2), "\(mode): expected msbTop2 LSB mode, got \(seenLSBModes)")
        #expect(seenLSBModes.contains(WebPL10LSBMode.const), "\(mode): expected const LSB mode, got \(seenLSBModes)")
        let packedModes: Set<UInt8> = [WebPL10LSBMode.packed6Raw, WebPL10LSBMode.packed6LZ4, WebPL10LSBMode.packed6LZBITMAP]
        #expect(!seenLSBModes.isDisjoint(with: packedModes), "\(mode): expected packed6* LSB mode, got \(seenLSBModes)")

        // Sub-rect edit inside tile 0 -> DELTA mode 1 (with inner Opcode.webpl10 on 24×24 smooth patch).
        var frame2 = frame1
        frame2.withUnsafeMutableBytes { raw in
            let words = raw.bindMemory(to: UInt32.self)
            for y in 16..<40 {
                for x in 16..<40 {
                    let r8 = UInt32((x * 7 + y * 3) & 0xFF)
                    let g8 = UInt32((y * 5 + x * 2) & 0xFF)
                    let b8 = UInt32(((x + y) * 4) & 0xFF)
                    words[y * width + x] = Self.packRGB10A2(
                        r: (r8 << 2) | (r8 >> 6), g: (g8 << 2) | (g8 >> 6), b: (b8 << 2) | (b8 >> 6),
                        a: UInt32((x + y) & 3)
                    ).littleEndian
                }
            }
        }
        let d2 = encodeAndAck(frame2, dirtyRects: [DirtyRect(x: 16, y: 16, width: 24, height: 24)])
        var seenDeltaSubRect = false
        for d in d2 {
            _ = d.withUnsafeBytes { raw in
                Datagram.parse(raw) { _, rec in
                    if rec.opcode == Opcode.delta,
                       let delta = DeltaPayload.parse(rec.payload, tileWidth: 64, tileHeight: 64),
                       delta.mode == 1 {
                        seenDeltaSubRect = true
                    }
                }
            }
        }
        #expect(seenDeltaSubRect, "\(mode): expected DELTA mode 1 on 24×24 sub-rect edit")

        // Verify ViewerEngine explicitly decodes BOTH DELTA mode 0 (whole-tile XOR) and DELTA mode 1
        // (sub-rect) with inner `Opcode.webpl10` bit-exact, including varying 2-bit alpha.
        let (vDelta, _) = makeRunningViewer(width: 128, height: 64, colorMode: mode)
        let baseTile = Self.makeDiverse10BitCanvas(width: 64, height: 64, variant: 3)
        let baseHash = baseTile.withUnsafeBytes { XXH64.hash($0) }
        vDelta.handleDatagram(makeDatagram(seq: 1, records: [(0, baseTile), (1, baseTile)]), nowUS: 1_000)

        let webpEnc = RustWebPEncoder()
        let lz4 = LZ4Codec()
        let msbScratch = UnsafeMutableRawBufferPointer.allocate(byteCount: 64 * 64 * 4, alignment: 64)
        let lsbRaw = UnsafeMutableRawBufferPointer.allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
        let lsbLz4 = UnsafeMutableRawBufferPointer.allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
        let lsbBm = UnsafeMutableRawBufferPointer.allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
        let encodedInner = UnsafeMutableRawBufferPointer.allocate(byteCount: 64 * 64 * 4, alignment: 64)
        defer {
            msbScratch.deallocate(); lsbRaw.deallocate(); lsbLz4.deallocate()
            lsbBm.deallocate(); encodedInner.deallocate()
        }

        // DELTA mode 0 (whole-tile XOR) with inner Opcode.webpl10 on tile 0.
        var target0 = baseTile
        target0.withUnsafeMutableBytes { raw in
            let w = raw.bindMemory(to: UInt32.self)
            for (px, py) in [(2, 2), (61, 3), (4, 60), (59, 58), (31, 32)] {
                w[py * 64 + px] = Self.packRGB10A2(r: 901, g: 317, b: 615, a: UInt32(px & 3)).littleEndian
            }
        }
        var xorTile = [UInt8](repeating: 0, count: 64 * 64 * 4)
        for i in 0..<xorTile.count { xorTile[i] = baseTile[i] ^ target0[i] }
        let xorLen = xorTile.withUnsafeBytes { src in
            WebPL10Codec.encode(
                src: src, width: 64, height: 64, effort: 1, tryBitmap: true,
                webp: webpEnc, lz4: lz4,
                msbScratch: msbScratch, lsbRawScratch: lsbRaw, lsbLz4Scratch: lsbLz4, lsbBmScratch: lsbBm,
                into: encodedInner, maxTotal: 64 * 64 * 4 - 1
            )
        }
        try #require(xorLen > 0)
        var d0Hdr = [UInt8](repeating: 0, count: DeltaPayload.subRectHeaderBytes)
        let d0HdrLen = d0Hdr.withUnsafeMutableBytes {
            DeltaPayload.writeHeader(baseHash: baseHash, subRect: nil, innerOpcode: Opcode.webpl10, into: $0)
        }
        let d0Payload = Array(d0Hdr.prefix(d0HdrLen)) + Array(encodedInner[0..<xorLen])
        vDelta.handleDatagram(makeDatagram(seq: 2, records: [(0, d0Payload)], opcode: Opcode.delta), nowUS: 2_000)
        #expect(canvasTile(vDelta, 0) == target0, "\(mode): DELTA mode 0 + Opcode.webpl10 must match bit-exact")

        // DELTA mode 1 (sub-rect) with inner Opcode.webpl10 on tile 1.
        var target1 = baseTile
        var subPixels = [UInt8](repeating: 0, count: 20 * 16 * 4)
        subPixels.withUnsafeMutableBytes { raw in
            let sw = raw.bindMemory(to: UInt32.self)
            for sy in 0..<16 {
                for sx in 0..<20 {
                    sw[sy * 20 + sx] = Self.packRGB10A2(
                        r: UInt32((sx * 41 + sy * 17) & 0x3FF),
                        g: UInt32((sy * 53 + sx * 9) & 0x3FF),
                        b: UInt32((sx * 19 + sy * 23) & 0x3FF),
                        a: UInt32((sx + sy) & 3)
                    ).littleEndian
                }
            }
        }
        for sy in 0..<16 {
            let dstOff = ((10 + sy) * 64 + 12) * 4
            target1.replaceSubrange(dstOff..<(dstOff + 20 * 4), with: subPixels[(sy * 20 * 4)..<((sy + 1) * 20 * 4)])
        }
        let subLen = subPixels.withUnsafeBytes { src in
            WebPL10Codec.encode(
                src: src, width: 20, height: 16, effort: 2, tryBitmap: true,
                webp: webpEnc, lz4: lz4,
                msbScratch: msbScratch, lsbRawScratch: lsbRaw, lsbLz4Scratch: lsbLz4, lsbBmScratch: lsbBm,
                into: encodedInner, maxTotal: subPixels.count - 1
            )
        }
        try #require(subLen > 0)
        var d1Hdr = [UInt8](repeating: 0, count: DeltaPayload.subRectHeaderBytes)
        let d1HdrLen = d1Hdr.withUnsafeMutableBytes {
            DeltaPayload.writeHeader(baseHash: baseHash, subRect: (x: 12, y: 10, width: 20, height: 16),
                                     innerOpcode: Opcode.webpl10, into: $0)
        }
        let d1Payload = Array(d1Hdr.prefix(d1HdrLen)) + Array(encodedInner[0..<subLen])
        vDelta.handleDatagram(makeDatagram(seq: 3, records: [(1, d1Payload)], opcode: Opcode.delta), nowUS: 3_000)
        #expect(canvasTile(vDelta, 1) == target1, "\(mode): DELTA mode 1 + Opcode.webpl10 must match bit-exact")

        // 2. Full-loop seeded-loss convergence (INV-8) across all LSB modes, edge tiles, DELTA, and CACHE REF.
        var faults = FaultConfig()
        faults.dropPermille = 50
        faults.dupPermille = 10
        faults.reorderPermille = 100
        faults.latencyMinUS = 20_000
        faults.latencyMaxUS = 80_000
        faults.seed = 2026_12_14
        let h = Harness(width: width, height: height, faults: faults, colorMode: mode, fastLink: true)
        h.host.coldStartKeyframes = false
        #expect(h.host.webpl10Negotiated)

        h.frame.bytes = frame1
        h.encodeFrame()
        #expect(h.settle(), "\(mode): initial diverse 10-bit frame failed to converge under loss")
        #expect(h.canvasMatchesFrame())

        h.frame.bytes = frame2
        h.encodeFrame(dirtyRects: [DirtyRect(x: 16, y: 16, width: 24, height: 24)])
        #expect(h.settle(), "\(mode): sub-rect DELTA frame failed to converge under loss")
        #expect(h.canvasMatchesFrame())

        // Sparse scattered edits across full and partial edge tiles.
        var frame3 = frame2
        frame3.withUnsafeMutableBytes { raw in
            let words = raw.bindMemory(to: UInt32.self)
            for (px, py) in [(66, 4), (125, 60), (200, 10), (218, 148), (10, 140)] {
                words[py * width + px] = Self.packRGB10A2(r: 1021, g: 513, b: 17, a: UInt32(px & 3)).littleEndian
            }
        }
        h.frame.bytes = frame3
        h.encodeFrame()
        #expect(h.settle(), "\(mode): sparse edit frame failed to converge under loss")
        #expect(h.canvasMatchesFrame())

        // Revert back to frame1 (exercises CACHE REF hits on stored webpl10 tiles).
        h.frame.bytes = frame1
        h.encodeFrame()
        #expect(h.settle(), "\(mode): cache-revert frame failed to converge under loss")
        #expect(h.canvasMatchesFrame())
    }

    @Test func webpl10LegacyTenBitFallbackAndOpcodeColorModeGating() throws {
        // Disabling `webpl10` (`advertiseWebPL10: false` -> `host.webpl10Enabled = false`):
        // Host must skip webpl10 probes and keyframes, yet still converge bit-exact under loss.
        var faults = FaultConfig()
        faults.dropPermille = 50
        faults.dupPermille = 10
        faults.reorderPermille = 100
        faults.latencyMinUS = 20_000
        faults.latencyMaxUS = 80_000
        faults.seed = 2026_12_15
        let h = Harness(width: 220, height: 150, faults: faults, colorMode: .p3HDR10,
                        advertiseWebPL10: false, fastLink: true)
        #expect(h.viewer.colorMode == .p3HDR10)
        #expect(!h.host.webpl10Negotiated)

        h.frame.bytes = Self.makeDiverse10BitCanvas(width: 220, height: 150, variant: 2)
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())
        #expect(h.host.stats.webpProbes == 0)
        #expect(h.host.stats.keyframesSent == 0)
        #expect(h.host.stats.lossyFirstPaintsSent == 0)

        // Viewer color-mode opcode gating:
        // - 8-bit Viewer rejects Opcode.webpl10 cleanly without touching the canvas.
        // - 10-bit Viewer rejects Opcode.webpl and Opcode.webp cleanly without touching the canvas.
        let tile = Self.makeDiverse10BitCanvas(width: 64, height: 64, variant: 1)
        let enc = RustWebPEncoder()
        let lz4 = LZ4Codec()
        let msbScratch = UnsafeMutableRawBufferPointer.allocate(byteCount: 64 * 64 * 4, alignment: 64)
        let lsbRaw = UnsafeMutableRawBufferPointer.allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
        let lsbLz4 = UnsafeMutableRawBufferPointer.allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
        let out = UnsafeMutableRawBufferPointer.allocate(byteCount: 64 * 64 * 4, alignment: 64)
        defer { msbScratch.deallocate(); lsbRaw.deallocate(); lsbLz4.deallocate(); out.deallocate() }

        let w10Len = tile.withUnsafeBytes { src in
            WebPL10Codec.encode(
                src: src, width: 64, height: 64, effort: 2, tryBitmap: false,
                webp: enc, lz4: lz4,
                msbScratch: msbScratch, lsbRawScratch: lsbRaw, lsbLz4Scratch: lsbLz4, lsbBmScratch: nil,
                into: out, maxTotal: 64 * 64 * 4 - 1
            )
        }
        try #require(w10Len > 0)
        let w10Payload = Array(out[0..<w10Len])

        let (v8, _) = makeRunningViewer(width: 64, height: 64, colorMode: .p3_8)
        v8.handleDatagram(makeDatagram(seq: 1, records: [(0, w10Payload)], opcode: Opcode.webpl10), nowUS: 1_000)
        #expect(v8.stats.recordsApplied == 0, "8-bit Viewer must reject Opcode.webpl10")
        #expect(canvasTile(v8, 0) == [UInt8](repeating: 0, count: 64 * 64 * 4))

        let w8Len = tile.withUnsafeBytes { src in
            enc.encodeLossless(src: src, width: 64, height: 64, effort: 2, dst: out)
        }
        try #require(w8Len > 0)
        let w8Payload = Array(out[0..<w8Len])
        let lossyLen = tile.withUnsafeBytes { src in
            enc.encodeLossyFast(src: src, width: 64, height: 64, quality: 70, dst: out)
        }
        try #require(lossyLen > 0)
        let lossyPayload = Array(out[0..<lossyLen])

        let (v10, _) = makeRunningViewer(width: 64, height: 64, colorMode: .p3HDR10)
        v10.handleDatagram(makeDatagram(seq: 1, records: [(0, lossyPayload)], opcode: Opcode.webp), nowUS: 1_000)
        #expect(v10.stats.recordsApplied == 0, "10-bit Viewer must reject 8-bit lossy Opcode.webp")
        #expect(canvasTile(v10, 0) == [UInt8](repeating: 0, count: 64 * 64 * 4))
        // Lossless exact=1 Opcode.webpl remains byte-exact on 32-bit words in 10-bit mode too.
        v10.handleDatagram(makeDatagram(seq: 2, records: [(0, w8Payload)], opcode: Opcode.webpl), nowUS: 2_000)
        #expect(v10.stats.recordsApplied == 1)
        #expect(canvasTile(v10, 0) == tile)
    }

    @Test(arguments: [ColorMode.p3_10, ColorMode.p3HDR10])
    func tenBitKeyframesColdStartLWWAndColorGating(mode: ColorMode) throws {
        let width = 320, height = 256
        let canvas = Self.makeDiverse10BitCanvas(width: width, height: height, variant: 4)

        // 1. Inspect emitted video messages on cold start: lossy first paint (codec 5) then lossless (codec 4).
        let (capHost, cap) = makeRunningHost(width: width, height: height, keyframes: true, deltas: true,
                                             colorMode: mode, webpl10: true)
        canvas.withUnsafeBytes { raw in
            capHost.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                               captureTimestampUS: 10_000, nowUS: 10_000)
        }
        var deframer = VideoDeframer()
        for chunk in cap.sentVideo { deframer.append(chunk) }
        var kfCodecs: [UInt8] = []
        while let ev = deframer.next() {
            if case let .message(.keyframe(_, _, _, _, _, codec, _)) = ev { kfCodecs.append(codec) }
        }
        #expect(kfCodecs == [KeyframeCodec.webpLossy10Striped, KeyframeCodec.webpl10Striped],
                "\(mode): expected lossy10 (5) followed by webpl10 (4), got \(kfCodecs)")

        // 2. Full-loop cold start with keyframes converges bit-exact and seeds Host shadow.
        let h = Harness(width: width, height: height, colorMode: mode, fastLink: true)
        h.frame.bytes = canvas
        h.encodeFrame()
        h.run(untilUS: h.now + 300_000)
        #expect(h.host.stats.lossyFirstPaintsSent == 1)
        #expect(h.viewer.stats.lossyPaintsApplied == 1)
        #expect(h.host.stats.keyframesSent == 1)
        #expect(h.viewer.stats.keyframesApplied == 1)
        #expect(!h.host.keyframeInFlight)
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())

        // Incremental 1-tile edit sends only 1 tile (proving 10-bit keyframe promoted shadow/ACKed state).
        let tilesBefore = h.host.stats.tilesSent
        h.frame.bytes.withUnsafeMutableBytes { raw in
            let w = raw.bindMemory(to: UInt32.self)
            for y in 0..<64 {
                for x in 0..<64 {
                    w[y * width + x] = Self.packRGB10A2(r: 811, g: 411, b: 211, a: 2).littleEndian
                }
            }
        }
        h.encodeFrame()
        h.run(untilUS: h.now + 200_000)
        #expect(h.host.stats.tilesSent - tilesBefore == 1, "\(mode): 10-bit keyframe must promote Host shadow")
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())

        // 3. Direct LWW, ACK, and color-gating on ViewerEngine & KeyframeApplier (`128 × 64`, 2 tiles).
        let (encHost, _) = makeRunningHost(width: 128, height: 64, colorMode: mode, webpl10: true)
        let kfImg = Self.makeDiverse10BitCanvas(width: 128, height: 64, variant: 7)
        let kfOut = UnsafeMutableRawBufferPointer.allocate(byteCount: 128 * 64 * 4 * 2, alignment: 64)
        defer { kfOut.deallocate() }
        let losslessStripes = try #require(kfImg.withUnsafeBytes {
            encHost.encodeStripes10Bit(pixels: $0, width: 128, height: 64, into: kfOut)
        })
        let lossyStripes = try #require(kfImg.withUnsafeBytes {
            encHost.encodeLossy10Stripes(pixels: $0, width: 128, height: 64, into: kfOut, quality: 90)
        })

        // 3a. Lossless webpl10Striped (4): LWW skips tile 0 (newer seq 10), applies tile 1 bit-exact, ACKs seq 5.
        let (v10, v10Cap) = makeRunningViewer(width: 128, height: 64, colorMode: mode)
        let newerTile0 = Self.makeDiverse10BitCanvas(width: 64, height: 64, variant: 9)
        v10.handleDatagram(makeDatagram(seq: 10, records: [(0, newerTile0)]), nowUS: 1_000)
        let kf4 = VideoMessage.keyframe(seq: 5, x: 0, y: 0, width: 128, height: 64,
                                        codec: KeyframeCodec.webpl10Striped, stripes: losslessStripes)
        v10.handleVideo(Data(kf4.encoded()), nowUS: 2_000)
        #expect(v10.stats.keyframesApplied == 1)
        #expect(canvasTile(v10, 0) == newerTile0, "tile 0: newer record must beat webpl10Striped")
        var expectTile1 = [UInt8]()
        for r in 0..<64 { expectTile1 += kfImg[(r * 128 * 4 + 64 * 4)..<((r + 1) * 128 * 4)] }
        #expect(canvasTile(v10, 1) == expectTile1, "tile 1: webpl10Striped must apply bit-exact")
        let acks4 = controlMessages(v10Cap.sentControl).filter {
            if case .keyframeAck(seq: 5) = $0 { return true } else { return false }
        }
        #expect(acks4.count == 1)

        // 3b. Lossy webpLossy10Striped (5): LWW skips tile 0 (seq 10), blits tile 1 transiently (no ACK, no tileSeq advance),
        //     and a lossless record with seq 6 (> 0, < 10) overwrites tile 1 cleanly.
        let (vLossy, vLossyCap) = makeRunningViewer(width: 128, height: 64, colorMode: mode)
        vLossy.handleDatagram(makeDatagram(seq: 10, records: [(0, newerTile0)]), nowUS: 1_000)
        let kf5 = VideoMessage.keyframe(seq: 5, x: 0, y: 0, width: 128, height: 64,
                                        codec: KeyframeCodec.webpLossy10Striped, stripes: lossyStripes)
        vLossy.handleVideo(Data(kf5.encoded()), nowUS: 2_000)
        #expect(vLossy.stats.lossyPaintsApplied == 1)
        #expect(canvasTile(vLossy, 0) == newerTile0, "tile 0: newer record must survive lossy10 paint")
        #expect(canvasTile(vLossy, 1) != [UInt8](repeating: 0, count: 64 * 64 * 4), "tile 1: lossy10 must paint pixels")
        let acks5 = controlMessages(vLossyCap.sentControl).filter {
            if case .keyframeAck = $0 { return true } else { return false }
        }
        #expect(acks5.isEmpty, "lossy10 paint must never send KEYFRAME_ACK")
        // Overwrite tile 1 with seq = 4 (older than lossy stamp 5!) to prove tileSeq stayed 0.
        vLossy.handleDatagram(makeDatagram(seq: 4, records: [(1, expectTile1)]), nowUS: 3_000)
        #expect(canvasTile(vLossy, 1) == expectTile1, "lossy10 paint must not advance tileSeq")

        // 3c. Color-mode gating in KeyframeApplier:
        //     codecs 4 & 5 drop in 8-bit modes; codec 3 drops in 10-bit modes.
        let grid = TileGrid(width: 128, height: 64)
        let buf = UnsafeMutableRawBufferPointer.allocate(byteCount: 128 * 64 * 4, alignment: 64)
        defer { buf.deallocate() }
        buf.initializeMemory(as: UInt8.self, repeating: 0)
        var tileSeq: ContiguousArray<UInt32> = [0, 0]
        var dirty = DirtyTiles()
        dirty.reset(tileCount: 2)
        var applier = KeyframeApplier()
        for eightBit in [ColorMode.sRGB8, .p3_8] {
            #expect(applier.apply(seq: 1, x: 0, y: 0, w: 128, h: 64, codec: KeyframeCodec.webpl10Striped,
                                  stripes: losslessStripes, colorMode: eightBit,
                                  canvas: buf, grid: grid, tileSeq: &tileSeq, dirty: &dirty) == .dropped)
            #expect(applier.apply(seq: 2, x: 0, y: 0, w: 128, h: 64, codec: KeyframeCodec.webpLossy10Striped,
                                  stripes: lossyStripes, colorMode: eightBit,
                                  canvas: buf, grid: grid, tileSeq: &tileSeq, dirty: &dirty) == .dropped)
        }
        let lossy8Stripes = try #require(kfImg.withUnsafeBytes {
            encHost.encodeStripes(pixels: $0, width: 128, height: 64, into: kfOut, lossyQuality: 90)
        })
        #expect(applier.apply(seq: 3, x: 0, y: 0, w: 128, h: 64, codec: KeyframeCodec.webpLossyStriped,
                              stripes: lossy8Stripes, colorMode: mode,
                              canvas: buf, grid: grid, tileSeq: &tileSeq, dirty: &dirty) == .dropped)
        #expect(tileSeq == [0, 0] && dirty.count == 0)
    }
}
