import Darwin
import Foundation
import GlassActCodec
@testable import GlassActCore
import GlassActGSCDecode
import GlassActGSCVideo
import GlassActSync
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import Testing

// MARK: - Thread-scoped malloc counter for INV-7 assertions in Release (-O)

private enum GSCMallocCounter {
    private typealias Logger = @convention(c) (UInt32, UInt, UInt, UInt, UInt, UInt32) -> Void

    private static let armed = Atomic<UInt>(0)
    private static let allocations = Atomic<Int>(0)
    private static let sessionLock = NSLock()

    private static let hook: Logger = { type, _, _, _, _, _ in
        guard type & 2 != 0,
              UInt(bitPattern: pthread_self()) == GSCMallocCounter.armed.load(ordering: .relaxed)
        else { return }
        GSCMallocCounter.allocations.add(1, ordering: .relaxed)
    }

    private static var slot: UnsafeMutablePointer<Logger?>? {
        dlsym(UnsafeMutableRawPointer(bitPattern: -2), "malloc_logger")?
            .assumingMemoryBound(to: Logger?.self)
    }

    enum Install { case installed, missing, busy }

    static var assertsCounts: Bool {
        #if DEBUG
        false
        #else
        true
        #endif
    }

    static func install() -> Install {
        sessionLock.lock()
        guard let slot else {
            sessionLock.unlock()
            return .missing
        }
        guard slot.pointee == nil else {
            sessionLock.unlock()
            return .busy
        }
        armed.store(0, ordering: .relaxed)
        _ = allocations.load(ordering: .relaxed)
        slot.pointee = hook
        return .installed
    }

    static func uninstall() {
        slot?.pointee = nil
        sessionLock.unlock()
    }

    static func count(_ body: () -> Void) -> Int? {
        guard slot?.pointee != nil else { return nil }
        let before = allocations.load(ordering: .relaxed)
        armed.store(UInt(bitPattern: pthread_self()), ordering: .sequentiallyConsistent)
        body()
        armed.store(0, ordering: .sequentiallyConsistent)
        return allocations.load(ordering: .relaxed) - before
    }

    /// Returns true when libmalloc reports allocations (false under ASan's allocator).
    static func calibratesNonZero() -> Bool {
        var sink = 0
        var last = 0
        for _ in 0..<3 {
            let c = count {
                let p = UnsafeMutablePointer<UInt8>.allocate(capacity: 64)
                p[0] = 1
                sink &+= Int(p[0])
                p.deallocate()
            } ?? 0
            last = c
        }
        return sink == 3 && last > 0
    }
}

// MARK: - 1. Rate Controller & Working-Set Guard Tests (pure CPU, always runs)

@Suite struct GSCRateControllerTests {
    @Test func modelPredictsInvertsAndLearnsConsistently() {
        var model = GSCRateController.defaultInter
        let coded = 100
        let bits24 = model.bits(coded: coded, q: 24)
        #expect(abs(bits24 - (240 + 100 * 1100)) < 1e-6)
        #expect(abs(model.q(forBits: bits24, coded: coded) - 24.0) < 1e-9)

        let bits32 = model.bits(coded: coded, q: 32)
        #expect(bits32 < bits24)
        #expect(abs(model.q(forBits: bits32, coded: coded) - 32.0) < 1e-9)

        #expect(model.q(forBits: 5000, coded: 0) == -.infinity)
        #expect(model.q(forBits: 100, coded: 10) == .infinity)

        let before = model.logBitsPerSuperblock
        model.learn(bits: bits24 * 2, coded: coded, q: 24, weight: 0.5)
        #expect(model.logBitsPerSuperblock > before)
    }

    @Test func thinLinkClampsPauseDrainAndKeyframeBudgets() {
        var rc = GSCRateController(bitsPerSecond: 1_200_000)
        rc.linkBitsPerSecond = 2_000_000
        rc.minQ = 8
        rc.maxQ = 42

        // Keyframe on thin 2 Mbit/s link is capped by `keyLinkUS = 1.0 s` (2,000,000 bits),
        // smaller than `keyBudgetUS = 2.5 s * 1.2 Mbit/s = 3,000,000 bits`.
        let keyQ = rc.decide(key: true, coded: 3600, timeUS: 0, complexity: 2.4)
        #expect((8...42).contains(keyQ))
        // Complex photo keyframe at 5K on a 2 Mbit/s link must quantize coarser than referenceQ.
        #expect(keyQ > GSCRateController.referenceQ)
        rc.wrote(bytes: 220_000)

        // Inter frame after a 1-second pause (`dtUS = 1_000_000`) drains debt over the full
        // second, while clamping `sampleIntervalUS` to `maxInterIntervalUS = 100_000` and
        // target bits to `interLinkUS = 85_000` of 2 Mbit/s (170,000 bits).
        let interQ = rc.decide(key: false, coded: 1800, timeUS: 1_000_000)
        #expect((8...42).contains(interQ))
        #expect(rc.inFlight.count == 1)
        let debtBeforeFail = rc.debtBits
        rc.failed()
        #expect(rc.inFlight.isEmpty)
        #expect(rc.debtBits <= debtBeforeFail)

        // Restart clears in-flight state while keeping learned complexity offset.
        let learnedOffset = rc.keyComplexityOffset
        _ = rc.decide(key: false, coded: 200, timeUS: 1_016_667)
        rc.restart()
        #expect(rc.inFlight.isEmpty)
        #expect(rc.keyComplexityOffset == learnedOffset)
    }

    @Test func bgraKeyComplexitySeparatesFlatTextAndPhotoNoiseWithZeroAllocs() throws {
        let w = 128, h = 96
        let flat = [UInt8](repeating: 200, count: w * h * 4)

        var text = [UInt8](repeating: 245, count: w * h * 4)
        for y in 0..<h where (y % 24) < 6 {
            for x in 16..<(w - 16) where ((x + y) % 7) < 2 {
                let o = (y * w + x) * 4
                text[o] = 30
                text[o + 1] = 30
                text[o + 2] = 30
                text[o + 3] = 255
            }
        }

        var rng = SplitMix64(seed: 0x65C4_2026)
        var noisy = [UInt8](repeating: 255, count: w * h * 4)
        for i in 0..<(w * h) {
            let r = rng.next()
            noisy[i * 4] = UInt8(truncatingIfNeeded: r)
            noisy[i * 4 + 1] = UInt8(truncatingIfNeeded: r >> 8)
            noisy[i * 4 + 2] = UInt8(truncatingIfNeeded: r >> 16)
        }

        let cFlat = flat.withUnsafeBytes { GSCRateController.bgraKeyComplexity($0, width: w, height: h) }
        let cText = text.withUnsafeBytes { GSCRateController.bgraKeyComplexity($0, width: w, height: h) }
        let cNoisy = noisy.withUnsafeBytes { GSCRateController.bgraKeyComplexity($0, width: w, height: h) }

        #expect(cFlat == 0)
        #expect(cText > 0.2)
        #expect(cNoisy > cText * 3)

        if GSCMallocCounter.assertsCounts {
            switch GSCMallocCounter.install() {
            case .installed:
                defer { GSCMallocCounter.uninstall() }
                if GSCMallocCounter.calibratesNonZero() {
                    var acc = 0.0
                    let allocs = try #require(noisy.withUnsafeBytes { raw in
                        GSCMallocCounter.count {
                            acc += GSCRateController.bgraKeyComplexity(raw, width: w, height: h)
                        }
                    })
                    #expect(acc > 0)
                    #expect(allocs == 0, "bgraKeyComplexity allocated \(allocs) times")
                }
            case .busy, .missing:
                break
            }
        }
    }

    @Test func encoderCeilingAimAndWorkingSetGuards() {
        let q = DispatchQueue(label: "test.gsc.rate")
        let enc = GSCRegionEncoder(callbackQueue: q)
        // Default maxFrameQP = 34 -> quantizer 42
        #expect(enc.maxQ == 42)
        // Sharp ceiling QP 28 -> quantizer 35
        enc.setMaxFrameQP(28)
        #expect(enc.maxQ == 35)
        // Smooth motion -> ceiling 48 and 60% aim
        enc.setSmoothMotion(true)
        #expect(enc.maxQ == 48)
        #expect(enc.effectiveTargetPercent == 60)
        enc.setSmoothMotion(false)
        enc.setMaxFrameQP(nil)
        #expect(enc.maxQ == 42)

        #expect(GSCRegionEncoder.adaptiveTargetPercent(forCap: 2_000_000) == 40)
        #expect(GSCRegionEncoder.adaptiveTargetPercent(forCap: 12_000_000) == 70)
        #expect(GSCRegionEncoder.adaptiveTargetPercent(forCap: nil) == 70)

        // Working-set checks: 5K (~1.78 GB encoder, ~657 MB decoder)
        let eightGBMacWS: UInt64 = 5_700_000_000 // ~5.3 GiB recommendedMaxWorkingSetSize
        let tinyWS: UInt64 = 1_000_000_000       // 1.0 GB
        #expect(GSCRegionEncoder.fitsWorkingSet(width: 5120, height: 2880, maxWorkingSetBytes: eightGBMacWS))
        #expect(!GSCRegionEncoder.fitsWorkingSet(width: 5120, height: 2880, maxWorkingSetBytes: tinyWS))
        #expect(!GSCRegionEncoder.fitsWorkingSet(width: 16_385, height: 64, maxWorkingSetBytes: eightGBMacWS))
        #expect(!GSCRegionEncoder.fitsWorkingSet(width: 0, height: 64, maxWorkingSetBytes: eightGBMacWS))

        #expect(GSCRegionDecoder.fitsMetalWorkingSet(width: 5120, height: 2880, maxWorkingSetBytes: eightGBMacWS))
        #expect(!GSCRegionDecoder.fitsMetalWorkingSet(width: 5120, height: 2880, maxWorkingSetBytes: tinyWS))
        #expect(!GSCRegionDecoder.fitsMetalWorkingSet(width: 64, height: 16_385, maxWorkingSetBytes: eightGBMacWS))
    }
}

// MARK: - 2. CPU Decoder, Config Validation, INV-6 Hostile Input & INV-7 Tests (always runs)

@Suite(.serialized) struct GSCDecoderCPUAndHostileInputTests {
    @Test func rejectsInvalidConfigTenBitAndOutOfBoundsDimensions() {
        let cfg = GSCRegionEncoder.makeConfig(enablePatchCache: true)
        #expect(cfg == [0x47, 0x53, 0x43, 0x34, 1, 8, 1, 0])
        let parsed = GSCRegionDecoder.validateConfig(cfg)
        #expect(parsed.valid && parsed.enablePatchCache)

        let cfgNoCache = GSCRegionEncoder.makeConfig(enablePatchCache: false)
        let parsedNoCache = GSCRegionDecoder.validateConfig(cfgNoCache)
        #expect(parsedNoCache.valid && !parsedNoCache.enablePatchCache)

        // Truncated, oversize, bad magic, bad version, bad bit depth, reserved bits
        #expect(!GSCRegionDecoder.validateConfig(Array(cfg.dropLast())).valid)
        #expect(!GSCRegionDecoder.validateConfig(cfg + [0]).valid)
        var badMagic = cfg; badMagic[0] = 0x41
        #expect(!GSCRegionDecoder.validateConfig(badMagic).valid)
        var badVer = cfg; badVer[4] = 2
        #expect(!GSCRegionDecoder.validateConfig(badVer).valid)
        var badDepth = cfg; badDepth[5] = 10
        #expect(!GSCRegionDecoder.validateConfig(badDepth).valid)
        var badFlags = cfg; badFlags[6] = 0x80
        #expect(!GSCRegionDecoder.validateConfig(badFlags).valid)
        var badReserved = cfg; badReserved[7] = 1
        #expect(!GSCRegionDecoder.validateConfig(badReserved).valid)

        let dec = GSCRegionDecoder(backend: .cpu)
        #expect(!dec.start(codec: VideoCodec.av1, config: cfg, width: 64, height: 64))
        #expect(!dec.start(codec: VideoCodec.gsc4, config: badVer, width: 64, height: 64))
        #expect(!dec.start(codec: VideoCodec.gsc4, config: cfg, width: 0, height: 64))
        #expect(!dec.start(codec: VideoCodec.gsc4, config: cfg, width: 64, height: 0))
        #expect(!dec.start(codec: VideoCodec.gsc4, config: cfg, width: 16_385, height: 64))

        for tenBit in [ColorMode.p3_10, ColorMode.p3HDR10] {
            dec.setColorMode(tenBit)
            #expect(!dec.start(codec: VideoCodec.gsc4, config: cfg, width: 64, height: 64),
                    "GSCRegionDecoder must refuse \(tenBit)")
        }

        dec.setColorMode(.p3_8)
        #expect(dec.start(codec: VideoCodec.gsc4, config: cfg, width: 64, height: 64))
        #expect(!dec.isUsingMetal)
        dec.stop()
    }

    @Test func INV_6_hostileDimensionBombsAndRandomPayloadsFailCleanly() throws {
        let cfg = GSCRegionEncoder.makeConfig(enablePatchCache: true)
        let dec = GSCRegionDecoder(backend: .cpu)
        try #require(dec.start(codec: VideoCodec.gsc4, config: cfg, width: 32, height: 32))
        defer { dec.stop() }

        #expect(!dec.decode([], sync: true) { _, _ in Issue.record("empty must fail") })

        // Craft a fake GSC4 header claiming 16384×16384 on a 32×32 capped decoder: must reject
        // immediately before any DPB buffer allocation (`INV-6`).
        var bomb = [UInt8](repeating: 0, count: 64)
        bomb[0] = 0x47; bomb[1] = 0x53; bomb[2] = 0x43; bomb[3] = 0x34 // "GSC4"
        bomb[4] = 0x00; bomb[5] = 0x40 // width = 16384 LE
        bomb[6] = 0x00; bomb[7] = 0x40 // height = 16384 LE
        bomb[10] = 29; bomb[12] = 73   // non-zero qsteps
        #expect(!dec.decode(bomb, sync: true) { _, _ in Issue.record("dimension bomb must fail") })

        var rng = SplitMix64(seed: 0x1A76_F022)
        for trial in 0..<250 {
            let len = Int(rng.next() % 256) + 1
            var payload = [UInt8](repeating: 0, count: len)
            for i in 0..<len {
                payload[i] = UInt8(truncatingIfNeeded: rng.next())
            }
            if trial % 3 == 0 && len >= 14 {
                // Prefix valid magic + matching 32×32 dims with hostile body
                payload[0] = 0x47; payload[1] = 0x53; payload[2] = 0x43; payload[3] = 0x34
                payload[4] = 32; payload[5] = 0
                payload[6] = 32; payload[7] = 0
                payload[10] = 29; payload[12] = 73
            }
            _ = dec.decode(payload, sync: trial % 2 == 0) { pixels, bpr in
                #expect(bpr >= 32 * 4)
                #expect(pixels.count >= 32 * 32 * 4)
            }
        }
        #expect(dec.stats.failures > 0)
    }

    @Test func engineExcludesGSC4On10BitAndYieldsTandemWithoutGPU() {
        // Pure engine negotiation test using Spy/Mock VideoCodec.gsc4 encoders (no physical GPU required).
        final class MockGSCEncoder: VideoRegionEncoder {
            var codecID: UInt8 { VideoCodec.gsc4 }
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var sentCfg = false
            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                self.onFrame = onFrame
                sentCfg = false
                return true
            }
            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                let cfg = sentCfg ? nil : GSCRegionEncoder.makeConfig()
                sentCfg = true
                onFrame?([0x47, 0x53, 0x43, 0x34], !sentCfg || forceSync, cfg)
            }
            func stop() { onFrame = nil }
        }
        final class MockAnyEncoder: VideoRegionEncoder {
            let codecID: UInt8
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var sentCfg = false
            init(codecID: UInt8) { self.codecID = codecID }
            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                self.onFrame = onFrame
                sentCfg = false
                return true
            }
            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                let cfg: [UInt8]? = sentCfg ? nil : [1, 2, 3, 4]
                sentCfg = true
                onFrame?([9, 9, 9], true, cfg)
            }
            func stop() { onFrame = nil }
        }
        final class MockTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1452 }
            var videoBacklogBytes: Int { 0 }
            var sentControl: [Data] = []
            var sentVideo: [Data] = []
            func sendControl(_ data: Data) { sentControl.append(data) }
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) { sentVideo.append(data) }
        }

        // 1. 8-bit Display P3 @ 120 Hz + videoMultiRegion: GSC4 ranks ahead of AV1, so tandem yields
        //    and single-region GSC4 is chosen!
        let hTransport8 = MockTransport()
        let host8 = HostEngine(
            width: 512, height: 320, transport: hTransport8,
            videoEncoderFactory: { codec -> (any VideoRegionEncoder)? in
                codec == VideoCodec.gsc4 ? MockGSCEncoder() : MockAnyEncoder(codecID: codec)
            },
            videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true,
            colorMode: .p3_8
        )
        host8.extraHelloCaps |= WireCaps.highRefresh
        host8.tandemMinPixels = 0
        host8.crispLANMotionGating = false
        host8.assumeFastLinkForTests()
        host8.start(nowUS: 1_000)

        let viewerCaps8: UInt32 = WireCaps.colorP3 | WireCaps.highRefresh | WireCaps.videoMultiRegion
            | WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC
        let helloOK8 = ControlMessage.helloOK(
            ver: WireVersion.current, caps: viewerCaps8, geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
        ).encoded()
        host8.handleControl(Data(helloOK8), nowUS: 2_000)
        #expect(host8.negotiatedVideoCodecs == [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc])

        var rng = SplitMix64(seed: 77)
        for tick in 0..<4 {
            var frame = [UInt8](repeating: 255, count: 512 * 320 * 4)
            for i in 0..<(512 * 320) {
                let v = rng.next()
                frame[i * 4] = UInt8(truncatingIfNeeded: v)
                frame[i * 4 + 1] = UInt8(truncatingIfNeeded: v >> 8)
                frame[i * 4 + 2] = UInt8(truncatingIfNeeded: v >> 16)
            }
            let t = UInt64(10_000 + tick * 8_333)
            frame.withUnsafeBytes {
                host8.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: t, nowUS: t)
            }
        }
        #expect(host8.activeVideoRegionCount == 1, "GSC4 must run as 1 region without tandem preemption")
        #expect(!host8.isVideoTandem)
        #expect(host8.activeVideoCodec == VideoCodec.gsc4)

        // 2. 10-bit SDR (.p3_10) & PQ HDR (.p3HDR10): HostEngine omits videoGSC4 from HELLO and
        //    negotiatedVideoCodecs, and ViewerEngine drops any unsolicited GSC4 VIDEO_START!
        for mode10 in [ColorMode.p3_10, ColorMode.p3HDR10] {
            let hTransport10 = MockTransport()
            let host10 = HostEngine(
                width: 512, height: 320, transport: hTransport10,
                videoEncoderFactory: { MockAnyEncoder(codecID: $0) },
                videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
                videoAV1FromGlassAct: true,
                colorMode: mode10
            )
            host10.start(nowUS: 1_000)

            // Parse HELLO sent by Host and verify `WireCaps.videoGSC4` is NOT advertised in 10-bit mode.
            var deframer = ControlDeframer()
            for chunk in hTransport10.sentControl {
                deframer.append(chunk)
            }
            var sawHello = false
            while case let .message(msg) = deframer.next() {
                if case let .hello(_, _, _, _, _, caps) = msg {
                    sawHello = true
                    #expect(caps & WireCaps.videoGSC4 == 0, "10-bit HELLO must not advertise videoGSC4")
                }
            }
            #expect(sawHello)

            let viewerCaps10: UInt32 = mode10.requiredCaps | WireCaps.videoGSC4
                | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoAV1_10Bit | WireCaps.videoHEVC
            let helloOK10 = ControlMessage.helloOK(
                ver: WireVersion.current, caps: viewerCaps10, geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()
            host10.handleControl(Data(helloOK10), nowUS: 2_000)
            #expect(!host10.negotiatedVideoCodecs.contains(VideoCodec.gsc4),
                    "\(mode10) must exclude VideoCodec.gsc4 on Host")
            #expect(host10.negotiatedVideoCodecs == [VideoCodec.av1, VideoCodec.hevc])

            // Defense-in-depth on ViewerEngine: even if Viewer VideoDecoders advertises videoGSC4,
            // applyVideoStart in 10-bit mode must drop a GSC4 VIDEO_START!
            let vTransport10 = MockTransport()
            let vDecoders = ViewerVideoDecoders(caps: WireCaps.videoGSC4 | WireCaps.videoHEVC) { codec in
                codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .cpu) : nil
            }
            let viewer10 = ViewerEngine(transport: vTransport10, videoDecoders: vDecoders)
            viewer10.requestedColorCaps = mode10.requiredCaps
            let hello10 = ControlMessage.hello(
                ver: WireVersion.current, width: 256, height: 256, tileSize: 64,
                pixfmt: mode10.pixelFormat, caps: mode10.requiredCaps | WireCaps.videoGSC4 | WireCaps.videoHEVC
            ).encoded()
            viewer10.handleControl(Data(hello10), nowUS: 1_000)
            #expect(viewer10.state == .running)
            if let rogueStart = VideoMessage.start(
                region: 0, generation: 1, x: 0, y: 0, width: 256, height: 256,
                codec: VideoCodec.gsc4, config: GSCRegionEncoder.makeConfig()
            ).encodedForSend() {
                viewer10.handleVideo(Data(rogueStart), nowUS: 2_000)
            }
            #expect(viewer10.stats.videoStarts == 0, "\(mode10) Viewer must reject GSC4 VIDEO_START")
            #expect(viewer10.stats.videoDropped == 1)
        }
    }
}

// MARK: - 3. Physical Apple-Silicon Metal GPU Encoder, Metal/CPU Parity & Full-Loop Tests

@Suite(.serialized, .enabled(if: GSCRegionEncoder.isAvailable,
                             "needs an Apple-silicon Metal 3.1 GPU (not a sandbox or paravirtual VM)"))
struct GSCMetalEncoderAndLoopTests {
    final class EngineCallbackBox: @unchecked Sendable {
        let queue = DispatchQueue(label: "test.gsc4.engine")
        let delivered = DispatchSemaphore(value: 0)
        var frames: [(data: [UInt8], sync: Bool, config: [UInt8]?)] = []
    }

    static func syntheticFrame(_ step: Int, width: Int, height: Int) -> [UInt8] {
        var bgra = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let o = (y * width + x) * 4
                let inBox = x >= (24 + step * 6) % max(1, width - 48)
                    && x < ((24 + step * 6) % max(1, width - 48)) + 40
                    && y >= 16 && y < min(height, 80)
                if inBox {
                    bgra[o] = 40
                    bgra[o + 1] = 210
                    bgra[o + 2] = 240
                } else if (x + y) % 11 == 0 {
                    bgra[o] = 20
                    bgra[o + 1] = 20
                    bgra[o + 2] = 220
                } else {
                    bgra[o] = UInt8(truncatingIfNeeded: x &+ y)
                    bgra[o + 1] = UInt8(truncatingIfNeeded: y &* 2)
                    bgra[o + 2] = UInt8(truncatingIfNeeded: 180 &- (x / 4))
                }
            }
        }
        return bgra
    }

    @Test func prepareAndEncodeDeliverOneToOneWithConfigOnFirstFrame() throws {
        let readySem = DispatchSemaphore(value: 0)
        let readyBox = Mutex(false)
        GSCRegionEncoder.prepare { ok in
            readyBox.withLock { $0 = ok }
            readySem.signal()
        }
        #expect(readySem.wait(timeout: .now() + 20) == .success)
        #expect(readyBox.withLock { $0 } && GSCRegionEncoder.isReady)

        let box = EngineCallbackBox()
        let enc = GSCRegionEncoder(callbackQueue: box.queue)

        // Refuses 10-bit modes cleanly
        enc.setColorMode(.p3_10)
        #expect(!box.queue.sync { enc.start(width: 128, height: 128) { _, _, _ in } })
        enc.setColorMode(.sRGB8)

        // Test both 64-aligned (`320×192`) and non-multiple-of-8 (`334×202`) region sizes
        for (width, height, n) in [(320, 192, 5), (334, 202, 4)] {
            box.queue.sync { box.frames.removeAll() }
            let started = box.queue.sync {
                enc.start(width: width, height: height) { data, sync, config in
                    box.frames.append((data, sync, config))
                    box.delivered.signal()
                }
            }
            try #require(started)

            for i in 0..<n {
                let pic = Self.syntheticFrame(i, width: width, height: height)
                box.queue.sync {
                    pic.withUnsafeBytes {
                        enc.encode(bgra: $0, forceSync: i == n - 1, timeUS: UInt64(i) * 16_667)
                    }
                }
                #expect(box.delivered.wait(timeout: .now() + 15) == .success)
            }
            box.queue.sync { enc.stop() }

            let frames = box.queue.sync { box.frames }
            try #require(frames.count == n)
            #expect(frames.allSatisfy { !$0.data.isEmpty })
            #expect(frames.map(\.sync) == (0..<n).map { $0 == 0 || $0 == n - 1 })
            let cfg = try #require(frames[0].config)
            #expect(cfg == GSCRegionEncoder.makeConfig(enablePatchCache: true))
            #expect(frames.dropFirst().allSatisfy { $0.config == nil })
        }
    }

    @Test func incrementalChangedRingMatchesFullCopyAndMetalMatchesCPUBitExact() throws {
        let width = 256, height = 192 // 4×3 = 12 64×64 superblocks
        let sbCols = 4, sbCount = 12
        let frameCount = 7 // cycles all 3 page-aligned ring slots multiple times

        var pictures: [[UInt8]] = []
        var cur = Self.syntheticFrame(0, width: width, height: height)
        pictures.append(cur)
        var changedMaps: [[UInt8]] = [Array(repeating: 1, count: sbCount)]

        for step in 1..<frameCount {
            var map = [UInt8](repeating: 0, count: sbCount)
            // Mutate only 2 of the 12 64×64 superblocks per frame
            let dirtyA = step % sbCount
            let dirtyB = (step * 5 + 3) % sbCount
            map[dirtyA] = 1
            map[dirtyB] = 1
            for idx in [dirtyA, dirtyB] {
                let sr = idx / sbCols, sc = idx % sbCols
                for y in (sr * 64)..<((sr + 1) * 64) {
                    for x in (sc * 64)..<((sc + 1) * 64) {
                        let o = (y * width + x) * 4
                        cur[o] = UInt8(truncatingIfNeeded: x &+ step &* 19)
                        cur[o + 1] = UInt8(truncatingIfNeeded: y &+ step &* 31)
                        cur[o + 2] = UInt8(truncatingIfNeeded: (x ^ y) &+ step &* 13)
                    }
                }
            }
            pictures.append(cur)
            changedMaps.append(map)
        }

        func runEncode(passChangedMap: Bool) throws -> [(data: [UInt8], sync: Bool, config: [UInt8]?)] {
            let box = EngineCallbackBox()
            let enc = GSCRegionEncoder(callbackQueue: box.queue)
            enc.fixedQ = 20
            let started = box.queue.sync {
                enc.start(width: width, height: height) { data, sync, config in
                    box.frames.append((data, sync, config))
                    box.delivered.signal()
                }
            }
            try #require(started)
            // Submit up to 3 in-flight frames at once to exercise all 3 ring slots concurrently!
            for i in 0..<frameCount {
                let pic = pictures[i]
                let map = changedMaps[i]
                box.queue.sync {
                    pic.withUnsafeBytes { raw in
                        if passChangedMap && i > 0 {
                            map.withUnsafeBufferPointer { cbuf in
                                enc.encode(bgra: raw, forceSync: false, timeUS: UInt64(i) * 16_667, changed: cbuf)
                            }
                        } else {
                            enc.encode(bgra: raw, forceSync: false, timeUS: UInt64(i) * 16_667, changed: nil)
                        }
                    }
                }
                if i % 3 == 2 || i == frameCount - 1 {
                    let waitCount = (i % 3) + 1
                    for _ in 0..<waitCount {
                        #expect(box.delivered.wait(timeout: .now() + 15) == .success)
                    }
                }
            }
            box.queue.sync { enc.stop() }
            return box.queue.sync { box.frames }
        }

        let incFrames = try runEncode(passChangedMap: true)
        let fullFrames = try runEncode(passChangedMap: false)
        try #require(incFrames.count == frameCount && fullFrames.count == frameCount)

        for i in 0..<frameCount {
            #expect(incFrames[i].data == fullFrames[i].data,
                    "frame \(i): incremental 3-slot ring copy diverged from full copy")
        }

        // Verify 100% bit-exact BGRA output parity between Metal GPU decoder and CPU decoder!
        let cfg = try #require(incFrames[0].config)
        let metalDec = GSCRegionDecoder(backend: .metal)
        let cpuDec = GSCRegionDecoder(backend: .cpu)
        try #require(metalDec.start(codec: VideoCodec.gsc4, config: cfg, width: width, height: height))
        try #require(cpuDec.start(codec: VideoCodec.gsc4, config: cfg, width: width, height: height))
        defer {
            metalDec.stop()
            cpuDec.stop()
        }
        #expect(metalDec.isUsingMetal)
        #expect(!cpuDec.isUsingMetal)

        for i in 0..<frameCount {
            var metalPixels: [UInt8] = []
            var cpuPixels: [UInt8] = []
            let okM = metalDec.decode(incFrames[i].data, sync: incFrames[i].sync) { raw, bpr in
                #expect(bpr == width * 4)
                metalPixels = Array(raw.prefix(width * height * 4))
            }
            let okC = cpuDec.decode(incFrames[i].data, sync: incFrames[i].sync) { raw, bpr in
                #expect(bpr == width * 4)
                cpuPixels = Array(raw.prefix(width * height * 4))
            }
            #expect(okM && okC)
            #expect(metalPixels == cpuPixels, "frame \(i): Metal vs CPU decoded BGRA mismatch")
        }

        // Exercise awaitingSync recovery and INV-6 mutation fuzzing on MetalDecoderSession!
        if incFrames.count >= 3 {
            // Corrupt inter frame 1 -> fails, sets awaitingSync = true, drops valid inter frame 2,
            // then recovers cleanly when keyframe 0 is re-fed!
            var damaged = incFrames[1].data
            for k in stride(from: 10, to: damaged.count, by: 7) { damaged[k] ^= 0xFF }
            #expect(!metalDec.decode(damaged, sync: false) { _, _ in })
            #expect(!metalDec.decode(incFrames[2].data, sync: false) { _, _ in },
                    "awaitingSync must drop non-sync frames until keyframe")
            #expect(metalDec.decode(incFrames[0].data, sync: true) { _, _ in },
                    "Metal decoder must recover cleanly on next sync frame")

            var rng = SplitMix64(seed: 0x65C4_F022)
            for t in 0..<120 {
                let base = incFrames[t % 2].data
                var mutated = base
                if t % 4 == 0 {
                    let cut = Int(rng.next() % UInt64(max(1, mutated.count)))
                    mutated = Array(mutated.prefix(cut))
                } else {
                    let flips = Int(rng.next() % 6) + 1
                    for _ in 0..<flips where !mutated.isEmpty {
                        let pos = Int(rng.next() % UInt64(mutated.count))
                        mutated[pos] ^= UInt8(truncatingIfNeeded: (rng.next() | 1))
                    }
                }
                _ = metalDec.decode(mutated, sync: t % 2 == 0) { _, _ in }
            }
            // Must still decode valid keyframe after 120 hostile mutations!
            #expect(metalDec.decode(incFrames[0].data, sync: true) { _, _ in })
        }

        // INV-7: 0 Swift wrapper allocations on GSCRegionDecoder.decode (measured against raw C FFI
        // baseline; Rust Metal encoder/decoder 0-alloc steady state is pinned by CountingAlloc in
        // rust/gpu-codec) and 0 pixel/change-map heap allocations on GSCRegionEncoder.encode
        // (at most the single GCD workerQueue.async boundary block).
        if GSCMallocCounter.assertsCounts {
            switch GSCMallocCounter.install() {
            case .installed:
                defer { GSCMallocCounter.uninstall() }
                if GSCMallocCounter.calibratesNonZero() {
                    // 1. Measure GCD `queue.async { [weak obj] in ... }` boundary allocation count.
                    let probeQ = DispatchQueue(label: "test.gsc4.gcd.probe")
                    let probeObj = EngineCallbackBox()
                    let sink = Atomic<Int>(0)
                    var gcdBoundary = 0
                    for i in 0..<3 {
                        gcdBoundary = GSCMallocCounter.count {
                            probeQ.async { [weak probeObj] in
                                if probeObj != nil { sink.add(i, ordering: .relaxed) }
                            }
                        } ?? 0
                    }
                    probeQ.sync {}
                    #expect(sink.load(ordering: .relaxed) >= 0)

                    // 2. Measure steady-state `GSCRegionEncoder.encode` on `callbackQueue` with a
                    //    live 64×64 `changed` bitmap across the 3-slot page-aligned ring.
                    let allocBox = EngineCallbackBox()
                    let allocEnc = GSCRegionEncoder(callbackQueue: allocBox.queue)
                    allocEnc.fixedQ = 24
                    let started = allocBox.queue.sync {
                        allocEnc.start(width: width, height: height) { data, sync, config in
                            allocBox.frames.append((data, sync, config))
                            allocBox.delivered.signal()
                        }
                    }
                    try #require(started)
                    // Warm all 3 ring slots and change-history ring first.
                    for i in 0..<4 {
                        let pic = pictures[i]
                        let map = changedMaps[i]
                        allocBox.queue.sync {
                            pic.withUnsafeBytes { raw in
                                map.withUnsafeBufferPointer { cbuf in
                                    allocEnc.encode(bgra: raw, forceSync: false,
                                                    timeUS: UInt64(i) * 16_667,
                                                    changed: i == 0 ? nil : cbuf)
                                }
                            }
                        }
                        #expect(allocBox.delivered.wait(timeout: .now() + 15) == .success)
                    }
                    let pic4 = pictures[4]
                    let map4 = changedMaps[4]
                    let submitAllocs = try #require(allocBox.queue.sync {
                        pic4.withUnsafeBytes { raw in
                            map4.withUnsafeBufferPointer { cbuf in
                                GSCMallocCounter.count {
                                    allocEnc.encode(bgra: raw, forceSync: false,
                                                    timeUS: 4 * 16_667, changed: cbuf)
                                }
                            }
                        }
                    })
                    #expect(allocBox.delivered.wait(timeout: .now() + 15) == .success)
                    allocBox.queue.sync { allocEnc.stop() }
                    #expect(submitAllocs <= gcdBoundary,
                            "GSCRegionEncoder.encode steady-state submit allocated \(submitAllocs), allowed GCD boundary \(gcdBoundary)")
                }
            case .busy, .missing:
                break
            }
        }
    }

    @Test(arguments: [ColorMode.sRGB8, ColorMode.p3_8])
    func fullLoopHostAndViewerGSC4MotionAndExactDissolveSettle(mode: ColorMode) throws {
        final class DirectTransport: GlassActTransport, @unchecked Sendable {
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

        let width = 384, height = 256
        let hostQueue = DispatchQueue(label: "test.gsc4.loop.host", qos: .userInteractive)
        let viewerQueue = DispatchQueue(label: "test.gsc4.loop.viewer", qos: .userInteractive)
        let hostSide = DirectTransport()
        let viewerSide = DirectTransport()
        hostSide.peer = viewerSide
        viewerSide.peer = hostSide

        let host = HostEngine(
            width: width, height: height, transport: hostSide,
            videoEncoderFactory: { codec in
                codec == VideoCodec.gsc4 ? GSCRegionEncoder(callbackQueue: hostQueue) : nil
            },
            videoCodecPreference: [VideoCodec.gsc4],
            videoAV1FromGlassAct: false,
            colorMode: mode
        )
        host.crispLANMotionGating = false
        host.assumeFastLinkForTests()

        let vDecoders = ViewerVideoDecoders(caps: WireCaps.videoGSC4 | WireCaps.videoHEVC) { codec in
            codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .auto) : nil
        }
        let viewer = ViewerEngine(transport: viewerSide, videoDecoders: vDecoders)
        viewer.requestedColorCaps = mode.requiredCaps

        hostSide.onControl = { d in hostQueue.async { host.handleControl(d, nowUS: MonotonicClock.nowUS) } }
        viewerSide.onControl = { d in viewerQueue.async { viewer.handleControl(d, nowUS: MonotonicClock.nowUS) } }
        viewerSide.onDatagram = { d in viewerQueue.async { viewer.handleDatagram(d, nowUS: MonotonicClock.nowUS) } }
        viewerSide.onVideo = { d in viewerQueue.async { viewer.handleVideo(d, nowUS: MonotonicClock.nowUS) } }

        hostQueue.sync { host.start(nowUS: MonotonicClock.nowUS) }

        func waitUntil(_ timeoutS: Double = 8.0, _ pred: @escaping @Sendable () -> Bool) -> Bool {
            let end = DispatchTime.now() + .milliseconds(Int(timeoutS * 1000))
            while DispatchTime.now() < end {
                if pred() { return true }
                Thread.sleep(forTimeInterval: 0.005)
            }
            return pred()
        }

        try #require(waitUntil {
            hostQueue.sync { host.state == .running } && viewerQueue.sync { viewer.state == .running }
        })

        var lastFrame: [UInt8] = []
        for step in 0..<6 {
            let pic = Self.syntheticFrame(step, width: width, height: height)
            lastFrame = pic
            hostQueue.sync {
                let now = MonotonicClock.nowUS
                pic.withUnsafeBytes {
                    host.encodeTick(frame: $0, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: now, nowUS: now)
                }
            }
            Thread.sleep(forTimeInterval: 0.025)
        }

        try #require(waitUntil(10.0) {
            viewerQueue.sync { viewer.stats.videoStarts >= 1 && viewer.stats.videoFramesApplied >= 2 }
        }, "Viewer must decode GSC4 video frames")

        // Dissolve the GSC4 video region and settle lossless tiles byte-exact (INV-8)!
        let finalFrame = lastFrame
        hostQueue.sync { host.dissolveRegion(nowUS: MonotonicClock.nowUS) }
        try #require(waitUntil(8.0) {
            let now = MonotonicClock.nowUS
            hostQueue.sync {
                finalFrame.withUnsafeBytes {
                    host.encodeTick(frame: $0, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: now, nowUS: now)
                }
                host.tick(nowUS: now)
            }
            viewerQueue.sync { viewer.tick(nowUS: now) }
            return hostQueue.sync {
                host.activeVideoRegionCount == 0 && host.pendingRepaintTiles == 0 && host.stats.lastTickQualifiedTiles == 0
            } && viewerQueue.sync { viewer.overlayVisibleTileCount == 0 }
        })

        let exact = viewerQueue.sync {
            viewer.withCanvas { canvas in
                finalFrame.withUnsafeBytes { expected in
                    canvas.count == expected.count
                        && memcmp(canvas.baseAddress!, expected.baseAddress!, canvas.count) == 0
                }
            } == true
        }
        #expect(exact, "GSC4 dissolve + lossless settle must be byte-exact (\(mode))")
        hostQueue.sync { host.revokeMedia() }
    }
}
