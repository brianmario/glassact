import Foundation
import GlassActSync
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import Testing
@testable import GlassActCore

/// Spatial tandem (2-region HEVC + Hybrid AV1) Host/Viewer negotiation,
/// independent per-slot pacing/sync/stall recovery, live upgrade, and faulted
/// byte-exact convergence (§3.8, §4.6, §5, §12).
@Suite struct TandemVideoTests {
    private final class SpyEncoder: VideoRegionEncoder, @unchecked Sendable {
        let codecID: UInt8
        var startedRect: (width: Int, height: Int)?
        var targetFrameRate = 0
        var bitrateCaps: [Int?] = []
        var submittedCount = 0
        var syncSubmits = 0
        var stopped = false
        var stallDeliveries = false
        private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
        private var sentConfig = false
        private var width = 0, height = 0

        init(codecID: UInt8) { self.codecID = codecID }

        func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
            self.width = width
            self.height = height
            startedRect = (width, height)
            self.onFrame = onFrame
            sentConfig = false
            return true
        }

        func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
            submittedCount += 1
            if forceSync { syncSubmits += 1 }
            guard !stallDeliveries else { return }
            let cfg: [UInt8]? = sentConfig ? nil : MockVideoEncoder.config(width: width, height: height)
            sentConfig = true
            var payload = [UInt8](repeating: 0, count: 4 + width * height * 4)
            payload[0] = forceSync ? 1 : 0
            payload.withUnsafeMutableBytes { dst in
                dst.baseAddress!.advanced(by: 4).copyMemory(from: bgra.baseAddress!, byteCount: width * height * 4)
            }
            onFrame?(payload, forceSync, cfg)
        }

        func setBitrateCap(_ bitsPerSecond: Int?) { bitrateCaps.append(bitsPerSecond) }
        func setTargetFrameRate(_ hz: Int) { targetFrameRate = hz }
        func stop() { stopped = true; onFrame = nil }
    }

    private final class SpyDecoder: VideoRegionDecoder {
        var width = 0, height = 0
        func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
            self.width = width
            self.height = height
            return true
        }
        func decode(_ data: [UInt8], sync: Bool,
                    onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
            guard data.count == 4 + width * height * 4 else { return false }
            data.withUnsafeBytes { raw in
                onPixels(UnsafeRawBufferPointer(rebasing: raw[4...]), width * 4)
            }
            return true
        }
        func stop() {}
    }

    private func makeTandemHarness(width: Int = 256, height: Int = 320,
                                   faults: FaultConfig = .none,
                                   highRefresh: Bool = true,
                                   viewerMultiRegion: Bool = true,
                                   colorMode: ColorMode = .sRGB8,
                                   tandemMinPixels: Int = 0,
                                   av1Ready: @escaping @Sendable () -> Bool = { true }) -> (Harness, Mutex<[SpyEncoder]>) {
        let created = Mutex<[SpyEncoder]>([])
        let caps: UInt32 = WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct
            | WireCaps.videoReducedFrames | WireCaps.videoAV1_10Bit
            | (viewerMultiRegion ? WireCaps.videoMultiRegion : 0)
        let decoders = ViewerVideoDecoders(caps: caps) { _ in SpyDecoder() }
        let h = Harness(
            width: width, height: height, faults: faults, video: true,
            hostCodecs: [VideoCodec.av1, VideoCodec.hevc],
            encoderFactory: { codec in
                if codec == VideoCodec.av1 && !av1Ready() { return nil }
                let enc = SpyEncoder(codecID: codec)
                created.withLock { $0.append(enc) }
                return enc
            },
            viewerDecoders: decoders,
            hostAV1FromGlassAct: true,
            colorMode: colorMode,
            fastLink: true,
            highRefresh: highRefresh
        )
        h.host.tandemMinPixels = tandemMinPixels
        h.host.crispLANMotionGating = false
        return (h, created)
    }

    @Test func tandemNegotiationGatingAndBackwardCompat() {
        var rng = SplitMix64(seed: 101)
        // 1. Eligible: 120 Hz + videoMultiRegion + Glass Act AV1 + HEVC -> 2 spatial tandem regions.
        let (h, created) = makeTandemHarness(width: 256, height: 320) // 4x5 tiles -> top 2 rows (128px) + bottom 3 rows (192px)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        h.run(untilUS: h.now + 20_000)
        #expect(h.host.multiRegionNegotiated)
        #expect(h.host.activeVideoRegionCount == 2)
        #expect(h.host.isVideoTandem)
        #expect(h.viewer.activeVideoRegionCount == 2)
        let encs = created.withLock { $0 }
        #expect(encs.count == 2)
        let hevcEnc = encs.first { $0.codecID == VideoCodec.hevc }
        let av1Enc = encs.first { $0.codecID == VideoCodec.av1 }
        #expect(hevcEnc?.startedRect?.width == 256 && hevcEnc?.startedRect?.height == 128)
        #expect(av1Enc?.startedRect?.width == 256 && av1Enc?.startedRect?.height == 192)
        #expect(hevcEnc?.targetFrameRate == 120)
        #expect(av1Enc?.targetFrameRate == 120)
        #expect(h.host.videoRate.maxRateBytesPerSecond == 2 * VideoRateController.maxRate)

        // 2. Released Viewer without `videoMultiRegion` stays single-region (§12).
        let (legacy, legacyCreated) = makeTandemHarness(width: 256, height: 320, viewerMultiRegion: false)
        legacy.frame.fillRandom(&rng)
        legacy.encodeFrame()
        #expect(!legacy.host.multiRegionNegotiated)
        #expect(legacy.host.activeVideoRegionCount == 1)
        #expect(!legacy.host.isVideoTandem)
        #expect(legacyCreated.withLock { $0.first?.targetFrameRate } == 120)

        // 3. 60 Hz session (no `highRefresh`) stays single-region.
        let (sixty, sixtyCreated) = makeTandemHarness(width: 256, height: 320, highRefresh: false)
        sixty.frame.fillRandom(&rng)
        sixty.encodeFrame()
        #expect(sixty.host.activeVideoRegionCount == 1)
        #expect(sixtyCreated.withLock { $0.first?.targetFrameRate } == 60)

        // 4. Below `tandemMinPixels` stays single-region.
        let (small, _) = makeTandemHarness(width: 256, height: 320, tandemMinPixels: 8_000_000)
        small.frame.fillRandom(&rng)
        small.encodeFrame()
        #expect(small.host.activeVideoRegionCount == 1)

        // 5. Thin link (`rateLimit < 20 Mbps`) stays single-region.
        let (thin, _) = makeTandemHarness(width: 256, height: 320)
        thin.host.rateLimit = .megabits(6)
        thin.frame.fillRandom(&rng)
        thin.encodeFrame()
        #expect(thin.host.activeVideoRegionCount == 1)

        // 6. Explicit opt-out (`tandemEnabled = false`) stays single-region.
        let (disabled, _) = makeTandemHarness(width: 256, height: 320)
        disabled.host.tandemEnabled = false
        disabled.frame.fillRandom(&rng)
        disabled.encodeFrame()
        #expect(disabled.host.activeVideoRegionCount == 1)

        // 7. Unmeasured high-RTT WAN cold start stays single-region AV1 until link proves >= 20 Mbps.
        var wanFaults = FaultConfig()
        wanFaults.latencyMinUS = 30_000
        wanFaults.latencyMaxUS = 40_000
        wanFaults.seed = 7
        let (wan, _) = makeTandemHarness(width: 256, height: 320, faults: wanFaults)
        wan.frame.fillRandom(&rng)
        wan.encodeFrame()
        #expect(wan.host.srttUS > HostEngine.tandemColdStartMaxSrttUS)
        #expect(wan.host.activeVideoRegionCount == 1)
        #expect(!wan.host.isVideoTandem)
    }

    @Test func independentHalfMotionAndPerRegionSyncRequest() throws {
        var rng = SplitMix64(seed: 202)
        let (h, created) = makeTandemHarness(width: 256, height: 320)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        let encs = created.withLock { $0 }
        let hevcEnc = try #require(encs.first { $0.codecID == VideoCodec.hevc })
        let av1Enc = try #require(encs.first { $0.codecID == VideoCodec.av1 })
        #expect(hevcEnc.submittedCount == 1 && av1Enc.submittedCount == 1)

        // Change ONLY the top half (y = 0..<128): only HEVC slot 0 should submit.
        h.run(untilUS: h.now + 8_333)
        h.frame.fillRect(x: 0, y: 0, w: 256, h: 128, &rng)
        h.encodeFrame()
        #expect(hevcEnc.submittedCount == 2)
        #expect(av1Enc.submittedCount == 1, "unchanged bottom half must not submit AV1 work")

        // Change ONLY the bottom half (y = 128..<320): only AV1 slot 1 should submit.
        h.run(untilUS: h.now + 8_333)
        h.frame.fillRect(x: 0, y: 128, w: 256, h: 192, &rng)
        h.encodeFrame()
        #expect(hevcEnc.submittedCount == 2, "unchanged top half must not submit HEVC work")
        #expect(av1Enc.submittedCount == 2)

        // Send SYNC_REQUEST targeting region 1 only: only slot 1 answers with a sync frame.
        let gen1 = h.host.regionSlots[1].generation
        let req = ControlMessage.syncRequest(region: 1, generation: gen1).encoded()
        h.host.handleControl(Data(req), nowUS: h.now)
        h.run(untilUS: h.now + 8_333)
        h.encodeFrame()
        #expect(hevcEnc.syncSubmits == 1, "slot 0 must not emit an unsolicited keyframe")
        #expect(av1Enc.syncSubmits == 2, "slot 1 must answer SYNC_REQUEST(region: 1)")
        #expect(h.host.stats.videoSyncRequestSyncs == 1)
    }

    @Test func stallInOneTandemSlotFallsBackToSingleRegionSurvivor() throws {
        var rng = SplitMix64(seed: 303)
        let (h, created) = makeTandemHarness(width: 512, height: 384) // 8x6 = 48 tiles (≥ 32 for motion formation)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        let encs = created.withLock { $0 }
        let av1Enc = try #require(encs.first { $0.codecID == VideoCodec.av1 })

        // Stall slot 1 (AV1): next frame stays pending past `videoEncoderStallUS`.
        av1Enc.stallDeliveries = true
        h.run(untilUS: h.now + 8_333)
        h.frame.fillRect(x: 0, y: 192, w: 512, h: 192, &rng)
        h.encodeFrame()
        #expect(h.host.activeVideoRegionCount == 2)

        var stalledCodec: UInt8?
        var continues = false
        h.host.onVideoEncoderStalled = { c, cont in stalledCodec = c; continues = cont }
        // Keep full screen changing every 500 ms so quiescence (2.1 s) doesn't
        // dissolve before the stall watchdog (3.0 s) fires.
        for _ in 0..<8 {
            h.run(untilUS: h.now + 500_000)
            if stalledCodec != nil { break }
            h.frame.fillRandom(&rng)
            h.encodeFrame()
        }
        #expect(stalledCodec == VideoCodec.av1 && continues)
        #expect(h.host.activeVideoRegionCount == 0, "stall dissolves both tandem slots")
        #expect(h.host.videoRate.maxRateBytesPerSecond == VideoRateController.maxRate)

        // Settle lossless repaint, then churn: re-forms cleanly as single-region HEVC.
        #expect(h.settle())
        h.run(untilUS: h.now + 100_000)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        h.run(untilUS: h.now + 16_000)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        #expect(h.host.activeVideoRegionCount == 1)
        #expect(!h.host.isVideoTandem)
        #expect(h.host.activeVideoCodec == VideoCodec.hevc)
    }

    @Test func singleHEVCUpgradesInPlaceToTandemWhenHybridReady() {
        var rng = SplitMix64(seed: 404)
        let ready = Mutex(false)
        let (h, created) = makeTandemHarness(width: 256, height: 320, av1Ready: { ready.withLock { $0 } })
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        h.run(untilUS: h.now + 20_000)
        #expect(h.host.activeVideoRegionCount == 1, "starts on solo HEVC while AV1 shaders compile")
        #expect(h.host.activeVideoCodec == VideoCodec.hevc)
        #expect(h.host.stats.videoRegionsDissolved == 0)

        // Shaders finish compiling; keep active past the 1 s ping/upgrade tick.
        ready.withLock { $0 = true }
        for _ in 0..<4 {
            h.run(untilUS: h.now + 350_000)
            h.frame.fillRandom(&rng)
            h.encodeFrame()
        }
        h.run(untilUS: h.now + 20_000)
        #expect(h.host.activeVideoRegionCount == 2, "upgraded in place to 2-region tandem")
        #expect(h.host.isVideoTandem)
        #expect(h.host.stats.videoRegionsDissolved == 0, "upgrade is in-place with zero dissolve")
        #expect(h.host.stats.videoCodecUpgrades == 1)
        #expect(h.viewer.activeVideoRegionCount == 2)
        #expect(created.withLock { $0.count } == 3)
    }

    @Test(arguments: [ColorMode.sRGB8, ColorMode.p3HDR10])
    func tandemFaultedGoldenConvergesByteExact(mode: ColorMode) {
        var rng = SplitMix64(seed: mode == .sRGB8 ? 505 : 606)
        var faults = FaultConfig()
        faults.dropPermille = 50
        faults.dupPermille = 10
        faults.reorderPermille = 100
        faults.latencyMinUS = 20_000
        faults.latencyMaxUS = 80_000
        faults.seed = 268
        let (h, _) = makeTandemHarness(width: 256, height: 320, faults: faults, colorMode: mode)
        // Prove fast WAN throughput (>= 20 Mbit/s) via viewer RECEIVED reports (1 s span) so
        // tandem runs across the full 5% drop / 1% dup / 10% reorder / 20-80 ms faulted link.
        let t0 = max(h.now, 1_000)
        h.host.handleControl(Data(ControlMessage.received(bytes: 0, tUS: t0).encoded()), nowUS: t0)
        h.host.handleControl(Data(ControlMessage.received(bytes: 5_000_000, tUS: t0 + 1_000_000).encoded()),
                             nowUS: t0 + 1_000_000)
        h.run(untilUS: t0 + 1_000_000)
        for _ in 0..<24 {
            h.frame.fillRandom(&rng)
            h.encodeFrame()
            h.run(untilUS: h.now + 8_333)
        }
        #expect(h.host.activeVideoRegionCount == 2)
        // Let quiescence dissolve both tandem slots and settle losslessly under faults.
        #expect(h.settle())
        #expect(h.host.activeVideoRegionCount == 0)
        #expect(h.viewer.activeVideoRegionCount == 0)
        #expect(h.viewer.overlayVisibleTileCount == 0)
        #expect(h.canvasMatchesFrame(), "tandem dissolve + lossless settle must be byte-exact (\(mode))")
    }
}
