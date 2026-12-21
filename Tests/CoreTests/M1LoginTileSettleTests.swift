import Foundation
import Testing
@testable import GlassActCore
import GlassActTestSupport
import GlassActTransport
import GlassActWire

/// Regression suite for M1 login → Desktop settle, cold-start survival, post-dissolve
/// `ackDelayUS` / `LinkEstimate` / `SendGovernor` stability, and `AV1 -> HEVC` compute
/// overload step-down. Drives explicit `dirtyRects` (`AGENTS.md` stranded-tile rule).
@Suite struct M1LoginTileSettleTests {
    /// Async single-flight (`maxPendingFrames = 1`) mock encoder modeling base-`Apple7` Tier-2
    /// GPU encoding where frame 0 is still in flight when the login → Desktop transition arrives.
    final class ManualAsyncEncoder: VideoRegionEncoder {
        let codecID: UInt8
        var maxPendingFrames: Int { 1 }
        var adaptiveEffortTier: Int { 2 }
        var overloaded = false
        var isComputeOverloaded: Bool { overloaded }

        private let inner: MockVideoEncoder
        private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
        private var queued: [(data: [UInt8], sync: Bool, config: [UInt8]?, snapshot: [UInt8])] = []
        private var lastReconstructed: [UInt8] = []
        private var width = 0
        private var height = 0
        private(set) var submitted = 0
        private(set) var perceptualScoreCalls = 0
        private(set) var lastScoredMaxDiff = 0

        init(codecID: UInt8 = VideoCodec.gsc4) {
            self.codecID = codecID
            self.inner = MockVideoEncoder(codecID: MockVideoEncoder.mockCodecID)
        }

        func start(width: Int, height: Int,
                   onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
            self.width = width
            self.height = height
            self.onFrame = onFrame
            self.queued.removeAll()
            self.lastReconstructed.removeAll()
            return inner.start(width: width, height: height) { [weak self] data, sync, _ in
                guard let self else { return }
                let cfg = sync && self.lastReconstructed.isEmpty && self.queued.isEmpty
                    ? MockVideoEncoder.config(codecID: MockVideoEncoder.mockCodecID, width: width, height: height)
                    : nil
                self.queued.append((data: data, sync: sync, config: cfg, snapshot: self.pendingSnapshot))
                self.pendingSnapshot = []
            }
        }

        private var pendingSnapshot: [UInt8] = []

        func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
            submitted += 1
            pendingSnapshot = Array(bgra.prefix(width * height * 4))
            inner.encode(bgra: bgra, forceSync: forceSync, timeUS: timeUS)
        }

        var pendingCount: Int { queued.count }

        func deliverNext() {
            guard !queued.isEmpty else { return }
            let item = queued.removeFirst()
            lastReconstructed = item.snapshot
            onFrame?(item.data, item.sync, item.config)
        }

        func scorePerceptualTiles(bgra: UnsafeRawBufferPointer, bytesPerRow: Int,
                                  into scores: UnsafeMutableBufferPointer<UInt16>) -> Bool {
            guard codecID == VideoCodec.gsc4,
                  lastReconstructed.count == width * height * 4 else { return false }
            perceptualScoreCalls += 1
            let sbCols = (width + 63) / 64
            let sbRows = (height + 63) / 64
            guard scores.count >= sbCols * sbRows else { return false }
            var worst = 0
            let src = bgra.bindMemory(to: UInt8.self)
            for sr in 0..<sbRows {
                for sc in 0..<sbCols {
                    var tileMax = 0
                    let yEnd = min(height, (sr + 1) * 64)
                    let xEnd = min(width, (sc + 1) * 64)
                    for y in (sr * 64)..<yEnd {
                        let sOff = y * bytesPerRow
                        let rOff = y * width * 4
                        for x in (sc * 64)..<xEnd {
                            let bDiff = abs(Int(src[sOff + x * 4]) - Int(lastReconstructed[rOff + x * 4]))
                            let gDiff = abs(Int(src[sOff + x * 4 + 1]) - Int(lastReconstructed[rOff + x * 4 + 1]))
                            let rDiff = abs(Int(src[sOff + x * 4 + 2]) - Int(lastReconstructed[rOff + x * 4 + 2]))
                            tileMax = max(tileMax, max(bDiff, max(gDiff, rDiff)))
                        }
                    }
                    worst = max(worst, tileMax)
                    // MockVideoEncoder quantizes 5-bit (& 0xF8 -> max diff <= 7 when matching frame, >> 48 if stale login frame).
                    scores[sr * sbCols + sc] = tileMax <= 8 ? 12 : 400
                }
            }
            lastScoredMaxDiff = worst
            return true
        }

        func stop() {
            onFrame = nil
            queued.removeAll()
            inner.stop()
        }
    }

    final class PassthroughMockDecoder: VideoRegionDecoder {
        private let inner = MockVideoDecoder()
        func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
            inner.start(codec: MockVideoEncoder.mockCodecID, config: config, width: width, height: height)
        }
        @discardableResult
        func decode(_ data: [UInt8], sync: Bool,
                    onPixels: (UnsafeRawBufferPointer, Int) -> Void) -> Bool {
            inner.decode(data, sync: sync, onPixels: onPixels)
        }
        func stop() { inner.stop() }
    }

    private static func fillPattern(_ frame: inout TestFrame, baseR: UInt8, baseG: UInt8, baseB: UInt8) {
        let w = frame.width
        for y in 0..<frame.height {
            for x in 0..<w {
                let off = (y * w + x) * 4
                frame.bytes[off] = baseB &+ UInt8((x / 3) & 0x1F)
                frame.bytes[off + 1] = baseG &+ UInt8((y / 3) & 0x1F)
                frame.bytes[off + 2] = baseR &+ UInt8(((x ^ y) / 5) & 0x1F)
                frame.bytes[off + 3] = 255
            }
        }
    }

    // MARK: - Part (A): Trailing-frame flush + dissolve hold

    @Test func trailingUnsubmittedDesktopFrameFlushesOnTimerBeforeDissolve() {
        var faults = FaultConfig()
        faults.latencyMinUS = 2_000
        faults.latencyMaxUS = 2_000 // 4 ms Wi-Fi LAN (`coldStartQuietUS = 400 ms`)
        let w = 512, hPx = 384 // 8×6 = 48 tiles
        let full = [DirtyRect(x: 0, y: 0, width: w, height: hPx)]
        let enc = ManualAsyncEncoder(codecID: VideoCodec.gsc4)
        let h = Harness(
            width: w, height: hPx, faults: faults, video: true,
            hostCodecs: [VideoCodec.gsc4], viewerCodecs: [VideoCodec.gsc4],
            encoderFactory: { _ in enc },
            decoderFactory: { PassthroughMockDecoder() }
        )

        // 1. Frame 0 (Login screen) forms cold-start GSC4 region (`framesPending = 1`, `!startSent`).
        Self.fillPattern(&h.frame, baseR: 20, baseG: 30, baseB: 40)
        h.encodeFrame(dirtyRects: full)
        #expect(h.host.activeVideoRegionCount == 1)
        #expect(enc.submitted == 1 && enc.pendingCount == 1)

        // 2. At +40 ms while Frame 0 is still encoding on the GPU, the user unlocks to Desktop
        //    (48 changed tiles, explicit dirty rect) and captures then go completely quiet!
        h.run(untilUS: h.now + 40_000)
        Self.fillPattern(&h.frame, baseR: 180, baseG: 140, baseB: 90)
        h.encodeFrame(dirtyRects: full)
        #expect(enc.submitted == 1, "maxPendingFrames = 1 skips Desktop on capture while Login sync encodes")
        let fullSkipsAfterCapture = h.host.stats.videoEncoderFullSkips
        #expect(fullSkipsAfterCapture == 1)

        // 3. Drive 45 × 10 ms = 450 ms of 100 Hz `host.tick` calls (> 400 ms `coldStartQuietUS`)
        //    while Frame 0 is still encoding: pre-gate must NOT inflate skip stats or quality pressure,
        //    and `canDissolveForQuiescence` must hold dissolve!
        for _ in 0..<45 {
            h.run(untilUS: h.now + 10_000)
            h.host.tick(nowUS: h.now)
        }
        #expect(h.host.activeVideoRegionCount == 1, "must hold dissolve while !startSent / trailing work pending")
        #expect(h.host.stats.videoEncoderFullSkips == fullSkipsAfterCapture,
                "100 Hz timer ticks must be pre-gated and never inflate videoEncoderFullSkips")
        #expect(h.host.stats.videoPacingSkips == 0 && h.host.stats.videoBacklogSkips == 0)
        #expect(h.host.stats.qualityDowngrades == 0)

        // 4. Frame 0 (Login sync) finishes on the GPU. Even though > 400 ms quiet has elapsed,
        //    the very next `host.tick` MUST flush the trailing Desktop frame (`submitted == 2`)
        //    and hold `VIDEO_STOP` instead of dissolving with Login still on the overlay!
        enc.deliverNext()
        h.run(untilUS: h.now + 10_000)
        h.host.tick(nowUS: h.now)
        #expect(enc.submitted == 2, "timer tick must flush trailing unsubmitted Desktop frame")
        #expect(h.host.activeVideoRegionCount == 1, "must hold dissolve while Desktop inter frame encodes")
        #expect(h.viewer.stats.videoStops == 0)

        // 5. Frame 1 (Desktop inter) finishes after 80 ms: `recon_dpb` and Viewer overlay now hold
        //    Desktop, so the next `host.tick` scores perceptual tiles against Desktop (`maxDiff <= 8`,
        //    all 48 tiles in perceptual Tier 2 instead of a 48-tile Tier-1 login wipe!) and dissolves!
        h.run(untilUS: h.now + 80_000)
        enc.deliverNext()
        h.run(untilUS: h.now + 10_000)
        h.host.tick(nowUS: h.now)
        #expect(h.host.activeVideoRegionCount == 0, "region dissolves once trailing Desktop frame lands")
        #expect(h.viewer.stats.videoFramesApplied == 2, "Viewer overlay showed Desktop before VIDEO_STOP")
        #expect(enc.perceptualScoreCalls == 1 && enc.lastScoredMaxDiff <= 8,
                "scorePerceptualTiles must compare against Desktop recon_dpb, not stale Login (diff \(enc.lastScoredMaxDiff))")
        #expect(h.host.stats.perceptualTier1TilesScheduled == 0 && h.host.stats.perceptualTier2TilesScheduled == 48)

        // 6. Converge to byte-exact canvas strictly via explicit `dirtyRects: []` static drain ticks.
        for _ in 0..<60 where h.host.hasPendingWork || h.link.pendingDatagramCount > 0 {
            h.encodeFrame(dirtyRects: [])
            h.run(untilUS: h.now + 33_000)
        }
        #expect(h.host.pendingRepaintTiles == 0)
        #expect(h.canvasMatchesFrame())
    }

    // MARK: - Part (B): Cold-start survival & rate-aware keyframe timeout

    @Test func preferSharpnessColdStartFallbackSurvivesSlowKeyframeAndFirstPaintBacklog() {
        final class BacklogControlTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var videoBacklogBytes = 0
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (4_000, 4_000)
            var sentVideoMessages: [Data] = []
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {
                sentVideoMessages.append(data)
                videoBacklogBytes += data.count
            }
        }

        final class ClockBox: @unchecked Sendable {
            var nowUS: UInt64 = 100_000
        }
        let transport = BacklogControlTransport()
        let enc = ManualAsyncEncoder(codecID: VideoCodec.hevc)
        let clockBox = ClockBox()
        let host = HostEngine(
            width: 512, height: 384, transport: transport,
            videoEncoderFactory: { codec in
                codec == VideoCodec.hevc ? enc : nil
            },
            videoCodecPreference: [VideoCodec.hevc],
            clock: { clockBox.nowUS }
        )
        host.assumeFastLinkForTests()
        host.start(nowUS: clockBox.nowUS)
        clockBox.nowUS += 4_000
        host.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.videoHEVC | WireCaps.deliveryReports,
                geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: clockBox.nowUS
        )
        host.handleControl(
            Data(ControlMessage.quality(presentedScalePct: 100, floor: 0, preferSharpness: 1).encoded()),
            nowUS: clockBox.nowUS
        )
        #expect(host.srttUS > 0 && host.srttUS <= CrispMotionGate.maxRTTUS)

        // Random noise guarantees `sendLossyFirstPaint` queues > 64 KB (`initialQueueBytes`) in
        // `transport.videoBacklogBytes` while lossless `sendKeyframe` fails the stripe budget.
        // Simulate 550 ms wall-clock elapsed inside `sendKeyframe` before `sendStampUS` runs.
        var rng = SplitMix64(seed: 9501)
        var frame = TestFrame(width: 512, height: 384)
        frame.fillRandom(&rng)
        let tickEntryUS = clockBox.nowUS
        clockBox.nowUS += 550_000 // 550 ms spent in sendLossyFirstPaint + failed sendKeyframe
        frame.encode(host: host, dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 384)], nowUS: tickEntryUS)

        #expect(host.stats.lossyFirstPaintsSent == 1, "lossy first paint must not be duplicated on fallback")
        #expect(host.stats.keyframeFallbacks == 1)
        #expect(transport.videoBacklogBytes > VideoRateController.initialQueueBytes,
                "first paint must exceed 64 KB initialQueueBytes for backlog-bypass test (\(transport.videoBacklogBytes) B)")
        #expect(host.activeVideoRegionCount == 1, "fallback cold-start video region must form")
        #expect(host.stats.videoBacklogSkips == 0,
                "cold-start initial sync must bypass sendLossyFirstPaint's backlog")
        #expect(enc.submitted == 1, "initial sync frame must be submitted immediately")

        // 100 Hz timer tick 10 ms later (`clockBox.nowUS = tickEntryUS + 560 ms`, well past 400 ms from `tickEntryUS`):
        // both refreshed `coldNowUS` AND `!startSent` grace prevent premature 0-frame dissolve!
        clockBox.nowUS += 10_000
        host.tick(nowUS: clockBox.nowUS)
        #expect(host.activeVideoRegionCount == 1)
        #expect(host.stats.videoRegionsDissolved == 0)

        // Even 600 ms later while Frame 0 is still encoding (`!startSent`), `!startSent` 3.0 s grace holds!
        clockBox.nowUS += 600_000
        host.tick(nowUS: clockBox.nowUS)
        #expect(host.activeVideoRegionCount == 1 && host.stats.videoRegionsDissolved == 0)

        // Deliver Frame 0: `VIDEO_START` + sync frame ship cleanly!
        enc.deliverNext()
        #expect(host.stats.videoFramesSent == 1)
    }

    @Test func rateAwareKeyframeTimeoutSurvives20MbpsWiFiDelivery() {
        var faults = FaultConfig()
        faults.latencyMinUS = 2_500
        faults.latencyMaxUS = 2_500 // 5 ms Wi-Fi
        // 1920×1080 compressible pattern -> ~hundreds of KB keyframe, or test `resolveKeyframeTimeout`
        // directly over a 20 Mbps (`2.5 MB/s`) `InProcLink` bottleneck where a large keyframe takes > 2.2 s!
        let w = 2048, hPx = 1536
        let h = Harness(width: w, height: hPx, faults: faults, video: false)
        // Shape link to 1.6 Mbps (`200 KB/s`) so even a ~550 KB first-paint + keyframe pair takes ~2.75 s (> 2.01 s old budget)!
        h.link.bottleneck = .init(bytesPerSecond: 200_000, bufferBytes: 2_000_000)
        h.run(untilUS: h.now + 20_000)

        // Structured multi-frequency pattern: beats RAW so `sendKeyframe` succeeds (~400–600 KB),
        // taking > 2.2 s to serialize across the 200 KB/s bottleneck while Viewer sends RECEIVED reports.
        var rng = SplitMix64(seed: 9502)
        for y in 0..<hPx {
            let rowSeed = rng.next()
            for x in 0..<w {
                let off = (y * w + x) * 4
                let cell = ((x / 8) &* 37 &+ (y / 8) &* 91) & 0xFF
                h.frame.bytes[off] = UInt8(cell ^ Int(rowSeed & 0x3F))
                h.frame.bytes[off + 1] = UInt8((cell &* 3) & 0xFF)
                h.frame.bytes[off + 2] = UInt8((cell &* 7) & 0xFF)
                h.frame.bytes[off + 3] = 255
            }
        }
        h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: w, height: hPx)])
        #expect(h.host.stats.keyframesSent == 1)
        #expect(h.host.keyframeInFlight)

        // Step in 50 ms increments past 2.25 s (where the old `2.0 s + bytes / 50 MB/s` = ~2.01 s timeout
        // used to kill the in-flight keyframe and dump all 768 cold tiles onto datagrams!).
        for _ in 0..<45 {
            h.run(untilUS: h.now + 50_000)
            h.viewer.tick(nowUS: h.now)
            h.host.tick(nowUS: h.now)
        }
        if h.viewer.stats.keyframesApplied == 0 {
            #expect(h.host.keyframeInFlight,
                    "keyframe actively draining at measured link rate must NOT time out at 2.1 s")
        }
        // Finish draining until KEYFRAME_ACK arrives: 0 fallback tile datagrams needed!
        for _ in 0..<80 where h.host.keyframeInFlight {
            h.run(untilUS: h.now + 50_000)
            h.viewer.tick(nowUS: h.now)
            h.host.tick(nowUS: h.now)
        }
        #expect(!h.host.keyframeInFlight)
        #expect(h.viewer.stats.keyframesApplied == 1)
        #expect(h.host.stats.tilesSent == 0, "keyframe completed without premature timeout tile flood")
        #expect(h.canvasMatchesFrame())
    }

    // MARK: - Part (D): Post-dissolve ackDelayUS clamp, LinkEstimate clock order, LAN vlink & governor

    @Test func dissolveClampsStaleAckDelayAndPreventsThreeSecondBatchTimeoutFreeze() {
        var faults = FaultConfig()
        faults.latencyMinUS = 2_000
        faults.latencyMaxUS = 2_000 // 4 ms Wi-Fi SRTT
        let h = Harness(width: 512, height: 384, faults: faults, video: true)
        let full = [DirtyRect(x: 0, y: 0, width: 512, height: 384)]
        var rng = SplitMix64(seed: 9601)
        h.frame.fillRandom(&rng)
        h.encodeFrame(dirtyRects: full)
        h.run(untilUS: h.now + 20_000)
        #expect(h.host.activeVideoRegionCount == 1 && h.host.openBatchCount == 0)

        // Simulate a stale 1.8 s `ackDelayUS` left over from a pre-video tile burst while
        // `srttUS` is 4 ms and `governor.queueDelayUS` is 0 (`min(2 * 1.8 s, 3.0 s) == 3.0 s` before fix).
        h.host.ackDelayUS = 1_800_000
        #expect(h.host.timeoutUS(serializationUS: 20_000) == 3_000_000)

        // Dissolve with `openBatchCount == 0`: `ackDelayUS` clamps to live path delay, bringing
        // post-dissolve datagram batch timeout back under 100 ms instead of a 3.0 s freeze.
        h.host.dissolveRegion(nowUS: h.now)
        #expect(h.host.ackDelayUS <= 20_000, "stale pre-video ackDelayUS must clamp on dissolve (got \(h.host.ackDelayUS))")
        #expect(h.host.timeoutUS(serializationUS: 20_000) < 150_000)
    }

    @Test func linkEstimateNeverUnderflowsWhenControlClockLeadsLastEncode() {
        var est = LinkEstimate()
        est.noteReceived(bytes: 1_000_000, viewerTUS: 1_000_000, nowUS: 1_000_000, queued: true, limitedSinceUS: 500_000)
        est.noteReceived(bytes: 4_000_000, viewerTUS: 2_000_000, nowUS: 5_000_000, queued: true, limitedSinceUS: 500_000)

        // Querying with an older `lastEncodeNowUS` (4.2 s < sample's 5.0 s `atUS`) must not wrap `UInt64`
        // into `<= 60 s`, and querying at `>= 5.0 s` reads the 3.0 MB/s queued sample cleanly.
        #expect(est.capacityBytesPerSecond(nowUS: 4_200_000) == 0)
        #expect(est.capacityBytesPerSecond(nowUS: 5_000_000) == 3_000_000)

        // End-to-end on `HostEngine`: `RECEIVED` arriving via `handleControl` after the last
        // `encodeTick` is immediately visible in `host.linkCapacityBytesPerSecond` & `linkDeliveredBytesPerSecond`.
        final class RTTStubTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var videoBacklogBytes = 100_000
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (80_000, 20_000)
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {}
        }
        let host = HostEngine(width: 256, height: 256, transport: RTTStubTransport())
        host.start(nowUS: 100_000)
        host.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current, caps: WireCaps.deliveryReports,
                geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 120_000
        )
        let frame = TestFrame(width: 256, height: 256)
        frame.encode(host: host, dirtyRects: [DirtyRect(x: 0, y: 0, width: 256, height: 256)], nowUS: 1_000_000)
        // Control reports arrive at 2.0 s, 2.6 s, and 3.2 s with no further `encodeTick` (`lastEncodeNowUS = 1.0 s`):
        host.handleControl(Data(ControlMessage.received(bytes: 1_000_000, tUS: 2_000_000).encoded()), nowUS: 2_000_000)
        host.handleControl(Data(ControlMessage.received(bytes: 2_800_000, tUS: 2_600_000).encoded()), nowUS: 2_600_000)
        host.handleControl(Data(ControlMessage.received(bytes: 4_600_000, tUS: 3_200_000).encoded()), nowUS: 3_200_000)
        #expect(host.linkDeliveredBytesPerSecond == 3_000_000)
        #expect(host.linkCapacityBytesPerSecond == 3_000_000)
    }

    @Test func lanPostDissolveSkipsUnmeasuredVlinkCeilingAndGovernorHoldsSevereConcurrentQueue() {
        // 1. On <= 15 ms LAN with `linkCap == 0` and an unmeasured startup-cap backoff (`linkMeasurements == 0`),
        //    `postDissolveLinkCeilingBytesPerSecond` returns `nil`, and `isPathQueuedForLinkEstimate`
        //    excludes unmeasured / encoder-full active video when outbound transport queues are empty.
        final class EmptyQueueLANTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var pacesDatagrams: Bool { true }
            var videoBacklogBytes = 0
            var queuedDatagramBytes = 0
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (70_000, 3_000)
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {}
        }
        let transport = EmptyQueueLANTransport()
        let enc = ManualAsyncEncoder(codecID: VideoCodec.av1)
        let host = HostEngine(
            width: 512, height: 384, transport: transport,
            videoEncoderFactory: { _ in enc },
            videoCodecPreference: [VideoCodec.av1],
            videoAV1FromGlassAct: true
        )
        host.crispLANMotionGating = false
        host.start(nowUS: 100_000)
        host.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.deliveryReports,
                geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 103_000
        )
        host.tick(nowUS: 1_200_000)
        host.handleControl(Data(ControlMessage.pong(nonce: 1, tUS: 1_200_000, recvTUS: 1_201_500).encoded()), nowUS: 1_238_000)

        var frame = TestFrame(width: 512, height: 384)
        Self.fillPattern(&frame, baseR: 40, baseG: 50, baseB: 60)
        frame.encode(host: host, dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 384)], nowUS: 1_300_000)
        #expect(host.activeVideoRegionCount == 1)
        #expect(host.isLowRTTLANPath)
        // Encoder is full (`framesPending == 1 == maxPendingFrames`) and `videoRate.linkMeasurements == 0`:
        #expect(!host.isPathQueuedForLinkEstimate(nowUS: 1_300_000),
                "encoder-full / unmeasured LAN video with 0 transport backlog must not latch LinkEstimate")

        // Force a queue-only backoff on `videoRate` (`rate > 0`, `linkMeasurements == 0`):
        for i in 0..<6 {
            let t = UInt64(1_400_000 + i * 260_000)
            host.videoRate.noteHanded(80_000)
            _ = host.videoRate.observe(nowUS: t, backlogBytes: 0, networkQueueUS: 90_000)
        }
        #expect(host.videoRate.rate > 0 && host.videoRate.linkMeasurements == 0)
        #expect(host.postDissolveLinkCeilingBytesPerSecond(nowUS: 3_000_000) == nil,
                "unmeasured startup-cap backoff on <= 15 ms LAN must not cap post-dissolve tile governor")

        // 2. `SendGovernor.adapt` severe queue (> 200 ms) while `concurrentBytesPerSecond > 0` and tiles are idle:
        var gov = SendGovernor()
        gov.notePathDelay(4_000, nowUS: 100_000)
        gov.notePathDelay(260_000, nowUS: 400_000) // recent window 1
        gov.notePathDelay(260_000, nowUS: 650_000) // recent window 2 -> queueDelayUS = 256 ms > 200 ms severeUS
        #expect(gov.queueDelayUS > SendGovernor.queueSevereUS)
        let rateBefore = gov.autoRate
        gov.adapt(nowUS: 700_000, ceiling: SendGovernor.maxAutoRate, concurrentBytesPerSecond: 2_500_000)
        #expect(gov.autoRate == rateBefore && gov.slowStart,
                "idle tile path alongside concurrent video must hold autoRate/slowStart instead of halving")
        #expect(gov.severeCuts == 0 && gov.queueHolds == 1)
    }

    // MARK: - Part (E): Overloaded AV1 -> HEVC hitless step-down

    @Test func overloadedAV1StepsDownHitlesslyToHEVCWithoutUpgradeBounceBack() {
        let link = InProcLink()
        var observedVideoChunks: [Data] = []
        var activeAV1: ManualAsyncEncoder?
        var av1Starts = 0
        var hevcStarts = 0
        var codecChanges: [UInt8?] = []
        let w = 512, hPx = 384
        let full = [DirtyRect(x: 0, y: 0, width: w, height: hPx)]

        var hevcEncInstances: [ManualAsyncEncoder] = []
        let host2 = HostEngine(
            width: w, height: hPx, transport: link.a,
            videoEncoderFactory: { codec in
                switch codec {
                case VideoCodec.av1:
                    av1Starts += 1
                    let e = ManualAsyncEncoder(codecID: VideoCodec.av1)
                    activeAV1 = e
                    return e
                case VideoCodec.hevc:
                    hevcStarts += 1
                    let e = ManualAsyncEncoder(codecID: VideoCodec.hevc)
                    hevcEncInstances.append(e)
                    return e
                default:
                    return nil
                }
            },
            videoCodecPreference: [VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true
        )
        host2.crispLANMotionGating = false
        host2.onVideoCodecChanged = { codecChanges.append($0) }

        let viewerCaps = WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC
        let viewer = ViewerEngine(
            transport: link.b,
            videoDecoders: ViewerVideoDecoders(caps: viewerCaps) { _ in PassthroughMockDecoder() }
        )
        link.a.onControl = { data in host2.handleControl(data, nowUS: link.nowUS) }
        link.b.onControl = { data in viewer.handleControl(data, nowUS: link.nowUS) }
        link.b.onDatagram = { data in viewer.handleDatagram(data, nowUS: link.nowUS) }
        link.b.onVideo = { data in
            observedVideoChunks.append(data)
            viewer.handleVideo(data, nowUS: link.nowUS)
        }

        host2.start(nowUS: 0)
        link.advance(toUS: 10_000)
        #expect(host2.state == .running && viewer.state == .running)

        var frame = TestFrame(width: w, height: hPx)
        Self.fillPattern(&frame, baseR: 30, baseG: 60, baseB: 90)
        frame.encode(host: host2, dirtyRects: full, nowUS: 10_000)
        activeAV1?.deliverNext()
        link.advance(toUS: 20_000)
        #expect(host2.activeVideoCodec == VideoCodec.av1)
        #expect(av1Starts == 1 && hevcStarts == 0)
        #expect(viewer.stats.videoStarts == 1)

        // Latch compute overload on AV1 and deliver the next motion frame:
        // HostEngine must step down in place to HEVC with zero VIDEO_STOP and zero tile repaint!
        activeAV1?.overloaded = true
        Self.fillPattern(&frame, baseR: 120, baseG: 80, baseB: 50)
        frame.encode(host: host2, dirtyRects: full, nowUS: 36_667)
        activeAV1?.deliverNext() // triggers stepDownOverloadedAV1 -> submits initial HEVC sync
        hevcEncInstances.last?.deliverNext()
        link.advance(toUS: 50_000)

        #expect(host2.activeVideoCodec == VideoCodec.hevc)
        #expect(host2.av1UnavailableForCurrentGrid)
        #expect(host2.allowedVideoCodecs == [VideoCodec.hevc])
        #expect(host2.stats.videoCodecStepDowns == 1)
        #expect(host2.stats.videoRegionsDissolved == 0)
        #expect(host2.pendingRepaintTiles == 0)
        #expect(hevcStarts == 1)
        #expect(codecChanges == [VideoCodec.av1, VideoCodec.hevc])
        #expect(viewer.stats.videoStarts == 2 && viewer.stats.videoDecodeFailures == 0)

        var deframer = VideoDeframer()
        for chunk in observedVideoChunks { deframer.append(chunk) }
        var starts: [(UInt32, UInt8)] = []
        var stops = 0
        while case let .message(msg) = deframer.next() {
            switch msg {
            case let .start(_, gen, _, _, _, _, codec, _): starts.append((gen, codec))
            case .stop: stops += 1
            default: break
            }
        }
        #expect(starts.count == 2 && starts.first?.1 == VideoCodec.av1 && starts.last?.1 == VideoCodec.hevc)
        #expect(stops == 0, "hitless AV1 -> HEVC step-down must emit zero VIDEO_STOP")

        // 1 Hz `upgradeRegionCodec` must NOT bounce HEVC back up to AV1.
        _ = host2.linkRoom.noteSecond(deliveredBytesPerSecond: LinkRoomPolicy.roomyBitsPerSecond / 8,
                                      recentCapacityBytesPerSecond: 0, reports: 1)
        link.advance(toUS: 1_200_000)
        host2.tick(nowUS: 1_200_000)
        #expect(host2.activeVideoCodec == VideoCodec.hevc)
        #expect(av1Starts == 1, "1 Hz upgradeRegionCodec must never bounce back to overloaded AV1")

        // Dissolve after quiescence and drain strictly with explicit `dirtyRects: []` ticks,
        // then confirm a newly formed region starts directly on HEVC.
        link.advance(toUS: 3_500_000)
        host2.tick(nowUS: 3_500_000)
        #expect(host2.activeVideoRegionCount == 0)
        for _ in 0..<60 where host2.hasPendingWork || link.pendingDatagramCount > 0 {
            let t = link.nowUS + 33_000
            link.advance(toUS: t)
            frame.encode(host: host2, dirtyRects: [], nowUS: t)
            link.advance(toUS: t + 5_000)
        }
        let converged = viewer.withCanvas { canvas in
            frame.bytes.withUnsafeBytes { exp in
                canvas.count == exp.count && memcmp(canvas.baseAddress, exp.baseAddress, exp.count) == 0
            }
        } ?? false
        #expect(converged, "post-step-down dissolve must settle byte-exact using explicit dirtyRects: [] ticks")

        for step in 0..<4 {
            let t = link.nowUS + 20_000
            link.advance(toUS: t)
            if step == 3 {
                Self.fillPattern(&frame, baseR: 200, baseG: 100, baseB: 40)
                frame.encode(host: host2, dirtyRects: full, nowUS: t)
            } else {
                frame.encode(host: host2, dirtyRects: [], nowUS: t)
            }
        }
        hevcEncInstances.last?.deliverNext()
        link.advance(toUS: link.nowUS + 10_000)
        #expect(host2.activeVideoCodec == VideoCodec.hevc)
        #expect(av1Starts == 1 && hevcStarts == 2, "subsequent regions on the same grid form directly on HEVC")
    }
}
