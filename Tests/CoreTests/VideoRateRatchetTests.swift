import Foundation
import Testing
@testable import GlassActCore
import GlassActSync
import GlassActTransport
import GlassActWire
import GlassActTestSupport

/// Regression tests for the video rate-control ratchet and async-pipeline burst stalls
/// diagnosed on M1 / macOS 14.8.9 HEVC sessions over a ~13–14 Mbps link:
/// 1. `HostEngine.linkCapacityBytesPerSecond` must never pin `vlink` below recent delivered
///    throughput after a stale/low queued sample.
/// 2. Self-imposed token-bucket pacing skips (`videoBacklogBytes < queueLimitBytes`) must not
///    call `noteLimited()` (which ratchets `LinkEstimate` down) or charge false bandwidth
///    pressure to the quality ladder.
/// 3. CPU/encode-duty-bound tile deferrals (`SendGovernor.isEncodeBound`) must not mark
///    `hostLimited` and poison `LinkEstimate`.
/// 4. Tracking estimated in-flight async encoder bytes (`pendingVideoBytes`) keeps a 3-frame
///    VT pipeline from dumping 200+ KB bursts into a small bucket/buffer and stalling ~300 ms.
@Suite struct VideoRateRatchetTests {
    /// A low queued span followed by clean 14 Mbps delivery must report >= 14 Mbps from
    /// `linkCapacityBytesPerSecond` (matching `thinLinkEvidence`), while an uncongested link
    /// with zero queued spans still reports 0.
    @Test func linkCapacityNeverPinsBelowRecentDelivered() {
        let (host, _) = makeRunningHost(width: 256, height: 192)
        var bytes: UInt64 = 0
        var t: UInt64 = 1_000_000

        func report(_ bytesPerSecond: Int, seconds: Int, queued: Bool) {
            for _ in 0..<(seconds * 4) {
                t += 250_000
                bytes += UInt64(bytesPerSecond / 4)
                host.lastEncodeNowUS = t
                host.linkEstimate.noteReceived(bytes: bytes, viewerTUS: t, nowUS: t, queued: queued)
            }
        }

        // Unqueued delivery alone never installs a ceiling.
        report(2_000_000 / 8, seconds: 2, queued: false)
        #expect(host.linkCapacityBytesPerSecond == 0)

        // A brief queued span at 4 Mbps installs a 4 Mbps queued capacity sample.
        report(4_000_000 / 8, seconds: 2, queued: true)
        #expect(host.linkCapacityBytesPerSecond * 8 >= 3_800_000 && host.linkCapacityBytesPerSecond * 8 <= 4_200_000)

        // Subsequent clean delivery at 14 Mbps immediately lifts `linkCapacityBytesPerSecond`
        // so the stale 4 Mbps queued sample cannot pin `vlink` for the rest of its 60 s window.
        report(14_000_000 / 8, seconds: 2, queued: false)
        #expect(host.linkCapacityBytesPerSecond * 8 >= 13_500_000,
                "stale 4 Mbps queued sample pinned capacity to \(host.linkCapacityBytesPerSecond * 8) bps")
    }

    /// Minimal transport with controllable `videoBacklogBytes` and `transportRTT` so we can
    /// drive self-imposed pacing skips while `videoBacklogBytes == 0` and smoothed queue is
    /// moderate (35 ms: above `queueLowUS` = 30 ms, below `videoQualityQueueUS` = 45 ms).
    private final class PacingProbeTransport: GlassActTransport, @unchecked Sendable {
        var maxDatagramSize: Int { 1452 }
        var videoBacklogBytes: Int = 0
        var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (55_000, 20_000) // 35 ms queue
        var onControl: ((Data) -> Void)?
        var onDatagram: ((Data) -> Void)?
        var onVideo: ((Data) -> Void)?
        var onState: ((TransportState) -> Void)?
        func sendControl(_ data: Data) {}
        func sendDatagram(_ data: Data) {}
        func sendVideo(_ data: Data) {}
    }

    /// Fixed-size synchronous encoder for deterministic pacing tests.
    private final class SizedSyncEncoder: VideoRegionEncoder {
        let codecID = MockVideoEncoder.mockCodecID
        let frameSize: Int
        private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
        private var sentFirst = false
        init(frameSize: Int) { self.frameSize = frameSize }
        func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
            self.onFrame = onFrame
            self.sentFirst = false
            return true
        }
        func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
            let sync = forceSync || !sentFirst
            sentFirst = true
            let cfg = sync ? MockVideoEncoder.config(codecID: codecID, width: 512, height: 512) : nil
            onFrame?([UInt8](repeating: 0x5A, count: frameSize), sync, cfg)
        }
        func stop() {}
    }

    /// When `videoBacklogBytes == 0` and only the token bucket withholds frames (`.pacing`),
    /// `HostEngine` must NOT mark `hostLimited`, must NOT let `LinkEstimate` record a queued
    /// capacity sample that ratchets `vlink` down, and must NOT downgrade video quality.
    @Test func pacingSkipsDoNotRatchetCeilingOrDowngradeQuality() {
        let transport = PacingProbeTransport()
        let encoder = SizedSyncEncoder(frameSize: 70_000)
        let host = HostEngine(width: 512, height: 512, transport: transport,
                              videoEncoderFactory: { _ in encoder },
                              videoCodecPreference: [MockVideoEncoder.mockCodecID])
        host.start(nowUS: 0)
        let helloOK = ControlMessage.helloOK(ver: WireVersion.current, caps: WireCaps.videoHEVC | WireCaps.videoAV1,
                                             geoMode: 0, geoWidth: 512, geoHeight: 512, geoScale: 1).encoded()
        // Negotiate mock codec directly (same path as Harness).
        host.negotiatedVideoCodecs = [MockVideoEncoder.mockCodecID]
        host.handleControl(Data(helloOK), nowUS: 10_000)
        host.negotiatedVideoCodecs = [MockVideoEncoder.mockCodecID]

        // Seed `videoRate` to a measured ~4 Mbps (500 KB/s) with an empty transport queue,
        // simulating the aftermath of a brief hiccup while the path now sits at 35 ms jitter.
        var t: UInt64 = 100_000
        transport.videoBacklogBytes = 30_000
        host.videoRate.observe(nowUS: t, backlogBytes: 30_000, networkQueueUS: 35_000)
        for _ in 0..<20 {
            t += 16_667
            host.videoRate.noteHanded(8_333)
            host.videoRate.observe(nowUS: t, backlogBytes: 30_000, networkQueueUS: 35_000)
        }
        #expect(host.videoRate.rate > 0, "controller should have a measured rate")
        let seededRate = host.videoRate.rate
        transport.videoBacklogBytes = 0
        // Clear any prior limited window by advancing past `limitedHoldUS`.
        t += HostEngine.limitedHoldUS + 500_000

        var rng = SplitMix64(seed: 9101)
        var frame = TestFrame(width: 512, height: 512)
        var rxBytes: UInt64 = 0
        var lastReportUS: UInt64 = t

        for _ in 0..<180 { // 3 s at 60 Hz
            t += 16_667
            frame.fillRect(x: 0, y: 0, w: 512, h: 512, &rng)
            frame.encode(host: host, dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 512)], nowUS: t)
            // Feed viewer RECEIVED reports every 250 ms at the actual sent byte count.
            if t - lastReportUS >= 250_000 {
                lastReportUS = t
                rxBytes = UInt64(host.stats.bytesOut)
                let msg = ControlMessage.received(bytes: rxBytes, tUS: t).encoded()
                host.handleControl(Data(msg), nowUS: t)
            }
        }

        #expect(host.stats.videoPacingSkips > 20, "token bucket must pace 70 KB frames (got \(host.stats.videoPacingSkips))")
        #expect(host.stats.videoBacklogSkips == 0, "transport backlog stayed 0 (got \(host.stats.videoBacklogSkips))")
        #expect(!host.hostLimited(nowUS: t), "self-imposed pacing must not mark hostLimited")
        #expect(host.linkCapacityBytesPerSecond == 0,
                "pacing skips must not create false LinkEstimate capacity (\(host.linkCapacityBytesPerSecond) B/s)")
        #expect(host.stats.qualityDowngrades == 0,
                "pacing skips with 35 ms queue must not downgrade quality (\(host.stats.qualityDowngrades))")
        #expect(host.videoRate.rate >= seededRate,
                "rate must not ratchet below \(seededRate) B/s (got \(host.videoRate.rate) B/s)")
    }

    /// Tile deferrals caused by host CPU / encode duty (`SendGovernor.isEncodeBound`) must not
    /// call `noteLimited()`, whereas genuine network-bound deferrals still do.
    @Test func encodeBoundGovernorDeferralDoesNotMarkHostLimited() {
        final class HighDutyClock: @unchecked Sendable {
            var nowUS: UInt64 = 1_000_000
            var calls = 0
            func read() -> UInt64 {
                calls += 1
                // Every encodeTick reads start then end: simulate 14 ms encode per 16 ms tick (87.5% duty).
                if calls % 2 == 0 { nowUS += 14_000 }
                return nowUS
            }
        }
        let clock = HighDutyClock()
        var rng = SplitMix64(seed: 9102)
        let h = Harness(width: 1024, height: 1024, encodeTimer: { clock.read() })
        h.host.coldStartKeyframes = false
        // Run > limitedHoldUS (1 s) so the initial ticks before the first encodeDuty
        // reading expire while CPU-bound deferrals keep occurring every tick.
        for _ in 0..<85 {
            h.frame.fillRandom(&rng)
            h.encodeFrame()
            h.run(untilUS: h.now + 16_000)
        }
        #expect(h.host.stats.governorDeferredTiles > 0, "high-churn frames must defer tiles")
        #expect(h.host.governor.isEncodeBound, "87.5% encode duty must mark governor encode-bound")
        #expect(!h.host.hostLimited(nowUS: h.now),
                "CPU/encode-duty deferrals must not mark hostLimited (lastLimitedUS=\(h.host.lastLimitedUS), now=\(h.now))")

        // Contrast: without CPU overload, tile deferrals DO mark hostLimited.
        var rng2 = SplitMix64(seed: 9103)
        let net = Harness(width: 1024, height: 1024)
        net.host.coldStartKeyframes = false
        net.frame.fillRandom(&rng2)
        net.encodeFrame()
        #expect(net.host.stats.governorDeferredTiles > 0, "cold flood must defer tiles")
        #expect(!net.host.governor.isEncodeBound)
        #expect(net.host.hostLimited(nowUS: net.now),
                "network-bound tile deferrals must still mark hostLimited")
    }

    /// Asynchronous 3-frame pipelined encoder (like VideoToolbox HEVC on M1, ~40 ms latency,
    /// ~70 KB P-frames) streaming over a 13 Mbps bottleneck with a 72 KB buffer: accounting for
    /// in-flight encoder bytes (`pendingVideoBytes`) prevents 3-frame 210 KB bursts and ~300 ms
    /// stalls, keeping sustained framerate smooth and well above the 4–12 fps stall regime.
    @Test func asyncThreeFramePipelineStreamsSmoothlyOverMediumLink() {
        final class DelayedAsyncEncoder: VideoRegionEncoder {
            let codecID = MockVideoEncoder.mockCodecID
            let maxPendingFrames = 3
            let delayUS: UInt64
            let frameBytes: Int
            let syncBytes: Int
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var queue: [(dueUS: UInt64, sync: Bool)] = []
            private var width = 0, height = 0
            private var sentFirst = false
            var deliveryTimesUS: [UInt64] = []

            init(delayUS: UInt64, frameBytes: Int, syncBytes: Int) {
                self.delayUS = delayUS
                self.frameBytes = frameBytes
                self.syncBytes = syncBytes
            }

            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                self.width = width; self.height = height
                self.onFrame = onFrame
                self.queue.removeAll()
                self.sentFirst = false
                return true
            }

            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                let sync = forceSync || !sentFirst
                sentFirst = true
                queue.append((dueUS: timeUS + delayUS, sync: sync))
            }

            func flush(upTo nowUS: UInt64) {
                while let first = queue.first, first.dueUS <= nowUS {
                    queue.removeFirst()
                    deliveryTimesUS.append(nowUS)
                    let cfg = first.sync ? MockVideoEncoder.config(codecID: codecID, width: width, height: height) : nil
                    let payload = [UInt8](repeating: 0x33, count: first.sync ? syncBytes : frameBytes)
                    onFrame?(payload, first.sync, cfg)
                }
            }

            func stop() {
                queue.removeAll()
                onFrame = nil
            }
        }

        final class NullVideoDecoder: VideoRegionDecoder {
            func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool { true }
            func decode(_ data: [UInt8], sync: Bool, onPixels: (UnsafeRawBufferPointer, Int) -> Void) -> Bool { true }
            func stop() {}
        }

        let encoder = DelayedAsyncEncoder(delayUS: 40_000, frameBytes: 70_000, syncBytes: 120_000)
        var faults = FaultConfig()
        faults.latencyMinUS = 10_000
        faults.latencyMaxUS = 12_000
        faults.seed = 9104
        let h = Harness(width: 512, height: 512, faults: faults, video: true,
                        encoderFactory: { _ in encoder },
                        decoderFactory: { NullVideoDecoder() })
        // 13 Mbps link with a 72 KB buffer (~44 ms buffer, matching M1 buddy's link).
        let linkRate = 13_000_000 / 8
        h.link.bottleneck = .init(bytesPerSecond: linkRate, bufferBytes: 72_000)

        var rng = SplitMix64(seed: 9105)
        let settleStartUS = h.now + 1_000_000
        for _ in 0..<(5 * 60) { // 5 s at 60 Hz
            h.frame.fillRect(x: 0, y: 0, w: 512, h: 512, &rng)
            h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 512)])
            // Advance 16.667 ms in 2 ms steps, delivering finished async frames on time.
            let target = h.now + 16_667
            while h.now < target {
                let step = min(h.now + 2_000, target)
                h.run(untilUS: step)
                encoder.flush(upTo: h.now)
            }
        }

        let steadyDeliveries = encoder.deliveryTimesUS.filter { $0 >= settleStartUS }
        let steadyFPS = Double(steadyDeliveries.count) / 4.0
        var maxGapMS = 0.0
        for i in 1..<steadyDeliveries.count {
            maxGapMS = max(maxGapMS, Double(steadyDeliveries[i] - steadyDeliveries[i - 1]) / 1000)
        }
        #expect(steadyFPS >= 15.0, "expected smooth >=15 fps on 13 Mbps link, got \(steadyFPS) fps")
        #expect(maxGapMS < 220, "expected no ~300 ms burst stalls, worst gap \(maxGapMS) ms")
        #expect(h.host.stats.videoPacingSkips > 0, "pending-bytes gate must actively pace async submits")
        let effectiveCapBps = h.host.videoRate.bitrateCap ?? (VideoRateController.maxRate * 8)
        #expect(effectiveCapBps >= 8_000_000,
                "video cap should stay near/above link speed without ratcheting, got \(effectiveCapBps) bps (rate=\(h.host.videoRate.rate) B/s)")
    }

    @Test func gsc4UpgradeRaisesVideoRateCeilingAndDissolveRestoresDefault() {
        final class StubCodecEncoder: VideoRegionEncoder {
            let codecID: UInt8
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var sentFirst = false
            init(codecID: UInt8) { self.codecID = codecID }
            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                self.onFrame = onFrame
                self.sentFirst = false
                return true
            }
            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                let sync = forceSync || !sentFirst
                sentFirst = true
                let cfg: [UInt8]? = sync ? [0x47, 0x53, 0x43, 0x34, 1, 8, 1, 0] : nil
                onFrame?([UInt8](repeating: 0x42, count: 64_000), sync, cfg)
            }
            func stop() { onFrame = nil }
        }
        final class AcceptAllDecoder: VideoRegionDecoder {
            func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool { true }
            func decode(_ data: [UInt8], sync: Bool, onPixels: (UnsafeRawBufferPointer, Int) -> Void) -> Bool { true }
            func stop() {}
        }

        let gsc4Ready = Mutex(false)
        let h = Harness(
            width: 512, height: 512, video: true,
            hostCodecs: [VideoCodec.gsc4, VideoCodec.av1],
            viewerCodecs: [VideoCodec.gsc4, VideoCodec.av1],
            encoderFactory: { codec in
                if codec == VideoCodec.gsc4 && !gsc4Ready.withLock({ $0 }) { return nil }
                return StubCodecEncoder(codecID: codec)
            },
            decoderFactory: { AcceptAllDecoder() },
            hostAV1FromGlassAct: true
        )
        var rng = SplitMix64(seed: 9106)
        h.frame.fillRandom(&rng)
        // While GSC4 pipelines are still compiling (`gsc4Ready == false`), the region starts on
        // single-region AV1 (20 Mbps ceiling, 80 kbps floor).
        h.encodeFrame()
        #expect(h.host.activeVideoCodec == VideoCodec.av1)
        #expect(h.host.videoRate.maxRateBytesPerSecond == VideoRateController.maxRate)
        #expect(h.host.videoRate.minRateBytesPerSecond == VideoRateController.hybridMinRate)

        // Once GSC4 finishes compiling (`gsc4Ready = true`), the 1 Hz tick hot-upgrades `1 -> 1`
        // to GSC4 (40 Mbps ceiling, 80 kbps floor).
        gsc4Ready.withLock { $0 = true }
        for _ in 0..<25 {
            h.frame.fillRect(x: 0, y: 0, w: 256, h: 256, &rng)
            h.run(untilUS: h.now + 50_000)
            h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: 256, height: 256)])
        }
        #expect(h.host.activeVideoCodec == VideoCodec.gsc4)
        #expect(h.host.videoRate.maxRateBytesPerSecond == VideoRateController.gsc4MaxRate)
        #expect(h.host.videoRate.minRateBytesPerSecond == VideoRateController.hybridMinRate)

        // Dissolving restores the default 20 Mbps ceiling; re-forming when `gsc4Ready == true`
        // immediately starts on GSC4 at 40 Mbps ceiling without waiting for `linkRoom`.
        h.host.dissolveRegion(nowUS: h.now)
        #expect(h.host.videoRate.maxRateBytesPerSecond == VideoRateController.maxRate)
        for _ in 0..<4 {
            h.frame.fillRandom(&rng)
            h.run(untilUS: h.now + 20_000)
            h.encodeFrame()
        }
        #expect(h.host.activeVideoCodec == VideoCodec.gsc4)
        #expect(h.host.videoRate.maxRateBytesPerSecond == VideoRateController.gsc4MaxRate)
    }

    @Test func postDissolveWanBurstIsCappedFromVlinkAndLinkRxBeforeLinkEstimateEngages() {
        var faults = FaultConfig()
        faults.latencyMinUS = 15_000
        faults.latencyMaxUS = 15_000 // ~30 ms WAN SRTT (> 15 ms LAN threshold)
        faults.seed = 9107
        let w = 1600, hPx = 1024 // 25 × 16 = 400 tiles
        let h = Harness(width: w, height: hPx, faults: faults, video: true)
        // 28 Mbps (3.5 MB/s) Tailscale-class WAN link. Let the 30 ms RTT handshake complete first.
        let linkBps = 3_500_000
        h.link.bottleneck = .init(bytesPerSecond: linkBps, bufferBytes: 2_000_000)
        h.run(untilUS: h.now + 100_000)
        #expect(h.host.state == .running)
        #expect(h.host.srttUS >= 25_000)

        var rng = SplitMix64(seed: 9108)
        // Generate full-screen motion frames (~660 KB LZ4-coded at 220 ms = ~3.0 MB/s < 3.5 MB/s link)
        // touching all 400 tiles every step so real video traffic establishes `link rx` while
        // keeping `netq < 30 ms` (`LinkEstimate` queued capacity genuinely 0).
        func fillFullScreenVideoFrame(epoch: Int) {
            h.frame.fillRect(x: 0, y: 0, w: w, h: 96, &rng)
            h.frame.bytes.withUnsafeMutableBytes { raw in
                let px = raw.bindMemory(to: UInt32.self)
                let e = UInt32(epoch & 0xFF)
                for y in 96..<hPx {
                    let v = (UInt32((y / 4) & 0xFF) &+ e) & 0xFF
                    for x in 0..<w {
                        let c = (UInt32((x / 8) & 0xFF) ^ e) & 0xFF
                        px[y * w + x] = 0xFF00_0000 | (v << 16) | (v << 8) | c
                    }
                }
            }
        }
        fillFullScreenVideoFrame(epoch: 0)
        h.encodeFrame() // cold-start video region forms (all 400 canvas tiles remain cold)
        #expect(h.host.activeVideoRegionCount == 1)

        // Simulate a session where `governor` had previously climbed to 10 MB/s (80 Mbps) with
        // decayed `tileEstimate = 256 B` and a full 2.5 MB token bucket, while `LinkEstimate`
        // queued capacity is still 0 (`netq < 30 ms`) and real video traffic establishes `link rx`.
        for step in 0..<8 {
            let next = h.now + 220_000
            if step < 3 {
                h.host.governor.notePathDelay(30_000, nowUS: next)
                h.host.governor.noteDeferred()
                h.host.governor.adapt(nowUS: next, ceiling: 10_000_000)
            }
            fillFullScreenVideoFrame(epoch: step + 1)
            h.run(untilUS: next)
            h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: w, height: hPx)])
        }
        for _ in 0..<50 {
            h.host.governor.settle(batchBytes: 600, tilesSent: 10)
        }
        h.run(untilUS: h.now + 500_000)
        h.host.governor.refill(nowUS: h.now, limit: .auto)
        #expect(h.host.governor.autoRate == 10_000_000)
        #expect(h.host.governor.admissionEstimate == 256)
        #expect(h.host.linkCapacityBytesPerSecond == 0, "LinkEstimate queued capacity has not engaged yet")
        #expect(h.host.activeVideoRegionCount == 1)

        // Dissolve into lossless tiles after a quiet stretch (matching `drainPendingWhileStatic`
        // after a 2.1 s quiescence dissolve where `lastRefillUS` was seconds ago).
        h.host.dissolveRegion(nowUS: h.now)
        #expect(h.host.pendingRepaintTiles == 25 * 16)
        #expect(h.host.governor.autoRate <= linkBps * 115 / 100,
                "autoRate must clamp near vlink/link rx instead of 80 Mbps (got \(h.host.governor.autoRate))")
        #expect(!h.host.governor.slowStart)
        #expect(h.host.governor.admissionEstimate >= Int(SendGovernor.postDissolveMinTileEstimate))

        // First post-dissolve full-scan tick must NOT dump all 400 tiles in one 80 Mbps bomb
        // (without `capForPostDissolve`, `2.5 MB / 256 B` would admit all 400/400 tiles at once).
        let tilesBefore = h.host.stats.tilesSent
        h.run(untilUS: h.now + 33_000)
        h.encodeFrame() // dirtyRects: nil
        let firstTickTiles = h.host.stats.tilesSent - tilesBefore
        #expect(firstTickTiles > 0 && firstTickTiles < 180,
                "first post-dissolve tick must pace tiles (\(firstTickTiles)/400 sent)")
        #expect(h.settle(maxSimMS: 30_000) && h.canvasMatchesFrame())

        // Contrast: a 2 ms fast LAN without queued LinkEstimate or thin vlink returns nil ceiling.
        var lanFaults = FaultConfig()
        lanFaults.latencyMinUS = 1_000
        lanFaults.latencyMaxUS = 1_000
        let lan = Harness(width: 256, height: 256, faults: lanFaults, video: true)
        #expect(lan.host.postDissolveLinkCeilingBytesPerSecond(nowUS: lan.now) == nil)
    }

    /// On a `< 10 ms` LAN (`minRTT = 2.6 ms`) where `SendGovernor` was cut to `103 KB/s` (`0.8 Mbps`)
    /// by packet-loss / drain-clamp recovery while outbound transport queues are empty (`0` video
    /// backlog, `0` datagram backlog), fresh PING RTT is clean (`3 ms`), and `transportRTT.smoothedUS`
    /// carries a decaying `40 ms` EWMA tail, self-throttled tile deferrals must NOT latch a
    /// sub-Mbps `LinkEstimate` capacity or trigger false auto-scale resolution downscaling.
    @Test func lanLossCutRecoveryWithStaleSmoothedRTTDoesNotLatchThinLinkOrAutoScale() {
        final class LANProbeTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var pacesDatagrams: Bool { true }
            var videoBacklogBytes = 0
            var queuedDatagramBytes = 0
            // 2.6 ms minRTT LAN, with a decaying 40 ms smoothed RTT tail (`37.4 ms >= 30 ms`).
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (40_000, 2_600)
            var onControl: ((Data) -> Void)?
            var onDatagram: ((Data) -> Void)?
            var onVideo: ((Data) -> Void)?
            var onState: ((TransportState) -> Void)?
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {}
        }

        let transport = LANProbeTransport()
        let host = HostEngine(width: 2894, height: 1626, transport: transport)
        host.coldStartKeyframes = false
        var scaleFired = 0
        host.onScalePressureConstrained = { scaleFired += 1 }

        var t: UInt64 = 100_000
        host.start(nowUS: t)
        let helloOK = ControlMessage.helloOK(
            ver: WireVersion.current,
            caps: WireCaps.deliveryReports,
            geoMode: 0, geoWidth: 2894, geoHeight: 1626, geoScale: 2
        ).encoded()
        host.handleControl(Data(helloOK), nowUS: t + 2_600)

        // Seed clean 2.6 ms PING/PONG baseline (`pingRTTMinUS = 2,600 µs < 10 ms`) and simulate
        // `SendGovernor` recovering from a self-inflicted loss/clamp cut to ~103 KB/s (`0.8 Mbps`).
        t = 1_100_000
        host.tick(nowUS: t) // sends PING with t0 = 1_100_000
        host.handleControl(Data(ControlMessage.pong(nonce: 1, tUS: t, recvTUS: t + 1_300).encoded()), nowUS: t + 2_600)
        t += 10_000
        host.governor.clampToMeasuredDrain(bytesPerSecond: 115_000, nowUS: t)
        #expect(host.isLowRTTLANPath)
        #expect(host.governor.isRecoveringFromLossOrClamp)

        var rng = SplitMix64(seed: 9201)
        var frame = TestFrame(width: 2894, height: 1626)
        var viewerDelivered: UInt64 = 0

        // Drive 8 seconds of self-throttled ~0.54 Mbps (`68 KB/s`) delivery with fresh 3 ms PINGs
        // every second and 250 ms RECEIVED reports while `transportRTT.smoothedUS` lingers at 40 ms.
        for step in 0..<32 {
            t += 250_000
            frame.fillRect(x: 0, y: 0, w: 512, h: 512, &rng)
            frame.encode(host: host, dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 512)], nowUS: t)
            viewerDelivered += 17_000 // 68 KB/s = 0.544 Mbps
            host.handleControl(Data(ControlMessage.received(bytes: viewerDelivered, tUS: t).encoded()), nowUS: t)
            if step % 4 == 3 {
                host.tick(nowUS: t)
                host.handleControl(Data(ControlMessage.pong(nonce: UInt64(step), tUS: t, recvTUS: t + 1_500).encoded()), nowUS: t + 3_000)
            }
        }

        #expect(host.linkCapacityBytesPerSecond == 0,
                "self-throttled LAN loss/clamp recovery must not latch sub-Mbps LinkEstimate capacity (got \(host.linkCapacityBytesPerSecond) B/s)")
        #expect(scaleFired == 0,
                "2.6 ms LAN with empty transport queues and clean PINGs must never false-downscale (fired \(scaleFired))")
    }

    /// Cold-start Virtual Display (`geoMode = .virtualDisplay`) or color-mode rebuild breaks out of
    /// `HELLO_OK` #1 before `sessionOpen` turns true. `seedInitialHandshakeRTT` + `continueSession`
    /// must carry the fast wire handshake RTT (`1.5 ms`) across the rebuild so the `200+ ms`
    /// WindowServer mode switch + Viewer canvas allocation on `HELLO_OK` #2 (`geometryFinal`)
    /// never inflates `srttUS` into the WAN regime or throttles `SendGovernor` to `0.2 MB/s`.
    @Test func coldStartVirtualDisplayRebuildPreservesFastLANHandshakeSRTT() {
        final class RTTTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var videoBacklogBytes = 0
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (2_000, 1_500)
            var onControl: ((Data) -> Void)?
            var onDatagram: ((Data) -> Void)?
            var onVideo: ((Data) -> Void)?
            var onState: ((TransportState) -> Void)?
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {}
        }

        let transport = RTTTransport()
        let host1 = HostEngine(width: 1920, height: 1080, transport: transport)
        host1.extraHelloCaps = WireCaps.virtualDisplay
        var requestedResize: (mode: Int, w: Int, h: Int, scale: Int)?
        host1.onResizeRequested = { mode, w, h, scale in
            requestedResize = (mode, w, h, scale)
        }

        host1.start(nowUS: 10_000)
        let firstHelloOK = ControlMessage.helloOK(
            ver: WireVersion.current,
            caps: WireCaps.virtualDisplay | WireCaps.deliveryReports,
            geoMode: GeometryMode.virtualDisplay,
            geoWidth: 1450,
            geoHeight: 789,
            geoScale: 2
        ).encoded()
        host1.handleControl(Data(firstHelloOK), nowUS: 12_200)

        #expect(!host1.sessionOpen, "first HELLO_OK holds pixel data until virtual display is ready")
        #expect(requestedResize?.mode == Int(GeometryMode.virtualDisplay))
        #expect(host1.srttUS == 1_500, "initial handshake must seed SRTT from fast wire RTT (\(host1.srttUS) µs)")

        // Simulate 240 ms virtual-display creation on Host + 210 ms Viewer canvas allocation on HELLO_OK #2.
        let host2 = HostEngine(width: 2900, height: 1578, transport: transport)
        host2.extraHelloCaps = WireCaps.virtualDisplay | WireCaps.geometryFinal
        host2.continueSession(from: host1)
        host2.start(nowUS: 252_000)

        let secondHelloOK = ControlMessage.helloOK(
            ver: WireVersion.current,
            caps: WireCaps.virtualDisplay | WireCaps.deliveryReports,
            geoMode: GeometryMode.none,
            geoWidth: 0,
            geoHeight: 0,
            geoScale: 0
        ).encoded()
        host2.handleControl(Data(secondHelloOK), nowUS: 462_000)

        #expect(host2.state == .running && host2.sessionOpen)
        #expect(host2.srttUS == 1_500,
                "210 ms geometryFinal canvas rebuild must not overwrite 1.5 ms LAN SRTT (got \(host2.srttUS) µs)")
        #expect(host2.governor.autoRate >= 2_000_000,
                "governor must retain fast LAN start rate across cold virtual-display rebuild (got \(host2.governor.autoRate) B/s)")
        #expect(host2.postDissolveLinkCeilingBytesPerSecond(nowUS: 462_000) == nil)
    }

    /// On a static screen (e.g. Lock Screen) or between frames on the 100 Hz timer, `.pong` arrives
    /// at a timestamp strictly greater than `lastEncodeNowUS`. `videoPingQueueUS` must compare
    /// against `max(lastEncodeNowUS, latestEngineNowUS)` without `UInt64` underflow, keeping
    /// `videoNetworkQueueUS` clean and clearing phantom negative token debt when `inFlightBytes == 0`.
    @Test func videoPingQueueUSStaysValidWhenPongArrivesAfterLastEncodeTick() {
        final class StaleEWMAProbeTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var videoBacklogBytes = 0
            var queuedDatagramBytes = 0
            var videoInFlightBytes: Int? = 0
            // Stale 55 ms QUIC smoothed-RTT tail over a 1.2 ms minRTT LAN.
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (56_200, 1_200)
            var onControl: ((Data) -> Void)?
            var onDatagram: ((Data) -> Void)?
            var onVideo: ((Data) -> Void)?
            var onState: ((TransportState) -> Void)?
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {}
        }

        let transport = StaleEWMAProbeTransport()
        let host = HostEngine(width: 512, height: 512, transport: transport)
        host.start(nowUS: 10_000)
        let helloOK = ControlMessage.helloOK(
            ver: WireVersion.current,
            caps: WireCaps.deliveryReports,
            geoMode: 0, geoWidth: 512, geoHeight: 512, geoScale: 1
        ).encoded()
        host.handleControl(Data(helloOK), nowUS: 11_200)

        var frame = TestFrame(width: 512, height: 512)
        frame.bytes[0] = 0xFF
        frame.encode(host: host, dirtyRects: [DirtyRect(x: 0, y: 0, width: 64, height: 64)], nowUS: 500_000)
        #expect(host.lastEncodeNowUS == 500_000)

        // Screen sits static for 1.1 s (`lastEncodeNowUS` stays 500_000) while 1 Hz PING/PONG runs at 1.6 s.
        let pingT: UInt64 = 1_600_000
        host.tick(nowUS: pingT)
        host.handleControl(
            Data(ControlMessage.pong(nonce: 1, tUS: pingT, recvTUS: pingT + 700).encoded()),
            nowUS: pingT + 1_400
        )

        #expect(host.lastEncodeNowUS < host.pingRTTAtUS)
        #expect(host.videoPingQueueUS == 0,
                "PONG arriving after lastEncodeNowUS must not underflow videoPingQueueUS to nil (got \(String(describing: host.videoPingQueueUS)))")
        #expect(host.videoNetworkQueueUS == 0)
        #expect(!host.isPathQueuedForLinkEstimate(nowUS: pingT + 20_000))

        // Verify `VideoRateController` clears phantom negative token debt via `freshQueueUS` even
        // while `networkQueueUS` still carries a stale 55 ms smoothed EWMA tail.
        var rc = VideoRateController()
        var t: UInt64 = 1_000_000
        rc.observe(nowUS: t, backlogBytes: 40_000, networkQueueUS: 5_000)
        for _ in 0..<16 {
            t += 16_667
            rc.noteHanded(20_000)
            rc.observe(nowUS: t, backlogBytes: 40_000, networkQueueUS: 5_000)
        }
        #expect(rc.rate > 0)
        rc.noteHanded(900_000) // deep negative token debt
        t += 16_667
        #expect(!rc.wouldAllowFrame(nowUS: t, backlogBytes: 0, networkQueueUS: 55_000, freshQueueUS: nil, inFlightBytes: 0))
        #expect(rc.wouldAllowFrame(nowUS: t, backlogBytes: 0, networkQueueUS: 55_000, freshQueueUS: 0, inFlightBytes: 0))
        rc.observe(nowUS: t, backlogBytes: 0, networkQueueUS: 55_000, freshQueueUS: 0, inFlightBytes: 0)
        #expect(rc.allowsFrame(backlogBytes: 0))
    }

    /// Regression coverage for the `< 10 ms` LAN rate-controller & link-ceiling ratchet fixes:
    /// 1. Unqueued `< 32 KB` initial QUIC `cwnd` slow-start quanta (`inFlightBytes != nil`,
    ///    `networkQueueUS < 30 ms`) do not lock `VideoRateController.rate` onto sub-Mbps drain.
    /// 2. A genuine connect-time stall (`old == 0`) seeds `pushbackRate` from `startupCap` and
    ///    enters CUBIC `recovering` so `rate` climbs back promptly once the stall clears.
    /// 3. On an uncongested `< 10 ms` `minRTT` LAN (`0` backlog, `< 15 ms` live queue),
    ///    `effectiveVideoLinkCapacity` withholds stale cached `LinkEstimate` ceilings and
    ///    `isUltraThinVideoRegime` never engages from transient dips unless Rung 1 is active or
    ///    `rateLimit` is explicitly capped `<= 350 kbps` (where paging escalation scales quiet limits).
    @Test func unqueuedInitialCwndRampConnectStallRecoveryAndLANLinkCeiling() {
        // 1. Initial QUIC cwnd slow-start quantum (< 32 KB drained, < 30 ms queue) stays unmeasured.
        var cwndRC = VideoRateController()
        cwndRC.noteHanded(110_000)
        cwndRC.observe(nowUS: 1_000_000, backlogBytes: 110_000, networkQueueUS: 4_000, inFlightBytes: 12_000)
        cwndRC.observe(nowUS: 1_260_000, backlogBytes: 90_000, networkQueueUS: 4_000, inFlightBytes: 12_000)
        #expect(cwndRC.rate == 0 && cwndRC.linkMeasurements == 0,
                "unqueued <32 KB initial-cwnd slow-start drain must not latch sub-Mbps rate (got \(cwndRC.rate))")

        // 2. Genuine connect-time Wi-Fi scan stall (`old == 0`, 20 KB drained in 260 ms = 76.9 KB/s
        //    with 45 ms queue, < 0.4 × 375 KB/s) seeds `pushbackRate` from `startupCap` (3 Mbps =
        //    375 KB/s) and enters CUBIC `recovering` (1.15×/window instead of 1.03×/window).
        var stallRC = VideoRateController()
        var now: UInt64 = 1_000_000
        stallRC.noteHanded(80_000)
        stallRC.observe(nowUS: now, backlogBytes: 80_000, networkQueueUS: 45_000, inFlightBytes: 60_000)
        now += 260_000
        stallRC.observe(nowUS: now, backlogBytes: 60_000, networkQueueUS: 45_000, inFlightBytes: 60_000)
        #expect(stallRC.rate > 0 && stallRC.rate < 100_000, "connect stall measured \(stallRC.rate) B/s")
        #expect(stallRC.recovering, "initial connect stall below 0.4 × startupCap must enter CUBIC recovery")

        // Scan clears: 2.5 s of app-filling frames on a clean 2 ms path climbs >3.6× back past
        // 280 KB/s (2.24 Mbps), whereas linear 1.03× probing without CUBIC would sit near ~103 KB/s.
        for _ in 0..<150 {
            now += 16_667
            stallRC.observe(nowUS: now, backlogBytes: 0, networkQueueUS: 2_000, inFlightBytes: 0)
            if stallRC.allowsFrame(backlogBytes: 0) {
                let cap = stallRC.bitrateCap ?? 3_000_000
                stallRC.noteHanded(max(2_000, cap / 8 / 60))
            }
        }
        #expect(stallRC.rate >= 280_000,
                "CUBIC recovery from connect stall must climb back >= 280 KB/s in 2.5 s (got \(stallRC.rate) B/s)")

        // 3. Stale cached LinkEstimate & ultra-thin regime guard on < 10 ms minRTT LAN.
        final class FastLANTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var videoBacklogBytes = 0
            var queuedDatagramBytes = 0
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (3_000, 1_500)
            var onControl: ((Data) -> Void)?
            var onDatagram: ((Data) -> Void)?
            var onVideo: ((Data) -> Void)?
            var onState: ((TransportState) -> Void)?
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {}
        }

        let lanTransport = FastLANTransport()
        let host = HostEngine(width: 512, height: 512, transport: lanTransport)
        host.start(nowUS: 10_000)
        host.handleControl(
            Data(ControlMessage.helloOK(ver: WireVersion.current, caps: WireCaps.deliveryReports,
                                        geoMode: 0, geoWidth: 512, geoHeight: 512, geoScale: 1).encoded()),
            nowUS: 11_500
        )
        #expect(host.isLowRTTLANPath)

        // Inject a stale 300 kbps (37,500 B/s) queued capacity sample from a past transient spike.
        var rxBytes: UInt64 = 0
        var t: UInt64 = 100_000
        for _ in 0..<8 {
            t += 250_000
            rxBytes += 37_500 / 4
            host.lastEncodeNowUS = t
            host.linkEstimate.noteReceived(bytes: rxBytes, viewerTUS: t, nowUS: t, queued: true)
        }
        #expect(host.linkCapacityBytesPerSecond > 0 && host.linkCapacityBytesPerSecond * 8 <= 350_000)

        // With empty outbound buffers and 1.5 ms queue (`< 15 ms`), `effectiveVideoLinkCapacity`
        // withholds the stale 300 kbps ceiling and `isUltraThinVideoRegime` stays false on LAN!
        #expect(host.effectiveVideoLinkCapacity(nowUS: t) == 0)
        #expect(!host.isUltraThinVideoRegime)

        // When backlog/queue re-appear (>= 15 ms queue), `effectiveVideoLinkCapacity` re-engages immediately.
        lanTransport.transportRTT = (22_000, 1_500) // 20.5 ms queue >= 15 ms
        #expect(host.effectiveVideoLinkCapacity(nowUS: t) == host.linkCapacityBytesPerSecond)
        lanTransport.transportRTT = (3_000, 1_500)

        // Explicit user cap <= 350 kbps (or Rung 1) still enters ultra-thin regime and scales quiet limits.
        host.rateLimit = .capped(bytesPerSecond: 250_000 / 8)
        #expect(host.isUltraThinVideoRegime)
        let baseQuietTicks = host.effectiveRegionQuietTicksLimit(nowUS: t)
        let baseQuietUS = host.effectiveRegionQuietUSLimit(nowUS: t)
        host.regionQuietLimit = HostEngine.videoQuietTicksLimit * 3
        #expect(host.effectiveRegionQuietTicksLimit(nowUS: t) == baseQuietTicks * 3)
        #expect(host.effectiveRegionQuietUSLimit(nowUS: t) == baseQuietUS * 3)
    }

    /// Isolated 1–2 s Wi-Fi background scans spaced apart on a `< 10 ms` `minRTT` Retina LAN
    /// must have their partial `ScalePressure` streaks cleared once the LAN returns uncongested
    /// (`0` backlog, `< 15 ms` queue, `>= 1.5 s` pressure-free) so they never accumulate to
    /// `thinVideoSeconds` (5) and falsely halve the Retina capture, whereas a sustained thin
    /// bottleneck with standing backlog still fires auto-scale.
    @Test func isolatedWiFiScansOnLowRTTLANDoNotAccumulateScalePressureStreaks() {
        final class ScanSimTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var videoBacklogBytes = 0
            var queuedDatagramBytes = 0
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (3_000, 1_800)
            var onControl: ((Data) -> Void)?
            var onDatagram: ((Data) -> Void)?
            var onVideo: ((Data) -> Void)?
            var onState: ((TransportState) -> Void)?
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {}
        }

        let transport = ScanSimTransport()
        let host = HostEngine(width: 2900, height: 1578, transport: transport)
        var scaleFired = 0
        host.onScalePressureConstrained = { scaleFired += 1 }

        var t: UInt64 = 10_000
        host.start(nowUS: t)
        host.handleControl(
            Data(ControlMessage.helloOK(ver: WireVersion.current, caps: WireCaps.deliveryReports,
                                        geoMode: 0, geoWidth: 2900, geoHeight: 1578, geoScale: 2).encoded()),
            nowUS: t + 1_800
        )
        #expect(host.isLowRTTLANPath)

        // Drive 3 isolated 2-second Wi-Fi scan hiccups (~240 kbps backlogged drain, 2 seconds each ->
        // 6 total thin seconds across the session, > `thinVideoSeconds == 5`), separated by 3 seconds
        // of clean uncongested LAN recovery.
        for scan in 0..<3 {
            // 2 seconds of congested Wi-Fi scan (`backlog > 0`, `45 ms` queue, `~30 KB/s` drain).
            transport.videoBacklogBytes = 35_000
            transport.transportRTT = (46_800, 1_800)
            for _ in 0..<8 {
                t += 250_000
                host.videoRate.noteHanded(7_500)
                host.videoRate.observe(nowUS: t, backlogBytes: 35_000, networkQueueUS: 45_000)
                host.tick(nowUS: t)
                host.handleControl(
                    Data(ControlMessage.pong(nonce: UInt64(scan * 100 + 1), tUS: t, recvTUS: t + 23_000).encoded()),
                    nowUS: t + 46_800
                )
            }
            #expect(scaleFired == 0, "2 s scan #\(scan + 1) alone must not fire ScalePressure")

            // 3 seconds of uncongested LAN (`0` backlog, `1.2 ms` queue, > 1.5 s pressure-free).
            transport.videoBacklogBytes = 0
            transport.transportRTT = (3_000, 1_800)
            for step in 0..<12 {
                t += 250_000
                host.videoRate.noteHanded(120_000)
                host.videoRate.observe(nowUS: t, backlogBytes: 0, networkQueueUS: 1_200)
                host.tick(nowUS: t)
                if step % 4 == 0 {
                    host.handleControl(
                        Data(ControlMessage.pong(nonce: UInt64(scan * 100 + 10 + step), tUS: t, recvTUS: t + 900).encoded()),
                        nowUS: t + 1_800
                    )
                }
            }
        }
        #expect(scaleFired == 0,
                "isolated 2 s Wi-Fi scans separated by clean LAN intervals must never accumulate to downscale (fired \(scaleFired))")

        // Contrast: a sustained 6-second thin bottleneck (`backlog > 0`, `45 ms` queue) DOES fire once.
        transport.videoBacklogBytes = 35_000
        transport.transportRTT = (46_800, 1_800)
        for step in 0..<24 {
            t += 250_000
            host.videoRate.noteHanded(7_500)
            host.videoRate.observe(nowUS: t, backlogBytes: 35_000, networkQueueUS: 45_000)
            host.tick(nowUS: t)
            if step % 4 == 0 {
                host.handleControl(
                    Data(ControlMessage.pong(nonce: UInt64(900 + step), tUS: t, recvTUS: t + 23_000).encoded()),
                    nowUS: t + 46_800
                )
            }
        }
        #expect(scaleFired == 1, "sustained thin bottleneck with standing backlog must still downscale once")
    }

    /// Regression for H1 + M3 in `HostEngine`:
    /// 1. Clean unmeasured low-RTT (`0 < srttUS <= 15 ms`) single-region `GSC4` floors
    ///    `effectiveBitrateCap(for: 0)` at `12 Mbit/s` (opening in `4:4:4` + key boost from frame 0),
    ///    bounded by any explicit `RateLimit.capped`, dropping immediately to `3 Mbit/s` as soon as
    ///    `videoBacklogBytes > 0` or `videoNetworkQueueUS >= 30 ms`, and staying at `3 Mbit/s` on
    ///    `> 15 ms` WAN / tether paths or non-`GSC4` codecs.
    /// 2. `HostEngine` uses `LinkEstimate`'s `60 s` `capacityBytesPerSecond` window to veto
    ///    `rearmUncongestedLANSlowStartIfNeeded` so a `25 Mbit/s` low-RTT bottleneck measured
    ///    `25 s` ago does not re-arm `slowStart` after the `10 s` short window expires.
    @Test func lowRTTGSC4TwelveMegabitStartupFloorAndSixtySecondRearmCapacityVeto() {
        final class CapRecordingGSCEncoder: VideoRegionEncoder {
            var codecID: UInt8 { VideoCodec.gsc4 }
            var recordedCaps: [Int?] = []
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var sentCfg = false
            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                self.onFrame = onFrame
                sentCfg = false
                return true
            }
            func setBitrateCap(_ bitsPerSecond: Int?) {
                recordedCaps.append(bitsPerSecond)
            }
            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                let first = !sentCfg
                let cfg: [UInt8]? = first ? [0x47, 0x53, 0x43, 0x34, 1, 8, 1, 0] : nil
                sentCfg = true
                onFrame?([0x47, 0x53, 0x43, 0x34], first || forceSync, cfg)
            }
            func stop() { onFrame = nil }
        }

        final class ControllableLANTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var videoBacklogBytes = 0
            var queuedDatagramBytes = 0
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (3_500, 2_000)
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {}
        }

        // 1. Clean 2 ms LAN single-region GSC4 opens at 12 Mbit/s, respects RateLimit.capped, and
        //    drops immediately to 3 Mbit/s mid-window when transport backlog or >= 30 ms queue appears.
        let lanTransport = ControllableLANTransport()
        let gscEnc = CapRecordingGSCEncoder()
        let lanHost = HostEngine(
            width: 512, height: 320, transport: lanTransport,
            videoEncoderFactory: { codec in codec == VideoCodec.gsc4 ? gscEnc : nil },
            videoCodecPreference: [VideoCodec.gsc4],
            colorMode: .sRGB8
        )
        lanHost.start(nowUS: 10_000)
        lanHost.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.videoGSC4 | WireCaps.deliveryReports,
                geoMode: 0, geoWidth: 512, geoHeight: 320, geoScale: 1
            ).encoded()),
            nowUS: 12_500
        )
        #expect(lanHost.srttUS == 2_000)

        var rng = SplitMix64(seed: 9401)
        var frame = TestFrame(width: 512, height: 320)
        frame.fillRandom(&rng)
        frame.encode(host: lanHost, dirtyRects: nil, nowUS: 20_000)
        #expect(lanHost.activeVideoCodec == VideoCodec.gsc4)
        #expect(lanHost.effectiveBitrateCap(for: 0) == HostEngine.gsc4LowRTTStartupFloorBps)
        #expect(gscEnc.recordedCaps.last == HostEngine.gsc4LowRTTStartupFloorBps)

        // Explicit user bandwidth cap (e.g. 4 Mbit/s) bounds the 6 Mbit/s startup floor.
        lanHost.rateLimit = .megabits(4)
        #expect(lanHost.effectiveBitrateCap(for: 0) == 4_000_000)
        lanHost.rateLimit = .auto
        #expect(lanHost.effectiveBitrateCap(for: 0) == HostEngine.gsc4LowRTTStartupFloorBps)

        // Mid-window backlog (`videoBacklogBytes > 0` at +16 ms, before 250 ms observe window)
        // immediately drops effectiveBitrateCap and updates the live encoder to 3 Mbit/s!
        lanTransport.videoBacklogBytes = 24_000
        frame.fillRandom(&rng)
        frame.encode(host: lanHost, dirtyRects: nil, nowUS: 36_667)
        #expect(lanHost.effectiveBitrateCap(for: 0) == VideoRateController.startupCapBps)
        #expect(gscEnc.recordedCaps.last == VideoRateController.startupCapBps)

        // 2. High-RTT WAN / tether (`srttUS = 35 ms > 15 ms`) keeps 3 Mbit/s startup cap from frame 0.
        let wanTransport = ControllableLANTransport()
        wanTransport.transportRTT = (36_000, 35_000)
        let wanEnc = CapRecordingGSCEncoder()
        let wanHost = HostEngine(
            width: 512, height: 320, transport: wanTransport,
            videoEncoderFactory: { codec in codec == VideoCodec.gsc4 ? wanEnc : nil },
            videoCodecPreference: [VideoCodec.gsc4],
            colorMode: .sRGB8
        )
        wanHost.start(nowUS: 10_000)
        wanHost.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.videoGSC4 | WireCaps.deliveryReports,
                geoMode: 0, geoWidth: 512, geoHeight: 320, geoScale: 1
            ).encoded()),
            nowUS: 45_000
        )
        frame.encode(host: wanHost, dirtyRects: nil, nowUS: 50_000)
        #expect(wanHost.effectiveBitrateCap(for: 0) == VideoRateController.startupCapBps)
        #expect(wanEnc.recordedCaps.last == VideoRateController.startupCapBps)

        // 3. M3: A 25 Mbit/s (`3,125,000 B/s < 6.25 MB/s`) queued LinkEstimate sample recorded 25 s
        //    ago (past the 10 s `recentCapacity` window, inside the 60 s `capacity` window) vetoes
        //    `rearmUncongestedLANSlowStartIfNeeded` on a `< 10 ms` LAN.
        let vetoTransport = ControllableLANTransport()
        let vetoHost = HostEngine(width: 256, height: 192, transport: vetoTransport)
        vetoHost.coldStartKeyframes = false
        vetoHost.start(nowUS: 10_000)
        vetoHost.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.deliveryReports,
                geoMode: 0, geoWidth: 256, geoHeight: 192, geoScale: 1
            ).encoded()),
            nowUS: 12_000
        )
        var t: UInt64 = 1_000_000
        vetoHost.tick(nowUS: t)
        vetoHost.handleControl(
            Data(ControlMessage.pong(nonce: 1, tUS: t, recvTUS: t + 1_000).encoded()),
            nowUS: t + 2_000
        )
        #expect(vetoHost.isLowRTTLANPath)

        var rxBytes: UInt64 = 0
        for _ in 0..<8 {
            t += 250_000
            rxBytes += 3_125_000 / 4
            vetoHost.lastEncodeNowUS = t
            vetoHost.linkEstimate.noteReceived(bytes: rxBytes, viewerTUS: t, nowUS: t, queued: true)
        }
        vetoHost.governor.notePathDelay(2_000, nowUS: t)
        vetoHost.governor.capForPostDissolve(
            linkBytesPerSecond: 3_125_000,
            floorBytesPerSecond: 2_800_000,
            burstUS: 50_000,
            nowUS: t
        )
        #expect(!vetoHost.governor.slowStart && vetoHost.governor.autoRate == 2_800_000)

        // Advance 25 s (> 10 s `recentCapacity` window and > 10 s `lanSlowStartRearmUS`, < 60 s `capacity` window).
        t += 25_000_000
        vetoHost.governor.notePathDelay(2_000, nowUS: t - 50_000)
        vetoHost.governor.notePathDelay(2_000, nowUS: t)
        #expect(vetoHost.linkEstimate.recentCapacityBytesPerSecond(nowUS: t) == 0)
        #expect(vetoHost.linkEstimate.capacityBytesPerSecond(nowUS: t) > 0)

        var smallFrame = TestFrame(width: 256, height: 192)
        smallFrame.bytes[0] = 0xAA
        smallFrame.encode(host: vetoHost, dirtyRects: [DirtyRect(x: 0, y: 0, width: 64, height: 64)], nowUS: t)
        #expect(!vetoHost.governor.slowStart,
                "60 s LinkEstimate capacity < 6.25 MB/s must veto LAN slow-start re-arm after 25 s pause")
    }

    /// A single 260 KB disocclusion spike (e.g. closing or uncovering a window at 2900×1578 over a
    /// 15 Mbps link) followed by normal 20 KB partial window-drag frames must not inflate
    /// `frameBytesEWMA` / `pendingVideoBytes` and throttle pipeline throughput via `vpace` skips.
    @Test func singleDisocclusionSpikeDoesNotThrottleSubsequentDragViaPendingVideoBytes() {
        final class SpikeThenDragAsyncEncoder: VideoRegionEncoder {
            let codecID = MockVideoEncoder.mockCodecID
            let maxPendingFrames = 3
            let delayUS: UInt64 = 24_000
            var nextInterBytes = 20_000
            let syncBytes = 110_000
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var queue: [(dueUS: UInt64, sync: Bool, bytes: Int)] = []
            private var width = 0, height = 0
            private var sentFirst = false
            var interDeliveries = 0

            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                self.width = width; self.height = height
                self.onFrame = onFrame
                self.queue.removeAll()
                self.sentFirst = false
                return true
            }

            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                let sync = forceSync || !sentFirst
                sentFirst = true
                let size = sync ? syncBytes : nextInterBytes
                queue.append((dueUS: timeUS + delayUS, sync: sync, bytes: size))
            }

            func flush(upTo nowUS: UInt64) {
                while let first = queue.first, first.dueUS <= nowUS {
                    queue.removeFirst()
                    if !first.sync { interDeliveries += 1 }
                    let cfg = first.sync ? MockVideoEncoder.config(codecID: codecID, width: width, height: height) : nil
                    onFrame?([UInt8](repeating: 0x42, count: first.bytes), first.sync, cfg)
                }
            }

            func stop() {
                queue.removeAll()
                onFrame = nil
            }
        }

        final class NullDecoder: VideoRegionDecoder {
            func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool { true }
            func decode(_ data: [UInt8], sync: Bool, onPixels: (UnsafeRawBufferPointer, Int) -> Void) -> Bool { true }
            func stop() {}
        }

        let encoder = SpikeThenDragAsyncEncoder()
        var faults = FaultConfig()
        faults.latencyMinUS = 8_000
        faults.latencyMaxUS = 10_000
        faults.seed = 9190
        // 1024×640 (160 tiles) on a 15 Mbps link (`queueLimitBytes` ≈ 112.5 KB at 15 Mbps).
        let h = Harness(width: 1024, height: 640, faults: faults, video: true,
                        encoderFactory: { _ in encoder },
                        decoderFactory: { NullDecoder() })
        h.link.bottleneck = .init(bytesPerSecond: 15_000_000 / 8, bufferBytes: 300_000)

        var rng = SplitMix64(seed: 9191)
        let dragRect = DirtyRect(x: 0, y: 0, width: 384, height: 320) // 30 / 160 tiles (~19%)
        let fullRect = DirtyRect(x: 0, y: 0, width: 1024, height: 640)

        func stepFrame(rect: DirtyRect, interBytes: Int) {
            encoder.nextInterBytes = interBytes
            h.frame.fillRect(x: Int(rect.x), y: Int(rect.y), w: Int(rect.width), h: Int(rect.height), &rng)
            h.encodeFrame(dirtyRects: [rect])
            let target = h.now + 16_667
            while h.now < target {
                let next = min(h.now + 2_000, target)
                h.run(untilUS: next)
                encoder.flush(upTo: h.now)
            }
        }

        // Establish measured link rate (> 250 ms backlogged window) + steady 20 KB drag EWMA.
        for i in 0..<60 {
            stepFrame(rect: i < 24 ? fullRect : dragRect, interBytes: i < 24 ? 55_000 : 20_000)
        }
        #expect(h.host.videoRate.rate > 0, "15 Mbps bottleneck must establish a measured video rate")

        // Emit ONE 260 KB full-screen disocclusion spike, then 60 frames (1.0 s) of 20 KB 60 Hz window drag.
        stepFrame(rect: fullRect, interBytes: 260_000)
        // Drain the single 260 KB wire burst for 150 ms (~140 ms wire serialization at 15 Mbps), then drag for 1.0 s.
        let drainTarget = h.now + 150_000
        while h.now < drainTarget {
            let next = min(h.now + 2_000, drainTarget)
            h.run(untilUS: next)
            encoder.flush(upTo: h.now)
        }
        let deliveriesBeforeDrag = encoder.interDeliveries
        let paceSkipsBeforeDrag = h.host.stats.videoPacingSkips
        for _ in 0..<60 {
            stepFrame(rect: dragRect, interBytes: 20_000)
        }
        let dragFPS = Double(encoder.interDeliveries - deliveriesBeforeDrag)
        let dragPaceSkips = h.host.stats.videoPacingSkips - paceSkipsBeforeDrag
        #expect(dragFPS >= 50.0,
                "post-disocclusion 20 KB drag on 15 Mbps link must sustain >= 50 fps (got \(dragFPS) fps, vpace=\(dragPaceSkips))")
        #expect(dragPaceSkips <= 6,
                "single 260 KB disocclusion spike must not cause sustained vpace skips (got \(dragPaceSkips))")
    }
}
