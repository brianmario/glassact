import Foundation
import Testing
@testable import GlassActCore
import GlassActTestSupport
import GlassActTransport
import GlassActWire

/// LAN lossless-first motion gate (§4.6, `CrispMotionGate`): policy unit tests
/// and end-to-end `HostEngine ↔ ViewerEngine` integration tests.
@Suite struct CrispMotionGateTests {
    private static func lanLink(
        srttUS: UInt64 = 2_000,
        queueDelayUS: UInt64 = 0,
        governorRate: Int = 8_000_000,
        rateCap: Int? = nil,
        linkCapacity: Int = 0,
        inSlowStart: Bool = false,
        inLossHold: Bool = false,
        encodeBound: Bool = false,
        preferSharpness: Bool = false,
        preferSmoothness: Bool = false
    ) -> CrispMotionGate.LinkSnapshot {
        CrispMotionGate.LinkSnapshot(
            srttUS: srttUS,
            queueDelayUS: queueDelayUS,
            governorRate: governorRate,
            rateCap: rateCap,
            linkCapacityBytesPerSecond: linkCapacity,
            inSlowStart: inSlowStart,
            inLossHold: inLossHold,
            encodeBound: encodeBound,
            preferSharpness: preferSharpness,
            preferSmoothness: preferSmoothness
        )
    }

    @Test func eligibilityGatesOnLANHeadroomAndPolicy() {
        let gate = CrispMotionGate()
        #expect(gate.isEligible(Self.lanLink()))
        #expect(gate.isEligible(Self.lanLink(srttUS: 15_000, preferSharpness: true)))
        #expect(gate.isEligible(Self.lanLink(rateCap: 10_000_000, linkCapacity: 25_000_000)))

        #expect(!gate.isEligible(Self.lanLink(srttUS: 0)), "unmeasured/zero-latency mock")
        #expect(!gate.isEligible(Self.lanLink(srttUS: 16_000)), "WAN RTT")
        #expect(!gate.isEligible(Self.lanLink(queueDelayUS: 20_000)), "standing queue")
        #expect(!gate.isEligible(Self.lanLink(governorRate: 1_999_999)), "backed-off governor")
        #expect(!gate.isEligible(Self.lanLink(governorRate: 3_000_000, inSlowStart: false, encodeBound: false)),
                "< 50 Mbps Wi-Fi governor out of slow start must bypass CrispMotionGate")
        #expect(gate.isEligible(Self.lanLink(governorRate: 3_000_000, inSlowStart: true, encodeBound: false)),
                "slow-start ramp stays eligible while probing")
        #expect(gate.isEligible(Self.lanLink(governorRate: 2_800_000, inSlowStart: false, encodeBound: true)),
                "CPU encode-duty throttle stays eligible so .sustainedEncodeTime arbitrates")
        #expect(!gate.isEligible(Self.lanLink(rateCap: 5_000_000)), "explicit low cap")
        #expect(!gate.isEligible(Self.lanLink(linkCapacity: 5_000_000)), "proven thin bottleneck")
        #expect(!gate.isEligible(Self.lanLink(inLossHold: true)), "loss hold")
        #expect(!gate.isEligible(Self.lanLink(preferSmoothness: true)), "Prefer Smooth Motion")
    }

    @Test func discreteSwitchesAndModerateScrollStayLossless() {
        var gate = CrispMotionGate()
        let link = Self.lanLink()

        // 1-frame full-screen tab/app switch: 3,000 tiles, 1.8 MB — stays lossless.
        #expect(gate.evaluate(link: link, tick: .init(
            nowUS: 1_000_000, packedBytes: 1_800_000, heavyTiles: 3_000,
            deferredTiles: 500, encodeDurationUS: 22_000, droppedBatchesSinceLastCheck: 0
        )) == .stayLossless)

        // Window ages out after 500 ms, then 15 ticks of moderate scrolling
        // (~120 KB, 120 VP8L tiles, 3 ms encode every 33 ms ≈ 29 Mbit/s): stays lossless.
        for i in 0..<15 {
            let t = UInt64(2_000_000 + i * 33_333)
            let d = gate.evaluate(link: link, tick: .init(
                nowUS: t, packedBytes: 120_000, heavyTiles: 120,
                deferredTiles: 0, encodeDurationUS: 3_000, droppedBatchesSinceLastCheck: 0
            ))
            #expect(d == .stayLossless, "moderate scroll tick \(i) must stay lossless")
        }
    }

    @Test func sustainedHeavyBytesTilesEncodeOrBackpressureFormVideo() {
        // 1. Sustained wire bytes (Balanced 3.5 MB / 4 ticks vs Prefer Sharpness 5.0 MB / 5 ticks over 500 ms).
        do {
            var gate = CrispMotionGate()
            let balanced = Self.lanLink()
            let sharp = Self.lanLink(preferSharpness: true)
            for i in 0..<3 {
                #expect(gate.evaluate(link: balanced, tick: .init(
                    nowUS: UInt64(1_000_000 + i * 16_000), packedBytes: 1_000_000,
                    heavyTiles: 500, deferredTiles: 0, encodeDurationUS: 4_000,
                    droppedBatchesSinceLastCheck: 0
                )) == .stayLossless)
            }
            // 4th tick brings total to 4.0 MB: triggers Balanced, still under Sharp's 5.0 MB / 5 ticks.
            var sharpGate = gate
            #expect(gate.evaluate(link: balanced, tick: .init(
                nowUS: 1_048_000, packedBytes: 1_000_000, heavyTiles: 500,
                deferredTiles: 0, encodeDurationUS: 4_000, droppedBatchesSinceLastCheck: 0
            )) == .formVideo(.sustainedBytes))
            #expect(sharpGate.evaluate(link: sharp, tick: .init(
                nowUS: 1_048_000, packedBytes: 1_000_000, heavyTiles: 500,
                deferredTiles: 0, encodeDurationUS: 4_000, droppedBatchesSinceLastCheck: 0
            )) == .stayLossless)
            #expect(sharpGate.evaluate(link: sharp, tick: .init(
                nowUS: 1_064_000, packedBytes: 1_200_000, heavyTiles: 500,
                deferredTiles: 0, encodeDurationUS: 4_000, droppedBatchesSinceLastCheck: 0
            )) == .formVideo(.sustainedBytes))

            // 2-tick multi-megabyte burst (e.g. 2 × 2.8 MB = 5.6 MB >= maxBytes) triggers on tick 2
            // instead of dumping 8.4+ MB across 4–5 slow-start frames, while tick 1 stays lossless.
            var burstGate = CrispMotionGate()
            #expect(burstGate.evaluate(link: sharp, tick: .init(
                nowUS: 3_000_000, packedBytes: 2_800_000, heavyTiles: 1_200,
                deferredTiles: 0, encodeDurationUS: 6_000, droppedBatchesSinceLastCheck: 0
            )) == .stayLossless)
            #expect(burstGate.evaluate(link: sharp, tick: .init(
                nowUS: 3_016_000, packedBytes: 2_800_000, heavyTiles: 1_200,
                deferredTiles: 0, encodeDurationUS: 6_000, droppedBatchesSinceLastCheck: 0
            )) == .formVideo(.sustainedBytes))
        }

        // 2. Sustained heavy VP8L tile count (Viewer decode budget).
        do {
            var gate = CrispMotionGate()
            let link = Self.lanLink()
            for i in 0..<3 {
                #expect(gate.evaluate(link: link, tick: .init(
                    nowUS: UInt64(1_000_000 + i * 16_000), packedBytes: 200_000,
                    heavyTiles: 1_400, deferredTiles: 0, encodeDurationUS: 4_000,
                    droppedBatchesSinceLastCheck: 0
                )) == .stayLossless)
            }
            #expect(gate.evaluate(link: link, tick: .init(
                nowUS: 1_048_000, packedBytes: 200_000, heavyTiles: 1_400,
                deferredTiles: 0, encodeDurationUS: 4_000, droppedBatchesSinceLastCheck: 0
            )) == .formVideo(.sustainedTiles))
        }

        // 3. Sustained slow host encode (protects Intel / overloaded CPUs).
        do {
            var gate = CrispMotionGate()
            let link = Self.lanLink()
            for i in 0..<3 {
                #expect(gate.evaluate(link: link, tick: .init(
                    nowUS: UInt64(1_000_000 + i * 16_000), packedBytes: 100_000,
                    heavyTiles: 100, deferredTiles: 0, encodeDurationUS: 22_000,
                    droppedBatchesSinceLastCheck: 0
                )) == .stayLossless)
            }
            #expect(gate.evaluate(link: link, tick: .init(
                nowUS: 1_048_000, packedBytes: 100_000, heavyTiles: 100,
                deferredTiles: 0, encodeDurationUS: 22_000, droppedBatchesSinceLastCheck: 0
            )) == .formVideo(.sustainedEncodeTime))
        }

        // 4. Backpressure (2 churning ticks with heavy deferrals once out of slow start;
        // up to 3 tolerated during unqueued slow start so discrete bursts ramp, 4th hands off to video).
        do {
            var gate = CrispMotionGate()
            let slowStartLAN = Self.lanLink(inSlowStart: true)
            for i in 0..<3 {
                #expect(gate.evaluate(link: slowStartLAN, tick: .init(
                    nowUS: UInt64(1_000_000 + i * 16_000), packedBytes: 200_000,
                    heavyTiles: 200, deferredTiles: 300, encodeDurationUS: 2_000,
                    droppedBatchesSinceLastCheck: 0
                )) == .stayLossless, "discrete 1-3 frame unqueued slow-start burst must stay lossless")
            }
            #expect(gate.evaluate(link: slowStartLAN, tick: .init(
                nowUS: 1_048_000, packedBytes: 200_000, heavyTiles: 200,
                deferredTiles: 300, encodeDurationUS: 2_000, droppedBatchesSinceLastCheck: 0
            )) == .formVideo(.backpressure), "sustained 4-frame slow-start deferrals must hand off to video")
            gate.reset()
            let link = Self.lanLink(inSlowStart: false)
            #expect(gate.evaluate(link: link, tick: .init(
                nowUS: 2_000_000, packedBytes: 200_000, heavyTiles: 200,
                deferredTiles: 300, encodeDurationUS: 2_000, droppedBatchesSinceLastCheck: 0
            )) == .stayLossless)
            #expect(gate.evaluate(link: link, tick: .init(
                nowUS: 2_016_000, packedBytes: 200_000, heavyTiles: 200,
                deferredTiles: 300, encodeDurationUS: 2_000, droppedBatchesSinceLastCheck: 0
            )) == .formVideo(.backpressure))
        }
    }

    private static func fillSolid(_ frame: inout TestFrame, r: UInt8, g: UInt8, b: UInt8) {
        for i in stride(from: 0, to: frame.bytes.count, by: 4) {
            frame.bytes[i] = b
            frame.bytes[i + 1] = g
            frame.bytes[i + 2] = r
            frame.bytes[i + 3] = 255
        }
    }

    private static func fillRectSolid(_ frame: inout TestFrame, width: Int,
                                      x: Int, y: Int, rw: Int, rh: Int,
                                      r: UInt8, g: UInt8, b: UInt8) {
        for py in y..<(y + rh) {
            for px in x..<(x + rw) {
                let o = (py * width + px) * 4
                frame.bytes[o] = b
                frame.bytes[o + 1] = g
                frame.bytes[o + 2] = r
                frame.bytes[o + 3] = 255
            }
        }
    }

    @Test func balancedLANColdStartDissolvesFastAndDiscreteSwitchStaysLossless() {
        var faults = FaultConfig()
        faults.latencyMinUS = 1_000
        faults.latencyMaxUS = 2_000 // 2-4 ms RTT: eligible LAN
        let h = Harness(width: 512, height: 512, faults: faults, video: true, fastLink: true)

        // Calm desktop frame: Balanced keeps cold-start video, then dissolves in ~400 ms on LAN.
        Self.fillSolid(&h.frame, r: 30, g: 40, b: 50)
        h.encodeFrame()
        #expect(h.host.stats.videoRegionsFormed == 1)
        #expect(h.host.stats.videoColdStarts == 1)

        // Advance 600 ms (well under WAN's 2.1 s quiet limit): LAN cold start must have dissolved.
        h.run(untilUS: h.now + 600_000)
        #expect(h.host.activeVideoRegionCount == 0, "calm LAN cold start must dissolve within ~400 ms")
        #expect(h.settle(maxSimMS: 5_000))
        #expect(h.canvasMatchesFrame())

        // Step past the 3-tick dissolve guard, then apply a 1-frame 36-tile UI switch:
        // on LAN, CrispMotionGate holds it lossless instead of forming video.
        for _ in 0..<4 {
            h.encodeFrame(dirtyRects: [])
            h.run(untilUS: h.now + 16_000)
        }
        let formedBefore = h.host.stats.videoRegionsFormed
        Self.fillSolid(&h.frame, r: 90, g: 120, b: 150)
        h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 512)])
        h.run(untilUS: h.now + 50_000)
        #expect(h.host.stats.videoRegionsFormed == formedBefore, "1-frame UI switch on LAN must stay lossless")
        #expect(h.host.stats.crispTicksHeldLossless >= 1)
        #expect(h.canvasMatchesFrame())
    }

    @Test func preferSharpnessLANStartsWithLosslessKeyframeAndHandsHeavyMotionToVideo() {
        var faults = FaultConfig()
        faults.latencyMinUS = 1_000
        faults.latencyMaxUS = 2_000
        let h = Harness(width: 512, height: 512, faults: faults, video: true, fastLink: true,
                        viewerQualityPolicy: (floor: 0, preferSharpness: true, preferSmoothness: false))

        // Compressible desktop frame: Prefer Sharpness on LAN starts via striped VP8L keyframe (0 video).
        Self.fillSolid(&h.frame, r: 20, g: 30, b: 40)
        h.encodeFrame()
        h.run(untilUS: h.now + 100_000)
        #expect(h.host.stats.keyframesSent == 1, "Prefer Sharpness LAN cold start uses striped VP8L keyframe")
        #expect(h.host.stats.videoRegionsFormed == 0)
        #expect(h.canvasMatchesFrame())

        // Sustained incompressible 512×512 random noise (> 1 MB/frame) breaches the wire budget
        // and seamlessly hands off to video, then settles byte-exact.
        var rng = SplitMix64(seed: 9101)
        for _ in 0..<8 {
            h.frame.fillRandom(&rng)
            h.encodeFrame()
            h.run(untilUS: h.now + 16_000)
        }
        #expect(h.host.stats.videoRegionsFormed >= 1, "sustained heavy motion must hand off to video")
        #expect(h.host.stats.crispVideoFormations >= 1)
        #expect(h.settle(maxSimMS: 30_000))
        #expect(h.canvasMatchesFrame())
    }

    @Test func wanAndPreferSmoothMotionBypassCrispGate() {
        // WAN (50 ms RTT): discrete switch forms video immediately (crispTicksHeldLossless == 0).
        do {
            var faults = FaultConfig()
            faults.latencyMinUS = 25_000
            faults.latencyMaxUS = 25_000
            let h = Harness(width: 512, height: 512, faults: faults, video: true, fastLink: true)
            Self.fillSolid(&h.frame, r: 10, g: 20, b: 30)
            h.encodeFrame()
            #expect(h.settle(maxSimMS: 30_000))
            for _ in 0..<4 {
                h.encodeFrame(dirtyRects: [])
                h.run(untilUS: h.now + 16_000)
            }
            let formedBefore = h.host.stats.videoRegionsFormed
            Self.fillSolid(&h.frame, r: 200, g: 210, b: 220)
            h.encodeFrame()
            #expect(h.host.stats.videoRegionsFormed == formedBefore + 1, "WAN must form video immediately")
            #expect(h.host.stats.crispTicksHeldLossless == 0)
        }

        // LAN + Prefer Smooth Motion: forms video immediately on first churn.
        do {
            var faults = FaultConfig()
            faults.latencyMinUS = 1_000
            faults.latencyMaxUS = 2_000
            let h = Harness(width: 512, height: 512, faults: faults, video: true, fastLink: true,
                            viewerQualityPolicy: (floor: 0, preferSharpness: false, preferSmoothness: true))
            Self.fillSolid(&h.frame, r: 10, g: 20, b: 30)
            h.encodeFrame()
            #expect(h.settle(maxSimMS: 30_000))
            for _ in 0..<4 {
                h.encodeFrame(dirtyRects: [])
                h.run(untilUS: h.now + 16_000)
            }
            let formedBefore = h.host.stats.videoRegionsFormed
            Self.fillSolid(&h.frame, r: 200, g: 210, b: 220)
            h.encodeFrame()
            #expect(h.host.stats.videoRegionsFormed == formedBefore + 1, "Prefer Smooth Motion must bypass crisp gate")
            #expect(h.host.stats.crispTicksHeldLossless == 0)
        }
    }

    @Test func prePackFormationSendsZeroObsoleteDatagramsAndNeverStrandsOddEdgeTiles() {
        // 1. Even grid (512×512): both ineligible pre-Step-5 formation (Point 1) and CrispMotionGate
        //    byte-budget formation (Point 3) send 0 obsolete tile datagrams on the formation tick,
        //    and converge byte-exact using explicit dirtyRects: [] static drain ticks only.
        do {
            var faults = FaultConfig()
            faults.latencyMinUS = 25_000
            faults.latencyMaxUS = 25_000
            let h = Harness(width: 512, height: 512, faults: faults, video: true, fastLink: true)
            let full = [DirtyRect(x: 0, y: 0, width: 512, height: 512)]
            Self.fillSolid(&h.frame, r: 10, g: 20, b: 30)
            h.encodeFrame(dirtyRects: full)
            h.run(untilUS: h.now + 2_500_000)
            for _ in 0..<80 where h.host.hasPendingWork || h.link.pendingDatagramCount > 0 {
                h.encodeFrame(dirtyRects: [])
                h.run(untilUS: h.now + 33_000)
            }
            #expect(h.host.activeVideoRegionCount == 0 && h.canvasMatchesFrame())
            for _ in 0..<4 {
                h.encodeFrame(dirtyRects: [])
                h.run(untilUS: h.now + 16_000)
            }

            let dgramsBefore = h.host.stats.datagramsSent
            let tilesBefore = h.host.stats.tilesSent
            var rng = SplitMix64(seed: 9401)
            h.frame.fillRandom(&rng)
            h.encodeFrame(dirtyRects: full)
            #expect(h.host.activeVideoRegionCount == 1, "Point 1 must form video immediately")
            #expect(h.host.stats.datagramsSent == dgramsBefore && h.host.stats.tilesSent == tilesBefore,
                    "full-screen pre-pack formation must send 0 obsolete tile datagrams")
        }

        // 2. Odd grid (321×193: video covers 320×192, right/bottom 1-px edge tiles stay !inRegion):
        //    Point 3 (.sustainedBytes on 2-tick heavy noise) must ship ONLY the uncovered odd-edge
        //    tiles on the formation tick and converge byte-exact with explicit dirtyRects: [] ticks.
        do {
            var faults = FaultConfig()
            faults.latencyMinUS = 1_000
            faults.latencyMaxUS = 2_000
            let w = 1025, hPx = 1025 // 1,024×1,024 region (256 tiles) + 33 odd-edge tiles = 289 tiles
            let h = Harness(width: w, height: hPx, faults: faults, video: true, fastLink: true,
                            viewerQualityPolicy: (floor: 0, preferSharpness: true, preferSmoothness: false))
            let full = [DirtyRect(x: 0, y: 0, width: w, height: hPx)]
            Self.fillSolid(&h.frame, r: 15, g: 25, b: 35)
            h.encodeFrame(dirtyRects: full)
            h.run(untilUS: h.now + 200_000)
            #expect(h.host.stats.keyframesSent == 1 && h.canvasMatchesFrame())

            var rng = SplitMix64(seed: 9402)
            // Tick 1 (~4 MB random noise < 5.0 MB Sharpness budget): stays lossless (all 289 tiles sent).
            h.frame.fillRandom(&rng)
            h.encodeFrame(dirtyRects: full)
            h.run(untilUS: h.now + 16_000)
            #expect(h.host.activeVideoRegionCount == 0)

            // Tick 2 (~4 MB + ~4 MB >= 5.0 MB, churnTicks == 2): Point 3 forms video pre-pack and
            // sends ONLY the 33 uncovered odd-edge tiles (0 region-covered tile datagrams).
            let tilesBeforeForm = h.host.stats.tilesSent
            h.frame.fillRandom(&rng)
            h.encodeFrame(dirtyRects: full)
            let tilesOnFormTick = h.host.stats.tilesSent - tilesBeforeForm
            #expect(h.host.activeVideoRegionCount == 1, "2-tick > 5 MB burst must form video on tick 2")
            #expect(h.host.stats.crispFormBytes == 1)
            #expect(tilesOnFormTick == 33,
                    "formation tick must pack only the 33 uncovered odd-edge tiles (got \(tilesOnFormTick))")

            // Quiet past videoQuietUSLimit, then drain strictly with explicit dirtyRects: [] ticks.
            h.run(untilUS: h.now + 2_500_000)
            #expect(h.host.activeVideoRegionCount == 0)
            for _ in 0..<120 where h.host.hasPendingWork || h.link.pendingDatagramCount > 0 {
                h.encodeFrame(dirtyRects: [])
                h.run(untilUS: h.now + 33_000)
            }
            #expect(h.host.pendingRepaintTiles == 0)
            #expect(h.canvasMatchesFrame(), "odd-edge tiles and post-dissolve repaint must converge without full-scan")
        }
    }

    @Test func freshDamageDuringPendingRepaintCountsSaturatedDropsForBackpressure() {
        var faults = FaultConfig()
        faults.latencyMinUS = 5_000
        faults.latencyMaxUS = 5_000 // 10 ms LAN RTT: eligible for CrispMotionGate
        let w = 640, hPx = 640 // 100 tiles
        let h = Harness(width: w, height: hPx, faults: faults, video: true, fastLink: true)
        let full = [DirtyRect(x: 0, y: 0, width: w, height: hPx)]

        var rng = SplitMix64(seed: 9403)
        h.frame.fillRandom(&rng)
        h.encodeFrame(dirtyRects: full) // cold-start video
        h.run(untilUS: h.now + 500_000) // > 400 ms LAN cold-start quiet -> dissolves, 100 pendingRepaintTiles
        #expect(h.host.activeVideoRegionCount == 0)
        #expect(h.host.pendingRepaintTiles == 100)

        // Step past the 3-tick post-dissolve guard while constrained so pendingRepaintTiles stays > 0,
        // and fill both open datagram batch slots (openBatchCount == 2) without letting ACKs return yet.
        h.host.rateLimit = .capped(bytesPerSecond: 10_000_000) // >= 50 Mbps so CrispMotionGate stays eligible
        h.host.governor.clampToMeasuredDrain(bytesPerSecond: 400_000, nowUS: h.now)
        // Restore governorRate >= 6.25 MB/s via fastLink while constraining tokens via two un-ACKed batches:
        h.host.assumeFastLinkForTests()
        // Batch 0 and Batch 1 open within 2 ms (before 10 ms RTT ACK returns), leaving pendingRepaint > 0
        // by first scheduling one repaint tile after batch 1 opens.
        h.frame.fillRect(x: 0, y: 0, w: 384, h: 384, &rng)
        h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: 384, height: 384)]) // opens batch 0, drains repaint
        h.frame.fillRect(x: 64, y: 64, w: 384, h: 384, &rng)
        h.encodeFrame(dirtyRects: [DirtyRect(x: 64, y: 64, width: 384, height: 384)]) // opens batch 1
        h.host.ledger.scheduleRepaint(99)
        #expect(h.host.openBatchCount == 2 && h.host.pendingRepaintTiles > 0)

        // Two saturated capture ticks WITH explicit fresh damage while pendingRepaintTiles > 0:
        for _ in 0..<2 {
            h.run(untilUS: h.now + 1_000)
            h.frame.fillRect(x: 0, y: 0, w: 512, h: 512, &rng)
            h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 512)])
        }
        #expect(h.host.stats.batchesDropped >= 2)

        // Deliver ACKs so batch slots reopen, then feed the next fresh motion tick:
        // Point 2 (.backpressure) must form video BEFORE Step 6 VP8L encodes any tiles!
        h.run(untilUS: h.now + 20_000)
        #expect(h.host.openBatchCount == 0)
        let webpBefore = h.host.stats.webpProbes
        let tilesBefore = h.host.stats.tilesSent
        h.frame.fillRect(x: 0, y: 0, w: 512, h: 512, &rng)
        h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 512)])
        #expect(h.host.activeVideoRegionCount == 1, "2 saturated fresh-damage drops must trigger .backpressure video")
        #expect(h.host.stats.crispFormBackpressure == 1)
        #expect(h.host.stats.webpProbes == webpBefore && h.host.stats.tilesSent == tilesBefore,
                "Point 2 backpressure formation must skip Step 6 VP8L probes and send 0 tile datagrams")

        // Drain to exactness strictly via explicit dirtyRects: [] ticks.
        h.run(untilUS: h.now + 2_500_000)
        for _ in 0..<100 where h.host.hasPendingWork || h.link.pendingDatagramCount > 0 {
            h.encodeFrame(dirtyRects: [])
            h.run(untilUS: h.now + 33_000)
        }
        #expect(h.canvasMatchesFrame())
    }

    @Test func coldStartDissolveAndTransientDipStayCrispWithoutFastLinkOverride() {
        // Exercises a real non-`fastLink` HostEngine (`governor.autoRate = 2 MB/s`, `slowStart = true`)
        // on a 2 ms RTT LAN: after the 400 ms cold-start video dissolve calls `restoreForPostDissolve`
        // at ~2.7 MB/s (< 6.25 MB/s), `governor.slowStart` must stay `true` so discrete 36-tile UI
        // changes remain 100% lossless instead of deadlocking in Point 1 lossy video formation!
        var faults = FaultConfig()
        faults.latencyMinUS = 1_000
        faults.latencyMaxUS = 1_000
        let w = 512, hPx = 512
        let h = Harness(width: w, height: hPx, faults: faults, video: true, fastLink: false)
        let full = [DirtyRect(x: 0, y: 0, width: w, height: hPx)]

        var rng = SplitMix64(seed: 9501)
        h.frame.fillRandom(&rng)
        h.encodeFrame(dirtyRects: full) // cold-start video forms
        #expect(h.host.stats.videoRegionsFormed == 1)

        // Advance past 400 ms LAN cold-start quiet limit so the cold-start region dissolves,
        // then drain the post-dissolve repaint with explicit `dirtyRects: []` ticks.
        h.run(untilUS: h.now + 550_000)
        for _ in 0..<80 where h.host.hasPendingWork || h.link.pendingDatagramCount > 0 {
            h.encodeFrame(dirtyRects: [])
            h.run(untilUS: h.now + 20_000)
        }
        #expect(h.host.activeVideoRegionCount == 0 && h.canvasMatchesFrame())
        #expect(h.host.governor.slowStart,
                "governor must retain slowStart across calm LAN cold-start dissolve")

        // Step past reform delay, then apply a 36-tile (384×384) discrete UI switch:
        // CrispMotionGate must stay eligible and deliver it 100% losslessly (`0` video re-formations)!
        for _ in 0..<4 {
            h.encodeFrame(dirtyRects: [])
            h.run(untilUS: h.now + 16_000)
        }
        let formedAfterColdStart = h.host.stats.videoRegionsFormed
        Self.fillRectSolid(&h.frame, width: w, x: 0, y: 0, rw: 384, rh: 384, r: 44, g: 88, b: 172)
        h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: 384, height: 384)])
        h.run(untilUS: h.now + 20_000)
        for _ in 0..<10 where h.host.hasPendingWork || h.link.pendingDatagramCount > 0 {
            h.encodeFrame(dirtyRects: [])
            h.run(untilUS: h.now + 20_000)
        }
        #expect(h.host.stats.videoRegionsFormed == formedAfterColdStart,
                "discrete 36-tile LAN UI change after cold-start dissolve must stay 100% lossless")
        #expect(h.host.stats.crispTicksHeldLossless >= 1)
        #expect(h.canvasMatchesFrame())

        // Simulate an earlier transient cap/backoff that knocked `governor` out of slow start at 3.5 MB/s
        // (< 6.25 MB/s): after 10 s of healthy < 10 ms LAN operation, `encodeTick` re-arms `slowStart`
        // so CrispMotionGate recovers automatically instead of forming Point 1 video forever.
        h.host.governor.capForPostDissolve(
            linkBytesPerSecond: 3_500_000,
            floorBytesPerSecond: 3_500_000,
            burstUS: 50_000,
            nowUS: h.now
        )
        #expect(!h.host.governor.slowStart && h.host.governor.autoRate == 3_500_000)

        h.run(untilUS: h.now + SendGovernor.lanSlowStartRearmUS + 500_000)
        h.host.tick(nowUS: h.now)
        h.run(untilUS: h.now + 10_000)

        let formedBeforeRearmedSwitch = h.host.stats.videoRegionsFormed
        Self.fillRectSolid(&h.frame, width: w, x: 64, y: 64, rw: 384, rh: 384, r: 190, g: 120, b: 50)
        h.encodeFrame(dirtyRects: [DirtyRect(x: 64, y: 64, width: 384, height: 384)])
        h.run(untilUS: h.now + 20_000)
        for _ in 0..<10 where h.host.hasPendingWork || h.link.pendingDatagramCount > 0 {
            h.encodeFrame(dirtyRects: [])
            h.run(untilUS: h.now + 20_000)
        }
        #expect(h.host.governor.slowStart, "uncongested < 10 ms LAN must re-arm slowStart after 10 s")
        #expect(h.host.stats.videoRegionsFormed == formedBeforeRearmedSwitch,
                "re-armed LAN CrispMotionGate must keep 36-tile discrete UI switches lossless")
        #expect(h.canvasMatchesFrame())
    }
}
