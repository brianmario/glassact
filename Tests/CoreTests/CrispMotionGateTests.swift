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
}
