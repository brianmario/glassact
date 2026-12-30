import Foundation
import GlassActCodec
@testable import GlassActCore
@testable import GlassActGSCDecode
import GlassActGSCC
@testable import GlassActGSCVideo
import GlassActSync
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import Testing

@Suite struct GSCAdaptiveEffortPolicyTests {
    @Test func fastGPUStaysAtTierZeroWithThreePendingAndPostMotionRefine() {
        var policy = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 5120 * 2880)
        #expect(policy.floorTier == 0)
        #expect(policy.tier == 0)
        #expect(policy.maxPendingFrames == 3)
        #expect(policy.allowsPostMotionRefine)
        #expect(!policy.isComputeOverloaded)

        // M4 Pro 5K dense photographic & film-grain keyframes (171.5 ms..430 ms across 3,600 64×64 SBs)
        // and isolated 62 ms 100%-screen discrete page flips stay in Tier 0 permanently.
        policy.observeKey(milliseconds: 430.0, superblocks64: 3600, now: 0)
        #expect(policy.tier == 0)
        #expect(policy.maxPendingFrames == 3)
        #expect(policy.rateFlags(isKey: true, hasChangedMap: true, changedShare: 1.0) == 0)

        for step in 1...40 {
            let ms = step == 10 ? 62.0 : 14.3
            policy.observeInter(
                milliseconds: ms,
                codedShare: step == 10 ? 1.0 : 0.66,
                encodedAtTier: 0,
                now: Double(step) * 0.017
            )
            #expect(policy.tier == 0)
            #expect(policy.maxPendingFrames == 3)
            #expect(policy.allowsPostMotionRefine)
            #expect(!policy.isComputeOverloaded)
            #expect(policy.rateFlags(isKey: false, hasChangedMap: true, changedShare: 0.66) == 0)
        }
    }

    @Test func baseApple7SeedingClampsFloorTierByResolutionAndBlocksRecoveryBelowFloor() {
        // >= 1920×1080 on base Apple7 (e.g. 3682×2380 or 1920×1080) starts directly in Tier 2
        // with `maxPendingFrames == 2` while `interWorkMS < 45 ms` (overlapping GPU+tokenize with rANS).
        var hiRes = GSCAdaptiveEffortPolicy(isBaseApple7: true, pixels: 3682 * 2380)
        #expect(hiRes.floorTier == 2)
        #expect(hiRes.tier == 2)
        #expect(hiRes.maxPendingFrames == 2)
        #expect(hiRes.allowsPostMotionRefine)

        let exactHD = GSCAdaptiveEffortPolicy(isBaseApple7: true, pixels: 1920 * 1080)
        #expect(exactHD.floorTier == 2 && exactHD.tier == 2)

        // Even 20 ultra-fast full-screen wipes after 10 s must never drop base Apple7 >= 1080p below Tier 2.
        for i in 0..<20 {
            hiRes.observeInter(milliseconds: 5.0, codedShare: 1.0, encodedAtTier: 2, now: 10.0 + Double(i) * 0.05)
        }
        #expect(hiRes.tier == 2)
        #expect(hiRes.maxPendingFrames == 2)

        // Tier 2 keeps `maxPendingFrames == 2` across `50..80 ms` PIP video frames (`< 85 ms`
        // `tier2SinglePendingFrameMS`) so GPU+tokenize overlaps CPU rANS without serializing
        // subsequent scrolling to 1 slot, and clamps to `1` once `interWorkMS >= 85 ms`.
        var pipTier2 = GSCAdaptiveEffortPolicy(isBaseApple7: true, pixels: 2560 * 1440)
        pipTier2.observeInter(milliseconds: 55.0, codedShare: 0.25, encodedAtTier: 2, now: 1.0)
        pipTier2.observeInter(milliseconds: 78.0, codedShare: 0.25, encodedAtTier: 2, now: 1.08)
        #expect(pipTier2.maxPendingFrames == 2, "50..80 ms PIP frames must preserve 2-slot GPU/rANS overlap")

        var slowTier2 = GSCAdaptiveEffortPolicy(isBaseApple7: true, pixels: 2560 * 1440)
        slowTier2.observeInter(milliseconds: 90.0, codedShare: 0.50, encodedAtTier: 2, now: 1.0)
        #expect(slowTier2.maxPendingFrames == 1, "interWorkMS >= 85 ms clamps Tier-2 maxPendingFrames to 1")

        // < 1920×1080 on base Apple7 (e.g. 1440×900) starts in Tier 1, can step up to Tier 2,
        // and recovers at most back to floorTier == 1 (never Tier 0).
        var subHD = GSCAdaptiveEffortPolicy(isBaseApple7: true, pixels: 1440 * 900)
        #expect(subHD.floorTier == 1)
        #expect(subHD.tier == 1)
        #expect(subHD.maxPendingFrames == 2)
        #expect(subHD.allowsPostMotionRefine)

        subHD.observeInter(milliseconds: 125.0, codedShare: 0.90, encodedAtTier: 1, now: 1.0)
        #expect(subHD.tier == 2)
        #expect(subHD.maxPendingFrames == 2, "stepUp resets interWorkMS to 0 (< 45 ms) so 2-slot overlap stays active")
        #expect(subHD.allowsPostMotionRefine)

        for i in 0..<16 {
            subHD.observeInter(milliseconds: 8.0, codedShare: 0.95, encodedAtTier: subHD.tier, now: 8.0 + Double(i) * 0.05)
        }
        #expect(subHD.tier == 1, "sub-1080p base Apple7 must stop recovery at floorTier = 1")
        #expect(subHD.maxPendingFrames == 2)
    }

    @Test func stepUpHoldTimeProjectedFullRecoveryCrossRegionSeedAndOverloadLatch() {
        // 1. Keyframe step-ups on non-Apple7 GPUs
        var pKey1 = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 1840 * 1190)
        pKey1.observeKey(milliseconds: 190.0, superblocks64: 551, now: 0.5)
        #expect(pKey1.tier == 1 && pKey1.maxPendingFrames == 2)

        var p = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 3682 * 2380)
        // Three consecutive 40 ms inter frames -> Tier 1; three 58 ms frames -> Tier 2.
        p.observeInter(milliseconds: 40.0, codedShare: 0.50, encodedAtTier: 0, now: 1.0)
        p.observeInter(milliseconds: 40.0, codedShare: 0.50, encodedAtTier: 0, now: 1.05)
        #expect(p.tier == 0)
        p.observeInter(milliseconds: 40.0, codedShare: 0.50, encodedAtTier: 0, now: 1.10)
        #expect(p.tier == 1 && p.maxPendingFrames == 2)

        p.observeInter(milliseconds: 58.0, codedShare: 0.50, encodedAtTier: 1, now: 1.15)
        p.observeInter(milliseconds: 58.0, codedShare: 0.50, encodedAtTier: 1, now: 1.20)
        p.observeInter(milliseconds: 58.0, codedShare: 0.50, encodedAtTier: 1, now: 1.25)
        #expect(p.tier == 2 && p.maxPendingFrames == 2 && p.allowsPostMotionRefine)

        // Quiet < 20% UI ticks and partial 25% windows with projectedFullMS > 22 ms never step down Tier 2.
        for i in 0..<25 {
            p.observeInter(milliseconds: 2.0, codedShare: 0.04, encodedAtTier: 0, now: 7.0 + Double(i) * 0.05)
        }
        #expect(p.tier == 2)
        for i in 0..<12 {
            // 14 ms at 25% -> projectedFullMS = 56 ms > 22 ms
            p.observeInter(milliseconds: 14.0, codedShare: 0.25, encodedAtTier: 2, now: 8.5 + Double(i) * 0.05)
        }
        #expect(p.tier == 2)

        // Before 5 s hold expires, even fast full-screen frames hold Tier 2.
        var holdCheck = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 3682 * 2380)
        holdCheck.observeKey(milliseconds: 450.0, superblocks64: 2204, now: 1.0)
        #expect(holdCheck.tier == 2)
        for i in 0..<10 {
            holdCheck.observeInter(milliseconds: 10.0, codedShare: 1.0, encodedAtTier: 2, now: 2.0 + Double(i) * 0.2)
        }
        #expect(holdCheck.tier == 2)
        // After 5 s hold, 8 consecutive fast full-screen frames step 2 -> 1, then another 5 s + 8 frames step 1 -> 0.
        for i in 0..<8 {
            holdCheck.observeInter(milliseconds: 12.0, codedShare: 0.90, encodedAtTier: 2, now: 6.5 + Double(i) * 0.05)
        }
        #expect(holdCheck.tier == 1 && holdCheck.maxPendingFrames == 2)
        for i in 0..<8 {
            holdCheck.observeInter(milliseconds: 10.0, codedShare: 0.90, encodedAtTier: 1, now: 12.5 + Double(i) * 0.05)
        }
        #expect(holdCheck.tier == 0 && holdCheck.maxPendingFrames == 3)

        // 2. Compute overload latch & H2 2-frame immediate guard on `floorTier == 0`:
        //    a single 130 ms Tier-0 spike followed by fast 14 ms frames must NOT step a fast GPU
        //    into 4:2:0 Tier 1/2, whereas 2 consecutive >= 120 ms frames step to Tier 2 (and a
        //    single >= 240 ms emergency stall steps to Tier 2 immediately).
        var spike = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 3682 * 2380)
        spike.observeInter(milliseconds: 130.0, codedShare: 0.90, encodedAtTier: 0, now: 1.0)
        #expect(spike.tier == 0, "single 130 ms spike on floorTier == 0 must keep Tier 0 4:4:4")
        spike.observeInter(milliseconds: 14.0, codedShare: 0.90, encodedAtTier: 0, now: 1.05)
        spike.observeInter(milliseconds: 14.0, codedShare: 0.90, encodedAtTier: 0, now: 1.10)
        #expect(spike.tier == 0, "fast 14 ms frames after a single transient spike must not step up")

        var emergency1 = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 3682 * 2380)
        emergency1.observeInter(milliseconds: 185.0, codedShare: 0.90, encodedAtTier: 0, now: 1.0)
        #expect(emergency1.tier == 1, "single >= 180 ms emergency stall steps to Tier 1")
        var emergency2 = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 3682 * 2380)
        emergency2.observeInter(milliseconds: 245.0, codedShare: 0.90, encodedAtTier: 0, now: 1.0)
        #expect(emergency2.tier == 2, "single >= 240 ms emergency stall steps to Tier 2")

        // Recovery projection clamp (`max(0.50, clampedShare)`): 5 ms frames at 25% share project
        // to `5 / 0.50 = 10 ms <= 15 ms` and recover Tier 1 -> Tier 0 after the 5 s hold.
        for i in 0..<8 {
            emergency1.observeInter(milliseconds: 5.0, codedShare: 0.25, encodedAtTier: 1, now: 6.5 + Double(i) * 0.05)
        }
        #expect(emergency1.tier == 0, "fast 5 ms 25%-window updates must recover Tier 1 -> Tier 0")

        var ov = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 3682 * 2380)
        // Two consecutive 130 ms Tier-0 frames step up to Tier 2, resetting interWorkMS and NOT counting as Tier-2 overload frames.
        ov.observeInter(milliseconds: 130.0, codedShare: 0.90, encodedAtTier: 0, now: 0.95)
        #expect(ov.tier == 0)
        ov.observeInter(milliseconds: 130.0, codedShare: 0.90, encodedAtTier: 0, now: 1.0)
        #expect(ov.tier == 2 && !ov.isComputeOverloaded)

        // 3 slow Tier-2 frames + 1 < 85 ms frame resets streak without latching.
        for i in 0..<3 {
            ov.observeInter(milliseconds: 92.0, codedShare: 0.49, encodedAtTier: 2, now: 1.1 + Double(i) * 0.1)
        }
        #expect(!ov.isComputeOverloaded)
        ov.observeInter(milliseconds: 70.0, codedShare: 0.49, encodedAtTier: 2, now: 1.5)
        #expect(!ov.isComputeOverloaded)

        // 4 consecutive >= 85 ms Tier-2 frames (with interleaved 1% caret blinks ignored) latch overload.
        for i in 0..<4 {
            ov.observeInter(milliseconds: 96.0, codedShare: 0.49, encodedAtTier: 2, now: 2.0 + Double(i) * 0.2)
            ov.observeInter(milliseconds: 3.0, codedShare: 0.01, encodedAtTier: 0, now: 2.05 + Double(i) * 0.2)
            if i < 3 {
                #expect(!ov.isComputeOverloaded)
            }
        }
        #expect(ov.isComputeOverloaded)

        // Cross-region seeding inherits tier by pixel ratio and clears `isComputeOverloaded`.
        var sameRes = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 3682 * 2380)
        sameRes.seed(from: ov, previousPixels: 3682 * 2380, newPixels: 3682 * 2380, now: 5.0)
        #expect(sameRes.tier == 2 && !sameRes.isComputeOverloaded)

        var quarterRes = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 1840 * 1190)
        quarterRes.seed(from: ov, previousPixels: 3682 * 2380, newPixels: 1840 * 1190, now: 5.0)
        #expect(quarterRes.tier == 1 && !quarterRes.isComputeOverloaded)

        var tinyRes = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 640 * 480)
        tinyRes.seed(from: ov, previousPixels: 3682 * 2380, newPixels: 640 * 480, now: 5.0)
        #expect(tinyRes.tier == 0 && !tinyRes.isComputeOverloaded)
    }

    @Test func smallPartialUIUnderEightPercentPreservesFull444AndMinQ8() {
        let fastMask = UInt32(GGSC_RATE_FLAG_CLAMP_CHROMA_420 | GGSC_RATE_FLAG_EFFORT_FAST)
        let fastestMask = fastMask | UInt32(GGSC_RATE_FLAG_EFFORT_FASTEST)

        // 3682×2380 -> 58×38 = 2,204 64×64 SBs. 8% of 2,204 = 176.32 SBs (176 -> 7.985%, 177 -> 8.031%).
        let q = DispatchQueue(label: "test.gsc.partial444")
        for tier in [1, 2] {
            let expectedDenseMask = tier == 2 ? fastestMask : fastMask
            let enc = GSCRegionEncoder(callbackQueue: q)
            enc.fixedEffortTier = tier

            let keyDec = enc.simulateFrameDecisionForTesting(
                width: 3682, height: 2380, forceKey: true, coded64: 2204,
                timeUS: 10_000, complexity: 1.0, wroteBytes: 120_000
            )
            #expect((keyDec.rateFlags & expectedDenseMask) == expectedDenseMask,
                    "Tier \(tier) keyframe must engage Sub420 + fast effort flags")

            // 7.985% partial UI update (176 / 2204 SBs < 8%) on uncapped link: full 4:4:4 + Tier 0 search!
            let uiSmall = enc.simulateFrameDecisionForTesting(
                width: 3682, height: 2380, forceKey: false, coded64: 176,
                timeUS: 40_000, wroteBytes: 12_000
            )
            #expect((uiSmall.rateFlags & fastestMask) == 0,
                    "Tier \(tier) < 8% partial UI update must keep full 4:4:4 (flags=\(uiSmall.rateFlags))")

            // 1-SB caret update: full 4:4:4 and minQ = 8!
            let caret = enc.simulateFrameDecisionForTesting(
                width: 3682, height: 2380, forceKey: false, coded64: 1,
                timeUS: 70_000, wroteBytes: 250
            )
            #expect(caret.q == 8)
            #expect((caret.rateFlags & fastestMask) == 0)

            // 8.031% inter update (177 / 2204 SBs >= 8%): clamps to Sub420 + active fast tier!
            let aboveThreshold = enc.simulateFrameDecisionForTesting(
                width: 3682, height: 2380, forceKey: false, coded64: 177,
                timeUS: 100_000, wroteBytes: 18_000
            )
            #expect((aboveThreshold.rateFlags & expectedDenseMask) == expectedDenseMask,
                    "Tier \(tier) >= 8% update must clamp Sub420 + fast effort")
        }

        // Post-motion refine gating: both Tier 1 and Tier 2 arm on Sub420-clamped keyframes and
        // motion frames, and heal in full 4:4:4 (`CLAMP_CHROMA_420` cleared while retaining
        // `EFFORT_FAST` / `EFFORT_FASTEST` so slow GPUs never stall on a Tier-0 search, and
        // without re-arming a second refine pass) once still!
        let clamp420Mask = UInt32(GGSC_RATE_FLAG_CLAMP_CHROMA_420)
        let effortFastOnly = UInt32(GGSC_RATE_FLAG_EFFORT_FAST)
        let effortFastestOnly = UInt32(GGSC_RATE_FLAG_EFFORT_FAST | GGSC_RATE_FLAG_EFFORT_FASTEST)

        let encT1 = GSCRegionEncoder(callbackQueue: q)
        encT1.fixedEffortTier = 1
        _ = encT1.simulateFrameDecisionForTesting(
            width: 3682, height: 2380, forceKey: true, coded64: 2204,
            timeUS: 10_000, complexity: 1.2, wroteBytes: 140_000
        )
        #expect(encT1.needsPostMotionRefine, "Sub420-clamped Tier 1 keyframe must arm post-motion 4:4:4 refine")
        let motionT1 = encT1.simulateFrameDecisionForTesting(
            width: 3682, height: 2380, forceKey: false, coded64: 1500,
            timeUS: 50_000, wroteBytes: 85_000
        )
        #expect(motionT1.q >= GSCRegionEncoder.postMotionRefineMinQ)
        #expect(encT1.needsPostMotionRefine)
        let refineT1 = encT1.simulateFrameDecisionForTesting(
            width: 3682, height: 2380, forceKey: false, coded64: 0,
            timeUS: 50_000 + GSCRegionEncoder.postMotionRefineDelayUS + 10_000,
            wroteBytes: 25_000
        )
        #expect(refineT1.isRefinePass)
        #expect((refineT1.rateFlags & clamp420Mask) == 0, "Tier 1 post-motion refine must heal in full 4:4:4")
        #expect((refineT1.rateFlags & effortFastestOnly) == effortFastOnly,
                "Tier 1 post-motion refine must retain EFFORT_FAST search flags")
        #expect(!encT1.needsPostMotionRefine, "Tier 1 fast 4:4:4 refine must not re-arm needsPostMotionRefine")

        let encT2 = GSCRegionEncoder(callbackQueue: q)
        encT2.fixedEffortTier = 2
        _ = encT2.simulateFrameDecisionForTesting(
            width: 3682, height: 2380, forceKey: true, coded64: 2204,
            timeUS: 10_000, complexity: 1.2, wroteBytes: 140_000
        )
        #expect(encT2.needsPostMotionRefine, "Sub420-clamped Tier 2 keyframe must arm post-motion 4:4:4 refine")
        let motionT2 = encT2.simulateFrameDecisionForTesting(
            width: 3682, height: 2380, forceKey: false, coded64: 1500,
            timeUS: 50_000, wroteBytes: 85_000
        )
        #expect(motionT2.q >= GSCRegionEncoder.postMotionRefineMinQ)
        #expect(encT2.needsPostMotionRefine, "Tier 2 must arm one-shot 180 ms 4:4:4 post-motion refine")
        let refineT2 = encT2.simulateFrameDecisionForTesting(
            width: 3682, height: 2380, forceKey: false, coded64: 0,
            timeUS: 50_000 + GSCRegionEncoder.postMotionRefineDelayUS + 10_000,
            wroteBytes: 25_000
        )
        #expect(refineT2.isRefinePass)
        #expect((refineT2.rateFlags & clamp420Mask) == 0,
                "Tier 2 post-motion refine must clear CLAMP_CHROMA_420 to heal in full 4:4:4")
        #expect((refineT2.rateFlags & effortFastestOnly) == effortFastestOnly,
                "Tier 2 post-motion refine must keep EFFORT_FAST | EFFORT_FASTEST")
        #expect(!encT2.needsPostMotionRefine)
    }

    @Test func crossDissolveSeedPreservesHoldTimerRecoversAcrossShortBurstsAndTightensJND() {
        let px = 3528 * 2142
        var burst1 = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: px)
        // Two consecutive 125 ms transient background spikes at t = 0.95..1.0 step to Tier 2 (`!isSustainedStepUp`).
        burst1.observeInter(milliseconds: 125.0, codedShare: 0.90, encodedAtTier: 0, now: 0.95)
        #expect(burst1.tier == 0)
        burst1.observeInter(milliseconds: 125.0, codedShare: 0.90, encodedAtTier: 0, now: 1.0)
        #expect(burst1.tier == 2 && !burst1.isSustainedStepUp)

        // Short 2 s bursts dissolving and re-forming every 2.5 s (each < 5 s recoverHoldSeconds!):
        // because `seed` preserves `lastStepUpTime` and same-resolution `fastStreak`, 4 fast frames
        // at t = 6.2..6.35 plus 4 fast frames after a dissolve at t = 8.5 recover Tier 2 -> Tier 1!
        var burst2 = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: px)
        burst2.seed(from: burst1, previousPixels: px, newPixels: px, now: 3.5)
        #expect(burst2.tier == 2)
        for i in 0..<4 {
            burst2.observeInter(milliseconds: 12.0, codedShare: 0.90, encodedAtTier: 2, now: 6.2 + Double(i) * 0.05)
        }
        #expect(burst2.tier == 2, "4/8 fast frames after 5 s hold has not completed streak yet")

        var burst3 = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: px)
        burst3.seed(from: burst2, previousPixels: px, newPixels: px, now: 8.5)
        #expect(burst3.tier == 2)
        for i in 0..<4 {
            burst3.observeInter(milliseconds: 12.0, codedShare: 0.90, encodedAtTier: 2, now: 8.6 + Double(i) * 0.05)
        }
        #expect(burst3.tier == 1, "preserved lastStepUpTime + fastStreak across short dissolves must recover 2 -> 1")

        // M5 idle decay: `seed()` caps decay to at most 1 tier per formation (`2 -> 1` even after 31.5 s
        // idle, then `1 -> 0` on a subsequent formation >= 15 s later), while sustained slow-inter
        // step-ups (`isSustainedStepUp == true`) hold for `60 s` (`sustainedIdleDecaySeconds`), and
        // base Apple7 (`floorTier == 2`) never decays below its hardware floor!
        var idleAfter16 = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: px)
        idleAfter16.seed(from: burst1, previousPixels: px, newPixels: px, now: 17.5)
        #expect(idleAfter16.tier == 1)

        var idleAfter31 = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: px)
        idleAfter31.seed(from: burst1, previousPixels: px, newPixels: px, now: 32.5)
        #expect(idleAfter31.tier == 1, "single formation must decay by at most 1 tier (2 -> 1)")
        var secondIdle = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: px)
        secondIdle.seed(from: idleAfter31, previousPixels: px, newPixels: px, now: 48.0)
        #expect(secondIdle.tier == 0, "second formation after another >= 15 s idle decays 1 -> 0")

        var sustainedSlow = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: px)
        for i in 0..<3 {
            sustainedSlow.observeInter(milliseconds: 42.0, codedShare: 0.80, encodedAtTier: 0, now: 1.0 + Double(i) * 0.05)
        }
        for i in 0..<3 {
            sustainedSlow.observeInter(milliseconds: 58.0, codedShare: 0.80, encodedAtTier: 1, now: 1.2 + Double(i) * 0.05)
        }
        #expect(sustainedSlow.tier == 2 && sustainedSlow.isSustainedStepUp)
        var sustainedAt45 = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: px)
        sustainedAt45.seed(from: sustainedSlow, previousPixels: px, newPixels: px, now: 46.0)
        #expect(sustainedAt45.tier == 2, "sustained slow GPU must not decay before 60 s idle")
        var sustainedAt65 = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: px)
        sustainedAt65.seed(from: sustainedSlow, previousPixels: px, newPixels: px, now: 66.0)
        #expect(sustainedAt65.tier == 1, "sustained slow GPU decays at most 1 tier after >= 60 s idle")

        var apple7Hi = GSCAdaptiveEffortPolicy(isBaseApple7: true, pixels: px)
        apple7Hi.observeInter(milliseconds: 60.0, codedShare: 0.80, encodedAtTier: 2, now: 1.0)
        var apple7AfterIdle = GSCAdaptiveEffortPolicy(isBaseApple7: true, pixels: px)
        apple7AfterIdle.seed(from: apple7Hi, previousPixels: px, newPixels: px, now: 45.0)
        #expect(apple7AfterIdle.tier == 2, "base Apple7 floorTier = 2 must never decay below Tier 2")

        // Tightened perceptual JND threshold (`24`): `25..48` colored-text 4:2:0 fringe now lands in Tier 1!
        #expect(TileLedger.perceptualJNDScore == 24)
        #expect(TileLedger.repaintPriority(forPerceptualScore: 0) == TileLedger.priorityOverlayExact)
        #expect(TileLedger.repaintPriority(forPerceptualScore: 24) == TileLedger.priorityTransparent)
        #expect(TileLedger.repaintPriority(forPerceptualScore: 25) == TileLedger.priorityTier1Mild)
        #expect(TileLedger.repaintPriority(forPerceptualScore: 48) == TileLedger.priorityTier1Mild)
        #expect(TileLedger.repaintPriority(forPerceptualScore: 49) == TileLedger.priorityTier1Mid)
        #expect(TileLedger.repaintPriority(forPerceptualScore: 96) == TileLedger.priorityTier1Mid)
        #expect(TileLedger.repaintPriority(forPerceptualScore: 97) == TileLedger.priorityDefault)
    }

    @Test func subHalfScreenLowFPSMotionEngagesMotionBitrateAndMinQInSlowTiers() {
        // Reproduces 2816×1536 video window inside 3682×2380 (1,088 / 2,204 SBs = 49.36% < 50%)
        // encoded at 200 ms frame spacing (5 fps): Tier >= 1 must clamp motion-churn decay to <= 50 ms
        // and immediately use `motionAimedBitrate` + `continuousMotionMinQ` (24 Balanced / 22 Prefer Sharpness)
        // instead of bloating to `steadyAimedBitrate` (25.2 Mbps) and `minQ = 8`.
        let q = DispatchQueue(label: "test.gsc.sub50.lowfps")
        let width = 3682, height = 2380
        let subHalfCoded = 1088 // 49.36% of 2,204
        let expectedMotionAimed = GSCRegionEncoder.continuousMotionBaseBitrate(width: width, height: height)
            * GSCRegionEncoder.highLinkTargetPercent / 100
        let expectedSharpMotionAimed = GSCRegionEncoder.continuousMotionBaseBitrate(
            width: width, height: height, preferSharpness: true
        ) * GSCRegionEncoder.highLinkTargetPercent / 100

        let enc = GSCRegionEncoder(callbackQueue: q)
        enc.fixedEffortTier = 2
        _ = enc.simulateFrameDecisionForTesting(
            width: width, height: height, forceKey: true, coded64: 2204,
            timeUS: 10_000, complexity: 1.1, wroteBytes: 120_000
        )

        var tUS: UInt64 = 210_000
        for _ in 0..<8 {
            let dec = enc.simulateFrameDecisionForTesting(
                width: width, height: height, forceKey: false, coded64: subHalfCoded,
                timeUS: tUS, wroteBytes: 40_000
            )
            #expect(dec.aimedBps == expectedMotionAimed,
                    "49.4% low-FPS motion must target motionAimedBitrate (\(expectedMotionAimed)), got \(dec.aimedBps)")
            #expect(dec.q >= GSCRegionEncoder.continuousMotionMinQ,
                    "49.4% low-FPS Balanced motion must clamp >= continuousMotionMinQ (24), got \(dec.q)")
            tUS += 200_000 // 200 ms spacing (5 fps)
        }

        // Interleaved 1-SB caret tick still preserves `minQ = 8` and `steadyAimedBitrate`.
        let caret = enc.simulateFrameDecisionForTesting(
            width: width, height: height, forceKey: false, coded64: 1,
            timeUS: tUS, wroteBytes: 220
        )
        #expect(caret.q == 8)

        // Under Prefer Sharpness, 49.4% (< 50%) low-FPS motion clamps at `sharpContinuousMotionMinQ = 22`.
        enc.setPreferSharpness(true)
        enc.setMaxFrameQP(28)
        tUS += 200_000
        let sharpDec = enc.simulateFrameDecisionForTesting(
            width: width, height: height, forceKey: false, coded64: subHalfCoded,
            timeUS: tUS, wroteBytes: 45_000
        )
        #expect(sharpDec.aimedBps == expectedSharpMotionAimed)
        #expect(sharpDec.q >= GSCRegionEncoder.sharpContinuousMotionMinQ,
                "Prefer Sharpness 49.4% low-FPS motion must clamp >= 22, got \(sharpDec.q)")

        // Even a 26% (< 30%) window at 220 ms spacing sustains `motionChurnScreens >= 2.5` in Tier >= 1
        // because `dtMotionUS` is clamped to <= 50 ms when `changedFrac >= 0.20` (whereas Tier 0 at
        // 220 ms spacing decays `40%` frames to an asymptote of `0.40 / (1 - exp(-220/350)) = 0.86 < 2.5`).
        let encTier0 = GSCRegionEncoder(callbackQueue: q)
        encTier0.fixedEffortTier = 0
        let encTier1 = GSCRegionEncoder(callbackQueue: q)
        encTier1.fixedEffortTier = 1
        for e in [encTier0, encTier1] {
            _ = e.simulateFrameDecisionForTesting(
                width: width, height: height, forceKey: true, coded64: 2204,
                timeUS: 10_000, complexity: 1.0, wroteBytes: 100_000
            )
        }
        var t26: UInt64 = 230_000
        let coded40 = 882 // 40.02%
        let coded26 = 574 // 26.04% (< 30%, >= 20%)
        for _ in 0..<15 {
            for e in [encTier0, encTier1] {
                _ = e.simulateFrameDecisionForTesting(
                    width: width, height: height, forceKey: false, coded64: coded40,
                    timeUS: t26, wroteBytes: 35_000
                )
            }
            t26 += 220_000
        }
        let tier0At220ms = encTier0.simulateFrameDecisionForTesting(
            width: width, height: height, forceKey: false, coded64: coded26,
            timeUS: t26, wroteBytes: 25_000
        )
        let tier1At220ms = encTier1.simulateFrameDecisionForTesting(
            width: width, height: height, forceKey: false, coded64: coded26,
            timeUS: t26, wroteBytes: 25_000
        )
        #expect(tier0At220ms.aimedBps > expectedMotionAimed,
                "Tier 0 keeps steadyAimedBitrate when 220 ms frame spacing decays churn below 2.5")
        #expect(tier1At220ms.aimedBps == expectedMotionAimed,
                "Tier 1 dtMotionUS <= 50 ms clamp must sustain continuous motion across 220 ms frame gaps")
        #expect(tier1At220ms.q >= GSCRegionEncoder.continuousMotionMinQ)
    }

    @Test func hostEngineHitlesslyStepsDownOverloadedGSC4ToAV1HEVCAndTandem() {
        final class ControllableGSCEncoder: VideoRegionEncoder {
            var codecID: UInt8 { VideoCodec.gsc4 }
            var overloaded = false
            var isComputeOverloaded: Bool { overloaded }
            var adaptiveEffortTier: Int { 2 }
            var maxPendingFrames: Int { 1 }
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var sentCfg = false

            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                self.onFrame = onFrame
                sentCfg = false
                return true
            }

            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                let first = !sentCfg
                let cfg: [UInt8]? = first ? GSCRegionEncoder.makeConfig() : nil
                sentCfg = true
                onFrame?([0x47, 0x53, 0x43, 0x34], first || forceSync, cfg)
            }

            func stop() { onFrame = nil }
        }

        final class StubCodecEncoder: VideoRegionEncoder {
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
                let first = !sentCfg
                let cfg: [UInt8]? = first ? [1, 2, 3, 4] : nil
                sentCfg = true
                onFrame?([codecID, 0xAA], first || forceSync, cfg)
            }

            func stop() { onFrame = nil }
        }

        final class RecordingTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1452 }
            var videoBacklogBytes: Int { 0 }
            var sentControl: [Data] = []
            var sentVideo: [Data] = []
            func sendControl(_ data: Data) { sentControl.append(data) }
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) { sentVideo.append(data) }
        }

        func makeNoiseFrame(seed: UInt64, width: Int, height: Int) -> [UInt8] {
            var rng = SplitMix64(seed: seed)
            var frame = [UInt8](repeating: 255, count: width * height * 4)
            for i in 0..<(width * height) {
                let v = rng.next()
                frame[i * 4] = UInt8(truncatingIfNeeded: v)
                frame[i * 4 + 1] = UInt8(truncatingIfNeeded: v >> 8)
                frame[i * 4 + 2] = UInt8(truncatingIfNeeded: v >> 16)
            }
            return frame
        }

        // 1. Single-region hitless live step-down: GSC4 -> AV1 (zero VIDEO_STOP, zero repaint debt),
        //    verified end-to-end across HostEngine + ViewerEngine!
        final class StubCodecDecoder: VideoRegionDecoder {
            private var width = 0
            private var height = 0
            private var pixels: [UInt8] = []
            func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
                self.width = width
                self.height = height
                pixels = [UInt8](repeating: 255, count: width * height * 4)
                return !config.isEmpty
            }
            @discardableResult
            func decode(_ data: [UInt8], sync: Bool,
                        onPixels: (UnsafeRawBufferPointer, Int) -> Void) -> Bool {
                guard !data.isEmpty else { return false }
                pixels.withUnsafeBytes { onPixels($0, width * 4) }
                return true
            }
            func stop() {}
        }

        let link = InProcLink()
        var observedVideoChunks: [Data] = []
        var activeGSC: ControllableGSCEncoder?
        var gscStarts = 0
        var av1Starts = 0
        var codecChanges: [UInt8?] = []
        let host = HostEngine(
            width: 512, height: 320, transport: link.a,
            videoEncoderFactory: { codec in
                switch codec {
                case VideoCodec.gsc4:
                    gscStarts += 1
                    let e = ControllableGSCEncoder()
                    activeGSC = e
                    return e
                case VideoCodec.av1, VideoCodec.hevc:
                    if codec == VideoCodec.av1 { av1Starts += 1 }
                    return StubCodecEncoder(codecID: codec)
                default:
                    return nil
                }
            },
            videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true,
            colorMode: .sRGB8
        )
        host.crispLANMotionGating = false
        host.onVideoCodecChanged = { codecChanges.append($0) }

        let viewerCaps = WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC
        let viewer = ViewerEngine(
            transport: link.b,
            videoDecoders: ViewerVideoDecoders(caps: viewerCaps) { _ in StubCodecDecoder() }
        )
        link.a.onControl = { data in host.handleControl(data, nowUS: link.nowUS) }
        link.b.onControl = { data in viewer.handleControl(data, nowUS: link.nowUS) }
        link.b.onDatagram = { data in viewer.handleDatagram(data, nowUS: link.nowUS) }
        link.b.onVideo = { data in
            observedVideoChunks.append(data)
            viewer.handleVideo(data, nowUS: link.nowUS)
        }

        host.start(nowUS: 0)
        link.advance(toUS: 10_000)
        #expect(host.state == .running && viewer.state == .running)

        let f0 = makeNoiseFrame(seed: 101, width: 512, height: 320)
        f0.withUnsafeBytes {
            host.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 10_000, nowUS: 10_000)
        }
        link.advance(toUS: 20_000)
        #expect(host.activeVideoCodec == VideoCodec.gsc4)
        #expect(host.activeVideoEffortTier == 2)
        #expect(gscStarts == 1 && av1Starts == 0)
        #expect(viewer.stats.videoStarts == 1)

        // Latch overload on the active GSC4 encoder and deliver the next motion frame:
        // HostEngine must deliver the GSC4 frame AND immediately step regionSlots[0] down to AV1 in place!
        activeGSC?.overloaded = true
        let f1 = makeNoiseFrame(seed: 202, width: 512, height: 320)
        f1.withUnsafeBytes {
            host.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 26_667, nowUS: 26_667)
        }
        link.advance(toUS: 40_000)

        #expect(host.activeVideoCodec == VideoCodec.av1, "overloaded GSC4 must step down live to AV1")
        #expect(host.gsc4UnavailableForCurrentGrid)
        #expect(host.allowedVideoCodecs == [VideoCodec.av1, VideoCodec.hevc])
        #expect(host.stats.videoCodecStepDowns == 1)
        #expect(host.stats.videoRegionsDissolved == 0, "hitless live step-down must not dissolve or repaint")
        #expect(host.pendingRepaintTiles == 0)
        #expect(av1Starts == 1)
        #expect(codecChanges == [VideoCodec.gsc4, VideoCodec.av1])
        #expect(viewer.stats.videoStarts == 2)
        #expect(viewer.stats.videoDecodeFailures == 0)

        // Parse video wire stream: verify gen 1 VIDEO_START(gsc4) -> gen 2 VIDEO_START(av1) with zero VIDEO_STOP!
        var videoDeframer = VideoDeframer()
        for chunk in observedVideoChunks { videoDeframer.append(chunk) }
        var startsSeen: [(gen: UInt32, codec: UInt8)] = []
        var stopsSeen = 0
        while case let .message(msg) = videoDeframer.next() {
            switch msg {
            case let .start(_, gen, _, _, _, _, codec, _):
                startsSeen.append((gen, codec))
            case .stop:
                stopsSeen += 1
            default:
                break
            }
        }
        #expect(startsSeen.count == 2)
        #expect(startsSeen.first?.codec == VideoCodec.gsc4 && startsSeen.last?.codec == VideoCodec.av1)
        #expect((startsSeen.last?.gen ?? 0) > (startsSeen.first?.gen ?? 0))
        #expect(stopsSeen == 0, "live step-down must replace overlay generation without VIDEO_STOP")

        // 1 Hz ticks never re-upgrade back to GSC4, and dissolving + re-forming starts directly on AV1.
        link.advance(toUS: 1_200_000)
        host.tick(nowUS: 1_200_000)
        #expect(host.activeVideoCodec == VideoCodec.av1)
        #expect(gscStarts == 1)

        link.advance(toUS: 1_400_000)
        host.dissolveRegion(nowUS: 1_400_000)
        link.advance(toUS: 1_450_000)
        for step in 0..<6 {
            let fn = makeNoiseFrame(seed: UInt64(300 + step), width: 512, height: 320)
            let t = UInt64(1_500_000 + step * 16_667)
            link.advance(toUS: t)
            fn.withUnsafeBytes {
                host.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: t, nowUS: t)
            }
            link.advance(toUS: t + 5_000)
            viewer.tick(nowUS: link.nowUS)
            host.tick(nowUS: link.nowUS)
        }
        #expect(host.activeVideoCodec == VideoCodec.av1)
        #expect(gscStarts == 1, "subsequent regions on the same grid before 60 s cooldown must skip GSC4 directly")

        // M2 cooldown: at t = 30 s (< 60 s), re-forming still skips GSC4; while AV1 is active at t = 65 s,
        // `upgradeRegionCodec` does not disrupt the live stream; once dissolved and re-formed at t = 66 s
        // (>= stepDownAtUS + 60 s), `formRegion` retries GSC4!
        link.advance(toUS: 30_000_000)
        host.dissolveRegion(nowUS: 30_000_000)
        for step in 0..<4 {
            let fn = makeNoiseFrame(seed: UInt64(400 + step), width: 512, height: 320)
            let t = UInt64(30_100_000 + step * 16_667)
            link.advance(toUS: t)
            fn.withUnsafeBytes {
                host.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: t, nowUS: t)
            }
            link.advance(toUS: t + 5_000)
            viewer.tick(nowUS: link.nowUS)
        }
        #expect(host.activeVideoCodec == VideoCodec.av1 && gscStarts == 1)

        link.advance(toUS: 64_900_000)
        let fKeepAlive = makeNoiseFrame(seed: 450, width: 512, height: 320)
        fKeepAlive.withUnsafeBytes {
            host.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 64_900_000, nowUS: 64_900_000)
        }
        link.advance(toUS: 65_000_000)
        host.tick(nowUS: 65_000_000)
        #expect(host.activeVideoCodec == VideoCodec.av1 && gscStarts == 1,
                "live fallback region must not be disrupted mid-stream when 60 s cooldown expires")

        link.advance(toUS: 65_500_000)
        host.dissolveRegion(nowUS: 65_500_000)
        for step in 0..<4 {
            let fn = makeNoiseFrame(seed: UInt64(500 + step), width: 512, height: 320)
            let t = UInt64(66_000_000 + step * 16_667)
            link.advance(toUS: t)
            fn.withUnsafeBytes {
                host.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: t, nowUS: t)
            }
            link.advance(toUS: t + 5_000)
            viewer.tick(nowUS: link.nowUS)
        }
        #expect(host.activeVideoCodec == VideoCodec.gsc4 && gscStarts == 2,
                "new region formed after 60 s cooldown must retry GSC4")
        #expect(!host.gsc4UnavailableForCurrentGrid && host.gsc4StepDownAtUS == 0)

        // 2. When GSC4 is the ONLY negotiated codec, overload keeps GSC4 alive rather than killing video.
        let soloTransport = RecordingTransport()
        var soloGSC: ControllableGSCEncoder?
        let soloHost = HostEngine(
            width: 512, height: 320, transport: soloTransport,
            videoEncoderFactory: { codec in
                guard codec == VideoCodec.gsc4 else { return nil }
                let e = ControllableGSCEncoder()
                soloGSC = e
                return e
            },
            videoCodecPreference: [VideoCodec.gsc4],
            colorMode: .sRGB8
        )
        soloHost.crispLANMotionGating = false
        soloHost.start(nowUS: 1_000)
        soloHost.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current, caps: WireCaps.videoGSC4,
                geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 2_000
        )
        f0.withUnsafeBytes {
            soloHost.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 10_000, nowUS: 10_000)
        }
        soloGSC?.overloaded = true
        f1.withUnsafeBytes {
            soloHost.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 26_667, nowUS: 26_667)
        }
        #expect(soloHost.activeVideoCodec == VideoCodec.gsc4)
        #expect(!soloHost.gsc4UnavailableForCurrentGrid)
        #expect(soloHost.stats.videoCodecStepDowns == 0)

        // 3. On 120 Hz + videoMultiRegion, stepping down overloaded GSC4 unlocks 2-region spatial tandem!
        let tandemTransport = RecordingTransport()
        var tandemGSC: ControllableGSCEncoder?
        let tandemHost = HostEngine(
            width: 512, height: 320, transport: tandemTransport,
            videoEncoderFactory: { codec in
                if codec == VideoCodec.gsc4 {
                    let e = ControllableGSCEncoder()
                    tandemGSC = e
                    return e
                }
                return StubCodecEncoder(codecID: codec)
            },
            videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true,
            colorMode: .sRGB8
        )
        tandemHost.extraHelloCaps |= WireCaps.highRefresh
        tandemHost.tandemMinPixels = 0
        tandemHost.crispLANMotionGating = false
        tandemHost.assumeFastLinkForTests()
        tandemHost.start(nowUS: 1_000)
        tandemHost.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.highRefresh | WireCaps.videoMultiRegion
                    | WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC,
                geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 2_000
        )
        f0.withUnsafeBytes {
            tandemHost.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 10_000, nowUS: 10_000)
        }
        #expect(tandemHost.activeVideoRegionCount == 1 && tandemHost.activeVideoCodec == VideoCodec.gsc4)
        tandemGSC?.overloaded = true
        f1.withUnsafeBytes {
            tandemHost.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 18_333, nowUS: 18_333)
        }
        #expect(tandemHost.isVideoTandem && tandemHost.activeVideoRegionCount == 2,
                "stepping down overloaded GSC4 on 120 Hz multi-region session must unlock 2-region tandem")
        #expect(tandemHost.stats.videoCodecStepDowns == 1)
    }

    @Test func postMotionRefineCapsQuantizerForFull444At5KAndSkipsWastedSub6MbitEffortRefines() {
        let q = DispatchQueue(label: "test.gsc.h3.l1")
        let clamp420 = UInt32(GGSC_RATE_FLAG_CLAMP_CHROMA_420)

        // 1. H3: 5K (5120×2880 = 3,600 SBs) uncapped high-churn motion reaching q >= 41 must still
        //    cap the post-motion refine pass at q <= 35 (`postMotionRefine444MaxQ < 36`) so the
        //    refine pass runs in full 4:4:4 (`CLAMP_CHROMA_420 == 0`) instead of settling in 4:2:0!
        let enc5K = GSCRegionEncoder(callbackQueue: q)
        _ = enc5K.simulateFrameDecisionForTesting(
            width: 5120, height: 2880, forceKey: true, coded64: 3600,
            timeUS: 10_000, complexity: 1.5, wroteBytes: 450_000
        )
        var tUS: UInt64 = 26_667
        var lastMotionQ = 0
        for _ in 0..<8 {
            let dec = enc5K.simulateFrameDecisionForTesting(
                width: 5120, height: 2880, forceKey: false, coded64: 3600,
                timeUS: tUS, wroteBytes: 380_000
            )
            lastMotionQ = dec.q
            tUS += 16_667
        }
        #expect(lastMotionQ >= 41, "5K high-churn motion must reach q >= 41 (got \(lastMotionQ))")
        #expect(enc5K.needsPostMotionRefine)

        let refine5K = enc5K.simulateFrameDecisionForTesting(
            width: 5120, height: 2880, forceKey: false, coded64: 0,
            timeUS: tUS + GSCRegionEncoder.postMotionRefineDelayUS + 10_000,
            wroteBytes: 90_000
        )
        #expect(refine5K.isRefinePass)
        #expect(refine5K.q <= GSCRegionEncoder.postMotionRefine444MaxQ,
                "5K refine on >= 6 Mbps link must cap q <= 35 (got \(refine5K.q) after motion q=\(lastMotionQ))")
        #expect((refine5K.rateFlags & clamp420) == 0,
                "5K refine on >= 6 Mbps link must heal in full 4:4:4 (flags=\(refine5K.rateFlags))")

        // 2. L1: Under a sub-6 Mbit/s cap (e.g. 4.0 Mbit/s >= provenThinCapBps 2.9 Mbit/s),
        //    `CLAMP_CHROMA_420` is forced by the link cap anyway, so effort-clamped keyframes
        //    (and low-Q effort-clamped frames with q < 20) must NOT arm a wasted 4:2:0 refine pass,
        //    whereas genuinely high-Q motion (`q >= 20`) at 4.0 Mbit/s still refines luminance.
        let encSub6 = GSCRegionEncoder(callbackQueue: q)
        encSub6.fixedEffortTier = 2
        encSub6.setBitrateCap(4_000_000)
        _ = encSub6.simulateFrameDecisionForTesting(
            width: 1920, height: 1080, forceKey: true, coded64: 510,
            timeUS: 10_000, complexity: 0.4, wroteBytes: 40_000
        )
        #expect(!encSub6.needsPostMotionRefine,
                "effort-clamped keyframe under a < 6 Mbps cap must not arm a wasted 4:2:0 refine")

        let lowQInter = encSub6.simulateFrameDecisionForTesting(
            width: 1920, height: 1080, forceKey: false, coded64: 60,
            timeUS: 110_000, wroteBytes: 1_500
        )
        if lowQInter.q < GSCRegionEncoder.postMotionRefineMinQ {
            #expect(!encSub6.needsPostMotionRefine,
                    "q < 20 effort-clamped inter frame under < 6 Mbps cap must not arm refine")
        }

        let highQInter = encSub6.simulateFrameDecisionForTesting(
            width: 1920, height: 1080, forceKey: false, coded64: 510,
            timeUS: 130_000, wroteBytes: 65_000
        )
        #expect(highQInter.q >= GSCRegionEncoder.postMotionRefineMinQ)
        #expect(encSub6.needsPostMotionRefine,
                "high-Q motion at 4 Mbps (>= 2.9 Mbps) must still arm luminance settle refine")
    }

    @Test func baseApple7RollingOverloadLatchAndDirectHardwareHEVCRoutingAboveThreeMegapixels() {
        // 1. Base Apple7 (`floorTier == 2`) rolling 3-of-5 >= 65 ms (>= 8% changed share) continuous-motion
        //    latch, with discrete 1 Hz tab-switch exemption (`idleBeforeFrame > 400 ms`):
        var m1 = GSCAdaptiveEffortPolicy(isBaseApple7: true, pixels: 2560 * 1440)
        #expect(m1.floorTier == 2 && m1.tier == 2)
        // < 8% caret/UI updates are ignored even if slow.
        for i in 0..<6 {
            m1.observeInter(milliseconds: 80.0, codedShare: 0.05, encodedAtTier: 0, now: Double(i) * 0.05)
        }
        #expect(!m1.isComputeOverloaded && m1.interWorkMS == 0)

        // Discrete 1 Hz full-screen tab/slide switches (`78 ms` spaced `1.0 s` apart -> `~0.92 s` idle)
        // must NOT accumulate a continuous-motion overload latch on base Apple7!
        for step in 0..<8 {
            m1.observeInter(milliseconds: 78.0, codedShare: 1.0, encodedAtTier: 2, now: 1.0 + Double(step) * 1.0)
            #expect(!m1.isComputeOverloaded, "1 Hz discrete tab flips must never latch continuous overload")
            #expect(m1.maxPendingFrames == 2)
        }

        // Interleaved 3-of-5 >= 65 ms continuous frames (`dt = 80 ms`) at 12% changed share (`>= 8%`, `< 20%`)
        // latch overload on M1, and back-to-back ultra-slow frames (`750 ms` every `0.75 s`, `0 s` idle) also latch.
        let m1Times = [72.0, 52.0, 74.0, 50.0, 76.0]
        for (idx, ms) in m1Times.enumerated() {
            m1.observeInter(milliseconds: ms, codedShare: 0.12, encodedAtTier: 2, now: 10.0 + Double(idx) * 0.08)
            if idx < 4 {
                #expect(!m1.isComputeOverloaded)
            }
        }
        #expect(m1.isComputeOverloaded, "rolling 3-of-5 >= 65 ms continuous motion at >= 8% share must latch overload on base Apple7")

        var backToBackSlow = GSCAdaptiveEffortPolicy(isBaseApple7: true, pixels: 2560 * 1440)
        for step in 0..<3 {
            backToBackSlow.observeInter(milliseconds: 750.0, codedShare: 1.0, encodedAtTier: 2, now: 1.0 + Double(step) * 0.75)
        }
        #expect(backToBackSlow.isComputeOverloaded, "back-to-back 750 ms continuous frames have 0 s idle gap and must latch")

        // On `floorTier == 0` GPUs (even while temporarily in Tier 2), 12% updates and 72 ms frames never latch!
        var fastGPU = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 3682 * 2380)
        fastGPU.observeKey(milliseconds: 450.0, superblocks64: 2204, now: 0.5)
        #expect(fastGPU.tier == 2)
        for (idx, ms) in m1Times.enumerated() {
            fastGPU.observeInter(milliseconds: ms, codedShare: 0.12, encodedAtTier: 2, now: 1.0 + Double(idx) * 0.08)
        }
        #expect(!fastGPU.isComputeOverloaded)

        // 2. HostEngine `hostIsBaseApple7GPU` runs `GSC4` below `4.50 MP` (`baseApple7HEVCPreferredPixels == 4_500_000`,
        //    e.g. `1080p`, 24" iMac `2240×1260`, `2560×1440` `3.69 MP`, 13" MacBook `2560×1600` `4.10 MP`),
        //    while routing `>= 4.50 MP` (`4K` `3840×2160`, `3682×2380` `8.76 MP`, `5K`) or working-set-refused
        //    grids directly to hardware HEVC:
        final class StubEncoder: VideoRegionEncoder {
            let codecID: UInt8
            var overloaded = false
            var failStart = false
            var compactSyncEnabled = false
            var isComputeOverloaded: Bool { overloaded }
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var sentCfg = false
            init(codecID: UInt8, failStart: Bool = false) {
                self.codecID = codecID
                self.failStart = failStart
            }
            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                guard !failStart else { return false }
                self.onFrame = onFrame
                sentCfg = false
                return true
            }
            func setCompactSyncRecovery(_ on: Bool) { compactSyncEnabled = on }
            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                let first = !sentCfg
                let cfg: [UInt8]? = first ? (codecID == VideoCodec.gsc4 ? GSCRegionEncoder.makeConfig() : [1, 2, 3, 4]) : nil
                sentCfg = true
                onFrame?([codecID, 0x77], first || forceSync, cfg)
            }
            func stop() { onFrame = nil }
        }
        final class NullTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1452 }
            var videoBacklogBytes: Int { 0 }
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {}
        }

        // 2a. `2560×1440` (3.69 MP < 16.0 MP) on base Apple7 now selects GSC4 (no longer pre-empted at 3.0 MP),
        //     while suppressing 2-region spatial tandem so GPU stays free for GSC4:
        var retinaM1Codecs: [UInt8] = []
        let retinaM1 = HostEngine(
            width: 2560, height: 1440, transport: NullTransport(),
            videoEncoderFactory: { codec in
                retinaM1Codecs.append(codec)
                return StubEncoder(codecID: codec)
            },
            videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true
        )
        retinaM1.hostIsBaseApple7GPU = true
        retinaM1.extraHelloCaps |= WireCaps.highRefresh
        retinaM1.tandemMinPixels = 0
        retinaM1.crispLANMotionGating = false
        retinaM1.start(nowUS: 1_000)
        retinaM1.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.highRefresh | WireCaps.videoMultiRegion
                    | WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC,
                geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 2_000
        )
        #expect(HostEngine.baseApple7HEVCPreferredPixels == 4_500_000)
        #expect(retinaM1.wantsGSC4Prewarm(width: 2560, height: 1440))
        #expect(retinaM1.wantsGSC4Prewarm(width: 2560, height: 1600))
        #expect(!retinaM1.wantsGSC4Prewarm(width: 3840, height: 2160))
        #expect(!retinaM1.wantsGSC4Prewarm(width: 3682, height: 2380))
        #expect(!retinaM1.prefersHardwareHEVCForBaseApple7)
        #expect(retinaM1.allowedVideoCodecs.first == VideoCodec.gsc4)
        #expect(!retinaM1.canFormTandem(w: 2560, h: 1440, r0: 0, r1: 21),
                "base Apple7 must suppress 2-region tandem so GPU stays free")
        let qhdFrame = [UInt8](repeating: 0x5A, count: 2560 * 1440 * 4)
        qhdFrame.withUnsafeBytes {
            retinaM1.encodeTick(frame: $0, bytesPerRow: 2560 * 4, dirtyRects: nil, captureTimestampUS: 10_000, nowUS: 10_000)
        }
        #expect(retinaM1.activeVideoCodec == VideoCodec.gsc4 && retinaM1Codecs == [VideoCodec.gsc4])

        // 2b. If GSC4 refuses `start` (`fitsWorkingSet` guard), base Apple7 latches `gsc4UnavailableForCurrentGrid`
        //     and falls straight to hardware HEVC (skipping AV1 GPU compute):
        var wsRefusedCodecs: [UInt8] = []
        let wsRefusedM1 = HostEngine(
            width: 2560, height: 1440, transport: NullTransport(),
            videoEncoderFactory: { codec in
                wsRefusedCodecs.append(codec)
                return StubEncoder(codecID: codec, failStart: codec == VideoCodec.gsc4)
            },
            videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true
        )
        wsRefusedM1.hostIsBaseApple7GPU = true
        wsRefusedM1.crispLANMotionGating = false
        wsRefusedM1.start(nowUS: 1_000)
        wsRefusedM1.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC,
                geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 2_000
        )
        qhdFrame.withUnsafeBytes {
            wsRefusedM1.encodeTick(frame: $0, bytesPerRow: 2560 * 4, dirtyRects: nil, captureTimestampUS: 10_000, nowUS: 10_000)
        }
        #expect(wsRefusedM1.gsc4UnavailableForCurrentGrid)
        #expect(wsRefusedM1.prefersHardwareHEVCForBaseApple7)
        #expect(wsRefusedM1.activeVideoCodec == VideoCodec.hevc)
        #expect(wsRefusedCodecs == [VideoCodec.gsc4, VideoCodec.hevc],
                "working-set-refused base Apple7 must skip AV1 GPU compute and instantiate HEVC directly")
        wsRefusedM1.tick(nowUS: 1_050_000)
        #expect(wsRefusedM1.activeVideoCodec == VideoCodec.hevc,
                "working-set-refused base Apple7 must stay on hardware HEVC across 1 Hz upgrade ticks")
        // Working-set refusal (`gsc4StepDownAtUS == 0`) must NEVER retry GSC4 even after > 60 s cooldown:
        wsRefusedM1.dissolveRegion(nowUS: 70_000_000)
        for step in 0..<5 {
            let t = UInt64(70_200_000 + step * 16_667)
            let qhdChurn = [UInt8](repeating: UInt8(0x20 + step * 17), count: 2560 * 1440 * 4)
            qhdChurn.withUnsafeBytes {
                wsRefusedM1.encodeTick(frame: $0, bytesPerRow: 2560 * 4, dirtyRects: nil, captureTimestampUS: t, nowUS: t)
            }
        }
        #expect(wsRefusedM1.gsc4UnavailableForCurrentGrid && wsRefusedM1.activeVideoCodec == VideoCodec.hevc)
        #expect(wsRefusedCodecs == [VideoCodec.gsc4, VideoCodec.hevc, VideoCodec.hevc])

        // 2c. `>= 4.50 MP` (`3682×2380` = 8,763,160 px >= `baseApple7HEVCPreferredPixels`) routes directly to HEVC:
        var createdCodecs: [UInt8] = []
        let hiResM1 = HostEngine(
            width: 3682, height: 2380, transport: NullTransport(),
            videoEncoderFactory: { codec in
                createdCodecs.append(codec)
                return StubEncoder(codecID: codec)
            },
            videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true
        )
        hiResM1.hostIsBaseApple7GPU = true
        hiResM1.extraHelloCaps |= WireCaps.highRefresh
        hiResM1.tandemMinPixels = 0
        hiResM1.crispLANMotionGating = false
        hiResM1.start(nowUS: 1_000)
        hiResM1.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.highRefresh | WireCaps.videoMultiRegion
                    | WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC,
                geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 2_000
        )
        #expect(hiResM1.prefersHardwareHEVCForBaseApple7)
        #expect(hiResM1.allowedVideoCodecs.first == VideoCodec.hevc)
        #expect(!hiResM1.canFormTandem(w: 3682, h: 2380, r0: 0, r1: 37),
                "base Apple7 must suppress 2-region tandem so GPU stays free")

        let hiFrame = [UInt8](repeating: 0x5A, count: 3682 * 2380 * 4)
        hiFrame.withUnsafeBytes {
            hiResM1.encodeTick(frame: $0, bytesPerRow: 3682 * 4, dirtyRects: nil, captureTimestampUS: 10_000, nowUS: 10_000)
        }
        #expect(hiResM1.activeVideoRegionCount == 1 && hiResM1.activeVideoCodec == VideoCodec.hevc)
        #expect(createdCodecs == [VideoCodec.hevc], "base Apple7 >= 4.50 MP must start directly on HEVC without spinning up GSC4")

        // 1 Hz ticks must NOT upgrade HEVC -> GSC4 while prefersHardwareHEVCForBaseApple7 holds.
        hiResM1.tick(nowUS: 1_050_000)
        #expect(hiResM1.activeVideoCodec == VideoCodec.hevc && createdCodecs == [VideoCodec.hevc])

        // Below 1.5 Mbps (`< 187_500 B/s`), `prefersHardwareHEVCForBaseApple7` yields to GSC4 thin-link compact sync
        // for the NEXT region, while a live HEVC region is not swapped mid-stream by 1 Hz `upgradeRegionCodec`.
        hiResM1.videoRate.clampToMeasuredDrain(bytesPerSecond: 120_000, nowUS: 1_100_000)
        #expect(!hiResM1.prefersHardwareHEVCForBaseApple7)
        #expect(hiResM1.allowedVideoCodecs.first == VideoCodec.gsc4)
        let hiFrame2 = [UInt8](repeating: 0x6B, count: 3682 * 2380 * 4)
        hiFrame2.withUnsafeBytes {
            hiResM1.encodeTick(frame: $0, bytesPerRow: 3682 * 4, dirtyRects: nil, captureTimestampUS: 1_200_000, nowUS: 1_200_000)
        }
        hiResM1.tick(nowUS: 2_150_000)
        #expect(hiResM1.activeVideoCodec == VideoCodec.hevc && createdCodecs == [VideoCodec.hevc],
                "live base-Apple7 HEVC region must not switch to GSC4/AV1 on a transient mid-stream dip")

        // 3. Below 4.50 MP (`512×320`) on base Apple7: starts on GSC4, steps down directly to HEVC
        //    (ahead of AV1) on overload, holds HEVC during the 60 s cooldown, and retries GSC4 on
        //    a newly formed region once the 60 s cooldown expires!
        final class AcceptStubDecoder: VideoRegionDecoder {
            private var w = 0, h = 0
            private var px: [UInt8] = []
            func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
                w = width; h = height
                px = [UInt8](repeating: 255, count: width * height * 4)
                return !config.isEmpty
            }
            @discardableResult
            func decode(_ data: [UInt8], sync: Bool, onPixels: (UnsafeRawBufferPointer, Int) -> Void) -> Bool {
                px.withUnsafeBytes { onPixels($0, w * 4) }
                return true
            }
            func stop() {}
        }
        let subLink = InProcLink()
        var activeSub3MGSC: StubEncoder?
        let sub3MM1 = HostEngine(
            width: 512, height: 320, transport: subLink.a,
            videoEncoderFactory: { codec in
                let e = StubEncoder(codecID: codec)
                if codec == VideoCodec.gsc4 { activeSub3MGSC = e }
                return e
            },
            videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true
        )
        sub3MM1.hostIsBaseApple7GPU = true
        sub3MM1.crispLANMotionGating = false
        let subViewerCaps = WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC
        let subViewer = ViewerEngine(
            transport: subLink.b,
            videoDecoders: ViewerVideoDecoders(caps: subViewerCaps) { _ in AcceptStubDecoder() }
        )
        subLink.a.onControl = { data in sub3MM1.handleControl(data, nowUS: subLink.nowUS) }
        subLink.b.onControl = { data in subViewer.handleControl(data, nowUS: subLink.nowUS) }
        subLink.b.onDatagram = { data in subViewer.handleDatagram(data, nowUS: subLink.nowUS) }
        subLink.b.onVideo = { data in subViewer.handleVideo(data, nowUS: subLink.nowUS) }

        sub3MM1.start(nowUS: 0)
        subLink.advance(toUS: 10_000)
        var smallRng = SplitMix64(seed: 707)
        func nextNoiseFrame() -> [UInt8] {
            var buf = [UInt8](repeating: 255, count: 512 * 320 * 4)
            for i in 0..<(512 * 320) {
                let v = smallRng.next()
                buf[i * 4] = UInt8(truncatingIfNeeded: v)
                buf[i * 4 + 1] = UInt8(truncatingIfNeeded: v >> 8)
                buf[i * 4 + 2] = UInt8(truncatingIfNeeded: v >> 16)
            }
            return buf
        }
        let small0 = nextNoiseFrame()
        let small1 = nextNoiseFrame()
        small0.withUnsafeBytes {
            sub3MM1.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 10_000, nowUS: 10_000)
        }
        subLink.advance(toUS: 20_000)
        #expect(sub3MM1.activeVideoCodec == VideoCodec.gsc4)
        activeSub3MGSC?.overloaded = true
        small1.withUnsafeBytes {
            sub3MM1.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 26_667, nowUS: 26_667)
        }
        subLink.advance(toUS: 40_000)
        #expect(sub3MM1.activeVideoCodec == VideoCodec.hevc,
                "overloaded base Apple7 < 3.0 MP GSC4 must step down directly to hardware HEVC ahead of AV1")
        #expect(sub3MM1.gsc4UnavailableForCurrentGrid)

        // Dissolve and re-form at 30 s (< 60 s cooldown): base Apple7 must stay on HEVC during cooldown.
        subLink.advance(toUS: 30_000_000)
        sub3MM1.dissolveRegion(nowUS: 30_000_000)
        for step in 0..<5 {
            let pic = nextNoiseFrame()
            let t = UInt64(30_200_000 + step * 16_667)
            subLink.advance(toUS: t)
            pic.withUnsafeBytes {
                sub3MM1.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: t, nowUS: t)
            }
            subLink.advance(toUS: t + 5_000)
            subViewer.tick(nowUS: subLink.nowUS)
            sub3MM1.tick(nowUS: subLink.nowUS)
        }
        #expect(sub3MM1.gsc4UnavailableForCurrentGrid)
        #expect(sub3MM1.activeVideoCodec == VideoCodec.hevc,
                "base Apple7 < 4.50 MP must stay on HEVC before the 60 s cooldown expires")

        // Dissolve and re-form after 66 s (> 60 s cooldown): < 4.50 MP base Apple7 retries GSC4!
        subLink.advance(toUS: 66_000_000)
        sub3MM1.dissolveRegion(nowUS: 66_000_000)
        for step in 0..<5 {
            let pic = nextNoiseFrame()
            let t = UInt64(66_200_000 + step * 16_667)
            subLink.advance(toUS: t)
            pic.withUnsafeBytes {
                sub3MM1.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: t, nowUS: t)
            }
            subLink.advance(toUS: t + 5_000)
            subViewer.tick(nowUS: subLink.nowUS)
            sub3MM1.tick(nowUS: subLink.nowUS)
        }
        #expect(!sub3MM1.gsc4UnavailableForCurrentGrid)
        #expect(sub3MM1.activeVideoCodec == VideoCodec.gsc4,
                "base Apple7 < 4.50 MP must recover GSC4 on the next region formation after 60 s cooldown")

        // 4. Non-ultra-thin (`800 kbps`, `< 1.5 Mbps` but `> 350 kbps`) base-Apple7 overload step-down
        //    still prefers hardware HEVC over GPU-compute AV1 once `gsc4UnavailableForCurrentGrid` latches,
        //    while `< 350 kbps` ultra-thin links select AV1 (`80 kbps` compact sync) directly:
        var thinStepDownCodecs: [UInt8] = []
        var thinGSC: StubEncoder?
        let thinM1 = HostEngine(
            width: 512, height: 320, transport: NullTransport(),
            videoEncoderFactory: { codec in
                thinStepDownCodecs.append(codec)
                let e = StubEncoder(codecID: codec)
                if codec == VideoCodec.gsc4 { thinGSC = e }
                return e
            },
            videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true
        )
        thinM1.hostIsBaseApple7GPU = true
        thinM1.crispLANMotionGating = false
        thinM1.start(nowUS: 1_000)
        thinM1.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC,
                geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 2_000
        )
        thinM1.videoRate.clampToMeasuredDrain(bytesPerSecond: 100_000, nowUS: 5_000) // 800 kbps < 1.5 Mbps
        small0.withUnsafeBytes {
            thinM1.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 10_000, nowUS: 10_000)
        }
        #expect(thinM1.activeVideoCodec == VideoCodec.gsc4)
        thinGSC?.overloaded = true
        small1.withUnsafeBytes {
            thinM1.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 26_667, nowUS: 26_667)
        }
        #expect(thinM1.activeVideoCodec == VideoCodec.hevc,
                "base Apple7 with gsc4UnavailableForCurrentGrid outside ultra-thin regime must stay off AV1 GPU compute")
        thinM1.tick(nowUS: 2_000_000)
        #expect(thinStepDownCodecs == [VideoCodec.gsc4, VideoCodec.hevc])

        var ultraThinCodecs: [UInt8] = []
        var ultraThinGSC: StubEncoder?
        let ultraThinM1 = HostEngine(
            width: 512, height: 320, transport: NullTransport(),
            videoEncoderFactory: { codec in
                ultraThinCodecs.append(codec)
                let e = StubEncoder(codecID: codec)
                if codec == VideoCodec.gsc4 { ultraThinGSC = e }
                return e
            },
            videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true
        )
        ultraThinM1.hostIsBaseApple7GPU = true
        ultraThinM1.crispLANMotionGating = false
        ultraThinM1.rateLimit = .capped(bytesPerSecond: 30_000) // 240 kbps <= 350 kbps ultra-thin
        ultraThinM1.start(nowUS: 1_000)
        ultraThinM1.handleControl(
            Data(ControlMessage.helloOK(
                ver: WireVersion.current,
                caps: WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC,
                geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()),
            nowUS: 2_000
        )
        small0.withUnsafeBytes {
            ultraThinM1.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 10_000, nowUS: 10_000)
        }
        #expect(ultraThinM1.activeVideoCodec == VideoCodec.gsc4)
        ultraThinGSC?.overloaded = true
        small1.withUnsafeBytes {
            ultraThinM1.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: 90_000, nowUS: 90_000)
        }
        #expect(ultraThinM1.activeVideoCodec == VideoCodec.av1,
                "ultra-thin <= 350 kbps base-Apple7 overload falls back to AV1 80 kbps floor")
        #expect(ultraThinCodecs == [VideoCodec.gsc4, VideoCodec.av1])
    }
}

@Suite(.serialized, .usesSharedSessionPool,
       .enabled(if: GSCRegionEncoder.isAvailable,
                "needs an Apple-silicon Metal 3.1 GPU (not a sandbox or paravirtual VM)"))
struct GSCAdaptiveEffortMetalTests {
    @Test func apple7OverrideSharedSessionPoolSeedingBitExactDecodeAndOverloadEviction() throws {
        GSCRegionEncoder.releaseCachedResources()
        defer { GSCRegionEncoder.releaseCachedResources() }

        let queue = DispatchQueue(label: "test.gsc4.effort.metal")
        let width = 320, height = 192 // 5×3 = 15 64×64 SBs (< 1920×1080)
        let f0 = GSCMetalEncoderAndLoopTests.syntheticFrame(0, width: width, height: height)
        let f1 = GSCMetalEncoderAndLoopTests.syntheticFrame(1, width: width, height: height)
        let f2 = GSCMetalEncoderAndLoopTests.syntheticFrame(2, width: width, height: height)

        // 1. Base Apple7 override at < 1080p starts immediately in Tier 1 (`maxPendingFrames == 2`),
        //    and all encoded key + < 8% UI + >= 50% motion frames decode bit-exact across CPU & Metal!
        let encApple7 = GSCRegionEncoder(callbackQueue: queue)
        encApple7.isBaseApple7GPUOverride = true
        let deliveredSem = DispatchSemaphore(value: 0)
        let packetsBox = Mutex<[(data: [UInt8], sync: Bool, config: [UInt8]?)]>([])

        try #require(queue.sync {
            encApple7.start(width: width, height: height) { data, sync, cfg in
                packetsBox.withLock { $0.append((data, sync, cfg)) }
                deliveredSem.signal()
            }
        })
        #expect(encApple7.adaptiveEffortTier == 1)
        #expect(encApple7.maxPendingFrames == 2)

        // Keyframe (Sub420 + Tier 1), 1-SB (< 8%, 4:4:4), and full-frame (>= 8%, Sub420 + Tier 1).
        var oneSB = [UInt8](repeating: 0, count: 15)
        oneSB[0] = 1
        let allSB = [UInt8](repeating: 1, count: 15)

        queue.sync { f0.withUnsafeBytes { encApple7.encode(bgra: $0, forceSync: true, timeUS: 10_000) } }
        try #require(deliveredSem.wait(timeout: .now() + 10) == .success)

        queue.sync {
            f1.withUnsafeBytes { raw in
                oneSB.withUnsafeBufferPointer { map in
                    encApple7.encode(bgra: raw, forceSync: false, timeUS: 26_667, changed: map)
                }
            }
        }
        try #require(deliveredSem.wait(timeout: .now() + 10) == .success)

        // Elevate effortPolicy to Tier 2 before frame 3 so SharedSessionPool remembers Tier 2!
        encApple7.configureEffortForTesting { policy in
            policy.observeKey(milliseconds: 360.0, superblocks64: 15, now: 1.0)
        }
        #expect(encApple7.adaptiveEffortTier == 2 && encApple7.maxPendingFrames == 2)

        queue.sync {
            f2.withUnsafeBytes { raw in
                allSB.withUnsafeBufferPointer { map in
                    encApple7.encode(bgra: raw, forceSync: false, timeUS: 43_333, changed: map)
                }
            }
        }
        try #require(deliveredSem.wait(timeout: .now() + 10) == .success)
        queue.sync { encApple7.stop() }

        let packets = packetsBox.withLock { $0 }
        try #require(packets.count == 3)
        let cfg = try #require(packets[0].config)

        let cpuDec = GSCRegionDecoder(backend: .cpu)
        let metalDec = GSCRegionDecoder(backend: .metal)
        try #require(cpuDec.start(codec: VideoCodec.gsc4, config: cfg, width: width, height: height))
        try #require(metalDec.start(codec: VideoCodec.gsc4, config: cfg, width: width, height: height))
        defer {
            cpuDec.stop()
            metalDec.stop()
        }
        for pkt in packets {
            var cpuOut: [UInt8] = []
            var metalOut: [UInt8] = []
            #expect(cpuDec.decode(pkt.data, sync: pkt.sync) { px, _ in cpuOut = Array(px) })
            #expect(metalDec.decode(pkt.data, sync: pkt.sync) { px, _ in metalOut = Array(px) })
            #expect(!cpuOut.isEmpty && cpuOut == metalOut, "Tier 1/2 + < 8% 4:4:4 mix must decode bit-exact across CPU & Metal")
        }

        // 2. SharedSessionPool remembers Tier 2 across region dissolves for a non-Apple7 encoder!
        #expect(GSCRegionEncoder.rememberedPoolEffort?.policy.tier == 2)
        let encSeeded = GSCRegionEncoder(callbackQueue: queue)
        encSeeded.isBaseApple7GPUOverride = false
        try #require(queue.sync {
            encSeeded.start(width: width, height: height) { _, _, _ in
                deliveredSem.signal()
            }
        })
        #expect(encSeeded.adaptiveEffortTier == 2, "new region must inherit Tier 2 from SharedSessionPool")
        #expect(encSeeded.maxPendingFrames == 2)

        // 3. Stopping an overloaded encoder evicts its pooled DPB instead of holding unified memory!
        encSeeded.configureEffortForTesting { policy in
            for i in 0..<4 {
                policy.observeInter(milliseconds: 95.0, codedShare: 1.0, encodedAtTier: 2, now: 2.0 + Double(i) * 0.1)
            }
        }
        #expect(encSeeded.isComputeOverloaded)
        #expect(encSeeded.maxPendingFrames == 1, "interWorkMS >= 85 ms drops Tier-2 maxPendingFrames to 1")
        queue.sync { encSeeded.stop() }
        let evictDeadline = DispatchTime.now() + .seconds(2)
        while DispatchTime.now() < evictDeadline, GSCRegionEncoder.hasPooledSession {
            Thread.sleep(forTimeInterval: 0.005)
        }
        #expect(!GSCRegionEncoder.hasPooledSession, "overloaded encoder stop() must free DPB immediately instead of pooling")

        // 4. `releaseCachedResources()` clears remembered effort back to Tier 0.
        GSCRegionEncoder.releaseCachedResources()
        let clearDeadline = DispatchTime.now() + .seconds(2)
        while DispatchTime.now() < clearDeadline, GSCRegionEncoder.rememberedPoolEffort != nil {
            Thread.sleep(forTimeInterval: 0.005)
        }
        #expect(GSCRegionEncoder.rememberedPoolEffort == nil)

        let encFresh = GSCRegionEncoder(callbackQueue: queue)
        encFresh.isBaseApple7GPUOverride = false
        try #require(queue.sync {
            encFresh.start(width: width, height: height) { _, _, _ in }
        })
        #expect(encFresh.adaptiveEffortTier == 0)
        #expect(encFresh.maxPendingFrames == 3)
        queue.sync { encFresh.stop() }
    }

    /// Prefer Smooth Motion lets 2 frames wait instead of 3, but only while the encoder is behind.
    @Test func latencyPriorityShortensTheQueueOnlyWhileBehind() {
        let encoder = GSCRegionEncoder(callbackQueue: DispatchQueue(label: "test.gsc4.pending"))
        var now = 100.0
        func frames(_ count: Int, _ ms: Double) {
            for _ in 0..<count {
                now += max(ms, GSCBacklog.frameMS) / 1000
                encoder.observeBacklogForTesting(milliseconds: ms, now: now)
            }
        }
        #expect(!encoder.setLatencyPriority(true), "a running stream follows as it is")
        frames(60, 8)
        #expect(encoder.maxPendingFrames == 3, "keeping up")
        frames(30, 25)
        #expect(encoder.maxPendingFrames == 2, "dense motion for half a second")
        encoder.fixedEffortTier = 1
        #expect(encoder.maxPendingFrames == 2)
        encoder.fixedEffortTier = 0
        #expect(!encoder.setLatencyPriority(false))
        #expect(encoder.maxPendingFrames == 3, "Balanced and Prefer Sharpness keep the tier's depth")
        encoder.setLatencyPriority(true)
        #expect(encoder.maxPendingFrames == 2)
        frames(60, 5)
        #expect(encoder.maxPendingFrames == 3, "caught up")
    }

    @Test func backlogIgnoresBurstsAndForgetsOverAPause() {
        var b = GSCBacklog(), now = 0.0
        func frames(_ count: Int, _ ms: Double) {
            for _ in 0..<count {
                now += max(ms, GSCBacklog.frameMS) / 1000
                b.observe(milliseconds: ms, now: now)
            }
        }
        for _ in 0..<10 { // page flips: a few slow frames, then light ones
            frames(4, 38)
            #expect(!b.isBehind)
            frames(16, 11)
        }
        #expect(!b.isBehind)
        frames(200, 26)
        #expect(b.isBehind && b.behindMS == GSCBacklog.maxMS, "a long film counts no more than the ceiling")
        frames(10, 12)
        #expect(b.isBehind, "a few quick frames aren't caught up")
        now += 1
        b.observe(milliseconds: 5, now: now)
        #expect(!b.isBehind && b.behindMS == 0, "a second's pause is")
    }

    @Test func frameCostIsTheMedianOfTheLastFrames() {
        var cost = GSCFrameCost(), last: [Int] = [], rng = SystemRandomNumberGenerator()
        for i in 1...400 {
            let us = Int.random(in: 0...(i % 90 < 45 ? 9_000 : 60_000), using: &rng)
            cost.observe(milliseconds: Double(us) / 1000)
            last = (last + [us]).suffix(GSCFrameCost.window)
            let want = last.count < GSCFrameCost.window ? 0 : last.sorted()[GSCFrameCost.window / 2]
            #expect(abs(cost.medianUS - want) <= 1)
        }
        cost.reset()
        #expect(cost.medianUS == 0)
        for _ in 0..<GSCFrameCost.window { cost.observe(milliseconds: 5) }
        #expect(cost.medianUS == 5_000, "nothing left from before the reset")
    }

    @Test func overlappedGPUAndRansInterTimingKeepsFastGPUInTierZero444() {
        // Under 2-slot GPU/rANS pipeline overlap, Stage 1 (`prepareSeconds = 24 ms` on `workerQueue`)
        // and Stage 2 (`ransSeconds = 16 ms` on `ransQueue`) overlap to `24 ms/frame` (< 36 ms
        // `tier1EnterMS`), whereas summing `24 + 16 = 40 ms` would falsely step M4 Pro up to Tier 1 `4:2:0`.
        let overlappedMS = GSCRegionEncoder.overlappedInterWorkMilliseconds(
            prepareSeconds: 0.024,
            ransSeconds: 0.016
        )
        #expect(abs(overlappedMS - 24.0) < 1e-6)

        var policy = GSCAdaptiveEffortPolicy(isBaseApple7: false, pixels: 5120 * 2880)
        for step in 1...12 {
            policy.observeInter(
                milliseconds: overlappedMS,
                codedShare: 0.85,
                encodedAtTier: 0,
                now: Double(step) * 0.025
            )
        }
        #expect(policy.tier == 0, "24 ms GPU + 16 ms overlapped rANS must remain in Tier 0 full 4:4:4")
        #expect(policy.maxPendingFrames == 3)
        #expect(policy.rateFlags(isKey: false, hasChangedMap: true, changedShare: 0.85) == 0)
    }
}
