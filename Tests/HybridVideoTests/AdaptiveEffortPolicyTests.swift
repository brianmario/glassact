import Foundation
import GlassActAV1
@testable import GlassActHybridVideo
import Testing

@Suite struct AdaptiveEffortPolicyTests {
    private func timing(analysis: Double = 0, closedLoop: Double = 0, filters: Double = 0,
                        filtersGPU: Double = 0, writer: Double = 0, wall: Double = 0) -> AV1HybridEncoder.Timing {
        var t = AV1HybridEncoder.Timing()
        t.analysis = analysis
        t.closedLoop = closedLoop
        t.filters = filters
        t.filtersGPU = filtersGPU
        t.writer = writer
        t.wall = wall
        return t
    }

    @Test func fastMacStaysAtStandardTierZero() {
        var p = AdaptiveEffortPolicy()
        // M4 Pro at 5K: even a dense 140 ms keyframe over 3,200 SBs (44 µs/SB) stays Tier 0,
        // along with 16.5 ms GPU / 11 ms CPU full-screen inter frames.
        p.observe(key: true, superblocks: 3200, codedShare: 1.0,
                  timing: timing(analysis: 0.070, wall: 0.070), now: 0)
        #expect(p.tier == 0)
        #expect(p.profile == nil)
        #expect(p.maxPendingFrames == 3)
        for i in 1...40 {
            p.observe(key: false, superblocks: 3600, codedShare: 0.95,
                      timing: timing(analysis: 0.0156, closedLoop: 0.0104, filters: 0.001, filtersGPU: 0.0008, writer: 0.0078),
                      now: Double(i) * 0.017)
            #expect(p.tier == 0)
            #expect(p.profile == nil)
            #expect(p.maxPendingFrames == 3)
        }
    }

    @Test func slowKeyFramesStepUpImmediately() {
        // M1 at 1840×1190 (~150 ms keyframe) → Tier 1 immediately
        var p1 = AdaptiveEffortPolicy()
        p1.observe(key: true, superblocks: 551, codedShare: 1.0,
                   timing: timing(analysis: 0.095, wall: 0.055), now: 1.0)
        #expect(p1.tier == 1)
        #expect(p1.profile == .fast)
        #expect(p1.maxPendingFrames == 2)

        // M1 at 3682×2380 (~400 ms keyframe) → Tier 2 immediately
        var p2 = AdaptiveEffortPolicy()
        p2.observe(key: true, superblocks: 2204, codedShare: 1.0,
                   timing: timing(analysis: 0.260, wall: 0.140), now: 1.0)
        #expect(p2.tier == 2)
        #expect(p2.profile == .fastest)
        #expect(p2.maxPendingFrames == 2)
    }

    @Test func sustainedSlowInterFramesStepUpAndDropPendingToOne() {
        var p = AdaptiveEffortPolicy()
        // One moderately slow frame (32 ms) doesn't flap yet
        p.observeSubstantialInter(milliseconds: 32, now: 1.0)
        #expect(p.tier == 0)
        // Second consecutive slow frame steps to Tier 1 (maxPendingFrames → 2)
        p.observeSubstantialInter(milliseconds: 32, now: 1.05)
        #expect(p.tier == 1)
        #expect(p.maxPendingFrames == 2)
        // Sustained 60 ms frames raise EWMA past 42 ms and step to Tier 2
        p.observeSubstantialInter(milliseconds: 60, now: 1.10)
        p.observeSubstantialInter(milliseconds: 60, now: 1.15)
        p.observeSubstantialInter(milliseconds: 60, now: 1.20)
        #expect(p.tier == 2)
        #expect(p.maxPendingFrames == 2)
        // Severe overload (≥ 75 ms EWMA) drops pipeline depth to 1
        for i in 0..<5 {
            p.observeSubstantialInter(milliseconds: 95, now: 1.2 + Double(i) * 0.1)
        }
        #expect(p.tier == 2)
        #expect(p.maxPendingFrames == 1)
    }

    @Test func quietUpdatesNeverResetSlowGPUTier() {
        var p = AdaptiveEffortPolicy()
        p.observeKey(milliseconds: 390, superblocks: 2204, now: 0)
        #expect(p.tier == 2)
        // 50 tiny blinking-caret frames (< 20 % and < 180 SBs) over 30 seconds must not step down
        for i in 1...50 {
            p.observe(key: false, superblocks: 2204, codedShare: 0.01,
                      timing: timing(analysis: 0.002, closedLoop: 0.002, filters: 0.001, writer: 0.001),
                      now: Double(i) * 0.6)
        }
        #expect(p.tier == 2)
    }

    @Test func subHalfScreenActiveWindowCountsAsSubstantial() {
        var p = AdaptiveEffortPolicy()
        // 2304×1536 window on 3682×2380 = ~864 coded SBs (~39 % < 50 %) taking 85 ms
        p.observe(key: false, superblocks: 2204, codedShare: 0.39,
                  timing: timing(analysis: 0.085, closedLoop: 0.045, filters: 0.005, writer: 0.010),
                  now: 1.0)
        #expect(p.tier == 2)
        #expect(p.maxPendingFrames == 1)
    }

    @Test func recoveryRequiresHoldTimeAndConsecutiveFastFrames() {
        var p = AdaptiveEffortPolicy()
        p.observeKey(milliseconds: 300, superblocks: 2204, now: 0)
        #expect(p.tier == 2)
        // Fast frames BEFORE the 5 s hold window don't step down
        for i in 1...12 {
            p.observeSubstantialInter(milliseconds: 10, now: Double(i) * 0.3)  // up to 3.6 s
        }
        #expect(p.tier == 2)
        // 8 consecutive fast substantial frames AFTER 5 s step 2 → 1 (not straight to 0)
        for i in 0..<8 {
            p.observeSubstantialInter(milliseconds: 10, now: 6.0 + Double(i) * 0.05)
        }
        #expect(p.tier == 1)
        // Another hold window + 8 consecutive fast frames step 1 → 0
        for i in 0..<8 {
            p.observeSubstantialInter(milliseconds: 10, now: 12.0 + Double(i) * 0.05)
        }
        #expect(p.tier == 0)
        #expect(p.maxPendingFrames == 3)
    }

    @Test func crossRegionSeedingFollowsPixelCount() {
        var slow = AdaptiveEffortPolicy()
        slow.observeKey(milliseconds: 400, superblocks: 2204, now: 1.0)
        slow.observeSubstantialInter(milliseconds: 90, now: 1.1)
        #expect(slow.tier == 2)

        // Re-forming at the same resolution (3682×2380) inherits Tier 2 immediately
        var same = AdaptiveEffortPolicy()
        same.seed(from: slow, previousPixels: 3682 * 2380, newPixels: 3682 * 2380, now: 5.0)
        #expect(same.tier == 2)

        // Auto-scaling down to quarter pixels (1840×1190) starts in Tier 1 (learned pruning stays on!)
        var halved = AdaptiveEffortPolicy()
        halved.seed(from: slow, previousPixels: 3682 * 2380, newPixels: 1840 * 1190, now: 5.0)
        #expect(halved.tier == 1)
        #expect(halved.maxPendingFrames == 2)

        // Tiny window (< 1/5 pixels) resets cleanly to Tier 0
        var tiny = AdaptiveEffortPolicy()
        tiny.seed(from: slow, previousPixels: 3682 * 2380, newPixels: 640 * 480, now: 5.0)
        #expect(tiny.tier == 0)

        // Short < 5 s regions dissolving and re-forming preserve `lastStepUpTime` and `fastStreak`
        // so 4 + 4 fast frames after 5 s recover Tier 2 -> Tier 1 across dissolves; >= 15 s idle
        // decays stale transient tiers on `floorTier == 0` GPUs.
        var keySlow = AdaptiveEffortPolicy()
        keySlow.observeKey(milliseconds: 400, superblocks: 2204, now: 1.0)
        #expect(keySlow.tier == 2)
        var burst2 = AdaptiveEffortPolicy()
        burst2.seed(from: keySlow, previousPixels: 3682 * 2380, newPixels: 3682 * 2380, now: 3.5)
        for i in 0..<4 {
            burst2.observeSubstantialInter(milliseconds: 10, now: 6.2 + Double(i) * 0.05)
        }
        #expect(burst2.tier == 2)
        var burst3 = AdaptiveEffortPolicy()
        burst3.seed(from: burst2, previousPixels: 3682 * 2380, newPixels: 3682 * 2380, now: 8.0)
        for i in 0..<4 {
            burst3.observeSubstantialInter(milliseconds: 10, now: 8.1 + Double(i) * 0.05)
        }
        #expect(burst3.tier == 1)

        var idleDecayedOnce = AdaptiveEffortPolicy()
        idleDecayedOnce.seed(from: keySlow, previousPixels: 3682 * 2380, newPixels: 3682 * 2380, now: 32.0)
        #expect(idleDecayedOnce.tier == 1, "single formation decays by at most 1 tier (2 -> 1)")
        var idleDecayedTwice = AdaptiveEffortPolicy()
        idleDecayedTwice.seed(from: idleDecayedOnce, previousPixels: 3682 * 2380, newPixels: 3682 * 2380, now: 48.0)
        #expect(idleDecayedTwice.tier == 0, "second formation >= 15 s later decays 1 -> 0")

        // Sustained slow-inter step-up holds across 45 s (< 60 s) and decays 1 tier after >= 60 s,
        // and < 20% 5K partial updates (`216 >= 180` SBs, `codedShare = 0.06`) do not refresh `lastObservedTime`.
        var sustained = AdaptiveEffortPolicy()
        sustained.observeSubstantialInter(milliseconds: 32, now: 1.0)
        sustained.observeSubstantialInter(milliseconds: 32, now: 1.05)
        sustained.observeSubstantialInter(milliseconds: 60, now: 1.10)
        sustained.observeSubstantialInter(milliseconds: 60, now: 1.15)
        sustained.observeSubstantialInter(milliseconds: 60, now: 1.20)
        #expect(sustained.tier == 2 && sustained.isSustainedStepUp)
        // Small 6% 5K updates at t = 40 s (< 20% share) must not reset the 60 s idle timer.
        sustained.observe(key: false, superblocks: 3600, codedShare: 0.06,
                          timing: timing(analysis: 0.004, closedLoop: 0.002, filters: 0.001, writer: 0.001),
                          now: 40.0)
        var sustainedAt45 = AdaptiveEffortPolicy()
        sustainedAt45.seed(from: sustained, previousPixels: 5120 * 2880, newPixels: 5120 * 2880, now: 45.0)
        #expect(sustainedAt45.tier == 2)
        var sustainedAt65 = AdaptiveEffortPolicy()
        sustainedAt65.seed(from: sustained, previousPixels: 5120 * 2880, newPixels: 5120 * 2880, now: 65.0)
        #expect(sustainedAt65.tier == 1)
    }

    @Test func partialWindowNeverTriggersPrematureTierRecovery() {
        var p = AdaptiveEffortPolicy()
        p.observeKey(milliseconds: 245, superblocks: 2204, now: 0)
        #expect(p.tier == 2, "M1 3682×2380 keyframe (245 ms / 2204 SBs = 0.111 ms/SB) steps straight to Tier 2")
        // 12 consecutive 25 % partial-window frames taking 15 ms after the 5 s hold:
        // projected full-frame cost is 60 ms >> 20 ms, so Tier 2 must hold.
        for i in 0..<12 {
            p.observe(key: false, superblocks: 1150, codedShare: 0.25,
                      timing: timing(analysis: 0.015, closedLoop: 0.006, filters: 0.001, writer: 0.002),
                      now: 6.0 + Double(i) * 0.05)
        }
        #expect(p.tier == 2, "partial-window updates must not trick a slow GPU into dropping out of Tier 2")
        // Genuine full-screen fast frames (90 % coded share taking 14 ms) DO recover after 8 frames,
        // and fast 5 ms 25 %-window updates (`5 / 0.50 = 10 ms <= 14 ms`) recover Tier 1 -> Tier 0.
        for i in 0..<8 {
            p.observe(key: false, superblocks: 1150, codedShare: 0.90,
                      timing: timing(analysis: 0.014, closedLoop: 0.006, filters: 0.001, writer: 0.002),
                      now: 10.0 + Double(i) * 0.05)
        }
        #expect(p.tier == 1)
        for i in 0..<8 {
            p.observe(key: false, superblocks: 1150, codedShare: 0.25,
                      timing: timing(analysis: 0.005, closedLoop: 0.002, filters: 0.0005, writer: 0.0005),
                      now: 16.0 + Double(i) * 0.05)
        }
        #expect(p.tier == 0)
    }

    @Test func serialLatencyEscalatesBalancedGpuCpuToTier2() {
        var p = AdaptiveEffortPolicy()
        p.observeKey(milliseconds: 150, superblocks: 1150, now: 0)
        #expect(p.tier == 1)
        // Balanced 38 ms GPU + 38 ms CPU + 4 ms writer = 80 ms serial (each stage < 42 ms alone):
        // serialLatencyWeight (0.60 × 80 = 48 ms ≥ 42 ms) escalates to Tier 2 in 2 frames.
        p.observe(key: false, superblocks: 2204, codedShare: 0.90,
                  timing: timing(analysis: 0.036, closedLoop: 0.036, filters: 0.002, filtersGPU: 0.002, writer: 0.004),
                  now: 0.1)
        p.observe(key: false, superblocks: 2204, codedShare: 0.90,
                  timing: timing(analysis: 0.036, closedLoop: 0.036, filters: 0.002, filtersGPU: 0.002, writer: 0.004),
                  now: 0.2)
        #expect(p.tier == 2)
    }

    @Test func reducedStreamFramesNeverStepDownTier() {
        var p = AdaptiveEffortPolicy()
        p.observeKey(milliseconds: 245, superblocks: 2204, now: 0)
        #expect(p.tier == 2)
        // Half-size reduced frames run fast (~12 ms), but `allowRecovery: false` keeps Tier 2
        // intact so returning to full resolution does not drop back to Tier 1/0.
        for i in 0..<12 {
            p.observe(key: false, superblocks: 551, codedShare: 0.95,
                      timing: timing(analysis: 0.012, closedLoop: 0.006, filters: 0.001, writer: 0.001),
                      allowRecovery: false,
                      now: 6.0 + Double(i) * 0.05)
        }
        #expect(p.tier == 2)
    }

    @Test func baseApple7PredicateAndResolutionFloorSeeding() {
        #expect(AV1ShaderSource.isBaseApple7(
            supportsApple7: true, supportsApple8: false, deviceName: "Apple M1", performanceCores: 4
        ))
        #expect(!AV1ShaderSource.isBaseApple7(
            supportsApple7: true, supportsApple8: false, deviceName: "Apple M1 Pro", performanceCores: 8
        ))
        #expect(!AV1ShaderSource.isBaseApple7(
            supportsApple7: true, supportsApple8: true, deviceName: "Apple M2", performanceCores: 4
        ))
        #expect(!AV1ShaderSource.isBaseApple7(
            supportsApple7: true, supportsApple8: false, deviceName: "Apple Paravirtual device", performanceCores: 4
        ))
        #expect(!AV1ShaderSource.isBaseApple7(
            supportsApple7: false, supportsApple8: false, deviceName: "Intel UHD", performanceCores: 4
        ))

        // Base M1 at 3682×2380 (>= 1920×1080): starts at floorTier = 2 with maxPendingFrames = 1 immediately.
        var hiRes = AdaptiveEffortPolicy(isBaseApple7: true, pixels: 3682 * 2380)
        #expect(hiRes.floorTier == 2)
        #expect(hiRes.tier == 2)
        #expect(hiRes.profile == .fastest)
        #expect(hiRes.interWorkMS == 0)
        #expect(hiRes.maxPendingFrames == 1, "base Apple7 >= 1080p must cap pending depth to 1 from frame 0")
        for i in 1...16 {
            hiRes.observeSubstantialInter(milliseconds: 8, now: Double(i) * 1.0)
        }
        #expect(hiRes.tier == 2, "recovery must never drop below floorTier = 2")

        // Base M1 at 1280×720 (< 1920×1080): starts at floorTier = 1 with maxPendingFrames = 2.
        var subHD = AdaptiveEffortPolicy(isBaseApple7: true, pixels: 1280 * 720)
        #expect(subHD.floorTier == 1)
        #expect(subHD.tier == 1)
        #expect(subHD.profile == .fast)
        #expect(subHD.maxPendingFrames == 2)
        for i in 1...16 {
            subHD.observeSubstantialInter(milliseconds: 8, now: Double(i) * 1.0)
        }
        #expect(subHD.tier == 1, "recovery must never drop below floorTier = 1")

        // Seeding a base-Apple7 policy from a previous snapshot never drops below floorTier.
        var seeded = AdaptiveEffortPolicy(isBaseApple7: true, pixels: 1920 * 1080)
        seeded.seed(from: subHD, previousPixels: 1280 * 720, newPixels: 640 * 360, now: 20.0)
        #expect(seeded.tier == 2)
        #expect(seeded.maxPendingFrames == 1)
    }

    @Test func tier2ComputeOverloadLatchesAfterFourConsecutiveSlowFrames() {
        var p = AdaptiveEffortPolicy(isBaseApple7: true, pixels: 3682 * 2380)
        #expect(p.tier == 2 && !p.isComputeOverloaded)

        // Frames encoded before Tier 2 (`encodedAtTier: 1`) do not count toward Tier-2 overload.
        for i in 0..<4 {
            p.observeSubstantialInter(milliseconds: 95, encodedAtTier: 1, now: Double(i) * 0.1)
        }
        #expect(!p.isComputeOverloaded)

        // 3 consecutive Tier-2 frames >= 85 ms do not latch yet; a fast frame resets the streak.
        for i in 0..<3 {
            p.observeSubstantialInter(milliseconds: 95, encodedAtTier: 2, now: 1.0 + Double(i) * 0.1)
        }
        #expect(!p.isComputeOverloaded)
        p.observeSubstantialInter(milliseconds: 60, encodedAtTier: 2, now: 1.4)
        #expect(!p.isComputeOverloaded)

        // 4 consecutive substantial Tier-2 frames >= 85 ms with EWMA >= 85 ms latch overload.
        for i in 0..<4 {
            p.observeSubstantialInter(milliseconds: 95, encodedAtTier: 2, now: 2.0 + Double(i) * 0.1)
        }
        #expect(p.isComputeOverloaded)

        // Seed resets the overload latch for a downscaled / fresh region.
        var next = AdaptiveEffortPolicy(isBaseApple7: true, pixels: 1840 * 1190)
        next.seed(from: p, previousPixels: 3682 * 2380, newPixels: 1840 * 1190, now: 5.0)
        #expect(!next.isComputeOverloaded)
        #expect(next.tier == 2)
    }
}
