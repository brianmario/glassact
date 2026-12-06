import Foundation
public import GlassActAV1

/// Runtime-adaptive effort and pipeline-depth policy for `HybridRegionEncoder` (§4.6).
///
/// `AV1HybridEncoder`'s default speed cutoffs (`NewPictureEffort.standard.minSuperblocks = 2400`,
/// `learnedPruneMinSuperblocks = 900`, `maxPendingFrames = 3`) were calibrated on an M4 Pro
/// (20 GPU cores, 14 CPU cores). On smaller Apple-silicon GPUs (e.g. 7/8-core M1) or under heavy
/// GPU contention, sub-5K regions (`3682×2380` = 2,204 SBs; `1840×1190` = 551 SBs) fall below
/// those floors and run full-weight analysis, RDOQ, CDEF, and 3-frame queuing — dropping to
/// 5–14 fps with 100–480 ms encode latency.
///
/// Tracks actual per-frame work time (the steady-state throughput bottleneck
/// `max(analysis + filtersGPU, closedLoop + filters, writer)` for inter frames, independent of
/// pipeline queue wait; `analysis + wall` for key frames) on substantial frames only so quiet
/// blinking-caret updates never bounce a slow GPU back to full effort.
///
/// - **Tier 0 (`standard`):** unchanged `AV1HybridEncoder` defaults; `maxPendingFrames = 3`.
///   Fast Macs (M4 Pro / M5 Studio, ~13–17 ms at 5K) stay here permanently with bit-identical output.
/// - **Tier 1 (`fast`):** `AV1HybridEncoder.EffortProfile.fast` (`minSuperblocks = 0`, learned
///   pruning down to 200 SBs, fast inter triggers at > 20 % or ≥ 200 coded SBs, fast square-only
///   key frames without RDOQ/CDEF); `maxPendingFrames = 2`.
/// - **Tier 2 (`fastest`):** `AV1HybridEncoder.EffortProfile.fastest` (skips 4×4/8×8 immediately,
///   disables angle deltas and closed-loop luma tx-type search, `0x1240` key frames);
///   `maxPendingFrames = 2` (or `1` when work exceeds 75 ms to eliminate extra pipeline lag).
///
/// Pure value type; `HybridRegionEncoder` owns it under `rateLock`.
public struct AdaptiveEffortPolicy: Sendable, Equatable {
    /// Inter-frame work EWMA thresholds (milliseconds) for stepping up and recovering.
    public static let tier1EnterMS = 26.0
    public static let tier1ImmediateMS = 50.0
    public static let tier2EnterMS = 42.0
    public static let tier2ImmediateMS = 75.0
    public static let tier1RecoverMS = 14.0
    public static let tier2RecoverMS = 20.0
    /// Key-frame total encode thresholds (milliseconds) and per-superblock cost floors (ms/SB)
    /// for immediate step-up: pairing both separates a slow GPU (M1: 167–272 µs/SB across
    /// 1840×1190…5080×2502) from a dense 5K key frame on M4 Pro (~44 µs/SB at 140 ms / 3,200 SBs).
    public static let keyTier1MS = 100.0
    public static let keyTier1MSPerSB = 0.095
    public static let keyTier2MS = 260.0
    public static let keyTier2MSPerSB = 0.110
    /// Consecutive substantial inter frames needed to step up / step down.
    public static let slowFramesToStepUp = 2
    public static let fastFramesToRecover = 8
    /// Hold time (seconds) after stepping up before stepping down is allowed.
    public static let recoverHoldSeconds = 5.0
    /// Minimum coded share or coded 64×64 count for an inter frame to count as substantial.
    public static let substantialMinShare = 0.20
    public static let substantialMinCodedSBs = 180
    /// Inter-frame work EWMA threshold above which pipeline depth drops to 1 (newest-wins latency).
    public static let singlePendingMS = 75.0
    /// Inter-frame work EWMA threshold below which Tier 0 keeps 3 frames in flight.
    public static let triplePendingMaxMS = 30.0

    /// Current effort tier: 0 = standard defaults, 1 = fast, 2 = fastest.
    public private(set) var tier = 0
    /// Smoothed per-frame throughput bottleneck time (ms) on substantial inter frames (0 until measured).
    public private(set) var interWorkMS = 0.0
    private var slowStreak = 0
    private var fastStreak = 0
    private var lastStepUpTime = -Double.infinity

    public init() {}

    /// Per-picture effort profile for the current tier (`nil` in Tier 0 = encoder's untouched defaults).
    public var profile: AV1HybridEncoder.EffortProfile? {
        switch tier {
        case 0: nil
        case 1: .fast
        default: .fastest
        }
    }

    /// Adaptive pipeline depth (`HybridRegionEncoder.maxPendingFrames`): 3 when keeping up in Tier 0,
    /// 2 when compute-constrained (1 GPU + 1 CPU overlapped), 1 when severely overloaded (≥ 75 ms/frame).
    public var maxPendingFrames: Int {
        if tier == 0 && interWorkMS < Self.triplePendingMaxMS { return 3 }
        if tier >= 2 && interWorkMS >= Self.singlePendingMS { return 1 }
        return 2
    }

    /// Seeds a newly formed region's policy from the last region on the same shared encoder so
    /// repeated formations on a slow GPU skip paying another 400 ms Tier-0 key frame, while
    /// stepping down one tier if auto-scale sharply reduced the region's pixel count.
    public mutating func seed(from previous: AdaptiveEffortPolicy, previousPixels: Int, newPixels: Int, now: Double) {
        guard previous.tier > 0, previousPixels > 0, newPixels > 0 else { return }
        if newPixels * 4 >= previousPixels * 3 {
            tier = previous.tier
            interWorkMS = previous.interWorkMS
            lastStepUpTime = now
        } else if previous.tier >= 2 && newPixels * 5 >= previousPixels {
            tier = 1
            interWorkMS = 0
            lastStepUpTime = now
        }
    }

    /// Observes one written frame's timing (`AV1HybridEncoder.Timing`) and updates `tier` / `interWorkMS`.
    public mutating func observe(key: Bool, superblocks: Int, codedShare: Double,
                                 timing: AV1HybridEncoder.Timing, now: Double) {
        if key {
            let keyMS = (timing.analysis + timing.wall) * 1000
            observeKey(milliseconds: keyMS, superblocks: superblocks, now: now)
            return
        }
        let codedSBs = Int((Double(max(1, superblocks)) * max(0, min(1, codedShare))).rounded())
        guard codedShare >= Self.substantialMinShare || codedSBs >= Self.substantialMinCodedSBs else {
            return
        }
        let gpuMS = (timing.analysis + timing.filtersGPU) * 1000
        let cpuFinishMS = (timing.closedLoop + timing.filters) * 1000
        let writerMS = timing.writer * 1000
        let workMS = max(gpuMS, max(cpuFinishMS, writerMS))
        observeSubstantialInter(milliseconds: workMS, now: now)
    }

    /// Direct observation hook for deterministic unit tests.
    public mutating func observeKey(milliseconds keyMS: Double, superblocks: Int, now: Double) {
        guard keyMS > 0, superblocks > 0 else { return }
        let msPerSB = keyMS / Double(superblocks)
        let target: Int
        if keyMS >= Self.keyTier2MS && msPerSB >= Self.keyTier2MSPerSB {
            target = 2
        } else if keyMS >= Self.keyTier1MS && msPerSB >= Self.keyTier1MSPerSB {
            target = 1
        } else {
            return
        }
        if target > tier {
            tier = target
            slowStreak = 0
            fastStreak = 0
            lastStepUpTime = now
        }
    }

    /// Direct observation hook for deterministic unit tests.
    public mutating func observeSubstantialInter(milliseconds workMS: Double, now: Double) {
        guard workMS > 0 else { return }
        interWorkMS = interWorkMS == 0 ? workMS : interWorkMS * 0.65 + workMS * 0.35

        switch tier {
        case 0:
            if workMS >= Self.tier2ImmediateMS {
                stepUp(to: 2, now: now)
            } else if workMS >= Self.tier1ImmediateMS {
                stepUp(to: 1, now: now)
            } else if interWorkMS >= Self.tier1EnterMS {
                slowStreak += 1
                if slowStreak >= Self.slowFramesToStepUp { stepUp(to: 1, now: now) }
            } else {
                slowStreak = 0
            }
        case 1:
            if workMS >= Self.tier2ImmediateMS {
                stepUp(to: 2, now: now)
            } else if interWorkMS >= Self.tier2EnterMS {
                slowStreak += 1
                fastStreak = 0
                if slowStreak >= Self.slowFramesToStepUp { stepUp(to: 2, now: now) }
            } else {
                slowStreak = 0
                if interWorkMS <= Self.tier1RecoverMS && now - lastStepUpTime >= Self.recoverHoldSeconds {
                    fastStreak += 1
                    if fastStreak >= Self.fastFramesToRecover {
                        tier = 0
                        fastStreak = 0
                    }
                } else {
                    fastStreak = 0
                }
            }
        default:
            slowStreak = 0
            if interWorkMS <= Self.tier2RecoverMS && now - lastStepUpTime >= Self.recoverHoldSeconds {
                fastStreak += 1
                if fastStreak >= Self.fastFramesToRecover {
                    tier = 1
                    fastStreak = 0
                    lastStepUpTime = now  // require another hold window before dropping all the way to 0
                }
            } else {
                fastStreak = 0
            }
        }
    }

    private mutating func stepUp(to next: Int, now: Double) {
        tier = next
        slowStreak = 0
        fastStreak = 0
        lastStepUpTime = now
    }
}
