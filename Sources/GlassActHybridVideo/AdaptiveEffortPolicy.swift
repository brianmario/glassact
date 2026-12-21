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
    /// Pixel threshold (`1920×1080`) separating base `Apple7` `floorTier = 1` from `floorTier = 2`.
    public static let fullHDPixels = 1920 * 1080
    /// Inter-frame work EWMA thresholds (milliseconds) for stepping up and recovering.
    public static let tier1EnterMS = 26.0
    public static let tier1ImmediateMS = 50.0
    public static let tier2EnterMS = 42.0
    public static let tier2ImmediateMS = 75.0
    public static let tier1RecoverMS = 14.0
    public static let tier2RecoverMS = 20.0
    /// Minimum changed-share divisor (`50 %`) used when projecting partial-frame encode times to
    /// full screen during recovery so fixed dispatch overhead on `20–49 %` updates does not trap
    /// fast GPUs in Tier 1/2 while slow GPUs (`>= 14–15 ms` at `25 %` -> `>= 28–30 ms`) stay held.
    public static let recoveryProjectionMinShare = 0.50
    /// Key-frame total encode thresholds (milliseconds) and per-superblock cost floors (ms/SB)
    /// for immediate step-up: pairing both separates a slow GPU (M1: 110–272 µs/SB across
    /// 1840×1190…5080×2502) from a dense 5K key frame on M4 Pro (~44 µs/SB at 140 ms / 3,200 SBs).
    public static let keyTier1MS = 100.0
    public static let keyTier1MSPerSB = 0.095
    public static let keyTier2MS = 220.0
    public static let keyTier2MSPerSB = 0.105
    /// Weight applied to serial `gpu + cpu + writer` latency alongside the pipelined stage
    /// bottleneck `max(gpu, cpu, writer)`: on M4 Pro 5K (~35 ms total → 21 ms) this stays below
    /// `tier1EnterMS`, while on a base M1 at `3682×2380` in Tier 1 (~38 ms GPU + 38 ms CPU =
    /// 76 ms serial → 45.6 ms) it escalates to Tier 2 instead of sitting at 71–93 ms `venc`.
    public static let serialLatencyWeight = 0.60
    /// Consecutive substantial inter frames needed to step up / step down.
    public static let slowFramesToStepUp = 2
    public static let fastFramesToRecover = 8
    /// Hold time (seconds) after stepping up before stepping down is allowed.
    public static let recoverHoldSeconds = 5.0
    /// Idle gap (`15 s` = `3 × recoverHoldSeconds`) after which a transient step-up on a
    /// non-base-`Apple7` GPU (`floorTier == 0`) decays by at most `1` tier on the next formation.
    public static let idleDecaySeconds = 15.0
    /// Longer idle gap (`60 s`) required before decaying a sustained slow-inter step-up by `1` tier.
    public static let sustainedIdleDecaySeconds = 60.0
    /// Minimum coded share or coded 64×64 count for an inter frame to count as substantial.
    public static let substantialMinShare = 0.20
    public static let substantialMinCodedSBs = 180
    /// Inter-frame work EWMA threshold above which pipeline depth drops to 1 (newest-wins latency).
    public static let singlePendingMS = 75.0
    /// Inter-frame work EWMA threshold below which Tier 0 keeps 3 frames in flight.
    public static let triplePendingMaxMS = 30.0
    /// Sustained Tier-2 inter-frame overload bar (`85 ms`) and consecutive frame count (`4`)
    /// latching `isComputeOverloaded` so `HostEngine` steps the live region down hitlessly to `HEVC`.
    public static let overloadFrameMS = 85.0
    public static let overloadFramesToLatch = 4

    /// Hardware floor tier (`0` on `Apple8+` / Pro-class GPUs; `1` or `2` on base `Apple7`).
    public private(set) var floorTier: Int
    /// Current effort tier: 0 = standard defaults, 1 = fast, 2 = fastest (always `>= floorTier`).
    public private(set) var tier: Int
    /// Smoothed per-frame throughput bottleneck time (ms) on substantial inter frames (0 until measured).
    public private(set) var interWorkMS = 0.0
    /// Latched `true` after `overloadFramesToLatch` consecutive substantial Tier-2 frames
    /// `>= overloadFrameMS` with `interWorkMS >= overloadFrameMS`.
    public private(set) var isComputeOverloaded = false
    /// True once `slowFramesToStepUp` consecutive substantial inter frames confirm a sustained GPU
    /// bottleneck (decaying after `sustainedIdleDecaySeconds` rather than `idleDecaySeconds`).
    public private(set) var isSustainedStepUp = false
    private var sustainedConfirmStreak = 0
    private var slowStreak = 0
    private var fastStreak = 0
    private var overloadStreak = 0
    private var lastStepUpTime = -Double.infinity
    private var lastObservedTime = -Double.infinity

    public init(isBaseApple7: Bool = false, pixels: Int = 0) {
        let floor = Self.floorTier(isBaseApple7: isBaseApple7, pixels: pixels)
        self.floorTier = floor
        self.tier = floor
    }

    public static func floorTier(isBaseApple7: Bool, pixels: Int) -> Int {
        guard isBaseApple7 else { return 0 }
        return pixels >= fullHDPixels ? 2 : 1
    }

    /// Per-picture effort profile for the current tier (`nil` in Tier 0 = encoder's untouched defaults).
    public var profile: AV1HybridEncoder.EffortProfile? {
        switch tier {
        case 0: nil
        case 1: .fast
        default: .fastest
        }
    }

    /// Adaptive pipeline depth (`HybridRegionEncoder.maxPendingFrames`): 3 when keeping up in Tier 0,
    /// 2 when compute-constrained (1 GPU + 1 CPU overlapped), 1 immediately when seeded at
    /// `floorTier >= 2` (base `Apple7` `>= 1080p`) or when severely overloaded (≥ 75 ms/frame).
    public var maxPendingFrames: Int {
        if tier == 0 && interWorkMS < Self.triplePendingMaxMS { return 3 }
        if tier >= 2 && (floorTier >= 2 || interWorkMS >= Self.singlePendingMS) { return 1 }
        return 2
    }

    /// Seeds a newly formed region's policy from the last region on the same shared encoder so
    /// repeated formations on a slow GPU skip paying another 400 ms Tier-0 key frame, preserving
    /// `lastStepUpTime` across short dissolves and decaying stale transient step-ups on `floorTier == 0`
    /// GPUs after `idleDecaySeconds` (never below `floorTier`).
    public mutating func seed(from previous: AdaptiveEffortPolicy, previousPixels: Int, newPixels: Int, now: Double) {
        isComputeOverloaded = false
        overloadStreak = 0
        sustainedConfirmStreak = 0
        slowStreak = 0
        fastStreak = 0
        lastObservedTime = previous.lastObservedTime
        guard previous.tier > 0, previousPixels > 0, newPixels > 0 else {
            tier = floorTier
            isSustainedStepUp = false
            interWorkMS = 0
            return
        }
        var seededTier: Int
        var carryMetrics = false
        if newPixels * 4 >= previousPixels * 3 {
            seededTier = max(floorTier, previous.tier)
            carryMetrics = true
        } else if previous.tier >= 2 && newPixels * 5 >= previousPixels {
            seededTier = max(floorTier, 1)
        } else {
            tier = floorTier
            isSustainedStepUp = false
            interWorkMS = 0
            return
        }
        let decayInterval = previous.isSustainedStepUp ? Self.sustainedIdleDecaySeconds : Self.idleDecaySeconds
        if !previous.isComputeOverloaded,
           seededTier > floorTier,
           previous.lastObservedTime.isFinite,
           now - previous.lastObservedTime >= decayInterval {
            seededTier = max(floorTier, seededTier - 1)
            if now.isFinite {
                lastObservedTime = max(previous.lastObservedTime, now)
            }
        }
        tier = seededTier
        isSustainedStepUp = seededTier > floorTier ? previous.isSustainedStepUp : false
        if seededTier > floorTier {
            lastStepUpTime = previous.lastStepUpTime
        }
        if carryMetrics && seededTier == previous.tier {
            interWorkMS = previous.interWorkMS
            fastStreak = previous.fastStreak
        } else {
            interWorkMS = 0
        }
    }

    /// Observes one written frame's timing (`AV1HybridEncoder.Timing`) and updates `tier` / `interWorkMS` /
    /// `isComputeOverloaded`. Pass `allowRecovery: false` while coding reduced-size frames so quarter-pixel
    /// frame times never trick a slow GPU into stepping down before returning to full size.
    public mutating func observe(key: Bool, superblocks: Int, codedShare: Double,
                                 timing: AV1HybridEncoder.Timing,
                                 encodedAtTier: Int? = nil,
                                 allowRecovery: Bool = true, now: Double) {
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
        let bottleneckMS = max(gpuMS, max(cpuFinishMS, writerMS))
        let totalMS = gpuMS + cpuFinishMS + writerMS
        let workMS = max(bottleneckMS, totalMS * Self.serialLatencyWeight)
        observeSubstantialInter(milliseconds: workMS, codedShare: codedShare,
                                encodedAtTier: encodedAtTier,
                                allowRecovery: allowRecovery, now: now)
    }

    /// Direct observation hook for deterministic unit tests.
    public mutating func observeKey(milliseconds keyMS: Double, superblocks: Int, now: Double) {
        guard keyMS > 0, superblocks > 0 else { return }
        if now.isFinite {
            lastObservedTime = max(lastObservedTime, now)
        }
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
            stepUp(to: target, now: now)
        }
    }

    /// Direct observation hook for deterministic unit tests.
    public mutating func observeSubstantialInter(milliseconds workMS: Double,
                                                 codedShare: Double = 1.0,
                                                 encodedAtTier: Int? = nil,
                                                 allowRecovery: Bool = true,
                                                 now: Double) {
        guard workMS > 0 else { return }
        if now.isFinite && codedShare >= Self.substantialMinShare {
            lastObservedTime = max(lastObservedTime, now)
        }
        let activeEncodedTier = encodedAtTier ?? tier
        interWorkMS = interWorkMS == 0 ? workMS : interWorkMS * 0.65 + workMS * 0.35

        if activeEncodedTier >= 2 {
            if workMS >= Self.overloadFrameMS {
                overloadStreak += 1
                if overloadStreak >= Self.overloadFramesToLatch && interWorkMS >= Self.overloadFrameMS {
                    isComputeOverloaded = true
                    isSustainedStepUp = true
                }
            } else {
                overloadStreak = 0
            }
        } else {
            overloadStreak = 0
        }

        if tier > floorTier {
            if workMS >= Self.tier1EnterMS {
                sustainedConfirmStreak += 1
                if sustainedConfirmStreak >= Self.slowFramesToStepUp {
                    isSustainedStepUp = true
                }
            } else {
                sustainedConfirmStreak = 0
            }
        } else {
            sustainedConfirmStreak = 0
        }

        // A 25 % partial window taking 15 ms projects (at >= 50 % divisor) to 30 ms > 20 ms;
        // require projected full-frame work to stay under the recovery bar too
        // so corner updates never drop a slow GPU out of Tier 2.
        let projectedFullMS = workMS / max(Self.recoveryProjectionMinShare, min(1.0, codedShare))
        let canRecover = allowRecovery
            && !isComputeOverloaded
            && now - lastStepUpTime >= Self.recoverHoldSeconds

        switch tier {
        case 0:
            if workMS >= Self.tier2ImmediateMS {
                stepUp(to: 2, sustained: false, now: now)
            } else if workMS >= Self.tier1ImmediateMS {
                stepUp(to: 1, sustained: false, now: now)
            } else if workMS >= Self.tier1EnterMS && interWorkMS >= Self.tier1EnterMS {
                slowStreak += 1
                if slowStreak >= Self.slowFramesToStepUp { stepUp(to: 1, sustained: true, now: now) }
            } else {
                slowStreak = 0
            }
        case 1:
            if workMS >= Self.tier2ImmediateMS {
                stepUp(to: 2, sustained: isSustainedStepUp, now: now)
            } else if workMS >= Self.tier2EnterMS && interWorkMS >= Self.tier2EnterMS {
                slowStreak += 1
                fastStreak = 0
                if slowStreak >= Self.slowFramesToStepUp { stepUp(to: 2, sustained: true, now: now) }
            } else {
                slowStreak = 0
                if canRecover && tier > floorTier
                    && interWorkMS <= Self.tier1RecoverMS
                    && projectedFullMS <= Self.tier1RecoverMS {
                    fastStreak += 1
                    if fastStreak >= Self.fastFramesToRecover {
                        tier = max(floorTier, 0)
                        if tier == floorTier { isSustainedStepUp = false }
                        fastStreak = 0
                    }
                } else {
                    fastStreak = 0
                }
            }
        default:
            slowStreak = 0
            if canRecover && tier > floorTier
                && interWorkMS <= Self.tier2RecoverMS
                && projectedFullMS <= Self.tier2RecoverMS {
                fastStreak += 1
                if fastStreak >= Self.fastFramesToRecover {
                    tier = max(floorTier, 1)
                    if tier == floorTier { isSustainedStepUp = false }
                    fastStreak = 0
                    lastStepUpTime = now  // require another hold window before dropping all the way to 0
                }
            } else {
                fastStreak = 0
            }
        }
    }

    private mutating func stepUp(to next: Int, sustained: Bool = false, now: Double) {
        let clamped = min(2, max(floorTier, next))
        tier = clamped
        if sustained && clamped > floorTier {
            isSustainedStepUp = true
        }
        sustainedConfirmStreak = 0
        slowStreak = 0
        fastStreak = 0
        overloadStreak = 0
        lastStepUpTime = now
    }
}
