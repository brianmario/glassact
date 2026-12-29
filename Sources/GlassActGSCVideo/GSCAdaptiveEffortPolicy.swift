import Foundation
import GlassActGSCC

/// Runtime-adaptive effort, chroma-subsampling, pipeline-depth, and overload-detection policy for
/// `GSCRegionEncoder` (§4.6).
///
/// Fast Apple-silicon GPUs (M4 Pro / M-series Pro/Max/Ultra, `~4–18 ms` at 5K on screen workloads)
/// stay in **Tier 0** (`0` extra rate flags, `maxPendingFrames = 3`, post-motion refine enabled,
/// bit-identical to `main`). Base `Apple7` GPUs (7/8-core M1 / A14 with `<= 4` P-cores) seed a
/// resolution floor (`Tier 2` at `>= 1920×1080`, `Tier 1` below `1080p`) from frame 0 so they never
/// pay a multi-hundred-millisecond Tier-0 keyframe, while any GPU under sustained heavy load steps
/// up dynamically from observed per-frame encode time (`GGSCEncodeInfo.total_s`):
///
/// - **Tier 0 (`standard`):** full `4:4:4` adaptive chroma, Pin-Drop intra/inter IBC, 2D 8-tap qpel
///   motion search, checkerboard intra, full RDOQ, post-motion settle refine, `maxPendingFrames = 3`.
/// - **Tier 1 (`fast`):** keeps small partial UI updates (`< 8 %` changed `64×64` superblocks) in
///   full `4:4:4` + Tier-0 search while clamping larger inter updates and keyframes to `Sub420`
///   transform chroma + `GGSC_RATE_FLAG_EFFORT_FAST` (`4:4:4` `Palette8`/`Solid`/`PatchCache`
///   preserved, Key/Inter IBC skipped, zero-barrier UI split proxy); `maxPendingFrames = 2`;
///   post-motion settle refine remains enabled (running in `4:4:4` once motion pauses).
/// - **Tier 2 (`fastest`):** preserves `< 8 %` partial UI in full `4:4:4` and adds
///   `GGSC_RATE_FLAG_EFFORT_FASTEST` on larger updates/keyframes (integer MV, fast 1-candidate
///   quantization, postfilter dering skip); `maxPendingFrames = 2` while `interWorkMS < 85 ms` so
///   GPU+tokenization overlaps CPU rANS across desktop + PIP motion (`48–51 fps` scroll on
///   `2560×1440` M1), stepping down to `1` only when `interWorkMS >= 85 ms`; keeps one-shot
///   `180 ms` post-motion settle refine enabled (running in full `4:4:4` once motion pauses and
///   `framesPending == 0`); latches `isComputeOverloaded` after 4 consecutive substantial Tier-2
///   frames `>= 85 ms` (or 3-of-5 continuous `>= 65 ms` frames without `> 400 ms` idle pauses on
///   base `Apple7`) so `HostEngine` can hitlessly step the live region down to `AV1` or hardware `HEVC`.
///
/// Pure value type; `GSCRegionEncoder` owns it under `rateLock` and persists full-region snapshots
/// across region dissolves in `SharedSessionPool` (cleared by `releaseCachedResources()`).
public struct GSCAdaptiveEffortPolicy: Sendable, Equatable {
    /// Pixel threshold (`1920×1080`) separating base `Apple7` `floorTier = 1` from `floorTier = 2`.
    public static let fullHDPixels = 1920 * 1080
    /// Partial inter updates touching strictly less than `8 %` of `64×64` superblocks stay in full
    /// `4:4:4` transform chroma and Tier-0 search even when the session is in Tier 1 or Tier 2.
    public static let smallPartial444MaxShare = 0.08
    /// Minimum changed share (`20 %`) for an inter frame to update `interWorkMS` or tier transitions
    /// on `floorTier < 2` GPUs (keeping blinking carets and `< 8 %` `4:4:4` UI ticks neutral).
    public static let substantialMinShare = 0.20
    /// Minimum changed share (`8 %`, matching where Tier 2 engages), rolling 3-of-5 continuous-frame
    /// overload threshold (`65 ms`), and maximum true idle gap (`400 ms`, so `1 Hz` discrete page/tab
    /// flips do not accumulate a continuous-motion streak) on base `Apple7` (`floorTier >= 2`).
    public static let baseApple7SubstantialMinShare = 0.08
    public static let baseApple7OverloadFrameMS = 65.0
    public static let baseApple7OverloadWindowToLatch = 3
    public static let baseApple7OverloadMaxIdleGapSeconds = 0.40
    /// Tier-2 `maxPendingFrames` `2 -> 1` drop threshold (`85 ms`, matching `overloadFrameMS`) so
    /// `50–80 ms` PIP video frames do not serialize subsequent `24 ms` scrolling down to 1 slot.
    public static let tier2SinglePendingFrameMS = 85.0

    /// Inter-frame encode EWMA / immediate thresholds (milliseconds) for stepping up and recovering.
    /// Calibrated above M4 Pro 5K Tier-0 costs (`photos` 12.8 ms avg with single 55–68 ms discrete
    /// 100%-screen `q=24` page flips; `movie` 29.1 ms avg) so fast GPUs stay in Tier 0 bit-identical.
    public static let tier1EnterMS = 36.0
    public static let tier1ImmediateMS = 90.0
    public static let tier1SingleFrameMS = 180.0
    public static let tier2EnterMS = 52.0
    public static let tier2ImmediateMS = 120.0
    public static let tier2SingleFrameMS = 240.0
    public static let tier1RecoverMS = 15.0
    public static let tier2RecoverMS = 22.0
    /// Minimum changed-share divisor (`50 %`) used when projecting partial-frame encode times to
    /// full screen during recovery so GPU dispatch / strip overhead on `20–49 %` updates does not
    /// trap fast GPUs in Tier 1/2 while slow GPUs (`>= 12–14 ms` at `25 %` -> `>= 24–28 ms`) stay held.
    public static let recoveryProjectionMinShare = 0.50

    /// Key-frame total encode thresholds (milliseconds) paired with per-`64×64`-superblock cost
    /// floors (`ms / SB64`) so dense 5K keyframes on fast GPUs (`171 ms` `photos` = `0.048 ms/SB64`,
    /// `430 ms` `movie` grain = `0.119 ms/SB64`) stay in Tier 0 while slow GPUs step up on frame 0.
    public static let keyTier1MS = 180.0
    public static let keyTier1MSPerSB64 = 0.150
    public static let keyTier2MS = 320.0
    public static let keyTier2MSPerSB64 = 0.190

    /// Consecutive substantial inter frames required to step up, step down, or latch overload.
    public static let immediateFramesToStepUp = 2
    public static let slowFramesToStepUp = 3
    public static let fastFramesToRecover = 8
    public static let recoverHoldSeconds = 5.0
    /// Idle gap (`15 s` = `3 × recoverHoldSeconds`) after which a transient step-up on a
    /// non-base-`Apple7` GPU (`floorTier == 0`) decays by at most `1` tier on the next formation.
    public static let idleDecaySeconds = 15.0
    /// Longer idle gap (`60 s`, matching `SharedSessionPool.idleTrimAfter`) required before decaying
    /// a sustained slow-inter step-up by `1` tier on the next formation.
    public static let sustainedIdleDecaySeconds = 60.0
    public static let overloadFrameMS = 85.0
    public static let overloadFramesToLatch = 4

    /// Hardware floor tier (`0` on `Apple8+` / Pro-class GPUs; `1` or `2` on base `Apple7`).
    public private(set) var floorTier: Int
    /// Active effort tier (`0` = standard, `1` = fast, `2` = fastest; always `>= floorTier`).
    public private(set) var tier: Int
    /// Smoothed per-frame encode time (`ms`) on substantial inter frames (`0` until measured).
    public private(set) var interWorkMS = 0.0
    /// Latched `true` after `overloadFramesToLatch` consecutive substantial Tier-2 frames
    /// `>= overloadFrameMS` with `interWorkMS >= overloadFrameMS`.
    public private(set) var isComputeOverloaded = false
    /// True once `slowFramesToStepUp` consecutive substantial inter frames confirm a sustained GPU
    /// bottleneck (decaying after `sustainedIdleDecaySeconds` rather than `idleDecaySeconds`).
    public private(set) var isSustainedStepUp = false

    private var immediateStreak = 0
    private var immediateTier2Streak = 0
    private var sustainedConfirmStreak = 0
    private var slowStreak = 0
    private var fastStreak = 0
    private var overloadStreak = 0
    private var baseApple7OverloadMask: UInt8 = 0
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

    public static func maxPendingFrames(forTier tier: Int, interWorkMS: Double = 0) -> Int {
        switch tier {
        case ..<1: 3
        case 1: 2
        default: interWorkMS < tier2SinglePendingFrameMS ? 2 : 1
        }
    }

    public static func allowsPostMotionRefine(forTier tier: Int) -> Bool {
        _ = tier
        return true
    }

    public static func rateFlags(
        forTier tier: Int,
        isKey: Bool,
        isRefinePass: Bool = false,
        hasChangedMap: Bool,
        changedShare: Double
    ) -> UInt32 {
        guard tier >= 1 else { return 0 }
        if !isKey {
            if isRefinePass {
                // Heal `4:2:0` motion blocks back to full `4:4:4` (omitting `CLAMP_CHROMA_420`)
                // while retaining the tier's fast search/RDOQ effort flags so base `Apple7` /
                // Tier-2 GPUs never stall for ~1 s on a full-screen Tier-0 8-tap qpel + IBC pass.
                var refineFlags = UInt32(GGSC_RATE_FLAG_EFFORT_FAST)
                if tier >= 2 {
                    refineFlags |= UInt32(GGSC_RATE_FLAG_EFFORT_FASTEST)
                }
                return refineFlags
            }
            if hasChangedMap && changedShare < smallPartial444MaxShare {
                return 0
            }
        }
        var flags = UInt32(GGSC_RATE_FLAG_CLAMP_CHROMA_420 | GGSC_RATE_FLAG_EFFORT_FAST)
        if tier >= 2 {
            flags |= UInt32(GGSC_RATE_FLAG_EFFORT_FASTEST)
        }
        return flags
    }

    /// Pipeline depth (`3 → 2 → 2/1` across Tiers `0 → 1 → 2`, holding `2` in Tier 2 while
    /// `interWorkMS < 85 ms` so GPU+tokenize overlaps serial CPU rANS without 1-slot serialization).
    public var maxPendingFrames: Int {
        Self.maxPendingFrames(forTier: tier, interWorkMS: interWorkMS)
    }

    /// Post-motion non-sync settle refine (`k_enc_wake_refine_sbs`) runs across all tiers once still.
    public var allowsPostMotionRefine: Bool {
        Self.allowsPostMotionRefine(forTier: tier)
    }

    /// Rate/effort flags for the current `tier`, preserving full `4:4:4` on `< 8 %` partial UI updates.
    public func rateFlags(
        isKey: Bool,
        isRefinePass: Bool = false,
        hasChangedMap: Bool,
        changedShare: Double
    ) -> UInt32 {
        Self.rateFlags(
            forTier: tier,
            isKey: isKey,
            isRefinePass: isRefinePass,
            hasChangedMap: hasChangedMap,
            changedShare: changedShare
        )
    }

    /// Seeds a newly formed region's policy from the previous region on `SharedSessionPool`,
    /// preserving `lastStepUpTime` (so short `< 5 s` regions do not reset the recovery hold)
    /// and decaying stale transient step-ups on `floorTier == 0` GPUs after `idleDecaySeconds`,
    /// while never going below `floorTier`.
    public mutating func seed(
        from previous: GSCAdaptiveEffortPolicy,
        previousPixels: Int,
        newPixels: Int,
        now: Double
    ) {
        isComputeOverloaded = false
        overloadStreak = 0
        baseApple7OverloadMask = 0
        immediateStreak = 0
        immediateTier2Streak = 0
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
        let staleMetrics = previous.isComputeOverloaded
            || (now.isFinite && previous.lastObservedTime.isFinite
                && now - previous.lastObservedTime >= Self.idleDecaySeconds)
        if carryMetrics && !staleMetrics && seededTier == previous.tier {
            interWorkMS = previous.interWorkMS
            fastStreak = previous.fastStreak
        } else {
            interWorkMS = 0
        }
    }

    /// Observes a keyframe's encode duration (`ms`) and `64×64` superblock count.
    public mutating func observeKey(milliseconds keyMS: Double, superblocks64: Int, now: Double) {
        guard keyMS > 0, superblocks64 > 0 else { return }
        if now.isFinite {
            lastObservedTime = max(lastObservedTime, now)
        }
        let msPerSB = keyMS / Double(superblocks64)
        let target: Int
        if keyMS >= Self.keyTier2MS && msPerSB >= Self.keyTier2MSPerSB64 {
            target = 2
        } else if keyMS >= Self.keyTier1MS && msPerSB >= Self.keyTier1MSPerSB64 {
            target = 1
        } else {
            return
        }
        if target > tier {
            stepUp(to: target, now: now)
        }
    }

    /// Observes an inter frame's encode duration (`ms`), changed superblock fraction (`0...1`),
    /// and the tier at which it was encoded. Updates `tier`, `interWorkMS`, and `isComputeOverloaded`.
    public mutating func observeInter(
        milliseconds workMS: Double,
        codedShare: Double = 1.0,
        encodedAtTier: Int? = nil,
        allowRecovery: Bool = true,
        now: Double
    ) {
        let minShare = floorTier >= 2 ? Self.baseApple7SubstantialMinShare : Self.substantialMinShare
        guard workMS > 0, codedShare >= minShare else { return }
        let prevObservedTime = lastObservedTime
        if now.isFinite {
            lastObservedTime = max(lastObservedTime, now)
        }
        // True idle stillness before this frame started encoding (`elapsed - workSeconds`):
        // discrete 1 Hz page/tab flips (`~75 ms` spaced `1.0 s` apart -> `~0.92 s > 0.40 s` idle)
        // clear the continuous-motion overload window, whereas back-to-back overloaded frames of
        // any duration (even `750 ms` back-to-back -> `0.0 s <= 0.40 s` idle) stay continuous.
        if now.isFinite, prevObservedTime.isFinite {
            let idleBeforeFrame = (now - prevObservedTime) - (workMS / 1000.0)
            if idleBeforeFrame > Self.baseApple7OverloadMaxIdleGapSeconds {
                baseApple7OverloadMask = 0
                overloadStreak = 0
                if floorTier >= 2 {
                    interWorkMS = 0
                }
            }
        }
        let clampedShare = min(1.0, codedShare)
        let activeEncodedTier = encodedAtTier ?? tier
        if floorTier >= 2 || codedShare >= Self.substantialMinShare {
            interWorkMS = interWorkMS == 0 ? workMS : interWorkMS * 0.65 + workMS * 0.35
        }

        if activeEncodedTier >= 2 {
            if floorTier >= 2 {
                let slowSample: UInt8 = workMS >= Self.baseApple7OverloadFrameMS ? 1 : 0
                baseApple7OverloadMask = ((baseApple7OverloadMask << 1) | slowSample) & 0x1F
                if baseApple7OverloadMask.nonzeroBitCount >= Self.baseApple7OverloadWindowToLatch
                    && interWorkMS >= Self.baseApple7OverloadFrameMS {
                    isComputeOverloaded = true
                    isSustainedStepUp = true
                }
            }
            if codedShare >= Self.substantialMinShare {
                if workMS >= Self.overloadFrameMS {
                    overloadStreak += 1
                    if overloadStreak >= Self.overloadFramesToLatch && interWorkMS >= Self.overloadFrameMS {
                        isComputeOverloaded = true
                        isSustainedStepUp = true
                    }
                } else {
                    overloadStreak = 0
                }
            }
        } else {
            overloadStreak = 0
            baseApple7OverloadMask = 0
        }

        guard codedShare >= Self.substantialMinShare else { return }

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

        let projectedFullMS = workMS / max(Self.recoveryProjectionMinShare, clampedShare)
        let canRecover = allowRecovery
            && !isComputeOverloaded
            && (now - lastStepUpTime >= Self.recoverHoldSeconds)

        let neededImmediate = floorTier == 0 ? Self.immediateFramesToStepUp : 1

        switch tier {
        case 0:
            immediateTier2Streak = workMS >= Self.tier2ImmediateMS ? immediateTier2Streak + 1 : 0
            immediateStreak = workMS >= Self.tier1ImmediateMS ? immediateStreak + 1 : 0
            if workMS >= Self.tier2SingleFrameMS || immediateTier2Streak >= neededImmediate {
                stepUp(to: 2, sustained: false, now: now)
            } else if workMS >= Self.tier1SingleFrameMS || immediateStreak >= neededImmediate {
                stepUp(to: 1, sustained: false, now: now)
            } else if workMS >= Self.tier1EnterMS && interWorkMS >= Self.tier1EnterMS {
                slowStreak += 1
                if slowStreak >= Self.slowFramesToStepUp {
                    stepUp(to: 1, sustained: true, now: now)
                }
            } else {
                slowStreak = 0
            }
        case 1:
            immediateTier2Streak = workMS >= Self.tier2ImmediateMS ? immediateTier2Streak + 1 : 0
            immediateStreak = 0
            if workMS >= Self.tier2SingleFrameMS || immediateTier2Streak >= neededImmediate {
                stepUp(to: 2, sustained: isSustainedStepUp, now: now)
            } else if workMS >= Self.tier2EnterMS && interWorkMS >= Self.tier2EnterMS {
                slowStreak += 1
                fastStreak = 0
                if slowStreak >= Self.slowFramesToStepUp {
                    stepUp(to: 2, sustained: true, now: now)
                }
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
            immediateStreak = 0
            immediateTier2Streak = 0
            slowStreak = 0
            if canRecover && tier > floorTier
                && interWorkMS <= Self.tier2RecoverMS
                && projectedFullMS <= Self.tier2RecoverMS {
                fastStreak += 1
                if fastStreak >= Self.fastFramesToRecover {
                    tier = max(floorTier, 1)
                    if tier == floorTier { isSustainedStepUp = false }
                    fastStreak = 0
                    lastStepUpTime = now
                }
            } else {
                fastStreak = 0
            }
        }
    }

    private mutating func stepUp(to next: Int, sustained: Bool = false, now: Double) {
        let clamped = min(2, max(floorTier, next))
        if clamped != tier {
            interWorkMS = 0
        }
        tier = clamped
        if sustained && clamped > floorTier {
            isSustainedStepUp = true
        }
        immediateStreak = 0
        immediateTier2Streak = 0
        sustainedConfirmStreak = 0
        slowStreak = 0
        fastStreak = 0
        overloadStreak = 0
        baseApple7OverloadMask = 0
        lastStepUpTime = now
    }
}

/// Whether the encoder has stayed behind 60 frames a second of changes: a running sum of what each
/// inter frame's encode took over the 16.7 ms between two frames, less what the quick ones gave back.
///
/// Prefer Smooth Motion then lets 2 frames wait instead of 3 (§4.6). While the encoder is behind, the
/// third only adds a frame's encode to every frame's latency; while it keeps up on average, the third
/// carries it over a burst of 3 or 4 slow frames (a page flip), so the sum has to outgrow those.
public struct GSCBacklog: Sendable, Equatable {
    public static let frameMS = 1000.0 / 60
    /// Behind from here: about 9 frames of dense 5K maps, 12-19 of film on an M4 Pro. Bursts in
    /// `photos` and scrolling stay under it, not under 100 ms (BENCHMARKS 2026-12-28).
    public static let enterMS = 150.0
    /// The sum's ceiling, so a long film doesn't take as long to forget.
    public static let maxMS = 2 * enterMS
    /// A pause longer than this counts as time to catch up.
    public static let idleGapMS = 100.0
    /// The most frames in the encoder while behind.
    public static let maxPendingFrames = 2

    public private(set) var behindMS = 0.0
    /// True from `enterMS` until the sum is back to 0.
    public private(set) var isBehind = false
    private var lastSeconds: Double?

    public init() {}

    /// An inter frame encoded in `milliseconds`, finished at `now` (seconds, monotonic).
    public mutating func observe(milliseconds: Double, now: Double) {
        if let last = lastSeconds {
            let idle = (now - last) * 1000 - milliseconds
            if idle > Self.idleGapMS { behindMS = max(0, behindMS - idle) }
        }
        lastSeconds = now
        behindMS = min(Self.maxMS, max(0, behindMS + milliseconds - Self.frameMS))
        if behindMS >= Self.enterMS { isBehind = true } else if behindMS == 0 { isBehind = false }
    }
}

/// What an inter frame costs lately: the median encode of the last 32, so a page flip's few slow
/// frames don't count (`VideoRegionEncoder.recentFrameUS`). No allocation once made.
struct GSCFrameCost {
    static let window = 32
    private var ring = [UInt32](repeating: 0, count: window)
    private var sorted = [UInt32](repeating: 0, count: window)
    private var count = 0

    /// 0 until the window is full.
    private(set) var medianUS = 0

    mutating func observe(milliseconds: Double) {
        let new = UInt32(min(1e9, max(0, milliseconds * 1000)))
        let old = ring[count % Self.window]
        ring[count % Self.window] = new
        // `sorted` starts as all zeros, so the slot this frame takes always holds `old`.
        var i = sorted.firstIndex(of: old) ?? 0
        while i + 1 < Self.window, sorted[i + 1] < new { sorted[i] = sorted[i + 1]; i += 1 }
        while i > 0, sorted[i - 1] > new { sorted[i] = sorted[i - 1]; i -= 1 }
        sorted[i] = new
        count += 1
        if count >= Self.window { medianUS = Int(sorted[Self.window / 2]) }
    }

    mutating func reset() {
        for i in 0..<Self.window { (ring[i], sorted[i]) = (0, 0) }
        (count, medianUS) = (0, 0)
    }
}
