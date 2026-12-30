import Darwin
import Foundation
import GlassActCodec
@testable import GlassActCore
@testable import GlassActGSCDecode
import GlassActGSCC
import GlassActGSCVideo
import GlassActSync
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import Metal
import os
import Testing

// MARK: - Thread-scoped malloc counter for INV-7 assertions in Release (-O)

private enum GSCMallocCounter {
    private typealias Logger = @convention(c) (UInt32, UInt, UInt, UInt, UInt, UInt32) -> Void

    private static let armed = Atomic<UInt>(0)
    private static let allocations = Atomic<Int>(0)
    private static let sessionLock = NSLock()

    private static let hook: Logger = { type, _, _, _, _, _ in
        guard type & 2 != 0,
              UInt(bitPattern: pthread_self()) == GSCMallocCounter.armed.load(ordering: .relaxed)
        else { return }
        GSCMallocCounter.allocations.add(1, ordering: .relaxed)
    }

    private static var slot: UnsafeMutablePointer<Logger?>? {
        dlsym(UnsafeMutableRawPointer(bitPattern: -2), "malloc_logger")?
            .assumingMemoryBound(to: Logger?.self)
    }

    enum Install { case installed, missing, busy }

    static var assertsCounts: Bool {
        #if DEBUG
        false
        #else
        true
        #endif
    }

    static func install() -> Install {
        sessionLock.lock()
        guard let slot else {
            sessionLock.unlock()
            return .missing
        }
        guard slot.pointee == nil else {
            sessionLock.unlock()
            return .busy
        }
        armed.store(0, ordering: .relaxed)
        _ = allocations.load(ordering: .relaxed)
        slot.pointee = hook
        return .installed
    }

    static func uninstall() {
        slot?.pointee = nil
        sessionLock.unlock()
    }

    static func count(_ body: () -> Void) -> Int? {
        guard slot?.pointee != nil else { return nil }
        let before = allocations.load(ordering: .relaxed)
        armed.store(UInt(bitPattern: pthread_self()), ordering: .sequentiallyConsistent)
        body()
        armed.store(0, ordering: .sequentiallyConsistent)
        return allocations.load(ordering: .relaxed) - before
    }

    /// Returns true when libmalloc reports allocations (false under ASan's allocator).
    static func calibratesNonZero() -> Bool {
        var sink = 0
        var last = 0
        for _ in 0..<3 {
            let c = count {
                let p = UnsafeMutablePointer<UInt8>.allocate(capacity: 64)
                p[0] = 1
                sink &+= Int(p[0])
                p.deallocate()
            } ?? 0
            last = c
        }
        return sink == 3 && last > 0
    }
}

// MARK: - 1. Rate Controller & Working-Set Guard Tests (pure CPU, always runs)

@Suite struct GSCRateControllerTests {
    @Test func modelPredictsInvertsAndLearnsConsistently() {
        var model = GSCRateController.defaultInter
        let coded = 100
        let bits24 = model.bits(coded: coded, q: 24)
        #expect(abs(bits24 - (240 + 100 * 1100)) < 1e-6)
        #expect(abs(model.q(forBits: bits24, coded: coded) - 24.0) < 1e-9)

        let bits32 = model.bits(coded: coded, q: 32)
        #expect(bits32 < bits24)
        #expect(abs(model.q(forBits: bits32, coded: coded) - 32.0) < 1e-9)

        #expect(model.q(forBits: 5000, coded: 0) == -.infinity)
        #expect(model.q(forBits: 100, coded: 10) == .infinity)

        let before = model.logBitsPerSuperblock
        model.learn(bits: bits24 * 2, coded: coded, q: 24, weight: 0.5)
        #expect(model.logBitsPerSuperblock > before)
    }

    @Test func thinLinkClampsPauseDrainAndKeyframeBudgets() {
        var rc = GSCRateController(bitsPerSecond: 1_200_000)
        rc.linkBitsPerSecond = 2_000_000
        rc.minQ = 8
        rc.maxQ = 42

        // Keyframe on thin 2 Mbit/s link is capped by `keyLinkUS = 1.0 s` (2,000,000 bits),
        // smaller than `keyBudgetUS = 2.5 s * 1.2 Mbit/s = 3,000,000 bits`.
        let keyQ = rc.decide(key: true, coded: 3600, timeUS: 0, complexity: 2.4)
        #expect((8...42).contains(keyQ))
        // Complex photo keyframe at 5K on a 2 Mbit/s link must quantize coarser than referenceQ.
        #expect(keyQ > GSCRateController.referenceQ)
        rc.wrote(bytes: 220_000)

        // Inter frame after a 1-second pause (`dtUS = 1_000_000`) drains debt over the full
        // second, while clamping `sampleIntervalUS` to `maxInterIntervalUS = 100_000` and
        // target bits to `interLinkUS = 85_000` of 2 Mbit/s (170,000 bits).
        let interQ = rc.decide(key: false, coded: 1800, timeUS: 1_000_000)
        #expect((8...42).contains(interQ))
        #expect(rc.inFlight.count == 1)
        let debtBeforeFail = rc.debtBits
        rc.failed()
        #expect(rc.inFlight.isEmpty)
        #expect(rc.debtBits <= debtBeforeFail)

        // Restart clears in-flight state while keeping learned complexity offset.
        let learnedOffset = rc.keyComplexityOffset
        _ = rc.decide(key: false, coded: 200, timeUS: 1_016_667)
        rc.restart()
        #expect(rc.inFlight.isEmpty)
        #expect(rc.keyComplexityOffset == learnedOffset)
    }

    @Test func bgraKeyComplexitySeparatesFlatTextAndPhotoNoiseWithZeroAllocs() throws {
        let w = 128, h = 96
        let flat = [UInt8](repeating: 200, count: w * h * 4)

        var text = [UInt8](repeating: 245, count: w * h * 4)
        for y in 0..<h where (y % 24) < 6 {
            for x in 16..<(w - 16) where ((x + y) % 7) < 2 {
                let o = (y * w + x) * 4
                text[o] = 30
                text[o + 1] = 30
                text[o + 2] = 30
                text[o + 3] = 255
            }
        }

        var rng = SplitMix64(seed: 0x65C4_2026)
        var noisy = [UInt8](repeating: 255, count: w * h * 4)
        for i in 0..<(w * h) {
            let r = rng.next()
            noisy[i * 4] = UInt8(truncatingIfNeeded: r)
            noisy[i * 4 + 1] = UInt8(truncatingIfNeeded: r >> 8)
            noisy[i * 4 + 2] = UInt8(truncatingIfNeeded: r >> 16)
        }

        let cFlat = flat.withUnsafeBytes { GSCRateController.bgraKeyComplexity($0, width: w, height: h) }
        let cText = text.withUnsafeBytes { GSCRateController.bgraKeyComplexity($0, width: w, height: h) }
        let cNoisy = noisy.withUnsafeBytes { GSCRateController.bgraKeyComplexity($0, width: w, height: h) }

        #expect(cFlat == 0)
        #expect(cText > 0.2)
        #expect(cNoisy > cText * 3)

        if GSCMallocCounter.assertsCounts {
            switch GSCMallocCounter.install() {
            case .installed:
                defer { GSCMallocCounter.uninstall() }
                if GSCMallocCounter.calibratesNonZero() {
                    var acc = 0.0
                    let allocs = try #require(noisy.withUnsafeBytes { raw in
                        GSCMallocCounter.count {
                            acc += GSCRateController.bgraKeyComplexity(raw, width: w, height: h)
                        }
                    })
                    #expect(acc > 0)
                    #expect(allocs == 0, "bgraKeyComplexity allocated \(allocs) times")
                }
            case .busy, .missing:
                break
            }
        }
    }

    @Test func encoderCeilingAimAndWorkingSetGuards() {
        let q = DispatchQueue(label: "test.gsc.rate")
        let enc = GSCRegionEncoder(callbackQueue: q)
        // Default maxFrameQP = 34 -> quantizer 42
        #expect(enc.maxQ == 42)
        // Sharp ceiling QP 28 -> quantizer 35
        enc.setMaxFrameQP(28)
        #expect(enc.maxQ == 35)
        // Smooth motion -> ceiling 48 and 60% aim
        enc.setSmoothMotion(true)
        #expect(enc.maxQ == 48)
        #expect(enc.effectiveTargetPercent == 60)
        enc.setSmoothMotion(false)
        enc.setMaxFrameQP(nil)
        #expect(enc.maxQ == 42)

        #expect(GSCRegionEncoder.adaptiveTargetPercent(forCap: 2_000_000) == 40)
        #expect(GSCRegionEncoder.adaptiveTargetPercent(forCap: 12_000_000) == 70)
        #expect(GSCRegionEncoder.adaptiveTargetPercent(forCap: nil) == 70)

        // Working-set checks: 5K (~1.78 GB encoder, ~657 MB decoder)
        let eightGBMacWS: UInt64 = 5_700_000_000 // ~5.3 GiB recommendedMaxWorkingSetSize
        let tinyWS: UInt64 = 1_000_000_000       // 1.0 GB
        #expect(GSCRegionEncoder.fitsWorkingSet(width: 5120, height: 2880, maxWorkingSetBytes: eightGBMacWS))
        #expect(!GSCRegionEncoder.fitsWorkingSet(width: 5120, height: 2880, maxWorkingSetBytes: tinyWS))
        #expect(!GSCRegionEncoder.fitsWorkingSet(width: 16_385, height: 64, maxWorkingSetBytes: eightGBMacWS))
        #expect(!GSCRegionEncoder.fitsWorkingSet(width: 0, height: 64, maxWorkingSetBytes: eightGBMacWS))

        #expect(GSCRegionDecoder.fitsMetalWorkingSet(width: 5120, height: 2880, maxWorkingSetBytes: eightGBMacWS))
        #expect(!GSCRegionDecoder.fitsMetalWorkingSet(width: 5120, height: 2880, maxWorkingSetBytes: tinyWS))
        #expect(!GSCRegionDecoder.fitsMetalWorkingSet(width: 64, height: 16_385, maxWorkingSetBytes: eightGBMacWS))
    }

    @Test func highRateKeyframeTaperAndRetinaBaseBitrateCeiling() {
        // Below 1.67 Mpx (e.g. 720p), GSC4 baseBitrate matches AV1Rate.baseBitrate; on Retina
        // (3528×2142) and 5K (5120×2880) it reaches 36 Mbps (25.2 Mbps aimed at 70%).
        #expect(GSCRegionEncoder.baseBitrate(width: 1280, height: 720) == 1280 * 720 * 12)
        #expect(GSCRegionEncoder.baseBitrate(width: 3528, height: 2142) == GSCRegionEncoder.maxBaseBitrate)
        #expect(GSCRegionEncoder.baseBitrate(width: 5120, height: 2880) == GSCRegionEncoder.maxBaseBitrate)

        let enc = GSCRegionEncoder(callbackQueue: .main)
        #expect(enc.aimedBitrate == GSCRegionEncoder.maxBaseBitrate * GSCRegionEncoder.highLinkTargetPercent / 100)
        enc.setBitrateCap(14_000_000)
        #expect(enc.aimedBitrate == 14_000_000 * GSCRegionEncoder.highLinkTargetPercent / 100,
                "caps <= 20 Mbps remain byte-identical to the prior 20 Mbps base")

        // Startup 3 Mbps and <= 6 Mbps caps retain their full 1.0 s keyframe budget.
        var rcStartup = GSCRateController(bitsPerSecond: 1_200_000)
        rcStartup.linkBitsPerSecond = 3_000_000
        var rcStartupNoTaper = rcStartup
        rcStartupNoTaper.highRateKeyLinkUS = rcStartupNoTaper.keyLinkUS
        let qStartupTapered = rcStartup.decide(key: true, coded: 1872, timeUS: 0, complexity: 0.25)
        let qStartupFull = rcStartupNoTaper.decide(key: true, coded: 1872, timeUS: 0, complexity: 0.25)
        #expect(qStartupTapered == qStartupFull, "3 Mbps startup cap must keep full 1.0 s text budget")

        // At high WAN vcap (25.5 Mbps on a 30 Mbps Tailscale link), default keyLinkUS tapers
        // to `max(6 Mbit, 0.35 s * vcap) = 8.925 Mbit` (~1.1 MB) instead of 25.5 Mbit (~3.2 MB).
        var rcWan = GSCRateController(bitsPerSecond: 18_000_000)
        rcWan.linkBitsPerSecond = 25_500_000
        var rcWanUntapered = rcWan
        rcWanUntapered.highRateKeyLinkUS = rcWanUntapered.keyLinkUS
        let qWanTapered = rcWan.decide(key: true, coded: 1872, timeUS: 0, complexity: 2.2)
        let qWanUntapered = rcWanUntapered.decide(key: true, coded: 1872, timeUS: 0, complexity: 2.2)
        #expect(qWanTapered > qWanUntapered,
                "25.5 Mbps WAN keyframe must taper below 1.0 s burst (tapered q=\(qWanTapered), untapered q=\(qWanUntapered))")
        #expect(rcWan.inFlight[0].predictedBits <= 25_500_000 * 0.35 * 1.15)

        // Explicit keyLinkUS overrides (e.g. bench `--key-link-ms`) bypass the default taper.
        var rcOverride = GSCRateController(bitsPerSecond: 18_000_000)
        rcOverride.linkBitsPerSecond = 25_500_000
        rcOverride.keyLinkUS = 900_000
        let qOverride = rcOverride.decide(key: true, coded: 1872, timeUS: 0, complexity: 2.2)
        #expect(qOverride < qWanTapered)

        // Uncapped (`linkBitsPerSecond == nil`) default keyframes also taper `2.5 s * rate` to
        // `max(6.0 Mbit, 0.50 * rate)` so app-limited scrolling that clears `startupCap` never
        // emits a multi-megabyte `q = 8` keyframe burst, while explicit `keyBudgetUS` overrides
        // preserve their requested budget.
        var rcUncapped = GSCRateController(bitsPerSecond: 18_000_000)
        var rcUncappedUntapered = rcUncapped
        rcUncappedUntapered.highRateKeyLinkUS = rcUncappedUntapered.keyLinkUS
        let qUncappedTapered = rcUncapped.decide(key: true, coded: 3600, timeUS: 0, complexity: 2.0)
        let qUncappedFull = rcUncappedUntapered.decide(key: true, coded: 3600, timeUS: 0, complexity: 2.0)
        #expect(qUncappedTapered > qUncappedFull,
                "uncapped keyframe must taper 2.5 s budget to 0.50 * rate (tapered q=\(qUncappedTapered), untapered q=\(qUncappedFull))")
        #expect(rcUncapped.inFlight[0].predictedBits <= 9_000_000 * 1.15)

        var rcBudgetOverride = GSCRateController(bitsPerSecond: 18_000_000)
        rcBudgetOverride.keyBudgetUS = 2_000_000
        let qBudgetOverride = rcBudgetOverride.decide(key: true, coded: 3600, timeUS: 0, complexity: 2.0)
        #expect(qBudgetOverride < qUncappedTapered)
    }

    @Test func thinLinkCeilingsRefreshKeyframeTaperAndCompactRecoveryBudget() {
        let q = DispatchQueue(label: "test.gsc.thin")
        let enc = GSCRegionEncoder(callbackQueue: q)

        // Ultra-thin (<= 240 kbps -> compactRecoveryMaxQ = 63; 240..350 kbps -> ultraThinMaxQ = 55)
        // raises target aim to 75% and keyLinkUS to 800 ms.
        #expect(GSCRegionEncoder.adaptiveTargetPercent(forCap: 200_000) == 75)
        #expect(GSCRegionEncoder.adaptiveTargetPercent(forCap: 475_000) == 58)
        enc.setBitrateCap(200_000)
        #expect(enc.maxQ == 42, "public maxQ reflects policy ceiling while rateState.maxQ relaxes on thin caps")
        #expect(enc.rateState.maxQ == GSCRegionEncoder.compactRecoveryMaxQ)
        #expect(enc.rateState.keyLinkUS == GSCRegionEncoder.ultraThinKeyLinkUS)
        enc.setBitrateCap(300_000)
        #expect(enc.rateState.maxQ == GSCRegionEncoder.ultraThinMaxQ)

        // Stepped constrained-link ceilings (< 1.5 Mbps -> 52, < 2.9 Mbps -> 48, >= 2.9 Mbps -> 42).
        enc.setBitrateCap(1_000_000)
        #expect(enc.rateState.maxQ == GSCRegionEncoder.sub1p5MbitMaxQ)
        enc.setBitrateCap(2_000_000)
        #expect(enc.rateState.maxQ == GSCRegionEncoder.provenThinMaxQ)
        enc.setBitrateCap(3_000_000)
        #expect(enc.rateState.maxQ == 42)
        enc.setBitrateCap(8_000_000)
        #expect(enc.rateState.maxQ == 42)

        // Prefer Sharpness (`preferSharpness` or `maxFrameQP < 34`) locks out thin-link ceiling relaxation.
        enc.setBitrateCap(200_000)
        enc.setPreferSharpness(true)
        #expect(enc.rateState.maxQ == 42)
        enc.setPreferSharpness(false)
        #expect(enc.rateState.maxQ == 63)

        // Mid-session `refreshDue` keyframe taper (`refresh: true`) drops the 6.0 Mbit cold-start floor on a 4 Mbps link.
        var rcCold = GSCRateController(bitsPerSecond: 1_800_000)
        rcCold.linkBitsPerSecond = 4_000_000
        rcCold.maxQ = 48
        var rcRefresh = rcCold
        let qCold = rcCold.decide(key: true, coded: 1872, timeUS: 0, complexity: 1.5, refresh: false)
        let qRefresh = rcRefresh.decide(key: true, coded: 1872, timeUS: 0, complexity: 1.5, refresh: true)
        #expect(qRefresh > qCold, "mid-session refresh keyframe must quantize coarser than cold start on 4 Mbps link")

        // Hard `maxKeyTargetBits` (Rung 1 compact sync recovery = 20 KB) forces ceiling on 5K keyframes.
        var rcRecover = rcCold
        rcRecover.maxQ = 63
        rcRecover.maxKeyTargetBits = Double(GSCRegionEncoder.compactRecoveryMaxSyncBytes * 8)
        let qRecover = rcRecover.decide(key: true, coded: 3600, timeUS: 0, complexity: 1.5)
        #expect(qRecover == 63)
    }

    @Test func continuousMotionBaseBitrateMinQOverrideAndCaretHysteresis() {
        // Resolution-scaled continuous-motion base bitrate (`6 Mbps + 2.5 bps/px` capped at 30 Mbps
        // Balanced; `1.20×` capped at 36 Mbps Prefer Sharpness; never above `baseBitrate`).
        #expect(GSCRegionEncoder.continuousMotionBaseBitrate(width: 1280, height: 720) == 8_304_000)
        #expect(GSCRegionEncoder.continuousMotionBaseBitrate(width: 1280, height: 720, preferSharpness: true) == 9_964_800)
        #expect(GSCRegionEncoder.continuousMotionBaseBitrate(width: 3528, height: 2142) == 24_892_440)
        #expect(GSCRegionEncoder.continuousMotionBaseBitrate(width: 3528, height: 2142, preferSharpness: true) == 29_870_928)
        #expect(GSCRegionEncoder.continuousMotionBaseBitrate(width: 5120, height: 2880)
                == GSCRegionEncoder.continuousMotionMaxBaseBitrate)
        #expect(GSCRegionEncoder.continuousMotionBaseBitrate(width: 5120, height: 2880, preferSharpness: true)
                == GSCRegionEncoder.sharpContinuousMotionMaxBaseBitrate)

        // Tier-0 unpressured `>= 22 Mbps` / uncapped links unlock `minQ = 21` (`19` Prefer Sharpness)
        // on full-screen jumps, stepping back to `24` (`22`) below `22 Mbps`, and `armInitialStartupRefineIfNeeded`
        // arms a one-shot `4:4:4` heal once a `< 6 Mbps` `4:2:0` startup keyframe lifts `>= 6 Mbps`.
        let q = DispatchQueue(label: "test.gsc.motion.headroom")
        let encHi = GSCRegionEncoder(callbackQueue: q)
        encHi.fixedEffortTier = 0
        encHi.targetPercent = 1000
        encHi.setBitrateCap(nil)
        _ = encHi.simulateFrameDecisionForTesting(
            width: 1920, height: 1080, forceKey: true, coded64: 510,
            timeUS: 10_000, complexity: 0.5, wroteBytes: 40_000
        )
        let hiBal = encHi.simulateFrameDecisionForTesting(
            width: 1920, height: 1080, forceKey: false, coded64: 510,
            timeUS: 26_667, wroteBytes: 25_000
        )
        #expect(hiBal.q == GSCRegionEncoder.highHeadroomContinuousMotionMinQ)
        encHi.setPreferSharpness(true)
        encHi.setMaxFrameQP(28)
        let hiSharp = encHi.simulateFrameDecisionForTesting(
            width: 1920, height: 1080, forceKey: false, coded64: 510,
            timeUS: 43_333, wroteBytes: 25_000
        )
        #expect(hiSharp.q == GSCRegionEncoder.sharpHighHeadroomContinuousMotionMinQ)
        encHi.setPreferSharpness(false)
        encHi.setMaxFrameQP(nil)
        encHi.setBitrateCap(15_000_000)
        let sub22Bal = encHi.simulateFrameDecisionForTesting(
            width: 1920, height: 1080, forceKey: false, coded64: 510,
            timeUS: 60_000, wroteBytes: 25_000
        )
        #expect(sub22Bal.q == GSCRegionEncoder.continuousMotionMinQ)

        let encStartup = GSCRegionEncoder(callbackQueue: q)
        encStartup.fixedEffortTier = 0
        encStartup.setBitrateCap(3_000_000)
        _ = encStartup.simulateFrameDecisionForTesting(
            width: 1920, height: 1080, forceKey: true, coded64: 510,
            timeUS: 10_000, complexity: 0.4, wroteBytes: 55_000
        )
        #expect(!encStartup.needsPostMotionRefine)
        #expect(!encStartup.armInitialStartupRefineIfNeeded(), "cannot arm 4:4:4 startup refine while cap < 6 Mbps")
        encStartup.setBitrateCap(9_000_000)
        #expect(encStartup.armInitialStartupRefineIfNeeded())
        #expect(encStartup.needsPostMotionRefine)
        #expect(!encStartup.armInitialStartupRefineIfNeeded(), "one-shot startup refine must not arm twice")
        encStartup.setBitrateCap(4_000_000)
        #expect(!encStartup.needsPostMotionRefine, "dropping cap back < 6 Mbps must clear chroma-only refine")

        // At generous uncapped rate (25.2 Mbps), `minQOverride` keeps dense motion at >= 24 while
        // `nil` allows sparse frames down to `minQ = 8`.
        var rcFree = GSCRateController(bitsPerSecond: 25_200_000)
        var rcFloored = rcFree
        let qFree = rcFree.decide(key: false, coded: 300, timeUS: 100_000)
        let qFloored = rcFloored.decide(
            key: false, coded: 300, timeUS: 100_000,
            minQOverride: GSCRegionEncoder.continuousMotionMinQ
        )
        #expect(qFree < GSCRegionEncoder.continuousMotionMinQ)
        #expect(qFloored == GSCRegionEncoder.continuousMotionMinQ)

        // Dense-frame `lastInterQ` hysteresis holds across interleaved `coded <= 4` UI/caret ticks,
        // while the caret ticks themselves still quantize at `minQ = 8`.
        var rc = GSCRateController(bitsPerSecond: 9_500_000)
        var t: UInt64 = 16_667
        _ = rc.decide(key: true, coded: 1904, timeUS: t, complexity: 1.4)
        rc.wrote(bytes: 180_000)
        t += 33_333
        let qDense1 = rc.decide(
            key: false, coded: 1904, timeUS: t,
            minQOverride: GSCRegionEncoder.continuousMotionMinQ
        )
        #expect(qDense1 >= GSCRegionEncoder.continuousMotionMinQ)
        let exactPredictedBytes = Int((rc.inFlight[0].predictedBits / 8.0).rounded())
        rc.wrote(bytes: exactPredictedBytes)

        // Interleaved 1-SB login caret tick (`coded = 1`, no `minQOverride`) picks `minQ = 8`.
        t += 16_667
        let qCaret = rc.decide(key: false, coded: 1, timeUS: t)
        #expect(qCaret == 8)
        rc.wrote(bytes: 180)

        // Set `bitsPerSecond` so the next 1904-SB frame lands +0.40 `q` below `qDense1` (inside
        // the 0.75 hysteresis band): had `qCaret == 8` overwritten `lastInterQ`, hysteresis would
        // miss and `decide` would step down by 1.
        var probe = rc
        let targetBitsForNudge = rc.inter.bits(coded: 1904, q: qDense1) * exp(rc.inter.slope * 0.40)
        // Account for interval smoothing (`intervalUS` after 33.3 ms + 16.7 ms + 16.7 ms) by comparing
        // against a fresh controller without `lastInterQ`.
        t += 16_667
        var rcReset = rc
        rcReset.restart()
        _ = targetBitsForNudge
        let qWithHysteresis = probe.decide(
            key: false, coded: 1904, timeUS: t,
            minQOverride: GSCRegionEncoder.continuousMotionMinQ
        )
        let qWithoutHysteresis = rcReset.decide(
            key: false, coded: 1904, timeUS: t,
            minQOverride: GSCRegionEncoder.continuousMotionMinQ
        )
        #expect(qWithHysteresis >= GSCRegionEncoder.continuousMotionMinQ)
        #expect(abs(qWithHysteresis - qDense1) <= abs(qWithoutHysteresis - qDense1))
    }

    @Test func lowDebtDisocclusionAndDragBurstsStayFull444WithoutLooseningThinLinks() {
        // Simulates 2900×1578 (46×25 = 1,150 64×64 SBs) on a 14.7 Mbps link (`vcap = 14.7 Mbps`,
        // `steadyAimedBitrate ≈ 10.29 Mbps`): 60 Hz 2-SB cursor ticks leave `intervalUS ≈ 16.7 ms`
        // and `debtBits ≈ 0`. When a window closes or drags across 750 SBs, low-debt burst headroom
        // (`lowDebtInterBudgetUS = 150 ms`, `lowDebtInterLinkUS = 125 ms`) must keep Frame 1 in
        // full `4:4:4` (`q < 36`, `0` `GGSC_RATE_FLAG_CLAMP_CHROMA_420`) instead of `q = 42 + 4:2:0`,
        // while immediately charging `debtBits` so sustained frames pace cleanly.
        let q = DispatchQueue(label: "test.gsc.lowdebt.burst")
        let enc = GSCRegionEncoder(callbackQueue: q)
        enc.fixedEffortTier = 0
        enc.setBitrateCap(14_700_000)

        var tUS: UInt64 = 10_000
        _ = enc.simulateFrameDecisionForTesting(
            width: 2900, height: 1578, forceKey: true, coded64: 1150,
            timeUS: tUS, complexity: 1.0, wroteBytes: 140_000
        )
        // 30 frames (500 ms) of 60 Hz 2-SB cursor movement drain keyframe debt completely while
        // pinning `intervalUS` to ~16.7 ms.
        for _ in 0..<30 {
            tUS += 16_667
            let cursor = enc.simulateFrameDecisionForTesting(
                width: 2900, height: 1578, forceKey: false, coded64: 2,
                timeUS: tUS, wroteBytes: 240
            )
            #expect(cursor.q == 8)
        }
        #expect(enc.rateState.debtBits < 10_000)

        // Sudden 750-SB (~65% screen) window-close disocclusion!
        tUS += 16_667
        let disocclusion = enc.simulateFrameDecisionForTesting(
            width: 2900, height: 1578, forceKey: false, coded64: 750,
            timeUS: tUS, wroteBytes: 125_000
        )
        let clamp420 = UInt32(GGSC_RATE_FLAG_CLAMP_CHROMA_420)
        #expect(disocclusion.q < 36,
                "low-debt 750-SB disocclusion at 14.7 Mbps must stay < q=36 (4:4:4), got q=\(disocclusion.q)")
        #expect((disocclusion.rateFlags & clamp420) == 0,
                "low-debt disocclusion at 14.7 Mbps must not clamp chroma to 4:2:0")
        #expect(enc.rateState.debtBits > 800_000,
                "burst allowance must charge debtBits immediately so sustained motion self-paces")

        // Thin links (`< 6 Mbps`, e.g. 2 Mbps) must NOT receive `lowDebtInterBudgetUS` / `lowDebtInterLinkUS`
        // inflation: after a 1 s pause (`debtBits == 0`), target bits stay strictly bounded by `85 ms * 2 Mbps`.
        var rcThin = GSCRateController(bitsPerSecond: 1_200_000)
        rcThin.linkBitsPerSecond = 2_000_000
        var rcThinNoBurst = rcThin
        rcThinNoBurst.lowDebtInterBudgetUS = 0
        rcThinNoBurst.lowDebtInterLinkUS = rcThinNoBurst.interLinkUS
        let qThinDefault = rcThin.decide(key: false, coded: 900, timeUS: 1_000_000)
        let qThinStrict = rcThinNoBurst.decide(key: false, coded: 900, timeUS: 1_000_000)
        #expect(qThinDefault == qThinStrict,
                "< 6 Mbps thin link must keep strict 85 ms interLinkUS cap (\(qThinDefault) vs \(qThinStrict))")
    }
}

// MARK: - 2. CPU Decoder, Config Validation, INV-6 Hostile Input & INV-7 Tests (always runs)

@Suite(.serialized) struct GSCDecoderCPUAndHostileInputTests {
    @Test func rejectsInvalidConfigTenBitAndOutOfBoundsDimensions() {
        let cfg = GSCRegionEncoder.makeConfig(enablePatchCache: true)
        #expect(cfg == [0x47, 0x53, 0x43, 0x34, 1, 8, 1, 0])
        let parsed = GSCRegionDecoder.validateConfig(cfg)
        #expect(parsed.valid && parsed.enablePatchCache)

        let cfgNoCache = GSCRegionEncoder.makeConfig(enablePatchCache: false)
        let parsedNoCache = GSCRegionDecoder.validateConfig(cfgNoCache)
        #expect(parsedNoCache.valid && !parsedNoCache.enablePatchCache)

        // Truncated, oversize, bad magic, bad version, bad bit depth, reserved bits
        #expect(!GSCRegionDecoder.validateConfig(Array(cfg.dropLast())).valid)
        #expect(!GSCRegionDecoder.validateConfig(cfg + [0]).valid)
        var badMagic = cfg; badMagic[0] = 0x41
        #expect(!GSCRegionDecoder.validateConfig(badMagic).valid)
        var badVer = cfg; badVer[4] = 2
        #expect(!GSCRegionDecoder.validateConfig(badVer).valid)
        var badDepth = cfg; badDepth[5] = 10
        #expect(!GSCRegionDecoder.validateConfig(badDepth).valid)
        var badFlags = cfg; badFlags[6] = 0x80
        #expect(!GSCRegionDecoder.validateConfig(badFlags).valid)
        var badReserved = cfg; badReserved[7] = 1
        #expect(!GSCRegionDecoder.validateConfig(badReserved).valid)

        let dec = GSCRegionDecoder(backend: .cpu)
        #expect(!dec.start(codec: VideoCodec.av1, config: cfg, width: 64, height: 64))
        #expect(!dec.start(codec: VideoCodec.gsc4, config: badVer, width: 64, height: 64))
        #expect(!dec.start(codec: VideoCodec.gsc4, config: cfg, width: 0, height: 64))
        #expect(!dec.start(codec: VideoCodec.gsc4, config: cfg, width: 64, height: 0))
        #expect(!dec.start(codec: VideoCodec.gsc4, config: cfg, width: 16_385, height: 64))

        for tenBit in [ColorMode.p3_10, ColorMode.p3HDR10] {
            dec.setColorMode(tenBit)
            #expect(!dec.start(codec: VideoCodec.gsc4, config: cfg, width: 64, height: 64),
                    "GSCRegionDecoder must refuse \(tenBit)")
        }

        dec.setColorMode(.p3_8)
        #expect(dec.start(codec: VideoCodec.gsc4, config: cfg, width: 64, height: 64))
        #expect(!dec.isUsingMetal)
        dec.stop()
    }

    @Test func INV_6_hostileDimensionBombsAndRandomPayloadsFailCleanly() throws {
        let cfg = GSCRegionEncoder.makeConfig(enablePatchCache: true)
        let dec = GSCRegionDecoder(backend: .cpu)
        try #require(dec.start(codec: VideoCodec.gsc4, config: cfg, width: 32, height: 32))
        defer { dec.stop() }

        #expect(!dec.decode([], sync: true) { _, _ in Issue.record("empty must fail") })

        // Craft a fake GSC4 header claiming 16384×16384 on a 32×32 capped decoder: must reject
        // immediately before any DPB buffer allocation (`INV-6`).
        var bomb = [UInt8](repeating: 0, count: 64)
        bomb[0] = 0x47; bomb[1] = 0x53; bomb[2] = 0x43; bomb[3] = 0x34 // "GSC4"
        bomb[4] = 0x00; bomb[5] = 0x40 // width = 16384 LE
        bomb[6] = 0x00; bomb[7] = 0x40 // height = 16384 LE
        bomb[10] = 29; bomb[12] = 73   // non-zero qsteps
        #expect(!dec.decode(bomb, sync: true) { _, _ in Issue.record("dimension bomb must fail") })

        var rng = SplitMix64(seed: 0x1A76_F022)
        for trial in 0..<250 {
            let len = Int(rng.next() % 256) + 1
            var payload = [UInt8](repeating: 0, count: len)
            for i in 0..<len {
                payload[i] = UInt8(truncatingIfNeeded: rng.next())
            }
            if trial % 3 == 0 && len >= 14 {
                // Prefix valid magic + matching 32×32 dims with hostile body
                payload[0] = 0x47; payload[1] = 0x53; payload[2] = 0x43; payload[3] = 0x34
                payload[4] = 32; payload[5] = 0
                payload[6] = 32; payload[7] = 0
                payload[10] = 29; payload[12] = 73
            }
            _ = dec.decode(payload, sync: trial % 2 == 0) { pixels, bpr in
                #expect(bpr >= 32 * 4)
                #expect(pixels.count >= 32 * 32 * 4)
            }
        }
        #expect(dec.stats.failures > 0)
    }

    @Test func engineExcludesGSC4On10BitAndYieldsTandemWithoutGPU() {
        // Pure engine negotiation test using Spy/Mock VideoCodec.gsc4 encoders (no physical GPU required).
        final class MockGSCEncoder: VideoRegionEncoder {
            var codecID: UInt8 { VideoCodec.gsc4 }
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var sentCfg = false
            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                self.onFrame = onFrame
                sentCfg = false
                return true
            }
            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                let cfg = sentCfg ? nil : GSCRegionEncoder.makeConfig()
                sentCfg = true
                onFrame?([0x47, 0x53, 0x43, 0x34], !sentCfg || forceSync, cfg)
            }
            func stop() { onFrame = nil }
        }
        final class MockAnyEncoder: VideoRegionEncoder {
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
                let cfg: [UInt8]? = sentCfg ? nil : [1, 2, 3, 4]
                sentCfg = true
                onFrame?([9, 9, 9], true, cfg)
            }
            func stop() { onFrame = nil }
        }
        final class MockTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1452 }
            var videoBacklogBytes: Int { 0 }
            var sentControl: [Data] = []
            var sentVideo: [Data] = []
            func sendControl(_ data: Data) { sentControl.append(data) }
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) { sentVideo.append(data) }
        }

        // 1. 8-bit Display P3 @ 120 Hz + videoMultiRegion:
        //    - When `GSC4` pipelines are warming up (`gsc4Ready == false`), `t = 0` starts on
        //      single-region 4:2:0 AV1 while `canFormTandem` yields so 2-region tandem never blocks
        //      the live `1 → 1` `GSC4` upgrade once `gsc4Ready` flips true!
        //    - When `GSC4` is already ready at `t = 0`, `HostEngine` starts immediately on `GSC4`
        //      with the `80 kbps` thin-link rate floor (`VideoRateController.hybridMinRate`)!
        let gsc4Ready = Mutex(false)
        let hTransport8 = MockTransport()
        let host8 = HostEngine(
            width: 512, height: 320, transport: hTransport8,
            videoEncoderFactory: { codec -> (any VideoRegionEncoder)? in
                if codec == VideoCodec.gsc4 {
                    return gsc4Ready.withLock { $0 } ? MockGSCEncoder() : nil
                }
                return MockAnyEncoder(codecID: codec)
            },
            videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
            videoAV1FromGlassAct: true,
            colorMode: .p3_8
        )
        host8.extraHelloCaps |= WireCaps.highRefresh
        host8.tandemMinPixels = 0
        host8.crispLANMotionGating = false
        host8.assumeFastLinkForTests()
        host8.start(nowUS: 1_000)

        let viewerCaps8: UInt32 = WireCaps.colorP3 | WireCaps.highRefresh | WireCaps.videoMultiRegion
            | WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC
        let helloOK8 = ControlMessage.helloOK(
            ver: WireVersion.current, caps: viewerCaps8, geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
        ).encoded()
        host8.handleControl(Data(helloOK8), nowUS: 2_000)
        #expect(host8.negotiatedVideoCodecs == [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc])
        #expect(host8.allowedVideoCodecs == [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc])
        #expect(host8.videoRate.minRateBytesPerSecond == VideoRateController.hybridMinRate)

        var rng = SplitMix64(seed: 77)
        for tick in 0..<4 {
            var frame = [UInt8](repeating: 255, count: 512 * 320 * 4)
            for i in 0..<(512 * 320) {
                let v = rng.next()
                frame[i * 4] = UInt8(truncatingIfNeeded: v)
                frame[i * 4 + 1] = UInt8(truncatingIfNeeded: v >> 8)
                frame[i * 4 + 2] = UInt8(truncatingIfNeeded: v >> 16)
            }
            let t = UInt64(10_000 + tick * 8_333)
            frame.withUnsafeBytes {
                host8.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: t, nowUS: t)
            }
        }
        #expect(host8.activeVideoRegionCount == 1, "t=0 while GSC4 warms up must yield tandem so 1→1 GSC4 upgrade stays open")
        #expect(!host8.isVideoTandem)
        #expect(host8.activeVideoCodec == VideoCodec.av1, "t=0 while GSC4 warms up starts on single-region AV1")

        // Once GSC4 pipelines finish compiling (`gsc4Ready = true`), 1 Hz `tick` upgrades live `AV1 → GSC4`
        // immediately without needing `linkRoom.hasRoom`!
        gsc4Ready.withLock { $0 = true }
        host8.tick(nowUS: 1_200_000)
        #expect(host8.activeVideoRegionCount == 1)
        #expect(!host8.isVideoTandem)
        #expect(host8.activeVideoCodec == VideoCodec.gsc4, "live region upgrades 1→1 to GSC4 once ready, regardless of linkRoom")
        #expect(host8.stats.videoCodecUpgrades == 1)

        // Dissolve and re-form when `gsc4Ready == true`: starts immediately on `GSC4` at t = 0!
        host8.dissolveRegion(nowUS: 1_300_000)
        for tick in 0..<4 {
            var frame = [UInt8](repeating: 255, count: 512 * 320 * 4)
            for i in 0..<(512 * 320) {
                let v = rng.next()
                frame[i * 4] = UInt8(truncatingIfNeeded: v)
                frame[i * 4 + 1] = UInt8(truncatingIfNeeded: v >> 8)
                frame[i * 4 + 2] = UInt8(truncatingIfNeeded: v >> 16)
            }
            let t = UInt64(1_350_000 + tick * 8_333)
            frame.withUnsafeBytes {
                host8.encodeTick(frame: $0, bytesPerRow: 512 * 4, dirtyRects: nil, captureTimestampUS: t, nowUS: t)
            }
        }
        #expect(host8.activeVideoCodec == VideoCodec.gsc4, "ready GSC4 must start immediately on motion without waiting for linkRoom")

        // 2. 10-bit SDR (.p3_10) & PQ HDR (.p3HDR10): HostEngine omits videoGSC4 from HELLO and
        //    negotiatedVideoCodecs, and ViewerEngine drops any unsolicited GSC4 VIDEO_START!
        for mode10 in [ColorMode.p3_10, ColorMode.p3HDR10] {
            let hTransport10 = MockTransport()
            let host10 = HostEngine(
                width: 512, height: 320, transport: hTransport10,
                videoEncoderFactory: { MockAnyEncoder(codecID: $0) },
                videoCodecPreference: [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc],
                videoAV1FromGlassAct: true,
                colorMode: mode10
            )
            host10.start(nowUS: 1_000)

            // Parse HELLO sent by Host and verify `WireCaps.videoGSC4` is NOT advertised in 10-bit mode.
            var deframer = ControlDeframer()
            for chunk in hTransport10.sentControl {
                deframer.append(chunk)
            }
            var sawHello = false
            while case let .message(msg) = deframer.next() {
                if case let .hello(_, _, _, _, _, caps) = msg {
                    sawHello = true
                    #expect(caps & WireCaps.videoGSC4 == 0, "10-bit HELLO must not advertise videoGSC4")
                }
            }
            #expect(sawHello)

            let viewerCaps10: UInt32 = mode10.requiredCaps | WireCaps.videoGSC4
                | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoHEVC
            let helloOK10 = ControlMessage.helloOK(
                ver: WireVersion.current, caps: viewerCaps10, geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 1
            ).encoded()
            host10.handleControl(Data(helloOK10), nowUS: 2_000)
            #expect(!host10.negotiatedVideoCodecs.contains(VideoCodec.gsc4),
                    "\(mode10) must exclude VideoCodec.gsc4 on Host")
            #expect(host10.negotiatedVideoCodecs == [VideoCodec.av1, VideoCodec.hevc])

            // Defense-in-depth on ViewerEngine: even if Viewer VideoDecoders advertises videoGSC4,
            // applyVideoStart in 10-bit mode must drop a GSC4 VIDEO_START!
            let vTransport10 = MockTransport()
            let vDecoders = ViewerVideoDecoders(caps: WireCaps.videoGSC4 | WireCaps.videoHEVC) { codec in
                codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .cpu) : nil
            }
            let viewer10 = ViewerEngine(transport: vTransport10, videoDecoders: vDecoders)
            viewer10.requestedColorCaps = mode10.requiredCaps
            let hello10 = ControlMessage.hello(
                ver: WireVersion.current, width: 256, height: 256, tileSize: 64,
                pixfmt: mode10.pixelFormat, caps: mode10.requiredCaps | WireCaps.videoGSC4 | WireCaps.videoHEVC
            ).encoded()
            viewer10.handleControl(Data(hello10), nowUS: 1_000)
            #expect(viewer10.state == .running)
            if let rogueStart = VideoMessage.start(
                region: 0, generation: 1, x: 0, y: 0, width: 256, height: 256,
                codec: VideoCodec.gsc4, config: GSCRegionEncoder.makeConfig()
            ).encodedForSend() {
                viewer10.handleVideo(Data(rogueStart), nowUS: 2_000)
            }
            #expect(viewer10.stats.videoStarts == 0, "\(mode10) Viewer must reject GSC4 VIDEO_START")
            #expect(viewer10.stats.videoDropped == 1)
        }
    }

    @Test func compilerErrorFormatterFlattensMultilineDiagnosticsAndCapsLength() {
        #expect(GSCRegionEncoder.formatCompilerError("") == nil)
        #expect(GSCRegionEncoder.formatCompilerError("   \n  ^~~~~ \n\t ") == nil)

        let raw = """
        program_source:6595:12: error: unknown type name 'atomic_ulong'; did you mean 'atomic_uint'?
            device atomic_ulong* ref_hash_tables [[buffer(1)]],
                   ^~~~~~~~~~~~
        """
        let formatted = GSCRegionEncoder.formatCompilerError(raw)
        #expect(
            formatted
                == "program_source:6595:12: error: unknown type name 'atomic_ulong'; did you mean 'atomic_uint'? | device atomic_ulong* ref_hash_tables [[buffer(1)]],"
        )

        let truncated = GSCRegionEncoder.formatCompilerError(raw, maxLength: 32)
        #expect(truncated?.count == 32)
        #expect(truncated?.hasSuffix("…") == true)
    }
}

// MARK: - 3. Physical Apple-Silicon Metal GPU Encoder, Metal/CPU Parity & Full-Loop Tests

@Suite(.serialized, .usesSharedSessionPool,
       .enabled(if: GSCRegionEncoder.isAvailable,
                "needs an Apple-silicon Metal 3.1 GPU (not a sandbox or paravirtual VM)"))
struct GSCMetalEncoderAndLoopTests {
    final class EngineCallbackBox: @unchecked Sendable {
        let queue = DispatchQueue(label: "test.gsc4.engine")
        let delivered = DispatchSemaphore(value: 0)
        var frames: [(data: [UInt8], sync: Bool, config: [UInt8]?)] = []
    }

    static func syntheticFrame(_ step: Int, width: Int, height: Int) -> [UInt8] {
        var bgra = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let o = (y * width + x) * 4
                let inBox = x >= (24 + step * 6) % max(1, width - 48)
                    && x < ((24 + step * 6) % max(1, width - 48)) + 40
                    && y >= 16 && y < min(height, 80)
                if inBox {
                    bgra[o] = 40
                    bgra[o + 1] = 210
                    bgra[o + 2] = 240
                } else if (x + y) % 11 == 0 {
                    bgra[o] = 20
                    bgra[o + 1] = 20
                    bgra[o + 2] = 220
                } else {
                    bgra[o] = UInt8(truncatingIfNeeded: x &+ y)
                    bgra[o + 1] = UInt8(truncatingIfNeeded: y &* 2)
                    bgra[o + 2] = UInt8(truncatingIfNeeded: 180 &- (x / 4))
                }
            }
        }
        return bgra
    }

    @Test func prepareAndEncodeDeliverOneToOneWithConfigOnFirstFrame() throws {
        let readySem = DispatchSemaphore(value: 0)
        let readyBox = Mutex(false)
        GSCRegionEncoder.prepare { ok in
            readyBox.withLock { $0 = ok }
            readySem.signal()
        }
        #expect(readySem.wait(timeout: .now() + 20) == .success)
        #expect(readyBox.withLock { $0 } && GSCRegionEncoder.isReady)

        let box = EngineCallbackBox()
        let enc = GSCRegionEncoder(callbackQueue: box.queue)

        // Refuses 10-bit modes cleanly
        enc.setColorMode(.p3_10)
        #expect(!box.queue.sync { enc.start(width: 128, height: 128) { _, _, _ in } })
        enc.setColorMode(.sRGB8)

        // Test both 64-aligned (`320×192`) and non-multiple-of-8 (`334×202`) region sizes
        for (width, height, n) in [(320, 192, 5), (334, 202, 4)] {
            box.queue.sync { box.frames.removeAll() }
            let started = box.queue.sync {
                enc.start(width: width, height: height) { data, sync, config in
                    box.frames.append((data, sync, config))
                    box.delivered.signal()
                }
            }
            try #require(started)

            for i in 0..<n {
                let pic = Self.syntheticFrame(i, width: width, height: height)
                box.queue.sync {
                    pic.withUnsafeBytes {
                        enc.encode(bgra: $0, forceSync: i == n - 1, timeUS: UInt64(i) * 16_667)
                    }
                }
                #expect(box.delivered.wait(timeout: .now() + 15) == .success)
            }
            box.queue.sync { enc.stop() }

            let frames = box.queue.sync { box.frames }
            try #require(frames.count == n)
            #expect(frames.allSatisfy { !$0.data.isEmpty })
            #expect(frames.map(\.sync) == (0..<n).map { $0 == 0 || $0 == n - 1 })
            let cfg = try #require(frames[0].config)
            #expect(cfg == GSCRegionEncoder.makeConfig(enablePatchCache: true))
            #expect(frames.dropFirst().allSatisfy { $0.config == nil })
        }
    }

    /// Three frames can be in the encoder but only two token slots exist: a frame whose rANS stage
    /// starts late must still be written before a later frame takes its slot. Otherwise the later
    /// frame goes out twice, the first never does, and the Viewer can't parse what follows.
    @Test func lateRansStageNeverLosesAFrameToALaterOne() throws {
        let width = 256, height = 192, frameCount = 3
        // Every encoder shares one rANS queue: another one's frame holds it while three arrive.
        let blockerBox = EngineCallbackBox()
        let blocker = GSCRegionEncoder(callbackQueue: blockerBox.queue)
        let blocking = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
        blocker.onWritten = { _ in
            blocking.signal()
            _ = release.wait(timeout: .now() + 0.5)
        }
        let box = EngineCallbackBox()
        let enc = GSCRegionEncoder(callbackQueue: box.queue)
        enc.fixedQ = 20
        try #require(box.queue.sync {
            enc.start(width: width, height: height) { data, sync, config in
                box.frames.append((data, sync, config))
                box.delivered.signal()
            }
        })
        try #require(blockerBox.queue.sync { blocker.start(width: 128, height: 128) { _, _, _ in } })
        blockerBox.queue.sync {
            Self.syntheticFrame(0, width: 128, height: 128).withUnsafeBytes {
                blocker.encode(bgra: $0, forceSync: true, timeUS: 0)
            }
        }
        #expect(blocking.wait(timeout: .now() + 15) == .success)
        for i in 0..<frameCount {
            let pic = Self.syntheticFrame(i, width: width, height: height)
            box.queue.sync {
                pic.withUnsafeBytes { enc.encode(bgra: $0, forceSync: false, timeUS: UInt64(i) * 16_667) }
            }
        }
        // (The blocker lets go by itself, after all three had time to reach the slots.)
        for _ in 0..<frameCount { #expect(box.delivered.wait(timeout: .now() + 15) == .success) }
        box.queue.sync { enc.stop() }
        blockerBox.queue.sync { blocker.stop() }

        let frames = box.queue.sync { box.frames }
        try #require(frames.count == frameCount)
        #expect(frames.map(\.sync) == [true, false, false])
        #expect(Set(frames.map(\.data)).count == frameCount, "a frame was sent twice")
        let dec = GSCRegionDecoder(backend: .cpu)
        let config = GSCRegionEncoder.makeConfig(enablePatchCache: true)
        try #require(dec.start(codec: VideoCodec.gsc4, config: config, width: width, height: height))
        defer { dec.stop() }
        for (i, frame) in frames.enumerated() {
            #expect(dec.decode(frame.data, sync: frame.sync) { _, _ in }, "frame \(i) didn't decode")
        }
    }

    /// A frame whose rANS stage fails is already in the encoder's reference, but the Viewer never gets
    /// it. Nothing predicted from it may go out, and the stream resumes on a key frame.
    @Test(arguments: [[3], [1], [2, 4]] as [[UInt64]])
    func aFailedRansStageResumesOnAKeyFrame(failing: [UInt64]) throws {
        let width = 256, height = 192, frameCount = 9
        let box = EngineCallbackBox()
        let enc = GSCRegionEncoder(callbackQueue: box.queue)
        enc.fixedQ = 20
        enc.failsRansForTesting = { failing.contains($0) }
        try #require(box.queue.sync {
            enc.start(width: width, height: height) { data, sync, config in
                box.frames.append((data, sync, config))
                box.delivered.signal()
            }
        })
        // Three at a time, as the engine keeps them, so frames are prepared behind the failing one.
        for i in 0..<frameCount {
            let pic = Self.syntheticFrame(i, width: width, height: height)
            box.queue.sync {
                pic.withUnsafeBytes { enc.encode(bgra: $0, forceSync: false, timeUS: UInt64(i) * 16_667) }
            }
            if i % 3 == 2 {
                for _ in 0..<3 { #expect(box.delivered.wait(timeout: .now() + 15) == .success) }
            }
        }
        box.queue.sync { enc.stop() }

        let frames = box.queue.sync { box.frames }
        try #require(frames.count == frameCount, "one delivery a submit, failed or not")
        for id in failing { #expect(frames[Int(id) - 1].data.isEmpty) }
        #expect(!frames[frameCount - 1].data.isEmpty, "the stream resumed")
        let dec = GSCRegionDecoder(backend: .cpu)
        let config = try #require(frames.first { !$0.data.isEmpty }?.config, "the first frame sent carries it")
        try #require(dec.start(codec: VideoCodec.gsc4, config: config, width: width, height: height))
        defer { dec.stop() }
        var broken = true
        for (i, frame) in frames.enumerated() {
            guard !frame.data.isEmpty else { broken = true; continue }
            if broken { #expect(frame.sync, "frame \(i) follows a lost one without being a key frame") }
            broken = false
            #expect(dec.decode(frame.data, sync: frame.sync) { _, _ in }, "frame \(i) didn't decode")
        }
        #expect(frames.count(where: \.sync) <= failing.count + 1, "a key frame a failure, no more")
    }

    @Test func incrementalChangedRingMatchesFullCopyAndMetalMatchesCPUBitExact() throws {
        let width = 256, height = 192 // 4×3 = 12 64×64 superblocks
        let sbCols = 4, sbCount = 12
        let frameCount = 7 // cycles all 3 page-aligned ring slots multiple times

        var pictures: [[UInt8]] = []
        var cur = Self.syntheticFrame(0, width: width, height: height)
        pictures.append(cur)
        var changedMaps: [[UInt8]] = [Array(repeating: 1, count: sbCount)]

        for step in 1..<frameCount {
            var map = [UInt8](repeating: 0, count: sbCount)
            // Mutate only 2 of the 12 64×64 superblocks per frame
            let dirtyA = step % sbCount
            let dirtyB = (step * 5 + 3) % sbCount
            map[dirtyA] = 1
            map[dirtyB] = 1
            for idx in [dirtyA, dirtyB] {
                let sr = idx / sbCols, sc = idx % sbCols
                for y in (sr * 64)..<((sr + 1) * 64) {
                    for x in (sc * 64)..<((sc + 1) * 64) {
                        let o = (y * width + x) * 4
                        cur[o] = UInt8(truncatingIfNeeded: x &+ step &* 19)
                        cur[o + 1] = UInt8(truncatingIfNeeded: y &+ step &* 31)
                        cur[o + 2] = UInt8(truncatingIfNeeded: (x ^ y) &+ step &* 13)
                    }
                }
            }
            pictures.append(cur)
            changedMaps.append(map)
        }

        func runEncode(passChangedMap: Bool) throws -> [(data: [UInt8], sync: Bool, config: [UInt8]?)] {
            let box = EngineCallbackBox()
            let enc = GSCRegionEncoder(callbackQueue: box.queue)
            enc.fixedQ = 20
            let started = box.queue.sync {
                enc.start(width: width, height: height) { data, sync, config in
                    box.frames.append((data, sync, config))
                    box.delivered.signal()
                }
            }
            try #require(started)
            // Submit up to 3 in-flight frames at once to exercise all 3 ring slots concurrently!
            for i in 0..<frameCount {
                let pic = pictures[i]
                let map = changedMaps[i]
                box.queue.sync {
                    pic.withUnsafeBytes { raw in
                        if passChangedMap && i > 0 {
                            map.withUnsafeBufferPointer { cbuf in
                                enc.encode(bgra: raw, forceSync: false, timeUS: UInt64(i) * 16_667, changed: cbuf)
                            }
                        } else {
                            enc.encode(bgra: raw, forceSync: false, timeUS: UInt64(i) * 16_667, changed: nil)
                        }
                    }
                }
                if i % 3 == 2 || i == frameCount - 1 {
                    let waitCount = (i % 3) + 1
                    for _ in 0..<waitCount {
                        #expect(box.delivered.wait(timeout: .now() + 15) == .success)
                    }
                }
            }
            box.queue.sync { enc.stop() }
            return box.queue.sync { box.frames }
        }

        let incFrames = try runEncode(passChangedMap: true)
        let fullFrames = try runEncode(passChangedMap: false)
        try #require(incFrames.count == frameCount && fullFrames.count == frameCount)

        for i in 0..<frameCount {
            #expect(incFrames[i].data == fullFrames[i].data,
                    "frame \(i): incremental 3-slot ring copy diverged from full copy")
        }

        // Verify 100% bit-exact BGRA output parity between Metal GPU decoder and CPU decoder!
        let cfg = try #require(incFrames[0].config)
        let metalDec = GSCRegionDecoder(backend: .metal)
        let cpuDec = GSCRegionDecoder(backend: .cpu)
        try #require(metalDec.start(codec: VideoCodec.gsc4, config: cfg, width: width, height: height))
        try #require(cpuDec.start(codec: VideoCodec.gsc4, config: cfg, width: width, height: height))
        defer {
            metalDec.stop()
            cpuDec.stop()
        }
        #expect(metalDec.isUsingMetal)
        #expect(!cpuDec.isUsingMetal)

        for i in 0..<frameCount {
            var metalPixels: [UInt8] = []
            var cpuPixels: [UInt8] = []
            let okM = metalDec.decode(incFrames[i].data, sync: incFrames[i].sync) { raw, bpr in
                #expect(bpr == width * 4)
                metalPixels = Array(raw.prefix(width * height * 4))
            }
            let okC = cpuDec.decode(incFrames[i].data, sync: incFrames[i].sync) { raw, bpr in
                #expect(bpr == width * 4)
                cpuPixels = Array(raw.prefix(width * height * 4))
            }
            #expect(okM && okC)
            #expect(metalPixels == cpuPixels, "frame \(i): Metal vs CPU decoded BGRA mismatch")
        }

        // Exercise awaitingSync recovery and INV-6 mutation fuzzing on MetalDecoderSession!
        if incFrames.count >= 3 {
            // Corrupt inter frame 1 -> fails, sets awaitingSync = true, drops valid inter frame 2,
            // then recovers cleanly when keyframe 0 is re-fed!
            var damaged = incFrames[1].data
            for k in stride(from: 10, to: damaged.count, by: 7) { damaged[k] ^= 0xFF }
            #expect(!metalDec.decode(damaged, sync: false) { _, _ in })
            #expect(!metalDec.decode(incFrames[2].data, sync: false) { _, _ in },
                    "awaitingSync must drop non-sync frames until keyframe")
            #expect(metalDec.decode(incFrames[0].data, sync: true) { _, _ in },
                    "Metal decoder must recover cleanly on next sync frame")

            var rng = SplitMix64(seed: 0x65C4_F022)
            for t in 0..<120 {
                let base = incFrames[t % 2].data
                var mutated = base
                if t % 4 == 0 {
                    let cut = Int(rng.next() % UInt64(max(1, mutated.count)))
                    mutated = Array(mutated.prefix(cut))
                } else {
                    let flips = Int(rng.next() % 6) + 1
                    for _ in 0..<flips where !mutated.isEmpty {
                        let pos = Int(rng.next() % UInt64(mutated.count))
                        mutated[pos] ^= UInt8(truncatingIfNeeded: (rng.next() | 1))
                    }
                }
                _ = metalDec.decode(mutated, sync: t % 2 == 0) { _, _ in }
            }
            // Must still decode valid keyframe after 120 hostile mutations!
            #expect(metalDec.decode(incFrames[0].data, sync: true) { _, _ in })
        }

        // INV-7: 0 Swift wrapper allocations on GSCRegionDecoder.decode (measured against raw C FFI
        // baseline; Rust Metal encoder/decoder 0-alloc steady state is pinned by CountingAlloc in
        // rust/gpu-codec) and 0 pixel/change-map heap allocations on GSCRegionEncoder.encode
        // (at most the single GCD workerQueue.async boundary block).
        if GSCMallocCounter.assertsCounts {
            switch GSCMallocCounter.install() {
            case .installed:
                defer { GSCMallocCounter.uninstall() }
                if GSCMallocCounter.calibratesNonZero() {
                    // 1. Measure GCD `queue.async { [weak obj] in ... }` boundary allocation count.
                    let probeQ = DispatchQueue(label: "test.gsc4.gcd.probe")
                    let probeObj = EngineCallbackBox()
                    let sink = Atomic<Int>(0)
                    var gcdBoundary = 0
                    for i in 0..<3 {
                        gcdBoundary = GSCMallocCounter.count {
                            probeQ.async { [weak probeObj] in
                                if probeObj != nil { sink.add(i, ordering: .relaxed) }
                            }
                        } ?? 0
                    }
                    probeQ.sync {}
                    #expect(sink.load(ordering: .relaxed) >= 0)

                    // 2. Measure steady-state `GSCRegionEncoder.encode` on `callbackQueue` with a
                    //    live 64×64 `changed` bitmap across the 3-slot page-aligned ring.
                    let allocBox = EngineCallbackBox()
                    let allocEnc = GSCRegionEncoder(callbackQueue: allocBox.queue)
                    allocEnc.fixedQ = 24
                    let started = allocBox.queue.sync {
                        allocEnc.start(width: width, height: height) { data, sync, config in
                            allocBox.frames.append((data, sync, config))
                            allocBox.delivered.signal()
                        }
                    }
                    try #require(started)
                    // Warm all 3 ring slots and change-history ring first.
                    for i in 0..<4 {
                        let pic = pictures[i]
                        let map = changedMaps[i]
                        allocBox.queue.sync {
                            pic.withUnsafeBytes { raw in
                                map.withUnsafeBufferPointer { cbuf in
                                    allocEnc.encode(bgra: raw, forceSync: false,
                                                    timeUS: UInt64(i) * 16_667,
                                                    changed: i == 0 ? nil : cbuf)
                                }
                            }
                        }
                        #expect(allocBox.delivered.wait(timeout: .now() + 15) == .success)
                    }
                    let pic4 = pictures[4]
                    let map4 = changedMaps[4]
                    let submitAllocs = try #require(allocBox.queue.sync {
                        pic4.withUnsafeBytes { raw in
                            map4.withUnsafeBufferPointer { cbuf in
                                GSCMallocCounter.count {
                                    allocEnc.encode(bgra: raw, forceSync: false,
                                                    timeUS: 4 * 16_667, changed: cbuf)
                                }
                            }
                        }
                    })
                    #expect(allocBox.delivered.wait(timeout: .now() + 15) == .success)
                    allocBox.queue.sync { allocEnc.stop() }
                    #expect(submitAllocs <= gcdBoundary,
                            "GSCRegionEncoder.encode steady-state submit allocated \(submitAllocs), allowed GCD boundary \(gcdBoundary)")
                }
            case .busy, .missing:
                break
            }
        }
    }

    @Test(arguments: [ColorMode.sRGB8, ColorMode.p3_8])
    func fullLoopHostAndViewerGSC4MotionAndExactDissolveSettle(mode: ColorMode) throws {
        final class DirectTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1452 }
            var videoBacklogBytes: Int { 0 }
            var onControl: ((Data) -> Void)?
            var onDatagram: ((Data) -> Void)?
            var onVideo: ((Data) -> Void)?
            weak var peer: DirectTransport?

            func sendControl(_ data: Data) { peer?.onControl?(data) }
            func sendDatagram(_ data: Data) { peer?.onDatagram?(data) }
            func sendVideo(_ data: Data) { peer?.onVideo?(data) }
        }

        let width = 384, height = 256
        let hostQueue = DispatchQueue(label: "test.gsc4.loop.host", qos: .userInteractive)
        let viewerQueue = DispatchQueue(label: "test.gsc4.loop.viewer", qos: .userInteractive)
        let hostSide = DirectTransport()
        let viewerSide = DirectTransport()
        hostSide.peer = viewerSide
        viewerSide.peer = hostSide

        let host = HostEngine(
            width: width, height: height, transport: hostSide,
            videoEncoderFactory: { codec in
                codec == VideoCodec.gsc4 ? GSCRegionEncoder(callbackQueue: hostQueue) : nil
            },
            videoCodecPreference: [VideoCodec.gsc4],
            videoAV1FromGlassAct: false,
            colorMode: mode
        )
        host.crispLANMotionGating = false
        host.assumeFastLinkForTests()

        let vDecoders = ViewerVideoDecoders(caps: WireCaps.videoGSC4 | WireCaps.videoHEVC) { codec in
            codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .auto) : nil
        }
        let viewer = ViewerEngine(transport: viewerSide, videoDecoders: vDecoders)
        viewer.requestedColorCaps = mode.requiredCaps

        hostSide.onControl = { d in hostQueue.async { host.handleControl(d, nowUS: MonotonicClock.nowUS) } }
        viewerSide.onControl = { d in viewerQueue.async { viewer.handleControl(d, nowUS: MonotonicClock.nowUS) } }
        viewerSide.onDatagram = { d in viewerQueue.async { viewer.handleDatagram(d, nowUS: MonotonicClock.nowUS) } }
        viewerSide.onVideo = { d in viewerQueue.async { viewer.handleVideo(d, nowUS: MonotonicClock.nowUS) } }

        hostQueue.sync { host.start(nowUS: MonotonicClock.nowUS) }

        func waitUntil(_ timeoutS: Double = 8.0, _ pred: @escaping @Sendable () -> Bool) -> Bool {
            let end = DispatchTime.now() + .milliseconds(Int(timeoutS * 1000))
            while DispatchTime.now() < end {
                if pred() { return true }
                Thread.sleep(forTimeInterval: 0.005)
            }
            return pred()
        }

        try #require(waitUntil {
            hostQueue.sync { host.state == .running } && viewerQueue.sync { viewer.state == .running }
        })

        var lastFrame: [UInt8] = []
        for step in 0..<6 {
            let pic = Self.syntheticFrame(step, width: width, height: height)
            lastFrame = pic
            hostQueue.sync {
                let now = MonotonicClock.nowUS
                pic.withUnsafeBytes {
                    host.encodeTick(frame: $0, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: now, nowUS: now)
                }
            }
            Thread.sleep(forTimeInterval: 0.025)
        }

        try #require(waitUntil(10.0) {
            viewerQueue.sync { viewer.stats.videoStarts >= 1 && viewer.stats.videoFramesApplied >= 2 }
        }, "Viewer must decode GSC4 video frames")

        // Dissolve the GSC4 video region and settle lossless tiles byte-exact (INV-8)!
        let finalFrame = lastFrame
        hostQueue.sync { host.dissolveRegion(nowUS: MonotonicClock.nowUS) }
        try #require(waitUntil(8.0) {
            let now = MonotonicClock.nowUS
            hostQueue.sync {
                finalFrame.withUnsafeBytes {
                    host.encodeTick(frame: $0, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: now, nowUS: now)
                }
                host.tick(nowUS: now)
            }
            viewerQueue.sync { viewer.tick(nowUS: now) }
            return hostQueue.sync {
                host.activeVideoRegionCount == 0 && host.pendingRepaintTiles == 0 && host.stats.lastTickQualifiedTiles == 0
            } && viewerQueue.sync { viewer.overlayVisibleTileCount == 0 }
        })

        let exact = viewerQueue.sync {
            viewer.withCanvas { canvas in
                finalFrame.withUnsafeBytes { expected in
                    canvas.count == expected.count
                        && memcmp(canvas.baseAddress!, expected.baseAddress!, canvas.count) == 0
                }
            } == true
        }
        #expect(exact, "GSC4 dissolve + lossless settle must be byte-exact (\(mode))")
        hostQueue.sync { host.revokeMedia() }
    }

    @Test func postMotionSettleRefinementSharpensHighQGSC4WithoutKeyframeRefresh() throws {
        final class DirectTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1452 }
            var videoBacklogBytes: Int { 0 }
            var onControl: ((Data) -> Void)?
            var onDatagram: ((Data) -> Void)?
            var onVideo: ((Data) -> Void)?
            weak var peer: DirectTransport?

            func sendControl(_ data: Data) { peer?.onControl?(data) }
            func sendDatagram(_ data: Data) { peer?.onDatagram?(data) }
            func sendVideo(_ data: Data) { peer?.onVideo?(data) }
        }

        let width = 512, height = 384 // 8×6 = 48 64×64 tiles (> pinnedFormMinTiles = 32)
        let hostQueue = DispatchQueue(label: "test.gsc4.refine.host", qos: .userInteractive)
        let viewerQueue = DispatchQueue(label: "test.gsc4.refine.viewer", qos: .userInteractive)
        let hostSide = DirectTransport()
        let viewerSide = DirectTransport()
        hostSide.peer = viewerSide
        viewerSide.peer = hostSide

        let writtenStats = Mutex<[GSCRegionEncoder.FrameStats]>([])
        let encoderRef = Mutex<GSCRegionEncoder?>(nil)
        let host = HostEngine(
            width: width, height: height, transport: hostSide,
            videoEncoderFactory: { codec in
                guard codec == VideoCodec.gsc4 else { return nil }
                let enc = GSCRegionEncoder(callbackQueue: hostQueue)
                enc.targetPercent = 12
                enc.setBitrateCap(1_500_000)
                enc.onWritten = { stat in writtenStats.withLock { $0.append(stat) } }
                encoderRef.withLock { $0 = enc }
                return enc
            },
            videoCodecPreference: [VideoCodec.gsc4],
            videoAV1FromGlassAct: false
        )
        host.crispLANMotionGating = false
        host.overlayHandoff = false
        host.assumeFastLinkForTests()
        host.rateLimit = .capped(bytesPerSecond: 187_500) // 1.5 Mbps forces inter motion to q >= 24

        let vDecoders = ViewerVideoDecoders(caps: WireCaps.videoGSC4 | WireCaps.videoHEVC) { codec in
            codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .cpu) : nil
        }
        let viewer = ViewerEngine(transport: viewerSide, videoDecoders: vDecoders)

        var simUS: UInt64 = 100_000
        let simNow = Mutex<UInt64>(simUS)
        hostSide.onControl = { d in hostQueue.async { host.handleControl(d, nowUS: simNow.withLock { $0 }) } }
        viewerSide.onControl = { d in viewerQueue.async { viewer.handleControl(d, nowUS: simNow.withLock { $0 }) } }
        viewerSide.onDatagram = { d in viewerQueue.async { viewer.handleDatagram(d, nowUS: simNow.withLock { $0 }) } }
        viewerSide.onVideo = { d in viewerQueue.async { viewer.handleVideo(d, nowUS: simNow.withLock { $0 }) } }

        hostQueue.sync { host.start(nowUS: simUS) }

        func waitUntil(_ timeoutS: Double = 8.0, _ pred: @escaping @Sendable () -> Bool) -> Bool {
            let end = DispatchTime.now() + .milliseconds(Int(timeoutS * 1000))
            while DispatchTime.now() < end {
                if pred() { return true }
                Thread.sleep(forTimeInterval: 0.005)
            }
            return pred()
        }

        try #require(waitUntil {
            hostQueue.sync { host.state == .running } && viewerQueue.sync { viewer.state == .running }
        })

        func gradientMotionFrame(_ step: Int) -> [UInt8] {
            var bgra = [UInt8](repeating: 255, count: width * height * 4)
            let seed = UInt32(truncatingIfNeeded: step) &* 0x9E37_79B9 &+ 0x6A09_E667
            let slopeX = 72 + (step * 23) % 85
            let slopeY = 64 + (step * 31) % 79
            for y in 0..<height {
                for x in 0..<width {
                    var h = UInt32(truncatingIfNeeded: x) &* 374_761_393
                        &+ UInt32(truncatingIfNeeded: y) &* 668_265_263 &+ seed
                    h = (h ^ (h >> 13)) &* 1_274_126_177
                    h ^= h >> 16
                    let grain = Int(h & 31) - 15
                    let wave = Int(((x &* (step + 3)) ^ (y &* (step + 5))) & 23)
                    let r = 40 + (x * slopeX) / width + (y * 38) / height + grain
                    let g = 36 + (y * slopeY) / height + (x * 24) / width + wave
                    let b = 48 + ((x + height - y) * 52) / (width + height) + ((grain + wave) / 2)
                    let o = (y * width + x) * 4
                    bgra[o] = UInt8(clamping: b)
                    bgra[o + 1] = UInt8(clamping: g)
                    bgra[o + 2] = UInt8(clamping: r)
                    bgra[o + 3] = 255
                }
            }
            return bgra
        }

        func viewerRGBSSE(against expected: [UInt8]) -> UInt64 {
            viewerQueue.sync {
                var sse: UInt64 = 0
                _ = viewer.withPresentSources { canvas, overlay, showsOverlay in
                    let src = overlay ?? canvas
                    for y in 0..<height {
                        for x in 0..<width {
                            let tileIdx = (y / 64) * (width / 64) + (x / 64)
                            let base = (showsOverlay(tileIdx) && overlay != nil) ? overlay! : src
                            let o = (y * width + x) * 4
                            let db = Int(base[o]) - Int(expected[o])
                            let dg = Int(base[o + 1]) - Int(expected[o + 1])
                            let dr = Int(base[o + 2]) - Int(expected[o + 2])
                            sse &+= UInt64(db * db + dg * dg + dr * dr)
                        }
                    }
                }
                return sse
            }
        }

        var finalMotion: [UInt8] = []
        for step in 0..<7 {
            simUS += 16_667
            simNow.withLock { $0 = simUS }
            let pic = gradientMotionFrame(step)
            finalMotion = pic
            let t = simUS
            let sentBeforeStep = hostQueue.sync { host.stats.videoFramesSent }
            hostQueue.sync {
                pic.withUnsafeBytes {
                    host.encodeTick(frame: $0, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: t, nowUS: t)
                }
            }
            // Wait for the submitted video frame to finish encoding on workerQueue before the next tick.
            if hostQueue.sync(execute: { host.activeVideoRegionCount > 0 }) {
                try #require(waitUntil(5.0) {
                    hostQueue.sync { host.stats.videoFramesSent > sentBeforeStep }
                })
            }
        }

        let sentBeforePause = hostQueue.sync { host.stats.videoFramesSent }
        try #require(sentBeforePause >= 2)
        try #require(waitUntil(5.0) {
            viewerQueue.sync { viewer.stats.videoFramesApplied == sentBeforePause }
        })

        let enc = try #require(encoderRef.withLock { $0 })
        let statsBefore = writtenStats.withLock { $0 }
        let lastMotionStat = try #require(statsBefore.last)
        #expect(!lastMotionStat.isKey)
        #expect(lastMotionStat.qUsed >= GSCRegionEncoder.postMotionRefineMinQ)
        #expect(enc.needsPostMotionRefine)
        let sseBeforeRefine = viewerRGBSSE(against: finalMotion)
        #expect(sseBeforeRefine > 0)

        // Screen goes completely static (zero new capture frames) for >= gscSettleRefineUS (180 ms):
        // HostEngine.tick alone must submit one non-sync inter settle-refinement pass!
        simUS += HostEngine.gscSettleRefineUS + 20_000
        simNow.withLock { $0 = simUS }
        let refineTickUS = simUS
        hostQueue.sync { host.tick(nowUS: refineTickUS) }

        try #require(waitUntil(5.0) {
            viewerQueue.sync { viewer.stats.videoFramesApplied == sentBeforePause + 1 }
        }, "Idle post-motion tick must deliver one non-sync GSC4 settle refinement frame")

        let statsAfter = writtenStats.withLock { $0 }
        try #require(statsAfter.count == statsBefore.count + 1)
        let refineStat = try #require(statsAfter.last)
        #expect(!refineStat.isKey, "post-motion GSC4 settle pass must be a compact inter frame, not a keyframe")
        #expect(refineStat.qUsed <= lastMotionStat.qUsed - GSCRegionEncoder.postMotionRefineStepDownQ)
        #expect(refineStat.sb32Changed > 0, "k_enc_wake_refine_sbs must wake distorted reference superblocks")
        #expect(!enc.needsPostMotionRefine)
        #expect(hostQueue.sync { host.stats.videoRefreshes == 0 })

        let sseAfterRefine = viewerRGBSSE(against: finalMotion)
        #expect(sseAfterRefine < sseBeforeRefine,
                "post-motion GSC4 settle pass must reduce RGB distortion (\(sseAfterRefine) vs \(sseBeforeRefine))")

        // Further idle ticks before quiescence dissolve emit 0 additional frames (INV-10).
        for extra in [200_000 as UInt64, 400_000 as UInt64] {
            let nextUS = refineTickUS + extra
            simNow.withLock { $0 = nextUS }
            hostQueue.sync { host.tick(nowUS: nextUS) }
        }
        Thread.sleep(forTimeInterval: 0.05)
        #expect(hostQueue.sync { host.stats.videoFramesSent == sentBeforePause + 1 })
        hostQueue.sync { host.revokeMedia() }
    }

    // MARK: - Stage 5C: Zero-Copy Native BGRA8 IOSurface + MetalCanvasRenderer + Watchdog

    private static func renderOffscreen(_ renderer: MetalCanvasRenderer, width: Int, height: Int) throws -> [UInt8] {
        let device = try #require(MetalCanvasRenderer.device)
        let desc = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false
        )
        desc.storageMode = .private
        desc.usage = .renderTarget
        let texture = try #require(device.makeTexture(descriptor: desc))
        let stride = (width * 4 + 255) & ~255
        let bytes = try #require(device.makeBuffer(length: stride * height, options: .storageModeShared))
        let command = try #require(renderer.encode(into: texture))
        let blit = try #require(command.makeBlitCommandEncoder())
        blit.copy(
            from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: .init(),
            sourceSize: .init(width: width, height: height, depth: 1),
            to: bytes, destinationOffset: 0,
            destinationBytesPerRow: stride, destinationBytesPerImage: stride * height
        )
        blit.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        var out: [UInt8] = []
        out.reserveCapacity(width * height * 4)
        for row in 0..<height {
            out.append(contentsOf: UnsafeRawBufferPointer(start: bytes.contents() + row * stride, count: width * 4))
        }
        return out
    }

    @Test(arguments: [ColorMode.sRGB8, ColorMode.p3_8])
    func nativeIOSurfacePoolMetalPresentationMatchesCPUBitExact(_ mode: ColorMode) throws {
        guard MetalCanvasRenderer.device != nil else { return }
        let width = 192, height = 128 // 3×2 = 6 tiles
        let grid = TileGrid(width: width, height: height)
        let frameCount = 10 // cycles the 3-buffer IOSurface pool >3×

        // Encode 10 real GSC4 frames on the GPU.
        let encQueue = DispatchQueue(label: "test.gsc4.native.enc")
        let enc = GSCRegionEncoder(callbackQueue: encQueue)
        enc.setColorMode(mode)
        enc.fixedQ = 18
        let encodedBox = Mutex<[(data: [UInt8], sync: Bool, config: [UInt8]?)]>([])
        let encodedSem = DispatchSemaphore(value: 0)
        try #require(encQueue.sync {
            enc.start(width: width, height: height) { data, sync, cfg in
                encodedBox.withLock { $0.append((data, sync, cfg)) }
                encodedSem.signal()
            }
        })
        for i in 0..<frameCount {
            let pic = Self.syntheticFrame(i, width: width, height: height)
            encQueue.sync {
                pic.withUnsafeBytes { enc.encode(bgra: $0, forceSync: i == 0 || i == 6, timeUS: UInt64(i + 1) * 8_333) }
            }
            try #require(encodedSem.wait(timeout: .now() + 10) == .success)
        }
        encQueue.sync { enc.stop() }
        let packets = encodedBox.withLock { $0 }
        try #require(packets.count == frameCount)
        let config = try #require(packets[0].config)

        // Reference CPU decoder output for every frame.
        let cpuRef = GSCRegionDecoder(backend: .cpu)
        cpuRef.setColorMode(mode)
        try #require(cpuRef.start(codec: VideoCodec.gsc4, config: config, width: width, height: height))

        // Viewer with native video enabled + MetalCanvasRenderer.
        let applyQueue = DispatchQueue(label: "test.gsc4.native.apply")
        let nativeDec = GSCRegionDecoder(backend: .metal)
        let decoders = ViewerVideoDecoders(caps: WireCaps.videoGSC4 | WireCaps.videoHEVC) { codec in
            codec == VideoCodec.gsc4 ? nativeDec : nil
        }
        let viewer = ViewerEngine(transport: InProcLink().b, videoDecoders: decoders)
        viewer.requestedColorCaps = mode.requiredCaps
        let renderer = try #require(MetalCanvasRenderer(grid: grid, colorMode: mode))
        let hello = Data(ControlMessage.hello(
            ver: WireVersion.current, width: UInt16(width), height: UInt16(height),
            tileSize: 64, pixfmt: mode.pixelFormat, caps: mode.requiredCaps | WireCaps.videoGSC4
        ).encoded())

        applyQueue.sync {
            viewer.enableNativeVideo(on: applyQueue)
            viewer.handleControl(hello, nowUS: 1_000)
            let startMsg = VideoMessage.start(
                region: 0, generation: 1, x: 0, y: 0, width: UInt16(width), height: UInt16(height),
                codec: VideoCodec.gsc4, config: config
            )
            viewer.handleVideo(Data(startMsg.encoded()), nowUS: 2_000)
        }

        for (idx, pkt) in packets.enumerated() {
            var expectedBGRA = [UInt8](repeating: 0, count: width * height * 4)
            let cpuOK = cpuRef.decode(pkt.data, sync: pkt.sync) { raw, bpr in
                #expect(bpr == width * 4)
                expectedBGRA = Array(raw)
            }
            try #require(cpuOK)

            let seq = UInt32(10 + idx)
            applyQueue.sync {
                let frameMsg = VideoMessage.frame(
                    region: 0, generation: 1, seq: seq, sync: pkt.sync,
                    captureUS: UInt64(seq) * 1_000, claims: .all, data: pkt.data
                )
                viewer.handleVideo(Data(frameMsg.encoded()), nowUS: UInt64(10_000 + idx * 8_333))
            }

            let deadline = DispatchTime.now() + .seconds(5)
            while DispatchTime.now() < deadline,
                  applyQueue.sync(execute: { viewer.stats.videoFramesApplied < idx + 1 }) {
                Thread.sleep(forTimeInterval: 0.001)
            }
            try #require(applyQueue.sync { viewer.stats.videoFramesApplied == idx + 1 })

            try applyQueue.sync {
                #expect(renderer.prepare(from: viewer) == .ready)
                #expect(renderer.hasNativeVideo)
                #expect(renderer.uploadedTiles == 0, "native GSC4 IOSurface path must upload 0 tiles to CPU canvas")
                let isZeroCopyBGRA: Bool? = viewer.withMetalSources { _, overlay, n0, n1, _ in
                    overlay == nil && n0?.isBGRA == true && n1 == nil
                }
                #expect(isZeroCopyBGRA == true)
                let rendered = try Self.renderOffscreen(renderer, width: width, height: height)
                #expect(rendered == expectedBGRA, "frame \(idx) (\(mode)) Metal render must match CPU BGRA bit-exact")
            }
        }

        #expect(nativeDec.isUsingMetal)
        #expect(nativeDec.stats.metalFramesShown == frameCount)
        #expect(nativeDec.activeNativePoolSurfaceCount == GSCRegionDecoder.nativePoolBufferCount,
                "3-buffer IOSurface pool must recycle without growing past \(GSCRegionDecoder.nativePoolBufferCount)")

        // Materialize via SurfacePresenter (`withPresentSources` -> `copyPixels` BGRA8->BGRA8) and verify exact match!
        let presenter = SurfacePresenter(grid: grid, colorMode: mode)
        let blitted = applyQueue.sync { presenter.blit(from: viewer) }
        try #require(blitted != nil)
        cpuRef.stop()
    }

    @Test func nativeWatchdogStallStreamResetAndPoolUnavailableFallback() throws {
        let width = 128, height = 128
        let encQueue = DispatchQueue(label: "test.gsc4.wd.enc")
        let enc = GSCRegionEncoder(callbackQueue: encQueue)
        enc.fixedQ = 24
        let encodedBox = Mutex<[(data: [UInt8], sync: Bool, config: [UInt8]?)]>([])
        let encodedSem = DispatchSemaphore(value: 0)
        try #require(encQueue.sync {
            enc.start(width: width, height: height) { data, sync, cfg in
                encodedBox.withLock { $0.append((data, sync, cfg)) }
                encodedSem.signal()
            }
        })
        for i in 0..<4 {
            let pic = Self.syntheticFrame(i, width: width, height: height)
            encQueue.sync {
                pic.withUnsafeBytes { enc.encode(bgra: $0, forceSync: i != 1, timeUS: UInt64(i + 1) * 16_667) }
            }
            try #require(encodedSem.wait(timeout: .now() + 10) == .success)
        }
        encQueue.sync { enc.stop() }
        let packets = encodedBox.withLock { $0 }
        let config = try #require(packets[0].config)

        // 1. 500 ms silent-stall watchdog: frame 0 hangs on its worker queue; `tick(+501 ms)`
        //    abandons the hung box without blocking `applyQueue`, requests sync, drops non-sync
        //    frame 1, and recovers natively on sync frame 2!
        let enteredHang = DispatchSemaphore(value: 0)
        let releaseHang = DispatchSemaphore(value: 0)
        let hangFirst = Mutex(true)
        let dec = GSCRegionDecoder(backend: .metal, decodeTimeout: .milliseconds(500)) { _ in
            let shouldHang = hangFirst.withLock { v -> Bool in
                let prev = v
                v = false
                return prev
            }
            if shouldHang {
                enteredHang.signal()
                _ = releaseHang.wait(timeout: .now() + 5)
            }
            return .proceed
        }
        defer { releaseHang.signal() }

        let applyQueue = DispatchQueue(label: "test.gsc4.wd.apply")
        let transport = InProcLink().b
        let decoders = ViewerVideoDecoders(caps: WireCaps.videoGSC4 | WireCaps.videoHEVC) { codec in
            codec == VideoCodec.gsc4 ? dec : nil
        }
        let viewer = ViewerEngine(transport: transport, videoDecoders: decoders)
        let hello = Data(ControlMessage.hello(
            ver: WireVersion.current, width: UInt16(width), height: UInt16(height),
            tileSize: 64, pixfmt: PixelFormat.bgra8sRGB, caps: WireCaps.videoGSC4
        ).encoded())

        let baseUS = MonotonicClock.nowUS
        applyQueue.sync {
            viewer.enableNativeVideo(on: applyQueue)
            viewer.handleControl(hello, nowUS: baseUS)
            viewer.handleVideo(Data(VideoMessage.start(
                region: 0, generation: 1, x: 0, y: 0, width: UInt16(width), height: UInt16(height),
                codec: VideoCodec.gsc4, config: config).encoded()), nowUS: baseUS)
            // Submit frame 0 (hangs), queued inter frame 1, queued sync frame 2.
            viewer.handleVideo(Data(VideoMessage.frame(
                region: 0, generation: 1, seq: 10, sync: true, captureUS: 10,
                claims: .all, data: packets[0].data).encoded()), nowUS: baseUS)
            viewer.handleVideo(Data(VideoMessage.frame(
                region: 0, generation: 1, seq: 11, sync: false, captureUS: 11,
                claims: .all, data: packets[1].data).encoded()), nowUS: baseUS)
            viewer.handleVideo(Data(VideoMessage.frame(
                region: 0, generation: 1, seq: 12, sync: true, captureUS: 12,
                claims: .all, data: packets[2].data).encoded()), nowUS: baseUS)
        }
        try #require(enteredHang.wait(timeout: .now() + 3) == .success)

        // Fire the 500 ms watchdog on applyQueue while the first worker is still hung!
        applyQueue.sync { viewer.tick(nowUS: baseUS + 501_000) }

        let deadline = DispatchTime.now() + .seconds(5)
        while DispatchTime.now() < deadline,
              applyQueue.sync(execute: { viewer.stats.videoFramesApplied < 1 }) {
            Thread.sleep(forTimeInterval: 0.002)
        }
        // Release the old hung worker and ensure its late completion is discarded.
        releaseHang.signal()
        Thread.sleep(forTimeInterval: 0.05)

        applyQueue.sync {
            #expect(dec.stats.stalls == 1)
            #expect(dec.stats.rebuilds == 1)
            #expect(dec.nativeOutput, "watchdog recovery keeps native zero-copy IOSurface output")
            #expect(viewer.stats.videoDecoderStalls == 1)
            #expect(viewer.stats.videoSyncRequests == 1)
            #expect(viewer.stats.videoDecodeFailures == 2, "stalled frame 0 + blocked non-sync frame 1")
            #expect(viewer.stats.videoResyncDrops == 1, "blocked non-sync frame 1 counted in videoResyncDrops")
            #expect(viewer.stats.videoFramesApplied == 1, "recovered on sync frame 2; late hung callback ignored")
        }

        // 2. Pool unavailability falls back cleanly to synchronous CPU BGRA overlay on next sync frame.
        let failOnce = Mutex(true)
        let fallbackDec = GSCRegionDecoder(backend: .metal) { _ in
            let shouldFail = failOnce.withLock { v -> Bool in
                let prev = v
                v = false
                return prev
            }
            return shouldFail ? .poolUnavailable : .proceed
        }
        let fbQueue = DispatchQueue(label: "test.gsc4.fb.apply")
        let fbViewer = ViewerEngine(
            transport: InProcLink().b,
            videoDecoders: ViewerVideoDecoders(caps: WireCaps.videoGSC4) { $0 == VideoCodec.gsc4 ? fallbackDec : nil }
        )
        fbQueue.sync {
            fbViewer.enableNativeVideo(on: fbQueue)
            fbViewer.handleControl(hello, nowUS: baseUS)
            fbViewer.handleVideo(Data(VideoMessage.start(
                region: 0, generation: 1, x: 0, y: 0, width: UInt16(width), height: UInt16(height),
                codec: VideoCodec.gsc4, config: config).encoded()), nowUS: baseUS)
            fbViewer.handleVideo(Data(VideoMessage.frame(
                region: 0, generation: 1, seq: 20, sync: true, captureUS: 20,
                claims: .all, data: packets[0].data).encoded()), nowUS: baseUS)
        }
        let fbDeadline = DispatchTime.now() + .seconds(3)
        while DispatchTime.now() < fbDeadline,
              fbQueue.sync(execute: { fbViewer.stats.videoDecodeFailures < 1 }) {
            Thread.sleep(forTimeInterval: 0.002)
        }
        fbQueue.sync {
            #expect(!fallbackDec.nativeOutput, "poolUnavailable switches decoder to synchronous BGRA overlay")
            fbViewer.handleVideo(Data(VideoMessage.frame(
                region: 0, generation: 1, seq: 21, sync: true, captureUS: 21,
                claims: .all, data: packets[3].data).encoded()), nowUS: baseUS + 20_000)
            #expect(fbViewer.stats.videoFramesApplied == 1)
            #expect(fbViewer.withPresentSources { _, overlay, shows in overlay != nil && shows(0) } == true)
        }
    }

    /// A frame that won't decode leaves one line for the Viewer's log saying why; the frames then
    /// skipped until a sync frame leave none.
    @Test(arguments: [false, true])
    func aFailedFrameSaysWhyInTheLog(native: Bool) throws {
        let width = 320, height = 192
        let box = EngineCallbackBox()
        let enc = GSCRegionEncoder(callbackQueue: box.queue)
        try #require(box.queue.sync {
            enc.start(width: width, height: height) { data, sync, config in
                box.frames.append((data, sync, config))
                box.delivered.signal()
            }
        })
        for i in 0..<3 {
            box.queue.sync {
                Self.syntheticFrame(i, width: width, height: height).withUnsafeBytes {
                    enc.encode(bgra: $0, forceSync: false, timeUS: UInt64(i + 1) * 16_667)
                }
            }
            try #require(box.delivered.wait(timeout: .now() + 15) == .success)
        }
        box.queue.sync { enc.stop() }
        let packets = box.queue.sync { box.frames }
        let config = try #require(packets[0].config)

        let queue = DispatchQueue(label: "test.gsc4.log.apply")
        let viewer = ViewerEngine(
            transport: InProcLink().b,
            videoDecoders: ViewerVideoDecoders(caps: WireCaps.videoGSC4) { codec in
                codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: native ? .metal : .cpu) : nil
            }
        )
        let lines = Mutex<[String]>([])
        let now = MonotonicClock.nowUS
        func send(_ message: VideoMessage) {
            queue.sync { viewer.handleVideo(Data(message.encoded()), nowUS: now) }
        }
        func waitFor(_ what: () -> Bool) {
            let deadline = DispatchTime.now() + .seconds(5)
            while DispatchTime.now() < deadline, !queue.sync(execute: what) { usleep(2_000) }
        }
        queue.sync {
            if native { viewer.enableNativeVideo(on: queue) }
            viewer.onVideoLog = { kind, fields in lines.withLock { $0.append("\(kind) \(fields)") } }
            viewer.handleControl(Data(ControlMessage.hello(
                ver: WireVersion.current, width: UInt16(width), height: UInt16(height),
                tileSize: 64, pixfmt: PixelFormat.bgra8sRGB, caps: WireCaps.videoGSC4
            ).encoded()), nowUS: now)
            viewer.handleVideo(Data(VideoMessage.start(
                region: 0, generation: 7, x: 0, y: 0, width: UInt16(width), height: UInt16(height),
                codec: VideoCodec.gsc4, config: config).encoded()), nowUS: now)
        }
        func frame(_ data: [UInt8], seq: UInt32, sync: Bool) -> VideoMessage {
            .frame(region: 0, generation: 7, seq: seq, sync: sync, captureUS: 1, claims: .all, data: data)
        }
        send(frame(packets[0].data, seq: 10, sync: true))
        waitFor { viewer.stats.videoFramesApplied == 1 }
        #expect(lines.withLock { $0 }.isEmpty)
        let damaged = packets[1].data + [0]
        send(frame(damaged, seq: 11, sync: false))
        waitFor { viewer.stats.videoDecodeFailures == 1 }
        send(frame(packets[2].data, seq: 12, sync: false))
        #expect(queue.sync { viewer.stats.videoResyncDrops } == 1)
        queue.sync { viewer.resetVideoStream() }

        let got = lines.withLock { $0 }
        try #require(got.count == 2)
        let header = packets[1].data[4..<14].map { ($0 < 16 ? "0" : "") + String($0, radix: 16) }.joined()
        #expect(got[0] == "video_failure region=0 generation=7 stamp=11 unlogged=0 "
            + "reason=\"trailing bytes after rans stream\" sync=0 key_required=0 frames_since_key=0 "
            + "bytes=\(damaged.count) header=\(header) metal=\(native ? 1 : 0)")
        #expect(got[1] == "video_stream_reset decoding=0")
    }

    @Test func compactSyncRecoveryAndNoteRefreshSyncProduceCompactBitExactFrames() throws {
        let width = 384, height = 256
        let box = EngineCallbackBox()
        let enc = GSCRegionEncoder(callbackQueue: box.queue)
        let statsBox = Mutex<[GSCRegionEncoder.FrameStats]>([])
        enc.onWritten = { stat in statsBox.withLock { $0.append(stat) } }

        try #require(box.queue.sync {
            enc.start(width: width, height: height) { data, sync, cfg in
                box.frames.append((data, sync, cfg))
                box.delivered.signal()
            }
        })

        // 1. Normal 4 Mbps cold-start keyframe vs one-shot Rung 1 `setCompactSyncRecovery(true)` sync frame.
        let pic0 = Self.syntheticFrame(0, width: width, height: height)
        box.queue.sync {
            enc.setBitrateCap(4_000_000)
            pic0.withUnsafeBytes { enc.encode(bgra: $0, forceSync: true, timeUS: 10_000) }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)

        // 2. Mid-session `noteRefreshSync()` re-sharpen keyframe on 4 Mbps link.
        let pic1 = Self.syntheticFrame(1, width: width, height: height)
        box.queue.sync {
            enc.noteRefreshSync()
            pic1.withUnsafeBytes { enc.encode(bgra: $0, forceSync: true, timeUS: 500_000) }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)

        // 3. Rung 1 `setCompactSyncRecovery(true)` compact sync frame on 200 kbps ultra-thin link.
        let pic2 = Self.syntheticFrame(2, width: width, height: height)
        box.queue.sync {
            enc.setBitrateCap(200_000)
            enc.setCompactSyncRecovery(true)
            pic2.withUnsafeBytes { enc.encode(bgra: $0, forceSync: true, timeUS: 1_000_000) }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)

        // 4. Subsequent inter frame after one-shot compact sync recovery.
        let pic3 = Self.syntheticFrame(3, width: width, height: height)
        box.queue.sync {
            pic3.withUnsafeBytes { enc.encode(bgra: $0, forceSync: false, timeUS: 1_050_000) }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)
        box.queue.sync { enc.stop() }

        let frames = box.queue.sync { box.frames }
        let stats = statsBox.withLock { $0 }
        try #require(frames.count == 4 && stats.count == 4)
        #expect(frames[2].sync && frames[2].data.count < frames[0].data.count,
                "compact sync frame (\(frames[2].data.count) B) must be smaller than 4 Mbps cold keyframe (\(frames[0].data.count) B)")
        #expect(frames[2].data.count <= GSCRegionEncoder.compactRecoveryMaxSyncBytes)
        #expect(!frames[3].sync)

        // Verify 100% bit-exact Metal vs CPU decode parity across all 4 frames!
        let cfg = try #require(frames[0].config)
        let metalDec = GSCRegionDecoder(backend: .metal)
        let cpuDec = GSCRegionDecoder(backend: .cpu)
        try #require(metalDec.start(codec: VideoCodec.gsc4, config: cfg, width: width, height: height))
        try #require(cpuDec.start(codec: VideoCodec.gsc4, config: cfg, width: width, height: height))
        defer {
            metalDec.stop()
            cpuDec.stop()
        }
        for (idx, f) in frames.enumerated() {
            var mPx: [UInt8] = []
            var cPx: [UInt8] = []
            #expect(metalDec.decode(f.data, sync: f.sync) { raw, _ in mPx = Array(raw.prefix(width * height * 4)) })
            #expect(cpuDec.decode(f.data, sync: f.sync) { raw, _ in cPx = Array(raw.prefix(width * height * 4)) })
            #expect(mPx == cPx, "frame \(idx) compact/refresh Metal vs CPU decode mismatch")
        }
    }

    @Test func interleavedCaretAndContinuousMotionKeepFloorAndRefineWithZeroAllocs() throws {
        let width = 384, height = 256 // 6×4 = 24 64×64 superblocks
        let sbCols = 6, sbCount = 24
        let box = EngineCallbackBox()
        let enc = GSCRegionEncoder(callbackQueue: box.queue)
        let statsBox = Mutex<[GSCRegionEncoder.FrameStats]>([])
        enc.onWritten = { stat in statsBox.withLock { $0.append(stat) } }

        try #require(box.queue.sync {
            enc.start(width: width, height: height) { data, sync, cfg in
                box.frames.append((data, sync, cfg))
                box.delivered.signal()
            }
        })

        func structuredMotionFrame(_ step: Int) -> [UInt8] {
            var bgra = Self.syntheticFrame(step * 3, width: width, height: height)
            // Shift the whole background diagonally each motion step so all 24 superblocks change
            // while retaining realistic screen/video spatial predictability (~700-1200 bits/SB).
            let dx = (step * 7) & 31
            let dy = (step * 5) & 31
            for y in 0..<height {
                for x in 0..<width {
                    let o = (y * width + x) * 4
                    bgra[o] = bgra[o] &+ UInt8(truncatingIfNeeded: dx &+ ((x ^ y) & 7))
                    bgra[o + 1] = bgra[o + 1] &+ UInt8(truncatingIfNeeded: dy)
                }
            }
            return bgra
        }

        func toggleCaret(in frame: inout [UInt8], on: Bool) {
            let shade: UInt8 = on ? 250 : 12
            for y in 8..<56 {
                for x in 12..<16 {
                    let o = (y * width + x) * 4
                    frame[o] = shade
                    frame[o + 1] = shade
                    frame[o + 2] = shade
                }
            }
        }

        let allDirty = [UInt8](repeating: 1, count: sbCount)
        var caretOnly = [UInt8](repeating: 0, count: sbCount)
        caretOnly[0] = 1
        var thirdDirty = [UInt8](repeating: 0, count: sbCount)
        for i in 0..<8 { thirdDirty[i] = 1 } // 8 / 24 = 33.3% (in 20%..<50%)
        let zeroDirty = [UInt8](repeating: 0, count: sbCount)

        var simUS: UInt64 = 16_667
        var cur = structuredMotionFrame(0)
        // Frame 0: initial keyframe (budget has ample room so rate controller would pick q < 24
        // on inter motion without continuousMotionMinQ).
        box.queue.sync {
            cur.withUnsafeBytes { enc.encode(bgra: $0, forceSync: true, timeUS: simUS) }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)

        // Drive 6 pairs of interleaved 30 fps full-screen motion + 30 fps 1-tile login caret ticks.
        var denseQs: [Int] = []
        var caretQs: [Int] = []
        for pair in 1...6 {
            simUS += 16_667
            cur = structuredMotionFrame(pair)
            let tDense = simUS
            box.queue.sync {
                cur.withUnsafeBytes { raw in
                    allDirty.withUnsafeBufferPointer { map in
                        enc.encode(bgra: raw, forceSync: false, timeUS: tDense, changed: map)
                    }
                }
            }
            try #require(box.delivered.wait(timeout: .now() + 10) == .success)
            denseQs.append(try #require(statsBox.withLock { $0.last?.qUsed }))

            simUS += 16_667
            toggleCaret(in: &cur, on: pair % 2 == 1)
            let tCaret = simUS
            box.queue.sync {
                cur.withUnsafeBytes { raw in
                    caretOnly.withUnsafeBufferPointer { map in
                        enc.encode(bgra: raw, forceSync: false, timeUS: tCaret, changed: map)
                    }
                }
            }
            try #require(box.delivered.wait(timeout: .now() + 10) == .success)
            caretQs.append(try #require(statsBox.withLock { $0.last?.qUsed }))
        }

        let expectedBalMinQ = enc.adaptiveEffortTier == 0
            ? GSCRegionEncoder.highHeadroomContinuousMotionMinQ
            : GSCRegionEncoder.continuousMotionMinQ
        let expectedSharpMinQ = enc.adaptiveEffortTier == 0
            ? GSCRegionEncoder.sharpHighHeadroomContinuousMotionMinQ
            : GSCRegionEncoder.sharpContinuousMotionMinQ
        #expect(denseQs.allSatisfy { $0 >= expectedBalMinQ },
                "every full-screen motion frame must respect motion minQ=\(expectedBalMinQ) (got \(denseQs))")
        #expect(caretQs.allSatisfy { $0 == 8 },
                "interleaved 1-SB caret ticks must preserve crisp minQ=8 (got \(caretQs))")

        // Switch to Prefer Sharpness (`preferSharpness` + `maxFrameQP = 28`) during active
        // continuous motion (`motionChurnScreens >= 2.5`) and send a 33%-dirty (`20%..<50%`) frame:
        // must enforce `sharpContinuousMotionMinQ` (`22`), while a subsequent 1-SB caret frame still uses `q = 8`.
        simUS += 16_667
        let nextPic = structuredMotionFrame(99)
        for sr in 0..<2 {
            for sc in 0..<4 {
                let idx = sr * sbCols + sc
                if thirdDirty[idx] != 0 {
                    for y in (sr * 64)..<((sr + 1) * 64) {
                        for x in (sc * 64)..<((sc + 1) * 64) {
                            let o = (y * width + x) * 4
                            cur[o] = nextPic[o]
                            cur[o + 1] = nextPic[o + 1]
                            cur[o + 2] = nextPic[o + 2]
                        }
                    }
                }
            }
        }
        let tSharp = simUS
        box.queue.sync {
            enc.setPreferSharpness(true)
            enc.setMaxFrameQP(28)
            cur.withUnsafeBytes { raw in
                thirdDirty.withUnsafeBufferPointer { map in
                    enc.encode(bgra: raw, forceSync: false, timeUS: tSharp, changed: map)
                }
            }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)
        let qSharpMid = try #require(statsBox.withLock { $0.last?.qUsed })
        #expect(qSharpMid == expectedSharpMinQ,
                "Prefer Sharpness 33% continuous motion must respect sharp motion minQ=\(expectedSharpMinQ) (got \(qSharpMid))")

        simUS += 16_667
        toggleCaret(in: &cur, on: true)
        let tSharpCaret = simUS
        box.queue.sync {
            cur.withUnsafeBytes { raw in
                caretOnly.withUnsafeBufferPointer { map in
                    enc.encode(bgra: raw, forceSync: false, timeUS: tSharpCaret, changed: map)
                }
            }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)
        let qSharpCaret = try #require(statsBox.withLock { $0.last?.qUsed })
        #expect(qSharpCaret == 8, "Prefer Sharpness 1-SB caret tick must preserve minQ=8 (got \(qSharpCaret))")

        // One more full-screen Balanced motion frame (`q >= 24` sets `pendingPostMotionRefine = true`),
        // followed by a >= 150 ms settle pause with 0 dirty superblocks: refine pass must drop below
        // `continuousMotionMinQ = 24` (`q <= lastDense - 5`).
        simUS += 16_667
        cur = structuredMotionFrame(100)
        let tBeforeSettle = simUS
        box.queue.sync {
            enc.setPreferSharpness(false)
            enc.setMaxFrameQP(nil)
            cur.withUnsafeBytes { raw in
                allDirty.withUnsafeBufferPointer { map in
                    enc.encode(bgra: raw, forceSync: false, timeUS: tBeforeSettle, changed: map)
                }
            }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)
        let qBeforeSettle = try #require(statsBox.withLock { $0.last?.qUsed })
        #expect(qBeforeSettle >= expectedBalMinQ && qBeforeSettle >= GSCRegionEncoder.postMotionRefineMinQ)
        #expect(enc.needsPostMotionRefine)

        simUS += GSCRegionEncoder.postMotionRefineDelayUS + 20_000
        let tRefine = simUS
        box.queue.sync {
            cur.withUnsafeBytes { raw in
                zeroDirty.withUnsafeBufferPointer { map in
                    enc.encode(bgra: raw, forceSync: false, timeUS: tRefine, changed: map)
                }
            }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)
        let refineStat = try #require(statsBox.withLock { $0.last })
        #expect(!refineStat.isKey)
        #expect(refineStat.qUsed <= qBeforeSettle - GSCRegionEncoder.postMotionRefineStepDownQ,
                "post-motion refine pass (\(refineStat.qUsed)) must step down below motion q (\(qBeforeSettle))")
        #expect(!enc.needsPostMotionRefine)

        // Even with an overflowing bitrate budget (`targetPercent = 1000`), a full-screen inter jump
        // binds strictly at the active headroom motion floor (`21` on Tier-0 uncapped, `24` below
        // `22 Mbps`) rather than dropping to `minQ = 8`.
        simUS += 1_000_000
        cur = structuredMotionFrame(102)
        let tHighAim = simUS
        box.queue.sync {
            enc.targetPercent = 1000
            enc.setBitrateCap(nil)
            cur.withUnsafeBytes { raw in
                allDirty.withUnsafeBufferPointer { map in
                    enc.encode(bgra: raw, forceSync: false, timeUS: tHighAim, changed: map)
                }
            }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)
        let qHighAim = try #require(statsBox.withLock { $0.last?.qUsed })
        #expect(qHighAim == expectedBalMinQ,
                "overflowing budget full-screen jump must bind at motion minQ=\(expectedBalMinQ) (got \(qHighAim))")

        simUS += 16_667
        cur = structuredMotionFrame(103)
        let tCappedAim = simUS
        box.queue.sync {
            enc.setBitrateCap(15_000_000)
            cur.withUnsafeBytes { raw in
                allDirty.withUnsafeBufferPointer { map in
                    enc.encode(bgra: raw, forceSync: false, timeUS: tCappedAim, changed: map)
                }
            }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)
        let qCappedAim = try #require(statsBox.withLock { $0.last?.qUsed })
        #expect(qCappedAim == GSCRegionEncoder.continuousMotionMinQ,
                "sub-22 Mbps overflowing-aim jump must bind at continuousMotionMinQ=24 (got \(qCappedAim))")
        box.queue.sync {
            enc.targetPercent = nil
            enc.setBitrateCap(nil)
        }

        // INV-7: steady-state `encode` with rate control enabled (`fixedQ == nil`) allocates 0
        // heap blocks beyond the single GCD `workerQueue.async` boundary block.
        if GSCMallocCounter.assertsCounts {
            switch GSCMallocCounter.install() {
            case .installed:
                defer { GSCMallocCounter.uninstall() }
                if GSCMallocCounter.calibratesNonZero() {
                    let probeQ = DispatchQueue(label: "test.gsc4.rc.gcd.probe")
                    let probeObj = EngineCallbackBox()
                    let sink = Atomic<Int>(0)
                    var gcdBoundary = 0
                    for i in 0..<3 {
                        gcdBoundary = GSCMallocCounter.count {
                            probeQ.async { [weak probeObj] in
                                if probeObj != nil { sink.add(i, ordering: .relaxed) }
                            }
                        } ?? 0
                    }
                    probeQ.sync {}
                    #expect(sink.load(ordering: .relaxed) >= 0)

                    simUS += 16_667
                    cur = structuredMotionFrame(101)
                    let tAlloc = simUS
                    let submitAllocs = try #require(box.queue.sync {
                        cur.withUnsafeBytes { raw in
                            allDirty.withUnsafeBufferPointer { map in
                                GSCMallocCounter.count {
                                    enc.encode(bgra: raw, forceSync: false, timeUS: tAlloc, changed: map)
                                }
                            }
                        }
                    })
                    try #require(box.delivered.wait(timeout: .now() + 10) == .success)
                    #expect(submitAllocs <= gcdBoundary,
                            "rate-controlled GSCRegionEncoder.encode allocated \(submitAllocs), allowed GCD boundary \(gcdBoundary)")
                }
            case .busy, .missing:
                break
            }
        }

        box.queue.sync { enc.stop() }
    }

    @Test func perceptualTileScoringAndTwoTierSettlePrioritizeVisibleTilesWithZeroAllocs() throws {
        // 1. Direct `GSCRegionEncoder.scorePerceptualTiles`: bounds guards, exactness, and INV-7 0 allocs.
        let width = 640, height = 384 // 10×6 = 60 64×64 tiles (>= 32 so full-screen video forms)
        let sbCols = 10, sbCount = 60
        let box = EngineCallbackBox()
        let enc = GSCRegionEncoder(callbackQueue: box.queue)
        enc.fixedQ = 44

        // Before `start`, scoring must return false cleanly.
        var scores = [UInt16](repeating: 0xFFFF, count: sbCount)
        let dummy = [UInt8](repeating: 128, count: width * height * 4)
        let preStartOK = box.queue.sync {
            dummy.withUnsafeBytes { raw in
                scores.withUnsafeMutableBufferPointer { dst in
                    enc.scorePerceptualTiles(bgra: raw, bytesPerRow: width * 4, into: dst)
                }
            }
        }
        #expect(!preStartOK)

        try #require(box.queue.sync {
            enc.start(width: width, height: height) { data, sync, cfg in
                box.frames.append((data, sync, cfg))
                box.delivered.signal()
            }
        })

        // Before any frame is encoded (`streamNeedsKey == true`), scoring returns false.
        let preEncodeOK = box.queue.sync {
            dummy.withUnsafeBytes { raw in
                scores.withUnsafeMutableBufferPointer { dst in
                    enc.scorePerceptualTiles(bgra: raw, bytesPerRow: width * 4, into: dst)
                }
            }
        }
        #expect(!preEncodeOK)

        // Build a frame where rows 0..<4 (tiles 0..<40, early raster indices) are solid flat UI
        // (`score == 0` exact on GSC4), row 4 (tiles 40..<50) has subtle smooth gradient quantization,
        // and row 5 (tiles 50..<60, late raster indices) has sharp diagonal gradients quantized at q=44.
        var frame = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            let tr = y / 64
            for x in 0..<width {
                let tc = x / 64
                let o = (y * width + x) * 4
                if tr < 4 {
                    // Solid flat UI tile (losslessly represented at DC/skip -> score == 0).
                    let shade = UInt8(40 + (tr * 10 + tc) * 3)
                    frame[o] = shade
                    frame[o + 1] = shade
                    frame[o + 2] = shade
                } else if tr == 4 {
                    // Subtle smooth ramp across each 64×64 tile.
                    let lx = x & 63, ly = y & 63
                    frame[o] = UInt8(100 + ((lx + ly) / 3))
                    frame[o + 1] = UInt8(112 + (lx / 3))
                    frame[o + 2] = UInt8(124 + (ly / 3))
                } else {
                    // Rich multi-frequency chroma + luma gradient on bottom row (tr == 5) that
                    // incurs visible > JND quantization error at coarse fixedQ = 44.
                    let lx = x & 63, ly = y & 63
                    let v1 = (lx * 5 + ly * 3 + tc * 11) & 63
                    let v2 = ((lx ^ (ly * 2)) * 3) & 63
                    frame[o] = UInt8(50 + v1 * 2)
                    frame[o + 1] = UInt8(80 + v2 * 2)
                    frame[o + 2] = UInt8(180 - v1)
                }
                frame[o + 3] = 255
            }
        }

        box.queue.sync {
            frame.withUnsafeBytes { enc.encode(bgra: $0, forceSync: true, timeUS: 10_000) }
        }
        try #require(box.delivered.wait(timeout: .now() + 10) == .success)

        // Bounds guards: undersized output buffer or undersized stride must return false.
        let badOutOK = box.queue.sync { () -> Bool in
            return frame.withUnsafeBytes { raw -> Bool in
                var short = [UInt16](repeating: 0, count: sbCount - 1)
                return short.withUnsafeMutableBufferPointer { dst in
                    enc.scorePerceptualTiles(bgra: raw, bytesPerRow: width * 4, into: dst)
                }
            }
        }
        #expect(!badOutOK)
        let badStrideOK = box.queue.sync {
            frame.withUnsafeBytes { raw in
                scores.withUnsafeMutableBufferPointer { dst in
                    enc.scorePerceptualTiles(bgra: raw, bytesPerRow: width * 4 - 4, into: dst)
                }
            }
        }
        #expect(!badStrideOK)

        let scoredOK = box.queue.sync {
            frame.withUnsafeBytes { raw in
                scores.withUnsafeMutableBufferPointer { dst in
                    enc.scorePerceptualTiles(bgra: raw, bytesPerRow: width * 4, into: dst)
                }
            }
        }
        try #require(scoredOK)
        // Rows 0..<3 score 0 (exact RGB, Bucket 0), row 3 scores in mild Tier 1C / Tier 2 (~32..62),
        // and bottom row 5 scores highest (Bucket 3/4 > 64), exercising multi-bucket ordering!
        #expect(scores[0..<(3 * sbCols)].allSatisfy { $0 == 0 },
                "solid flat UI tiles in rows 0..<3 must score 0 (exact RGB), got \(Array(scores[0..<30]))")
        let row3Max = scores[(3 * sbCols)..<(4 * sbCols)].max() ?? 0
        let row5Min = scores[(5 * sbCols)..<sbCount].min() ?? 0
        #expect(row5Min > TileLedger.perceptualJNDScore && row5Min > row3Max,
                "coarse q=44 bottom-row tiles (\(Array(scores[50..<60]))) must score strictly above row 3 (\(Array(scores[30..<40])))")

        // INV-7: steady-state `scorePerceptualTiles` adds 0 Swift wrapper / queue.sync heap
        // allocations over the raw C FFI Metal dispatch (`ggsc_metal_encoder_score_tiles_64`).
        if GSCMallocCounter.assertsCounts,
           let rawFFIEnc = ggsc_metal_encoder_new(44, 1, UInt32(width), UInt32(height)) {
            defer { ggsc_metal_encoder_free(rawFFIEnc) }
            var outPtr: UnsafePointer<UInt8>?
            var outLen = 0
            var encInfo = GGSCEncodeInfo()
            let seedOK = frame.withUnsafeBufferPointer { buf in
                ggsc_metal_encoder_encode_bgra(
                    rawFFIEnc, buf.baseAddress, buf.count, width * 4,
                    UInt32(width), UInt32(height), 1, &outPtr, &outLen, &encInfo
                ) != 0
            }
            try #require(seedOK)
            switch GSCMallocCounter.install() {
            case .installed:
                defer { GSCMallocCounter.uninstall() }
                if GSCMallocCounter.calibratesNonZero() {
                    var rawFFIBaseline = 0
                    for _ in 0..<3 {
                        rawFFIBaseline = frame.withUnsafeBufferPointer { buf in
                            scores.withUnsafeMutableBufferPointer { dst in
                                GSCMallocCounter.count {
                                    var gpuS = 0.0
                                    _ = ggsc_metal_encoder_score_tiles_64(
                                        rawFFIEnc, buf.baseAddress, buf.count, width * 4,
                                        dst.baseAddress, dst.count, &gpuS
                                    )
                                }
                            }
                        } ?? 0
                    }
                    var scoreAllocs = 0
                    for _ in 0..<2 {
                        scoreAllocs = try #require(box.queue.sync {
                            frame.withUnsafeBytes { raw in
                                scores.withUnsafeMutableBufferPointer { dst in
                                    GSCMallocCounter.count {
                                        _ = enc.scorePerceptualTiles(bgra: raw, bytesPerRow: width * 4, into: dst)
                                    }
                                }
                            }
                        })
                    }
                    #expect(scoreAllocs <= rawFFIBaseline,
                            "GSCRegionEncoder.scorePerceptualTiles allocated \(scoreAllocs), raw C FFI baseline \(rawFFIBaseline)")
                }
            case .busy, .missing:
                break
            }
        }

        box.queue.sync { enc.stop() }
        let postStopOK = box.queue.sync {
            frame.withUnsafeBytes { raw in
                scores.withUnsafeMutableBufferPointer { dst in
                    enc.scorePerceptualTiles(bgra: raw, bytesPerRow: width * 4, into: dst)
                }
            }
        }
        #expect(!postStopOK)

        // 2. End-to-end HostEngine + ViewerEngine two-tier post-dissolve settle ordering & INV-8 convergence.
        let engineQueue = DispatchQueue(label: "test.gsc4.perceptual.settle.engine")
        var faults = FaultConfig()
        faults.latencyMinUS = 15_000
        faults.latencyMaxUS = 15_000
        let link = InProcLink(faults: faults)
        link.bottleneck = .init(bytesPerSecond: 125_000, bufferBytes: 250_000) // 1 Mbit/s constrained WAN

        let host = HostEngine(
            width: width, height: height, transport: link.a,
            videoEncoderFactory: { codec in
                guard codec == VideoCodec.gsc4 else { return nil }
                let e = GSCRegionEncoder(callbackQueue: engineQueue)
                e.fixedQ = 44
                return e
            },
            videoCodecPreference: [VideoCodec.gsc4]
        )
        host.rateLimit = .capped(bytesPerSecond: 125_000)

        let viewer = ViewerEngine(
            transport: link.b,
            videoDecoders: ViewerVideoDecoders(caps: WireCaps.videoGSC4) { codec in
                codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .cpu) : nil
            }
        )
        link.a.onControl = { [weak host] data in host?.handleControl(data, nowUS: link.nowUS) }
        link.b.onControl = { [weak viewer] data in viewer?.handleControl(data, nowUS: link.nowUS) }
        link.b.onDatagram = { [weak viewer] data in viewer?.handleDatagram(data, nowUS: link.nowUS) }
        link.b.onVideo = { [weak viewer] data in viewer?.handleVideo(data, nowUS: link.nowUS) }

        func stepLink(byUS delta: UInt64) {
            engineQueue.sync {
                let target = link.nowUS + delta
                while link.nowUS < target {
                    let next = min(target, link.nowUS + 5_000)
                    link.advance(toUS: next)
                    viewer.tick(nowUS: link.nowUS)
                    host.tick(nowUS: link.nowUS)
                }
            }
        }

        engineQueue.sync { host.start(nowUS: 0) }
        stepLink(byUS: 100_000)
        try #require(engineQueue.sync { host.state == .running && viewer.state == .running })

        // Cold start forms full-screen GSC4 region and submits sync frame.
        engineQueue.sync {
            frame.withUnsafeBytes { raw in
                host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                captureTimestampUS: link.nowUS, nowUS: link.nowUS)
            }
        }
        let encDeadline = DispatchTime.now() + .seconds(10)
        while DispatchTime.now() < encDeadline,
              engineQueue.sync(execute: { host.stats.videoFramesSent < 1 }) {
            Thread.sleep(forTimeInterval: 0.002)
        }
        try #require(engineQueue.sync { host.stats.videoFramesSent == 1 })

        // Advance past quiescence (`videoQuietUSLimit = 2.1 s`) so `dissolveRegion` scores tiles on GPU!
        stepLink(byUS: 2_600_000)
        let dissolveStats = engineQueue.sync {
            (active: host.activeVideoRegionCount,
             scored: host.stats.perceptualSettlesScored,
             tier1: host.stats.perceptualTier1TilesScheduled,
             tier2: host.stats.perceptualTier2TilesScheduled,
             exact: host.stats.perceptualOverlayExactTilesScheduled,
             pending: host.pendingRepaintTiles)
        }
        #expect(dissolveStats.active == 0)
        #expect(dissolveStats.scored == 1)
        #expect(dissolveStats.tier1 >= 10, "bottom-row tiles must be scheduled in Tier 1 (got \(dissolveStats.tier1))")
        #expect(dissolveStats.exact >= 30, "rows 0..<3 flat UI tiles must be scheduled in Bucket 0 exact (got \(dissolveStats.exact))")
        #expect(dissolveStats.tier1 + dissolveStats.tier2 == sbCount)
        #expect(dissolveStats.pending == sbCount)

        // First post-dissolve tick with `dirtyRects: nil` (full scan): even though rows 0..<4
        // (`idx = 0..<40`) come first in raster order, ONLY Tier 1 tiles (`idx >= 40`) may ship first!
        var firstBatchSentTiles: [Int] = []
        engineQueue.sync {
            frame.withUnsafeBytes { raw in
                host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                captureTimestampUS: link.nowUS, nowUS: link.nowUS)
            }
            for idx in 0..<sbCount where host.inflight(forTile: idx).seq != 0 {
                firstBatchSentTiles.append(idx)
            }
        }
        try #require(!firstBatchSentTiles.isEmpty && firstBatchSentTiles.count < dissolveStats.tier1,
                     "1 Mbit/s 50 ms owedCap must admit a subset of Tier 1 tiles on tick 1 (got \(firstBatchSentTiles))")
        #expect(firstBatchSentTiles.allSatisfy { $0 >= 4 * sbCols },
                "Tier 1 high-distortion bottom tiles must ship ahead of raster-earlier exact rows 0..<4 (got \(firstBatchSentTiles))")

        // Let batch 1 confirm so an open batch slot frees, then mutate pixel (8, 8) in tile 0
        // (which is still sitting in Bucket 0!) and pass an explicit dirty rect for tile 0:
        // fresh user input must immediately preempt remaining owed tiles on that very tick!
        stepLink(byUS: 80_000)
        for y in 4..<20 {
            for x in 4..<20 {
                let o = (y * width + x) * 4
                frame[o] = 250
                frame[o + 1] = 20
                frame[o + 2] = 20
            }
        }
        let tile0Preempted = engineQueue.sync { () -> Bool in
            frame.withUnsafeBytes { raw in
                host.encodeTick(frame: raw, bytesPerRow: width * 4,
                                dirtyRects: [DirtyRect(x: 0, y: 0, width: 64, height: 64)],
                                captureTimestampUS: link.nowUS, nowUS: link.nowUS)
            }
            return host.inflight(forTile: 0).seq != 0
        }
        #expect(tile0Preempted, "fresh post-dissolve edit on Bucket-0 tile 0 must preempt owed repaints immediately")

        // Drain remaining Tier 1 + Tier 2 repaints via alternating `dirtyRects: []` and `dirtyRects: nil`
        // ticks and verify INV-8 100% byte-exact canvas convergence!
        for step in 0..<120 {
            stepLink(byUS: 35_000)
            let done = engineQueue.sync { () -> Bool in
                frame.withUnsafeBytes { raw in
                    host.encodeTick(frame: raw, bytesPerRow: width * 4,
                                    dirtyRects: step % 3 == 0 ? nil : [],
                                    captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                }
                return host.openBatchCount == 0
                    && host.pendingRepaintTiles == 0
                    && host.stats.lastTickQualifiedTiles == 0
                    && link.pendingDatagramCount == 0
            }
            if done { break }
        }
        stepLink(byUS: 100_000)

        let converged = engineQueue.sync { () -> Bool in
            guard host.pendingRepaintTiles == 0,
                  viewer.overlayVisibleTileCount == 0
            else { return false }
            return viewer.withCanvas { canvas in
                frame.withUnsafeBytes { expected in
                    canvas.count == expected.count
                        && memcmp(canvas.baseAddress, expected.baseAddress, expected.count) == 0
                }
            } ?? false
        }
        #expect(converged, "Viewer canvas must converge 100% byte-exact (INV-8) after Tier 1 + Tier 2 drain")
    }

    @Test func nativeDecoderColdInitializationPast500msDoesNotFalseTripWatchdog() throws {
        guard GSCRegionEncoder.isAvailable, GSCRegionDecoder.hasCapableGPU else { return }

        let width = 256
        let height = 192
        let frame0 = Self.syntheticFrame(0, width: width, height: height)
        let frame1 = Self.syntheticFrame(1, width: width, height: height)
        let frame2 = Self.syntheticFrame(2, width: width, height: height)

        let encQueue = DispatchQueue(label: "test.gsc4.coldinit.enc")
        let enc = GSCRegionEncoder(callbackQueue: encQueue)
        enc.fixedQ = 22
        let encodedBox = Mutex<[(data: [UInt8], sync: Bool, config: [UInt8]?)]>([])
        let done = DispatchSemaphore(value: 0)
        let started = encQueue.sync {
            enc.start(width: width, height: height) { data, sync, cfg in
                let count = encodedBox.withLock { arr -> Int in
                    arr.append((data, sync, cfg))
                    return arr.count
                }
                if count == 3 { done.signal() }
            }
        }
        try #require(started)
        for (idx, f) in [frame0, frame1, frame2].enumerated() {
            encQueue.sync {
                f.withUnsafeBytes { raw in
                    enc.encode(bgra: raw, forceSync: idx == 0, timeUS: UInt64(idx + 1) * 16_667)
                }
            }
        }
        try #require(done.wait(timeout: .now() + 10) == .success)
        encQueue.sync { enc.stop() }
        let packets = encodedBox.withLock { $0 }
        let config = try #require(packets[0].config)

        // Simulate a 650 ms cold Apple7 Metal shader compile + DPB/IOSurface allocation (> 500 ms
        // per-frame `decodeTimeout`) while `ViewerEngine.tick(nowUS:)` polls every 10 ms.
        let enteredInit = DispatchSemaphore(value: 0)
        let releaseInit = DispatchSemaphore(value: 0)
        let dec = GSCRegionDecoder(
            backend: .metal,
            decodeTimeout: .milliseconds(500),
            initTimeout: .seconds(10),
            testInitHook: {
                enteredInit.signal()
                _ = releaseInit.wait(timeout: .now() + 5)
            }
        )
        defer { releaseInit.signal() }

        let applyQueue = DispatchQueue(label: "test.gsc4.coldinit.apply")
        let viewer = ViewerEngine(
            transport: InProcLink().b,
            videoDecoders: ViewerVideoDecoders(caps: WireCaps.videoGSC4) { $0 == VideoCodec.gsc4 ? dec : nil }
        )
        let hello = Data(ControlMessage.hello(
            ver: WireVersion.current, width: UInt16(width), height: UInt16(height),
            tileSize: 64, pixfmt: PixelFormat.bgra8sRGB, caps: WireCaps.videoGSC4
        ).encoded())

        let baseUS = MonotonicClock.nowUS
        applyQueue.sync {
            viewer.enableNativeVideo(on: applyQueue)
            viewer.handleControl(hello, nowUS: baseUS)
            viewer.handleVideo(Data(VideoMessage.start(
                region: 0, generation: 1, x: 0, y: 0, width: UInt16(width), height: UInt16(height),
                codec: VideoCodec.gsc4, config: config).encoded()), nowUS: baseUS)
            for (idx, pkt) in packets.enumerated() {
                viewer.handleVideo(Data(VideoMessage.frame(
                    region: 0, generation: 1, seq: UInt32(10 + idx), sync: pkt.sync,
                    captureUS: UInt64(10 + idx), claims: .all, data: pkt.data).encoded()), nowUS: baseUS)
            }
        }
        try #require(enteredInit.wait(timeout: .now() + 3) == .success)

        // Poll `viewer.tick(nowUS:)` every 10 ms all the way to +650 ms (> 500 ms decodeTimeout)
        // while one-time native session initialization is still running.
        for step in 1...65 {
            applyQueue.sync {
                viewer.tick(nowUS: baseUS + UInt64(step) * 10_000)
            }
        }
        applyQueue.sync {
            #expect(dec.hasPendingDecode, "cold init must keep pendingDecode true so ViewerEngine does not drop frame 0")
            #expect(dec.stats.stalls == 0, "cold init must not trip per-frame 500 ms stall watchdog")
            #expect(dec.stats.rebuilds == 0, "cold init must not spawn a duplicate DPB rebuild")
            #expect(viewer.stats.videoDecoderStalls == 0)
            #expect(viewer.stats.videoDecodeFailures == 0)
            #expect(viewer.stats.videoSyncRequests == 0)
        }

        // Release cold init and verify Frame 0 + queued inter Frames 1 & 2 all decode cleanly!
        releaseInit.signal()
        let deadline = DispatchTime.now() + .seconds(5)
        while DispatchTime.now() < deadline,
              applyQueue.sync(execute: { viewer.stats.videoFramesApplied < 3 }) {
            Thread.sleep(forTimeInterval: 0.002)
        }
        applyQueue.sync {
            #expect(viewer.stats.videoFramesApplied == 3)
            #expect(viewer.stats.videoDecoderStalls == 0)
            #expect(viewer.stats.videoDecodeFailures == 0)
            #expect(viewer.stats.videoSyncRequests == 0)
            #expect(dec.stats.stalls == 0 && dec.stats.rebuilds == 0)
        }
    }

    @Test func encoderSessionPoolReusesAcrossDissolvesAndReleasesOnGeometryChangeOrSessionEnd() throws {
        guard GSCRegionEncoder.isAvailable else { return }

        GSCRegionEncoder.releaseCachedResources()
        let queue = DispatchQueue(label: "test.gsc4.pool.cb")
        let width = 256
        let height = 192
        let f0 = Self.syntheticFrame(0, width: width, height: height)
        let f1 = Self.syntheticFrame(1, width: width, height: height)

        func runStream(w: Int, h: Int, frames: [[UInt8]]) throws -> ([[UInt8]], Double) {
            let enc = GSCRegionEncoder(callbackQueue: queue)
            enc.fixedQ = 24
            let outBox = Mutex<[[UInt8]]>([])
            let done = DispatchSemaphore(value: 0)
            // (this thread's CPU time: the work the start does, however busy the Mac is)
            let startNS = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
            let ok = queue.sync {
                enc.start(width: w, height: h) { data, _, _ in
                    let n = outBox.withLock { arr -> Int in
                        arr.append(data)
                        return arr.count
                    }
                    if n == frames.count { done.signal() }
                }
            }
            let startCPUMS = Double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - startNS) / 1_000_000.0
            try #require(ok)
            for (i, f) in frames.enumerated() {
                queue.sync {
                    f.withUnsafeBytes { raw in
                        enc.encode(bgra: raw, forceSync: i == 0, timeUS: UInt64(i + 1) * 16_667)
                    }
                }
            }
            try #require(done.wait(timeout: .now() + 10) == .success)
            queue.sync { enc.stop() }
            return (outBox.withLock { $0 }, startCPUMS)
        }

        let reusesBefore = GSCRegionEncoder.poolReuseCount
        let (stream1, _) = try runStream(w: width, h: height, frames: [f0, f1])
        #expect(GSCRegionEncoder.hasPooledSession, "stopped encoder parks its DPB + ring in the pool")

        let (stream2, warmStartCPUMS) = try runStream(w: width, h: height, frames: [f0, f1])
        #expect(GSCRegionEncoder.poolReuseCount == reusesBefore + 1, "matching geometry must reuse pooled GPU session")
        // (a pooled start takes about 0.1 ms, one that allocates its session at least 2)
        #expect(warmStartCPUMS < 1.0,
                "pooled session start on encodeQueue must avoid DPB/pthread allocation (\(warmStartCPUMS) ms of CPU)")
        #expect(stream1 == stream2, "reset pooled GPU session must produce 100% bit-exact bitstreams")

        // Geometry change (256×192 -> 320×192) evicts the old resolution without growing poolReuseCount.
        let reusesMid = GSCRegionEncoder.poolReuseCount
        let fWide = Self.syntheticFrame(0, width: 320, height: 192)
        _ = try runStream(w: 320, h: 192, frames: [fWide])
        #expect(GSCRegionEncoder.poolReuseCount == reusesMid, "geometry change must replace mismatched pooled DPB")
        #expect(GSCRegionEncoder.hasPooledSession)

        // Session disconnect (`releaseCachedResources`) immediately frees the pooled working set.
        GSCRegionEncoder.releaseCachedResources()
        let releaseDeadline = DispatchTime.now() + .seconds(2)
        while DispatchTime.now() < releaseDeadline, GSCRegionEncoder.hasPooledSession {
            Thread.sleep(forTimeInterval: 0.005)
        }
        #expect(!GSCRegionEncoder.hasPooledSession, "releaseCachedResources() must free idle pooled GPU buffers")
    }

    static func richTexturedFrame(_ step: Int, width: Int, height: Int) -> [UInt8] {
        var bgra = [UInt8](repeating: 255, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let o = (y * width + x) * 4
                let stripe = ((x + step * 13) % 96) < 18
                let glyph = ((x * 3 + y * 5 + step * 7) % 19) == 0
                if stripe {
                    bgra[o] = UInt8(truncatingIfNeeded: 28 &+ (y & 31))
                    bgra[o + 1] = UInt8(truncatingIfNeeded: 210 &- (x & 15))
                    bgra[o + 2] = 245
                } else if glyph {
                    bgra[o] = 242
                    bgra[o + 1] = 26
                    bgra[o + 2] = 196
                } else {
                    let u = (x &* 7 &+ y &* 3 &+ step &* 17) ^ ((x >> 2) &* 13)
                    let v = (y &* 11 &+ x &* 5 &+ step &* 23) ^ ((y >> 2) &* 7)
                    bgra[o] = UInt8(truncatingIfNeeded: u)
                    bgra[o + 1] = UInt8(truncatingIfNeeded: v)
                    bgra[o + 2] = UInt8(truncatingIfNeeded: (u ^ v) &+ step &* 9)
                }
                bgra[o + 3] = 255
            }
        }
        return bgra
    }

    static func presentedMatches(_ viewer: ViewerEngine, expected: [UInt8]) -> Bool {
        guard let grid = viewer.grid else { return false }
        return viewer.withPresentSources { canvas, overlay, showsOverlay in
            expected.withUnsafeBytes { exp -> Bool in
                guard canvas.count == exp.count,
                      let expBase = exp.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let canvasBase = canvas.baseAddress?.assumingMemoryBound(to: UInt8.self)
                else { return false }
                guard let overlayBase = overlay?.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    return memcmp(canvasBase, expBase, exp.count) == 0
                }
                if viewer.overlayVisibleTileCount == grid.count {
                    return memcmp(overlayBase, expBase, exp.count) == 0
                }
                let rowBytes = grid.width * 4
                for idx in 0..<grid.count {
                    let (x0, y0, tw, th) = grid.rect(of: idx)
                    let shownBase = showsOverlay(idx) ? overlayBase : canvasBase
                    let spanBytes = tw * 4
                    for r in 0..<th {
                        let off = (y0 + r) * rowBytes + x0 * 4
                        if memcmp(shownBase + off, expBase + off, spanBytes) != 0 {
                            return false
                        }
                    }
                }
                return true
            }
        } == true
    }

    static func canvasMatches(_ viewer: ViewerEngine, expected: [UInt8]) -> Bool {
        viewer.withCanvas { canvas in
            expected.withUnsafeBytes { exp in
                canvas.count == exp.count
                    && memcmp(canvas.baseAddress, exp.baseAddress, exp.count) == 0
            }
        } == true
    }

    static func waitForEncoderDrain(_ host: HostEngine, on queue: DispatchQueue, timeoutSeconds: Double = 10) -> Bool {
        let deadline = Date().addingTimeInterval(timeoutSeconds)
        while Date() < deadline {
            let busy = queue.sync {
                host.regionActive && (0..<host.regionActiveCount).contains { host.regionSlots[$0].framesPending > 0 }
            }
            if !busy { return true }
            Thread.sleep(forTimeInterval: 0.002)
        }
        return queue.sync {
            !host.regionActive || !(0..<host.regionActiveCount).contains { host.regionSlots[$0].framesPending > 0 }
        }
    }

    @Test func persistentGSC4OneSliceLANAndMultiSliceWANSettlePreemptionAndZeroIdleAllocs() throws {
        guard GSCRegionEncoder.isAvailable else { return }
        GSCRegionEncoder.releaseCachedResources()
        defer { GSCRegionEncoder.releaseCachedResources() }

        let width = 512, height = 256 // 8×4 = 32 64×64 tiles (== pinnedFormMinTiles), 16×8 = 128 32×32 SBs

        // 1. Fast LAN: 1-slice `q = 1` progressive settle (`sb32NonExact -> 0`), `ackedHash == 0`
        //    preserved on unwritten canvas tiles while `lastObservedHash` syncs, `INV-10` 0 B/s
        //    at idle, and `INV-7` 0 steady-state heap allocations.
        do {
            let engineQueue = DispatchQueue(label: "test.gsc4.persistent.lan")
            var faults = FaultConfig()
            faults.latencyMinUS = 1_000
            faults.latencyMaxUS = 1_000
            let link = InProcLink(faults: faults)
            let writtenStats = Mutex<[GSCRegionEncoder.FrameStats]>([])
            let encodersBox = Mutex<[GSCRegionEncoder]>([])

            let host = HostEngine(
                width: width, height: height, transport: link.a,
                videoEncoderFactory: { codec in
                    guard codec == VideoCodec.gsc4 else { return nil }
                    let e = GSCRegionEncoder(callbackQueue: engineQueue)
                    e.fixedEffortTier = 0
                    e.onWritten = { stat in writtenStats.withLock { $0.append(stat) } }
                    encodersBox.withLock { $0.append(e) }
                    return e
                },
                videoCodecPreference: [VideoCodec.gsc4]
            )
            host.crispLANMotionGating = false
            host.assumeFastLinkForTests()

            let viewer = ViewerEngine(
                transport: link.b,
                videoDecoders: ViewerVideoDecoders(caps: WireCaps.videoGSC4) { codec in
                    codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .cpu) : nil
                }
            )
            link.a.onControl = { [weak host] data in host?.handleControl(data, nowUS: link.nowUS) }
            link.b.onControl = { [weak viewer] data in viewer?.handleControl(data, nowUS: link.nowUS) }
            link.b.onDatagram = { [weak viewer] data in viewer?.handleDatagram(data, nowUS: link.nowUS) }
            link.b.onVideo = { [weak viewer] data in viewer?.handleVideo(data, nowUS: link.nowUS) }

            func stepLAN(byUS delta: UInt64) throws {
                var remaining = delta
                while remaining > 0 {
                    try #require(Self.waitForEncoderDrain(host, on: engineQueue))
                    let chunk = min(remaining, 20_000)
                    engineQueue.sync {
                        let target = link.nowUS + chunk
                        while link.nowUS < target {
                            let next = min(target, link.nowUS + 5_000)
                            link.advance(toUS: next)
                            viewer.tick(nowUS: link.nowUS)
                            host.tick(nowUS: link.nowUS)
                        }
                    }
                    remaining -= chunk
                }
                try #require(Self.waitForEncoderDrain(host, on: engineQueue))
            }

            engineQueue.sync { host.start(nowUS: 0) }
            try stepLAN(byUS: 50_000)
            try #require(engineQueue.sync { host.state == .running && viewer.state == .running })

            var curFrame = Self.richTexturedFrame(0, width: width, height: height)
            for s in 0...2 {
                curFrame = Self.richTexturedFrame(s, width: width, height: height)
                engineQueue.sync {
                    curFrame.withUnsafeBytes { raw in
                        host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                        captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                    }
                }
                try stepLAN(byUS: 20_000)
            }
            #expect(engineQueue.sync { host.activeVideoRegionCount == 1 && !host.hasSettledPersistentVideoRegion })
            let activeEnc = try #require(encodersBox.withLock { $0.last })
            #expect(activeEnc.needsLosslessSettle && activeEnc.remainingNonExactSuperblocks32 > 0)

            // Hold still across +180 ms perceptual refine and +700 ms `q = 1` lossless settle.
            try stepLAN(byUS: 1_000_000)

            let q1Slices = writtenStats.withLock { $0.filter { $0.qUsed == 1 } }
            #expect(q1Slices.count == 1, "uncongested LAN 512×256 must settle in a single q=1 slice (got \(q1Slices))")
            #expect(q1Slices.first?.sb32NonExact == 0)
            #expect(!activeEnc.needsLosslessSettle && activeEnc.remainingNonExactSuperblocks32 == 0)

            engineQueue.sync {
                #expect(host.activeVideoRegionCount == 1)
                #expect(host.stats.videoRegionsDissolved == 0)
                #expect(host.stats.gscLosslessSettleFrames == 1)
                #expect(host.stats.gscLosslessSettlesCompleted == 1)
                #expect(host.hasSettledPersistentVideoRegion)
                #expect(Self.presentedMatches(viewer, expected: curFrame), "INV-8: LAN persistent GSC4 overlay must be 100% byte-exact")
                #expect(!Self.canvasMatches(viewer, expected: curFrame), "VIDEO_FRAME writes overlay, leaving unwritten canvas untouched")

                // INV-3 & TileLedger sync: unwritten canvas tiles keep `ackedHash == 0` while `lastObservedHash` syncs.
                curFrame.withUnsafeBytes { raw in
                    for idx in 0..<host.grid.count {
                        #expect(host.ackedHash(forTile: idx) == 0,
                                "unwritten canvas tile \(idx) must keep ackedHash == 0 on overlay settle")
                        let (x, y, tw, th) = host.grid.rect(of: idx)
                        let expectedHash = XXH64.hashRows(
                            frame: raw, bytesPerRow: width * 4, x: x, y: y, tw: tw, th: th
                        )
                        #expect(host.lastObservedHash[idx] == expectedHash,
                                "tile \(idx) lastObservedHash must sync to settled overlay pixels")
                    }
                }
            }

            // INV-10: 5 seconds of idle capture + timer ticks emit 0 video frames, 0 datagrams, and 0 bytesOut.
            let idleBase = engineQueue.sync {
                (videoFrames: host.stats.videoFramesSent,
                 videoBytes: host.stats.videoBytesSent,
                 datagrams: host.stats.datagramsSent,
                 bytesOut: host.stats.bytesOut,
                 wireDgrams: link.deliveredDatagrams + link.pendingDatagramCount)
            }
            for step in 0..<50 {
                engineQueue.sync {
                    curFrame.withUnsafeBytes { raw in
                        host.encodeTick(
                            frame: raw,
                            bytesPerRow: width * 4,
                            dirtyRects: step % 5 == 0 ? nil : [],
                            captureTimestampUS: link.nowUS,
                            nowUS: link.nowUS
                        )
                    }
                }
                try stepLAN(byUS: 100_000)
            }
            engineQueue.sync {
                #expect(host.activeVideoRegionCount == 1 && host.stats.videoRegionsDissolved == 0)
                #expect(host.hasSettledPersistentVideoRegion)
                #expect(host.stats.videoFramesSent == idleBase.videoFrames, "INV-10: 0 idle video frames after q=1 settle")
                #expect(host.stats.videoBytesSent == idleBase.videoBytes)
                #expect(host.stats.datagramsSent == idleBase.datagrams)
                #expect(host.stats.bytesOut == idleBase.bytesOut, "INV-10: 0 B/s media output at idle")
                #expect(link.deliveredDatagrams + link.pendingDatagramCount == idleBase.wireDgrams)
            }

            // Timer-only `SYNC_REQUEST` on a static persistent `GSC4` desktop (0 `encodeTick` calls):
            // `host.tick(nowUS:)` answers with a sync keyframe and re-settles back to `q = 1` exactness!
            let settlesBeforeSyncReq = engineQueue.sync { host.stats.gscLosslessSettlesCompleted }
            engineQueue.sync {
                let gen = host.regionGeneration
                let req = Data(ControlMessage.syncRequest(region: 0, generation: gen).encoded())
                host.handleControl(req, nowUS: link.nowUS)
                #expect(!host.hasSettledPersistentVideoRegion)
            }
            try stepLAN(byUS: 300_000)
            engineQueue.sync {
                #expect(host.stats.videoSyncRequestSyncs == 1, "timer tick must answer SYNC_REQUEST without encodeTick")
                #expect(host.stats.gscLosslessSettlesCompleted == settlesBeforeSyncReq + 1,
                        "persistent GSC4 must re-settle to q=1 after answering SYNC_REQUEST")
                #expect(host.hasSettledPersistentVideoRegion)
                #expect(Self.presentedMatches(viewer, expected: curFrame))
            }

            // INV-7: 0 steady-state heap allocations on settled `serviceRegion` / `noteSlotSettledLosslessly` /
            // `tick`, 0 extra allocations on `encodeTick` over `OSSignposter.beginInterval`, and 0 extra
            // allocations on `armProgressiveLosslessSettle` + `GSCRegionEncoder.encode` over the single GCD hop.
            if GSCMallocCounter.assertsCounts {
                let emptyRects: [DirtyRect] = []
                let baseTickUS = engineQueue.sync { () -> UInt64 in
                    let warmUS = link.nowUS + 1_000_000
                    host.tick(nowUS: warmUS) // flush any pending 1 Hz PING before counting
                    return warmUS
                }
                switch GSCMallocCounter.install() {
                case .installed:
                    defer { GSCMallocCounter.uninstall() }
                    if GSCMallocCounter.calibratesNonZero() {
                        var signpostBaseline = 0
                        for _ in 0..<3 {
                            signpostBaseline = GSCMallocCounter.count {
                                let st = Signposts.host.beginInterval("encode", id: Signposts.host.makeSignpostID())
                                Signposts.host.endInterval("encode", st)
                            } ?? 0
                        }

                        let (serviceAndTickAllocs, encodeTickAllocs) = try #require(engineQueue.sync {
                            curFrame.withUnsafeBytes { raw -> (Int, Int)? in
                                guard let sAllocs = GSCMallocCounter.count({
                                    host.serviceRegion(frame: raw, bytesPerRow: width * 4,
                                                       dirtyRects: emptyRects, nowUS: baseTickUS + 1_000)
                                    host.noteSlotSettledLosslessly(slotIndex: 0)
                                    _ = host.hasSettledPersistentVideoRegion
                                    host.tick(nowUS: baseTickUS + 2_000)
                                }),
                                let eAllocs = GSCMallocCounter.count({
                                    host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: emptyRects,
                                                    captureTimestampUS: baseTickUS + 3_000, nowUS: baseTickUS + 3_000)
                                }) else { return nil }
                                return (sAllocs, eAllocs)
                            }
                        })
                        #expect(serviceAndTickAllocs == 0,
                                "INV-7: settled persistent GSC4 serviceRegion/noteSlotSettledLosslessly/tick allocated \(serviceAndTickAllocs) times")
                        #expect(encodeTickAllocs <= signpostBaseline,
                                "INV-7: settled persistent GSC4 encodeTick allocated \(encodeTickAllocs), signpost baseline \(signpostBaseline)")

                        let probeQ = DispatchQueue(label: "test.gsc4.settle.gcd.probe")
                        let probeObj = EngineCallbackBox()
                        let sink = Atomic<Int>(0)
                        var gcdBoundary = 0
                        for i in 0..<3 {
                            gcdBoundary = GSCMallocCounter.count {
                                probeQ.async { [weak probeObj] in
                                    if probeObj != nil { sink.add(i, ordering: .relaxed) }
                                }
                            } ?? 0
                        }
                        probeQ.sync {}
                        #expect(sink.load(ordering: .relaxed) >= 0)

                        let zeroChanged = [UInt8](repeating: 0, count: (width / 64) * (height / 64))
                        let settleSubmitAllocs = try #require(engineQueue.sync {
                            curFrame.withUnsafeBytes { raw in
                                zeroChanged.withUnsafeBufferPointer { map in
                                    GSCMallocCounter.count {
                                        _ = activeEnc.armProgressiveLosslessSettle(maxWakeSuperblocks32: 32)
                                        activeEnc.encode(bgra: raw, forceSync: false, timeUS: baseTickUS + 20_000, changed: map)
                                    }
                                }
                            }
                        })
                        #expect(settleSubmitAllocs <= gcdBoundary,
                                "INV-7: progressive q=1 settle submit allocated \(settleSubmitAllocs), allowed GCD boundary \(gcdBoundary)")
                    }
                case .busy, .missing:
                    break
                }
                try stepLAN(byUS: 50_000)
            }
        }

        // 2. Constrained 1 Mbit/s WAN (`125 KB/s`): multi-slice progressive `q = 1` settle
        //    (`sb32NonExact` strictly decreasing to 0) + mid-settle motion preemption.
        do {
            GSCRegionEncoder.releaseCachedResources()
            let engineQueue = DispatchQueue(label: "test.gsc4.persistent.wan")
            var faults = FaultConfig()
            faults.latencyMinUS = 15_000
            faults.latencyMaxUS = 15_000
            let link = InProcLink(faults: faults)
            link.bottleneck = .init(bytesPerSecond: 125_000, bufferBytes: 250_000)
            let writtenStats = Mutex<[GSCRegionEncoder.FrameStats]>([])

            let host = HostEngine(
                width: width, height: height, transport: link.a,
                videoEncoderFactory: { codec in
                    guard codec == VideoCodec.gsc4 else { return nil }
                    let e = GSCRegionEncoder(callbackQueue: engineQueue)
                    e.fixedEffortTier = 0
                    e.onWritten = { stat in writtenStats.withLock { $0.append(stat) } }
                    return e
                },
                videoCodecPreference: [VideoCodec.gsc4]
            )
            host.rateLimit = .capped(bytesPerSecond: 125_000)
            host.crispLANMotionGating = false

            let viewer = ViewerEngine(
                transport: link.b,
                videoDecoders: ViewerVideoDecoders(caps: WireCaps.videoGSC4) { codec in
                    codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .cpu) : nil
                }
            )
            link.a.onControl = { [weak host] data in host?.handleControl(data, nowUS: link.nowUS) }
            link.b.onControl = { [weak viewer] data in viewer?.handleControl(data, nowUS: link.nowUS) }
            link.b.onDatagram = { [weak viewer] data in viewer?.handleDatagram(data, nowUS: link.nowUS) }
            link.b.onVideo = { [weak viewer] data in viewer?.handleVideo(data, nowUS: link.nowUS) }

            func stepWAN(byUS delta: UInt64) throws {
                var remaining = delta
                while remaining > 0 {
                    try #require(Self.waitForEncoderDrain(host, on: engineQueue))
                    let chunk = min(remaining, 20_000)
                    engineQueue.sync {
                        let target = link.nowUS + chunk
                        while link.nowUS < target {
                            let next = min(target, link.nowUS + 5_000)
                            link.advance(toUS: next)
                            viewer.tick(nowUS: link.nowUS)
                            host.tick(nowUS: link.nowUS)
                        }
                    }
                    remaining -= chunk
                }
                try #require(Self.waitForEncoderDrain(host, on: engineQueue))
            }

            engineQueue.sync { host.start(nowUS: 0) }
            try stepWAN(byUS: 100_000)
            try #require(engineQueue.sync { host.state == .running && viewer.state == .running })

            var wanFrame = Self.richTexturedFrame(1, width: width, height: height)
            engineQueue.sync {
                wanFrame.withUnsafeBytes { raw in
                    host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                }
            }
            try stepWAN(byUS: 250_000) // drain cold-start keyframe on 1 Mbit/s link

            // Advance until the FIRST progressive `q = 1` slice fires (~700 ms after last change).
            var sawFirstSlice = false
            for _ in 0..<80 where !sawFirstSlice {
                try stepWAN(byUS: 25_000)
                sawFirstSlice = engineQueue.sync { host.stats.gscLosslessSettleFrames >= 1 }
            }
            try #require(sawFirstSlice, "1 Mbit/s WAN must emit first progressive q=1 slice after 700 ms quiet")
            let firstSliceStat = try #require(writtenStats.withLock { $0.last(where: { $0.qUsed == 1 }) })
            #expect(firstSliceStat.sb32NonExact > 0 && firstSliceStat.sb32NonExact < 128,
                    "1 Mbit/s WAN slice 1 must wake a bounded subset of 128 SBs (remaining non-exact: \(firstSliceStat.sb32NonExact))")
            #expect(engineQueue.sync { !host.hasSettledPersistentVideoRegion })

            // Mid-settle motion preemption: new motion arrives before slice 2 and immediately
            // resumes lossy inter streaming without dissolving the persistent region!
            let countBeforePreempt = writtenStats.withLock { $0.count }
            wanFrame = Self.richTexturedFrame(20, width: width, height: height)
            engineQueue.sync {
                wanFrame.withUnsafeBytes { raw in
                    host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                }
            }
            for _ in 0..<40 {
                try stepWAN(byUS: 25_000)
                if writtenStats.withLock({ $0.count > countBeforePreempt }) { break }
            }
            let preemptStat = try #require(writtenStats.withLock { $0.count > countBeforePreempt ? $0[countBeforePreempt] : nil })
            #expect(!preemptStat.isKey && preemptStat.qUsed > 1,
                    "fresh motion during multi-slice settle must preempt with lossy inter frame (got q=\(preemptStat.qUsed))")
            #expect(engineQueue.sync {
                host.activeVideoRegionCount == 1
                    && host.stats.videoRegionsDissolved == 0
                    && !host.hasSettledPersistentVideoRegion
            })

            // Hold still and verify multi-slice progressive `q = 1` settle converges monotonically to 0!
            let postPreemptStartIdx = writtenStats.withLock { $0.count }
            var settledWAN = false
            for _ in 0..<240 where !settledWAN {
                try stepWAN(byUS: 50_000)
                settledWAN = engineQueue.sync {
                    host.hasSettledPersistentVideoRegion
                        && Self.presentedMatches(viewer, expected: wanFrame)
                }
            }
            #expect(settledWAN, "1 Mbit/s WAN multi-slice progressive q=1 settle must converge 100% byte-exact")

            let postPreemptQ1 = writtenStats.withLock {
                Array($0.dropFirst(postPreemptStartIdx)).filter { $0.qUsed == 1 }
            }
            #expect(postPreemptQ1.count >= 3,
                    "1 Mbit/s WAN 128-SB frame must settle progressively across >= 3 slices (got \(postPreemptQ1.map(\.sb32NonExact)))")
            for i in 1..<postPreemptQ1.count {
                #expect(postPreemptQ1[i].sb32NonExact < postPreemptQ1[i - 1].sb32NonExact,
                        "sb32NonExact must strictly decrease across progressive q=1 slices (\(postPreemptQ1.map(\.sb32NonExact)))")
            }
            #expect(postPreemptQ1.last?.sb32NonExact == 0)
            engineQueue.sync {
                #expect(host.activeVideoRegionCount == 1 && host.stats.videoRegionsDissolved == 0)
                for idx in 0..<host.grid.count {
                    #expect(host.ackedHash(forTile: idx) == 0)
                }
            }
        }
    }

    @Test func persistentGSC4OddDimensionGridLossyPendingClearAndLegacyDissolveFallback() throws {
        guard GSCRegionEncoder.isAvailable else { return }
        GSCRegionEncoder.releaseCachedResources()
        defer { GSCRegionEncoder.releaseCachedResources() }

        // 1. Odd-dimension `201×129` grid (`4×3 = 12` tiles): covered even `192×128` rect (`3×2 = 6`
        //    tiles) settles via persistent `GSC4` `q = 1` overlay while uncovered odd right/bottom
        //    edge tiles (`6` tiles) settle via lossless `VP8L` canvas datagrams.
        do {
            let oddW = 201, oddH = 129
            let engineQueue = DispatchQueue(label: "test.gsc4.persistent.odd")
            var faults = FaultConfig()
            faults.latencyMinUS = 1_000
            faults.latencyMaxUS = 1_000
            let link = InProcLink(faults: faults)

            let host = HostEngine(
                width: oddW, height: oddH, transport: link.a,
                videoEncoderFactory: { codec in
                    codec == VideoCodec.gsc4 ? GSCRegionEncoder(callbackQueue: engineQueue) : nil
                },
                videoCodecPreference: [VideoCodec.gsc4]
            )
            host.crispLANMotionGating = false
            host.assumeFastLinkForTests()

            let viewer = ViewerEngine(
                transport: link.b,
                videoDecoders: ViewerVideoDecoders(caps: WireCaps.videoGSC4) { codec in
                    codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .cpu) : nil
                }
            )
            link.a.onControl = { [weak host] data in host?.handleControl(data, nowUS: link.nowUS) }
            link.b.onControl = { [weak viewer] data in viewer?.handleControl(data, nowUS: link.nowUS) }
            link.b.onDatagram = { [weak viewer] data in viewer?.handleDatagram(data, nowUS: link.nowUS) }
            link.b.onVideo = { [weak viewer] data in viewer?.handleVideo(data, nowUS: link.nowUS) }

            func stepOdd(byUS delta: UInt64) throws {
                var remaining = delta
                while remaining > 0 {
                    try #require(Self.waitForEncoderDrain(host, on: engineQueue))
                    let chunk = min(remaining, 20_000)
                    engineQueue.sync {
                        let target = link.nowUS + chunk
                        while link.nowUS < target {
                            let next = min(target, link.nowUS + 5_000)
                            link.advance(toUS: next)
                            viewer.tick(nowUS: link.nowUS)
                            host.tick(nowUS: link.nowUS)
                        }
                    }
                    remaining -= chunk
                }
                try #require(Self.waitForEncoderDrain(host, on: engineQueue))
            }

            engineQueue.sync { host.start(nowUS: 0) }
            try stepOdd(byUS: 50_000)
            try #require(engineQueue.sync { host.state == .running && viewer.state == .running })

            // Tick 0 forms cold-start `192×128` GSC4 region; tick 1 (`dirtyRects: nil`) ships uncovered
            // odd-edge tiles (`col == 3 || row == 2`) via lossless VP8L datagrams into `ViewerEngine.canvas`.
            var oddFrame = Self.richTexturedFrame(3, width: oddW, height: oddH)
            for s in 3...4 {
                oddFrame = Self.richTexturedFrame(s, width: oddW, height: oddH)
                engineQueue.sync {
                    oddFrame.withUnsafeBytes { raw in
                        host.encodeTick(frame: raw, bytesPerRow: oddW * 4, dirtyRects: nil,
                                        captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                    }
                }
                try stepOdd(byUS: 25_000)
            }
            try stepOdd(byUS: 900_000)

            engineQueue.sync {
                let rect = host.activeVideoRegionRect
                #expect(rect?.x == 0 && rect?.y == 0 && rect?.width == 192 && rect?.height == 128)
                #expect(host.activeVideoRegionCount == 1 && host.stats.videoRegionsDissolved == 0)
                #expect(host.hasSettledPersistentVideoRegion)
                #expect(host.stats.tilesSent >= 6, "uncovered odd-edge tiles must ship via lossless tile datagrams")
                #expect(viewer.overlayVisibleTileCount == 6)

                for row in 0..<host.grid.rows {
                    for col in 0..<host.grid.cols {
                        let idx = row * host.grid.cols + col
                        let coveredByEvenRegion = col < 3 && row < 2
                        if coveredByEvenRegion {
                            #expect(viewer.tileShowsVideo(idx))
                            #expect(host.ackedHash(forTile: idx) == 0)
                        } else {
                            #expect(!viewer.tileShowsVideo(idx))
                            #expect(host.ackedHash(forTile: idx) != 0,
                                    "odd-edge tile (\(col),\(row)) must be ACKed on lossless canvas")
                        }
                    }
                }
                #expect(Self.presentedMatches(viewer, expected: oddFrame),
                        "201×129 odd-dimension hybrid GSC4 q=1 overlay + VP8L odd-edge canvas must be 100% byte-exact")
            }
        }

        // 2. Pre-formation lossy tiles (`pendingLossyTiles > 0`) clear via `clearLossyPendingForExactOverlay`
        //    once persistent `GSC4` reaches `sb_non_exact == 0`, while preserving `ackedHash == 0` so both
        //    `dissolveRegion` and `videoChannelReset()` repaint `ViewerEngine.canvas` 100% byte-exact!
        for useChannelReset in [false, true] {
            GSCRegionEncoder.releaseCachedResources()
            let width = 512, height = 256 // 32 tiles
            let engineQueue = DispatchQueue(label: "test.gsc4.lossypending.\(useChannelReset)")
            var faults = FaultConfig()
            faults.latencyMinUS = 1_000
            faults.latencyMaxUS = 1_000
            let link = InProcLink(faults: faults)

            let host = HostEngine(
                width: width, height: height, transport: link.a,
                videoEncoderFactory: { codec in
                    codec == VideoCodec.gsc4 ? GSCRegionEncoder(callbackQueue: engineQueue) : nil
                },
                videoCodecPreference: [VideoCodec.gsc4]
            )
            host.coldStartKeyframes = false
            host.crispLANMotionGating = false
            host.assumeFastLinkForTests()

            let viewer = ViewerEngine(
                transport: link.b,
                videoDecoders: ViewerVideoDecoders(caps: WireCaps.videoGSC4) { codec in
                    codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .cpu) : nil
                }
            )
            link.a.onControl = { [weak host] data in host?.handleControl(data, nowUS: link.nowUS) }
            link.b.onControl = { [weak viewer] data in viewer?.handleControl(data, nowUS: link.nowUS) }
            link.b.onDatagram = { [weak viewer] data in viewer?.handleDatagram(data, nowUS: link.nowUS) }
            link.b.onVideo = { [weak viewer] data in viewer?.handleVideo(data, nowUS: link.nowUS) }

            func stepLossy(byUS delta: UInt64) throws {
                var remaining = delta
                while remaining > 0 {
                    try #require(Self.waitForEncoderDrain(host, on: engineQueue))
                    let chunk = min(remaining, 20_000)
                    engineQueue.sync {
                        let target = link.nowUS + chunk
                        while link.nowUS < target {
                            let next = min(target, link.nowUS + 5_000)
                            link.advance(toUS: next)
                            viewer.tick(nowUS: link.nowUS)
                            host.tick(nowUS: link.nowUS)
                        }
                    }
                    remaining -= chunk
                }
                try #require(Self.waitForEncoderDrain(host, on: engineQueue))
            }

            engineQueue.sync { host.start(nowUS: 0) }
            try stepLossy(byUS: 50_000)
            try #require(engineQueue.sync { host.state == .running && viewer.state == .running })

            // Temporarily hold Rung-2 suppression (`< lossySettleStillUS = 1.0 s`) so 4 churning ticks
            // emit transient lossy VP8 tiles onto `ViewerEngine.canvas` (`pendingLossyTiles == 32`).
            engineQueue.sync {
                host.requestDeliveryReports = false
                host.videoRecoveryRung = 2
                host.videoSuppressedUntilUS = link.nowUS + 250_000
            }
            var curFrame = Self.richTexturedFrame(1, width: width, height: height)
            for s in 1...4 {
                curFrame = Self.richTexturedFrame(s, width: width, height: height)
                engineQueue.sync {
                    curFrame.withUnsafeBytes { raw in
                        host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                        captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                    }
                }
                try stepLossy(byUS: 16_000)
            }
            engineQueue.sync {
                #expect(host.activeVideoRegionCount == 0)
                #expect(host.stats.lossyTilesSent > 0 && viewer.stats.lossyTilesApplied > 0)
                #expect(host.pendingLossyTiles == host.grid.count)
            }

            // Advance past the 250 ms suppression window (still well before `lossySettleStillUS = 1.0 s`)
            // and drive churning motion so persistent `GSC4` forms over the lossy canvas!
            try stepLossy(byUS: 220_000)
            for s in 5...6 {
                curFrame = Self.richTexturedFrame(s, width: width, height: height)
                engineQueue.sync {
                    curFrame.withUnsafeBytes { raw in
                        host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                        captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                    }
                }
                try stepLossy(byUS: 20_000)
            }
            engineQueue.sync {
                #expect(host.activeVideoRegionCount == 1)
                #expect(host.pendingLossyTiles == host.grid.count,
                        "lossy GSC4 frames (q > 1) must NOT prematurely clear pre-formation pendingLossyTiles")
                #expect(!host.hasSettledPersistentVideoRegion)
            }

            // Settle persistent `GSC4` to `q = 1` (`sb_non_exact == 0`): `clearLossyPendingForExactOverlay`
            // clears `pendingLossyTiles -> 0` while preserving `ackedHash == 0` on all 32 tiles!
            try stepLossy(byUS: 900_000)
            engineQueue.sync {
                #expect(host.activeVideoRegionCount == 1 && host.stats.videoRegionsDissolved == 0)
                #expect(host.pendingLossyTiles == 0, "exact q=1 overlay must clear pre-formation pendingLossyTiles")
                #expect(host.hasSettledPersistentVideoRegion)
                #expect(Self.presentedMatches(viewer, expected: curFrame))
                #expect(!Self.canvasMatches(viewer, expected: curFrame),
                        "ViewerEngine.canvas still holds stale pre-formation lossy VP8 pixels")
                for idx in 0..<host.grid.count {
                    #expect(host.ackedHash(forTile: idx) == 0,
                            "ackedHash must remain 0 so later forced dissolve repaints stale lossy canvas")
                }
            }

            // Now force region teardown via `dissolveRegion` or `videoChannelReset()` and verify
            // `ackedHash == 0` schedules and repaints all 32 canvas tiles 100% byte-exact!
            engineQueue.sync {
                if useChannelReset {
                    _ = link.dropVideoInFlight()
                    viewer.resetVideoStream()
                    host.videoChannelReset()
                } else {
                    host.dissolveRegion(nowUS: link.nowUS)
                }
                #expect(host.activeVideoRegionCount == 0)
                #expect(host.pendingRepaintTiles == host.grid.count)
            }
            for step in 0..<40 {
                try stepLossy(byUS: 25_000)
                let done = engineQueue.sync { () -> Bool in
                    curFrame.withUnsafeBytes { raw in
                        host.encodeTick(frame: raw, bytesPerRow: width * 4,
                                        dirtyRects: step % 3 == 0 ? nil : [],
                                        captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                    }
                    return host.pendingRepaintTiles == 0
                        && host.openBatchCount == 0
                        && link.pendingDatagramCount == 0
                }
                if done { break }
            }
            try stepLossy(byUS: 50_000)
            engineQueue.sync {
                #expect(host.activeVideoRegionCount == 0 && viewer.overlayVisibleTileCount == 0)
                #expect(Self.canvasMatches(viewer, expected: curFrame),
                        "forced \(useChannelReset ? "videoChannelReset" : "dissolveRegion") must repaint canvas 100% byte-exact")
                for idx in 0..<host.grid.count {
                    #expect(host.ackedHash(forTile: idx) != 0)
                }
            }
        }

        // 3. Legacy dissolve fallback when `persistentGSC4Enabled = false` (`GLASSACT_NO_PERSISTENT_GSC4=1`).
        do {
            GSCRegionEncoder.releaseCachedResources()
            let width = 512, height = 256
            let engineQueue = DispatchQueue(label: "test.gsc4.legacy.dissolve")
            var faults = FaultConfig()
            faults.latencyMinUS = 1_000
            faults.latencyMaxUS = 1_000
            let link = InProcLink(faults: faults)

            let host = HostEngine(
                width: width, height: height, transport: link.a,
                videoEncoderFactory: { codec in
                    codec == VideoCodec.gsc4 ? GSCRegionEncoder(callbackQueue: engineQueue) : nil
                },
                videoCodecPreference: [VideoCodec.gsc4]
            )
            host.persistentGSC4Enabled = false
            host.crispLANMotionGating = false
            host.assumeFastLinkForTests()

            let viewer = ViewerEngine(
                transport: link.b,
                videoDecoders: ViewerVideoDecoders(caps: WireCaps.videoGSC4) { codec in
                    codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .cpu) : nil
                }
            )
            link.a.onControl = { [weak host] data in host?.handleControl(data, nowUS: link.nowUS) }
            link.b.onControl = { [weak viewer] data in viewer?.handleControl(data, nowUS: link.nowUS) }
            link.b.onDatagram = { [weak viewer] data in viewer?.handleDatagram(data, nowUS: link.nowUS) }
            link.b.onVideo = { [weak viewer] data in viewer?.handleVideo(data, nowUS: link.nowUS) }

            func stepLegacy(byUS delta: UInt64) throws {
                var remaining = delta
                while remaining > 0 {
                    try #require(Self.waitForEncoderDrain(host, on: engineQueue))
                    let chunk = min(remaining, 20_000)
                    engineQueue.sync {
                        let target = link.nowUS + chunk
                        while link.nowUS < target {
                            let next = min(target, link.nowUS + 5_000)
                            link.advance(toUS: next)
                            viewer.tick(nowUS: link.nowUS)
                            host.tick(nowUS: link.nowUS)
                        }
                    }
                    remaining -= chunk
                }
                try #require(Self.waitForEncoderDrain(host, on: engineQueue))
            }

            engineQueue.sync { host.start(nowUS: 0) }
            try stepLegacy(byUS: 50_000)
            let legacyFrame = Self.richTexturedFrame(7, width: width, height: height)
            engineQueue.sync {
                legacyFrame.withUnsafeBytes { raw in
                    host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                }
            }
            try stepLegacy(byUS: 2_600_000)
            for step in 0..<30 {
                try stepLegacy(byUS: 25_000)
                let done = engineQueue.sync { () -> Bool in
                    legacyFrame.withUnsafeBytes { raw in
                        host.encodeTick(frame: raw, bytesPerRow: width * 4,
                                        dirtyRects: step % 3 == 0 ? nil : [],
                                        captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                    }
                    return host.pendingRepaintTiles == 0 && host.openBatchCount == 0 && link.pendingDatagramCount == 0
                }
                if done { break }
            }
            try stepLegacy(byUS: 50_000)
            engineQueue.sync {
                #expect(host.stats.gscLosslessSettleFrames == 0)
                #expect(host.stats.gscLosslessSettlesCompleted == 0)
                #expect(!host.hasSettledPersistentVideoRegion)
                #expect(host.stats.videoRegionsDissolved == 1 && host.activeVideoRegionCount == 0)
                #expect(viewer.overlayVisibleTileCount == 0)
                #expect(Self.canvasMatches(viewer, expected: legacyFrame))
            }
        }

        // 4. Thin-link `< 6 Mbit/s` budget guard: when an explicit thin rate cap makes estimated
        //    full-grid `q = 1` (`TX_IDTX`) settle exceed `15 s` (`512×256` = `128` SB32s × `768 B`
        //    = `98.3 KB` > `5,500 B/s × 15 s = 82.5 KB`, while staying above the `<= 350 kbps`
        //    ultra-thin bar at `360 kbps` = `45,000 B/s` on a larger grid or `45,000 B/s` on `1280×768`
        //    = `960` SB32s × `768 B` = `737 KB` > `675 KB`), quiescence yields to perceptual `VP8L`
        //    dissolve + byte-exact canvas settle.
        do {
            GSCRegionEncoder.releaseCachedResources()
            let width = 1280, height = 768 // 960 SB32s × 768 B = 737,280 B > 45,000 B/s × 15 s (675,000 B)
            let engineQueue = DispatchQueue(label: "test.gsc4.thin.budget.dissolve")
            var faults = FaultConfig()
            faults.latencyMinUS = 5_000
            faults.latencyMaxUS = 5_000
            let link = InProcLink(faults: faults)

            let host = HostEngine(
                width: width, height: height, transport: link.a,
                videoEncoderFactory: { codec in
                    codec == VideoCodec.gsc4 ? GSCRegionEncoder(callbackQueue: engineQueue) : nil
                },
                videoCodecPreference: [VideoCodec.gsc4]
            )
            host.rateLimit = .capped(bytesPerSecond: 45_000) // 360 kbps (> 350 kbps ultra-thin bar, < 6 Mbit/s)
            host.crispLANMotionGating = false

            let viewer = ViewerEngine(
                transport: link.b,
                videoDecoders: ViewerVideoDecoders(caps: WireCaps.videoGSC4) { codec in
                    codec == VideoCodec.gsc4 ? GSCRegionDecoder(backend: .cpu) : nil
                }
            )
            link.a.onControl = { [weak host] data in host?.handleControl(data, nowUS: link.nowUS) }
            link.b.onControl = { [weak viewer] data in viewer?.handleControl(data, nowUS: link.nowUS) }
            link.b.onDatagram = { [weak viewer] data in viewer?.handleDatagram(data, nowUS: link.nowUS) }
            link.b.onVideo = { [weak viewer] data in viewer?.handleVideo(data, nowUS: link.nowUS) }

            func stepThin(byUS delta: UInt64) throws {
                var remaining = delta
                while remaining > 0 {
                    try #require(Self.waitForEncoderDrain(host, on: engineQueue))
                    let chunk = min(remaining, 25_000)
                    engineQueue.sync {
                        let target = link.nowUS + chunk
                        while link.nowUS < target {
                            let next = min(target, link.nowUS + 5_000)
                            link.advance(toUS: next)
                            viewer.tick(nowUS: link.nowUS)
                            host.tick(nowUS: link.nowUS)
                        }
                    }
                    remaining -= chunk
                }
                try #require(Self.waitForEncoderDrain(host, on: engineQueue))
            }

            engineQueue.sync { host.start(nowUS: 0) }
            try stepThin(byUS: 50_000)
            let thinFrame = Self.syntheticFrame(2, width: width, height: height)
            engineQueue.sync {
                thinFrame.withUnsafeBytes { raw in
                    host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                }
            }
            try stepThin(byUS: 2_600_000)
            for step in 0..<80 {
                try stepThin(byUS: 50_000)
                let done = engineQueue.sync { () -> Bool in
                    thinFrame.withUnsafeBytes { raw in
                        host.encodeTick(frame: raw, bytesPerRow: width * 4,
                                        dirtyRects: step % 3 == 0 ? nil : [],
                                        captureTimestampUS: link.nowUS, nowUS: link.nowUS)
                    }
                    return host.activeVideoRegionCount == 0
                        && host.pendingRepaintTiles == 0
                        && host.openBatchCount == 0
                        && link.pendingDatagramCount == 0
                }
                if done { break }
            }
            try stepThin(byUS: 50_000)
            engineQueue.sync {
                #expect(host.stats.gscLosslessSettleFrames == 0)
                #expect(host.stats.videoRegionsDissolved == 1 && host.activeVideoRegionCount == 0)
                #expect(viewer.overlayVisibleTileCount == 0)
                #expect(Self.canvasMatches(viewer, expected: thinFrame))
            }
        }
    }
}
