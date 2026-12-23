import Foundation

/// Bitrate targeting for the GPU-native `GSC4` screen encoder (`GSCRegionEncoder`): chooses each
/// frame's quantizer `q` in `1...63` (`referenceQ = 24`, `qstep = round(4 × 2^((q−1)/8))`) before
/// GPU dispatch from a per-64×64 coded-superblock exponential rate model and a leaky bucket of bits
/// sent against the aimed rate.
///
/// **The model.** A frame's bits ≈ `overheadBits + coded × exp(a − slope × (q − 24))`, where
/// `coded` is the count of changed **64×64** superblocks supplied by `HostEngine` (matching
/// `HybridRateController`'s spatial unit, whereas `GGSCEncodeInfo.sb_changed` counts 32×32 SBs).
/// Seeded from Phase 4's 5K/720p RD curves (`defaultSlope = 0.040` per `q` step, matching
/// `HybridRateController.defaultSlope = 0.010` per `qindex = 4×q` step; `defaultInter` `log(1100)`
/// and `defaultKey` `log(2200)` bits per coded 64×64 SB at `q = 24`, with `MetalEncoderSession`'s
/// internal key-frame boost already reflected in `q`).
///
/// **Thin-link discipline.** Mirrors `HybridRateController`: `debtBits` drains over the full capture
/// gap `dtUS`, while `intervalUS` clamps each sample at `maxInterIntervalUS` (100 ms) and caps
/// inter-frame targets under a link cap (`vcap`) at `interLinkUS` (85 ms of `vcap`) so post-pause or
/// post-skip inter frames never swell into multi-hundred-KB bursts. Key frames budget up to
/// `keyBudgetUS` (2.5 s of aim) and `keyLinkUS` (1.0 s of `vcap`), charging the bucket at most one
/// frame's share and predicting spatial cost from `bgraKeyComplexity` (strided 2D minimum gradient
/// on reversible `YCoCg-R`, zero heap allocations) plus a bounded online residual.
public struct GSCRateController: Sendable {
    public static let referenceQ = 24
    public static let hardMinQ = 1
    public static let hardMaxQ = 63

    /// Bits ≈ overhead + coded × exp(logBitsPerSuperblock − slope × (q − referenceQ)).
    public struct Model: Sendable, Equatable {
        public var logBitsPerSuperblock: Double
        public var slope: Double
        public var overheadBits: Double

        public init(logBitsPerSuperblock: Double, slope: Double, overheadBits: Double) {
            self.logBitsPerSuperblock = logBitsPerSuperblock
            self.slope = slope
            self.overheadBits = overheadBits
        }

        public func bits(coded: Int, q: Int) -> Double {
            overheadBits + Double(coded) * exp(logBitsPerSuperblock - slope * Double(q - GSCRateController.referenceQ))
        }

        /// Fractional `q` at which `coded` 64×64 superblocks cost `bits`; `+∞` when header alone exceeds `bits`.
        public func q(forBits bits: Double, coded: Int) -> Double {
            guard coded > 0 else { return -.infinity }
            let each = (bits - overheadBits) / Double(coded)
            guard each > 0 else { return .infinity }
            return Double(GSCRateController.referenceQ) + (logBitsPerSuperblock - log(each)) / slope
        }

        public mutating func learn(bits: Double, coded: Int, q: Int, weight: Double) {
            guard coded > 0, weight > 0 else { return }
            let each = max(8, bits - overheadBits) / Double(coded)
            let seen = log(each) + slope * Double(q - GSCRateController.referenceQ)
            logBitsPerSuperblock += min(1, weight) * (seen - logBitsPerSuperblock)
        }
    }

    /// Measured across Phase 4 5K & 720p RD sweeps (`q = 16, 24, 32, 40`): `0.032–0.062` per `q`
    /// step (`~0.040` geometric center).
    public static let defaultSlope = 0.040
    /// Inter and key bits per coded 64×64 superblock at `q = 24` (`phase4_final.json`: 5K text key
    /// `~1,850`, 5K photo key `~4,840`, geometric mean `~2,200`; inter `~1,100`; zero-change frame
    /// header `~30 B = 240 bits`).
    public static let defaultInter = Model(logBitsPerSuperblock: log(1100), slope: defaultSlope, overheadBits: 240)
    public static let defaultKey = Model(logBitsPerSuperblock: log(2200), slope: defaultSlope, overheadBits: 240)

    /// Key-frame spatial complexity prior (`bgraKeyComplexity`):
    /// `log(bits/SB64 at q=24) = 7.60 + 1.04 * log(max(complexity, 0.05))`.
    public static let keyComplexityIntercept = 7.60
    public static let keyComplexitySlope = 1.04
    public static let keyComplexityMin = 0.05
    public static let keyComplexityOffsetBound = 0.7

    /// Target average bitrate in bits/second.
    public var bitsPerSecond: Int
    /// Active quantizer range (`1...63`). Default `minQ = 8` (`qstep = 7`, ~54 dB text),
    /// `maxQ = 42` (`AV1Rate.quantizer(forFrameQP: 34)`).
    public var minQ = 8
    public var maxQ = 42
    /// Leaky-bucket horizon, target debt, and recovery window (µs).
    public var bufferUS: UInt64 = 1_000_000
    public var targetDebtUS: UInt64 = 50_000
    public var recoveryUS: UInt64 = 500_000
    /// Key-frame burst allowance against aimed bitrate (µs).
    public static let defaultKeyBudgetUS: UInt64 = 2_500_000
    public var keyBudgetUS: UInt64 = GSCRateController.defaultKeyBudgetUS
    /// Inter-frame fractional `q` hysteresis (`0.75` `q` steps = `3` AV1 `qindex` steps, matching
    /// `HybridRateController`'s `< 4` `qindex` band without stalling `±1` ramps).
    public var hysteresis = 0.75
    /// Measured link bitrate cap (`vcap`), when known.
    public var linkBitsPerSecond: Int?
    public static let defaultKeyLinkUS: UInt64 = 1_000_000
    /// Minimum tapered key-frame link allowance (`6.0 Mbit` = `750 KB`) so the `3 Mbps` startup
    /// cap and `<= 6 Mbps` links retain their full `1.0 s` (`keyLinkUS`) text-sharpness budget.
    public static let highRateKeyFloorBits: Double = 6_000_000
    public var keyLinkUS: UInt64 = GSCRateController.defaultKeyLinkUS
    /// High-rate key-frame link share (`350 ms` of `vcap` ≈ `300 ms` of `vlink`) once `vcap`
    /// exceeds `highRateKeyFloorBits`, keeping `15–40 Mbps` WAN settle/upgrade keyframes compact
    /// so resumed motion doesn't wait behind a multi-megabyte sync burst.
    public var highRateKeyLinkUS: UInt64 = 350_000
    /// Mid-session `refreshDue` (`RE-SHARPENED`) key-frame link & aim shares (`350 ms` of `vcap`,
    /// `875 ms` = `2.5 × 350 ms` of `aim`) applied without the `6.0 Mbit` cold-start floor so a
    /// settle re-sharpen on a `1.5–6 Mbps` link stays compact (~`300 ms` drain instead of `1.0–1.5 s`).
    public static let refreshKeyLinkUS: UInt64 = 350_000
    public static let refreshKeyBudgetUS: UInt64 = 875_000
    /// Optional hard cap on a key frame's target bit budget (e.g. Rung 1 compact sync recovery).
    public var maxKeyTargetBits: Double?
    public var maxInterIntervalUS: UInt64 = 100_000
    public static let defaultInterLinkUS: UInt64 = 85_000
    /// Minimum link cap (`6.0 Mbps`, matching `GSCRegionEncoder.chroma420CapBps`) at or above which
    /// low-debt discrete disocclusion and drag bursts may draw `lowDebtInterBudgetUS` /
    /// `lowDebtInterLinkUS` headroom before falling into `q >= 36` (`4:2:0` chroma clamp), while
    /// keeping `< 6 Mbps` thin-link pause-drain caps strict.
    public static let lowDebtBurstMinLinkBps = 6_000_000
    public var interLinkUS: UInt64 = GSCRateController.defaultInterLinkUS
    /// Aimed-rate burst horizon (`150 ms` of `bitsPerSecond`) available when `debtBits` is empty
    /// after quiet or sparse-cursor ticks; spends immediately into `debtBits` on frame 1 so
    /// sustained continuous motion paces at the steady leaky-bucket rate.
    public var lowDebtInterBudgetUS: UInt64 = 150_000
    /// Peak inter-frame link cap (`125 ms` of `vcap` vs steady `85 ms` `interLinkUS`) at zero
    /// bucket debt on `>= 6 Mbps` links, tapering linearly back to `interLinkUS` as `debtBits` fills.
    public var lowDebtInterLinkUS: UInt64 = 125_000
    public var useKeyComplexity = true

    public private(set) var inter: Model
    public private(set) var key: Model
    public private(set) var keyComplexityOffset = 0.0
    private let keyPriorShift: Double
    public private(set) var debtBits = 0.0

    public struct Decision: Sendable, Equatable {
        public var key: Bool
        public var coded: Int
        public var q: Int
        public var predictedBits: Double
        public var chargedBits: Double
        public var shareBits: Double
        public var keyBaseLogBits: Double?
    }

    public private(set) var inFlight: [Decision] = []
    private var lastTimeUS: UInt64?
    private var intervalUS: Double?
    private var lastInterQ: Int?

    public init(bitsPerSecond: Int, inter: Model = defaultInter, key: Model = defaultKey) {
        self.bitsPerSecond = bitsPerSecond
        self.inter = inter
        self.key = key
        self.keyPriorShift = key.logBitsPerSuperblock - Self.defaultKey.logBitsPerSuperblock
    }

    /// Predicted `log(bits / 64×64 SB)` at `referenceQ` for a key frame of spatial `complexity`.
    public func keyComplexityBaseLogBits(complexity: Double) -> Double {
        Self.keyComplexityIntercept
            + Self.keyComplexitySlope * log(max(Self.keyComplexityMin, complexity))
            + keyPriorShift
    }

    /// Chooses `q` in `1...63` for the next frame (`coded` in 64×64 superblocks) captured at `timeUS`.
    public mutating func decide(key isKey: Bool, coded: Int, timeUS: UInt64,
                                complexity: Double? = nil,
                                minQOverride: Int? = nil,
                                maxQOverride: Int? = nil,
                                refresh: Bool = false) -> Int {
        let rate = Double(max(1, bitsPerSecond))
        let dtUS = lastTimeUS.map { timeUS > $0 ? min(1_000_000, max(1_000, timeUS - $0)) : 1_000 } ?? 16_667
        lastTimeUS = max(lastTimeUS ?? 0, timeUS)
        debtBits = max(0, debtBits - rate * Double(dtUS) / 1e6)

        let sampleIntervalUS = Double(min(dtUS, maxInterIntervalUS))
        intervalUS = intervalUS.map { $0 + 0.3 * (sampleIntervalUS - $0) } ?? sampleIntervalUS
        let share = rate * (intervalUS ?? sampleIntervalUS) / 1e6

        let effMin = minQOverride.map { max(minQ, $0) } ?? minQ
        let lo = max(Self.hardMinQ, min(Self.hardMaxQ, effMin))
        let effMax = maxQOverride.map { min(maxQ, $0) } ?? maxQ
        let hi = max(lo, min(Self.hardMaxQ, effMax))

        let decision: Decision
        if isKey {
            let effectiveKeyBudgetUS = refresh ? min(keyBudgetUS, Self.refreshKeyBudgetUS) : keyBudgetUS
            var budget = rate * Double(effectiveKeyBudgetUS) / 1e6
            if let link = linkBitsPerSecond {
                let effectiveKeyLinkUS = refresh ? min(keyLinkUS, Self.refreshKeyLinkUS) : keyLinkUS
                var linkBudget = Double(link) * Double(effectiveKeyLinkUS) / 1e6
                if !refresh && keyLinkUS == Self.defaultKeyLinkUS && highRateKeyLinkUS < keyLinkUS {
                    let tapered = max(Self.highRateKeyFloorBits, Double(link) * Double(highRateKeyLinkUS) / 1e6)
                    linkBudget = min(linkBudget, tapered)
                }
                budget = min(budget, linkBudget)
            } else if !refresh && keyBudgetUS == Self.defaultKeyBudgetUS && highRateKeyLinkUS < keyLinkUS {
                let uncappedTaper = max(Self.highRateKeyFloorBits, rate * 0.50)
                budget = min(budget, uncappedTaper)
            }
            if let capBits = maxKeyTargetBits { budget = min(budget, capBits) }
            let target = max(min(share, budget), budget - max(0, debtBits - rate * Double(targetDebtUS) / 1e6))
            let baseLog = (useKeyComplexity ? complexity : nil).map { keyComplexityBaseLogBits(complexity: $0) }
            let keyModel = baseLog.map {
                Model(logBitsPerSuperblock: $0 + keyComplexityOffset, slope: key.slope, overheadBits: key.overheadBits)
            } ?? key
            let chosenQ = clamp(keyModel.q(forBits: target, coded: coded), lo, hi)
            let predicted = keyModel.bits(coded: coded, q: chosenQ)
            decision = Decision(
                key: true, coded: coded, q: chosenQ,
                predictedBits: predicted, chargedBits: min(predicted, share), shareBits: share,
                keyBaseLogBits: baseLog
            )
            lastInterQ = nil
        } else {
            let correction = (rate * Double(targetDebtUS) / 1e6 - debtBits) * min(1, sampleIntervalUS / Double(recoveryUS))
            var target = max(share * 0.05, share + correction)
            let allowsLowDebtBurst = coded > 4
                && lowDebtInterBudgetUS > 0
                && (linkBitsPerSecond.map { $0 >= Self.lowDebtBurstMinLinkBps } ?? true)
            let burstHorizonBits = rate * Double(lowDebtInterBudgetUS) / 1e6
            let lowDebtFrac: Double
            if allowsLowDebtBurst, burstHorizonBits > 0, debtBits < burstHorizonBits {
                lowDebtFrac = (burstHorizonBits - debtBits) / burstHorizonBits
                target = max(target, burstHorizonBits - debtBits)
            } else {
                lowDebtFrac = 0
            }
            if let link = linkBitsPerSecond {
                var effectiveInterLinkUS = Double(interLinkUS)
                if lowDebtFrac > 0,
                   interLinkUS == Self.defaultInterLinkUS,
                   lowDebtInterLinkUS > interLinkUS {
                    effectiveInterLinkUS += lowDebtFrac * Double(lowDebtInterLinkUS - interLinkUS)
                }
                let linkCap = Double(link) * effectiveInterLinkUS / 1e6
                target = min(target, max(share * 0.05, linkCap))
            }
            let rawQ = coded == 0 ? Double(lastInterQ ?? Self.referenceQ) : inter.q(forBits: target, coded: coded)
            var chosenQ = clamp(rawQ, lo, hi)
            if let last = lastInterQ, rawQ.isFinite, abs(rawQ - Double(last)) < hysteresis,
               last >= lo, last <= hi {
                chosenQ = last
            }
            // Keep dense-frame hysteresis intact across interleaved 1–4 SB UI/caret ticks.
            if coded > 4 || lastInterQ == nil {
                lastInterQ = chosenQ
            }
            let predicted = inter.bits(coded: coded, q: chosenQ)
            decision = Decision(
                key: false, coded: coded, q: chosenQ,
                predictedBits: predicted, chargedBits: predicted, shareBits: share,
                keyBaseLogBits: nil
            )
        }

        debtBits = min(rate * Double(bufferUS) / 1e6, debtBits + decision.chargedBits)
        inFlight.append(decision)
        return decision.q
    }

    /// Records the encoded byte length of the oldest in-flight frame (`actualCoded` optionally
    /// overrides `d.coded` when `decide` did not have a pre-encode 64×64 change map).
    public mutating func wrote(bytes: Int, actualCoded: Int? = nil) {
        guard !inFlight.isEmpty else { return }
        let d = inFlight.removeFirst()
        let coded = actualCoded ?? d.coded
        let bits = Double(bytes) * 8
        let charged = d.key ? min(bits, d.shareBits) : bits
        debtBits = min(
            Double(max(1, bitsPerSecond)) * Double(bufferUS) / 1e6,
            max(0, debtBits + charged - d.chargedBits)
        )
        if d.key {
            if let baseLog = d.keyBaseLogBits, coded > 0 {
                let each = max(8, bits - key.overheadBits) / Double(coded)
                let seen = log(each) + key.slope * Double(d.q - Self.referenceQ) - baseLog
                let updated = keyComplexityOffset + 0.35 * (seen - keyComplexityOffset)
                keyComplexityOffset = min(Self.keyComplexityOffsetBound, max(-Self.keyComplexityOffsetBound, updated))
            } else {
                key.learn(bits: bits, coded: coded, q: d.q, weight: 0.5)
            }
        } else if coded == 0 {
            inter.overheadBits += 0.2 * (bits - inter.overheadBits)
        } else {
            inter.learn(bits: bits, coded: coded, q: d.q, weight: 0.35 * min(1, Double(coded) / 32))
        }
    }

    /// Refunds the oldest in-flight prediction when encoding fails.
    public mutating func failed() {
        guard !inFlight.isEmpty else { return }
        let d = inFlight.removeFirst()
        debtBits = max(0, debtBits - d.chargedBits)
    }

    /// Clears in-flight frame state on stream restart while preserving learned models.
    public mutating func restart() {
        inFlight.removeAll(keepingCapacity: true)
        lastInterQ = nil
    }

    private func clamp(_ v: Double, _ lo: Int, _ hi: Int) -> Int {
        let top = max(lo, hi)
        guard v.isFinite else { return v > 0 ? top : lo }
        return Int(min(Double(top), max(Double(lo), v.rounded(.up))))
    }

    // MARK: - Zero-allocation BGRA8 spatial keyframe complexity

    /// Strided 2D minimum gradient (`g_Y + 0.375 * (g_Co + g_Cg)`) evaluated directly on 8-bit
    /// `BGRA` pixels using integer reversible `YCoCg-R` (~0.3 ms at 5K, 0 heap allocations).
    public static func bgraKeyComplexity(_ bgra: UnsafeRawBufferPointer,
                                         width: Int, height: Int,
                                         bytesPerRow: Int? = nil) -> Double {
        let stride = bytesPerRow ?? (width * 4)
        guard width > 1, height > 1, stride >= width * 4,
              let rawBase = bgra.baseAddress?.assumingMemoryBound(to: UInt8.self)
        else { return 0 }
        let minBytes = (height - 1) * stride + width * 4
        guard bgra.count >= minBytes else { return 0 }

        // Luma Y gradient (neighbor = 1, rowStride = 8, colStride = 2).
        let rStepY = height > 1 + 8 * 2 ? 8 : 1
        let cStepY = width > 1 + 2 * 2 ? 2 : 1
        var sumY = 0
        var countY = 0
        var r = 1
        while r < height {
            let row = rawBase + r * stride
            let prev = row - stride
            var c = 1
            while c < width {
                let y0 = lumaY(row, c)
                let dx = abs(y0 - lumaY(row, c - 1))
                let dy = abs(y0 - lumaY(prev, c))
                sumY &+= dx < dy ? dx : dy
                countY &+= 1
                c &+= cStepY
            }
            r &+= rStepY
        }
        let gY = countY > 0 ? Double(sumY) / Double(countY) : 0

        // Chroma Co/Cg gradient at neighbor = 2 (matching 4:4:4 spatial scale; 0.5x amplitude vs Cb/Cr).
        guard width > 2, height > 2 else { return gY }
        let rStepC = height > 2 + 8 * 2 ? 8 : 1
        let cStepC = width > 2 + 4 * 2 ? 4 : 1
        let twoRows = 2 * stride
        var sumCo = 0
        var sumCg = 0
        var countC = 0
        var rc = 2
        while rc < height {
            let row = rawBase + rc * stride
            let prev = row - twoRows
            var cc = 2
            while cc < width {
                let (co0, cg0) = chromaCoCg(row, cc)
                let (coL, cgL) = chromaCoCg(row, cc - 2)
                let (coU, cgU) = chromaCoCg(prev, cc)
                let dxCo = abs(co0 - coL), dyCo = abs(co0 - coU)
                let dxCg = abs(cg0 - cgL), dyCg = abs(cg0 - cgU)
                sumCo &+= dxCo < dyCo ? dxCo : dyCo
                sumCg &+= dxCg < dyCg ? dxCg : dyCg
                countC &+= 1
                cc &+= cStepC
            }
            rc &+= rStepC
        }
        guard countC > 0 else { return gY }
        let gCo = Double(sumCo) / Double(countC)
        let gCg = Double(sumCg) / Double(countC)
        return gY + 0.375 * (gCo + gCg)
    }

    @inline(__always)
    private static func lumaY(_ row: UnsafePointer<UInt8>, _ x: Int) -> Int {
        let o = x &* 4
        let b = Int(row[o])
        let g = Int(row[o &+ 1])
        let r = Int(row[o &+ 2])
        let co = r &- b
        let t = b &+ (co >> 1)
        let cg = g &- t
        return t &+ (cg >> 1)
    }

    @inline(__always)
    private static func chromaCoCg(_ row: UnsafePointer<UInt8>, _ x: Int) -> (Int, Int) {
        let o = x &* 4
        let b = Int(row[o])
        let g = Int(row[o &+ 1])
        let r = Int(row[o &+ 2])
        let co = r &- b
        let t = b &+ (co >> 1)
        let cg = g &- t
        return (co, cg)
    }
}
