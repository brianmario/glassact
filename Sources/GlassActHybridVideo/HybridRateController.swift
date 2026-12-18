import Foundation

/// Bitrate targeting for the hybrid AV1 encoder (`HybridRegionEncoder`): each picture's qindex,
/// chosen before its analysis begins (the analysis's λ follows it), from a model of what the
/// picture will cost and a leaky bucket of the bits sent against the aimed rate.
///
/// **The model.** A picture's bits ≈ a header + its coded 64×64s × the bits a coded 64×64 costs at
/// that qindex, exp(a − slope × (qindex − 80)). The copy finder's skip map gives the coded 64×64s
/// before the analysis begins, and a picture's cost spans 100× between copy-heavy and all-new, so
/// this is most of the prediction; `a` is learned online from the frames written (an EMA in the
/// log domain, weighted by how many 64×64s a frame coded), one for inter frames and one for key
/// frames; the slope is fixed (measured, `defaultSlope`).
///
/// **Bits in flight.** A picture's qindex is fixed one to two pictures before the sizes of the
/// pictures before it are known. Each decision charges the bucket its prediction at once, and the
/// frame's real size corrects it when it's written (`wrote`), so the next decision always sees
/// every picture decided, written or not.
///
/// **The bucket.** `debtBits` is what was sent above the aimed rate, drained at the rate over the
/// pictures' own capture times (frames skipped upstream don't shrink the next one's share). A
/// picture aims at its time's share plus a correction that brings the debt to `targetDebtUS`
/// of the rate over `recoveryUS`; capped at `bufferUS` (libaom's one-second buffer).
///
/// **The encoder's offsets.** The controller chooses the base qindex, which the encoder adjusts:
/// key frames `keyQindexDelta` finer, fast mostly-new pictures `fastQindexDelta` coarser. Fast
/// pictures cost what a normal one does at the base (that's how the offset was chosen), so the
/// inter model predicts both at the base; the key model predicts at the key frame's own qindex.
/// The ceiling bounds the final qindex: a fast picture's base stays `fastQindexDelta` under it.
///
/// **Key frames.** A key frame may spend `keyBudgetUS` of the rate, and the bucket is charged no
/// more than its time's share: its burst is paid back by the frames the send gate skips
/// (`VideoRateController`), not by the next pictures' quality. The budget is large (2.5 s of the
/// aim) because the inter frames copy the key frame's 64×64s and never re-code them: a key frame
/// at the ceiling stays the stream's quality wherever the screen is still. With a link cap (a
/// session always has one: the startup cap at first) the key frame also spends no more than
/// `keyLinkUS` (1 s) of the link. To avoid a photo key frame (2.6× text's bits) overshooting a thin
/// link's budget while keeping text crisp under the 3 Mbit/s startup cap, each key frame's base
/// cost is predicted from its spatial complexity (`Picture.keyComplexity`: strided 2D minimum
/// gradient on Y + 0.75*(U + V)), with a bounded online residual (`keyComplexityOffset`) so content
/// switches never carry stale learned bits from another scene.
///
/// A deterministic value type; `HybridRegionEncoder` holds it under a lock (decisions on the
/// encoder's begin queue, sizes from its writer).
public struct HybridRateController: Sendable {
    public static let referenceQindex = 80

    /// Bits ≈ overhead + coded × exp(logBitsPerSuperblock − slope × (qindex − referenceQindex)).
    public struct Model: Sendable, Equatable {
        public var logBitsPerSuperblock: Double
        public var slope: Double
        public var overheadBits: Double

        public init(logBitsPerSuperblock: Double, slope: Double, overheadBits: Double) {
            (self.logBitsPerSuperblock, self.slope, self.overheadBits) = (logBitsPerSuperblock, slope, overheadBits)
        }

        public func bits(coded: Int, qindex: Int) -> Double {
            overheadBits + Double(coded) * exp(logBitsPerSuperblock - slope * Double(qindex - HybridRateController.referenceQindex))
        }

        /// The (fractional) qindex at which `coded` 64×64s cost `bits`; +∞ when the header alone is over.
        public func qindex(forBits bits: Double, coded: Int) -> Double {
            guard coded > 0 else { return -.infinity }
            let each = (bits - overheadBits) / Double(coded)
            guard each > 0 else { return .infinity }
            return Double(HybridRateController.referenceQindex) + (logBitsPerSuperblock - log(each)) / slope
        }

        /// A frame's real size, at weight 0…1.
        mutating func learn(bits: Double, coded: Int, qindex: Int, weight: Double) {
            guard coded > 0, weight > 0 else { return }
            let each = max(8, bits - overheadBits) / Double(coded)
            let seen = log(each) + slope * Double(qindex - HybridRateController.referenceQindex)
            logBitsPerSuperblock += min(1, weight) * (seen - logBitsPerSuperblock)
        }
    }

    /// Bits per coded 64×64 fall by e^-slope per qindex step. Measured at 5K, q 14/20/28/36 (qindex
    /// 56–144), 30 frames each of scrolling, dragging, video and scrolling images: inter frames
    /// 0.006 (scrolling), 0.008 (dragging), 0.012 (video, scrolling images); key frames 0.009
    /// (text) to 0.012 (video, images). Flat: the whole range moves a picture's bytes 2–3×, so the
    /// coded 64×64s are most of the prediction, and a picture far over its share is held at the
    /// ceiling and paid by the send gate.
    public static let defaultSlope = 0.010
    /// Inter frames' and key frames' bits per coded 64×64 at qindex 80 (the same runs: inter frames
    /// 245 on video, 470 scrolling, 500 scrolling images, 970 dragging; key frames 330 on video,
    /// 950 on text, 2,600 on images), and a frame's header (a frame that copies everything: 440).
    public static let defaultInter = Model(logBitsPerSuperblock: log(500), slope: defaultSlope, overheadBits: 440)
    public static let defaultKey = Model(logBitsPerSuperblock: log(1000), slope: defaultSlope, overheadBits: 440)
    /// 4:4:4 streams' (`HybridRegionEncoder.chroma444`), fitted as 4:2:0's were (5K, q 14/20/28/36,
    /// 30 frames each; av1seq --chroma 444 --frame-bytes): a coded 64×64 costs 1.11 (scrolling),
    /// 1.17 (dragging), 1.43 (video), 1.28 (scrolling images) × 4:2:0's in inter frames, 1.13–1.43
    /// in key frames (seven traces), on the same slopes (inter 0.008–0.013, key 0.008–0.012
    /// against 4:2:0's 0.006–0.012 and 0.007–0.012): chroma is three times the samples and a
    /// quarter more bits. The geometric means, 1.24 and 1.22, scale the 4:2:0 seeds.
    public static let defaultInter444 = Model(logBitsPerSuperblock: log(620), slope: defaultSlope, overheadBits: 440)
    public static let defaultKey444 = Model(logBitsPerSuperblock: log(1220), slope: defaultSlope, overheadBits: 440)
    /// Key-frame complexity prior (`AV1HybridEncoder.Picture.keyComplexity`):
    /// `log(bits/SB at referenceQindex) = intercept + slope * log(max(complexity, min))`.
    /// Fitted across all 14 reference traces at 5K and 2.5K (54 key frames, R² = 0.924,
    /// leave-one-trace-out RMSE 0.21, max unseen ratio 1.59×).
    public static let keyComplexityIntercept = 6.81
    public static let keyComplexitySlope = 1.04
    public static let keyComplexityMin = 0.05
    /// Bounds on the online log-residual around the complexity prior (~0.5× to 2.0×).
    public static let keyComplexityOffsetBound = 0.7

    /// What it aims at, bits a second.
    public var bitsPerSecond: Int
    /// The final qindex's range (a fast picture's included).
    public var minQindex = 40
    public var maxQindex = 168
    /// The encoder's offsets (`AV1HybridEncoder.keyFrameQindexDelta`, `newPictureEffort`'s).
    public var keyQindexDelta = -16
    public var fastQindexDelta = 7
    /// The bucket: its size, the debt it aims at, and the time it takes to get there.
    public var bufferUS: UInt64 = 1_000_000
    public var targetDebtUS: UInt64 = 50_000
    public var recoveryUS: UInt64 = 500_000
    /// What a key frame may spend.
    public static let defaultKeyBudgetUS: UInt64 = 2_500_000
    public var keyBudgetUS: UInt64 = HybridRateController.defaultKeyBudgetUS
    /// An inter frame keeps the last one's qindex when the new one is this close (the analysis
    /// keeps its buffers only for one qindex at a time).
    public var hysteresis = 4
    /// The link's measured rate (the encoder's bitrate cap), when there is one: a key frame spends
    /// no more than `keyLinkUS` of it, so that its burst doesn't fill a thin link's buffer.
    public var linkBitsPerSecond: Int?
    public static let defaultKeyLinkUS: UInt64 = 1_000_000
    /// Minimum tapered initial key-frame link allowance (`6.0 Mbit` = `750 KB`) so the `3 Mbps`
    /// startup cap and `<= 6 Mbps` cold-start text keyframes retain their full `1.0 s` budget.
    public static let highRateKeyFloorBits: Double = 6_000_000
    public var keyLinkUS: UInt64 = HybridRateController.defaultKeyLinkUS
    /// High-rate initial key-frame link share (`350 ms` of `vcap`, matching `GSCRateController`)
    /// once `vcap` exceeds `highRateKeyFloorBits`, keeping `15–40 Mbps` WAN keyframes compact.
    public var highRateKeyLinkUS: UInt64 = 350_000
    /// Mid-session `refreshDue` (`RE-SHARPENED`) key-frame link & aim shares (`350 ms` of `vcap`,
    /// `875 ms` = `2.5 × 350 ms` of `aim`) applied without the `6.0 Mbit` cold-start floor so a
    /// settle re-sharpen on a `~4 Mbps` link stays compact (~`300 ms` drain instead of `1.0–1.5 s`).
    public static let refreshKeyLinkUS: UInt64 = 350_000
    public static let refreshKeyBudgetUS: UInt64 = 875_000
    /// Optional hard cap on a key frame's target bit budget (e.g. Rung 1 compact sync recovery).
    public var maxKeyTargetBits: Double?
    /// Maximum inter-frame interval folded into `intervalUS` (100 ms = 10 fps): pauses and
    /// send-gate skip stretches still drain `debtBits` over the full `dtUS`, but never inflate a
    /// single inter frame's share into a multi-hundred-KB super-frame.
    public var maxInterIntervalUS: UInt64 = 100_000
    /// When `linkBitsPerSecond` (`vcap`, ≈ 0.85 × `vlink`) is in force, cap an inter frame's target
    /// bits at `interLinkUS` of it (~85 ms of `vcap` ≈ 72 ms of `vlink`, comfortably inside
    /// `VideoRateController.burstUS` = 100 ms and near `targetQueueUS` = 60 ms) so post-skip or
    /// post-pause inter frames stay bounded instead of re-triggering `.backlog`/`.pacing` skips
    /// and locking at 2–3 fps.
    public var interLinkUS: UInt64 = 85_000
    /// Use the per-picture complexity prior when `decide` receives one (bench switch).
    public var useKeyComplexity = true

    public private(set) var inter: Model
    public private(set) var key: Model
    /// Learned log-residual around `keyComplexityBaseLogBits(complexity:)`.
    public private(set) var keyComplexityOffset = 0.0
    /// Ratio shift for non-4:2:0 key models (e.g. `defaultKey444` vs `defaultKey`).
    private let keyPriorShift: Double
    /// Bits sent above the aimed rate, every picture decided counted (its prediction until it's written).
    public private(set) var debtBits = 0.0

    /// A picture decided and not yet written.
    public struct Decision: Sendable, Equatable {
        public var key: Bool, fast: Bool
        public var coded: Int
        /// The qindex the controller chose (the encoder's base) and the frame's own.
        public var qindex: Int, finalQindex: Int
        public var predictedBits: Double
        /// What the bucket was charged.
        public var chargedBits: Double
        /// Its time's share of the rate.
        public var shareBits: Double
        /// The complexity prior's log(bits/SB) when `decide` used one, nil otherwise.
        public var keyBaseLogBits: Double?
    }
    public private(set) var inFlight: [Decision] = []
    private var lastTimeUS: UInt64?
    private var intervalUS: Double?
    private var lastInterQindex: Int?

    public init(bitsPerSecond: Int, inter: Model = defaultInter, key: Model = defaultKey) {
        self.bitsPerSecond = bitsPerSecond
        self.inter = inter
        self.key = key
        self.keyPriorShift = key.logBitsPerSuperblock - Self.defaultKey.logBitsPerSuperblock
    }

    /// Predicted log(bits/SB) at `referenceQindex` for a key frame of `complexity` (before the learned residual).
    public func keyComplexityBaseLogBits(complexity: Double) -> Double {
        Self.keyComplexityIntercept
            + Self.keyComplexitySlope * log(max(Self.keyComplexityMin, complexity))
            + keyPriorShift
    }

    /// The base qindex for the next picture: a key frame (`refresh`: a mid-session quiet-settle
    /// re-sharpen rather than an initial stream key frame), or an inter frame coding `coded` 64×64s
    /// (`fast`: it takes the encoder's fast offset), captured at `timeUS`.
    public mutating func decide(key isKey: Bool, coded: Int, fast: Bool, timeUS: UInt64,
                                complexity: Double? = nil, refresh: Bool = false) -> Int {
        let rate = Double(max(1, bitsPerSecond))
        let dtUS = lastTimeUS.map { timeUS > $0 ? min(1_000_000, max(1_000, timeUS - $0)) : 1_000 } ?? 16_667
        lastTimeUS = max(lastTimeUS ?? 0, timeUS)
        debtBits = max(0, debtBits - rate * Double(dtUS) / 1e6)
        // Drain debt over the full capture gap, but clamp the interval EMA to `maxInterIntervalUS`
        // so pauses or send-gate skips never hand the next single inter frame a 350–1,000 ms budget.
        let sampleIntervalUS = Double(min(dtUS, maxInterIntervalUS))
        intervalUS = intervalUS.map { $0 + 0.3 * (sampleIntervalUS - $0) } ?? sampleIntervalUS
        let share = rate * (intervalUS ?? sampleIntervalUS) / 1e6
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
            }
            if let capBits = maxKeyTargetBits { budget = min(budget, capBits) }
            let target = max(min(share, budget), budget - max(0, debtBits - rate * Double(targetDebtUS) / 1e6))
            let baseLog = (useKeyComplexity ? complexity : nil).map { keyComplexityBaseLogBits(complexity: $0) }
            let keyModel = baseLog.map {
                Model(logBitsPerSuperblock: $0 + keyComplexityOffset, slope: key.slope, overheadBits: key.overheadBits)
            } ?? key
            let q = clamp(keyModel.qindex(forBits: target, coded: coded), minQindex, maxQindex)
            let predicted = keyModel.bits(coded: coded, qindex: q)
            decision = Decision(key: true, fast: false, coded: coded, qindex: min(255, q - keyQindexDelta), finalQindex: q,
                                predictedBits: predicted, chargedBits: min(predicted, share), shareBits: share,
                                keyBaseLogBits: baseLog)
            lastInterQindex = nil
        } else {
            let correction = (rate * Double(targetDebtUS) / 1e6 - debtBits) * min(1, sampleIntervalUS / Double(recoveryUS))
            var target = max(share * 0.05, share + correction)
            if let link = linkBitsPerSecond {
                let linkCap = Double(link) * Double(interLinkUS) / 1e6
                target = min(target, max(share * 0.05, linkCap))
            }
            let ceiling = maxQindex - (fast ? fastQindexDelta : 0)
            var q = coded == 0 ? clamp(Double(lastInterQindex ?? Self.referenceQindex), minQindex, ceiling)
                : clamp(inter.qindex(forBits: target, coded: coded), minQindex, ceiling)
            if let last = lastInterQindex, abs(q - last) < hysteresis, last <= ceiling { q = last }
            lastInterQindex = q
            let predicted = inter.bits(coded: coded, qindex: q)
            decision = Decision(key: false, fast: fast, coded: coded, qindex: q,
                                finalQindex: fast ? min(255, q + fastQindexDelta) : q,
                                predictedBits: predicted, chargedBits: predicted, shareBits: share,
                                keyBaseLogBits: nil)
        }
        debtBits = min(rate * Double(bufferUS) / 1e6, debtBits + decision.chargedBits)
        inFlight.append(decision)
        return decision.qindex
    }

    /// The oldest decided picture's frame was written: `bytes` long.
    public mutating func wrote(bytes: Int) {
        guard !inFlight.isEmpty else { return }
        let d = inFlight.removeFirst()
        let bits = Double(bytes) * 8
        let charged = d.key ? min(bits, d.shareBits) : bits
        debtBits = min(Double(max(1, bitsPerSecond)) * Double(bufferUS) / 1e6, max(0, debtBits + charged - d.chargedBits))
        if d.key {
            if let baseLog = d.keyBaseLogBits, d.coded > 0 {
                let each = max(8, bits - key.overheadBits) / Double(d.coded)
                let seen = log(each) + key.slope * Double(d.finalQindex - Self.referenceQindex) - baseLog
                let updated = keyComplexityOffset + 0.35 * (seen - keyComplexityOffset)
                keyComplexityOffset = min(Self.keyComplexityOffsetBound, max(-Self.keyComplexityOffsetBound, updated))
            } else {
                key.learn(bits: bits, coded: d.coded, qindex: d.finalQindex, weight: 0.5)
            }
        } else if d.coded == 0 {
            inter.overheadBits += 0.2 * (bits - inter.overheadBits)
        } else {
            inter.learn(bits: bits, coded: d.coded, qindex: d.qindex, weight: 0.35 * min(1, Double(d.coded) / 32))
        }
    }

    /// The oldest decided picture has no frame: its charge comes back.
    public mutating func failed() {
        guard !inFlight.isEmpty else { return }
        let d = inFlight.removeFirst()
        debtBits = max(0, debtBits - d.chargedBits)
    }

    /// A new stream: nothing in flight (its pictures were written or failed); the models stay.
    public mutating func restart() {
        inFlight = []
        lastInterQindex = nil
    }

    /// A fractional qindex (±∞ where nothing or everything fits) rounded up into lo…hi.
    private func clamp(_ v: Double, _ lo: Int, _ hi: Int) -> Int {
        let top = max(lo, hi)
        guard v.isFinite else { return v > 0 ? top : lo }
        return Int(min(Double(top), max(Double(lo), v.rounded(.up))))
    }
}
