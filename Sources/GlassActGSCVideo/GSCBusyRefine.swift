/// When to clean up after coarse motion while something else on the screen keeps moving.
///
/// The one-shot refine waits for a nearly still screen and the lossless settle for a completely
/// still one, so with a video or a busy sidebar on the screen, smears and stray window edges on
/// the still part of it stayed for as long as that played. A sweep fixes them a small slice at a
/// time, on frames the moving part is sent with anyway: one pass down the screen, waking still
/// blocks that are far from their source. The encoder keeps the sweep's place
/// (`ggsc_metal_encoder_set_refine_wake_budget`).
struct GSCBusyRefine {
    /// Coarse enough to leave such marks: a frame at this quantizer or above arms a sweep.
    static let armMinQ = 30
    static let maxQ = 35
    /// How long the wide motion must be over.
    static let quietUS: UInt64 = 150_000
    static let sliceIntervalUS: UInt64 = 50_000
    static let fullSliceLinkBps = 30_000_000
    private static let waitStepUS: UInt64 = 16_000
    /// The moving part shares its frame's quantizer with the slice, so a slice waits while rate
    /// control wants coarser than it needs, or still has more than 1/`debtShare` of its buffer to pay
    /// off (the moving part would pay for the slice in its next frames); after this long it goes anyway.
    static let debtShare = 8
    static let longestWaitUS: UInt64 = 500_000
    /// The moving part may itself leave marks as it goes, so look again, ever less often while it
    /// keeps moving the same way.
    static let firstPauseUS: UInt64 = 1_000_000
    static let longestPauseUS: UInt64 = 8_000_000

    private(set) var armed = false
    /// The last whole-screen refine was itself coarse (a slow link), so the sweep is owed even if
    /// nothing moves again.
    private(set) var followsRefine = false
    private var sweeping = false
    private var peakQ = 0
    /// The most blocks a coarse frame changed since the last sweep began.
    private var peakCoded64 = 0
    private var lastWideUS: UInt64 = 0
    private var nextSliceUS: UInt64 = 0
    private var lastSweepUS: UInt64 = 0
    private var pauseUS = Self.firstPauseUS
    private var waitingSinceUS: UInt64 = 0
    /// The slice just chosen begins a new sweep, at the top of the screen.
    private(set) var sliceRestarts = false

    /// Above this share of the screen the frame is wide motion, and no slice goes with it.
    static func wideCoded64(total: Int) -> Int { max(1, total / 4) }

    /// A frame changing no more than this leaves too little behind to look for.
    static func smallCoded64(total: Int) -> Int { max(1, total / 24) }

    /// `32×32` blocks a slice may wake: fewer on a slower link, where each is a longer burst ahead of
    /// the moving part, and 0 where the GPU can't spare the time beside live motion.
    static func sliceSB32(tier: Int, still: Bool, linkBps: Int?) -> Int {
        let most = still || tier <= 0 ? 256 : tier == 1 ? 96 : 0
        guard most > 0, let linkBps, linkBps < Self.fullSliceLinkBps else { return most }
        return min(most, max(32, 256 * linkBps / Self.fullSliceLinkBps))
    }

    mutating func reset() { self = Self() }

    /// A frame that isn't a slice was given quantizer `q`.
    mutating func noteFrame(q: Int, coded64: Int, total64: Int, timeUS: UInt64) {
        let wide = coded64 > Self.wideCoded64(total: total64)
        if wide {
            lastWideUS = timeUS
            // What a sweep already fixed may be covered again: start over.
            sweeping = false
            followsRefine = false
        }
        guard q >= Self.armMinQ, coded64 > Self.smallCoded64(total: total64) else { return }
        if wide {
            nextSliceUS = 0
            pauseUS = Self.firstPauseUS
        }
        armed = true
        peakQ = max(peakQ, q)
        peakCoded64 = max(peakCoded64, coded64)
    }

    /// The whole screen was just refined at `q`: done, or if that was coarse too, sweep it next.
    /// (Once: a refine that made up for a coarse one is the last.)
    mutating func noteFullRefine(q: Int, total64: Int, timeUS: UInt64) {
        let isSecond = followsRefine
        reset()
        guard q > Self.maxQ, !isSecond else { return }
        armed = true
        followsRefine = true
        peakQ = q
        peakCoded64 = total64
        nextSliceUS = timeUS &+ Self.sliceIntervalUS
    }

    func isDue(coded64: Int, total64: Int, timeUS: UInt64) -> Bool {
        guard armed, coded64 > 0 || followsRefine, coded64 <= Self.wideCoded64(total: total64),
              lastWideUS == 0 || timeUS >= lastWideUS &+ Self.quietUS else { return false }
        if timeUS >= nextSliceUS { return true }
        // Between sweeps: whatever moved has mostly stopped, so what it left is worth a look now.
        return !sweeping && coded64 * 2 <= peakCoded64 && timeUS >= lastSweepUS &+ Self.firstPauseUS
    }

    /// The quantizer ceiling for a slice: finer than what left the marks.
    var sliceMaxQ: Int { min(Self.maxQ, peakQ - 5) }

    /// Whether a slice goes with a frame rate control gives quantizer `q`.
    mutating func takesSlice(atQ q: Int, inDebt: Bool, still: Bool, timeUS: UInt64) -> Bool {
        if still || (q <= sliceMaxQ && !inDebt) { return true }
        if waitingSinceUS == 0 { waitingSinceUS = max(1, timeUS) }
        if timeUS >= waitingSinceUS &+ Self.longestWaitUS { return true }
        nextSliceUS = timeUS &+ Self.waitStepUS
        return false
    }

    mutating func sliceChosen(timeUS: UInt64) {
        waitingSinceUS = 0
        sliceRestarts = !sweeping
        if !sweeping {
            sweeping = true
            peakCoded64 = 0
        }
        nextSliceUS = timeUS &+ Self.sliceIntervalUS
    }

    /// The encoder's word on whether the sweep has more to look at.
    mutating func sliceEncoded(sweepOpen: Bool, timeUS: UInt64) {
        guard sweeping, !sweepOpen else { return }
        sweeping = false
        lastSweepUS = timeUS
        nextSliceUS = timeUS &+ pauseUS
        pauseUS = min(Self.longestPauseUS, pauseUS * 2)
        // (armed again by the next coarse frame, if one comes)
        armed = false
        followsRefine = false
        peakQ = 0
    }
}
