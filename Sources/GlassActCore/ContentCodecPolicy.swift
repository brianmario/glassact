/// When a Prefer Smooth Motion region codes in fast HEVC instead of `GSC4`, by what is on screen (§4.6).
///
/// `GSC4` shows light changes and short bursts sooner; fast HEVC shows dense motion sooner, once `GSC4`
/// can't keep up with it. The way there is the encoder's own report (`VideoRegionEncoder.staysBehind`).
/// The way back can't be, since `GSC4` isn't running: it waits for the screen to calm down, when the
/// new stream's sync frame isn't in the way of motion and `GSC4` can sharpen the picture, which fast HEVC
/// doesn't. BENCHMARKS "Codec by content" has the traces behind the numbers.
///
/// Plain value type, on the engine's clock.
struct ContentCodecPolicy {
    /// A frame that changes more of the region's 64x64s than this is motion.
    static let busyShare = 0.2
    /// This long without motion is calm. Maps being panned rests for 0.5-0.7 s between moves.
    static let calmUS: UInt64 = 1_000_000
    /// The shortest stay on HEVC, doubled up to `maxStayUS` each time the region returns to it within
    /// `quickReturnUS` of leaving.
    static let minStayUS: UInt64 = 1_000_000
    static let maxStayUS: UInt64 = 8_000_000
    static let quickReturnUS: UInt64 = 5_000_000

    /// Motion this recent is going on now. The encoder's report outlives the motion it was about: it
    /// only falls with the next frame.
    static let movingUS: UInt64 = 250_000

    /// The region is on HEVC because of its content.
    private(set) var onHEVC = false
    private(set) var stayUS = ContentCodecPolicy.minStayUS
    private var enteredUS: UInt64 = 0, lastMotionUS: UInt64 = 0, leftUS: UInt64?

    mutating func enter(nowUS: UInt64) {
        let quick = leftUS.map { nowUS < $0 + Self.quickReturnUS } ?? false
        stayUS = quick ? min(Self.maxStayUS, 2 * stayUS) : Self.minStayUS
        (onHEVC, enteredUS, lastMotionUS) = (true, nowUS, nowUS)
    }

    /// A capture changed this share of the region's 64x64s, whether or not its frame was sent.
    mutating func noteCapture(changedShare: Double, nowUS: UInt64) {
        if changedShare > Self.busyShare { lastMotionUS = max(lastMotionUS, nowUS) }
    }

    func isMoving(nowUS: UInt64) -> Bool {
        lastMotionUS != 0 && nowUS < lastMotionUS + Self.movingUS
    }

    func isCalm(nowUS: UInt64) -> Bool {
        onHEVC && nowUS >= lastMotionUS + Self.calmUS && nowUS >= enteredUS + stayUS
    }

    mutating func leave(nowUS: UInt64) {
        (onHEVC, leftUS) = (false, nowUS)
    }
}
