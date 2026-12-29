/// When a Prefer Smooth Motion region codes in fast HEVC instead of `GSC4`, by what is on screen (§4.6).
///
/// `GSC4` shows light changes and short bursts sooner; fast HEVC, whose frames all take about the same,
/// shows dense motion sooner. The way there is what `GSC4`'s frames cost (`VideoRegionEncoder.recentFrameUS`)
/// against how often the screen really changes: a page of photos costs as much a frame as maps, but at 20
/// frames a second `GSC4` keeps up with it. The way back can't be that, since `GSC4` isn't running: it waits
/// for the screen to calm down, when the new stream's sync frame isn't in the way of motion and `GSC4` can
/// sharpen the picture, which fast HEVC doesn't. BENCHMARKS "Codec by content" has the traces behind the
/// numbers.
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

    /// Motion this recent is going on now. The encoder's cost outlives the motion it was about: it
    /// only changes with the next frame.
    static let movingUS: UInt64 = 250_000

    /// `GSC4` can't keep up: a second's captures would take it this much encoding.
    static let overloadUS = 1_100_000
    /// Or it keeps up, but each frame takes longer than fast HEVC's (about 26 ms at 5K), at a film's rate or more.
    static let slowFrameUS = 26_000
    static let slowFrameCaptures = 20
    /// `GSC4`'s own send ceiling, 40 Mbit/s: a video rate that has backed off from it, or a capacity read below
    /// it, stays on `GSC4` (HEVC's dense 5K60 is about 35). A slower link whose rate hasn't backed off yet still
    /// passes.
    static let minLinkBytesPerSecond = 5_000_000
    /// HEVC's frame-QP ceiling here. At 34 dense motion took up to twice `GSC4`'s bytes and at 38 it lost frames on
    /// 30-60 Mbit/s links; at 42 it is still sharper than `GSC4`.
    static let maxFrameQP = 42
    /// Either has to last this long.
    static let holdUS: UInt64 = 500_000

    /// The region is on HEVC because of its content.
    private(set) var onHEVC = false
    private(set) var stayUS = ContentCodecPolicy.minStayUS
    private var enteredUS: UInt64 = 0, lastMotionUS: UInt64 = 0, leftUS: UInt64?
    private var slowSinceUS: UInt64?
    /// When the last captures with a change came (a ring; 128 is over a second at 120 Hz).
    private var captures = [UInt64](repeating: 0, count: 128)
    private var captureCount = 0

    mutating func enter(nowUS: UInt64) {
        let quick = leftUS.map { nowUS < $0 + Self.quickReturnUS } ?? false
        stayUS = quick ? min(Self.maxStayUS, 2 * stayUS) : Self.minStayUS
        (onHEVC, enteredUS, lastMotionUS, slowSinceUS) = (true, nowUS, nowUS, nil)
    }

    /// A capture changed this share of the region's 64x64s, whether or not its frame was sent.
    mutating func noteCapture(changedShare: Double, nowUS: UInt64) {
        captures[captureCount % captures.count] = nowUS
        captureCount += 1
        if changedShare > Self.busyShare { lastMotionUS = max(lastMotionUS, nowUS) }
    }

    /// Captures with a change in the last second, sent or not.
    func recentCaptures(nowUS: UInt64) -> Int {
        captures.reduce(0) { $0 + ($1 != 0 && $1 + 1_000_000 > nowUS ? 1 : 0) }
    }

    /// Whether the motion on screen has been HEVC's for `holdUS`, `GSC4`'s frames taking `frameUS`. Asked every tick.
    mutating func wantsHEVC(frameUS: Int, nowUS: UInt64) -> Bool {
        let rate = recentCaptures(nowUS: nowUS)
        guard isMoving(nowUS: nowUS),
              frameUS * rate > Self.overloadUS || (frameUS > Self.slowFrameUS && rate >= Self.slowFrameCaptures)
        else {
            slowSinceUS = nil
            return false
        }
        let since = slowSinceUS ?? nowUS
        slowSinceUS = since
        return nowUS >= since + Self.holdUS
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
