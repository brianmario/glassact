/// More data for a short wide animation, such as windows leaving for Show Desktop.
///
/// The bitrate aim for motion is what continuous motion may cost, so half a second of it came out
/// coarse on links that had plenty to spare, and what it uncovered showed marks until the cleanup.
/// The first `lengthUS` of wide motion after a rest may spend up to `multiple` times the aim, within
/// `linkSharePercent` of the link; motion that goes on (video, scrolling) is back at the aim after that.
struct GSCMotionBurst {
    static let lengthUS: UInt64 = 600_000
    /// How long nothing wide may have moved for motion to count as new.
    static let restUS: UInt64 = 500_000
    static let gapUS: UInt64 = 40_000
    static let multiple = 3
    static let linkSharePercent = 60
    /// Cleanup after a brief animation starts this soon after its last coarse frame. Slow video has
    /// gaps this long between its frames, so other motion keeps the longer wait.
    static let refineDelayUS: UInt64 = 70_000
    /// Both the extra data and the early cleanup need a link estimate this high (or none, for a link that
    /// never filled). Below it they queue, the estimate drops, and the next animation comes out coarser.
    static let roomyLinkBps = 20_000_000

    private var startUS: UInt64 = 0
    private var lastWideUS: UInt64 = 0

    static func isWide(coded64: Int, total64: Int) -> Bool { coded64 * 8 > total64 }

    mutating func reset() { self = Self() }

    mutating func noteFrame(coded64: Int, total64: Int, timeUS: UInt64) {
        guard Self.isWide(coded64: coded64, total64: total64) else { return }
        if lastWideUS == 0 || timeUS >= lastWideUS &+ Self.restUS { startUS = max(1, timeUS) }
        lastWideUS = max(lastWideUS, timeUS)
    }

    /// Whether the motion now going on (or just over) is a short animation so far.
    func isOn(timeUS: UInt64) -> Bool { startUS != 0 && timeUS <= startUS &+ Self.lengthUS }

    /// Wide motion is going on now: small changes between its frames count, those after it don't (the
    /// cleanup beside what still moves waits for the debt to be paid).
    func isMoving(timeUS: UInt64) -> Bool { lastWideUS != 0 && timeUS <= lastWideUS &+ Self.gapUS }

    /// The last wide motion ended within the burst's length.
    var wasBrief: Bool { startUS != 0 && lastWideUS <= startUS &+ Self.lengthUS }

    func refinesSoon(linkBps: Int?) -> Bool { wasBrief && (linkBps ?? .max) >= Self.roomyLinkBps }

    /// The bitrate to aim at, or nil where the link has nothing to spare beyond `aim`.
    static func bitrate(aim: Int, linkBps: Int?) -> Int? {
        guard (linkBps ?? .max) >= roomyLinkBps else { return nil }
        let most = aim * Self.multiple
        let bits = linkBps.map { min(most, $0 / 100 * Self.linkSharePercent) } ?? most
        return bits > aim ? bits : nil
    }
}
