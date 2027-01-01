import Foundation
import Testing
@testable import GlassActGSCVideo

/// More data for short wide animations on links with room to spare (DESIGN §4.6).
@Suite struct GSCMotionBurstTests {
    private static let total = 1_125 // 2880×1600

    /// A keyframe, a rest, then wide motion for `ms` at 60 Hz: each frame's quantizer, and whether the
    /// engine may refine soon after the last.
    private func motion(ms: Int, capBps: Int, tier: Int = 0, smooth: Bool = false) -> (qs: [Int], refinesSoon: Bool) {
        let enc = GSCRegionEncoder(callbackQueue: DispatchQueue(label: "test.gsc4.burst"))
        enc.fixedEffortTier = tier
        enc.setSmoothMotion(smooth)
        enc.setBitrateCap(capBps)
        func q(key: Bool = false, _ coded: Int, _ timeUS: UInt64, bytes: Int) -> Int {
            enc.simulateFrameDecisionForTesting(width: 2_880, height: 1_600, forceKey: key, coded64: coded,
                                                timeUS: timeUS, wroteBytes: bytes).q
        }
        _ = q(key: true, Self.total, 1_000_000, bytes: 200_000)
        var qs: [Int] = []
        for n in 0..<(ms * 60 / 1_000) {
            qs.append(q(900, 3_000_000 + UInt64(n) * 16_667, bytes: 150_000))
        }
        return (qs, enc.refinesSoonAfterMotion)
    }

    private func mean(_ q: some Collection<Int>) -> Double { Double(q.reduce(0, +)) / Double(max(1, q.count)) }

    @Test func aShortAnimationIsFinerWhereTheLinkHasRoom() {
        let roomy = motion(ms: 500, capBps: 60_000_000)
        let smooth = motion(ms: 500, capBps: 60_000_000, smooth: true)
        #expect(mean(roomy.qs) + 3 < mean(smooth.qs), "\(roomy.qs) against \(smooth.qs)")
        #expect(roomy.refinesSoon && !smooth.refinesSoon)
        #expect(!motion(ms: 500, capBps: 60_000_000, tier: 2).refinesSoon)
    }

    @Test func longMotionIsBackAtTheAim() {
        let r = motion(ms: 2_000, capBps: 60_000_000)
        #expect(mean(r.qs.suffix(30)) > mean(r.qs.prefix(30)))
        #expect(!r.refinesSoon, "slow video has gaps between its frames")
    }

    @Test func aSlowLinkIsLeftAlone() {
        #expect(!motion(ms: 500, capBps: 12_000_000).refinesSoon)
        #expect(GSCMotionBurst.bitrate(aim: 5_000_000, linkBps: GSCMotionBurst.roomyLinkBps - 1) == nil)
        #expect(GSCMotionBurst.bitrate(aim: 5_000_000, linkBps: 20_000_000) == 12_000_000)
        #expect(GSCMotionBurst.bitrate(aim: 5_000_000, linkBps: 100_000_000) == 15_000_000)
        #expect(GSCMotionBurst.bitrate(aim: 5_000_000, linkBps: nil) == 15_000_000)
        #expect(GSCMotionBurst.bitrate(aim: 20_000_000, linkBps: 30_000_000) == nil, "nothing to spare")
    }

    @Test func onlyWideMotionAfterARestStartsABurst() {
        var b = GSCMotionBurst()
        #expect(!b.isOn(timeUS: 1_000_000) && !b.wasBrief)
        b.noteFrame(coded64: 100, total64: Self.total, timeUS: 1_000_000)
        #expect(!b.isOn(timeUS: 1_000_000), "9 % of the screen")
        b.noteFrame(coded64: 900, total64: Self.total, timeUS: 2_000_000)
        #expect(b.isOn(timeUS: 2_600_000) && !b.isOn(timeUS: 2_600_001) && b.wasBrief)
        for t in stride(from: UInt64(2_100_000), through: 5_000_000, by: 100_000) {
            b.noteFrame(coded64: 900, total64: Self.total, timeUS: t)
        }
        #expect(!b.isOn(timeUS: 5_000_000) && !b.wasBrief)
        b.noteFrame(coded64: 900, total64: Self.total, timeUS: 5_499_999)
        #expect(!b.isOn(timeUS: 5_499_999), "no rest yet")
        b.noteFrame(coded64: 900, total64: Self.total, timeUS: 6_000_000)
        #expect(b.isOn(timeUS: 6_000_000) && b.wasBrief)
    }
}
