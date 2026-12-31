import Foundation
import Testing
@testable import GlassActGSCVideo

/// Cleaning up after coarse motion while part of the screen keeps moving (DESIGN §4.6).
@Suite struct GSCBusyRefineTests {
    private static let width = 2880, height = 1600 // 45 × 25 = 1,125 tiles
    private static let frameUS: UInt64 = 16_667

    /// Coarse wide motion, then `frames` frames that change `coded` tiles; the slices, by time after
    /// the motion.
    private func slices(coded: Int, frames: Int = 60, tier: Int = 0, capBps: Int = 40_000_000,
                        movingBytes: Int = 1_500) -> (slices: [(us: UInt64, q: Int, sb32: Int)], refines: Int, qs: [Int]) {
        let enc = GSCRegionEncoder(callbackQueue: DispatchQueue(label: "test.gsc4.busy"))
        enc.fixedEffortTier = tier
        enc.setBitrateCap(capBps)
        var t: UInt64 = 1_000_000
        func frame(key: Bool = false, _ coded: Int, bytes: Int) -> (q: Int, refine: Bool, slice: Int) {
            let d = enc.simulateFrameDecisionForTesting(width: Self.width, height: Self.height, forceKey: key,
                                                        coded64: coded, timeUS: t, wroteBytes: bytes)
            return (d.q, d.isRefinePass, d.refineSliceSB32)
        }
        _ = frame(key: true, 1_125, bytes: 200_000)
        var worst = 0
        for _ in 0..<12 {
            t += Self.frameUS
            worst = max(worst, frame(900, bytes: 250_000).q)
        }
        #expect(worst >= GSCBusyRefine.armMinQ, "the motion must be coarse to leave marks")
        let motionEnd = t
        var out: [(us: UInt64, q: Int, sb32: Int)] = []
        var refines = 0
        var qs: [Int] = []
        for _ in 0..<frames {
            t += Self.frameUS
            let d = frame(coded, bytes: movingBytes)
            if d.refine { refines += 1 }
            if d.slice > 0 { out.append((t - motionEnd, d.q, d.slice)) } else { qs.append(d.q) }
        }
        return (out, refines, qs)
    }

    @Test func partOfTheScreenMovingNoLongerHoldsUpTheCleanup() throws {
        let r = slices(coded: 100) // 9 %: more than a whole refine rides on
        let first = try #require(r.slices.first)
        #expect(first.us >= GSCBusyRefine.quietUS && first.us < 700_000, "\(first.us)")
        #expect(r.refines == 0)
        #expect(r.slices.count >= 4)
        for (a, b) in zip(r.slices, r.slices.dropFirst()) { #expect(b.us - a.us >= GSCBusyRefine.sliceIntervalUS) }
        for s in r.slices { #expect(s.q <= GSCBusyRefine.maxQ) }
    }

    @Test func wideMotionSlowGPUsAndSlowLinksGetNoSlices() {
        #expect(slices(coded: 300).slices.isEmpty, "27 % of the screen, such as a video")
        #expect(slices(coded: 100, tier: 2).slices.isEmpty)
        #expect(slices(coded: 100, capBps: 5_000_000).slices.isEmpty)
    }

    @Test func aSlowerLinkGetsSmallerSlices() {
        let fast = GSCBusyRefine.sliceSB32(tier: 0, still: false, linkBps: 100_000_000)
        #expect(GSCBusyRefine.sliceSB32(tier: 0, still: false, linkBps: nil) == fast)
        #expect(GSCBusyRefine.sliceSB32(tier: 0, still: false, linkBps: 12_000_000) < fast / 2)
        #expect(GSCBusyRefine.sliceSB32(tier: 0, still: false, linkBps: 100_000) == 32)
        #expect(GSCBusyRefine.sliceSB32(tier: 1, still: false, linkBps: nil) < fast)
    }

    @Test func littleChangeStillGetsOneWholeRefine() {
        let r = slices(coded: 8)
        #expect(r.refines == 1)
        #expect(r.slices.isEmpty)
    }

    /// The first refine is held coarse by a link that looks slow: one more follows, and only one.
    @Test func aCoarseRefineIsMadeUpForOnce() {
        var busy = GSCBusyRefine()
        busy.noteFullRefine(q: 42, total64: 1_125, timeUS: 1_000_000)
        #expect(busy.followsRefine && busy.isDue(coded64: 0, total64: 1_125, timeUS: 1_180_000))
        busy.noteFullRefine(q: 42, total64: 1_125, timeUS: 1_200_000)
        #expect(!busy.followsRefine && !busy.armed)
        #expect(!busy.isDue(coded64: 0, total64: 1_125, timeUS: 9_000_000))
        busy.noteFullRefine(q: 30, total64: 1_125, timeUS: 2_000_000)
        #expect(!busy.armed)
    }

    @Test func aFinishedSweepRestsAndWideMotionStartsOver() {
        var busy = GSCBusyRefine()
        let total = 1_125
        busy.noteFrame(q: 45, coded64: 900, total64: total, timeUS: 1_000_000)
        #expect(!busy.isDue(coded64: 100, total64: total, timeUS: 1_100_000), "the motion may go on")
        #expect(busy.isDue(coded64: 100, total64: total, timeUS: 1_200_000))
        busy.sliceChosen(timeUS: 1_200_000)
        #expect(busy.sliceRestarts)
        busy.sliceEncoded(sweepOpen: true, timeUS: 1_200_000)
        busy.sliceChosen(timeUS: 1_300_000)
        #expect(!busy.sliceRestarts)
        busy.noteFrame(q: 45, coded64: 900, total64: total, timeUS: 1_320_000)
        #expect(!busy.isDue(coded64: 100, total64: total, timeUS: 1_400_000))
        busy.sliceChosen(timeUS: 1_500_000)
        #expect(busy.sliceRestarts, "the motion may have covered what was fixed")
        busy.sliceEncoded(sweepOpen: false, timeUS: 1_500_000)
        #expect(!busy.armed)
        // The moving part is coarse itself: look again, but not at once.
        busy.noteFrame(q: 45, coded64: 100, total64: total, timeUS: 1_600_000)
        #expect(!busy.isDue(coded64: 100, total64: total, timeUS: 2_000_000))
        #expect(busy.isDue(coded64: 100, total64: total, timeUS: 2_600_000))
    }

    /// Rate control wants coarser than a slice needs: the slice waits, but not for ever.
    @Test func aSliceWaitsForRateControl() {
        var busy = GSCBusyRefine()
        busy.noteFrame(q: 45, coded64: 900, total64: 1_125, timeUS: 1_000_000)
        let taken1 = busy.takesSlice(atQ: 44, inDebt: false, still: false, timeUS: 1_200_000)
        #expect(!taken1)
        let taken2 = busy.takesSlice(atQ: 20, inDebt: true, still: false, timeUS: 1_300_000)
        #expect(!taken2)
        let taken3 = busy.takesSlice(atQ: 20, inDebt: false, still: false, timeUS: 1_300_000)
        #expect(taken3)
        let taken4 = busy.takesSlice(atQ: 44, inDebt: true, still: false, timeUS: 1_700_000)
        #expect(taken4)
    }
}
