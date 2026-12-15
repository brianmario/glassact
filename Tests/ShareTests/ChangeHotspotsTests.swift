import GlassActCore
import GlassActShare
import Testing

/// `ChangeHotspots`: summarizes dirty-rect frequency by tile-aligned box and resets between windows.
@Suite struct ChangeHotspotsTests {
    @Test func noFramesSummary() {
        var hotspots = ChangeHotspots()
        #expect(hotspots.summaryAndReset() == "changes: no frames")
    }

    @Test func allNoDirtyRectsSummaryAndReset() {
        var hotspots = ChangeHotspots()
        hotspots.note(nil, verdict: .noAttachments)
        hotspots.note(nil, verdict: .noAttachments)
        hotspots.note(nil, verdict: .absent)
        let summary = hotspots.summaryAndReset()
        #expect(summary == "changes: no dirty rects (no-attach 2, absent 1)")
        #expect(hotspots.summaryAndReset() == "changes: no frames")
    }

    @Test func emptyRectsWithPartialNoRectFrames() {
        var hotspots = ChangeHotspots()
        hotspots.note([], verdict: .ok)
        hotspots.note(nil, verdict: .emptyList)
        let summary = hotspots.summaryAndReset()
        #expect(summary == "changes: none · no-rect frames: empty-list 1")
    }

    @Test func tileAlignedBoxesTopThreeSortedAndReset() {
        var hotspots = ChangeHotspots()
        // Box A: (0,0)-(10,10) -> tile (0,0), 64x64@0,0 — noted 4 times
        for _ in 0..<4 {
            hotspots.note([DirtyRect(x: 2, y: 3, width: 8, height: 7)], verdict: .ok)
        }
        // Box B: spans tiles (1,0)..(2,0) -> 128x64@64,0 — noted 3 times
        for _ in 0..<3 {
            hotspots.note([DirtyRect(x: 70, y: 10, width: 70, height: 10)], verdict: .ok)
        }
        // Box C: tile (0,2) -> 64x64@0,128 — noted 2 times
        for _ in 0..<2 {
            hotspots.note([DirtyRect(x: 0, y: 128, width: 64, height: 64)], verdict: .ok)
        }
        // Box D: tile (3,3) -> 64x64@192,192 — noted 1 time (dropped outside top 3)
        hotspots.note([DirtyRect(x: 200, y: 200, width: 10, height: 10)], verdict: .ok)
        // Zero-area rect should be ignored in box counts (still counts as non-empty frame if alone)
        hotspots.note([], verdict: .ok)

        let summary = hotspots.summaryAndReset()
        #expect(summary == "changes 10/11 frames: 4× 64×64@0,0 · 3× 128×64@64,0 · 2× 64×64@0,128")
        #expect(hotspots.summaryAndReset() == "changes: no frames")
    }
}
