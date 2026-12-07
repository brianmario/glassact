import Foundation
import Testing
import GlassActWire
import GlassActCore
import GlassActTransport
import GlassActTestSupport

/// Stranded tiles: states where the host believes the viewer is
/// wrong (or right) and nothing ever re-sends the tile. `Harness.settle()`
/// full-scans every tick, which re-volunteers every tile and so masks all
/// of these — each test here drives explicit dirty rects, the way live SCK
/// capture does, and only checks convergence after the capture goes quiet.
@Suite struct StrandedTileTests {
    /// Ticks with dirty rects confined to `busy` (content animating
    /// elsewhere), then quiet ticks that report no dirty rects at all.
    private func driveBusyThenQuiet(_ h: Harness, _ rng: inout SplitMix64,
                                    busy: DirtyRect, busyMS: Int, quietMS: Int) {
        var elapsed = 0
        while elapsed < busyMS {
            h.frame.fillRect(x: busy.x, y: busy.y, w: busy.width, h: busy.height, &rng)
            h.encodeFrame(dirtyRects: [busy])
            h.run(untilUS: h.now + 16_000)
            elapsed += 16
        }
        elapsed = 0
        while elapsed < quietMS {
            h.encodeFrame(dirtyRects: [])
            h.run(untilUS: h.now + 16_000)
            elapsed += 16
        }
    }

    /// DELTA_NACK repair must schedule the tile, not just forget its ACKed
    /// hash: dirty rects never report a tile whose pixels did not change,
    /// so a cold-but-unscheduled tile stays wrong on the viewer forever.
    @Test func deltaNackRepairResendsOnStaticScreen() {
        var rng = SplitMix64(seed: 2102)
        let h = Harness(width: 320, height: 240)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())

        // The viewer failed to apply tile 0 (e.g. a DELTA whose base it no
        // longer had) and NACKed it: its canvas there is garbage.
        let tile = 0
        _ = h.viewer.withCanvas { canvas in
            UnsafeMutableRawPointer(mutating: canvas.baseAddress!)
                .initializeMemory(as: UInt8.self, repeating: 0xA5, count: 64 * 4)
        }
        #expect(canvasTile(h.viewer, tile) != h.frame.tightTile(tile))
        let nack = ControlMessage.deltaNack(frameSeq: h.host.currentFrameSeq &- 1,
                                            tiles: [UInt16(tile)])
        h.host.handleControl(Data(nack.encoded()), nowUS: h.now)

        // Content animates far from tile 0, then the capture goes quiet.
        driveBusyThenQuiet(h, &rng, busy: DirtyRect(x: 256, y: 192, width: 48, height: 40),
                           busyMS: 500, quietMS: 500)
        #expect(canvasTile(h.viewer, tile) == h.frame.tightTile(tile),
                "NACKed tile must be re-sent without any dirty rect covering it")
    }

    /// A WARM tile (previously ACKed) that changed once and lost the
    /// governor's budget must still ship later, even while dirty rects keep
    /// reporting activity only elsewhere.
    @Test(.tags(.slow), .notInFastLane) func governorDeferredWarmTilesAreNotStranded() {
        var rng = SplitMix64(seed: 2103)
        let h = Harness(width: 2560, height: 2560) // full-frame change ≫ burst bucket
        h.encodeFrame() // flat frame: a cheap cold start, every tile warm after
        #expect(h.settle(maxSimMS: 120_000))
        h.run(untilUS: h.now + 7_000_000) // refill the bucket to its cap

        // One full-frame change, reported once: every tile is warm and
        // qualifies; ~26 MB of RAW-ish records against a 16 MB bucket, so
        // ~10 MB is deferred — which drains at the base rate in ~4 s.
        let deferredBefore = h.host.stats.governorDeferredTiles
        h.frame.fillRandom(&rng)
        h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: 2560, height: 2560)])
        #expect(h.host.stats.governorDeferredTiles > deferredBefore,
                "the change must exceed the bucket for this test to mean anything")

        driveBusyThenQuiet(h, &rng, busy: DirtyRect(x: 0, y: 0, width: 32, height: 32),
                           busyMS: 8_000, quietMS: 1_000)
        #expect(h.canvasMatchesFrame(),
                "deferred warm tiles must re-volunteer without new dirty rects")
    }

    /// Post-dissolve static drain (`dirtyRects: []` at 30 Hz, matching
    /// `HostController.drainPendingWhileStatic`): draining a large cold
    /// repaint backlog on a slow-started governor must not pin `encodeDuty`
    /// above `SendGovernor.dutyGrowthCeiling` (preventing rate recovery), must
    /// not falsely re-form video from its own cold repaint, and must converge
    /// byte-exact without any new dirty rects.
    @Test func staticPostDissolveDrainRecoversRateWithoutReformingVideo() {
        var faults = FaultConfig()
        faults.latencyMinUS = 4_000
        faults.latencyMaxUS = 6_000
        faults.seed = 42
        let h = Harness(width: 2560, height: 1600, faults: faults, video: true, // 40×25 = 1,000 tiles
                        encodeTimer: { DispatchTime.now().uptimeNanoseconds / 1000 })

        // Desktop-like patterned frame: LZ4-compressible so MockVideoEncoder's
        // keyframe fits under VideoMessage.maxBody, yet rich enough across all
        // 1,000 tiles that the post-dissolve repaint spans many governed ticks.
        h.frame.bytes.withUnsafeMutableBytes { raw in
            let px = raw.bindMemory(to: UInt32.self)
            for y in 0..<1600 {
                let band = UInt32((y / 8) & 0xFF)
                for x in 0..<2560 {
                    let col = UInt32(((x / 4) &+ (y & 7) &* 13) & 0xFF)
                    px[y * 2560 + x] = 0xFF00_0000 | (band << 16) | (col << 8) | ((band ^ col) & 0xFF)
                }
            }
        }

        // Cold start forms the video region on tick 1.
        h.encodeFrame()
        h.run(untilUS: h.now + 50_000)
        #expect(h.host.activeVideoRegionCount == 1)
        let formedAfterColdStart = h.host.stats.videoRegionsFormed

        // Go quiet past videoQuietUSLimit (2.1 s) until the video region
        // dissolves and queues all 1,000 cold tiles.
        h.run(untilUS: h.now + 2_500_000)
        #expect(h.host.activeVideoRegionCount == 0, "region must dissolve after quiescence")
        #expect(h.host.pendingRepaintTiles == 1000, "all cold tiles must be queued for repaint")
        let pendingBefore = h.host.hasPendingWork
        #expect(pendingBefore)

        // Drive synthetic 33 ms static drain ticks (`dirtyRects: []`) while the
        // governor starts from its default slow-start rate. Rate must grow (not
        // deadlock on high encodeDuty), video must NOT re-form, and the canvas
        // must converge byte-exact.
        let initialRate = h.host.stats.governorRate
        var peakRate = initialRate
        var maxDutyDuringDrain = 0
        for _ in 0..<200 {
            h.encodeFrame(dirtyRects: [])
            peakRate = max(peakRate, h.host.stats.governorRate)
            maxDutyDuringDrain = max(maxDutyDuringDrain, h.host.stats.encodeDutyPercent)
            h.run(untilUS: h.now + 33_000)
            if !h.host.hasPendingWork && h.link.pendingDatagramCount == 0 { break }
        }
        #expect(h.host.stats.videoRegionsFormed == formedAfterColdStart,
                "dissolve repaint on a static screen must never re-form a video region")
        #expect(h.host.pendingRepaintTiles == 0, "static drain must empty pendingRepaint")
        let pendingAfter = h.host.hasPendingWork
        #expect(!pendingAfter, "hasPendingWork must clear once converged")
        #expect(peakRate > initialRate,
                "governor rate must grow during clean static drain (initial \(initialRate), peak \(peakRate), maxDuty \(maxDutyDuringDrain)%)")
        let exact = h.canvasMatchesFrame()
        #expect(exact, "viewer canvas must converge byte-exact using only dirtyRects: [] static ticks")
    }
}
