import Testing
import GlassActCore
import GlassActTransport
import GlassActTestSupport

/// In-session geometry renegotiation (§4.10): a window resize (or pick / fullscreen)
/// reconfigures BOTH engines' canvases on the LIVE connection — no reconnect.
/// The single monotonic `nextFrameSeq` domain, seeded across the host rebuild,
/// is what keeps LWW coherent while the viewer resets `tileSeq` on reconfigure.
/// The bar is the §7 golden: byte-exact at the NEW dimensions after settle.
@Suite struct InSessionResizeTests {
    @Test func resizeSettlesByteExactAtNewDims() {
        var rng = SplitMix64(seed: 42)
        let h = Harness(width: 320, height: 240)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())

        // Grow the "window".
        h.reconfigure(width: 512, height: 384)
        #expect(h.viewer.grid?.width == 512 && h.viewer.grid?.height == 384,
                "viewer canvas must reconfigure to the new dimensions in-session")
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.canvasMatchesFrame(), "byte-exact at the grown size, no reconnect")

        // Shrink it.
        h.reconfigure(width: 192, height: 160)
        #expect(h.viewer.grid?.width == 192 && h.viewer.grid?.height == 160)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.canvasMatchesFrame(), "byte-exact at the shrunk size")
    }

    /// A resize while a video region is live: the video stream spans the engine
    /// swap continuously (the viewer must NOT reset its video deframer), stale
    /// frames drop on the region generation guard, and the lossless repaint
    /// settles byte-exact at the new size.
    @Test func resizeWithVideoRegionSettlesExact() {
        var rng = SplitMix64(seed: 11)
        let h = Harness(width: 512, height: 512, video: true)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        h.run(untilUS: h.now + 400_000)
        for _ in 0..<40 { // churn a large area (36 tiles) → the region stays live
            h.frame.fillRect(x: 64, y: 64, w: 384, h: 384, &rng)
            h.encodeFrame(dirtyRects: [DirtyRect(x: 64, y: 64, width: 384, height: 384)])
            h.run(untilUS: h.now + 20_000)
        }
        #expect(h.host.activeVideoRegionCount == 1, "a region must be live before the resize")

        h.reconfigure(width: 576, height: 576)
        for _ in 0..<40 { // 36 tiles of the new 81: the new engine forms its own region
            h.frame.fillRect(x: 64, y: 64, w: 384, h: 384, &rng)
            h.encodeFrame(dirtyRects: [DirtyRect(x: 64, y: 64, width: 384, height: 384)])
            h.run(untilUS: h.now + 20_000)
        }
        #expect(h.host.stats.videoRegionsFormed >= 1, "video must resume at the new size")
        #expect(h.settle(maxSimMS: 240_000))
        #expect(h.canvasMatchesFrame(), "byte-exact after resizing with video active")
    }

    /// The resize converges exactly even with in-flight old-geometry stragglers
    /// under loss/dup/reorder/jitter — the LWW self-heal that the whole system
    /// rests on, here spanning a mid-session canvas swap. Seeded, zero-tolerance.
    @Test func resizeUnderFaultsSettlesExact() {
        var faults = FaultConfig()
        faults.dropPermille = 50
        faults.dupPermille = 10
        faults.reorderPermille = 100
        faults.latencyMinUS = 20_000
        faults.latencyMaxUS = 80_000
        faults.seed = 7
        var rng = SplitMix64(seed: 99)
        let h = Harness(width: 300, height: 220, faults: faults)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        #expect(h.settle(maxSimMS: 120_000))
        #expect(h.canvasMatchesFrame())

        // Resize mid-flight, then churn so old- and new-geometry datagrams race.
        h.reconfigure(width: 448, height: 320)
        for _ in 0..<12 {
            _ = h.mutateRandomRects(&rng, count: 6)
            h.encodeFrame()
            h.run(untilUS: h.now + 20_000)
        }
        #expect(h.settle(maxSimMS: 240_000))
        #expect(h.canvasMatchesFrame(), "byte-exact after a faulted in-session resize")
    }

    /// Until the host's re-sent tiles land, the resized canvas shows the old
    /// picture scaled to the new size, not black (auto-scale halves the
    /// capture mid-session; on a thin link the re-send takes seconds). The
    /// placeholder is display-only: it still settles byte-exact to the new
    /// frame (black here, so every tile must have been replaced).
    @Test func theResizedCanvasStartsFromTheOldPicture() {
        let h = Harness(width: 512, height: 384)
        for i in stride(from: 0, to: h.frame.bytes.count, by: 4) {
            h.frame.bytes[i] = 0x60; h.frame.bytes[i + 1] = 0x80; h.frame.bytes[i + 2] = 0xA0; h.frame.bytes[i + 3] = 0xFF
        }
        h.encodeFrame()
        #expect(h.settle())
        var seeded: (b: Int, g: Int, r: Int)?
        h.viewer.onGeometryChanged = { [viewer = h.viewer] _, _ in
            seeded = viewer.withCanvas { c in (Int(c[0]), Int(c[1]), Int(c[2])) }
        }
        h.reconfigure(width: 256, height: 192)
        #expect(seeded.map { $0.b == 0x60 && $0.g == 0x80 && $0.r == 0xA0 } == true,
                "the old picture, scaled: \(String(describing: seeded))")
        #expect(h.settle())
        #expect(h.canvasMatchesFrame(), "the placeholder never survives the re-send")
    }

    /// The same with video showing: a session that just connected shows the
    /// pinned region's video while the canvas under it may still be black, so
    /// the placeholder is what was on screen, video included.
    /// A resize keeps what the session learned of the link (#165). The re-HELLO's round
    /// trip waits on the Viewer rebuilding its canvas (205 ms live, on a LAN at ~10 ms):
    /// seeded from it, SRTT took ~20 s to decay and the tile governor started over at a
    /// rate set by it (2.0 → 0.2 MB/s), so the resize's repaint took ~10 s.
    @Test func aResizeKeepsTheLinksReadings() {
        var rng = SplitMix64(seed: 165)
        var faults = FaultConfig.none
        (faults.latencyMinUS, faults.latencyMaxUS) = (5_000, 5_000)  // ~10 ms round trips
        let h = Harness(width: 640, height: 384, faults: faults)
        for _ in 0..<20 {
            h.frame.fillRandom(&rng)
            h.encodeFrame()
            h.run(untilUS: h.now + 100_000)
        }
        #expect(h.settle())
        let srtt = h.host.srttUS, rate = h.host.stats.governorRate
        #expect(srtt > 0 && srtt < 150_000 && rate > 0, "setup: srtt \(srtt) µs, rate \(rate) B/s")

        h.reconfigure(width: 512, height: 384, viewerBusyUS: 200_000)
        h.frame.fillRandom(&rng)
        h.encodeFrame()  // (the governor's rate as the first tick at the new size reads it)
        #expect(h.viewer.grid?.width == 512, "the resize went through")
        // (a PING answered late during the rebuild may move SRTT an eighth of the way)
        #expect(h.host.srttUS < srtt + 60_000, "SRTT \(h.host.srttUS) µs, from \(srtt) before the resize")
        #expect(h.host.stats.governorRate >= rate * 9 / 10,
                "the governor kept its rate: \(h.host.stats.governorRate) B/s, from \(rate)")
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())
    }

    @Test func thePlaceholderIncludesTheVideoThatWasShowing() {
        let h = Harness(width: 512, height: 384, video: true)
        for i in stride(from: 0, to: h.frame.bytes.count, by: 4) {
            h.frame.bytes[i] = 0x60; h.frame.bytes[i + 1] = 0x80; h.frame.bytes[i + 2] = 0xA0; h.frame.bytes[i + 3] = 0xFF
        }
        h.encodeFrame() // pinned cold start: the region's first frame carries the picture
        h.run(untilUS: h.now + 100_000)
        #expect(h.viewer.tileShowsVideo(0), "setup: tile 0 shows video")
        let canvasUnder = h.viewer.withCanvas { Int($0[0]) }
        var seeded: (b: Int, g: Int, r: Int)?
        h.viewer.onGeometryChanged = { [viewer = h.viewer] _, _ in
            seeded = viewer.withCanvas { c in (Int(c[0]), Int(c[1]), Int(c[2])) }
        }
        h.reconfigure(width: 256, height: 192)
        #expect(seeded.map { $0.b == 0x60 && $0.g == 0x80 && $0.r == 0xA0 } == true,
                "what was on screen, scaled (canvas under the video: \(String(describing: canvasUnder))): \(String(describing: seeded))")
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())
    }

    /// An in-session rebuild at the *same* pixel dimensions (e.g. picking a
    /// fullscreen/display-sized window after unlocking, or switching between two
    /// identical displays) must still reconfigure, fire `onGeometryChanged`,
    /// reset `hasCurrentPicture` until real frames of the new target land (so no
    /// stale Lock Screen frame flashes), and settle byte-exact.
    @Test func sameDimensionReconfigureFiresGeometryChangedAndResetsCurrentPicture() {
        var rng = SplitMix64(seed: 77)
        let h = Harness(width: 320, height: 240)
        #expect(!h.viewer.hasCurrentPicture)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.viewer.hasCurrentPicture)
        let initialFirstContent = h.viewer.milestones.firstContentUS
        #expect(initialFirstContent > 0)

        var geometryEvents: [(Int, Int)] = []
        var pictureDuringCallback: Bool?
        h.viewer.onGeometryChanged = { [viewer = h.viewer] w, h in
            geometryEvents.append((w, h))
            pictureDuringCallback = viewer.hasCurrentPicture
        }

        h.reconfigure(width: 320, height: 240)
        #expect(geometryEvents.count == 1 && geometryEvents[0] == (320, 240))
        #expect(pictureDuringCallback == false, "hasCurrentPicture resets on reconfigure until fresh content lands")
        #expect(!h.viewer.hasCurrentPicture, "still false before the new engine sends any frame")
        #expect(h.viewer.milestones.firstContentUS == initialFirstContent,
                "session-wide connect milestone stays intact across reconfigure")

        h.frame.fillRandom(&rng)
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.viewer.hasCurrentPicture, "becomes true once the new target's picture arrives")
        #expect(h.canvasMatchesFrame(), "byte-exact at the same dimensions after target switch")
    }
}
