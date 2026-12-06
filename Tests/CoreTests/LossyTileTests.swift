import Foundation
import Testing
@testable import GlassActCore
import GlassActTestSupport
import GlassActTransport
import GlassActWire

/// Lossy-first churning tiles + lossless settle when no video region can form (#121):
/// - One-shot edits stay lossless (no double payment).
/// - Repeatedly churning tiles ship transient lossy VP8 (`Opcode.webp`) when smaller than LZ4.
/// - Once still for `lossySettleStillUS`, they settle back to exact lossless (INV-8),
///   even with explicit dirty rects that never touch those tiles again (stranded-tile gate).
/// - Old Viewers / lossless-only headless agents without `WireCaps.lossyTiles` never get `0x0C`.
/// - Sessions whose video encoders stall fall through cleanly to lossy-first + lossless settle.
@Suite struct LossyTileTests {
    /// Paints a photographic-style gradient + smooth texture into a rect so fast lossy VP8
    /// handily beats LZ4 (unlike flat fills where LZ4 already wins lossless).
    private static func paintPhotoRect(_ frame: inout TestFrame, x: Int, y: Int, w: Int, h: Int, phase: Int) {
        for row in y..<min(y + h, frame.height) {
            for col in x..<min(x + w, frame.width) {
                let o = (row * frame.width + col) * 4
                let a = (col &* 5 &+ row &* 3 &+ phase &* 17) & 0xFF
                let b = (col &* 3 &+ row &* 7 &+ phase &* 29) & 0xFF
                let c = ((col ^ row) &+ phase &* 13) & 0xFF
                frame.bytes[o] = UInt8(a)
                frame.bytes[o + 1] = UInt8(b)
                frame.bytes[o + 2] = UInt8(c)
                frame.bytes[o + 3] = 255
            }
        }
    }

    @Test func oneShotEditStaysLossless() {
        let h = Harness(width: 256, height: 256, video: false, fastLink: true)
        h.host.coldStartKeyframes = false
        Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 256, h: 256, phase: 1)
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.host.stats.lossyTilesSent == 0)

        // Single edit to tile 0: must ship lossless (no double payment).
        Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 64, h: 64, phase: 2)
        h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: 64, height: 64)])
        h.run(untilUS: h.now + 50_000)
        #expect(h.host.stats.lossyTilesSent == 0, "a single edit must not pay lossy + lossless")
        #expect(h.viewer.stats.lossyTilesApplied == 0)
        #expect(h.host.pendingLossyTiles == 0)
        #expect(h.canvasMatchesFrame())
    }

    /// Small-area churn (typing, streamed terminal output, spinners: < `lossyChurnMinTiles` = 32)
    /// must stay 100 % lossless so we never pay lossy + lossless on text.
    @Test func smallAreaChurnStaysLossless() {
        let h = Harness(width: 256, height: 256, video: false, fastLink: true)
        h.host.coldStartKeyframes = false
        Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 256, h: 256, phase: 0)
        h.encodeFrame()
        #expect(h.settle())

        let smallRect = DirtyRect(x: 0, y: 0, width: 128, height: 128) // 4 tiles < 32
        for step in 1...8 {
            Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 128, h: 128, phase: step)
            h.encodeFrame(dirtyRects: [smallRect])
            h.run(untilUS: h.now + 16_000)
        }
        #expect(h.host.stats.lossyTilesSent == 0, "small-area churn (< 32 tiles) must stay lossless")
        #expect(h.host.pendingLossyTiles == 0)
        #expect(h.canvasMatchesFrame())
    }

    /// Stranded-tile gate (#121): drive EXPLICIT dirty rects (never `Harness.settle()`),
    /// churn a ≥ 32-tile region so it ships lossy VP8, keep unrelated activity going elsewhere,
    /// then go completely quiet with empty dirty rects. Every lossy tile must settle
    /// byte-exact once `lossySettleStillUS` elapses without any dirty rect re-touching it.
    @Test func churningTilesGoLossyAndSettleExactWithExplicitDirtyRects() {
        var rng = SplitMix64(seed: 121_01)
        let h = Harness(width: 640, height: 384, video: false, fastLink: true) // 10×6 = 60 tiles
        h.host.coldStartKeyframes = false
        h.host.lossySettleStillUS = 300_000 // 300 ms for a crisp test

        // Cold start + settle exact.
        Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 640, h: 384, phase: 0)
        h.encodeFrame()
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())
        #expect(h.host.lossyTilesNegotiated)

        // Churn 40 tiles in (0, 0, 512, 320) across 6 frames (16 ms apart).
        let churnRect = DirtyRect(x: 0, y: 0, width: 512, height: 320)
        for step in 1...6 {
            Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 512, h: 320, phase: step)
            h.encodeFrame(dirtyRects: [churnRect])
            h.run(untilUS: h.now + 16_000)
        }
        #expect(h.host.stats.lossyTilesSent >= 32, "churning photographic tiles must ship lossy VP8")
        #expect(h.viewer.stats.lossyTilesApplied >= 32, "viewer must decode and apply Opcode.webp")
        #expect(h.host.pendingLossyTiles > 0, "lossy tiles must be tracked as owing a lossless settle")

        // Now STOP touching `churnRect` completely! Only mutate a distant tile for 500 ms
        // (> lossySettleStillUS = 300 ms), then send quiet ticks with empty dirty rects.
        let farRect = DirtyRect(x: 576, y: 320, width: 64, height: 64)
        var elapsed = 0
        while elapsed < 500 {
            h.frame.fillRect(x: farRect.x, y: farRect.y, w: farRect.width, h: farRect.height, &rng)
            h.encodeFrame(dirtyRects: [farRect])
            h.run(untilUS: h.now + 16_000)
            elapsed += 16
        }
        // Quiet ticks with NO dirty rects at all — `farRect` also finishes settling.
        elapsed = 0
        while elapsed < 500 {
            h.encodeFrame(dirtyRects: [])
            h.run(untilUS: h.now + 16_000)
            elapsed += 16
        }

        #expect(h.host.pendingLossyTiles == 0, "all lossy tiles must have settled to exact lossless")
        #expect(h.canvasMatchesFrame(),
                "INV-8: lossy tiles must settle byte-exact without any dirty rect re-covering them")
    }

    /// Captures may stop completely while lossy tiles wait out their stillness timer:
    /// `HostEngine.tick(nowUS:)` alone must promote them into `pendingRepaintTiles`
    /// so the Host app's static drain (`drainPendingWhileStatic`) wakes and settles them.
    @Test func tickAlonePromotesSettledLossyTilesWhenCapturesStop() {
        let h = Harness(width: 512, height: 320, video: false, fastLink: true) // 8×5 = 40 tiles ≥ 32
        h.host.coldStartKeyframes = false
        h.host.lossySettleStillUS = 200_000

        Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 512, h: 320, phase: 0)
        h.encodeFrame()
        #expect(h.settle())

        let rect = DirtyRect(x: 0, y: 0, width: 512, height: 320)
        for step in 1...6 {
            Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 512, h: 320, phase: step)
            h.encodeFrame(dirtyRects: [rect])
            h.run(untilUS: h.now + 16_000)
        }
        #expect(h.host.pendingLossyTiles > 0)
        #expect(h.host.pendingRepaintTiles == 0)

        // Advance time with ONLY `tick()` — zero `encodeFrame` calls — past `lossySettleStillUS`.
        h.run(untilUS: h.now + 250_000)
        #expect(h.host.pendingRepaintTiles > 0,
                "HostEngine.tick must promote still lossy tiles into pendingRepaintTiles")

        // One synthetic drain tick with empty dirty rects settles them to exact lossless.
        h.encodeFrame(dirtyRects: [])
        h.run(untilUS: h.now + 100_000)
        #expect(h.host.pendingLossyTiles == 0)
        #expect(h.canvasMatchesFrame())
    }

    private static func run(_ link: InProcLink, _ host: HostEngine, _ viewer: ViewerEngine, untilUS: UInt64) {
        var t = link.nowUS
        while t < untilUS {
            t = min(t + 1_000, untilUS)
            link.advance(toUS: t)
            viewer.tick(nowUS: link.nowUS)
            host.tick(nowUS: link.nowUS)
        }
    }

    /// Additive wire compat (§12) & headless agents (`video: false`): a Viewer that
    /// does not advertise `WireCaps.lossyTiles` must never receive `Opcode.webp`.
    @Test func peerWithoutLossyTilesCapNeverReceivesLossyTiles() {
        let link = InProcLink()
        let host = HostEngine(width: 256, height: 256, transport: link.a)
        host.assumeFastLinkForTests()
        host.coldStartKeyframes = false
        let viewer = ViewerEngine(transport: link.b, advertiseLossyTiles: false)
        link.a.onControl = { host.handleControl($0, nowUS: link.nowUS) }
        link.b.onControl = { viewer.handleControl($0, nowUS: link.nowUS) }
        link.b.onDatagram = { viewer.handleDatagram($0, nowUS: link.nowUS) }
        host.start(nowUS: 0)
        Self.run(link, host, viewer, untilUS: 50_000)
        #expect(host.state == .running)
        #expect(!host.lossyTilesNegotiated)

        var frame = TestFrame(width: 256, height: 256)
        for step in 0...5 {
            Self.paintPhotoRect(&frame, x: 0, y: 0, w: 256, h: 256, phase: step)
            frame.encode(host: host, nowUS: link.nowUS)
            Self.run(link, host, viewer, untilUS: link.nowUS + 16_000)
        }
        #expect(host.stats.lossyTilesSent == 0, "peer without WireCaps.lossyTiles must stay lossless")
        #expect(viewer.stats.lossyTilesApplied == 0)
    }

    /// Under standard packet loss, duplication, and reordering, churning lossy tiles
    /// still converge byte-exact without poisoning CACHE, DELTA, or SCROLL (INV-2, INV-3, INV-8).
    @Test func lossyChurnUnderFaultsSettlesByteExact() {
        var faults = FaultConfig()
        faults.dropPermille = 50
        faults.dupPermille = 10
        faults.reorderPermille = 100
        faults.latencyMinUS = 20_000
        faults.latencyMaxUS = 80_000
        faults.seed = 121_02

        let h = Harness(width: 512, height: 320, faults: faults, video: false, fastLink: true) // 40 tiles ≥ 32
        h.host.coldStartKeyframes = false
        h.host.lossySettleStillUS = 250_000

        Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 512, h: 320, phase: 0)
        h.encodeFrame()
        #expect(h.settle())

        for step in 1...20 {
            Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 512, h: 320, phase: step)
            h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 320)])
            h.run(untilUS: h.now + 20_000)
        }
        #expect(h.host.stats.lossyTilesSent > 0)
        #expect(h.settle(maxSimMS: 60_000), "faulted lossy churn must settle")
        #expect(h.host.pendingLossyTiles == 0)
        #expect(h.canvasMatchesFrame(), "INV-8: faulted lossy churn must converge byte-exact")
    }

    /// Video encoder stall fallback (#121 live incident): a session that starts with
    /// video negotiated and then loses all encoders (`videoStalled = true`) switches
    /// churning tiles to lossy-first and settles exact when motion stops.
    @Test func stalledVideoEncoderFallsBackToLossyTilesAndSettles() {
        final class StallingEncoder: VideoRegionEncoder, @unchecked Sendable {
            let codecID: UInt8 = 0x7F
            func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool { true }
            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {} // never delivers
            func stop() {}
        }

        let link = InProcLink()
        let host = HostEngine(width: 512, height: 320, transport: link.a,
                              videoEncoderFactory: { _ in StallingEncoder() },
                              videoCodecPreference: [0x7F])
        host.assumeFastLinkForTests()
        host.coldStartKeyframes = false
        host.lossySettleStillUS = 200_000
        let viewer = ViewerEngine(transport: link.b,
                                  videoDecoderFactory: { MockVideoDecoder() },
                                  supportedVideoCodecs: [0x7F])
        link.a.onControl = { host.handleControl($0, nowUS: link.nowUS) }
        link.b.onControl = { viewer.handleControl($0, nowUS: link.nowUS) }
        link.b.onDatagram = { viewer.handleDatagram($0, nowUS: link.nowUS) }
        link.b.onVideo = { viewer.handleVideo($0, nowUS: link.nowUS) }
        host.start(nowUS: 0)
        Self.run(link, host, viewer, untilUS: 50_000)
        #expect(host.state == .running)

        // Trigger video cold start; keep feeding motion across ≥ pinnedFormMinTiles (32)
        // while the silent encoder never answers so the region hits videoEncoderStallUS (3 s)
        // rather than quiet-dissolving first.
        var frame = TestFrame(width: 512, height: 320)
        Self.paintPhotoRect(&frame, x: 0, y: 0, w: 512, h: 320, phase: 0)
        frame.encode(host: host, nowUS: link.nowUS)
        Self.run(link, host, viewer, untilUS: link.nowUS + 50_000)
        for step in 1...220 {
            Self.paintPhotoRect(&frame, x: 0, y: 0, w: 512, h: 320, phase: step)
            frame.encode(host: host, dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 320)], nowUS: link.nowUS)
            Self.run(link, host, viewer, untilUS: link.nowUS + 16_667)
            if host.stats.videoEncoderStalls == 1 { break }
        }
        #expect(host.stats.videoEncoderStalls == 1)

        // Churn tiles with video now stalled: must ship lossy VP8 and settle exact.
        for step in 300...308 {
            Self.paintPhotoRect(&frame, x: 0, y: 0, w: 512, h: 320, phase: step)
            frame.encode(host: host, dirtyRects: [DirtyRect(x: 0, y: 0, width: 512, height: 320)], nowUS: link.nowUS)
            Self.run(link, host, viewer, untilUS: link.nowUS + 20_000)
        }
        #expect(host.stats.lossyTilesSent > 0, "stalled-video session must fall back to lossy tiles")

        // Go quiet past lossySettleStillUS and drain.
        for _ in 0..<40 {
            frame.encode(host: host, dirtyRects: [], nowUS: link.nowUS)
            Self.run(link, host, viewer, untilUS: link.nowUS + 20_000)
        }
        #expect(host.pendingLossyTiles == 0)
        let exact = viewer.withCanvas { canvas in
            frame.bytes.withUnsafeBytes { expected in
                canvas.count == expected.count
                    && memcmp(canvas.baseAddress, expected.baseAddress, expected.count) == 0
            }
        } ?? false
        #expect(exact, "stalled-video lossy tiles must converge byte-exact after motion stops")
    }
}
