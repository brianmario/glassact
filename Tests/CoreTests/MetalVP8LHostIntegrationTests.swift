#if os(macOS)
import Foundation
import Testing
import GlassActCodec
@testable import GlassActCore
import GlassActTestSupport
import GlassActTransport
import GlassActWire

@Suite(.serialized, .enabled(if: MetalVP8LTileEncoder.hasCapableGPU, "needs an Apple-silicon GPU (not a VM's paravirtual one)"))
struct MetalVP8LHostIntegrationTests {
    /// Exercises the full `HostEngine` → wire → `ViewerEngine` pipeline when a large
    /// tick (`>= 768` full 64×64 tiles) triggers asynchronous Metal GPU VP8L encoding
    /// overlapped with CPU `extract + LZ4 + LZBITMAP + DELTA`, while partial right/bottom
    /// edge tiles (`1950×1810`) remain on CPU `RustWebPEncoder` on the same tick.
    @Test func metalVP8LHostEngineMixedFullAndEdgeTilesSettleBitExact() {
        let width = 1950, height = 1810 // 31×29 = 899 tiles (840 full 64×64 + 59 partial edge tiles)
        var faults = FaultConfig()
        faults.dropPermille = 50
        faults.dupPermille = 10
        faults.reorderPermille = 100
        faults.seed = 2026_12_05
        let h = Harness(width: width, height: height, faults: faults, fastLink: true)
        h.host.coldStartKeyframes = false

        // Paint a diverse VP8L-friendly canvas (2D gradients, text-like stripes, correlated blocks).
        func paint(seedOffset: UInt8) {
            h.frame.bytes.withUnsafeMutableBytes { raw in
                let p = raw.bindMemory(to: UInt8.self)
                for y in 0..<height {
                    for x in 0..<width {
                        let o = (y * width + x) * 4
                        if y < height / 2 {
                            // Smooth correlated 2D gradient (triggers Spatial + CrossColor + Predictor).
                            let g = UInt8((x &* 3 &+ y &* 2 &+ Int(seedOffset)) & 0xFF)
                            let r = UInt8((Int(g) * 4 / 5 + (x & 31)) & 0xFF)
                            let b = UInt8((Int(g) * 3 / 5 + (y & 31)) & 0xFF)
                            p[o] = b; p[o + 1] = g; p[o + 2] = r; p[o + 3] = 0xFF
                        } else {
                            // High-contrast UI / palette regions + subtle gradients.
                            let block = ((x / 32) ^ (y / 32)) & 7
                            let v = UInt8((block * 31 + Int(seedOffset)) & 0xFF)
                            p[o] = v; p[o + 1] = v &+ 12; p[o + 2] = 255 &- v; p[o + 3] = 0xFF
                        }
                    }
                }
            }
        }

        // Tick 1: cold settle across all 899 tiles (840 full 64×64 Metal + 59 partial edge CPU).
        paint(seedOffset: 0)
        for i in 0..<h.host.grid.count { h.host.ledger.scheduleRepaint(i) }
        h.encodeFrame()
        #expect(h.settle(), "Initial 899-tile mixed Metal/CPU frame failed to settle")
        #expect(h.canvasMatchesFrame(), "Viewer canvas mismatch after initial Metal VP8L settle")
        #expect(h.host.stats.metalWebpBatches >= 1, "Expected Metal GPU VP8L batch on initial 899-tile settle")
        #expect(h.host.stats.metalWebpTiles >= 840, "Expected 840 full 64×64 tiles on Metal GPU")

        // Tick 2: full-screen repaint over ACKed shadow (exercises DELTA + Metal VP8L overlap & merge).
        let batchesBefore = h.host.stats.metalWebpBatches
        paint(seedOffset: 17)
        for i in 0..<h.host.grid.count { h.host.ledger.scheduleRepaint(i) }
        h.encodeFrame()
        #expect(h.settle(), "Repaint 899-tile mixed Metal/CPU frame failed to settle")
        #expect(h.canvasMatchesFrame(), "Viewer canvas mismatch after repaint Metal VP8L settle")
        #expect(h.host.stats.metalWebpBatches > batchesBefore,
                "Expected Metal GPU VP8L batch on repaint 899-tile settle")

        // Tick 3: active burst (no settleDrain / scheduleRepaint, explicit full-screen dirty rect)
        // must also widen past `webpTileLimit` (320) and offload to Metal VP8L on Apple silicon.
        let batchesBeforeActive = h.host.stats.metalWebpBatches
        paint(seedOffset: 41)
        h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: width, height: height)])
        #expect(h.host.stats.metalWebpBatches > batchesBeforeActive,
                "Expected Metal GPU VP8L batch on active 899-tile burst without settleDrain")
        #expect(h.settle(), "Active 899-tile Metal VP8L burst failed to settle")
        #expect(h.canvasMatchesFrame(), "Viewer canvas mismatch after active Metal VP8L burst")
    }
}
#endif
