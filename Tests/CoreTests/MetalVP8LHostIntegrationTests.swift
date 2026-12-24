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

    /// Exercises the full 10-bit/HDR `HostEngine` → wire → `ViewerEngine` pipeline when a large
    /// tick (`>= 768` full 64×64 tiles) offloads MSB8 VP8L to Metal GPU (`pixelMode = 1`) while
    /// CPU workers extract & compress 6-bit LSBs (`msbTop2` / `const` / `packed6*`) in parallel
    /// and partial right/bottom edge tiles (`1950×1810`) stay on CPU `WebPL10Codec`.
    @Test(arguments: [ColorMode.p3HDR10, ColorMode.p3_10])
    func metalVP8LHostEngineTenBitMixedFullAndEdgeTilesSettleBitExact(mode: ColorMode) {
        let width = 1950, height = 1810 // 31×29 = 899 tiles (840 full 64×64 + 59 partial edge tiles)
        var faults = FaultConfig()
        faults.dropPermille = 50
        faults.dupPermille = 10
        faults.reorderPermille = 100
        faults.seed = 2026_12_14
        let h = Harness(width: width, height: height, faults: faults, colorMode: mode, fastLink: true)
        h.host.coldStartKeyframes = false
        #expect(h.host.webpl10Negotiated)

        @inline(__always)
        func packRGB10A2(r: UInt32, g: UInt32, b: UInt32, a: UInt32) -> UInt32 {
            ((a & 0x3) << 30) | ((r & 0x3FF) << 20) | ((g & 0x3FF) << 10) | (b & 0x3FF)
        }

        // Paint three horizontal bands covering every 10-bit LSB mode + varying 2-bit alpha:
        // - top third: 8-bit-origin SDR (`msbTop2`, 0 LSB bytes)
        // - middle third: constant non-msbTop2 6-bit LSB (`const`, 1 LSB byte) + varying 2-bit alpha
        // - bottom third: true 10-bit smooth gradient + HDR PQ blocks (`packed6*`) + `a == 0` with non-zero RGB
        func paint(seedOffset: Int) {
            h.frame.bytes.withUnsafeMutableBytes { raw in
                let words = raw.bindMemory(to: UInt32.self)
                let band1 = height / 3
                let band2 = (height * 2) / 3
                for y in 0..<height {
                    for x in 0..<width {
                        let word: UInt32
                        if y < band1 {
                            let g8 = UInt32((x &* 3 &+ y &* 2 &+ seedOffset) & 0xFF)
                            let r8 = UInt32((Int(g8) * 4 / 5 + (x & 31)) & 0xFF)
                            let b8 = UInt32((Int(g8) * 3 / 5 + (y & 31)) & 0xFF)
                            word = packRGB10A2(
                                r: (r8 << 2) | (r8 >> 6),
                                g: (g8 << 2) | (g8 >> 6),
                                b: (b8 << 2) | (b8 >> 6),
                                a: 3
                            )
                        } else if y < band2 {
                            let r8 = UInt32(((x / 4) * 7 + seedOffset) & 0xFF)
                            let g8 = UInt32(((y / 4) * 5 + seedOffset) & 0xFF)
                            let b8 = UInt32((((x ^ y) / 4) * 3 + seedOffset) & 0xFF)
                            let a2 = UInt32(((x >> 4) + (y >> 4) + seedOffset) & 3)
                            word = packRGB10A2(r: (r8 << 2) | 2, g: (g8 << 2) | 1, b: (b8 << 2) | 3, a: a2)
                        } else {
                            let r10 = UInt32((x * 5 + y * 3 + seedOffset * 13) & 0x3FF)
                            let g10 = UInt32((y * 7 + x * 2 + seedOffset * 19) & 0x3FF)
                            let b10 = UInt32(((x + y) * 3 + seedOffset * 11) & 0x3FF)
                            let a2: UInt32 = ((x + y) & 15) == 0 ? 0 : UInt32((x / 8) & 3)
                            word = packRGB10A2(r: r10, g: g10, b: b10, a: a2)
                        }
                        words[y * width + x] = word.littleEndian
                    }
                }
            }
        }

        // Tick 1: cold settle across all 899 tiles (840 full 64×64 Metal + 59 partial edge CPU).
        paint(seedOffset: 0)
        for i in 0..<h.host.grid.count { h.host.ledger.scheduleRepaint(i) }
        h.encodeFrame()
        #expect(h.settle(), "\(mode): initial 899-tile mixed Metal/CPU 10-bit settle failed")
        #expect(h.canvasMatchesFrame(), "\(mode): Viewer canvas mismatch after initial Metal 10-bit settle")
        #expect(h.host.stats.metalWebpBatches >= 1, "\(mode): expected Metal GPU VP8L batch on initial 10-bit settle")
        #expect(h.host.stats.metalWebpTiles >= 840, "\(mode): expected 840 full 64×64 tiles on Metal GPU")

        // Tick 2: full-screen repaint over ACKed shadow (exercises DELTA + Metal 10-bit overlap & merge).
        let batchesBefore = h.host.stats.metalWebpBatches
        paint(seedOffset: 17)
        for i in 0..<h.host.grid.count { h.host.ledger.scheduleRepaint(i) }
        h.encodeFrame()
        #expect(h.settle(), "\(mode): repaint 899-tile mixed Metal/CPU 10-bit settle failed")
        #expect(h.canvasMatchesFrame(), "\(mode): Viewer canvas mismatch after repaint Metal 10-bit settle")
        #expect(h.host.stats.metalWebpBatches > batchesBefore,
                "\(mode): expected Metal GPU VP8L batch on repaint 10-bit settle")

        // Tick 3: active burst (explicit full-screen dirty rect, no scheduleRepaint).
        let batchesBeforeActive = h.host.stats.metalWebpBatches
        paint(seedOffset: 41)
        h.encodeFrame(dirtyRects: [DirtyRect(x: 0, y: 0, width: width, height: height)])
        #expect(h.host.stats.metalWebpBatches > batchesBeforeActive,
                "\(mode): expected Metal GPU VP8L batch on active 899-tile 10-bit burst")
        #expect(h.settle(), "\(mode): active 899-tile Metal 10-bit burst failed to settle")
        #expect(h.canvasMatchesFrame(), "\(mode): Viewer canvas mismatch after active Metal 10-bit burst")
    }

    /// Verifies `effectiveMetalWebpMinTiles` keeps the `768`-tile GPU DVFS gate on `12+` core Macs
    /// (`hostIsBaseApple7GPU == false`) while lowering the offload threshold to `192` full 64×64
    /// tiles on base `Apple7` (`hostIsBaseApple7GPU == true`) so `SendGovernor`-chunked `192–512`-tile
    /// post-dissolve repaints offload VP8L to the M1 GPU with bit-exact decode parity.
    @Test func baseApple7LowersMetalVP8LBatchThresholdForPostDissolveChunksWithoutAffectingFastMacs() {
        let width = 1280, height = 832 // 20×13 = 260 full 64×64 tiles (>= 192, < 768)
        func paint(_ frame: inout TestFrame, seedOffset: UInt8) {
            frame.bytes.withUnsafeMutableBytes { raw in
                let p = raw.bindMemory(to: UInt8.self)
                for y in 0..<height {
                    for x in 0..<width {
                        let o = (y * width + x) * 4
                        let g = UInt8((x &* 3 &+ y &* 2 &+ Int(seedOffset)) & 0xFF)
                        p[o] = UInt8((Int(g) * 3 / 5 + (y & 31)) & 0xFF)
                        p[o + 1] = g
                        p[o + 2] = UInt8((Int(g) * 4 / 5 + (x & 31)) & 0xFF)
                        p[o + 3] = 0xFF
                    }
                }
            }
        }

        // 1. Default Mac (`hostIsBaseApple7GPU == false`): 260 tiles (< 768) stays on CPU workers.
        let fastMac = Harness(width: width, height: height, fastLink: true)
        fastMac.host.coldStartKeyframes = false
        #expect(fastMac.host.effectiveMetalWebpMinTiles == 768)
        paint(&fastMac.frame, seedOffset: 7)
        for i in 0..<fastMac.host.grid.count { fastMac.host.ledger.scheduleRepaint(i) }
        fastMac.encodeFrame()
        #expect(fastMac.settle())
        #expect(fastMac.canvasMatchesFrame())
        #expect(fastMac.host.stats.metalWebpBatches == 0, "12+ core Macs must keep 260-tile settles on CPU (< 768)")

        // 2. Base Apple7 (`hostIsBaseApple7GPU == true`): 260 tiles (>= 192) offloads to Metal GPU VP8L.
        let m1Mac = Harness(width: width, height: height, fastLink: true)
        m1Mac.host.coldStartKeyframes = false
        m1Mac.host.hostIsBaseApple7GPU = true
        #expect(m1Mac.host.effectiveMetalWebpMinTiles == 192)
        paint(&m1Mac.frame, seedOffset: 7)
        for i in 0..<m1Mac.host.grid.count { m1Mac.host.ledger.scheduleRepaint(i) }
        m1Mac.encodeFrame()
        #expect(m1Mac.settle())
        #expect(m1Mac.canvasMatchesFrame())
        #expect(m1Mac.host.stats.metalWebpBatches >= 1, "base Apple7 must offload >= 192-tile post-dissolve chunks to Metal VP8L")
        #expect(m1Mac.host.stats.metalWebpTiles >= 260)
    }
}
#endif
