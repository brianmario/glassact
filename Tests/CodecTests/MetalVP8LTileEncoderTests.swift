#if os(macOS)
import CoreGraphics
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers
import GlassActCodec

@Suite(.serialized, .enabled(if: MetalVP8LTileEncoder.hasCapableGPU, "needs an Apple-silicon GPU (not a VM's paravirtual one)"))
struct MetalVP8LTileEncoderTests {
    private static func imageIODecodeBGRA(_ payload: [UInt8], width: Int, height: Int) -> [UInt8]? {
        guard let source = CGImageSourceCreateWithData(Data(payload) as CFData, nil),
              CGImageSourceGetType(source) as String? == UTType.webP.identifier,
              let cg = CGImageSourceCreateImageAtIndex(source, 0, nil),
              cg.width == width, cg.height == height else { return nil }
        var out = [UInt8](repeating: 0, count: width * height * 4)
        let ok = out.withUnsafeMutableBytes { ptr -> Bool in
            guard let base = ptr.baseAddress,
                  let ctx = CGContext(
                    data: base, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                    space: CGColorSpace(name: CGColorSpace.sRGB)!,
                    bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
                  ) else { return false }
            ctx.draw(cg, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        return ok ? out : nil
    }

    private struct XorShift64 {
        var state: UInt64
        mutating func next() -> UInt64 {
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            return state
        }
    }

    /// Builds a diverse 64×64 BGRA tile corpus covering every VP8L transform, packing mode,
    /// alpha (`exact = 1` including `alpha == 0` with non-zero RGB), text, gradient, photo, and noise.
    private static func makeCorpusTiles() -> [(name: String, opaque: Bool, expectCompressible: Bool, bgra: [UInt8])] {
        let w = 64, h = 64
        var tiles: [(String, Bool, Bool, [UInt8])] = []

        func makeTile(_ name: String, opaque: Bool = true, expectCompressible: Bool = true,
                      _ fn: (Int, Int) -> (UInt8, UInt8, UInt8, UInt8)) -> (String, Bool, Bool, [UInt8]) {
            var buf = [UInt8](repeating: 0, count: w * h * 4)
            for y in 0..<h {
                for x in 0..<w {
                    let (b, g, r, a) = fn(x, y)
                    let o = (y * w + x) * 4
                    buf[o] = b; buf[o + 1] = g; buf[o + 2] = r; buf[o + 3] = a
                }
            }
            return (name, opaque, expectCompressible, buf)
        }

        // 1. Solid opaque & solid transparent with non-zero RGB (`exact = 1`!)
        tiles.append(makeTile("solid_opaque") { _, _ in (0x22, 0x44, 0x66, 0xFF) })
        tiles.append(makeTile("solid_zero_alpha_nonzero_rgb", opaque: false) { _, _ in (0x11, 0x22, 0x33, 0x00) })
        tiles.append(makeTile("solid_zero_all", opaque: false) { _, _ in (0x00, 0x00, 0x00, 0x00) })

        // 2. 1-bit palette (2 colors, including pixel 0x00000000!)
        tiles.append(makeTile("pal_2_opaque") { x, y in
            ((x ^ y) & 4) == 0 ? (0x1E, 0x1E, 0x1E, 0xFF) : (0xEE, 0xEE, 0xEE, 0xFF)
        })
        tiles.append(makeTile("pal_2_with_zero_pixel", opaque: false) { x, y in
            ((x + y * 3) % 7 == 0) ? (0x00, 0x00, 0x00, 0x00) : (0xAA, 0x55, 0x22, 0xFF)
        })

        // 3. 2-bit palette (3 and 4 colors)
        tiles.append(makeTile("pal_3") { x, y in
            switch (x / 8 + y / 8) % 3 {
            case 0: return (0x10, 0x20, 0x30, 0xFF)
            case 1: return (0xD0, 0xE0, 0xF0, 0xFF)
            default: return (0x40, 0x80, 0xC0, 0xFF)
            }
        })
        tiles.append(makeTile("pal_4_alpha", opaque: false) { x, y in
            switch ((x >> 2) ^ (y >> 2)) & 3 {
            case 0: return (0x00, 0x00, 0x00, 0x00)
            case 1: return (0x12, 0x34, 0x56, 0x00) // alpha == 0, non-zero RGB!
            case 2: return (0xFF, 0x80, 0x40, 0x80)
            default: return (0xF0, 0xF0, 0xF0, 0xFF)
            }
        })

        // 4. 4-bit palette (12 and 16 colors)
        tiles.append(makeTile("pal_16") { x, y in
            let idx = UInt8(((x / 4) + (y / 4) * 3) & 15)
            return (idx &* 17, (15 &- idx) &* 17, (idx ^ 5) &* 17, 0xFF)
        })

        // 5. 8-bit palette (64 and 200 colors)
        tiles.append(makeTile("pal_64_ui") { x, y in
            let idx = UInt8(((x / 2) + (y / 4) * 7) & 63)
            return (idx &* 4, (idx &* 3) &+ 20, 255 &- (idx &* 2), 0xFF)
        })
        tiles.append(makeTile("pal_200_aa_text") { x, y in
            if (y % 16) < 2 || (y % 16) > 13 { return (0x1E, 0x1E, 0x1E, 0xFF) }
            let gx = x % 9, gy = (y % 16) - 2
            let stroke = (gx == 1 || gx == 6 || gy == 0 || gy == 5)
            let edge = (gx == 2 || gx == 5)
            if stroke { return (0xE8, 0xEA, 0xEC, 0xFF) }
            if edge {
                let k = UInt8((x * 3 + y * 5) % 180)
                return (0x20 &+ k, 0x22 &+ k, 0x24 &+ k, 0xFF)
            }
            return (0x1E, 0x1E, 0x1E, 0xFF)
        })

        // 6. Smooth 2D gradient (triggers SpatialSubGreen + Predictor)
        tiles.append(makeTile("gradient_2d") { x, y in
            (UInt8(x * 4), UInt8(y * 4), UInt8((x + y) * 2), 0xFF)
        })

        // 7. Correlated RGB photo-like tile (triggers SpatialSubGreen + CrossColor)
        var rng = XorShift64(state: 0xDEAD_BEEF_CAFE_BABE)
        var photoBuf = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let n = Int(rng.next() & 7) - 3
                let g = max(0, min(255, 60 + x * 2 + y + n))
                let r = max(0, min(255, Int(Double(g) * 0.85) + 20 + Int(rng.next() & 3)))
                let b = max(0, min(255, Int(Double(g) * 0.6) + Int(Double(r) * 0.3) + Int(rng.next() & 3)))
                let o = (y * w + x) * 4
                photoBuf[o] = UInt8(b); photoBuf[o + 1] = UInt8(g); photoBuf[o + 2] = UInt8(r); photoBuf[o + 3] = 0xFF
            }
        }
        tiles.append(("photo_correlated_cc", true, true, photoBuf))

        // 8. Smooth alpha gradient + zero-alpha exact RGB
        tiles.append(makeTile("alpha_gradient_exact", opaque: false) { x, y in
            let a = (y < 8) ? UInt8(0) : UInt8((x * 4 + y) & 0xFF)
            return (UInt8((x * 5 + 17) & 0xFF), UInt8((y * 3 + 41) & 0xFF), UInt8(((x ^ y) * 7) & 0xFF), a)
        })

        // 9. High-entropy incompressible random noise (should either decode exact or cleanly return len=0)
        var noiseBuf = [UInt8](repeating: 0, count: w * h * 4)
        for i in 0..<noiseBuf.count {
            noiseBuf[i] = UInt8(rng.next() & 0xFF)
        }
        tiles.append(("random_noise", false, false, noiseBuf))

        // 10. Repeated horizontal/vertical stripes (exercises long RLE and dist=64 copies)
        tiles.append(makeTile("stripes_rle_vert") { x, y in
            if y < 32 {
                return (y & 4) == 0 ? (0x30, 0x50, 0x70, 0xFF) : (0x90, 0xB0, 0xD0, 0xFF)
            }
            let base = UInt8((x * 3) & 0xFF)
            return (base, base &+ 10, base &+ 20, 0xFF)
        })

        return tiles
    }

    @Test func metalVP8LCompilesAndDecodesBitExactOnCorpus() throws {
        let enc = try #require(MetalVP8LTileEncoder(initialCapacity: 64),
                               "MetalVP8LTileEncoder init failed: \(MetalVP8LTileEncoder.lastCompileError ?? "no GPU")")
        let dec = RustWebPDecoder()
        let corpus = Self.makeCorpusTiles()

        // Pack into one tight buffer and encode all tiles in a single GPU batch.
        var tight = [UInt8](repeating: 0, count: corpus.count * MetalVP8LTileEncoder.tileByteCount)
        for (i, item) in corpus.enumerated() {
            tight.replaceSubrange(i * 16384 ..< (i + 1) * 16384, with: item.bgra)
        }

        let batch = try #require(tight.withUnsafeBytes { enc.encodeBatchTight(tiles: $0, count: corpus.count) })
        #expect(batch.count == corpus.count)

        var decoded = [UInt8](repeating: 0xAA, count: 16384)
        for (i, item) in corpus.enumerated() {
            let len = Int(batch.outLens[i])
            if item.expectCompressible {
                #expect(len > 20 && len < 16384, "Expected compressible tile \(item.name), got len=\(len)")
            }
            guard let payload = batch.payload(at: i) else { continue }

            // 1. Verify bit-exact decode in RustWebPDecoder (`exact = 1` including alpha == 0 RGB!).
            let n = decoded.withUnsafeMutableBytes { dst in
                dec.decodeLossless(src: payload, width: 64, height: 64, dst: dst)
            }
            #expect(n == 16384, "RustWebPDecoder failed on \(item.name) (len=\(len))")
            let exact = (decoded == item.bgra)
            #expect(exact, "Pixel mismatch in RustWebPDecoder on \(item.name)")

            // 2. Cross-check with Apple's system ImageIO WebP decoder.
            let payloadBytes = Array(payload)
            let iio = try #require(Self.imageIODecodeBGRA(payloadBytes, width: 64, height: 64),
                                   "Apple ImageIO failed on \(item.name) (len=\(len))")
            if item.opaque {
                let iioExact = (iio == item.bgra)
                #expect(iioExact, "Apple ImageIO pixel mismatch on opaque \(item.name)")
            }
        }
    }

    @Test func metalVP8LStridedAndFull5KBatch3600TilesBitExact() throws {
        let enc = try #require(MetalVP8LTileEncoder(initialCapacity: 3600))
        let dec = RustWebPDecoder()
        let corpus = Self.makeCorpusTiles()

        // Build a synthetic strided 5120×2880 (80×45 = 3,600 tiles) frame with non-trivial stride padding.
        let cols = 80, rows = 45
        let width = cols * 64, height = rows * 64
        let bytesPerRow = width * 4 + 64 // extra 64B row padding to test strided reads!
        var frame = [UInt8](repeating: 0, count: height * bytesPerRow)
        var coords: [(x: Int, y: Int)] = []
        coords.reserveCapacity(cols * rows)

        for r in 0..<rows {
            for c in 0..<cols {
                let tIdx = (r * cols + c) % corpus.count
                let tile = corpus[tIdx].bgra
                let x = c * 64, y = r * 64
                for row in 0..<64 {
                    let srcOff = row * 256
                    let dstOff = (y + row) * bytesPerRow + x * 4
                    frame.replaceSubrange(dstOff ..< dstOff + 256, with: tile[srcOff ..< srcOff + 256])
                }
                coords.append((x: x, y: y))
            }
        }

        let batch = try #require(frame.withUnsafeBytes { fPtr in
            coords.withUnsafeBufferPointer { cPtr in
                enc.encodeBatchStrided(frame: fPtr, bytesPerRow: bytesPerRow, tileXY: cPtr)
            }
        })
        #expect(batch.count == 3600)

        var decoded = [UInt8](repeating: 0, count: 16384)
        var verified = 0
        for i in 0..<3600 {
            let item = corpus[i % corpus.count]
            guard let payload = batch.payload(at: i) else {
                #expect(!item.expectCompressible, "Unexpected overflow on tile \(i) (\(item.name))")
                continue
            }
            let n = decoded.withUnsafeMutableBytes { dst in
                dec.decodeLossless(src: payload, width: 64, height: 64, dst: dst)
            }
            #expect(n == 16384, "Decode failed on 5K tile \(i) (\(item.name))")
            let exact = (decoded == item.bgra)
            #expect(exact, "Pixel mismatch on 5K tile \(i) (\(item.name))")
            verified += 1
        }
        #expect(verified > 3000)
    }

    /// Compares Metal GPU batch wall-time & byte ratio against CPU `RustWebPEncoder`
    /// (`e=0`, `e=1`, `e=4` single-core & parallel) when `GLASSACT_BENCH_METAL_WEBP=1`.
    @Test func metalVP8LBenchmarksWhenRequested() throws {
        guard ProcessInfo.processInfo.environment["GLASSACT_BENCH_METAL_WEBP"] == "1" else { return }
        let enc = try #require(MetalVP8LTileEncoder(initialCapacity: 3600))
        let corpus = Self.makeCorpusTiles().filter { $0.expectCompressible }
        let maxN = 3600

        // Allocate page-aligned input buffer (`vm_allocate` / `posix_memalign`) to benchmark zero-copy path.
        var rawPtr: UnsafeMutableRawPointer?
        let totalBytes = maxN * 16384
        #expect(posix_memalign(&rawPtr, Int(getpagesize()), totalBytes) == 0)
        defer { free(rawPtr) }
        let alignedBuf = UnsafeMutableRawBufferPointer(start: rawPtr!, count: totalBytes)
        for i in 0..<maxN {
            corpus[i % corpus.count].bgra.withUnsafeBytes { src in
                alignedBuf.baseAddress!.advanced(by: i * 16384).copyMemory(from: src.baseAddress!, byteCount: 16384)
            }
        }
        let tightRo = UnsafeRawBufferPointer(alignedBuf)

        // Warmup GPU thoroughly to steady peak clock before timing.
        let pmax = enc.pipelineMaxThreads
        print("metal-vp8l v5 pipelineMaxThreads: transform=\(pmax.transform) lz77=\(pmax.lz77) huffman=\(pmax.huffman)")
        for _ in 0..<4 {
            _ = enc.encodeBatchTight(tiles: tightRo, count: maxN)
        }

        // Also prepare a spatially-coherent (grouped) 3,600-tile buffer mimicking real desktop regions.
        var grpPtr: UnsafeMutableRawPointer?
        #expect(posix_memalign(&grpPtr, Int(getpagesize()), totalBytes) == 0)
        defer { free(grpPtr) }
        let grpBuf = UnsafeMutableRawBufferPointer(start: grpPtr!, count: totalBytes)
        for i in 0..<maxN {
            let idx = min(corpus.count - 1, (i * corpus.count) / maxN)
            corpus[idx].bgra.withUnsafeBytes { src in
                grpBuf.baseAddress!.advanced(by: i * 16384).copyMemory(from: src.baseAddress!, byteCount: 16384)
            }
        }
        let grpRo = UnsafeRawBufferPointer(grpBuf)

        let workerCount = max(2, min(12, ProcessInfo.processInfo.activeProcessorCount - 2))
        let cpuWorkers = (0..<workerCount).map { _ in RustWebPEncoder() }
        var cpuOut = [UInt8](repeating: 0, count: maxN * 16384)

        let sizes = [32, 64, 128, 320, 1000, 3600]
        var gpuTimes = [Double]()
        var gpuBytesArr = [Int]()
        var gpuStagesArr = [(transformUS: Double, lz77US: Double, huffmanUS: Double)]()

        // Run all GPU timings back-to-back at steady peak GPU P-state first.
        for n in sizes {
            let iters = n <= 128 ? 20 : (n <= 320 ? 12 : 6)
            var metalBestUS = Double.infinity
            var metalBytes = 0
            for _ in 0..<iters {
                let t0 = DispatchTime.now().uptimeNanoseconds
                let res = try #require(enc.encodeBatchTight(tiles: tightRo, count: n))
                let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1000.0
                if dt < metalBestUS { metalBestUS = dt }
                if metalBytes == 0 {
                    for i in 0..<n { metalBytes += Int(res.outLens[i]) }
                }
            }
            var stages = enc.profileStagesTight(tiles: tightRo, count: n)
            for _ in 0..<2 {
                let s = enc.profileStagesTight(tiles: tightRo, count: n)
                stages = (min(stages.transformUS, s.transformUS),
                          min(stages.lz77US, s.lz77US),
                          min(stages.huffmanUS, s.huffmanUS))
            }
            gpuTimes.append(metalBestUS)
            gpuBytesArr.append(metalBytes)
            gpuStagesArr.append(stages)
        }

        // Spatially-coherent 3,600-tile 5K batch at peak GPU P-state.
        var grpBestUS = Double.infinity
        var grpBytes = 0
        for _ in 0..<6 {
            let t0 = DispatchTime.now().uptimeNanoseconds
            let res = try #require(enc.encodeBatchTight(tiles: grpRo, count: maxN))
            let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1000.0
            if dt < grpBestUS { grpBestUS = dt }
            if grpBytes == 0 {
                for i in 0..<maxN { grpBytes += Int(res.outLens[i]) }
            }
        }
        let grpStages = enc.profileStagesTight(tiles: grpRo, count: maxN)

        struct CpuBenchJob: @unchecked Sendable {
            let workers: [RustWebPEncoder]
            let inBase: UnsafeRawPointer
            let outBase: UnsafeMutableRawPointer
            let lens: UnsafeMutableBufferPointer<Int>
            let n: Int
            let effort: Int32
            func run(_ w: Int) {
                let wEnc = workers[w]
                var i = w
                while i < n {
                    let src = UnsafeRawBufferPointer(start: inBase.advanced(by: i * 16384), count: 16384)
                    let dst = UnsafeMutableRawBufferPointer(start: outBase.advanced(by: i * 16384), count: 16384)
                    lens[i] = wEnc.encodeLossless(src: src, width: 64, height: 64, effort: effort, dst: dst)
                    i += workers.count
                }
            }
        }
        func benchCPU(buf: UnsafeRawBufferPointer, n: Int, iters: Int, effort: Int32) -> (us: Double, bytes: Int) {
            var bestUS = Double.infinity
            var totalB = 0
            let lens = UnsafeMutableBufferPointer<Int>.allocate(capacity: n)
            defer { lens.deallocate() }
            for _ in 0..<iters {
                let t0 = DispatchTime.now().uptimeNanoseconds
                cpuOut.withUnsafeMutableBytes { outAll in
                    let job = CpuBenchJob(workers: cpuWorkers, inBase: buf.baseAddress!,
                                          outBase: outAll.baseAddress!, lens: lens, n: n, effort: effort)
                    DispatchQueue.concurrentPerform(iterations: workerCount) { job.run($0) }
                }
                let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1000.0
                if dt < bestUS { bestUS = dt }
                if totalB == 0 {
                    for i in 0..<n { totalB += lens[i] }
                }
            }
            return (bestUS, totalB)
        }

        for (idx, n) in sizes.enumerated() {
            let iters = n <= 128 ? 20 : (n <= 320 ? 10 : 5)
            let cpu1 = benchCPU(buf: tightRo, n: n, iters: iters, effort: 1)
            let cpu4 = benchCPU(buf: tightRo, n: n, iters: iters, effort: 4)
            let metalBestUS = gpuTimes[idx]
            let metalBytes = gpuBytesArr[idx]
            let stages = gpuStagesArr[idx]
            let speedup1 = cpu1.us / metalBestUS
            let sizePct1 = (Double(metalBytes) / Double(max(1, cpu1.bytes)) - 1.0) * 100.0
            print(String(
                format: "metal-vp8l N=%4d | GPU %7.1f us (xfm %6.1f + lz77 %6.1f + huff %6.1f) (%8d B) | CPU-par(%d) e=1 %7.1f us (%8d B) [%4.2fx, %+5.2f%% B] | e=4 %7.1f us (%8d B)",
                n, metalBestUS, stages.transformUS, stages.lz77US, stages.huffmanUS, metalBytes, workerCount, cpu1.us, cpu1.bytes, speedup1, sizePct1, cpu4.us, cpu4.bytes
            ))
        }
        print(String(
            format: "metal-vp8l GRP  N=%4d | GPU %7.1f us (xfm %6.1f + lz77 %6.1f + huff %6.1f) (%8d B)",
            maxN, grpBestUS, grpStages.transformUS, grpStages.lz77US, grpStages.huffmanUS, grpBytes
        ))

        // Real 5K .scap desktop frame benchmarks (when local traces exist).
        let traceDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Glass Act/traces").path
        let traces: [(name: String, file: String)] = [
            ("typing-cc",   "glassact-1786116323.scap"),
            ("scroll-win",  "glassact-1786116475.scap"),
            ("photos",      "glassact-1786116654.scap"),
            ("cursor-drag", "glassact-1786116861.scap"),
        ]
        let dec = RustWebPDecoder()
        let lz4 = LZ4Codec()
        for (tName, tFile) in traces {
            let path = "\(traceDir)/\(tFile)"
            guard let fh = FileHandle(forReadingAtPath: path),
                  let hdr = try? fh.read(upToCount: 11), hdr.count == 11,
                  hdr[0] == 0x53 && hdr[1] == 0x43 && hdr[2] == 0x41 && hdr[3] == 0x50
            else { continue }
            defer { try? fh.close() }
            let w = Int(UInt16(hdr[5]) | (UInt16(hdr[6]) << 8))
            let h = Int(UInt16(hdr[7]) | (UInt16(hdr[8]) << 8))
            guard w >= 64 && h >= 64 else { continue }
            // Read frame 60 (or last available before 60).
            var lastLz4: Data?
            for _ in 0..<60 {
                guard let fHdr = try? fh.read(upToCount: 10), fHdr.count == 10 else { break }
                let rectCnt = Int(UInt16(fHdr[8]) | (UInt16(fHdr[9]) << 8))
                if rectCnt > 0 { _ = try? fh.read(upToCount: rectCnt * 8) }
                guard let lenD = try? fh.read(upToCount: 4), lenD.count == 4 else { break }
                let lzLen = Int(UInt32(lenD[0]) | (UInt32(lenD[1]) << 8) | (UInt32(lenD[2]) << 16) | (UInt32(lenD[3]) << 24))
                guard let payload = try? fh.read(upToCount: lzLen), payload.count == lzLen else { break }
                lastLz4 = payload
            }
            guard let lzData = lastLz4 else { continue }
            let frameBytes = w * h * 4
            var frameAlignedPtr: UnsafeMutableRawPointer?
            let pageSize = Int(getpagesize())
            let allocBytes = (frameBytes + pageSize - 1) & ~(pageSize - 1)
            #expect(posix_memalign(&frameAlignedPtr, pageSize, allocBytes) == 0)
            defer { free(frameAlignedPtr) }
            let frameBuf = UnsafeMutableRawBufferPointer(start: frameAlignedPtr!, count: allocBytes)
            let decN = lzData.withUnsafeBytes { src in
                lz4.decode(src: src, dst: UnsafeMutableRawBufferPointer(start: frameAlignedPtr!, count: frameBytes))
            }
            guard decN == frameBytes else { continue }

            let cols = w / 64, rows = h / 64, nTiles = cols * rows
            guard nTiles <= maxN else { continue }
            var coords: [(x: Int, y: Int)] = []
            coords.reserveCapacity(nTiles)
            for r in 0..<rows {
                for c in 0..<cols {
                    coords.append((x: c * 64, y: r * 64))
                    let tileDst = alignedBuf.baseAddress!.advanced(by: (r * cols + c) * 16384)
                    for row in 0..<64 {
                        let srcOff = (r * 64 + row) * w * 4 + c * 64 * 4
                        tileDst.advanced(by: row * 256).copyMemory(from: frameBuf.baseAddress!.advanced(by: srcOff), byteCount: 256)
                    }
                }
            }

            // Warmup GPU to peak clock & benchmark zero-copy strided Metal directly on the 5K frame!
            let fRo = UnsafeRawBufferPointer(frameBuf)
            for _ in 0..<4 {
                _ = coords.withUnsafeBufferPointer { enc.encodeBatchStrided(frame: fRo, bytesPerRow: w * 4, tileXY: $0) }
            }
            var gpuUS = Double.infinity
            var gpuB = 0
            var verifiedExact = 0
            for iter in 0..<6 {
                let t0 = DispatchTime.now().uptimeNanoseconds
                let res = try #require(coords.withUnsafeBufferPointer {
                    enc.encodeBatchStrided(frame: fRo, bytesPerRow: w * 4, tileXY: $0)
                })
                let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1000.0
                if dt < gpuUS { gpuUS = dt }
                if iter == 0 {
                    var checkBuf = [UInt8](repeating: 0, count: 16384)
                    for i in 0..<nTiles {
                        let len = Int(res.outLens[i])
                        gpuB += len
                        if let p = res.payload(at: i) {
                            let dn = checkBuf.withUnsafeMutableBytes { dec.decodeLossless(src: p, width: 64, height: 64, dst: $0) }
                            #expect(dn == 16384, "Real 5K \(tName) tile \(i) decode failed")
                            let expected = UnsafeRawBufferPointer(start: alignedBuf.baseAddress!.advanced(by: i * 16384), count: 16384)
                            let match = checkBuf.withUnsafeBytes { memcmp($0.baseAddress!, expected.baseAddress!, 16384) == 0 }
                            #expect(match, "Real 5K \(tName) tile \(i) pixel mismatch!")
                            verifiedExact += 1
                        }
                    }
                }
            }
            let st = enc.profileStagesTight(tiles: tightRo, count: nTiles)
            let cpu1 = benchCPU(buf: tightRo, n: nTiles, iters: 5, effort: 1)
            let cpu4 = benchCPU(buf: tightRo, n: nTiles, iters: 5, effort: 4)
            let sp1 = cpu1.us / gpuUS
            let szPct1 = (Double(gpuB) / Double(max(1, cpu1.bytes)) - 1.0) * 100.0
            let paddedName = tName.padding(toLength: 11, withPad: " ", startingAt: 0)
            print(String(
                format: "metal-vp8l SCAP %@ (%4d tiles, %d exact) | GPU %7.1f us (xfm %6.1f + lz77 %6.1f + huff %6.1f) (%8d B) | CPU-par(%d) e=1 %7.1f us (%8d B) [%4.2fx, %+5.2f%% B] | e=4 %7.1f us (%8d B)",
                paddedName, nTiles, verifiedExact, gpuUS, st.transformUS, st.lz77US, st.huffmanUS, gpuB, workerCount, cpu1.us, cpu1.bytes, sp1, szPct1, cpu4.us, cpu4.bytes
            ))

            if tName == "typing-cc" {
                for subN in [64, 128, 192, 256, 320, 512, 1000] {
                    // Warm GPU right before each slice
                    for _ in 0..<3 { _ = coords.prefix(subN).withUnsafeBufferPointer { enc.encodeBatchStrided(frame: fRo, bytesPerRow: w * 4, tileXY: $0) } }
                    var gBest = Double.infinity
                    for _ in 0..<10 {
                        let t0 = DispatchTime.now().uptimeNanoseconds
                        _ = coords.prefix(subN).withUnsafeBufferPointer { enc.encodeBatchStrided(frame: fRo, bytesPerRow: w * 4, tileXY: $0) }
                        let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1000.0
                        if dt < gBest { gBest = dt }
                    }
                    let c1 = benchCPU(buf: tightRo, n: subN, iters: 8, effort: 1)
                    print(String(format: "metal-vp8l SWEEP typing-cc N=%4d | GPU %7.1f us | CPU-par(%d) e=1 %7.1f us [%4.2fx]",
                                 subN, gBest, workerCount, c1.us, c1.us / gBest))
                }
            }
        }
    }

    /// Verifies Metal GPU `PixelInputFormat.rgb10a2` MSB8 VP8L encoding (both tight and zero-copy
    /// strided) paired with CPU `RustWebP.extractRGB10A2LSB6` decodes bit-exact to original 10-bit
    /// `'l10r'` pixels via `RustWebPDecoder` and validates RFC 9649 MSB8 parity against Apple `ImageIO`.
    @Test func metalVP8LRGB10A2BitExactParityTightAndStrided() throws {
        let encoder = try #require(MetalVP8LTileEncoder(initialCapacity: 16))
        let decoder = RustWebPDecoder()
        let tileW = 64, tileH = 64
        let tileCount = 6

        func pack10(_ r: UInt32, _ g: UInt32, _ b: UInt32, _ a: UInt32 = 3) -> UInt32 {
            (((a & 3) << 30) | ((r & 0x3FF) << 20) | ((g & 0x3FF) << 10) | (b & 0x3FF)).littleEndian
        }

        // Build 6 diverse 64×64 RGB10A2 tiles: solid opaque, solid alpha=0, SDR msbTop2,
        // PQ const-LSB, true-10bit smooth gradient, and varying 2-bit alpha palette.
        var tight = [UInt8](repeating: 0, count: tileCount * 64 * 64 * 4)
        var rng = XorShift64(state: 0x10B1_7E57_4242_9999)
        tight.withUnsafeMutableBytes { raw in
            let w = raw.bindMemory(to: UInt32.self)
            for t in 0..<tileCount {
                let base = t * 4096
                for y in 0..<64 {
                    for x in 0..<64 {
                        let px: UInt32
                        switch t {
                        case 0: // solid opaque PQ SDR white (594)
                            px = pack10(594, 594, 594, 3)
                        case 1: // solid non-opaque alpha=0 with non-zero 10-bit RGB
                            px = pack10(769, 513, 257, 0)
                        case 2: // 8-bit SDR promoted to 10-bit (msbTop2)
                            let r8 = UInt32((x * 4) & 0xFF), g8 = UInt32((y * 4) & 0xFF), b8 = UInt32(((x + y) * 2) & 0xFF)
                            px = pack10((r8 << 2) | (r8 >> 6), (g8 << 2) | (g8 >> 6), (b8 << 2) | (b8 >> 6), 3)
                        case 3: // constant non-top2 LSB (1, 2, 3)
                            let r8 = UInt32((x * 3 + 5) & 0xFF), g8 = UInt32((y * 3 + 7) & 0xFF), b8 = UInt32(((x ^ y) * 2 + 1) & 0xFF)
                            px = pack10((r8 << 2) | 1, (g8 << 2) | 2, (b8 << 2) | 3, 3)
                        case 4: // smooth true-10bit HDR gradient with 2-bit sub-LSB variation
                            let r = UInt32((x * 15 + y + Int(rng.next() & 3)) & 0x3FF)
                            let g = UInt32((y * 15 + x + Int(rng.next() & 3)) & 0x3FF)
                            let b = UInt32(((x + y) * 7 + Int(rng.next() & 3)) & 0x3FF)
                            px = pack10(r, g, b, 3)
                        default: // 4-level alpha + 16-color UI palette
                            let idx = UInt32(((x / 8) + (y / 8) * 3) & 15)
                            px = pack10(idx * 63 + 1, (15 - idx) * 61 + 2, idx * 59 + 3, UInt32((x + y) & 3))
                        }
                        w[base + y * 64 + x] = px
                    }
                }
            }
        }

        // 1. Tight batch encode + RustWebPDecoder 10-bit bit-exact decode + ImageIO MSB8 check.
        let batch = try #require(tight.withUnsafeBytes {
            encoder.encodeBatchTight(tiles: $0, count: tileCount, pixelFormat: .rgb10a2)
        })
        var lsbBuf = [UInt8](repeating: 0, count: (4096 * 6 + 7) / 8)
        var dec10 = [UInt8](repeating: 0, count: 16384)
        var decMSB = [UInt8](repeating: 0, count: 16384)
        for i in 0..<tileCount {
            let msbPayload = try #require(batch.payload(at: i), "10-bit tile \(i) should compress")
            let tileSlice = Array(tight[(i * 16384)..<((i + 1) * 16384)])
            let lsbInfo = try #require(tileSlice.withUnsafeBytes { src in
                lsbBuf.withUnsafeMutableBytes { dst in
                    RustWebP.extractRGB10A2LSB6(src: src, pixelCount: 4096, lsbDst: dst)
                }
            })
            if i == 2 { #expect(lsbInfo.lsbMode == 4) }
            if i == 3 { #expect(lsbInfo.lsbMode == 0 && lsbInfo.meta == ((1 << 4) | (2 << 2) | 3)) }

            var constByte = UInt8(truncatingIfNeeded: lsbInfo.meta)
            let dn: Int = dec10.withUnsafeMutableBytes { out in
                switch lsbInfo.lsbMode {
                case 4:
                    return decoder.decodeLosslessRGB10A2(
                        msb: msbPayload, lsbMode: 4, lsb: UnsafeRawBufferPointer(start: nil, count: 0),
                        width: tileW, height: tileH, dst: out)
                case 0:
                    return withUnsafeBytes(of: &constByte) { cb in
                        decoder.decodeLosslessRGB10A2(msb: msbPayload, lsbMode: 0, lsb: cb,
                                                      width: tileW, height: tileH, dst: out)
                    }
                default:
                    return lsbBuf.withUnsafeBytes { lb in
                        decoder.decodeLosslessRGB10A2(
                            msb: msbPayload, lsbMode: 1,
                            lsb: UnsafeRawBufferPointer(rebasing: lb[0..<lsbInfo.meta]),
                            width: tileW, height: tileH, dst: out)
                    }
                }
            }
            #expect(dn == 16384, "10-bit tile \(i) decode length")
            #expect(dec10 == tileSlice, "10-bit tile \(i) must round-trip bit-exact")

            // Apple ImageIO parity on opaque MSB8 tiles (tiles 0, 2, 3, 4 have A8 == 0xFF).
            if i != 1 && i != 5 {
                let mn = decMSB.withUnsafeMutableBytes {
                    decoder.decodeLossless(src: msbPayload, width: tileW, height: tileH, dst: $0)
                }
                #expect(mn == 16384)
                let io = try #require(Self.imageIODecodeBGRA(Array(msbPayload), width: tileW, height: tileH))
                #expect(io == decMSB, "Apple ImageIO MSB8 parity mismatch on 10-bit tile \(i)")
            }
        }

        // 2. Strided zero-copy page-aligned frame encode matches tight encode byte-for-byte.
        let frameW = tileCount * 64, frameH = 64
        let frameBytes = frameW * frameH * 4
        let alignedLen = (frameBytes + 16_383) & ~16_383
        let pageBuf = UnsafeMutableRawBufferPointer.allocate(byteCount: alignedLen, alignment: 16_384)
        defer { pageBuf.deallocate() }
        pageBuf.initializeMemory(as: UInt8.self, repeating: 0)
        tight.withUnsafeBytes { src in
            for t in 0..<tileCount {
                for row in 0..<64 {
                    pageBuf.baseAddress!.advanced(by: (row * frameW + t * 64) * 4)
                        .copyMemory(from: src.baseAddress!.advanced(by: t * 16384 + row * 256), byteCount: 256)
                }
            }
        }
        let coords = (0..<tileCount).map { (x: $0 * 64, y: 0) }
        let stridedBatch = try #require(coords.withUnsafeBufferPointer { xy in
            encoder.encodeBatchStrided(frame: UnsafeRawBufferPointer(pageBuf),
                                       bytesPerRow: frameW * 4, tileXY: xy, pixelFormat: .rgb10a2)
        })
        for i in 0..<tileCount {
            let a = try #require(batch.payload(at: i))
            let b = try #require(stridedBatch.payload(at: i))
            #expect(Array(a) == Array(b), "Strided RGB10A2 Metal output must match tight output on tile \(i)")
        }
    }
}
#endif
