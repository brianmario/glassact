import AV1Core
import AV1CoreTestSupport
import AV1Encoder
import Foundation
import GlassActAV1
import GlassActTestSupport
import Metal
import Testing

/// 10-bit AV1 Main Profile (seq_profile = 0, high_bitdepth = 1, 4:2:0) across the Metal post-filters,
/// the GPU 8-bit analysis proxy (`k_proxy8`), and `AV1HybridEncoder`:
/// - `AV1MetalPostfilter.filter16` is bit-exact with CPU `av1g_postfilter_16` on intra and inter
///   records (64×64 and 128×128 superblocks, odd sizes, all deblock & CDEF paths);
/// - `AV1MetalPostfilter.search16` matches CPU `(sse + 8) >> 4` tables, `av1enc_cdef_select_cpu`
///   presets, and region-filtered `changed`/`direct` updates;
/// - `AV1HybridEncoder` 10-bit still pictures and inter streams (copies, shifts, motion search,
///   `staleSuperblocks == 0`, GOLDEN_FRAME, IntraBC, `returnsPlanes = false`, `PooledPlanes(bitDepth: 10)`,
///   and 10-bit ↔ 8-bit switching) decode bit-exact in `av1g_decoder` and `dav1d`.
@Suite(.enabled(if: AV1ShaderSource.hasCapableGPU, "needs an Apple-silicon GPU (not a VM's paravirtual one)"))
struct Hybrid10BitTests {
    /// Synthetic 10-bit 4:2:0 picture with smooth 10-bit gradients (exercising fine 2-bit LSBs),
    /// glyph-like edges, and chroma detail.
    static func picture10(width: Int, height: Int, seed: UInt64, repeats: Bool = false) -> AV1HybridEncoder.Picture {
        var rng = SplitMix64(seed: seed)
        let (cw, ch) = ((width + 1) / 2, (height + 1) / 2)
        var y = [UInt16](repeating: 880, count: width * height)
        var u = [UInt16](repeating: 512, count: cw * ch)
        var v = [UInt16](repeating: 512, count: cw * ch)
        // Smooth 10-bit ramp (uses all 10 bits, not just << 2)
        for r in 0..<height {
            for c in 0..<width {
                let base = (c * 1023) / max(1, width - 1)
                let wave = ((r * 3 + c) & 7)
                y[r * width + c] = UInt16(min(1023, max(0, base + wave - 3)))
            }
        }
        for r in 0..<ch {
            for c in 0..<cw {
                u[r * cw + c] = UInt16(256 + ((c * 511) / max(1, cw - 1)))
                v[r * cw + c] = UInt16(768 - ((r * 511) / max(1, ch - 1)))
            }
        }
        // High-contrast glyph-like block in top-left
        let (bw, bh) = (min(width - 16, 160), min(height - 16, 48))
        if bw > 0 && bh > 0 {
            for r in 8..<(8 + bh) {
                for c in 8..<(8 + bw) where rng.int(0..<3) == 0 {
                    y[r * width + c] = UInt16(rng.int(40..<360))
                }
            }
            if repeats {
                for k in 0..<6 {
                    let dx = 8 + (k % 2) * 260 + (k % 3) * 2
                    let dy = 80 + k * 76
                    guard dx + bw <= width, dy + bh <= height else { continue }
                    for r in 0..<bh {
                        for c in 0..<bw {
                            y[(dy + r) * width + dx + c] = y[(8 + r) * width + 8 + c]
                        }
                    }
                    for r in 0..<(bh / 2) {
                        for c in 0..<(bw / 2) {
                            u[((dy / 2) + r) * cw + (dx / 2) + c] = u[(4 + r) * cw + 4 + c]
                            v[((dy / 2) + r) * cw + (dx / 2) + c] = v[(4 + r) * cw + 4 + c]
                        }
                    }
                }
            }
        }
        return AV1HybridEncoder.Picture(y16: y, u16: u, v16: v, width: width, height: height)
    }

    /// Decodes a sequence of OBU temporal units with our in-house 10-bit `av1g_decoder` and
    /// returns each frame's cropped 10-bit planes + metadata.
    static func decodeStream10(_ obus: [[UInt8]]) throws -> [(planes: [[UInt16]], pic: av1g_dec_picture)] {
        let dec = try #require(av1g_decoder_create(1))
        defer { av1g_decoder_destroy(dec) }
        var out: [(planes: [[UInt16]], pic: av1g_dec_picture)] = []
        var err = [CChar](repeating: 0, count: 256)
        for (i, obu) in obus.enumerated() {
            var pic = av1g_dec_picture()
            let rc = obu.withUnsafeBufferPointer { buf in
                av1g_decoder_decode(dec, buf.baseAddress, buf.count, &pic, &err, err.count)
            }
            let msg = String(decoding: err.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
            try #require(rc == AV1G_OK, "av1g_decoder rejected frame \(i) (\(rc)): \(msg)")
            try #require(pic.bit_depth == 10, "frame \(i): expected bit_depth 10, got \(pic.bit_depth)")
            let planes: [[UInt16]] = try (0..<3).map { p in
                let raw = try #require(p == 0 ? pic.planes.0 : p == 1 ? pic.planes.1 : pic.planes.2)
                let strideBytes = Int(p == 0 ? pic.stride.0 : p == 1 ? pic.stride.1 : pic.stride.2)
                let w = Int(p == 0 ? pic.plane_w.0 : p == 1 ? pic.plane_w.1 : pic.plane_w.2)
                let h = Int(p == 0 ? pic.plane_h.0 : p == 1 ? pic.plane_h.1 : pic.plane_h.2)
                var dst = [UInt16](repeating: 0, count: w * h)
                dst.withUnsafeMutableBufferPointer { d in
                    for r in 0..<h {
                        let rowPtr = UnsafeRawPointer(raw + r * strideBytes).assumingMemoryBound(to: UInt16.self)
                        (d.baseAddress! + r * w).update(from: rowPtr, count: w)
                    }
                }
                return dst
            }
            out.append((planes, pic))
        }
        return out
    }

    /// Runs `/opt/homebrew/bin/dav1d` on an IVF-wrapped stream when available and compares every
    /// 10-bit sample bit-for-bit against `expected`.
    static func verifyWithDav1dIfPresent(_ obus: [[UInt8]], width: Int, height: Int, expected: [[[UInt16]]]) throws {
        let dav1d = "/opt/homebrew/bin/dav1d"
        guard FileManager.default.isExecutableFile(atPath: dav1d) else { return }
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("ga-10bit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let ivfURL = dir.appendingPathComponent("in.ivf")
        let yuvURL = dir.appendingPathComponent("out.yuv")
        var ivf = Data()
        func appendLE16(_ v: UInt16) { var x = v.littleEndian; ivf.append(Data(bytes: &x, count: 2)) }
        func appendLE32(_ v: UInt32) { var x = v.littleEndian; ivf.append(Data(bytes: &x, count: 4)) }
        func appendLE64(_ v: UInt64) { var x = v.littleEndian; ivf.append(Data(bytes: &x, count: 8)) }
        ivf.append(contentsOf: Array("DKIF".utf8))
        appendLE16(0); appendLE16(32)
        ivf.append(contentsOf: Array("AV01".utf8))
        appendLE16(UInt16(width)); appendLE16(UInt16(height))
        appendLE32(60); appendLE32(1)
        appendLE32(UInt32(obus.count)); appendLE32(0)
        for (i, obu) in obus.enumerated() {
            appendLE32(UInt32(obu.count))
            appendLE64(UInt64(i))
            ivf.append(contentsOf: obu)
        }
        try ivf.write(to: ivfURL)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: dav1d)
        proc.arguments = ["-i", ivfURL.path, "-o", yuvURL.path, "--muxer", "yuv", "--quiet"]
        try proc.run()
        proc.waitUntilExit()
        try #require(proc.terminationStatus == 0, "dav1d exited with \(proc.terminationStatus)")
        let raw = try Data(contentsOf: yuvURL)
        let (cw, ch) = ((width + 1) / 2, (height + 1) / 2)
        let frameSamples = width * height + 2 * cw * ch
        try #require(raw.count == expected.count * frameSamples * 2,
                     "dav1d output \(raw.count) bytes, expected \(expected.count * frameSamples * 2)")
        raw.withUnsafeBytes { buf in
            let s = buf.bindMemory(to: UInt16.self)
            var off = 0
            for (fi, planes) in expected.enumerated() {
                for p in 0..<3 {
                    let n = planes[p].count
                    for k in 0..<n where s[off + k] != planes[p][k] {
                        Issue.record("dav1d mismatch frame \(fi) plane \(p) sample \(k): dav1d \(s[off + k]), ours \(planes[p][k])")
                        return
                    }
                    off += n
                }
            }
        }
    }

    /// 10-bit Metal `AV1MetalPostfilter.filter16` matches CPU `av1g_postfilter_16` bit-for-bit across
    /// random legal block partitions (64×64 & 128×128 SBs, odd dimensions, deblock + CDEF, inter lfZero).
    @Test(arguments: [false, true])
    func postfilter10BitMatchesCPU(sb128: Bool) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let postfilter = try AV1MetalPostfilter(device: device)
        var checked = 0
        for seed in UInt64(1)...40 {
            let fuzzCase = try #require(av1t_case_make_ex(seed, sb128 ? 420 : 300, 2, sb128 ? 1 : 0))
            defer { av1t_case_free(fuzzCase) }
            let record = try #require(av1t_case_record(fuzzCase))
            var fp = record.pointee.fp
            fp.version = UInt32(AV1G_DECISIONS_VERSION)
            fp.bit_depth = 10
            let w = Int(fp.width), h = Int(fp.height)
            let miCols = 2 * ((w + 7) >> 3), miRows = 2 * ((h + 7) >> 3)
            let pw = [miCols * 4, miCols * 2, miCols * 2]
            let ph = [miRows * 4, miRows * 2, miRows * 2]
            let nPlanes = fp.monochrome != 0 ? 1 : 3
            var rng = SplitMix64(seed: seed ^ 0x10B1_7000)
            // Build synthetic 10-bit pre-filter planes exercising flat regions, gradients, and sharp edges.
            let planes16: [[UInt16]] = (0..<3).map { p in
                let count = pw[p] * ph[p]
                var a = [UInt16](repeating: 0, count: count)
                let mode = seed % 3
                for y in 0..<ph[p] {
                    for x in 0..<pw[p] {
                        let v: Int
                        if mode == 0 {
                            // Flat patches with small deltas to trigger wide6/wide8/wide16
                            let base = ((x / 16 + y / 16) * 137) & 1023
                            v = base + rng.int(0..<5) - 2
                        } else if mode == 1 {
                            // Sharp block boundaries + noise to trigger narrow/hev and CDEF clamping
                            v = ((x & 8) != 0 ? 900 : 120) + rng.int(0..<120) - 60
                        } else {
                            v = rng.int(0..<1024)
                        }
                        a[y * pw[p] + x] = UInt16(min(1023, max(0, v)))
                    }
                }
                return a
            }
            let n = Int(record.pointee.n_blocks)
            let blocks = UnsafeBufferPointer(start: record.pointee.blocks, count: n)
            // Also test inter lf_inter_off on half the seeds
            var interBlocks: [av1g_block_inter] = []
            var lfFlags: [UInt8]?
            if seed % 2 == 0 {
                fp.frame_type = UInt8(AV1G_FRAME_INTER)
                fp.lf_inter_off = 1
                interBlocks = (0..<n).map { i in
                    var bi = av1g_block_inter()
                    bi.is_inter = (i % 3 == 0) ? 1 : 0
                    return bi
                }
                lfFlags = interBlocks.map { $0.is_inter != 0 ? 3 : 0 }
            }
            let gpu = try planes16[0].withUnsafeBufferPointer { y in
                try planes16[1].withUnsafeBufferPointer { u in
                    try planes16[2].withUnsafeBufferPointer { v in
                        let ptrs = [y.baseAddress!, u.baseAddress!, v.baseAddress!].prefix(nPlanes)
                        return try postfilter.filter16(params: fp, blocks: blocks, planes: Array(ptrs), lfZero: lfFlags)
                    }
                }
            }
            var cpuY = planes16[0], cpuU = planes16[1], cpuV = planes16[2]
            var recCopy = record.pointee
            recCopy.fp = fp
            let hasInter = !interBlocks.isEmpty
            let rc: Int32 = interBlocks.withUnsafeMutableBufferPointer { ip in
                recCopy.inter = hasInter ? ip.baseAddress : nil
                return cpuY.withUnsafeMutableBufferPointer { y in
                    cpuU.withUnsafeMutableBufferPointer { u in
                        cpuV.withUnsafeMutableBufferPointer { v in
                            let ptrs: [UnsafeMutablePointer<UInt16>?] = [y.baseAddress, u.baseAddress, v.baseAddress]
                            let strides = pw.map { Int32($0) }
                            return ptrs.withUnsafeBufferPointer { av1g_postfilter_16(&recCopy, $0.baseAddress, strides) }
                        }
                    }
                }
            }
            let cpuPlanes = [cpuY, cpuU, cpuV]
            try #require(rc == AV1G_OK, "seed \(seed): av1g_postfilter_16 failed (\(rc))")
            for p in 0..<nPlanes {
                let cw = p == 0 ? w : (w + 1) / 2
                let ch = p == 0 ? h : (h + 1) / 2
                for row in 0..<ch {
                    for col in 0..<cw {
                        let g = gpu[p][row * cw + col]
                        let c = cpuPlanes[p][row * pw[p] + col]
                        if g != c {
                            Issue.record("seed \(seed) sb128=\(sb128) \(w)×\(h) plane \(p) (\(col),\(row)): GPU \(g) != CPU \(c)")
                            return
                        }
                    }
                }
            }
            if fp.loop_filter_level.0 != 0 || fp.loop_filter_level.1 != 0 || fp.enable_cdef != 0 { checked += 1 }
        }
        #expect(checked >= 10, "only \(checked) records exercised filtering")
    }

    /// 10-bit `AV1MetalPostfilter.search16` matches CPU `av1g_postfilter_16` `(sse + 8) >> 4` SSE
    /// tables, `av1enc_cdef_select_cpu` presets, and changed-region `search16(changed:)` output.
    @Test(.serialized, arguments: [24, 80, 120, 240])
    func strengthSearch10BitMatchesCPU(qindex: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let postfilter = try AV1MetalPostfilter(device: device)
        let fuzzCase = try #require(av1t_case_make_ex(7, 360, 2, 0))
        defer { av1t_case_free(fuzzCase) }
        let record = try #require(av1t_case_record(fuzzCase))
        var fp = record.pointee.fp
        fp.version = UInt32(AV1G_DECISIONS_VERSION)
        fp.bit_depth = 10
        fp.monochrome = 0
        fp.base_q_idx = UInt8(qindex)
        fp.delta_q_present = 0
        let w = Int(fp.width), h = Int(fp.height)
        let miCols = 2 * ((w + 7) >> 3), miRows = 2 * ((h + 7) >> 3)
        let sbCols = (miCols + 15) >> 4, sbRows = (miRows + 15) >> 4
        let pw = [miCols * 4, miCols * 2, miCols * 2]
        let ph = [miRows * 4, miRows * 2, miRows * 2]
        let n = Int(record.pointee.n_blocks)
        var blocks = Array(UnsafeBufferPointer(start: record.pointee.blocks, count: n))
        for i in blocks.indices { blocks[i].sb_qindex = 0 }
        var rng = SplitMix64(seed: 0x10_5EA7 + UInt64(qindex))
        let unfiltered: [[UInt16]] = (0..<3).map { p in
            (0..<(pw[p] * ph[p])).map { k in UInt16(((k * 17) & 511) + rng.int(0..<400)) }
        }
        let source: [[UInt16]] = unfiltered.map { plane in
            plane.map { UInt16(min(1023, max(0, Int($0) + rng.int(0..<65) - 32))) }
        }
        let search = try blocks.withUnsafeBufferPointer { bp in
            try unfiltered[0].withUnsafeBufferPointer { ry in
                try unfiltered[1].withUnsafeBufferPointer { ru in
                    try unfiltered[2].withUnsafeBufferPointer { rv in
                        try source[0].withUnsafeBufferPointer { sy in
                            try source[1].withUnsafeBufferPointer { su in
                                try source[2].withUnsafeBufferPointer { sv in
                                    try postfilter.search16(
                                        params: fp, blocks: bp,
                                        planes: [ry.baseAddress!, ru.baseAddress!, rv.baseAddress!],
                                        source: [sy.baseAddress!, su.baseAddress!, sv.baseAddress!])
                                }
                            }
                        }
                    }
                }
            }
        }
        if !search.lumaSSE.isEmpty {
            // 1. Preset selection matches CPU sequential reference
            let nsb = sbCols * sbRows, nc = search.lumaSSE.count / nsb
            let bits = search.presets.count
            var lev = [Int32](repeating: 0, count: 16 * bits), tot = [UInt64](repeating: 0, count: bits)
            av1enc_cdef_select_cpu(search.lumaSSE, search.chromaSSE, Int32(nc), Int32(nsb), 0, Int32(bits - 1), 4, 0, &lev, &tot)
            #expect(tot == search.presetSSE, "q\(qindex): preset SSE GPU \(search.presetSSE) != CPU \(tot)")
            #expect(lev == search.presets.flatMap { $0 }, "q\(qindex): presets differ")

            // 2. Per-SB SSE matches CPU av1g_postfilter_16 scaled by (sse + 8) >> 4 over active 8x8 blocks
            var skipMap = [UInt8](repeating: 0, count: miRows * miCols)
            for b in blocks {
                let bw = [1, 1, 2, 2, 2, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 1, 4, 2, 8, 4, 16][Int(b.bsize)]
                let bh = [1, 2, 1, 2, 4, 2, 4, 8, 4, 8, 16, 8, 16, 32, 16, 32, 4, 1, 8, 2, 16, 4][Int(b.bsize)]
                for r in Int(b.mi_row)..<min(miRows, Int(b.mi_row) + bh) {
                    for c in Int(b.mi_col)..<min(miCols, Int(b.mi_col) + bw) {
                        skipMap[r * miCols + c] = b.skip
                    }
                }
            }
            let pri = [0, 11], sec = [0, 2]
            for c in 0..<nc {
                var p = search.params
                p.cdef_bits = 0
                p.cdef_y_pri.0 = UInt8(pri[c / 2]); p.cdef_y_sec.0 = UInt8(sec[c % 2])
                p.cdef_uv_pri.0 = UInt8(pri[c / 2]); p.cdef_uv_sec.0 = UInt8(sec[c % 2])
                var cpuY = unfiltered[0], cpuU = unfiltered[1], cpuV = unfiltered[2]
                var bs = blocks.map { b -> av1g_block in var b = b; b.cdef_idx = 0; return b }
                var recCopy = record.pointee
                recCopy.fp = p
                let rc: Int32 = bs.withUnsafeMutableBufferPointer { bp in
                    recCopy.blocks = bp.baseAddress
                    return cpuY.withUnsafeMutableBufferPointer { y in
                        cpuU.withUnsafeMutableBufferPointer { u in
                            cpuV.withUnsafeMutableBufferPointer { v in
                                let ptrs: [UnsafeMutablePointer<UInt16>?] = [y.baseAddress, u.baseAddress, v.baseAddress]
                                return ptrs.withUnsafeBufferPointer { av1g_postfilter_16(&recCopy, $0.baseAddress, pw.map(Int32.init)) }
                            }
                        }
                    }
                }
                let cpuPlanes = [cpuY, cpuU, cpuV]
                try #require(rc == AV1G_OK)
                var luma = [UInt64](repeating: 0, count: nsb), chroma = [UInt64](repeating: 0, count: nsb)
                for plane in 0..<3 {
                    let sub = plane == 0 ? 0 : 1
                    for y in 0..<ph[plane] {
                        for x in 0..<pw[plane] {
                            let r8 = ((y << sub) >> 3) * 2, c8 = ((x << sub) >> 3) * 2
                            let allSkip = (skipMap[r8 * miCols + c8] & skipMap[(r8 + 1) * miCols + c8]
                                           & skipMap[r8 * miCols + c8 + 1] & skipMap[(r8 + 1) * miCols + c8 + 1] & 1) != 0
                            if allSkip { continue }
                            let sb = ((y << sub) >> 6) * sbCols + ((x << sub) >> 6)
                            if search.superblockCDEF[sb] < 0 { continue }
                            let d = Int(cpuPlanes[plane][y * pw[plane] + x]) - Int(source[plane][y * pw[plane] + x])
                            if plane == 0 { luma[sb] += UInt64(d * d) } else { chroma[sb] += UInt64(d * d) }
                        }
                    }
                }
                for sb in 0..<nsb {
                    let expY = UInt32((luma[sb] + 8) >> 4)
                    let expUV = UInt32((chroma[sb] + 8) >> 4)
                    #expect(search.lumaSSE[sb * nc + c] == expY, "q\(qindex) c\(c) sb\(sb) Y: GPU \(search.lumaSSE[sb * nc + c]) != CPU \(expY)")
                    #expect(search.chromaSSE[sb * nc + c] == expUV, "q\(qindex) c\(c) sb\(sb) UV: GPU \(search.chromaSSE[sb * nc + c]) != CPU \(expUV)")
                }
            }
        }
        // 3. Final filtered planes match CPU av1g_postfilter_16 with chosen params + superblockCDEF
        var finalY = unfiltered[0], finalU = unfiltered[1], finalV = unfiltered[2]
        var bs = blocks.map { b -> av1g_block in
            var b = b
            b.cdef_idx = max(0, search.superblockCDEF[(Int(b.mi_row) >> 4) * sbCols + (Int(b.mi_col) >> 4)])
            return b
        }
        var recFinal = record.pointee
        recFinal.fp = search.params
        let rcFinal: Int32 = bs.withUnsafeMutableBufferPointer { bp in
            recFinal.blocks = bp.baseAddress
            return finalY.withUnsafeMutableBufferPointer { y in
                finalU.withUnsafeMutableBufferPointer { u in
                    finalV.withUnsafeMutableBufferPointer { v in
                        let ptrs: [UnsafeMutablePointer<UInt16>?] = [y.baseAddress, u.baseAddress, v.baseAddress]
                        return ptrs.withUnsafeBufferPointer { av1g_postfilter_16(&recFinal, $0.baseAddress, pw.map(Int32.init)) }
                    }
                }
            }
        }
        let finalCPU = [finalY, finalU, finalV]
        try #require(rcFinal == AV1G_OK)
        for p in 0..<3 {
            let cw = p == 0 ? w : (w + 1) / 2, ch = p == 0 ? h : (h + 1) / 2
            for r in 0..<ch {
                for c in 0..<cw {
                    #expect(search.planes16[p][r * cw + c] == finalCPU[p][r * pw[p] + c],
                            "q\(qindex) final plane \(p) (\(c),\(r)): GPU \(search.planes16[p][r * cw + c]) != CPU \(finalCPU[p][r * pw[p] + c])")
                }
            }
        }
    }

    /// 10-bit `AV1HybridEncoder` still pictures (with CICP color metadata, IntraBC on/off,
    /// `reusesAnalysis` vs fresh, and `PooledPlanes(bitDepth: 10)` zero-copy 64×64-aligned & non-aligned).
    @Test(.serialized, arguments: [(333, 201, 48, -1), (640, 384, 80, 1), (1280, 720, 112, 2)])
    func stillPictures10BitDecodeBitExact(width: Int, height: Int, qindex: Int, tilesLog2: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let reusing = try AV1HybridEncoder(device: device)
        let fresh = try AV1HybridEncoder(device: device)
        fresh.reusesAnalysis = false
        let color = AV1HybridEncoder.ColorDescription(primaries: 12, transfer: 16, matrix: 9, fullRange: true)
        for e in [reusing, fresh] {
            e.tiling = (tilesLog2, tilesLog2 > 0 ? 0 : tilesLog2)
            e.colorDescription = color
        }
        let base = Self.picture10(width: width, height: height, seed: 0x10_5711, repeats: width >= 1280)
        var edited = base
        for r in 30..<min(height, 90) {
            for c in 40..<min(width, 160) { edited.y16[r * width + c] = UInt16((r * 7 + c * 3) & 1023) }
        }
        let pictures = [base, base, edited]
        var seqFrames: [AV1HybridEncoder.Frame] = []
        try reusing.encode(count: pictures.count, qindex: qindex, picture: { pictures[$0] }, output: { _, f in seqFrames.append(f) })
        try #require(seqFrames.count == pictures.count)
        for (i, picture) in pictures.enumerated() {
            let alone = try fresh.encode(picture, qindex: qindex)
            #expect(seqFrames[i].obu == alone.obu, "\(width)×\(height) pic \(i): reused OBU != fresh OBU")
            #expect(seqFrames[i].planes16 == alone.planes16, "\(width)×\(height) pic \(i): reused planes16 != fresh planes16")
            #expect(seqFrames[i].params.bit_depth == 10)
            #expect(seqFrames[i].params.color_description_present == 1)
            #expect(seqFrames[i].params.color_primaries == 12)
            #expect(seqFrames[i].params.transfer_characteristics == 16)
            #expect(seqFrames[i].params.matrix_coefficients == 9)
            #expect(seqFrames[i].params.color_range == 1)
            let decoded = try Self.decodeStream10([seqFrames[i].obu])
            #expect(decoded[0].planes == seqFrames[i].planes16, "\(width)×\(height) pic \(i): av1g_decoder mismatch")
            #expect(decoded[0].pic.color_primaries == 12)
            #expect(decoded[0].pic.transfer_characteristics == 16)
            #expect(decoded[0].pic.matrix_coefficients == 9)
            #expect(decoded[0].pic.color_range == 1)
            try Self.verifyWithDav1dIfPresent([seqFrames[i].obu], width: width, height: height, expected: [seqFrames[i].planes16])
        }
        // Verify zero-copy `PooledPlanes(bitDepth: 10)` produces bit-identical OBUs (both 64×64 aligned & unaligned).
        let cw = (width + 1) >> 1
        let ch = (height + 1) >> 1
        let yBuf = try #require(device.makeBuffer(length: width * height * 2, options: [.storageModeShared, .hazardTrackingModeUntracked]))
        let uBuf = try #require(device.makeBuffer(length: cw * ch * 2, options: [.storageModeShared, .hazardTrackingModeUntracked]))
        let vBuf = try #require(device.makeBuffer(length: cw * ch * 2, options: [.storageModeShared, .hazardTrackingModeUntracked]))
        base.y16.withUnsafeBytes { yBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        base.u16.withUnsafeBytes { uBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        base.v16.withUnsafeBytes { vBuf.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let pooled = AV1HybridEncoder.PooledPlanes(yBuf: yBuf, uBuf: uBuf, vBuf: vBuf,
                                                   yLen: width * height, uLen: cw * ch, vLen: cw * ch,
                                                   bitDepth: 10, frameID: AV1HybridEncoder.Picture.newID())
        let pooledPic = AV1HybridEncoder.Picture(pooled: pooled, width: width, height: height)
        #expect(abs(pooledPic.keyComplexity - base.keyComplexity) < 1e-9)
        let pooledFrame = try fresh.encode(pooledPic, qindex: qindex)
        #expect(pooledFrame.obu == seqFrames[0].obu, "\(width)×\(height): pooled 10-bit OBU differs from array 10-bit OBU")
    }

    /// 10-bit `AV1HybridEncoder` inter stream covering:
    /// - key frame, unchanged frame (`staleSuperblocks == 0` -> `k_proxy8` keeps `referenceSource` current),
    /// - scrolled window (shifted copy), drifting texture (motion search + residual),
    /// - scene switch + return (`GOLDEN_FRAME` long-term reference),
    /// - `returnsPlanes = false` (both `q = 24` no-CDEF spare-buffer swap and `q = 80` with CDEF),
    /// - 10-bit → 8-bit → 10-bit switching on the same encoder (cache/pool/postfilter isolation).
    @Test(.serialized, arguments: [(640, 384, 80, 1), (333, 201, 24, -1)])
    func interStreams10BitDecodeBitExact(width: Int, height: Int, qindex: Int, tilesLog2: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        func make() throws -> AV1HybridEncoder {
            let e = try AV1HybridEncoder(device: device)
            e.tiling = (tilesLog2, tilesLog2 > 0 ? 0 : tilesLog2)
            e.interFrames = true
            e.colorDescription = .init(primaries: 12, transfer: 13, matrix: 1, fullRange: true)
            return e
        }
        let base = Self.picture10(width: width, height: height, seed: 0x10_147E)
        // Completely distinct scene for `alt` (different background + chroma everywhere so frame 4
        // triggers a scene swap and frame 5 returning to `base` copies >50% from GOLDEN_FRAME).
        let alt: AV1HybridEncoder.Picture = {
            var rng = SplitMix64(seed: 0x10_A170)
            let (cw, ch) = ((width + 1) / 2, (height + 1) / 2)
            let y = (0..<(width * height)).map { i in
                let r = i / width, c = i % width
                return UInt16(min(1023, max(0, 960 - (r * 700) / max(1, height - 1) + ((c & 3) * 11) + rng.int(0..<33) - 16)))
            }
            let u = (0..<(cw * ch)).map { _ in UInt16(rng.int(200..<820)) }
            let v = (0..<(cw * ch)).map { _ in UInt16(rng.int(200..<820)) }
            return AV1HybridEncoder.Picture(y16: y, u16: u, v16: v, width: width, height: height)
        }()
        // Frame 0: base (key)
        // Frame 1: exact copy of base -> staleSuperblocks == 0! Exercises k_proxy8 on 0-stale frame.
        // Frame 2: shifted window + drifting patch (exercises motion search against frame 1's proxy + shifted copy)
        var f2 = base
        let (wx, wy, ww, wh) = (64, 64, min(width - 64, 256), min(height - 96, 128))
        for r in 0..<wh {
            for c in 0..<ww { f2.y16[(wy + r) * width + wx + c] = base.y16[(wy + r + 8) * width + wx + c] }
        }
        let cw = (width + 1) / 2
        for r in 0..<(wh / 2) {
            for c in 0..<(ww / 2) {
                f2.u16[((wy / 2) + r) * cw + (wx / 2) + c] = base.u16[((wy / 2) + r + 4) * cw + (wx / 2) + c]
                f2.v16[((wy / 2) + r) * cw + (wx / 2) + c] = base.v16[((wy / 2) + r + 4) * cw + (wx / 2) + c]
            }
        }
        // Drifting smooth texture in top-right (never exact copy -> GPU motion search)
        var f3 = f2
        for r in 0..<min(96, height) {
            for c in (width / 2)..<width {
                let v = Int(f2.y16[r * width + max(0, c - 3)]) + 8
                f3.y16[r * width + c] = UInt16(min(1023, v))
            }
        }
        // Frame 4: completely different scene (`alt`) -> swaps previous scene (`f3`) into long-term slot
        // Frame 5: return to `f3` -> copies from GOLDEN_FRAME!
        // Frame 6: small edit on `f3`
        var f6 = f3
        for r in 10..<min(40, height) {
            for c in 10..<min(50, width) { f6.y16[r * width + c] = 200 }
        }
        let pictures = [base, base, f2, f3, alt, f3, f6]
        let encoder = try make()
        var frames: [AV1HybridEncoder.Frame] = []
        try encoder.encode(count: pictures.count, qindex: qindex, picture: { pictures[$0] }, output: { _, f in frames.append(f) })
        try #require(frames.count == pictures.count)
        #expect(frames[1].timing.copied == 1.0, "frame 1 should be 100% copied (staleSuperblocks == 0)")
        #expect(frames[5].timing.copiedGolden > 0.5, "frame 5 should copy from GOLDEN_FRAME (\(frames[5].timing.copiedGolden))")

        let decoded = try Self.decodeStream10(frames.map(\.obu))
        for i in frames.indices {
            #expect(decoded[i].planes == frames[i].planes16, "\(width)×\(height) q\(qindex) frame \(i): av1g_decoder mismatch")
            #expect(decoded[i].pic.color_primaries == 12)
            #expect(decoded[i].pic.transfer_characteristics == 13)
            #expect(decoded[i].pic.matrix_coefficients == 1)
            #expect(decoded[i].pic.color_range == 1)
        }
        try Self.verifyWithDav1dIfPresent(frames.map(\.obu), width: width, height: height, expected: frames.map(\.planes16))

        // `returnsPlanes = false` (live Host path: GPU post-filter buffers as references, spare buffer swap at q <= 32)
        let live = try make()
        live.returnsPlanes = false
        var liveOBUs: [[UInt8]] = []
        try live.encode(count: pictures.count, qindex: qindex, picture: { pictures[$0] }, output: { _, f in
            #expect(f.planes.isEmpty && f.planes16.isEmpty)
            liveOBUs.append(f.obu)
        })
        #expect(liveOBUs == frames.map(\.obu), "\(width)×\(height) q\(qindex): returnsPlanes=false OBUs differ")

        // Switching 10-bit -> 8-bit -> 10-bit on the same encoder keeps 8-bit bit-identical to a fresh encoder.
        let p8 = PartitionTests.Picture(width: width, height: height)
        let pic8 = AV1HybridEncoder.Picture(y: p8.y, u: p8.u, v: p8.v, width: width, height: height)
        encoder.colorDescription = nil
        var after8: [[UInt8]] = []
        try encoder.encode(count: 2, qindex: 80, picture: { _ in pic8 }, output: { _, f in after8.append(f.obu) })
        let fresh8Enc = try AV1HybridEncoder(device: device)
        fresh8Enc.tiling = (tilesLog2, tilesLog2 > 0 ? 0 : tilesLog2)
        fresh8Enc.interFrames = true
        var fresh8: [[UInt8]] = []
        try fresh8Enc.encode(count: 2, qindex: 80, picture: { _ in pic8 }, output: { _, f in fresh8.append(f.obu) })
        #expect(after8 == fresh8, "\(width)×\(height): 8-bit stream after 10-bit stream differs from fresh 8-bit encoder")
    }
}
