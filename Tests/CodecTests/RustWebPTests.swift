import Foundation
import Testing
import GlassActCodec
import GlassActTestSupport
import libwebp

/// Differential & fuzz verification of Glass Act's in-house Rust WebP decoder
/// (`rust/webp` via `RustWebP`) against vendored `libwebp` v1.6.0.
///
/// Every test asserts 100% BIT-EXACT BGRA equality with `libwebp`'s decoder
/// across:
/// - Lossless VP8L: all `FuzzImage`s, odd/edge/large sizes, all efforts 0...9,
///   opaque + translucent alpha, palette sizes 1...256 (1/2/4/8-bit packing),
///   color cache, meta-Huffman groups, and LZ77 2D distances.
/// - Lossy VP8 intra + VP8X/ALPH: all `FuzzImage`s, odd/edge/large sizes,
///   qualities 10...100, opaque and semi-transparent inputs (exercising normal
///   & simple loop filters, multi-partition/segment headers, BT.601 fancy
///   upsampling, and raw/VP8L + filtered `ALPH` chunks).
/// - INV-6 hostile input fuzzing (`WebPMutator` + `GuardedDecode` canaries).
@Suite struct RustWebPTests {
    static let sizes: [(Int, Int)] = [
        (1, 1), (2, 2), (3, 5), (7, 13), (8, 8), (15, 17), (16, 16),
        (17, 64), (64, 1), (1, 64), (36, 6), (64, 14), (64, 64),
        (127, 93), (256, 128), (512, 64),
    ]

    /// Direct vendored `libwebp` lossless encode oracle (`exact = 1`), independent of `WebPTile`'s active backend.
    private static func libwebpEncodeLossless(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        effort: Int32, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard let srcBase = src.baseAddress, src.count >= width * height * 4,
              let dstBase = dst.baseAddress else { return 0 }
        var config = WebPConfig()
        guard WebPConfigInit(&config) != 0,
              WebPConfigLosslessPreset(&config, effort) != 0 else { return 0 }
        config.exact = 1
        var pic = WebPPicture()
        guard WebPPictureInit(&pic) != 0 else { return 0 }
        defer { WebPPictureFree(&pic) }
        pic.width = Int32(width)
        pic.height = Int32(height)
        pic.use_argb = 1
        guard WebPPictureImportBGRA(&pic, srcBase.assumingMemoryBound(to: UInt8.self), Int32(width * 4)) != 0 else {
            return 0
        }
        var writer = WebPMemoryWriter()
        WebPMemoryWriterInit(&writer)
        defer { WebPMemoryWriterClear(&writer) }
        let ok = withUnsafeMutablePointer(to: &writer) { ptr -> Bool in
            pic.writer = WebPMemoryWrite
            pic.custom_ptr = UnsafeMutableRawPointer(ptr)
            return WebPEncode(&config, &pic) != 0
        }
        guard ok, writer.size > 0, writer.size <= dst.count else { return 0 }
        dstBase.copyMemory(from: writer.mem, byteCount: writer.size)
        return writer.size
    }

    /// Direct vendored `libwebp` lossy encode oracle (`method = 4`), independent of `WebPTile`'s active backend.
    private static func libwebpEncodeLossy(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        quality: Float, dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard let srcBase = src.baseAddress, src.count >= width * height * 4,
              let dstBase = dst.baseAddress else { return 0 }
        var config = WebPConfig()
        guard WebPConfigInit(&config) != 0,
              WebPConfigPreset(&config, WEBP_PRESET_DEFAULT, quality) != 0 else { return 0 }
        config.method = 4
        var pic = WebPPicture()
        guard WebPPictureInit(&pic) != 0 else { return 0 }
        defer { WebPPictureFree(&pic) }
        pic.width = Int32(width)
        pic.height = Int32(height)
        guard WebPPictureImportBGRA(&pic, srcBase.assumingMemoryBound(to: UInt8.self), Int32(width * 4)) != 0 else {
            return 0
        }
        var writer = WebPMemoryWriter()
        WebPMemoryWriterInit(&writer)
        defer { WebPMemoryWriterClear(&writer) }
        let ok = withUnsafeMutablePointer(to: &writer) { ptr -> Bool in
            pic.writer = WebPMemoryWrite
            pic.custom_ptr = UnsafeMutableRawPointer(ptr)
            return WebPEncode(&config, &pic) != 0
        }
        guard ok, writer.size > 0, writer.size <= dst.count else { return 0 }
        dstBase.copyMemory(from: writer.mem, byteCount: writer.size)
        return writer.size
    }

    /// Direct vendored `libwebp` decode oracle, independent of `WebPTile`'s active backend.
    private static func libwebpDecode(
        src: UnsafeRawBufferPointer, width: Int, height: Int,
        dst: UnsafeMutableRawBufferPointer, requireLossless: Bool
    ) -> Int {
        guard let srcBase = src.baseAddress, src.count > 0,
              let dstBase = dst.baseAddress else { return 0 }
        var features = WebPBitstreamFeatures()
        guard WebPGetFeatures(srcBase.assumingMemoryBound(to: UInt8.self), src.count,
                              &features) == VP8_STATUS_OK,
              Int(features.width) == width, Int(features.height) == height,
              features.has_animation == 0,
              !requireLossless || features.format == 2
        else { return 0 }
        let byteCount = width * height * 4
        guard dst.count >= byteCount else { return 0 }
        guard WebPDecodeBGRAInto(srcBase.assumingMemoryBound(to: UInt8.self), src.count,
                                 dstBase.assumingMemoryBound(to: UInt8.self), byteCount,
                                 Int32(width * 4)) != nil else { return 0 }
        return byteCount
    }

    @Test func losslessBitExactAcrossAllImagesSizesAndEfforts() {
        var rng = SplitMix64(seed: 0x2026_1204_0001)
        var encBuf = [UInt8](repeating: 0, count: 512 * 128 * 4 * 2 + 4096)
        var rustOut = [UInt8](repeating: 0, count: 512 * 128 * 4)
        var libOut = [UInt8](repeating: 0, count: 512 * 128 * 4)
        let decoder = RustWebPDecoder()
        var checked = 0

        for (si, (w, h)) in Self.sizes.enumerated() {
            for (ii, image) in FuzzImage.allCases.enumerated() {
                var px = image.pixels(width: w, height: h, &rng)
                // Also test non-opaque alpha on half the cases to exercise VP8L alpha channel.
                if (si + ii) % 2 == 1 {
                    for p in 0..<(w * h) {
                        px[p * 4 + 3] = UInt8((p * 37 + si * 13) & 0xFF)
                    }
                }
                // Sweep all efforts 0...9 across the matrix; full sweep on 64x64 and 127x93.
                let efforts: [Int32] = (w == 64 && h == 64) || (w == 127 && h == 93)
                    ? [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
                    : [Int32((si + ii) % 10), Int32((si + ii + 4) % 10)]
                for effort in efforts {
                    let n = px.withUnsafeBytes { src in
                        encBuf.withUnsafeMutableBytes { dst in
                            Self.libwebpEncodeLossless(src: src, width: w, height: h, effort: effort, dst: dst)
                        }
                    }
                    guard n > 0 else { continue }
                    let byteCount = w * h * 4

                    // Probe must match exact dims and lossless format.
                    let feat = encBuf.prefix(n).withUnsafeBytes { RustWebP.probe($0) }
                    #expect(feat?.width == w && feat?.height == h && feat?.format == 2 && feat?.hasAnimation == false,
                            "probe mismatch \(image) \(w)x\(h) effort=\(effort)")

                    // Fill outputs with distinct patterns to catch unwritten bytes.
                    for k in 0..<byteCount { rustOut[k] = 0xAA; libOut[k] = 0x55 }

                    let rn = encBuf.prefix(n).withUnsafeBytes { src in
                        rustOut.withUnsafeMutableBytes { dst in
                            decoder.decodeLossless(src: src, width: w, height: h, dst: dst)
                        }
                    }
                    let ln = encBuf.prefix(n).withUnsafeBytes { src in
                        libOut.withUnsafeMutableBytes { dst in
                            Self.libwebpDecode(src: src, width: w, height: h, dst: dst, requireLossless: true)
                        }
                    }
                    #expect(rn == byteCount && ln == byteCount,
                            "decode failed \(image) \(w)x\(h) effort=\(effort): rust=\(rn) lib=\(ln)")
                    if rn == byteCount && ln == byteCount {
                        let exactLib = rustOut.prefix(byteCount).elementsEqual(libOut.prefix(byteCount))
                        let exactSrc = rustOut.prefix(byteCount).elementsEqual(px)
                        if !exactLib || !exactSrc {
                            let firstDiff = (0..<byteCount).first { rustOut[$0] != px[$0] } ?? -1
                            Issue.record("VP8L mismatch \(image) \(w)x\(h) effort=\(effort) firstDiff=\(firstDiff)")
                            return
                        }
                        checked += 1
                    }
                }
            }
        }
        #expect(checked >= 150, "expected >= 150 lossless cases, checked \(checked)")
    }

    @Test func losslessColorIndexingPackingModesBitExact() {
        // Specifically construct images with 1, 2, 3, 4, 15, 16, 17, 64, 200, 256 unique colors
        // to force libwebp's color-indexing transform across 1-bit, 2-bit, 4-bit, and 8-bit packing!
        var rng = SplitMix64(seed: 0xCA1E_77E1)
        let paletteSizes = [1, 2, 3, 4, 5, 15, 16, 17, 64, 200, 255, 256]
        let dims = [(1, 1), (7, 5), (17, 19), (64, 64), (129, 37)]
        var encBuf = [UInt8](repeating: 0, count: 129 * 37 * 4 * 2 + 4096)
        var rustOut = [UInt8](repeating: 0, count: 129 * 37 * 4)
        let decoder = RustWebPDecoder()
        var checked = 0

        for palN in paletteSizes {
            var palette = [(UInt8, UInt8, UInt8, UInt8)]()
            for _ in 0..<palN {
                palette.append((
                    UInt8(rng.next() & 0xFF),
                    UInt8(rng.next() & 0xFF),
                    UInt8(rng.next() & 0xFF),
                    rng.int(0..<3) == 0 ? UInt8(rng.next() & 0xFF) : 0xFF
                ))
            }
            for (w, h) in dims {
                var px = [UInt8](repeating: 0, count: w * h * 4)
                for y in 0..<h {
                    for x in 0..<w {
                        // Structured runs + pattern so libwebp chooses palette + LZ77
                        let idx = ((x / 3) + y * 5 + (x & 1)) % palN
                        let c = palette[idx]
                        let o = (y * w + x) * 4
                        px[o] = c.0; px[o + 1] = c.1; px[o + 2] = c.2; px[o + 3] = c.3
                    }
                }
                for effort: Int32 in [0, 4, 9] {
                    let n = px.withUnsafeBytes { src in
                        encBuf.withUnsafeMutableBytes { dst in
                            Self.libwebpEncodeLossless(src: src, width: w, height: h, effort: effort, dst: dst)
                        }
                    }
                    guard n > 0 else { continue }
                    let byteCount = w * h * 4
                    let rn = encBuf.prefix(n).withUnsafeBytes { src in
                        rustOut.withUnsafeMutableBytes { dst in
                            decoder.decodeLossless(src: src, width: w, height: h, dst: dst)
                        }
                    }
                    #expect(rn == byteCount, "palette=\(palN) \(w)x\(h) effort=\(effort)")
                    if rn == byteCount && !rustOut.prefix(byteCount).elementsEqual(px) {
                        let firstDiff = (0..<byteCount).first { rustOut[$0] != px[$0] } ?? -1
                        Issue.record("palette mismatch palN=\(palN) \(w)x\(h) effort=\(effort) byte=\(firstDiff)")
                        return
                    }
                    checked += 1
                }
            }
        }
        #expect(checked >= 100)
    }

    @Test func lossyAndAlphaBitExactAgainstLibwebp() {
        var rng = SplitMix64(seed: 0x2026_1204_0002)
        var encBuf = [UInt8](repeating: 0, count: 512 * 128 * 4 * 2 + 4096)
        var rustOut = [UInt8](repeating: 0, count: 512 * 128 * 4)
        var libOut = [UInt8](repeating: 0, count: 512 * 128 * 4)
        let decoder = RustWebPDecoder()
        let qualities: [Float] = [10, 30, 50, 65, 75, 90, 100]
        var checkedOpaque = 0
        var checkedAlpha = 0

        for (si, (w, h)) in Self.sizes.enumerated() {
            for (ii, image) in FuzzImage.allCases.enumerated() {
                for withAlpha in [false, true] {
                    // Test every quality on key sizes, subsample qualities on the rest to keep runtime brisk.
                    let qs: [Float] = (w == 64 && h == 64) || (w == 127 && h == 93) || (w == 17 && h == 64)
                        ? qualities
                        : [qualities[(si + ii) % qualities.count]]
                    var px = image.pixels(width: w, height: h, &rng)
                    if withAlpha {
                        for y in 0..<h {
                            for x in 0..<w {
                                // Smooth + sharp alpha mix so libwebp exercises raw, VP8L, and filtered ALPH.
                                let a: UInt8 = (x < w / 2)
                                    ? UInt8((x * 7 + y * 11) & 0xFF)
                                    : (((x + y) % 5 == 0) ? 0 : 255)
                                px[(y * w + x) * 4 + 3] = a
                            }
                        }
                    }
                    for q in qs {
                        let n = px.withUnsafeBytes { src in
                            encBuf.withUnsafeMutableBytes { dst in
                                Self.libwebpEncodeLossy(src: src, width: w, height: h, quality: q, dst: dst)
                            }
                        }
                        guard n > 0 else { continue }
                        let byteCount = w * h * 4

                        // Lossless-only API must refuse lossy VP8 payloads (INV-1).
                        let refused = encBuf.prefix(n).withUnsafeBytes { src in
                            rustOut.withUnsafeMutableBytes { dst in
                                decoder.decodeLossless(src: src, width: w, height: h, dst: dst)
                            }
                        }
                        #expect(refused == 0, "decodeLossless accepted lossy VP8 \(image) \(w)x\(h)")

                        for k in 0..<byteCount { rustOut[k] = 0xAA; libOut[k] = 0x55 }
                        let rn = encBuf.prefix(n).withUnsafeBytes { src in
                            rustOut.withUnsafeMutableBytes { dst in
                                decoder.decodeBGRA(src: src, width: w, height: h, dst: dst)
                            }
                        }
                        let ln = encBuf.prefix(n).withUnsafeBytes { src in
                            libOut.withUnsafeMutableBytes { dst in
                                Self.libwebpDecode(src: src, width: w, height: h, dst: dst, requireLossless: false)
                            }
                        }
                        #expect(rn == byteCount && ln == byteCount,
                                "lossy decode failed \(image) \(w)x\(h) alpha=\(withAlpha) q=\(q): rust=\(rn) lib=\(ln)")
                        if rn == byteCount && ln == byteCount {
                            if !rustOut.prefix(byteCount).elementsEqual(libOut.prefix(byteCount)) {
                                let firstDiff = (0..<byteCount).first { rustOut[$0] != libOut[$0] } ?? -1
                                let pxIdx = firstDiff / 4
                                let x = pxIdx % w
                                let y = pxIdx / w
                                let ch = firstDiff % 4
                                var maxAbsDiff = 0
                                var diffCount = 0
                                for k in 0..<byteCount {
                                    let d = abs(Int(rustOut[k]) - Int(libOut[k]))
                                    if d > 0 { diffCount += 1; maxAbsDiff = max(maxAbsDiff, d) }
                                }
                                let msg = "VP8 mismatch \(image) \(w)x\(h) alpha=\(withAlpha) q=\(q): "
                                    + "first at (\(x),\(y)) ch=\(ch) rust=\(rustOut[firstDiff]) lib=\(libOut[firstDiff]) "
                                    + "(diffBytes=\(diffCount)/\(byteCount), maxAbs=\(maxAbsDiff))"
                                Issue.record("\(msg)")
                                return
                            }
                            if withAlpha { checkedAlpha += 1 } else { checkedOpaque += 1 }
                        }
                    }
                }
            }
        }
        #expect(checkedOpaque >= 100 && checkedAlpha >= 100,
                "checkedOpaque=\(checkedOpaque) checkedAlpha=\(checkedAlpha)")
    }

    @Test func INV_6_rustMutatedLosslessAndLossyFuzz() {
        let lossless = WebPDecodeFuzzTests.corpus(lossless: true)
        let (decL, rejL) = WebPDecodeFuzzTests.fuzz(
            lossless,
            iterations: 10_000 * WebPDecodeFuzzTests.scale,
            seed: 0xD1CE
        ) {
            RustWebP.decodeLossless(src: $0, width: $1, height: $2, dst: $3)
        }
        #expect(decL > 500 * WebPDecodeFuzzTests.scale && rejL > 5_000 * WebPDecodeFuzzTests.scale,
                "rust lossless fuzz: decoded \(decL), rejected \(rejL)")

        let both = WebPDecodeFuzzTests.corpus(lossless: false) + lossless
        let (decB, rejB) = WebPDecodeFuzzTests.fuzz(
            both,
            iterations: 5_000 * WebPDecodeFuzzTests.scale,
            seed: 0x10557
        ) {
            RustWebP.decodeBGRA(src: $0, width: $1, height: $2, dst: $3)
        }
        #expect(decB > 250 * WebPDecodeFuzzTests.scale && rejB > 2_500 * WebPDecodeFuzzTests.scale,
                "rust lossy+lossless fuzz: decoded \(decB), rejected \(rejB)")
    }

    /// Exercises every VP8 RFC 6386 & RFC 9649 ALPH encoder mode directly through
    /// libwebp's `WebPConfig`: simple vs normal vs off loop filter, sharpness 0/3/6,
    /// 2/4/8 token partitions, 4 segments, and raw vs VP8L + all 4 ALPH spatial filters.
    @Test func vp8AdvancedFeaturesAndAlphaFiltersBitExact() {
        var rng = SplitMix64(seed: 0xABCD_EF01)
        let w = 131, h = 99
        let byteCount = w * h * 4
        var opaquePx = FuzzImage.allCases.last!.pixels(width: w, height: h, &rng)
        var alphaPx = opaquePx
        for y in 0..<h {
            for x in 0..<w {
                alphaPx[(y * w + x) * 4 + 3] = UInt8(((x * 13 + y * 29) ^ (x &* y)) & 0xFF)
            }
        }
        // Also ensure opaque has alpha=255
        for i in 0..<(w * h) { opaquePx[i * 4 + 3] = 255 }

        struct Case {
            var label: String
            var withAlpha: Bool
            var quality: Float
            var filterType: Int32      // 0 = simple, 1 = strong (normal)
            var filterStrength: Int32  // 0..100
            var sharpness: Int32       // 0..7
            var partitions: Int32      // 0..3 -> 1, 2, 4, 8 partitions
            var segments: Int32        // 1..4
            var alphaComp: Int32       // 0 = raw, 1 = VP8L
            var alphaFilter: Int32     // 0 = none, 1 = fast, 2 = best
        }

        let cases: [Case] = [
            Case(label: "simple-lf", withAlpha: false, quality: 55, filterType: 0, filterStrength: 60, sharpness: 0, partitions: 0, segments: 4, alphaComp: 1, alphaFilter: 1),
            Case(label: "simple-lf-sharp6", withAlpha: false, quality: 40, filterType: 0, filterStrength: 80, sharpness: 6, partitions: 1, segments: 4, alphaComp: 1, alphaFilter: 1),
            Case(label: "no-lf", withAlpha: false, quality: 70, filterType: 1, filterStrength: 0, sharpness: 0, partitions: 0, segments: 1, alphaComp: 1, alphaFilter: 1),
            Case(label: "normal-sharp3-4parts", withAlpha: false, quality: 60, filterType: 1, filterStrength: 70, sharpness: 3, partitions: 2, segments: 4, alphaComp: 1, alphaFilter: 1),
            Case(label: "normal-sharp7-8parts", withAlpha: false, quality: 35, filterType: 1, filterStrength: 90, sharpness: 7, partitions: 3, segments: 4, alphaComp: 1, alphaFilter: 1),
            Case(label: "alph-raw-none", withAlpha: true, quality: 65, filterType: 1, filterStrength: 40, sharpness: 2, partitions: 1, segments: 4, alphaComp: 0, alphaFilter: 0),
            Case(label: "alph-raw-fast", withAlpha: true, quality: 65, filterType: 0, filterStrength: 50, sharpness: 5, partitions: 2, segments: 4, alphaComp: 0, alphaFilter: 1),
            Case(label: "alph-raw-best", withAlpha: true, quality: 65, filterType: 1, filterStrength: 50, sharpness: 0, partitions: 0, segments: 4, alphaComp: 0, alphaFilter: 2),
            Case(label: "alph-vp8l-none", withAlpha: true, quality: 75, filterType: 1, filterStrength: 30, sharpness: 4, partitions: 3, segments: 4, alphaComp: 1, alphaFilter: 0),
            Case(label: "alph-vp8l-best", withAlpha: true, quality: 50, filterType: 0, filterStrength: 75, sharpness: 7, partitions: 2, segments: 4, alphaComp: 1, alphaFilter: 2),
        ]

        let decoder = RustWebPDecoder()
        var rustOut = [UInt8](repeating: 0, count: byteCount)
        var libOut = [UInt8](repeating: 0, count: byteCount)

        for c in cases {
            var config = WebPConfig()
            #expect(WebPConfigInit(&config) != 0)
            #expect(WebPConfigPreset(&config, WEBP_PRESET_DEFAULT, c.quality) != 0)
            config.method = 4
            config.filter_type = c.filterType
            config.filter_strength = c.filterStrength
            config.filter_sharpness = c.sharpness
            config.autofilter = 0
            config.partitions = c.partitions
            config.segments = c.segments
            config.alpha_compression = c.alphaComp
            config.alpha_filtering = c.alphaFilter

            var pic = WebPPicture()
            #expect(WebPPictureInit(&pic) != 0)
            defer { WebPPictureFree(&pic) }
            pic.width = Int32(w)
            pic.height = Int32(h)
            let srcPixels = c.withAlpha ? alphaPx : opaquePx
            let imported = srcPixels.withUnsafeBytes { raw in
                WebPPictureImportBGRA(&pic, raw.baseAddress!.assumingMemoryBound(to: UInt8.self), Int32(w * 4))
            }
            #expect(imported != 0)
            var writer = WebPMemoryWriter()
            WebPMemoryWriterInit(&writer)
            defer { WebPMemoryWriterClear(&writer) }
            let ok = withUnsafeMutablePointer(to: &writer) { ptr -> Bool in
                pic.writer = WebPMemoryWrite
                pic.custom_ptr = UnsafeMutableRawPointer(ptr)
                return WebPEncode(&config, &pic) != 0
            }
            #expect(ok && writer.size > 0, "libwebp encode failed for \(c.label)")
            let payload = Array(UnsafeBufferPointer(start: writer.mem, count: writer.size))

            for i in 0..<byteCount { rustOut[i] = 0xAA; libOut[i] = 0x55 }
            let rn = payload.withUnsafeBytes { src in
                rustOut.withUnsafeMutableBytes { dst in
                    decoder.decodeBGRA(src: src, width: w, height: h, dst: dst)
                }
            }
            let ln = payload.withUnsafeBytes { src in
                libOut.withUnsafeMutableBytes { dst in
                    Self.libwebpDecode(src: src, width: w, height: h, dst: dst, requireLossless: false)
                }
            }
            #expect(rn == byteCount && ln == byteCount, "decode failed for \(c.label): rust=\(rn) lib=\(ln)")
            if rn == byteCount && ln == byteCount && rustOut != libOut {
                let firstDiff = (0..<byteCount).first { rustOut[$0] != libOut[$0] } ?? -1
                let pxIdx = firstDiff / 4
                let msg = "VP8 advanced mismatch \(c.label) at (\(pxIdx % w),\(pxIdx / w)) ch=\(firstDiff % 4) "
                    + "rust=\(rustOut[firstDiff]) lib=\(libOut[firstDiff])"
                Issue.record("\(msg)")
                return
            }
        }
    }

    @Test func simpleTwoSymbolCanonicalAndDuplicateMatchesLibwebp() {
        // Synthesize a 4x1 VP8L bitstream with a 2-symbol simple green code where sym0=200 > sym1=10
        // and a duplicate 2-symbol simple red code where sym0=30 == sym1=30.
        var acc: UInt64 = 0
        var bits = 0
        var vp8l = [UInt8]()
        func writeBits(_ v: UInt32, _ n: Int) {
            acc |= (UInt64(v) & ((1 << n) - 1)) << bits
            bits += n
            while bits >= 8 {
                vp8l.append(UInt8(acc & 0xFF))
                acc >>= 8
                bits -= 8
            }
        }
        writeBits(0x2F, 8)
        writeBits(3, 14); writeBits(0, 14); writeBits(0, 1); writeBits(0, 3)
        writeBits(0, 1); writeBits(0, 1); writeBits(0, 1) // no transform/cache/meta
        // Green: simple 2-sym (sym0=200, sym1=10)
        writeBits(1, 1); writeBits(1, 1); writeBits(1, 1); writeBits(200, 8); writeBits(10, 8)
        // Red: simple 2-sym duplicate (30, 30)
        writeBits(1, 1); writeBits(1, 1); writeBits(1, 1); writeBits(30, 8); writeBits(30, 8)
        // Blue=40, Alpha=255, Dist=0 (1-sym simple)
        for s: UInt32 in [40, 255, 0] {
            writeBits(1, 1); writeBits(0, 1); writeBits(1, 1); writeBits(s, 8)
        }
        writeBits(0b0110, 4) // 4 pixel bits
        if bits > 0 { vp8l.append(UInt8(acc & 0xFF)) }
        let pad = vp8l.count & 1
        var riff = [UInt8]()
        let riffSize = UInt32(4 + 8 + vp8l.count + pad)
        riff.append(contentsOf: "RIFF".utf8)
        withUnsafeBytes(of: riffSize.littleEndian) { riff.append(contentsOf: $0) }
        riff.append(contentsOf: "WEBP".utf8)
        riff.append(contentsOf: "VP8L".utf8)
        withUnsafeBytes(of: UInt32(vp8l.count).littleEndian) { riff.append(contentsOf: $0) }
        riff.append(contentsOf: vp8l)
        if pad == 1 { riff.append(0) }

        let decoder = RustWebPDecoder()
        var rustOut = [UInt8](repeating: 0xAA, count: 16)
        var libOut = [UInt8](repeating: 0x55, count: 16)
        let rn = riff.withUnsafeBytes { src in
            rustOut.withUnsafeMutableBytes { dst in decoder.decodeLossless(src: src, width: 4, height: 1, dst: dst) }
        }
        let ln = riff.withUnsafeBytes { src in
            libOut.withUnsafeMutableBytes { dst in Self.libwebpDecode(src: src, width: 4, height: 1, dst: dst, requireLossless: true) }
        }
        #expect(rn == 16 && ln == 16)
        #expect(rustOut == libOut)
    }

    /// Prints decode throughput comparison between `RustWebP` and vendored `libwebp`
    /// on 64x64 tiles AND 2560x128 stripes when `GLASSACT_BENCH_WEBP=1` is set.
    @Test func decodeSpeedComparisonWhenRequested() {
        guard ProcessInfo.processInfo.environment["GLASSACT_BENCH_WEBP"] == "1" else { return }
        struct BenchItem { let width: Int; let height: Int; let payload: [UInt8] }
        let lossless = WebPDecodeFuzzTests.corpus(lossless: true)
            .filter { $0.width == 64 && $0.height == 64 }
            .map { BenchItem(width: $0.width, height: $0.height, payload: $0.payload) }
        let lossy = WebPDecodeFuzzTests.corpus(lossless: false)
            .filter { $0.width == 64 && $0.height == 64 }
            .map { BenchItem(width: $0.width, height: $0.height, payload: $0.payload) }
        let decoder = RustWebPDecoder()
        var dst = [UInt8](repeating: 0, count: 2560 * 128 * 4)
        let rounds = 400

        func measure(_ label: String, corpus: [BenchItem], rounds: Int,
                     fn: (UnsafeRawBufferPointer, Int, Int, UnsafeMutableRawBufferPointer) -> Int) -> Double {
            for e in corpus {
                _ = e.payload.withUnsafeBytes { src in
                    dst.withUnsafeMutableBytes { d in fn(src, e.width, e.height, d) }
                }
            }
            let t0 = ContinuousClock.now
            var total = 0
            for _ in 0..<rounds {
                for e in corpus {
                    total &+= e.payload.withUnsafeBytes { src in
                        dst.withUnsafeMutableBytes { d in fn(src, e.width, e.height, d) }
                    }
                }
            }
            let dt = t0.duration(to: .now)
            let secs = Double(dt.components.seconds) + Double(dt.components.attoseconds) * 1e-18
            let usPerItem = (secs * 1e6) / Double(rounds * corpus.count)
            print(String(format: "webp-bench %-26s: %8.2f us/item (%d items, checksum=%d)",
                         (label as NSString).utf8String!, usPerItem, corpus.count, total & 0xFFFF))
            return usPerItem
        }

        let rL = measure("rust VP8L 64x64", corpus: lossless, rounds: rounds) { decoder.decodeLossless(src: $0, width: $1, height: $2, dst: $3) }
        let cL = measure("libwebp VP8L 64x64", corpus: lossless, rounds: rounds) { Self.libwebpDecode(src: $0, width: $1, height: $2, dst: $3, requireLossless: true) }
        let rP = measure("rust VP8 64x64", corpus: lossy, rounds: rounds) { decoder.decodeBGRA(src: $0, width: $1, height: $2, dst: $3) }
        let cP = measure("libwebp VP8 64x64", corpus: lossy, rounds: rounds) { Self.libwebpDecode(src: $0, width: $1, height: $2, dst: $3, requireLossless: false) }

        // 2560x128 keyframe stripes across UI/text/gradient/photo synthetic frames.
        var rng = SplitMix64(seed: 0x57A1_FE01)
        let sw = 2560, sh = 128
        var encBuf = [UInt8](repeating: 0, count: sw * sh * 4 * 2 + 4096)
        var stripesL = [BenchItem]()
        var stripesP = [BenchItem]()
        for img in [FuzzImage.text, .palette16, .gradient, .photo] {
            let px = img.pixels(width: sw, height: sh, &rng)
            let nL = px.withUnsafeBytes { s in encBuf.withUnsafeMutableBytes { d in
                Self.libwebpEncodeLossless(src: s, width: sw, height: sh, effort: 4, dst: d)
            }}
            if nL > 0 {
                stripesL.append(BenchItem(width: sw, height: sh, payload: Array(encBuf.prefix(nL))))
            }
            let nP = px.withUnsafeBytes { s in encBuf.withUnsafeMutableBytes { d in
                Self.libwebpEncodeLossy(src: s, width: sw, height: sh, quality: 90, dst: d)
            }}
            if nP > 0 {
                stripesP.append(BenchItem(width: sw, height: sh, payload: Array(encBuf.prefix(nP))))
            }
        }
        let srL = measure("rust VP8L 2560x128", corpus: stripesL, rounds: 15) { decoder.decodeLossless(src: $0, width: $1, height: $2, dst: $3) }
        let scL = measure("libwebp VP8L 2560x128", corpus: stripesL, rounds: 15) { Self.libwebpDecode(src: $0, width: $1, height: $2, dst: $3, requireLossless: true) }
        let srP = measure("rust VP8 2560x128", corpus: stripesP, rounds: 15) { decoder.decodeBGRA(src: $0, width: $1, height: $2, dst: $3) }
        let scP = measure("libwebp VP8 2560x128", corpus: stripesP, rounds: 15) { Self.libwebpDecode(src: $0, width: $1, height: $2, dst: $3, requireLossless: false) }
        print(String(format: "webp-bench ratios: 64x64 VP8L=%.2fx VP8=%.2fx | 2560x128 VP8L=%.2fx VP8=%.2fx",
                     rL / cL, rP / cP, srL / scL, srP / scP))
    }

    /// Verifies every bitstream emitted by `RustWebPEncoder` decodes bit-identically in
    /// BOTH vendored `libwebp` v1.6.0 (`WebPDecodeBGRAInto`) and `RustWebPDecoder` across
    /// all image types, odd/edge/large dimensions, palettes, transparent `exact = 1`, and efforts.
    @Test func rustLosslessEncoderBitExactWithLibwebpDecoder() {
        var rng = SplitMix64(seed: 0x2026_1204_E1C0)
        var encBuf = [UInt8](repeating: 0, count: 512 * 128 * 4 * 2 + 4096)
        var rustOut = [UInt8](repeating: 0, count: 512 * 128 * 4)
        var libOut = [UInt8](repeating: 0, count: 512 * 128 * 4)
        let encoder = RustWebPEncoder()
        let decoder = RustWebPDecoder()
        var checked = 0

        for (si, (w, h)) in Self.sizes.enumerated() {
            for (ii, image) in FuzzImage.allCases.enumerated() {
                var px = image.pixels(width: w, height: h, &rng)
                if (si + ii) % 2 == 1 {
                    for p in 0..<(w * h) {
                        // Mix alpha == 0 with non-zero RGB to enforce exact = 1 preservation!
                        px[p * 4 + 3] = (p % 3 == 0) ? 0 : UInt8((p * 37 + si * 13) & 0xFF)
                    }
                }
                let efforts: [Int32] = (w == 64 && h == 64) ? [0, 1, 2, 4, 6] : [0, 1, 4]
                for effort in efforts {
                    let n = px.withUnsafeBytes { src in
                        encBuf.withUnsafeMutableBytes { dst in
                            encoder.encodeLosslessUnchecked(src: src, width: w, height: h, effort: effort, dst: dst)
                        }
                    }
                    #expect(n > 20, "rust encode failed \(image) \(w)x\(h) effort=\(effort)")
                    guard n > 20 else { return }

                    let byteCount = w * h * 4
                    for k in 0..<byteCount { rustOut[k] = 0xAA; libOut[k] = 0x55 }
                    let rn = encBuf.prefix(n).withUnsafeBytes { src in
                        rustOut.withUnsafeMutableBytes { dst in
                            decoder.decodeLossless(src: src, width: w, height: h, dst: dst)
                        }
                    }
                    let ln = encBuf.prefix(n).withUnsafeBytes { src in
                        libOut.withUnsafeMutableBytes { dst in
                            Self.libwebpDecode(src: src, width: w, height: h, dst: dst, requireLossless: true)
                        }
                    }
                    #expect(rn == byteCount && ln == byteCount,
                            "decode failed for rust-encoded \(image) \(w)x\(h) e=\(effort): rust=\(rn) lib=\(ln)")
                    if rn == byteCount && ln == byteCount {
                        let okLib = libOut.prefix(byteCount).elementsEqual(px)
                        let okRust = rustOut.prefix(byteCount).elementsEqual(px)
                        if !okLib || !okRust {
                            let firstDiff = (0..<byteCount).first { libOut[$0] != px[$0] || rustOut[$0] != px[$0] } ?? -1
                            Issue.record("Rust encoder roundtrip mismatch \(image) \(w)x\(h) e=\(effort) diff=\(firstDiff)")
                            return
                        }
                        checked += 1
                    }
                }
            }
        }
        #expect(checked >= 250, "expected >= 250 rust-encode cases, checked \(checked)")
    }

    /// Head-to-head speed and byte-size comparison of `RustWebPEncoder` vs vendored
    /// `libwebp` v1.6.0 across 64x64 tiles and 2560x128 stripes at efforts 0, 1, 4, 6.
    @Test func encodeSpeedAndSizeComparisonWhenRequested() {
        guard ProcessInfo.processInfo.environment["GLASSACT_BENCH_WEBP"] == "1" else { return }
        var rng = SplitMix64(seed: 0x57A1_E1C0)
        let encoder = RustWebPEncoder()
        let tileImages: [FuzzImage] = FuzzImage.allCases
        let tiles: [(String, [UInt8])] = tileImages.map { img in
            ("\(img)", img.pixels(width: 64, height: 64, &rng))
        }
        let stripeImages: [FuzzImage] = [.text, .palette16, .gradient, .photo]
        let sw = 2560, sh = 128
        let stripes: [(String, [UInt8])] = stripeImages.map { img in
            ("\(img)", img.pixels(width: sw, height: sh, &rng))
        }
        var dst = [UInt8](repeating: 0, count: sw * sh * 4 * 2 + 4096)

        func benchSet(_ tag: String, items: [(String, [UInt8])], w: Int, h: Int, efforts: [Int32], rounds: Int) {
            for effort in efforts {
                // Warmup + byte totals
                var rustBytes = 0
                var libBytes = 0
                for (_, px) in items {
                    let rb = px.withUnsafeBytes { s in dst.withUnsafeMutableBytes { d in
                        encoder.encodeLosslessUnchecked(src: s, width: w, height: h, effort: effort, dst: d)
                    }}
                    let lb = px.withUnsafeBytes { s in dst.withUnsafeMutableBytes { d in
                        Self.libwebpEncodeLossless(src: s, width: w, height: h, effort: effort, dst: d)
                    }}
                    rustBytes += rb
                    libBytes += lb
                }
                let t0 = ContinuousClock.now
                var rSum = 0
                for _ in 0..<rounds {
                    for (_, px) in items {
                        rSum &+= px.withUnsafeBytes { s in dst.withUnsafeMutableBytes { d in
                            encoder.encodeLosslessUnchecked(src: s, width: w, height: h, effort: effort, dst: d)
                        }}
                    }
                }
                let dtR = t0.duration(to: .now)
                let t1 = ContinuousClock.now
                var lSum = 0
                for _ in 0..<rounds {
                    for (_, px) in items {
                        lSum &+= px.withUnsafeBytes { s in dst.withUnsafeMutableBytes { d in
                            Self.libwebpEncodeLossless(src: s, width: w, height: h, effort: effort, dst: d)
                        }}
                    }
                }
                let dtL = t1.duration(to: .now)
                let usR = (Double(dtR.components.seconds) + Double(dtR.components.attoseconds) * 1e-18) * 1e6 / Double(rounds * items.count)
                let usL = (Double(dtL.components.seconds) + Double(dtL.components.attoseconds) * 1e-18) * 1e6 / Double(rounds * items.count)
                let sizePct = (Double(rustBytes) / Double(max(1, libBytes)) - 1.0) * 100.0
                print(String(format: "webp-enc %-10s e=%d | rust %7.1f us (%7d B) vs libwebp %7.1f us (%7d B) | time=%.2fx size=%+.2f%% (%d/%d)",
                             (tag as NSString).utf8String!, effort, usR, rustBytes, usL, libBytes, usR / usL, sizePct, rSum & 0xFF, lSum & 0xFF))
            }
        }

        benchSet("64x64", items: tiles, w: 64, h: 64, efforts: [0, 1, 4, 6], rounds: 40)
        benchSet("2560x128", items: stripes, w: sw, h: sh, efforts: [0, 1, 4], rounds: 3)
    }

    private static func psnrRGB(_ a: [UInt8], _ b: [UInt8], count: Int) -> Double {
        var sse: Double = 0
        var n = 0
        var i = 0
        while i + 3 < count {
            let db = Double(Int(a[i]) - Int(b[i]))
            let dg = Double(Int(a[i + 1]) - Int(b[i + 1]))
            let dr = Double(Int(a[i + 2]) - Int(b[i + 2]))
            sse += db * db + dg * dg + dr * dr
            n += 3
            i += 4
        }
        guard sse > 0 else { return 99.0 }
        let mse = sse / Double(n)
        return 10.0 * log10(255.0 * 255.0 / mse)
    }

    /// Verifies every lossy VP8 bitstream emitted by `RustWebPEncoder` decodes
    /// BIT-EXACTLY identically in BOTH vendored `libwebp` v1.6.0 and `RustWebPDecoder`
    /// across all image types, odd/edge/large dimensions, and qualities 0...100.
    @Test func rustLossyEncoderDecodesBitExactInLibwebpAndRust() {
        var rng = SplitMix64(seed: 0x2026_1204_8055)
        var encBuf = [UInt8](repeating: 0, count: 512 * 128 * 4 * 2 + 4096)
        var rustOut = [UInt8](repeating: 0, count: 512 * 128 * 4)
        var libOut = [UInt8](repeating: 0, count: 512 * 128 * 4)
        let encoder = RustWebPEncoder()
        let decoder = RustWebPDecoder()
        var checked = 0

        for (w, h) in Self.sizes {
            for image in FuzzImage.allCases {
                let px = image.pixels(width: w, height: h, &rng)
                let qualities: [Float] = (w == 64 && h == 64) ? [0, 25, 65, 75, 90, 100] : [25, 70, 90]
                for q in qualities {
                    let n = px.withUnsafeBytes { src in
                        encBuf.withUnsafeMutableBytes { dst in
                            encoder.encodeLossy(src: src, width: w, height: h, quality: q, dst: dst)
                        }
                    }
                    #expect(n >= 30, "rust lossy encode failed \(image) \(w)x\(h) q=\(q)")
                    guard n >= 30 else { return }

                    let feat = encBuf.prefix(n).withUnsafeBytes { RustWebP.probe($0) }
                    #expect(feat == RustWebP.Features(width: w, height: h, format: 1, hasAlpha: false, hasAnimation: false))

                    let byteCount = w * h * 4
                    // Lossless-only decoder must reject lossy VP8 (INV-1).
                    let refused = encBuf.prefix(n).withUnsafeBytes { src in
                        rustOut.withUnsafeMutableBytes { dst in
                            decoder.decodeLossless(src: src, width: w, height: h, dst: dst)
                        }
                    }
                    #expect(refused == 0)

                    for k in 0..<byteCount { rustOut[k] = 0xAA; libOut[k] = 0x55 }
                    let rn = encBuf.prefix(n).withUnsafeBytes { src in
                        rustOut.withUnsafeMutableBytes { dst in
                            decoder.decodeBGRA(src: src, width: w, height: h, dst: dst)
                        }
                    }
                    let ln = encBuf.prefix(n).withUnsafeBytes { src in
                        libOut.withUnsafeMutableBytes { dst in
                            Self.libwebpDecode(src: src, width: w, height: h, dst: dst, requireLossless: false)
                        }
                    }
                    #expect(rn == byteCount && ln == byteCount,
                            "decode failed for rust lossy \(image) \(w)x\(h) q=\(q): rust=\(rn) lib=\(ln)")
                    if rn == byteCount && ln == byteCount {
                        if !rustOut.prefix(byteCount).elementsEqual(libOut.prefix(byteCount)) {
                            let firstDiff = (0..<byteCount).first { rustOut[$0] != libOut[$0] } ?? -1
                            Issue.record("rust vs libwebp decode mismatch on rust lossy \(image) \(w)x\(h) q=\(q) diff=\(firstDiff)")
                            return
                        }
                        checked += 1
                    }
                }
            }
        }
        #expect(checked >= 250, "expected >= 250 rust lossy cases, checked \(checked)")

        // Reusing a single encoder across varying dimensions must emit identical bytes to a fresh encoder (INV-7).
        let textPx = FuzzImage.text.pixels(width: 256, height: 64, &rng)
        var reuseBuf = [UInt8](repeating: 0, count: 256 * 64 * 4 * 2 + 4096)
        var freshBuf = [UInt8](repeating: 0, count: 256 * 64 * 4 * 2 + 4096)
        let freshEnc = RustWebPEncoder()
        let nReuse = textPx.withUnsafeBytes { s in reuseBuf.withUnsafeMutableBytes { d in
            encoder.encodeLossy(src: s, width: 256, height: 64, quality: 75, dst: d)
        }}
        let nFresh = textPx.withUnsafeBytes { s in freshBuf.withUnsafeMutableBytes { d in
            freshEnc.encodeLossy(src: s, width: 256, height: 64, quality: 75, dst: d)
        }}
        #expect(nReuse > 0 && nReuse == nFresh && reuseBuf.prefix(nReuse).elementsEqual(freshBuf.prefix(nFresh)))
    }

    /// Head-to-head speed, byte-size, and PSNR comparison of `RustWebPEncoder.encodeLossy`
    /// vs vendored `libwebp` v1.6.0 (`method = 4`) on thumbnails, snapshots, and keyframe stripes.
    @Test func lossyEncodeSpeedSizeAndQualityComparisonWhenRequested() {
        guard ProcessInfo.processInfo.environment["GLASSACT_BENCH_WEBP"] == "1" else { return }
        var rng = SplitMix64(seed: 0x57A1_1055)
        let encoder = RustWebPEncoder()
        let decoder = RustWebPDecoder()
        let images: [FuzzImage] = [.text, .palette16, .gradient, .photo]

        func benchSet(_ tag: String, w: Int, h: Int, qualities: [Float], rounds: Int) {
            let items: [(String, [UInt8])] = images.map { ("\($0)", $0.pixels(width: w, height: h, &rng)) }
            let byteCount = w * h * 4
            var dst = [UInt8](repeating: 0, count: byteCount * 2 + 8192)
            var decR = [UInt8](repeating: 0, count: byteCount)
            var decL = [UInt8](repeating: 0, count: byteCount)

            for q in qualities {
                var rustBytes = 0, libBytes = 0
                var rustPsnrSum = 0.0, libPsnrSum = 0.0
                for (_, px) in items {
                    let rb = px.withUnsafeBytes { s in dst.withUnsafeMutableBytes { d in
                        encoder.encodeLossy(src: s, width: w, height: h, quality: q, dst: d)
                    }}
                    _ = dst.prefix(rb).withUnsafeBytes { s in decR.withUnsafeMutableBytes { d in
                        decoder.decodeBGRA(src: s, width: w, height: h, dst: d)
                    }}
                    rustBytes += rb
                    rustPsnrSum += Self.psnrRGB(px, decR, count: byteCount)

                    let lb = px.withUnsafeBytes { s in dst.withUnsafeMutableBytes { d in
                        Self.libwebpEncodeLossy(src: s, width: w, height: h, quality: q, dst: d)
                    }}
                    _ = dst.prefix(lb).withUnsafeBytes { s in decL.withUnsafeMutableBytes { d in
                        decoder.decodeBGRA(src: s, width: w, height: h, dst: d)
                    }}
                    libBytes += lb
                    libPsnrSum += Self.psnrRGB(px, decL, count: byteCount)
                }

                let t0 = ContinuousClock.now
                var rSum = 0
                for _ in 0..<rounds {
                    for (_, px) in items {
                        rSum &+= px.withUnsafeBytes { s in dst.withUnsafeMutableBytes { d in
                            encoder.encodeLossy(src: s, width: w, height: h, quality: q, dst: d)
                        }}
                    }
                }
                let dtR = t0.duration(to: .now)

                let t1 = ContinuousClock.now
                var lSum = 0
                for _ in 0..<rounds {
                    for (_, px) in items {
                        lSum &+= px.withUnsafeBytes { s in dst.withUnsafeMutableBytes { d in
                            Self.libwebpEncodeLossy(src: s, width: w, height: h, quality: q, dst: d)
                        }}
                    }
                }
                let dtL = t1.duration(to: .now)

                let usR = (Double(dtR.components.seconds) + Double(dtR.components.attoseconds) * 1e-18) * 1e6 / Double(rounds * items.count)
                let usL = (Double(dtL.components.seconds) + Double(dtL.components.attoseconds) * 1e-18) * 1e6 / Double(rounds * items.count)
                let sizePct = (Double(rustBytes) / Double(max(1, libBytes)) - 1.0) * 100.0
                let avgPR = rustPsnrSum / Double(items.count)
                let avgPL = libPsnrSum / Double(items.count)
                print(String(format: "webp-lossy %-9s q=%2.0f | rust %7.1f us (%7d B, %5.2f dB) vs libwebp %7.1f us (%7d B, %5.2f dB) | time=%.2fx size=%+.2f%% dPSNR=%+.2f dB (%d/%d)",
                             (tag as NSString).utf8String!, q, usR, rustBytes, avgPR, usL, libBytes, avgPL, usR / usL, sizePct, avgPR - avgPL, rSum & 0xFF, lSum & 0xFF))
            }
        }

        benchSet("240x136", w: 240, h: 136, qualities: [65, 70], rounds: 10)
        benchSet("960x540", w: 960, h: 540, qualities: [70], rounds: 3)
        benchSet("2560x128", w: 2560, h: 128, qualities: [90], rounds: 4)
    }
}
