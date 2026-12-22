import Accelerate

/// Shared AV1 rate-control math (§4.6): the same base bitrate, quality ladder, and
/// HEVC frame-QP → AV1 quantizer mapping used by Glass Act's hybrid AV1 encoder
/// (`HybridRegionEncoder`) and bench/test libaom comparisons (`AOMRegionEncoder`).
public enum AV1Rate {
    /// The base bitrate for a region of this size: `20 Mbps` (`12 bps/px`) for 8-bit 4:2:0,
    /// rising to `36 Mbps` (`14 bps/px`, `25.2 Mbps` aimed at `70%`) for 10-bit/HDR streams so
    /// 4K/5K HDR utilizes `20–35+ Mbps` links cleanly while `target(base:level:cap:)` still clamps
    /// under `bitrateCap` on constrained paths.
    public static func baseBitrate(width: Int, height: Int, tenBit: Bool = false) -> Int {
        let ceiling = tenBit ? 36_000_000 : 20_000_000
        let perPixel = tenBit ? 14 : 12
        return min(ceiling, max(2_000_000, width * height * perPixel))
    }

    /// Lowest average-bitrate cap floor (`64 kbps`, matching Hybrid AV1's `80 kbps`
    /// `VideoRateController.hybridMinRate` × `0.85` headroom).
    public static let minBitrateCap = 64_000

    /// The quality level's share of the base, under the link cap: the HEVC
    /// encoder's ladder (~0.66× per step).
    public static func target(base: Int, level: Int, cap: Int?) -> Int {
        let factor = [1.0, 0.66, 0.45, 0.33][min(max(level, 0), 3)]
        var target = Int(Double(base) * factor)
        if let cap { target = max(minBitrateCap, min(target, cap)) }
        return target
    }

    /// HEVC frame QP (0–51) → AV1 quantizer (0–63): the same fraction
    /// of each scale. HEVC's 34 floor is 42, its sharp 28 is 35.
    public static func quantizer(forFrameQP qp: Int) -> Int {
        min(63, max(0, Int((Double(qp) * 63 / 51).rounded())))
    }
}

/// BGRA → I420 (vImage) for AV1 encoders: BT.709 video range, or another matrix and range
/// matching what the Viewer's decoder makes of the encoder's sequence header (the hybrid's:
/// `.bt709Full`). Confined to its caller's queue.
public final class I420Converter {
    public enum Colour: String, Sendable, CaseIterable { case bt709Video, bt709Full, bt601Video, bt601Full }
    private var conversion = vImage_ARGBToYpCbCr()
    private var permuteMap: [UInt8] = [3, 2, 1, 0] // BGRA in memory → ARGB

    public init?(_ colour: Colour = .bt709Video) {
        let full = colour == .bt709Full || colour == .bt601Full
        var range = full
            ? vImage_YpCbCrPixelRange(Yp_bias: 0, CbCr_bias: 128, YpRangeMax: 255, CbCrRangeMax: 255,
                                      YpMax: 255, YpMin: 0, CbCrMax: 255, CbCrMin: 0)
            : vImage_YpCbCrPixelRange(Yp_bias: 16, CbCr_bias: 128, YpRangeMax: 235, CbCrRangeMax: 240,
                                      YpMax: 235, YpMin: 16, CbCrMax: 240, CbCrMin: 16)
        let (kr, kb) = (colour == .bt709Full || colour == .bt709Video) ? (0.2126, 0.0722) : (0.299, 0.114)
        let kg = 1 - kr - kb
        // Our own constant: the vImage global is imported as shared mutable state, which Swift 6 rejects.
        var matrix = vImage_ARGBToYpCbCrMatrix(
            R_Yp: Float(kr), G_Yp: Float(kg), B_Yp: Float(kb),
            R_Cb: Float(-kr / (2 * (1 - kb))), G_Cb: Float(-kg / (2 * (1 - kb))),
            B_Cb_R_Cr: 0.5, G_Cr: Float(-kg / (2 * (1 - kr))), B_Cr: Float(-kb / (2 * (1 - kr))))
        guard vImageConvert_ARGBToYpCbCr_GenerateConversion(
            &matrix, &range, &conversion, kvImageARGB8888, kvImage420Yp8_Cb8_Cr8,
            vImage_Flags(kvImageNoFlags)) == kvImageNoError else { return nil }
    }

    /// A tightly packed BGRA picture (stride width × 4; even width and height) into tight
    /// planes: Y width × height, U and V half that each way.
    public func convert(bgra: UnsafeRawBufferPointer, width: Int, height: Int, y: UnsafeMutableRawPointer,
                        u: UnsafeMutableRawPointer, v: UnsafeMutableRawPointer) -> Bool {
        guard width > 0, height > 0, width & 1 == 0, height & 1 == 0, bgra.count >= width * height * 4 else { return false }
        var src = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: bgra.baseAddress),
                                height: vImagePixelCount(height), width: vImagePixelCount(width), rowBytes: width * 4)
        var yp = vImage_Buffer(data: y, height: vImagePixelCount(height), width: vImagePixelCount(width), rowBytes: width)
        var cb = vImage_Buffer(data: u, height: vImagePixelCount(height / 2), width: vImagePixelCount(width / 2),
                               rowBytes: width / 2)
        var cr = vImage_Buffer(data: v, height: vImagePixelCount(height / 2), width: vImagePixelCount(width / 2),
                               rowBytes: width / 2)
        return vImageConvert_ARGB8888To420Yp8_Cb8_Cr8(&src, &yp, &cb, &cr, &conversion, &permuteMap,
                                                      vImage_Flags(kvImageNoFlags)) == kvImageNoError
    }

    /// Converts an even-aligned sub-rect `(x, y, rectWidth, rectHeight)` of a tightly packed
    /// `frameWidth × frameHeight` BGRA picture into the corresponding sub-rect of tightly packed
    /// I420 planes (`Y` stride `frameWidth`, `U`/`V` stride `frameWidth / 2`).
    /// Safe to invoke concurrently across disjoint sub-rects: reads immutable `conversion` and
    /// `permuteMap` with `kvImageDoNotTile`.
    public func convertRect(bgra: UnsafeRawBufferPointer, frameWidth: Int, frameHeight: Int,
                            x: Int, y: Int, rectWidth: Int, rectHeight: Int,
                            yDst: UnsafeMutableRawPointer, uDst: UnsafeMutableRawPointer,
                            vDst: UnsafeMutableRawPointer) -> Bool {
        guard frameWidth > 0, frameHeight > 0, (frameWidth & 1) == 0, (frameHeight & 1) == 0,
              (x & 1) == 0, (y & 1) == 0, (rectWidth & 1) == 0, (rectHeight & 1) == 0,
              rectWidth > 0, rectHeight > 0,
              x >= 0, y >= 0, x + rectWidth <= frameWidth, y + rectHeight <= frameHeight,
              bgra.count >= frameWidth * frameHeight * 4
        else { return false }
        let cw = frameWidth / 2
        var src = vImage_Buffer(
            data: UnsafeMutableRawPointer(mutating: bgra.baseAddress!.advanced(by: (y * frameWidth + x) * 4)),
            height: vImagePixelCount(rectHeight), width: vImagePixelCount(rectWidth),
            rowBytes: frameWidth * 4)
        var yp = vImage_Buffer(
            data: yDst.advanced(by: y * frameWidth + x),
            height: vImagePixelCount(rectHeight), width: vImagePixelCount(rectWidth),
            rowBytes: frameWidth)
        var cb = vImage_Buffer(
            data: uDst.advanced(by: (y / 2) * cw + (x / 2)),
            height: vImagePixelCount(rectHeight / 2), width: vImagePixelCount(rectWidth / 2),
            rowBytes: cw)
        var cr = vImage_Buffer(
            data: vDst.advanced(by: (y / 2) * cw + (x / 2)),
            height: vImagePixelCount(rectHeight / 2), width: vImagePixelCount(rectWidth / 2),
            rowBytes: cw)
        return withUnsafePointer(to: conversion) { conv in
            permuteMap.withUnsafeBufferPointer { map in
                vImageConvert_ARGB8888To420Yp8_Cb8_Cr8(
                    &src, &yp, &cb, &cr, conv, map.baseAddress!,
                    vImage_Flags(kvImageDoNotTile)
                ) == kvImageNoError
            }
        }
    }
}

/// ISO/IEC 14496-15 `av1C` configuration record: what VIDEO_START carries
/// for AV1, and what VideoToolbox's AV1 decoder takes as its sample
/// description extension. Built from the encoder's sequence header OBU.
public enum AV1Config {
    /// The first sequence header OBU in a temporal unit (OBUs with size fields, as AV1 encoders
    /// write them), nil if it has none.
    public static func sequenceHeaderOBU(inTemporalUnit tu: [UInt8]) -> [UInt8]? {
        var i = 0
        while i < tu.count {
            let header = tu[i]
            guard header & 0x02 != 0 else { return nil } // no size field: can't walk on
            var j = i + 1 + (header & 0x04 != 0 ? 1 : 0)
            var size = 0, shift = 0
            while j < tu.count, shift < 56 {
                let b = tu[j]
                size |= Int(b & 0x7F) << shift
                j += 1
                if b & 0x80 == 0 { break }
                shift += 7
            }
            guard size <= tu.count - j else { return nil }
            if (header >> 3) & 0x0F == 1 { return Array(tu[i..<(j + size)]) }
            i = j + size
        }
        return nil
    }

    public static func build(sequenceHeaderOBU obu: [UInt8]) -> [UInt8]? {
        guard let parsed = parse(obu) else { return nil }
        return [
            0x81, // marker 1, version 1
            UInt8(parsed.profile << 5 | parsed.level & 0x1F), // seq_profile, seq_level_idx_0
            // seq_tier_0; high_bitdepth (0 = 8-bit, 1 = 10-bit); 4:2:0 (subsampling x and y)
            UInt8(parsed.tier << 7) | (parsed.highBitDepth ? 0x4C : 0x0C),
            0x00, // no initial presentation delay
        ] + obu
    }

    /// The av1C record of a 4:4:4 stream (seq_profile 1, the High profile: chroma not subsampled,
    /// 8-bit) from its sequence header; nil unless the header is profile 1's. `build` writes
    /// 4:2:0's subsampling whatever the header says, and is what the wire carries; this one is the
    /// hybrid's 4:4:4 streams' (`HybridRegionEncoder` with `chroma444`), which no Viewer is
    /// offered yet.
    public static func build444(sequenceHeaderOBU obu: [UInt8]) -> [UInt8]? {
        guard let parsed = parse(obu), parsed.profile == 1 else { return nil }
        return [
            0x81, // marker 1, version 1
            UInt8(parsed.profile << 5 | parsed.level & 0x1F), // seq_profile 1, seq_level_idx_0
            // seq_tier_0; 8/10-bit, not monochrome, no subsampling, sample position 0
            UInt8(parsed.tier << 7) | (parsed.highBitDepth ? 0x40 : 0x00),
            0x00, // no initial presentation delay
        ] + obu
    }

    struct SequenceInfo: Equatable {
        let profile: Int
        let level: Int
        let tier: Int
        let highBitDepth: Bool
        let primaries: UInt8
        let transfer: UInt8
        let matrix: UInt8
        let fullRange: Bool
    }

    /// Parses the sequence header OBU inside an `av1C` config record (bytes `4...`).
    static func parseAV1C(_ config: [UInt8]) -> SequenceInfo? {
        guard config.count >= 5, config[0] == 0x81 else { return nil }
        return parse(Array(config[4...]))
    }

    /// Sequence header metadata (profile, level, tier, `high_bitdepth`, and CICP color description)
    /// from a sequence header OBU. Checked reads; nil for any shape this doesn't handle.
    static func parse(_ obu: [UInt8]) -> SequenceInfo? {
        guard let first = obu.first, first & 0x80 == 0, (first >> 3) & 0x0F == 1 else { return nil }
        var i = first & 0x04 != 0 ? 2 : 1
        if first & 0x02 != 0 { // leb128 size
            while i < obu.count, obu[i] & 0x80 != 0 { i += 1 }
            i += 1
        }
        guard i < obu.count else { return nil }
        var bit = i * 8
        func read(_ n: Int) -> Int? {
            var value = 0
            for _ in 0..<n {
                guard bit >> 3 < obu.count else { return nil }
                value = value << 1 | Int(obu[bit >> 3] >> (7 - UInt8(bit & 7)) & 1)
                bit += 1
            }
            return value
        }
        guard let profile = read(3), read(1) != nil, let reduced = read(1) else { return nil }
        let level: Int
        let tier: Int
        if reduced == 1 {
            guard let lv = read(5) else { return nil }
            (level, tier) = (lv, 0)
        } else {
            // timing_info_present_flag == 0, initial_display_delay_present_flag, operating points.
            guard read(1) == 0, let idd = read(1), let opCntMinus1 = read(5) else { return nil }
            var lv0 = 0, tier0 = 0
            for op in 0...(opCntMinus1) {
                guard read(12) != nil, let lv = read(5) else { return nil }
                let t: Int
                if lv > 7 {
                    guard let rt = read(1) else { return nil }
                    t = rt
                } else {
                    t = 0
                }
                if op == 0 { (lv0, tier0) = (lv, t) }
                if idd == 1 {
                    guard let present = read(1) else { return nil }
                    if present == 1, read(4) == nil { return nil }
                }
            }
            (level, tier) = (lv0, tier0)
        }
        guard let wBitsMinus1 = read(4), let hBitsMinus1 = read(4),
              read(wBitsMinus1 + 1) != nil, read(hBitsMinus1 + 1) != nil else { return nil }
        if reduced == 0 {
            guard let frameIds = read(1) else { return nil }
            if frameIds == 1 {
                guard read(4) != nil, read(3) != nil else { return nil }
            }
        }
        // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
        guard read(1) != nil, read(1) != nil, read(1) != nil else { return nil }
        if reduced == 0 {
            // interintra, masked_compound, warped_motion, dual_filter, enable_order_hint
            guard read(4) != nil, let orderHint = read(1) else { return nil }
            if orderHint == 1 {
                guard read(2) != nil else { return nil } // jnt_comp, ref_frame_mvs
            }
            guard let chooseSCT = read(1) else { return nil }
            let forceSCT: Int
            if chooseSCT == 1 {
                forceSCT = 2
            } else {
                guard let f = read(1) else { return nil }
                forceSCT = f
            }
            if forceSCT > 0 {
                guard let chooseIntMV = read(1) else { return nil }
                if chooseIntMV == 0, read(1) == nil { return nil }
            }
            if orderHint == 1, read(3) == nil { return nil }
        }
        // enable_superres, enable_cdef, enable_restoration
        guard read(3) != nil, let hbd = read(1) else { return nil }
        if profile == 2 && hbd == 1 {
            guard read(1) != nil else { return nil } // twelve_bit
        }
        let mono: Int
        if profile == 1 {
            mono = 0
        } else {
            guard let m = read(1) else { return nil }
            mono = m
        }
        guard let colorDescPresent = read(1) else { return nil }
        var cp: UInt8 = 2, tc: UInt8 = 2, mc: UInt8 = 2
        if colorDescPresent == 1 {
            guard let p = read(8), let t = read(8), let m = read(8) else { return nil }
            (cp, tc, mc) = (UInt8(p), UInt8(t), UInt8(m))
        }
        let fullRange: Bool
        if mono == 1 {
            guard let r = read(1) else { return nil }
            fullRange = r != 0
        } else if cp == 1 && tc == 13 && mc == 0 {
            fullRange = true
        } else {
            guard let r = read(1) else { return nil }
            fullRange = r != 0
        }
        return SequenceInfo(profile: profile, level: level, tier: tier, highBitDepth: hbd != 0,
                            primaries: cp, transfer: tc, matrix: mc, fullRange: fullRange)
    }
}
