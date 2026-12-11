import Accelerate

/// Shared AV1 rate-control math (§4.6): the same base bitrate, quality ladder, and
/// HEVC frame-QP → AV1 quantizer mapping used by Glass Act's hybrid AV1 encoder
/// (`HybridRegionEncoder`) and bench/test libaom comparisons (`AOMRegionEncoder`).
public enum AV1Rate {
    /// The base bitrate for a region of this size: the same budget as HEVC's.
    public static func baseBitrate(width: Int, height: Int) -> Int {
        min(20_000_000, max(2_000_000, width * height * 12))
    }

    /// The quality level's share of the base, under the link cap: the HEVC
    /// encoder's ladder (~0.66× per step).
    public static func target(base: Int, level: Int, cap: Int?) -> Int {
        let factor = [1.0, 0.66, 0.45, 0.33][min(max(level, 0), 3)]
        var target = Int(Double(base) * factor)
        if let cap { target = max(300_000, min(target, cap)) }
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
        guard let (profile, level, tier) = parse(obu) else { return nil }
        return [
            0x81, // marker 1, version 1
            UInt8(profile << 5 | level & 0x1F), // seq_profile, seq_level_idx_0
            UInt8(tier << 7) | 0x0C, // seq_tier_0; 8-bit, 4:2:0 (subsampling x and y)
            0x00, // no initial presentation delay
        ] + obu
    }

    /// The av1C record of a 4:4:4 stream (seq_profile 1, the High profile: chroma not subsampled,
    /// 8-bit) from its sequence header; nil unless the header is profile 1's. `build` writes
    /// 4:2:0's subsampling whatever the header says, and is what the wire carries; this one is the
    /// hybrid's 4:4:4 streams' (`HybridRegionEncoder` with `chroma444`), which no Viewer is
    /// offered yet.
    public static func build444(sequenceHeaderOBU obu: [UInt8]) -> [UInt8]? {
        guard let (profile, level, tier) = parse(obu), profile == 1 else { return nil }
        return [
            0x81, // marker 1, version 1
            UInt8(profile << 5 | level & 0x1F), // seq_profile 1, seq_level_idx_0
            UInt8(tier << 7), // seq_tier_0; 8-bit, not monochrome, no subsampling, sample position 0
            0x00, // no initial presentation delay
        ] + obu
    }

    /// (seq_profile, seq_level_idx[0], seq_tier[0]) from a sequence header
    /// OBU. Checked reads; nil for any shape this doesn't handle.
    static func parse(_ obu: [UInt8]) -> (Int, Int, Int)? {
        guard let first = obu.first, first & 0x80 == 0, (first >> 3) & 0x0F == 1 else { return nil }
        var i = first & 0x04 != 0 ? 2 : 1
        if first & 0x02 != 0 { // leb128 size
            while i < obu.count, obu[i] & 0x80 != 0 { i += 1 }
            i += 1
        }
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
        if reduced == 1 {
            guard let level = read(5) else { return nil }
            return (profile, level, 0)
        }
        // timing_info_present_flag 0, initial_display_delay_present_flag, then operating point 0.
        guard read(1) == 0, read(1) != nil, read(5) != nil, read(12) != nil,
              let level = read(5) else { return nil }
        let tier = level > 7 ? read(1) ?? 0 : 0
        return (profile, level, tier)
    }
}
