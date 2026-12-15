import GlassActCodec
import GlassActWire

/// Zero-allocation 8+2 bit-split VP8L encode/decode helpers shared by
/// `HostEngine+Encode` (tiles, DELTA, Metal GPU LSB overlap), `HostEngine+Keyframes`
/// (10-bit striped keyframes), `ViewerEngine`, and `KeyframeApplier` (`INV-6`, `INV-7`, `INV-8`).
enum WebPL10Codec {
    /// Packed 6-bit LSB byte length for a full 64×64 tile (`3,072` B).
    static let fullTileLsbBytes = WebPL10Payload.packed6ByteCount(
        pixels: TileGrid.tileSize * TileGrid.tileSize
    )

    struct CompressedLSB {
        var mode: UInt8
        var ptr: UnsafeRawPointer?
        var length: Int
        var constByte: UInt8
    }

    /// Selects the smallest LSB6 representation for an already-split tile/rect (`rawPacked6`):
    /// - `msbTop2` (`0` B) when every pixel satisfies `c10 == (c8 << 2) | (c8 >> 6)`;
    /// - `const` (`1` B) when every pixel shares the same 6-bit LSB;
    /// - else best of `{packed6Raw, packed6LZ4, [packed6LZBITMAP when tryBitmap]}`.
    @inline(__always)
    static func compressLSB6(
        info: RustWebP.RGB10A2LSBInfo,
        rawPacked6: UnsafeRawBufferPointer,
        lz4: LZ4Codec,
        lz4Scratch: UnsafeMutableRawBufferPointer,
        bmScratch: UnsafeMutableRawBufferPointer?,
        tryBitmap: Bool
    ) -> CompressedLSB {
        switch info.lsbMode {
        case WebPL10LSBMode.msbTop2:
            return CompressedLSB(mode: WebPL10LSBMode.msbTop2, ptr: nil, length: 0, constByte: 0)
        case WebPL10LSBMode.const:
            return CompressedLSB(
                mode: WebPL10LSBMode.const, ptr: nil, length: 1,
                constByte: UInt8(truncatingIfNeeded: info.meta)
            )
        default:
            let packedLen = info.meta
            let packed = UnsafeRawBufferPointer(start: rawPacked6.baseAddress!, count: packedLen)
            var bestMode = WebPL10LSBMode.packed6Raw
            var bestPtr: UnsafeRawPointer? = packed.baseAddress
            var bestLen = packedLen

            let lz4Len = lz4.encode(src: packed, dst: lz4Scratch)
            if lz4Len > 0 && lz4Len < bestLen {
                bestMode = WebPL10LSBMode.packed6LZ4
                bestPtr = UnsafeRawPointer(lz4Scratch.baseAddress!)
                bestLen = lz4Len
            }
            // Only probe LZBITMAP when LZ4 found real compressibility (skips pure 10-bit
            // dither/sensor noise where LZBITMAP costs ~10 µs for 0 B saved).
            if tryBitmap, let bmScratch, bestMode == WebPL10LSBMode.packed6LZ4,
               bestLen < (packedLen * 15) / 16 {
                let bmLen = lz4.encodeBitmap(src: packed, dst: bmScratch)
                if bmLen > 0 && bmLen < bestLen {
                    bestMode = WebPL10LSBMode.packed6LZBITMAP
                    bestPtr = UnsafeRawPointer(bmScratch.baseAddress!)
                    bestLen = bmLen
                }
            }
            return CompressedLSB(mode: bestMode, ptr: bestPtr, length: bestLen, constByte: 0)
        }
    }

    /// Writes `{lsbMode, varint(msbLen), msbVP8L, lsbData}` into `dst`. Returns total bytes
    /// written, or `0` if the combined payload exceeds `maxTotal` or `dst.count`.
    @inline(__always)
    static func assemble(
        msb: UnsafeRawBufferPointer,
        lsb: CompressedLSB,
        into dst: UnsafeMutableRawBufferPointer,
        maxTotal: Int
    ) -> Int {
        let msbLen = msb.count
        guard msbLen > 0 else { return 0 }
        let hdrLen = WebPL10Payload.headerBytes(msbLen: msbLen)
        let total = hdrLen + msbLen + lsb.length
        guard total <= maxTotal, total <= dst.count, let dstBase = dst.baseAddress else { return 0 }
        let writtenHdr = WebPL10Payload.writeHeader(lsbMode: lsb.mode, msbLen: msbLen, into: dst)
        assert(writtenHdr == hdrLen)
        dstBase.advanced(by: hdrLen).copyMemory(from: msb.baseAddress!, byteCount: msbLen)
        if lsb.mode == WebPL10LSBMode.const {
            dst[hdrLen + msbLen] = lsb.constByte
        } else if lsb.length > 0, let lsbPtr = lsb.ptr {
            dstBase.advanced(by: hdrLen + msbLen).copyMemory(from: lsbPtr, byteCount: lsb.length)
        }
        return total
    }

    /// Full CPU 8+2 bit-split VP8L encode of tight `'l10r'` `RGB10A2` pixels (`width × height`).
    /// Returns bytes written to `dst`, or `0` on failure / when not strictly smaller than `maxTotal`.
    static func encode(
        src: UnsafeRawBufferPointer,
        width: Int,
        height: Int,
        effort: Int32,
        tryBitmap: Bool,
        webp: RustWebPEncoder,
        lz4: LZ4Codec,
        msbScratch: UnsafeMutableRawBufferPointer,
        lsbRawScratch: UnsafeMutableRawBufferPointer,
        lsbLz4Scratch: UnsafeMutableRawBufferPointer,
        lsbBmScratch: UnsafeMutableRawBufferPointer?,
        into dst: UnsafeMutableRawBufferPointer,
        maxTotal: Int
    ) -> Int {
        guard let split = webp.encodeLosslessRGB10A2MSB(
            src: src, width: width, height: height, effort: effort,
            msbDst: msbScratch, lsbDst: lsbRawScratch, enforceSmallerThanRaw: false
        ) else { return 0 }
        guard split.msbLen < maxTotal else { return 0 }
        let lsb = compressLSB6(
            info: split.lsb,
            rawPacked6: UnsafeRawBufferPointer(lsbRawScratch),
            lz4: lz4,
            lz4Scratch: lsbLz4Scratch,
            bmScratch: lsbBmScratch,
            tryBitmap: tryBitmap
        )
        let msbView = UnsafeRawBufferPointer(start: msbScratch.baseAddress!, count: split.msbLen)
        return assemble(msb: msbView, lsb: lsb, into: dst, maxTotal: maxTotal)
    }

    /// Strict bounds-checked decode of a `WebPL10Payload` into tight `'l10r'` `RGB10A2` (`INV-6`).
    /// `lsbScratch` must have capacity `>= packed6ByteCount(width * height) + 1` (the extra spare
    /// byte catches oversize Compression-framework streams). Returns `width * height * 4` or `0`.
    static func decode(
        payload: UnsafeRawBufferPointer,
        width: Int,
        height: Int,
        webp: RustWebPDecoder,
        lz4: LZ4Codec,
        lsbScratch: UnsafeMutableRawBufferPointer,
        into dst: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard width > 0, height > 0,
              let parsed = WebPL10Payload.parse(payload) else { return 0 }
        let pixels = width * height
        let expected = pixels * 4
        let packed6Len = WebPL10Payload.packed6ByteCount(pixels: pixels)
        guard dst.count >= expected, lsbScratch.count >= packed6Len + 1 else { return 0 }

        switch parsed.lsbMode {
        case WebPL10LSBMode.msbTop2, WebPL10LSBMode.const, WebPL10LSBMode.packed6Raw:
            let n = webp.decodeLosslessRGB10A2(
                msb: parsed.msb, lsbMode: parsed.lsbMode, lsb: parsed.lsb,
                width: width, height: height, dst: dst
            )
            return n == expected ? expected : 0
        case WebPL10LSBMode.packed6LZ4:
            let capped = UnsafeMutableRawBufferPointer(rebasing: lsbScratch[0..<(packed6Len + 1)])
            let decLen = lz4.decode(src: parsed.lsb, dst: capped)
            guard decLen == packed6Len else { return 0 }
            let unpacked = UnsafeRawBufferPointer(start: lsbScratch.baseAddress!, count: packed6Len)
            let n = webp.decodeLosslessRGB10A2(
                msb: parsed.msb, lsbMode: WebPL10LSBMode.packed6Raw, lsb: unpacked,
                width: width, height: height, dst: dst
            )
            return n == expected ? expected : 0
        case WebPL10LSBMode.packed6LZBITMAP:
            let capped = UnsafeMutableRawBufferPointer(rebasing: lsbScratch[0..<(packed6Len + 1)])
            let decLen = lz4.decodeBitmap(src: parsed.lsb, dst: capped)
            guard decLen == packed6Len else { return 0 }
            let unpacked = UnsafeRawBufferPointer(start: lsbScratch.baseAddress!, count: packed6Len)
            let n = webp.decodeLosslessRGB10A2(
                msb: parsed.msb, lsbMode: WebPL10LSBMode.packed6Raw, lsb: unpacked,
                width: width, height: height, dst: dst
            )
            return n == expected ? expected : 0
        default:
            return 0
        }
    }
}
