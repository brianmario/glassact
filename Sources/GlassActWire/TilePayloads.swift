/// Payload sub-formats of the reference-carrying opcodes (§3.4):
/// `0x0B DELTA` and `0x07 CACHE`. Their layout is documented on `Opcode`.
/// Parsing is checked like every other wire read (INV-6) and returns views
/// into the record payload; writing fills a caller-owned buffer so the
/// host's per-tile path stays allocation-free (INV-7).

/// Inner-payload opcodes a DELTA or CACHE STORE may wrap: the absolute codecs.
public enum InnerOpcode {
    @inline(__always)
    public static func isValid(_ opcode: UInt8) -> Bool {
        opcode == Opcode.raw
            || opcode == Opcode.lz4
            || opcode == Opcode.lzbitmap
            || opcode == Opcode.webpl
            || opcode == Opcode.webpl10
    }
}

/// LSB stream encoding for `Opcode.webpl10` (`0x0D`) and `KeyframeCodec.webpl10Striped` (`4`).
///
/// Each 10-bit `'l10r'` (`A2R10G10B10 LE`) pixel splits into:
/// - MSB8 BGRA (`B8 = b10 >> 2`, `G8 = g10 >> 2`, `R8 = r10 >> 2`, `A8 = 0xFC | a2`) carried by VP8L (`exact = 1`);
/// - 6-bit LSB `lsb6 = ((r10 & 3) << 4) | ((g10 & 3) << 2) | (b10 & 3)` carried by one of these modes.
public enum WebPL10LSBMode {
    /// 1 byte `v` (`0...63`): every pixel has `lsb6 == v`.
    public static let const: UInt8 = 0
    /// Uncompressed 6-bit packed stream (`(pixels * 6 + 7) / 8` bytes, 4 pixels → 3 LE bytes).
    public static let packed6Raw: UInt8 = 1
    /// `COMPRESSION_LZ4` of the `packed6Raw` stream.
    public static let packed6LZ4: UInt8 = 2
    /// `COMPRESSION_LZBITMAP` of the `packed6Raw` stream.
    public static let packed6LZBITMAP: UInt8 = 3
    /// 0 bytes: every pixel satisfies `c10 == (c8 << 2) | (c8 >> 6)` (8-bit-origin SDR in 10-bit).
    public static let msbTop2: UInt8 = 4

    public static let maxKnown: UInt8 = 4
}

/// `0x0D WEBPL10` / `KeyframeCodec.webpl10Striped` payload:
/// `{lsbMode u8, msbLen varint, msbVP8L[msbLen], lsbData[remaining]}`.
@unsafe public struct WebPL10Payload {
    public var lsbMode: UInt8
    /// Standard RFC 9649 `RIFF/WEBP/VP8L` bitstream of the MSB8 BGRA image.
    public var msb: UnsafeRawBufferPointer
    /// Encoded 6-bit LSB data per `lsbMode` — view into the source buffer.
    public var lsb: UnsafeRawBufferPointer

    /// Maximum header size (`1` mode byte + `4`-byte LEB128 varint).
    public static let maxHeaderBytes = 5

    /// Exact packed 6-bit byte length for `pixelCount` pixels.
    @inline(__always)
    public static func packed6ByteCount(pixels: Int) -> Int {
        (pixels * 6 + 7) / 8
    }

    /// Canonical header byte length for a given `msbLen`.
    @inline(__always)
    public static func headerBytes(msbLen: Int) -> Int {
        if msbLen < (1 << 7) { return 2 }
        if msbLen < (1 << 14) { return 3 }
        if msbLen < (1 << 21) { return 4 }
        return 5
    }

    /// Parses and structurally validates a `WEBPL10` payload without allocating (INV-6, INV-7).
    /// Rejects unknown `lsbMode`, zero or truncated `msbLen`, invalid `const` value (`>= 64`),
    /// non-empty `msbTop2` LSB, or empty compressed LSB streams.
    public static func parse(_ payload: UnsafeRawBufferPointer) -> WebPL10Payload? {
        var r = unsafe ByteReader(payload)
        guard let mode = r.readU8(), mode <= WebPL10LSBMode.maxKnown,
              let msbLen = r.readVarint(), msbLen >= 1, Int(msbLen) <= r.remaining,
              let msb = unsafe r.readBytes(Int(msbLen)),
              let lsb = unsafe r.readBytes(r.remaining)
        else { return nil }
        switch mode {
        case WebPL10LSBMode.const:
            guard lsb.count == 1, unsafe lsb[0] < 64 else { return nil }
        case WebPL10LSBMode.packed6Raw, WebPL10LSBMode.packed6LZ4, WebPL10LSBMode.packed6LZBITMAP:
            guard lsb.count >= 1 else { return nil }
        case WebPL10LSBMode.msbTop2:
            guard lsb.count == 0 else { return nil }
        default:
            return nil
        }
        return unsafe WebPL10Payload(lsbMode: mode, msb: msb, lsb: lsb)
    }

    /// Writes `{lsbMode, varint(msbLen)}` into `out`; returns header byte count (`2...5`).
    public static func writeHeader(
        lsbMode: UInt8, msbLen: Int, into out: UnsafeMutableRawBufferPointer
    ) -> Int {
        precondition(lsbMode <= WebPL10LSBMode.maxKnown, "unknown WebPL10LSBMode")
        precondition(msbLen >= 1 && msbLen < (1 << 28), "msbLen out of varint range")
        let need = unsafe headerBytes(msbLen: msbLen)
        precondition(out.count >= need)
        unsafe out[0] = lsbMode
        var x = UInt32(msbLen)
        var pos = 1
        repeat {
            var b = UInt8(truncatingIfNeeded: x) & 0x7F
            x >>= 7
            if x != 0 { b |= 0x80 }
            unsafe out[pos] = b
            pos += 1
        } while x != 0
        return pos
    }
}

/// `0x0B DELTA` payload: `{mode u8, baseHash u64le, [x u8, y u8, w u8, h u8
/// when mode = 1], inner opcode u8, inner payload}`.
@unsafe public struct DeltaPayload {
    /// 0 = whole-tile XOR against the base; 1 = absolute sub-rect.
    public var mode: UInt8
    public var baseHash: UInt64
    /// Sub-rect in tile coordinates (mode 1); the whole tile for mode 0.
    public var x: Int, y: Int, width: Int, height: Int
    public var innerOpcode: UInt8
    /// View into the record payload — valid only while it is.
    public var inner: UnsafeRawBufferPointer

    public static let wholeTileHeaderBytes = 10
    public static let subRectHeaderBytes = 14

    /// Rejects an unknown mode, a truncated header, an empty or out-of-tile
    /// sub-rect, and an inner opcode that isn't an absolute codec.
    public static func parse(_ payload: UnsafeRawBufferPointer, tileWidth: Int, tileHeight: Int) -> DeltaPayload? {
        var r = unsafe ByteReader(payload)
        guard let mode = r.readU8(), mode <= 1, let baseHash = r.readU64() else { return nil }
        var x = 0, y = 0, w = tileWidth, h = tileHeight
        if mode == 1 {
            guard let bx = r.readU8(), let by = r.readU8(), let bw = r.readU8(), let bh = r.readU8(),
                  bw >= 1, bh >= 1, Int(bx) + Int(bw) <= tileWidth, Int(by) + Int(bh) <= tileHeight
            else { return nil }
            x = Int(bx); y = Int(by); w = Int(bw); h = Int(bh)
        }
        guard let innerOpcode = r.readU8(), InnerOpcode.isValid(innerOpcode),
              let inner = unsafe r.readBytes(r.remaining) else { return nil }
        return unsafe DeltaPayload(mode: mode, baseHash: baseHash, x: x, y: y, width: w, height: h,
                                   innerOpcode: innerOpcode, inner: inner)
    }

    /// Writes the header (everything before the inner payload); returns its
    /// length. `subRect` nil = mode 0. `out` must hold `subRectHeaderBytes`.
    public static func writeHeader(baseHash: UInt64, subRect: (x: Int, y: Int, width: Int, height: Int)?,
                                   innerOpcode: UInt8, into out: UnsafeMutableRawBufferPointer) -> Int {
        precondition(InnerOpcode.isValid(innerOpcode), "DELTA inner must be an absolute codec")
        precondition(unsafe out.count >= subRectHeaderBytes)
        unsafe out[0] = subRect == nil ? 0 : 1
        unsafe out.storeBytes(of: baseHash.littleEndian, toByteOffset: 1, as: UInt64.self)
        guard let rect = subRect else {
            unsafe out[9] = innerOpcode
            return unsafe wholeTileHeaderBytes
        }
        precondition(rect.width >= 1 && rect.height >= 1 && rect.x + rect.width <= 255 && rect.y + rect.height <= 255)
        unsafe out[9] = UInt8(rect.x)
        unsafe out[10] = UInt8(rect.y)
        unsafe out[11] = UInt8(rect.width)
        unsafe out[12] = UInt8(rect.height)
        unsafe out[13] = innerOpcode
        return unsafe subRectHeaderBytes
    }
}

/// `0x07 CACHE` payload: `sub u8 = 0 STORE_APPLY {slot u16, inner opcode u8,
/// inner payload}` or `sub u8 = 1 REF {slot u16, contentHash u64}`.
@unsafe public enum CachePayload {
    case storeApply(slot: UInt16, innerOpcode: UInt8, inner: UnsafeRawBufferPointer)
    case ref(slot: UInt16, contentHash: UInt64)

    public static let storeApplyPrefixBytes = 4
    public static let refBytes = 11

    /// Rejects an unknown sub-op, a truncated prefix, a STORE wrapping a
    /// non-absolute inner codec, and a REF with trailing bytes. Slot range is
    /// the receiver's to check (its cache size).
    public static func parse(_ payload: UnsafeRawBufferPointer) -> CachePayload? {
        var r = unsafe ByteReader(payload)
        guard let sub = r.readU8(), let slot = r.readU16() else { return nil }
        switch sub {
        case 0:
            guard let innerOpcode = r.readU8(), InnerOpcode.isValid(innerOpcode),
                  let inner = unsafe r.readBytes(r.remaining) else { return nil }
            return unsafe .storeApply(slot: slot, innerOpcode: innerOpcode, inner: inner)
        case 1:
            guard let hash = r.readU64(), r.remaining == 0 else { return nil }
            return unsafe .ref(slot: slot, contentHash: hash)
        default:
            return nil
        }
    }

    /// Writes a STORE_APPLY prefix (the inner payload follows); returns 4.
    public static func writeStoreApplyPrefix(slot: UInt16, innerOpcode: UInt8,
                                             into out: UnsafeMutableRawBufferPointer) -> Int {
        precondition(InnerOpcode.isValid(innerOpcode), "STORE inner must be an absolute codec")
        precondition(unsafe out.count >= storeApplyPrefixBytes)
        unsafe out[0] = 0
        unsafe out.storeBytes(of: slot.littleEndian, toByteOffset: 1, as: UInt16.self)
        unsafe out[3] = innerOpcode
        return unsafe storeApplyPrefixBytes
    }

    /// Writes a whole REF payload; returns 11.
    public static func writeRef(slot: UInt16, contentHash: UInt64, into out: UnsafeMutableRawBufferPointer) -> Int {
        precondition(unsafe out.count >= refBytes)
        unsafe out[0] = 1
        unsafe out.storeBytes(of: slot.littleEndian, toByteOffset: 1, as: UInt16.self)
        unsafe out.storeBytes(of: contentHash.littleEndian, toByteOffset: 3, as: UInt64.self)
        return unsafe refBytes
    }
}
