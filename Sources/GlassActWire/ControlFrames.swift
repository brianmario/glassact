/// Allocation-free encoders for the control messages sent at batch rate
/// (§3.5): the viewer's ACK, SCROLL_ACK, KEYFRAME_ACK, DELTA_NACK and PONG,
/// and the host's SCROLL. Each writes the complete TLV frame into a
/// caller-owned buffer and returns its length. Byte-identical to `ControlMessage.encoded()` (tested); everything
/// else keeps using `ControlMessage`, which allocates and is fine off the
/// per-batch path.
public enum ControlFrames {
    /// Largest ACK frame: `dgram_cnt` ≤ 65 535 → an 8 192-byte bitmap.
    public static let maxAckBytes = 1 + 2 + 4 + 2 + 8192

    /// Frame size for a SCROLL_ACK reporting `skippedCount` tiles.
    public static func scrollAckBytes(skippedCount: Int) -> Int {
        let body = 4 + 2 + 2 * skippedCount + 8
        return 1 + varintSize(body) + body
    }

    /// SCROLL frame size (fixed 16-byte body).
    public static let scrollBytes = 1 + 1 + 16

    /// Maximum UNLOCK_TYPE frame size: 1 type + 2 varint frame length + 2 varint
    /// password length + `UnlockState.maxPasswordBytes` password bytes.
    public static let maxUnlockTypeBytes = 1 + 2 + 2 + UnlockState.maxPasswordBytes

    /// Encodes `UNLOCK_TYPE` (0x67) directly into a caller-owned buffer without
    /// creating intermediate `[UInt8]` body/frame arrays, so the caller can wipe
    /// `out` with `memset_s` immediately after transport handoff. Validates
    /// length inside the single borrow and returns `nil` if `password` is empty,
    /// already wiped, or exceeds `UnlockState.maxPasswordBytes`.
    public static func unlockType(password: SecretBytes, into out: UnsafeMutableRawBufferPointer) -> Int? {
        unsafe password.withUnsafeBytes { raw in
            guard (1...UnlockState.maxPasswordBytes).contains(raw.count) else { return nil }
            let bodyLength = varintSize(raw.count) + raw.count
            var w = unsafe Cursor(out, type: 0x67, bodyLength: bodyLength)
            unsafe w.varint(UInt32(raw.count))
            unsafe w.bytes(raw)
            return unsafe w.offset
        }
    }

    public static func scroll(frameSeq: UInt32, x: UInt16, y: UInt16, width: UInt16, height: UInt16,
                              dx: Int16, dy: Int16, into out: UnsafeMutableRawBufferPointer) -> Int {
        var w = unsafe Cursor(out, type: 0x06, bodyLength: 16)
        unsafe w.u32(frameSeq)
        unsafe w.u16(x)
        unsafe w.u16(y)
        unsafe w.u16(width)
        unsafe w.u16(height)
        unsafe w.u16(UInt16(bitPattern: dx))
        unsafe w.u16(UInt16(bitPattern: dy))
        return unsafe w.offset
    }

    public static func ack(frameSeq: UInt32, dgramCnt: UInt16, bitmap: UnsafeRawBufferPointer,
                           into out: UnsafeMutableRawBufferPointer) -> Int {
        precondition(dgramCnt >= 1 && bitmap.count == (Int(dgramCnt) + 7) / 8,
                     "ACK bitmap must be ceil(dgramCnt/8) bytes")
        var w = unsafe Cursor(out, type: 0x03, bodyLength: 6 + bitmap.count)
        unsafe w.u32(frameSeq)
        unsafe w.u16(dgramCnt)
        unsafe w.bytes(bitmap)
        return unsafe w.offset
    }

    /// A DELTA_NACK for one tile (the only shape the viewer sends).
    public static func deltaNack(frameSeq: UInt32, tile: UInt16, into out: UnsafeMutableRawBufferPointer) -> Int {
        var w = unsafe Cursor(out, type: 0x0A, bodyLength: 8)
        unsafe w.u32(frameSeq)
        unsafe w.u16(1)
        unsafe w.u16(tile)
        return unsafe w.offset
    }

    public static func scrollAck(frameSeq: UInt32, skipped: UnsafeBufferPointer<UInt16>, digest: UInt64,
                                 into out: UnsafeMutableRawBufferPointer) -> Int {
        precondition(skipped.count <= 65_535)
        var w = unsafe Cursor(out, type: 0x07, bodyLength: 4 + 2 + 2 * skipped.count + 8)
        unsafe w.u32(frameSeq)
        unsafe w.u16(UInt16(skipped.count))
        for unsafe tile in unsafe skipped { unsafe w.u16(tile) }
        unsafe w.u64(digest)
        return unsafe w.offset
    }

    public static func keyframeAck(seq: UInt32, into out: UnsafeMutableRawBufferPointer) -> Int {
        var w = unsafe Cursor(out, type: 0x09, bodyLength: 4)
        unsafe w.u32(seq)
        return unsafe w.offset
    }

    public static func pong(nonce: UInt64, tUS: UInt64, recvTUS: UInt64,
                            into out: UnsafeMutableRawBufferPointer) -> Int {
        var w = unsafe Cursor(out, type: 0x05, bodyLength: 24)
        unsafe w.u64(nonce)
        unsafe w.u64(tUS)
        unsafe w.u64(recvTUS)
        return unsafe w.offset
    }

    // MARK: - Allocation-free decoders (reused caller buffers, #28)

    /// Checked ACK body decode (type 0x03) into a caller-owned `bitmap` buffer
    /// (capacity kept). Returns nil on any structural mismatch (INV-6).
    public static func decodeAck(_ body: UnsafeRawBufferPointer,
                                 bitmap: inout [UInt8]) -> (frameSeq: UInt32, dgramCnt: UInt16)? {
        var r = unsafe ByteReader(body)
        guard let seq = r.readU32(), let cnt = r.readU16(), cnt >= 1,
              let bytes = unsafe r.readBytes((Int(cnt) + 7) / 8) else { return nil }
        bitmap.removeAll(keepingCapacity: true)
        unsafe bitmap.append(contentsOf: bytes)
        return (seq, cnt)
    }

    /// Checked SCROLL_ACK body decode (type 0x07) into a caller-owned `skipped`
    /// buffer (capacity kept). Returns nil on any structural mismatch (INV-6).
    public static func decodeScrollAck(_ body: UnsafeRawBufferPointer,
                                       skipped: inout [UInt16]) -> (frameSeq: UInt32, digest: UInt64)? {
        var r = unsafe ByteReader(body)
        // Validate before reserving (INV-6): cnt indices + the digest.
        guard let seq = r.readU32(), let cnt = r.readU16(),
              r.remaining >= Int(cnt) * 2 + 8 else { return nil }
        skipped.removeAll(keepingCapacity: true)
        if skipped.capacity < Int(cnt) { skipped.reserveCapacity(Int(cnt)) }
        for _ in 0..<cnt {
            guard let idx = r.readU16() else { return nil }
            skipped.append(idx)
        }
        guard let digest = r.readU64() else { return nil }
        return (seq, digest)
    }

    /// Checked DELTA_NACK body decode (type 0x0A) into a caller-owned `tiles`
    /// buffer (capacity kept). Returns nil on any structural mismatch (INV-6).
    public static func decodeDeltaNack(_ body: UnsafeRawBufferPointer,
                                       tiles: inout [UInt16]) -> UInt32? {
        var r = unsafe ByteReader(body)
        guard let seq = r.readU32(), let cnt = r.readU16(),
              r.remaining >= Int(cnt) * 2 else { return nil }
        tiles.removeAll(keepingCapacity: true)
        if tiles.capacity < Int(cnt) { tiles.reserveCapacity(Int(cnt)) }
        for _ in 0..<cnt {
            guard let idx = r.readU16() else { return nil }
            tiles.append(idx)
        }
        return seq
    }

    private static func varintSize(_ v: Int) -> Int {
        v < 0x80 ? 1 : v < 0x4000 ? 2 : v < 0x20_0000 ? 3 : 4
    }

    /// Writes `type`, the varint body length, then the body; traps if the
    /// frame would overrun `out` (a caller sizing bug, never wire input).
    @unsafe private struct Cursor {
        let out: UnsafeMutableRawBufferPointer
        var offset = 0

        init(_ out: UnsafeMutableRawBufferPointer, type: UInt8, bodyLength: Int) {
            precondition(bodyLength < 1 << 28)
            unsafe self.out = unsafe out
            precondition(out.count >= 1 + ControlFrames.varintSize(bodyLength) + bodyLength,
                         "control frame buffer too small")
            unsafe u8(type)
            var x = UInt32(bodyLength)
            repeat {
                var b = UInt8(truncatingIfNeeded: x) & 0x7F
                x >>= 7
                if x != 0 { b |= 0x80 }
                unsafe u8(b)
            } while x != 0
        }

        mutating func u8(_ v: UInt8) {
            unsafe out[offset] = v
            unsafe offset += 1
        }

        mutating func varint(_ value: UInt32) {
            var x = value
            repeat {
                var b = UInt8(truncatingIfNeeded: x) & 0x7F
                x >>= 7
                if x != 0 { b |= 0x80 }
                unsafe u8(b)
            } while x != 0
        }

        mutating func u16(_ v: UInt16) {
            unsafe out.storeBytes(of: v.littleEndian, toByteOffset: offset, as: UInt16.self)
            unsafe offset += 2
        }

        mutating func u32(_ v: UInt32) {
            unsafe out.storeBytes(of: v.littleEndian, toByteOffset: offset, as: UInt32.self)
            unsafe offset += 4
        }

        mutating func u64(_ v: UInt64) {
            unsafe out.storeBytes(of: v.littleEndian, toByteOffset: offset, as: UInt64.self)
            unsafe offset += 8
        }

        mutating func bytes(_ b: UnsafeRawBufferPointer) {
            guard b.count > 0 else { return }
            unsafe out.baseAddress!.advanced(by: offset).copyMemory(from: b.baseAddress!, byteCount: b.count)
            unsafe offset += b.count
        }
    }
}
