import Testing
import GlassActWire
import GlassActTestSupport

/// The allocation-free frame writers must be byte-identical to
/// `ControlMessage.encoded()` — the host parses one format.
@Suite struct ControlFramesTests {
    private func frame(_ capacity: Int, _ write: (UnsafeMutableRawBufferPointer) -> Int) -> [UInt8] {
        var buf = [UInt8](repeating: 0, count: capacity)
        let n = buf.withUnsafeMutableBytes(write)
        return Array(buf.prefix(n))
    }

    @Test func matchesControlMessageEncodingExactly() {
        var rng = SplitMix64(seed: 0xC7)
        for _ in 0..<300 {
            let seq = UInt32(truncatingIfNeeded: rng.next())
            let cnt = UInt16(rng.int(1..<2_000))
            let bitmap = rng.bytes((Int(cnt) + 7) / 8)
            #expect(frame(ControlFrames.maxAckBytes) { out in
                bitmap.withUnsafeBytes { ControlFrames.ack(frameSeq: seq, dgramCnt: cnt, bitmap: $0, into: out) }
            } == ControlMessage.ack(frameSeq: seq, dgramCnt: cnt, bitmap: bitmap).encoded())

            let tile = UInt16(truncatingIfNeeded: rng.next())
            #expect(frame(16) { ControlFrames.deltaNack(frameSeq: seq, tile: tile, into: $0) }
                    == ControlMessage.deltaNack(frameSeq: seq, tiles: [tile]).encoded())

            let skipped = (0..<rng.int(0..<300)).map { _ in UInt16(truncatingIfNeeded: rng.next()) }
            let digest = rng.next()
            #expect(frame(ControlFrames.scrollAckBytes(skippedCount: skipped.count)) { out in
                skipped.withUnsafeBufferPointer {
                    ControlFrames.scrollAck(frameSeq: seq, skipped: $0, digest: digest, into: out)
                }
            } == ControlMessage.scrollAck(frameSeq: seq, skipped: skipped, digest: digest).encoded())

            #expect(frame(8) { ControlFrames.keyframeAck(seq: seq, into: $0) }
                    == ControlMessage.keyframeAck(seq: seq).encoded())

            let (x, y) = (UInt16(truncatingIfNeeded: rng.next()), UInt16(truncatingIfNeeded: rng.next()))
            let (w, h) = (UInt16(truncatingIfNeeded: rng.next()), UInt16(truncatingIfNeeded: rng.next()))
            let (dx, dy) = (Int16(truncatingIfNeeded: rng.next()), Int16(truncatingIfNeeded: rng.next()))
            #expect(frame(ControlFrames.scrollBytes) {
                ControlFrames.scroll(frameSeq: seq, x: x, y: y, width: w, height: h, dx: dx, dy: dy, into: $0)
            } == ControlMessage.scroll(frameSeq: seq, x: x, y: y, width: w, height: h, dx: dx, dy: dy).encoded())

            let (a, b, c) = (rng.next(), rng.next(), rng.next())
            #expect(frame(32) { ControlFrames.pong(nonce: a, tUS: b, recvTUS: c, into: $0) }
                    == ControlMessage.pong(nonce: a, tUS: b, recvTUS: c).encoded())
        }
    }

    @Test func largestAckFits() {
        let bitmap = [UInt8](repeating: 0xFF, count: 8192)
        let bytes = frame(ControlFrames.maxAckBytes) { out in
            bitmap.withUnsafeBytes { ControlFrames.ack(frameSeq: 1, dgramCnt: 65_535, bitmap: $0, into: out) }
        }
        #expect(bytes.count == ControlFrames.maxAckBytes)
        #expect(bytes == ControlMessage.ack(frameSeq: 1, dgramCnt: 65_535, bitmap: bitmap).encoded())
    }

    @Test func decodesIntoReusedBuffersAndRejectsMalformed() {
        var rng = SplitMix64(seed: 0xD28)
        var bitmapScratch: [UInt8] = []
        var tileScratch: [UInt16] = []
        var deframer = ControlDeframer()

        for _ in 0..<100 {
            let seq = UInt32(truncatingIfNeeded: rng.next())
            let cnt = UInt16(rng.int(1..<500))
            let bitmap = rng.bytes((Int(cnt) + 7) / 8)
            let skipped = (0..<rng.int(0..<64)).map { _ in UInt16(truncatingIfNeeded: rng.next()) }
            let digest = rng.next()
            let nackTiles = (0..<rng.int(1..<16)).map { _ in UInt16(truncatingIfNeeded: rng.next()) }

            deframer.append(ControlMessage.ack(frameSeq: seq, dgramCnt: cnt, bitmap: bitmap).encoded())
            deframer.append(ControlMessage.scrollAck(frameSeq: seq &+ 1, skipped: skipped, digest: digest).encoded())
            deframer.append(ControlMessage.deltaNack(frameSeq: seq &+ 2, tiles: nackTiles).encoded())

            var seen = 0
            while deframer.nextRaw({ type, body in
                switch type {
                case 0x03:
                    guard let (s, c) = ControlFrames.decodeAck(body, bitmap: &bitmapScratch) else { return .malformed }
                    #expect(s == seq && c == cnt && bitmapScratch == bitmap)
                case 0x07:
                    guard let (s, d) = ControlFrames.decodeScrollAck(body, skipped: &tileScratch) else { return .malformed }
                    #expect(s == seq &+ 1 && d == digest && tileScratch == skipped)
                case 0x0A:
                    guard let s = ControlFrames.decodeDeltaNack(body, tiles: &tileScratch) else { return .malformed }
                    #expect(s == seq &+ 2 && tileScratch == nackTiles)
                default:
                    Issue.record("unexpected control type \(type)")
                    return .malformed
                }
                seen += 1
                return .handled
            }) {}
            #expect(seen == 3 && !deframer.isMalformed)
        }

        // Malformed bodies fail cleanly without latching bogus state.
        let truncatedAck: [UInt8] = [1, 0, 0, 0, 16, 0, 0xFF] // needs 2 bitmap bytes, only 1
        truncatedAck.withUnsafeBytes { raw in
            #expect(ControlFrames.decodeAck(raw, bitmap: &bitmapScratch) == nil)
        }
        let zeroCntAck: [UInt8] = [1, 0, 0, 0, 0, 0]
        zeroCntAck.withUnsafeBytes { raw in
            #expect(ControlFrames.decodeAck(raw, bitmap: &bitmapScratch) == nil)
        }
        let badScrollAck: [UInt8] = [1, 0, 0, 0, 5, 0, 0, 0] // declares 5 skipped tiles, missing payload + digest
        badScrollAck.withUnsafeBytes { raw in
            #expect(ControlFrames.decodeScrollAck(raw, skipped: &tileScratch) == nil)
        }
        let badDeltaNack: [UInt8] = [1, 0, 0, 0, 3, 0, 1, 0] // declares 3 tiles, only 1 present
        badDeltaNack.withUnsafeBytes { raw in
            #expect(ControlFrames.decodeDeltaNack(raw, tiles: &tileScratch) == nil)
        }
    }
}
