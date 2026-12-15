import Foundation
import Testing
import GlassActCodec
import GlassActCore
import GlassActWire
import GlassActTestSupport

/// INV-6 past the framing: the datagram parser validates a whole datagram
/// before any record is seen, so random bytes almost never reach a payload
/// decoder. This corpus is REAL host output — RAW, LZ4, LZBITMAP, VP8L,
/// DELTA and CACHE STORE/REF records — whose payloads are corrupted and
/// re-framed validly, so every mutation lands in a decoder.
@Suite struct EngineFuzzTests {
    struct Record {
        var opcode: UInt8
        var tile: UInt16
        var fragIdx: UInt8
        var fragCnt: UInt8
        var payload: [UInt8]
    }

    static func records(of datagram: Data) -> [Record] {
        var out: [Record] = []
        datagram.withUnsafeBytes { buf in
            _ = Datagram.parse(buf) { _, r in
                out.append(Record(opcode: r.opcode, tile: r.tileIdx, fragIdx: r.fragIdx,
                                  fragCnt: r.fragCnt, payload: [UInt8](r.payload)))
            }
        }
        return out
    }

    static func frame(_ records: [Record], seq: UInt32) -> Data {
        var w = ByteWriter()
        DatagramHeader(frameSeq: seq, dgramIdx: 0, dgramCnt: 1, captureTimestampUS: 0).encode(into: &w)
        for r in records {
            Datagram.appendRecord(opcode: r.opcode, tileIdx: r.tile, fragIdx: r.fragIdx,
                                  fragCnt: r.fragCnt, payload: r.payload, into: &w)
        }
        return Data(w.bytes)
    }

    /// Host output over a scripted session: noise, UI-like flats with text,
    /// small in-tile edits after ACK (DELTA), and repeated tiles (CACHE).
    static func corpus(width: Int, height: Int, deltas: Bool) -> [Data] {
        var rng = SplitMix64(seed: 0xF0CC)
        let (host, capture) = makeRunningHost(width: width, height: height, deltas: deltas)
        var frame = TestFrame(width: width, height: height)
        var now: UInt64 = 10_000
        func encodeAndAck() {
            let before = capture.sentDatagrams.count
            frame.encode(host: host, nowUS: now)
            for ack in fullAcks(for: Array(capture.sentDatagrams[before...])) {
                host.handleControl(ack, nowUS: now + 2_000)
            }
            now += 50_000
        }
        func paintUI() { // flat panels + dark "text" strokes: LZBITMAP / VP8L territory
            for y in 0..<height {
                for x in 0..<width {
                    let i = (y * width + x) * 4
                    let panel = UInt8(((x / 96) + (y / 80)) % 3 * 60 + 40)
                    let ink = (y % 14 < 2 && (x / 5) % 3 != 0) || (x % 23 == 0 && y % 14 < 9)
                    frame.bytes[i] = ink ? 20 : panel
                    frame.bytes[i + 1] = ink ? 20 : panel &+ 30
                    frame.bytes[i + 2] = ink ? 20 : panel &+ 60
                    frame.bytes[i + 3] = 255
                }
            }
        }
        frame.fillRandom(&rng)
        encodeAndAck()                                   // RAW / LZ4
        paintUI()
        encodeAndAck()                                   // LZBITMAP / VP8L, cache STOREs
        for _ in 0..<4 {                                 // small edits vs ACKed bases: DELTA
            frame.fillRect(x: rng.int(0..<width - 12), y: rng.int(0..<height - 12), w: 6, h: 5, &rng)
            encodeAndAck()
        }
        frame.fillRandom(&rng)
        encodeAndAck()
        paintUI()                                        // stored content returns: CACHE REFs
        encodeAndAck()
        return capture.sentDatagrams
    }

    static func codecRecords(width: Int, height: Int) -> [Data] {
        var rng = SplitMix64(seed: 0xC0DE)
        let codec = LZ4Codec()
        let webp = RustWebPEncoder()
        var out: [Data] = []
        var dst = [UInt8](repeating: 0, count: 64 * 64 * 4 * 2)
        for tile in 0..<6 {
            // Flat with a noisy stripe: compressible, fits one record.
            var tight = [UInt8](repeating: UInt8(tile * 40), count: 64 * 64 * 4)
            for i in 0..<(96 + tile * 64) { tight[i * 7 % tight.count] = UInt8(truncatingIfNeeded: rng.next()) }
            for (opcode, bitmap) in [(Opcode.lz4, false), (Opcode.lzbitmap, true)] {
                let n = tight.withUnsafeBytes { src in
                    dst.withUnsafeMutableBytes { d in
                        bitmap ? codec.encodeBitmap(src: src, dst: d) : codec.encode(src: src, dst: d)
                    }
                }
                guard n > 0, n <= 1100 else { continue } // one unfragmented record
                out.append(Self.frame([Record(opcode: opcode, tile: UInt16(tile), fragIdx: 0, fragCnt: 1,
                                              payload: Array(dst.prefix(n)))], seq: UInt32(900 + out.count)))
            }
            let wn = tight.withUnsafeBytes { src in
                dst.withUnsafeMutableBytes { d in
                    webp.encodeLossyFast(src: src, width: 64, height: 64, quality: 65, dst: d)
                }
            }
            if wn > 0 && wn <= 1100 {
                out.append(Self.frame([Record(opcode: Opcode.webp, tile: UInt16(tile), fragIdx: 0, fragCnt: 1,
                                              payload: Array(dst.prefix(wn)))], seq: UInt32(900 + out.count)))
            }
        }
        return out
    }

    @Test func INV_6_mutatedRealPayloadsNeverCrashTheViewer() {
        // Odd dims: edge tiles can't use the cache, so plain records appear too.
        let width = 400, height = 270
        // Two sessions: with DELTA records, and without (so reverted
        // content ships as CACHE REFs), plus LZ4 / LZBITMAP records coded
        // directly — VP8L outbids them on this content, but the viewer must
        // decode whatever a host may legally send.
        let corpus = Self.corpus(width: width, height: height, deltas: true)
            + Self.corpus(width: width, height: height, deltas: false)
            + Self.codecRecords(width: width, height: height)
        let records = corpus.flatMap(Self.records(of:))

        // The corpus must actually cover the decoders, or this test proves
        // nothing: top-level opcodes, CACHE sub-ops, and the absolute codecs
        // reached inside STORE and DELTA payloads.
        var topLevel = Set<UInt8>(), inner = Set<UInt8>(), cacheOps = Set<UInt8>()
        for r in records where r.fragIdx == 0 {
            topLevel.insert(r.opcode)
            if r.opcode == Opcode.cache, let sub = r.payload.first {
                cacheOps.insert(sub)
                if sub == 0 && r.payload.count > 3 { inner.insert(r.payload[3]) }
            }
            if r.opcode == Opcode.delta, let mode = r.payload.first {
                let at = mode == 0 ? 9 : 13
                if r.payload.count > at { inner.insert(r.payload[at]) }
            }
        }
        let absolute: Set<UInt8> = [Opcode.raw, Opcode.lz4, Opcode.lzbitmap, Opcode.webpl]
        #expect(!topLevel.isDisjoint(with: absolute), "no plain records: \(topLevel.sorted())")
        #expect(topLevel.contains(Opcode.webp), "no lossy VP8 records covered")
        #expect(topLevel.contains(Opcode.delta), "no DELTA records")
        #expect(cacheOps == [0, 1], "CACHE sub-ops covered: \(cacheOps.sorted())")
        #expect(inner.union(topLevel).isSuperset(of: absolute),
                "codecs never reached: \(absolute.subtracting(inner.union(topLevel)).sorted())")

        let (viewer, _) = makeRunningViewer(width: width, height: height)
        // Seed the viewer with the real session (cache slots, delta bases).
        for d in corpus { viewer.handleDatagram(d, nowUS: 1_000) }
        let appliedClean = viewer.stats.recordsApplied
        #expect(appliedClean > 0)

        var rng = SplitMix64(seed: 0xF1DD)
        var seq: UInt32 = 1_000_000 // LWW-newer than the corpus: every record gets decoded
        for _ in 0..<6_000 {
            var picked = (0..<rng.int(1..<4)).map { _ in records[rng.int(0..<records.count)] }
            for i in picked.indices {
                var p = picked[i].payload
                switch rng.int(0..<5) {
                case 0, 1: // flip bytes
                    for _ in 0..<rng.int(1..<9) where !p.isEmpty {
                        p[rng.int(0..<p.count)] ^= UInt8(truncatingIfNeeded: rng.next() | 1)
                    }
                case 2: // truncate
                    p = Array(p.prefix(rng.int(0..<p.count + 1)))
                case 3: // extend
                    p += rng.bytes(rng.int(1..<64))
                default: // swap the opcode under the same payload
                    let all = [Opcode.raw, Opcode.lz4, Opcode.lzbitmap, Opcode.webpl, Opcode.webp, Opcode.delta, Opcode.cache]
                    picked[i].opcode = all[rng.int(0..<all.count)]
                }
                picked[i].payload = p
                if rng.int(0..<8) == 0 { picked[i].tile = UInt16(rng.int(0..<200)) }
            }
            seq &+= 1
            viewer.handleDatagram(Self.frame(picked, seq: seq), nowUS: 2_000)
        }
        // Survival is the bar (INV-6); ASan (`just test-asan`) checks over-reads.
        #expect(viewer.state == .running)
        #expect(viewer.stats.malformedDatagrams == 0, "re-framing must keep every datagram well-formed")
    }

    @Test func INV_6_mutatedTenBitWebPL10PayloadsNeverCrashTheViewer() {
        let width = 300, height = 210 // odd dims: full tiles + partial edge tiles
        var rng = SplitMix64(seed: 0x10B1_F0CC)
        let (host, capture) = makeRunningHost(width: width, height: height, deltas: true,
                                              colorMode: .p3HDR10, webpl10: true)
        var frame = TestFrame(width: width, height: height)
        var now: UInt64 = 10_000
        func encodeAndAck() {
            let before = capture.sentDatagrams.count
            frame.encode(host: host, nowUS: now)
            for ack in fullAcks(for: Array(capture.sentDatagrams[before...])) {
                host.handleControl(ack, nowUS: now + 2_000)
            }
            now += 50_000
        }
        func paint10BitUI(variant: Int) {
            frame.bytes.withUnsafeMutableBytes { raw in
                let w = raw.bindMemory(to: UInt32.self)
                for y in 0..<height {
                    for x in 0..<width {
                        let band = ((x / 64) + (y / 64)) % 3
                        let word: UInt32
                        if band == 0 {
                            let c8 = UInt32(((x * 3 + y * 2 + variant * 11) & 0xFF))
                            let c10 = (c8 << 2) | (c8 >> 6)
                            word = (3 << 30) | (c10 << 20) | (c10 << 10) | c10
                        } else if band == 1 {
                            let r8 = UInt32((x * 2 + variant * 7) & 0xFF)
                            let g8 = UInt32((y * 3 + variant * 5) & 0xFF)
                            word = (UInt32((x + y) & 3) << 30) | (((r8 << 2) | 1) << 20) | (((g8 << 2) | 2) << 10) | 3
                        } else {
                            let r10 = UInt32((x * 7 + y * 3 + variant * 13) & 0x3FF)
                            let g10 = UInt32((y * 5 + x * 2 + variant * 17) & 0x3FF)
                            let b10 = UInt32(((x ^ y) * 3 + variant * 19) & 0x3FF)
                            word = (UInt32((x / 4) & 3) << 30) | (r10 << 20) | (g10 << 10) | b10
                        }
                        w[y * width + x] = word.littleEndian
                    }
                }
            }
        }
        paint10BitUI(variant: 0)
        encodeAndAck()
        for v in 1...3 {
            frame.fillRect(x: rng.int(0..<width - 20), y: rng.int(0..<height - 20), w: 12, h: 10, &rng)
            encodeAndAck()
            _ = v
        }
        paint10BitUI(variant: 1)
        encodeAndAck()
        paint10BitUI(variant: 0)
        encodeAndAck()

        let records = capture.sentDatagrams.flatMap(Self.records(of:))
        let sawWebPL10 = records.contains { r in
            if r.opcode == Opcode.webpl10 { return true }
            if r.opcode == Opcode.cache, r.payload.count > 3, r.payload[0] == 0, r.payload[3] == Opcode.webpl10 { return true }
            if r.opcode == Opcode.delta, let m = r.payload.first {
                let at = m == 0 ? 9 : 13
                if r.payload.count > at && r.payload[at] == Opcode.webpl10 { return true }
            }
            return false
        }
        #expect(sawWebPL10, "10-bit fuzz corpus must cover Opcode.webpl10")

        let (viewer, _) = makeRunningViewer(width: width, height: height, colorMode: .p3HDR10)
        for d in capture.sentDatagrams { viewer.handleDatagram(d, nowUS: 1_000) }
        #expect(viewer.stats.recordsApplied > 0)

        var seq: UInt32 = 1_000_000
        let allOpcodes = [Opcode.raw, Opcode.lz4, Opcode.lzbitmap, Opcode.webpl, Opcode.webp,
                          Opcode.webpl10, Opcode.delta, Opcode.cache]
        for _ in 0..<4_000 {
            var picked = (0..<rng.int(1..<4)).map { _ in records[rng.int(0..<records.count)] }
            for i in picked.indices {
                var p = picked[i].payload
                switch rng.int(0..<5) {
                case 0, 1:
                    for _ in 0..<rng.int(1..<9) where !p.isEmpty {
                        p[rng.int(0..<p.count)] ^= UInt8(truncatingIfNeeded: rng.next() | 1)
                    }
                case 2:
                    p = Array(p.prefix(rng.int(0..<p.count + 1)))
                case 3:
                    p += rng.bytes(rng.int(1..<64))
                default:
                    picked[i].opcode = allOpcodes[rng.int(0..<allOpcodes.count)]
                }
                picked[i].payload = p
                if rng.int(0..<8) == 0 { picked[i].tile = UInt16(rng.int(0..<200)) }
            }
            seq &+= 1
            viewer.handleDatagram(Self.frame(picked, seq: seq), nowUS: 2_000)
        }
        #expect(viewer.state == .running)
        #expect(viewer.stats.malformedDatagrams == 0)
    }
}
