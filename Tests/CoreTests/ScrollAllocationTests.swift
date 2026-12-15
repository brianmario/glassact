import Foundation
import GlassActSync
import Testing
import GlassActWire
import GlassActCodec
@testable import GlassActCore
import GlassActTransport
import GlassActTestSupport

/// INV-7 on the scroll path (§4.8, §8.1): a steady-state heavy tick runs
/// detection (row/column signature votes, the 2-D drag probe), verification,
/// emission and SCROLL_ACK repair without a heap allocation. The one
/// allocation left per emitted SCROLL is the Data the transport API takes,
/// the same boundary allocation every datagram has.
///
/// Allocations are counted on the calling thread through libmalloc's
/// `malloc_logger` hook (the one MallocStackLogging uses). The counts are
/// asserted in optimized builds only — `just test-alloc` (`swift test -c
/// release`): at -Onone the codecs' generic and SIMD code allocates on its
/// own (xxh64's streaming state, ~100 allocations per hashed row), which
/// says nothing about the shipped engine. Under a malloc that doesn't
/// report through the hook (AddressSanitizer), calibration reads 0 and the
/// counts aren't asserted either. In a debug build the scenario still runs
/// and its scrolls are checked.
@Suite(.serialized) struct ScrollAllocationTests {
    static let width = 1280, height = 768 // 20×12 tiles
    static let stripeCol = 9 // a static column of tiles: not dirty, inside every scroll rect

    /// Host and viewer wired through capture transports, pumped by hand so
    /// nothing but the engine runs inside a measured window.
    final class Loop {
        let host: HostEngine
        let hostOut: CaptureTransport
        let viewer: ViewerEngine
        let viewerOut: CaptureTransport
        var now: UInt64 = 10_000

        init(width: Int, height: Int, colorMode: ColorMode = .sRGB8) {
            (host, hostOut) = makeRunningHost(width: width, height: height, colorMode: colorMode)
            (viewer, viewerOut) = makeRunningViewer(width: width, height: height, colorMode: colorMode)
        }

        /// Delivers everything both ways until quiet: datagrams and SCROLLs
        /// to the viewer, ACKs and SCROLL_ACKs back to the host.
        func pump() {
            for _ in 0..<4 {
                now += 2_000
                let datagrams = hostOut.sentDatagrams, toViewer = hostOut.sentControl
                hostOut.sentDatagrams.removeAll()
                hostOut.sentControl.removeAll()
                for c in toViewer { viewer.handleControl(c, nowUS: now) }
                for d in datagrams { viewer.handleDatagram(d, nowUS: now) }
                viewer.tick(nowUS: now)
                let toHost = viewerOut.sentControl
                viewerOut.sentControl.removeAll()
                for c in toHost { host.handleControl(c, nowUS: now) }
                host.tick(nowUS: now)
            }
        }

        func encode(_ frame: TestFrame) {
            now += 16_000
            frame.encode(host: host, nowUS: now)
            pump()
        }

        /// The first half of `encodeTick` by hand — candidates (every tile
        /// but the static stripe), their hashes — then `maybeEmitScroll`
        /// alone inside the counted window. Returns its allocations.
        func countScrollTick(_ frame: TestFrame) -> Int? {
            now += 16_000
            let grid = host.grid
            host.candidateEpoch &+= 1
            host.worklist.removeAll(keepingCapacity: true)
            for idx in 0..<grid.count where idx % grid.cols != ScrollAllocationTests.stripeCol {
                host.candidateMark[idx] = host.candidateEpoch
                host.worklist.append(Int32(idx))
            }
            host.worklistFresh = host.worklist.count
            hostOut.sentControl.reserveCapacity(hostOut.sentControl.count + 8)
            return frame.bytes.withUnsafeBytes { raw in
                host.hashCandidates(frame: raw, bytesPerRow: frame.width * 4)
                return MallocCounter.count {
                    host.maybeEmitScroll(frame: raw, bytesPerRow: frame.width * 4)
                }
            }
        }
    }

    /// Every pixel random, except the static stripe column (one flat colour).
    static func noise(_ rng: inout SplitMix64) -> TestFrame {
        var frame = TestFrame(width: width, height: height)
        frame.fillRandom(&rng)
        paintStripe(&frame)
        return frame
    }

    static func paintStripe(_ frame: inout TestFrame) {
        let x0 = stripeCol * TileGrid.tileSize
        let width = frame.width
        frame.bytes.withUnsafeMutableBytes { raw in
            for y in 0..<(raw.count / (width * 4)) {
                let row = raw.baseAddress!.advanced(by: (y * width + x0) * 4)
                    .bindMemory(to: UInt32.self, capacity: TileGrid.tileSize)
                row.update(repeating: 0xFF50_4030, count: TileGrid.tileSize)
            }
        }
    }

    /// `frame` moved by (mx, my): every pixel takes the content at
    /// -(mx, my); revealed pixels are fresh noise; the stripe stays put.
    static func moved(_ frame: TestFrame, mx: Int, my: Int, _ rng: inout SplitMix64) -> TestFrame {
        var out = TestFrame(width: frame.width, height: frame.height)
        out.fillRandom(&rng)
        let w = frame.width, h = frame.height
        let x0 = max(0, mx), x1 = min(w, w + mx) // destination columns with a source
        frame.bytes.withUnsafeBytes { src in
            out.bytes.withUnsafeMutableBytes { dst in
                for y in 0..<h where y - my >= 0 && y - my < h {
                    dst.baseAddress!.advanced(by: (y * w + x0) * 4)
                        .copyMemory(from: src.baseAddress!.advanced(by: ((y - my) * w + x0 - mx) * 4),
                                    byteCount: (x1 - x0) * 4)
                }
            }
        }
        paintStripe(&out)
        return out
    }

    /// Allocation counts are asserted only against optimized code.
    static var assertsCounts: Bool {
        #if DEBUG
        false
        #else
        true
        #endif
    }

    /// Allocations `emitScroll` is allowed: the SCROLL frame's Data.
    static func boundaryAllocations() -> Int? {
        let bytes = [UInt8](repeating: 7, count: ControlFrames.scrollBytes)
        var sink = 0
        var last: Int?
        for _ in 0..<3 { // warm: first-use metadata and caches
            last = bytes.withUnsafeBytes { raw in
                MallocCounter.count { sink &+= Data(bytes: raw.baseAddress!, count: raw.count).count }
            }
        }
        #expect(sink == 3 * ControlFrames.scrollBytes)
        return last
    }

    /// Steady wheel scroll (vertical 1-D pass), a horizontal pan (column
    /// pass) and a diagonal drag (2-D probe search): each scroll tick
    /// allocates exactly the SCROLL frame's Data, and the SCROLL_ACK repair
    /// that follows allocates nothing.
    @Test(arguments: [(0, -64), (-64, 0), (48, 32)])
    func INV_7_steadyStateScrollTickAllocatesOnlyTheControlFrame(mx: Int, my: Int) throws {
        switch MallocCounter.install() {
        case .installed: break
        case .missing:
            Issue.record("libmalloc exports no malloc_logger")
            return
        case .busy: return // MallocStackLogging or Instruments owns the hook
        }
        defer { MallocCounter.uninstall() }
        let boundary = try #require(Self.boundaryAllocations())

        var rng = SplitMix64(seed: 2026_10_18 &+ UInt64(bitPattern: Int64(mx * 1000 + my)))
        let loop = Loop(width: Self.width, height: Self.height)
        var frame = Self.noise(&rng)
        loop.encode(frame)
        for _ in 0..<3 { loop.encode(frame) } // cold start fully ACKed
        // Warm-up scrolls through the normal tick: pools and capacities settle.
        for _ in 0..<3 {
            frame = Self.moved(frame, mx: mx, my: my, &rng)
            loop.encode(frame)
            for _ in 0..<3 { loop.encode(frame) }
        }
        #expect(loop.host.stats.scrollsSent >= 2, "warm-up must engage scroll")

        for _ in 0..<3 {
            frame = Self.moved(frame, mx: mx, my: my, &rng)
            let scrollsBefore = loop.host.stats.scrollsSent
            let allocations = try #require(loop.countScrollTick(frame))
            #expect(loop.host.stats.scrollsSent == scrollsBefore + 1, "the counted tick must emit a scroll")
            if Self.assertsCounts && boundary > 0 {
                #expect(allocations == boundary,
                        "scroll tick (\(mx), \(my)) allocated \(allocations), allowed \(boundary) (the SCROLL Data)")
            }

            // The SCROLL_ACK: parsed outside the window, repaired inside it.
            loop.viewer.handleControl(try #require(loop.hostOut.sentControl.last), nowUS: loop.now)
            loop.hostOut.sentControl.removeAll()
            var ack: (UInt32, [UInt16], UInt64)?
            for message in controlMessages(loop.viewerOut.sentControl) {
                if case let .scrollAck(seq, skipped, digest) = message { ack = (seq, skipped, digest) }
            }
            loop.viewerOut.sentControl.removeAll()
            // Nothing raced the scroll here, so the viewer skipped nothing;
            // two more skipped sources (one in the rect, one a hostile index)
            // exercise the skipped-tile marks. Leaving a written tile out of
            // the digest fold also forces the whole-rect demotion.
            let (seq, viewerSkipped, digest) = try #require(ack)
            let skipped = viewerSkipped + [UInt16(loop.host.grid.count / 2 + 3), UInt16.max]
            let repairAllocations = try #require(MallocCounter.count {
                loop.host.repairAfterScrollAck(frameSeq: seq, skipped: skipped, digest: digest)
            })
            if Self.assertsCounts && boundary > 0 {
                #expect(repairAllocations == 0, "SCROLL_ACK repair allocated \(repairAllocations)")
            }
            // Ship the residuals and settle before the next step.
            for _ in 0..<3 { loop.encode(frame) }
        }
        #expect(loop.host.stats.scrollDigestRepairs == 3, "each forced mismatch demotes its rect")
    }

    /// INV-7 (#28): Host-side control parsing for ACK, SCROLL_ACK (with skipped
    /// tiles and digest repair) and DELTA_NACK decodes into reused buffers and
    /// allocates nothing in steady state.
    @Test func INV_7_hostControlParsingAllocatesNothing() throws {
        switch MallocCounter.install() {
        case .installed: break
        case .missing:
            Issue.record("libmalloc exports no malloc_logger")
            return
        case .busy: return
        }
        defer { MallocCounter.uninstall() }
        let boundary = try #require(Self.boundaryAllocations())

        var rng = SplitMix64(seed: 2026_12_01)
        let loop = Loop(width: Self.width, height: Self.height)
        var frame = Self.noise(&rng)
        loop.encode(frame)
        for _ in 0..<3 { loop.encode(frame) } // warm deframer & ACK bitmap capacity

        // Warm SCROLL_ACK and DELTA_NACK decode scratch capacities before counting.
        let warmSkipped = [UInt16(1), UInt16(2), UInt16(3), UInt16(4)]
        let warmScrollAck = Data(ControlMessage.scrollAck(frameSeq: 0, skipped: warmSkipped, digest: 0).encoded())
        let warmDeltaNack = Data(ControlMessage.deltaNack(frameSeq: 0, tiles: warmSkipped).encoded())
        loop.host.handleControl(warmScrollAck, nowUS: loop.now)
        loop.host.handleControl(warmDeltaNack, nowUS: loop.now)

        // 1. Live batch ACK through `handleControl`.
        frame = Self.moved(frame, mx: 0, my: -64, &rng)
        loop.now += 16_000
        frame.encode(host: loop.host, nowUS: loop.now)
        let toViewerControl = loop.hostOut.sentControl
        let toViewerDgrams = loop.hostOut.sentDatagrams
        loop.hostOut.sentControl.removeAll()
        loop.hostOut.sentDatagrams.removeAll()
        for c in toViewerControl { loop.viewer.handleControl(c, nowUS: loop.now) }
        for d in toViewerDgrams { loop.viewer.handleDatagram(d, nowUS: loop.now) }
        loop.viewer.tick(nowUS: loop.now)
        let viewerFrames = loop.viewerOut.sentControl
        loop.viewerOut.sentControl.removeAll()
        #expect(!viewerFrames.isEmpty)

        // Separate the viewer's SCROLL_ACK from its batch ACKs so we exercise
        // BOTH live ACK decoding AND a skipped+mismatch SCROLL_ACK repair inside
        // the counted window.
        var ackOnlyFrames: [Data] = []
        var scrollSeq: UInt32?
        for rawFrame in viewerFrames {
            var isScrollAck = false
            for msg in controlMessages([rawFrame]) {
                if case let .scrollAck(seq, _, _) = msg {
                    scrollSeq = seq
                    isScrollAck = true
                }
            }
            if !isScrollAck { ackOnlyFrames.append(rawFrame) }
        }
        let seq = try #require(scrollSeq, "moved frame must emit a SCROLL_ACK")
        let ackSeq = loop.host.batches.first(where: { $0.active })?.frameSeq ?? 1
        let skippedMsg = Data(ControlMessage.scrollAck(
            frameSeq: seq,
            skipped: [UInt16(loop.host.grid.count / 2 + 3), UInt16.max],
            digest: 0xDEAD_BEEF
        ).encoded())
        let deltaNackMsg = Data(ControlMessage.deltaNack(frameSeq: ackSeq, tiles: [0, 1, UInt16.max]).encoded())

        let acksBefore = loop.host.stats.acksReceived
        let nacksBefore = loop.host.stats.deltaNacksRepaired
        let repairsBefore = loop.host.stats.scrollDigestRepairs

        let controlAllocs = try #require(MallocCounter.count {
            for frame in ackOnlyFrames {
                loop.host.handleControl(frame, nowUS: loop.now + 2_000)
            }
            loop.host.handleControl(skippedMsg, nowUS: loop.now + 2_000)
            loop.host.handleControl(deltaNackMsg, nowUS: loop.now + 2_000)
        })

        #expect(loop.host.stats.acksReceived > acksBefore)
        #expect(loop.host.stats.scrollDigestRepairs == repairsBefore + 1)
        #expect(loop.host.stats.deltaNacksRepaired == nacksBefore + 2)
        if Self.assertsCounts && boundary > 0 {
            #expect(controlAllocs == 0, "Host control parsing (ACK / SCROLL_ACK / DELTA_NACK) allocated \(controlAllocs)")
        }
    }

    /// INV-7 (#121): Steady-state fast lossy VP8 tile encoding (`encodeLossyFast`),
    /// decoding (`decodeBGRA`), and viewer `Opcode.webp` datagram application
    /// allocate zero heap memory.
    @Test func INV_7_lossyTileEncodeAndDecodeAllocateNothing() throws {
        switch MallocCounter.install() {
        case .installed: break
        case .missing:
            Issue.record("libmalloc exports no malloc_logger")
            return
        case .busy: return
        }
        defer { MallocCounter.uninstall() }
        let boundary = try #require(Self.boundaryAllocations())

        let w = 64, h = 64
        let tightBytes = w * h * 4
        var src = [UInt8](repeating: 0, count: tightBytes)
        for y in 0..<h {
            for x in 0..<w {
                let o = (y * w + x) * 4
                src[o]     = UInt8((x * 4 + y) & 0xFF)
                src[o + 1] = UInt8((y * 4 + (x ^ y)) & 0xFF)
                src[o + 2] = UInt8(((x * 3 + y * 5) ^ 0x5A) & 0xFF)
                src[o + 3] = 255
            }
        }
        let enc = RustWebPEncoder()
        let dec = RustWebPDecoder()
        let encDst = UnsafeMutableRawBufferPointer.allocate(byteCount: tightBytes, alignment: 16)
        let decDst = UnsafeMutableRawBufferPointer.allocate(byteCount: tightBytes, alignment: 16)
        defer { encDst.deallocate(); decDst.deallocate() }

        // Warm encoder and decoder reusable state outside the counted window.
        let warmLen = src.withUnsafeBytes { raw in
            enc.encodeLossyFast(src: raw, width: w, height: h, quality: 65, dst: encDst)
        }
        #expect(warmLen > 0 && warmLen < tightBytes / 2)
        let warmDec = dec.decodeBGRA(src: UnsafeRawBufferPointer(rebasing: encDst[0..<warmLen]),
                                     width: w, height: h, dst: decDst)
        #expect(warmDec == tightBytes)

        var encLen = 0
        let encAllocs = try #require(src.withUnsafeBytes { raw in
            MallocCounter.count {
                for _ in 0..<8 {
                    encLen = enc.encodeLossyFast(src: raw, width: w, height: h, quality: 65, dst: encDst)
                }
            }
        })
        #expect(encLen == warmLen)

        var decLen = 0
        let decAllocs = try #require(MallocCounter.count {
            let payload = UnsafeRawBufferPointer(rebasing: encDst[0..<encLen])
            for _ in 0..<8 {
                decLen = dec.decodeBGRA(src: payload, width: w, height: h, dst: decDst)
            }
        })
        #expect(decLen == tightBytes)

        // ViewerEngine.handleDatagram applying an Opcode.webp record on a
        // 2-datagram batch (dgramIdx 0 of 2, so no completion ACK boundary Data
        // is emitted during the call).
        let (viewer, viewerOut) = makeRunningViewer(width: 128, height: 128)
        let encodedBytes = Array(encDst[0..<encLen])
        func makeDatagram(seq: UInt32, opcode: UInt8, payload: [UInt8]) -> Data {
            var writer = ByteWriter()
            DatagramHeader(frameSeq: seq, dgramIdx: 0, dgramCnt: 2, captureTimestampUS: UInt64(seq) * 16_000)
                .encode(into: &writer)
            Datagram.appendRecord(opcode: opcode, tileIdx: 0, fragIdx: 0, fragCnt: 1,
                                  payload: payload, into: &writer)
            return Data(writer.bytes)
        }
        // Warm viewer ACK tracker slots, dirty marks, and telemetry capacity outside the window.
        for s in UInt32(1)...8 {
            viewer.handleDatagram(makeDatagram(seq: s, opcode: Opcode.webp, payload: encodedBytes),
                                  nowUS: UInt64(s) * 16_000)
        }
        var tsScratch: [UInt64] = []
        viewer.drainAppliedCaptureTimestamps(into: &tsScratch)
        viewerOut.sentControl.removeAll()
        let rawDgram = makeDatagram(seq: 9, opcode: Opcode.raw, payload: src)
        let webpDgram = makeDatagram(seq: 10, opcode: Opcode.webp, payload: encodedBytes)
        let rawAllocs = try #require(MallocCounter.count {
            viewer.handleDatagram(rawDgram, nowUS: 9 * 16_000)
        })
        let appliedBefore = viewer.stats.lossyTilesApplied
        let viewerAllocs = try #require(MallocCounter.count {
            viewer.handleDatagram(webpDgram, nowUS: 10 * 16_000)
        })
        #expect(viewer.stats.lossyTilesApplied == appliedBefore + 1)

        if Self.assertsCounts && boundary > 0 {
            #expect(encAllocs == 0, "encodeLossyFast allocated \(encAllocs) times in steady state")
            #expect(decAllocs == 0, "decodeBGRA allocated \(decAllocs) times in steady state")
            #expect(viewerAllocs <= rawAllocs,
                    "ViewerEngine Opcode.webp apply allocated \(viewerAllocs) vs RAW baseline \(rawAllocs)")
        }
    }

    /// INV-7: Steady-state 10-bit 8+2 bit-split VP8L (`WebPL10Codec.encode`,
    /// `WebPL10Codec.decode`, `ViewerEngine` `Opcode.webpl10` apply, and 10-bit
    /// scroll + SCROLL_ACK repair) allocate zero heap memory in Release `-O`.
    @Test func INV_7_webpl10TileEncodeDecodeAndTenBitScrollAllocateNothing() throws {
        switch MallocCounter.install() {
        case .installed: break
        case .missing:
            Issue.record("libmalloc exports no malloc_logger")
            return
        case .busy: return
        }
        defer { MallocCounter.uninstall() }
        let boundary = try #require(Self.boundaryAllocations())

        let w = 64, h = 64
        let tightBytes = w * h * 4
        func makeTile(kind: Int) -> [UInt8] {
            var buf = [UInt8](repeating: 0, count: tightBytes)
            buf.withUnsafeMutableBytes { raw in
                let words = raw.bindMemory(to: UInt32.self)
                for y in 0..<h {
                    for x in 0..<w {
                        let word: UInt32
                        if kind == 0 {
                            // msbTop2
                            let r8 = UInt32((x * 4) & 0xFF), g8 = UInt32((y * 4) & 0xFF), b8 = UInt32(((x + y) * 2) & 0xFF)
                            word = (3 << 30) | (((r8 << 2) | (r8 >> 6)) << 20)
                                | (((g8 << 2) | (g8 >> 6)) << 10) | ((b8 << 2) | (b8 >> 6))
                        } else if kind == 1 {
                            // const
                            let r8 = UInt32((x * 4) & 0xFF), g8 = UInt32((y * 4) & 0xFF), b8 = UInt32(((x ^ y) * 2) & 0xFF)
                            word = (UInt32((x + y) & 3) << 30) | (((r8 << 2) | 1) << 20) | (((g8 << 2) | 2) << 10) | ((b8 << 2) | 3)
                        } else {
                            // packed6LZ4 / packed6LZBITMAP
                            let r10 = UInt32((x * 13 + y * 5) & 0x3FF)
                            let g10 = UInt32((y * 11 + x * 3) & 0x3FF)
                            let b10 = UInt32(((x + y) * 7) & 0x3FF)
                            word = (UInt32((x / 4) & 3) << 30) | (r10 << 20) | (g10 << 10) | b10
                        }
                        words[y * w + x] = word.littleEndian
                    }
                }
            }
            return buf
        }
        let tiles = [makeTile(kind: 0), makeTile(kind: 1), makeTile(kind: 2)]
        let enc = RustWebPEncoder()
        let dec = RustWebPDecoder()
        let lz4 = LZ4Codec()
        let msbScratch = UnsafeMutableRawBufferPointer.allocate(byteCount: tightBytes, alignment: 64)
        let lsbRaw = UnsafeMutableRawBufferPointer.allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
        let lsbLz4 = UnsafeMutableRawBufferPointer.allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
        let lsbBm = UnsafeMutableRawBufferPointer.allocate(byteCount: WebPL10Codec.fullTileLsbBytes, alignment: 64)
        let lsbDecScratch = UnsafeMutableRawBufferPointer.allocate(byteCount: WebPL10Codec.fullTileLsbBytes + 1, alignment: 64)
        let encDst = UnsafeMutableRawBufferPointer.allocate(byteCount: tightBytes, alignment: 64)
        let decDst = UnsafeMutableRawBufferPointer.allocate(byteCount: tightBytes, alignment: 64)
        defer {
            msbScratch.deallocate(); lsbRaw.deallocate(); lsbLz4.deallocate(); lsbBm.deallocate()
            lsbDecScratch.deallocate(); encDst.deallocate(); decDst.deallocate()
        }

        // Warm encoder + decoder + LZ4/LZBITMAP scratch across all 3 LSB modes.
        var encodedTiles: [[UInt8]] = []
        for tile in tiles {
            let n = tile.withUnsafeBytes { raw in
                WebPL10Codec.encode(
                    src: raw, width: w, height: h, effort: 2, tryBitmap: true,
                    webp: enc, lz4: lz4,
                    msbScratch: msbScratch, lsbRawScratch: lsbRaw, lsbLz4Scratch: lsbLz4, lsbBmScratch: lsbBm,
                    into: encDst, maxTotal: tightBytes - 1
                )
            }
            #expect(n > 0 && n < tightBytes)
            let d = WebPL10Codec.decode(
                payload: UnsafeRawBufferPointer(rebasing: encDst[0..<n]),
                width: w, height: h, webp: dec, lz4: lz4, lsbScratch: lsbDecScratch, into: decDst
            )
            #expect(d == tightBytes)
            encodedTiles.append(Array(encDst[0..<n]))
        }

        let encAllocs = try #require(MallocCounter.count {
            for tile in tiles {
                tile.withUnsafeBytes { raw in
                    for _ in 0..<4 {
                        _ = WebPL10Codec.encode(
                            src: raw, width: w, height: h, effort: 2, tryBitmap: true,
                            webp: enc, lz4: lz4,
                            msbScratch: msbScratch, lsbRawScratch: lsbRaw, lsbLz4Scratch: lsbLz4, lsbBmScratch: lsbBm,
                            into: encDst, maxTotal: tightBytes - 1
                        )
                    }
                }
            }
        })
        let decAllocs = try #require(MallocCounter.count {
            for payload in encodedTiles {
                payload.withUnsafeBytes { raw in
                    for _ in 0..<4 {
                        _ = WebPL10Codec.decode(
                            payload: raw, width: w, height: h, webp: dec, lz4: lz4,
                            lsbScratch: lsbDecScratch, into: decDst
                        )
                    }
                }
            }
        })

        // ViewerEngine.handleDatagram applying Opcode.webpl10 in .p3HDR10.
        let (viewer, viewerOut) = makeRunningViewer(width: 128, height: 128, colorMode: .p3HDR10)
        func makeDgram(seq: UInt32, opcode: UInt8, payload: [UInt8]) -> Data {
            var writer = ByteWriter()
            DatagramHeader(frameSeq: seq, dgramIdx: 0, dgramCnt: 2, captureTimestampUS: UInt64(seq) * 16_000)
                .encode(into: &writer)
            Datagram.appendRecord(opcode: opcode, tileIdx: 0, fragIdx: 0, fragCnt: 1,
                                  payload: payload, into: &writer)
            return Data(writer.bytes)
        }
        for s in UInt32(1)...8 {
            viewer.handleDatagram(makeDgram(seq: s, opcode: Opcode.webpl10, payload: encodedTiles[Int(s) % encodedTiles.count]),
                                  nowUS: UInt64(s) * 16_000)
        }
        var tsScratch: [UInt64] = []
        viewer.drainAppliedCaptureTimestamps(into: &tsScratch)
        viewerOut.sentControl.removeAll()
        let rawDgram = makeDgram(seq: 9, opcode: Opcode.raw, payload: tiles[2])
        let webpl10Dgram = makeDgram(seq: 10, opcode: Opcode.webpl10, payload: encodedTiles[2])
        let rawAllocs = try #require(MallocCounter.count {
            viewer.handleDatagram(rawDgram, nowUS: 9 * 16_000)
        })
        let appliedBefore = viewer.stats.recordsApplied
        let viewerAllocs = try #require(MallocCounter.count {
            viewer.handleDatagram(webpl10Dgram, nowUS: 10 * 16_000)
        })
        #expect(viewer.stats.recordsApplied == appliedBefore + 1)

        // Steady-state 10-bit scroll + SCROLL_ACK repair allocates only the boundary SCROLL Data.
        var rng = SplitMix64(seed: 2026_12_14)
        let loop10 = Loop(width: Self.width, height: Self.height, colorMode: .p3HDR10)
        var frame10 = Self.noise(&rng)
        loop10.encode(frame10)
        for _ in 0..<3 { loop10.encode(frame10) }
        for _ in 0..<3 {
            frame10 = Self.moved(frame10, mx: 0, my: -64, &rng)
            loop10.encode(frame10)
            for _ in 0..<3 { loop10.encode(frame10) }
        }
        #expect(loop10.host.stats.scrollsSent >= 2)
        frame10 = Self.moved(frame10, mx: 0, my: -64, &rng)
        let scroll10Allocs = try #require(loop10.countScrollTick(frame10))

        if Self.assertsCounts && boundary > 0 {
            #expect(encAllocs == 0, "WebPL10Codec.encode allocated \(encAllocs) times in steady state")
            #expect(decAllocs == 0, "WebPL10Codec.decode allocated \(decAllocs) times in steady state")
            #expect(viewerAllocs <= rawAllocs,
                    "ViewerEngine Opcode.webpl10 apply allocated \(viewerAllocs) vs RAW baseline \(rawAllocs)")
            #expect(scroll10Allocs == boundary,
                    "10-bit scroll tick allocated \(scroll10Allocs), allowed \(boundary)")
        }
    }
}

/// Heap allocations on the calling thread, via libmalloc's `malloc_logger`.
enum MallocCounter {
    private typealias Logger = @convention(c) (UInt32, UInt, UInt, UInt, UInt, UInt32) -> Void
    private static let armed = Atomic<UInt>(0) // the counting thread, 0 = off
    private static let allocations = Atomic<Int>(0)
    private static let hook: Logger = { type, _, _, _, _, _ in
        // MALLOC_LOG_TYPE_ALLOCATE (malloc, calloc, realloc).
        guard type & 2 != 0, UInt(bitPattern: pthread_self()) == MallocCounter.armed.load(ordering: .relaxed) else {
            return
        }
        MallocCounter.allocations.add(1, ordering: .relaxed)
    }

    private static var slot: UnsafeMutablePointer<Logger?>? {
        dlsym(UnsafeMutableRawPointer(bitPattern: -2), "malloc_logger")?.assumingMemoryBound(to: Logger?.self)
    }

    enum Install { case installed, missing, busy }

    private static let sessionLock = NSLock()

    static func install() -> Install {
        sessionLock.lock()
        guard let slot else {
            sessionLock.unlock()
            return .missing
        }
        guard slot.pointee == nil else {
            sessionLock.unlock()
            return .busy
        }
        armed.store(0, ordering: .relaxed) // initialize the statics outside the hook
        _ = allocations.load(ordering: .relaxed)
        slot.pointee = hook
        return .installed
    }

    static func uninstall() {
        slot?.pointee = nil
        sessionLock.unlock()
    }

    static func count(_ body: () -> Void) -> Int? {
        guard slot?.pointee != nil else { return nil }
        let before = allocations.load(ordering: .relaxed)
        armed.store(UInt(bitPattern: pthread_self()), ordering: .sequentiallyConsistent)
        body()
        armed.store(0, ordering: .sequentiallyConsistent)
        return allocations.load(ordering: .relaxed) - before
    }
}
