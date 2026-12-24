import Foundation
import GlassActCodec
import GlassActWire

/// Encode tick (§4.3): hashing candidates in parallel (§4.5) and the
/// per-tile payload encode (RAW / LZ4 / LZBITMAP / VP8L / DELTA selection).
/// HostEngine extension: encodeQueue-confined like the engine itself.
extension HostEngine {
    // MARK: - Diff (hash phase)

    struct HashJob: @unchecked Sendable {
        let frame: UnsafeRawBufferPointer
        let bytesPerRow: Int
        let grid: TileGrid
        let candidates: UnsafeBufferPointer<Int32>
        let results: UnsafeMutableBufferPointer<UInt64>
        let chunkSize: Int

        func run(_ chunk: Int) {
            let lo = chunk * chunkSize
            let hi = min(lo + chunkSize, candidates.count)
            for i in lo..<hi {
                let (x, y, tw, th) = grid.rect(of: Int(candidates[i]))
                results[i] = XXH64.hashRows(frame: frame, bytesPerRow: bytesPerRow,
                                            x: x, y: y, tw: tw, th: th)
            }
        }
    }

    static let parallelHashThreshold = 128
    static let hashChunkSize = 32

    /// Hashes `worklist[start...]` into `hashResults` at the same indices.
    /// A scroll passes the start of the tiles it appended: the rest of the
    /// worklist was hashed earlier this tick, from the same frame.
    func hashCandidates(frame: UnsafeRawBufferPointer, bytesPerRow: Int, from start: Int = 0) {
        let count = worklist.count - start
        guard count > 0 else { return }
        worklist.withUnsafeBufferPointer { all in
            hashResults.withUnsafeMutableBufferPointer { allResults in
                let candidates = UnsafeBufferPointer(rebasing: all[start...])
                let results = UnsafeMutableBufferPointer(rebasing: allResults[start..<(start + count)])
                if count >= Self.parallelHashThreshold {
                    let job = HashJob(frame: frame, bytesPerRow: bytesPerRow, grid: grid,
                                      candidates: candidates, results: results,
                                      chunkSize: Self.hashChunkSize)
                    let chunks = (count + Self.hashChunkSize - 1) / Self.hashChunkSize
                    DispatchQueue.concurrentPerform(iterations: chunks) { job.run($0) }
                } else {
                    for i in 0..<count {
                        let (x, y, tw, th) = grid.rect(of: Int(candidates[i]))
                        results[i] = XXH64.hashRows(frame: frame, bytesPerRow: bytesPerRow,
                                                    x: x, y: y, tw: tw, th: th)
                    }
                }
            }
        }
    }

    // MARK: - Per-tile codec limits

    static let webpTileLimit = 320 // z4 ≈ 240 µs/tile serial; fanned out across workers ≈ 8 ms worst case
    #if os(macOS)
    /// Minimum full 64×64 VP8L tile count before offloading the tick's VP8L batch
    /// to the Apple-silicon Metal GPU on 12+ core Macs (`768`, accounting for cold-clock
    /// GPU DVFS between paced 60 Hz ticks; measured on real 5K `.scap` traces in BENCHMARKS.md).
    static let metalWebpMinTiles = 768
    /// Lower Metal VP8L offload threshold (`192` full 64×64 tiles) on base `Apple7` (`7/8`-core M1,
    /// `<= 4` P-cores) Hosts where `SendGovernor`-chunked `192–512`-tile post-dissolve repaints
    /// otherwise saturate the 4 Firestorm P-cores and trigger `INV-4` capture drops.
    static let baseApple7MetalWebpMinTiles = 192
    var effectiveMetalWebpMinTiles: Int {
        hostIsBaseApple7GPU ? Self.baseApple7MetalWebpMinTiles : Self.metalWebpMinTiles
    }
    #endif
    static let webpTileLimitSettleCap = 4096 // ~15 ms on Metal GPU (~45 ms on 12-core CPU)
    /// DELTA — per-worker per-tick pixel budget for VP8L sub-rect trials
    /// (~250k px ≈ 4–8 ms of VP8L per worker, in parallel).
    static let deltaWebpPixelBudgetPerWorker = 250_000

    /// Parallel payload-encode job: strided ownership (worker w takes tiles
    /// w, w+W, …) so each worker exclusively owns one codec-scratch context.
    /// All writes are disjoint per tile (INV-safe data parallelism, §8.8).
    struct PayloadEncodeJob: @unchecked Sendable {
        let frame: UnsafeRawBufferPointer
        let bytesPerRow: Int
        let grid: TileGrid
        let tiles: UnsafeBufferPointer<Int32>
        let retentionBase: UnsafeMutableRawPointer
        let outBase: UnsafeMutableRawPointer
        let meta: UnsafeMutableBufferPointer<EncodedMeta>
        let count: Int
        let workers: [EncodeWorker]
        let webpTry: UnsafeBufferPointer<UInt8>
        let lossyTry: UnsafeBufferPointer<UInt8>
        let deltaBases: UnsafeBufferPointer<UInt64>
        let shadow: UnsafeRawBufferPointer
        let canvasWidth: Int
        let vp8lEffort: Int32
        let lossyQuality: Float
        let allowVP8L: Bool
        let allowWebPL10: Bool
        let metalLsbOut: UnsafeMutableRawPointer?
        let metalLsbMeta: UnsafeMutableBufferPointer<MetalLsbMeta>?

        func run(_ worker: Int) {
            let ctx = workers[worker]
            var q = worker
            while q < count {
                encodeOne(q, ctx)
                q += workers.count
            }
        }

        func runSerially() {
            let ctx = workers[0]
            for q in 0..<count {
                encodeOne(q, ctx)
            }
        }

        private func encodeOne(_ q: Int, _ ctx: EncodeWorker) {
            let idx = Int(tiles[q])
            let (x, y, tw, th) = grid.rect(of: idx)
            let tightLen = tw * th * 4
            let tightDst = UnsafeMutableRawBufferPointer(
                start: retentionBase.advanced(by: q * HostEngine.tileBytes), count: HostEngine.tileBytes)
            TileOps.extract(src: frame, bytesPerRow: bytesPerRow, x: x, y: y, tw: tw, th: th, into: tightDst)
            let tight = UnsafeRawBufferPointer(start: tightDst.baseAddress!, count: tightLen)
            let out = UnsafeMutableRawBufferPointer(
                start: outBase.advanced(by: q * HostEngine.tileBytes), count: HostEngine.tileBytes)

            // INV-1: every candidate fully defines the tile. Best-of wins.
            var bestOp = Opcode.raw
            var bestLen = tightLen
            let lz4Len = ctx.codec.encode(src: tight, dst: out)
            if lz4Len > 0 && lz4Len < bestLen {
                bestOp = Opcode.lz4
                bestLen = lz4Len
            }
            // Lossy-first churning tile (#121): when no video region can form and
            // ≥ 32 tiles are actively churning, try fast single-pass VP8 lossy and
            // skip LZBITMAP / VP8L / DELTA. Require at least a 2× byte win over
            // min(RAW, LZ4) so compact text/UI tiles stay crisp lossless (and
            // SCROLL-eligible) while photographic/video churn (5–20× smaller) goes lossy.
            if lossyTry[q] != 0 {
                let lossyLen = ctx.webp.encodeLossyFast(src: tight, width: tw, height: th,
                                                        quality: lossyQuality, dst: ctx.scratch)
                if lossyLen > 0 && lossyLen * 2 < bestLen {
                    out.baseAddress!.copyMemory(from: ctx.scratch.baseAddress!, byteCount: lossyLen)
                    bestOp = Opcode.webp
                    bestLen = lossyLen
                }
                meta[q] = EncodedMeta(opcode: bestOp, length: Int32(bestLen),
                                      cheapLength: Int32(bestLen), webpOutcome: 0)
                return
            }
            // Skip Apple LZBITMAP on tiles already probing VP8L (CPU or Metal):
            // with rust/webp Pass 2 + Metal VP8L, VP8L dominates LZBITMAP on text/UI
            // and redundant LZBITMAP trials accounted for ~45–50 % of tile encode CPU.
            // Tiles routed away from VP8L by positional backoff or above the CPU VP8L
            // limit still try LZBITMAP as their cheap fallback.
            let tryBitmap = webpTry[q] == 0
            if tryBitmap {
                let bitmapLen = ctx.codec.encodeBitmap(src: tight, dst: ctx.scratch)
                if bitmapLen > 0 && bitmapLen < bestLen {
                    out.baseAddress!.copyMemory(from: ctx.scratch.baseAddress!, byteCount: bitmapLen)
                    bestOp = Opcode.lzbitmap
                    bestLen = bitmapLen
                }
            }
            // DELTA (§4.8) — hash-pinned delta vs the ACKed shadow. Two candidates:
            // whole-tile XOR (sparse → compresses hard) and absolute
            // changed-bbox sub-rect; whichever beats the full-tile best-of
            // ships as Opcode.delta with the base hash pinned. Measured on
            // the typing trace: combined ≈ 59 % of full-tile bytes.
            func tryDelta(_ bestLen: inout Int, _ bestOp: inout UInt8) {
                let baseHash = deltaBases[q]
                guard baseHash != 0 else { return }
                let baseDst = UnsafeMutableRawBufferPointer(
                    start: ctx.base.baseAddress, count: HostEngine.tileBytes)
                _ = TileOps.extract(src: shadow, bytesPerRow: canvasWidth * 4,
                                    x: x, y: y, tw: tw, th: th, into: baseDst)
                // XOR + changed bbox in one pass (u32 words).
                var minX = tw, maxX = -1, minY = th, maxY = -1
                var changedPx = 0
                let curW = tight.bindMemory(to: UInt32.self)
                let baseW = UnsafeRawBufferPointer(start: ctx.base.baseAddress, count: tightLen)
                    .bindMemory(to: UInt32.self)
                let deltaW = ctx.delta.bindMemory(to: UInt32.self)
                for row in 0..<th {
                    for col in 0..<tw {
                        let i = row * tw + col
                        let d = curW[i] ^ baseW[i]
                        deltaW[i] = d
                        if d != 0 {
                            changedPx += 1
                            minX = min(minX, col); maxX = max(maxX, col)
                            minY = min(minY, row); maxY = max(maxY, row)
                        }
                    }
                }
                guard maxX >= minX else { return } // identical to base (hash collision)
                // Candidate 0: whole-tile XOR, best-of inner (cheap pass first;
                // gated VP8L runs below once sub-rect's exact size is known).
                let xorSrc = UnsafeRawBufferPointer(start: ctx.delta.baseAddress, count: tightLen)
                var innerOp0: UInt8 = 0
                var innerLen0 = Int.max
                let inner0 = UnsafeMutableRawBufferPointer(
                    start: ctx.inner.baseAddress, count: HostEngine.tileBytes)
                let xl = ctx.codec.encode(src: xorSrc, dst: inner0)
                if xl > 0 { innerOp0 = Opcode.lz4; innerLen0 = xl }
                if tryBitmap {
                    let xb = ctx.codec.encodeBitmap(src: xorSrc, dst: ctx.scratch)
                    if xb > 0 && xb < innerLen0 {
                        ctx.inner.baseAddress!.copyMemory(from: ctx.scratch.baseAddress!, byteCount: xb)
                        innerOp0 = Opcode.lzbitmap; innerLen0 = xb
                    }
                }
                // Candidate 1: absolute sub-rect, best-of inner.
                let sw = maxX - minX + 1
                let sh = maxY - minY + 1
                let subLen = sw * sh * 4
                for row in 0..<sh {
                    ctx.sub.baseAddress!.advanced(by: row * sw * 4)
                        .copyMemory(from: tight.baseAddress!.advanced(by: ((minY + row) * tw + minX) * 4),
                                    byteCount: sw * 4)
                }
                let subSrc = UnsafeRawBufferPointer(start: ctx.sub.baseAddress, count: subLen)
                var innerOp1 = Opcode.raw
                var innerLen1 = subLen
                var subInInner = false
                let sl = ctx.codec.encode(src: subSrc, dst: ctx.scratch)
                if sl > 0 && sl < innerLen1 {
                    ctx.inner.baseAddress!.advanced(by: HostEngine.tileBytes)
                        .copyMemory(from: ctx.scratch.baseAddress!, byteCount: sl)
                    innerOp1 = Opcode.lz4; innerLen1 = sl; subInInner = true
                }
                if tryBitmap {
                    let sb = ctx.codec.encodeBitmap(src: subSrc, dst: ctx.scratch)
                    if sb > 0 && sb < innerLen1 {
                        ctx.inner.baseAddress!.advanced(by: HostEngine.tileBytes)
                            .copyMemory(from: ctx.scratch.baseAddress!, byteCount: sb)
                        innerOp1 = Opcode.lzbitmap; innerLen1 = sb; subInInner = true
                    }
                }
                let subCheapLen = innerLen1
                // VP8L on the sub-rect draws from a per-worker pixel budget —
                // sub-rect probes are where the scroll-residual win lives
                // (measured 8.5 → 5.4 MB/s), but unbounded they double the
                // tick p95. Tiny rects ride free; on active/settle bursts past
                // `webpTileLimit` (or Metal-offloaded full tiles), sub-rect VP8L
                // stays bounded by the per-worker pixel budget rather than
                // piggybacking on full-tile `webpTry`.
                let subPx = sw * sh
                let allowAnyVP8L = allowVP8L || allowWebPL10
                var allowWebp = allowAnyVP8L && ((webpTry[q] == 1 && count <= HostEngine.webpTileLimit) || subPx <= 1024)
                if allowAnyVP8L && !allowWebp && ctx.webpSubPixelBudget >= subPx {
                    ctx.webpSubPixelBudget -= subPx
                    allowWebp = true
                }
                let sww: Int
                let subWebpOp: UInt8
                if allowWebp && allowVP8L {
                    sww = ctx.webp.encodeLossless(src: subSrc, width: sw, height: sh,
                                                  effort: vp8lEffort, dst: ctx.scratch)
                    subWebpOp = Opcode.webpl
                } else if allowWebp && allowWebPL10 {
                    sww = WebPL10Codec.encode(
                        src: subSrc, width: sw, height: sh, effort: vp8lEffort,
                        tryBitmap: count <= HostEngine.webpTileLimit,
                        webp: ctx.webp, lz4: ctx.codec,
                        msbScratch: ctx.msbScratch, lsbRawScratch: ctx.lsbRaw,
                        lsbLz4Scratch: ctx.lsbLz4, lsbBmScratch: ctx.lsbBm,
                        into: ctx.scratch, maxTotal: subLen - 1
                    )
                    subWebpOp = Opcode.webpl10
                } else {
                    sww = 0
                    subWebpOp = Opcode.webpl
                }
                if sww > 0 && sww < innerLen1 {
                    ctx.inner.baseAddress!.advanced(by: HostEngine.tileBytes)
                        .copyMemory(from: ctx.scratch.baseAddress!, byteCount: sww)
                    innerOp1 = subWebpOp; innerLen1 = sww; subInInner = true
                }
                let total1 = DeltaPayload.subRectHeaderBytes + innerLen1
                // Candidate 0 VP8L (whole-tile XOR + Opcode.webpl / Opcode.webpl10): shipped
                // Viewers already decode DELTA mode 0 with inner VP8L (exact=1
                // preserves RGB even when opaque XOR zeros alpha). Gated on
                // CPU-VP8L-probed tiles (`webpTry[q] == 1`: ≤ 320 on Intel/CPU,
                // < 768 on Apple silicon since ≥ 768 offloads to Metal with
                // `webpTry == 2`) and sparsity/compressibility so giant pan/scroll
                // bursts (maps, photos) and solid text sub-rects pay zero extra
                // CPU, while sparse/non-rectangular or translucent overlays
                // (cursors, drop shadows, window animations, tab highlights)
                // compress tightly at effort ≤ 1 without starving sub-rect VP8L.
                if allowAnyVP8L && webpTry[q] == 1 {
                    let totalPx = tw * th
                    let total0Cheap = innerLen0 == Int.max ? Int.max : DeltaPayload.wholeTileHeaderBytes + innerLen0
                    let targetLen = min(bestLen, min(total0Cheap, total1))
                    let xorBeatsSubCheap = innerLen0 < subCheapLen
                    if targetLen > 96
                        && innerLen0 < (tightLen >> 1)
                        && innerLen0 < targetLen * 3
                        && changedPx * 4 <= totalPx * 3
                        && (changedPx * 3 <= subPx * 2 || xorBeatsSubCheap) {
                        let xw: Int
                        let xorWebpOp: UInt8
                        if allowVP8L {
                            xw = ctx.webp.encodeLossless(src: xorSrc, width: tw, height: th,
                                                         effort: min(vp8lEffort, 1), dst: ctx.scratch)
                            xorWebpOp = Opcode.webpl
                        } else {
                            xw = WebPL10Codec.encode(
                                src: xorSrc, width: tw, height: th, effort: min(vp8lEffort, 1),
                                tryBitmap: count <= HostEngine.webpTileLimit,
                                webp: ctx.webp, lz4: ctx.codec,
                                msbScratch: ctx.msbScratch, lsbRawScratch: ctx.lsbRaw,
                                lsbLz4Scratch: ctx.lsbLz4, lsbBmScratch: ctx.lsbBm,
                                into: ctx.scratch, maxTotal: tightLen - 1
                            )
                            xorWebpOp = Opcode.webpl10
                        }
                        if xw > 0 && xw < innerLen0 {
                            ctx.inner.baseAddress!.copyMemory(from: ctx.scratch.baseAddress!, byteCount: xw)
                            innerOp0 = xorWebpOp
                            innerLen0 = xw
                        }
                    }
                }
                let total0 = innerLen0 == Int.max ? Int.max : DeltaPayload.wholeTileHeaderBytes + innerLen0
                // Pick the winner (must beat the full-tile best strictly).
                let useSub = total1 < total0
                let total = useSub ? total1 : total0
                guard total < bestLen, total <= HostEngine.tileBytes else { return }
                var w = DeltaPayload.writeHeader(
                    baseHash: baseHash,
                    subRect: useSub ? (x: minX, y: minY, width: sw, height: sh) : nil,
                    innerOpcode: useSub ? innerOp1 : innerOp0, into: out)
                if useSub {
                    if subInInner {
                        out.baseAddress!.advanced(by: w).copyMemory(
                            from: ctx.inner.baseAddress!.advanced(by: HostEngine.tileBytes),
                            byteCount: innerLen1)
                    } else {
                        out.baseAddress!.advanced(by: w).copyMemory(
                            from: ctx.sub.baseAddress!, byteCount: innerLen1)
                    }
                    w += innerLen1
                } else {
                    out.baseAddress!.advanced(by: w).copyMemory(
                        from: ctx.inner.baseAddress!, byteCount: innerLen0)
                    w += innerLen0
                }
                bestOp = Opcode.delta
                bestLen = w
            }

            let cheapBestLen = bestLen
            var webpOutcome: UInt8 = 0
            if allowVP8L && webpTry[q] == 1 {
                let webpLen = ctx.webp.encodeLossless(src: tight, width: tw, height: th,
                                                      effort: vp8lEffort, dst: ctx.scratch)
                if webpLen > 0 && webpLen < bestLen {
                    // Any strict win still ships (INV-free byte savings)…
                    out.baseAddress!.copyMemory(from: ctx.scratch.baseAddress!, byteCount: webpLen)
                    bestOp = Opcode.webpl
                    // …but only a decisive win keeps the position probing.
                    webpOutcome = webpLen + max(bestLen >> 4, 32) <= bestLen ? 1 : 2
                    bestLen = webpLen
                } else {
                    webpOutcome = 2 // failed the RAW gate or lost to a cheap codec
                }
            } else if allowWebPL10 && webpTry[q] == 1 {
                let webpLen = WebPL10Codec.encode(
                    src: tight, width: tw, height: th, effort: vp8lEffort,
                    tryBitmap: count <= HostEngine.webpTileLimit,
                    webp: ctx.webp, lz4: ctx.codec,
                    msbScratch: ctx.msbScratch, lsbRawScratch: ctx.lsbRaw,
                    lsbLz4Scratch: ctx.lsbLz4, lsbBmScratch: ctx.lsbBm,
                    into: ctx.scratch, maxTotal: tightLen - 1
                )
                if webpLen > 0 && webpLen < bestLen {
                    out.baseAddress!.copyMemory(from: ctx.scratch.baseAddress!, byteCount: webpLen)
                    bestOp = Opcode.webpl10
                    webpOutcome = webpLen + max(bestLen >> 4, 32) <= bestLen ? 1 : 2
                    bestLen = webpLen
                } else {
                    webpOutcome = 2
                }
            } else if allowWebPL10 && webpTry[q] == 2, let lsbOutBase = metalLsbOut, let lsbMetaBuf = metalLsbMeta {
                // Overlapped with Metal GPU MSB8 VP8L: extract & LZ4-compress the 6-bit LSBs
                // on CPU workers (zero extra DRAM traffic since `tight` is hot in L1 cache).
                if let info = RustWebP.extractRGB10A2LSB6(src: tight, pixelCount: tw * th, lsbDst: ctx.lsbRaw) {
                    let comp = WebPL10Codec.compressLSB6(
                        info: info,
                        rawPacked6: UnsafeRawBufferPointer(ctx.lsbRaw),
                        lz4: ctx.codec,
                        lz4Scratch: ctx.lsbLz4,
                        bmScratch: nil,
                        tryBitmap: false
                    )
                    if comp.length > 0 && comp.mode != WebPL10LSBMode.const, let srcPtr = comp.ptr {
                        lsbOutBase.advanced(by: q * WebPL10Codec.fullTileLsbBytes)
                            .copyMemory(from: srcPtr, byteCount: comp.length)
                    }
                    lsbMetaBuf[q] = MetalLsbMeta(
                        mode: comp.mode, constByte: comp.constByte, length: UInt16(comp.length)
                    )
                }
            }
            tryDelta(&bestLen, &bestOp)
            meta[q] = EncodedMeta(opcode: bestOp, length: Int32(bestLen),
                                  cheapLength: Int32(cheapBestLen), webpOutcome: webpOutcome)
        }
    }
}
