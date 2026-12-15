import Dispatch
import GlassActCodec // RustWebPDecoder
import GlassActWire  // KeyframeCodec, Serial

/// Lossless keyframe apply (§4.7). A keyframe is a batch of one giant record: decode
/// the striped image (stripes in parallel), then per-tile LWW apply (blit +
/// tileSeq advance — unlike lossy video frames, this is definitive
/// content). The engine ACKs only on successful application; a decode
/// failure sends nothing and the host's timeout repaints via the tile path.
///
/// Queue confinement: stored inline in `ViewerEngine` and called only on
/// the engine's confining queue (the app's `applyQueue`); the stripe
/// workers it fans out to are joined before `apply` returns. Noncopyable
/// because it owns the decode scratch (freed in `deinit`).
struct KeyframeApplier: ~Copyable {
    enum Outcome {
        /// Invalid geometry/codec or a stripe failed to decode: nothing
        /// applied, no ACK.
        case dropped
        /// Lossy first paint (video-frame semantics): blitted under the
        /// LWW gate without advancing tileSeq; never ACKed.
        case appliedTransient
        /// Lossless keyframe: blitted and tileSeq advanced; ACK it.
        case applied
    }

    /// Grow-only decode target for the keyframe rect.
    private var scratch: UnsafeMutableRawBufferPointer?
    private var scratchCapacity = 0
    /// Dedicated per-stripe Rust WebP decoders (one per stripe slot, joined
    /// before `apply` returns) so parallel stripe decodes keep warm scratch
    /// buffers across keyframes without contention or pool eviction (INV-7).
    private var decoders: [RustWebPDecoder] = []
    /// Dedicated per-stripe LZ4/LZBITMAP codecs for `KeyframeCodec.webpl10Striped`.
    private var lz4Codecs: [LZ4Codec] = []
    /// Grow-only per-stripe LSB decode scratch (`packed6Len + 1` per stripe, `INV-7`).
    private var lsbScratch: UnsafeMutableRawBufferPointer?
    private var lsbScratchStride = 0
    private var lsbScratchStripes = 0
    /// Reusable per-stripe success flags (avoids per-keyframe allocation).
    private var results: [Bool] = []

    init() {}

    deinit {
        scratch?.deallocate()
        lsbScratch?.deallocate()
    }

    /// Frees the scratch and stripe decoders (in-session geometry change);
    /// both regrow on demand.
    mutating func releaseScratch() {
        scratch?.deallocate()
        scratch = nil
        scratchCapacity = 0
        lsbScratch?.deallocate()
        lsbScratch = nil
        lsbScratchStride = 0
        lsbScratchStripes = 0
        decoders.removeAll(keepingCapacity: false)
        lz4Codecs.removeAll(keepingCapacity: false)
        results.removeAll(keepingCapacity: false)
    }

    /// Decodes the keyframe and applies it to the canvas, per tile under the
    /// LWW gate.
    mutating func apply(seq: UInt32, x: Int, y: Int, w: Int, h: Int,
                        codec: UInt8, stripes: [[UInt8]],
                        colorMode: ColorMode = .sRGB8,
                        canvas: UnsafeMutableRawBufferPointer, grid: TileGrid,
                        tileSeq: inout ContiguousArray<UInt32>,
                        dirty: inout DirtyTiles) -> Outcome {
        let codecValid: Bool
        switch codec {
        case KeyframeCodec.vp8lStriped:
            codecValid = true
        case KeyframeCodec.webpLossyStriped:
            codecValid = !colorMode.is10Bit
        case KeyframeCodec.webpl10Striped, KeyframeCodec.webpLossy10Striped:
            codecValid = colorMode.is10Bit
        default:
            codecValid = false
        }
        guard codecValid,
              !stripes.isEmpty, // the parser guarantees ≥ 1; the band math divides by it
              w >= 1, h >= 1, x >= 0, y >= 0,
              x + w <= grid.width, y + h <= grid.height,
              x % TileGrid.tileSize == 0, y % TileGrid.tileSize == 0 else {
            return .dropped
        }
        // A lossy first paint has video-frame semantics — blit under the
        // LWW gate, but never advance tileSeq and never ACK. Everything that
        // follows (the lossless keyframe, any record) overwrites it.
        let transient = codec == KeyframeCodec.webpLossyStriped || codec == KeyframeCodec.webpLossy10Striped
        let rectBytes = w * h * 4
        if scratchCapacity < rectBytes {
            scratch?.deallocate()
            scratch = .allocate(byteCount: rectBytes, alignment: 64)
            scratchCapacity = rectBytes
        }
        let scratch = scratch!
        let rowBytes = w * 4
        let bandH = (h + stripes.count - 1) / stripes.count
        // Every stripe must own rows, and together they must cover h exactly.
        guard (stripes.count - 1) * bandH < h else { return .dropped }

        while decoders.count < stripes.count {
            decoders.append(RustWebPDecoder())
        }
        if codec == KeyframeCodec.webpl10Striped {
            while lz4Codecs.count < stripes.count {
                lz4Codecs.append(LZ4Codec())
            }
            let needStride = WebPL10Payload.packed6ByteCount(pixels: w * bandH) + 1
            if lsbScratch == nil || lsbScratchStride < needStride || lsbScratchStripes < stripes.count {
                lsbScratch?.deallocate()
                let newStride = max(lsbScratchStride, needStride)
                let newStripes = max(lsbScratchStripes, stripes.count)
                lsbScratch = .allocate(byteCount: newStride * newStripes, alignment: 64)
                lsbScratchStride = newStride
                lsbScratchStripes = newStripes
            }
        }
        if results.count < stripes.count {
            results.append(contentsOf: repeatElement(false, count: stripes.count - results.count))
        }
        for i in 0..<stripes.count { results[i] = false }

        // Stripes decode into disjoint row bands of the scratch using disjoint
        // per-stripe decoders, so they run in parallel — the host encodes them
        // that way; decoding them one by one would stall datagram apply, ACKs
        // and present for the whole frame.
        let lsbBase = lsbScratch?.baseAddress
        let lsbStride = lsbScratchStride
        let ok = decoders.withUnsafeBufferPointer { decBuf in
            lz4Codecs.withUnsafeBufferPointer { lz4Buf in
                results.withUnsafeMutableBufferPointer { resBuf in
                    let job = StripeJob(stripes: stripes, decoders: decBuf, lz4Codecs: lz4Buf,
                                        scratch: scratch, lsbScratchBase: lsbBase, lsbScratchStride: lsbStride,
                                        rowBytes: rowBytes, bandH: bandH, width: w, height: h,
                                        codec: codec, results: resBuf)
                    return job.run()
                }
            }
        }
        guard ok else {
            return .dropped // no ACK — the host times out and repaints via tiles
        }

        let ts = TileGrid.tileSize
        for tr in (y / ts)...((y + h - 1) / ts) {
            for tc in (x / ts)...((x + w - 1) / ts) {
                let idx = tr * grid.cols + tc
                guard Serial.newer(seq, than: tileSeq[idx]) else { continue }
                let tx = tc * ts
                let ty = tr * ts
                let copyW = min(tx + ts, x + w) - tx
                let copyH = min(ty + ts, y + h) - ty
                for r in 0..<copyH {
                    canvas.baseAddress!
                        .advanced(by: ((ty + r) * grid.width + tx) * 4)
                        .copyMemory(from: scratch.baseAddress!
                            .advanced(by: (ty - y + r) * rowBytes + (tx - x) * 4),
                                    byteCount: copyW * 4)
                }
                if !transient {
                    tileSeq[idx] = seq
                }
                dirty.mark(idx)
                traceTile(idx, "viewer keyframe apply seq=\(seq) transient=\(transient)")
            }
        }
        return transient ? .appliedTransient : .applied
    }

    /// Parallel stripe decode. `@unchecked Sendable`: each worker `i` has
    /// exclusive access to `decoders[i]`, its own row band of `scratch`, and
    /// `results[i]`; the caller blocks until all finish.
    private struct StripeJob: @unchecked Sendable {
        let stripes: [[UInt8]]
        let decoders: UnsafeBufferPointer<RustWebPDecoder>
        let lz4Codecs: UnsafeBufferPointer<LZ4Codec>
        let scratch: UnsafeMutableRawBufferPointer
        let lsbScratchBase: UnsafeMutableRawPointer?
        let lsbScratchStride: Int
        let rowBytes: Int
        let bandH: Int
        let width: Int
        let height: Int
        let codec: UInt8
        let results: UnsafeMutableBufferPointer<Bool>

        func run() -> Bool {
            DispatchQueue.concurrentPerform(iterations: stripes.count) { i in
                let row = i * bandH
                let bh = min(bandH, height - row)
                let dst = UnsafeMutableRawBufferPointer(
                    start: scratch.baseAddress!.advanced(by: row * rowBytes), count: bh * rowBytes)
                let dec = decoders[i]
                let n = stripes[i].withUnsafeBytes { src -> Int in
                    switch codec {
                    case KeyframeCodec.vp8lStriped:
                        return dec.decodeLossless(src: src, width: width, height: bh, dst: dst)
                    case KeyframeCodec.webpLossyStriped:
                        return dec.decodeBGRA(src: src, width: width, height: bh, dst: dst)
                    case KeyframeCodec.webpl10Striped:
                        guard let lsbBase = lsbScratchBase else { return 0 }
                        let lsbSlice = UnsafeMutableRawBufferPointer(
                            start: lsbBase.advanced(by: i * lsbScratchStride), count: lsbScratchStride
                        )
                        return WebPL10Codec.decode(
                            payload: src, width: width, height: bh,
                            webp: dec, lz4: lz4Codecs[i], lsbScratch: lsbSlice, into: dst
                        )
                    case KeyframeCodec.webpLossy10Striped:
                        return dec.decodeBGRAToRGB10A2(src: src, width: width, height: bh, dst: dst)
                    default:
                        return 0
                    }
                }
                results[i] = n == bh * rowBytes
            }
            for i in 0..<stripes.count {
                if !results[i] { return false }
            }
            return true
        }
    }
}
