// replay --mode loop --doublepay: how much of what was sent paid for the
// same pixels twice, once as video and again as the lossless settle when the
// region went still (DoublePayLedger in GlassActCore holds the attribution
// rules). Measurement only.
import Foundation
import GlassActCodec
import GlassActCore

/// One CSV line per closed stay (and per stay still open, closeUS 0), for
/// offline analysis.
func writeDoublePayEvents(_ dp: DoublePayLedger, to path: String, lastFrameUS: UInt64) {
    var s = "# lastFrameUS \(lastFrameUS)\ntile,kind,cold,formation,startUS,lastChangeUS,leaveUS,closeUS,stayBytes,finalBytes,settleBytes,sends,open\n"
    func line(_ e: DoublePayLedger.Event, _ open: Int) {
        s += "\(e.tile),\(e.kind.rawValue),\(e.coldStart ? 1 : 0),\(e.formationClaim ? 1 : 0),\(e.startUS),\(e.lastChangeUS),"
            + "\(e.leaveUS),\(e.closeUS),\(Int(e.stayBytes)),\(Int(e.finalBytes)),\(Int(e.settleBytes)),\(e.sends),\(open)\n"
    }
    for i in 0..<dp.eventCount { line(dp.event(i), 0) }
    dp.openStays { e, settling in line(e, settling ? 2 : 1) }
    FileManager.default.createFile(atPath: path, contents: Data(s.utf8))
}

func printDoublePay(_ dp: DoublePayLedger, host: HostEngine, lastFrameUS: UInt64) {
    let total = Double(host.stats.bytesOut)
    let tileBytes = Double(host.stats.tileBytesOut)
    let videoBytes = Double(host.stats.videoBytesSent)
    let keyframeBytes = Double(host.stats.keyframeBytesSent)

    struct Bucket {
        var n = 0
        var stay = 0.0, final = 0.0, settle = 0.0, minStay = 0.0, minFinal = 0.0
        var inVideoUS: [Double] = [], stillUS: [Double] = [], sizes: [Double] = []
        mutating func add(_ e: DoublePayLedger.Event) {
            n += 1
            stay += e.stayBytes
            final += e.finalBytes
            settle += e.settleBytes
            minStay += min(e.stayBytes, e.settleBytes)
            minFinal += min(e.finalBytes, e.settleBytes)
            inVideoUS.append(Double(e.leaveUS &- e.startUS))
            stillUS.append(Double(e.leaveUS &- e.lastChangeUS))
            sizes.append(e.settleBytes)
        }
        mutating func merge(_ b: Bucket) {
            n += b.n; stay += b.stay; final += b.final; settle += b.settle
            minStay += b.minStay; minFinal += b.minFinal
            inVideoUS += b.inVideoUS; stillUS += b.stillUS; sizes += b.sizes
        }
    }
    // Stays that ended in a lossless send (settles), by when they left
    // video: the cold start (the session's first picture), during the trace,
    // or after the last frame (still in video when the trace ended).
    var cold = Bucket(), inTrace = Bucket(), atEnd = Bucket()
    var reclaimed = 0, reclaimedBytes = 0.0
    // Stays that ended in a free REVEAL.
    var revealCold = Bucket(), revealInTrace = Bucket(), revealAtEnd = Bucket()
    // Region-level settles: tiles leaving video on the same tick.
    struct Episode { var tiles = 0; var settle = 0.0; var stay = 0.0; var minStay = 0.0; var atEnd = false }
    var episodes: [UInt64: Episode] = [:]
    func classify(_ e: DoublePayLedger.Event, open: Bool) {
        let end = open || e.leaveUS > lastFrameUS
        // Cold start: the first picture's content, never changed while in
        // video. A first-region tile that changed under video counts as motion.
        var e = e
        e.coldStart = e.coldStart && e.lastChangeUS == e.startUS
        if e.kind == .reveal {
            if e.coldStart { revealCold.add(e) } else if end { revealAtEnd.add(e) } else { revealInTrace.add(e) }
            return
        }
        if e.kind == .settledThenReclaimed { reclaimed += 1; reclaimedBytes += e.settleBytes }
        if e.coldStart { cold.add(e) } else if end { atEnd.add(e) } else { inTrace.add(e) }
        if !e.coldStart && e.settleBytes > 0 {
            var ep = episodes[e.leaveUS] ?? Episode()
            ep.tiles += 1
            ep.settle += e.settleBytes
            ep.stay += e.stayBytes
            ep.minStay += min(e.stayBytes, e.settleBytes)
            ep.atEnd = end
            episodes[e.leaveUS] = ep
        }
    }
    for i in 0..<dp.eventCount { classify(dp.event(i), open: false) }
    // Still open after the settle phase: in video, or left and unconfirmed.
    var openInVideo = 0, openInVideoBytes = 0.0, openSettling = 0, openSettlingBytes = 0.0
    var openSettlingVideo = 0.0
    dp.openStays { e, settling in
        if settling {
            openSettling += 1
            openSettlingBytes += e.settleBytes
            openSettlingVideo += e.stayBytes
        } else {
            openInVideo += 1
            openInVideoBytes += e.stayBytes
        }
    }
    var motion = inTrace
    motion.merge(atEnd)
    var all = motion
    all.merge(cold)
    let settleBytes = dp.settleTileBytes
    let neverVideo = tileBytes - settleBytes
    let revealedVideo = revealCold.stay + revealInTrace.stay + revealAtEnd.stay
    let attributed = all.stay + revealedVideo + openInVideoBytes + openSettlingVideo
        + dp.syncBytesOnExactTiles + dp.unattributedFrameBytes
    func mb(_ b: Double) -> String { String(format: "%.2f MB", b / 1_048_576) }
    func pct(_ b: Double, _ of: Double? = nil) -> String {
        let d = of ?? total
        return String(format: "%.1f%%", d > 0 ? 100 * b / d : 0)
    }
    func q(_ xs: [Double], _ p: Double) -> Double { xs.isEmpty ? 0 : percentile(xs.sorted(), p) }
    func dist(_ b: Bucket) -> String {
        guard b.n > 0 else { return "none" }
        return String(format: "%d tiles, %@ · per tile p50 %.0f B p90 %.0f B · in video p50 %.2f s p90 %.2f s · still before leaving p50 %.2f s",
                      b.n, mb(b.settle), q(b.sizes, 0.5), q(b.sizes, 0.9),
                      q(b.inVideoUS, 0.5) / 1e6, q(b.inVideoUS, 0.9) / 1e6, q(b.stillUS, 0.5) / 1e6)
    }
    let eps = Array(episodes.values)
    let epTiles = eps.map { Double($0.tiles) }
    let epBytes = eps.map { $0.settle }
    let epMin = eps.reduce(0.0) { $0 + min($1.stay, $1.settle) }
    print("""
      double payment (DoublePayLedger; \(dp.eventCount) stays closed, \(dp.eventsDropped) dropped):
        total \(mb(total)) = tiles \(mb(tileBytes)) + video \(mb(videoBytes)) + keyframes \(mb(keyframeBytes)) + other \(mb(total - tileBytes - videoBytes - keyframeBytes))  (ledger saw tiles \(mb(dp.tileBytes)))
        tiles never in video \(mb(neverVideo)) (\(pct(neverVideo)))  settle \(mb(settleBytes)) (\(pct(settleBytes))): \
    cold start \(mb(cold.settle)), in trace \(mb(inTrace.settle)), after the last frame \(mb(atEnd.settle)), unconfirmed \(mb(openSettlingBytes)) (\(openSettling) tiles), re-claimed \(mb(reclaimedBytes)) (\(reclaimed))
        video frames \(mb(dp.videoFrameBytes)) in \(dp.videoFrames) (sync \(mb(dp.videoSyncFrameBytes)) in \(dp.videoSyncFrames)); messages and framing \(mb(videoBytes - dp.videoFrameBytes)); attributed \(mb(attributed)):
          on stays that settled: \(mb(all.stay)) (\(pct(all.stay, dp.videoFrameBytes)) of video) — cold start \(mb(cold.stay)), \
    in trace \(mb(inTrace.stay)), in video at the end \(mb(atEnd.stay)); on final content \(mb(all.final))
          on stays revealed free: \(mb(revealedVideo)) (\(pct(revealedVideo, dp.videoFrameBytes))) — cold \(mb(revealCold.stay)) in trace \(mb(revealInTrace.stay)) at end \(mb(revealAtEnd.stay))
          sync frames on exact tiles \(mb(dp.syncBytesOnExactTiles))  unclaimed frames \(mb(dp.unattributedFrameBytes))  open in video \(mb(openInVideoBytes)) (\(openInVideo))  open settling \(mb(openSettlingVideo))
        double payment A, settle ÷ total: all \(pct(settleBytes))  without cold start \(pct(motion.settle))  in trace only \(pct(inTrace.settle))
        double payment B, Σ min(stay's video, settle) ÷ total: all \(pct(all.minStay))  without cold start \(pct(motion.minStay))  \
    in trace only \(pct(inTrace.minStay))  (final content only \(pct(motion.minFinal)); per region episode \(pct(epMin)))
        settles cold start:   \(dist(cold))
        settles in trace:     \(dist(inTrace))
        settles at the end:   \(dist(atEnd))
        reveals: cold \(revealCold.n) in trace \(revealInTrace.n) at end \(revealAtEnd.n)
        episodes (tiles leaving video on one tick, no cold start): \(eps.count) (\(eps.filter { $0.atEnd }.count) after the last frame) \
    tiles p50 \(Int(q(epTiles, 0.5))) p90 \(Int(q(epTiles, 0.9))) max \(Int(epTiles.max() ?? 0)) · bytes p50 \(mb(q(epBytes, 0.5))) p90 \(mb(q(epBytes, 0.9))) max \(mb(epBytes.max() ?? 0))
    """)
    let json: [String: Double] = [
        "total": total, "tiles": tileBytes, "video": videoBytes, "keyframes": keyframeBytes,
        "videoFrames": dp.videoFrameBytes, "videoSync": dp.videoSyncFrameBytes,
        "neverVideo": neverVideo, "settle": settleBytes, "settleCold": cold.settle,
        "settleInTrace": inTrace.settle, "settleAtEnd": atEnd.settle, "settleOpen": openSettlingBytes,
        "videoSettled": all.stay, "videoSettledCold": cold.stay, "videoSettledInTrace": inTrace.stay,
        "videoSettledAtEnd": atEnd.stay, "videoRevealed": revealedVideo,
        "videoRevealedCold": revealCold.stay, "videoRevealedInTrace": revealInTrace.stay, "videoRevealedAtEnd": revealAtEnd.stay,
        "videoSyncOnExact": dp.syncBytesOnExactTiles, "videoUnattributed": dp.unattributedFrameBytes,
        "videoOpen": openInVideoBytes + openSettlingVideo,
        "minStayAll": all.minStay, "minStayMotion": motion.minStay, "minStayInTrace": inTrace.minStay,
        "minFinalMotion": motion.minFinal, "minEpisode": epMin,
        "nCold": Double(cold.n), "nInTrace": Double(inTrace.n), "nAtEnd": Double(atEnd.n),
        "nReveal": Double(revealCold.n + revealInTrace.n + revealAtEnd.n),
        "nEpisodes": Double(eps.count),
        "motionInVideoP50": q(motion.inVideoUS, 0.5), "motionInVideoP90": q(motion.inVideoUS, 0.9),
        "motionStillP50": q(motion.stillUS, 0.5),
        "motionSizeP50": q(motion.sizes, 0.5), "motionSizeP90": q(motion.sizes, 0.9),
        "epTilesP50": q(epTiles, 0.5), "epTilesP90": q(epTiles, 0.9), "epTilesMax": epTiles.max() ?? 0,
        "epBytesP50": q(epBytes, 0.5), "epBytesP90": q(epBytes, 0.9), "epBytesMax": epBytes.max() ?? 0,
    ]
    if let data = try? JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]),
       let line = String(data: data, encoding: .utf8) {
        print("  DOUBLEPAY_JSON \(line)")
    }
}

/// On a sample of settle sends: codes the exact tile, and the residual
/// tile − decoded video (what the viewer shows there until the record lands),
/// with the tile path's lossless codecs (best of RAW, LZ4, LZBITMAP and
/// VP8L at effort 4). The residual's size is what that settle would cost
/// with the decoded video as its predictor.
final class ResidualSampler {
    let every: Int
    let width: Int
    private var seen = 0
    struct Sums {
        var samples = 0
        var actual = 0       // what the tile path really sent (logical bytes)
        var tile = 0         // best-of on the exact tile
        var residual = 0     // best-of on the residual (better of the two mappings)
        var either = 0       // per tile, the smaller of tile and residual
        var wins = 0
        var tileVP8L = 0, residualVP8L = 0
        var psnrSum = 0.0, psnrN = 0, identical = 0
        // Codec-free check: order-0 entropy (bytes) of three prediction
        // residuals, per channel. DPCM = left neighbour; video = the decoded
        // video pixel; video-gradient = left neighbour + the video's own
        // step (the lossy layer as side information for a spatial predictor).
        var h0DPCM = 0.0, h0Video = 0.0, h0VideoGrad = 0.0, h0Best = 0.0
        var exactPixels = 0, pixels = 0
    }
    var cold = Sums(), motion = Sums()
    var noOverlay = 0
    private let codec = LZ4Codec()
    private var tile = [UInt8](repeating: 0, count: 64 * 64 * 4)
    private var video = [UInt8](repeating: 0, count: 64 * 64 * 4)
    private var residWrap = [UInt8](repeating: 0, count: 64 * 64 * 4)
    private var residBias = [UInt8](repeating: 0, count: 64 * 64 * 4)
    private var hist = [Int](repeating: 0, count: 3 * 256 * 3)
    private var out = [UInt8](repeating: 0, count: 64 * 64 * 4 * 2 + 4096)
    private let grid: TileGrid

    init(every: Int, width: Int, height: Int) {
        self.every = every
        self.width = width
        grid = TileGrid(width: width, height: height)
    }

    private func best(_ buf: [UInt8], _ n: Int, _ tw: Int, _ th: Int) -> (best: Int, vp8l: Int) {
        var bestLen = n
        var vp8lLen = n
        buf.withUnsafeBytes { src0 in
            let src = UnsafeRawBufferPointer(rebasing: src0[0..<n])
            out.withUnsafeMutableBytes { dst in
                let l = codec.encode(src: src, dst: dst)
                if l > 0 { bestLen = min(bestLen, l) }
                let b = codec.encodeBitmap(src: src, dst: dst)
                if b > 0 { bestLen = min(bestLen, b) }
                let w = WebPTile.encodeLossless(src: src, width: tw, height: th, effort: 4, dst: dst)
                if w > 0 { vp8lLen = w; bestLen = min(bestLen, w) }
            }
        }
        return (bestLen, vp8lLen)
    }

    func sample(tile idx: Int, actualBytes: Int, coldStart: Bool, frame: UnsafeRawBufferPointer, viewer: ViewerEngine) {
        seen += 1
        guard seen % every == 0 else { return }
        let (x, y, tw, th) = grid.rect(of: idx)
        let n = tw * th * 4
        let shown: Bool = viewer.withPresentSources { _, overlay, shows in
            guard let overlay, shows(idx) else { return false }
            video.withUnsafeMutableBytes { d in
                _ = TileOps.extract(src: overlay, bytesPerRow: width * 4, x: x, y: y, tw: tw, th: th, into: d)
            }
            return true
        } ?? false
        guard shown else { noOverlay += 1; return }
        tile.withUnsafeMutableBytes { d in
            _ = TileOps.extract(src: frame, bytesPerRow: width * 4, x: x, y: y, tw: tw, th: th, into: d)
        }
        var se = 0.0
        for i in 0..<n {
            if i & 3 == 3 { // alpha: the canvas is opaque; the residual's is 0
                residWrap[i] = 0
                residBias[i] = 0
                continue
            }
            let d = tile[i] &- video[i]
            residWrap[i] = d
            residBias[i] = d &+ 128
            let e = Double(Int(tile[i]) - Int(video[i]))
            se += e * e
        }
        var s = coldStart ? cold : motion
        let mse = se / Double(n / 4 * 3)
        if mse > 0 { s.psnrSum += 10 * log10(255 * 255 / mse); s.psnrN += 1 } else { s.identical += 1 }
        let t = best(tile, n, tw, th)
        let rw = best(residWrap, n, tw, th)
        let rb = best(residBias, n, tw, th)
        let r = min(rw.best, rb.best)
        s.samples += 1
        s.actual += actualBytes
        s.tile += t.best
        s.residual += r
        s.either += min(t.best, r)
        if r < t.best { s.wins += 1 }
        s.tileVP8L += t.vp8l
        s.residualVP8L += min(rw.vp8l, rb.vp8l)
        // Order-0 entropies.
        for i in 0..<(3 * 256 * 3) { hist[i] = 0 }
        for py in 0..<th {
            for px in 0..<tw {
                let o = (py * tw + px) * 4
                var same = true
                for c in 0..<3 {
                    let v = tile[o + c], p = video[o + c]
                    if v != p { same = false }
                    let left = px > 0 ? tile[o - 4 + c] : (py > 0 ? tile[o - tw * 4 + c] : 0)
                    let pLeft = px > 0 ? video[o - 4 + c] : (py > 0 ? video[o - tw * 4 + c] : 0)
                    let grad = Int(left) + Int(p) - Int(pLeft)
                    let g = UInt8(clamping: grad)
                    hist[c * 256 + Int(v &- left)] += 1
                    hist[768 + c * 256 + Int(v &- p)] += 1
                    hist[1536 + c * 256 + Int(v &- g)] += 1
                }
                if same { s.exactPixels += 1 }
                s.pixels += 1
            }
        }
        func h0(_ base: Int) -> Double {
            var bits = 0.0
            for c in 0..<3 {
                let total = Double(tw * th)
                for k in 0..<256 {
                    let n = Double(hist[base + c * 256 + k])
                    if n > 0 { bits -= n * log2(n / total) }
                }
            }
            return bits / 8
        }
        let d = h0(0), v = h0(768), g = h0(1536)
        s.h0DPCM += d
        s.h0Video += v
        s.h0VideoGrad += g
        s.h0Best += min(d, v, g)
        if coldStart { cold = s } else { motion = s }
    }

    func report() {
        func f(_ a: Int, _ b: Int) -> String { String(format: "%.1f%%", b > 0 ? 100 * Double(a) / Double(b) : 0) }
        print("  residual sample (every \(every)th settle send; \(noOverlay) skipped: no video shown there):")
        for (name, s) in [("cold start", cold), ("motion", motion)] {
            print("""
                \(name): \(s.samples) tiles, sent \(s.actual) B; video vs exact PSNR mean \(String(format: "%.1f", s.psnrN > 0 ? s.psnrSum / Double(s.psnrN) : 0)) dB (\(s.identical) identical) · \
            tile best-of \(s.tile) B · residual best-of \(s.residual) B = \(f(s.residual, s.tile)) of the tile · \
            smaller of the two per tile \(s.either) B = \(f(s.either, s.tile)) (residual smaller on \(s.wins)) · \
            VP8L alone: residual \(f(s.residualVP8L, s.tileVP8L)) of tile
                  order-0 entropy: left-neighbour DPCM \(Int(s.h0DPCM)) B · tile − video \(Int(s.h0Video)) B · \
            left + video step \(Int(s.h0VideoGrad)) B · best per tile \(Int(s.h0Best)) B; \
            pixels exact in the video \(String(format: "%.1f%%", s.pixels > 0 ? 100 * Double(s.exactPixels) / Double(s.pixels) : 0))
            """)
            print("  RESIDUAL_JSON {\"set\":\"\(name)\",\"samples\":\(s.samples),\"actual\":\(s.actual),\"tile\":\(s.tile),\"residual\":\(s.residual),\"either\":\(s.either),\"wins\":\(s.wins),\"h0dpcm\":\(Int(s.h0DPCM)),\"h0video\":\(Int(s.h0Video)),\"h0grad\":\(Int(s.h0VideoGrad)),\"h0best\":\(Int(s.h0Best)),\"exactPx\":\(s.exactPixels),\"px\":\(s.pixels),\"psnr\":\(s.psnrN > 0 ? s.psnrSum / Double(s.psnrN) : 0)}")
        }
    }
}
