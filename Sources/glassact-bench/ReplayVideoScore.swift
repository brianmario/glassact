// replay --mode loop with a real codec: what the video layer delivered. Each submitted frame's
// encode latency (real time, submit to delivery), its glass-to-glass in virtual time (submit to
// the Viewer's decode: link and queueing, not the encode, which the loop waits for), the rate
// against the target, and the quality of the frames the Viewer decoded against the pictures the
// Host submitted (BT.601 luma at half size: PSNR and SSIM on 8x8 blocks), every --score-every'th
// frame. The same for every codec: the encoder wrapper (BenchPipelinedEncoder) and the decoder
// wrapper (ScoringDecoder) meet on the frame's bytes.
import Foundation
import GlassActCore
import GlassActWire
import QuartzCore

final class ReplayVideoScore {
    /// Virtual now (the link's clock).
    var now: () -> UInt64 = { 0 }
    /// Active session color mode (selects 8-bit BGRA vs 10-bit `'l10r'` RGB10A2 scoring).
    var colorMode: ColorMode = .sRGB8
    /// Score every nth submitted frame (0: none).
    var scoreEvery = 4
    /// `--score-rgb-every`: score every nth submitted frame in colour too (0: none): RGB PSNR, and
    /// with `ssimu2` SSIMULACRA2 (after the run).
    var rgbEvery = 0
    var ssimu2: SSIMULACRA2Scorer?
    private(set) var rgbPSNRs: [Double] = []
    private var ssimu2Pairs = 0
    private struct Submitted {
        var virtualUS: UInt64
        var luma: [UInt8]?
        var luma10: [UInt16]?
        var w = 0, h = 0
        /// `rgbEvery`'s: the submitted picture (tight BGRA or `'l10r'`)
        var bgra: [UInt8]?
    }
    /// Frames delivered by the encoder and not yet decoded, by their bytes' hash.
    private var byHash: [UInt64: Submitted] = [:]
    private var order: [UInt64] = []
    /// Pending submits per encoder instance (`ObjectIdentifier`) so concurrent
    /// tandem encoders (HEVC + Hybrid AV1) match deliveries out of submit order.
    private var pendingSubmits: [ObjectIdentifier: [Submitted]] = [:]
    private var submits = 0
    private(set) var encodeLatencies: [Double] = []
    private(set) var g2g: [Double] = []
    private(set) var psnrs: [Double] = []
    private(set) var ssims: [Double] = []
    private(set) var decoderName = "-"
    /// Mean of the target (`AV1Rate.target`, the ladder under the link cap, before an AV1
    /// encoder's share) at each submit, bits/s.
    private var targetSum = 0.0, targetCount = 0
    var meanTarget: Double { targetCount == 0 ? 0 : targetSum / Double(targetCount) }
    /// The first and last submit (virtual).
    private(set) var firstSubmitUS: UInt64?, lastSubmitUS: UInt64 = 0

    func submitted(source: ObjectIdentifier, bgra: UnsafeRawBufferPointer, width: Int, height: Int, timeUS: UInt64, target: Int) {
        var s = Submitted(virtualUS: now())
        if scoreEvery > 0 && submits % scoreEvery == 0 {
            if colorMode.is10Bit {
                (s.luma10, s.w, s.h) = (Self.halfLuma10(bgra, width: width, height: height, bytesPerRow: width * 4), width / 2, height / 2)
            } else {
                (s.luma, s.w, s.h) = (Self.halfLuma(bgra, width: width, height: height, bytesPerRow: width * 4), width / 2, height / 2)
            }
        }
        if rgbEvery > 0 && submits % rgbEvery == 0 {
            (s.bgra, s.w, s.h) = (Array(bgra.prefix(width * height * 4)), width / 2, height / 2)
        }
        submits += 1
        pendingSubmits[source, default: []].append(s)
        targetSum += Double(target)
        targetCount += 1
        if firstSubmitUS == nil { firstSubmitUS = s.virtualUS }
        lastSubmitUS = s.virtualUS
    }

    func delivered(source: ObjectIdentifier, _ data: [UInt8], latency: Double) {
        guard var queue = pendingSubmits[source], !queue.isEmpty else { return }
        let s = queue.removeFirst()
        pendingSubmits[source] = queue
        guard !data.isEmpty else { return }
        encodeLatencies.append(latency)
        let h = Self.hash(data)
        byHash[h] = s
        order.append(h)
        if order.count > 240 { byHash[order.removeFirst()] = nil }
    }

    func dropped(source: ObjectIdentifier) {
        if var queue = pendingSubmits[source], !queue.isEmpty {
            queue.removeFirst()
            pendingSubmits[source] = queue
        }
    }

    /// Each frame the Viewer's decoder showed: its time in the decoder (real, ns; without the blit
    /// and the scoring its pixels go to), and whether it was a sync frame.
    private(set) var decodeTimes: [(ns: UInt64, sync: Bool)] = []

    func decodeTime(_ ns: UInt64, sync: Bool) { decodeTimes.append((ns, sync)) }

    var decodeTimeSummary: String {
        func line(_ v: [UInt64]) -> String {
            guard !v.isEmpty else { return "-" }
            let s = v.sorted(), ms = { (x: UInt64) in Double(x) / 1e6 }
            let mean = ms(s.reduce(0, +)) / Double(s.count)
            return String(format: "n %d, mean %.2f, p50 %.2f, p90 %.2f, max %.2f ms", s.count, mean,
                          ms(s[s.count / 2]), ms(s[min(s.count - 1, s.count * 9 / 10)]), ms(s.last!))
        }
        return "  decode (\(decoderName), real, without the blit): key frames " + line(decodeTimes.filter(\.sync).map(\.ns))
            + " · inter " + line(decodeTimes.filter { !$0.sync }.map(\.ns))
    }

    func decoded(_ data: [UInt8], pixels: UnsafeRawBufferPointer?, bytesPerRow: Int, decoder: String) {
        decoderName = decoder
        let h = Self.hash(data)
        guard let s = byHash.removeValue(forKey: h) else { return }
        g2g.append(Double(now() &- s.virtualUS) / 1000)
        if var ref = s.bgra, let pixels { rgbScore(&ref, pixels, width: 2 * s.w, height: 2 * s.h, bytesPerRow: bytesPerRow) }
        guard let pixels else { return }
        if let luma10 = s.luma10 {
            let got = Self.halfLuma10(pixels, width: s.w * 2, height: s.h * 2, bytesPerRow: bytesPerRow)
            let (p, q) = Self.psnrSSIM10(luma10, got, width: s.w, height: s.h)
            psnrs.append(p)
            ssims.append(q)
            return
        }
        guard let luma = s.luma else { return }
        let got = Self.halfLuma(pixels, width: s.w * 2, height: s.h * 2, bytesPerRow: bytesPerRow)
        let (p, q) = Self.psnrSSIM(luma, got, width: s.w, height: s.h)
        psnrs.append(p)
        ssims.append(q)
    }

    /// A shown picture (`pixels`, BGRA or `'l10r'` at `bytesPerRow`) against the submitted one (`ref`, tight):
    /// PSNR over R, G and B, and (for 8-bit) the pair for SSIMULACRA2.
    private func rgbScore(_ ref: inout [UInt8], _ pixels: UnsafeRawBufferPointer, width: Int, height: Int, bytesPerRow: Int) {
        if colorMode.is10Bit {
            var sse: UInt64 = 0
            ref.withUnsafeBytes { rRaw in
                let rWords = rRaw.bindMemory(to: UInt32.self)
                for y in 0..<height {
                    let sRow = (pixels.baseAddress! + y * bytesPerRow).assumingMemoryBound(to: UInt32.self)
                    var row: UInt64 = 0
                    for x in 0..<width {
                        let sw = UInt32(littleEndian: sRow[x])
                        let rw = UInt32(littleEndian: rWords[y * width + x])
                        let dr = Int((sw >> 20) & 0x3FF) - Int((rw >> 20) & 0x3FF)
                        let dg = Int((sw >> 10) & 0x3FF) - Int((rw >> 10) & 0x3FF)
                        let db = Int(sw & 0x3FF) - Int(rw & 0x3FF)
                        row &+= UInt64(dr * dr + dg * dg + db * db)
                    }
                    sse &+= row
                }
            }
            let mse = Double(sse) / Double(3 * width * height)
            rgbPSNRs.append(mse == 0 ? 100 : 10 * log10(1023 * 1023 / mse))
            return
        }
        var shown = [UInt8](repeating: 0, count: width * height * 4)
        var sse = 0
        let src = pixels.bindMemory(to: UInt8.self)
        ref.withUnsafeBufferPointer { r in
            shown.withUnsafeMutableBufferPointer { d in
                for y in 0..<height {
                    var row = 0
                    for x in 0..<width {
                        let (o, t) = (y * bytesPerRow + 4 * x, (y * width + x) * 4)
                        for c in 0..<3 {
                            let diff = Int(src[o + c]) - Int(r[t + c])
                            row += diff * diff
                            d[t + c] = src[o + c]
                        }
                        d[t + 3] = 255
                    }
                    sse += row
                }
            }
        }
        let mse = Double(sse) / Double(3 * width * height)
        rgbPSNRs.append(mse == 0 ? 100 : 10 * log10(255 * 255 / mse))
        if let ssimu2 {
            ref.withUnsafeMutableBytes { r in
                shown.withUnsafeMutableBytes { d in
                    if (try? ssimu2.add(reference: r, distorted: d, width: width, height: height)) != nil { ssimu2Pairs += 1 }
                }
            }
        }
    }

    /// The colour scores (`rgbEvery`): RGB PSNR, and SSIMULACRA2 of the same frames (scored now).
    func rgbSummary() -> String {
        let fin = rgbPSNRs.filter(\.isFinite)
        var line = String(format: "  colour score: %d frames shown scored (every %dth submitted) · RGB PSNR mean %.2f dB p10 %.2f",
                          rgbPSNRs.count, rgbEvery, fin.isEmpty ? .nan : fin.reduce(0, +) / Double(fin.count), Self.percentile(fin, 0.1))
        if let ssimu2 {
            do {
                let s = try ssimu2.scoreAll().filter(\.isFinite)
                line += String(format: " · SSIMULACRA2 mean %.2f p10 %.2f min %.2f (n %d)", s.isEmpty ? .nan : s.reduce(0, +) / Double(s.count),
                               Self.percentile(s, 0.1), s.min() ?? .nan, s.count)
            } catch {
                line += " · SSIMULACRA2 failed: \(error)"
            }
        }
        return line
    }

    static func hash(_ data: [UInt8]) -> UInt64 {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        data.withUnsafeBufferPointer { b in for x in b { h = (h ^ UInt64(x)) &* 0x100_0000_01b3 } }
        return h &+ UInt64(data.count)
    }

    /// BT.601 luma of 2x2 averages.
    static func halfLuma(_ bgra: UnsafeRawBufferPointer, width: Int, height: Int, bytesPerRow: Int) -> [UInt8] {
        let w = width / 2, h = height / 2
        return [UInt8](unsafeUninitializedCapacity: w * h) { out, n in
            let src = bgra.bindMemory(to: UInt8.self)
            for y in 0..<h {
                let r0 = 2 * y * bytesPerRow, r1 = r0 + bytesPerRow
                for x in 0..<w {
                    @inline(__always) func luma(_ o: Int) -> Int {
                        25 * Int(src[o]) + 129 * Int(src[o + 1]) + 66 * Int(src[o + 2])
                    }
                    let acc = luma(r0 + 8 * x) + luma(r0 + 8 * x + 4) + luma(r1 + 8 * x) + luma(r1 + 8 * x + 4)
                    out[y * w + x] = UInt8(min(255, (acc / 4 + 128) >> 8 + 16))
                }
            }
            n = w * h
        }
    }

    /// PSNR and mean SSIM on 8x8 blocks.
    static func psnrSSIM(_ a: [UInt8], _ b: [UInt8], width: Int, height: Int) -> (Double, Double) {
        var sse = 0.0
        for i in a.indices { let d = Double(Int(a[i]) - Int(b[i])); sse += d * d }
        let mse = sse / Double(a.count)
        let psnr = mse == 0 ? 100 : 10 * log10(255 * 255 / mse)
        let c1 = 6.5025, c2 = 58.5225
        var total = 0.0, blocks = 0
        for by in stride(from: 0, to: height - 7, by: 8) {
            for bx in stride(from: 0, to: width - 7, by: 8) {
                var sa = 0.0, sb = 0.0, saa = 0.0, sbb = 0.0, sab = 0.0
                for y in by..<(by + 8) {
                    for x in bx..<(bx + 8) {
                        let p = Double(a[y * width + x]), q = Double(b[y * width + x])
                        sa += p; sb += q; saa += p * p; sbb += q * q; sab += p * q
                    }
                }
                let n = 64.0
                let ma = sa / n, mb = sb / n
                let va = saa / n - ma * ma, vb = sbb / n - mb * mb, cov = sab / n - ma * mb
                total += ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
                blocks += 1
            }
        }
        return (psnr, blocks == 0 ? 1 : total / Double(blocks))
    }

    /// 10-bit BT.709 luma of 2×2 averages from packed `'l10r'` (`RGB10A2`) pixels.
    static func halfLuma10(_ rgb10: UnsafeRawBufferPointer, width: Int, height: Int, bytesPerRow: Int) -> [UInt16] {
        let w = width / 2, h = height / 2
        return [UInt16](unsafeUninitializedCapacity: w * h) { out, n in
            for y in 0..<h {
                let r0 = (rgb10.baseAddress! + 2 * y * bytesPerRow).assumingMemoryBound(to: UInt32.self)
                let r1 = (rgb10.baseAddress! + (2 * y + 1) * bytesPerRow).assumingMemoryBound(to: UInt32.self)
                for x in 0..<w {
                    @inline(__always) func luma(_ word: UInt32) -> Int {
                        let p = UInt32(littleEndian: word)
                        let r = Int((p >> 20) & 0x3FF)
                        let g = Int((p >> 10) & 0x3FF)
                        let b = Int(p & 0x3FF)
                        return 218 * r + 732 * g + 74 * b // 0.2126, 0.7152, 0.0722 × 1024
                    }
                    let acc = luma(r0[2 * x]) + luma(r0[2 * x + 1]) + luma(r1[2 * x]) + luma(r1[2 * x + 1])
                    out[y * w + x] = UInt16(min(1023, (acc + 2048) >> 12))
                }
            }
            n = w * h
        }
    }

    /// 10-bit PSNR and mean SSIM on 8×8 blocks (`L = 1023`).
    static func psnrSSIM10(_ a: [UInt16], _ b: [UInt16], width: Int, height: Int) -> (Double, Double) {
        var sse = 0.0
        for i in a.indices { let d = Double(Int(a[i]) - Int(b[i])); sse += d * d }
        let mse = sse / Double(a.count)
        let psnr = mse == 0 ? 100 : 10 * log10(1023 * 1023 / mse)
        let c1 = (0.01 * 1023.0) * (0.01 * 1023.0), c2 = (0.03 * 1023.0) * (0.03 * 1023.0)
        var total = 0.0, blocks = 0
        for by in stride(from: 0, to: height - 7, by: 8) {
            for bx in stride(from: 0, to: width - 7, by: 8) {
                var sa = 0.0, sb = 0.0, saa = 0.0, sbb = 0.0, sab = 0.0
                for y in by..<(by + 8) {
                    for x in bx..<(bx + 8) {
                        let p = Double(a[y * width + x]), q = Double(b[y * width + x])
                        sa += p; sb += q; saa += p * p; sbb += q * q; sab += p * q
                    }
                }
                let n = 64.0
                let ma = sa / n, mb = sb / n
                let va = saa / n - ma * ma, vb = sbb / n - mb * mb, cov = sab / n - ma * mb
                total += ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
                blocks += 1
            }
        }
        return (psnr, blocks == 0 ? 1 : total / Double(blocks))
    }

    static func percentile(_ v: [Double], _ p: Double) -> Double {
        guard !v.isEmpty else { return .nan }
        let s = v.sorted()
        return s[min(s.count - 1, Int(Double(s.count) * p))]
    }

    func summary(videoBytes: Int) -> String {
        let span = Double(lastSubmitUS &- (firstSubmitUS ?? 0)) / 1e6
        let achieved = span > 0 ? Double(videoBytes) * 8 / span : 0
        let fin = psnrs.filter(\.isFinite)
        return String(format: "  video score: encode latency p50 %.1f ms p95 %.1f ms (n %d) · glass-to-glass (virtual, decode) p50 %.0f ms p95 %.0f ms (n %d) · rate %.2f Mbit/s over %.1f s against a target of %.2f (%.0f %%) · scored %d: PSNR %.2f dB · SSIM %.4f (min %.4f) · decoder %@",
                      Self.percentile(encodeLatencies, 0.5) * 1000, Self.percentile(encodeLatencies, 0.95) * 1000, encodeLatencies.count,
                      Self.percentile(g2g, 0.5), Self.percentile(g2g, 0.95), g2g.count,
                      achieved / 1e6, span, meanTarget / 1e6, meanTarget > 0 ? 100 * achieved / meanTarget : 0,
                      psnrs.count, fin.isEmpty ? .nan : fin.reduce(0, +) / Double(fin.count),
                      ssims.isEmpty ? .nan : ssims.reduce(0, +) / Double(ssims.count), ssims.min() ?? .nan, decoderName)
    }
}

/// The Viewer's decoder, reporting each frame it decodes to the score.
final class ScoringDecoder: VideoRegionDecoder {
    private let inner: any VideoRegionDecoder
    private let score: ReplayVideoScore

    init(_ inner: any VideoRegionDecoder, _ score: ReplayVideoScore) {
        self.inner = inner
        self.score = score
    }

    func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
        inner.start(codec: codec, config: config, width: width, height: height)
    }

    func setColorMode(_ mode: ColorMode) {
        inner.setColorMode(mode)
    }

    @discardableResult
    func decode(_ data: [UInt8], sync: Bool, onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
        var seen = false
        let name = String(describing: type(of: inner))
        // the decoder's own time: the call less what its pixels cost here (scoring, the blit)
        var downstream: UInt64 = 0
        let t0 = DispatchTime.now().uptimeNanoseconds
        let ok = inner.decode(data, sync: sync) { pixels, bytesPerRow in
            let c0 = DispatchTime.now().uptimeNanoseconds
            seen = true
            score.decoded(data, pixels: pixels, bytesPerRow: bytesPerRow, decoder: name)
            onPixels(pixels, bytesPerRow)
            downstream &+= DispatchTime.now().uptimeNanoseconds &- c0
        }
        let spent = DispatchTime.now().uptimeNanoseconds &- t0 &- downstream
        if ok { score.decodeTime(spent, sync: sync) }
        if ok && !seen { score.decoded(data, pixels: nil, bytesPerRow: 0, decoder: name) }
        return ok
    }

    func stop() { inner.stop() }
    var lastDecodeStalled: Bool { inner.lastDecodeStalled }
    func checkStall(nowUS: UInt64) -> Bool { inner.checkStall(nowUS: nowUS) }
    func resetAfterStall() { inner.resetAfterStall() }
}
