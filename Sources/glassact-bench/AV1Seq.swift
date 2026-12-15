// av1seq — sustained speed of the Metal/CPU hybrid AV1 encoder (research,
// GlassActAV1.AV1HybridEncoder) on consecutive trace frames, each coded as an
// intra frame, or (--inter) as one stream of inter frames after a key frame:
// frames per second, size, luma PSNR, where the time goes, and optionally
// libaom's realtime key frames on the same pictures. Every frame is decoded by
// libaom afterwards and must equal the encoder's picture exactly.
import AV1Core
import Foundation
import GlassActAV1
import GlassActAV1Decode
import GlassActCore
import GlassActHybridVideo
import GlassActWire
import libaom
import Metal
import QuartzCore

let av1SeqCommand = Command(
    name: "av1seq",
    summary: "consecutive trace frames as AV1 intra frames with the Metal/CPU hybrid encoder (research): fps, size, PSNR",
    flags: [
        .trace,
        .int("frames", "<n>", 1...10_000, "frames to encode (default 60)"),
        .string("mix", "<trace.scap>[,<trace.scap>...]", "interleave the pictures with these traces' (each from the same --skip, resampled the same), in turn: every superblock changes from picture to picture"),
        .string("then", "<trace.scap>[:<frames>[:<skip>]][,...]", "after the first --frames pictures (the trace's, with --mix's), continue the stream with these traces' pictures in order, each from its own skip (default --skip) for its frames (default --frames), resampled the same: motion starting after a quiet stretch"),
        .int("skip", "<n>", 0...100_000, "trace frames to skip first (default 0)"),
        .int("step", "<n>", 1...1000, "after --skip, every nth trace frame (default 1: each), for a long stretch of a trace in few pictures"),
        .int("width", "<px>", 64...8192, "resample frames to this width (default 1280)"),
        .int("q", "<0-63>", 0...63, "quantizer, libaom's scale; qindex 4q, 63 → 255 (default 20)"),
        .string("preset", "<name>", "analysis preset: slow, base, fast, faster, turbo (default), turbo2, turbo3"),
        .string("tiles", "<c>x<r>", "tiling, log2 of columns and rows (default 2x2)"),
        .int("repeat", "<n>", 1...1000, "encode the sequence n times over (for profiling; default 1)"),
        .bool("profile", "afterwards, time the GPU's analysis of the last picture shape by shape (analyzing every SB; with --inter, as an inter frame after the one before)"),
        .bool("serial", "finish every picture before starting the next one's analysis (no overlap)"),
        .string("prune", "<v>", "skip 32x32-and-up analysis where variance > v quantizer steps squared (default 4; 0 off, 1 faster)"),
        .int("leaf-tx", "<px>", 0...256, "largest block whose luma tx type the GPU searches (default 0: the closed loop searches its own)"),
        .bool("chroma-angles", "screen the six angled chroma modes too (13 instead of 7)"),
        .bool("no-deltas", "don't search angle deltas (faster on moving content, a little more bytes)"),
        .string("deltas-up-to", "<share>", "search angle deltas only in pictures that analyze at most this share of their superblocks (0–1; default 0.5; 1: always)"),
        .bool("inter", "inter frames after the first: 64x64s that are exact copies of the previous picture (unchanged, scrolled, dragged) as skip inter blocks, the rest intra or motion-searched"),
        .bool("no-motion-search", "with --inter: copies only, no motion search in the coded 64x64s"),
        .string("motion-skip", "<share>,<every>[,<k>]", "with --inter: an inter frame skips the motion search (as --no-motion-search) when the last k frames that searched (default 2) each found motion in less than this share of what they coded; every <every>th frame searches anyway (AV1HybridEncoder.motionSkip; default off: every inter frame searches)"),
        .bool("no-subpel", "with --inter: whole-sample motion vectors only in the motion search"),
        .string("motion-seed", "<lever>[,<lever>...]", "with --inter: seed the motion search with the picture before's (AV1HybridEncoder.motionSeed): zero=<8|4|2> (no motion's window where seeded, default 4), seed=<4|2> (the seed's window, default 2), zero-seeds (a best of no motion seeds too), gate (the seed's centre joins the inter gate's), runs (only in mostly-new pictures after mostly-new ones); on: the struct's defaults (zero=4,seed=2); off: none (default the encoder's: zero=2,seed=4,runs)"),
        .int("profile-pictures", "<n>", 2...16, "with --profile or --gpu-capture and --inter: the stream each timed run (or the capture) codes, ending with the last picture (default 2: it as an inter frame after a key frame)"),
        .bool("changes", "with --inter: each picture carries its exact change map from the one before (Picture.changed, as the Host passes it), made before the timed run; the same bytes"),
        .bool("whole-sources", "every picture's padded source copied whole (AV1HybridEncoder.updatesSourcesInPlace off; the same bytes)"),
        .bool("no-split-motion", "with --inter: the motion search waits behind the filters' gate with the rest of the analysis (AV1HybridEncoder.splitsMotion off; the same bytes)"),
        .string("inter-preset", "<name>", "with --inter: the inter frames' analysis preset (default: --preset's)"),
        .string("new-shapes", "<hex>", "with --inter: inter frames coding most of their 64x64s analyze only these shapes (GpParams.shapeMask bits, e.g. 13CF: no 8x16 or 16x8; 124F: squares, 4x8 and 8x4; 1249: squares, the default; off: every shape)"),
        .bool("intra-everywhere", "with --inter: search intra modes even where the inter residual quantizes to nothing"),
        .bool("motion-shares", "with --inter: print which inter frames searched for motion and what each found (as --motion-skip does)"),
        .bool("frame-bytes", "also a line a frame, \"fbytes <i> <bytes> <qindex> <key 0/1> <fast 0/1> <coded 64x64s> <64x64s>\""),
        .bool("digest", "also print a hash (FNV-1a 64) of every frame's bytes, to check that a change keeps the stream the same"),
        .string("gpu-capture", "<path.gputrace>", "afterwards, write a Metal GPU capture of the last picture (with --inter, as an inter frame after the one before) for Xcode; run with MTL_CAPTURE_ENABLED=1"),
        .bool("no-planes", "with --inter: frames without their decoded pictures (the speed without copying them out; not decode-checked)"),
        .int("push-pending", "<n>", 1...16, "with --push every=<ms>: at most n pictures waiting for their frames before the next is submitted (default 2, the Host engine's videoMaxPendingFrames)"),
        .int("push-kbit", "<kbit/s>", 10...1_000_000, "with --push: each picture's qindex from GlassActHybridVideo's rate controller aiming at this rate (by the trace's capture times), not --q; prints what it achieved"),
        .string("push", "<mode>", "drive the encoder's stream API (startStream/submit) as a session does, and print each picture's submit-to-frame latency: lone (each picture submitted once the one before came out), burst (all at once), every=<ms> (one every ms, at most --push-pending waiting: 2, as the Host's engine allows)"),
        .bool("own-decode", "also decode the stream with Glass Act's decoder as the Viewer runs it (OwnAV1RegionDecoder, at the stream's size: reduced frames scaled up), and time its decode, conversion and scaling a frame; with --score-rgb, also score what it shows"),
        .string("own-upscale", "<way>[:<filter>][,...]", "with --own-decode: how it scales reduced frames up (OwnAV1RegionDecoder.Upscale: planes, bgra or vImage; filter lanczos5 (the default), lanczos3, lanczos4, lanczos2 or catmull-rom); several: each in turn (default: the decoder's)"),
        .int("own-threads", "<n>", 1...64, "with --own-decode: the decoder's threads (default: the available parallelism)"),
        .bool("vt-decode", "also decode the stream with VideoToolbox's hardware AV1 decoder, as the Viewer does (M3 and later), and compare its output with the encoder's picture"),
        .bool("no-cdf-carry", "with --inter: every inter frame starts from the default CDFs, not its reference's"),
        .bool("no-filters", "no deblocking or CDEF (tiles then decode alone as in their frame)"),
        .bool("no-cdef", "deblocking alone in every picture (AV1HybridEncoder.usesCDEF off; CDEF signalled but inactive)"),
        .bool("no-intrabc", "key frames don't copy what repeats inside them (AV1 intra block copy, on by default)"),
        .bool("palette", "intra blocks may be palette blocks (luma; 4:4:4: chroma too), decided by cost before the closed loop (AV1HybridEncoder.palette; off by default); prints how many are (with GA_PALETTE_BITS=1 in the environment, their bits too)"),
        .bool("no-golden", "with --inter: inter frames copy only the picture before them, not GOLDEN_FRAME (a long-term picture: the end of a scene left)"),
        .int("key-delta", "<n>", -255...255, "the key frame's qindex this much from the inter frames' (AV1HybridEncoder.keyFrameQindexDelta; default the encoder's, -16; negative: finer)"),
        .bool("per-frame", "with --score-rgb: also each frame's bytes, RGB PSNR and SSIMULACRA2 (where scored), the hybrid's and libaom's, as lines \"frame <who> <i> <bytes> <psnr> <ssimulacra2 or ->\""),
        .int("long-term", "<n>", 1...7, "with --inter: long-term pictures kept for GOLDEN_FRAME (default the encoder's; 1: the end of the last scene left)"),
        .string("crop", "<w>x<h>+<x>+<y>", "code this rectangle of the trace's frames at their own size (not with --width or --score-rgb)"),
        .bool("no-reuse", "analyze every superblock of every picture (no reuse where the source is unchanged)"),
        .bool("cpu-decides", "decide chroma and search luma tx types on the CPU in the closed loop, not up front on the GPU"),
        .int("aom-speed", "<n>", 0...12, "also code the pictures as libaom realtime key frames at this speed"),
        .int("aom-threads", "<n>", 1...64, "libaom worker threads (default 8)"),
        .bool("score-rgb", "also score every frame as vquality scores HEVC: BT.601 luma of the decoded picture in BGRA against the trace frame (SSIM on 8x8 blocks, PSNR)"),
        .bool("aom-inter", "with --aom-speed: libaom codes one stream of inter frames after a key frame, not key frames"),
        .int("ssimulacra2-every", "<n>", 1...1000, "with --score-rgb: also SSIMULACRA2 (the ssimulacra2 binary on PATH) on every nth frame"),
        .int("stream-width", "<px>", 64...8192, "with --inter: the stream's width; the pictures are coded at --width inside it and shown scaled up to it (AV1 reduced frames), and --score-rgb scores them at its size"),
        .string("ivf", "<path>", "also write the hybrid's stream as IVF"),
        .string("upscale", "<name>[,<name>...]", "with --stream-width and --score-rgb: show the reduced frames at the stream's size with this scaler (bilinear, lanczos3, lanczos5, ci: Core Image's Lanczos, metalfx: MetalFX's spatial scaler; default: vImage's high-quality resampling, as lanczos5); several: the first is scored as usual, each also scored by PSNR and SSIM (\"upscaled <name>\" lines); with --ref-from-half, the first is its reference's scaler"),
        .bool("frame-scores", "with --score-rgb: also a line a frame, \"fscore <i> <bytes> <qindex> <fast 0/1> <psnr> <ssim> <ssimulacra2 or -> <closed loop ms> <filters GPU ms> <GPU analysis ms>\", and with several --upscale scalers \"fscore-up <name> <i> <psnr> <ssim>\""),
        .string("save-png", "<dir>:<tag>[:<i>,...]", "with --score-rgb: write each frame's (or these frames') reference as <dir>/ref<i>.png and the decoded picture as shown as <dir>/<tag><i>.png (with several --upscale scalers, <tag>-<name><i>.png for each)"),
        .string("ref-from-half", "<width>[:<q>]", "with --inter, a measurement: the first picture is replaced by the source's first picture coded alone at this width (a key frame at --q, or <q>), decoded and scaled back up (--upscale's scaler, default vImage's): the reference a half-size transient would leave, for the bytes of the full-size picture after it (code the key frame fine with --key-delta)"),
        .string("ml-prune", "<weights.bin>", "learned pruning of the analysis with these weights instead of the shipped ones (prune_train's raw export: the level model, then the mode model's if present)"),
        .string("ml-mode-eps", "<p>", "learned mode pruning: a node keeps its likeliest modes until all but this much probability is kept (default: the encoder's)"),
        .string("dq", "<kind>:<n>", "per-64x64 qindex (delta-q): random:<n> offsets of up to ±n (a correctness check), or text:<n>, n finer where a 64x64 looks like text or UI (few distinct values, strong edges) and n coarser where it looks like a photo"),
        .string("inter-gate", "<f>", "with --inter, in pictures most of which is new: no motion windows or inter RD where nothing predicts better than f times a block's SAD to its mean (default 2; 0: off)"),
        .bool("no-rdoq", "the closed loop keeps the dead-zone quantizer's levels (no RDOQ)"),
        .bool("rdoq-trials", "the luma tx type search compares each type after RDOQ"),
        .int("rdoq-range", "<0-255>", 0...255, "RDOQ only in tx blocks whose source spans this many values (default 40; 0: all)"),
        .int("rdoq-coeffs", "<n>", 0...4096, "RDOQ only in tx blocks of at least this many coefficients (default the encoder's; 0: all; 17: not 4x4s)"),
        .string("tx-model-eps", "<p>", "the closed loop's learned tx type pruning at this eps (off by default)"),
        .string("tx-types", "<hex>", "the tx types the closed loop's luma search tries (bit t: type t; default E01: DCT, IDTX, V_DCT, H_DCT; FFFFFFFF: all)"),
        .bool("exact-tx-trials", "the tx type search's exact reconstruction SSE for every type (default: transform-domain distortion, stopping where DCT_DCT codes nothing)"),
        .string("fast", "<lever>[,<lever>...]", "with --inter: inter frames coding more than half their 64x64s are coded fast (AV1HybridEncoder.newPictureEffort): dq=<n> (qindex + n), no-motion, no-tx, no-rdoq, no-cdef, no-subpel, shifts-ok, rdoq-coeffs=<n>, shapes=<hex>, run-shapes=<hex> (these shapes from a run's second mostly-new picture on), run-shapes-after=<n> (from its (n+1)th instead), run-mode-eps=<p> (this mode eps from there too), eps=<p>, mode-eps=<p>, preset=<name>, run=<n> (only the first n mostly-new pictures in a row), min-sbs=<n> (only in pictures of at least n 64x64s), motionless=<n> (no-motion in the first n of a run, default 1); or level=<n> for a level of AV1HybridEncoder.NewPictureEffort.level; off: none (default the encoder's: level 1 in pictures of 2,400 64x64s and up, larger than 4K, and from a run's fourth on run-shapes=1240,run-mode-eps=0.60)"),
        .string("effort-profile", "<standard|fast|fastest>", "per-picture AV1HybridEncoder.EffortProfile (adaptive Tier 0 / Tier 1 / Tier 2)"),
        .bool("no-tx-search", "the closed loop codes DCT_DCT (or the analysis's types, with --leaf-tx) instead of searching luma tx types"),
        .int("two-steps", "<0-63>", 0...63, "with --inter, a measurement: code each picture twice in one stream, at this q first (as the other options say) and then at --q against the first's decoded picture (no copies, motion searched from no shift), one picture at a time; each step's bytes and scores are printed, and with --profile its GPU stages"),
        .bool("print-size", "print the trace's own width and height and stop (scripts/train-pruner)"),
        .bool("no-ml-modes", "learned pruning of tree levels only (every block screens all 13 modes)"),
        .bool("no-ml-chroma", "no learned chroma pruning (every leaf screens all its chroma modes, and CfL)"),
        .string("ml-chroma-eps", "<p>", "learned chroma pruning: a leaf keeps its likeliest chroma modes until all but this much probability is kept (default: the encoder's)"),
        .string("ml-eps", "<p>", "learned pruning: a cell keeps its likeliest levels until all but this much probability is kept (default 0.02)"),
        .bool("no-ml-prune", "no learned pruning (the variance rule instead)"),
        .int("ml-min-sbs", "<n>", 0...1_000_000, "learned pruning only in pictures of at least this many 64x64s (default the encoder's, 900: 1440p and up)"),
        .int("ml-min-coded", "<n>", 1...1_000_000, "with --ml-prune: also in pictures coding at least this many 64x64s"),
        .string("ml-over", "<share>", "with --ml-prune: only in pictures coding more than this share of their superblocks (default 0.5; key frames count as all)"),
        .string("dump-sse", "<dir>", "also write each decoded frame's squared error by 4x4 (UInt32, Y then U then V, rows of ceil(w/4)), the hybrid's as hNNN.sse and libaom's as aNNN.sse, and each picture's 64x64 luma statistics as sNNN.stats (Float32 per 64x64: variance, distinct values, share of strong horizontal or vertical edges), for per-block study"),
        .choice("colour", ["full", "video"], "4:2:0 pictures' range: full (default: BT.709 full range, the live encoder's I420Converter(.bt709Full), which its streams signal) or video (BT.709 video range, av1seq's before 2026-11-21: ~16 % fewer bytes on video at a q)"),
        .choice("color", ["srgb", "p3", "10bit", "hdr"], "color mode: srgb (default, 8-bit), p3 (8-bit), 10bit (10-bit Main Profile BT.709 full), hdr (10-bit Main Profile PQ BT.2020 full)"),
        .string("chroma", "<420|444>", "the pictures' chroma: 420 (default; BT.709, --colour's range) or 444 (the High profile, BT.709 full range as a 4:4:4 stream signals; every frame checked against libaom's decode; not with --score-rgb, --stream-width, --ref-from-half, --two-steps, --vt-decode, --aom-speed, --dump-partition)"),
        .bool("cpu-filters", "with --chroma 444: deblock and CDEF the pictures on the CPU (AV1HybridEncoder.chroma444CPUFilters, research; off: on the GPU)"),
        .bool("444-cpu-chroma", "with --chroma 444: chroma modes decided on the CPU on the real planes (AV1HybridEncoder.chroma444CPUChroma), not by the GPU on the analysis's 4:2:0 copy"),
        .bool("no-444-palettes", "with --chroma 444: no palettes and every shape, as 4:2:0 pictures are analyzed (AV1HybridEncoder.chroma444Palettes off)"),
        .string("dump-partition", "<dir>", "instead of encoding: each picture's luma and the GPU's full search's leaf blocks (no pruning, no angle deltas), for offline study"),
    ],
    run: { opts in
        let trace = opts.required("trace")
        try cmdAV1Seq(try openTrace(trace), traceName: trace, opts: opts)
    }
)

func cmdAV1Seq(_ reader: ScapReader, traceName: String, opts: Options) throws {
    if opts.has("print-size") {
        print("\(reader.header.width) \(reader.header.height)")
        return
    }
    guard glassact_aom_available() != 0 else { throw BenchError("av1seq needs libaom (Apple silicon)") }
    guard let device = MTLCreateSystemDefaultDevice() else { throw BenchError("no Metal device") }
    let count = opts.int("frames", 60), skip = opts.int("skip", 0), every = opts.int("step", 1)
    let q = opts.int("q", 20), qindex = q == 63 ? 255 : 4 * q
    guard let preset = AV1MetalEncoder.Preset(rawValue: opts.string("preset") ?? "turbo")
    else { throw BenchError("--preset: unknown") }
    let tileParts = (opts.string("tiles") ?? "2x2").split(separator: "x").compactMap { Int($0) }
    guard tileParts.count == 2, tileParts.allSatisfy((0...6).contains) else { throw BenchError("--tiles: <c>x<r>") }

    // the pictures, converted before the clock starts
    let srcW = reader.header.width, srcH = reader.header.height
    var crop: (w: Int, h: Int, x: Int, y: Int)?
    if let c = opts.string("crop") {
        let n = c.split(whereSeparator: { "x+".contains($0) }).compactMap { Int($0) }
        guard n.count == 4, n[0] >= 64, n[1] >= 64, n[0] + n[2] <= srcW, n[1] + n[3] <= srcH,
              !opts.has("width"), !opts.has("score-rgb")
        else { throw BenchError("--crop: <w>x<h>+<x>+<y> inside the frame, without --width or --score-rgb") }
        crop = (n[0] & ~1, n[1] & ~1, n[2], n[3])
    }
    let width = crop?.w ?? opts.int("width", 1280) & ~1, height = crop?.h ?? (srcH * width / srcW) & ~1
    let full = UnsafeMutableRawBufferPointer.allocate(byteCount: srcW * srcH * 4, alignment: 64)
    let bgra = UnsafeMutableRawBufferPointer.allocate(byteCount: width * height * 4, alignment: 64)
    defer { full.deallocate(); bgra.deallocate() }
    var rects: [DirtyRect] = []
    var pictures: [YUV420] = []
    var pictures16: [[[UInt16]]] = []
    let colorMode = benchColorMode(opts.string("color"))
    let tenBit = colorMode.is10Bit
    // --chroma 444: the pictures 4:4:4, BT.709 full range (YCbCr444Converter, as the live encoder
    // converts them)
    let chroma = opts.string("chroma") ?? "420"
    guard chroma == "420" || chroma == "444" else { throw BenchError("--chroma \(chroma): not 420 or 444") }
    let c444 = chroma == "444"
    if tenBit && c444 { throw BenchError("--color 10bit/hdr: 4:2:0 Main Profile only (not with --chroma 444)") }
    if tenBit, let bad = ["score-rgb", "stream-width", "ref-from-half", "two-steps", "aom-speed", "dump-partition"].first(where: opts.has) {
        throw BenchError("--color 10bit/hdr: not with --\(bad)")
    }
    if c444, let bad = ["score-rgb", "stream-width", "ref-from-half", "two-steps", "vt-decode", "aom-speed", "dump-partition"].first(where: opts.has) {
        throw BenchError("--chroma 444: not with --\(bad)")
    }
    let converter10 = I420_10Converter(colorMode.isHDR ? .bt2020Full : .bt709Full)
    func yuv16(_ b: UnsafeMutableRawBufferPointer) throws -> [[UInt16]] {
        let scratch = UnsafeMutableRawBufferPointer.allocate(byteCount: width * height * 4, alignment: 64)
        defer { scratch.deallocate() }
        scratch.copyMemory(from: UnsafeRawBufferPointer(b))
        convertBGRA8ToRGB10A2InPlace(scratch, hdrPQ: colorMode.isHDR)
        let cw = width / 2, ch = height / 2
        var y = [UInt16](repeating: 0, count: width * height)
        var u = [UInt16](repeating: 0, count: cw * ch)
        var v = [UInt16](repeating: 0, count: cw * ch)
        let ok = y.withUnsafeMutableBufferPointer { yp in
            u.withUnsafeMutableBufferPointer { up in
                v.withUnsafeMutableBufferPointer { vp in
                    converter10.convert(rgb10a2: UnsafeRawBufferPointer(scratch), width: width, height: height,
                                        y: yp.baseAddress!, u: up.baseAddress!, v: vp.baseAddress!)
                }
            }
        }
        guard ok else { throw BenchError("I420_10Converter failed") }
        return [y, u, v]
    }
    let converter444 = c444 ? YCbCr444Converter() : nil
    if c444, converter444 == nil { throw BenchError("vImage: no BGRA → 4:4:4 conversion") }
    // --colour: the 4:2:0 pictures as the live encoder converts them (full), or video range
    let fullRange = (opts.string("colour") ?? "full") == "full"
    let converter420 = fullRange ? I420Converter(.bt709Full) : nil
    if fullRange, converter420 == nil { throw BenchError("vImage: no BGRA → 4:2:0 full-range conversion") }
    func yuv420(_ b: UnsafeMutableRawBufferPointer, _ w: Int, _ h: Int) throws -> YUV420 {
        guard let converter420 else { return try YUV420(bgra: b, width: w, height: h) }
        guard w & 1 == 0, h & 1 == 0 else { throw BenchError("--colour full: an odd size (\(w)×\(h)); --colour video takes it") }
        var y = [UInt8](repeating: 0, count: w * h), u = [UInt8](repeating: 0, count: w / 2 * (h / 2)), v = u
        let ok = y.withUnsafeMutableBytes { yp in
            u.withUnsafeMutableBytes { up in
                v.withUnsafeMutableBytes { vp in
                    converter420.convert(bgra: UnsafeRawBufferPointer(b), width: w, height: h,
                                         y: yp.baseAddress!, u: up.baseAddress!, v: vp.baseAddress!)
                }
            }
        }
        guard ok else { throw BenchError("vImage: BGRA → 4:2:0 failed") }
        return YUV420(width: w, height: h, planes: [y, u, v])
    }
    func yuv(_ b: UnsafeMutableRawBufferPointer) throws -> YUV420 {
        guard let converter444 else { return try yuv420(b, width, height) }
        var y = [UInt8](repeating: 0, count: width * height), u = y, v = y
        let ok = y.withUnsafeMutableBytes { yp in
            u.withUnsafeMutableBytes { up in
                v.withUnsafeMutableBytes { vp in
                    converter444.convert(bgra: UnsafeRawBufferPointer(b), width: width, height: height,
                                         y: yp.baseAddress!, u: up.baseAddress!, v: vp.baseAddress!)
                }
            }
        }
        guard ok else { throw BenchError("vImage: BGRA → 4:4:4 failed") }
        var p = YUV420(width: width, height: height, planes: [y, u, v])
        p.chroma444 = true
        return p
    }
    var index = 0
    var stamps: [UInt64] = []
    var firstBGRA: [UInt8] = []
    // --mix: after each of the trace's pictures, one from each of these traces in turn (their own
    // frames from --skip), the same size
    let mixes = try mixTraces(opts).map { try ScapReader(url: URL(fileURLWithPath: $0)) }
    let mixFull = mixes.map { UnsafeMutableRawBufferPointer.allocate(byteCount: $0.header.width * $0.header.height * 4, alignment: 64) }
    defer { mixFull.forEach { $0.deallocate() } }
    var mixIndex = [Int](repeating: 0, count: mixes.count), mixRects: [DirtyRect] = []
    func mixPicture(_ k: Int) throws -> YUV420? {
        guard crop == nil else { return nil }
        while let _ = try pooledRead(mixes[k], &mixRects, into: mixFull[k]) {
            defer { mixIndex[k] += 1 }
            guard mixIndex[k] >= skip else { continue }
            resample(mixFull[k], mixes[k].header.width, mixes[k].header.height, into: bgra, width, height)
            return try yuv(bgra)
        }
        return nil
    }
    while pictures.count < count, let meta = try pooledRead(reader, &rects, into: full) {
        defer { index += 1 }
        guard index >= skip, (index - skip) % every == 0 else { continue }
        if pictures.count > 0 {
            for k in mixes.indices where pictures.count < count {
                guard let m = try mixPicture(k) else { break }
                pictures.append(m)
                stamps.append(meta.timestampUS)
            }
            if pictures.count == count { break }
        }
        stamps.append(meta.timestampUS)
        if let crop {
            for row in 0..<height {
                (bgra.baseAddress! + row * width * 4).copyMemory(
                    from: full.baseAddress! + ((crop.y + row) * srcW + crop.x) * 4, byteCount: width * 4)
            }
        } else {
            resample(full, srcW, srcH, into: bgra, width, height)
        }
        if pictures.isEmpty, opts.has("ref-from-half") { firstBGRA = Array(UnsafeRawBufferPointer(bgra)) }
        if tenBit {
            pictures16.append(try yuv16(bgra))
            pictures.append(YUV420(width: width, height: height, planes: [[], [], []]))
        } else {
            pictures.append(try yuv(bgra))
        }
    }
    guard !pictures.isEmpty else { throw BenchError("no frames after --skip \(skip)") }
    // --then: the following traces' pictures, each from its own skip, after the first's
    let thens = try thenTraces(opts, frames: count, skip: skip)
    if !thens.isEmpty, crop != nil { throw BenchError("--then: not with --crop") }
    for t in thens {
        let r = try openTrace(t.path)
        let f = UnsafeMutableRawBufferPointer.allocate(byteCount: r.header.width * r.header.height * 4, alignment: 64)
        defer { f.deallocate() }
        var k = 0, taken = 0
        while taken < t.frames, let meta = try pooledRead(r, &rects, into: f) {
            defer { k += 1 }
            guard k >= t.skip, (k - t.skip) % every == 0 else { continue }
            resample(f, r.header.width, r.header.height, into: bgra, width, height)
            if tenBit {
                pictures16.append(try yuv16(bgra))
                pictures.append(YUV420(width: width, height: height, planes: [[], [], []]))
            } else {
                pictures.append(try yuv(bgra))
            }
            stamps.append(meta.timestampUS)
            taken += 1
        }
        guard taken == t.frames else { throw BenchError("--then \(t.path): \(taken) frames after skip \(t.skip), not \(t.frames)") }
    }
    // --changes: per picture, its 64×64s that differ from the picture before's (nil for the first)
    let changeMaps: [[UInt8]?] = opts.has("changes") ? pictures.indices.map { i in
        if i == 0 { return nil }
        if tenBit {
            let (sbCols, sbRows) = ((width + 63) / 64, (height + 63) / 64)
            var m = [UInt8](repeating: 0, count: sbCols * sbRows)
            let a = pictures16[i], b = pictures16[i - 1], cw = width / 2
            for sr in 0..<sbRows {
                for sc in 0..<sbCols {
                    var diff = false
                    for r in (sr * 64)..<min(height, sr * 64 + 64) where !diff {
                        let x0 = sc * 64, x1 = min(width, x0 + 64)
                        for c in x0..<x1 where a[0][r * width + c] != b[0][r * width + c] { diff = true; break }
                    }
                    if !diff {
                        for r in (sr * 32)..<min(height / 2, sr * 32 + 32) where !diff {
                            let x0 = sc * 32, x1 = min(cw, x0 + 32)
                            for c in x0..<x1 where a[1][r * cw + c] != b[1][r * cw + c] || a[2][r * cw + c] != b[2][r * cw + c] { diff = true; break }
                        }
                    }
                    if diff { m[sr * sbCols + sc] = 1 }
                }
            }
            return m
        }
        return changeMap(pictures[i], from: pictures[i - 1])
    } : []
    func picture(_ i: Int) -> AV1HybridEncoder.Picture {
        if tenBit {
            return AV1HybridEncoder.Picture(y16: pictures16[i][0], u16: pictures16[i][1], v16: pictures16[i][2],
                                            width: width, height: height,
                                            changed: changeMaps.indices.contains(i) ? changeMaps[i] : nil)
        }
        return AV1HybridEncoder.Picture(y: pictures[i].planes[0], u: pictures[i].planes[1], v: pictures[i].planes[2],
                                        width: width, height: height, chroma444: c444,
                                        changed: changeMaps.indices.contains(i) ? changeMaps[i] : nil)
    }
    let serial = opts.has("serial"), inter = opts.has("inter")
    if serial && inter { throw BenchError("--serial codes every picture alone: not with --inter") }
    // reduced frames: the stream's size, which the pictures are shown at
    var stream: (width: Int, height: Int)?
    if opts.has("stream-width") {
        let w = opts.int("stream-width", width) & ~1
        guard inter, crop == nil, w >= width else { throw BenchError("--stream-width: with --inter, at least --width, not with --crop") }
        stream = (w, (srcH * w / srcW) & ~1)
    }
    print("av1seq: \(traceName) frames \(skip)..<\(skip + pictures.count - thens.map(\.frames).reduce(0, +))\(thens.map { " then \(($0.path as NSString).lastPathComponent) \($0.skip)..<\($0.skip + $0.frames)" }.joined()), \(width)×\(height)\(tenBit ? " [\(colorMode.description)]" : ""), q\(q), \(preset.rawValue), tiles \(tileParts[0])x\(tileParts[1])\(serial ? ", serial" : ", overlapped")\(opts.has("cpu-decides") ? ", CPU decides chroma and tx" : ", GPU decides chroma and tx")\(inter ? ", inter frames" : ", intra frames")")

    if let dir = opts.string("dump-partition") {
        try dumpPartitions(pictures, width: width, height: height, qindex: qindex, preset: preset, device: device, to: dir)
        return
    }
    let upscalers = try (opts.string("upscale")?.split(separator: ",").map { try Upscaler(String($0)) }) ?? []
    let upscaler = upscalers.first
    if let spec = opts.string("ref-from-half") {
        // the reference a reduced transient leaves: picture 0 coded small, decoded, scaled up
        let parts = spec.split(separator: ":").compactMap { Int($0) }
        guard inter, crop == nil, (1...2).contains(parts.count), parts[0] >= 64, parts[0] < width,
              parts.count < 2 || (0...63).contains(parts[1]), !firstBGRA.isEmpty
        else { throw BenchError("--ref-from-half: <width>[:<q>], with --inter, less than --width, not with --crop") }
        let hw = parts[0] & ~1, hh = (srcH * hw / srcW) & ~1, hq = parts.count > 1 ? parts[1] : q
        let small = UnsafeMutableRawBufferPointer.allocate(byteCount: hw * hh * 4, alignment: 64)
        defer { small.deallocate() }
        firstBGRA.withUnsafeMutableBytes { resample($0, width, height, into: small, hw, hh) }
        let half = try yuv420(small, hw, hh)
        let e = try AV1HybridEncoder(device: device)
        e.preset = preset
        e.tiling = (tileParts[0], tileParts[1])
        let f = try e.encode(AV1HybridEncoder.Picture(y: half.planes[0], u: half.planes[1], v: half.planes[2], width: hw, height: hh),
                             qindex: hq == 63 ? 255 : 4 * hq)
        try YUV420.decode(f.obu, width: hw, height: hh).bgra(into: small, fullRange: fullRange)
        if let upscaler { try upscaler.scale(small, hw, hh, into: bgra, width, height) } else { resample(small, hw, hh, into: bgra, width, height) }
        pictures[0] = try yuv420(bgra, width, height)
        print(String(format: "  ref-from-half: picture 0 coded alone at %d×%d q%d: %@, decoded and scaled up to %d×%d (%@); PSNR-Y %.2f against the source's",
                     hw, hh, hq, formatBytes(f.obu.count), width, height, upscaler?.kind.rawValue ?? "vImage high quality",
                     pictures[0].psnrY(try firstBGRA.withUnsafeMutableBytes { try yuv420($0, width, height) })))
    }
    let encoder = try AV1HybridEncoder(device: device)
    if tenBit {
        encoder.colorDescription = colorMode.isHDR
            ? AV1HybridEncoder.ColorDescription(primaries: 12, transfer: 16, matrix: 9, fullRange: true)
            : AV1HybridEncoder.ColorDescription(primaries: 12, transfer: 13, matrix: 1, fullRange: true)
    }
    encoder.preset = preset
    encoder.tiling = (tileParts[0], tileParts[1])
    encoder.gpuDecides = !opts.has("cpu-decides")
    encoder.reusesAnalysis = !opts.has("no-reuse")
    encoder.postfilters = !opts.has("no-filters")
    encoder.usesCDEF = !opts.has("no-cdef")
    encoder.intraBlockCopy = !opts.has("no-intrabc")
    encoder.palette = opts.has("palette")
    encoder.chroma444Palettes = !opts.has("no-444-palettes")
    encoder.chroma444CPUChroma = opts.has("444-cpu-chroma")
    encoder.chroma444CPUFilters = opts.has("cpu-filters")
    encoder.goldenFrames = !opts.has("no-golden")
    if opts.has("long-term") { encoder.longTermReferences = opts.int("long-term", 1) }
    if opts.has("key-delta") { encoder.keyFrameQindexDelta = opts.int("key-delta", 0) }
    encoder.searchesAngleDeltas = !opts.has("no-deltas")
    if opts.has("no-ml-prune") {
        encoder.learnedPrune = nil
    } else {
        var lp = AV1HybridEncoder.defaultLearnedPrune
        if let path = opts.string("ml-prune") {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            let weights = data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let (level, mode, chroma) = (AV1PrunerWeights.cellV1.count, AV1PrunerWeights.modeV1.count, AV1PrunerWeights.chromaV1.count)
            guard [level, level + mode, level + mode + chroma].contains(weights.count)
            else { throw BenchError("--ml-prune: \(weights.count) floats, not \(level), \(level + mode) or \(level + mode + chroma) (levels, modes, chroma)") }
            lp.levelWeights = Array(weights.prefix(level))
            lp.modeWeights = weights.count > level ? Array(weights[level..<(level + mode)]) : nil
            lp.chromaWeights = weights.count > level + mode ? Array(weights.suffix(chroma)) : nil
        }
        if let v = opts.string("ml-eps").flatMap(Float.init) { lp.eps = v }
        if let v = opts.string("ml-mode-eps").flatMap(Float.init) { lp.modeEps = v }
        if let v = opts.string("ml-over").flatMap(Double.init) { lp.overShare = v }
        if opts.int("ml-min-coded", 0) > 0 { lp.minCoded = opts.int("ml-min-coded", 0) }
        encoder.learnedPruneMinSuperblocks = opts.int("ml-min-sbs", encoder.learnedPruneMinSuperblocks)
        if opts.has("no-ml-modes") { lp.modeWeights = nil }
        if let v = opts.string("ml-chroma-eps").flatMap(Float.init) { lp.chromaEps = v }
        if opts.has("no-ml-chroma") { lp.chromaWeights = nil }
        encoder.learnedPrune = lp
    }
    if let v = opts.string("deltas-up-to") {
        guard let f = Double(v), (0...1).contains(f) else { throw BenchError("--deltas-up-to \(v): a share 0–1") }
        encoder.angleDeltasUpToShare = f
    }
    encoder.interFrames = inter
    if opts.has("no-tx-search") { encoder.searchesTxTypes = false }
    if opts.has("no-rdoq") { encoder.usesRDOQ = false }
    if let v = opts.string("inter-gate").flatMap(Float.init) { encoder.interGate = v }
    if opts.has("rdoq-trials") { encoder.rdoqInTrials = true }
    encoder.rdoqMinRange = opts.int("rdoq-range", encoder.rdoqMinRange)
    encoder.rdoqMinCoefficients = opts.int("rdoq-coeffs", encoder.rdoqMinCoefficients)
    if let v = opts.string("tx-model-eps").flatMap(Float.init) { encoder.txModelEps = v }
    if opts.has("exact-tx-trials") { encoder.quickTxTrials = false }
    if let m = opts.string("tx-types") {
        guard let v = UInt32(m.replacingOccurrences(of: "0x", with: ""), radix: 16) else { throw BenchError("--tx-types: hex") }
        encoder.txTypes = v
    }
    if let spec = opts.string("dq") {
        let parts = spec.split(separator: ":")
        guard parts.count == 2, let amount = Int(parts[1]), (0...64).contains(amount), ["random", "text"].contains(parts[0])
        else { throw BenchError("--dq: random:<n> or text:<n>, n 0-64") }
        encoder.sbQindex = deltaQMap(kind: String(parts[0]), amount: amount)
    }
    encoder.streamSize = stream
    if let spec = opts.string("fast"), spec == "off" {
        encoder.newPictureEffort = nil
    } else if let spec = opts.string("fast") {
        var e = AV1HybridEncoder.NewPictureEffort()
        for item in spec.split(separator: ",").map(String.init) {
            let kv = item.split(separator: "=", maxSplits: 1).map(String.init)
            let value = kv.count > 1 ? kv[1] : ""
            switch kv[0] {
            case "level":
                guard let n = Int(value), let l = AV1HybridEncoder.NewPictureEffort.level(n) else { throw BenchError("--fast level=\(value): unknown") }
                let dq = e.qindexDelta
                e = l
                if dq != 0 { e.qindexDelta = dq }
            case "dq": guard let n = Int(value) else { throw BenchError("--fast dq=<n>") }; e.qindexDelta = n
            case "no-motion": e.searchesMotion = false
            case "no-tx": e.searchesTxTypes = false
            case "no-rdoq": e.usesRDOQ = false
            case "no-cdef": e.cdef = false
            case "rdoq-coeffs": guard let n = Int(value) else { throw BenchError("--fast rdoq-coeffs=<n>") }; e.rdoqMinCoefficients = n
            case "shapes": guard let v = Int32(value, radix: 16) else { throw BenchError("--fast shapes=<hex>") }; e.analysis.shapeMask = v
            case "run-shapes": guard let v = Int32(value, radix: 16) else { throw BenchError("--fast run-shapes=<hex>") }; e.runShapeMask = v
            case "run-shapes-after": guard let n = Int(value), n >= 0 else { throw BenchError("--fast run-shapes-after=<n>") }; e.runShapesAfter = n
            case "run-mode-eps": guard let v = Float(value) else { throw BenchError("--fast run-mode-eps=<p>") }; e.runModeEps = v
            case "eps": guard let v = Float(value) else { throw BenchError("--fast eps=<p>") }; e.analysis.eps = v
            case "motionless": guard let n = Int(value), n >= 1 else { throw BenchError("--fast motionless=<n>") }; e.motionlessRun = n
            case "shifts-ok": e.motionlessNeedsNoShifts = false
            case "no-subpel": e.analysis.subpel = false
            case "run": guard let n = Int(value), n >= 1 else { throw BenchError("--fast run=<n>") }; e.runLimit = n
            case "min-sbs": guard let n = Int(value), n >= 0 else { throw BenchError("--fast min-sbs=<n>") }; e.minSuperblocks = n
            case "preset":
                guard let v = AV1MetalEncoder.Preset(rawValue: value) else { throw BenchError("--fast preset=<name>") }
                e.analysis.preset = v
            case "mode-eps": guard let v = Float(value) else { throw BenchError("--fast mode-eps=<p>") }; e.analysis.modeEps = v
            default: throw BenchError("--fast \(item): unknown lever")
            }
        }
        encoder.newPictureEffort = e
    }
    let effortProfile: AV1HybridEncoder.EffortProfile?
    switch opts.string("effort-profile") {
    case nil, "standard": effortProfile = nil
    case "fast": effortProfile = .fast
    case "fastest": effortProfile = .fastest
    case let other?: throw BenchError("--effort-profile \(other): expected standard, fast, or fastest")
    }
    encoder.searchesMotion = !opts.has("no-motion-search")
    if let v = opts.string("motion-skip"), v == "off" {
        encoder.motionSkip = nil
    } else if let v = opts.string("motion-skip") {
        let parts = v.split(separator: ",").map(String.init)
        guard (2...3).contains(parts.count), let share = Double(parts[0]), (0...1).contains(share),
              let every = Int(parts[1]), every >= 1, let k = parts.count > 2 ? Int(parts[2]) : 2, k >= 1
        else { throw BenchError("--motion-skip \(v): <share 0-1>,<every >= 1>[,<k >= 1>], or off") }
        encoder.motionSkip = (share, every)
        encoder.motionSkipLookback = k
    }
    encoder.carriesCDFs = !opts.has("no-cdf-carry")
    encoder.returnsPlanes = !opts.has("no-planes")
    encoder.interSkipsIntra = !opts.has("intra-everywhere")
    if opts.string("new-shapes") == "off" {
        encoder.newPictureShapeMask = nil
    } else if let m = opts.string("new-shapes") {
        guard let v = Int32(m.replacingOccurrences(of: "0x", with: ""), radix: 16) else { throw BenchError("--new-shapes: hex") }
        encoder.newPictureShapeMask = v
    }
    if let name = opts.string("inter-preset") {
        guard let p = AV1MetalEncoder.Preset(rawValue: name) else { throw BenchError("--inter-preset: unknown") }
        encoder.interPreset = p
    }
    encoder.searchesSubpelMotion = !opts.has("no-subpel")
    if opts.string("motion-seed") == "off" {
        encoder.motionSeed = nil
    } else if let spec = opts.string("motion-seed") {
        var m = AV1MetalEncoder.MotionSeed()
        for lever in spec.split(separator: ",") {
            let kv = lever.split(separator: "=", maxSplits: 1).map(String.init)
            let value = kv.count > 1 ? kv[1] : ""
            switch kv[0] {
            case "on": break
            case "zero": guard let n = Int(value), [8, 4, 2].contains(n) else { throw BenchError("--motion-seed zero=<8|4|2>") }; m.zeroRadius = n
            case "seed": guard let n = Int(value), [4, 2].contains(n) else { throw BenchError("--motion-seed seed=<4|2>") }; m.seedRadius = n
            case "zero-seeds": m.zeroSeeds = true
            case "gate": m.inGate = true
            case "runs": m.runsOnly = true
            default: throw BenchError("--motion-seed: unknown lever \(kv[0])")
            }
        }
        encoder.motionSeed = m
    }
    if opts.has("no-split-motion") { encoder.splitsMotion = false }
    if opts.has("whole-sources") { encoder.updatesSourcesInPlace = false }
    if opts.has("leaf-tx") { encoder.leafTxSearchPixels = opts.int("leaf-tx", 0) }
    if opts.has("chroma-angles") { encoder.leafChromaAngledModes = true }
    if let v = opts.string("prune") {
        guard let f = Float(v), f >= 0 else { throw BenchError("--prune \(v): not a number >= 0") }
        encoder.busyBlockPrune = f
    }
    _ = try encoder.encode(picture(0), qindex: qindex)  // warm up: pipelines, caches, clocks
    let paletteBefore = encoder.paletteStats

    // --two-steps: frames 2i and 2i + 1 are picture i's two steps
    let coarseQindex: Int? = opts.has("two-steps") ? (opts.int("two-steps", 0) == 63 ? 255 : 4 * opts.int("two-steps", 0)) : nil
    if coarseQindex != nil, !inter { throw BenchError("--two-steps: with --inter") }
    let steps = coarseQindex == nil ? 1 : 2
    var frames: [AV1HybridEncoder.Frame] = []
    frames.reserveCapacity(pictures.count * steps)
    // (experiment) GA_WARM_CPU=n: n threads spinning beside the run, so the CPU's clocks never
    // drop between paced pictures (an upper bound for keeping them up; costs power)
    final class Spin: @unchecked Sendable { var stop = false }
    let spin = Spin()
    for _ in 0..<(Int(ProcessInfo.processInfo.environment["GA_WARM_CPU"] ?? "") ?? 0) {
        Thread.detachNewThread {
            Thread.current.qualityOfService = .userInteractive
            var x: UInt64 = 1
            while !spin.stop { x = x &* 6364136223846793005 &+ 1 }
            if x == 42 { print("") }
        }
    }
    // (experiment) GA_WARM_GPU=ms: a 4 MB blit on a queue of its own every ms, so the GPU's clocks
    // never drop between paced pictures (an upper bound; costs power)
    if let ms = Double(ProcessInfo.processInfo.environment["GA_WARM_GPU"] ?? ""), ms > 0,
       let warm = MTLCreateSystemDefaultDevice(), let queue = warm.makeCommandQueue(),
       let buffer = warm.makeBuffer(length: 4 << 20, options: .storageModePrivate) {
        final class Box: @unchecked Sendable { let q: any MTLCommandQueue, b: any MTLBuffer; init(_ q: any MTLCommandQueue, _ b: any MTLBuffer) { (self.q, self.b) = (q, b) } }
        let box = Box(queue, buffer)
        Thread.detachNewThread {
            while !spin.stop {
                guard let cb = box.q.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder() else { break }
                blit.fill(buffer: box.b, range: 0..<box.b.length, value: 1)
                blit.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                usleep(useconds_t(ms * 1000))
            }
        }
    }
    defer { spin.stop = true }
    let repeats = opts.int("repeat", 1)
    var outputAt: [Double] = []  // when each frame came out (overlapped runs)
    var pushLatencies: [Double] = []  // --push: each picture's submit to its frame, seconds
    var seconds = 0.0
    for r in 0..<repeats {
        if r > 0 { frames.removeAll(keepingCapacity: true) }
        let t0 = CACurrentMediaTime()
        if let coarseQindex {
            try encoder.encodeTwoSteps(count: pictures.count, coarseQindex: coarseQindex, qindex: qindex, picture: { picture($0) },
                                       output: { _, _, f in frames.append(f) })
        } else if serial {
            for i in 0..<pictures.count { frames.append(try encoder.encode(picture(i), qindex: qindex)) }
        } else if let push = opts.string("push") {
            // the stream API as a session drives it: each picture submitted on its own
            outputAt.removeAll(keepingCapacity: true)
            let rate = opts.has("push-kbit") ? opts.int("push-kbit", 2000) * 1000 : nil
            let (got, latencies) = try pushStream(encoder, count: pictures.count, qindex: qindex, mode: push, rate: rate,
                                                  pending: opts.int("push-pending", 2),
                                                  timeUS: { i in stamps.indices.contains(i) ? stamps[i] : UInt64(i) * 16_667 },
                                                  picture: picture)
            frames = got
            pushLatencies = latencies
        } else {
            outputAt.removeAll(keepingCapacity: true)
            try encoder.encode(count: pictures.count, qindex: qindex, effort: effortProfile, picture: { picture($0) }, output: { _, f in
                frames.append(f)
                outputAt.append(CACurrentMediaTime())
            })
        }
        seconds = CACurrentMediaTime() - t0
    }

    var psnr = 0.0
    let scoreRGB = opts.has("score-rgb")
    func scorer() throws -> RGBScorer {
        try RGBScorer(trace: traceName, mix: mixTraces(opts), then: thens, firstCount: pictures.count - thens.map(\.frames).reduce(0, +), skip: skip, step: every, width: stream?.width ?? width, height: stream?.height ?? height,
                      coded: stream == nil ? nil : (width, height),
                      ssimulacra2Every: opts.has("ssimulacra2-every") ? opts.int("ssimulacra2-every", 1) : nil, fullRange: fullRange)
    }
    let rgb = scoreRGB ? try scorer() : nil
    if let rgb {
        rgb.upscalers = upscalers
        if let spec = opts.string("save-png") {
            let parts = spec.split(separator: ":", maxSplits: 2).map(String.init)
            guard (2...3).contains(parts.count) else { throw BenchError("--save-png: <dir>:<tag>[:<i>,...]") }
            try FileManager.default.createDirectory(atPath: parts[0], withIntermediateDirectories: true)
            rgb.savePNG = (parts[0], parts[1], parts.count > 2 ? Set(parts[2].split(separator: ",").compactMap { Int($0) }) : nil)
        }
    }
    // (--two-steps: the second step's, reading the trace again in step)
    let rgbAgain = scoreRGB && steps == 2 ? try scorer() : nil
    var psnrAgain = 0.0
    guard let decoder = glassact_aom_dec_create(4) else { throw BenchError("libaom: no decoder") }
    defer { glassact_aom_dec_destroy(decoder) }
    let decoder10 = tenBit ? av1g_decoder_create(4) : nil
    defer { if let decoder10 { av1g_decoder_destroy(decoder10) } }
    var psnrUV = (0.0, 0.0), keyPSNR = (Double.nan, Double.nan, Double.nan)
    var singles: OpaquePointer?
    defer { if let singles { glassact_aom_dec_destroy(singles) } }
    for (i, f) in frames.enumerated() {
        if tenBit {
            guard let dec = decoder10 else { throw BenchError("av1g_decoder_create failed") }
            if !inter { av1g_decoder_reset(dec) }
            var p = av1g_dec_picture()
            let rc = f.obu.withUnsafeBufferPointer { av1g_decoder_decode(dec, $0.baseAddress, $0.count, &p, nil, 0) }
            guard rc == AV1G_OK, p.bit_depth == 10 else { throw BenchError("frame \(i): av1g_decoder 10-bit decode failed (\(rc))") }
            let planes = [p.planes.0, p.planes.1, p.planes.2], strides = [p.stride.0, p.stride.1, p.stride.2]
            let ws = [p.plane_w.0, p.plane_w.1, p.plane_w.2], hs = [p.plane_h.0, p.plane_h.1, p.plane_h.2]
            if !f.planes16.isEmpty {
                for k in 0..<3 {
                    guard let base = planes[k] else { throw BenchError("frame \(i): missing plane \(k)") }
                    let (pw, ph, st) = (Int(ws[k]), Int(hs[k]), Int(strides[k]))
                    for r in 0..<ph {
                        let rowPtr = UnsafeRawPointer(base + r * st).assumingMemoryBound(to: UInt16.self)
                        for c in 0..<pw where rowPtr[c] != f.planes16[k][r * pw + c] {
                            throw BenchError("frame \(i): av1g_decoder 10-bit differs from encoder in plane \(k) at (\(c),\(r))")
                        }
                    }
                }
            }
            if let yBase = planes[0] {
                let yStride = Int(strides[0])
                var sse = 0.0
                let refY = pictures16[i][0]
                for r in 0..<height {
                    let rowPtr = UnsafeRawPointer(yBase + r * yStride).assumingMemoryBound(to: UInt16.self)
                    for c in 0..<width {
                        let d = Double(Int(rowPtr[c]) - Int(refY[r * width + c]))
                        sse += d * d
                    }
                }
                let mse = sse / Double(width * height)
                psnr += mse == 0 ? 100 : 10 * log10(1023 * 1023 / mse)
            }
            continue
        }
        // intra frames each alone; a stream in order
        let decoded: YUV420
        if inter {
            decoded = try YUV420.decode(f.obu, width: width, height: height, with: decoder, chroma444: c444)
        } else if c444 {
            // (a fresh decoder each)
            if let singles { glassact_aom_dec_destroy(singles) }
            singles = glassact_aom_dec_create(4)
            guard let singles else { throw BenchError("libaom: no decoder") }
            decoded = try YUV420.decode(f.obu, width: width, height: height, with: singles, chroma444: true)
        } else {
            decoded = try YUV420.decode(f.obu, width: width, height: height)
        }
        if c444 {
            let (u, v) = (decoded.psnr(plane: 1, pictures[i]), decoded.psnr(plane: 2, pictures[i]))
            (psnrUV.0, psnrUV.1) = (psnrUV.0 + u, psnrUV.1 + v)
            if keyPSNR.0.isNaN, f.params.frame_type != UInt8(AV1G_FRAME_INTER) { keyPSNR = (decoded.psnrY(pictures[i]), u, v) }
        }
        for p in 0..<3 where !f.planes.isEmpty && decoded.planes[p] != f.planes[p] {
            throw BenchError("frame \(i): libaom's decode differs from the encoder's picture in plane \(p)")
        }
        if steps == 2, i % 2 == 1 {
            psnrAgain += decoded.psnrY(pictures[i / 2])
            try rgbAgain?.add(decoded)
            continue
        }
        psnr += decoded.psnrY(pictures[i / steps])
        try rgb?.add(decoded)
        if let dir = opts.string("dump-sse") {
            try writeSSE(decoded, pictures[i / steps], to: "\(dir)/h\(String(format: "%03d", i)).sse")
            try write64Stats(pictures[i / steps], to: "\(dir)/s\(String(format: "%03d", i)).stats")
        }
    }
    if let coarseQindex {
        // each step's bytes, quality and times, and the two together a picture
        for step in 0..<2 {
            let fs = stride(from: step, to: frames.count, by: 2).map { frames[$0] }
            let m = Double(fs.count)
            func ms(_ f: (AV1HybridEncoder.Timing) -> Double) -> Double { fs.map { f($0.timing) }.reduce(0, +) / m * 1000 }
            print(String(format: "  step %d     qindex %d · %@ a frame · PSNR-Y %.2f · GPU analysis %.1f · closed loop %.1f · filters %.1f (GPU %.1f) · writer %.1f (ms) · motion-searched blocks %.1f %% of the picture",
                         step + 1, step == 0 ? coarseQindex : qindex, formatBytes(fs.map(\.obu.count).reduce(0, +) / fs.count),
                         (step == 0 ? psnr : psnrAgain) / m, ms { $0.analysis }, ms { $0.closedLoop }, ms { $0.filters },
                         ms { $0.filtersGPU }, ms { $0.writer }, ms { $0.searched } / 10))
            if let s = step == 0 ? rgb : rgbAgain { print(s.summary("step \(step + 1)")) }
        }
        print(String(format: "  both       %@ a picture · all %d frames decoded exactly",
                     formatBytes(frames.map(\.obu.count).reduce(0, +) / pictures.count), frames.count))
        if opts.has("digest") {
            var h: UInt64 = 0xcbf2_9ce4_8422_2325
            for f in frames { for b in f.obu { h = (h ^ UInt64(b)) &* 0x100_0000_01b3 } }
            print(String(format: "             stream digest %016llx (%d frames)", h, frames.count))
        }
        if let path = opts.string("ivf") {
            try writeIVF(frames.map(\.obu), width: stream?.width ?? width, height: stream?.height ?? height, to: path)
            print("             stream written to \(path)")
        }
        if opts.has("profile"), pictures.count > 1 {
            // the last picture's two steps after the one before it, each stage's best of 10
            encoder.profilesStages = true
            var best = [AV1MetalEncoder.StageTimes](repeating: AV1MetalEncoder.StageTimes(), count: 2)
            for run in 0..<10 {
                try encoder.encodeTwoSteps(count: 2, coarseQindex: coarseQindex, qindex: qindex,
                                           picture: { picture(pictures.count - 2 + $0) }, output: { i, step, _ in
                    guard i == 1 else { return }
                    let s = encoder.lastStages
                    if run == 0 { best[step] = s; return }
                    best[step].motionSearch = min(best[step].motionSearch, s.motionSearch)
                    best[step].interSearch = min(best[step].interSearch, s.interSearch)
                    best[step].analysis = min(best[step].analysis, s.analysis)
                    best[step].partition = min(best[step].partition, s.partition)
                    best[step].leaves = min(best[step].leaves, s.leaves)
                    best[step].mlPrune = min(best[step].mlPrune, s.mlPrune)
                })
            }
            for (step, st) in best.enumerated() {
                print(String(format: "  step %d GPU, stage by stage (ms): motion search %.2f · inter candidates %.2f · analysis %.1f · partition %.1f · leaves %.2f · learned pruning %.2f · sum %.1f",
                             step + 1, st.motionSearch * 1000, st.interSearch * 1000, st.analysis * 1000, st.partition * 1000,
                             st.leaves * 1000, st.mlPrune * 1000,
                             (st.motionSearch + st.interSearch + st.analysis + st.partition + st.leaves + st.mlPrune) * 1000))
            }
            encoder.profilesStages = false
        }
        return
    }
    if opts.has("own-decode"), let first = frames.first, let seq = AV1Config.sequenceHeaderOBU(inTemporalUnit: first.obu),
       let config = AV1Config.build(sequenceHeaderOBU: seq) {
        let (sw, sh) = (stream?.width ?? width, stream?.height ?? height)
        // --own-upscale: each way of scaling reduced frames up, in turn (default the decoder's)
        let ways = try (opts.string("own-upscale")?.split(separator: ",") ?? [""]).map { spec -> (OwnAV1RegionDecoder.Upscale, Int32, String) in
            if spec.isEmpty { return (OwnAV1RegionDecoder().upscale, Int32(AV1G_UPSCALE_LANCZOS5), "") }
            let parts = spec.split(separator: ":").map(String.init)
            let filters = ["lanczos3": AV1G_UPSCALE_LANCZOS3, "lanczos2": AV1G_UPSCALE_LANCZOS2, "lanczos4": AV1G_UPSCALE_LANCZOS4,
                           "catmull-rom": AV1G_UPSCALE_CATMULL_ROM, "lanczos5": AV1G_UPSCALE_LANCZOS5]
            guard let way = OwnAV1RegionDecoder.Upscale(rawValue: parts[0]), parts.count <= 2,
                  let filter = parts.count == 2 ? filters[parts[1]] : AV1G_UPSCALE_LANCZOS5
            else { throw BenchError("--own-upscale \(spec): <planes|bgra|vImage>[:<lanczos5|lanczos3|lanczos4|lanczos2|catmull-rom>]") }
            return (way, Int32(filter), " (\(spec))")
        }
        for (way, filter, name) in ways {
            let own = OwnAV1RegionDecoder(threads: opts.int("own-threads", 0))
            own.setColorMode(colorMode)
            (own.upscale, own.filter) = (way, filter)
            // with --score-rgb, what it shows scored against the trace at the stream's size
            let shownRGB = scoreRGB
                ? try RGBScorer(trace: traceName, mix: mixTraces(opts), then: thens,
                                firstCount: pictures.count - thens.map(\.frames).reduce(0, +), skip: skip, step: every,
                                width: sw, height: sh, fullRange: fullRange) : nil
            // (video range: the planes shown as the full range the stream signals)
            shownRGB?.referenceAsShown = !fullRange
            guard own.start(codec: VideoCodec.av1, config: config, width: sw, height: sh) else {
                print("own-decode: the decoder didn't start")
                break
            }
            var ok = 0, colour = ""
            for f in frames {
                var scored: (any Error)?
                if own.decode(f.obu, sync: f.params.frame_type != UInt8(AV1G_FRAME_INTER), onPixels: { px, _ in
                    do { try shownRGB?.addShown(px) } catch { scored = error }
                }) { ok += 1 }
                if let scored { throw scored }
                if colour.isEmpty {
                    colour = own.withShownPicture { " (matrix \($0.matrix_coefficients), range \($0.color_range))" } ?? ""
                }
            }
            let st = own.stats, n = Double(max(1, st.framesShown - st.keyFramesShown))
            let (dec, conv, scale) = (Double(st.decodeNS - st.keyDecodeNS) / n / 1e6, Double(st.convertNS - st.keyConvertNS) / n / 1e6,
                                      Double(st.scaleNS - st.keyScaleNS) / n / 1e6)
            print(String(format: "own-decode%@: %d of %d frames shown at %d×%d%@ · inter frames: decode %.2f ms, conversion %.2f ms, scaling %.2f ms, total %.2f ms a frame",
                         name, ok, frames.count, sw, sh, colour, dec, conv, scale, dec + conv + scale))
            if let shownRGB { print(shownRGB.summary("own-decode\(name), as shown")) }
            own.stop()
        }
    }
    if opts.has("vt-decode") {
        let vt = frames.map { f in
            VTDecodeCheck.Frame(obu: f.obu, key: f.params.frame_type != UInt8(AV1G_FRAME_INTER),
                                planes: f.planes, planes16: f.planes16)
        }
        for line in VTDecodeCheck.run(vt, width: stream?.width ?? width, height: stream?.height ?? height, colorMode: colorMode) { print(line) }
        // reduced frames: VideoToolbox asked for the stream's size, scaling them up itself
        if let stream, scoreRGB {
            let scaled = VTDecodeCheck.scaled(vt, width: stream.width, height: stream.height)
            let vtRGB = try RGBScorer(trace: traceName, mix: mixTraces(opts), then: thens,
                                      firstCount: pictures.count - thens.map(\.frames).reduce(0, +), skip: skip, step: every,
                                      width: stream.width, height: stream.height, fullRange: fullRange)
            var failed = 0
            for s in scaled { if let s { try vtRGB.add(s) } else { failed += 1; break } }
            print(failed == 0 ? vtRGB.summary("VideoToolbox scaling \(width)×\(height) up to \(stream.width)×\(stream.height)")
                  : "vt-decode: VideoToolbox didn't output a frame at the stream's size")
        }
    }
    let n = Double(frames.count)
    func mean(_ f: (AV1HybridEncoder.Timing) -> Double) -> Double { frames.map { f($0.timing) }.reduce(0, +) / n * 1000 }
    let bytes = frames.map(\.obu.count).reduce(0, +)
    print(String(format: "  hybrid     %.1f fps (%.1f ms a frame) · %@ a frame · PSNR-Y %.2f · all %d decoded exactly",
                 n / seconds, seconds / n * 1000, formatBytes(bytes / frames.count), psnr / n, frames.count))
    if c444 {
        // (the key frame's, and the inter frames' mean: a closed loop that read the wrong chroma
        // would decode exactly and score low)
        print(String(format: "             4:4:4: PSNR-U %.2f · PSNR-V %.2f (mean); the first key frame's PSNR-Y/U/V %.2f / %.2f / %.2f",
                     psnrUV.0 / n, psnrUV.1 / n, keyPSNR.0, keyPSNR.1, keyPSNR.2))
    }
    if opts.has("frame-bytes") {
        // each frame's size against what it coded (the rate controller's model)
        let nsb = ((width + 63) / 64) * ((height + 63) / 64)
        for (i, f) in frames.enumerated() {
            let key = f.params.frame_type != UInt8(AV1G_FRAME_INTER)
            print("fbytes \(i) \(f.obu.count) \(f.timing.qindex) \(key ? 1 : 0) \(f.timing.fast ? 1 : 0) \(key ? nsb : Int((1 - f.timing.copied) * Double(nsb) + 0.5)) \(nsb)")
        }
    }
    if !pushLatencies.isEmpty {
        let s = pushLatencies.sorted()
        func at(_ q: Double) -> Double { s[min(s.count - 1, Int(Double(s.count) * q))] * 1000 }
        print(String(format: "             --push %@: submit to frame p50 %.1f ms · p95 %.1f ms · max %.1f ms · first %.1f ms",
                     opts.string("push") ?? "", at(0.5), at(0.95), s.last! * 1000, pushLatencies[0] * 1000))
    }
    if let rgb { print(rgb.summary(stream.map { "hybrid at \(width)×\(height) shown at \($0.width)×\($0.height)" } ?? "hybrid")) }
    if let rgb, opts.has("per-frame") { rgb.printFrames("hybrid", bytes: frames.map(\.obu.count)) }
    if let rgb, opts.has("frame-scores") {
        let scores = (try? rgb.ssimulacra2Scores()) ?? []
        for (i, f) in frames.enumerated() where i < rgb.psnrs.count {
            let k = rgb.ssimu2Every > 0 && i % rgb.ssimu2Every == 0 ? i / rgb.ssimu2Every : -1
            print(String(format: "fscore %d %d %d %d %.4f %.5f %@ %.2f %.2f %.2f", i, f.obu.count, f.timing.qindex, f.timing.fast ? 1 : 0, rgb.psnrs[i],
                         rgb.ssims[i], k >= 0 && k < scores.count ? String(format: "%.3f", scores[k]) : "-",
                         f.timing.closedLoop * 1000, f.timing.filtersGPU * 1000, f.timing.analysis * 1000))
        }
        for (u, x) in zip(upscalers.dropFirst(), rgb.extra) {
            for i in x.psnrs.indices { print(String(format: "fscore-up %@ %d %.4f %.5f", u.kind.rawValue, i, x.psnrs[i], x.ssims[i])) }
        }
    }
    if let rgb {
        for (u, x) in zip(upscalers.dropFirst(), rgb.extra) where !x.psnrs.isEmpty {
            print(String(format: "             upscaled %@: SSIM mean %.4f · PSNR mean %.2f dB", u.kind.rawValue,
                         x.ssims.reduce(0, +) / Double(x.ssims.count), x.psnrs.filter(\.isFinite).reduce(0, +) / Double(x.psnrs.count)))
        }
    }
    if encoder.keyFrameQindex(qindex) != qindex {
        print("             key frame at qindex \(encoder.keyFrameQindex(qindex)), inter frames at \(qindex)")
    }
    if let path = opts.string("ivf") {
        try writeIVF(frames.map(\.obu), width: stream?.width ?? width, height: stream?.height ?? height, to: path)
        print("             stream written to \(path)")
    }
    if opts.has("digest") {
        var h: UInt64 = 0xcbf2_9ce4_8422_2325
        for f in frames { for b in f.obu { h = (h ^ UInt64(b)) &* 0x100_0000_01b3 } }
        print(String(format: "             stream digest %016llx (%d frames)", h, frames.count))
        // the same without the sequence header OBUs: a change to the header alone keeps this one
        var g: UInt64 = 0xcbf2_9ce4_8422_2325
        for f in frames { for b in withoutSequenceHeaders(f.obu) { g = (g ^ UInt64(b)) &* 0x100_0000_01b3 } }
        print(String(format: "             frames digest %016llx (without sequence headers)", g))
    }
    // the trace's own timing: frames arrive when the screen changes, at most ~60 a second
    if thens.isEmpty, let first = stamps.first, let last = stamps.last, last > first, stamps.count > 1 {
        let span = Double(last - first) / 1e6 * Double(stamps.count) / Double(stamps.count - 1)
        print(String(format: "             the trace's timing: %d frames over %.2f s · %.1f Mbit/s",
                     stamps.count, span, Double(bytes) * 8 / span / 1e6))
    }
    if !opts.has("no-intrabc") {
        // the key frames: the first of a stream, or every picture
        let keys = inter ? Array(frames.prefix(1)) : frames
        let copied = keys.map { $0.timing.intraCopied }
        print(String(format: "             intra block copy: %d of %d key frames copy, %.1f %% of their pictures on average",
                     copied.filter { $0 > 0 }.count, keys.count, copied.reduce(0, +) / Double(max(1, keys.count)) * 100))
    }
    print(String(format: "             per frame: GPU analysis %.1f · CPU chroma %.1f · closed loop %.1f · filters %.1f (GPU %.1f) · writer %.1f (ms) · kept: analysis %.0f %%, tiles %.0f %% · filtered %.0f %%",
                 mean { $0.analysis }, mean { $0.chroma }, mean { $0.closedLoop }, mean { $0.filters }, mean { $0.filtersGPU },
                 mean { $0.writer },
                 mean { $0.kept } / 10, mean { $0.keptTiles } / 10, mean { $0.filtered } / 10))
    if opts.has("palette") {
        let after = encoder.paletteStats
        let d = zip(after, paletteBefore + [Double](repeating: 0, count: max(0, after.count - paletteBefore.count))).map { $0 - $1 }
        if d.count >= 10, d[0] > 0 {
            var line = String(format: "             palette: %.0f of %.0f eligible intra blocks (%.0f tried) · %.1f %% of their area · %.1f %% of the picture · deciding %.2f ms a picture",
                              d[3], d[1], d[2], d[5] / max(1, d[4]) * 100, d[5] / d[0] / Double(width * height) * 100, d[6] / d[0] * 1000)
            if d[7] > 0 {
                line += String(format: " · palette blocks' bits %.1f %% of all, %.1f %% of intra blocks'", d[9] / d[7] * 100, d[9] / max(1, d[8]) * 100)
            }
            print(line)
        }
    }

    if inter, frames.count > 1 {
        let rest = frames.dropFirst()
        let m = Double(rest.count)
        func avg(_ f: (AV1HybridEncoder.Timing) -> Double) -> Double { rest.map { f($0.timing) }.reduce(0, +) / m }
        let steady = outputAt.count == frames.count && frames.count > 1
            ? String(format: " · %.1f inter frames a second", Double(frames.count - 1) / (outputAt[frames.count - 1] - outputAt[0])) : ""
        print(String(format: "             key frame %@ · inter frames %@ on average%@ · copied %.1f %% of 64x64s (%.1f %% at a shift, %.1f %% from GOLDEN_FRAME) · deciding them %.2f ms · motion-searched blocks %.1f %% of the picture",
                     formatBytes(frames[0].obu.count), formatBytes(rest.map(\.obu.count).reduce(0, +) / rest.count), steady,
                     avg { $0.copied } * 100, avg { $0.shifted } * 100, avg { $0.copiedGolden } * 100, avg { $0.motion } * 1000,
                     avg { $0.searched } * 100))
        let sources = encoder.sourcesCopied
        print("             padded sources: \(sources.inPlace) updated in place, \(sources.whole) copied whole")
        if encoder.newPictureEffort != nil {
            let fast = frames.indices.filter { frames[$0].timing.fast }
            print("             fast pictures: \(fast.count) of \(rest.count) inter frames (\(fast.map { "\($0)@\(frames[$0].timing.qindex)\(frames[$0].timing.searchedMotion ? "" : "m")" }.joined(separator: " ")))")
            print("             shift candidates (-: no search): \(rest.map { $0.timing.shiftCandidates < 0 ? "-" : String($0.timing.shiftCandidates) }.joined(separator: " "))")
        }
        if encoder.motionSkip != nil || opts.has("motion-shares") {
            // which frames searched, what each found (of what it coded), and their GPU analysis
            let searched = rest.filter { $0.timing.searchedMotion }, skipped = rest.filter { !$0.timing.searchedMotion }
            func gpu(_ fs: [AV1HybridEncoder.Frame]) -> String {
                fs.isEmpty ? "-" : String(format: "%.1f", fs.map(\.timing.analysis).reduce(0, +) / Double(fs.count) * 1000)
            }
            let shares = rest.map { $0.timing.searchedMotion ? ($0.timing.motionFound < 0 ? "?" : String(format: "%.0f", $0.timing.motionFound * 100)) : "-" }
            print("             motion search: \(skipped.count) of \(rest.count) inter frames skipped it · GPU analysis \(gpu(searched)) ms searched, \(gpu(skipped)) skipped · found (% of coded; -: skipped) \(shares.joined(separator: " "))")
        }
        // GOLDEN_FRAME: how often each long-term picture was chosen, by its rank by use and by AV1 slot
        if !opts.has("no-golden") {
            var ranks = [Int](repeating: 0, count: 8), slots = [Int](repeating: 0, count: 8)
            for f in rest where f.timing.goldenSlot >= 0 {
                ranks[max(0, min(7, f.timing.goldenRank))] += 1
                slots[f.timing.goldenSlot] += 1
            }
            print("             GOLDEN_FRAME (\(encoder.longTermReferences) long-term) in \(slots.reduce(0, +)) of \(rest.count) inter frames · by rank of use \(ranks.prefix(encoder.longTermReferences).map(String.init).joined(separator: " ")) · by slot \(slots.map(String.init).joined(separator: " "))")
        }
    }

    if opts.has("profile") {
        // an inter frame: its copies aren't analyzed, so the analysis of the rest is kept on
        encoder.reusesAnalysis = inter
        encoder.profilesStages = true
        // isolated dispatches run at whatever clock the GPU is at, so take each stage's best of 10
        var st = AV1MetalEncoder.StageTimes()
        // (with --motion-skip, the last picture as the stream coded it: searched or not)
        let lastSearched = !inter || frames.count < 2 || frames[frames.count - 1].timing.searchedMotion
        let searches = encoder.searchesMotion
        encoder.searchesMotion = searches && lastSearched
        defer { encoder.searchesMotion = searches }
        for run in 0..<10 {
            if inter, pictures.count > 1 {
                let k = min(pictures.count, opts.int("profile-pictures", 2))
                try encoder.encode(count: k, qindex: qindex, picture: { picture(pictures.count - k + $0) }, output: { _, _ in })
            } else {
                _ = try encoder.encode(picture(pictures.count - 1), qindex: qindex)
            }
            let s = encoder.lastStages
            if run == 0 { st = s; continue }
            st.motionSearch = min(st.motionSearch, s.motionSearch)
            st.interSearch = min(st.interSearch, s.interSearch)
            st.analysis = min(st.analysis, s.analysis)
            st.partition = min(st.partition, s.partition)
            st.leaves = min(st.leaves, s.leaves)
            st.mlPrune = min(st.mlPrune, s.mlPrune)
            st.shapes.merge(s.shapes, uniquingKeysWith: min)
        }
        let names = ["4x4", "4x8", "8x4", "8x8", "8x16", "16x8", "16x16", "16x32", "32x16", "32x32", "32x64", "64x32",
                     "64x64", "", "", "", "4x16", "16x4", "8x32", "32x8", "16x64", "64x16"]
        let shapes = st.shapes.sorted { $0.key < $1.key }.map { String(format: "%@ %.2f", names[$0.key], $0.value * 1000) }
        let motion = inter ? String(format: "motion search %.2f · inter candidates %.2f%@ · ", st.motionSearch * 1000, st.interSearch * 1000,
                                    lastSearched ? "" : " (skipped)") : ""
        print(String(format: "  GPU, stage by stage (ms): %@analysis %.1f [%@] · partition %.1f · leaves %.2f%@",
                     motion, st.analysis * 1000, shapes.joined(separator: " · "), st.partition * 1000, st.leaves * 1000,
                     st.mlPrune > 0 ? String(format: " · learned pruning %.2f", st.mlPrune * 1000) : ""))
        print("             analysis's 16x16, 32x32 and 64x64 forward DCTs: \(encoder.analysisUsesMatrixUnits ? "matrix units (checked exact on this GPU)" : "fma passes")")
        encoder.profilesStages = false
        encoder.reusesAnalysis = !opts.has("no-reuse")
    }

    if let path = opts.string("gpu-capture") {
        let url = URL(fileURLWithPath: path)
        try? FileManager.default.removeItem(at: url)
        let capture = MTLCaptureManager.shared()
        guard capture.supportsDestination(.gpuTraceDocument) else { throw BenchError("--gpu-capture: run with MTL_CAPTURE_ENABLED=1") }
        let descriptor = MTLCaptureDescriptor()
        descriptor.captureObject = device
        descriptor.destination = .gpuTraceDocument
        descriptor.outputURL = url
        // the stream before it first (not captured: a key frame, then --profile-pictures' inter
        // frames), then the last picture alone, as the stream codes it
        if inter, pictures.count > 1 {
            var started = false
            let k = min(pictures.count, opts.int("profile-pictures", 2))
            try encoder.encode(count: k, qindex: qindex, picture: { i in
                if i == k - 1 { try capture.startCapture(with: descriptor); started = true }
                return picture(pictures.count - k + i)
            }, output: { _, _ in })
            if started { capture.stopCapture() }
        } else {
            encoder.reusesAnalysis = false  // the run's analysis of this picture would be kept
            try capture.startCapture(with: descriptor)
            _ = try encoder.encode(picture(pictures.count - 1), qindex: qindex)
            capture.stopCapture()
            encoder.reusesAnalysis = !opts.has("no-reuse")
        }
        print("  GPU capture: \(url.path)")
    }

    if opts.has("aom-speed") {
        let speed = opts.int("aom-speed", 9), threads = opts.int("aom-threads", 8), aomInter = opts.has("aom-inter")
        var options = glassact_aom_enc_options(speed: Int32(speed), vbr: 1)
        guard let enc = glassact_aom_enc_create_with(Int32(width), Int32(height), Int32(threads), 200_000, &options)
        else { throw BenchError("libaom: no encoder") }
        defer { glassact_aom_enc_destroy(enc) }
        _ = glassact_aom_enc_set_max_quantizer(enc, Int32(q))
        _ = glassact_aom_enc_set_min_quantizer(enc, Int32(q))
        var total = 0, aomPSNR = 0.0, streams: [[UInt8]] = [], keySeconds = 0.0
        let a0 = CACurrentMediaTime()
        for (i, p) in pictures.enumerated() {
            let forceKey: Int32 = aomInter && i > 0 ? 0 : 1
            let rc = p.withFrame { f in withUnsafePointer(to: f) { glassact_aom_enc_encode(enc, $0, Int64(i) * 16_667, 16_667, forceKey) } }
            guard rc == 0 else { throw BenchError("libaom: \(String(cString: glassact_aom_enc_error(enc)))") }
            var size = 0, key: Int32 = 0, stream: [UInt8] = []
            while let pk = glassact_aom_enc_next_packet(enc, &size, &key) { stream += UnsafeBufferPointer(start: pk, count: size) }
            streams.append(stream)
            total += stream.count
            if i == 0 { keySeconds = CACurrentMediaTime() - a0 }
        }
        let aomSeconds = CACurrentMediaTime() - a0
        var header = [UInt8](repeating: 0, count: 256)
        let headerSize = Int(glassact_aom_enc_sequence_header(enc, &header, header.count))
        guard let aomDecoder = glassact_aom_dec_create(4) else { throw BenchError("libaom: no decoder") }
        defer { glassact_aom_dec_destroy(aomDecoder) }
        let aomRGB = scoreRGB ? try RGBScorer(trace: traceName, mix: mixTraces(opts), then: thens, firstCount: pictures.count - thens.map(\.frames).reduce(0, +), skip: skip, step: every, width: width, height: height,
                                              ssimulacra2Every: opts.has("ssimulacra2-every") ? opts.int("ssimulacra2-every", 1) : nil,
                                              fullRange: fullRange) : nil
        for (i, s) in streams.enumerated() {
            let full = headerSize > 0 && (!aomInter || i == 0) ? Array(header.prefix(headerSize)) + s : s
            let decoded = aomInter ? try YUV420.decode(full, width: width, height: height, with: aomDecoder)
                                   : try YUV420.decode(full, width: width, height: height)
            aomPSNR += decoded.psnrY(pictures[i])
            try aomRGB?.add(decoded)
            if let dir = opts.string("dump-sse") { try writeSSE(decoded, pictures[i], to: "\(dir)/a\(String(format: "%03d", i)).sse") }
        }
        print(String(format: "  libaom s%d  %.1f fps (%.1f ms a frame, %d threads) · %@ a frame · PSNR-Y %.2f (%@)",
                     speed, n / aomSeconds, aomSeconds / n * 1000, threads, formatBytes(total / pictures.count), aomPSNR / n,
                     aomInter ? "inter frames" : "key frames"))
        if let aomRGB { print(aomRGB.summary("libaom")) }
        if let aomRGB, opts.has("per-frame") { aomRGB.printFrames("libaom", bytes: streams.map(\.count)) }
        if aomInter, streams.count > 1, let first = stamps.first, let last = stamps.last, last > first {
            let span = Double(last - first) / 1e6 * Double(stamps.count) / Double(stamps.count - 1)
            print(String(format: "             key frame %@ · inter frames %@ on average · %.1f inter frames a second · %.2f Mbit/s at the trace's timing",
                         formatBytes(streams[0].count), formatBytes(streams.dropFirst().map(\.count).reduce(0, +) / (streams.count - 1)),
                         Double(streams.count - 1) / (aomSeconds - keySeconds), Double(total) * 8 / span / 1e6))
        }
    }
}

/// `--dump-sse`: the decoded picture's squared error against the source by 4x4, plane by plane
/// (UInt32, rows of ceil(w/4) for each plane's own width).
func writeSSE(_ decoded: YUV420, _ source: YUV420, to path: String) throws {
    var out: [UInt32] = []
    for p in 0..<3 {
        let (w, h) = p == 0 ? (decoded.width, decoded.height) : (decoded.chromaWidth, decoded.chromaHeight)
        let (cols, rows) = ((w + 3) / 4, (h + 3) / 4)
        var map = [UInt32](repeating: 0, count: cols * rows)
        decoded.planes[p].withUnsafeBufferPointer { d in
            source.planes[p].withUnsafeBufferPointer { s in
                for y in 0..<h {
                    for x in 0..<w {
                        let e = Int(d[y * w + x]) - Int(s[y * w + x])
                        map[(y / 4) * cols + x / 4] &+= UInt32(e * e)
                    }
                }
            }
        }
        out += map
    }
    try out.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
}

/// `--dump-sse`: each 64x64's luma statistics (Float32 ×3, raster order): variance, distinct
/// values, and the share of samples with a horizontal or vertical step over 32.
func write64Stats(_ source: YUV420, to path: String) throws {
    let (w, h) = (source.width, source.height)
    let (cols, rows) = ((w + 63) / 64, (h + 63) / 64)
    var out = [Float](repeating: 0, count: cols * rows * 3)
    source.planes[0].withUnsafeBufferPointer { y in
        for sb in 0..<(cols * rows) {
            let (x0, y0) = ((sb % cols) * 64, (sb / cols) * 64)
            var seen = [Bool](repeating: false, count: 256)
            var distinct = 0, edges = 0, n = 0, sum = 0, sum2 = 0
            for r in y0..<min(y0 + 64, h) {
                for c in x0..<min(x0 + 64, w) {
                    let v = Int(y[r * w + c])
                    if !seen[v] { seen[v] = true; distinct += 1 }
                    if (c + 1 < w && abs(v - Int(y[r * w + c + 1])) > 32) || (r + 1 < h && abs(v - Int(y[(r + 1) * w + c])) > 32) { edges += 1 }
                    sum += v; sum2 += v * v; n += 1
                }
            }
            let mean = Double(sum) / Double(n)
            out[sb * 3] = Float(Double(sum2) / Double(n) - mean * mean)
            out[sb * 3 + 1] = Float(distinct)
            out[sb * 3 + 2] = Float(edges) / Float(n)
        }
    }
    try out.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: path)) }
}

/// `--then`'s traces: path, frames and skip each.
func thenTraces(_ opts: Options, frames: Int, skip: Int) throws -> [(path: String, frames: Int, skip: Int)] {
    guard let v = opts.string("then") else { return [] }
    return try v.split(separator: ",").map { item in
        let parts = item.split(separator: ":", omittingEmptySubsequences: false).map(String.init)
        guard (1...3).contains(parts.count), let n = parts.count > 1 ? Int(parts[1]) : frames, n >= 1,
              let s = parts.count > 2 ? Int(parts[2]) : skip, s >= 0
        else { throw BenchError("--then \(item): <trace.scap>[:<frames >= 1>[:<skip >= 0>]]") }
        return (parts[0], n, s)
    }
}

/// `--mix`'s traces (comma-separated).
func mixTraces(_ opts: Options) -> [String] {
    opts.string("mix").map { $0.split(separator: ",").map(String.init) } ?? []
}

/// `--score-rgb`: decoded pictures scored as vquality scores HEVC (lumaQuality: BT.601 luma of BGRA,
/// SSIM on 8x8 blocks and PSNR), against the trace's frames resampled to the canvas as av1seq
/// resamples them before converting to 4:2:0. Reads the trace a second time, in step.
/// A trace frame, read in an autorelease pool of its own: FileHandle's reads return autoreleased
/// buffers, which a command-line loop otherwise keeps until it ends (each frame's compressed bytes,
/// tens of MB a frame of new content at 5K: --skip and --step read many).
func pooledRead(_ r: ScapReader, _ rects: inout [DirtyRect], into f: UnsafeMutableRawBufferPointer) throws -> ScapFrameMeta? {
    try autoreleasepool { try r.readFrame(rects: &rects, into: f) }
}

final class RGBScorer {
    let reader: ScapReader
    /// `--mix`: the traces whose pictures come in turn after each of the trace's, and their frames
    let mix: [ScapReader], mixFull: [UnsafeMutableRawBufferPointer]
    /// `--then`: the traces whose pictures follow the first `firstCount` frames, in order, their
    /// frames each, and their own frames' buffers
    let then: [(reader: ScapReader, frames: Int, full: UnsafeMutableRawBufferPointer)]
    let firstCount: Int
    private var thenRead: [Int]
    /// `--ssimulacra2-every`: its scorer and period, and the pairs added
    let ssimu2: SSIMULACRA2Scorer?, ssimu2Every: Int
    var ssimu2Count = 0
    let width: Int, height: Int
    /// Reduced frames: the size they're coded at, scaled up to width × height to be scored.
    let coded: (width: Int, height: Int)?
    let full: UnsafeMutableRawBufferPointer, reference: UnsafeMutableRawBufferPointer, shown: UnsafeMutableRawBufferPointer
    let small: UnsafeMutableRawBufferPointer
    var rects: [DirtyRect] = []
    var ssim = 0.0, psnr = 0.0, frames = 0
    /// Each frame's PSNR (`--per-frame`), and the SSIMULACRA2 scores (scored once: the scorer's
    /// files go when it has)
    var psnrs: [Double] = []
    /// `--frame-scores`: each frame's SSIM
    var ssims: [Double] = []
    /// `--upscale`: the scalers of reduced frames (none: `resample`); the first's picture is the
    /// one scored as usual, each other's scored by PSNR and SSIM into `extra`
    var upscalers: [Upscaler] = [] {
        didSet {
            extra = upscalers.dropFirst().map { _ in (psnrs: [], ssims: []) }
            if upscalers.count > 1, other == nil { other = .allocate(byteCount: width * height * 4, alignment: 64) }
        }
    }
    var extra: [(psnrs: [Double], ssims: [Double])] = []
    private var other: UnsafeMutableRawBufferPointer?
    /// `--save-png`: where each frame's reference and shown picture go, the shown's name, and
    /// which frames (nil: all)
    var savePNG: (dir: String, tag: String, frames: Set<Int>?)?
    private var ssimu2Scores: [Double]?
    /// `--step`: the trace's frames apart (its pictures read so far)
    let step: Int
    var read = 0

    init(trace: String, mix mixTraces: [String] = [], then thens: [(path: String, frames: Int, skip: Int)] = [], firstCount: Int = .max,
         skip: Int, step: Int = 1, width: Int, height: Int,
         coded: (width: Int, height: Int)? = nil, ssimulacra2Every: Int? = nil, fullRange: Bool = false) throws {
        self.fullRange = fullRange
        reader = try openTrace(trace)
        mix = try mixTraces.map { try ScapReader(url: URL(fileURLWithPath: $0)) }
        mixFull = mix.map { .allocate(byteCount: $0.header.width * $0.header.height * 4, alignment: 64) }
        then = try thens.map { t in
            let r = try openTrace(t.path)
            return (r, t.frames, .allocate(byteCount: r.header.width * r.header.height * 4, alignment: 64))
        }
        thenRead = [Int](repeating: 0, count: thens.count)
        self.firstCount = thens.isEmpty ? .max : firstCount
        ssimu2 = try ssimulacra2Every.flatMap { _ in try SSIMULACRA2Scorer.make(setting: nil) }
        ssimu2Every = ssimulacra2Every ?? 0
        if ssimulacra2Every != nil, ssimu2 == nil { throw BenchError("--ssimulacra2-every: no ssimulacra2 on PATH") }
        self.width = width
        self.height = height
        self.coded = coded
        self.step = step
        full = .allocate(byteCount: reader.header.width * reader.header.height * 4, alignment: 64)
        reference = .allocate(byteCount: width * height * 4, alignment: 64)
        shown = .allocate(byteCount: width * height * 4, alignment: 64)
        small = .allocate(byteCount: coded.map { $0.width * $0.height * 4 } ?? 0, alignment: 64)
        for _ in 0..<skip { _ = try pooledRead(reader, &rects, into: full) }
        for (m, f) in zip(mix, mixFull) { for _ in 0..<skip { _ = try pooledRead(m, &rects, into: f) } }
        for (t, s) in zip(then, thens) { for _ in 0..<s.skip { _ = try pooledRead(t.reader, &rects, into: t.full) } }
    }

    deinit {
        full.deallocate()
        mixFull.forEach { $0.deallocate() }
        then.forEach { $0.full.deallocate() }
        reference.deallocate()
        shown.deallocate()
        small.deallocate()
        other?.deallocate()
    }

    /// `addShown`'s, with `--colour video`: av1seq then codes BT.709 video-range planes in streams
    /// that signal full range (the Host's I420Converter's), so a Viewer's decoder shows them as
    /// full range. The reference is
    /// then the trace frame as it would show the same planes uncoded and unscaled: to av1seq's
    /// 4:2:0 and back as full range.
    var referenceAsShown = false
    /// The pictures' range (av1seq's --colour): decoded planes go to BGRA as it says.
    let fullRange: Bool

    /// A picture already in BGRA at width × height (rows width × 4 bytes: what a Viewer's decoder
    /// shows), scored as `add` scores a decoded one.
    func addShown(_ pixels: UnsafeRawBufferPointer) throws {
        guard pixels.count >= width * height * 4 else { throw BenchError("--score-rgb: a picture smaller than the stream") }
        try nextReference()
        shown.baseAddress!.copyMemory(from: pixels.baseAddress!, byteCount: width * height * 4)
        try score(extraFrom: nil)
    }

    func add(_ decoded: YUV420) throws {
        try nextReference()
        if let coded {
            try decoded.bgra(into: small, fullRange: fullRange)
            if let upscaler = upscalers.first {
                try upscaler.scale(small, coded.width, coded.height, into: shown, width, height)
            } else {
                resample(small, coded.width, coded.height, into: shown, width, height)
            }
        } else {
            try decoded.bgra(into: shown, fullRange: fullRange)
        }
        try score(extraFrom: coded)
    }

    /// The next trace frame, resampled into `reference`.
    private func nextReference() throws {
        let r: ScapReader, f: UnsafeMutableRawBufferPointer
        if frames >= firstCount {
            // --then: the segment this frame is in
            var at = frames - firstCount, t = 0
            while t < then.count, at >= then[t].frames { at -= then[t].frames; t += 1 }
            guard t < then.count else { throw BenchError("--score-rgb: more frames than --then's") }
            (r, f) = (then[t].reader, then[t].full)
            if thenRead[t] > 0 { for _ in 1..<step { _ = try pooledRead(r, &rects, into: f) } }
            thenRead[t] += 1
        } else {
            let k = frames % (mix.count + 1)
            (r, f) = k == 0 ? (reader, full) : (mix[k - 1], mixFull[k - 1])
            if k == 0 {
                if read > 0 { for _ in 1..<step { _ = try pooledRead(r, &rects, into: f) } }
                read += 1
            }
        }
        guard try pooledRead(r, &rects, into: f) != nil else { throw BenchError("--score-rgb: the trace ended early") }
        resample(f, r.header.width, r.header.height, into: reference, width, height)
        if referenceAsShown {
            try YUV420(bgra: reference, width: width, height: height).bgra(into: reference, fullRange: true)
        }
    }

    /// `shown` against `reference`; with several --upscale scalers (`coded`: the reduced size), each
    /// other's too.
    private func score(extraFrom coded: (width: Int, height: Int)?) throws {
        let (s, p) = lumaQuality(UnsafeRawBufferPointer(reference), UnsafeRawBufferPointer(shown), width, height)
        if let ssimu2, frames % ssimu2Every == 0 {
            _ = try ssimu2.add(reference: reference, distorted: shown, width: width, height: height)
            ssimu2Count += 1
        }
        ssim += s
        if p.isFinite { psnr += p }
        psnrs.append(p)
        ssims.append(s)
        let saves = savePNG.map { $0.frames?.contains(frames) ?? true } ?? false
        if let savePNG, saves {
            try writePNG(reference, width, height, to: URL(fileURLWithPath: "\(savePNG.dir)/ref\(frames).png"))
            let name = upscalers.count > 1 ? "\(savePNG.tag)-\(upscalers[0].kind.rawValue)" : savePNG.tag
            try writePNG(shown, width, height, to: URL(fileURLWithPath: "\(savePNG.dir)/\(name)\(frames).png"))
        }
        if let coded, let other {
            for (k, u) in upscalers.dropFirst().enumerated() {
                try u.scale(small, coded.width, coded.height, into: other, width, height)
                let (s2, p2) = lumaQuality(UnsafeRawBufferPointer(reference), UnsafeRawBufferPointer(other), width, height)
                extra[k].psnrs.append(p2)
                extra[k].ssims.append(s2)
                if let savePNG, saves {
                    try writePNG(other, width, height, to: URL(fileURLWithPath: "\(savePNG.dir)/\(savePNG.tag)-\(u.kind.rawValue)\(frames).png"))
                }
            }
        }
        frames += 1
    }

    func ssimulacra2Scores() throws -> [Double] {
        if let ssimu2Scores { return ssimu2Scores }
        let scores = try ssimu2?.scoreAll() ?? []
        ssimu2Scores = scores
        return scores
    }

    /// `--per-frame`: a line a frame, `frame <name> <i> <bytes> <psnr> <ssimulacra2 or ->`.
    func printFrames(_ name: String, bytes: [Int]) {
        let scores = (try? ssimulacra2Scores()) ?? []
        for (i, p) in psnrs.enumerated() {
            let k = ssimu2Every > 0 && i % ssimu2Every == 0 ? i / ssimu2Every : -1
            let s = k >= 0 && k < scores.count ? String(format: "%.3f", scores[k]) : "-"
            print(String(format: "frame %@ %d %d %.4f %@", name, i, i < bytes.count ? bytes[i] : 0, p, s))
        }
    }

    func summary(_ name: String) -> String {
        var line = String(format: "             %@, scored as vquality: SSIM mean %.4f · PSNR mean %.2f dB", name,
                          ssim / Double(max(1, frames)), psnr / Double(max(1, frames)))
        if ssimu2 != nil, let scores = try? ssimulacra2Scores(), !scores.isEmpty {
            line += String(format: " · SSIMULACRA2 mean %.2f, min %.2f (%d frames)", scores.reduce(0, +) / Double(scores.count),
                           scores.min() ?? 0, scores.count)
        }
        return line
    }
}

/// `--ivf`: frames (temporal units) in an IVF file, as dav1d, aomdec and ffmpeg read them.
func writeIVF(_ frames: [[UInt8]], width: Int, height: Int, to path: String) throws {
    var v: [UInt8] = Array("DKIF".utf8)
    func le(_ x: UInt64, _ n: Int) { for i in 0..<n { v.append(UInt8(truncatingIfNeeded: x >> (8 * i))) } }
    le(0, 2); le(32, 2); v += Array("AV01".utf8)
    le(UInt64(width), 2); le(UInt64(height), 2); le(60, 4); le(1, 4); le(UInt64(frames.count), 4); le(0, 4)
    for (k, f) in frames.enumerated() {
        le(UInt64(f.count), 4); le(UInt64(k), 8)
        v += f
    }
    try Data(v).write(to: URL(fileURLWithPath: path))
}

/// `--dump-partition`: for each picture, `<dir>/pNNN.bin`, the learned pruning's training data
/// (rust/av1/examples/prune_train.rs reads it): "GAML", version 2, then tagged sections: PICT
/// (size, qindex, luma), CHRO (chroma), LEAF (the full search's leaves, with the GPU's chroma
/// decisions), NODE (the DP's node costs), MODE (each analyzed block's best luma candidate).
func dumpPartitions(_ pictures: [YUV420], width: Int, height: Int, qindex: Int, preset: AV1MetalEncoder.Preset,
                    device: any MTLDevice, to dir: String) throws {
    try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
    let metal = try AV1MetalEncoder(device: device)
    metal.preset = preset
    metal.decidesLeaves = true
    metal.busyBlockPrune = 0
    metal.searchesAngleDeltas = false
    metal.tiling = (2, 0)
    metal.dumpsTrainingData = true
    for (i, p) in pictures.enumerated() {
        let part = try metal.partition(y: p.planes[0], u: p.planes[1], v: p.planes[2], width: width, height: height, qindex: qindex)
        // "GAML", version 2, then tagged sections (4-byte tag, UInt32 length, payload); readers
        // skip tags they don't know, so a new model's data is a new section
        var data = Data("GAML".utf8)
        func u32(_ v: Int, into d: inout Data) { withUnsafeBytes(of: UInt32(v)) { d.append(contentsOf: $0) } }
        u32(2, into: &data)
        func section(_ tag: String, _ body: (inout Data) -> Void) {
            var payload = Data()
            body(&payload)
            data.append(contentsOf: Data(tag.utf8))
            u32(payload.count, into: &data)
            data.append(payload)
        }
        section("PICT") { d in  // width, height, qindex, the luma plane
            for v in [width, height, qindex] { u32(v, into: &d) }
            d.append(contentsOf: p.planes[0].prefix(width * height))
        }
        section("CHRO") { d in  // the U and V planes, ((width + 1) / 2) x ((height + 1) / 2) each
            let n = ((width + 1) / 2) * ((height + 1) / 2)
            d.append(contentsOf: p.planes[1].prefix(n))
            d.append(contentsOf: p.planes[2].prefix(n))
        }
        section("LEAF") { d in part.blocks.withUnsafeBytes { d.append(contentsOf: $0) } }  // av1g_block records
        section("NODE") { d in part.nodeCosts.withUnsafeBytes { d.append(contentsOf: $0) } }  // GP_DP_DEBUG floats per SB
        section("MODE") { d in  // per shape: bsize, columns, rows, each block's best candidate
            for m in part.blockModes {
                for v in [m.shape, m.columns, m.rows] { u32(v, into: &d) }
                d.append(contentsOf: m.modes)
            }
        }
        try data.write(to: URL(fileURLWithPath: dir).appendingPathComponent(String(format: "p%03d.bin", i)))
    }
    print("av1seq: \(pictures.count) partitions written to \(dir)")
}

/// `--dq`: a per-64x64 qindex map from the picture's luma (AV1HybridEncoder.sbQindex).
func deltaQMap(kind: String, amount: Int) -> @Sendable (AV1HybridEncoder.Picture, Int) -> [UInt8]? {
    { p, qindex in
        let (cols, rows) = ((p.width + 63) / 64, (p.height + 63) / 64)
        var map = [UInt8](repeating: UInt8(qindex), count: cols * rows)
        var rng: UInt64 = 0x9E37_79B9_7F4A_7C15 &* UInt64(qindex + 1)
        for sb in 0..<map.count {
            var offset = 0
            if kind == "random" {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17
                offset = Int(rng % UInt64(2 * amount + 1)) - amount
            } else {
                // few distinct values and strong edges: text or UI; many distinct values: a photo
                let (x0, y0) = ((sb % cols) * 64, (sb / cols) * 64)
                var seen = [Bool](repeating: false, count: 256)
                var distinct = 0, edges = 0, n = 0
                for y in y0..<min(y0 + 64, p.height) {
                    for x in x0..<min(x0 + 64, p.width) {
                        let v = Int(p.y[y * p.width + x])
                        if !seen[v] { seen[v] = true; distinct += 1 }
                        if x + 1 < p.width, abs(v - Int(p.y[y * p.width + x + 1])) > 48 { edges += 1 }
                        n += 1
                    }
                }
                if distinct > 1, distinct <= 64, edges * 50 >= n { offset = -amount }
                else if distinct > 160 { offset = amount }
            }
            map[sb] = UInt8(clamping: max(1, min(255, qindex + offset)))
        }
        return map
    }
}

/// `--push`: the pictures through the hybrid's stream API, as `mode` submits them; the frames in
/// order and each picture's submit-to-frame time.
func pushStream(_ encoder: AV1HybridEncoder, count: Int, qindex: Int, mode: String, rate: Int? = nil, pending: Int = 2,
                timeUS: (Int) -> UInt64 = { UInt64($0) * 16_667 },
                picture: (Int) -> AV1HybridEncoder.Picture) throws -> ([AV1HybridEncoder.Frame], [Double]) {
    // --push-kbit: the live encoder's rate controller, decisions on the begin queue, sizes from the writer
    final class Rate: @unchecked Sendable {
        let lock = NSLock()
        var c: HybridRateController
        var inFlightMax = 0
        init(_ bits: Int) { c = HybridRateController(bitsPerSecond: bits) }
    }
    let rc = rate.map(Rate.init)
    final class Box: @unchecked Sendable {
        let lock = NSLock()
        let ready = DispatchSemaphore(value: 0)
        var frames: [AV1HybridEncoder.Frame] = []
        var at: [Double] = []
        var error: (any Error)?
    }
    let box = Box()
    var every: Double?
    switch mode {
    case "lone", "burst": break
    default:
        guard mode.hasPrefix("every="), let ms = Double(mode.dropFirst(6)), ms > 0 else {
            throw BenchError("--push: lone, burst or every=<ms>")
        }
        every = ms / 1000
    }
    encoder.startStream { _, result in
        let t = CACurrentMediaTime()
        box.lock.withLock {
            switch result {
            case let .success(f):
                box.frames.append(f)
                if let rc { rc.lock.withLock { rc.c.wrote(bytes: f.obu.count) } }
            case let .failure(e): box.error = box.error ?? e
            }
            box.at.append(t)
        }
        box.ready.signal()
    }
    var submittedAt: [Double] = []
    var outstanding = 0
    let t0 = CACurrentMediaTime()
    for i in 0..<count {
        if let every {
            let due = t0 + Double(i) * every
            let wait = due - CACurrentMediaTime()
            if wait > 0 { Thread.sleep(forTimeInterval: wait) }
            while outstanding >= pending { box.ready.wait(); outstanding -= 1 }
        }
        submittedAt.append(CACurrentMediaTime())
        if let rc {
            let t = timeUS(i)
            encoder.submit(picture(i), qindex: qindex) { info in
                rc.lock.withLock {
                    rc.inFlightMax = max(rc.inFlightMax, rc.c.inFlight.count)
                    return rc.c.decide(key: info.key, coded: info.coded, fast: info.fast, timeUS: t)
                }
            }
        } else {
            encoder.submit(picture(i), qindex: qindex)
        }
        outstanding += 1
        if mode == "lone" { box.ready.wait(); outstanding -= 1 }
    }
    while outstanding > 0 { box.ready.wait(); outstanding -= 1 }
    encoder.endStream()
    if let e = box.error { throw e }
    if let rc, let rate, count > 1 {
        let span = Double(timeUS(count - 1) &- timeUS(0)) / 1e6 * Double(count) / Double(count - 1)
        let bits = Double(box.frames.map(\.obu.count).reduce(0, +)) * 8
        let inter = box.frames.dropFirst().map(\.obu.count).reduce(0, +) * 8
        print(String(format: "             --push-kbit %d: %.2f Mbit/s over the trace's %.2f s (inter frames %.2f) against %.2f; decided with up to %d frames' sizes unknown; qindex %@",
                     rate / 1000, bits / span / 1e6, span, Double(inter) / span / 1e6, Double(rate) / 1e6, rc.inFlightMax,
                     box.frames.map { String($0.timing.qindex) }.joined(separator: " ")))
    }
    return (box.frames, zip(box.at, submittedAt).map { $0 - $1 })
}

/// A temporal unit's OBUs less its sequence headers (type 1): `--digest`'s frames digest.
func withoutSequenceHeaders(_ tu: [UInt8]) -> [UInt8] {
    var out: [UInt8] = []
    var i = 0
    while i < tu.count {
        let header = tu[i]
        // (every OBU the writer makes has obu_has_size_field)
        guard header & 0x02 != 0 else { return out + tu[i...] }
        var j = i + 1 + (header & 0x04 != 0 ? 1 : 0)
        var size = 0, shift = 0
        while j < tu.count {
            let b = tu[j]
            size |= Int(b & 0x7F) << shift
            j += 1
            if b & 0x80 == 0 { break }
            shift += 7
        }
        let end = min(tu.count, j + size)
        if (header >> 3) & 0x0F != 1 { out += tu[i..<end] }
        i = end
    }
    return out
}

/// `--changes`: per 64×64 of `p` (raster), 1 where any sample of any plane differs from `before`'s
/// (pictures of one size and format), as the Host's own frame comparison marks them.
func changeMap(_ p: YUV420, from before: YUV420) -> [UInt8] {
    let (cols, rows) = ((p.width + 63) / 64, (p.height + 63) / 64)
    var map = [UInt8](repeating: 0, count: cols * rows)
    for plane in 0..<3 {
        let (w, h) = plane == 0 ? (p.width, p.height) : (p.chromaWidth, p.chromaHeight)
        let side = plane == 0 || p.chroma444 ? 64 : 32
        p.planes[plane].withUnsafeBufferPointer { a in
            before.planes[plane].withUnsafeBufferPointer { b in
                for y in 0..<h {
                    for c in 0..<cols where map[(y / side) * cols + c] == 0 {
                        let x0 = c * side, n = min(side, w - x0)
                        if n > 0, memcmp(a.baseAddress! + y * w + x0, b.baseAddress! + y * w + x0, n) != 0 {
                            map[(y / side) * cols + c] = 1
                        }
                    }
                }
            }
        }
    }
    return map
}
