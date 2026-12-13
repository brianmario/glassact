// replay — feed a .scap trace through the host engine (§7 Replayer).
// Modes: encode-only (ReplayEncode.swift) and the full faulted host→viewer
// loop with the golden divergence check (ReplayLoop.swift).
import Compression
import GlassActCodec

/// Flags that only mean something in `--mode loop`.
private let loopOnlyFlags = ["drop", "dup", "reorder", "latency", "seed", "video", "golden", "av1-vbr", "av1-target-pct", "no-fresh-queue", "no-link-reports", "av1-qmax", "max-qp", "settle-s", "min-encoder-cap", "prefer-sharpness", "prefer-smoothness", "no-codec-upgrade",
                             "link-mbit", "link-buffer-ms", "hybrid-q", "hybrid-colour", "hybrid-key-ms", "hybrid-key-link-ms", "hybrid-min-qindex", "hybrid-fast-cdef", "no-key-complexity", "frames", "score-every", "present-frames",
                             "fault-decode", "fault-reset", "fault-dissolve", "check-pictures",
                             "no-check-pictures", "fault-reset-untold", "decoder", "chroma", "score-rgb-every",
                             "power-save", "power-save-idle-ms", "pause-at", "pause-s", "repeat", "capture-hz"]

let replayCommand = Command(
    name: "replay",
    summary: "replay a trace through the host engine (encode-only or full faulted loop)",
    flags: [
        .trace,
        .choice("mode", ["encode", "loop"], "encode-only or full loop (default encode)"),
        .int("drop", "<pct>", 0...100, "loop: datagram drop % (default 0)"),
        .int("dup", "<pct>", 0...100, "loop: datagram duplicate % (default 0)"),
        .int("reorder", "<pct>", 0...100, "loop: datagram reorder % (default 0)"),
        .span("latency", "<lo-hi>", "loop: one-way latency range in ms, e.g. 20-80 (default 0-0)"),
        .int("seed", "<n>", 0...Int.max, "loop: fault RNG seed (default 1)"),
        .int("link-mbit", "<n>", 1...10_000, "loop: a thin link — everything the host sends shares one n Mbit/s bottleneck (default none)"),
        .int("link-buffer-ms", "<n>", 1...60_000, "loop: the bottleneck's buffer, as time at its rate (default 2000, airline Wi-Fi depth)"),
        .span("power-save", "<lo-hi>", "loop: Wi-Fi power save on the Viewer's downlink — after --power-save-idle-ms with nothing arriving, the next packet waits lo-hi ms for the radio to wake (a jittery path with no bottleneck; the modeled RTT sees it)"),
        .int("power-save-idle-ms", "<n>", 1...10_000, "loop, --power-save: how long the radio stays awake after a packet (default 50)"),
        .int("pause-at", "<s>", 0...86_400, "loop: the Viewer's window hides at this second of the trace (PAUSE_HINT, §4.10), for --pause-s, then shows again"),
        .int("pause-s", "<n>", 1...86_400, "loop, --pause-at: how long the Viewer stays paused, virtual seconds (default 120)"),
        .int("repeat", "<n>", 1...100, "loop: play the trace n times over, end to end, as one longer session (default 1)"),
        .choice("video", ["mock", "vt", "av1", "hybrid", "av1-hevc", "hybrid-hevc"], "loop: video codec — pinned full-screen video, as the Host app runs it (default none; hybrid: the Metal/CPU hybrid AV1 encoder in libaom's place, research; hybrid-hevc: the shipping pair, Glass Act's AV1 with HEVC on a thin link)"),
        .int("hybrid-q", "<0-63>", 0...63, "loop experiment, --video hybrid: every frame at this quantizer (libaom's scale; qindex 4q), no rate control"),
        .string("hybrid-colour", "<c>", "loop experiment, --video hybrid: the BGRA → 4:2:0 conversion (bt709Full, the default: how VideoToolbox shows the encoder's streams; bt601Full, as its header says; bt601Video; bt709Video, libaom's)"),
        .int("hybrid-key-ms", "<ms>", 1...60_000, "loop experiment, --video hybrid: what a key frame may spend, as time at the aimed rate (default the controller's)"),
        .int("hybrid-key-link-ms", "<ms>", 1...60_000, "loop experiment, --video hybrid: what a key frame may spend as time at the link's cap (default the controller's)"),
        .int("hybrid-min-qindex", "<n>", 1...255, "loop experiment, --video hybrid: the rate controller's qindex floor (default the controller's)"),
        .bool("hybrid-fast-cdef", "loop experiment, --video hybrid: the encoder's fast (mostly-new) pictures keep CDEF (AV1HybridEncoder.NewPictureEffort.cdef)"),
        .bool("no-key-complexity", "loop experiment, --video hybrid: disable the per-picture key-frame complexity prior"),
        .int("frames", "<n>", 1...1_000_000, "loop: feed only the trace's first n frames"),
        .choice("capture-hz", ["60", "120"], "loop: retime the same input frames at a fixed Hz and negotiate that capture rate (default recorded timestamps)"),
        .string("fault-decode", "<n,…>", "loop, real codecs: the Viewer's nth frames (from 1, over the session) reach its decoder corrupted, which fails and is rebuilt (deterministic)"),
        .string("fault-reset", "<n,…>", "loop, real codecs: the video stream fails once the Host has sent n frames (what's in flight is lost; the Viewer hears at once, the Host 20 ms later)"),
        .string("fault-dissolve", "<n,…>", "loop, real codecs: the Host's region dissolves once it has sent n frames (it re-forms as the screen changes)"),
        .bool("no-check-pictures", "loop, --video hybrid: no picture check with --fault-* (the encoder as the product runs it, without its reconstruction)"),
        .bool("fault-reset-untold", "loop: with --fault-reset, the Host is never told (the Viewer's sync requests recover the region in place)"),
        .bool("check-pictures", "loop, --video hybrid: check every frame the Viewer shows against the encoder's reconstruction (on with any --fault-*)"),
        .choice("decoder", ["vt", "aom", "own"], "loop, --video hybrid: the Viewer's AV1 decoder — vt (VideoToolbox, hardware), aom (libaom) or own (Glass Act's own, GlassActAV1Decode); default vt where this Mac decodes AV1 in hardware, else aom. With own, the picture check compares its own planes"),
        .int("present-frames", "<n>", 3...240, "compare IOSurface and Metal on the first n delivered VT frames in loop mode"),
        .int("score-every", "<n>", 0...1000, "loop, real codecs: score every nth submitted video frame's decoded picture (PSNR, SSIM; default 4; 0: none)"),
        .string("chroma", "<420|444>", "loop, --video hybrid: the stream's chroma, 420 (default) or 444 (the High profile, BT.709 full range; --decoder own, the default then: VideoToolbox decodes no 4:4:4)"),
        .int("score-rgb-every", "<n>", 1...10_000, "loop, real codecs: also score every nth submitted frame as shown, in colour: RGB PSNR, and SSIMULACRA2 (the ssimulacra2 binary on PATH, after the run; its PNGs in $TMPDIR)"),
        .bool("golden", "loop: exit non-zero unless settled with a byte-identical canvas"),
        .bool("av1-vbr", "loop experiment, --video av1: libaom VBR instead of CBR"),
        .bool("no-fresh-queue", "loop: before 'Link estimate from the viewer': the video gate cuts on the smoothed RTT's queue alone"),
        .int("max-qp", "<n>", 1...51, "loop experiment, real codecs: the frame-QP ceiling (HEVC scale; AV1 maps it) in place of the default 34"),
        .int("settle-s", "<n>", 1...3600, "loop: virtual seconds to settle after the last frame before giving up (default 60)"),
        .int("min-encoder-cap", "<kbit>", 100...100_000, "loop experiment, real codecs: the encoder's bitrate cap never goes under this (the send gate still decides what goes)"),
        .bool("no-link-reports", "loop: before 'Link estimate from the viewer': no RECEIVED reports, no capacity ceiling"),
        .int("av1-qmax", "<0-63>", 0...63, "loop experiment, --video av1: libaom's quantizer ceiling (default: HEVC's frame-QP floor mapped, 42)"),
        .int("av1-target-pct", "<n>", 10...100, "loop experiment, --video av1/hybrid: fixed aim at n % of target and link cap (default: 40 for av1, adaptive 40–70 % for hybrid)"),
        .bool("prefer-sharpness", "loop: the Viewer prefers sharpness (QUALITY preference 1), as its Moving content setting sends it"),
        .bool("prefer-smoothness", "loop: the Viewer prefers smooth motion (QUALITY preference 2), as its Moving content setting sends it"),
        .bool("no-handoff", "loop experiment: video frames claim the whole region (no per-tile handoff)"),
        .bool("no-codec-upgrade", "loop experiment: a live region keeps its codec until it dissolves (before 26.11.3: no move up to AV1 once the link has room)"),
        .bool("timeline", "loop: print engine state once per virtual second (video coverage, handoffs, tiles, repaint debt)"),
        .int("handoff-ms", "<n>", 50...60_000, "loop experiment: how long a region tile must be still before it goes back to exact (default 1000)"),
        .int("limit-mbit", "<n>", 1...100_000, "cap the tile send rate at n Mbit/s (default: auto)"),
        .bool("encode-headroom", "measure real encode time so Auto is bounded by this machine's encode headroom"),
        .int("vp8l-effort", "<0-9>", 0...9, "VP8L lossless effort for tiles (default: tick-size policy)"),
        .int("keyframe-effort", "<0-9>", 0...9, "VP8L lossless effort for keyframe stripes (default 4)"),
        .bool("no-lzbitmap", "experiment: drop LZBITMAP from the encoder's best-of (Apple-only payload)"),
        .bool("lossy-tiles", "encode mode: advertise WireCaps.lossyTiles so churning tiles go lossy-first (#121)"),
        .bool("no-lossy-tiles", "experiment: disable lossy-first churning tiles when video is off (#121)"),
        .int("lossy-tile-q", "<0-100>", 0...100, "experiment: lossy VP8 quality for churning tiles (default 65)"),
        .choice("bitmap-codec", ["brotli", "zlib", "lzfse"], "experiment (encode mode only): this codec in LZBITMAP's slot"),
        .bool("count-allocs", "encode mode only: count heap allocations inside encodeTick (scroll vs other ticks)"),
    ],
    notes: """
      modes:
        encode  feed the host engine with instant ACKs; report bytes/frame and encode timings
        loop    host engine -> seeded faults -> viewer engine over virtual time; verify canvas
      --video: mock = deterministic rig codec; vt = hardware HEVC. Real codecs vary in
               bytes but settle byte-exact.
      thin link (plane Wi-Fi):
        glassact-bench replay --trace t.scap --mode loop --video mock --link-mbit 2 --latency 75-100 --drop 1
      standard golden run:
        glassact-bench replay --trace t.scap --mode loop --drop 5 --dup 1 --reorder 10 --latency 20-80 --golden
    """,
    validate: { opts in
        guard opts.string("mode") != "loop" else {
            if opts.has("count-allocs") {
                throw UsageError(message: "--count-allocs only applies to --mode encode", command: opts.command)
            }
            return
        }
        if let flag = loopOnlyFlags.first(where: { opts.has($0) }) {
            throw UsageError(message: "--\(flag) only applies to --mode loop", command: opts.command)
        }
    },
    run: cmdReplay
)

func cmdReplay(_ opts: Options) throws {
    let trace = opts.required("trace")
    let reader = try openTrace(trace)
    if opts.has("no-lzbitmap") { LZ4Codec.experimentDisableBitmap = true }
    switch opts.string("bitmap-codec") {
    case "brotli": LZ4Codec.experimentBitmapAlgorithmRaw = COMPRESSION_BROTLI.rawValue
    case "zlib": LZ4Codec.experimentBitmapAlgorithmRaw = COMPRESSION_ZLIB.rawValue
    case "lzfse": LZ4Codec.experimentBitmapAlgorithmRaw = COMPRESSION_LZFSE.rawValue
    default: break
    }
    switch opts.string("mode") ?? "encode" {
    case "loop": try cmdReplayLoop(reader, traceName: trace, opts: opts)
    default: try cmdReplayEncode(reader, traceName: trace, opts: opts)
    }
}
