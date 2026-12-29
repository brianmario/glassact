// pace — a region's video encoder driven as the Host's engine drives it, in real time: a trace's
// frames arrive every --every ms (a screen changing at that rate), and each tick does the engine's
// part (extract the region, diff it tile by tile against the last region frame into the change
// map) before handing the frame on, unless --pending frames are already waiting for the encoder:
// then the frame is skipped and the next tick's wins (newest-wins, `submitRegionFrame`). Reports
// what a Viewer would see: frames delivered a second, skips, and each frame's encode latency.
// No network, no Viewer: the encoder and the submission rule alone.
// `--codec tandem` splits the canvas into two 64×64-aligned halves (top VT HEVC + bottom Hybrid AV1,
// or left/right with `--split vertical`) driven concurrently on the same tick.
import Foundation
import GlassActAV1
import GlassActCore
import GlassActGSCVideo
import GlassActHybridVideo
import GlassActWire
import QuartzCore

let paceCommand = Command(
    name: "pace",
    summary: "a trace's frames into a region encoder in real time, as the Host's engine submits them (newest wins past --pending): frames delivered a second, skips, latency",
    flags: [
        .trace,
        .choice("codec", ["hybrid", "hevc", "tandem", "gsc4"], "the region's encoder: hybrid (Glass Act's AV1), hevc (VideoToolbox), tandem (half HEVC + half Hybrid AV1 concurrently), or gsc4 (GPU-native 8-bit 4:4:4 YCoCg-R) (default hybrid)"),
        .choice("split", ["horizontal", "vertical"], "with --codec tandem: tile-aligned split axis — horizontal (default, top HEVC + bottom AV1) or vertical (left HEVC + right AV1)"),
        .int("hevc-pct", "<10-90>", 10...90, "with --codec tandem: percentage of tiles assigned to HEVC (default 50)"),
        .bool("timing", "with --codec hybrid/tandem/gsc4: print mean per-stage timing breakdown"),
        .string("frame-times", "<file>", "with --codec gsc4: a CSV line per frame written: when, key, GPU, encode and wall ms, changed share"),
        .int("frames", "<n>", 2...2000, "trace frames to load and play (default 180; 59 MB each at 5K)"),
        .int("skip", "<n>", 0...100_000, "trace frames to skip first (default 0)"),
        .string("every", "<ms>", "a frame every ms, in real time (default 16.667: 60 fps)"),
        .int("pending", "<n>", 1...16, "frames waiting for the encoder before the engine skips (default 2, videoMaxPendingFrames)"),
        .bool("encoder-pending", "let the encoder's own maxPendingFrames decide instead of --pending, as the engine does (not with tandem)"),
        .int("loops", "<n>", 1...100, "play the loaded frames this many times (default 1)"),
        .int("qindex", "<1-255>", 1...255, "with --codec hybrid/tandem: every picture at this qindex (HybridRegionEncoder.fixedQindex; a mostly-new picture's fast offset on top), not the rate controller's"),
        .int("gsc-q", "<1-63>", 1...63, "with --codec gsc4: every frame at this quantizer (1-63), no rate control"),
        .int("gsc-effort", "<0-2>", 0...2, "with --codec gsc4: pin GSC4 encoder effort tier (0 = full 4:4:4 default, 1 = fast, 2 = fastest; default adaptive)"),
        .bool("low-latency", "with --codec hevc: VideoToolbox's low-latency rate control"),
        .bool("latency-priority", "as Prefer Smooth Motion sets the encoder (setLatencyPriority): HEVC speed over quality; gsc4 a shorter queue while behind"),
        .choice("colour", I420Converter.Colour.allCases.map(\.rawValue), "with --codec hybrid/tandem: the pictures' conversion (default bt709Full, the live encoder's; av1seq's is bt709Video)"),
        .choice("color", ["srgb", "p3", "10bit", "hdr"], "color mode: srgb (default), p3, 10bit, hdr"),
        .bool("reduced", "with --codec hybrid/tandem: the Viewer shows reduced frames (WireCaps.videoReducedFrames), so runs of video softer than the region may be coded at half size (ReducedFramesPolicy)"),
    ],
    run: { opts in try runPace(opts) })

private final class PaceState: @unchecked Sendable {
    var pending = 0
    var frameTimes: [String] = []
    var submittedAt: [Double] = []
    var latencies: [Double] = []
    var delivered = 0
    var empty = 0
    var bytes = 0
    var firstOut = 0.0, lastOut = 0.0
    /// The hybrid's inter frames' qindex (its rate controller's), from `onWritten`.
    let lock = NSLock()
    var qindexes: [Int] = []
    var fastCount = 0
    var interCount = 0
    var analysisS = 0.0, filtersGPUS = 0.0, closedLoopS = 0.0, filtersS = 0.0, writerS = 0.0, wallS = 0.0, motionS = 0.0
    var gscGpuS = 0.0, gscEncodeS = 0.0, gscWallS = 0.0, gscChangedFrac = 0.0
}

func runPace(_ opts: Options) throws {
    guard let path = opts.string("trace") else { throw BenchError("--trace") }
    let codec = opts.string("codec") ?? "hybrid"
    let count = opts.int("frames", 180), skip = opts.int("skip", 0), loops = opts.int("loops", 1)
    let limit = opts.int("pending", 2)
    guard let everyMS = Double(opts.string("every") ?? "16.667"), everyMS > 0 else { throw BenchError("--every: a number of ms") }
    let reader = try ScapReader(url: URL(fileURLWithPath: path))
    let (w, h) = (reader.header.width, reader.header.height)
    for _ in 0..<skip { guard try reader.skimFrame() != nil else { throw BenchError("--skip past the trace's end") } }
    var frames: [UnsafeMutableRawBufferPointer] = []
    defer { frames.forEach { $0.deallocate() } }
    var rects: [DirtyRect] = []
    let colorMode = benchColorMode(opts.string("color"))
    for _ in 0..<count {
        let f = UnsafeMutableRawBufferPointer.allocate(byteCount: w * h * 4, alignment: 64)
        guard try reader.readFrame(rects: &rects, into: f) != nil else { f.deallocate(); break }
        if colorMode.is10Bit { convertBGRA8ToRGB10A2InPlace(f, hdrPQ: colorMode.isHDR) }
        frames.append(f)
    }
    guard frames.count >= 2 else { throw BenchError("fewer than 2 frames") }

    if codec == "tandem" {
        try runPaceTandem(opts, frames: frames, w: w, h: h, loops: loops, everyMS: everyMS, limit: limit, colorMode: colorMode)
        return
    }

    let queue = DispatchQueue(label: "pace.engine", qos: .userInteractive)
    let targetHz = everyMS <= 10.0 ? Int((1000.0 / everyMS).rounded()) : 60
    let encoder: any VideoRegionEncoder
    switch codec {
    case "hevc":
        let hevc = VTHEVCRegionEncoder(callbackQueue: queue, lowLatency: opts.has("low-latency"))
        hevc.setColorMode(colorMode)
        hevc.setTargetFrameRate(targetHz)
        hevc.setLatencyPriority(opts.has("latency-priority"))
        encoder = hevc
    case "gsc4":
        guard GSCRegionEncoder.isAvailable else { throw BenchError("--codec gsc4 needs an Apple-silicon Metal 3.1 GPU") }
        if colorMode.is10Bit {
            throw BenchError("--codec gsc4 is 8-bit SDR only (srgb or p3); 10-bit/HDR uses hybrid, hevc, or tandem")
        }
        let prepared = DispatchSemaphore(value: 0)
        GSCRegionEncoder.prepare { _ in prepared.signal() }
        prepared.wait()
        guard GSCRegionEncoder.isReady else {
            let detail = GSCRegionEncoder.preparationError.map { ": \($0)" } ?? ""
            throw BenchError("GSC4 Metal encoder kernels didn't compile\(detail)")
        }
        let gsc = GSCRegionEncoder(callbackQueue: queue)
        gsc.setColorMode(colorMode)
        gsc.setTargetFrameRate(targetHz)
        gsc.setLatencyPriority(opts.has("latency-priority"))
        if opts.has("gsc-q") { gsc.fixedQ = opts.int("gsc-q", 24) }
        if opts.has("gsc-effort") { gsc.fixedEffortTier = opts.int("gsc-effort", 0) }
        encoder = gsc
    default:
        guard HybridRegionEncoder.isAvailable else { throw BenchError("--codec hybrid needs an Apple-silicon GPU") }
        let prepared = DispatchSemaphore(value: 0)
        HybridRegionEncoder.prepare { _ in prepared.signal() }
        prepared.wait()
        guard HybridRegionEncoder.isReady else { throw BenchError("the hybrid's kernels didn't compile") }
        let colour = opts.string("colour").flatMap(I420Converter.Colour.init(rawValue:)) ?? .bt709Full
        let hybrid = HybridRegionEncoder(callbackQueue: queue, colour: colour)
        hybrid.setColorMode(colorMode)
        hybrid.setTargetFrameRate(targetHz)
        if opts.has("qindex") { hybrid.fixedQindex = opts.int("qindex", 160) }
        encoder = hybrid
    }
    let s = PaceState()
    if let hybrid = encoder as? HybridRegionEncoder {
        hybrid.onWritten = { frame, key, _ in
            guard !key else { return }
            let t = frame.timing
            s.lock.withLock {
                s.qindexes.append(t.qindex)
                s.interCount += 1
                if t.fast { s.fastCount += 1 }
                s.analysisS += t.analysis
                s.filtersGPUS += t.filtersGPU
                s.closedLoopS += t.closedLoop
                s.filtersS += t.filters
                s.writerS += t.writer
                s.wallS += t.wall
                s.motionS += t.motion
            }
        }
    } else if let gsc = encoder as? GSCRegionEncoder {
        let perFrame = opts.has("frame-times")
        gsc.onWritten = { st in
            if perFrame {
                let share = st.sb32Total > 0 ? Double(st.sb32Changed) / Double(st.sb32Total) : 1
                let line = String(format: "%.4f,%d,%.2f,%.2f,%.2f,%.4f", CACurrentMediaTime(), st.isKey ? 1 : 0,
                                  st.gpuExecSeconds * 1000, st.encodeSeconds * 1000, st.wallSeconds * 1000, share)
                s.lock.withLock { s.frameTimes.append(line) }
            }
            guard !st.isKey else { return }
            s.lock.withLock {
                s.qindexes.append(st.qUsed)
                s.interCount += 1
                s.gscGpuS += st.gpuExecSeconds
                s.gscEncodeS += st.encodeSeconds
                s.gscWallS += st.wallSeconds
                if st.sb32Total > 0 {
                    s.gscChangedFrac += Double(st.sb32Changed) / Double(st.sb32Total)
                }
            }
        }
    }
    guard encoder.start(width: w, height: h, onFrame: { data, _, _ in
        // (on `queue`, as the engine's)
        s.pending -= 1
        let now = CACurrentMediaTime()
        if !s.submittedAt.isEmpty { s.latencies.append(now - s.submittedAt.removeFirst()) }
        if data.isEmpty { s.empty += 1; return }
        if s.delivered == 0 { s.firstOut = now }
        s.delivered += 1
        s.bytes += data.count
        s.lastOut = now
    }) else { throw BenchError("the encoder didn't start") }
    if opts.has("reduced") { encoder.setReducedFrames(true) }

    let run = PaceRun(frames: frames, width: w, height: h, loops: loops, every: everyMS / 1000, limit: limit,
                      encoder: encoder, state: s, queue: queue)
    run.followsEncoder = opts.has("encoder-pending")
    run.start()
    run.done.wait()
    // what's still waiting comes out
    let end = CACurrentMediaTime() + 3
    while CACurrentMediaTime() < end && queue.sync(execute: { s.pending }) > 0 { usleep(2000) }
    queue.sync {}
    encoder.stop()
    let (ticks, every, skips, submits, late, engineSeconds) = (run.ticks, run.every, run.skips, run.submits, run.late, run.engineSeconds)
    let playSeconds = Double(ticks) * every
    let lat = s.latencies.sorted()
    func pct(_ p: Double) -> Double { lat.isEmpty ? .nan : lat[min(lat.count - 1, Int(p * Double(lat.count)))] * 1000 }
    let colorTag = colorMode == .sRGB8 ? "" : " [\(colorMode.description)]"
    print(String(format: "pace: %@%@ %d×%d, %d frames (×%d) every %.3f ms, at most %@ waiting",
                 codec, colorTag, w, h, frames.count, loops, everyMS, opts.has("encoder-pending") ? "the encoder's own number" : "\(limit)"))
    print(String(format: "  ticks %d · submitted %d · skipped %d (%.1f %%) · delivered %d (%d empty) · %.1f frames a second over %.2f s of play · %.1f KB a frame",
                 ticks, submits, skips, 100 * Double(skips) / Double(ticks), s.delivered, s.empty,
                 Double(s.delivered) / playSeconds, playSeconds, Double(s.bytes) / 1024 / Double(max(1, s.delivered))))
    print(String(format: "  encode latency p50 %.1f ms · p95 %.1f ms · max %.1f ms · the engine's tick %.2f ms on average · ticks late %d",
                 pct(0.5), pct(0.95), lat.last.map { $0 * 1000 } ?? .nan, engineSeconds / Double(ticks) * 1000, late))
    if let path = opts.string("frame-times") {
        let lines = s.lock.withLock { s.frameTimes }
        try (["seconds,key,gpu_ms,encode_ms,wall_ms,changed"] + lines).joined(separator: "\n")
            .write(toFile: path, atomically: true, encoding: .utf8)
    }
    if let hybrid = encoder as? HybridRegionEncoder, opts.has("reduced") {
        print("  reduced frames: \(hybrid.reducedStreams) streams at half size, \(hybrid.reducedPictures) of \(submits) pictures submitted")
    }
    if let hybrid = encoder as? HybridRegionEncoder {
        let q = s.lock.withLock { s.qindexes }
        let ceiling = hybrid.maxQindex
        if !q.isEmpty {
            print(String(format: "  inter frames' qindex: mean %.1f · min %d · max %d · at the ceiling (%d) or within the fast pictures' offset of it: %d of %d",
                         Double(q.reduce(0, +)) / Double(q.count), q.min()!, q.max()!, ceiling, q.filter { $0 >= ceiling - 8 }.count, q.count))
        }
        if opts.has("timing"), s.interCount > 0 {
            let n = Double(s.interCount)
            print(String(format: "  Hybrid stages (n=%d, fast %d, tier %d): motion %.2f · gpu(an %.2f + filt %.2f) · cpu(cl %.2f + filt %.2f) · writer %.2f · wall %.2f ms",
                         s.interCount, s.fastCount, hybrid.adaptiveEffortTier,
                         s.motionS / n * 1000, s.analysisS / n * 1000, s.filtersGPUS / n * 1000,
                         s.closedLoopS / n * 1000, s.filtersS / n * 1000, s.writerS / n * 1000, s.wallS / n * 1000))
        }
    } else if let gsc = encoder as? GSCRegionEncoder {
        let q = s.lock.withLock { s.qindexes }
        let ceiling = gsc.maxQ
        if !q.isEmpty {
            print(String(format: "  inter frames' q: mean %.1f · min %d · max %d · at the ceiling (%d): %d of %d",
                         Double(q.reduce(0, +)) / Double(q.count), q.min()!, q.max()!, ceiling,
                         q.filter { $0 >= ceiling }.count, q.count))
        }
        if opts.has("timing"), s.interCount > 0 {
            let n = Double(s.interCount)
            let gpuMS = s.gscGpuS / n * 1000
            let encMS = s.gscEncodeS / n * 1000
            let cpuMS = max(0, encMS - gpuMS)
            let wallMS = s.gscWallS / n * 1000
            let chgPct = s.gscChangedFrac / n * 100
            print(String(format: "  GSC4 stages (n=%d, tier %d): gpu %.2f · cpu+rans %.2f · encode %.2f · wall %.2f ms · changed32 %.1f %%",
                         s.interCount, gsc.adaptiveEffortTier, gpuMS, cpuMS, encMS, wallMS, chgPct))
        }
    }
}

private func runPaceTandem(_ opts: Options, frames: [UnsafeMutableRawBufferPointer],
                           w: Int, h: Int, loops: Int, everyMS: Double, limit: Int, colorMode: ColorMode) throws {
    guard HybridRegionEncoder.isAvailable else { throw BenchError("--codec tandem needs an Apple-silicon GPU") }
    let prepared = DispatchSemaphore(value: 0)
    HybridRegionEncoder.prepare { _ in prepared.signal() }
    prepared.wait()
    guard HybridRegionEncoder.isReady else { throw BenchError("the hybrid's kernels didn't compile") }

    let splitAxis = opts.string("split") ?? "horizontal"
    let vertical = splitAxis == "vertical"
    let hevcPct = opts.int("hevc-pct", 50)
    let ts = TileGrid.tileSize
    let cols = (w + ts - 1) / ts
    let rows = (h + ts - 1) / ts
    let (w0, h0, w1, h1): (Int, Int, Int, Int)
    if vertical {
        let leftCols = max(1, min(cols - 1, (cols * hevcPct) / 100))
        w0 = leftCols * ts
        w1 = w - w0
        h0 = h
        h1 = h
    } else {
        let topRows = max(1, min(rows - 1, (rows * hevcPct) / 100))
        w0 = w
        w1 = w
        h0 = topRows * ts
        h1 = h - h0
    }
    guard w0 >= ts, h0 >= ts, w1 >= ts, h1 >= ts, w0 & 1 == 0, h0 & 1 == 0, w1 & 1 == 0, h1 & 1 == 0 else {
        throw BenchError("geometry \(w)×\(h) cannot split cleanly along \(splitAxis)")
    }

    let queue = DispatchQueue(label: "pace.tandem.engine", qos: .userInteractive)
    let targetHz = everyMS <= 10.0 ? Int((1000.0 / everyMS).rounded()) : 60
    let hevc = VTHEVCRegionEncoder(callbackQueue: queue)
    hevc.setColorMode(colorMode)
    hevc.setTargetFrameRate(targetHz)
    hevc.setLatencyPriority(opts.has("latency-priority"))
    let colour = opts.string("colour").flatMap(I420Converter.Colour.init(rawValue:)) ?? .bt709Full
    let hybrid = HybridRegionEncoder(callbackQueue: queue, colour: colour)
    hybrid.setColorMode(colorMode)
    hybrid.setTargetFrameRate(targetHz)
    if opts.has("qindex") { hybrid.fixedQindex = opts.int("qindex", 160) }

    let s0 = PaceState()
    let s1 = PaceState()
    hybrid.onWritten = { frame, key, _ in
        guard !key else { return }
        let t = frame.timing
        s1.lock.withLock {
            s1.qindexes.append(t.qindex)
            s1.interCount += 1
            if t.fast { s1.fastCount += 1 }
            s1.analysisS += t.analysis
            s1.filtersGPUS += t.filtersGPU
            s1.closedLoopS += t.closedLoop
            s1.filtersS += t.filters
            s1.writerS += t.writer
            s1.wallS += t.wall
            s1.motionS += t.motion
        }
    }
    guard hevc.start(width: w0, height: h0, onFrame: { data, _, _ in
        s0.pending -= 1
        let now = CACurrentMediaTime()
        if !s0.submittedAt.isEmpty { s0.latencies.append(now - s0.submittedAt.removeFirst()) }
        if data.isEmpty { s0.empty += 1; return }
        if s0.delivered == 0 { s0.firstOut = now }
        s0.delivered += 1
        s0.bytes += data.count
        s0.lastOut = now
    }) else { throw BenchError("HEVC tandem encoder didn't start") }
    guard hybrid.start(width: w1, height: h1, onFrame: { data, _, _ in
        s1.pending -= 1
        let now = CACurrentMediaTime()
        if !s1.submittedAt.isEmpty { s1.latencies.append(now - s1.submittedAt.removeFirst()) }
        if data.isEmpty { s1.empty += 1; return }
        if s1.delivered == 0 { s1.firstOut = now }
        s1.delivered += 1
        s1.bytes += data.count
        s1.lastOut = now
    }) else {
        hevc.stop()
        throw BenchError("Hybrid AV1 tandem encoder didn't start")
    }
    if opts.has("reduced") { hybrid.setReducedFrames(true) }

    let run = TandemPaceRun(frames: frames, width: w, height: h, vertical: vertical,
                            w0: w0, h0: h0, w1: w1, h1: h1,
                            loops: loops, every: everyMS / 1000, limit: limit,
                            enc0: hevc, enc1: hybrid, s0: s0, s1: s1, queue: queue)
    run.start()
    run.done.wait()
    let end = CACurrentMediaTime() + 3
    while CACurrentMediaTime() < end && queue.sync(execute: { s0.pending + s1.pending }) > 0 { usleep(2000) }
    queue.sync {}
    hevc.stop()
    hybrid.stop()

    let playSeconds = Double(run.ticks) * run.every
    func pct(_ sorted: [Double], _ p: Double) -> Double {
        sorted.isEmpty ? .nan : sorted[min(sorted.count - 1, Int(p * Double(sorted.count)))] * 1000
    }
    let lat0 = s0.latencies.sorted()
    let lat1 = s1.latencies.sorted()
    let fps0 = Double(s0.delivered) / playSeconds
    let fps1 = Double(s1.delivered) / playSeconds
    let kb0 = Double(s0.bytes) / 1024 / Double(max(1, s0.delivered))
    let kb1 = Double(s1.bytes) / 1024 / Double(max(1, s1.delivered))
    let colorTag = colorMode == .sRGB8 ? "" : " [\(colorMode.description)]"
    print(String(format: "pace: tandem (%@)%@ %d×%d (%d×%d HEVC + %d×%d Hybrid AV1), %d frames (×%d) every %.3f ms, at most %d waiting",
                 splitAxis, colorTag, w, h, w0, h0, w1, h1, frames.count, loops, everyMS, limit))
    print(String(format: "  HEVC   (%d×%d): submitted %d · skipped %d (%.1f %%) · delivered %d (%d empty) · %.1f fps · %.1f KB/f · lat p50 %.1f / p95 %.1f / max %.1f ms",
                 w0, h0, run.submits0, run.skips0, 100 * Double(run.skips0) / Double(run.ticks), s0.delivered, s0.empty,
                 fps0, kb0, pct(lat0, 0.5), pct(lat0, 0.95), lat0.last.map { $0 * 1000 } ?? .nan))
    print(String(format: "  Hybrid (%d×%d): submitted %d · skipped %d (%.1f %%) · delivered %d (%d empty) · %.1f fps · %.1f KB/f · lat p50 %.1f / p95 %.1f / max %.1f ms",
                 w1, h1, run.submits1, run.skips1, 100 * Double(run.skips1) / Double(run.ticks), s1.delivered, s1.empty,
                 fps1, kb1, pct(lat1, 0.5), pct(lat1, 0.95), lat1.last.map { $0 * 1000 } ?? .nan))
    print(String(format: "  combined: %.1f full-frame fps (min %.1f / max %.1f) · %.1f KB/f · engine tick %.2f ms avg · ticks late %d",
                 min(fps0, fps1), min(fps0, fps1), max(fps0, fps1), kb0 + kb1,
                 run.engineSeconds / Double(run.ticks) * 1000, run.late))
    let q = s1.lock.withLock { s1.qindexes }
    if !q.isEmpty {
        let ceiling = hybrid.maxQindex
        print(String(format: "  Hybrid inter qindex: mean %.1f · min %d · max %d · at ceiling (%d) or fast offset: %d of %d",
                     Double(q.reduce(0, +)) / Double(q.count), q.min()!, q.max()!, ceiling, q.filter { $0 >= ceiling - 8 }.count, q.count))
    }
    if opts.has("timing"), s1.interCount > 0 {
        let n = Double(s1.interCount)
        print(String(format: "  Hybrid stages (n=%d, fast %d, tier %d): motion %.2f · gpu(an %.2f + filt %.2f) · cpu(cl %.2f + filt %.2f) · writer %.2f · wall %.2f ms",
                     s1.interCount, s1.fastCount, hybrid.adaptiveEffortTier,
                     s1.motionS / n * 1000, s1.analysisS / n * 1000, s1.filtersGPUS / n * 1000,
                     s1.closedLoopS / n * 1000, s1.filtersS / n * 1000, s1.writerS / n * 1000, s1.wallS / n * 1000))
    }
}

/// Tandem side of `pace`: parallel fused diff into shared (horizontal) or split (vertical)
/// buffers, submitting both HEVC and Hybrid AV1 on the same tick.
private final class TandemPaceRun: @unchecked Sendable {
    let frames: [UnsafeMutableRawBufferPointer]
    let w: Int, h: Int, vertical: Bool
    let w0: Int, h0: Int, w1: Int, h1: Int
    let cols0: Int, rows0: Int, cols1: Int, rows1: Int
    let ticks: Int, every: Double, limit: Int
    let enc0: any VideoRegionEncoder, enc1: any VideoRegionEncoder
    let s0: PaceState, s1: PaceState
    let queue: DispatchQueue
    let done = DispatchSemaphore(value: 0)
    let buf0: UnsafeMutableRawBufferPointer
    let buf1: UnsafeMutableRawBufferPointer
    var changed0: [UInt8]
    var changed1: [UInt8]
    var known0 = false, known1 = false
    var skips0 = 0, submits0 = 0, skips1 = 0, submits1 = 0
    var late = 0, tick = 0
    var engineSeconds = 0.0
    var t0 = 0.0

    init(frames: [UnsafeMutableRawBufferPointer], width: Int, height: Int, vertical: Bool,
         w0: Int, h0: Int, w1: Int, h1: Int, loops: Int, every: Double, limit: Int,
         enc0: any VideoRegionEncoder, enc1: any VideoRegionEncoder,
         s0: PaceState, s1: PaceState, queue: DispatchQueue) {
        (self.frames, w, h, self.vertical) = (frames, width, height, vertical)
        (self.w0, self.h0, self.w1, self.h1) = (w0, h0, w1, h1)
        (cols0, rows0) = ((w0 + 63) / 64, (h0 + 63) / 64)
        (cols1, rows1) = ((w1 + 63) / 64, (h1 + 63) / 64)
        (self.every, self.limit, self.enc0, self.enc1, self.s0, self.s1, self.queue) =
            (every, limit, enc0, enc1, s0, s1, queue)
        ticks = frames.count * loops
        buf0 = .allocate(byteCount: w0 * h0 * 4, alignment: 16_384)
        buf1 = .allocate(byteCount: w1 * h1 * 4, alignment: 16_384)
        buf0.initializeMemory(as: UInt8.self, repeating: 0)
        buf1.initializeMemory(as: UInt8.self, repeating: 0)
        changed0 = [UInt8](repeating: 0, count: cols0 * rows0)
        changed1 = [UInt8](repeating: 0, count: cols1 * rows1)
    }

    deinit {
        buf0.deallocate()
        buf1.deallocate()
    }

    func start() {
        t0 = CACurrentMediaTime() + 0.05
        queue.asyncAfter(deadline: .now() + 0.05) { self.step() }
    }

    private struct FusedDiffJob: @unchecked Sendable {
        let src: UnsafeRawPointer
        let srcStride: Int
        let dst: UnsafeMutableRawPointer
        let rx: Int, ry: Int, rw: Int, rh: Int
        let cols: Int
        let changed: UnsafeMutablePointer<UInt8>
        let copyOnly: Bool

        func run(_ band: Int) {
            let y0 = band * 64
            let y1 = min(y0 + 64, rh)
            let dstStride = rw * 4
            let rowFlags = changed.advanced(by: band * cols)
            for y in y0..<y1 {
                let sRow = src.advanced(by: (ry + y) * srcStride + rx * 4)
                let dRow = dst.advanced(by: y * dstStride)
                if copyOnly {
                    dRow.copyMemory(from: sRow, byteCount: dstStride)
                    continue
                }
                if memcmp(sRow, dRow, dstStride) == 0 { continue }
                for tx in 0..<cols {
                    let x0 = tx * 64
                    let len = (min(x0 + 64, rw) - x0) * 4
                    let off = x0 * 4
                    if rowFlags[tx] == 0 && memcmp(sRow.advanced(by: off), dRow.advanced(by: off), len) != 0 {
                        rowFlags[tx] = 1
                    }
                }
                dRow.copyMemory(from: sRow, byteCount: dstStride)
            }
        }
    }

    private func step() {
        let due = t0 + Double(tick) * every
        let te = CACurrentMediaTime()
        if te > due + every { late += 1 }
        let frame = frames[tick % frames.count]
        let copyOnly = tick == 0
        let totalBands = rows0 + rows1
        let (rx0, ry0) = (0, 0)
        let (rx1, ry1) = vertical ? (w0, 0) : (0, h0)
        changed0.withUnsafeMutableBufferPointer { c0 in
            changed1.withUnsafeMutableBufferPointer { c1 in
                let j0 = FusedDiffJob(src: frame.baseAddress!, srcStride: w * 4, dst: buf0.baseAddress!,
                                      rx: rx0, ry: ry0, rw: w0, rh: h0, cols: cols0,
                                      changed: c0.baseAddress!, copyOnly: copyOnly)
                let j1 = FusedDiffJob(src: frame.baseAddress!, srcStride: w * 4, dst: buf1.baseAddress!,
                                      rx: rx1, ry: ry1, rw: w1, rh: h1, cols: cols1,
                                      changed: c1.baseAddress!, copyOnly: copyOnly)
                DispatchQueue.concurrentPerform(iterations: totalBands) { b in
                    if b < rows0 { j0.run(b) } else { j1.run(b - rows0) }
                }
            }
        }

        let timeUS = UInt64(Double(tick) * every * 1e6)
        if s0.pending >= limit {
            skips0 += 1
        } else {
            s0.pending += 1
            s0.submittedAt.append(CACurrentMediaTime())
            let k = known0
            changed0.withUnsafeBufferPointer { map in
                enc0.encode(bgra: UnsafeRawBufferPointer(buf0), forceSync: tick == 0, timeUS: timeUS, changed: k ? map : nil)
            }
            submits0 += 1
            for i in changed0.indices { changed0[i] = 0 }
            known0 = true
        }

        if s1.pending >= limit {
            skips1 += 1
        } else {
            s1.pending += 1
            s1.submittedAt.append(CACurrentMediaTime())
            let k = known1
            changed1.withUnsafeBufferPointer { map in
                enc1.encode(bgra: UnsafeRawBufferPointer(buf1), forceSync: tick == 0, timeUS: timeUS, changed: k ? map : nil)
            }
            submits1 += 1
            for i in changed1.indices { changed1[i] = 0 }
            known1 = true
        }

        engineSeconds += CACurrentMediaTime() - te
        tick += 1
        if tick == ticks {
            done.signal()
            return
        }
        let next = t0 + Double(tick) * every
        queue.asyncAfter(deadline: .now() + max(0, next - CACurrentMediaTime())) { self.step() }
    }
}

/// The engine's side of `pace`, on its queue: a tick a frame.
private final class PaceRun: @unchecked Sendable {
    let frames: [UnsafeMutableRawBufferPointer]
    let w: Int, h: Int, cols: Int, rows: Int, ticks: Int, every: Double, limit: Int
    let encoder: any VideoRegionEncoder
    let s: PaceState
    let queue: DispatchQueue
    let done = DispatchSemaphore(value: 0)
    let region: UnsafeMutableRawBufferPointer, last: UnsafeMutableRawBufferPointer
    var changed: [UInt8]
    var known = false
    /// The encoder's own limit, not `limit` (--encoder-pending).
    var followsEncoder = false
    var skips = 0, submits = 0, late = 0, tick = 0
    var engineSeconds = 0.0
    var t0 = 0.0

    init(frames: [UnsafeMutableRawBufferPointer], width: Int, height: Int, loops: Int, every: Double, limit: Int,
         encoder: any VideoRegionEncoder, state: PaceState, queue: DispatchQueue) {
        (self.frames, w, h, self.every, self.limit, self.encoder, s, self.queue) = (frames, width, height, every, limit, encoder, state, queue)
        (cols, rows) = ((width + 63) / 64, (height + 63) / 64)
        ticks = frames.count * loops
        region = .allocate(byteCount: width * height * 4, alignment: 64)
        last = .allocate(byteCount: width * height * 4, alignment: 64)
        changed = [UInt8](repeating: 0, count: cols * rows)
    }

    deinit {
        region.deallocate()
        last.deallocate()
    }

    func start() {
        t0 = CACurrentMediaTime() + 0.05
        queue.asyncAfter(deadline: .now() + 0.05) { self.step() }
    }

    private func step() {
        let due = t0 + Double(tick) * every
        let te = CACurrentMediaTime()
        if te > due + every { late += 1 }
        let frame = frames[tick % frames.count]
        // the engine's tick: extract, diff into the map (OR-ed until a frame is passed)
        region.copyMemory(from: UnsafeRawBufferPointer(frame))
        if tick > 0 {
            for ty in 0..<rows {
                for tx in 0..<cols where changed[ty * cols + tx] == 0 {
                    let x0 = tx * 64 * 4, n = (min(w, tx * 64 + 64) - tx * 64) * 4
                    for y in ty * 64..<min(h, ty * 64 + 64)
                    where memcmp(region.baseAddress! + y * w * 4 + x0, last.baseAddress! + y * w * 4 + x0, n) != 0 {
                        changed[ty * cols + tx] = 1
                        break
                    }
                }
            }
        }
        last.copyMemory(from: UnsafeRawBufferPointer(region))
        if s.pending >= (followsEncoder ? encoder.maxPendingFrames : limit) {
            skips += 1  // (newest wins: the next tick's frame goes instead)
        } else {
            s.pending += 1
            s.submittedAt.append(CACurrentMediaTime())
            let known = known
            changed.withUnsafeBufferPointer { map in
                encoder.encode(bgra: UnsafeRawBufferPointer(region), forceSync: tick == 0,
                               timeUS: UInt64(Double(tick) * every * 1e6), changed: known ? map : nil)
            }
            submits += 1
            for i in changed.indices { changed[i] = 0 }
            self.known = true
        }
        engineSeconds += CACurrentMediaTime() - te
        tick += 1
        if tick == ticks {
            done.signal()
            return
        }
        let next = t0 + Double(tick) * every
        queue.asyncAfter(deadline: .now() + max(0, next - CACurrentMediaTime())) { self.step() }
    }
}
