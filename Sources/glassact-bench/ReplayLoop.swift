// replay --mode loop: host engine -> seeded faults -> viewer engine over
// virtual time, then the §7 settle and the golden canvas check.
import Foundation
import GlassActAV1
import GlassActAV1Decode
import GlassActCodec
import GlassActCore
import GlassActGSCDecode
import GlassActGSCVideo
import GlassActHybridVideo
import GlassActLibaom
import GlassActTransport
import GlassActWire

func cmdReplayLoop(_ reader: ScapReader, traceName: String, opts: Options) throws {
    var faults = FaultConfig()
    faults.dropPermille = opts.int("drop", 0) * 10
    faults.dupPermille = opts.int("dup", 0) * 10
    faults.reorderPermille = opts.int("reorder", 0) * 10
    faults.seed = UInt64(opts.int("seed", 1))
    if let latency = opts.span("latency") {
        faults.latencyMinUS = UInt64(latency.lo) * 1000
        faults.latencyMaxUS = UInt64(latency.hi) * 1000
    }
    // --power-save lo-hi: Wi-Fi power save on the viewer's downlink, a
    // jittery path with no bottleneck (FaultConfig.powerSaveWakeMinUS).
    if let wake = opts.span("power-save") {
        faults.powerSaveWakeMinUS = UInt64(wake.lo) * 1000
        faults.powerSaveWakeMaxUS = UInt64(wake.hi) * 1000
        faults.powerSaveIdleUS = UInt64(opts.int("power-save-idle-ms", 50)) * 1000
    }

    let width = reader.header.width
    let height = reader.header.height
    let link = InProcLink(faults: faults)
    // --link-mbit / --link-kbit: one bottleneck for everything the host sends
    // (tile datagrams, video, control), with a deep buffer, as on airline Wi-Fi.
    if opts.has("link-mbit") && opts.has("link-kbit") {
        throw BenchError("pass --link-mbit or --link-kbit, not both")
    }
    if opts.has("link-mbit") {
        let rate = opts.int("link-mbit", 2) * 1_000_000 / 8
        let bufferMS = opts.int("link-buffer-ms", 2000)
        link.bottleneck = .init(bytesPerSecond: rate, bufferBytes: rate * bufferMS / 1000)
    } else if opts.has("link-kbit") {
        let rate = max(125, opts.int("link-kbit", 200) * 1_000 / 8)
        let bufferMS = opts.int("link-buffer-ms", 2000)
        link.bottleneck = .init(bytesPerSecond: rate, bufferBytes: max(1_500, rate * bufferMS / 1000))
    }
    // --video mock (deterministic rig codec), vt (hardware HEVC) or av1
    // (libaom, decoded in hardware as the Viewer does, else with libaom) —
    // real codecs are nondeterministic in bytes but still byte-exact at settle.
    let videoMode = opts.string("video") // nil | mock | vt | av1 | hybrid | av1-hevc | hybrid-hevc | gsc4 | gsc4-hybrid-hevc
    let isRealAsyncVideo = videoMode == "vt" || videoMode == "av1" || videoMode == "av1-hevc"
        || videoMode == "hybrid" || videoMode == "hybrid-hevc"
        || videoMode == "gsc4" || videoMode == "gsc4-hybrid-hevc"
    var encoderFactory: ((UInt8) -> (any VideoRegionEncoder)?)?
    var decoderFactory: ((UInt8) -> (any VideoRegionDecoder)?)?
    var hostCodecs: [UInt8] = []
    // --video hybrid: each frame's qindex and whether it's a key frame (the encoder's threads)
    final class HybridLog: @unchecked Sendable {
        let lock = NSLock()
        var qindex: [Int] = [], keys = 0, keyQindex: [Int] = []
    }
    let hybridLog = HybridLog()
    final class GSCLog: @unchecked Sendable {
        let lock = NSLock()
        var qs: [Int] = [], keys = 0, keyQs: [Int] = []
        var gpuExecS = 0.0, encodeS = 0.0
    }
    let gscLog = GSCLog()
    // --fault-decode / --fault-reset / --fault-dissolve (ReplayVideoFaults), and with the hybrid or gsc4
    // the check that every frame shown matches the reference picture (also --check-pictures)
    let videoFaults = ReplayVideoFaults()
    func counts(_ name: String) -> [Int] {
        (opts.string(name) ?? "").split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
    }
    videoFaults.decodeAt = Set(counts("fault-decode"))
    videoFaults.resetAt = counts("fault-reset").sorted()
    videoFaults.dissolveAt = counts("fault-dissolve").sorted()
    videoFaults.armed()
    videoFaults.checksPictures = (videoMode == "hybrid" || videoMode == "gsc4" || videoMode == "gsc4-hybrid-hevc")
        && (videoFaults.active || opts.has("check-pictures"))
        && !opts.has("no-check-pictures")
    let resetUntold = opts.has("fault-reset-untold")
    videoFaults.armed()
    videoFaults.now = { link.nowUS }
    var viewerCodecs: [UInt8] = []
    // --decoder: the Viewer's AV1 decoder (--video hybrid) or GSC4 decoder (--video gsc4/gsc4-hybrid-hevc)
    let viewerDecoder = opts.string("decoder")
    if let vd = viewerDecoder {
        if videoMode == "hybrid" {
            guard ["vt", "aom", "own"].contains(vd) else {
                throw BenchError("--decoder \(vd): --video hybrid expects vt, aom or own")
            }
        } else if videoMode == "gsc4" || videoMode == "gsc4-hybrid-hevc" {
            guard ["metal", "cpu"].contains(vd) else {
                throw BenchError("--decoder \(vd): --video \(videoMode!) expects metal or cpu")
            }
        } else {
            throw BenchError("--decoder: with --video hybrid, gsc4 or gsc4-hybrid-hevc")
        }
    }
    var ownDecoders: [OwnAV1RegionDecoder] = []
    var gscDecoders: [GSCRegionDecoder] = []
    let vtPipeline = BenchVTPipeline()
    let colorMode = benchColorMode(opts.string("color"))
    let score = ReplayVideoScore()
    score.now = { link.nowUS }
    score.colorMode = colorMode
    score.scoreEvery = opts.int("score-every", 4)
    if opts.has("score-rgb-every") {
        score.rgbEvery = opts.int("score-rgb-every", 30)
        score.ssimu2 = try SSIMULACRA2Scorer.make(setting: nil)
    }
    // --chroma 444: the hybrid's 4:4:4 streams (our decoder shows them)
    let chroma = opts.string("chroma") ?? "420"
    guard chroma == "420" || chroma == "444" else { throw BenchError("--chroma \(chroma): 420 or 444") }
    let c444 = chroma == "444"
    if c444 && videoMode != "hybrid" { throw BenchError("--chroma 444: with --video hybrid") }
    if c444 && (opts.string("decoder") ?? "own") != "own" { throw BenchError("--chroma 444: --decoder own (VideoToolbox decodes no 4:4:4)") }
    vtPipeline.score = score
    // the Viewer's decoder, scored (real codecs)
    func scored(_ d: any VideoRegionDecoder) -> any VideoRegionDecoder { ScoringDecoder(d, score) }
    if opts.has("max-qp") { vtPipeline.defaultMaxFrameQP = opts.int("max-qp", 34) }
    if opts.has("min-encoder-cap") { vtPipeline.minEncoderCap = opts.int("min-encoder-cap", 2000) * 1000 }
    switch videoMode {
    case nil:
        break
    case "mock":
        encoderFactory = { MockVideoEncoder(codecID: $0) }
        decoderFactory = { _ in MockVideoDecoder() }
        hostCodecs = [MockVideoEncoder.mockCodecID]
        viewerCodecs = [MockVideoEncoder.mockCodecID]
    case "vt":
        encoderFactory = {
            $0 == VideoCodec.hevc ? BenchPipelinedEncoder(VTHEVCRegionEncoder(callbackQueue: .main), vtPipeline) : nil
        }
        decoderFactory = { _ in scored(VTRegionDecoder()) }
        hostCodecs = [VideoCodec.hevc]
        viewerCodecs = [VideoCodec.hevc]
    case "av1":
        guard AOMRegionEncoder.isAvailable else { throw BenchError("--video av1 needs Apple silicon (libaom is arm64 only)") }
        encoderFactory = {
            guard $0 == VideoCodec.av1 else { return nil }
            let aom = AOMRegionEncoder(callbackQueue: .main)
            aom.vbr = opts.has("av1-vbr")
            aom.targetPercent = opts.int("av1-target-pct", 40)
            if opts.has("av1-qmax") { aom.quantizerCeiling = opts.int("av1-qmax", 42) }
            return BenchPipelinedEncoder(aom, vtPipeline)
        }
        // The Viewer's path, hardware decode, where this Mac has it.
        decoderFactory = { _ in scored(VTRegionDecoder.canDecodeAV1 ? VTRegionDecoder() as any VideoRegionDecoder : AOMRegionDecoder()) }
        hostCodecs = [VideoCodec.av1]
        viewerCodecs = [VideoCodec.av1]
    case "hybrid":
        // The Metal/CPU hybrid AV1 encoder (GlassActHybridVideo) in libaom's place, at libaom's
        // aim; decoded as the Viewer decodes AV1.
        guard HybridRegionEncoder.isAvailable else {
            throw BenchError("--video hybrid needs an Apple-silicon GPU")
        }
        let fixed = opts.has("hybrid-q") ? opts.int("hybrid-q", 20) : nil
        guard let colour = I420Converter.Colour(rawValue: opts.string("hybrid-colour") ?? "bt709Full") else {
            throw BenchError("--hybrid-colour: \(I420Converter.Colour.allCases.map(\.rawValue).joined(separator: ", "))")
        }
        let targetPct: Int? = opts.has("av1-target-pct") ? opts.int("av1-target-pct", 40) : nil
        let qmax = opts.has("av1-qmax") ? opts.int("av1-qmax", 42) : nil
        let keyBudgetMS = opts.int("hybrid-key-ms", 0), minQ = opts.int("hybrid-min-qindex", -1)
        let keyLinkMS = opts.int("hybrid-key-link-ms", 0)
        let fastCDEF = opts.has("hybrid-fast-cdef")
        let useComplexity = !opts.has("no-key-complexity")
        encoderFactory = {
            guard $0 == VideoCodec.av1 else { return nil }
            let h = HybridRegionEncoder(callbackQueue: .main, colour: colour, chroma444: c444)
            h.fixedQindex = fixed.map { $0 == 63 ? 255 : 4 * $0 }
            h.targetPercent = targetPct
            h.quantizerCeiling = qmax
            if keyBudgetMS > 0 { h.keyBudgetUS = UInt64(keyBudgetMS) * 1000 }
            if minQ >= 0 { h.minQindex = minQ }
            if keyLinkMS > 0 { h.keyLinkUS = UInt64(keyLinkMS) * 1000 }
            h.useKeyComplexity = useComplexity
            let planes = videoFaults.checksPictures  // (the reconstruction too)
            if planes || fastCDEF {
                h.configure = { e in
                    if planes { e.returnsPlanes = true }
                    if fastCDEF { e.newPictureEffort?.cdef = true }
                }
            }
            h.onWritten = { frame, key, seconds in
                videoFaults.written(frame, key: key, seconds: seconds)
                let q = frame.timing.qindex
                hybridLog.lock.withLock {
                    hybridLog.qindex.append(q)
                    if key {
                        hybridLog.keys += 1
                        hybridLog.keyQindex.append(q)
                    }
                }
            }
            return BenchPipelinedEncoder(h, vtPipeline)
        }
        switch viewerDecoder ?? (c444 ? "own" : VTRegionDecoder.canDecodeAV1 ? "vt" : "aom") {
        case "vt":
            guard VTRegionDecoder.canDecodeAV1 else { throw BenchError("--decoder vt: this Mac has no hardware AV1 decode") }
            if colorMode.is10Bit && !VTRegionDecoder.canDecodeAV1_10Bit {
                throw BenchError("--decoder vt --color 10bit/hdr: this Mac has no hardware 10-bit AV1 decode")
            }
            decoderFactory = { _ in scored(VTRegionDecoder()) }
        case "aom":
            if colorMode.is10Bit {
                throw BenchError("--decoder aom is 8-bit only (vendored libaom); use --decoder vt or --decoder own with --color 10bit/hdr")
            }
            guard AOMRegionEncoder.isAvailable else { throw BenchError("--decoder aom needs Apple silicon (libaom is arm64 only)") }
            decoderFactory = { _ in scored(AOMRegionDecoder()) }
        default:
            decoderFactory = { _ in
                let d = OwnAV1RegionDecoder()
                ownDecoders.append(d)
                return scored(d)
            }
        }
        hostCodecs = [VideoCodec.av1]
        viewerCodecs = [VideoCodec.av1]
    case "av1-hevc":
        // The product's pair: the Host prefers AV1 and falls back to HEVC on a
        // thin link (LinkRoomPolicy), or keeps AV1 under --prefer-smoothness; the
        // Viewer decodes both in hardware.
        guard AOMRegionEncoder.isAvailable, VTRegionDecoder.canDecodeAV1 else {
            throw BenchError("--video av1-hevc needs Apple silicon with hardware AV1 decode")
        }
        encoderFactory = {
            switch $0 {
            case VideoCodec.av1:
                let aom = AOMRegionEncoder(callbackQueue: .main)
                aom.targetPercent = opts.int("av1-target-pct", 40)
                return BenchPipelinedEncoder(aom, vtPipeline)
            case VideoCodec.hevc:
                return BenchPipelinedEncoder(VTHEVCRegionEncoder(callbackQueue: .main), vtPipeline)
            default:
                return nil
            }
        }
        decoderFactory = { _ in scored(VTRegionDecoder()) }
        hostCodecs = [VideoCodec.av1, VideoCodec.hevc]
        viewerCodecs = [VideoCodec.av1, VideoCodec.hevc]
    case "hybrid-hevc":
        // The shipping pair: the Host prefers Glass Act's AV1 (the hybrid) and falls back to
        // HEVC on a thin link (LinkRoomPolicy); the Viewer decodes both in hardware. The hybrid's
        // kernels compile before the replay (the Host offers it only once they have).
        guard HybridRegionEncoder.isAvailable, VTRegionDecoder.canDecodeAV1 else {
            throw BenchError("--video hybrid-hevc needs an Apple-silicon GPU and hardware AV1 decode")
        }
        let prepared = DispatchSemaphore(value: 0)
        HybridRegionEncoder.prepare { _ in prepared.signal() }
        prepared.wait()
        guard HybridRegionEncoder.isReady else { throw BenchError("--video hybrid-hevc: the hybrid's kernels didn't compile") }
        encoderFactory = {
            switch $0 {
            case VideoCodec.av1: BenchPipelinedEncoder(HybridRegionEncoder(callbackQueue: .main), vtPipeline)
            case VideoCodec.hevc: BenchPipelinedEncoder(VTHEVCRegionEncoder(callbackQueue: .main), vtPipeline)
            default: nil
            }
        }
        decoderFactory = { _ in scored(VTRegionDecoder()) }
        hostCodecs = [VideoCodec.av1, VideoCodec.hevc]
        viewerCodecs = [VideoCodec.av1, VideoCodec.hevc]
    case "gsc4":
        guard GSCRegionEncoder.isAvailable else {
            throw BenchError("--video gsc4 needs an Apple-silicon Metal 3.1 GPU")
        }
        if colorMode.is10Bit {
            throw BenchError("--video gsc4 is 8-bit SDR only (srgb or p3); use --video gsc4-hybrid-hevc, hybrid or vt for 10bit/hdr")
        }
        let gscPrep = DispatchSemaphore(value: 0)
        GSCRegionEncoder.prepare { _ in gscPrep.signal() }
        gscPrep.wait()
        guard GSCRegionEncoder.isReady else {
            let detail = GSCRegionEncoder.preparationError.map { ": \($0)" } ?? ""
            throw BenchError("--video gsc4: Metal encoder kernels didn't compile\(detail)")
        }
        let decChoice = viewerDecoder ?? (GSCRegionDecoder.hasCapableGPU ? "metal" : "cpu")
        let gscBackend: GSCRegionDecoder.Backend
        if decChoice == "metal" {
            guard GSCRegionDecoder.hasCapableGPU else { throw BenchError("--decoder metal: no Apple7+ Metal GPU") }
            let decPrep = DispatchSemaphore(value: 0)
            GSCRegionDecoder.prepareMetal { _ in decPrep.signal() }
            decPrep.wait()
            gscBackend = .metal
        } else {
            gscBackend = .cpu
        }
        let fixedGSCQ = opts.has("gsc-q") ? opts.int("gsc-q", 24) : nil
        let fixedGSCEffort = opts.has("gsc-effort") ? opts.int("gsc-effort", 0) : nil
        let targetPct: Int? = opts.has("av1-target-pct") ? opts.int("av1-target-pct", 40) : nil
        let useComplexity = !opts.has("no-key-complexity")
        encoderFactory = {
            guard $0 == VideoCodec.gsc4 else { return nil }
            let g = GSCRegionEncoder(callbackQueue: .main)
            g.fixedQ = fixedGSCQ
            g.fixedEffortTier = fixedGSCEffort
            g.targetPercent = targetPct
            g.useKeyComplexity = useComplexity
            g.onWritten = { st in
                videoFaults.writtenGSC(key: st.isKey, seconds: st.wallSeconds)
                gscLog.lock.withLock {
                    gscLog.qs.append(st.qUsed)
                    gscLog.gpuExecS += st.gpuExecSeconds
                    gscLog.encodeS += st.encodeSeconds
                    if st.isKey {
                        gscLog.keys += 1
                        gscLog.keyQs.append(st.qUsed)
                    }
                }
            }
            return BenchPipelinedEncoder(g, vtPipeline)
        }
        decoderFactory = { codec in
            guard codec == VideoCodec.gsc4 else { return nil }
            let d = GSCRegionDecoder(backend: gscBackend)
            gscDecoders.append(d)
            return scored(d)
        }
        hostCodecs = [VideoCodec.gsc4]
        viewerCodecs = [VideoCodec.gsc4]
    case "gsc4-hybrid-hevc":
        guard GSCRegionEncoder.isAvailable, HybridRegionEncoder.isAvailable else {
            throw BenchError("--video gsc4-hybrid-hevc needs an Apple-silicon Metal 3.1 GPU")
        }
        let gscPrep = DispatchSemaphore(value: 0)
        GSCRegionEncoder.prepare { _ in gscPrep.signal() }
        gscPrep.wait()
        let hybPrep = DispatchSemaphore(value: 0)
        HybridRegionEncoder.prepare { _ in hybPrep.signal() }
        hybPrep.wait()
        guard GSCRegionEncoder.isReady, HybridRegionEncoder.isReady else {
            let detail = GSCRegionEncoder.preparationError.map { ": \($0)" } ?? ""
            throw BenchError("--video gsc4-hybrid-hevc: Metal encoder kernels didn't compile\(detail)")
        }
        let decChoice = viewerDecoder ?? (GSCRegionDecoder.hasCapableGPU ? "metal" : "cpu")
        let gscBackend: GSCRegionDecoder.Backend
        if decChoice == "metal" {
            guard GSCRegionDecoder.hasCapableGPU else { throw BenchError("--decoder metal: no Apple7+ Metal GPU") }
            let decPrep = DispatchSemaphore(value: 0)
            GSCRegionDecoder.prepareMetal { _ in decPrep.signal() }
            decPrep.wait()
            gscBackend = .metal
        } else {
            gscBackend = .cpu
        }
        let fixedGSCQ = opts.has("gsc-q") ? opts.int("gsc-q", 24) : nil
        let fixedGSCEffort = opts.has("gsc-effort") ? opts.int("gsc-effort", 0) : nil
        let targetPct: Int? = opts.has("av1-target-pct") ? opts.int("av1-target-pct", 40) : nil
        let useComplexity = !opts.has("no-key-complexity")
        encoderFactory = {
            switch $0 {
            case VideoCodec.gsc4:
                let g = GSCRegionEncoder(callbackQueue: .main)
                g.fixedQ = fixedGSCQ
                g.fixedEffortTier = fixedGSCEffort
                g.targetPercent = targetPct
                g.useKeyComplexity = useComplexity
                g.onWritten = { st in
                    videoFaults.writtenGSC(key: st.isKey, seconds: st.wallSeconds)
                    gscLog.lock.withLock {
                        gscLog.qs.append(st.qUsed)
                        gscLog.gpuExecS += st.gpuExecSeconds
                        gscLog.encodeS += st.encodeSeconds
                        if st.isKey {
                            gscLog.keys += 1
                            gscLog.keyQs.append(st.qUsed)
                        }
                    }
                }
                return BenchPipelinedEncoder(g, vtPipeline)
            case VideoCodec.av1:
                let h = HybridRegionEncoder(callbackQueue: .main)
                h.targetPercent = targetPct
                h.useKeyComplexity = useComplexity
                return BenchPipelinedEncoder(h, vtPipeline)
            case VideoCodec.hevc:
                return BenchPipelinedEncoder(VTHEVCRegionEncoder(callbackQueue: .main), vtPipeline)
            default:
                return nil
            }
        }
        decoderFactory = { codec in
            switch codec {
            case VideoCodec.gsc4:
                let d = GSCRegionDecoder(backend: gscBackend)
                gscDecoders.append(d)
                return scored(d)
            case VideoCodec.av1:
                if VTRegionDecoder.canDecodeAV1 && (!colorMode.is10Bit || VTRegionDecoder.canDecodeAV1_10Bit) {
                    return scored(VTRegionDecoder())
                }
                let d = OwnAV1RegionDecoder()
                ownDecoders.append(d)
                return scored(d)
            case VideoCodec.hevc:
                return scored(VTRegionDecoder())
            default:
                return nil
            }
        }
        hostCodecs = [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc]
        viewerCodecs = [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc]
    default:
        throw BenchError("--video expects mock, vt, av1, hybrid, av1-hevc, hybrid-hevc, gsc4 or gsc4-hybrid-hevc")
    }
    if videoFaults.active, let real = decoderFactory {
        // (real(codec) made the own decoder last, when it's ours)
        let own = videoMode == "hybrid" && (viewerDecoder == "own" || c444)
        decoderFactory = { codec in
            guard let inner = real(codec) else { return nil }
            return FaultingDecoder(inner, videoFaults, checking: own ? ownDecoders.last : nil)
        }
    }
    let host = HostEngine(width: width, height: height, transport: link.a,
                          videoEncoderFactory: encoderFactory,
                          videoCodecPreference: hostCodecs,
                          videoAV1FromGlassAct: videoMode == "hybrid" || videoMode == "hybrid-hevc" || videoMode == "gsc4-hybrid-hevc",
                          colorMode: colorMode)
    host.hostIsBaseApple7GPU = HostVideoEncoderSuite.detectBaseApple7GPU
    if opts.has("no-handoff") { host.overlayHandoff = false }
    if opts.has("no-codec-upgrade") { host.upgradesLiveRegions = false }
    if opts.has("no-stall-restart") { host.restartsStalledVideo = false }
    host.onVideoRecovery = { r in
        print("  [t=\(link.nowUS / 1000) ms] video stalled: \(r.action) after \(r.elapsedUS / 1000) ms, "
              + "drained \(r.drainedRate) B/s, proven \(r.provenRate) B/s")
    }
    if opts.has("no-tandem") { host.tandemEnabled = false }
    if opts.has("no-perceptual-settle") { host.perceptualSettleEnabled = false }
    if opts.has("no-persistent-gsc4") { host.persistentGSC4Enabled = false }
    // The resolution rung (§4.9): the app would halve the capture here; the
    // loop only reports when it would have.
    nonisolated(unsafe) var autoScaleUS: UInt64?
    host.onScalePressureConstrained = {
        guard autoScaleUS == nil else { return }
        autoScaleUS = link.nowUS
        print("  auto-scale at \(String(format: "%.1f", Double(link.nowUS) / 1e6)) s: \(host.scaleReason)")
    }
    if opts.has("no-fresh-queue") { host.freshQueueSignal = false }
    if opts.has("no-link-reports") { host.requestDeliveryReports = false }
    if opts.has("handoff-ms") { host.handoffStillUS = UInt64(opts.int("handoff-ms", 1000)) * 1000 }
    if opts.has("limit-mbit") { host.rateLimit = .megabits(opts.int("limit-mbit", 25)) }
    if opts.has("vp8l-effort") { host.vp8lEffort = Int32(opts.int("vp8l-effort", 4)) }
    if opts.has("keyframe-effort") { host.keyframeEffort = Int32(opts.int("keyframe-effort", 4)) }
    if opts.has("no-lossy-tiles") { host.lossyTilesEnabled = false }
    if opts.has("lossy-tile-q") { host.lossyTileQuality = Float(opts.int("lossy-tile-q", 65)) }
    if opts.has("no-webpl10") { host.webpl10Enabled = false }
    let viewer: ViewerEngine
    if let decoderFactory {
        var vCaps = viewerCodecs.reduce(UInt32(0)) { $0 | WireCaps.bit(forVideoCodec: $1) }
        var av1TenBit = true
        if videoMode == "hybrid" || videoMode == "hybrid-hevc" {
            let decChoice = viewerDecoder ?? (c444 ? "own" : VTRegionDecoder.canDecodeAV1 ? "vt" : "aom")
            vCaps |= WireCaps.videoAV1GlassAct
            if !videoFaults.checksPictures,
               (decChoice == "vt" && VTRegionDecoder.canDecodeAV1) || (decChoice == "own" && !c444) {
                vCaps |= WireCaps.videoReducedFrames
            }
            av1TenBit = (decChoice == "vt" && VTRegionDecoder.canDecodeAV1_10Bit) || decChoice == "own"
            if videoMode == "hybrid-hevc" && decChoice == "vt" && VTRegionDecoder.canDecodeAV1 {
                vCaps |= WireCaps.videoMultiRegion
            }
        } else if videoMode == "gsc4-hybrid-hevc" {
            vCaps |= WireCaps.videoAV1GlassAct
            if VTRegionDecoder.canDecodeAV1 {
                vCaps |= WireCaps.videoAV1 | WireCaps.videoMultiRegion
                if !videoFaults.checksPictures { vCaps |= WireCaps.videoReducedFrames }
            }
        }
        nonisolated(unsafe) let makeDec = decoderFactory
        viewer = ViewerEngine(
            transport: link.b,
            videoDecoders: ViewerVideoDecoders(caps: vCaps, supportsAV1_10Bit: av1TenBit) { codec in makeDec(codec) }
        )
    } else {
        viewer = ViewerEngine(transport: link.b, videoDecoders: nil)
    }
    viewer.requestedColorCaps = colorMode.requiredCaps
    let captureHz = opts.string("capture-hz").flatMap { UInt64($0) }
    if let captureHz {
        host.extraHelloCaps |= WireCaps.highRefresh
        viewer.requestHighRefresh = captureHz > 60
    }
    var viewerFailure: String?
    viewer.onFailed = { reason in
        viewerFailure = reason
        print("  VIEWER FAILED at \(link.nowUS / 1000) ms: \(reason)")
    }
    // CPU time per engine entry point (single-threaded rig: wall ≈ CPU).
    // Section-5 perf work is judged on these (BENCHMARKS.md).
    final class LoopTimings {
        var hostEncode: UInt64 = 0, hostControl: UInt64 = 0, hostTick: UInt64 = 0
        var viewerDatagram: UInt64 = 0, viewerVideo: UInt64 = 0
        var viewerControl: UInt64 = 0, viewerTick: UInt64 = 0
        var encodeSamplesUS: [Double] = []
    }
    let timings = LoopTimings()
    @inline(__always) func timed(_ bucket: inout UInt64, _ body: () -> Void) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        body()
        bucket &+= DispatchTime.now().uptimeNanoseconds &- t0
    }
    link.a.onControl = { data in timed(&timings.hostControl) { host.handleControl(data, nowUS: link.nowUS) } }
    link.b.onControl = { data in timed(&timings.viewerControl) { viewer.handleControl(data, nowUS: link.nowUS) } }
    link.b.onDatagram = { data in timed(&timings.viewerDatagram) { viewer.handleDatagram(data, nowUS: link.nowUS) } }
    let presentEveryMS = opts.string("present-every").flatMap(Double.init)
    if opts.has("present-every") {
        guard opts.has("present-frames"), let presentEveryMS, presentEveryMS > 0 else {
            throw BenchError("--present-every needs --present-frames and a number of ms")
        }
    }
    if opts.has("present-frames") {
        let gscPresent = (videoMode == "gsc4" || videoMode == "gsc4-hybrid-hevc")
            && (!colorMode.is10Bit
                ? ((viewerDecoder ?? "metal") == "metal" && GSCRegionDecoder.hasCapableGPU)
                : (videoMode == "gsc4-hybrid-hevc" && VTRegionDecoder.canDecodeAV1))
        guard !videoFaults.active, videoMode == "vt" || gscPresent ||
            ((videoMode == "hybrid" || videoMode == "hybrid-hevc") && !c444 && (viewerDecoder ?? "vt") == "vt" && VTRegionDecoder.canDecodeAV1)
        else { throw BenchError("--present-frames requires --video vt, gsc4, gsc4-hybrid-hevc or hardware-decoded hybrid/hybrid-hevc without video faults") }
    }
    let presentation = opts.has("present-frames") ? ReplayPresentation(limit: opts.int("present-frames", 120)) : nil
    link.b.onVideo = { data in
        presentation?.observe(data)
        timed(&timings.viewerVideo) { viewer.handleVideo(data, nowUS: link.nowUS) }
    }
    link.b.onVideoReset = {
        timed(&timings.viewerVideo) { viewer.resetVideoStream() }
    }
    // Mock delivers inside encode(); VT delivers later, from its own threads,
    // onto the main queue (this rig's engine queue). Every submitted frame is
    // delivered before virtual time moves on (BenchVTPipeline).
    func drainVTOutput() {
        if isRealAsyncVideo { vtPipeline.drain() }
    }

    // Video coverage: how much of the replay's screen-time the viewer
    // presented from lossy video rather than its exact canvas (sampled every
    // 16 ms of virtual time while frames play).
    var coverageSamples = 0, coverageVideoTiles = 0, sampling = false
    var nextCoverageSampleUS: UInt64 = 0
    // Bottleneck queueing delay, sampled every 10 ms of virtual time.
    var backlogSamplesUS: [UInt64] = []
    var nextBacklogSampleUS: UInt64 = 0
    let timeline = opts.has("timeline")
    var nextTimelineUS: UInt64 = 0
    // The governor's rate every 100 ms of virtual time while frames play.
    var governorSamples: [Int] = []
    var nextGovernorSampleUS: UInt64 = 0
    // --fault-stall n,ms
    var stall = counts("fault-stall")
    let healthyLink = link.bottleneck
    var stallEndsUS: UInt64?
    func stallTick() {
        if stall.count == 2, healthyLink != nil, host.stats.videoFramesSent >= stall[0] {
            stallEndsUS = link.nowUS + UInt64(max(0, stall[1])) * 1000
            stall = []
            link.bottleneck = .init(bytesPerSecond: 4_000, bufferBytes: 3_000)
        }
        if let end = stallEndsUS, link.nowUS >= end {
            stallEndsUS = nil
            link.bottleneck = healthyLink
        }
    }
    // the video faults that come by the Host's frame count
    var hostResetDueUS: UInt64?
    func videoFaultsTick() {
        let sent = host.stats.videoFramesSent
        if let n = videoFaults.resetAt.first, sent >= n {
            videoFaults.resetAt.removeFirst()
            // the stream fails: what's in flight is lost, the Viewer hears of it now, the Host
            // (its encode queue) later; what it sends meanwhile goes on the replacement stream
            videoFaults.noteReset(lost: link.dropVideoInFlight())
            viewer.resetVideoStream()
            // (--fault-reset-untold: never; the region recovers in place from a sync request)
            hostResetDueUS = resetUntold ? nil : link.nowUS + 20_000
        }
        if let due = hostResetDueUS, link.nowUS >= due {
            hostResetDueUS = nil
            host.videoChannelReset()
        }
        if let n = videoFaults.dissolveAt.first, sent >= n {
            videoFaults.dissolveAt.removeFirst()
            if host.activeVideoRegionCount > 0 {
                videoFaults.noteDissolve()
                // (the Host's dissolve on a lost stream, with the stream kept: a full repaint, and
                // the region re-forms on the next churn)
                host.videoChannelReset()
            }
        }
    }
    func drive(untilUS: UInt64) {
        var t = link.nowUS
        while t < untilUS {
            t = min(t + 1_000, untilUS)
            link.advance(toUS: t)
            drainVTOutput()
            if videoFaults.active { videoFaultsTick() }
            stallTick()
            timed(&timings.viewerTick) { viewer.tick(nowUS: link.nowUS) }
            timed(&timings.hostTick) { host.tick(nowUS: link.nowUS) }
            if timeline && t >= nextTimelineUS {
                nextTimelineUS = t + 1_000_000
                print("  t=\(t / 1_000_000)s video \(viewer.overlayVisibleTileCount) region \(host.activeVideoRegionCount) "
                      + "reveal \(host.stats.overlayHandoffReveals) record \(host.stats.overlayHandoffRecords) "
                      + "tiles \(host.stats.tilesSent) owed \(host.pendingRepaintTiles) open \(host.openBatchCount) "
                      + "formed \(host.stats.videoRegionsFormed) vframes \(host.stats.videoFramesSent) "
                      + "bytes \(host.stats.bytesOut / 1_000_000) MB gov \(host.stats.governorRate / 1000) KB/s "
                      + "duty \(host.stats.encodeDutyPercent)% ackDelay \(host.ackDelayUS / 1000) ms "
                      + "viewer \(viewer.state) acks \(viewer.stats.acksSent) rx \(viewer.stats.datagramsReceived) "
                      + "vrate \(String(format: "%.2f", Double(host.videoRate.rate * 8) / 1e6)) Mbit/s "
                      + "vcap \(host.videoRate.bitrateCap.map { String(format: "%.2f", Double($0) / 1e6) } ?? "none") "
                      + "backoffs \(host.videoRate.backoffs) vskips \(host.stats.videoBacklogSkips) vpace \(host.stats.videoPacingSkips) "
                      + "netq \((host.videoNetworkQueueUS ?? 0) / 1000) ms "
                      + "ldeliv \(String(format: "%.2f", Double(host.linkDeliveredBytesPerSecond * 8) / 1e6)) lcap \(String(format: "%.2f", Double(host.linkCapacityBytesPerSecond * 8) / 1e6))",
                      terminator: "")
                let gov: String = " deferred \(host.stats.governorDeferredTiles) govq \(host.stats.governorQueueUS / 1000) ms "
                    + "cuts \(host.stats.governorQueueCuts)/\(host.stats.governorSevereCuts)/\(host.stats.governorLossCuts)"
                print(gov + (host.contentPaused ? " PAUSED" : ""))
            }
            if sampling && !host.contentPaused && host.stats.governorRate > 0 && t >= nextGovernorSampleUS {
                nextGovernorSampleUS = t + 100_000
                governorSamples.append(host.stats.governorRate)
            }
            if link.bottleneck != nil && t >= nextBacklogSampleUS {
                nextBacklogSampleUS = t + 10_000
                backlogSamplesUS.append(link.bottleneckBacklogUS)
            }
            if sampling && t >= nextCoverageSampleUS {
                nextCoverageSampleUS = t + 16_000
                coverageSamples += 1
                coverageVideoTiles += viewer.overlayVisibleTileCount
            }
        }
    }

    host.start(nowUS: 0)
    drive(untilUS: 300_000)
    guard host.state == .running && viewer.state == .running else { throw BenchError("handshake failed") }
    if let captureHz {
        guard host.captureFramesPerSecond == captureHz else { throw BenchError("capture rate negotiation failed") }
        print("  retimed capture: \(captureHz) Hz (virtual time)")
    }
    if opts.has("prefer-sharpness") || opts.has("prefer-smoothness") {
        // The Viewer's Moving content preference (QUALITY preference 1 or 2),
        // over the link, before the first region forms.
        let sharp = opts.has("prefer-sharpness")
        viewer.sendQualityPolicy(presentedScalePct: 100, floor: 0, preferSharpness: sharp,
                                 preferSmoothness: !sharp && opts.has("prefer-smoothness"))
        drive(untilUS: link.nowUS + 300_000)
    }

    let frameBuf = UnsafeMutableRawBufferPointer.allocate(byteCount: width * height * 4, alignment: 16_384)
    defer { frameBuf.deallocate() }
    var lastFrame = [UInt8](repeating: 0, count: width * height * 4)
    var rects: [DirtyRect] = []
    var baseTS: UInt64?
    var frames = 0
    var replayStartUS = link.nowUS + 16_000
    sampling = true

    // Time to exact: once the screen stops changing for `stillGapUS`, how
    // long until the viewer shows the host's frame exactly (canvas
    // byte-identical, no video over it), plus user-visible perceptual (`<= JND`
    // score 24) and visible RGB-exact (`overlay + canvas`) milestones on 8-bit
    // video sessions. Checked every 50 ms of virtual time inside each still
    // period.
    let stillGapUS: UInt64 = 500_000
    let trackPerceptualMilestones = !colorMode.is10Bit && videoMode != nil
    let evalGrid = TileGrid(width: width, height: height)
    var exactAfterUS: [UInt64] = []
    var perceptualAfterUS: [UInt64] = []
    var visibleExactAfterUS: [UInt64] = []
    var stillPeriods = 0
    func viewerPresentedExact() -> Bool {
        viewer.withPresentSources { canvas, overlay, showsOverlay in
            lastFrame.withUnsafeBytes { expected -> Bool in
                guard canvas.count == expected.count,
                      let expBase = expected.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let canvasBase = canvas.baseAddress?.assumingMemoryBound(to: UInt8.self)
                else { return false }
                guard let overlayBase = overlay?.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    return memcmp(canvasBase, expBase, expected.count) == 0
                }
                if viewer.overlayVisibleTileCount == evalGrid.count {
                    return memcmp(overlayBase, expBase, expected.count) == 0
                }
                let rowBytes = width * 4
                for idx in 0..<evalGrid.count {
                    let (x0, y0, tw, th) = evalGrid.rect(of: idx)
                    let shownBase = showsOverlay(idx) ? overlayBase : canvasBase
                    let spanBytes = tw * 4
                    for r in 0..<th {
                        let off = (y0 + r) * rowBytes + x0 * 4
                        if memcmp(shownBase + off, expBase + off, spanBytes) != 0 {
                            return false
                        }
                    }
                }
                return true
            }
        } ?? false
    }
    func viewerExact() -> Bool {
        if viewer.overlayVisibleTileCount == 0 {
            return viewer.withCanvas { canvas in
                lastFrame.withUnsafeBytes { expected in
                    canvas.count == expected.count
                        && memcmp(canvas.baseAddress, expected.baseAddress, expected.count) == 0
                }
            } ?? false
        }
        guard host.hasSettledPersistentVideoRegion, link.pendingVideoCount == 0 else {
            return false
        }
        return viewerPresentedExact()
    }
    func viewerPerceptualStatus(needJND: Bool, needVisibleExact: Bool) -> (jndSettled: Bool, visibleExact: Bool) {
        guard trackPerceptualMilestones, (needJND || needVisibleExact) else {
            return (!needJND, !needVisibleExact)
        }
        return viewer.withPresentSources { canvas, overlay, showsOverlay in
            lastFrame.withUnsafeBytes { expected -> (Bool, Bool) in
                guard canvas.count == expected.count,
                      let expBase = expected.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let canvasBase = canvas.baseAddress?.assumingMemoryBound(to: UInt8.self)
                else { return (false, false) }
                let overlayBase = overlay?.baseAddress?.assumingMemoryBound(to: UInt8.self)
                let rowBytes = width * 4
                var allJND = true
                var allVisibleExact = true
                for idx in 0..<evalGrid.count {
                    let (x0, y0, tw, th) = evalGrid.rect(of: idx)
                    let shownBase: UnsafePointer<UInt8>
                    if showsOverlay(idx), let ov = overlayBase {
                        shownBase = ov
                    } else {
                        shownBase = canvasBase
                    }
                    let s = benchPerceptualTile64Score(
                        expectedBase: expBase,
                        shownBase: shownBase,
                        rowBytes: rowBytes,
                        x0: x0, y0: y0, tw: tw, th: th,
                        onlyExactCheck: !needJND || !allJND
                    )
                    if s > 0 {
                        allVisibleExact = false
                        if s > HostEngine.perceptualJNDScore {
                            allJND = false
                        }
                        if (!needJND || !allJND) && (!needVisibleExact || !allVisibleExact) {
                            return (allJND, allVisibleExact)
                        }
                    }
                }
                return (allJND, allVisibleExact)
            }
        } ?? (false, false)
    }
    /// Drives to `untilUS`; if the gap from `stillSinceUS` is a still period,
    /// records when the viewer became perceptually settled, visible-exact, and
    /// canvas-exact within it.
    func driveStill(since stillSinceUS: UInt64, untilUS: UInt64) {
        guard frames > 0, untilUS > stillSinceUS, untilUS - stillSinceUS >= stillGapUS else {
            drive(untilUS: untilUS)
            return
        }
        stillPeriods += 1
        var gotJND = !trackPerceptualMilestones
        var gotVisExact = !trackPerceptualMilestones
        while link.nowUS < untilUS {
            if !gotJND || !gotVisExact {
                let st = viewerPerceptualStatus(needJND: !gotJND, needVisibleExact: !gotVisExact)
                if !gotJND && st.jndSettled {
                    perceptualAfterUS.append(link.nowUS - stillSinceUS)
                    gotJND = true
                }
                if !gotVisExact && st.visibleExact {
                    visibleExactAfterUS.append(link.nowUS - stillSinceUS)
                    gotVisExact = true
                }
            }
            if viewerExact() {
                let elapsed = link.nowUS - stillSinceUS
                if !gotJND { perceptualAfterUS.append(elapsed); gotJND = true }
                if !gotVisExact { visibleExactAfterUS.append(elapsed); gotVisExact = true }
                exactAfterUS.append(elapsed)
                break
            }
            drive(untilUS: min(untilUS, link.nowUS + 50_000))
        }
        drive(untilUS: untilUS)
    }
    var lastFeedUS = link.nowUS

    // --pause-at s: the Viewer's window hides at that point of the trace
    // (PAUSE_HINT 1, §4.10) for --pause-s seconds of virtual time, then shows
    // again (PAUSE_HINT 0); the trace's clock stops meanwhile, so the screen
    // picks up where it left off.
    var pauseAtUS: UInt64? = opts.has("pause-at") ? UInt64(opts.int("pause-at", 0)) * 1_000_000 : nil
    let pauseUS = UInt64(opts.int("pause-s", 120)) * 1_000_000
    var resumedAtUS: UInt64?
    let frameLimit = opts.has("frames") ? opts.int("frames", 0) : Int.max
    // --repeat n: the trace n times over, end to end (a longer session); each
    // pass starts 50 ms after the last ended, its first frame fully scanned.
    var reader = reader
    var passesLeft = opts.int("repeat", 1) - 1
    var passBaseTS: UInt64?, passOffsetUS: UInt64 = 0, lastTraceUS: UInt64 = 0
    var passStartFrame = 0
    // --skip n: each pass starts at the trace's frame n, fully scanned.
    let skip = opts.int("skip", 0)
    func skipFrames(_ reader: ScapReader) throws {
        for _ in 0..<skip {
            guard try reader.skimFrame() != nil else { throw BenchError("--skip past the trace's end") }
        }
    }
    try skipFrames(reader)
    while frames < frameLimit {
        guard var meta = try reader.readFrame(rects: &rects, into: frameBuf) else {
            guard passesLeft > 0 else { break }
            passesLeft -= 1
            reader = try openTrace(traceName)
            try skipFrames(reader)
            passBaseTS = nil
            passStartFrame = frames
            passOffsetUS = lastTraceUS + 50_000
            continue
        }
        if colorMode.is10Bit { convertBGRA8ToRGB10A2InPlace(frameBuf, hdrPQ: colorMode.isHDR) }
        let firstOfPass = passBaseTS == nil
        let passBase = passBaseTS ?? meta.timestampUS
        passBaseTS = passBase
        let base = baseTS ?? meta.timestampUS
        baseTS = base
        let elapsedUS = captureHz.map { UInt64(frames - passStartFrame) * 1_000_000 / $0 } ?? (meta.timestampUS &- passBase)
        meta.timestampUS = base + passOffsetUS + elapsedUS
        lastTraceUS = meta.timestampUS - base
        if firstOfPass && (passOffsetUS > 0 || skip > 0) { rects.removeAll() }
        if let at = pauseAtUS, meta.timestampUS &- base >= at {
            pauseAtUS = nil
            driveStill(since: lastFeedUS, untilUS: replayStartUS + at)
            print("  paused at \(String(format: "%.1f", Double(link.nowUS) / 1e6)) s (trace \(at / 1_000_000) s) for \(pauseUS / 1_000_000) s")
            viewer.setContentPaused(true)
            drive(untilUS: link.nowUS + pauseUS)
            viewer.setContentPaused(false)
            resumedAtUS = link.nowUS
            replayStartUS += pauseUS
            lastFeedUS = link.nowUS
        }
        driveStill(since: lastFeedUS, untilUS: replayStartUS + (meta.timestampUS &- base))
        lastFeedUS = link.nowUS
        lastFrame.withUnsafeMutableBytes { dst in
            dst.copyMemory(from: UnsafeRawBufferPointer(frameBuf))
        }
        let e0 = DispatchTime.now().uptimeNanoseconds
        host.encodeTick(frame: UnsafeRawBufferPointer(frameBuf), bytesPerRow: width * 4,
                        dirtyRects: rects.isEmpty ? nil : rects,
                        captureTimestampUS: meta.timestampUS, nowUS: link.nowUS)
        let e1 = DispatchTime.now().uptimeNanoseconds
        timings.hostEncode &+= e1 &- e0
        timings.encodeSamplesUS.append(Double(e1 &- e0) / 1000)
        drainVTOutput()
        frames += 1
    }

    sampling = false
    // §7 settle: keep ticking the encoder on the final frame until quiescent.
    var settled = false
    var sinceEncodeMS = 16
    var finalExactUS: UInt64?
    var finalPerceptualUS: UInt64?
    var finalVisibleExactUS: UInt64?
    for _ in 0..<(opts.int("settle-s", 60) * 1000) {
        if frames > 0 && (link.nowUS - lastFeedUS) % 50_000 < 1_000 {
            let elapsed = link.nowUS - lastFeedUS
            if trackPerceptualMilestones && (finalPerceptualUS == nil || finalVisibleExactUS == nil) {
                let st = viewerPerceptualStatus(
                    needJND: finalPerceptualUS == nil,
                    needVisibleExact: finalVisibleExactUS == nil
                )
                if finalPerceptualUS == nil && st.jndSettled { finalPerceptualUS = elapsed }
                if finalVisibleExactUS == nil && st.visibleExact { finalVisibleExactUS = elapsed }
            }
            if finalExactUS == nil && viewerExact() {
                if trackPerceptualMilestones {
                    if finalPerceptualUS == nil { finalPerceptualUS = elapsed }
                    if finalVisibleExactUS == nil { finalVisibleExactUS = elapsed }
                }
                finalExactUS = elapsed
            }
        }
        if sinceEncodeMS >= 16 {
            host.encodeTick(frame: UnsafeRawBufferPointer(frameBuf), bytesPerRow: width * 4,
                            dirtyRects: nil, captureTimestampUS: link.nowUS, nowUS: link.nowUS)
            drainVTOutput()
            sinceEncodeMS = 0
            let videoSettled = host.activeVideoRegionCount == 0
                || (host.hasSettledPersistentVideoRegion && link.pendingVideoCount == 0)
            if host.openBatchCount == 0 && host.stats.lastTickQualifiedTiles == 0
                && videoSettled && host.pendingRepaintTiles == 0
                && host.pendingLossyTiles == 0
                && !host.keyframeInFlight
                && link.pendingDatagramCount == 0 {
                if frames > 0 {
                    let elapsed = link.nowUS - lastFeedUS
                    if trackPerceptualMilestones && (finalPerceptualUS == nil || finalVisibleExactUS == nil) {
                        let st = viewerPerceptualStatus(
                            needJND: finalPerceptualUS == nil,
                            needVisibleExact: finalVisibleExactUS == nil
                        )
                        if finalPerceptualUS == nil && st.jndSettled { finalPerceptualUS = elapsed }
                        if finalVisibleExactUS == nil && st.visibleExact { finalVisibleExactUS = elapsed }
                    }
                    if finalExactUS == nil && viewerExact() {
                        if trackPerceptualMilestones {
                            if finalPerceptualUS == nil { finalPerceptualUS = elapsed }
                            if finalVisibleExactUS == nil { finalVisibleExactUS = elapsed }
                        }
                        finalExactUS = elapsed
                    }
                }
                settled = true
                break
            }
        }
        drive(untilUS: link.nowUS + 1_000)
        sinceEncodeMS += 1
    }

    let identical: Bool
    if host.hasSettledPersistentVideoRegion {
        identical = viewerPresentedExact()
    } else {
        identical = viewer.withCanvas { canvas in
            lastFrame.withUnsafeBytes { expected in
                canvas.count == expected.count
                    && memcmp(canvas.baseAddress, expected.baseAddress, expected.count) == 0
            }
        } ?? false
    }

    if !identical {
        // Divergence forensics: which tiles differ, and what does each side
        // believe about them?
        let grid = TileGrid(width: width, height: height)
        var divergent: [Int] = []
        var tileBuf = [UInt8](repeating: 0, count: 64 * 64 * 4)
        var frameTileBuf = [UInt8](repeating: 0, count: 64 * 64 * 4)
        viewer.withPresentSources { canvas, overlay, showsOverlay in
            lastFrame.withUnsafeBytes { expected in
                for idx in 0..<grid.count {
                    let (x, y, tw, th) = grid.rect(of: idx)
                    let n = tw * th * 4
                    let shown = (showsOverlay(idx) && overlay != nil) ? overlay! : canvas
                    tileBuf.withUnsafeMutableBytes { d in
                        _ = TileOps.extract(src: shown, bytesPerRow: width * 4, x: x, y: y, tw: tw, th: th, into: d)
                    }
                    frameTileBuf.withUnsafeMutableBytes { d in
                        _ = TileOps.extract(src: expected, bytesPerRow: width * 4, x: x, y: y, tw: tw, th: th, into: d)
                    }
                    if !tileBuf[0..<n].elementsEqual(frameTileBuf[0..<n]) {
                        divergent.append(idx)
                    }
                }
            }
        }
        print("  DIVERGENT TILES: \(divergent.count) of \(grid.count)")
        for idx in divergent.prefix(5) {
            let (x, y, tw, th) = grid.rect(of: idx)
            let n = tw * th * 4
            var canvasHash: UInt64 = 0
            viewer.withCanvas { canvas in
                tileBuf.withUnsafeMutableBytes { d in
                    _ = TileOps.extract(src: canvas, bytesPerRow: width * 4, x: x, y: y, tw: tw, th: th, into: d)
                }
                canvasHash = tileBuf[0..<n].withUnsafeBytes { XXH64.hash($0) }
            }
            let frameHash = lastFrame.withUnsafeBytes { expected -> UInt64 in
                frameTileBuf.withUnsafeMutableBytes { d in
                    _ = TileOps.extract(src: expected, bytesPerRow: width * 4, x: x, y: y, tw: tw, th: th, into: d)
                }
                return frameTileBuf[0..<n].withUnsafeBytes { XXH64.hash($0) }
            }
            let acked = host.ackedHash(forTile: idx)
            let inflight = host.inflight(forTile: idx)
            let shadowHash = host.debugShadowHash(forTile: idx)
            print("    tile \(idx) (\(x),\(y) \(tw)x\(th)): frameHash=\(String(frameHash, radix: 16)) "
                + "canvasHash=\(String(canvasHash, radix: 16)) acked=\(String(acked, radix: 16)) "
                + "shadow=\(String(shadowHash, radix: 16)) "
                + "inflight=\(String(inflight.hash, radix: 16))/\(inflight.seq)")
        }
        print("  viewer: skipped \(viewer.stats.recordsSkipped)  malformed \(viewer.stats.malformedDatagrams)  "
            + "received \(viewer.stats.datagramsReceived)")
    }

    let virtualS = Double(link.nowUS) / 1_000_000
    print("""
    replay (full loop): \(traceName)
      geometry: \(width)x\(height), \(frames) frames, \(String(format: "%.1f", virtualS)) s virtual
      faults: drop \(faults.dropPermille / 10)%  dup \(faults.dupPermille / 10)%  \
    reorder \(faults.reorderPermille / 10)%  latency \(faults.latencyMinUS / 1000)-\(faults.latencyMaxUS / 1000) ms  \
    seed \(faults.seed)
      datagrams: sent \(host.stats.datagramsSent)  dropped \(link.droppedDatagrams)  \
    duplicated \(link.duplicatedDatagrams)  bytes \(formatBytes(host.stats.bytesOut))
      viewer: applied \(viewer.stats.recordsApplied)  stale \(viewer.stats.recordsStale)  \
    acks \(viewer.stats.acksSent)  lossy tiles \(host.stats.lossyTilesSent)/\(viewer.stats.lossyTilesApplied)
      video: regions formed \(host.stats.videoRegionsFormed) dissolved \(host.stats.videoRegionsDissolved)  \
    frames \(host.stats.videoFramesSent)  video bytes \(formatBytes(host.stats.videoBytesSent))  \
    viewer applied \(viewer.stats.videoFramesApplied)  undecodable \(viewer.stats.videoDecodeFailures)  \
    sync requests \(viewer.stats.videoSyncRequests) (answered \(host.stats.videoSyncRequestSyncs))  \
    gate skips: backlog \(host.stats.videoBacklogSkips) pacing \(host.stats.videoPacingSkips) encoder-full \(host.stats.videoEncoderFullSkips)  \
    link: \(host.linkReports) reports, capacity \(String(format: "%.2f", Double(host.linkCapacityBytesPerSecond * 8) / 1e6)) Mbit/s  \
    regions without AV1 (thin link) \(host.stats.videoRegionsWithoutAV1)  codec upgrades \(host.stats.videoCodecUpgrades)\(host.stats.videoCodecStepDowns > 0 ? "  step-downs \(host.stats.videoCodecStepDowns)" : "")\(host.stats.videoCeilingRestarts > 0 ? "  ceiling restarts \(host.stats.videoCeilingRestarts)" : "")\(host.stats.videoContentSwaps > 0 ? "  content swaps \(host.stats.videoContentSwaps)" : "")  \
    auto-scale \(autoScaleUS.map { String(format: "at %.1f s", Double($0) / 1e6) } ?? "never")  \
    \(host.stats.videoStreamAborts > 0 || host.stats.videoRung2Fallbacks > 0 ? "aborts \(host.stats.videoStreamAborts) (rung1 \(host.stats.videoRung1Recoveries) rung2 \(host.stats.videoRung2Fallbacks) restarts \(host.stats.videoStallRestarts))  " : "")\
    gate at end: rate \(String(format: "%.2f", Double(host.videoRate.rate * 8) / 1e6)) Mbit/s, \
    \(host.videoRate.linkMeasurements) link measurements, \(host.videoRate.backoffs) backoffs, \
    startup cap \(host.videoRate.startupCap.map { String(format: "%.1f Mbit/s", Double($0) / 1e6) } ?? "none")
      video coverage: \(String(format: "%.1f", coverageSamples == 0 ? 0 : 100 * Double(coverageVideoTiles) / Double(coverageSamples * TileGrid(width: width, height: height).count)))% of screen-time on video  \
    handoffs: reveal \(host.stats.overlayHandoffReveals)  record \(host.stats.overlayHandoffRecords)  \
    re-sharpens \(host.stats.videoRefreshes)\
    \(host.stats.crispTicksHeldLossless > 0 || host.stats.crispVideoFormations > 0 ? "  crisp LAN: held \(host.stats.crispTicksHeldLossless) formed \(host.stats.crispVideoFormations) (B:\(host.stats.crispFormBytes) T:\(host.stats.crispFormTiles) E:\(host.stats.crispFormEncode) BP:\(host.stats.crispFormBackpressure))" : "")
      rate: \(opts.has("limit-mbit") ? "limit \(opts.int("limit-mbit", 25)) Mbit/s" : "auto")  \
    governor \(String(format: "%.3f", Double(host.stats.governorRate) / 1e6)) MB/s at end  \
    tiles deferred \(host.stats.governorDeferredTiles)
      settled: \(settled)   canvas byte-identical: \(identical)
    """)
    // What a bandwidth experiment compares: where the bytes went, how deep
    // the bottleneck queued, and how long a still screen took to be exact.
    let videoDeltaBytes = host.stats.videoBytesSent - host.stats.videoSyncBytesSent
    print("  bytes: tiles \(formatBytes(host.stats.tileBytesOut))  video \(formatBytes(videoDeltaBytes))  "
          + "video sync frames \(formatBytes(host.stats.videoSyncBytesSent))  "
          + "striped keyframes \(formatBytes(host.stats.keyframeBytesSent))")
    if let bottleneck = link.bottleneck {
        let sorted = backlogSamplesUS.sorted()
        let p95 = sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, sorted.count * 95 / 100)]
        print("  link: \(String(format: "%.1f", Double(bottleneck.bytesPerSecond) * 8 / 1e6)) Mbit/s, "
              + "buffer \(formatBytes(bottleneck.bufferBytes))  queue p95 \(p95 / 1000) ms  "
              + "worst \((sorted.last ?? 0) / 1000) ms  datagrams dropped \(link.bottleneckDroppedDatagrams)")
    }
    // The tile governor over the trace (§4.9; DESIGN's #143 case): where its
    // rate sat and what cut it.
    let govSorted = governorSamples.sorted()
    func govAt(_ p: Double) -> String {
        govSorted.isEmpty ? "-" : String(format: "%.2f", Double(govSorted[min(govSorted.count - 1, Int(Double(govSorted.count) * p))]) / 1e6)
    }
    print("  governor while frames played (MB/s): min \(govAt(0)) p10 \(govAt(0.1)) p50 \(govAt(0.5)) max \(govAt(1))  "
          + "cuts: queue \(host.stats.governorQueueCuts) severe \(host.stats.governorSevereCuts) loss \(host.stats.governorLossCuts) "
          + "(held \(host.stats.governorQueueHolds))"
          + (faults.powerSaveWakeMaxUS > 0 ? "  power-save wakes \(link.powerSaveWakes)" : "")
          + (resumedAtUS.map { r in "  auto-scale after the resume: " + (autoScaleUS.map { $0 >= r ? String(format: "%.1f s", Double($0 - r) / 1e6) : "before it" } ?? "never") } ?? ""))
    let exact = exactAfterUS.sorted()
    let exactP50 = exact.isEmpty ? "-" : "\(exact[exact.count / 2] / 1000) ms"
    let exactMax = exact.isEmpty ? "-" : "\(exact.last! / 1000) ms"
    print("  time to exact: \(exact.count)/\(stillPeriods) still periods exact  p50 \(exactP50)  max \(exactMax)  "
          + "after the last frame \(finalExactUS.map { "\($0 / 1000) ms" } ?? "never")")
    if trackPerceptualMilestones {
        let jnd = perceptualAfterUS.sorted()
        let jndP50 = jnd.isEmpty ? "-" : "\(jnd[jnd.count / 2] / 1000) ms"
        let jndMax = jnd.isEmpty ? "-" : "\(jnd.last! / 1000) ms"
        let vis = visibleExactAfterUS.sorted()
        let visP50 = vis.isEmpty ? "-" : "\(vis[vis.count / 2] / 1000) ms"
        let visMax = vis.isEmpty ? "-" : "\(vis.last! / 1000) ms"
        print("  time to perceptual (<= JND): \(jnd.count)/\(stillPeriods) still periods  p50 \(jndP50)  max \(jndMax)  "
              + "after the last frame \(finalPerceptualUS.map { "\($0 / 1000) ms" } ?? "never")")
        print("  time to visible-exact (RGB): \(vis.count)/\(stillPeriods) still periods  p50 \(visP50)  max \(visMax)  "
              + "after the last frame \(finalVisibleExactUS.map { "\($0 / 1000) ms" } ?? "never")")
    }
    if host.stats.gscLosslessSettleFrames > 0 || host.stats.gscLosslessSettlesCompleted > 0 {
        print("  gsc4 in-stream lossless settle: \(host.stats.gscLosslessSettleFrames) q=1 slice(s) · "
              + "\(host.stats.gscLosslessSettlesCompleted) exact settle(s) · "
              + "persistent settled \(host.hasSettledPersistentVideoRegion)")
    }
    if host.stats.perceptualSettlesScored > 0 {
        print("  perceptual settle: \(host.stats.perceptualSettlesScored) dissolves scored · "
              + "tier1 \(host.stats.perceptualTier1TilesScheduled) tiles · "
              + "tier2 \(host.stats.perceptualTier2TilesScheduled) tiles "
              + "(\(host.stats.perceptualOverlayExactTilesScheduled) overlay-exact)")
    }
    func ms(_ ns: UInt64) -> String { String(format: "%.1f ms", Double(ns) / 1e6) }
    let sortedEnc = timings.encodeSamplesUS.sorted()
    func pct(_ p: Double) -> Double {
        sortedEnc.isEmpty ? 0 : sortedEnc[min(sortedEnc.count - 1, Int(Double(sortedEnc.count) * p))]
    }
    print("""
      cpu host:   encode \(ms(timings.hostEncode)) (p50 \(Int(pct(0.5))) µs, p95 \(Int(pct(0.95))) µs)  \
    control/ACK \(ms(timings.hostControl))  tick \(ms(timings.hostTick))
      cpu viewer: datagrams \(ms(timings.viewerDatagram))  video \(ms(timings.viewerVideo))  \
    control \(ms(timings.viewerControl))  tick \(ms(timings.viewerTick))
    """)
    if isRealAsyncVideo {
        print(score.summary(videoBytes: host.stats.videoBytesSent))
        if score.rgbEvery > 0 { print(score.rgbSummary()) }
        print(score.decodeTimeSummary)
        try presentation?.measure(width: width, height: height, colorMode: colorMode, everyMS: presentEveryMS)
        if !ownDecoders.isEmpty {
            let st = ownDecoders.map(\.stats)
            func sum(_ f: (OwnAV1RegionDecoder.Stats) -> UInt64) -> Double { Double(st.map(f).reduce(0, +)) / 1e6 }
            let (n, k) = (st.map(\.framesShown).reduce(0, +), st.map(\.keyFramesShown).reduce(0, +))
            func each(_ total: Double, _ count: Int) -> String { count == 0 ? "-" : String(format: "%.2f", total / Double(count)) }
            print("  own decoder: \(ownDecoders.count) started, \(n) frames shown (\(k) key), \(st.map(\.failures).reduce(0, +)) failed · "
                  + "ms a frame: key decode \(each(sum(\.keyDecodeNS), k)) + conversion \(each(sum(\.keyConvertNS), k)) · "
                  + "inter decode \(each(sum(\.decodeNS) - sum(\.keyDecodeNS), n - k)) + conversion \(each(sum(\.convertNS) - sum(\.keyConvertNS), n - k))")
        }
        if !gscDecoders.isEmpty {
            let st = gscDecoders.map(\.stats)
            func sum(_ f: (GSCRegionDecoder.Stats) -> UInt64) -> Double { Double(st.map(f).reduce(0, +)) / 1e6 }
            let n = st.map(\.framesShown).reduce(0, +)
            let k = st.map(\.keyFramesShown).reduce(0, +)
            let m = st.map(\.metalFramesShown).reduce(0, +)
            let fails = st.map(\.failures).reduce(0, +)
            func each(_ total: Double, _ count: Int) -> String { count == 0 ? "-" : String(format: "%.2f", total / Double(count)) }
            print("  gsc4 decoder: \(gscDecoders.count) started, \(n) frames shown (\(k) key, \(m) metal), \(fails) failed · "
                  + "ms a frame: key \(each(sum(\.keyTotalNS), k)) · inter \(each(sum(\.totalNS) - sum(\.keyTotalNS), n - k)) "
                  + "(cpu parse \(each(sum(\.cpuParseNS), n)) + gpu \(each(sum(\.gpuExecNS), n)))")
        }
        if videoFaults.active {
            print(videoFaults.summary + " · sync requests ignored by the Host \(host.stats.videoSyncRequestsIgnored)"
                  + " · stream resets the Host saw \(host.stats.videoChannelResets)")
        }
        if videoMode == "hybrid" {
            let (qs, keys, keyQ) = hybridLog.lock.withLock { (hybridLog.qindex.sorted(), hybridLog.keys, hybridLog.keyQindex) }
            func at(_ p: Double) -> Int { qs.isEmpty ? -1 : qs[min(qs.count - 1, Int(Double(qs.count) * p))] }
            print("  hybrid: \(qs.count) frames, \(keys) key frames at qindex \(keyQ) · qindex p10 \(at(0.1)) p50 \(at(0.5)) p90 \(at(0.9)) max \(qs.last ?? -1)")
        }
        let (gqs, gkeys, gkeyQ, ggpuS, gencS) = gscLog.lock.withLock {
            (gscLog.qs.sorted(), gscLog.keys, gscLog.keyQs, gscLog.gpuExecS, gscLog.encodeS)
        }
        if !gqs.isEmpty {
            func at(_ p: Double) -> Int { gqs[min(gqs.count - 1, Int(Double(gqs.count) * p))] }
            let n = Double(gqs.count)
            print(String(format: "  gsc4: %d frames, %d key frames at q %@ · q p10 %d p50 %d p90 %d max %d · gpu %.2f ms/f · total %.2f ms/f",
                         gqs.count, gkeys, "\(gkeyQ)", at(0.1), at(0.5), at(0.9), gqs.last ?? -1,
                         ggpuS / n * 1000, gencS / n * 1000))
        }
        print("  \(videoMode!): \(vtPipeline.submits) submits took \(ms(vtPipeline.submitNS)) of host encode  "
              + "waited \(ms(vtPipeline.waitNS)) for output (max \(ms(vtPipeline.maxWaitNS)) at one step)  "
              + "stalls \(vtPipeline.stalls)")
    }
    if opts.has("golden") && !(settled && identical) {
        throw BenchError("golden check FAILED" + (viewerFailure.map { " (viewer failed: \($0))" } ?? ""))
    }
}

/// VideoToolbox in the virtual-time loop. VT encodes on its own threads, and
/// the VideoRegionEncoder contract puts each delivery on the engine's
/// confining queue. Here that is the main thread, which drives the host, the
/// link and the viewer, so deliveries go to the main queue and `drain()` runs
/// them, waiting in real time until every submitted frame is back. Virtual
/// time never advances past an encode still in flight: whatever the CPU
/// load, a frame lands at its submit's virtual instant, as with the mock.
///
/// The loop used to hand VT a private callback queue and sleep 0.5 ms per
/// virtual millisecond. That ran `videoEncoderDelivered` on a second thread,
/// concurrently with the main thread's engine calls and the link's event
/// queue (a data race on both), and let encoder latency under load slide
/// frames arbitrarily far along virtual time.
final class BenchVTPipeline {
    /// `--max-qp`: the frame-QP ceiling (HEVC scale) in place of the
    /// default, for every encoder made after it's set.
    var defaultMaxFrameQP: Int?
    /// `--min-encoder-cap`: the encoder's bitrate cap never goes under this
    /// (bits/s); the send gate still decides what goes.
    var minEncoderCap: Int?
    /// Frames submitted to an encoder and not yet delivered.
    fileprivate(set) var outstanding = 0
    /// Drains that gave up on an encoder that never answered.
    private(set) var stalls = 0
    /// Real time spent waiting for VT.
    private(set) var waitNS: UInt64 = 0
    private(set) var maxWaitNS: UInt64 = 0
    /// Time inside VT's submit (the pixel-buffer copy and EncodeFrame) —
    /// part of the host's encode time.
    fileprivate(set) var submitNS: UInt64 = 0
    fileprivate(set) var submits = 0
    /// What the Viewer was given (`ReplayVideoScore`).
    var score: ReplayVideoScore?
    static let stallLimitNS: UInt64 = 5_000_000_000

    func drain() {
        dispatchPrecondition(condition: .onQueue(.main))
        let start = DispatchTime.now().uptimeNanoseconds
        var waited: UInt64 = 0
        repeat {
            // Runs the main queue's pending blocks (VT's deliveries); while
            // frames are outstanding, sleeps until the next one arrives.
            _ = RunLoop.main.run(mode: .default,
                                 before: Date(timeIntervalSinceNow: outstanding > 0 ? 0.01 : 0))
            waited = DispatchTime.now().uptimeNanoseconds &- start
        } while outstanding > 0 && waited < Self.stallLimitNS
        if outstanding > 0 {
            stalls += 1
            outstanding = 0
        }
        waitNS &+= waited
        maxWaitNS = max(maxWaitNS, waited)
    }
}

/// An asynchronous encoder (VideoToolbox HEVC, libaom AV1) delivering to
/// the main queue, counting submits against deliveries for
/// `BenchVTPipeline.drain()`. Both deliver exactly once per submit (an empty
/// frame for a failed encode) until `stop()`.
final class BenchPipelinedEncoder: VideoRegionEncoder {
    private let inner: any VideoRegionEncoder
    private let pipeline: BenchVTPipeline
    private var pending = 0
    /// The submits' real times, and what the target was (`ReplayVideoScore`).
    private var submittedNS: [UInt64] = []
    private var width = 0, height = 0, level = 0
    private var colorMode: ColorMode = .sRGB8
    private var cap: Int?

    init(_ inner: any VideoRegionEncoder, _ pipeline: BenchVTPipeline) {
        self.inner = inner
        self.pipeline = pipeline
        if let qp = pipeline.defaultMaxFrameQP { inner.setMaxFrameQP(qp) }
    }

    var codecID: UInt8 { inner.codecID }
    @discardableResult
    func setLatencyPriority(_ on: Bool) -> Bool { inner.setLatencyPriority(on) }
    var maxPendingFrames: Int { inner.maxPendingFrames }
    var adaptiveEffortTier: Int { inner.adaptiveEffortTier }
    var isComputeOverloaded: Bool { inner.isComputeOverloaded }
    var recentFrameUS: Int { inner.recentFrameUS }
    var needsPostMotionRefine: Bool { inner.needsPostMotionRefine }
    var refinesSoonAfterMotion: Bool { inner.refinesSoonAfterMotion }
    var supportsInStreamLosslessSettle: Bool { inner.supportsInStreamLosslessSettle }
    var needsLosslessSettle: Bool { inner.needsLosslessSettle }
    var remainingInexactSuperblocks32: Int { inner.remainingInexactSuperblocks32 }

    func start(width: Int, height: Int,
               onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
        (self.width, self.height) = (width, height)
        return inner.start(width: width, height: height) { [weak self] data, sync, config in
            if let self, self.pending > 0 {
                self.pending -= 1
                self.pipeline.outstanding = max(0, self.pipeline.outstanding - 1)
                let t0 = self.submittedNS.isEmpty ? DispatchTime.now().uptimeNanoseconds : self.submittedNS.removeFirst()
                self.pipeline.score?.delivered(source: ObjectIdentifier(self), data, latency: Double(DispatchTime.now().uptimeNanoseconds &- t0) / 1e9)
            }
            onFrame(data, sync, config)
        }
    }

    func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
        encode(bgra: bgra, forceSync: forceSync, timeUS: timeUS, changed: nil)
    }

    /// (the engine's change map goes on to the encoder, as the Host's does)
    func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64, changed: UnsafeBufferPointer<UInt8>?) {
        pending += 1
        pipeline.outstanding += 1
        pipeline.score?.submitted(source: ObjectIdentifier(self), bgra: bgra, width: width, height: height, timeUS: timeUS,
                                  target: AV1Rate.target(base: AV1Rate.baseBitrate(width: width, height: height, tenBit: colorMode.is10Bit),
                                                         level: level, cap: cap))
        let t0 = DispatchTime.now().uptimeNanoseconds
        submittedNS.append(t0)
        inner.encode(bgra: bgra, forceSync: forceSync, timeUS: timeUS, changed: changed)
        pipeline.submitNS &+= DispatchTime.now().uptimeNanoseconds &- t0
        pipeline.submits += 1
    }

    func setQualityLevel(_ level: Int) {
        self.level = level
        inner.setQualityLevel(level)
    }
    func setBitrateCap(_ bitsPerSecond: Int?) {
        cap = bitsPerSecond.map { max($0, pipeline.minEncoderCap ?? 0) }
        inner.setBitrateCap(cap)
    }
    func setMaxFrameQP(_ qp: Int?) { inner.setMaxFrameQP(qp ?? pipeline.defaultMaxFrameQP) }
    var pendingMaxFrameQPChange: Int { inner.pendingMaxFrameQPChange }
    func setSmoothMotion(_ on: Bool) { inner.setSmoothMotion(on) }
    func setPreferSharpness(_ on: Bool) { inner.setPreferSharpness(on) }
    func setReducedFrames(_ allowed: Bool) { inner.setReducedFrames(allowed) }
    func setCompactSyncRecovery(_ on: Bool) { inner.setCompactSyncRecovery(on) }
    func noteRefreshSync() { inner.noteRefreshSync() }
    @discardableResult
    func armProgressiveLosslessSettle(maxWakeSuperblocks32: Int) -> Bool {
        inner.armProgressiveLosslessSettle(maxWakeSuperblocks32: maxWakeSuperblocks32)
    }
    func armInitialStartupRefineIfNeeded() -> Bool { inner.armInitialStartupRefineIfNeeded() }
    func setColorMode(_ mode: ColorMode) {
        colorMode = mode
        inner.setColorMode(mode)
    }
    func setTargetFrameRate(_ hz: Int) { inner.setTargetFrameRate(hz) }
    func scorePerceptualTiles(bgra: UnsafeRawBufferPointer, bytesPerRow: Int,
                              into scores: UnsafeMutableBufferPointer<UInt16>) -> Bool {
        inner.scorePerceptualTiles(bgra: bgra, bytesPerRow: bytesPerRow, into: scores)
    }

    /// The stopped encoder drops deliveries still queued.
    func stop() {
        pipeline.outstanding = max(0, pipeline.outstanding - pending)
        for _ in 0..<pending { pipeline.score?.dropped(source: ObjectIdentifier(self)) }
        submittedNS = []
        pending = 0
        inner.stop()
    }
}

@inline(__always)
private func benchIsqrtU64(_ n: UInt64) -> UInt32 {
    if n < 2 { return UInt32(n) }
    let shift = (63 - n.leadingZeroBitCount) & ~1
    var bit: UInt64 = 1 << shift
    var rem = n
    var res: UInt64 = 0
    while bit != 0 {
        let cand = res + bit
        res >>= 1
        if rem >= cand {
            rem -= cand
            res += bit
        }
        bit >>= 2
    }
    return UInt32(res)
}

/// Exact integer HVS contrast-masked `YCoCg-R` `64×64` tile scorer matching
/// `rust/gpu-codec/src/color.rs::score_single_tile_64` and Metal `k_enc_score_tiles_64` bit-for-bit.
private func benchPerceptualTile64Score(
    expectedBase: UnsafePointer<UInt8>,
    shownBase: UnsafePointer<UInt8>,
    rowBytes: Int,
    x0: Int,
    y0: Int,
    tw: Int,
    th: Int,
    onlyExactCheck: Bool
) -> UInt16 {
    guard tw > 0, th > 0 else { return 0 }
    let spanBytes = tw * 4
    var byteIdentical = true
    for r in 0..<th {
        let off = (y0 + r) * rowBytes + x0 * 4
        if memcmp(expectedBase + off, shownBase + off, spanBytes) != 0 {
            byteIdentical = false
            break
        }
    }
    if byteIdentical { return 0 }

    if onlyExactCheck {
        for r in 0..<th {
            let off = (y0 + r) * rowBytes + x0 * 4
            for x in 0..<tw {
                let p = off + x * 4
                if expectedBase[p] != shownBase[p]
                    || expectedBase[p + 1] != shownBase[p + 1]
                    || expectedBase[p + 2] != shownBase[p + 2] {
                    return 1
                }
            }
        }
        return 0
    }

    var tileMaxRGBErr: UInt32 = 0
    var maxB8Masked: UInt32 = 0
    var sumB8Masked: UInt64 = 0
    var numB8: UInt32 = 0

    let subRows = (th + 7) / 8
    let subCols = (tw + 7) / 8
    var prevRowSY = (Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0))

    for by in 0..<subRows {
        let py0 = y0 + by * 8
        let bh = min(8, (y0 + th) - py0)
        for bx in 0..<subCols {
            let px0 = x0 + bx * 8
            let bw = min(8, (x0 + tw) - px0)

            var b8ErrSum: UInt32 = 0
            var b8MaxPE: UInt32 = 0
            var sumDY: Int32 = 0
            var sumDCo: Int32 = 0
            var sumDCg: Int32 = 0
            var flatPairs: UInt32 = 0
            var activePairs: UInt32 = 0
            var texGradSum: UInt32 = 0
            prevRowSY = (0, 0, 0, 0, 0, 0, 0, 0)

            withUnsafeMutableBytes(of: &prevRowSY) { rawSlots in
                let prevSlots = rawSlots.bindMemory(to: Int32.self)
                for ly in 0..<bh {
                    let rowOff = (py0 + ly) * rowBytes
                    var prevSY: Int32 = 0
                    for lx in 0..<bw {
                        let si = rowOff + (px0 + lx) * 4
                        let sb = Int32(expectedBase[si])
                        let sg = Int32(expectedBase[si + 1])
                        let sr = Int32(expectedBase[si + 2])
                        let sco = sr - sb
                        let st = sb + (sco >> 1)
                        let scg = sg - st
                        let sy = st + (scg >> 1)

                        let rb = Int32(shownBase[si])
                        let rg = Int32(shownBase[si + 1])
                        let rr = Int32(shownBase[si + 2])
                        let rco = rr - rb
                        let rt = rb + (rco >> 1)
                        let rcg = rg - rt
                        let ry = rt + (rcg >> 1)

                        let dr = UInt32((sr - rr).magnitude)
                        let dg = UInt32((sg - rg).magnitude)
                        let db = UInt32((sb - rb).magnitude)
                        let pxMax = max(dr, max(dg, db))
                        if pxMax > tileMaxRGBErr { tileMaxRGBErr = pxMax }

                        let dy = sy - ry
                        let dco = sco - rco
                        let dcg = scg - rcg
                        sumDY &+= dy
                        sumDCo &+= dco
                        sumDCg &+= dcg

                        let neutralSrc = (sco.magnitude + scg.magnitude) <= 12
                        let wCo: UInt32 = neutralSrc ? 3 : 1
                        let wCg: UInt32 = neutralSrc ? 4 : 2
                        let pe = 4 &* UInt32(dy * dy) &+ wCo &* UInt32(dco * dco) &+ wCg &* UInt32(dcg * dcg)
                        b8ErrSum &+= pe
                        if pe > b8MaxPE { b8MaxPE = pe }

                        if lx > 0 {
                            let gh = UInt32((sy - prevSY).magnitude)
                            if gh <= 2 {
                                flatPairs &+= 1
                            } else if gh >= 8 {
                                activePairs &+= 1
                            }
                            texGradSum &+= min(gh, 64)
                        }
                        if ly > 0 {
                            let gv = UInt32((sy - prevSlots[lx]).magnitude)
                            if gv <= 2 {
                                flatPairs &+= 1
                            } else if gv >= 8 {
                                activePairs &+= 1
                            }
                            texGradSum &+= min(gv, 64)
                        }
                        prevSY = sy
                        prevSlots[lx] = sy
                    }
                }
            }

            let npix = UInt32(bw * bh)
            let npairs = UInt32(bw * max(0, bh - 1) + max(0, bw - 1) * bh)
            let maskQ8: UInt32
            if npairs == 0 || flatPairs * 4 >= npairs {
                if npairs > 0 && flatPairs * 2 >= npairs && activePairs >= 4 {
                    maskQ8 = 320
                } else {
                    maskQ8 = 256
                }
            } else {
                let meanGrad = texGradSum / npairs
                maskQ8 = (256 * 12) / (12 + meanGrad)
            }

            let mseX16 = UInt32((UInt64(b8ErrSum) * 4) / UInt64(npix))
            let dcX16: UInt32
            if npairs == 0 || flatPairs * 2 >= npairs {
                let dy64 = Int64(sumDY)
                let dco64 = Int64(sumDCo)
                let dcg64 = Int64(sumDCg)
                let dcNum = UInt64(dy64 * dy64) * 4
                    + UInt64(dco64 * dco64) * 6
                    + UInt64(dcg64 * dcg64) * 6
                let denom = UInt64(npix) * UInt64(npix)
                dcX16 = UInt32(dcNum / denom)
            } else {
                dcX16 = 0
            }
            let peakX16 = b8MaxPE >> 1
            let rawB8 = mseX16 &+ dcX16 &+ (peakX16 >> 2)
            let maskedB8 = UInt32((UInt64(rawB8) * UInt64(maskQ8)) >> 8)
            if maskedB8 > maxB8Masked { maxB8Masked = maskedB8 }
            sumB8Masked &+= UInt64(maskedB8)
            numB8 &+= 1
        }
    }

    if tileMaxRGBErr == 0 { return 0 }
    let meanB8 = numB8 > 0 ? UInt32(sumB8Masked / UInt64(numB8)) : 0
    let tileEnergy = (UInt64(maxB8Masked) + UInt64(meanB8)) * 16
    let s = min(UInt32(UInt16.max), max(1, benchIsqrtU64(tileEnergy)))
    return UInt16(s)
}
