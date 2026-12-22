public import Foundation
public import GlassActCore
import AV1Core
public import GlassActAV1
public import GlassActWire
import Accelerate
import Metal
import QuartzCore

/// Video regions (§4.6): AV1 from the Metal/CPU hybrid encoder (`AV1HybridEncoder`): the Host's
/// AV1 (`HostVideoEncoders`), and the bench's `replay --video hybrid`.
///
/// - **Aim**: link-adaptive share of `AV1Rate.baseBitrate`, quality ladder and link cap
///   (`AV1Rate.target`): 40 % at ≤ 3.5 Mbit/s cap (keeping bursts small on thin links,
///   where 40 % delivers more frames), ramping linearly to 70 % at ≥ 10 Mbit/s or uncapped (so
///   fast Wi-Fi / LAN is not pinned at 8 Mbit/s = 40 % of the 20 Mbit/s base); `smoothTargetPercent`
///   (60 %) under smooth motion. The frame-QP ceiling maps to libaom's quantizer scale and on to
///   qindex (34 → 42 → 168), the smooth ceiling quantizer 60 (qindex 240). `HybridRateController`
///   turns that into each picture's qindex, budgeting by the pictures' capture times.
/// - **Pipeline**: BGRA → I420 on the caller's queue (`I420Converter`, full range BT.709: what the
///   Viewer's decoder makes of the encoder's sequence header), or with `chroma444` → planar 4:4:4
///   (`YCbCr444Converter`, full range BT.709, as the High-profile stream's header signals), then
///   the picture is pushed into the encoder's stream (`AV1HybridEncoder.submit`), which returns at
///   once: its copies, analysis, closed loop, filters and write run on the encoder's own queues and
///   threads, and the frame comes back on `callbackQueue` as soon as its bitstream exists. A
///   picture with no successor comes out without waiting for one; one submitted while the last
///   is being finished is analyzed beside it.
/// - **Contract**: one delivery per `encode` (empty when it failed; after a failure the next
///   picture starts a new stream with a key frame); `forceSync` and a region's first picture are
///   key frames; the config (`av1C`) goes with the first frame, built from its sequence header
///   (every key frame of a region carries the same one). Any even size, and sizes that change
///   between starts.
/// - **One encoder for the process** (`Shared`): the hybrid's kernels compile once, and regions
///   form and dissolve often. Its calls run on one serial queue, so a region's stream ends there
///   before the next one's starts; only the region that started last may submit. The first
///   `start` compiles them, on the caller's queue, unless `prepare()` already has on its own:
///   the Host prepares at launch and offers the encoder only once `isReady`, so a region never
///   waits on the compile.
///
/// Concurrency (`@unchecked Sendable`): the region's state belongs to the caller's queue (the
/// engine's); the rate controller is shared with the encoder's begin queue and writer threads
/// under `rateLock`; the encoder is confined to `Shared.control`.
///
/// ## Deviations
/// - Reduced frames scale each picture's planes into new arrays on the caller's queue
///   (vImage, ~3 ms at 5K), and measure the half-size round trip's loss on a queue of their own.
/// - Full-size 4:2:0 pictures reuse ref-counted shared `MTLBuffer` triples (`Shared.PlanePool` /
///   `AV1HybridEncoder.PooledPlanes`) with incremental sub-rect `I420Converter.convertRect` and
///   zero-copy binding into `AV1MetalEncoder` on 64×64-aligned regions; 4:4:4 pictures and reduced
///   frames still allocate per-picture plane arrays, and `AV1HybridEncoder` still allocates per
///   picture internally (its Deviations).
public final class HybridRegionEncoder: VideoRegionEncoder, @unchecked Sendable {
    /// An Apple-silicon GPU that runs the encoder's kernels.
    public static var isAvailable: Bool { AV1ShaderSource.hasCapableGPU }

    /// Compiles the encoder's kernels (makes the process's encoder) on a queue of its own, once;
    /// `isReady` says when it's done, and `done` (on that queue) how it went: false where the
    /// encoder isn't available or its kernels didn't compile.
    public static func prepare(done: (@Sendable (_ ready: Bool) -> Void)? = nil) {
        guard isAvailable else {
            done?(false)
            return
        }
        guard Shared.preparation.begin(done) else { return }
        // User-initiated so Apple-silicon Macs compile the Metal pipelines on Performance cores
        // instead of stalling for 100+ s on E-cores under `.utility`.
        DispatchQueue.global(qos: .userInitiated).async {
            Shared.preparation.end(ready: Shared.instance != nil)
        }
    }

    /// The process's encoder exists: its kernels compiled (`prepare()`, or a region's `start`).
    public static var isReady: Bool { Shared.preparation.isReady }
    /// Short GPU/compile summary once `isReady` (e.g. `"Apple M1, mma on, 12.4 s"`), for Host logs.
    public static var readinessSummary: String? { Shared.preparation.summary }
    public var codecID: UInt8 { VideoCodec.av1 }

    /// Fixed aim override (percent of target and link cap) for bench experiments (`--av1-target-pct`);
    /// `nil` (default) uses `adaptiveTargetPercent(forCap:)`: 40 % at ≤ 3.5 Mbit/s cap, ramping
    /// linearly to 70 % at ≥ 10 Mbit/s or uncapped. Under smooth motion, `smoothTargetPercent` and
    /// `smoothQuantizerCeiling` take precedence.
    public var targetPercent: Int?
    public var smoothTargetPercent = 60
    public var smoothQuantizerCeiling = 60
    public static let lowLinkTargetPercent = 40
    public static let highLinkTargetPercent = 70
    public static let lowLinkCapBps = 3_500_000
    public static let highLinkCapBps = 10_000_000
    /// Ultra-thin `< 350 kbps` regime (`~200 kbps` Wi-Fi / shaper): with 12–15 fps
    /// coalesced motion pacing, aim at 75 % of `vcap` (`~1.1–1.7 KB/frame`), allow
    /// `maxQindex = 192` without `reducedCeilingOffset` inflation, budget sync
    /// frames to `≤ 0.8 s`, and engage ½×½ `ReducedFrames` on sync/heavy churn.
    public static let ultraThinCapBps = 350_000
    public static let ultraThinRampEndCapBps = 600_000
    public static let ultraThinTargetPercent = 75
    public static let ultraThinMaxQindex = 192
    public static let compactRecoveryMaxQindex = 252
    public static let ultraThinKeyLinkUS: UInt64 = 800_000
    public static let compactRecoveryMaxSyncBytes = 20_000
    /// Experiment: libaom's quantizer ceiling (0–63) instead of the frame-QP mapping; nil = the mapping.
    public var quantizerCeiling: Int?
    /// Experiments: the controller's key frame budget, qindex floor and complexity prior (nil: its defaults).
    public var keyBudgetUS: UInt64?
    public var keyLinkUS: UInt64?
    public var minQindex: Int?
    public var useKeyComplexity = true
    /// Bench: every picture at this qindex (key frames `keyFrameQindexDelta` finer, fast ones
    /// coarser, as `av1seq` codes them), no rate control.
    public var fixedQindex: Int?
    /// Bench: the encoder's settings for each stream, before it starts (on the encoder's queue).
    public var configure: (@Sendable (AV1HybridEncoder) -> Void)?
    /// Bench: each frame as it's written (the encoder's thread), whether it's a key frame, and its
    /// submit-to-frame time in seconds.
    public var onWritten: (@Sendable (_ frame: AV1HybridEncoder.Frame, _ key: Bool, _ seconds: Double) -> Void)?
    /// Runtime-adaptive effort and pipeline depth (`AdaptiveEffortPolicy`; on by default).
    /// Fast Macs stay in Tier 0 (unchanged defaults); slower or loaded GPUs step up automatically.
    public var adaptsEffort = true
    /// Test hook: overrides `AV1ShaderSource.isBaseApple7GPU` when seeding `AdaptiveEffortPolicy` on `start`.
    var isBaseApple7OverrideForTesting: Bool?

    private let callbackQueue: DispatchQueue
    /// Full range, BT.709 matrix: how VideoToolbox's AV1 decoder (the Viewer's) shows the encoder's
    /// streams. Their sequence header says BT.601, full range, sRGB transfer, BT.709 primaries; the
    /// decoder takes the range and, measured, a BT.709 matrix: text at qindex 8 comes back at
    /// 50.8 dB luma PSNR against the capture this way, 38.6 converted BT.601 full, 31.4 as libaom
    /// converts (BT.709 video range); photos 55.8 against 44.6 (replay, `--hybrid-colour`).
    private let converter: I420Converter?
    /// A 4:4:4 stream (AV1's High profile, the hybrid's 4:4:4 inter frames): pictures converted
    /// with the full chroma (`YCbCr444Converter`), an av1C saying so (`AV1Config.build444`), and
    /// the rate controller's 4:4:4 models. Our decoder (`OwnAV1RegionDecoder`) shows it;
    /// VideoToolbox can't. No Viewer is offered it yet: the bench's (`replay --chroma 444`).
    public let chroma444: Bool
    private let converter444: YCbCr444Converter?
    // the caller's queue
    private var colorMode: ColorMode = .sRGB8
    private var targetFrameRate = 0
    private var width = 0
    private var height = 0
    private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
    private var shared: Shared?
    /// This region's stream on the shared encoder (`Shared.owner`).
    private var token = 0
    /// This region's streams, counted: a failure restarts the stream only if it came from the
    /// current one (a picture submitted before the restart fails in the old one too).
    private var epoch = 0
    private var restartNext = false
    private var baseBitrate = 20_000_000
    private var qualityLevel = 0
    private var bitrateCap: Int?
    private var maxFrameQP = VTHEVCRegionEncoder.defaultMaxFrameQP
    private var smoothMotion = false
    private var preferSharpness = false
    private var compactSyncRecovery = false
    private var refreshSyncPending = false
    // `rateLock`: the controller, and the frames' submit times
    private let rateLock = NSLock()
    private var rate = HybridRateController(bitsPerSecond: 8_000_000)
    private var submitted: [(time: Double, tier: Int)] = []
    private var configSent = false
    /// Reduced frames (`ReducedFramesPolicy`), under `rateLock`: the policy, fed by the current
    /// stream's frames.
    private var reducedPolicy = ReducedFramesPolicy()
    /// Runtime-adaptive effort (`AdaptiveEffortPolicy`), under `rateLock`: fed by every written
    /// frame of the current stream.
    private var effortPolicy = AdaptiveEffortPolicy()
    /// `epoch` and coded frame geometry as the frames' thread sees them, under `rateLock`.
    private var streamEpoch = 0
    private var streamSuperblocks = 0
    private var streamPixels = 0
    // the caller's queue: the Viewer shows reduced frames (`setReducedFrames`), and the current
    // stream's coded size (the region's, or half of it each way)
    private var reducedAllowed = false
    private var codedWidth = 0
    private var codedHeight = 0
    /// Reduced frames: a margin measurement under way, and pictures since the last (the caller's
    /// queue); the last one's result, until a picture takes it (`rateLock`).
    private var marginInFlight = false
    private var picturesSinceMargin = 0
    private var roundTripMSE: Double?
    /// Change-history ring (`encodeQueue`-confined) for incremental I420 conversion into
    /// recycled `PlanePool` buffers: maps `frameID -> (fromID, changed superblocks)`.
    private var lastSubmittedID: UInt64 = 0
    private var changeHistory: [(id: UInt64, from: UInt64, changed: [UInt8])] = []
    private static let maxChangeHistory = 12

    /// `callbackQueue` must be the host engine's confining queue (the VideoRegionEncoder threading
    /// contract).
    public init(callbackQueue: DispatchQueue, colour: I420Converter.Colour = .bt709Full, chroma444: Bool = false) {
        self.callbackQueue = callbackQueue
        self.chroma444 = chroma444
        converter = chroma444 ? nil : I420Converter(colour)
        converter444 = chroma444 ? YCbCr444Converter() : nil
        if chroma444 { rate = HybridRateController(bitsPerSecond: 8_000_000, inter: HybridRateController.defaultInter444, key: HybridRateController.defaultKey444) }
    }

    public func setColorMode(_ mode: ColorMode) {
        colorMode = mode
        if width > 0 && height > 0 {
            baseBitrate = AV1Rate.baseBitrate(width: width, height: height, tenBit: colorMode.is10Bit)
            applyRate()
        }
    }

    public func setTargetFrameRate(_ hz: Int) {
        targetFrameRate = hz
    }

    private var tenBitColorDescription: AV1HybridEncoder.ColorDescription? {
        switch colorMode {
        case .sRGB8, .p3_8:
            return nil
        case .p3_10:
            // Display P3 primaries (12), sRGB transfer (13), BT.709 matrix (1), full range.
            return AV1HybridEncoder.ColorDescription(primaries: 12, transfer: 13, matrix: 1, fullRange: true)
        case .p3HDR10:
            // Display P3 primaries (12), ST 2084 PQ transfer (16), BT.2020 NCL matrix (9), full range.
            return AV1HybridEncoder.ColorDescription(primaries: 12, transfer: 16, matrix: 9, fullRange: true)
        }
    }

    private var tenBitConverter: I420_10Converter {
        colorMode.isHDR ? I420_10Converter(.bt2020Full) : I420_10Converter(.bt709Full)
    }

    public func start(width: Int, height: Int,
                      onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
        guard Self.isAvailable, !(chroma444 && colorMode.is10Bit),
              colorMode.is10Bit || converter != nil || converter444 != nil,
              width > 0, height > 0, width & 1 == 0, height & 1 == 0,
              let shared = Shared.instance else { return false }
        self.width = width
        self.height = height
        (codedWidth, codedHeight) = (width, height)
        picturesSinceMargin = Self.marginEvery
        marginInFlight = false
        self.onFrame = onFrame
        self.shared = shared
        baseBitrate = AV1Rate.baseBitrate(width: width, height: height, tenBit: colorMode.is10Bit)
        applyRate()
        let now = CACurrentMediaTime()
        let remembered = adaptsEffort ? shared.rememberedEffort() : nil
        let isBaseApple7 = adaptsEffort && (isBaseApple7OverrideForTesting ?? AV1ShaderSource.isBaseApple7GPU)
        rateLock.withLock {
            rate.restart()
            submitted = []
            configSent = false
            reducedPolicy = ReducedFramesPolicy()
            effortPolicy = AdaptiveEffortPolicy(isBaseApple7: isBaseApple7, pixels: width * height)
            if let remembered {
                effortPolicy.seed(from: remembered.policy, previousPixels: remembered.pixels,
                                  newPixels: width * height, now: now)
            }
            roundTripMSE = nil
        }
        token = shared.claim()
        restartNext = false
        refreshSyncPending = false
        lastSubmittedID = 0
        changeHistory.removeAll(keepingCapacity: true)
        startStream()
        return true
    }

    public func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
        encode(bgra: bgra, forceSync: forceSync, timeUS: timeUS, changed: nil)
    }

    /// A frame dropped before the stream got it: the next frame's change map (the engine's, since
    /// the frame it passed before) isn't since the picture the stream had last, so it isn't passed.
    private var changesBroken = false

    public func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64, changed: UnsafeBufferPointer<UInt8>?) {
        let changes = changesBroken ? nil : changed.map { Array($0) }
        changesBroken = true  // (until this frame reaches the stream)
        guard let shared, colorMode.is10Bit || converter != nil || converter444 != nil, onFrame != nil else { return }
        let (w, h) = (width, height)
        let (cw, ch) = chroma444 ? (w, h) : (w / 2, h / 2)
        // reduced frames: a run that ended goes back to the region's size (a new stream); disabled on 10-bit.
        let (policy, effortSnapshot): (ReducedFramesPolicy?, AdaptiveEffortPolicy?) =
            reducedAllowed && !chroma444 && !colorMode.is10Bit
            ? rateLock.withLock { (reducedPolicy, effortPolicy) }
            : (nil, nil)
        let sharpLocked = preferSharpness || maxFrameQP < VTHEVCRegionEncoder.defaultMaxFrameQP
        let ultraThinBandwidth = !sharpLocked
            && (compactSyncRecovery || (bitrateCap.map { $0 <= Self.ultraThinCapBps } ?? false))
        var reduceNow = policy != nil && codedWidth != w
        if let policy, reduceNow, !ultraThinBandwidth, policy.leavesReduced { reduceNow = false }

        var y: [UInt8] = [], u: [UInt8] = [], v: [UInt8] = []
        var fullPooled: AV1HybridEncoder.PooledPlanes?

        if colorMode.is10Bit {
            let yLen = w * h, uLen = cw * ch, vLen = cw * ch
            let sbCols = (w + 63) / 64, sbRows = (h + 63) / 64, sbCount = sbCols * sbRows
            guard let slot = shared.planePool.take(device: shared.device, yLen: yLen, uLen: uLen, vLen: vLen, bitDepth: 10) else {
                deliverNothing()
                return
            }
            let newID = AV1HybridEncoder.Picture.newID()
            let convertPlan: [UInt8]? = {
                guard slot.heldID != 0, lastSubmittedID != 0,
                      let cur = changes, cur.count == sbCount
                else { return nil }
                var union = cur
                var at = lastSubmittedID
                for _ in 0...Self.maxChangeHistory {
                    if at == slot.heldID { return union }
                    guard let step = changeHistory.last(where: { $0.id == at }),
                          step.changed.count == sbCount else { return nil }
                    for i in 0..<sbCount where step.changed[i] != 0 { union[i] = 1 }
                    at = step.from
                }
                return nil
            }()
            let yDst = slot.yBuf.contents().assumingMemoryBound(to: UInt16.self)
            let uDst = slot.uBuf.contents().assumingMemoryBound(to: UInt16.self)
            let vDst = slot.vBuf.contents().assumingMemoryBound(to: UInt16.self)
            let conv10 = tenBitConverter
            let ok: Bool
            if let plan = convertPlan {
                ok = Self.convertIncremental10(converter: conv10, rgb10a2: bgra, width: w, height: h,
                                               sbCols: sbCols, sbRows: sbRows, plan: plan,
                                               yDst: yDst, uDst: uDst, vDst: vDst)
            } else {
                ok = conv10.convert(rgb10a2: bgra, width: w, height: h, y: yDst, u: uDst, v: vDst)
            }
            guard ok else {
                shared.planePool.put(yBuf: slot.yBuf, uBuf: slot.uBuf, vBuf: slot.vBuf,
                                     yLen: yLen, uLen: uLen, vLen: vLen, bitDepth: 10, heldID: 0)
                lastSubmittedID = 0
                changeHistory.removeAll(keepingCapacity: true)
                deliverNothing()
                return
            }
            if let cur = changes, cur.count == sbCount, lastSubmittedID != 0 {
                changeHistory.append((id: newID, from: lastSubmittedID, changed: cur))
                if changeHistory.count > Self.maxChangeHistory { changeHistory.removeFirst() }
            } else {
                changeHistory.removeAll(keepingCapacity: true)
            }
            lastSubmittedID = newID
            let pool = shared.planePool
            fullPooled = AV1HybridEncoder.PooledPlanes(
                yBuf: slot.yBuf, uBuf: slot.uBuf, vBuf: slot.vBuf,
                yLen: yLen, uLen: uLen, vLen: vLen, bitDepth: 10, frameID: newID
            ) { yBuf, uBuf, vBuf, fid in
                pool.put(yBuf: yBuf, uBuf: uBuf, vBuf: vBuf, yLen: yLen, uLen: uLen, vLen: vLen, bitDepth: 10, heldID: fid)
            }
        } else if let converter444 {
            y = [UInt8](unsafeUninitializedCapacity: w * h) { _, n in n = w * h }
            u = [UInt8](unsafeUninitializedCapacity: cw * ch) { _, n in n = cw * ch }
            v = [UInt8](unsafeUninitializedCapacity: cw * ch) { _, n in n = cw * ch }
            let ok = y.withUnsafeMutableBytes { yp in
                u.withUnsafeMutableBytes { up in
                    v.withUnsafeMutableBytes { vp in
                        converter444.convert(bgra: bgra, width: w, height: h, y: yp.baseAddress!, u: up.baseAddress!, v: vp.baseAddress!)
                    }
                }
            }
            guard ok else {
                deliverNothing()
                return
            }
        } else if let converter {
            let yLen = w * h, uLen = cw * ch, vLen = cw * ch
            let sbCols = (w + 63) / 64, sbRows = (h + 63) / 64, sbCount = sbCols * sbRows
            guard let slot = shared.planePool.take(device: shared.device, yLen: yLen, uLen: uLen, vLen: vLen) else {
                deliverNothing()
                return
            }
            let newID = AV1HybridEncoder.Picture.newID()
            let convertPlan: [UInt8]? = {
                guard slot.heldID != 0, lastSubmittedID != 0,
                      let cur = changes, cur.count == sbCount
                else { return nil }
                var union = cur
                var at = lastSubmittedID
                for _ in 0...Self.maxChangeHistory {
                    if at == slot.heldID { return union }
                    guard let step = changeHistory.last(where: { $0.id == at }),
                          step.changed.count == sbCount else { return nil }
                    for i in 0..<sbCount where step.changed[i] != 0 { union[i] = 1 }
                    at = step.from
                }
                return nil
            }()
            let yDst = slot.yBuf.contents(), uDst = slot.uBuf.contents(), vDst = slot.vBuf.contents()
            let ok: Bool
            if let plan = convertPlan {
                ok = Self.convertIncremental(converter: converter, bgra: bgra, width: w, height: h,
                                             sbCols: sbCols, sbRows: sbRows, plan: plan,
                                             yDst: yDst, uDst: uDst, vDst: vDst)
            } else {
                ok = converter.convert(bgra: bgra, width: w, height: h, y: yDst, u: uDst, v: vDst)
            }
            guard ok else {
                shared.planePool.put(yBuf: slot.yBuf, uBuf: slot.uBuf, vBuf: slot.vBuf,
                                     yLen: yLen, uLen: uLen, vLen: vLen, heldID: 0)
                lastSubmittedID = 0
                changeHistory.removeAll(keepingCapacity: true)
                deliverNothing()
                return
            }
            if let cur = changes, cur.count == sbCount, lastSubmittedID != 0 {
                changeHistory.append((id: newID, from: lastSubmittedID, changed: cur))
                if changeHistory.count > Self.maxChangeHistory { changeHistory.removeFirst() }
            } else {
                changeHistory.removeAll(keepingCapacity: true)
            }
            lastSubmittedID = newID
            let pool = shared.planePool
            fullPooled = AV1HybridEncoder.PooledPlanes(
                yBuf: slot.yBuf, uBuf: slot.uBuf, vBuf: slot.vBuf,
                yLen: yLen, uLen: uLen, vLen: vLen, frameID: newID
            ) { yBuf, uBuf, vBuf, fid in
                pool.put(yBuf: yBuf, uBuf: uBuf, vBuf: vBuf, yLen: yLen, uLen: uLen, vLen: vLen, heldID: fid)
            }
        }
        // reduced frames: ultra-thin bandwidth / Rung 1 compact sync recovery, sustained
        // compute overload at the fastest effort tier (4× fewer superblocks on slower GPUs,
        // snapping back when motion pauses), or a soft-video run whose half-size round trip
        // loses less than its coding.
        if policy != nil, !reduceNow, ultraThinBandwidth, w >= 640, h >= 360 {
            let heavyChurn: Bool = {
                guard let cur = changes, !cur.isEmpty else { return true }
                var dirty = 0
                for b in cur where b != 0 { dirty += 1 }
                return dirty * 4 >= cur.count
            }()
            if compactSyncRecovery || forceSync || heavyChurn || (policy?.run ?? 0) >= 1 {
                reduceNow = true
            }
        }
        if let policy, !reduceNow,
           let effort = effortSnapshot, adaptsEffort,
           policy.entersReducedForCompute(effortTier: effort.tier,
                                          interWorkMS: effort.interWorkMS,
                                          regionWidth: w,
                                          preferSharpness: sharpLocked) {
            reduceNow = true
        } else if let policy, !reduceNow, policy.wantsMargin {
            // (measured off this queue, every `marginEvery` pictures of a run: the last one's
            // result decides)
            let measured = rateLock.withLock { () -> Double? in defer { roundTripMSE = nil }; return roundTripMSE }
            if let measured { reduceNow = policy.entersReduced(resampleMSE: measured) }
            picturesSinceMargin += 1
            if !reduceNow, !marginInFlight, picturesSinceMargin >= Self.marginEvery {
                picturesSinceMargin = 0
                marginInFlight = true
                let (w, h, pooledRef, lumaArr) = (width, height, fullPooled, y)
                Self.marginQueue.async { [weak self] in
                    let mse: Double?
                    if let pooledRef {
                        mse = withExtendedLifetime(pooledRef) {
                            let ptr = UnsafeBufferPointer(
                                start: pooledRef.yBuf.contents().assumingMemoryBound(to: UInt8.self),
                                count: pooledRef.yLen)
                            return Self.halfRoundTripMSE(ptr, width: w, height: h)
                        }
                    } else {
                        mse = Self.halfRoundTripMSE(lumaArr, width: w, height: h)
                    }
                    guard let self else { return }
                    self.rateLock.withLock { self.roundTripMSE = mse }
                    self.callbackQueue.async { [weak self] in self?.marginInFlight = false }
                }
            }
        } else {
            picturesSinceMargin = Self.marginEvery  // (a run's first chance measures at once)
        }
        let sizeChanges = reduceNow != (codedWidth != w)
        if sizeChanges {
            (codedWidth, codedHeight) = reduceNow ? (Self.half(w), Self.half(h)) : (w, h)
        }
        if restartNext || sizeChanges {
            restartNext = false
            let reduced = codedWidth != w
            if reduced && sizeChanges { reducedStreams += 1 }
            startStream()  // (a key frame: the stream's first)
            rateLock.withLock {
                rate.restart()
                reducedPolicy.started(reduced: reduced)
                roundTripMSE = nil
            }
            if sizeChanges { applyRate() }
        }
        let picture: AV1HybridEncoder.Picture
        if codedWidth != w {
            let small: [[UInt8]]?
            if let fullPooled {
                small = withExtendedLifetime(fullPooled) {
                    Self.downscale(
                        pointers: [fullPooled.yBuf.contents(), fullPooled.uBuf.contents(), fullPooled.vBuf.contents()],
                        from: [(w, h), (cw, ch), (cw, ch)],
                        to: [(codedWidth, codedHeight), (codedWidth / 2, codedHeight / 2), (codedWidth / 2, codedHeight / 2)])
                }
            } else {
                small = Self.downscale([y, u, v], from: [(w, h), (cw, ch), (cw, ch)],
                                       to: [(codedWidth, codedHeight), (codedWidth / 2, codedHeight / 2), (codedWidth / 2, codedHeight / 2)])
            }
            guard let small else {
                deliverNothing()
                return
            }
            reducedPictures += 1
            picture = AV1HybridEncoder.Picture(y: small[0], u: small[1], v: small[2],
                                               width: codedWidth, height: codedHeight, chroma444: chroma444,
                                               changed: nil)
        } else if let fullPooled {
            // (the engine's frames are the picture's: 64×64s of the frame are the picture's 64×64s,
            // and the conversion is per pixel, 2×2 for 4:2:0's chroma, so an unchanged one converts
            // to the same samples)
            picture = AV1HybridEncoder.Picture(pooled: fullPooled, width: w, height: h, chroma444: false,
                                               changed: !sizeChanges ? changes : nil)
        } else {
            picture = AV1HybridEncoder.Picture(y: y, u: u, v: v, width: codedWidth, height: codedHeight, chroma444: chroma444,
                                               changed: !sizeChanges ? changes : nil)
        }
        changesBroken = false
        let token = token, fixed = fixedQindex
        let effort: AV1HybridEncoder.EffortProfile? = rateLock.withLock {
            let activeTier = adaptsEffort ? effortPolicy.tier : 0
            submitted.append((time: CACurrentMediaTime(), tier: activeTier))
            return adaptsEffort ? effortPolicy.profile : nil
        }
        let recoveringSync = compactSyncRecovery && forceSync
        if recoveringSync {
            compactSyncRecovery = false
            refreshSyncPending = false
            applyRate()
        }
        let refreshingSync = !recoveringSync && refreshSyncPending && forceSync
        if refreshSyncPending {
            refreshSyncPending = false
        }
        let oneShotKeyCeiling: Int? = ((recoveringSync || ultraThinBandwidth)
            && !sharpLocked && quantizerCeiling == nil && !smoothMotion)
            ? Self.compactRecoveryMaxQindex
            : nil
        let oneShotMaxKeyBits: Double? = recoveringSync ? Double(Self.compactRecoveryMaxSyncBytes * 8) : nil
        let chooser = fixed != nil ? nil : rateChooser(timeUS: timeUS, effort: effort,
                                                       oneShotKeyCeiling: oneShotKeyCeiling,
                                                       oneShotMaxKeyBits: oneShotMaxKeyBits,
                                                       isRefreshSync: refreshingSync)
        let callbackQueue = callbackQueue
        shared.control.async { [weak self] in
            guard shared.owner == token else {
                // (another region started since: this one's stream is over)
                callbackQueue.async { [weak self] in self?.deliver([], sync: false, config: nil, token: token) }
                return
            }
            shared.encoder.submit(picture, qindex: fixed ?? HybridRateController.referenceQindex,
                                  forceKey: forceSync, chooser: chooser, effort: effort)
        }
    }

    /// The Viewer shows reduced frames (`WireCaps.videoReducedFrames`): runs of video whose
    /// content is softer than the region may be coded at half size (`ReducedFramesPolicy`).
    public func setReducedFrames(_ allowed: Bool) {
        guard allowed != reducedAllowed else { return }
        reducedAllowed = allowed
        // (the stream under way measures its frames' coding loss from now on, or stops)
        guard let shared else { return }
        let token = token, measures = allowed && !chroma444 && !colorMode.is10Bit
        shared.control.async {
            guard shared.owner == token else { return }
            shared.encoder.measuresLumaError = measures
        }
    }

    /// Reduced frames: the streams this region started at half size, and the pictures submitted
    /// to them (the bench).
    public private(set) var reducedStreams = 0
    public private(set) var reducedPictures = 0
    /// Reduced frames: a margin measurement is under way, off the caller's queue (tests).
    public var measuringMargin: Bool { marginInFlight }

    public func setQualityLevel(_ level: Int) {
        guard level != qualityLevel else { return }
        qualityLevel = level
        applyRate()
    }

    public func setBitrateCap(_ bitsPerSecond: Int?) {
        bitrateCap = bitsPerSecond
        applyRate()
    }

    public func setMaxFrameQP(_ qp: Int?) {
        maxFrameQP = qp ?? VTHEVCRegionEncoder.defaultMaxFrameQP
        applyRate()
    }

    /// While on, the smooth ceiling and aim replace the frame-QP mapping and `targetPercent`, as
    /// libaom's do.
    public func setSmoothMotion(_ on: Bool) {
        smoothMotion = on
        applyRate()
    }

    public func setPreferSharpness(_ on: Bool) {
        preferSharpness = on
        applyRate()
    }

    public func setCompactSyncRecovery(_ on: Bool) {
        guard on != compactSyncRecovery else { return }
        compactSyncRecovery = on
        applyRate()
    }

    public func noteRefreshSync() {
        refreshSyncPending = true
    }

    /// Three frames may wait on fast Macs (BENCHMARKS "three frames waiting"); drops to 2 or 1
    /// dynamically (`AdaptiveEffortPolicy`) when the encoder falls behind real time so slow GPUs
    /// don't pile up 150–300 ms of extra queue lag.
    public var maxPendingFrames: Int {
        guard adaptsEffort else { return 3 }
        return rateLock.withLock { effortPolicy.maxPendingFrames }
    }

    /// Current adaptive effort tier (0 = standard defaults, 1 = fast, 2 = fastest), for telemetry.
    public var adaptiveEffortTier: Int {
        guard adaptsEffort else { return 0 }
        return rateLock.withLock { effortPolicy.tier }
    }

    /// True once `AdaptiveEffortPolicy` latches sustained Tier-2 compute overload (`>= 85 ms/frame`
    /// across 4 consecutive substantial frames with EWMA `>= 85 ms`), signaling `HostEngine` to
    /// step the live `AV1` region down hitlessly to hardware `HEVC`.
    public var isComputeOverloaded: Bool {
        guard adaptsEffort else { return false }
        return rateLock.withLock { effortPolicy.isComputeOverloaded }
    }

    /// Test hook: configure effort and reduced-frames policies atomically under `rateLock`.
    func configurePoliciesForTesting(_ body: (inout AdaptiveEffortPolicy, inout ReducedFramesPolicy) -> Void) {
        rateLock.withLock { body(&effortPolicy, &reducedPolicy) }
    }

    public func stop() {
        onFrame = nil
        guard let shared else { return }
        self.shared = nil
        let token = token
        shared.control.async {
            guard shared.owner == token else { return }
            shared.encoder.endStream()
            shared.streaming = false
            shared.trimWhenIdle()
        }
    }

    // MARK: - Rate

    /// Link-adaptive target percentage: 40 % on thin links (≤ 3.5 Mbit/s cap, where tighter
    /// bursts deliver more frames) ramping linearly to 70 % at ≥ 10 Mbit/s or uncapped (so
    /// fast Wi-Fi / LAN isn't capped at 8 Mbit/s = 40 % of the 20 Mbit/s base).
    public static func adaptiveTargetPercent(forCap bitrateCap: Int?) -> Int {
        guard let cap = bitrateCap else { return highLinkTargetPercent }
        if cap <= ultraThinCapBps { return ultraThinTargetPercent }
        if cap < ultraThinRampEndCapBps {
            let span = ultraThinRampEndCapBps - ultraThinCapBps
            let drop = ultraThinTargetPercent - lowLinkTargetPercent
            return ultraThinTargetPercent - (cap - ultraThinCapBps) * drop / span
        }
        if cap <= lowLinkCapBps { return lowLinkTargetPercent }
        if cap >= highLinkCapBps { return highLinkTargetPercent }
        let span = highLinkCapBps - lowLinkCapBps
        let delta = highLinkTargetPercent - lowLinkTargetPercent
        return lowLinkTargetPercent + (cap - lowLinkCapBps) * delta / span
    }

    var effectiveTargetPercent: Int {
        if smoothMotion { return smoothTargetPercent }
        if let fixed = targetPercent { return fixed }
        return Self.adaptiveTargetPercent(forCap: bitrateCap)
    }

    /// What the controller aims at: the target's share.
    var aimedBitrate: Int {
        AV1Rate.target(base: baseBitrate, level: qualityLevel, cap: bitrateCap)
            * effectiveTargetPercent / 100
    }

    /// The final qindex's ceiling: AV1 quantizer ceiling, on the qindex scale.
    public var maxQindex: Int {
        let q = quantizerCeiling ?? (smoothMotion ? smoothQuantizerCeiling : AV1Rate.quantizer(forFrameQP: maxFrameQP))
        return q >= 63 ? 255 : 4 * max(0, q)
    }

    /// Reduced frames: how much finer than `maxQindex` a half-size stream's ceiling is. At the
    /// ceiling (no link cap) a half-size picture at the full size's qindex takes ~40 % of its bytes
    /// and loses ~3.5 dB at the region's size; 48 finer it takes about the same bytes for ~1 dB
    /// more (BENCHMARKS "reduced frames for soft video").
    public static let reducedCeilingOffset = 48

    private func applyRate() {
        let reduced = codedWidth != width
        let (bits, key, floor, cap) = (aimedBitrate, keyBudgetUS, minQindex, bitrateCap)
        let sharpLocked = preferSharpness || maxFrameQP < VTHEVCRegionEncoder.defaultMaxFrameQP
        let ultraThin = !sharpLocked && (compactSyncRecovery || (cap.map { $0 <= Self.ultraThinCapBps } ?? false))
        let baseCeiling = (ultraThin && quantizerCeiling == nil && !smoothMotion)
            ? max(maxQindex, Self.ultraThinMaxQindex)
            : maxQindex
        let reducedOffset: Int = if !reduced {
            0
        } else if ultraThin {
            0
        } else if let cap, cap < 1_500_000 {
            max(0, Self.reducedCeilingOffset * (cap - Self.ultraThinCapBps) / (1_500_000 - Self.ultraThinCapBps))
        } else {
            Self.reducedCeilingOffset
        }
        let ceiling = max(1, baseCeiling - reducedOffset)
        let effectiveKeyLink = keyLinkUS ?? (ultraThin ? Self.ultraThinKeyLinkUS : 1_000_000)
        let useComplexity = useKeyComplexity
        rateLock.withLock {
            rate.bitsPerSecond = bits
            rate.linkBitsPerSecond = cap
            rate.keyLinkUS = effectiveKeyLink
            rate.useKeyComplexity = useComplexity
            rate.maxQindex = ceiling
            if let key { rate.keyBudgetUS = key }
            if let floor { rate.minQindex = floor }
        }
    }

    /// The controller's decision for a picture captured at `timeUS`, asked on the encoder's begin queue.
    private func rateChooser(timeUS: UInt64, effort: AV1HybridEncoder.EffortProfile?,
                             oneShotKeyCeiling: Int? = nil,
                             oneShotMaxKeyBits: Double? = nil,
                             isRefreshSync: Bool = false) -> @Sendable (AV1HybridEncoder.PictureInfo) -> Int {
        { [weak self] (info: AV1HybridEncoder.PictureInfo) -> Int in
            guard let self else { return HybridRateController.referenceQindex }
            return self.rateLock.withLock {
                self.rate.keyQindexDelta = effort?.key?.qindexDelta ?? -16
                self.rate.fastQindexDelta = effort?.inter?.qindexDelta ?? 7
                let savedMaxQ = self.rate.maxQindex
                let taperRefresh = isRefreshSync && self.keyLinkUS == nil && self.keyBudgetUS == nil
                if info.key {
                    if let kc = oneShotKeyCeiling { self.rate.maxQindex = max(self.rate.maxQindex, kc) }
                    if let kb = oneShotMaxKeyBits { self.rate.maxKeyTargetBits = kb }
                }
                let q = self.rate.decide(key: info.key, coded: info.coded, fast: info.fast, timeUS: timeUS,
                                         complexity: info.keyComplexity, refresh: taperRefresh)
                if info.key {
                    self.rate.maxQindex = savedMaxQ
                    self.rate.maxKeyTargetBits = nil
                }
                return q
            }
        }
    }

    /// The rate controller's state (the bench).
    public var rateState: HybridRateController { rateLock.withLock { rate } }

    // MARK: - The stream

    /// A new stream on the shared encoder for this region (after its last one, if any, ends).
    private func startStream() {
        guard let shared else { return }
        epoch += 1
        let codedSBs = ((codedWidth + 63) / 64) * ((codedHeight + 63) / 64)
        let codedPixels = codedWidth * codedHeight
        rateLock.withLock {
            streamEpoch = epoch
            streamSuperblocks = codedSBs
            streamPixels = codedPixels
        }
        let token = token, epoch = epoch, configure = configure
        let w = codedWidth
        let stream: (width: Int, height: Int)? = codedWidth != width ? (width, height) : nil
        let measures = reducedAllowed && !chroma444 && !colorMode.is10Bit
        let colorDesc = tenBitColorDescription
        let highRefresh = targetFrameRate > 60
        shared.control.async { [weak self] in
            guard shared.owner == token else { return }
            if shared.streaming { shared.encoder.endStream() }
            let e = shared.encoder
            e.interFrames = true
            e.returnsPlanes = false
            // At high refresh (> 60 Hz, including 5K 120 Hz tandem halves of 1,760–1,840 SBs),
            // lower `newPictureEffort.minSuperblocks` from 2400 to 900 (matching
            // `learnedPruneMinSuperblocks`) so half-5K slices keep fast inter effort instead
            // of dropping back to full RDOQ+CDEF (~75 fps). 60 Hz streams stay bit-identical.
            var effort = AV1HybridEncoder.NewPictureEffort.standard
            if highRefresh { effort.minSuperblocks = 900 }
            e.newPictureEffort = effort
            // eight tile columns, as the encoder was measured (fewer where the picture is narrower)
            let sb128 = (w + 127) / 128
            e.tiling = (min(3, sb128 <= 1 ? 0 : Int(ceil(log2(Double(sb128))))), 0)
            // (reduced frames: coded smaller, shown at the region's size; and each frame's coding
            // loss, which the policy weighs)
            e.streamSize = stream
            e.measuresLumaError = measures
            e.colorDescription = colorDesc
            configure?(e)
            e.startStream { [weak self] _, result in self?.written(result, token: token, epoch: epoch) }
            shared.streaming = true
            shared.streams += 1
        }
    }

    /// A frame (or a failure) from the encoder's thread: the controller learns its size, and it
    /// goes to the caller's queue.
    private func written(_ result: Result<AV1HybridEncoder.Frame, any Error>, token: Int, epoch: Int) {
        let now = CACurrentMediaTime()
        switch result {
        case let .success(frame):
            let key = frame.params.frame_type != UInt8(AV1G_FRAME_INTER)
            let (config, seconds, snapshot): ([UInt8]?, Double, (AdaptiveEffortPolicy, Int)?) = rateLock.withLock {
                if fixedQindex == nil { rate.wrote(bytes: frame.obu.count) }
                let sub = submitted.isEmpty ? (time: now, tier: effortPolicy.tier) : submitted.removeFirst()
                var snap: (AdaptiveEffortPolicy, Int)?
                if epoch == self.streamEpoch {
                    let t = frame.timing
                    let codedShare = max(0, 1 - t.copied - t.copiedGolden)
                    let isReduced = reducedPolicy.reduced
                    reducedPolicy.wrote(key: key, codedShare: codedShare, lumaMSE: t.lumaMSE)
                    if adaptsEffort {
                        effortPolicy.observe(key: key, superblocks: streamSuperblocks, codedShare: codedShare,
                                             timing: t, encodedAtTier: sub.tier,
                                             allowRecovery: !isReduced, now: now)
                        // Persist only full-size snapshots: half-size frames run ~4× faster
                        // and must not overwrite the full-size GPU speed memory.
                        if !isReduced {
                            snap = (effortPolicy, streamPixels)
                        }
                    }
                }
                // the av1C record with the region's first frame (a key frame: its sequence header)
                guard !configSent, key else { return (nil, now - sub.time, snap) }
                let header = AV1Config.sequenceHeaderOBU(inTemporalUnit: frame.obu)
                let config = header.flatMap { chroma444 ? AV1Config.build444(sequenceHeaderOBU: $0) : AV1Config.build(sequenceHeaderOBU: $0) }
                configSent = config != nil
                return (config, now - sub.time, snap)
            }
            if let snapshot, let shared {
                shared.rememberEffort(snapshot.0, pixels: snapshot.1)
            }
            onWritten?(frame, key, seconds)
            let obu = frame.obu
            callbackQueue.async { [weak self] in self?.deliver(obu, sync: key, config: config, token: token) }
        case .failure:
            rateLock.withLock {
                if fixedQindex == nil { rate.failed() }
                if !submitted.isEmpty { submitted.removeFirst() }
            }
            callbackQueue.async { [weak self] in
                guard let self else { return }
                // (the stream is broken from this picture on: every later one in it fails too, and
                // the next picture submitted starts a new one, with a key frame)
                if token == self.token && epoch == self.epoch { self.restartNext = true }
                self.deliver([], sync: false, config: nil, token: token)
            }
        }
    }

    private func deliver(_ data: [UInt8], sync: Bool, config: [UInt8]?, token: Int) {
        guard token == self.token, let onFrame else { return }
        onFrame(data, sync, config)
    }

    // MARK: - Reduced frames

    /// Half a side, even (4:2:0's chroma is half of it again).
    static func half(_ n: Int) -> Int { max(2, (n / 2) & ~1) }

    /// Converts only the changed 64×64 superblocks (`plan[sr * sbCols + sc] != 0`) from
    /// tight BGRA into tight I420 planes, coalescing horizontal runs per row band and
    /// fanning out across cores when `>= 4` bands have changes. Bit-exact with full-frame `convert`.
    private static func convertIncremental(converter: I420Converter, bgra: UnsafeRawBufferPointer,
                                           width: Int, height: Int, sbCols: Int, sbRows: Int,
                                           plan: [UInt8], yDst: UnsafeMutableRawPointer,
                                           uDst: UnsafeMutableRawPointer, vDst: UnsafeMutableRawPointer) -> Bool {
        var changedBands = 0
        var changedSBs = 0
        for sr in 0..<sbRows {
            let base = sr * sbCols
            var rowHas = false
            for sc in 0..<sbCols where plan[base + sc] != 0 {
                changedSBs += 1
                rowHas = true
            }
            if rowHas { changedBands += 1 }
        }
        guard changedSBs > 0 else { return true }
        // When >= 75 % of superblocks changed (e.g. full-screen Photos swipe), one
        // vectorized full-frame vImage pass beats dozens of fragmented sub-rect calls.
        if changedSBs * 4 >= sbCols * sbRows * 3 {
            return converter.convert(bgra: bgra, width: width, height: height, y: yDst, u: uDst, v: vDst)
        }
        struct Job: @unchecked Sendable {
            let converter: I420Converter
            let bgra: UnsafeRawBufferPointer
            let width: Int, height: Int, sbCols: Int
            let plan: UnsafeBufferPointer<UInt8>
            let yDst: UnsafeMutableRawPointer, uDst: UnsafeMutableRawPointer, vDst: UnsafeMutableRawPointer
            let failed: UnsafeMutablePointer<UInt8>
            func run(_ sr: Int) {
                let rowBase = sr * sbCols
                let y = sr * 64
                let rh = min(64, height - y)
                var sc = 0
                while sc < sbCols {
                    guard plan[rowBase + sc] != 0 else { sc += 1; continue }
                    let sc0 = sc
                    while sc < sbCols && plan[rowBase + sc] != 0 { sc += 1 }
                    let x = sc0 * 64
                    let rw = min(sc * 64, width) - x
                    if !converter.convertRect(bgra: bgra, frameWidth: width, frameHeight: height,
                                              x: x, y: y, rectWidth: rw, rectHeight: rh,
                                              yDst: yDst, uDst: uDst, vDst: vDst) {
                        failed.pointee = 1
                        return
                    }
                }
            }
        }
        var failedFlag: UInt8 = 0
        plan.withUnsafeBufferPointer { planBuf in
            withUnsafeMutablePointer(to: &failedFlag) { failPtr in
                let job = Job(converter: converter, bgra: bgra, width: width, height: height,
                              sbCols: sbCols, plan: planBuf, yDst: yDst, uDst: uDst, vDst: vDst,
                              failed: failPtr)
                if changedBands >= 4 {
                    DispatchQueue.concurrentPerform(iterations: sbRows) { job.run($0) }
                } else {
                    for sr in 0..<sbRows { job.run(sr) }
                }
            }
        }
        return failedFlag == 0
    }

    /// Converts only the changed 64×64 superblocks (`plan[sr * sbCols + sc] != 0`) from
    /// tight `'l10r'` (`RGB10A2`) into tight 10-bit I420 planes (`UInt16`), coalescing horizontal
    /// runs per row band and fanning out across cores when `>= 4` bands have changes.
    private static func convertIncremental10(converter: I420_10Converter, rgb10a2: UnsafeRawBufferPointer,
                                             width: Int, height: Int, sbCols: Int, sbRows: Int,
                                             plan: [UInt8], yDst: UnsafeMutablePointer<UInt16>,
                                             uDst: UnsafeMutablePointer<UInt16>,
                                             vDst: UnsafeMutablePointer<UInt16>) -> Bool {
        var changedBands = 0
        var changedSBs = 0
        for sr in 0..<sbRows {
            let base = sr * sbCols
            var rowHas = false
            for sc in 0..<sbCols where plan[base + sc] != 0 {
                changedSBs += 1
                rowHas = true
            }
            if rowHas { changedBands += 1 }
        }
        guard changedSBs > 0 else { return true }
        if changedSBs * 4 >= sbCols * sbRows * 3 {
            return converter.convert(rgb10a2: rgb10a2, width: width, height: height, y: yDst, u: uDst, v: vDst)
        }
        struct Job: @unchecked Sendable {
            let converter: I420_10Converter
            let rgb10a2: UnsafeRawBufferPointer
            let width: Int, height: Int, sbCols: Int
            let plan: UnsafeBufferPointer<UInt8>
            let yDst: UnsafeMutablePointer<UInt16>
            let uDst: UnsafeMutablePointer<UInt16>
            let vDst: UnsafeMutablePointer<UInt16>
            let failed: UnsafeMutablePointer<UInt8>
            func run(_ sr: Int) {
                let rowBase = sr * sbCols
                let y = sr * 64
                let rh = min(64, height - y)
                var sc = 0
                while sc < sbCols {
                    guard plan[rowBase + sc] != 0 else { sc += 1; continue }
                    let sc0 = sc
                    while sc < sbCols && plan[rowBase + sc] != 0 { sc += 1 }
                    let x = sc0 * 64
                    let rw = min(sc * 64, width) - x
                    if !converter.convertRect(rgb10a2: rgb10a2, frameWidth: width, frameHeight: height,
                                              x: x, y: y, rectWidth: rw, rectHeight: rh,
                                              yDst: yDst, uDst: uDst, vDst: vDst) {
                        failed.pointee = 1
                        return
                    }
                }
            }
        }
        var failedFlag: UInt8 = 0
        plan.withUnsafeBufferPointer { planBuf in
            withUnsafeMutablePointer(to: &failedFlag) { failPtr in
                let job = Job(converter: converter, rgb10a2: rgb10a2, width: width, height: height,
                              sbCols: sbCols, plan: planBuf, yDst: yDst, uDst: uDst, vDst: vDst,
                              failed: failPtr)
                if changedBands >= 4 {
                    DispatchQueue.concurrentPerform(iterations: sbRows) { job.run($0) }
                } else {
                    for sr in 0..<sbRows { job.run(sr) }
                }
            }
        }
        return failedFlag == 0
    }

    /// Each plane scaled to its size (vImage's high-quality resampling, Lanczos); nil if vImage fails.
    static func downscale(_ planes: [[UInt8]], from: [(Int, Int)], to: [(Int, Int)]) -> [[UInt8]]? {
        var out: [[UInt8]] = []
        for k in planes.indices {
            let (fw, fh) = from[k], (tw, th) = to[k]
            var d = [UInt8](unsafeUninitializedCapacity: tw * th) { _, n in n = tw * th }
            let ok = planes[k].withUnsafeBufferPointer { src in
                d.withUnsafeMutableBufferPointer { dst in
                    var sb = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: src.baseAddress!), height: vImagePixelCount(fh),
                                           width: vImagePixelCount(fw), rowBytes: fw)
                    var db = vImage_Buffer(data: dst.baseAddress!, height: vImagePixelCount(th), width: vImagePixelCount(tw), rowBytes: tw)
                    return vImageScale_Planar8(&sb, &db, nil, vImage_Flags(kvImageHighQualityResampling)) == kvImageNoError
                }
            }
            guard ok else { return nil }
            out.append(d)
        }
        return out
    }

    static func downscale(pointers: [UnsafeMutableRawPointer], from: [(Int, Int)], to: [(Int, Int)]) -> [[UInt8]]? {
        var out: [[UInt8]] = []
        for k in pointers.indices {
            let (fw, fh) = from[k], (tw, th) = to[k]
            var d = [UInt8](unsafeUninitializedCapacity: tw * th) { _, n in n = tw * th }
            let ok = d.withUnsafeMutableBufferPointer { dst in
                var sb = vImage_Buffer(data: pointers[k], height: vImagePixelCount(fh),
                                       width: vImagePixelCount(fw), rowBytes: fw)
                var db = vImage_Buffer(data: dst.baseAddress!, height: vImagePixelCount(th), width: vImagePixelCount(tw), rowBytes: tw)
                return vImageScale_Planar8(&sb, &db, nil, vImage_Flags(kvImageHighQualityResampling)) == kvImageNoError
            }
            guard ok else { return nil }
            out.append(d)
        }
        return out
    }

    /// Reduced frames: a run's pictures between margin measurements (~0.5 s at 60 fps), and the
    /// queue they're measured on (off the engine's).
    static let marginEvery = 30
    static let marginQueue = DispatchQueue(label: "glassact.hybrid.reduced-margin", qos: .utility)

    /// The luma's loss to the half-size round trip (down and back up, as the stream would code and
    /// the Viewer show it), as mean squared difference: over 8 bands of 64 rows spread down the
    /// picture, each scaled with 16 rows either side so its edges don't count; nil if vImage fails.
    static func halfRoundTripMSE(_ y: [UInt8], width w: Int, height h: Int) -> Double? {
        y.withUnsafeBufferPointer { halfRoundTripMSE($0, width: w, height: h) }
    }

    static func halfRoundTripMSE(_ y: UnsafeBufferPointer<UInt8>, width w: Int, height h: Int) -> Double? {
        let bandRows = 64, apron = 16, bands = 8
        guard w >= 4, h >= bandRows + 2 * apron, y.count == w * h, let yBase = y.baseAddress else { return nil }
        let rows = bandRows + 2 * apron, hw = half(w)
        var small = [UInt8](repeating: 0, count: hw * rows / 2), back = [UInt8](repeating: 0, count: w * rows)
        let flags = vImage_Flags(kvImageHighQualityResampling)
        var sum: UInt64 = 0, count = 0
        for b in 0..<bands {
            let top = (h - rows) * b / max(1, bands - 1) & ~1
            let ok = small.withUnsafeMutableBufferPointer { m in
                back.withUnsafeMutableBufferPointer { o in
                    var s = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: yBase + top * w),
                                          height: vImagePixelCount(rows), width: vImagePixelCount(w), rowBytes: w)
                    var d = vImage_Buffer(data: m.baseAddress!, height: vImagePixelCount(rows / 2), width: vImagePixelCount(hw), rowBytes: hw)
                    var u = vImage_Buffer(data: o.baseAddress!, height: vImagePixelCount(rows), width: vImagePixelCount(w), rowBytes: w)
                    return vImageScale_Planar8(&s, &d, nil, flags) == kvImageNoError && vImageScale_Planar8(&d, &u, nil, flags) == kvImageNoError
                }
            }
            guard ok else { return nil }
            back.withUnsafeBufferPointer { o in
                for r in apron..<(apron + bandRows) {
                    var row: UInt32 = 0
                    let src = yBase + (top + r) * w, got = o.baseAddress! + r * w
                    for c in 0..<w {
                        let e = Int32(src[c]) - Int32(got[c])
                        row &+= UInt32(e * e)
                    }
                    sum &+= UInt64(row)
                    count += w
                }
            }
        }
        return count == 0 ? nil : Double(sum) / Double(count)
    }

    private func deliverNothing() {
        let token = token
        callbackQueue.async { [weak self] in self?.deliver([], sync: false, config: nil, token: token) }
    }

    /// The process's hybrid encoder and the queue its calls run on.
    final class Shared: @unchecked Sendable {
        static let instance: Shared? = {
            let t0 = CACurrentMediaTime()
            // (fixed analysis kernels + seeded motion search, compiled in parallel)
            guard let device = MTLCreateSystemDefaultDevice(), let e = try? Shared.compiledEncoder(device: device) else {
                preparation.end(ready: false)
                return nil
            }
            let dt = CACurrentMediaTime() - t0
            let summary = String(format: "%@, mma %@, %.1f s",
                                 device.name, e.analysisUsesMatrixUnits ? "on" : "off", dt)
            preparation.end(ready: true, summary: summary)
            return Shared(encoder: e, device: device)
        }()

        /// How long the encoder stays as its last stream left it, with nothing streaming, before
        /// `trimWhenIdle` swaps it for a fresh one. A video region ends whenever its motion does,
        /// so this outlasts the gaps inside a session; tests shorten it.
        nonisolated(unsafe) static var idleTrimAfter: TimeInterval = 60

        static let preparation = Preparation()

        /// An encoder with the live Host's kernels compiled (`AV1HybridEncoder.compileKernels(includeGeneral: false)`):
        /// `HybridRegionEncoder` runs `preset = .turbo` (`analysisIsFixed == true`), so skipping the
        /// 25 unused general analysis pipelines cuts cold compile time roughly in half.
        static func compiledEncoder(device: any MTLDevice) throws -> AV1HybridEncoder {
            let e = try AV1HybridEncoder(device: device)
            try e.compileKernels(includeGeneral: false)
            return e
        }

        /// Whether the encoder is being made, or was, and how that went.
        final class Preparation: @unchecked Sendable {
            private let lock = NSLock()
            private var started = false
            private var outcome: Bool?
            private var readySummary: String?
            private var waiting: [@Sendable (Bool) -> Void] = []

            /// True for the first caller: it makes the encoder. `done` hears how it went, at once
            /// if it's known.
            func begin(_ done: (@Sendable (Bool) -> Void)?) -> Bool {
                let (first, known): (Bool, Bool?) = lock.withLock {
                    if outcome == nil, let done { waiting.append(done) }
                    defer { started = true }
                    return (!started, outcome)
                }
                if let known { done?(known) }
                return first && known == nil
            }

            /// The encoder exists (`ready`), or can't.
            func end(ready: Bool, summary: String? = nil) {
                let waiters: [@Sendable (Bool) -> Void] = lock.withLock {
                    started = true
                    outcome = ready
                    if let summary { readySummary = summary }
                    defer { waiting = [] }
                    return waiting
                }
                for w in waiters { w(ready) }
            }

            var isReady: Bool { lock.withLock { outcome == true } }
            var summary: String? { lock.withLock { readySummary } }
        }

        /// The control queue's. Replaced by a fresh one once the Host has been idle a while
        /// (`trimWhenIdle`): a stream leaves its pictures' buffers in it (the analysis cache, the
        /// source pools, the filters' planes: about a gigabyte at 5K), which a Host between
        /// sessions shouldn't keep.
        /// Thread-safe LIFO pool of shared `MTLBuffer` triples for zero-copy I420 conversion
        /// and zero-upload binding into `AV1MetalEncoder`.
        final class PlanePool: @unchecked Sendable {
            struct Slot {
                let yBuf: any MTLBuffer
                let uBuf: any MTLBuffer
                let vBuf: any MTLBuffer
                let heldID: UInt64
            }
            private let lock = NSLock()
            private var slots: [Slot] = []
            private var geom = (yLen: 0, uLen: 0, vLen: 0, bitDepth: 0)
            private static let maxSlots = 8

            func take(device: any MTLDevice, yLen: Int, uLen: Int, vLen: Int, bitDepth: Int = 8) -> Slot? {
                let popped: Slot? = lock.withLock {
                    if geom.yLen != yLen || geom.uLen != uLen || geom.vLen != vLen || geom.bitDepth != bitDepth {
                        slots.removeAll(keepingCapacity: true)
                        geom = (yLen, uLen, vLen, bitDepth)
                        return nil
                    }
                    return slots.popLast()
                }
                if let popped { return popped }
                let sampleBytes = bitDepth == 10 ? 2 : 1
                let opts: MTLResourceOptions = [.storageModeShared, .hazardTrackingModeUntracked]
                guard let yb = device.makeBuffer(length: max(16, yLen * sampleBytes), options: opts),
                      let ub = device.makeBuffer(length: max(16, uLen * sampleBytes), options: opts),
                      let vb = device.makeBuffer(length: max(16, vLen * sampleBytes), options: opts)
                else { return nil }
                return Slot(yBuf: yb, uBuf: ub, vBuf: vb, heldID: 0)
            }

            func put(yBuf: any MTLBuffer, uBuf: any MTLBuffer, vBuf: any MTLBuffer,
                     yLen: Int, uLen: Int, vLen: Int, bitDepth: Int = 8, heldID: UInt64) {
                lock.withLock {
                    guard geom.yLen == yLen && geom.uLen == uLen && geom.vLen == vLen && geom.bitDepth == bitDepth,
                          slots.count < Self.maxSlots else { return }
                    slots.append(Slot(yBuf: yBuf, uBuf: uBuf, vBuf: vBuf, heldID: heldID))
                }
            }

            func clear() {
                lock.withLock {
                    slots.removeAll()
                    geom = (0, 0, 0, 0)
                }
            }
        }

        private(set) var encoder: AV1HybridEncoder
        let device: any MTLDevice
        let planePool = PlanePool()
        let control = DispatchQueue(label: "glassact.hybrid.control", qos: .userInteractive)
        /// The control queue's: whether a stream is under way, and whose.
        var streaming = false
        /// The control queue's: streams started, so a trim that outlived a new one is dropped.
        var streams = 0
        /// The control queue's: encoders swapped for fresh ones (tests).
        private(set) var trims = 0
        private var trimming = false
        private(set) var owner = 0
        private var tokens = 0
        private var lastEffort: (policy: AdaptiveEffortPolicy, pixels: Int)?
        private let lock = NSLock()

        init(encoder: AV1HybridEncoder, device: any MTLDevice) {
            self.encoder = encoder
            self.device = device
        }

        func rememberEffort(_ policy: AdaptiveEffortPolicy, pixels: Int) {
            lock.withLock { lastEffort = (policy, pixels) }
        }

        func rememberedEffort() -> (policy: AdaptiveEffortPolicy, pixels: Int)? {
            lock.withLock { lastEffort }
        }

        func clearRememberedEffort() {
            lock.withLock { lastEffort = nil }
        }

        /// On the control queue, as a stream ends: if no stream starts within `idleTrimAfter`, a
        /// fresh encoder (no pictures' buffers; its kernels come from Metal's cache by now) is
        /// made on another queue and takes the old one's place, unless a stream started
        /// meanwhile. The old one is released on the control queue, where nothing else holds it.
        func trimWhenIdle() {
            let started = streams
            control.asyncAfter(deadline: .now() + Self.idleTrimAfter) { [self] in
                guard !streaming, streams == started, !trimming else { return }
                trimming = true
                let device = device
                DispatchQueue.global(qos: .utility).async { [self] in
                    let fresh = try? Self.compiledEncoder(device: device)
                    control.async { [self] in
                        trimming = false
                        guard let fresh, !streaming, streams == started else { return }
                        encoder = fresh
                        planePool.clear()
                        trims += 1
                        clearRememberedEffort()
                    }
                }
            }
        }

        /// A new region's token; it owns the encoder from its first call on the control queue.
        func claim() -> Int {
            let t = lock.withLock {
                tokens += 1
                return tokens
            }
            control.async { self.owner = t }
            return t
        }
    }
}
