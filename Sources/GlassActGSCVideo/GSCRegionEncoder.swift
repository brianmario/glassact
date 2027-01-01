import Darwin
public import Foundation
public import GlassActCore
import GlassActGSCC
import GlassActSync
public import GlassActWire

/// Video regions (§4.6): GPU-native 8-bit 4:4:4 `YCoCg-R` `GSC4` encoder (`rust/gpu-codec`,
/// `MetalEncoderSession`) with leaky-bucket per-superblock bitrate targeting (`GSCRateController`).
///
/// - **Color & Bit Depth**: reversible `YCoCg-R` adaptive `0` / `4:2:0` / `4:4:4` for 8-bit SDR
///   (`.sRGB8` and `.p3_8` Display P3). Refuses 10-bit modes (`colorMode.is10Bit`), which stay on
///   10-bit Hybrid AV1 or HEVC Main10.
/// - **Zero-copy GPU ingest & `INV-7`**: maintains a 3-slot `16_384`-byte page-aligned input ring
///   buffer (matching `maxPendingFrames = 3`) with pre-allocated flat 64×64 change-history bitmaps
///   so steady-state `encode` performs incremental changed-superblock copies on `callbackQueue`
///   with zero heap allocations and binds zero-copy via `MTLDevice.newBufferWithBytesNoCopy` on the
///   dedicated `.userInteractive` worker queue.
/// - **Lifecycle & unified memory**: `prepare(done:)` warms the 41 Metal compute pipelines
///   asynchronously into `rust/gpu-codec`'s process-wide `SharedEncoderPipelines` cache (`start`
///   also lazily compiles for tests and `glassact-bench`). Across region dissolves at matching
///   `(width, height)`, `SharedSessionPool` retains and resets (`ggsc_metal_encoder_reset`) the
///   warm `GGSCMetalEncoder` DPB (`~1.48 GB` at 5K), 3-slot page-aligned ring, and 7-thread
///   `StripWorkerPool` so re-forming a region on `encodeQueue` takes `< 0.2 ms` with zero
///   `MTLBuffer` or pthread churn, freeing immediately on geometry change, `releaseCachedResources()`
///   at session end, or after `idleTrimAfter` (`60 s`) of inactivity.
public final class GSCRegionEncoder: VideoRegionEncoder, @unchecked Sendable {
    /// Per-frame telemetry emitted on `onWritten` (for `glassact-bench pace --codec gsc4 --timing`).
    public struct FrameStats: Sendable, Equatable {
        public var isKey: Bool
        public var qUsed: Int
        public var sb32Changed: Int
        public var sb32Total: Int
        public var sb32NonExact: Int
        public var bytes: Int
        public var gpuExecSeconds: Double
        public var encodeSeconds: Double
        public var wallSeconds: Double

        public init(isKey: Bool, qUsed: Int, sb32Changed: Int, sb32Total: Int, bytes: Int,
                    gpuExecSeconds: Double, encodeSeconds: Double, wallSeconds: Double,
                    sb32NonExact: Int = 0) {
            self.isKey = isKey
            self.qUsed = qUsed
            self.sb32Changed = sb32Changed
            self.sb32Total = sb32Total
            self.sb32NonExact = sb32NonExact
            self.bytes = bytes
            self.gpuExecSeconds = gpuExecSeconds
            self.encodeSeconds = encodeSeconds
            self.wallSeconds = wallSeconds
        }
    }

    /// True on Apple-silicon Macs with an `Apple7+` Metal 3.1 GPU.
    public static var isAvailable: Bool {
        ggsc_has_capable_gpu() != 0
    }

    /// True on base `Apple7` GPUs (7/8-core M1 / A14 with `<= 4` Performance CPU cores).
    public static var isBaseApple7GPU: Bool {
        ggsc_is_base_apple7_gpu() != 0
    }

    /// `MTLDevice.recommendedMaxWorkingSetSize` in bytes on the default `Apple7+` GPU, or `0`.
    public static var recommendedMaxWorkingSetSize: UInt64 {
        ggsc_metal_recommended_max_working_set_size()
    }

    /// Capable Metal GPU device name, if available.
    public static var gpuDeviceName: String? {
        var buf = [CChar](repeating: 0, count: 128)
        let len = buf.withUnsafeMutableBufferPointer { ptr in
            ggsc_copy_gpu_device_name(ptr.baseAddress, ptr.count)
        }
        guard len > 0 else { return nil }
        let bytes = buf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Conservative unified-memory footprint estimate (DPB + pools + hash tables + 3-slot input ring,
    /// with internal `bgra_in` kept lazy at 4 KiB).
    public static func estimatedWorkingSetBytes(width: Int, height: Int) -> UInt64 {
        guard width > 0, height > 0 else { return 0 }
        let (pixels, ov1) = UInt64(width).multipliedReportingOverflow(by: UInt64(height))
        if ov1 { return UInt64.max }
        let (perPx, ov2) = pixels.multipliedReportingOverflow(by: 112)
        if ov2 { return UInt64.max }
        let (total, ov3) = perPx.addingReportingOverflow(64 << 20)
        return ov3 ? UInt64.max : total
    }

    /// Returns `true` when `(width, height)` fits safely within half of `maxWorkingSetBytes`.
    public static func fitsWorkingSet(
        width: Int,
        height: Int,
        maxWorkingSetBytes: UInt64 = GSCRegionEncoder.recommendedMaxWorkingSetSize
    ) -> Bool {
        guard width > 0, height > 0, width <= 16_384, height <= 16_384,
              maxWorkingSetBytes > 0
        else { return false }
        return estimatedWorkingSetBytes(width: width, height: height) <= maxWorkingSetBytes / 2
    }

    /// Compiles and caches the 41 `GSC4` Metal encoder pipelines asynchronously on `.userInitiated` QoS.
    public static func prepare(done: (@Sendable (_ ready: Bool) -> Void)? = nil) {
        guard isAvailable else {
            done?(false)
            return
        }
        guard preparation.begin(done) else { return }
        DispatchQueue.global(qos: .userInitiated).async {
            var secs = 0.0
            let ok = ggsc_metal_encoder_warmup(&secs) != 0
            let device = gpuDeviceName ?? "Apple GPU"
            let summary = ok ? String(format: "%@, %.2f s", device, secs) : nil
            let error: String?
            if ok {
                error = nil
            } else if let raw = copyWarmupError(), let formatted = formatCompilerError(raw) {
                error = "\(device): \(formatted)"
            } else {
                error = "\(device): Metal encoder pipeline compilation failed"
            }
            preparation.end(ready: ok, summary: summary, error: error)
        }
    }

    /// True once the process-wide Metal encoder pipelines have compiled (`prepare()` or lazy `start`).
    public static var isReady: Bool {
        preparation.isReady || ggsc_metal_encoder_is_ready() != 0
    }

    /// True if asynchronous pipeline compilation (`prepare()`) completed and failed.
    public static var preparationFailed: Bool {
        preparation.failed
    }

    /// Short GPU/compile summary once `isReady`.
    public static var readinessSummary: String? {
        preparation.summary
    }

    /// Formatted single-line Metal compiler / pipeline error if `prepare()` failed, or `nil`.
    public static var preparationError: String? {
        if let recorded = preparation.error { return recorded }
        guard let raw = copyWarmupError(), let formatted = formatCompilerError(raw) else {
            return nil
        }
        return "\(gpuDeviceName ?? "Apple GPU"): \(formatted)"
    }

    /// Flattens a multiline Metal compiler diagnostic (`NSError.localizedDescription`) into a
    /// concise single-line summary suitable for Host status logs and diagnostics bundles.
    public static func formatCompilerError(_ raw: String, maxLength: Int = 512) -> String? {
        let lines = raw
            .split(whereSeparator: \.isNewline)
            .map { line -> String in
                line.split(whereSeparator: \.isWhitespace).joined(separator: " ")
            }
            .filter { line in
                guard !line.isEmpty else { return false }
                // Drop pure caret-underline rows (`^~~~~`) once lines are flattened.
                return !line.allSatisfy { $0 == "^" || $0 == "~" }
            }
        guard !lines.isEmpty else { return nil }
        let joined = lines.joined(separator: " | ")
        guard maxLength > 1, joined.count > maxLength else { return joined }
        return String(joined.prefix(maxLength - 1)) + "…"
    }

    private static func copyWarmupError() -> String? {
        let fullLen = ggsc_copy_metal_encoder_warmup_error(nil, 0)
        guard fullLen > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: fullLen + 1)
        let copied = buf.withUnsafeMutableBufferPointer { ptr in
            ggsc_copy_metal_encoder_warmup_error(ptr.baseAddress, ptr.count)
        }
        guard copied > 0 else { return nil }
        let bytes = buf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }

    /// Build an 8-byte `gscC` `VIDEO_START` configuration record.
    public static func makeConfig(enablePatchCache: Bool = true) -> [UInt8] {
        var cfg = [UInt8](repeating: 0, count: Int(GGSC_CONFIG_LEN))
        let written = cfg.withUnsafeMutableBufferPointer { ptr in
            ggsc_encode_config(enablePatchCache ? 1 : 0, ptr.baseAddress, ptr.count)
        }
        return written == Int(GGSC_CONFIG_LEN) ? cfg : []
    }

    public var codecID: UInt8 { VideoCodec.gsc4 }
    /// The tier's depth (`GSCAdaptiveEffortPolicy`); with Prefer Smooth Motion at most 2 while the
    /// encoder is behind (`GSCBacklog`).
    public var maxPendingFrames: Int {
        let depth = cachedMaxPendingFrames.load(ordering: .relaxed)
        return latencyPriority.load(ordering: .relaxed) && cachedBehind.load(ordering: .relaxed)
            ? min(depth, GSCBacklog.maxPendingFrames) : depth
    }
    /// Prefer Smooth Motion (§4.6): a shorter queue while the encoder is behind. The engine reads
    /// `maxPendingFrames` at every submit, so a running stream follows without a new encoder.
    @discardableResult
    public func setLatencyPriority(_ on: Bool) -> Bool {
        latencyPriority.store(on, ordering: .relaxed)
        return false
    }
    public var adaptiveEffortTier: Int { cachedEffortTier.load(ordering: .relaxed) }
    public var isComputeOverloaded: Bool { cachedComputeOverloaded.load(ordering: .relaxed) }
    public var recentFrameUS: Int { cachedFrameUS.load(ordering: .relaxed) }
    public var refinesSoonAfterMotion: Bool {
        cachedRefineDelayUS.load(ordering: .relaxed) < Self.postMotionRefineDelayUS
    }
    public var needsPostMotionRefine: Bool { pendingPostMotionRefine.load(ordering: .relaxed) }
    public var supportsInStreamLosslessSettle: Bool {
        !colorMode.is10Bit && (fixedQ == nil || fixedQ == 1)
    }
    public var needsLosslessSettle: Bool { pendingLosslessSettle.load(ordering: .relaxed) }
    /// Remaining non-exact `32×32` superblocks reported by the most recent encoded frame (`0` once bit-exact).
    public var remainingInexactSuperblocks32: Int { cachedNonExactSB32.load(ordering: .relaxed) }

    public static let postMotionRefineMinQ = 20
    public static let postMotionRefineStepDownQ = 5
    public static let postMotionRefine444MaxQ = 35
    public static let postMotionRefineDelayUS: UInt64 = 150_000

    // MARK: - Rate & Bench Configuration

    public var targetPercent: Int?
    public var smoothTargetPercent = 60
    public var smoothQuantizerCeiling = 48
    public static let ultraThinCapBps = 350_000
    public static let compactSyncCapBps = 240_000
    public static let ultraThinRampEndCapBps = 600_000
    public static let ultraThinTargetPercent = 75
    public static let ultraThinKeyLinkUS: UInt64 = 800_000
    public static let compactRecoveryMaxSyncBytes = 20_000
    public static let chroma420CapBps = 6_000_000
    public static let provenThinCapBps = 2_900_000
    public static let chromaLfCapBps = 1_500_000
    public static let keyBoostDisableCapBps = 10_000_000
    public static let startupKeyMaxQ = 46
    public static let startupInterMaxQ = 46
    public static let thinLinkKeyMaxQ = 48
    public static let sub1p5MbitKeyMaxQ = 52
    public static let provenThinMaxQ = 48
    public static let sub1p5MbitMaxQ = 52
    public static let ultraThinMaxQ = 55
    public static let compactRecoveryMaxQ = 63
    public static let lowLinkTargetPercent = 40
    public static let highLinkTargetPercent = 70
    public static let lowLinkCapBps = 3_500_000
    public static let highLinkCapBps = 10_000_000
    /// Maximum base bitrate for 4:4:4 `GSC4` regions (`36 Mbps`, yielding `25.2 Mbps` aimed at
    /// `highLinkTargetPercent = 70%` for keyframes, UI/text, and discrete transitions on uncapped
    /// LAN or `>= 36 Mbps` `vcap`, while matching `AV1Rate.baseBitrate` at `<= 1.67 Mpx`).
    public static let maxBaseBitrate = 36_000_000

    /// Time-decay window (`350 ms`) and full-screen-equivalent churn thresholds for continuous
    /// dense motion (`motionChurnScreens`), keeping 24–60 fps video detected across interleaved
    /// 60 Hz 1-tile UI/caret ticks while letting 1–2 frame discrete switches decay quickly.
    public static let continuousMotionWindowUS: Double = 350_000
    public static let continuousMotionChurnThreshold = 2.5
    public static let highChurnMotionThreshold = 3.0
    public static let denseMotionMinFraction = 0.20
    /// In adaptive effort Tiers `1..2`, encoder-induced `150–250 ms` frame spacing on slower GPUs
    /// must not decay `motionChurnScreens` below `continuousMotionChurnThreshold` during continuous
    /// sub-50% window playback (`2816×1536` on `3682×2380` = `49.4%`), and `>= 30%` inter updates
    /// immediately use `motionAimedBitrate` + `continuousMotionMinQ` (`22`/`24`).
    public static let slowTierMaxMotionDecayUS: UInt64 = 50_000
    public static let slowTierMotionMinFraction = 0.30
    /// Perceptual quantizer floors on dense inter frames (`!forceKey && !isRefinePass` when
    /// `minQ == nil`): `24` (`referenceQ`, `q_px = 7.25`) on `>= 50%`-screen changes and sustained
    /// continuous motion in Balanced mode (`22`, `q_px = 6.25`, on `20%..<50%` continuous motion
    /// under Prefer Sharpness), preserving `minQ = 8` on sparse UI/caret ticks and `180 ms`
    /// post-motion settle refine passes.
    public static let continuousMotionMinQ = 24
    public static let sharpContinuousMotionMinQ = 22
    /// Lower perceptual quantizer floors (`21` Balanced, `19` Prefer Sharpness) unlocked on Tier-0
    /// GPUs once proven link headroom reaches `>= 22 Mbps` (`highHeadroomMotionCapBps`) without
    /// leaky-bucket pressure, delivering crisp 4K/5K motion while avoiding `minQ = 8` grain bloat.
    public static let highHeadroomMotionCapBps = 22_000_000
    public static let highHeadroomContinuousMotionMinQ = 21
    public static let sharpHighHeadroomContinuousMotionMinQ = 19
    /// Maximum tolerated wall time (`120 ms`) for an optional post-motion refine pass before
    /// further refines are suppressed for the remainder of that region stream.
    public static let postMotionRefineMaxMS = 120.0
    /// `qstep`-aligned high-churn continuous-motion quantizer ceilings (`q = 46`, `qstep = 198`,
    /// matching AV1's `QP 34` `q_px = 48.1`; `q = 48` when bucket-pressured; `q = 38`,
    /// `qstep = 99`, matching AV1's `QP 28` `q_px = 25.6` on Prefer Sharpness high-churn motion).
    public static let continuousMotionMaxQ = 46
    public static let pressuredContinuousMotionMaxQ = 48
    public static let sharpContinuousMotionMaxQ = 38
    /// Resolution-scaled base bitrate ceiling during sustained continuous dense motion
    /// (`6 Mbps + 2.5 bps/px` up to `30 Mbps` -> `21.0 Mbps` aimed at 5K and `17.4 Mbps` aimed at
    /// `3528×2142` in Balanced; `1.20×` up to `36 Mbps` -> `25.2 Mbps` at 5K and `21.0 Mbps` at
    /// `3528×2142` under Prefer Sharpness), utilizing `20–35+ Mbps` links cleanly while `AV1Rate.target`
    /// still clamps cleanly below `bitrateCap` on `<= 21 Mbps` links.
    public static let continuousMotionMaxBaseBitrate = 30_000_000
    public static let sharpContinuousMotionMaxBaseBitrate = 36_000_000

    public static func baseBitrate(width: Int, height: Int) -> Int {
        min(maxBaseBitrate, max(2_000_000, width * height * 12))
    }

    public static func continuousMotionBaseBitrate(width: Int, height: Int, preferSharpness: Bool = false) -> Int {
        let fullBase = baseBitrate(width: width, height: height)
        let pixels = max(0, width) * max(0, height)
        let raw = 6_000_000 + Int(Int64(pixels) * 5 / 2)
        if preferSharpness {
            let scaled = Int(Int64(raw) * 24 / 20)
            return min(fullBase, min(sharpContinuousMotionMaxBaseBitrate, max(2_000_000, scaled)))
        }
        return min(fullBase, min(continuousMotionMaxBaseBitrate, max(2_000_000, raw)))
    }

    /// Optional explicit quantizer ceiling (`1...63`); `nil` maps `maxFrameQP` via `AV1Rate.quantizer`.
    public var quantizerCeiling: Int?
    public var keyBudgetUS: UInt64?
    public var keyLinkUS: UInt64?
    public var minQ: Int?
    public var useKeyComplexity = true
    /// Fixed quantizer override (`1...63`) for `glassact-bench` (`--gsc-q`), bypassing rate control.
    public var fixedQ: Int?
    /// Runtime-adaptive effort (`GSCAdaptiveEffortPolicy`). Fast GPUs stay in Tier 0 bit-identical.
    public var adaptsEffort = true {
        didSet {
            rateLock.withLock { syncEffortAtomicsLocked() }
        }
    }
    /// Fixed effort tier override (`0...2`) for `glassact-bench` (`--gsc-effort`), bypassing dynamic tier changes.
    public var fixedEffortTier: Int? {
        didSet {
            rateLock.withLock { syncEffortAtomicsLocked() }
        }
    }
    /// Package test override for `isBaseApple7GPU` seeding on non-Apple7 hosts.
    package var isBaseApple7GPUOverride: Bool?
    public var enablePatchCache = true
    /// Optional per-frame telemetry hook invoked on the encoder worker queue.
    public var onWritten: (@Sendable (FrameStats) -> Void)?
    /// Package test hook, set before `start`: true fails the rANS stage of that frame (1 = the first).
    package var failsRansForTesting: (@Sendable (UInt64) -> Bool)?

    /// How long an idle pooled `GGSCMetalEncoder` + 3-slot ring stays warm across region dissolves
    /// before automatic background release (matches `HybridRegionEncoder.Shared.idleTrimAfter`).
    nonisolated(unsafe) public static var idleTrimAfter: TimeInterval = 60

    /// Immediately frees any idle pooled `GGSCMetalEncoder` DPB and 3-slot page-aligned input ring
    /// (called on session disconnect so an idle Host holds zero `GSC4` DPB memory between sessions).
    public static func releaseCachedResources() {
        sessionPool.trimNow()
    }

    /// Asynchronously pre-allocates and parks a matching `(width, height)` `GGSCMetalEncoder` +
    /// 3-slot input ring on `sessionPool.workerQueue` (e.g. during `VirtualDisplay` bring-up) so
    /// the initial `formRegion` checkout hits warm memory without blocking `encodeQueue`.
    public static func prewarmSession(width: Int, height: Int) {
        let evenW = width & ~1
        let evenH = height & ~1
        guard evenW >= 64, evenH >= 64,
              isAvailable, !preparationFailed,
              !(isBaseApple7GPU && evenW * evenH >= HostEngine.baseApple7HEVCPreferredPixels),
              fitsWorkingSet(width: evenW, height: evenH) else { return }
        sessionPool.prewarm(width: evenW, height: evenH)
    }

    /// Package test inspection: number of `start()` calls served by resetting a pooled GPU session.
    package static var poolReuseCount: Int {
        sessionPool.reuseCount
    }

    /// Package test inspection: true when an idle GPU encoder session is currently cached in the pool.
    package static var hasPooledSession: Bool {
        sessionPool.hasCachedSession
    }

    /// Package test inspection: latest cross-region adaptive effort snapshot held by `SharedSessionPool`.
    package static var rememberedPoolEffort: (policy: GSCAdaptiveEffortPolicy, pixels: Int)? {
        sessionPool.rememberedEffort()
    }

    private static let pageAlignment = 16_384
    private static let ringSlotCount = 3
    private static let maxChangeHistory = 8
    private static let preparation = Preparation()
    private static let sessionPool = SharedSessionPool()
    private static let copyRansPayloadCallback: GGSCBytesCallback = { bytes, len, rawCtx in
        guard let bytes, len > 0, let rawCtx else { return }
        rawCtx.assumingMemoryBound(to: [UInt8].self).pointee =
            [UInt8](UnsafeBufferPointer(start: bytes, count: len))
    }

    private let callbackQueue: DispatchQueue
    private var workerQueue: DispatchQueue { Self.sessionPool.workerQueue }
    private var ransQueue: DispatchQueue { Self.sessionPool.ransQueue }

    // Confined to `callbackQueue`:
    private var colorMode: ColorMode = .sRGB8
    private var targetFrameRate = 60
    private var width = 0
    private var height = 0
    private var sbCols = 0
    private var sbRows = 0
    private var sbCount = 0
    private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
    private var token = 0
    private var streamContext: StreamContext?
    private var changesBroken = false
    private var nextFrameID: UInt64 = 0
    private var lastSubmittedID: UInt64 = 0
    private var historyEntries = [(id: UInt64, fromID: UInt64)](repeating: (0, 0), count: GSCRegionEncoder.maxChangeHistory)
    private var historyHead = 0
    private var historyCount = 0
    private var historyBits: UnsafeMutablePointer<UInt8>?
    private var unionScratch: UnsafeMutablePointer<UInt8>?

    private var baseBitrate = GSCRegionEncoder.maxBaseBitrate
    private var qualityLevel = 0
    private var bitrateCap: Int?
    private var maxFrameQP = VTHEVCRegionEncoder.defaultMaxFrameQP
    private var smoothMotion = false
    private var preferSharpness = false
    private var compactSyncRecovery = false
    private var refreshSyncPending = false

    // Shared between `callbackQueue` and `workerQueue` under `rateLock`:
    private let rateLock = NSLock()
    private var rate = GSCRateController(bitsPerSecond: 8_000_000)
    private var effortPolicy = GSCAdaptiveEffortPolicy()
    private var steadyAimedBitrate = 8_000_000
    private var motionAimedBitrate = 8_000_000
    private var motionChurnScreens = 0.0
    private var motionLastTimeUS: UInt64 = 0
    private var configSent = false
    private var lastEstimatedCoded64 = 1
    private var unrefinedMotionCoded64 = 0
    private var unrefinedForChromaOnly = false
    private var lastHighQ = 0
    private var lastHighQTimeUS: UInt64 = 0
    private var lastKeyWasClamped420 = false
    private var lastKeyQ = 0
    private var suppressRefineForStream = false
    private var busyRefine = GSCBusyRefine()
    private var burst = GSCMotionBurst()
    /// The last motion frame's tier and settings leave room for a burst.
    private var burstAllowed = false
    private let cachedRefineDelayUS = Atomic<UInt64>(GSCRegionEncoder.postMotionRefineDelayUS)
    /// When the last whole-screen refine was submitted: older frames delivered after it owe nothing.
    private var lastFullRefineUS: UInt64 = 0
    private var armedLosslessWakeSB32: Int?
    private var latestSubmittedFrameID: UInt64 = 0
    private let pendingPostMotionRefine = Atomic<Bool>(false)
    private let pendingLosslessSettle = Atomic<Bool>(false)
    private let cachedNonExactSB32 = Atomic<Int>(0)
    private let cachedMaxPendingFrames = Atomic<Int>(3)
    private let latencyPriority = Atomic<Bool>(false)
    private let cachedBehind = Atomic<Bool>(false)
    private let cachedFrameUS = Atomic<Int>(0)
    private var backlog = GSCBacklog() // under `rateLock`
    private var frameCost = GSCFrameCost() // under `rateLock`
    private let cachedEffortTier = Atomic<Int>(0)
    private let cachedComputeOverloaded = Atomic<Bool>(false)

    public init(callbackQueue: DispatchQueue) {
        self.callbackQueue = callbackQueue
    }

    deinit {
        freeChangeHistory()
        if let ctx = streamContext {
            ctx.cancelled.store(true, ordering: .sequentiallyConsistent)
            streamContext = nil
            let keepInPool = !cachedComputeOverloaded.load(ordering: .relaxed)
            if !keepInPool || !ctx.tryImmediateReturnToPool() {
                let rq = Self.sessionPool.ransQueue
                Self.sessionPool.workerQueue.async {
                    rq.async { ctx.returnToPoolOrClose(pool: keepInPool) }
                }
            }
        }
    }

    public func setColorMode(_ mode: ColorMode) {
        colorMode = mode
    }

    public func setTargetFrameRate(_ hz: Int) {
        targetFrameRate = hz
    }

    public func start(width: Int, height: Int,
                      onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
        stop()
        guard Self.isAvailable, !Self.preparationFailed, !colorMode.is10Bit,
              Self.fitsWorkingSet(width: width, height: height)
        else { return false }

        let initialQ = UInt8(clamping: fixedQ ?? GSCRateController.referenceQ)
        guard let resources = Self.sessionPool.checkout(
            width: width,
            height: height,
            initialQ: initialQ,
            enablePatchCache: enablePatchCache
        ) else {
            return false
        }

        if !Self.preparation.isReady {
            Self.preparation.noteLazyReady(summary: Self.gpuDeviceName ?? "Apple GPU")
        }

        token &+= 1
        let currentToken = token
        let ctx = StreamContext(
            resources: resources,
            token: currentToken,
            enablePatchCache: enablePatchCache
        )

        self.width = width
        self.height = height
        sbCols = (width + 63) / 64
        sbRows = (height + 63) / 64
        sbCount = sbCols * sbRows
        allocateChangeHistory(sbCount: sbCount)

        self.onFrame = onFrame
        self.streamContext = ctx
        changesBroken = false
        nextFrameID = 0
        lastSubmittedID = 0
        compactSyncRecovery = false
        refreshSyncPending = false

        baseBitrate = Self.baseBitrate(width: width, height: height)
        let isBaseApple7 = isBaseApple7GPUOverride ?? Self.isBaseApple7GPU
        let pixels = width * height
        let nowSeconds = Double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e9
        let remembered = (adaptsEffort && fixedEffortTier == nil)
            ? Self.sessionPool.rememberedEffort()
            : nil
        rateLock.withLock {
            rate.restart()
            var seeded = GSCAdaptiveEffortPolicy(isBaseApple7: isBaseApple7, pixels: pixels)
            if let remembered {
                seeded.seed(
                    from: remembered.policy,
                    previousPixels: remembered.pixels,
                    newPixels: pixels,
                    now: nowSeconds
                )
            }
            effortPolicy = seeded
            backlog = GSCBacklog()
            cachedBehind.store(false, ordering: .relaxed)
            frameCost.reset()
            cachedFrameUS.store(0, ordering: .relaxed)
            motionChurnScreens = 0
            motionLastTimeUS = 0
            configSent = false
            lastEstimatedCoded64 = max(1, sbCount / 4)
            unrefinedMotionCoded64 = 0
            unrefinedForChromaOnly = false
            lastHighQ = 0
            lastHighQTimeUS = 0
            lastKeyWasClamped420 = false
            lastKeyQ = 0
            suppressRefineForStream = false
            busyRefine.reset()
            burst.reset()
            lastFullRefineUS = 0
            armedLosslessWakeSB32 = nil
            latestSubmittedFrameID = 0
            syncEffortAtomicsLocked()
        }
        applyRate()
        pendingPostMotionRefine.store(false, ordering: .relaxed)
        pendingLosslessSettle.store(false, ordering: .relaxed)
        cachedNonExactSB32.store(0, ordering: .relaxed)
        return true
    }

    public func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
        encode(bgra: bgra, forceSync: forceSync, timeUS: timeUS, changed: nil)
    }

    public func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64,
                       changed: UnsafeBufferPointer<UInt8>?) {
        guard let ctx = streamContext, onFrame != nil else { return }
        let frameBytes = ctx.frameByteCount
        guard bgra.count >= frameBytes, let srcBase = bgra.baseAddress else {
            changesBroken = true
            deliverNothing(token: ctx.token)
            return
        }

        let validChanged: UnsafeBufferPointer<UInt8>? =
            (!changesBroken && changed != nil && changed!.count == sbCount) ? changed : nil
        changesBroken = true

        let codedFromMap: Int? = validChanged.map { map in
            var c = 0
            for i in 0..<sbCount where map[i] != 0 { c &+= 1 }
            return c
        }

        let slotLease = ctx.acquireSlot()
        nextFrameID &+= 1
        let newID = nextFrameID

        if !slotLease.isOverflow,
           slotLease.heldFrameID != 0,
           lastSubmittedID != 0,
           let map = validChanged,
           let union = buildChangeUnion(targetHeldID: slotLease.heldFrameID, currentMap: map) {
            copyIncrementalBGRA(src: srcBase, dst: slotLease.ptr, union: union, changedCount: union.changedCount)
        } else {
            memcpy(slotLease.ptr, srcBase, frameBytes)
        }

        if let map = validChanged, lastSubmittedID != 0 {
            pushChangeHistory(id: newID, fromID: lastSubmittedID, map: map)
        } else {
            clearChangeHistory()
        }
        lastSubmittedID = newID
        changesBroken = false
        ctx.noteSlotFilled(slotLease, frameID: newID)

        let submitNS = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
        let sbTotal64 = sbCount
        let callbackQueue = self.callbackQueue
        let willForceKey = forceSync || newID == 1
        let sharpLocked = preferSharpness || maxFrameQP < VTHEVCRegionEncoder.defaultMaxFrameQP
        let capSnapshot = bitrateCap
        let recoveringSync = compactSyncRecovery && willForceKey
        if recoveringSync {
            compactSyncRecovery = false
            refreshSyncPending = false
            applyRate()
        }
        let refreshingSync = !recoveringSync && refreshSyncPending && willForceKey
        if refreshSyncPending {
            refreshSyncPending = false
        }
        let compactThin = !sharpLocked && (capSnapshot.map { $0 <= Self.compactSyncCapBps } ?? false)
        let oneShotKeyCeiling: Int? = ((recoveringSync || compactThin)
            && !sharpLocked && quantizerCeiling == nil && !smoothMotion)
            ? Self.compactRecoveryMaxQ
            : nil
        let oneShotMaxKeyBits: Double? = recoveringSync
            ? Double(Self.compactRecoveryMaxSyncBytes * 8)
            : nil
        let canLosslessSettle = supportsInStreamLosslessSettle
        let fixedQSnapshot = fixedQ
        let armedLosslessWake: Int? = rateLock.withLock {
            latestSubmittedFrameID = newID
            let wake = armedLosslessWakeSB32
            armedLosslessWakeSB32 = nil
            if canLosslessSettle, (willForceKey || wake == nil), (fixedQSnapshot ?? 2) > 1 {
                pendingLosslessSettle.store(true, ordering: .relaxed)
            }
            return willForceKey ? nil : wake
        }

        let ransQueue = self.ransQueue

        workerQueue.async { [weak self] in
            ctx.encoderLock.lock()
            var handedToRans = false
            defer {
                if !handedToRans {
                    ctx.finishWorkItem()
                }
                ctx.encoderLock.unlock()
            }
            guard !ctx.cancelled.load(ordering: .sequentiallyConsistent),
                  let enc = ctx.peekEncoder() else {
                ctx.releaseSlot(slotLease, valid: false)
                return
            }

            let forceKey = forceSync || ctx.needsKey
            let settleCap64 = max(1, sbTotal64 / 24)
            let qChosen: Int
            let hadChangedMap: Bool
            let isRefinePass: Bool
            let refineSliceSB32: Int
            var refineSliceRestarts = false
            let isLosslessSettlePass: Bool
            let losslessWakeBudget: UInt32
            let bypassedRateControl: Bool
            let rateFlags: UInt32
            let encodedTier: Int
            if let self {
                if !forceKey, let wakeBudget = armedLosslessWake, self.supportsInStreamLosslessSettle {
                    qChosen = 1
                    hadChangedMap = false
                    isRefinePass = false
                    refineSliceSB32 = 0
                    isLosslessSettlePass = true
                    losslessWakeBudget = UInt32(clamping: max(0, wakeBudget))
                    bypassedRateControl = true
                    encodedTier = self.rateLock.withLock { self.activeTierLocked() }
                    rateFlags = GSCAdaptiveEffortPolicy.rateFlags(
                        forTier: encodedTier,
                        isKey: false,
                        isRefinePass: true,
                        hasChangedMap: false,
                        changedShare: 0
                    )
                } else if let fixed = self.fixedQ {
                    qChosen = max(GSCRateController.hardMinQ, min(GSCRateController.hardMaxQ, fixed))
                    let hasMap: Bool
                    let changedFrac: Double
                    if forceKey {
                        hasMap = true
                        changedFrac = 1.0
                    } else if let c = codedFromMap {
                        hasMap = true
                        changedFrac = sbTotal64 > 0 ? Double(c) / Double(sbTotal64) : 0
                    } else {
                        hasMap = false
                        changedFrac = 1.0
                    }
                    hadChangedMap = hasMap
                    isRefinePass = false
                    refineSliceSB32 = 0
                    isLosslessSettlePass = false
                    losslessWakeBudget = 0
                    bypassedRateControl = true
                    encodedTier = self.rateLock.withLock { self.activeTierLocked() }
                    var flags: UInt32 = 0
                    if (capSnapshot != nil && capSnapshot! < Self.chroma420CapBps) || qChosen >= 36 {
                        flags |= UInt32(GGSC_RATE_FLAG_CLAMP_CHROMA_420)
                    }
                    if (capSnapshot != nil && capSnapshot! < Self.chromaLfCapBps) || qChosen >= 52 {
                        flags |= UInt32(GGSC_RATE_FLAG_CLAMP_CHROMA_LF)
                    }
                    flags |= GSCAdaptiveEffortPolicy.rateFlags(
                        forTier: encodedTier,
                        isKey: forceKey,
                        isRefinePass: false,
                        hasChangedMap: hasMap,
                        changedShare: changedFrac
                    )
                    rateFlags = flags
                } else {
                    let rawBuf = UnsafeRawBufferPointer(start: slotLease.ptr, count: ctx.frameByteCount)
                    let complexity: Double? = (forceKey && self.useKeyComplexity)
                        ? GSCRateController.bgraKeyComplexity(rawBuf, width: ctx.width, height: ctx.height)
                        : nil
                    isLosslessSettlePass = false
                    losslessWakeBudget = 0
                    bypassedRateControl = false
                    (qChosen, hadChangedMap, isRefinePass, refineSliceSB32, rateFlags, encodedTier) = self.rateLock.withLock {
                        self.decideFrameLocked(
                            forceKey: forceKey,
                            codedFromMap: codedFromMap,
                            sbTotal64: sbTotal64,
                            settleCap64: settleCap64,
                            timeUS: timeUS,
                            complexity: complexity,
                            sharpLocked: sharpLocked,
                            recoveringSync: recoveringSync,
                            refreshingSync: refreshingSync,
                            oneShotKeyCeiling: oneShotKeyCeiling,
                            oneShotMaxKeyBits: oneShotMaxKeyBits
                        )
                    }
                    refineSliceRestarts = self.rateLock.withLock { self.busyRefine.sliceRestarts }
                }
            } else {
                ctx.releaseSlot(slotLease, valid: false)
                return
            }

            ggsc_metal_encoder_set_q(enc, UInt8(clamping: qChosen))
            ggsc_metal_encoder_set_rate_flags(enc, rateFlags)
            ggsc_metal_encoder_set_refine_pass(enc, isRefinePass || refineSliceSB32 > 0 ? 1 : 0)
            ggsc_metal_encoder_set_refine_wake_budget(enc, UInt32(clamping: refineSliceSB32), refineSliceRestarts ? 1 : 0)
            ggsc_metal_encoder_set_lossless_wake_budget(enc, losslessWakeBudget)

            let ransSlot = ctx.nextRansSlot
            ctx.nextRansSlot = (ransSlot + 1) & 1
            let ransSlotFree = ctx.ransSlotFree[Int(ransSlot)]
            ransSlotFree.wait()

            var prepInfo = GGSCEncodeInfo()
            let fallbackPtr: UnsafePointer<UInt8>? = slotLease.externalBuf == nil
                ? UnsafePointer(slotLease.ptr.assumingMemoryBound(to: UInt8.self))
                : nil
            let fallbackLen = slotLease.externalBuf == nil ? ctx.slotByteCount : 0
            let prepOK = ggsc_metal_encoder_prepare_frame(
                enc,
                ransSlot,
                slotLease.externalBuf,
                fallbackPtr,
                fallbackLen,
                ctx.width * 4,
                UInt32(ctx.width),
                UInt32(ctx.height),
                forceKey ? 1 : 0,
                &prepInfo
            )
            // Input pixel buffer is no longer read by GPU or CPU after Stage 1 completes.
            ctx.releaseSlot(slotLease, valid: true)

            guard prepOK != 0 else {
                ransSlotFree.signal()
                ctx.streamNeedsKey = true
                handedToRans = true
                ransQueue.async { [weak self] in
                    defer { ctx.finishWorkItem() }
                    guard let self else { return }
                    self.rateLock.withLock {
                        if !bypassedRateControl { self.rate.failed() }
                        if isLosslessSettlePass && self.supportsInStreamLosslessSettle {
                            self.pendingLosslessSettle.store(true, ordering: .relaxed)
                        }
                    }
                    let tok = ctx.token
                    callbackQueue.async { [weak self] in
                        self?.deliver([], sync: false, config: nil, token: tok)
                    }
                }
                return
            }

            ctx.streamNeedsKey = false
            let isKey = prepInfo.is_key != 0
            if isKey { ctx.lastKeyFrameID = newID }
            let keyFrameID = ctx.lastKeyFrameID
            let actualCoded64 = prepInfo.sb_total > 0
                ? (Int(prepInfo.sb_changed) * sbTotal64 + Int(prepInfo.sb_total) - 1) / Int(prepInfo.sb_total)
                : sbTotal64
            let codedShare = prepInfo.sb_total > 0
                ? Double(prepInfo.sb_changed) / Double(prepInfo.sb_total)
                : 1.0
            if let self, !isKey, !isLosslessSettlePass {
                self.rateLock.withLock {
                    if isRefinePass, !isKey, prepInfo.refine_state & UInt16(GGSC_REFINE_RAN) == 0 {
                        // More had changed than the map said, so the encoder left the refine out.
                        self.refineLeftOutLocked(coded64: sbTotal64, timeUS: timeUS)
                    }
                    if refineSliceSB32 > 0 {
                        self.busyRefine.sliceEncoded(sweepOpen: prepInfo.refine_state & UInt16(GGSC_REFINE_SWEEP_OPEN) != 0, timeUS: timeUS)
                        if !self.busyRefine.followsRefine, self.unrefinedMotionCoded64 == 0 {
                            self.pendingPostMotionRefine.store(false, ordering: .relaxed)
                        }
                    }
                    if !hadChangedMap && !isRefinePass && refineSliceSB32 == 0 && sbTotal64 > 0 {
                        let deltaFrac = Double(actualCoded64 - self.lastEstimatedCoded64) / Double(sbTotal64)
                        self.motionChurnScreens = max(0, self.motionChurnScreens + deltaFrac)
                    }
                    self.lastEstimatedCoded64 = actualCoded64
                }
            }

            // Enqueue Stage 2 onto serial `ransQueue` WHILE still holding `ctx.encoderLock` so
            // frames finish rANS and deliver in strict FIFO bitstream order while Frame N+1's
            // GPU+tokenize overlaps immediately upon `encoderLock.unlock()`.
            let prepSnapshot = prepInfo
            let isRefineSlice = refineSliceSB32 > 0
            handedToRans = true
            ransQueue.async { [weak self] in
                defer { ctx.finishWorkItem() }
                // (The payload is copied out below; the slot is free once this stage is over.)
                defer { ransSlotFree.signal() }
                if ctx.cancelled.load(ordering: .sequentiallyConsistent) {
                    return
                }
                guard let encForRans = ctx.peekEncoder() else { return }
                var payload: [UInt8] = []
                var ransSeconds = 0.0
                let ransOK = withUnsafeMutablePointer(to: &payload) { payloadPtr in
                    ggsc_metal_encoder_finish_rans(
                        encForRans,
                        ransSlot,
                        GSCRegionEncoder.copyRansPayloadCallback,
                        payloadPtr,
                        &ransSeconds
                    )
                }
                let finalPayload = payload
                let written = ransOK != 0 && !finalPayload.isEmpty
                    && self?.failsRansForTesting?(newID) != true
                if !written { ctx.lostFrameID.store(newID, ordering: .sequentiallyConsistent) }
                // The encoder's reference already holds a frame lost here, and the Viewer's never will:
                // whatever was prepared from it is lost with it, up to the next key frame.
                guard written, isKey || !ctx.lostFrame(since: keyFrameID) else {
                    if let self {
                        self.rateLock.withLock {
                            if !bypassedRateControl { self.rate.failed() }
                            if isLosslessSettlePass && self.supportsInStreamLosslessSettle {
                                self.pendingLosslessSettle.store(true, ordering: .relaxed)
                            }
                        }
                        let tok = ctx.token
                        callbackQueue.async { [weak self] in
                            self?.deliver([], sync: false, config: nil, token: tok)
                        }
                    }
                    return
                }

                let outLen = finalPayload.count
                let totalEncodeSeconds = prepSnapshot.total_s + ransSeconds
                let overlappedInterWorkMS = Self.overlappedInterWorkMilliseconds(
                    prepareSeconds: prepSnapshot.total_s,
                    ransSeconds: ransSeconds
                )
                let nowNS = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)
                let wallSeconds = nowNS >= submitNS ? Double(nowNS - submitNS) / 1e9 : 0

                guard let self else { return }
                let nowSeconds = Double(nowNS) / 1e9

                let (config, effortSnapshot): ([UInt8]?, (GSCAdaptiveEffortPolicy, Int)?) = self.rateLock.withLock {
                    var snap: (GSCAdaptiveEffortPolicy, Int)?
                    if !isKey && !isRefinePass && !isRefineSlice && !isLosslessSettlePass {
                        self.observeBacklogLocked(milliseconds: overlappedInterWorkMS, now: nowSeconds)
                    }
                    if self.adaptsEffort && self.fixedEffortTier == nil && !isRefinePass && !isRefineSlice && !isLosslessSettlePass {
                        if isKey {
                            self.effortPolicy.observeKey(
                                milliseconds: totalEncodeSeconds * 1000.0,
                                superblocks64: sbTotal64,
                                now: nowSeconds
                            )
                        } else {
                            self.effortPolicy.observeInter(
                                milliseconds: overlappedInterWorkMS,
                                codedShare: codedShare,
                                encodedAtTier: encodedTier,
                                now: nowSeconds
                            )
                        }
                        self.syncEffortAtomicsLocked()
                        snap = (self.effortPolicy, ctx.width * ctx.height)
                    }
                    let postTier = self.activeTierLocked()

                    if isRefinePass && totalEncodeSeconds * 1000.0 >= Self.postMotionRefineMaxMS {
                        self.suppressRefineForStream = true
                    }
                    if !bypassedRateControl {
                        self.rate.wrote(bytes: outLen, actualCoded: hadChangedMap ? nil : actualCoded64)
                        // (a slice's frame has its moving part at a refine's quantizer too)
                        if !isRefineSlice {
                            self.updatePostMotionRefineLocked(
                                isKey: isKey,
                                isRefinePass: isRefinePass && prepSnapshot.refine_state & UInt16(GGSC_REFINE_RAN) != 0,
                                postTier: postTier,
                                qChosen: qChosen,
                                rateFlags: rateFlags,
                                actualCoded64: actualCoded64,
                                sbTotal64: sbTotal64,
                                settleCap64: settleCap64,
                                timeUS: timeUS
                            )
                        }
                    } else if isLosslessSettlePass && prepSnapshot.sb_non_exact == 0 {
                        self.unrefinedMotionCoded64 = 0
                        self.unrefinedForChromaOnly = false
                        self.lastHighQ = 0
                        self.lastKeyWasClamped420 = false
                        self.busyRefine.reset()
                        self.pendingPostMotionRefine.store(false, ordering: .relaxed)
                    }
                    if self.supportsInStreamLosslessSettle {
                        if prepSnapshot.q_used > 1 {
                            self.pendingLosslessSettle.store(true, ordering: .relaxed)
                            self.cachedNonExactSB32.store(max(1, Int(prepSnapshot.sb_non_exact)), ordering: .relaxed)
                        } else if prepSnapshot.sb_non_exact > 0 {
                            self.pendingLosslessSettle.store(true, ordering: .relaxed)
                            self.cachedNonExactSB32.store(Int(prepSnapshot.sb_non_exact), ordering: .relaxed)
                        } else if newID == self.latestSubmittedFrameID {
                            self.pendingLosslessSettle.store(false, ordering: .relaxed)
                            self.cachedNonExactSB32.store(0, ordering: .relaxed)
                        }
                    } else {
                        self.pendingLosslessSettle.store(false, ordering: .relaxed)
                        self.cachedNonExactSB32.store(0, ordering: .relaxed)
                    }
                    guard !self.configSent, isKey else { return (nil, snap) }
                    let cfg = Self.makeConfig(enablePatchCache: ctx.enablePatchCache)
                    guard !cfg.isEmpty else { return (nil, snap) }
                    self.configSent = true
                    return (cfg, snap)
                }
                if let effortSnapshot {
                    Self.sessionPool.rememberEffort(effortSnapshot.0, pixels: effortSnapshot.1)
                }

                if let hook = self.onWritten {
                    hook(FrameStats(
                        isKey: isKey,
                        qUsed: Int(prepSnapshot.q_used),
                        sb32Changed: Int(prepSnapshot.sb_changed),
                        sb32Total: Int(prepSnapshot.sb_total),
                        bytes: outLen,
                        gpuExecSeconds: prepSnapshot.gpu_exec_s,
                        encodeSeconds: totalEncodeSeconds,
                        wallSeconds: wallSeconds,
                        sb32NonExact: Int(prepSnapshot.sb_non_exact)
                    ))
                }

                let tok = ctx.token
                callbackQueue.async { [weak self] in
                    self?.deliver(finalPayload, sync: isKey, config: config, token: tok)
                }
            }
        }
    }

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

    @discardableResult
    public func armProgressiveLosslessSettle(maxWakeSuperblocks32: Int) -> Bool {
        guard supportsInStreamLosslessSettle, streamContext != nil else { return false }
        let budget = max(0, maxWakeSuperblocks32)
        rateLock.withLock {
            armedLosslessWakeSB32 = budget
        }
        return true
    }

    public func scorePerceptualTiles(bgra: UnsafeRawBufferPointer, bytesPerRow: Int,
                                     into scores: UnsafeMutableBufferPointer<UInt16>) -> Bool {
        guard let ctx = streamContext,
              !ctx.cancelled.load(ordering: .relaxed),
              width > 0, height > 0,
              bytesPerRow >= width * 4,
              scores.count >= sbCount,
              let srcBase = bgra.baseAddress,
              let dstBase = scores.baseAddress
        else { return false }
        let (prefixBytes, ov1) = (height - 1).multipliedReportingOverflow(by: bytesPerRow)
        if ov1 { return false }
        let (minBytes, ov2) = prefixBytes.addingReportingOverflow(width * 4)
        if ov2 || bgra.count < minBytes { return false }

        let srcPtr = srcBase.assumingMemoryBound(to: UInt8.self)
        let srcLen = bgra.count
        let outCount = sbCount
        guard ctx.encoderLock.try() else { return false }
        defer { ctx.encoderLock.unlock() }
        guard !ctx.cancelled.load(ordering: .relaxed),
              !ctx.needsKey,
              let enc = ctx.encoder
        else { return false }
        var gpuS = 0.0
        return ggsc_metal_encoder_score_tiles_64(
            enc,
            srcPtr,
            srcLen,
            bytesPerRow,
            dstBase,
            outCount,
            &gpuS
        ) != 0
    }

    public func stop() {
        onFrame = nil
        rateLock.withLock {
            armedLosslessWakeSB32 = nil
        }
        pendingPostMotionRefine.store(false, ordering: .relaxed)
        pendingLosslessSettle.store(false, ordering: .relaxed)
        cachedNonExactSB32.store(0, ordering: .relaxed)
        freeChangeHistory()
        guard let ctx = streamContext else { return }
        streamContext = nil
        ctx.cancelled.store(true, ordering: .sequentiallyConsistent)
        let keepInPool = !isComputeOverloaded
        if !keepInPool || !ctx.tryImmediateReturnToPool() {
            let rq = ransQueue
            workerQueue.async {
                rq.async {
                    ctx.returnToPoolOrClose(pool: keepInPool)
                }
            }
        }
    }

    // MARK: - Rate Control Wiring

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

    public var effectiveTargetPercent: Int {
        if smoothMotion { return smoothTargetPercent }
        if let fixed = targetPercent { return fixed }
        return Self.adaptiveTargetPercent(forCap: bitrateCap)
    }

    public var aimedBitrate: Int {
        AV1Rate.target(base: baseBitrate, level: qualityLevel, cap: bitrateCap)
            * effectiveTargetPercent / 100
    }

    /// Active quantizer ceiling (`1...63`), mapping `maxFrameQP` (`34 -> 42`, sharp `28 -> 35`) or
    /// `smoothQuantizerCeiling` (`48`) identically to `HybridRegionEncoder`.
    public var maxQ: Int {
        let raw = quantizerCeiling ?? (smoothMotion
            ? smoothQuantizerCeiling
            : AV1Rate.quantizer(forFrameQP: maxFrameQP))
        return max(GSCRateController.hardMinQ, min(GSCRateController.hardMaxQ, raw))
    }

    public var rateState: GSCRateController {
        rateLock.withLock { rate }
    }

    public var effortState: GSCAdaptiveEffortPolicy {
        rateLock.withLock { effortPolicy }
    }

    /// Effective per-frame inter stage cost (`ms`) under 2-slot GPU+tokenize / serial-rANS overlap:
    /// Stage 1 (`prepareSeconds` on `workerQueue`) and Stage 2 (`ransSeconds` on `ransQueue`) run
    /// concurrently across consecutive frames, so steady-state pacing is bounded by `max`, not `+`.
    package static func overlappedInterWorkMilliseconds(prepareSeconds: Double, ransSeconds: Double) -> Double {
        max(prepareSeconds, ransSeconds) * 1000.0
    }

    /// Package test hook: mutate `effortPolicy` atomically under `rateLock` and synchronize atomics.
    package func configureEffortForTesting(_ body: (inout GSCAdaptiveEffortPolicy) -> Void) {
        rateLock.withLock {
            body(&effortPolicy)
            syncEffortAtomicsLocked()
        }
    }

    /// Package test hook: exercises the exact per-frame rate-controller and effort-flag decision
    /// path without requiring a physical Metal GPU.
    package func simulateFrameDecisionForTesting(
        width: Int,
        height: Int,
        forceKey: Bool,
        coded64: Int?,
        timeUS: UInt64,
        complexity: Double? = nil,
        wroteBytes: Int? = nil
    ) -> (q: Int, isRefinePass: Bool, refineSliceSB32: Int, rateFlags: UInt32, encodedTier: Int, aimedBps: Int) {
        self.width = width
        self.height = height
        sbCols = (width + 63) / 64
        sbRows = (height + 63) / 64
        sbCount = sbCols * sbRows
        baseBitrate = Self.baseBitrate(width: width, height: height)
        applyRate()
        let sharpLocked = preferSharpness || maxFrameQP < VTHEVCRegionEncoder.defaultMaxFrameQP
        let settleCap64 = max(1, sbCount / 24)
        return rateLock.withLock {
            let (q, hasMap, refine, slice, flags, tier) = decideFrameLocked(
                forceKey: forceKey,
                codedFromMap: coded64,
                sbTotal64: sbCount,
                settleCap64: settleCap64,
                timeUS: timeUS,
                complexity: complexity,
                sharpLocked: sharpLocked,
                recoveringSync: false,
                refreshingSync: false,
                oneShotKeyCeiling: nil,
                oneShotMaxKeyBits: nil
            )
            let aimed = rate.bitsPerSecond
            if let wroteBytes {
                let actual = coded64 ?? lastEstimatedCoded64
                rate.wrote(bytes: wroteBytes, actualCoded: hasMap ? nil : actual)
                if slice == 0 {
                    updatePostMotionRefineLocked(
                        isKey: forceKey,
                        isRefinePass: refine,
                        postTier: tier,
                        qChosen: q,
                        rateFlags: flags,
                        actualCoded64: actual,
                        sbTotal64: sbCount,
                        settleCap64: settleCap64,
                        timeUS: timeUS
                    )
                }
            }
            return (q, refine, slice, flags, tier, aimed)
        }
    }

    private func refineDelayLocked() -> UInt64 {
        burstAllowed && burst.refinesSoon(linkBps: rate.linkBitsPerSecond)
            ? GSCMotionBurst.refineDelayUS : Self.postMotionRefineDelayUS
    }

    private func activeTierLocked() -> Int {
        if let fixed = fixedEffortTier {
            return min(2, max(0, fixed))
        }
        return adaptsEffort ? effortPolicy.tier : 0
    }

    private func observeBacklogLocked(milliseconds: Double, now: Double) {
        backlog.observe(milliseconds: milliseconds, now: now)
        cachedBehind.store(backlog.isBehind, ordering: .relaxed)
        frameCost.observe(milliseconds: milliseconds)
        cachedFrameUS.store(frameCost.medianUS, ordering: .relaxed)
    }

    /// Package test hook: an inter frame's encode, as a written frame reports it.
    package func observeBacklogForTesting(milliseconds: Double, now: Double) {
        rateLock.withLock { observeBacklogLocked(milliseconds: milliseconds, now: now) }
    }

    private func syncEffortAtomicsLocked() {
        let tier = activeTierLocked()
        let workMS = (adaptsEffort && fixedEffortTier == nil) ? effortPolicy.interWorkMS : 0
        cachedEffortTier.store(tier, ordering: .relaxed)
        cachedMaxPendingFrames.store(
            GSCAdaptiveEffortPolicy.maxPendingFrames(forTier: tier, interWorkMS: workMS),
            ordering: .relaxed
        )
        let overloaded = (adaptsEffort && fixedEffortTier == nil) && effortPolicy.isComputeOverloaded
        cachedComputeOverloaded.store(overloaded, ordering: .relaxed)
        if !GSCAdaptiveEffortPolicy.allowsPostMotionRefine(forTier: tier) {
            unrefinedMotionCoded64 = 0
            lastHighQ = 0
            pendingPostMotionRefine.store(false, ordering: .relaxed)
        }
    }

    public func armInitialStartupRefineIfNeeded() -> Bool {
        let total = sbCount
        guard total > 0 else { return false }
        return rateLock.withLock {
            guard !suppressRefineForStream,
                  lastKeyWasClamped420,
                  unrefinedMotionCoded64 == 0,
                  GSCAdaptiveEffortPolicy.allowsPostMotionRefine(forTier: activeTierLocked()),
                  (rate.linkBitsPerSecond ?? Int.max) >= Self.chroma420CapBps else {
                return false
            }
            lastKeyWasClamped420 = false
            unrefinedMotionCoded64 = total
            unrefinedForChromaOnly = lastKeyQ < Self.postMotionRefineMinQ
            lastHighQ = max(lastKeyQ, Self.postMotionRefineMinQ)
            pendingPostMotionRefine.store(true, ordering: .relaxed)
            return true
        }
    }

    private func refineLeftOutLocked(coded64: Int, timeUS: UInt64) {
        unrefinedMotionCoded64 = coded64
        lastHighQ = max(lastHighQ, Self.postMotionRefine444MaxQ)
        lastHighQTimeUS = timeUS
        lastFullRefineUS = 0
        busyRefine.reset()
        pendingPostMotionRefine.store(true, ordering: .relaxed)
    }

    private func updatePostMotionRefineLocked(
        isKey: Bool,
        isRefinePass: Bool,
        postTier: Int,
        qChosen: Int,
        rateFlags: UInt32,
        actualCoded64: Int,
        sbTotal64: Int,
        settleCap64: Int,
        timeUS: UInt64
    ) {
        let wasClamped420 = (rateFlags & UInt32(GGSC_RATE_FLAG_CLAMP_CHROMA_420)) != 0
        // (decided before the last whole-screen refine and delivered after it, which covers it)
        if !isKey && !isRefinePass && lastFullRefineUS != 0 && timeUS <= lastFullRefineUS { return }
        let effortForced420 = wasClamped420 && qChosen < 36
        let linkCapBps = rate.linkBitsPerSecond ?? Int.max
        let wantsChroma444Refine = effortForced420 && linkCapBps >= Self.chroma420CapBps
        if isKey {
            lastKeyWasClamped420 = wasClamped420
            lastKeyQ = qChosen
        }
        if isRefinePass || suppressRefineForStream || !GSCAdaptiveEffortPolicy.allowsPostMotionRefine(forTier: postTier) {
            unrefinedMotionCoded64 = 0
            unrefinedForChromaOnly = false
            lastHighQ = 0
            if isRefinePass { lastKeyWasClamped420 = false }
            pendingPostMotionRefine.store(isRefinePass && !suppressRefineForStream && busyRefine.followsRefine, ordering: .relaxed)
        } else if isKey {
            if wantsChroma444Refine {
                unrefinedMotionCoded64 = sbTotal64
                unrefinedForChromaOnly = qChosen < Self.postMotionRefineMinQ
                lastHighQ = max(qChosen, Self.postMotionRefineMinQ)
                lastHighQTimeUS = timeUS
                pendingPostMotionRefine.store(true, ordering: .relaxed)
            } else {
                unrefinedMotionCoded64 = 0
                unrefinedForChromaOnly = false
                lastHighQ = 0
                pendingPostMotionRefine.store(false, ordering: .relaxed)
            }
        } else if actualCoded64 > settleCap64 {
            let wantsHighQRefine = qChosen >= Self.postMotionRefineMinQ && linkCapBps >= Self.provenThinCapBps
            if wantsHighQRefine || wantsChroma444Refine {
                unrefinedMotionCoded64 = max(unrefinedMotionCoded64, actualCoded64)
                unrefinedForChromaOnly = !wantsHighQRefine && wantsChroma444Refine
                lastHighQ = wantsChroma444Refine ? max(qChosen, Self.postMotionRefineMinQ) : qChosen
                lastHighQTimeUS = timeUS
                pendingPostMotionRefine.store(true, ordering: .relaxed)
            } else if actualCoded64 >= max(1, sbTotal64 / 2) {
                unrefinedMotionCoded64 = 0
                unrefinedForChromaOnly = false
                lastHighQ = 0
                lastKeyWasClamped420 = false
                pendingPostMotionRefine.store(false, ordering: .relaxed)
            }
        }
    }

    private func decideFrameLocked(
        forceKey: Bool,
        codedFromMap: Int?,
        sbTotal64: Int,
        settleCap64: Int,
        timeUS: UInt64,
        complexity: Double?,
        sharpLocked: Bool,
        recoveringSync: Bool,
        refreshingSync: Bool,
        oneShotKeyCeiling: Int?,
        oneShotMaxKeyBits: Double?
    ) -> (q: Int, hasMap: Bool, isRefinePass: Bool, refineSliceSB32: Int, rateFlags: UInt32, encodedTier: Int) {
        let activeTier = activeTierLocked()
        if !GSCAdaptiveEffortPolicy.allowsPostMotionRefine(forTier: activeTier) && unrefinedMotionCoded64 > 0 {
            unrefinedMotionCoded64 = 0
            lastHighQ = 0
            pendingPostMotionRefine.store(false, ordering: .relaxed)
        }
        let coded64: Int
        let hasMap: Bool
        var refine = false
        var sliceSB32 = 0
        var minQOverride: Int?
        var maxQOverride: Int?
        if forceKey {
            coded64 = sbTotal64
            hasMap = true
        } else if let c = codedFromMap {
            let linkCapNow = rate.linkBitsPerSecond ?? Int.max
            if c <= settleCap64, busyRefine.followsRefine, unrefinedMotionCoded64 == 0, linkCapNow >= Self.chroma420CapBps {
                // The last refine was held coarse by a link that has since proved faster: do it again whole.
                unrefinedMotionCoded64 = sbTotal64
                unrefinedForChromaOnly = false
                lastHighQ = Self.postMotionRefine444MaxQ + Self.postMotionRefineStepDownQ
            }
            let minRefineCap = unrefinedForChromaOnly ? Self.chroma420CapBps : Self.provenThinCapBps
            if !suppressRefineForStream,
               GSCAdaptiveEffortPolicy.allowsPostMotionRefine(forTier: activeTier),
               c <= settleCap64,
               unrefinedMotionCoded64 > 0,
               linkCapNow >= minRefineCap,
               timeUS >= lastHighQTimeUS &+ refineDelayLocked() {
                coded64 = max(c, min(sbTotal64, max(1, (unrefinedMotionCoded64 * 3 + 3) / 4)))
                hasMap = false
                refine = true
                let steppedDownQ = max(rate.minQ, lastHighQ - Self.postMotionRefineStepDownQ)
                if (rate.linkBitsPerSecond ?? Int.max) >= Self.chroma420CapBps {
                    maxQOverride = min(Self.postMotionRefine444MaxQ, steppedDownQ)
                } else {
                    maxQOverride = steppedDownQ
                }
                pendingPostMotionRefine.store(false, ordering: .relaxed)
                // Used up now, not when it is delivered: the next frame may be decided before that.
                unrefinedMotionCoded64 = 0
                lastFullRefineUS = timeUS
            } else if !suppressRefineForStream,
                      linkCapNow >= (c <= settleCap64 ? Self.provenThinCapBps : Self.chroma420CapBps),
                      c > settleCap64 || unrefinedMotionCoded64 == 0,
                      GSCBusyRefine.sliceSB32(tier: activeTier, still: c == 0, linkBps: rate.linkBitsPerSecond) > 0,
                      busyRefine.isDue(coded64: c, total64: sbTotal64, timeUS: timeUS) {
                let blocks = GSCBusyRefine.sliceSB32(tier: activeTier, still: c == 0, linkBps: rate.linkBitsPerSecond)
                let withSlice = min(sbTotal64, c + (blocks + 3) / 4)
                var trial = rate
                trial.bitsPerSecond = steadyAimedBitrate
                let trialQ = trial.decide(key: false, coded: withSlice, timeUS: timeUS)
                if busyRefine.takesSlice(
                    atQ: trialQ,
                    inDebt: trial.debtBits * Double(GSCBusyRefine.debtShare)
                        > Double(trial.bitsPerSecond) * Double(trial.bufferUS) / 1e6,
                    still: c == 0,
                    timeUS: timeUS
                ) {
                    sliceSB32 = blocks
                    coded64 = withSlice
                    hasMap = false
                    maxQOverride = busyRefine.sliceMaxQ
                    busyRefine.sliceChosen(timeUS: timeUS)
                } else {
                    coded64 = c
                    hasMap = true
                }
            } else {
                if c == 0, unrefinedMotionCoded64 == 0 {
                    // Asked for a refine that isn't possible now: don't ask for empty frames again.
                    pendingPostMotionRefine.store(false, ordering: .relaxed)
                }
                coded64 = c
                hasMap = true
            }
        } else {
            coded64 = lastEstimatedCoded64
            hasMap = false
        }

        let changedFrac = sbTotal64 > 0 ? Double(coded64) / Double(sbTotal64) : 0
        if refine {
            motionChurnScreens = 0
            motionLastTimeUS = max(motionLastTimeUS, timeUS)
        } else if !forceKey {
            var dtMotionUS: UInt64 = motionLastTimeUS > 0 && timeUS > motionLastTimeUS
                ? min(2_000_000, timeUS - motionLastTimeUS)
                : 16_667
            if activeTier >= 1 && changedFrac >= Self.denseMotionMinFraction {
                dtMotionUS = min(dtMotionUS, Self.slowTierMaxMotionDecayUS)
            }
            motionLastTimeUS = max(motionLastTimeUS, timeUS)
            let decay = exp(-Double(dtMotionUS) / Self.continuousMotionWindowUS)
            motionChurnScreens = motionChurnScreens * decay + changedFrac
        } else if motionLastTimeUS > 0 && timeUS > motionLastTimeUS {
            let dtMotionUS = min(2_000_000, timeUS - motionLastTimeUS)
            motionLastTimeUS = timeUS
            motionChurnScreens *= exp(-Double(dtMotionUS) / Self.continuousMotionWindowUS)
        } else {
            motionLastTimeUS = max(motionLastTimeUS, timeUS)
        }

        let inContinuousMotion = motionChurnScreens >= Self.continuousMotionChurnThreshold
        let fullFrameJump = changedFrac >= 0.50
        let slowTierDenseMotion = activeTier >= 1 && changedFrac >= Self.slowTierMotionMinFraction
        rate.bitsPerSecond = (!forceKey && !refine && (inContinuousMotion || fullFrameJump || slowTierDenseMotion))
            ? motionAimedBitrate
            : steadyAimedBitrate
        if !forceKey && !refine && sliceSB32 == 0 {
            burst.noteFrame(coded64: coded64, total64: sbTotal64, timeUS: timeUS)
            burstAllowed = activeTier == 0 && !smoothMotion && targetPercent == nil
            if burstAllowed, burst.isOn(timeUS: timeUS), burst.isMoving(timeUS: timeUS),
               let bits = GSCMotionBurst.bitrate(aim: motionAimedBitrate, linkBps: rate.linkBitsPerSecond) {
                rate.bitsPerSecond = max(rate.bitsPerSecond, bits)
            }
            cachedRefineDelayUS.store(refineDelayLocked(), ordering: .relaxed)
        }

        let liveCap = rate.linkBitsPerSecond
        let bucketCapBits = Double(max(1, rate.bitsPerSecond)) * Double(rate.bufferUS) / 1e6
        let bucketPressured = rate.debtBits * 2 >= bucketCapBits
        let highHeadroom = activeTier == 0
            && !bucketPressured
            && (liveCap == nil || liveCap! >= Self.highHeadroomMotionCapBps)
        if !forceKey && !refine && sliceSB32 == 0 && minQ == nil {
            let balMinQ = highHeadroom ? Self.highHeadroomContinuousMotionMinQ : Self.continuousMotionMinQ
            let sharpMinQ = highHeadroom ? Self.sharpHighHeadroomContinuousMotionMinQ : Self.sharpContinuousMotionMinQ
            if fullFrameJump {
                minQOverride = sharpLocked ? sharpMinQ : balMinQ
            } else if (inContinuousMotion && changedFrac >= Self.denseMotionMinFraction) || slowTierDenseMotion {
                minQOverride = sharpLocked ? sharpMinQ : balMinQ
            }
        }

        let savedMaxQ = rate.maxQ
        let taperRefresh = refreshingSync && keyLinkUS == nil && keyBudgetUS == nil
        if forceKey {
            if let kc = oneShotKeyCeiling {
                rate.maxQ = max(rate.maxQ, kc)
            } else if !sharpLocked && quantizerCeiling == nil && !smoothMotion,
                      let cap = liveCap {
                if cap <= Self.compactSyncCapBps {
                    rate.maxQ = max(rate.maxQ, Self.compactRecoveryMaxQ)
                } else if cap <= Self.ultraThinCapBps {
                    rate.maxQ = max(rate.maxQ, Self.ultraThinMaxQ)
                } else if cap < Self.chromaLfCapBps {
                    rate.maxQ = max(rate.maxQ, Self.sub1p5MbitKeyMaxQ)
                } else if cap < Self.provenThinCapBps {
                    rate.maxQ = max(rate.maxQ, Self.thinLinkKeyMaxQ)
                } else if cap < Self.chroma420CapBps {
                    rate.maxQ = max(rate.maxQ, Self.startupKeyMaxQ)
                }
            }
            if let kb = oneShotMaxKeyBits { rate.maxKeyTargetBits = kb }
        } else if !refine && sliceSB32 == 0 && quantizerCeiling == nil && !smoothMotion {
            let highChurn = motionChurnScreens >= Self.highChurnMotionThreshold && changedFrac >= 0.50
            if !sharpLocked {
                if let cap = liveCap, cap < Self.chroma420CapBps {
                    rate.maxQ = max(rate.maxQ, Self.startupInterMaxQ)
                }
                if highChurn {
                    let motionCeiling = bucketPressured
                        ? Self.pressuredContinuousMotionMaxQ
                        : Self.continuousMotionMaxQ
                    rate.maxQ = max(rate.maxQ, motionCeiling)
                }
            } else if changedFrac >= 0.50 {
                rate.maxQ = max(rate.maxQ, Self.sharpContinuousMotionMaxQ)
            }
        }
        let q = rate.decide(
            key: forceKey,
            coded: coded64,
            timeUS: timeUS,
            complexity: complexity,
            minQOverride: minQOverride,
            maxQOverride: maxQOverride,
            refresh: taperRefresh
        )
        rate.maxQ = savedMaxQ
        if refine {
            busyRefine.noteFullRefine(q: q, total64: sbTotal64, timeUS: timeUS)
        } else if sliceSB32 == 0 {
            busyRefine.noteFrame(q: q, coded64: coded64, total64: sbTotal64, timeUS: timeUS)
        }
        if forceKey {
            rate.maxKeyTargetBits = nil
        }
        let liveCompactThin = !sharpLocked && (liveCap.map { $0 <= Self.compactSyncCapBps } ?? false)
        let compactSyncKey = forceKey && (recoveringSync || liveCompactThin) && !sharpLocked
        var flags: UInt32 = 0
        if compactSyncKey
            || (liveCap != nil && liveCap! < Self.keyBoostDisableCapBps)
            || q >= 28 {
            flags |= UInt32(GGSC_RATE_FLAG_DISABLE_KEY_BOOST)
        }
        if (liveCap != nil && liveCap! < Self.chroma420CapBps) || q >= 36 {
            flags |= UInt32(GGSC_RATE_FLAG_CLAMP_CHROMA_420)
        }
        if (liveCap != nil && liveCap! < Self.chromaLfCapBps) || q >= 52 {
            flags |= UInt32(GGSC_RATE_FLAG_CLAMP_CHROMA_LF)
        }
        if compactSyncKey {
            flags |= UInt32(GGSC_RATE_FLAG_COMPACT_SYNC)
        }
        flags |= GSCAdaptiveEffortPolicy.rateFlags(
            forTier: activeTier,
            isKey: forceKey,
            isRefinePass: refine || sliceSB32 > 0,
            hasChangedMap: hasMap,
            changedShare: changedFrac
        )
        return (q, hasMap, refine, sliceSB32, flags, activeTier)
    }

    private func applyRate() {
        let steadyBits = aimedBitrate
        let cap = bitrateCap
        let baseCeiling = maxQ
        let sharpLocked = preferSharpness || maxFrameQP < VTHEVCRegionEncoder.defaultMaxFrameQP
        let motionBits: Int
        if targetPercent != nil || smoothMotion || width <= 0 || height <= 0 {
            motionBits = steadyBits
        } else {
            let mBase = Self.continuousMotionBaseBitrate(width: width, height: height, preferSharpness: sharpLocked)
            motionBits = min(
                steadyBits,
                AV1Rate.target(base: mBase, level: qualityLevel, cap: cap) * effectiveTargetPercent / 100
            )
        }
        let compactThin = !sharpLocked && (compactSyncRecovery || (cap.map { $0 <= Self.compactSyncCapBps } ?? false))
        let ultraThin = !sharpLocked && (compactSyncRecovery || (cap.map { $0 <= Self.ultraThinCapBps } ?? false))
        let ceiling: Int
        if quantizerCeiling == nil && !smoothMotion && !sharpLocked {
            if compactThin {
                ceiling = max(baseCeiling, Self.compactRecoveryMaxQ)
            } else if ultraThin {
                ceiling = max(baseCeiling, Self.ultraThinMaxQ)
            } else if let cap, cap < Self.chromaLfCapBps {
                ceiling = max(baseCeiling, Self.sub1p5MbitMaxQ)
            } else if let cap, cap < Self.provenThinCapBps {
                ceiling = max(baseCeiling, Self.provenThinMaxQ)
            } else {
                ceiling = baseCeiling
            }
        } else {
            ceiling = baseCeiling
        }
        let floor = minQ
        let keyB = keyBudgetUS
        let effectiveKeyL = keyLinkUS ?? (ultraThin ? Self.ultraThinKeyLinkUS : GSCRateController.defaultKeyLinkUS)
        let useComp = useKeyComplexity
        rateLock.withLock {
            steadyAimedBitrate = steadyBits
            motionAimedBitrate = motionBits
            rate.bitsPerSecond = motionChurnScreens >= Self.continuousMotionChurnThreshold ? motionBits : steadyBits
            rate.linkBitsPerSecond = cap
            rate.maxQ = ceiling
            rate.keyLinkUS = effectiveKeyL
            rate.keyBudgetUS = keyB ?? GSCRateController.defaultKeyBudgetUS
            rate.minQ = floor ?? 8
            rate.useKeyComplexity = useComp
            if unrefinedMotionCoded64 > 0 {
                let liveCapNow = cap ?? Int.max
                let minCap = unrefinedForChromaOnly ? Self.chroma420CapBps : Self.provenThinCapBps
                if compactThin || suppressRefineForStream || liveCapNow < minCap {
                    unrefinedMotionCoded64 = 0
                    unrefinedForChromaOnly = false
                    lastHighQ = 0
                    pendingPostMotionRefine.store(false, ordering: .relaxed)
                }
            }
        }
    }

    private func deliverNothing(token: Int) {
        callbackQueue.async { [weak self] in
            self?.deliver([], sync: false, config: nil, token: token)
        }
    }

    private func deliver(_ data: [UInt8], sync: Bool, config: [UInt8]?, token: Int) {
        guard token == self.token, let onFrame else { return }
        onFrame(data, sync, config)
    }

    // MARK: - Zero-allocation Change History & Incremental BGRA Copy

    private func allocateChangeHistory(sbCount: Int) {
        freeChangeHistory()
        guard sbCount > 0 else { return }
        let histBytes = Self.maxChangeHistory * sbCount
        let hb = UnsafeMutablePointer<UInt8>.allocate(capacity: histBytes)
        hb.initialize(repeating: 0, count: histBytes)
        let us = UnsafeMutablePointer<UInt8>.allocate(capacity: sbCount)
        us.initialize(repeating: 0, count: sbCount)
        historyBits = hb
        unionScratch = us
        clearChangeHistory()
    }

    private func freeChangeHistory() {
        historyBits?.deallocate()
        historyBits = nil
        unionScratch?.deallocate()
        unionScratch = nil
        clearChangeHistory()
    }

    private func clearChangeHistory() {
        historyHead = 0
        historyCount = 0
    }

    private func pushChangeHistory(id: UInt64, fromID: UInt64, map: UnsafeBufferPointer<UInt8>) {
        guard let hb = historyBits, let base = map.baseAddress, sbCount > 0 else { return }
        let slot: Int
        if historyCount < Self.maxChangeHistory {
            slot = (historyHead + historyCount) % Self.maxChangeHistory
            historyCount += 1
        } else {
            slot = historyHead
            historyHead = (historyHead + 1) % Self.maxChangeHistory
        }
        historyEntries[slot] = (id: id, fromID: fromID)
        memcpy(hb + slot * sbCount, base, sbCount)
    }

    private struct UnionPlan {
        let ptr: UnsafePointer<UInt8>
        let changedCount: Int
    }

    private func buildChangeUnion(targetHeldID: UInt64, currentMap: UnsafeBufferPointer<UInt8>) -> UnionPlan? {
        guard let hb = historyBits, let union = unionScratch,
              let curBase = currentMap.baseAddress, sbCount > 0
        else { return nil }
        memcpy(union, curBase, sbCount)
        var at = lastSubmittedID
        for _ in 0...historyCount {
            if at == targetHeldID {
                var count = 0
                for i in 0..<sbCount where union[i] != 0 { count &+= 1 }
                return UnionPlan(ptr: UnsafePointer(union), changedCount: count)
            }
            var foundSlot: Int?
            for k in 0..<historyCount {
                let idx = (historyHead + historyCount - 1 - k) % Self.maxChangeHistory
                if historyEntries[idx].id == at {
                    foundSlot = idx
                    break
                }
            }
            guard let s = foundSlot else { return nil }
            let stepPtr = hb + s * sbCount
            for i in 0..<sbCount where stepPtr[i] != 0 { union[i] = 1 }
            at = historyEntries[s].fromID
        }
        return nil
    }

    private func copyIncrementalBGRA(src: UnsafeRawPointer, dst: UnsafeMutableRawPointer,
                                     union: UnionPlan, changedCount: Int) {
        if changedCount == 0 { return }
        let frameBytes = width * height * 4
        if changedCount * 4 >= sbCount * 3 {
            memcpy(dst, src, frameBytes)
            return
        }
        let rowStride = width * 4
        let srcBytes = src.assumingMemoryBound(to: UInt8.self)
        let dstBytes = dst.assumingMemoryBound(to: UInt8.self)
        for sr in 0..<sbRows {
            let rowBase = sr * sbCols
            let y0 = sr * 64
            let rh = min(64, height - y0)
            var sc = 0
            while sc < sbCols {
                guard union.ptr[rowBase + sc] != 0 else {
                    sc &+= 1
                    continue
                }
                let sc0 = sc
                while sc < sbCols && union.ptr[rowBase + sc] != 0 { sc &+= 1 }
                if sc0 == 0 && sc == sbCols {
                    let off = y0 * rowStride
                    memcpy(dstBytes + off, srcBytes + off, rh * rowStride)
                } else {
                    let x0 = sc0 * 64
                    let rw = min(sc * 64, width) - x0
                    let spanBytes = rw * 4
                    for r in y0..<(y0 + rh) {
                        let off = r * rowStride + x0 * 4
                        memcpy(dstBytes + off, srcBytes + off, spanBytes)
                    }
                }
            }
        }
    }

    // MARK: - Process-wide Pipeline Preparation State

    private final class Preparation: @unchecked Sendable {
        private let lock = NSLock()
        private var started = false
        private var outcome: Bool?
        private var readySummary: String?
        private var failureError: String?
        private var waiting: [@Sendable (Bool) -> Void] = []

        func begin(_ done: (@Sendable (Bool) -> Void)?) -> Bool {
            let (first, known): (Bool, Bool?) = lock.withLock {
                if outcome == nil, let done { waiting.append(done) }
                defer { started = true }
                return (!started, outcome)
            }
            if let known { done?(known) }
            return first && known == nil
        }

        func end(ready: Bool, summary: String? = nil, error: String? = nil) {
            let waiters: [@Sendable (Bool) -> Void] = lock.withLock {
                started = true
                outcome = ready
                if let summary { readySummary = summary }
                failureError = ready ? nil : error
                defer { waiting = [] }
                return waiting
            }
            for w in waiters { w(ready) }
        }

        func noteLazyReady(summary: String) {
            lock.withLock {
                if outcome == nil {
                    started = true
                    outcome = true
                    readySummary = summary
                    failureError = nil
                }
            }
        }

        var isReady: Bool { lock.withLock { outcome == true } }
        var failed: Bool { lock.withLock { outcome == false } }
        var summary: String? { lock.withLock { readySummary } }
        var error: String? { lock.withLock { failureError } }
    }

    // MARK: - Pooled GPU Session & 3-Slot Page-Aligned Ring Context

    private struct PooledResources: @unchecked Sendable {
        let width: Int
        let height: Int
        let frameByteCount: Int
        let slotByteCount: Int
        let encoder: OpaquePointer
        var slots: [StreamContext.RingSlot]
    }

    private final class SharedSessionPool: @unchecked Sendable {
        let workerQueue = DispatchQueue(label: "glassact.gsc4.encode", qos: .userInteractive)
        let ransQueue = DispatchQueue(label: "glassact.gsc4.rans", qos: .userInteractive)
        private let lock = NSLock()
        private var cached: PooledResources?
        private var lastEffort: (policy: GSCAdaptiveEffortPolicy, pixels: Int)?
        private var generation: UInt64 = 0
        private var checkoutEpoch: UInt64 = 0
        private var prewarmGen: UInt64 = 0
        private var reuses = 0

        var reuseCount: Int { lock.withLock { reuses } }
        var hasCachedSession: Bool { lock.withLock { cached != nil } }

        func rememberEffort(_ policy: GSCAdaptiveEffortPolicy, pixels: Int) {
            lock.withLock { lastEffort = (policy, pixels) }
        }

        func rememberedEffort() -> (policy: GSCAdaptiveEffortPolicy, pixels: Int)? {
            lock.withLock { lastEffort }
        }

        static func destroy(_ res: PooledResources) {
            for s in res.slots {
                if let ext = s.externalBuf {
                    ggsc_external_buffer_free(ext)
                }
                free(s.ptr)
            }
            ggsc_metal_encoder_free(res.encoder)
        }

        func checkout(
            width: Int,
            height: Int,
            initialQ: UInt8,
            enablePatchCache: Bool
        ) -> PooledResources? {
            let existing: PooledResources? = lock.withLock {
                generation &+= 1
                checkoutEpoch &+= 1
                let prev = cached
                cached = nil
                return prev
            }
            if var hit = existing {
                if hit.width == width && hit.height == height {
                    for i in 0..<hit.slots.count {
                        hit.slots[i].heldFrameID = 0
                        hit.slots[i].inUse = false
                    }
                    ggsc_metal_encoder_reset(hit.encoder, initialQ, enablePatchCache ? 1 : 0)
                    lock.withLock { reuses &+= 1 }
                    return hit
                }
                // Free mismatched geometry immediately before allocating the new resolution so
                // 8 GB Apple7 Macs never hold old + new DPBs simultaneously.
                Self.destroy(hit)
            }

            guard let rawEnc = ggsc_metal_encoder_new(
                initialQ,
                enablePatchCache ? 1 : 0,
                UInt32(width),
                UInt32(height)
            ) else {
                return nil
            }
            let frameBytes = width * height * 4
            let align = GSCRegionEncoder.pageAlignment
            let alignedBytes = max(align, (frameBytes + align - 1) & ~(align - 1))
            var allocated: [StreamContext.RingSlot] = []
            allocated.reserveCapacity(GSCRegionEncoder.ringSlotCount)
            for _ in 0..<GSCRegionEncoder.ringSlotCount {
                var raw: UnsafeMutableRawPointer?
                guard posix_memalign(&raw, align, alignedBytes) == 0, let valid = raw else {
                    for s in allocated {
                        if let ext = s.externalBuf { ggsc_external_buffer_free(ext) }
                        free(s.ptr)
                    }
                    ggsc_metal_encoder_free(rawEnc)
                    return nil
                }
                if alignedBytes > frameBytes {
                    memset(valid.advanced(by: frameBytes), 0, alignedBytes - frameBytes)
                }
                let ext = ggsc_metal_encoder_create_external_buffer(
                    rawEnc,
                    valid.assumingMemoryBound(to: UInt8.self),
                    alignedBytes
                )
                allocated.append(
                    StreamContext.RingSlot(ptr: valid, externalBuf: ext, heldFrameID: 0, inUse: false)
                )
            }
            return PooledResources(
                width: width,
                height: height,
                frameByteCount: frameBytes,
                slotByteCount: alignedBytes,
                encoder: rawEnc,
                slots: allocated
            )
        }

        func checkin(_ incoming: PooledResources) {
            var res = incoming
            for i in 0..<res.slots.count {
                res.slots[i].heldFrameID = 0
                res.slots[i].inUse = false
            }
            let (evicted, parkedGen): (PooledResources?, UInt64) = lock.withLock {
                generation &+= 1
                let old = cached
                cached = res
                return (old, generation)
            }
            if let evicted {
                let rq = ransQueue
                workerQueue.async { rq.async { Self.destroy(evicted) } }
            }
            scheduleIdleTrim(forGeneration: parkedGen)
        }

        private func scheduleIdleTrim(forGeneration parkedGen: UInt64) {
            let delay = max(0.05, GSCRegionEncoder.idleTrimAfter)
            workerQueue.asyncAfter(deadline: .now() + delay) { [self] in
                let stale: PooledResources? = lock.withLock {
                    guard generation == parkedGen, let cur = cached else { return nil }
                    cached = nil
                    lastEffort = nil
                    return cur
                }
                if let stale {
                    ransQueue.async { Self.destroy(stale) }
                }
            }
        }

        func prewarm(width: Int, height: Int) {
            let ticket: (gen: UInt64, epoch: UInt64)? = lock.withLock {
                if let cur = cached, cur.width == width, cur.height == height {
                    return nil
                }
                prewarmGen &+= 1
                return (prewarmGen, checkoutEpoch)
            }
            guard let ticket else { return }
            workerQueue.async { [self] in
                let mismatchedOrAbort: (proceed: Bool, evict: PooledResources?) = lock.withLock {
                    guard prewarmGen == ticket.gen, checkoutEpoch == ticket.epoch else {
                        return (false, nil)
                    }
                    if let cur = cached {
                        if cur.width == width && cur.height == height {
                            return (false, nil)
                        }
                        generation &+= 1
                        cached = nil
                        return (true, cur)
                    }
                    return (true, nil)
                }
                if let old = mismatchedOrAbort.evict {
                    Self.destroy(old)
                }
                guard mismatchedOrAbort.proceed else { return }
                guard let rawEnc = ggsc_metal_encoder_new(
                    UInt8(GSCRateController.referenceQ),
                    1,
                    UInt32(width),
                    UInt32(height)
                ) else {
                    return
                }
                let frameBytes = width * height * 4
                let align = GSCRegionEncoder.pageAlignment
                let alignedBytes = max(align, (frameBytes + align - 1) & ~(align - 1))
                var allocated: [StreamContext.RingSlot] = []
                allocated.reserveCapacity(GSCRegionEncoder.ringSlotCount)
                for _ in 0..<GSCRegionEncoder.ringSlotCount {
                    var raw: UnsafeMutableRawPointer?
                    guard posix_memalign(&raw, align, alignedBytes) == 0, let valid = raw else {
                        for s in allocated {
                            if let ext = s.externalBuf { ggsc_external_buffer_free(ext) }
                            free(s.ptr)
                        }
                        ggsc_metal_encoder_free(rawEnc)
                        return
                    }
                    if alignedBytes > frameBytes {
                        memset(valid.advanced(by: frameBytes), 0, alignedBytes - frameBytes)
                    }
                    let ext = ggsc_metal_encoder_create_external_buffer(
                        rawEnc,
                        valid.assumingMemoryBound(to: UInt8.self),
                        alignedBytes
                    )
                    allocated.append(
                        StreamContext.RingSlot(ptr: valid, externalBuf: ext, heldFrameID: 0, inUse: false)
                    )
                }
                let built = PooledResources(
                    width: width,
                    height: height,
                    frameByteCount: frameBytes,
                    slotByteCount: alignedBytes,
                    encoder: rawEnc,
                    slots: allocated
                )
                let publishOutcome: (parkedGen: UInt64?, discard: PooledResources?) = lock.withLock {
                    guard prewarmGen == ticket.gen, checkoutEpoch == ticket.epoch, cached == nil else {
                        return (nil, built)
                    }
                    generation &+= 1
                    cached = built
                    return (generation, nil)
                }
                if let discard = publishOutcome.discard {
                    Self.destroy(discard)
                } else if let parkedGen = publishOutcome.parkedGen {
                    scheduleIdleTrim(forGeneration: parkedGen)
                }
            }
        }

        func trimNow() {
            let (immediate, epochAtTrim): (PooledResources?, UInt64) = lock.withLock {
                generation &+= 1
                let cur = cached
                cached = nil
                lastEffort = nil
                return (cur, checkoutEpoch)
            }
            if let immediate {
                let rq = ransQueue
                workerQueue.async { rq.async { Self.destroy(immediate) } }
            }
            // Also sweep on `workerQueue -> ransQueue` after any in-flight cancelled frame finishes
            // its `returnToPoolOrClose()`, unless a newer region checked out in the meantime.
            workerQueue.async { [self] in
                ransQueue.async { [self] in
                    let late: PooledResources? = lock.withLock {
                        guard checkoutEpoch == epochAtTrim else { return nil }
                        lastEffort = nil
                        guard let cur = cached else { return nil }
                        cached = nil
                        return cur
                    }
                    if let late {
                        Self.destroy(late)
                    }
                }
            }
        }
    }

    private struct SlotLease: @unchecked Sendable {
        let index: Int
        let ptr: UnsafeMutableRawPointer
        let externalBuf: OpaquePointer?
        let heldFrameID: UInt64
        let isOverflow: Bool
    }

    private final class StreamContext: @unchecked Sendable {
        struct RingSlot {
            let ptr: UnsafeMutableRawPointer
            let externalBuf: OpaquePointer?
            var heldFrameID: UInt64
            var inUse: Bool
        }

        let token: Int
        let width: Int
        let height: Int
        let frameByteCount: Int
        let slotByteCount: Int
        let enablePatchCache: Bool
        let cancelled = Atomic<Bool>(false)

        // Guarded by `encoderLock` (outermost lock before `rateLock` / `ringLock`):
        let encoderLock = NSLock()
        private(set) var encoder: OpaquePointer?
        var streamNeedsKey = true
        /// The last key frame prepared, as its frame ID.
        var lastKeyFrameID: UInt64 = 0
        /// The last frame whose rANS stage failed (0 = none). Atomic, because the rANS queue can't take
        /// `encoderLock`: its holder may be waiting for that queue to free a slot.
        let lostFrameID = Atomic<UInt64>(0)
        /// Under `encoderLock`: the next frame can't predict from the reference, since the Viewer lacks it.
        var needsKey: Bool { streamNeedsKey || lostFrame(since: lastKeyFrameID) }
        var nextRansSlot: UInt32 = 0
        /// One per rANS token slot: taken before a frame is prepared into it, given back once that
        /// frame's rANS stage is over. The slot's own mutex doesn't hold it in between, so a frame
        /// waiting for the rANS queue would be overwritten by the one after next. Never waited on
        /// from the rANS queue.
        let ransSlotFree = [DispatchSemaphore(value: 1), DispatchSemaphore(value: 1)]

        /// Whether the key frame `id`, or a frame predicted from it, was lost.
        func lostFrame(since id: UInt64) -> Bool {
            let lost = lostFrameID.load(ordering: .sequentiallyConsistent)
            return lost != 0 && lost >= id
        }

        private let ringLock = NSLock()
        private var slots: [RingSlot]
        private var pendingWorkCount = 0
        private var closed = false

        init(resources: PooledResources, token: Int, enablePatchCache: Bool) {
            self.encoder = resources.encoder
            self.token = token
            self.width = resources.width
            self.height = resources.height
            self.frameByteCount = resources.frameByteCount
            self.slotByteCount = resources.slotByteCount
            self.enablePatchCache = enablePatchCache
            self.slots = resources.slots
        }

        deinit {
            returnToPoolOrClose(pool: false)
        }

        func peekEncoder() -> OpaquePointer? {
            ringLock.withLock { closed ? nil : encoder }
        }

        func acquireSlot() -> SlotLease {
            if let lease: SlotLease = ringLock.withLock({
                for i in 0..<slots.count where !slots[i].inUse {
                    slots[i].inUse = true
                    pendingWorkCount &+= 1
                    return SlotLease(
                        index: i,
                        ptr: slots[i].ptr,
                        externalBuf: slots[i].externalBuf,
                        heldFrameID: slots[i].heldFrameID,
                        isOverflow: false
                    )
                }
                pendingWorkCount &+= 1
                return nil
            }) {
                return lease
            }
            var raw: UnsafeMutableRawPointer?
            let rc = posix_memalign(&raw, GSCRegionEncoder.pageAlignment, slotByteCount)
            precondition(rc == 0 && raw != nil, "posix_memalign failed for GSC4 overflow frame")
            return SlotLease(index: -1, ptr: raw!, externalBuf: nil, heldFrameID: 0, isOverflow: true)
        }

        func noteSlotFilled(_ lease: SlotLease, frameID: UInt64) {
            guard !lease.isOverflow else { return }
            ringLock.withLock {
                if lease.index >= 0 && lease.index < slots.count {
                    slots[lease.index].heldFrameID = frameID
                }
            }
        }

        func releaseSlot(_ lease: SlotLease, valid: Bool) {
            if lease.isOverflow {
                free(lease.ptr)
                return
            }
            ringLock.withLock {
                if lease.index >= 0 && lease.index < slots.count {
                    if !valid { slots[lease.index].heldFrameID = 0 }
                    slots[lease.index].inUse = false
                }
            }
        }

        func finishWorkItem() {
            ringLock.withLock {
                if pendingWorkCount > 0 {
                    pendingWorkCount &-= 1
                }
            }
        }

        func tryImmediateReturnToPool() -> Bool {
            guard encoderLock.try() else { return false }
            defer { encoderLock.unlock() }
            let extracted: PooledResources? = ringLock.withLock {
                guard !closed, pendingWorkCount == 0, let e = encoder else { return nil }
                closed = true
                encoder = nil
                let s = slots
                slots.removeAll()
                return PooledResources(
                    width: width,
                    height: height,
                    frameByteCount: frameByteCount,
                    slotByteCount: slotByteCount,
                    encoder: e,
                    slots: s
                )
            }
            guard let extracted else { return false }
            GSCRegionEncoder.sessionPool.checkin(extracted)
            return true
        }

        func returnToPoolOrClose(pool: Bool = true) {
            encoderLock.lock()
            defer { encoderLock.unlock() }
            let extracted: PooledResources? = ringLock.withLock {
                guard !closed else { return nil }
                closed = true
                let e = encoder
                encoder = nil
                let s = slots
                slots.removeAll()
                guard let e else {
                    for slot in s {
                        if let ext = slot.externalBuf { ggsc_external_buffer_free(ext) }
                        free(slot.ptr)
                    }
                    return nil
                }
                return PooledResources(
                    width: width,
                    height: height,
                    frameByteCount: frameByteCount,
                    slotByteCount: slotByteCount,
                    encoder: e,
                    slots: s
                )
            }
            guard let extracted else { return }
            if pool {
                GSCRegionEncoder.sessionPool.checkin(extracted)
            } else {
                SharedSessionPool.destroy(extracted)
            }
        }
    }
}
