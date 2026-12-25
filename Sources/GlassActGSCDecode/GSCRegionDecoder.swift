import CoreVideo
import Darwin
public import Foundation
public import GlassActCore
import GlassActGSCC
import GlassActSync
public import GlassActWire
import IOSurface

/// Video regions (§4.6, §5): Viewer-side `GSC4` region decoder (`rust/gpu-codec`,
/// `MetalDecoderSession` with bit-exact CPU `DecoderSession` fallback) for macOS 14.4+ and
/// iPadOS 27+.
///
/// - **Start (`INV-6`)**: requires `VideoCodec.gsc4`, `!colorMode.is10Bit`, a valid 8-byte `gscC`
///   configuration record (`"GSC4" | 1 | 8 | flags | 0`), and `1...16_384` region bounds. Enforces
///   the exact `(width, height)` cap inside both Metal and CPU decoders before any DPB buffer is
///   allocated so a hostile frame header can never trigger oversized allocations.
/// - **Backend selection**: `.auto` selects `MetalDecoderSession` whenever an `Apple7+` GPU is
///   present and `(width, height)` fits safely inside `recommendedMaxWorkingSetSize`, falling back
///   seamlessly to the bit-exact CPU decoder on Intel Macs, Simulators, CI VMs, sandboxed unit
///   tests, or memory-constrained devices.
/// - **Zero-copy native presentation (`Stage 5C`, §5, `INV-7`)**: when `ViewerEngine` enables
///   native video (`MetalCanvasRenderer`), `GSCRegionDecoder` runs off `applyQueue` on a dedicated
///   serial `.userInteractive` queue, decoding directly into a pre-warmed 3-buffer `IOSurface`
///   `kCVPixelFormatType_32BGRA` `CVPixelBufferPool` wrapped as persistent zero-copy `MTLBuffer`s
///   (`newBufferWithBytesNoCopy:` + surface row stride), under the same 500 ms silent-stall
///   watchdog contract as `VTRegionDecoder`.
/// - **Recovery & teardown**: normal bitstream decode errors reset the DPB in place
///   (`ggsc_decoder_reset`), set `awaitingSync = true` (requesting a fresh keyframe via
///   `SYNC_REQUEST`), and keep native `IOSurface` output active; a silent stall (> `decodeTimeout`)
///   abandons the wedged worker asynchronously without blocking `applyQueue` and spins up a
///   replacement worker queue. `stop()` frees all DPB and pooled `IOSurface` buffers.
public final class GSCRegionDecoder: NativeVideoRegionDecoder, @unchecked Sendable {
    public enum Backend: String, Sendable, CaseIterable {
        case auto
        case metal
        case cpu
    }

    public struct Stats: Sendable, Equatable {
        public var framesShown = 0
        public var keyFramesShown = 0
        public var metalFramesShown = 0
        public var cpuParseNS: UInt64 = 0
        public var gpuExecNS: UInt64 = 0
        public var totalNS: UInt64 = 0
        public var keyTotalNS: UInt64 = 0
        public var failures = 0
        public var stalls = 0
        public var rebuilds = 0

        public init() {}
    }

    package enum TestDecodeAction: Sendable {
        case proceed
        case stalled
        case poolUnavailable
    }

    /// How long `ViewerEngine.tick(nowUS:)` waits for an off-queue native decode before treating
    /// the worker session as silently stalled (§5; matches `VTRegionDecoder.defaultDecodeTimeout`).
    public static let defaultDecodeTimeout: DispatchTimeInterval = .milliseconds(500)

    /// Maximum one-time native session initialization window (cold Metal compute pipeline compile
    /// + 7-frame DPB `MTLBuffer` allocation + 3-buffer `IOSurface` pool pre-warm) before treating
    /// a wedged driver/compiler as stalled. Per-frame `decodeTimeout` (`500 ms`) begins strictly
    /// once initialization completes so cold `Apple7` shader compiles never false-trip Rung 1 /
    /// duplicate DPB rebuilds.
    public static let defaultInitTimeout: DispatchTimeInterval = .seconds(15)

    /// Minimum `IOSurface`-backed `CVPixelBuffer`s kept warm in the native output pool:
    /// 1 rendering in `MetalCanvasRenderer` + 1 held by `ViewerEngine` + 1 decoding off-queue.
    public static let nativePoolBufferCount = 3

    /// True when an `Apple7+` Metal GPU is available in this process.
    public static var hasCapableGPU: Bool {
        ggsc_has_capable_gpu() != 0
    }

    /// `MTLDevice.recommendedMaxWorkingSetSize` in bytes on the default `Apple7+` GPU, or `0`.
    public static var recommendedMaxWorkingSetSize: UInt64 {
        ggsc_metal_recommended_max_working_set_size()
    }

    /// Conservative unified-memory footprint estimate for `MetalDecoderSession` including the
    /// 3-buffer `IOSurface` `BGRA8` output ring (`~716 MB` at 5K, `~405 MB` at 4K, `~107 MB` at 1080p).
    public static func estimatedMetalWorkingSetBytes(width: Int, height: Int) -> UInt64 {
        guard width > 0, height > 0 else { return 0 }
        let (pixels, ov1) = UInt64(width).multipliedReportingOverflow(by: UInt64(height))
        if ov1 { return UInt64.max }
        let (perPx, ov2) = pixels.multipliedReportingOverflow(by: 48)
        if ov2 { return UInt64.max }
        let (total, ov3) = perPx.addingReportingOverflow(8 << 20)
        return ov3 ? UInt64.max : total
    }

    /// True when `(width, height)` fits safely within half of `maxWorkingSetBytes`.
    public static func fitsMetalWorkingSet(
        width: Int,
        height: Int,
        maxWorkingSetBytes: UInt64 = GSCRegionDecoder.recommendedMaxWorkingSetSize
    ) -> Bool {
        guard width > 0, height > 0, width <= 16_384, height <= 16_384,
              maxWorkingSetBytes > 0
        else { return false }
        return estimatedMetalWorkingSetBytes(width: width, height: height) <= maxWorkingSetBytes / 2
    }

    /// Validates an 8-byte `gscC` configuration record (`INV-6`).
    public static func validateConfig(_ config: [UInt8]) -> (valid: Bool, enablePatchCache: Bool) {
        guard config.count == Int(GGSC_CONFIG_LEN) else { return (false, false) }
        var patchCache: Int32 = 0
        let ok = config.withUnsafeBufferPointer { ptr in
            ggsc_validate_config(ptr.baseAddress, ptr.count, &patchCache)
        }
        return (ok != 0, patchCache != 0)
    }

    /// Warms and caches the 18 Metal decoder compute pipelines asynchronously on `.userInitiated` QoS.
    /// Concurrent callers coalesce onto a single warmup dispatch and immediately invoke `done`
    /// once compiled.
    public static func prepareMetal(done: (@Sendable (_ ready: Bool) -> Void)? = nil) {
        guard hasCapableGPU else {
            done?(false)
            return
        }
        if ggsc_metal_decoder_is_ready() != 0 {
            if !preparation.isReady {
                preparation.noteLazyReady()
            }
            done?(true)
            return
        }
        guard preparation.begin(done) else { return }
        DispatchQueue.global(qos: .userInitiated).async {
            var secs = 0.0
            let ok = ggsc_metal_decoder_warmup(&secs) != 0
            let err = ok ? nil : copyWarmupError()
            preparation.end(ready: ok, error: err)
        }
    }

    /// Non-blocking check returning `true` once the 18 Metal decoder compute pipelines are cached.
    public static var isMetalReady: Bool {
        preparation.isReady || ggsc_metal_decoder_is_ready() != 0
    }

    /// Cached Metal compiler / pipeline diagnostic if `prepareMetal()` failed, or `nil`.
    public static var preparationError: String? {
        preparation.error ?? copyWarmupError()
    }

    private static func copyWarmupError() -> String? {
        let fullLen = ggsc_copy_metal_decoder_warmup_error(nil, 0)
        guard fullLen > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: fullLen + 1)
        let copied = buf.withUnsafeMutableBufferPointer { ptr in
            ggsc_copy_metal_decoder_warmup_error(ptr.baseAddress, ptr.count)
        }
        guard copied > 0 else { return nil }
        let bytes = buf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }

    private static let preparation = Preparation()

    private final class Preparation: @unchecked Sendable {
        private let lock = NSLock()
        private var started = false
        private var outcome: Bool?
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

        func end(ready: Bool, error: String?) {
            let waiters: [@Sendable (Bool) -> Void] = lock.withLock {
                started = true
                outcome = ready
                failureError = ready ? nil : error
                defer { waiting = [] }
                return waiting
            }
            for w in waiters { w(ready) }
        }

        func noteLazyReady() {
            lock.withLock {
                if outcome == nil {
                    started = true
                    outcome = true
                    failureError = nil
                }
            }
        }

        var isReady: Bool { lock.withLock { outcome == true } }
        var error: String? { lock.withLock { failureError } }
    }

    @inline(__always)
    private static func uptimeUS() -> UInt64 {
        clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1_000
    }

    public static let maxDimension = 16_384

    // MARK: - Off-Queue Native IOSurface Pool & Worker Box (§5)

    private final class NativeSessionBox: @unchecked Sendable {
        private static let nextID = Atomic<UInt64>(0)

        private struct WrappedSurface {
            let id: IOSurfaceID
            let retainedSurface: Unmanaged<IOSurfaceRef>
            let rowBytes: Int
            let extBuf: OpaquePointer
        }

        enum Outcome: @unchecked Sendable {
            case decoded(CVPixelBuffer, GGSCDecodeInfo)
            case bitstreamError(reason: String)
            case stalled
            case poolUnavailable
        }

        private let queue: DispatchQueue
        private let abandonedState = Mutex(false)
        let usingMetal: Atomic<Bool>
        let wrappedCount = Atomic<Int>(0)
        let initCompleted = Atomic<Bool>(false)
        let initElapsedUS = Atomic<UInt64>(0)
        private let width: Int
        private let height: Int
        private let testInitHook: (@Sendable () -> Void)?
        private let testHook: (@Sendable ([UInt8]) -> TestDecodeAction)?

        // Confined strictly to `queue`:
        private var decoder: OpaquePointer?
        private var pool: CVPixelBufferPool?
        private var wrappedSurfaces: [WrappedSurface] = []
        private var initFailed = false

        private var isAbandoned: Bool {
            abandonedState.withLock { $0 }
        }

        init(
            config: [UInt8],
            width: Int,
            height: Int,
            allowMetal: Int32,
            requireMetal: Bool,
            testInitHook: (@Sendable () -> Void)?,
            testHook: (@Sendable ([UInt8]) -> TestDecodeAction)?
        ) {
            let id = Self.nextID.add(1, ordering: .relaxed).newValue
            self.queue = DispatchQueue(label: "glassact.gsc4.decode.\(id)", qos: .userInteractive)
            self.usingMetal = Atomic<Bool>(allowMetal != 0 && GSCRegionDecoder.hasCapableGPU)
            self.width = width
            self.height = height
            self.testInitHook = testInitHook
            self.testHook = testHook
            wrappedSurfaces.reserveCapacity(GSCRegionDecoder.nativePoolBufferCount + 2)

            queue.async { [self] in
                let initStartUS = GSCRegionDecoder.uptimeUS()
                defer {
                    let elapsed = GSCRegionDecoder.uptimeUS() &- initStartUS
                    initElapsedUS.store(elapsed, ordering: .relaxed)
                    initCompleted.store(true, ordering: .sequentiallyConsistent)
                }
                testInitHook?()
                guard !isAbandoned else { return }
                let created: OpaquePointer? = config.withUnsafeBufferPointer { ptr in
                    ggsc_decoder_new_ex(ptr.baseAddress, ptr.count, UInt32(width), UInt32(height), allowMetal, 1)
                }
                guard let created else {
                    usingMetal.store(false, ordering: .sequentiallyConsistent)
                    initFailed = true
                    return
                }
                let isMetal = ggsc_decoder_is_metal(created) != 0
                if requireMetal && !isMetal {
                    ggsc_decoder_free(created)
                    usingMetal.store(false, ordering: .sequentiallyConsistent)
                    initFailed = true
                    return
                }
                usingMetal.store(isMetal, ordering: .sequentiallyConsistent)

                let poolAttrs: [CFString: Any] = [
                    kCVPixelBufferPoolMinimumBufferCountKey: GSCRegionDecoder.nativePoolBufferCount,
                    kCVPixelBufferPoolMaximumBufferAgeKey: 0.0,
                ]
                let pixelAttrs: [CFString: Any] = [
                    kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
                    kCVPixelBufferWidthKey: width,
                    kCVPixelBufferHeightKey: height,
                    kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
                    kCVPixelBufferMetalCompatibilityKey: true,
                ]
                var createdPool: CVPixelBufferPool?
                guard CVPixelBufferPoolCreate(
                    nil,
                    poolAttrs as CFDictionary,
                    pixelAttrs as CFDictionary,
                    &createdPool
                ) == kCVReturnSuccess, let createdPool else {
                    ggsc_decoder_free(created)
                    usingMetal.store(false, ordering: .sequentiallyConsistent)
                    initFailed = true
                    return
                }

                // Pre-warm the 3-buffer IOSurface ring and pre-bind persistent zero-copy
                // `MTLBuffer`s (`newBufferWithBytesNoCopy:`) up front so steady-state frame
                // decoding performs zero `IOSurface` or `MTLBuffer` allocations (`INV-7`).
                var prewarmed: [CVPixelBuffer] = []
                prewarmed.reserveCapacity(GSCRegionDecoder.nativePoolBufferCount)
                for _ in 0..<GSCRegionDecoder.nativePoolBufferCount {
                    var pb: CVPixelBuffer?
                    if CVPixelBufferPoolCreatePixelBuffer(nil, createdPool, &pb) == kCVReturnSuccess, let pb {
                        if isMetal {
                            _ = ensureWrappedSurface(for: pb, decoder: created)
                        }
                        prewarmed.append(pb)
                    }
                }
                prewarmed.removeAll()

                if isAbandoned {
                    self.pool = createdPool
                    self.decoder = created
                    invalidateOnQueue()
                    return
                }
                self.decoder = created
                self.pool = createdPool
            }
        }

        func submit(
            data: [UInt8],
            requireKey: Bool,
            callbackQueue: DispatchQueue,
            completion: @escaping @Sendable (Outcome) -> Void
        ) {
            queue.async { [self] in
                guard !isAbandoned else { return }
                let outcome = decodeOnQueue(data: data, requireKey: requireKey)
                guard !isAbandoned else { return }
                callbackQueue.async { completion(outcome) }
            }
        }

        func resetDPB() {
            queue.async { [self] in
                guard !isAbandoned, let decoder else { return }
                ggsc_decoder_reset(decoder)
            }
        }

        func abandon() {
            let wasAbandoned = abandonedState.withLock { s -> Bool in
                let prev = s
                s = true
                return prev
            }
            guard !wasAbandoned else { return }
            queue.async { [self] in
                invalidateOnQueue()
            }
        }

        private func ensureWrappedSurface(
            for pixelBuffer: CVPixelBuffer,
            decoder: OpaquePointer
        ) -> (extBuf: OpaquePointer, rowBytes: Int)? {
            guard let unmanagedSurface = CVPixelBufferGetIOSurface(pixelBuffer) else { return nil }
            let surface = unmanagedSurface.takeUnretainedValue()
            let sid = IOSurfaceGetID(surface)
            for entry in wrappedSurfaces where entry.id == sid {
                return (entry.extBuf, entry.rowBytes)
            }
            let basePtr = IOSurfaceGetBaseAddress(surface)
            let allocSize = IOSurfaceGetAllocSize(surface)
            let rowBytes = IOSurfaceGetBytesPerRow(surface)
            let pageSize = Int(getpagesize())
            guard pageSize > 0, allocSize > 0, rowBytes >= width * 4, height > 0 else { return nil }
            let minPixelBytes = (height - 1) * rowBytes + width * 4
            guard allocSize >= minPixelBytes else { return nil }
            // `IOSurfaceGetAllocSize` includes a 64-byte trailer past the pixel rows while XNU
            // maps the surface at `vm_page_size` (16 KiB) granularity; round `minPixelBytes` up
            // to `pageSize` so `newBufferWithBytesNoCopy:` binds zero-copy at every resolution.
            let mappedLen = ((minPixelBytes + pageSize - 1) / pageSize) * pageSize
            guard let extBuf = ggsc_decoder_create_external_buffer(
                decoder,
                basePtr.assumingMemoryBound(to: UInt8.self),
                mappedLen
            ) else { return nil }
            let retained = Unmanaged<IOSurfaceRef>.passRetained(surface)
            wrappedSurfaces.append(WrappedSurface(
                id: sid,
                retainedSurface: retained,
                rowBytes: rowBytes,
                extBuf: extBuf
            ))
            wrappedCount.store(wrappedSurfaces.count, ordering: .relaxed)
            return (extBuf, rowBytes)
        }

        private func decodeOnQueue(data: [UInt8], requireKey: Bool) -> Outcome {
            if let testHook {
                switch testHook(data) {
                case .proceed: break
                case .stalled: return .stalled
                case .poolUnavailable: return .poolUnavailable
                }
            }
            guard !initFailed, let decoder, let pool else {
                return .poolUnavailable
            }
            var pbOut: CVPixelBuffer?
            guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pbOut) == kCVReturnSuccess,
                  let pixelBuffer = pbOut else {
                return .poolUnavailable
            }

            var info = GGSCDecodeInfo()
            let rc: Int32
            if ggsc_decoder_is_metal(decoder) != 0,
               let wrapped = ensureWrappedSurface(for: pixelBuffer, decoder: decoder) {
                rc = data.withUnsafeBufferPointer { buf in
                    ggsc_decoder_decode_into_external_buffer(
                        decoder,
                        buf.baseAddress,
                        buf.count,
                        wrapped.extBuf,
                        wrapped.rowBytes,
                        &info
                    )
                }
            } else {
                guard CVPixelBufferLockBaseAddress(pixelBuffer, []) == kCVReturnSuccess else {
                    return .poolUnavailable
                }
                defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }
                guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
                    return .poolUnavailable
                }
                let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
                let dstCap = rowBytes * height
                rc = data.withUnsafeBufferPointer { buf in
                    ggsc_decoder_decode_into_bgra(
                        decoder,
                        buf.baseAddress,
                        buf.count,
                        base.assumingMemoryBound(to: UInt8.self),
                        dstCap,
                        rowBytes,
                        &info
                    )
                }
            }

            guard rc != 0, !requireKey || info.is_key != 0 else {
                let reason = GSCRegionDecoder.failureReason(decoder, decoded: rc != 0)
                ggsc_decoder_reset(decoder)
                return .bitstreamError(reason: reason)
            }
            return .decoded(pixelBuffer, info)
        }

        private func invalidateOnQueue() {
            // Release every zero-copy `MTLBuffer` strictly before dropping our retained
            // `IOSurfaceRef` so the surface's virtual memory mapping stays valid throughout.
            for entry in wrappedSurfaces {
                ggsc_external_buffer_free(entry.extBuf)
                entry.retainedSurface.release()
            }
            wrappedSurfaces.removeAll()
            wrappedCount.store(0, ordering: .relaxed)
            if let pool {
                CVPixelBufferPoolFlush(pool, .excessBuffers)
            }
            pool = nil
            if let decoder {
                ggsc_decoder_free(decoder)
            }
            decoder = nil
        }
    }

    // MARK: - Instance State

    public let backend: Backend
    public private(set) var stats = Stats()
    public private(set) var lastDecodeStalled = false
    public private(set) var lastDecodeFailure: String?
    /// Inter frames decoded since the last key frame.
    private var framesSinceKey = 0
    package private(set) var nativeOutput = false
    package var nativeRequiresEvenDimensions: Bool { false }
    package var hasPendingDecode: Bool { pendingDecode }

    /// Package test inspection: number of persistently wrapped `IOSurface`s in the active native pool.
    package var activeNativePoolSurfaceCount: Int {
        nativeBox?.wrappedCount.load(ordering: .relaxed) ?? 0
    }

    private let decodeTimeout: DispatchTimeInterval
    private let initTimeout: DispatchTimeInterval
    private let testInitHook: (@Sendable () -> Void)?
    private let testDecodeHook: (@Sendable ([UInt8]) -> TestDecodeAction)?

    private var decoder: OpaquePointer?
    private var nativeBox: NativeSessionBox?
    private var storedConfig: [UInt8] = []
    private var storedAllowMetal: Int32 = 0
    private var colorMode: ColorMode = .sRGB8
    private var originX = 0
    private var originY = 0
    private var width = 0
    private var height = 0
    private var awaitingSync = false
    private var pendingDecode = false
    private var submitUS: UInt64 = 0
    private var deadlineUS: UInt64?
    private var initDeadlineUS: UInt64?
    private var submittedWhileInitializing = false
    private var sawInitInProgress = false
    private var postInitDeadlineArmed = false
    private var submissionGeneration: UInt64 = 0

    public convenience init(backend: Backend = .auto) {
        self.init(
            backend: backend,
            decodeTimeout: Self.defaultDecodeTimeout,
            initTimeout: Self.defaultInitTimeout,
            testDecodeHook: nil,
            testInitHook: nil
        )
    }

    package init(
        backend: Backend = .auto,
        decodeTimeout: DispatchTimeInterval = GSCRegionDecoder.defaultDecodeTimeout,
        initTimeout: DispatchTimeInterval = GSCRegionDecoder.defaultInitTimeout,
        testDecodeHook: (@Sendable ([UInt8]) -> TestDecodeAction)? = nil,
        testInitHook: (@Sendable () -> Void)? = nil
    ) {
        self.backend = backend
        self.decodeTimeout = decodeTimeout
        self.initTimeout = initTimeout
        self.testInitHook = testInitHook
        self.testDecodeHook = testDecodeHook
    }

    deinit {
        stop()
    }

    /// True when the active session is executing on `MetalDecoderSession`.
    public var isUsingMetal: Bool {
        if let nativeBox {
            return nativeBox.usingMetal.load(ordering: .sequentiallyConsistent)
        }
        guard let decoder else { return false }
        return ggsc_decoder_is_metal(decoder) != 0
    }

    public var size: (width: Int, height: Int) { (width, height) }

    public func setColorMode(_ mode: ColorMode) {
        colorMode = mode
    }

    package func setRegionOrigin(x: Int, y: Int) {
        originX = x
        originY = y
    }

    package var isAwaitingSync: Bool { awaitingSync }

    private func clearPendingSubmission() {
        pendingDecode = false
        submitUS = 0
        deadlineUS = nil
        initDeadlineUS = nil
        submittedWhileInitializing = false
        sawInitInProgress = false
        postInitDeadlineArmed = false
    }

    package func setNativeOutput(_ enabled: Bool) {
        nativeOutput = enabled
        if !enabled, let box = nativeBox {
            clearPendingSubmission()
            submissionGeneration &+= 1
            box.abandon()
            nativeBox = nil
        }
    }

    public func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
        stop()
        stats = Stats()
        guard codec == VideoCodec.gsc4,
              !colorMode.is10Bit,
              Self.validateConfig(config).valid,
              (1...Self.maxDimension).contains(width),
              (1...Self.maxDimension).contains(height)
        else { return false }

        let allowMetal: Int32
        switch backend {
        case .auto:
            allowMetal = (Self.hasCapableGPU && Self.fitsMetalWorkingSet(width: width, height: height)) ? 1 : 0
        case .metal:
            guard Self.hasCapableGPU, Self.fitsMetalWorkingSet(width: width, height: height) else {
                return false
            }
            allowMetal = 1
        case .cpu:
            allowMetal = 0
        }

        storedConfig = config
        storedAllowMetal = allowMetal
        self.width = width
        self.height = height
        awaitingSync = false

        if nativeOutput {
            nativeBox = NativeSessionBox(
                config: config,
                width: width,
                height: height,
                allowMetal: allowMetal,
                requireMetal: backend == .metal,
                testInitHook: testInitHook,
                testHook: testDecodeHook
            )
            return true
        }

        guard let created = makeSynchronousDecoder(config: config, width: width, height: height, allowMetal: allowMetal) else {
            self.width = 0
            self.height = 0
            storedConfig = []
            return false
        }
        decoder = created
        return true
    }

    private func makeSynchronousDecoder(config: [UInt8], width: Int, height: Int, allowMetal: Int32) -> OpaquePointer? {
        let created: OpaquePointer? = config.withUnsafeBufferPointer { ptr in
            ggsc_decoder_new(ptr.baseAddress, ptr.count, UInt32(width), UInt32(height), allowMetal)
        }
        guard let created else { return nil }
        if backend == .metal && ggsc_decoder_is_metal(created) == 0 {
            ggsc_decoder_free(created)
            return nil
        }
        return created
    }

    package func submitNative(
        _ data: [UInt8],
        sync: Bool,
        nowUS: UInt64,
        callbackQueue: DispatchQueue,
        completion: @escaping @Sendable (NativeVideoFrame?) -> Void
    ) -> Bool {
        lastDecodeStalled = false
        lastDecodeFailure = nil
        guard nativeOutput, !hasPendingDecode, !colorMode.is10Bit, !data.isEmpty,
              !awaitingSync || sync, let box = nativeBox
        else {
            noteFailure("not submitted: native=\(nativeOutput) pending=\(hasPendingDecode)"
                + " session=\(nativeBox != nil)", data: data, sync: sync, keyRequired: awaitingSync)
            return false
        }

        let requireKey = awaitingSync
        submissionGeneration &+= 1
        let expectedGen = submissionGeneration
        pendingDecode = true
        submitUS = nowUS
        let start = DispatchTime(uptimeNanoseconds: nowUS &* 1000)
        let decodeDeadline = (start + decodeTimeout).uptimeNanoseconds / 1000
        let initBound = max(decodeDeadline, (start + initTimeout).uptimeNanoseconds / 1000)
        deadlineUS = decodeDeadline
        initDeadlineUS = initBound
        submittedWhileInitializing = !box.initCompleted.load(ordering: .sequentiallyConsistent)
        sawInitInProgress = false
        postInitDeadlineArmed = false

        box.submit(data: data, requireKey: requireKey, callbackQueue: callbackQueue) { [weak self, weak box] outcome in
            guard let self, let box,
                  self.nativeBox === box,
                  self.hasPendingDecode,
                  self.submissionGeneration == expectedGen
            else { return }
            self.clearPendingSubmission()

            switch outcome {
            case let .decoded(pixelBuffer, info):
                guard let frame = NativeVideoFrame(
                    pixelBuffer,
                    x: self.originX,
                    y: self.originY,
                    width: self.width,
                    height: self.height
                ) else {
                    self.noteFailure("no native frame", data: data, sync: sync, keyRequired: requireKey)
                    self.setNativeOutput(false)
                    self.awaitingSync = true
                    self.stats.failures &+= 1
                    completion(nil)
                    return
                }
                self.awaitingSync = false
                self.recordTiming(info)
                completion(frame)

            case let .bitstreamError(reason):
                // DPB was already reset in place on `box.queue`; keep the warm DPB and
                // 3-buffer `IOSurface` pool alive for the incoming `SYNC_REQUEST` keyframe.
                self.noteFailure(reason, data: data, sync: sync, keyRequired: requireKey)
                self.awaitingSync = true
                self.stats.failures &+= 1
                completion(nil)

            case .stalled:
                self.noteFailure("stalled", data: data, sync: sync, keyRequired: requireKey)
                self.stats.stalls &+= 1
                self.stats.failures &+= 1
                self.lastDecodeStalled = true
                self.rebuildNativeAfterStall()
                completion(nil)

            case .poolUnavailable:
                // Restricted environment without `IOSurface` (or explicit `.metal` refusal):
                // fall back cleanly to the synchronous CPU overlay path on the next sync frame.
                self.noteFailure("no output buffer", data: data, sync: sync, keyRequired: requireKey)
                self.setNativeOutput(false)
                self.awaitingSync = true
                self.stats.failures &+= 1
                completion(nil)
            }
        }
        return true
    }

    public func checkStall(nowUS: UInt64) -> Bool {
        guard pendingDecode, let box = nativeBox else { return false }
        if !box.initCompleted.load(ordering: .sequentiallyConsistent) {
            sawInitInProgress = true
            guard let initDeadlineUS, nowUS >= initDeadlineUS else { return false }
            stats.stalls &+= 1
            lastDecodeStalled = true
            return true
        }
        var effectiveDeadline = deadlineUS ?? UInt64.max
        if submittedWhileInitializing {
            if sawInitInProgress && !postInitDeadlineArmed {
                postInitDeadlineArmed = true
                let postStart = DispatchTime(uptimeNanoseconds: nowUS &* 1000)
                let postDeadline = (postStart + decodeTimeout).uptimeNanoseconds / 1000
                if postDeadline > effectiveDeadline {
                    effectiveDeadline = postDeadline
                    deadlineUS = postDeadline
                }
            }
            let initUS = box.initElapsedUS.load(ordering: .relaxed)
            if initUS >= 50_000 {
                let creditedStart = DispatchTime(uptimeNanoseconds: (submitUS &+ initUS) &* 1000)
                let creditedDeadline = (creditedStart + decodeTimeout).uptimeNanoseconds / 1000
                if creditedDeadline > effectiveDeadline {
                    effectiveDeadline = creditedDeadline
                    deadlineUS = creditedDeadline
                }
            }
        }
        guard nowUS >= effectiveDeadline else { return false }
        stats.stalls &+= 1
        lastDecodeStalled = true
        return true
    }

    public func resetAfterStall() {
        if nativeOutput {
            rebuildNativeAfterStall()
        } else if let decoder {
            ggsc_decoder_reset(decoder)
            awaitingSync = true
        }
    }

    package func resetForStreamReplacement() {
        clearPendingSubmission()
        submissionGeneration &+= 1
        awaitingSync = true
        lastDecodeStalled = false
        if let nativeBox {
            nativeBox.resetDPB()
        } else if let decoder {
            ggsc_decoder_reset(decoder)
        }
    }

    private func rebuildNativeAfterStall() {
        clearPendingSubmission()
        submissionGeneration &+= 1
        nativeBox?.abandon()
        nativeBox = nil
        awaitingSync = true
        stats.rebuilds &+= 1
        if width > 0, height > 0, !storedConfig.isEmpty {
            nativeBox = NativeSessionBox(
                config: storedConfig,
                width: width,
                height: height,
                allowMetal: storedAllowMetal,
                requireMetal: backend == .metal,
                testInitHook: testInitHook,
                testHook: testDecodeHook
            )
        }
    }

    @discardableResult
    public func decode(_ data: [UInt8], sync: Bool,
                       onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
        lastDecodeStalled = false
        lastDecodeFailure = nil
        guard !nativeOutput, !colorMode.is10Bit, !data.isEmpty, width > 0, height > 0 else { return false }
        if awaitingSync && !sync { return false }
        if decoder == nil, !storedConfig.isEmpty {
            decoder = makeSynchronousDecoder(
                config: storedConfig,
                width: width,
                height: height,
                allowMetal: storedAllowMetal
            )
        }
        guard let decoder else { return false }

        var outPtr: UnsafePointer<UInt8>?
        var outLen = 0
        var outRowBytes = 0
        var info = GGSCDecodeInfo()

        let rc = data.withUnsafeBufferPointer { buf in
            ggsc_decoder_decode_bgra(
                decoder,
                buf.baseAddress,
                buf.count,
                &outPtr,
                &outLen,
                &outRowBytes,
                &info
            )
        }

        let minRowBytes = width * 4
        let minTotalBytes = height > 0 ? (height - 1) * outRowBytes + minRowBytes : 0
        guard rc != 0,
              let validPtr = outPtr,
              outRowBytes >= minRowBytes,
              outLen >= minTotalBytes,
              !awaitingSync || info.is_key != 0
        else {
            noteFailure(Self.failureReason(decoder, decoded: rc != 0), data: data, sync: sync,
                        keyRequired: awaitingSync)
            ggsc_decoder_reset(decoder)
            awaitingSync = true
            stats.failures &+= 1
            return false
        }

        awaitingSync = false
        recordTiming(info)
        onPixels(UnsafeRawBufferPointer(start: UnsafeRawPointer(validPtr), count: outLen), outRowBytes)
        return true
    }

    /// Why `decoder`'s last frame was refused; read before resetting it. `decoded`: it did decode,
    /// but wasn't the key frame (or the size) needed.
    private static func failureReason(_ decoder: OpaquePointer, decoded: Bool) -> String {
        if decoded { return "decoded, but not the key frame needed" }
        var buf = [CChar](repeating: 0, count: 160)
        let length = ggsc_copy_decoder_last_error(decoder, &buf, buf.count)
        guard length > 0 else { return "no reason given" }
        // (Quotes would end the log line's quoted field.)
        return String(decoding: buf.prefix { $0 != 0 }.map { $0 == 0x22 ? 0x27 : UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    /// Keeps the failed frame's reason, size and header (from the dimensions through the
    /// quantizers) for the Viewer's log.
    private func noteFailure(_ reason: String, data: [UInt8], sync: Bool, keyRequired: Bool) {
        let header = data.dropFirst(4).prefix(10).map { byte in
            let hex = String(byte, radix: 16)
            return hex.count == 1 ? "0" + hex : hex
        }.joined()
        lastDecodeFailure = "reason=\"\(reason)\" sync=\(sync ? 1 : 0) key_required=\(keyRequired ? 1 : 0)"
            + " frames_since_key=\(framesSinceKey) bytes=\(data.count) header=\(header)"
            + " metal=\(isUsingMetal ? 1 : 0)"
    }

    private func recordTiming(_ info: GGSCDecodeInfo) {
        framesSinceKey = info.is_key != 0 ? 0 : framesSinceKey &+ 1
        stats.framesShown &+= 1
        if info.used_metal != 0 {
            stats.metalFramesShown &+= 1
        }
        let parseNS = UInt64(max(0, (info.cpu_parse_s * 1e9).rounded()))
        let gpuNS = UInt64(max(0, (info.gpu_exec_s * 1e9).rounded()))
        let totNS = UInt64(max(0, (info.total_s * 1e9).rounded()))
        stats.cpuParseNS &+= parseNS
        stats.gpuExecNS &+= gpuNS
        stats.totalNS &+= totNS
        if info.is_key != 0 {
            stats.keyFramesShown &+= 1
            stats.keyTotalNS &+= totNS
        }
    }

    public func stop() {
        clearPendingSubmission()
        submissionGeneration &+= 1
        nativeBox?.abandon()
        nativeBox = nil
        if let decoder {
            ggsc_decoder_free(decoder)
        }
        decoder = nil
        storedConfig.removeAll(keepingCapacity: false)
        storedAllowMetal = 0
        originX = 0
        originY = 0
        width = 0
        height = 0
        awaitingSync = false
        lastDecodeStalled = false
    }
}
