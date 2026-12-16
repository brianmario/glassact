import Foundation
public import GlassActCore
import GlassActGSCC
public import GlassActWire

/// Video regions (§4.6): Viewer-side `GSC4` region decoder (`rust/gpu-codec`,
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
/// - **Zero steady-state allocations (`INV-7`)**: `decode` passes the decoder's persistent
///   unified-memory or CPU `BGRA8` buffer straight to `onPixels` without per-frame heap allocation.
/// - **Recovery & teardown**: any decode error resets the DPB (`ggsc_decoder_reset`), sets
///   `awaitingSync = true` (dropping inter frames until a key frame arrives via `SYNC_REQUEST`),
///   and returns `false`. `stop()` frees all DPB buffers immediately.
public final class GSCRegionDecoder: VideoRegionDecoder {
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

        public init() {}
    }

    /// True when an `Apple7+` Metal GPU is available in this process.
    public static var hasCapableGPU: Bool {
        ggsc_has_capable_gpu() != 0
    }

    /// `MTLDevice.recommendedMaxWorkingSetSize` in bytes on the default `Apple7+` GPU, or `0`.
    public static var recommendedMaxWorkingSetSize: UInt64 {
        ggsc_metal_recommended_max_working_set_size()
    }

    /// Conservative unified-memory footprint estimate for `MetalDecoderSession` (`~657 MB` at 5K).
    public static func estimatedMetalWorkingSetBytes(width: Int, height: Int) -> UInt64 {
        guard width > 0, height > 0 else { return 0 }
        let (pixels, ov1) = UInt64(width).multipliedReportingOverflow(by: UInt64(height))
        if ov1 { return UInt64.max }
        let (perPx, ov2) = pixels.multipliedReportingOverflow(by: 44)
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

    /// Warms and caches the 18 Metal decoder compute pipelines asynchronously (~50 ms cold).
    public static func prepareMetal(done: (@Sendable (_ ready: Bool) -> Void)? = nil) {
        guard hasCapableGPU else {
            done?(false)
            return
        }
        DispatchQueue.global(qos: .userInitiated).async {
            var secs = 0.0
            let ok = ggsc_metal_decoder_warmup(&secs) != 0
            done?(ok)
        }
    }

    public static let maxDimension = 16_384

    public let backend: Backend
    public private(set) var stats = Stats()

    private var decoder: OpaquePointer?
    private var colorMode: ColorMode = .sRGB8
    private var width = 0
    private var height = 0
    private var awaitingSync = false

    public init(backend: Backend = .auto) {
        self.backend = backend
    }

    deinit {
        stop()
    }

    /// True when the active session is executing on `MetalDecoderSession`.
    public var isUsingMetal: Bool {
        guard let decoder else { return false }
        return ggsc_decoder_is_metal(decoder) != 0
    }

    public var size: (width: Int, height: Int) { (width, height) }

    public func setColorMode(_ mode: ColorMode) {
        colorMode = mode
    }

    public func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
        stop()
        guard codec == VideoCodec.gsc4,
              !colorMode.is10Bit,
              config.count == Int(GGSC_CONFIG_LEN),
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

        let created: OpaquePointer? = config.withUnsafeBufferPointer { ptr in
            ggsc_decoder_new(ptr.baseAddress, ptr.count, UInt32(width), UInt32(height), allowMetal)
        }
        guard let created else { return false }

        if backend == .metal && ggsc_decoder_is_metal(created) == 0 {
            ggsc_decoder_free(created)
            return false
        }

        decoder = created
        self.width = width
        self.height = height
        awaitingSync = false
        return true
    }

    @discardableResult
    public func decode(_ data: [UInt8], sync: Bool,
                       onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
        guard let decoder, !colorMode.is10Bit, !data.isEmpty else { return false }
        if awaitingSync && !sync { return false }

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
            ggsc_decoder_reset(decoder)
            awaitingSync = true
            stats.failures &+= 1
            return false
        }

        awaitingSync = false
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

        onPixels(UnsafeRawBufferPointer(start: UnsafeRawPointer(validPtr), count: outLen), outRowBytes)
        return true
    }

    public func stop() {
        if let decoder {
            ggsc_decoder_free(decoder)
        }
        decoder = nil
        width = 0
        height = 0
        awaitingSync = false
    }
}
