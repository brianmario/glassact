public import Foundation
import CoreMedia
import CoreVideo
public import GlassActWire
import GlassActSync
import VideoToolbox

/// Video regions (§4.6) — hardware HEVC region codec via VideoToolbox
/// (Apple Silicon media engine). Realtime, no frame reordering (no B-frames — every frame refs
/// backward only, so latency is one frame deep), IDR only on demand
/// (region start / forceSync).
///
/// Config record layout (ours, carried opaque in VIDEO_START):
/// `{count u8, count × {len u16 LE, bytes}}` — the HEVC parameter sets
/// (VPS/SPS/PPS) in index order. Frame payloads are the encoder's native
/// 4-byte-length-prefixed NAL units, passed through untouched.
///
/// Concurrency (`@unchecked Sendable`): session state belongs to the
/// caller's queue (the engine's); VT's output handler runs on VT's own
/// thread and touches only `configClaimed` (a Mutex) and `callbackQueue`
/// (immutable); `onFrame` is read only on `callbackQueue` (the engine's
/// queue, where it's set).
///
/// Every VideoToolbox call (create, encode, set a property, invalidate) runs
/// on `vtQueue`, never the caller's: they're XPC calls to the system's
/// encoder service, and one that never answers would otherwise hold the
/// engine's queue (live in an airport lounge, 2026-10-26: the first encode
/// after a virtual display came up blocked in
/// `RemoteVideoEncoder_CopySupportedPropertyDictionary` for minutes, and the
/// session went black, then silent). `start` waits for the service at most
/// `startTimeout`; frames that never come back are the engine's to notice
/// (`HostEngine.videoEncoderStallUS`).
public final class VTHEVCRegionEncoder: VideoRegionEncoder, @unchecked Sendable {
    public var codecID: UInt8 { VideoCodec.hevc }

    private let callbackQueue: DispatchQueue
    private var session: VTCompressionSession?
    private var baseBitrate = 20_000_000
    private var qualityLevel = 0
    private var bitrateCap: Int?
    private var appliedBitrate = 0
    private var pool: CVPixelBufferPool?
    private var width = 0
    private var height = 0
    private var colorMode: ColorMode = .sRGB8
    private var targetFrameRate = 0
    private var latencyPriority = false
    /// What the running session was created with.
    private var sessionLatencyPriority = false
    /// The frame-QP ceiling the running session encodes under, once its first frame is submitted.
    private var sessionMaxFrameQP: Int?
    private var submittedAny = false
    /// Last presentation time handed to VT (µs); PTS must strictly increase.
    private var lastPTSUS: Int64 = -1
    /// Claimed on VT's output thread when the parameter sets are extracted
    /// (emit runs there, not on callbackQueue) — a plain Bool read there
    /// and written on callbackQueue would be a data race.
    private let configClaimed = Mutex(false)
    private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
    private let vtQueue = DispatchQueue(label: "glassact.vt.encode")
    /// How long `start` waits for the encoder service before reporting
    /// failure (creating a 5K session takes ~50 ms).
    static let startTimeout: DispatchTimeInterval = .seconds(2)

    /// Ask VideoToolbox for its low-latency rate control (the video-call
    /// mode). Falls back to the normal session if refused; `lowLatencyActive`
    /// says which ran. Off in the product: measured (`glassact-bench
    /// vquality`, BENCHMARKS 'Video-layer quality: low-latency RC and
    /// half-res encode, measured') it overshoots the target 20–100 % (9× on
    /// photos) with 2–3× burstier frames — wrong for a send gate that
    /// trusts the encoder's cap — for a quality edge that is mostly bytes.
    public let lowLatency: Bool
    public private(set) var lowLatencyActive = false
    /// Read at a session's first frame: a ceiling on frame QP — a quality floor: the
    /// encoder may not quantize coarser than this. Nil = VT's choice.
    public var maxFrameQP: Int? = VTHEVCRegionEncoder.defaultMaxFrameQP
    /// The floor in the product (`glassact-bench vquality`, BENCHMARKS
    /// 'Soft video for minutes: capture-time PTS, QP 34 floor, re-sharpen'):
    /// with capture-time stamps it never binds on a healthy
    /// link (byte-identical output at 12 Mbit/s on every reference trace),
    /// and on a thin one it keeps text legible (worst-frame SSIM 0.76 →
    /// 0.93 at 1 Mbit/s) — the bytes over the cap come out of frame rate
    /// via the send gate, never as lag.
    public static let defaultMaxFrameQP = 34
    /// Experiment (macOS 27): VT's constant-quality rate control, 0–1 —
    /// "consistent visual quality with or without bitrate limit
    /// constraints". Nil = average-bitrate rate control (the product).
    /// With `capWithVBV` the link cap becomes a VBV peak (1 s buffer) instead
    /// of an average + DataRateLimits.
    public var constantQualityFactor: Float?
    public var capWithVBV = false
    /// Bench-only: every frame at this QP (min = max allowed frame QP) under
    /// a bitrate that never binds, so bytes measure content, not a target.
    public var pinnedFrameQP: Int?
    /// Experiment: kVTCompressionPropertyKey_RealTime (the product: true).
    public var realTime = true
    /// Experiment: full-resolution chroma. Apple silicon's hardware HEVC
    /// encoder lists `HEVC_Main444_AutoLevel` among its supported profiles,
    /// though the SDK declares no constant for it.
    public var chroma444 = false
    public private(set) var chroma444Accepted = false
    /// Whether VT accepted each knob (VTSessionSetProperty status).
    public private(set) var maxFrameQPAccepted = false
    public private(set) var constantQualityAccepted = false
    public private(set) var latencyPriorityAccepted = false


    /// `callbackQueue` must be the host engine's confining queue (the
    /// VideoRegionEncoder threading contract).
    public init(callbackQueue: DispatchQueue, lowLatency: Bool = false) {
        self.callbackQueue = callbackQueue
        self.lowLatency = lowLatency
    }

    public func setColorMode(_ mode: ColorMode) {
        colorMode = mode
    }

    public func setTargetFrameRate(_ hz: Int) {
        targetFrameRate = hz
    }

    /// VideoToolbox reads these properties when a session's first frame is encoded: set later they
    /// return success and change nothing (measured: the same output), so a live stream has to restart.
    @discardableResult
    public func setLatencyPriority(_ on: Bool) -> Bool {
        latencyPriority = on
        return session != nil && on != sessionLatencyPriority
    }

    public func start(width: Int, height: Int,
                      onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
        let done = DispatchSemaphore(value: 0)
        let started = Mutex(false)
        nonisolated(unsafe) let onFrame = onFrame
        vtQueue.async { [self] in
            let ok = startOnVTQueue(width: width, height: height, onFrame: onFrame)
            started.withLock { $0 = ok }
            done.signal()
        }
        // Abandoned on a timeout: the engine drops this encoder, and deinit
        // invalidates whatever session the late call leaves behind.
        guard done.wait(timeout: .now() + Self.startTimeout) == .success else { return false }
        return started.withLock { $0 }
    }

    private func startOnVTQueue(width: Int, height: Int,
                                onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
        self.width = width
        self.height = height
        self.onFrame = onFrame
        submittedAny = false
        configClaimed.withLock { $0 = false }

        func create(_ spec: CFDictionary?) -> VTCompressionSession? {
            var s: VTCompressionSession?
            let status = VTCompressionSessionCreate(
                allocator: nil, width: Int32(width), height: Int32(height),
                codecType: kCMVideoCodecType_HEVC,
                encoderSpecification: spec, imageBufferAttributes: nil,
                compressedDataAllocator: nil, outputCallback: nil, refcon: nil,
                compressionSessionOut: &s)
            return status == noErr ? s : nil
        }
        lowLatencyActive = false
        var created: VTCompressionSession?
        if lowLatency {
            created = create([kVTVideoEncoderSpecification_EnableLowLatencyRateControl: kCFBooleanTrue!] as CFDictionary)
            lowLatencyActive = created != nil
        }
        if created == nil { created = create(nil) }
        guard let session = created else { return false }
        self.session = session

        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_RealTime,
                             value: realTime ? kCFBooleanTrue : kCFBooleanFalse)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_AllowFrameReordering,
                             value: kCFBooleanFalse)
        sessionLatencyPriority = latencyPriority
        latencyPriorityAccepted = false
        if latencyPriority {
            // Both move the media engine to faster, coarser encoding: full 5K p50 38 -> 27 ms
            // (28 with the rate alone), for 1.4-3 dB on text and scrolls (BENCHMARKS "HEVC:
            // quality or latency"). The rate is a request for speed, not the screen's: a 60 Hz
            // session gains as much from 120.
            let rate = VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ExpectedFrameRate,
                                            value: max(120, targetFrameRate) as CFNumber)
            let speed = VTSessionSetProperty(session, key: kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality,
                                             value: kCFBooleanTrue)
            latencyPriorityAccepted = rate == noErr && speed == noErr
        }
        if chroma444 {
            chroma444Accepted = VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ProfileLevel,
                                                     value: "HEVC_Main444_AutoLevel" as CFString) == noErr
        }
        if !chroma444Accepted {
            let profile = colorMode.is10Bit
                ? kVTProfileLevel_HEVC_Main10_AutoLevel
                : kVTProfileLevel_HEVC_Main_AutoLevel
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ProfileLevel,
                                 value: profile)
        }
        if let tags = Self.colorTags(for: colorMode) {
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ColorPrimaries, value: tags.primaries)
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_TransferFunction, value: tags.transfer)
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_YCbCrMatrix, value: tags.matrix)
        }
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxKeyFrameInterval,
                             value: 3600 as CFNumber) // IDRs are on-demand, not periodic
        // ~0.2 bpp at 60 fps (12 bits/pixel/s, 14 for 10-bit/HDR), clamped:
        // broadcast-ish quality on photographic churn; 8-bit caps at 20 Mbps and
        // 10-bit Main10 / HDR caps at 36 Mbps on high-bandwidth links.
        baseBitrate = AV1Rate.baseBitrate(width: width, height: height, tenBit: colorMode.is10Bit)
        // Bench-only knob; the key exists from macOS 27.
        if #available(macOS 27, iOS 27, *), let cqf = constantQualityFactor {
            constantQualityAccepted = VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ConstantQualityFactor,
                                                           value: cqf as CFNumber) == noErr
        }
        appliedBitrate = 0
        applyBitrate()
        if let qp = maxFrameQP {
            maxFrameQPAccepted = VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxAllowedFrameQP,
                                                      value: qp as CFNumber) == noErr
        }
        if let qp = pinnedFrameQP {
            maxFrameQPAccepted = VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxAllowedFrameQP,
                                                      value: qp as CFNumber) == noErr
                && VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MinAllowedFrameQP,
                                        value: qp as CFNumber) == noErr
        }

        let poolPixelFormat = colorMode.is10Bit
            ? kCVPixelFormatType_ARGB2101010LEPacked
            : kCVPixelFormatType_32BGRA
        let poolAttrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: poolPixelFormat,
            kCVPixelBufferWidthKey: width,
            kCVPixelBufferHeightKey: height,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
        ]
        var p: CVPixelBufferPool?
        guard CVPixelBufferPoolCreate(nil, nil, poolAttrs as CFDictionary, &p) == noErr,
              let pool = p else {
            teardown()
            return false
        }
        self.pool = pool
        return true
    }

    /// Adaptive quality: scale the average bitrate down per level
    /// (measured: HEVC q is a bandwidth lever at ~free framerate cost).
    /// 0 = base, then ~0.66× per step. Runtime.
    public func setQualityLevel(_ level: Int) {
        guard session != nil, level != qualityLevel else { return }
        qualityLevel = level
        applyBitrate()
    }

    public func setBitrateCap(_ bitsPerSecond: Int?) {
        bitrateCap = bitsPerSecond
        applyBitrate()
    }

    /// The frame-QP ceiling (nil: the product default). VideoToolbox reads it when a session's first
    /// frame is encoded: set later, it returns success and changes nothing (measured: the same
    /// output), so a live stream has to restart (`pendingMaxFrameQPChange`).
    public func setMaxFrameQP(_ qp: Int?) {
        requestedMaxFrameQP = qp
        applyMaxFrameQP()
    }

    public var pendingMaxFrameQPChange: Int {
        guard session != nil, submittedAny, let running = sessionMaxFrameQP, let wanted = maxFrameQP else { return 0 }
        return wanted - running
    }

    public func setCompactSyncRecovery(_ on: Bool) {
        guard on != compactSyncRecovery else { return }
        compactSyncRecovery = on
        applyMaxFrameQP()
        applyBitrate()
    }

    private var requestedMaxFrameQP: Int?
    private var compactSyncRecovery = false

    private func applyMaxFrameQP() {
        let base = requestedMaxFrameQP ?? Self.defaultMaxFrameQP
        let ceiling = compactSyncRecovery ? max(base, 42) : base
        guard ceiling != maxFrameQP else { return }
        maxFrameQP = ceiling
        guard let session, !submittedAny else { return }
        nonisolated(unsafe) let s = session
        vtQueue.async {
            VTSessionSetProperty(s, key: kVTCompressionPropertyKey_MaxAllowedFrameQP, value: ceiling as CFNumber)
        }
    }

    /// Quality level's share of the base, under the link cap. The cap also
    /// bounds bursts (DataRateLimits over 1 s): an average alone lets VT
    /// spend seconds of link time on one detailed frame.
    private func applyBitrate() {
        guard let session else { return }
        let factor = [1.0, 0.66, 0.45, 0.33][min(qualityLevel, 3)]
        var target = Int(Double(baseBitrate) * factor)
        let minCap = compactSyncRecovery ? 160_000 : 300_000
        if let cap = bitrateCap { target = max(minCap, min(target, cap)) }
        if compactSyncRecovery { target = min(target, 160_000) }
        if pinnedFrameQP != nil { target = 500_000_000 }
        // Re-setting VT's rate costs a rate-control reset; skip < 5% moves.
        guard appliedBitrate == 0 || abs(target - appliedBitrate) * 20 > appliedBitrate else { return }
        appliedBitrate = target
        let vbv = capWithVBV, limits = bitrateCap != nil, rate = target
        nonisolated(unsafe) let s = session
        vtQueue.async {
            // Bench-only knob; the VBV keys exist from macOS 26.
            if #available(macOS 26, iOS 26, *), vbv {
                VTSessionSetProperty(s, key: kVTCompressionPropertyKey_VBVMaxBitRate, value: rate as CFNumber)
                VTSessionSetProperty(s, key: kVTCompressionPropertyKey_VBVBufferDuration, value: 1.0 as CFNumber)
                return
            }
            VTSessionSetProperty(s, key: kVTCompressionPropertyKey_AverageBitRate, value: rate as CFNumber)
            if limits {
                VTSessionSetProperty(s, key: kVTCompressionPropertyKey_DataRateLimits,
                                     value: [Double(rate) * 1.5 / 8, 1.0] as CFArray)
            }
        }
    }

    /// Stamped with the capture time. VT's rate control spends the average
    /// bitrate over presentation time: stamped 1/60 s apart, frames that
    /// actually arrive 1/10 s apart (newest-wins skips on a thin link) would
    /// get a sixth of the bits the link could carry — soft beyond reading.
    public func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
        guard let session, let pool else { return }
        if !submittedAny {
            submittedAny = true
            sessionMaxFrameQP = maxFrameQP
        }
        var pb: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pb) == noErr, let pixelBuffer = pb else {
            deliverNothing()
            return
        }
        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        let dstStride = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let dst = CVPixelBufferGetBaseAddress(pixelBuffer)!
        let src = bgra.baseAddress!
        let rowBytes = width * 4
        let totalHeight = height
        if totalHeight * rowBytes >= 1_048_576 {
            let bands = 8
            let rowsPerBand = (totalHeight + bands - 1) / bands
            struct CopyJob: @unchecked Sendable {
                let src: UnsafeRawPointer
                let dst: UnsafeMutableRawPointer
                let rowBytes: Int, dstStride: Int, height: Int, rowsPerBand: Int
                func run(_ b: Int) {
                    let r0 = b * rowsPerBand
                    let r1 = min(r0 + rowsPerBand, height)
                    guard r0 < r1 else { return }
                    if dstStride == rowBytes {
                        dst.advanced(by: r0 * rowBytes).copyMemory(
                            from: src.advanced(by: r0 * rowBytes),
                            byteCount: (r1 - r0) * rowBytes)
                    } else {
                        for row in r0..<r1 {
                            dst.advanced(by: row * dstStride).copyMemory(
                                from: src.advanced(by: row * rowBytes), byteCount: rowBytes)
                        }
                    }
                }
            }
            let job = CopyJob(src: src, dst: dst, rowBytes: rowBytes, dstStride: dstStride,
                              height: totalHeight, rowsPerBand: rowsPerBand)
            DispatchQueue.concurrentPerform(iterations: bands) { job.run($0) }
        } else if dstStride == rowBytes {
            dst.copyMemory(from: src, byteCount: totalHeight * rowBytes)
        } else {
            for row in 0..<totalHeight {
                dst.advanced(by: row * dstStride)
                    .copyMemory(from: src.advanced(by: row * rowBytes), byteCount: rowBytes)
            }
        }
        CVPixelBufferUnlockBaseAddress(pixelBuffer, [])
        if let tags = Self.colorTags(for: colorMode) {
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferColorPrimariesKey, tags.primaries, .shouldPropagate)
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferTransferFunctionKey, tags.transfer, .shouldPropagate)
            CVBufferSetAttachment(pixelBuffer, kCVImageBufferYCbCrMatrixKey, tags.matrix, .shouldPropagate)
        }

        let us = max(Int64(clamping: timeUS), lastPTSUS + 1)
        lastPTSUS = us
        let pts = CMTime(value: us, timescale: 1_000_000)
        nonisolated(unsafe) let frame = pixelBuffer
        nonisolated(unsafe) let s = session
        vtQueue.async { [weak self] in
            let frameProps: CFDictionary? = forceSync
                ? [kVTEncodeFrameOptionKey_ForceKeyFrame: kCFBooleanTrue!] as CFDictionary
                : nil
            let status = VTCompressionSessionEncodeFrame(
                s, imageBuffer: frame, presentationTimeStamp: pts,
                duration: .invalid,
                frameProperties: frameProps,
                infoFlagsOut: nil
            ) { [weak self] status, _, sampleBuffer in
                // VT's own callback thread → hop to the engine queue.
                guard let self else { return }
                guard status == noErr, let sampleBuffer else {
                    self.deliverNothing()
                    return
                }
                self.emit(sampleBuffer)
            }
            if status != noErr {
                self?.deliverNothing()
            }
        }
    }

    /// Pacing correctness: the engine counts pending frames; every submit must
    /// produce exactly one delivery or the counter leaks. A failed encode
    /// delivers an empty frame the engine drops at zero cost.
    private func deliverNothing() {
        callbackQueue.async { [weak self] in
            guard let self, let onFrame = self.onFrame else { return }
            onFrame([], false, nil)
        }
    }

    private func emit(_ sampleBuffer: CMSampleBuffer) {
        let sync = Self.isSync(sampleBuffer)
        // Copy out the payload. CopyDataBytes, not GetDataPointer: the
        // pointer from GetDataPointer is only valid for the first
        // contiguous piece, and a block buffer is not guaranteed to be one.
        guard let dataBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else {
            deliverNothing()
            return
        }
        let length = CMBlockBufferGetDataLength(dataBuffer)
        guard length > 0 else {
            deliverNothing()
            return
        }
        var data = [UInt8](repeating: 0, count: length)
        let copied = data.withUnsafeMutableBytes { dst in
            CMBlockBufferCopyDataBytes(dataBuffer, atOffset: 0, dataLength: length,
                                       destination: dst.baseAddress!)
        }
        guard copied == kCMBlockBufferNoErr else {
            deliverNothing()
            return
        }
        // Claimed only once this frame is certain to be delivered, so the
        // config can't be claimed by a frame that then goes nowhere.
        var config: [UInt8]?
        if !configClaimed.withLock({ $0 }),
           let desc = CMSampleBufferGetFormatDescription(sampleBuffer),
           let sets = Self.extractParameterSets(desc) {
            config = sets
            configClaimed.withLock { $0 = true }
        }
        callbackQueue.async { [weak self, data, config] in
            guard let self, let onFrame = self.onFrame else { return }
            onFrame(data, sync, config)
        }
    }

    /// NotSync's value, not just its presence: the Apple silicon encoder
    /// leaves the key off sync frames, but the software HEVC encoder writes
    /// NotSync = false on them. Reading presence alone marks every frame
    /// not-sync there, and the Viewer waits for an IDR that never comes.
    static func isSync(_ sampleBuffer: CMSampleBuffer) -> Bool {
        guard let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false),
              CFArrayGetCount(attachments) > 0
        else { return true }
        let dict = unsafeBitCast(CFArrayGetValueAtIndex(attachments, 0), to: CFDictionary.self)
        guard let value = CFDictionaryGetValue(dict,
            Unmanaged.passUnretained(kCMSampleAttachmentKey_NotSync).toOpaque())
        else { return true }
        return !CFBooleanGetValue(unsafeBitCast(value, to: CFBoolean.self))
    }

    static func extractParameterSets(_ desc: CMFormatDescription) -> [UInt8]? {
        var count = 0
        var nalHeaderLength: Int32 = 0
        guard CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
            desc, parameterSetIndex: 0, parameterSetPointerOut: nil, parameterSetSizeOut: nil,
            parameterSetCountOut: &count, nalUnitHeaderLengthOut: &nalHeaderLength) == noErr,
            count > 0, count < 256, nalHeaderLength == 4 else { return nil }
        var out: [UInt8] = [UInt8(count)]
        for i in 0..<count {
            var ptr: UnsafePointer<UInt8>?
            var size = 0
            guard CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                desc, parameterSetIndex: i, parameterSetPointerOut: &ptr, parameterSetSizeOut: &size,
                parameterSetCountOut: nil, nalUnitHeaderLengthOut: nil) == noErr,
                let ptr, size > 0, size <= 0xFFFF else { return nil }
            out.append(UInt8(truncatingIfNeeded: size))
            out.append(UInt8(truncatingIfNeeded: size >> 8))
            out.append(contentsOf: UnsafeBufferPointer(start: ptr, count: size))
        }
        return out
    }

    /// Three frames may wait: a 5K HEVC frame takes VideoToolbox 35–45 ms, so with two it shows
    /// 36–38 frames a second of 60 fps content whatever the content; with three 48–53 (p50
    /// latency +2–10 ms). BENCHMARKS "three frames waiting".
    public var maxPendingFrames: Int { 3 }

    static func colorTags(for mode: ColorMode) -> (primaries: CFString, transfer: CFString, matrix: CFString)? {
        switch mode {
        case .sRGB8:
            return nil
        case .p3_8, .p3_10:
            return (kCVImageBufferColorPrimaries_P3_D65,
                    kCVImageBufferTransferFunction_sRGB,
                    kCVImageBufferYCbCrMatrix_ITU_R_709_2)
        case .p3HDR10:
            return (kCVImageBufferColorPrimaries_P3_D65,
                    kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ,
                    kCVImageBufferYCbCrMatrix_ITU_R_2020)
        }
    }

    public func stop() {
        onFrame = nil
        teardown()
    }

    private func teardown() {
        if let session {
            nonisolated(unsafe) let s = session
            vtQueue.async { VTCompressionSessionInvalidate(s) }
        }
        session = nil
        pool = nil
    }

    deinit {
        teardown()
    }
}

/// Internal seam for `VTRegionDecoder` so unit tests can deterministically drive
/// blocking XPC hangs, silent non-deliveries (`noErr` + nil image or
/// `kVTDecodeInfo_FrameDropped`), late unblocking after timeout, and rebuilds
/// without relying on a real wedged `VTDecoderXPCService`.
enum VTDecodeOutcome: @unchecked Sendable {
    case image(CVImageBuffer)
    case rawPixels(bytes: [UInt8], bytesPerRow: Int)
    case dropped(status: OSStatus, infoFlags: VTDecodeInfoFlags)
    case error(OSStatus)
}

protocol VTDecodeSessionHandle: AnyObject {}

protocol VTDecodeBackend: Sendable {
    func createSession(formatDescription: CMVideoFormatDescription,
                       width: Int, height: Int, scalesToRegion: Bool) -> (any VTDecodeSessionHandle)?
    func decodeFrame(session: any VTDecodeSessionHandle,
                     formatDescription: CMVideoFormatDescription,
                     data: [UInt8]) -> VTDecodeOutcome
    func invalidate(session: any VTDecodeSessionHandle)
}

private final class LiveVTDecodeSession: VTDecodeSessionHandle {
    let session: VTDecompressionSession
    init(_ session: VTDecompressionSession) { self.session = session }
}

private struct LiveVTDecodeBackend: VTDecodeBackend {
    var native = false
    var tenBit = false

    /// Written by VT's output handler, which runs synchronously inside
    /// DecodeFrame (no async flag) on the session's `vtQueue` before
    /// `DecodeFrame` returns.
    private final class DecodeResult: @unchecked Sendable {
        var called = false
        var status: OSStatus = noErr
        var infoFlags: VTDecodeInfoFlags = []
        var image: CVImageBuffer?
    }

    func createSession(formatDescription: CMVideoFormatDescription,
                       width: Int, height: Int, scalesToRegion: Bool) -> (any VTDecodeSessionHandle)? {
        // AV1 at the region's size: VideoToolbox scales a reduced frame (coded smaller than the
        // region, with the region as its render size) up to it itself, which it otherwise outputs
        // at its coded size; its scaling scores as vImage's Lanczos (BENCHMARKS "reduced frames
        // for video"). HEVC as it was.
        var attrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: tenBit
                ? kCVPixelFormatType_ARGB2101010LEPacked
                : kCVPixelFormatType_32BGRA,
        ]
        if native {
            // Let VT return the stream's native range. Bind both planes as
            // Metal textures without mapping the IOSurface into CPU memory.
            attrs[kCVPixelBufferPixelFormatTypeKey] = tenBit
                ? [
                    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                    kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                ]
                : [
                    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                ]
            attrs[kCVPixelBufferMetalCompatibilityKey] = true
            attrs[kCVPixelBufferIOSurfacePropertiesKey] = [:] as CFDictionary
        }
        if scalesToRegion { (attrs[kCVPixelBufferWidthKey], attrs[kCVPixelBufferHeightKey]) = (width, height) }
        var s: VTDecompressionSession?
        guard VTDecompressionSessionCreate(
            allocator: nil, formatDescription: formatDescription, decoderSpecification: nil,
            imageBufferAttributes: attrs as CFDictionary, outputCallback: nil,
            decompressionSessionOut: &s) == noErr, let s else { return nil }
        return LiveVTDecodeSession(s)
    }

    func decodeFrame(session: any VTDecodeSessionHandle,
                     formatDescription: CMVideoFormatDescription,
                     data: [UInt8]) -> VTDecodeOutcome {
        guard let live = session as? LiveVTDecodeSession else { return .error(-1) }
        // Allocate a CoreMedia-owned block buffer so memory stays valid even if
        // `VTDecompressionSessionDecodeFrame` hangs past the caller's timeout
        // and outlives the caller's stack frame.
        var blockBuffer: CMBlockBuffer?
        let allocStatus = CMBlockBufferCreateWithMemoryBlock(
            allocator: kCFAllocatorDefault, memoryBlock: nil,
            blockLength: data.count, blockAllocator: kCFAllocatorDefault,
            customBlockSource: nil, offsetToData: 0, dataLength: data.count,
            flags: kCMBlockBufferAssureMemoryNowFlag, blockBufferOut: &blockBuffer)
        guard allocStatus == noErr, let blockBuffer else { return .error(allocStatus) }
        let copyStatus: OSStatus = data.withUnsafeBytes { src in
            guard let base = src.baseAddress else { return -1 }
            return CMBlockBufferReplaceDataBytes(
                with: base, blockBuffer: blockBuffer,
                offsetIntoDestination: 0, dataLength: data.count)
        }
        guard copyStatus == noErr else { return .error(copyStatus) }

        var sampleBuffer: CMSampleBuffer?
        var sampleSize = data.count
        let sampleStatus = CMSampleBufferCreateReady(
            allocator: nil, dataBuffer: blockBuffer, formatDescription: formatDescription,
            sampleCount: 1, sampleTimingEntryCount: 0, sampleTimingArray: nil,
            sampleSizeEntryCount: 1, sampleSizeArray: &sampleSize,
            sampleBufferOut: &sampleBuffer)
        guard sampleStatus == noErr, let sampleBuffer else { return .error(sampleStatus) }

        let result = DecodeResult()
        var submitInfoFlags: VTDecodeInfoFlags = []
        let submit = VTDecompressionSessionDecodeFrame(
            live.session, sampleBuffer: sampleBuffer, flags: [], infoFlagsOut: &submitInfoFlags
        ) { status, cbInfoFlags, imageBuffer, _, _ in
            // Synchronous decode on the session's dedicated vtQueue: runs inline
            // before DecodeFrame returns.
            result.called = true
            result.status = status
            result.infoFlags = cbInfoFlags
            result.image = imageBuffer
        }
        if submit != noErr { return .error(submit) }
        if result.status != noErr { return .error(result.status) }
        let combinedFlags = submitInfoFlags.union(result.infoFlags)
        if combinedFlags.contains(.frameDropped) || !result.called {
            return .dropped(status: noErr, infoFlags: combinedFlags)
        }
        guard let imageBuffer = result.image else {
            return .dropped(status: noErr, infoFlags: combinedFlags)
        }
        return .image(imageBuffer)
    }

    func invalidate(session: any VTDecodeSessionHandle) {
        guard let live = session as? LiveVTDecodeSession else { return }
        VTDecompressionSessionInvalidate(live.session)
    }
}

/// Decode side: hardware HEVC (parameter-set config) and hardware AV1
/// (`av1C` config; M3 and later — VideoToolbox has no software AV1 decoder,
/// so `start` fails on older Macs).
///
/// Off-queue XPC isolation & silent-stall watchdog (§5): every VideoToolbox
/// call (create, decode, invalidate) runs on a per-session serial queue
/// (`glassact.vt.decode.<id>`), never directly on the viewer engine's
/// `applyQueue`. Native VT submits asynchronously and tick checks a 500 ms
/// deadline. For BGRA, `start` and `decode` wait with bounded timeouts
/// (`startTimeout` / `decodeTimeout`), and `onPixels` still fires inline on
/// the caller's thread (`applyQueue`). If `VTDecoderXPCService` hangs past
/// `decodeTimeout`, silently drops a frame (`kVTDecodeInfo_FrameDropped`), or
/// returns `noErr` with no image, the wedged session is abandoned
/// asynchronously on its own queue, a fresh session is pre-warmed on a new
/// queue while `SYNC_REQUEST` flies to the Host, and `decode` returns `false`
/// with `lastDecodeStalled == true` so the viewer recovers in place without
/// freezing `applyQueue`.
public final class VTRegionDecoder: NativeVideoRegionDecoder, @unchecked Sendable {
    /// Submitted-vs-delivered watchdog counters for this decoder instance.
    public struct Stats: Sendable, Equatable {
        /// Frames submitted to the decompression session.
        public var submitted: UInt64 = 0
        /// Frames delivered with a valid pixel buffer of the expected size.
        public var delivered: UInt64 = 0
        /// Silent stalls detected (decode timeout, `kVTDecodeInfo_FrameDropped`,
        /// or `noErr` without a delivered image buffer).
        public var stalls: UInt64 = 0
        /// Session rebuilds triggered after a stall, error, or watchdog reset.
        public var rebuilds: UInt64 = 0
    }

    /// How long `start` waits for `VTDecompressionSessionCreate` before
    /// reporting failure (matches `VTHEVCRegionEncoder.startTimeout`).
    public static let defaultStartTimeout: DispatchTimeInterval = .seconds(2)
    /// How long `decode` waits for one frame before treating the VideoToolbox
    /// session as silently stalled (5K keyframe is ~20–27 ms, inter ~8–9 ms;
    /// 500 ms matches `VideoRegionTable.syncRequestIntervalUS` and leaves room
    /// for 3 recovery attempts before the 2 s `undecodableLimitUS` deadline).
    public static let defaultDecodeTimeout: DispatchTimeInterval = .milliseconds(500)

    /// Hardware AV1 decode that actually works: Apple silicon M3 and later.
    /// VideoToolbox's own answer isn't enough: a macOS VM (the CI runner)
    /// reports hardware AV1 support and then fails to create a session, and a
    /// Viewer that advertised AV1 there would get video it can't show. So
    /// this also creates a session once, for a tiny stream, and keeps the
    /// answer.
    public static let canDecodeAV1: Bool = {
        guard VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1) else { return false }
        let probe = VTRegionDecoder()
        defer { probe.stop() }
        return probe.start(codec: VideoCodec.av1, config: probeAV1C, width: 64, height: 64)
    }()

    /// The av1C record of a 64×64, 8-bit 4:2:0 stream from the vendored
    /// libaom (`AV1Config.build` of its sequence header).
    static let probeAV1C: [UInt8] = [0x81, 0x00, 0x0C, 0x00, 0x0A, 0x09, 0x00, 0x00, 0x00, 0x02, 0xAF, 0xFF,
                                     0x80, 0x34, 0x01]

    /// The av1C record of a 64×64, 10-bit Main Profile 4:2:0 stream (`high_bitdepth = 1`, byte 2 `0x4C`).
    static let probeAV1C_10Bit: [UInt8] = [0x81, 0x00, 0x4C, 0x00, 0x0A, 0x09, 0x00, 0x00, 0x00, 0x02, 0xAF, 0xFF,
                                           0x80, 0x35, 0x01]

    /// Hardware 10-bit AV1 Main Profile (`av1C` `0x4C`) decode that actually creates
    /// both P010 native and `'l10r'` RGB10A2 decompression sessions on this device.
    public static let canDecodeAV1_10Bit: Bool = {
        guard canDecodeAV1 else { return false }
        var desc: CMVideoFormatDescription?
        let extensions: [CFString: Any] = [
            kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: ["av1C": Data(probeAV1C_10Bit)] as CFDictionary,
            kCMFormatDescriptionExtension_ColorPrimaries: kCVImageBufferColorPrimaries_P3_D65,
            kCMFormatDescriptionExtension_TransferFunction: kCVImageBufferTransferFunction_sRGB,
            kCMFormatDescriptionExtension_YCbCrMatrix: kCVImageBufferYCbCrMatrix_ITU_R_709_2,
        ]
        guard CMVideoFormatDescriptionCreate(
            allocator: nil, codecType: kCMVideoCodecType_AV1, width: 64, height: 64,
            extensions: extensions as CFDictionary, formatDescriptionOut: &desc) == noErr,
              let desc else { return false }
        let p010Box = SessionBox(backend: LiveVTDecodeBackend(native: true, tenBit: true),
                                 formatDescription: desc, width: 64, height: 64, scalesToRegion: true)
        defer { p010Box.abandon() }
        guard p010Box.waitUntilReady(deadline: .now() + defaultStartTimeout) == .ready else { return false }
        let probe = VTRegionDecoder()
        probe.setColorMode(.p3_10)
        defer { probe.stop() }
        return probe.start(codec: VideoCodec.av1, config: probeAV1C_10Bit, width: 64, height: 64)
    }()

    /// What this Viewer advertises, in Glass Act codec ids. AV1 only when the
    /// user opted in and this Mac decodes it: the Host prefers AV1 whenever
    /// it's offered (§4.6).
    public static func supportedCodecs(av1: Bool) -> [UInt8] {
        av1 && canDecodeAV1 ? [VideoCodec.av1, VideoCodec.hevc] : [VideoCodec.hevc]
    }

    /// One decompression session confined to its own serial queue. Abandoning
    /// a wedged box never blocks the engine queue or the replacement session's
    /// fresh queue; whenever the hung XPC call eventually returns, the box
    /// drops any late image buffer and invalidates the old session on its own
    /// queue.
    private final class SessionBox: @unchecked Sendable {
        enum DecodeCallResult {
            case outcome(VTDecodeOutcome)
            case timedOut
            case createFailed
        }

        private static let nextID = Atomic<Int>(0)
        private let queue: DispatchQueue
        private let backend: any VTDecodeBackend
        /// Touched ONLY on `queue`.
        private var session: (any VTDecodeSessionHandle)?

        private struct State {
            var abandoned = false
            var createSucceeded = false
        }
        private let state = Mutex(State())
        private let createReady = DispatchSemaphore(value: 0)
        /// Engine-queue confined: once `createReady` has been consumed,
        /// subsequent frames skip the semaphore wait completely.
        private var readyConsumed = false
        private var readySucceeded = false

        init(backend: any VTDecodeBackend, formatDescription: CMVideoFormatDescription,
             width: Int, height: Int, scalesToRegion: Bool) {
            let id = Self.nextID.add(1, ordering: .relaxed).newValue
            self.backend = backend
            self.queue = DispatchQueue(label: "glassact.vt.decode.\(id)", qos: .userInteractive)
            queue.async { [self] in
                let created = backend.createSession(
                    formatDescription: formatDescription, width: width, height: height, scalesToRegion: scalesToRegion)
                let abandoned = state.withLock { s -> Bool in
                    s.createSucceeded = created != nil
                    return s.abandoned
                }
                if let created {
                    if abandoned {
                        backend.invalidate(session: created)
                    } else {
                        self.session = created
                    }
                }
                createReady.signal()
            }
        }

        enum ReadyResult {
            case ready
            case failed
            case timedOut
        }

        /// Engine queue only.
        func waitUntilReady(deadline: DispatchTime) -> ReadyResult {
            if readyConsumed {
                return readySucceeded ? .ready : .failed
            }
            guard createReady.wait(timeout: deadline) == .success else {
                return .timedOut
            }
            readyConsumed = true
            readySucceeded = state.withLock { $0.createSucceeded && !$0.abandoned }
            return readySucceeded ? .ready : .failed
        }

        private final class Reply: @unchecked Sendable {
            struct Payload {
                var timedOut = false
                var outcome: VTDecodeOutcome?
            }
            let state = Mutex(Payload())
            let done = DispatchSemaphore(value: 0)
        }

        /// Engine queue only. Total wall time is strictly bounded by `timeout`
        /// (shared across any pending background pre-warm + the decode call).
        func decode(formatDescription: CMVideoFormatDescription,
                    data: [UInt8], timeout: DispatchTimeInterval) -> DecodeCallResult {
            let deadline = DispatchTime.now() + timeout
            switch waitUntilReady(deadline: deadline) {
            case .ready: break
            case .failed: return .createFailed
            case .timedOut: return .timedOut
            }

            let reply = Reply()
            queue.async { [self] in
                guard let active = self.session, !state.withLock({ $0.abandoned }) else {
                    reply.state.withLock { $0.outcome = .error(-1) }
                    reply.done.signal()
                    return
                }
                let outcome = backend.decodeFrame(session: active, formatDescription: formatDescription, data: data)
                let callerTimedOut = reply.state.withLock { payload -> Bool in
                    if payload.timedOut { return true }
                    payload.outcome = outcome
                    return false
                }
                if callerTimedOut {
                    // Caller already timed out and abandoned this box; drop any
                    // late pixel buffer here and tear down the wedged session.
                    self.invalidateOnQueue()
                }
                reply.done.signal()
            }

            if reply.done.wait(timeout: deadline) == .timedOut {
                let lateOutcome: VTDecodeOutcome? = reply.state.withLock { payload in
                    if let already = payload.outcome {
                        // Decode finished right as the wait expired: use it.
                        payload.outcome = nil
                        return already
                    }
                    payload.timedOut = true
                    return nil
                }
                if let lateOutcome { return .outcome(lateOutcome) }
                return .timedOut
            }
            let outcome = reply.state.withLock { payload -> VTDecodeOutcome? in
                let o = payload.outcome
                payload.outcome = nil
                return o
            }
            return outcome.map(DecodeCallResult.outcome) ?? .outcome(.error(-1))
        }

        // The serial queue already orders this behind creation. The native
        // path never waits for a Reply on the engine queue.
        func submit(formatDescription: CMVideoFormatDescription, data: [UInt8],
                    callbackQueue: DispatchQueue, completion: @escaping @Sendable (VTDecodeOutcome) -> Void) {
            queue.async { [self] in
                guard !state.withLock({ $0.abandoned }) else { return }
                let outcome = session.map {
                    backend.decodeFrame(session: $0, formatDescription: formatDescription, data: data)
                } ?? .error(-1)
                callbackQueue.async { completion(outcome) }
            }
        }

        /// Engine queue (or deinit). Never blocks the caller.
        func abandon() {
            let already = state.withLock { s -> Bool in
                let prev = s.abandoned
                s.abandoned = true
                return prev
            }
            guard !already else { return }
            queue.async { [self] in
                self.invalidateOnQueue()
            }
        }

        private func invalidateOnQueue() {
            if let s = session {
                session = nil
                backend.invalidate(session: s)
            }
        }
    }

    public private(set) var stats = Stats()
    public private(set) var lastDecodeStalled = false

    private var backend: any VTDecodeBackend
    package private(set) var nativeOutput = false
    private(set) var colorMode: ColorMode = .sRGB8
    private var deadlineUS: UInt64?
    package var hasPendingDecode: Bool { deadlineUS != nil }

    /// Select output before creating a session. Headless users and
    /// unaligned regions keep CPU BGRA / RGB10A2.
    package func setNativeOutput(_ enabled: Bool) {
        nativeOutput = enabled
        if backend is LiveVTDecodeBackend {
            backend = LiveVTDecodeBackend(native: enabled, tenBit: colorMode.is10Bit)
        }
    }

    public func setColorMode(_ mode: ColorMode) {
        colorMode = mode
        if backend is LiveVTDecodeBackend {
            backend = LiveVTDecodeBackend(native: nativeOutput, tenBit: mode.is10Bit)
        }
    }

    private let startTimeout: DispatchTimeInterval
    private let decodeTimeout: DispatchTimeInterval
    private var sessionBox: SessionBox?
    private var formatDescription: CMVideoFormatDescription?
    private var originX = 0
    private var originY = 0
    private var width = 0
    private var height = 0

    package func setRegionOrigin(x: Int, y: Int) {
        originX = x
        originY = y
    }
    private var awaitingSync = false
    package var isAwaitingSync: Bool { awaitingSync }
    /// AV1: the session outputs at the region's size (see `LiveVTDecodeBackend`).
    private var scalesToRegion = false

    public convenience init() {
        self.init(backend: LiveVTDecodeBackend(),
                  startTimeout: Self.defaultStartTimeout,
                  decodeTimeout: Self.defaultDecodeTimeout)
    }

    init(backend: any VTDecodeBackend,
         startTimeout: DispatchTimeInterval = VTRegionDecoder.defaultStartTimeout,
         decodeTimeout: DispatchTimeInterval = VTRegionDecoder.defaultDecodeTimeout) {
        self.backend = backend
        self.startTimeout = startTimeout
        self.decodeTimeout = decodeTimeout
    }

    public func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
        stop()
        stats = Stats()
        self.width = width
        self.height = height
        scalesToRegion = codec == VideoCodec.av1
        switch codec {
        case VideoCodec.hevc: return startHEVC(config: config)
        case VideoCodec.av1: return startAV1(config: config)
        default: return false
        }
    }

    /// Test helper: start with a synthetic format description so watchdog tests
    /// run deterministically on every host (including Intel and CI VMs without
    /// hardware AV1).
    func startWithFormatDescriptionForTesting(_ desc: CMVideoFormatDescription,
                                              width: Int, height: Int,
                                              scalesToRegion: Bool = false) -> Bool {
        stop()
        stats = Stats()
        self.width = width
        self.height = height
        self.scalesToRegion = scalesToRegion
        formatDescription = desc
        return createSession(with: desc)
    }

    /// AV1: the wire config is the av1C record. It becomes the format
    /// description's sample description extension, as in an MP4 file.
    private func startAV1(config: [UInt8]) -> Bool {
        guard VTIsHardwareDecodeSupported(kCMVideoCodecType_AV1), config.count >= 5, config[0] == 0x81 else {
            return false
        }
        var desc: CMVideoFormatDescription?
        var extensions: [CFString: Any] = [
            kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms: ["av1C": Data(config)] as CFDictionary,
        ]
        if let tags = VTHEVCRegionEncoder.colorTags(for: colorMode) {
            extensions[kCMFormatDescriptionExtension_ColorPrimaries] = tags.primaries
            extensions[kCMFormatDescriptionExtension_TransferFunction] = tags.transfer
            extensions[kCMFormatDescriptionExtension_YCbCrMatrix] = tags.matrix
        }
        if colorMode.is10Bit, let seq = AV1Config.parseAV1C(config) {
            extensions[kCMFormatDescriptionExtension_FullRangeVideo] = seq.fullRange ? kCFBooleanTrue! : kCFBooleanFalse!
        }
        guard CMVideoFormatDescriptionCreate(
            allocator: nil, codecType: kCMVideoCodecType_AV1, width: Int32(width), height: Int32(height),
            extensions: extensions as CFDictionary, formatDescriptionOut: &desc) == noErr,
              let desc else { return false }
        formatDescription = desc
        return createSession(with: desc)
    }

    private func startHEVC(config: [UInt8]) -> Bool {

        // Parse our config record back into parameter sets.
        var sets: [[UInt8]] = []
        var i = 0
        guard config.count >= 1 else { return false }
        let count = Int(config[0])
        i = 1
        for _ in 0..<count {
            guard i + 2 <= config.count else { return false }
            let len = Int(config[i]) | (Int(config[i + 1]) << 8)
            i += 2
            guard i + len <= config.count, len > 0 else { return false }
            sets.append([UInt8](config[i ..< i + len]))
            i += len
        }
        guard i == config.count, !sets.isEmpty else { return false }

        // Parameter-set pointers must stay valid for the Create call: flatten
        // into one backing array and derive pointers inside its scope.
        var desc: CMVideoFormatDescription?
        var flat: [UInt8] = []
        var offsets: [Int] = []
        for set in sets {
            offsets.append(flat.count)
            flat.append(contentsOf: set)
        }
        let sizes = sets.map(\.count)
        let status = flat.withUnsafeBufferPointer { flatBuf -> OSStatus in
            let pointers = offsets.map { flatBuf.baseAddress! + $0 }
            return pointers.withUnsafeBufferPointer { pp in
                sizes.withUnsafeBufferPointer { sp in
                    CMVideoFormatDescriptionCreateFromHEVCParameterSets(
                        allocator: nil, parameterSetCount: sets.count,
                        parameterSetPointers: pp.baseAddress!, parameterSetSizes: sp.baseAddress!,
                        nalUnitHeaderLength: 4, extensions: nil, formatDescriptionOut: &desc)
                }
            }
        }
        guard status == noErr, let desc else { return false }
        formatDescription = desc
        return createSession(with: desc)
    }

    private func createSession(with desc: CMVideoFormatDescription) -> Bool {
        let box = SessionBox(backend: backend, formatDescription: desc,
                             width: width, height: height, scalesToRegion: scalesToRegion)
        if nativeOutput {
            // The first submit's watchdog covers a slow create as well.
            sessionBox = box
            return true
        }
        switch box.waitUntilReady(deadline: .now() + startTimeout) {
        case .ready:
            sessionBox = box
            return true
        case .failed, .timedOut:
            box.abandon()
            sessionBox = nil
            formatDescription = nil
            return false
        }
    }

    /// Abandons the current session asynchronously on its own queue and
    /// pre-warms a replacement on a fresh queue while `SYNC_REQUEST` flies to
    /// the Host — zero blocking on `applyQueue`.
    private func rebuildAfterFailure() {
        deadlineUS = nil
        sessionBox?.abandon()
        sessionBox = nil
        awaitingSync = true
        stats.rebuilds += 1
        if let formatDescription {
            sessionBox = SessionBox(backend: backend, formatDescription: formatDescription,
                                    width: width, height: height, scalesToRegion: scalesToRegion)
        }
    }

    public func resetAfterStall() {
        rebuildAfterFailure()
    }

    /// At most one outstanding native frame. All state transitions and the
    /// completion run on applyQueue. Abandonment invalidates the identity
    /// check even if VT replies after a timeout, stream reset or resize.
    package func submitNative(_ data: [UInt8], sync: Bool, nowUS: UInt64, callbackQueue: DispatchQueue,
                              completion: @escaping @Sendable (NativeVideoFrame?) -> Void) -> Bool {
        lastDecodeStalled = false
        guard nativeOutput, !hasPendingDecode, !data.isEmpty, !awaitingSync || sync,
              let box = sessionBox, let formatDescription else { return false }
        stats.submitted += 1
        let start = DispatchTime(uptimeNanoseconds: nowUS &* 1000)
        deadlineUS = (start + decodeTimeout).uptimeNanoseconds / 1000
        box.submit(formatDescription: formatDescription, data: data, callbackQueue: callbackQueue) {
            [weak self, weak box] outcome in
            guard let self, let box, sessionBox === box, hasPendingDecode else { return }
            deadlineUS = nil
            if case let .image(image) = outcome,
               let frame = NativeVideoFrame(image, x: originX, y: originY, width: width, height: height) {
                awaitingSync = false
                stats.delivered += 1
                completion(frame)
                return
            }
            switch outcome {
            case .dropped:
                stats.stalls += 1
                lastDecodeStalled = true
            case .error where stats.delivered > 0:
                break // recover an established native session in kind
            default:
                // Refused format or unexpected output (e.g. a reduced AV1
                // picture at coded size). Retry via BGRA on the next IDR.
                setNativeOutput(false)
            }
            rebuildAfterFailure()
            completion(nil)
        }
        return true
    }

    public func checkStall(nowUS: UInt64) -> Bool {
        guard let deadlineUS, nowUS >= deadlineUS else { return false }
        stats.stalls += 1
        lastDecodeStalled = true
        return true
    }

    /// Recovery: any decode failure — a silent stall (timeout, dropped frame,
    /// or `noErr` with no image), a session invalidated under us
    /// (`kVTInvalidSessionErr` after sleep/wake or a media-engine reset), or
    /// corrupt data — abandons the old session off-queue, pre-warms a fresh
    /// session from the stored format description on a new queue, and drops
    /// frames until the next sync frame (a P-frame references state the new
    /// session doesn't have). Failures report `false`, so the engine asks the
    /// host for a sync frame (`SYNC_REQUEST`, §5) and, as a last resort,
    /// escalates a region that stays undecodable.
    @discardableResult
    public func decode(_ data: [UInt8], sync: Bool,
                       onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
        lastDecodeStalled = false
        guard !nativeOutput, let formatDescription, !data.isEmpty else { return false }
        if awaitingSync && !sync { return false }
        if sessionBox == nil {
            sessionBox = SessionBox(backend: backend, formatDescription: formatDescription,
                                    width: width, height: height, scalesToRegion: scalesToRegion)
        }
        guard let box = sessionBox else { return false }

        stats.submitted += 1
        switch box.decode(formatDescription: formatDescription, data: data, timeout: decodeTimeout) {
        case let .outcome(.image(imageBuffer)):
            guard CVPixelBufferGetWidth(imageBuffer) == width,
                  CVPixelBufferGetHeight(imageBuffer) == height else {
                rebuildAfterFailure()
                return false
            }
            CVPixelBufferLockBaseAddress(imageBuffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(imageBuffer, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddress(imageBuffer) else {
                stats.stalls += 1
                lastDecodeStalled = true
                rebuildAfterFailure()
                return false
            }
            let stride = CVPixelBufferGetBytesPerRow(imageBuffer)
            awaitingSync = false
            stats.delivered += 1
            // Hand the engine the decoder's own buffer and stride — it blits
            // straight into the overlay (copying into a tight array first would
            // be a full extra frame copy per frame).
            onPixels(UnsafeRawBufferPointer(start: base, count: stride * (height - 1) + width * 4), stride)
            return true

        case let .outcome(.rawPixels(bytes, rowBytes)):
            guard rowBytes >= width * 4, bytes.count >= (height - 1) * rowBytes + width * 4 else {
                rebuildAfterFailure()
                return false
            }
            awaitingSync = false
            stats.delivered += 1
            bytes.withUnsafeBytes { onPixels($0, rowBytes) }
            return true

        case .timedOut, .outcome(.dropped):
            stats.stalls += 1
            lastDecodeStalled = true
            rebuildAfterFailure()
            return false

        case .createFailed, .outcome(.error):
            rebuildAfterFailure()
            return false
        }
    }

    public func stop() {
        deadlineUS = nil
        sessionBox?.abandon()
        sessionBox = nil
        formatDescription = nil
        awaitingSync = false
        lastDecodeStalled = false
    }

    deinit {
        stop()
    }
}
