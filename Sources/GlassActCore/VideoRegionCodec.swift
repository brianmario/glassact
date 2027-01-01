package import Foundation
import GlassActCodec
public import GlassActWire

/// Video regions (§4.6) — host-side per-region encoder session. The engine
/// creates one per region via the injected factory at formation and stops
/// it at dissolve.
///
/// Threading contract: `onFrame` MUST be invoked on the engine's confining
/// queue. A synchronous encoder (the mock) may call it inline from
/// `encode`; an asynchronous one (VideoToolbox) is constructed with the
/// engine queue as its callback target and hops.
///
/// `config` is the codec configuration record (HEVC: hvcC) and must be
/// non-nil on at least the first delivered frame — the engine holds
/// VIDEO_START until it has one.
public protocol VideoRegionEncoder: AnyObject {
    /// Wire codec id (`VideoCodec.*`; the mock uses a rig-only id).
    var codecID: UInt8 { get }
    func start(width: Int, height: Int,
               onFrame: @escaping (_ data: [UInt8], _ sync: Bool, _ config: [UInt8]?) -> Void) -> Bool
    /// Submit one tightly-packed BGRA frame (stride = width*4), stamped
    /// with its capture time (monotonic µs). May drop (pacing/backpressure);
    /// dropped frames are simply never delivered. Rate control budgets bits
    /// per unit of TIME: frames skipped upstream (newest-wins pacing on a
    /// thin link) must not shrink each submitted frame's share. The mock
    /// rig is clock-free and ignores the time.
    func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64)
    /// `encode(bgra:forceSync:timeUS:)` with what changed since the frame the engine passed
    /// before it (to this encoder, since its `start`): per 64×64 of the frame, raster
    /// (`(width + 63) / 64` a row), 0 where every pixel is the same as that frame's, nonzero where
    /// any may differ; nil when it isn't known. Valid for the call. The engine knows it from its
    /// own comparison of the region's frames (§4.6), not from capture's dirty rects. An encoder
    /// may skip comparing what's marked 0. Default: ignores it.
    func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64, changed: UnsafeBufferPointer<UInt8>?)
    /// Adaptive quality: 0 = best, higher = lower quality / fewer bytes.
    /// HEVC maps it to average bitrate. Runtime, no re-init.
    /// Default no-op (the mock rig is deterministic and ignores it).
    func setQualityLevel(_ level: Int)
    /// Ceiling on the average bitrate (bits/s) from the measured link rate;
    /// nil = none. Applied under the quality level's own target. Runtime.
    /// Default no-op (the mock rig ignores it).
    func setBitrateCap(_ bitsPerSecond: Int?)
    /// Ceiling on frame QP: the encoder may not quantize coarser than this
    /// (a quality floor that overrides the bitrate target); nil = the
    /// encoder's own default. Runtime, but see `pendingMaxFrameQPChange`.
    /// Default no-op (the mock rig ignores it).
    func setMaxFrameQP(_ qp: Int?)
    /// How far the last ceiling set is above the one the running stream encodes under, when only a new
    /// encoder can follow it: positive is looser, negative sharper, 0 nothing to follow. Default 0:
    /// only VideoToolbox's HEVC needs a new encoder.
    var pendingMaxFrameQPChange: Int { get }
    /// Prefer smooth motion on a thin link (§4.6): the encoder's own trade
    /// of quality for frames, on top of the frame-QP ceiling the engine
    /// already set. Runtime. Default no-op: HEVC's trade is that ceiling
    /// alone (`smoothMaxFrameQP`); AV1 uses its own (`HybridRegionEncoder`).
    func setSmoothMotion(_ on: Bool)
    /// Prefer sharpness (§4.6): suppresses compute-triggered resolution reduction
    /// so slow GPUs trade frame rate rather than sharpness when requested.
    /// Runtime. Default no-op.
    func setPreferSharpness(_ on: Bool)
    /// Prefer Smooth Motion (§4.6): encode as fast as the hardware can, trading quality for every
    /// millisecond, on any link. Set before `start(...)`; the encoder may only read it there.
    /// Returns true when a stream already running needs a new encoder to follow the change.
    /// Default no-op: VideoToolbox's HEVC restarts for it, and `GSC4` lets fewer frames wait.
    @discardableResult
    func setLatencyPriority(_ on: Bool) -> Bool
    /// The Viewer shows reduced frames (`WireCaps.videoReducedFrames`, §4.6): the encoder may code
    /// a region's video smaller than the region, its frames scaled up by the decoder. Set before
    /// the region's first frame. Default no-op: only Glass Act's AV1 codes them.
    func setReducedFrames(_ allowed: Bool)
    /// Active session color mode (§3.2, §3.8): set before `start(...)` so
    /// hardware encoders pick 8-bit vs 10-bit pixel buffers, HEVC Main vs
    /// Main10, and color primaries/transfer/matrix tags. Default no-op.
    func setColorMode(_ mode: ColorMode)
    /// Target capture/delivery refresh rate in Hz (e.g. 60 or 120): set before
    /// `start(...)` so encoders can scale speed/effort thresholds (e.g. Hybrid
    /// AV1's `NewPictureEffort.minSuperblocks` on half-5K 120 Hz tandem slices).
    /// Default no-op.
    func setTargetFrameRate(_ hz: Int)
    /// Thin-link Rung 1 recovery (§3.7, §4.6): requests a compact `~15–25 KB`
    /// sync frame on the replacement `'V'` stream after an oversized flight blew
    /// its delivery time budget. Default no-op.
    func setCompactSyncRecovery(_ on: Bool)
    /// Marks the next `encode(..., forceSync: true)` call as a mid-session quiet-settle
    /// re-sharpen (`HostEngine.refreshDue`, §4.6) rather than an initial formation or
    /// broken-decoder recovery sync frame, so rate-controlled encoders cap its link burst
    /// (~350 ms of `vcap`) instead of spending a full 1.0–2.5 s cold-start budget.
    /// One-shot; default no-op.
    func noteRefreshSync()
    /// Frames the engine may have waiting in this encoder before it skips new ones (newest
    /// wins): enough to keep the encoder's own pipeline full at the screen's rate, and no more,
    /// since each one waiting is a frame of latency. Default `HostEngine.videoMaxPendingFrames`
    /// (2); at most `HostEngine.videoPendingFramesCap`.
    var maxPendingFrames: Int { get }
    /// Current runtime-adaptive effort tier (0 = standard defaults, > 0 = faster tier for
    /// compute-constrained GPUs), for Host telemetry. Default 0.
    var adaptiveEffortTier: Int { get }
    /// True when the encoder remains compute-overloaded even at its fastest effort tier
    /// (`GSCRegionEncoder`, §4.6), signaling `HostEngine` to step the live region down
    /// hitlessly to the next negotiated codec (`AV1` or hardware `HEVC`). Default false.
    var isComputeOverloaded: Bool { get }
    /// The median encode of the last inter frames, microseconds (`ContentCodecPolicy`, §4.6).
    /// Default 0, not known: only `GSC4` reports it.
    var recentFrameUS: Int { get }
    /// True when the encoder holds unrefined high-quantizer motion distortion in its reference
    /// DPB and wants one low-`Q` inter settle frame once motion pauses (`GSCRegionEncoder`, §4.6).
    /// Default false.
    var needsPostMotionRefine: Bool { get }
    /// The motion was a brief animation: its refine needn't wait as long (`gscBriefMotionRefineUS`).
    var refinesSoonAfterMotion: Bool { get }
    /// True when the encoder can converge its live reference DPB to bit-exact lossless (`q = 1`)
    /// in-stream across quiescence without dissolving the video region (`GSCRegionEncoder` with
    /// `fixedQ == nil || fixedQ == 1`, §4.6). Default false.
    var supportsInStreamLosslessSettle: Bool { get }
    /// True when the encoder's latest frame left one or more `32×32` superblocks non-exact relative
    /// to the lossless source (`q_used > 1 || sb_non_exact > 0`) and owes progressive `q = 1`
    /// inter settle pass(es) once quiet (`GSCRegionEncoder`, §4.6). Default false.
    var needsLosslessSettle: Bool { get }
    /// `32×32` superblocks the last exact slice left inexact. Only meaningful after a slice; before one the
    /// encoder doesn't know. Default 0.
    var remainingInexactSuperblocks32: Int { get }
    /// Arms a one-shot `q = 1` (`qstep = 4`, reversible `YCoCg-R` `4:4:4`) progressive lossless
    /// inter settle slice waking up to `maxWakeSuperblocks32` (`<= 0` = wake all) non-exact
    /// `32×32` superblocks on the next `encode(..., forceSync: false)` call (`GSCRegionEncoder`, §4.6).
    /// Returns `true` when armed. Default false.
    @discardableResult
    func armProgressiveLosslessSettle(maxWakeSuperblocks32: Int) -> Bool
    /// Arms a one-shot `4:4:4` post-startup refine pass if the region's initial keyframe was
    /// `4:2:0`-clamped under the `3 Mbps` startup cap and the initial flight subsequently proved
    /// `>= 6 Mbps` clean headroom (`GSCRegionEncoder`, §4.6). Returns `true` when armed.
    func armInitialStartupRefineIfNeeded() -> Bool
    /// Computes per-`64×64`-tile perceptual distortion scores (`0` = bit-exact RGB;
    /// `1...24` = perceptually transparent; `> 24` = visible distortion) comparing `bgra`
    /// (`bytesPerRow >= width * 4`) against the encoder's latest reconstructed reference
    /// frame in `(width + 63) / 64 × (height + 63) / 64` raster order (`GSCRegionEncoder`, §4.6).
    /// Returns `false` if unsupported, stopped, or no reference frame is available.
    func scorePerceptualTiles(bgra: UnsafeRawBufferPointer, bytesPerRow: Int,
                              into scores: UnsafeMutableBufferPointer<UInt16>) -> Bool
    func stop()
}

public extension VideoRegionEncoder {
    func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64, changed: UnsafeBufferPointer<UInt8>?) {
        encode(bgra: bgra, forceSync: forceSync, timeUS: timeUS)
    }
    func setQualityLevel(_ level: Int) {}
    func setBitrateCap(_ bitsPerSecond: Int?) {}
    func setMaxFrameQP(_ qp: Int?) {}
    var pendingMaxFrameQPChange: Int { 0 }
    func setSmoothMotion(_ on: Bool) {}
    func setPreferSharpness(_ on: Bool) {}
    @discardableResult
    func setLatencyPriority(_ on: Bool) -> Bool { false }
    func setReducedFrames(_ allowed: Bool) {}
    func setColorMode(_ mode: ColorMode) {}
    func setTargetFrameRate(_ hz: Int) {}
    func setCompactSyncRecovery(_ on: Bool) {}
    func noteRefreshSync() {}
    var maxPendingFrames: Int { HostEngine.videoMaxPendingFrames }
    var adaptiveEffortTier: Int { 0 }
    var isComputeOverloaded: Bool { false }
    var recentFrameUS: Int { 0 }
    var needsPostMotionRefine: Bool { false }
    var refinesSoonAfterMotion: Bool { false }
    var supportsInStreamLosslessSettle: Bool { false }
    var needsLosslessSettle: Bool { false }
    var remainingInexactSuperblocks32: Int { 0 }
    @discardableResult
    func armProgressiveLosslessSettle(maxWakeSuperblocks32: Int) -> Bool { false }
    func armInitialStartupRefineIfNeeded() -> Bool { false }
    func scorePerceptualTiles(bgra: UnsafeRawBufferPointer, bytesPerRow: Int,
                              into scores: UnsafeMutableBufferPointer<UInt16>) -> Bool {
        false
    }
}

/// Video regions — viewer-side per-region decoder session. Same threading contract:
/// `onPixels` fires on the viewer engine's confining queue with the decoded
/// BGRA pixels and their row stride (≥ width*4) — straight from the decoder's
/// own buffer where possible, valid only for the call.
public protocol VideoRegionDecoder: AnyObject {
    func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool
    /// Returns false when the frame could not be decoded (corrupt data, a
    /// dead hardware session, a silent decode stall, or a non-sync frame while
    /// re-synchronizing after a failure). The engine then asks the host for a
    /// sync frame (SYNC_REQUEST) and detects a region that stays undecodable.
    @discardableResult
    func decode(_ data: [UInt8], sync: Bool,
                onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool
    func stop()
    /// True when the most recent `decode` call failed because of a silent
    /// stall (e.g. a hung VideoToolbox XPC call, `kVTDecodeInfo_FrameDropped`,
    /// or `noErr` with no delivered image) rather than a normal bitstream or
    /// resync failure. Default: false.
    var lastDecodeStalled: Bool { get }
    /// Why the most recent frame failed, as `key=value` fields for the Viewer's log. Built only
    /// when a frame fails. Default: nil (the decoder doesn't say).
    var lastDecodeFailure: String? { get }
    /// Watchdog poll called from `ViewerEngine.tick(nowUS:)` (§5) to catch
    /// decoders whose submitted frames have gone unanswered past their stall
    /// threshold even when no new frames arrive. Default: false.
    func checkStall(nowUS: UInt64) -> Bool
    /// Discard a stalled decoder session and rebuild from its stored config,
    /// dropping frames until the next sync frame. Default: no-op.
    func resetAfterStall()
    /// Active session color mode (§3.2, §3.8): set before `start(...)` so
    /// hardware decoders request 10-bit native P010 / `'l10r'` when 10-bit
    /// mode is negotiated. Default no-op.
    func setColorMode(_ mode: ColorMode)
}

public extension VideoRegionDecoder {
    var lastDecodeStalled: Bool { false }
    var lastDecodeFailure: String? { nil }
    func checkStall(nowUS: UInt64) -> Bool { false }
    func resetAfterStall() {}
    func setColorMode(_ mode: ColorMode) {}
    func setTargetFrameRate(_ hz: Int) {}
    func setCompactSyncRecovery(_ on: Bool) {}
}

/// Package-internal extension of `VideoRegionDecoder` for decoders that deliver
/// zero-copy `IOSurface`-backed `NativeVideoFrame`s off `applyQueue` into
/// `MetalCanvasRenderer`'s native video slots (§4.6, §5), under the same
/// single-flight and 500 ms silent-stall watchdog contract (`VTRegionDecoder`,
/// `GSCRegionDecoder`).
package protocol NativeVideoRegionDecoder: VideoRegionDecoder, Sendable {
    var nativeOutput: Bool { get }
    /// True when native `CVPixelBuffer` output requires even pixel width and height
    /// (true for 4:2:0 NV12/P010 VideoToolbox; false for 4:4:4 BGRA8 `GSC4`).
    var nativeRequiresEvenDimensions: Bool { get }
    var hasPendingDecode: Bool { get }
    /// True while the decoder is dropping non-sync frames until the next sync frame.
    var isAwaitingSync: Bool { get }
    func setRegionOrigin(x: Int, y: Int)
    func setNativeOutput(_ enabled: Bool)
    func resetForStreamReplacement()
    func submitNative(_ data: [UInt8], sync: Bool, nowUS: UInt64, callbackQueue: DispatchQueue,
                      completion: @escaping @Sendable (NativeVideoFrame?) -> Void) -> Bool
}

package extension NativeVideoRegionDecoder {
    var nativeRequiresEvenDimensions: Bool { true }
    var isAwaitingSync: Bool { false }
    func resetForStreamReplacement() { resetAfterStall() }
}

/// Deterministic stand-in codec for the trace/golden rig (tests and
/// glassact-bench). "Lossy" is modeled as 5-bit channel quantization (alpha
/// forced opaque); each frame is absolute (marker byte + LZ4-or-raw of the
/// quantized region), so the mock is byte-deterministic across runs — which
/// is exactly what the golden bar needs: the canvas *diverges measurably*
/// while a region is live and must return to byte-exact after dissolve +
/// lossless repaint. Never negotiated on a real wire (rig-only codec id).
public final class MockVideoEncoder: VideoRegionEncoder {
    public static let mockCodecID: UInt8 = 0x7F
    /// Second rig-only id (maps to the reserved AV1 caps bit) for codec
    /// negotiation tests.
    public static let mockAltCodecID: UInt8 = 0x7E
    public let codecID: UInt8

    private var width = 0
    private var height = 0
    private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
    private var sentFirst = false
    private let lz4 = LZ4Codec()
    private var quant: [UInt8] = []
    private var out: [UInt8] = []

    public init(codecID: UInt8 = MockVideoEncoder.mockCodecID) {
        self.codecID = codecID
    }

    public func start(width: Int, height: Int,
                      onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
        self.width = width
        self.height = height
        self.onFrame = onFrame
        sentFirst = false
        quant = [UInt8](repeating: 0, count: width * height * 4)
        out = [UInt8](repeating: 0, count: width * height * 4)
        return width > 0 && height > 0
    }

    public static func config(codecID: UInt8 = MockVideoEncoder.mockCodecID,
                              width: Int, height: Int) -> [UInt8] {
        [0x4D, 0x4B, codecID, // "MK" + id (decoder cross-checks id vs config)
         UInt8(truncatingIfNeeded: width), UInt8(truncatingIfNeeded: width >> 8),
         UInt8(truncatingIfNeeded: height), UInt8(truncatingIfNeeded: height >> 8)]
    }

    public func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
        guard let onFrame else { return }
        let n = width * height * 4
        precondition(bgra.count >= n)
        quant.withUnsafeMutableBytes { q in
            let src = bgra.bindMemory(to: UInt8.self)
            let dst = q.bindMemory(to: UInt8.self)
            for i in 0..<n {
                dst[i] = (i & 3) == 3 ? 0xFF : src[i] & 0xF8
            }
        }
        let lz4Len = quant.withUnsafeBytes { s in
            out.withUnsafeMutableBytes { d in
                lz4.encode(src: s, dst: d)
            }
        }
        var frame: [UInt8]
        if lz4Len > 0 {
            frame = [1]
            frame.append(contentsOf: out[0..<lz4Len])
        } else {
            frame = [0]
            frame.append(contentsOf: quant)
        }
        let sync = !sentFirst || forceSync
        let config = sentFirst ? nil : Self.config(codecID: codecID, width: width, height: height)
        sentFirst = true
        onFrame(frame, sync, config)
    }

    public func stop() {
        onFrame = nil
    }
}

public final class MockVideoDecoder: VideoRegionDecoder {
    private var width = 0
    private var height = 0
    private var pixels: [UInt8] = []
    private let lz4 = LZ4Codec()

    public init() {}

    public func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
        guard codec == MockVideoEncoder.mockCodecID || codec == MockVideoEncoder.mockAltCodecID,
              config == MockVideoEncoder.config(codecID: codec, width: width, height: height)
        else { return false }
        self.width = width
        self.height = height
        pixels = [UInt8](repeating: 0, count: width * height * 4)
        return true
    }

    @discardableResult
    public func decode(_ data: [UInt8], sync: Bool,
                       onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
        let n = width * height * 4
        guard let marker = data.first else { return false }
        switch marker {
        case 1:
            let ok = pixels.withUnsafeMutableBytes { dst in
                data.withUnsafeBytes { src in
                    lz4.decode(src: UnsafeRawBufferPointer(rebasing: src[1...]), dst: dst) == n
                }
            }
            guard ok else { return false }
        case 0:
            guard data.count == n + 1 else { return false }
            pixels.replaceSubrange(0..<n, with: data[1...])
        default:
            return false
        }
        pixels.withUnsafeBytes { onPixels($0, width * 4) }
        return true
    }

    public func stop() {}
}
