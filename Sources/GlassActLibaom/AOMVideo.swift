public import Foundation
public import GlassActCore
import Accelerate
import GlassActWire
import libaom

/// Software AV1 via the vendored libaom (arm64 only), kept strictly for tests and
/// `glassact-bench` (not linked into Host, Viewer, iPad Viewer, or `glassact` CLI).
/// Realtime speed 9 with screen tools (palette, IntraBC), low delay, CBR, key frames
/// only on demand (region start / forceSync).
///
/// Concurrency (`@unchecked Sendable`): `handle`, `width`, `height`,
/// `converter`, the rate state and `onFrame` belong to the caller's queue
/// (the engine's). libaom calls run only on `encodeQueue`; work crossing to
/// it carries what it needs by value. `pool` is guarded by `poolLock`.
public final class AOMRegionEncoder: VideoRegionEncoder, @unchecked Sendable {
    public static var isAvailable: Bool { glassact_aom_available() != 0 }
    public var codecID: UInt8 { VideoCodec.av1 }

    private let callbackQueue: DispatchQueue
    private let encodeQueue = DispatchQueue(label: "glassact.av1.encode", qos: .userInteractive)
    private let converter = I420Converter(.bt709Video)
    private var handle: Handle?
    private var width = 0
    private var height = 0
    private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
    /// The av1C record, sent with the first delivered frame (a key frame).
    private var config: [UInt8]?
    private let poolLock = NSLock()
    private var pool: [I420Buffer] = []
    private var lastTimeUS: UInt64 = 0

    private var baseBitrate = 20_000_000
    private var qualityLevel = 0
    private var bitrateCap: Int?
    private var appliedBitrate = 0
    private var maxFrameQP = VTHEVCRegionEncoder.defaultMaxFrameQP
    private var smoothMotion = false

    /// Experiments (the bench), applied at `start`: libaom's realtime speed
    /// (default 9), and VBR instead of CBR.
    public var speed = 9
    public var vbr = false
    /// The share of the target and the link cap CBR aims at.
    public var targetPercent = 40
    /// Prefer smooth motion on a thin link (`setSmoothMotion`).
    public var smoothQuantizerCeiling = 60
    public var smoothTargetPercent = 60
    /// Experiment: libaom's quantizer ceiling (0–63) instead of the HEVC
    /// frame-QP mapping; nil = the mapping.
    public var quantizerCeiling: Int?
    /// Bench-only: every frame at this quantizer (0–63), under a bitrate
    /// that never binds, so bytes measure content, not a target.
    public var fixedQuantizer: Int?

    /// libaom worker threads: most of the machine, leaving room for the tile
    /// path and capture. Measured at 8 (BENCHMARKS "AV2 on screen text").
    private let threads = min(8, max(2, ProcessInfo.processInfo.activeProcessorCount - 2))

    /// `callbackQueue` must be the host engine's confining queue (the
    /// VideoRegionEncoder threading contract).
    public init(callbackQueue: DispatchQueue) {
        self.callbackQueue = callbackQueue
    }

    public func start(width: Int, height: Int,
                      onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
        guard Self.isAvailable, converter != nil, width & 1 == 0, height & 1 == 0 else { return false }
        self.width = width
        self.height = height
        self.onFrame = onFrame
        baseBitrate = Self.baseBitrate(width: width, height: height)
        appliedBitrate = aimedBitrate
        var options = glassact_aom_enc_options(speed: Int32(speed), vbr: vbr ? 1 : 0)
        guard let raw = glassact_aom_enc_create_with(Int32(width), Int32(height), Int32(threads),
                                                     Int32(appliedBitrate / 1000), &options) else { return false }
        handle = Handle(raw: raw)
        glassact_aom_enc_set_max_quantizer(raw, Int32(maxQuantizer))
        if let q = fixedQuantizer { glassact_aom_enc_set_min_quantizer(raw, Int32(q)) }
        var header = [UInt8](repeating: 0, count: 256)
        let length = glassact_aom_enc_sequence_header(raw, &header, header.count)
        guard length > 0, let record = AV1Config.build(sequenceHeaderOBU: Array(header.prefix(Int(length)))) else {
            teardown()
            return false
        }
        config = record
        poolLock.withLock { pool = (0..<4).map { _ in I420Buffer(width: width, height: height) } }
        lastTimeUS = 0
        return true
    }

    public func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
        guard let handle, let converter, onFrame != nil else { return }
        guard let buffer = poolLock.withLock({ pool.popLast() }) else {
            deliverNothing() // one delivery per submit
            return
        }
        guard converter.convert(bgra: bgra, width: width, height: height,
                                y: buffer.y.baseAddress!, u: buffer.u.baseAddress!, v: buffer.v.baseAddress!) else {
            recycle(buffer)
            deliverNothing()
            return
        }
        let duration = lastTimeUS == 0 ? 16_667 : min(1_000_000, max(1, timeUS &- lastTimeUS))
        lastTimeUS = timeUS
        let job = Job(handle: handle, buffer: buffer, width: width, height: height,
                      ptsUS: Int64(clamping: timeUS), durationUS: UInt32(duration), forceSync: forceSync,
                      config: config)
        config = nil // claimed: goes with this frame, which is a key frame (the first)
        encodeQueue.async { [weak self] in self?.run(job) }
    }

    public func setQualityLevel(_ level: Int) {
        guard handle != nil, level != qualityLevel else { return }
        qualityLevel = level
        applyBitrate()
    }

    public func setBitrateCap(_ bitsPerSecond: Int?) {
        bitrateCap = bitsPerSecond
        applyBitrate()
    }

    public func setMaxFrameQP(_ qp: Int?) {
        let ceiling = qp ?? VTHEVCRegionEncoder.defaultMaxFrameQP
        guard ceiling != maxFrameQP, fixedQuantizer == nil else { return }
        maxFrameQP = ceiling
        applyMaxQuantizer()
    }

    /// While on, the smooth ceiling and aim replace the frame-QP mapping and
    /// `targetPercent`; off, they come back.
    public func setSmoothMotion(_ on: Bool) {
        guard on != smoothMotion else { return }
        smoothMotion = on
        applyMaxQuantizer()
        applyBitrate()
    }

    public func stop() {
        onFrame = nil
        teardown()
    }

    deinit {
        teardown()
    }

    // MARK: - Rate control

    public static func baseBitrate(width: Int, height: Int) -> Int {
        AV1Rate.baseBitrate(width: width, height: height)
    }

    public static func target(base: Int, level: Int, cap: Int?) -> Int {
        AV1Rate.target(base: base, level: level, cap: cap)
    }

    public static func quantizer(forFrameQP qp: Int) -> Int {
        AV1Rate.quantizer(forFrameQP: qp)
    }

    var maxQuantizer: Int {
        fixedQuantizer ?? quantizerCeiling
            ?? (smoothMotion ? smoothQuantizerCeiling : Self.quantizer(forFrameQP: maxFrameQP))
    }

    var aimedBitrate: Int {
        Self.target(base: baseBitrate, level: qualityLevel, cap: bitrateCap)
            * (smoothMotion ? smoothTargetPercent : targetPercent) / 100
    }

    private func applyMaxQuantizer() {
        guard let handle else { return }
        let quantizer = Int32(maxQuantizer)
        encodeQueue.async { glassact_aom_enc_set_max_quantizer(handle.raw, quantizer) }
    }

    private func applyBitrate() {
        guard let handle else { return }
        let target = aimedBitrate
        guard abs(target - appliedBitrate) * 20 > appliedBitrate else { return }
        appliedBitrate = target
        let kbps = Int32(target / 1000)
        encodeQueue.async { glassact_aom_enc_set_bitrate(handle.raw, kbps) }
    }

    // MARK: - Encode queue

    private struct Handle: @unchecked Sendable {
        let raw: OpaquePointer
    }

    private struct Job: @unchecked Sendable {
        let handle: Handle
        let buffer: I420Buffer
        let width: Int
        let height: Int
        let ptsUS: Int64
        let durationUS: UInt32
        let forceSync: Bool
        let config: [UInt8]?
    }

    private func run(_ job: Job) {
        defer { recycle(job.buffer) }
        var frame = glassact_aom_frame(
            planes: (UnsafePointer(job.buffer.y.baseAddress!.assumingMemoryBound(to: UInt8.self)),
                     UnsafePointer(job.buffer.u.baseAddress!.assumingMemoryBound(to: UInt8.self)),
                     UnsafePointer(job.buffer.v.baseAddress!.assumingMemoryBound(to: UInt8.self))),
            strides: (Int32(job.width), Int32(job.width / 2), Int32(job.width / 2)),
            width: Int32(job.width), height: Int32(job.height))
        let forceKey: Int32 = job.forceSync || job.config != nil ? 1 : 0
        guard glassact_aom_enc_encode(job.handle.raw, &frame, job.ptsUS, job.durationUS, forceKey) == 0 else {
            deliverNothing()
            return
        }
        var data: [UInt8] = []
        var sync = false
        var size = 0, isKey: Int32 = 0
        while let packet = glassact_aom_enc_next_packet(job.handle.raw, &size, &isKey) {
            data.append(contentsOf: UnsafeBufferPointer(start: packet, count: size))
            sync = sync || isKey != 0
        }
        guard !data.isEmpty else {
            deliverNothing()
            return
        }
        let (payload, isSync, config) = (data, sync, job.config)
        callbackQueue.async { [weak self] in
            guard let self, let onFrame = self.onFrame else { return }
            onFrame(payload, isSync, config)
        }
    }

    private func deliverNothing() {
        callbackQueue.async { [weak self] in
            guard let self, let onFrame = self.onFrame else { return }
            onFrame([], false, nil)
        }
    }

    private func recycle(_ buffer: I420Buffer) {
        poolLock.withLock { pool.append(buffer) }
    }

    private func teardown() {
        guard let handle else { return }
        self.handle = nil
        encodeQueue.async { glassact_aom_enc_destroy(handle.raw) }
    }
}

/// An I420 picture's three planes.
private final class I420Buffer {
    let y: UnsafeMutableRawBufferPointer
    let u: UnsafeMutableRawBufferPointer
    let v: UnsafeMutableRawBufferPointer

    init(width: Int, height: Int) {
        y = .allocate(byteCount: width * height, alignment: 64)
        u = .allocate(byteCount: width * height / 4, alignment: 64)
        v = .allocate(byteCount: width * height / 4, alignment: 64)
    }

    deinit {
        y.deallocate()
        u.deallocate()
        v.deallocate()
    }
}

/// Software AV1 decode with libaom, strictly for the bench and tests. Synchronous:
/// `onPixels` runs inside `decode` with BGRA converted from the decoded I420.
public final class AOMRegionDecoder: VideoRegionDecoder {
    private var decoder: OpaquePointer?
    private var conversion = vImage_YpCbCrToARGB()
    private var bgra: UnsafeMutableRawBufferPointer?
    private var width = 0
    private var height = 0

    public init() {}

    public func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
        guard codec == VideoCodec.av1, glassact_aom_available() != 0 else { return false }
        var pixelRange = vImage_YpCbCrPixelRange(
            Yp_bias: 16, CbCr_bias: 128, YpRangeMax: 235, CbCrRangeMax: 240,
            YpMax: 235, YpMin: 16, CbCrMax: 240, CbCrMin: 16)
        var matrix = vImage_YpCbCrToARGBMatrix(Yp: 1, Cr_R: 1.5748, Cr_G: -0.4681, Cb_G: -0.1873, Cb_B: 1.8556)
        guard vImageConvert_YpCbCrToARGB_GenerateConversion(
            &matrix, &pixelRange, &conversion, kvImage420Yp8_Cb8_Cr8, kvImageARGB8888,
            vImage_Flags(kvImageNoFlags)) == kvImageNoError,
              let created = glassact_aom_dec_create(2) else { return false }
        stop()
        decoder = created
        self.width = width
        self.height = height
        bgra = .allocate(byteCount: width * height * 4, alignment: 64)
        return true
    }

    @discardableResult
    public func decode(_ data: [UInt8], sync: Bool,
                       onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
        guard let decoder, let bgra else { return false }
        var frame = glassact_aom_frame()
        guard glassact_aom_dec_decode(decoder, data, data.count, &frame) == 0,
              Int(frame.width) == width, Int(frame.height) == height,
              let y = frame.planes.0, let u = frame.planes.1, let v = frame.planes.2 else { return false }
        var yp = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: y), height: vImagePixelCount(height),
                               width: vImagePixelCount(width), rowBytes: Int(frame.strides.0))
        var cb = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: u), height: vImagePixelCount(height / 2),
                               width: vImagePixelCount(width / 2), rowBytes: Int(frame.strides.1))
        var cr = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: v), height: vImagePixelCount(height / 2),
                               width: vImagePixelCount(width / 2), rowBytes: Int(frame.strides.2))
        var dst = vImage_Buffer(data: bgra.baseAddress, height: vImagePixelCount(height),
                                width: vImagePixelCount(width), rowBytes: width * 4)
        var permuteMap: [UInt8] = [3, 2, 1, 0] // ARGB → BGRA in memory
        guard vImageConvert_420Yp8_Cb8_Cr8ToARGB8888(&yp, &cb, &cr, &dst, &conversion, &permuteMap, 255,
                                                      vImage_Flags(kvImageNoFlags)) == kvImageNoError else {
            return false
        }
        onPixels(UnsafeRawBufferPointer(bgra), width * 4)
        return true
    }

    public func stop() {
        if let decoder { glassact_aom_dec_destroy(decoder) }
        decoder = nil
        bgra?.deallocate()
        bgra = nil
    }

    deinit {
        stop()
    }
}
