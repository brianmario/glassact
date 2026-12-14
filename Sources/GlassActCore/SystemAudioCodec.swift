package import GlassActWire

/// A codec supplies both factories, its packet constraints, channel count, and
/// the number of PCM frames per channel in a packet. Only a local implementation
/// can set these bounds. Each factory creates independent, queue-confined state.
package struct SystemAudioCodec: Sendable {
    package static let sampleRate = 48_000
    package let id: UInt8
    package let capability: UInt32
    package let channels: Int
    package let frames: Int
    package let defaultBitrate: UInt32
    package var samples: Int { frames * channels }
    package var frameDuration: AudioFrameDuration { frames == 240 ? .ms5 : .ms10 }
    package var framePeriodUS: UInt64 { UInt64(frames) * 1_000_000 / UInt64(Self.sampleRate) }
    let maxPacketBytes: Int
    package let trailingPackets: Int
    let validate: @Sendable (UnsafeRawBufferPointer) -> Bool
    let makeEncoder: @Sendable () -> (any AudioPacketEncoder)?
    let makeDecoder: @Sendable () -> (any AudioPacketDecoder)?

    init(
        id: UInt8,
        capability: UInt32,
        channels: Int = 2,
        frames: Int,
        defaultBitrate: UInt32 = 0,
        maxPacketBytes: Int,
        trailingPackets: Int,
        validate: @escaping @Sendable (UnsafeRawBufferPointer) -> Bool,
        makeEncoder: @escaping @Sendable () -> (any AudioPacketEncoder)?,
        makeDecoder: @escaping @Sendable () -> (any AudioPacketDecoder)?
    ) {
        self.id = id
        self.capability = capability
        self.channels = channels
        self.frames = frames
        self.defaultBitrate = defaultBitrate
        self.maxPacketBytes = maxPacketBytes
        self.trailingPackets = trailingPackets
        self.validate = validate
        self.makeEncoder = makeEncoder
        self.makeDecoder = makeDecoder
    }

    func accepts(_ packet: UnsafeRawBufferPointer) -> Bool {
        !packet.isEmpty && packet.count <= maxPacketBytes && validate(packet)
    }
}

protocol AudioPacketEncoder: AnyObject {
    func reset()
    /// Adjust target bitrate in bits/sec live without resetting codec state.
    @discardableResult
    func setBitrate(_ bitrateBPS: UInt32) -> Bool
    /// Inform encoder of expected packet loss percentage (0...100) for PLC resilience.
    @discardableResult
    func setPacketLossPercentage(_ percent: UInt32) -> Bool
    /// Encode one interleaved Float32 block. Return the byte count, zero on failure.
    func encode(_ pcm: UnsafeBufferPointer<Float>, into packet: UnsafeMutableRawBufferPointer) -> Int
}

extension AudioPacketEncoder {
    @discardableResult
    func setBitrate(_ bitrateBPS: UInt32) -> Bool { false }
    @discardableResult
    func setPacketLossPercentage(_ percent: UInt32) -> Bool { false }
}

protocol AudioPacketDecoder: AnyObject {
    func reset()
    /// Fill one interleaved Float32 block. Nil requests loss concealment.
    func decode(_ packet: UnsafeRawBufferPointer?, into pcm: UnsafeMutableBufferPointer<Float>) -> Bool
}

/// On the capture audio queue. Accumulates arbitrary capture slices without
/// retaining their backing buffers. The packet view expires when emit returns.
package final class SystemAudioEncoder {
    /// Wake above -72.2 dBFS (1/4096) so 16-bit dither and app noise floors
    /// stay silent; hold above -78.3 dBFS (1/8192) once active so quiet tails
    /// do not chatter across the gate.
    package static let wakeThreshold: Float = 1 / 4096
    package static let holdThreshold: Float = 1 / 8192

    private let codec: SystemAudioCodec
    private let encoder: any AudioPacketEncoder
    private var pcm: [Float]
    private var packet: [UInt8]
    private var filled = 0
    private var peak: Float = 0
    private var active = false
    private var trailing = 0
    private var blockCaptureUS: UInt64 = 0
    /// Host monotonic capture timestamp (µs) of sample 0 of the most recently emitted block
    /// (`0` when the caller supplied no timestamp). Valid inside and immediately after `emit`.
    package private(set) var lastEmittedCaptureUS: UInt64 = 0

    /// Borrows the interleaved Float32 PCM samples of the block currently being emitted
    /// (zero copy, zero allocation). Valid inside and immediately after `emit`.
    package func withLastEmittedPCM<R>(_ body: (UnsafeBufferPointer<Float>) -> R) -> R {
        pcm.withUnsafeBufferPointer(body)
    }

    package init?(codec: SystemAudioCodec) {
        guard codec.channels >= 1, let encoder = codec.makeEncoder() else { return nil }
        self.codec = codec
        self.encoder = encoder
        pcm = [Float](repeating: 0, count: codec.samples)
        packet = [UInt8](repeating: 0, count: codec.maxPacketBytes)
    }

    package func reset() {
        encoder.reset()
        filled = 0
        peak = 0
        active = false
        trailing = 0
        blockCaptureUS = 0
        lastEmittedCaptureUS = 0
    }

    /// Adjusts the underlying encoder bitrate live (bits/sec) without resetting state.
    @discardableResult
    package func setBitrate(_ bitrateBPS: UInt32) -> Bool {
        encoder.setBitrate(bitrateBPS)
    }

    /// Updates expected packet loss percentage (`0...100`) live for CELT PLC resilience.
    @discardableResult
    package func setPacketLossPercentage(_ percent: UInt32) -> Bool {
        encoder.setPacketLossPercentage(percent)
    }

    /// Supply interleaved stereo or two equal-length planes (for 2-channel codecs).
    /// The Bool marks the first packet after startup, a reset or a stretch of silence.
    package func push(_ samples: UnsafeBufferPointer<Float>, right: UnsafeBufferPointer<Float>? = nil,
                      captureUS: UInt64 = 0,
                      emit: (UnsafeRawBufferPointer, Bool) -> Void) {
        guard codec.channels == 2,
              right.map({ $0.count == samples.count }) ?? samples.count.isMultiple(of: 2) else { return }
        let stride = right == nil ? 2 : 1
        let rate = UInt64(SystemAudioCodec.sampleRate)
        for i in 0..<(samples.count / stride) {
            if filled == 0 {
                blockCaptureUS = captureUS > 0 ? captureUS &+ UInt64(i) * 1_000_000 / rate : 0
            }
            let l = samples[i * stride]
            let r = right?[i] ?? samples[i * stride + 1]
            let lf = l.isFinite ? l : 0
            let rf = r.isFinite ? r : 0
            pcm[filled] = lf
            pcm[filled + 1] = rf
            peak = max(peak, max(abs(lf), abs(rf)))
            filled += 2
            if filled == pcm.count {
                flush(emit)
                filled = 0
                peak = 0
            }
        }
    }

    /// Supply interleaved N-channel Float32 samples matching `codec.channels` (zero heap allocations).
    package func pushInterleaved(_ samples: UnsafeBufferPointer<Float>,
                                 captureUS: UInt64 = 0,
                                 emit: (UnsafeRawBufferPointer, Bool) -> Void) {
        let ch = codec.channels
        guard ch >= 1, samples.count.isMultiple(of: ch) else { return }
        let frames = samples.count / ch
        let rate = UInt64(SystemAudioCodec.sampleRate)
        for i in 0..<frames {
            if filled == 0 {
                blockCaptureUS = captureUS > 0 ? captureUS &+ UInt64(i) * 1_000_000 / rate : 0
            }
            let base = i * ch
            for c in 0..<ch {
                let s = samples[base + c]
                let f = s.isFinite ? s : 0
                pcm[filled + c] = f
                peak = max(peak, abs(f))
            }
            filled += ch
            if filled == pcm.count {
                flush(emit)
                filled = 0
                peak = 0
            }
        }
    }

    /// Supply N equal-length planar Float32 buffers matching `codec.channels` (zero heap allocations).
    package func pushPlanar(_ planes: UnsafeBufferPointer<UnsafeBufferPointer<Float>>,
                            captureUS: UInt64 = 0,
                            emit: (UnsafeRawBufferPointer, Bool) -> Void) {
        let ch = codec.channels
        guard planes.count == ch, let first = planes.first else { return }
        let frames = first.count
        for c in 1..<ch where planes[c].count != frames { return }
        let rate = UInt64(SystemAudioCodec.sampleRate)
        for i in 0..<frames {
            if filled == 0 {
                blockCaptureUS = captureUS > 0 ? captureUS &+ UInt64(i) * 1_000_000 / rate : 0
            }
            for c in 0..<ch {
                let s = planes[c][i]
                let f = s.isFinite ? s : 0
                pcm[filled + c] = f
                peak = max(peak, abs(f))
            }
            filled += ch
            if filled == pcm.count {
                flush(emit)
                filled = 0
                peak = 0
            }
        }
    }

    private func flush(_ emit: (UnsafeRawBufferPointer, Bool) -> Void) {
        let audible = peak > (active ? Self.holdThreshold : Self.wakeThreshold)
        // Hold through brief pauses and drain encoder lookahead before
        // returning to zero-packet silence (INV-10).
        guard audible || trailing > 0 else {
            if active { reset() }
            return
        }
        trailing = audible ? codec.trailingPackets : trailing - 1
        let count = pcm.withUnsafeBufferPointer { input in
            packet.withUnsafeMutableBytes { encoder.encode(input, into: $0) }
        }
        guard count > 0, count <= packet.count else {
            reset()
            return
        }
        lastEmittedCaptureUS = blockCaptureUS
        packet.withUnsafeBytes { output in
            let bytes = UnsafeRawBufferPointer(rebasing: output[..<count])
            guard codec.accepts(bytes) else {
                reset()
                return
            }
            emit(bytes, !active)
            active = true
        }
    }
}
