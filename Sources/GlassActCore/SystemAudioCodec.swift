/// A codec supplies both factories, its packet constraints and the number
/// of stereo PCM frames in a packet. Only a local implementation can set
/// these bounds. Each factory creates independent, queue-confined state.
package struct SystemAudioCodec: Sendable {
    package static let sampleRate = 48_000
    package let id: UInt8
    package let capability: UInt32
    package let frames: Int
    package var samples: Int { frames * 2 }
    let maxPacketBytes: Int
    package let trailingPackets: Int
    let validate: @Sendable (UnsafeRawBufferPointer) -> Bool
    let makeEncoder: @Sendable () -> (any AudioPacketEncoder)?
    let makeDecoder: @Sendable () -> (any AudioPacketDecoder)?

    func accepts(_ packet: UnsafeRawBufferPointer) -> Bool {
        !packet.isEmpty && packet.count <= maxPacketBytes && validate(packet)
    }
}

protocol AudioPacketEncoder: AnyObject {
    func reset()
    /// Encode one interleaved Float32 block. Return the byte count, zero on failure.
    func encode(_ pcm: UnsafeBufferPointer<Float>, into packet: UnsafeMutableRawBufferPointer) -> Int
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

    package init?(codec: SystemAudioCodec) {
        guard let encoder = codec.makeEncoder() else { return nil }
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
    }

    /// Supply interleaved stereo or two equal-length planes. The Bool marks
    /// the first packet after startup, a reset or a stretch of silence.
    package func push(_ samples: UnsafeBufferPointer<Float>, right: UnsafeBufferPointer<Float>? = nil,
                      emit: (UnsafeRawBufferPointer, Bool) -> Void) {
        guard right.map({ $0.count == samples.count }) ?? samples.count.isMultiple(of: 2) else { return }
        let stride = right == nil ? 2 : 1
        for i in 0..<(samples.count / stride) {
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
