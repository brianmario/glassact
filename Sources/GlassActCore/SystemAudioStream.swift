package import Foundation
package import GlassActWire

extension SystemAudioCodec {
    /// Stereo-only capture sources (ScreenCaptureKit) offer only stereo codecs.
    package static let stereoSupported: [Self] = [.opus]

    /// Full codec preference order (highest negotiated channel layout first).
    /// Factories that fail are omitted from that endpoint's offer. Only codecs
    /// with a wire assignment belong here.
    package static let supported: [Self] = [.opus71, .opus51, .opus]

    /// Preferences may change while streaming. An unavailable preference
    /// leaves selection in the original Host order within the common set.
    package static func select(from codecs: [Self] = supported, allowed: UInt32, preferred: UInt8?) -> Self? {
        if let preferred, let match = codecs.first(where: { $0.id == preferred && allowed & $0.capability != 0 }) {
            return match
        }
        return codecs.first { allowed & $0.capability != 0 }
    }
}

/// Capture queue. Sequence numbers count source blocks, including those
/// the network or local path drops. A fresh generation can start with any
/// received sequence number, so losing its first packet is harmless.
package struct SystemAudioPacketizer {
    private var generation: UInt16 = 0
    private var sequence: UInt32 = 0
    private var active: UInt8?
    package init() {}

    package mutating func packet(_ bytes: UnsafeRawBufferPointer, codec: SystemAudioCodec,
                                 first: Bool) -> Data? {
        if first || active != codec.id {
            generation &+= 1
            sequence = 0
            active = codec.id
        }
        defer { sequence &+= 1 }
        return AudioDatagram(sequence: sequence, generation: generation, codec: codec.id).encode(bytes)
    }
}

/// Playback queue. Retain the generation fence across pauses and geometry
/// changes, and never let an invalid future packet evict a working decoder.
package final class SystemAudioReceiver {
    private let choices: [(codec: SystemAudioCodec, playout: SystemAudioPlayout)]
    package let capabilities: UInt32
    package private(set) var generation: UInt16?
    package private(set) var codec: SystemAudioCodec?
    package private(set) var playout: SystemAudioPlayout?

    package init(codecs: [SystemAudioCodec] = SystemAudioCodec.supported, delayUS: UInt64 = 20_000) {
        choices = codecs.compactMap { codec in
            SystemAudioPlayout(codec: codec, delayUS: delayUS).map { (codec, $0) }
        }
        capabilities = choices.reduce(0) { $0 | $1.codec.capability }
    }

    package func reset() {
        playout?.reset()
        playout = nil
        codec = nil
    }

    @discardableResult
    package func insert(_ header: AudioDatagram, data: Data, allowed: UInt32, nowUS: UInt64) -> Bool {
        guard data.count > AudioDatagram.headerSize, data.count <= AudioDatagram.maximumSize else { return false }
        return data.withUnsafeBytes { bytes in
            let packet = UnsafeRawBufferPointer(rebasing: bytes[AudioDatagram.headerSize...])
            if generation == header.generation {
                guard let codec, codec.id == header.codec, allowed & codec.capability != 0, let playout else {
                    return false
                }
                return playout.insert(packet, index: header.sequence, nowUS: nowUS)
            }
            if let generation, header.generation &- generation >= 0x8000 { return false }
            guard let next = choices.first(where: { $0.codec.id == header.codec }),
                  allowed & next.codec.capability != 0, next.codec.accepts(packet) else { return false }
            reset()
            generation = header.generation
            codec = next.codec
            playout = next.playout
            return next.playout.insert(packet, index: header.sequence, nowUS: nowUS)
        }
    }
}
