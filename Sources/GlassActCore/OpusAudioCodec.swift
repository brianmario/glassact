import GlassActWire

extension SystemAudioCodec {
    /// One 10 ms Opus frame per packet. Hold for 200 ms of quiet audio so brief
    /// pauses stay continuous without resetting the codec; after ~20 ms VBR
    /// shrinks quiet frames to 3 bytes, then silence stops sending (INV-10).
    /// Both Host encoding (`RustOpusEncoder`, 2.5 ms `RESTRICTED_LOWDELAY` CELT)
    /// and Viewer decoding (`RustOpusDecoder`, full SILK + Hybrid + CELT + PLC
    /// for §12 compatibility with older Hosts) run in Glass Act's in-house Rust
    /// codec (`rust/opus`) with zero AudioToolbox dependency.
    package static let opus: SystemAudioCodec = SystemAudioCodec(
        id: AudioCodec.opus, capability: WireCaps.audioOpus,
        frames: 480, maxPacketBytes: 1 + 1275, trailingPackets: 20,
        validate: { packet in
            // RFC 6716 §3.1 Table 2 and §3.2.2. The stereo encoder may
            // choose mono for a particular frame. Require a payload.
            guard packet.count >= 2, packet[0] & 3 == 0 else { return false }
            switch packet[0] >> 3 {
            case 0, 4, 8, 12, 14, 18, 22, 26, 30: return true
            default: return false
            }
        },
        makeEncoder: {
            RustOpusEncoder(
                channels: 2, bitrate: 96_000, bandwidth: .fullband,
                vbr: true, constrainedVBR: true, complexity: 10,
                framesPerPacket: 480
            )
        },
        makeDecoder: {
            RustOpusDecoder(channels: 2, framesPerPacket: 480)
        }
    )
}
