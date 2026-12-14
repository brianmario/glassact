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
        id: AudioCodec.opus, capability: WireCaps.audioOpus, channels: 2,
        frames: 480, defaultBitrate: 96_000, maxPacketBytes: 1 + 1275, trailingPackets: 20,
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

    /// 5.1 Surround RFC 7845 Multistream Opus (4 streams / 2 coupled, 48 kHz,
    /// 10 ms / 480 frames, 256 kbit/s default CVBR, Core Audio `MPEG_5_1_A` PCM order).
    package static let opus51: SystemAudioCodec = SystemAudioCodec(
        id: AudioCodec.opus51, capability: WireCaps.audioOpus51, channels: 6,
        frames: 480, defaultBitrate: 256_000,
        maxPacketBytes: AudioDatagram.maximumSize - AudioDatagram.headerSize,
        trailingPackets: 20,
        validate: { packet in
            RustOpusMultistream.validatePacket(packet, streams: 4, expectedSamples: 480)
        },
        makeEncoder: {
            RustOpusMultistreamEncoder(
                layout: .surround51, bitrate: 256_000, bandwidth: .fullband,
                vbr: true, constrainedVBR: true, complexity: 10,
                framesPerPacket: 480,
                maxPacketBytes: AudioDatagram.maximumSize - AudioDatagram.headerSize
            )
        },
        makeDecoder: {
            RustOpusMultistreamDecoder(
                layout: .surround51, framesPerPacket: 480,
                maxPacketBytes: AudioDatagram.maximumSize - AudioDatagram.headerSize
            )
        }
    )

    /// 7.1 Surround RFC 7845 Multistream Opus (5 streams / 3 coupled, 48 kHz,
    /// 10 ms / 480 frames, 450 kbit/s default CVBR, Core Audio `MPEG_7_1_C` PCM order).
    package static let opus71: SystemAudioCodec = SystemAudioCodec(
        id: AudioCodec.opus71, capability: WireCaps.audioOpus71, channels: 8,
        frames: 480, defaultBitrate: 450_000,
        maxPacketBytes: AudioDatagram.maximumSize - AudioDatagram.headerSize,
        trailingPackets: 20,
        validate: { packet in
            RustOpusMultistream.validatePacket(packet, streams: 5, expectedSamples: 480)
        },
        makeEncoder: {
            RustOpusMultistreamEncoder(
                layout: .surround71, bitrate: 450_000, bandwidth: .fullband,
                vbr: true, constrainedVBR: true, complexity: 10,
                framesPerPacket: 480,
                maxPacketBytes: AudioDatagram.maximumSize - AudioDatagram.headerSize
            )
        },
        makeDecoder: {
            RustOpusMultistreamDecoder(
                layout: .surround71, framesPerPacket: 480,
                maxPacketBytes: AudioDatagram.maximumSize - AudioDatagram.headerSize
            )
        }
    )
}
