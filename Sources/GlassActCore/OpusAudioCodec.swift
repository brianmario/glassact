package import GlassActWire

extension SystemAudioCodec {
    /// RFC 6716 §3.1 Table 2 and §3.2.2 code-0 (single-frame) Opus TOC validation
    /// for 10 ms (`480` samples) or 5 ms (`240` samples) stereo/mono packets.
    package static func acceptsOpusStereoPacket(_ packet: UnsafeRawBufferPointer, framesPerPacket: Int) -> Bool {
        let maxBytes = framesPerPacket == 240 ? AudioExtendedDatagram.maxPayloadBytes : (1 + 1275)
        guard packet.count >= 2, packet.count <= maxBytes, packet[0] & 3 == 0 else { return false }
        switch framesPerPacket {
        case 480:
            switch packet[0] >> 3 {
            case 0, 4, 8, 12, 14, 18, 22, 26, 30: return true
            default: return false
            }
        case 240:
            // RFC 6716 §3.1 Table 2: 5 ms CELT-only configs (NB=17, WB=21, SWB=25, FB=29).
            switch packet[0] >> 3 {
            case 17, 21, 25, 29: return true
            default: return false
            }
        default:
            return false
        }
    }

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
        validate: { acceptsOpusStereoPacket($0, framesPerPacket: 480) },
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

    /// 5 ms (240 frames) low-latency stereo Opus (`AudioExtendedDatagram`, `WireCaps.audioEnhanced`).
    package static let opus5ms: SystemAudioCodec = SystemAudioCodec(
        id: AudioCodec.opus, capability: WireCaps.audioOpus, channels: 2,
        frames: 240, defaultBitrate: 96_000,
        maxPacketBytes: AudioExtendedDatagram.maxPayloadBytes,
        trailingPackets: 40,
        validate: { acceptsOpusStereoPacket($0, framesPerPacket: 240) },
        makeEncoder: {
            RustOpusEncoder(
                channels: 2, bitrate: 96_000, bandwidth: .fullband,
                vbr: true, constrainedVBR: true, complexity: 10,
                framesPerPacket: 240
            )
        },
        makeDecoder: {
            RustOpusDecoder(channels: 2, framesPerPacket: 240)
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

    /// 5 ms (240 frames) low-latency 5.1 Surround RFC 7845 Multistream Opus.
    package static let opus51_5ms: SystemAudioCodec = SystemAudioCodec(
        id: AudioCodec.opus51, capability: WireCaps.audioOpus51, channels: 6,
        frames: 240, defaultBitrate: 256_000,
        maxPacketBytes: AudioExtendedDatagram.maxPayloadBytes,
        trailingPackets: 40,
        validate: { packet in
            RustOpusMultistream.validatePacket(packet, streams: 4, expectedSamples: 240)
        },
        makeEncoder: {
            RustOpusMultistreamEncoder(
                layout: .surround51, bitrate: 256_000, bandwidth: .fullband,
                vbr: true, constrainedVBR: true, complexity: 10,
                framesPerPacket: 240,
                maxPacketBytes: AudioExtendedDatagram.maxPayloadBytes
            )
        },
        makeDecoder: {
            RustOpusMultistreamDecoder(
                layout: .surround51, framesPerPacket: 240,
                maxPacketBytes: AudioExtendedDatagram.maxPayloadBytes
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

    /// 5 ms (240 frames) low-latency 7.1 Surround RFC 7845 Multistream Opus.
    package static let opus71_5ms: SystemAudioCodec = SystemAudioCodec(
        id: AudioCodec.opus71, capability: WireCaps.audioOpus71, channels: 8,
        frames: 240, defaultBitrate: 450_000,
        maxPacketBytes: AudioExtendedDatagram.maxPayloadBytes,
        trailingPackets: 40,
        validate: { packet in
            RustOpusMultistream.validatePacket(packet, streams: 5, expectedSamples: 240)
        },
        makeEncoder: {
            RustOpusMultistreamEncoder(
                layout: .surround71, bitrate: 450_000, bandwidth: .fullband,
                vbr: true, constrainedVBR: true, complexity: 10,
                framesPerPacket: 240,
                maxPacketBytes: AudioExtendedDatagram.maxPayloadBytes
            )
        },
        makeDecoder: {
            RustOpusMultistreamDecoder(
                layout: .surround71, framesPerPacket: 240,
                maxPacketBytes: AudioExtendedDatagram.maxPayloadBytes
            )
        }
    )

    /// Returns the matching 5 ms or 10 ms variant for a built-in Opus codec ID.
    package static func opusCodec(id: UInt8, frameDuration: AudioFrameDuration) -> SystemAudioCodec? {
        switch (id, frameDuration) {
        case (AudioCodec.opus, .ms10): .opus
        case (AudioCodec.opus, .ms5): .opus5ms
        case (AudioCodec.opus51, .ms10): .opus51
        case (AudioCodec.opus51, .ms5): .opus51_5ms
        case (AudioCodec.opus71, .ms10): .opus71
        case (AudioCodec.opus71, .ms5): .opus71_5ms
        default: nil
        }
    }

    package func withFrameDuration(_ duration: AudioFrameDuration) -> SystemAudioCodec {
        Self.opusCodec(id: id, frameDuration: duration) ?? self
    }
}
