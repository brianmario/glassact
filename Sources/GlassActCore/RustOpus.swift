import GlassActOpusC
import GlassActWire

/// Audio bandwidth for `RustOpusEncoder` (RFC 6716 §3.1).
public enum RustOpusBandwidth: UInt8, Sendable {
    case narrowband = 0
    case mediumband = 1
    case wideband = 2
    case superwideband = 3
    case fullband = 4
}

/// Dedicated single-owner 48 kHz RFC 6716 CELT encoder (`rust/opus`,
/// `RESTRICTED_LOWDELAY`, 2.5 ms / 120-sample lookahead) with zero steady-state
/// heap allocations (`INV-7`). Serial-queue-confined (§8.8).
public final class RustOpusEncoder: @unchecked Sendable {
    public let channels: Int
    public let framesPerPacket: Int
    private let raw: OpaquePointer

    public init?(
        channels: Int = 2,
        bitrate: UInt32 = 96_000,
        bandwidth: RustOpusBandwidth = .fullband,
        vbr: Bool = true,
        constrainedVBR: Bool = true,
        complexity: UInt32 = 10,
        framesPerPacket: Int = 480
    ) {
        guard channels == 1 || channels == 2,
              framesPerPacket == 120 || framesPerPacket == 240 || framesPerPacket == 480 || framesPerPacket == 960,
              let ptr = gopus_encoder_new(Int32(channels)) else {
            return nil
        }
        guard gopus_encoder_set_bitrate(ptr, bitrate) != 0,
              gopus_encoder_set_bandwidth(ptr, bandwidth.rawValue) != 0,
              gopus_encoder_set_vbr(ptr, vbr ? 1 : 0, constrainedVBR ? 1 : 0) != 0,
              gopus_encoder_set_complexity(ptr, complexity) != 0 else {
            gopus_encoder_free(ptr)
            return nil
        }
        self.channels = channels
        self.framesPerPacket = framesPerPacket
        self.raw = ptr
    }

    deinit {
        gopus_encoder_free(raw)
    }

    /// Algorithmic lookahead in 48 kHz samples (`120` = 2.5 ms).
    public var lookahead: Int {
        gopus_encoder_lookahead(raw)
    }

    /// Final range coder state after the most recent encoded packet (`OPUS_GET_FINAL_RANGE`).
    public var finalRange: UInt32 {
        gopus_encoder_final_range(raw)
    }

    /// Resets dynamic encoder state (`OPUS_RESET_STATE`) while keeping configuration.
    public func reset() {
        gopus_encoder_reset(raw)
    }

    @discardableResult
    public func setBitrate(_ bitrateBPS: UInt32) -> Bool {
        gopus_encoder_set_bitrate(raw, bitrateBPS) != 0
    }

    @discardableResult
    public func setBandwidth(_ bandwidth: RustOpusBandwidth) -> Bool {
        gopus_encoder_set_bandwidth(raw, bandwidth.rawValue) != 0
    }

    @discardableResult
    public func setVBR(_ enabled: Bool, constrained: Bool = true) -> Bool {
        gopus_encoder_set_vbr(raw, enabled ? 1 : 0, constrained ? 1 : 0) != 0
    }

    @discardableResult
    public func setComplexity(_ complexity: UInt32) -> Bool {
        gopus_encoder_set_complexity(raw, complexity) != 0
    }

    @discardableResult
    public func setPacketLossPercentage(_ percent: UInt32) -> Bool {
        gopus_encoder_set_packet_loss_perc(raw, percent) != 0
    }

    @discardableResult
    public func setForceChannels(_ channels: Int?) -> Bool {
        gopus_encoder_set_force_channels(raw, Int32(channels ?? 0)) != 0
    }

    /// Encodes one interleaved 48 kHz `Float` frame (`frameSamples` in `{120, 240, 480, 960}`)
    /// into a complete code-0 CELT Opus packet. Returns byte count written, or `0` on failure.
    public func encode(
        _ pcm: UnsafeBufferPointer<Float>,
        frameSamples: Int,
        into packet: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard frameSamples > 0,
              pcm.count >= frameSamples * channels,
              let pcmBase = pcm.baseAddress,
              let dstBase = packet.baseAddress,
              packet.count >= 3 else { return 0 }
        return gopus_encode_float(
            raw,
            pcmBase,
            frameSamples,
            dstBase.assumingMemoryBound(to: UInt8.self),
            packet.count
        )
    }
}

extension RustOpusEncoder: AudioPacketEncoder {
    func encode(_ pcm: UnsafeBufferPointer<Float>, into packet: UnsafeMutableRawBufferPointer) -> Int {
        guard pcm.count == framesPerPacket * channels,
              packet.count >= 3 else { return 0 }
        let limit = min(packet.count, SystemAudioCodec.opus.maxPacketBytes)
        return encode(pcm, frameSamples: framesPerPacket, into: UnsafeMutableRawBufferPointer(rebasing: packet[..<limit]))
    }
}

/// Dedicated single-owner 48 kHz RFC 6716 / RFC 8251 Opus decoder (SILK + Hybrid + CELT
/// with PLC, `rust/opus`) and zero steady-state heap allocations (`INV-7`).
/// Serial-queue-confined (§8.8).
public final class RustOpusDecoder: @unchecked Sendable {
    public let channels: Int
    public let framesPerPacket: Int
    private let raw: OpaquePointer
    private var hasDecoded = false

    public init?(channels: Int = 2, framesPerPacket: Int = 480) {
        guard channels == 1 || channels == 2,
              framesPerPacket >= 120, framesPerPacket.isMultiple(of: 120), framesPerPacket <= 5760,
              let ptr = gopus_decoder_new(Int32(channels)) else {
            return nil
        }
        self.channels = channels
        self.framesPerPacket = framesPerPacket
        self.raw = ptr
    }

    deinit {
        gopus_decoder_free(raw)
    }

    /// Final range coder state after the most recent decoded packet (`OPUS_GET_FINAL_RANGE`).
    public var finalRange: UInt32 {
        gopus_decoder_final_range(raw)
    }

    /// Resets dynamic decoder history (`OPUS_RESET_STATE`).
    public func reset() {
        gopus_decoder_reset(raw)
        hasDecoded = false
    }

    /// Decodes an Opus packet (SILK, Hybrid, or CELT), or conceals a lost packet when `packet == nil`,
    /// into interleaved 48 kHz `Float` PCM. Returns decoded samples per channel, or `0` on error.
    public func decode(
        _ packet: UnsafeRawBufferPointer?,
        into pcm: UnsafeMutableBufferPointer<Float>,
        frameSamples: Int
    ) -> Int {
        guard frameSamples > 0,
              pcm.count >= frameSamples * channels,
              let outBase = pcm.baseAddress else { return 0 }
        if let packet {
            guard !packet.isEmpty, let srcBase = packet.baseAddress else { return 0 }
            let decoded = gopus_decode_float(
                raw,
                srcBase.assumingMemoryBound(to: UInt8.self),
                packet.count,
                outBase,
                frameSamples
            )
            if decoded > 0 {
                hasDecoded = true
            }
            return decoded
        }
        return gopus_decode_float(raw, nil, 0, outBase, frameSamples)
    }
}

extension RustOpusDecoder: AudioPacketDecoder {
    func decode(_ packet: UnsafeRawBufferPointer?, into pcm: UnsafeMutableBufferPointer<Float>) -> Bool {
        guard pcm.count == framesPerPacket * channels else { return false }
        if let packet {
            guard SystemAudioCodec.acceptsOpusStereoPacket(packet, framesPerPacket: framesPerPacket) else {
                return false
            }
        } else if !hasDecoded {
            return false
        }
        guard decode(packet, into: pcm, frameSamples: framesPerPacket) == framesPerPacket else {
            reset()
            return false
        }
        return true
    }
}

/// RFC 7845 Opus Multistream channel layout and mapping table.
///
/// The wire substream assignment follows RFC 7845 Mapping Family 1:
/// - 5.1 (4 streams, 2 coupled): stream 0 = `(FL, FR)`, stream 1 = `(RL, RR)`, stream 2 = `FC`, stream 3 = `LFE`.
/// - 7.1 (5 streams, 3 coupled): stream 0 = `(FL, FR)`, stream 1 = `(SL, SR)`, stream 2 = `(RL, RR)`, stream 3 = `FC`, stream 4 = `LFE`.
///
/// `surround51` and `surround71` map directly to Core Audio's native `MPEG_5_1_A`
/// (`L, R, C, LFE, Ls, Rs`) and `MPEG_7_1_C` (`L, R, C, LFE, Ls, Rs, Rls, Rrs`)
/// channel orders so capture and `AVAudioEngine` playback avoid an extra swizzle pass
/// while emitting bit-for-bit identical RFC 7845 Mapping Family 1 wire packets.
public struct RustOpusMultistreamLayout: Equatable, Hashable, Sendable {
    public let channels: Int
    public let streams: Int
    public let coupledStreams: Int
    public let mapping: [UInt8]
    public let lfeStream: Int?

    public init(channels: Int, streams: Int, coupledStreams: Int, mapping: [UInt8], lfeStream: Int? = nil) {
        self.channels = channels
        self.streams = streams
        self.coupledStreams = coupledStreams
        self.mapping = mapping
        self.lfeStream = lfeStream
    }

    /// 2.0 Stereo (`FL, FR`).
    public static let stereo = Self(channels: 2, streams: 1, coupledStreams: 1, mapping: [0, 1], lfeStream: nil)

    /// 5.1 Surround in Core Audio `kAudioChannelLayoutTag_MPEG_5_1_A` order (`L, R, C, LFE, Ls, Rs`).
    public static let surround51 = Self(
        channels: 6, streams: 4, coupledStreams: 2, mapping: [0, 1, 4, 5, 2, 3], lfeStream: 3
    )

    /// 5.1 Surround in Vorbis / RFC 7845 Mapping Family 1 order (`FL, FC, FR, RL, RR, LFE`).
    public static let vorbis51 = Self(
        channels: 6, streams: 4, coupledStreams: 2, mapping: [0, 4, 1, 2, 3, 5], lfeStream: 3
    )

    /// 7.1 Surround in Core Audio `kAudioChannelLayoutTag_MPEG_7_1_C` order (`L, R, C, LFE, Ls, Rs, Rls, Rrs`).
    public static let surround71 = Self(
        channels: 8, streams: 5, coupledStreams: 3, mapping: [0, 1, 6, 7, 2, 3, 4, 5], lfeStream: 4
    )

    /// 7.1 Surround in Vorbis / RFC 7845 Mapping Family 1 order (`FL, FC, FR, SL, SR, RL, RR, LFE`).
    public static let vorbis71 = Self(
        channels: 8, streams: 5, coupledStreams: 3, mapping: [0, 6, 1, 2, 3, 4, 5, 7], lfeStream: 4
    )
}

public enum RustOpusMultistream {
    /// Maximum single-datagram multistream Opus payload (`AudioDatagram.maximumSize - AudioDatagram.headerSize`).
    public static let defaultMaxPacketBytes = 1190

    /// Zero-allocation RFC 7845 multistream packet validator (`INV-6`, `INV-7`).
    public static func validatePacket(_ packet: UnsafeRawBufferPointer, streams: Int, expectedSamples: Int) -> Bool {
        guard !packet.isEmpty, let base = packet.baseAddress, streams > 0, streams <= 255 else { return false }
        return gopus_ms_validate_packet(
            base.assumingMemoryBound(to: UInt8.self),
            packet.count,
            Int32(streams),
            expectedSamples
        ) != 0
    }
}

/// Dedicated single-owner 48 kHz RFC 7845 Multistream CELT encoder (`rust/opus`,
/// `RESTRICTED_LOWDELAY`, 2.5 ms lookahead) with zero steady-state heap allocations (`INV-7`).
/// Serial-queue-confined (§8.8).
public final class RustOpusMultistreamEncoder: @unchecked Sendable {
    public let layout: RustOpusMultistreamLayout
    public let framesPerPacket: Int
    public let maxPacketBytes: Int
    private let raw: OpaquePointer

    public init?(
        layout: RustOpusMultistreamLayout,
        bitrate: UInt32,
        bandwidth: RustOpusBandwidth = .fullband,
        vbr: Bool = true,
        constrainedVBR: Bool = true,
        complexity: UInt32 = 10,
        framesPerPacket: Int = 480,
        maxPacketBytes: Int = RustOpusMultistream.defaultMaxPacketBytes
    ) {
        guard layout.mapping.count == layout.channels,
              framesPerPacket == 120 || framesPerPacket == 240 || framesPerPacket == 480 || framesPerPacket == 960,
              let ptr = layout.mapping.withUnsafeBufferPointer({ mapBuf -> OpaquePointer? in
                  guard let base = mapBuf.baseAddress else { return nil }
                  return gopus_ms_encoder_new(
                      Int32(layout.channels),
                      Int32(layout.streams),
                      Int32(layout.coupledStreams),
                      base,
                      Int32(layout.lfeStream ?? -1)
                  )
              }) else {
            return nil
        }
        guard gopus_ms_encoder_set_bitrate(ptr, bitrate) != 0,
              gopus_ms_encoder_set_bandwidth(ptr, bandwidth.rawValue) != 0,
              gopus_ms_encoder_set_vbr(ptr, vbr ? 1 : 0, constrainedVBR ? 1 : 0) != 0,
              gopus_ms_encoder_set_complexity(ptr, complexity) != 0 else {
            gopus_ms_encoder_free(ptr)
            return nil
        }
        self.layout = layout
        self.framesPerPacket = framesPerPacket
        self.maxPacketBytes = maxPacketBytes
        self.raw = ptr
    }

    deinit {
        gopus_ms_encoder_free(raw)
    }

    public var lookahead: Int {
        gopus_ms_encoder_lookahead(raw)
    }

    public var finalRange: UInt32 {
        gopus_ms_encoder_final_range(raw)
    }

    public func reset() {
        gopus_ms_encoder_reset(raw)
    }

    @discardableResult
    public func setBitrate(_ bitrateBPS: UInt32) -> Bool {
        gopus_ms_encoder_set_bitrate(raw, bitrateBPS) != 0
    }

    @discardableResult
    public func setBandwidth(_ bandwidth: RustOpusBandwidth) -> Bool {
        gopus_ms_encoder_set_bandwidth(raw, bandwidth.rawValue) != 0
    }

    @discardableResult
    public func setVBR(_ enabled: Bool, constrained: Bool = true) -> Bool {
        gopus_ms_encoder_set_vbr(raw, enabled ? 1 : 0, constrained ? 1 : 0) != 0
    }

    @discardableResult
    public func setComplexity(_ complexity: UInt32) -> Bool {
        gopus_ms_encoder_set_complexity(raw, complexity) != 0
    }

    @discardableResult
    public func setPacketLossPercentage(_ percent: UInt32) -> Bool {
        gopus_ms_encoder_set_packet_loss_perc(raw, percent) != 0
    }

    public func encode(
        _ pcm: UnsafeBufferPointer<Float>,
        frameSamples: Int,
        into packet: UnsafeMutableRawBufferPointer
    ) -> Int {
        guard frameSamples > 0,
              pcm.count >= frameSamples * layout.channels,
              let pcmBase = pcm.baseAddress,
              let dstBase = packet.baseAddress,
              packet.count >= 3 else { return 0 }
        return gopus_ms_encode_float(
            raw,
            pcmBase,
            frameSamples,
            dstBase.assumingMemoryBound(to: UInt8.self),
            packet.count
        )
    }
}

extension RustOpusMultistreamEncoder: AudioPacketEncoder {
    func encode(_ pcm: UnsafeBufferPointer<Float>, into packet: UnsafeMutableRawBufferPointer) -> Int {
        guard pcm.count == framesPerPacket * layout.channels,
              packet.count >= 3 else { return 0 }
        let limit = min(packet.count, maxPacketBytes)
        return encode(pcm, frameSamples: framesPerPacket, into: UnsafeMutableRawBufferPointer(rebasing: packet[..<limit]))
    }
}

/// Dedicated single-owner 48 kHz RFC 7845 Multistream Opus decoder (full SILK + Hybrid +
/// CELT + PLC per substream) with zero steady-state heap allocations (`INV-7`).
/// Serial-queue-confined (§8.8).
public final class RustOpusMultistreamDecoder: @unchecked Sendable {
    public let layout: RustOpusMultistreamLayout
    public let framesPerPacket: Int
    public let maxPacketBytes: Int
    private let raw: OpaquePointer
    private var hasDecoded = false

    public init?(
        layout: RustOpusMultistreamLayout,
        framesPerPacket: Int = 480,
        maxPacketBytes: Int = RustOpusMultistream.defaultMaxPacketBytes
    ) {
        guard layout.mapping.count == layout.channels,
              framesPerPacket >= 120, framesPerPacket.isMultiple(of: 120), framesPerPacket <= 5760,
              let ptr = layout.mapping.withUnsafeBufferPointer({ mapBuf -> OpaquePointer? in
                  guard let base = mapBuf.baseAddress else { return nil }
                  return gopus_ms_decoder_new(
                      Int32(layout.channels),
                      Int32(layout.streams),
                      Int32(layout.coupledStreams),
                      base
                  )
              }) else {
            return nil
        }
        self.layout = layout
        self.framesPerPacket = framesPerPacket
        self.maxPacketBytes = maxPacketBytes
        self.raw = ptr
    }

    deinit {
        gopus_ms_decoder_free(raw)
    }

    public var finalRange: UInt32 {
        gopus_ms_decoder_final_range(raw)
    }

    public func reset() {
        gopus_ms_decoder_reset(raw)
        hasDecoded = false
    }

    public func decode(
        _ packet: UnsafeRawBufferPointer?,
        into pcm: UnsafeMutableBufferPointer<Float>,
        frameSamples: Int
    ) -> Int {
        guard frameSamples > 0,
              pcm.count >= frameSamples * layout.channels,
              let outBase = pcm.baseAddress else { return 0 }
        if let packet {
            guard !packet.isEmpty, let srcBase = packet.baseAddress else { return 0 }
            let decoded = gopus_ms_decode_float(
                raw,
                srcBase.assumingMemoryBound(to: UInt8.self),
                packet.count,
                outBase,
                frameSamples
            )
            if decoded > 0 {
                hasDecoded = true
            }
            return decoded
        }
        return gopus_ms_decode_float(raw, nil, 0, outBase, frameSamples)
    }
}

extension RustOpusMultistreamDecoder: AudioPacketDecoder {
    func decode(_ packet: UnsafeRawBufferPointer?, into pcm: UnsafeMutableBufferPointer<Float>) -> Bool {
        guard pcm.count == framesPerPacket * layout.channels else { return false }
        if let packet {
            guard packet.count <= maxPacketBytes,
                  RustOpusMultistream.validatePacket(packet, streams: layout.streams, expectedSamples: framesPerPacket) else {
                return false
            }
        } else if !hasDecoded {
            return false
        }
        guard decode(packet, into: pcm, frameSamples: framesPerPacket) == framesPerPacket else {
            reset()
            return false
        }
        return true
    }
}
