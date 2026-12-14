package import Foundation

extension WireCaps {
    /// §3.8. Permission to stream system output and the available codecs
    /// are independent. A codec bit alone never enables capture.
    public static let systemAudio: UInt32 = 1 << 15
    public static let audioOpus: UInt32 = 1 << 16
    /// Opus Multistream 5.1 surround (RFC 7845 Mapping Family 1: 4 streams,
    /// 2 coupled, 48 kHz, 10 ms / 480 frames, codec ID 2).
    public static let audioOpus51: UInt32 = 1 << 20
    /// Opus Multistream 7.1 surround (RFC 7845 Mapping Family 1: 5 streams,
    /// 3 coupled, 48 kHz, 10 ms / 480 frames, codec ID 3).
    public static let audioOpus71: UInt32 = 1 << 21
    public static let audioSurroundCodecs: UInt32 = audioOpus51 | audioOpus71
    public static let audioCodecs: UInt32 = audioOpus | audioOpus51 | audioOpus71

    package static func commonAudio(_ local: UInt32, _ peer: UInt32) -> UInt32 {
        let common = local & peer
        let codecs = common & audioCodecs
        return common & systemAudio != 0 && codecs != 0 ? systemAudio | codecs : 0
    }
}

public enum AudioCodec {
    public static let opus: UInt8 = 1
    public static let opus51: UInt8 = 2
    public static let opus71: UInt8 = 3
}

/// Viewer audio channel layout preference (§3.8). Raw integer values match persisted
/// `ConnectionSettings` and `UserDefaults` storage. Stereo is the default so surround
/// bandwidth is strictly opt-in.
public enum AudioChannelLayout: Int, CaseIterable, Identifiable, Equatable, Hashable, Sendable {
    /// 2.0 Stereo (`AudioCodec.opus`, ~96 kbps VBR). Default.
    case stereo = 0
    /// 5.1 Surround (`AudioCodec.opus51`, ~256 kbps VBR) when the Host supports it; falls back to Stereo.
    case surround51 = 1
    /// 7.1 Surround (`AudioCodec.opus71`, ~384 kbps VBR) when the Host supports it; falls back to 5.1 → Stereo.
    case surround71 = 2

    public var id: Int { rawValue }

    public var title: String {
        switch self {
        case .stereo: "Stereo"
        case .surround51: "5.1 Surround"
        case .surround71: "7.1 Surround"
        }
    }

    public var shortBadge: String? {
        switch self {
        case .stereo: nil
        case .surround51: "5.1"
        case .surround71: "7.1"
        }
    }

    public var channels: Int {
        switch self {
        case .stereo: 2
        case .surround51: 6
        case .surround71: 8
        }
    }

    public var codecID: UInt8 {
        switch self {
        case .stereo: AudioCodec.opus
        case .surround51: AudioCodec.opus51
        case .surround71: AudioCodec.opus71
        }
    }

    /// Codec capability bits the Viewer advertises in `HELLO_OK.caps` for this preference.
    public var allowedCapabilities: UInt32 {
        switch self {
        case .stereo: WireCaps.audioOpus
        case .surround51: WireCaps.audioOpus | WireCaps.audioOpus51
        case .surround71: WireCaps.audioOpus | WireCaps.audioOpus51 | WireCaps.audioOpus71
        }
    }

    public static func from(codecID: UInt8) -> Self? {
        switch codecID {
        case AudioCodec.opus: .stereo
        case AudioCodec.opus51: .surround51
        case AudioCodec.opus71: .surround71
        default: nil
        }
    }

    public static func highestSupported(in caps: UInt32) -> Self? {
        if caps & WireCaps.audioOpus71 != 0 { return .surround71 }
        if caps & WireCaps.audioOpus51 != 0 { return .surround51 }
        if caps & WireCaps.audioOpus != 0 { return .stereo }
        return nil
    }
}

/// §3.3. One independently identified audio packet per QUIC datagram.
/// A zero in the tile count position prevents even a legacy tile reader
/// (which ignores reserved flags) from treating the sequence as a batch.
package struct AudioDatagram: Equatable, Sendable {
    package static let headerSize = 10
    package static let maximumSize = 1200
    private static let marker = WireVersion.current << 4 | 1
    package let sequence: UInt32
    package let generation: UInt16
    package let codec: UInt8

    package init(sequence: UInt32, generation: UInt16, codec: UInt8) {
        self.sequence = sequence
        self.generation = generation
        self.codec = codec
    }

    package static func parse(_ bytes: UnsafeRawBufferPointer) -> Self? {
        var reader = unsafe ByteReader(bytes)
        guard reader.remaining <= maximumSize, reader.readU8() == marker,
              let sequence = reader.readU32(), let generation = reader.readU16(),
              reader.readU16() == 0, let codec = reader.readU8(), codec != 0,
              reader.remaining > 0 else { return nil }
        return Self(sequence: sequence, generation: generation, codec: codec)
    }

    package func encode(_ payload: UnsafeRawBufferPointer) -> Data? {
        let count = payload.count
        guard codec != 0, count > 0, count <= Self.maximumSize - Self.headerSize else { return nil }
        var data = Data(count: Self.headerSize + count)
        unsafe data.withUnsafeMutableBytes { (bytes: UnsafeMutableRawBufferPointer) in
            unsafe bytes[0] = Self.marker
            unsafe bytes.storeBytes(of: sequence.littleEndian, toByteOffset: 1, as: UInt32.self)
            unsafe bytes.storeBytes(of: generation.littleEndian, toByteOffset: 5, as: UInt16.self)
            unsafe bytes.storeBytes(of: UInt16(0), toByteOffset: 7, as: UInt16.self)
            unsafe bytes[9] = codec
            unsafe UnsafeMutableRawBufferPointer(rebasing: bytes[Self.headerSize...]).copyMemory(from: payload)
        }
        return data
    }
}
