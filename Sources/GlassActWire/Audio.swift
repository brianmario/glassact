package import Foundation

extension WireCaps {
    /// §3.8. Permission to stream system output and the available codecs
    /// are independent. A codec bit alone never enables capture.
    public static let systemAudio: UInt32 = 1 << 15
    public static let audioOpus: UInt32 = 1 << 16
    public static let audioCodecs: UInt32 = audioOpus

    package static func commonAudio(_ local: UInt32, _ peer: UInt32) -> UInt32 {
        let common = local & peer
        let codecs = common & audioCodecs
        return common & systemAudio != 0 && codecs != 0 ? systemAudio | codecs : 0
    }
}

public enum AudioCodec {
    public static let opus: UInt8 = 1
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
