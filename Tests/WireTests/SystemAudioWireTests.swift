import Foundation
import GlassActWire
import Testing

extension WireCompatTests {
    @Test func systemAudioDatagram() throws {
        #expect(WireCaps.systemAudio == 1 << 15)
        #expect(WireCaps.audioOpus == 1 << 16)
        let header = AudioDatagram(sequence: 0x1234abcd, generation: 0x5678, codec: AudioCodec.opus)
        let payload: [UInt8] = [0xf4, 1, 2, 3, 4, 5, 6, 7]
        let bytes = try #require(payload.withUnsafeBytes { header.encode($0) })
        #expect(Array(bytes) == [0x41, 0xcd, 0xab, 0x34, 0x12, 0x78, 0x56, 0, 0, 1] + payload)
        let slice = (Data([0]) + bytes).dropFirst()
        #expect(slice.withUnsafeBytes { AudioDatagram.parse($0) } == header)
        let tile = bytes.withUnsafeBytes { bytes in
            var reader = ByteReader(bytes)
            return DatagramHeader.parse(&reader)
        }
        #expect(tile == nil)
    }
}

@Suite struct SystemAudioWireTests {
    @Test func rejectsMalformedOrOversizePackets() throws {
        let header = AudioDatagram(sequence: 0, generation: 0, codec: AudioCodec.opus)
        let size = AudioDatagram.maximumSize - AudioDatagram.headerSize
        let packet = try #require(Data(repeating: 1, count: size).withUnsafeBytes { header.encode($0) })
        #expect(packet.count == 1200)
        #expect(packet.withUnsafeBytes { AudioDatagram.parse($0) } == header)
        #expect((packet + Data([1])).withUnsafeBytes { AudioDatagram.parse($0) } == nil)
        for length in 0...AudioDatagram.headerSize {
            #expect(packet.prefix(length).withUnsafeBytes { AudioDatagram.parse($0) } == nil)
        }
        for length in [0, size + 1] {
            #expect(Data(repeating: 1, count: length).withUnsafeBytes { header.encode($0) } == nil)
        }
        for (offset, byte) in [(0, UInt8(0x40)), (0, 0x51), (0, 0x43), (7, 1), (8, 2), (9, 0)] {
            var bad = packet
            bad[offset] = byte
            #expect(bad.withUnsafeBytes { AudioDatagram.parse($0) } == nil)
        }
    }
}
