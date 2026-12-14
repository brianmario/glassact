import Foundation
import GlassActWire
import Testing

extension WireCompatTests {
    @Test func systemAudioDatagram() throws {
        #expect(WireCaps.systemAudio == 1 << 15)
        #expect(WireCaps.audioOpus == 1 << 16)
        #expect(WireCaps.audioOpus51 == 1 << 20)
        #expect(WireCaps.audioOpus71 == 1 << 21)
        #expect(AudioCodec.opus == 1)
        #expect(AudioCodec.opus51 == 2)
        #expect(AudioCodec.opus71 == 3)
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
        for codecID in [AudioCodec.opus51, AudioCodec.opus71] {
            let msHeader = AudioDatagram(sequence: 7, generation: 2, codec: codecID)
            let msBytes = try #require(payload.withUnsafeBytes { msHeader.encode($0) })
            #expect(msBytes[9] == codecID)
            #expect(msBytes.withUnsafeBytes { AudioDatagram.parse($0) } == msHeader)
        }
    }

    @Test func audioChannelLayoutCapsNegotiation() {
        #expect(AudioChannelLayout.stereo.allowedCapabilities == WireCaps.audioOpus)
        #expect(AudioChannelLayout.surround51.allowedCapabilities == (WireCaps.audioOpus | WireCaps.audioOpus51))
        #expect(AudioChannelLayout.surround71.allowedCapabilities == (WireCaps.audioOpus | WireCaps.audioOpus51 | WireCaps.audioOpus71))

        let hostFull = WireCaps.systemAudio | WireCaps.audioCodecs
        let viewerStereo = WireCaps.systemAudio | AudioChannelLayout.stereo.allowedCapabilities
        let viewer51 = WireCaps.systemAudio | AudioChannelLayout.surround51.allowedCapabilities
        let viewer71 = WireCaps.systemAudio | AudioChannelLayout.surround71.allowedCapabilities
        let legacyHost = WireCaps.systemAudio | WireCaps.audioOpus

        #expect(AudioChannelLayout.highestSupported(in: WireCaps.commonAudio(hostFull, viewerStereo)) == .stereo)
        #expect(AudioChannelLayout.highestSupported(in: WireCaps.commonAudio(hostFull, viewer51)) == .surround51)
        #expect(AudioChannelLayout.highestSupported(in: WireCaps.commonAudio(hostFull, viewer71)) == .surround71)
        #expect(AudioChannelLayout.highestSupported(in: WireCaps.commonAudio(legacyHost, viewer71)) == .stereo)
        // Codec bits alone without systemAudio never enable audio.
        #expect(WireCaps.commonAudio(WireCaps.audioCodecs, viewer71) == 0)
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
