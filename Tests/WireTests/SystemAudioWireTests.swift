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

    @Test func extendedAudioDatagramRoundtripsAndRejectsMalformed() throws {
        #expect(WireCaps.audioEnhanced == 1 << 22)
        let header = AudioExtendedDatagram(
            sequence: 0x11223344, generation: 0x5566, codec: AudioCodec.opus51,
            frameDuration: .ms5, captureTimestampUS: 0x0102030405060708
        )
        let payload: [UInt8] = [0xEC, 1, 2, 3, 4, 5]
        let bytes = try #require(payload.withUnsafeBytes { header.encode($0) })
        #expect(bytes.count == AudioExtendedDatagram.headerSize + payload.count)
        #expect(Array(bytes.prefix(20)) == [
            0x42,
            0x44, 0x33, 0x22, 0x11,
            0x66, 0x55,
            0x00, 0x00,
            AudioCodec.opus51,
            AudioDatagramFlags.frame5ms,
            0x00,
            0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01,
        ])
        #expect(bytes.withUnsafeBytes { AudioExtendedDatagram.parse($0) } == header)
        #expect(bytes.withUnsafeBytes { AudioWirePacket.parse($0) } == .extended(header))
        #expect(bytes.withUnsafeBytes { AudioDatagram.parse($0) } == nil)
        let tile = bytes.withUnsafeBytes { raw in
            var reader = ByteReader(raw)
            return DatagramHeader.parse(&reader)
        }
        #expect(tile == nil)

        // Boundary sizes and malformed fields.
        let maxPayload = Data(repeating: 0xAA, count: AudioExtendedDatagram.maxPayloadBytes)
        let maxPacket = try #require(maxPayload.withUnsafeBytes { header.encode($0) })
        #expect(maxPacket.count == 1200)
        #expect(maxPacket.withUnsafeBytes { AudioExtendedDatagram.parse($0) } == header)
        #expect(Data(repeating: 1, count: AudioExtendedDatagram.maxPayloadBytes + 1).withUnsafeBytes { header.encode($0) } == nil)
        #expect(Data().withUnsafeBytes { header.encode($0) } == nil)
        for length in 0...AudioExtendedDatagram.headerSize {
            #expect(maxPacket.prefix(length).withUnsafeBytes { AudioExtendedDatagram.parse($0) } == nil)
        }
        for (offset, byte) in [(0, UInt8(0x41)), (0, 0x43), (7, 1), (8, 2), (9, 0)] {
            var bad = bytes
            bad[offset] = byte
            #expect(bad.withUnsafeBytes { AudioExtendedDatagram.parse($0) } == nil)
        }
    }

    @Test func fecAudioDatagramRoundtripsAndRejectsMalformed() throws {
        let header = AudioFECDatagram(
            baseSequence: 100, generation: 7, codec: AudioCodec.opus71,
            frameDuration: .ms5, groupCount: 2, stride: 2, lengthXOR: 0x0123
        )
        let parity: [UInt8] = [0xDE, 0xAD, 0xBE, 0xEF]
        let bytes = try #require(parity.withUnsafeBytes { header.encode($0) })
        #expect(bytes.count == AudioFECDatagram.headerSize + parity.count)
        #expect(Array(bytes.prefix(16)) == [
            0x43,
            100, 0, 0, 0,
            7, 0,
            0, 0,
            AudioCodec.opus71,
            AudioDatagramFlags.frame5ms,
            2, 2, 0,
            0x23, 0x01,
        ])
        #expect(bytes.withUnsafeBytes { AudioFECDatagram.parse($0) } == header)
        #expect(bytes.withUnsafeBytes { AudioWirePacket.parse($0) } == .fec(header))
        #expect(bytes.withUnsafeBytes { AudioDatagram.parse($0) } == nil)
        let tile = bytes.withUnsafeBytes { raw in
            var reader = ByteReader(raw)
            return DatagramHeader.parse(&reader)
        }
        #expect(tile == nil)

        for (offset, byte) in [(0, UInt8(0x42)), (7, 1), (9, 0), (11, 0), (11, 9), (12, 0), (12, 5)] {
            var bad = bytes
            bad[offset] = byte
            #expect(bad.withUnsafeBytes { AudioFECDatagram.parse($0) } == nil)
        }
    }

    @Test func audioBitratePresetAndEnhancedCapsNegotiation() {
        #expect(AudioBitratePreset.balanced.bitrateBPS(for: .stereo) == 96_000)
        #expect(AudioBitratePreset.balanced.bitrateBPS(for: .surround51) == 256_000)
        #expect(AudioBitratePreset.balanced.bitrateBPS(for: .surround71) == 450_000)
        #expect(AudioBitratePreset.studio.bitrateBPS(for: .stereo) == 256_000)
        #expect(AudioBitratePreset.studio.bitrateBPS(for: .surround51) == 512_000)
        #expect(AudioBitratePreset.studio.bitrateBPS(for: .surround71) == 640_000)
        #expect(AudioBitratePreset.clampBitrate(10_000, channels: 2) == 32_000)
        #expect(AudioBitratePreset.clampBitrate(999_000, channels: 2) == 320_000)
        #expect(AudioBitratePreset.clampBitrate(999_000, channels: 8) == 640_000)

        let host = WireCaps.systemAudio | WireCaps.audioCodecs | WireCaps.audioEnhanced
        let hostRed = host | WireCaps.audioRedundancy
        let viewerNew = WireCaps.systemAudio | WireCaps.audioOpus | WireCaps.audioEnhanced
        let viewerRed = viewerNew | WireCaps.audioRedundancy
        let viewerOld = WireCaps.systemAudio | WireCaps.audioOpus
        #expect(WireCaps.audioRedundancy == 1 << 24)
        #expect(WireCaps.commonAudioEnhanced(host, viewerNew))
        #expect(!WireCaps.commonAudioEnhanced(host, viewerOld))
        #expect(!WireCaps.commonAudioEnhanced(WireCaps.audioEnhanced, viewerNew))
        #expect(WireCaps.commonAudioRedundancy(hostRed, viewerRed))
        #expect(!WireCaps.commonAudioRedundancy(hostRed, viewerNew))
        #expect(!WireCaps.commonAudioRedundancy(host, viewerRed))
        #expect(!WireCaps.commonAudioRedundancy(WireCaps.audioRedundancy, viewerRed))
    }

    @Test func extendedAudioRedundancyRoundtripsAndRejectsMalformed() throws {
        // 1) Single RED block (stereo, 10 ms, offset = 1).
        let red0: [UInt8] = [0xF8, 0x11, 0x22, 0x33, 0x44]
        let primary: [UInt8] = [0xF8, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE]
        let bytes1 = try #require(primary.withUnsafeBytes { pRaw in
            red0.withUnsafeBytes { r0Raw in
                AudioExtendedDatagram.encodeWithRedundancy(
                    sequence: 42, generation: 3, codec: AudioCodec.opus,
                    frameDuration: .ms10, captureTimestampUS: 0x0102030405060708,
                    primary: pRaw, redFirst: (offset: 1, payload: r0Raw),
                    redSecond: nil, redStereoFallback: false
                )
            }
        })
        #expect(bytes1.count == AudioExtendedDatagram.headerSize + 2 + red0.count + primary.count)
        #expect(bytes1[0] == 0x42)
        #expect(bytes1[7] == 0 && bytes1[8] == 0)
        #expect(bytes1[10] == AudioDatagramFlags.hasRedundancy)
        #expect(bytes1[11] == 1)
        let parsed1 = try #require(bytes1.withUnsafeBytes { AudioExtendedDatagram.parse($0) })
        #expect(parsed1.hasRedundancy && !parsed1.isRedStereoFallback && parsed1.redCount == 1)
        let layout1 = try #require(bytes1.withUnsafeBytes { parsed1.parsePayloadLayout($0) })
        #expect(layout1.redCount == 1 && layout1.red0Offset == 1 && layout1.maxRedOffset == 1)
        #expect(Array(bytes1[layout1.red0Start..<(layout1.red0Start + layout1.red0Length)]) == red0)
        #expect(Array(bytes1[layout1.primaryStart..<(layout1.primaryStart + layout1.primaryLength)]) == primary)
        let tile1 = bytes1.withUnsafeBytes { raw -> DatagramHeader? in
            var reader = ByteReader(raw)
            return DatagramHeader.parse(&reader)
        }
        #expect(tile1 == nil)

        // 2) Dual RED blocks (7.1 surround, 5 ms, stereo fallback, offsets 1 & 3).
        let red1: [UInt8] = [0xEC, 0x55, 0x66, 0x77]
        let bytes2 = try #require(primary.withUnsafeBytes { pRaw in
            red0.withUnsafeBytes { r0Raw in
                red1.withUnsafeBytes { r1Raw in
                    AudioExtendedDatagram.encodeWithRedundancy(
                        sequence: 99, generation: 9, codec: AudioCodec.opus71,
                        frameDuration: .ms5, captureTimestampUS: 5_000_000,
                        primary: pRaw,
                        redFirst: (offset: 1, payload: r0Raw),
                        redSecond: (offset: 3, payload: r1Raw),
                        redStereoFallback: true
                    )
                }
            }
        })
        let parsed2 = try #require(bytes2.withUnsafeBytes { AudioExtendedDatagram.parse($0) })
        #expect(parsed2.frameDuration == .ms5 && parsed2.hasRedundancy && parsed2.isRedStereoFallback && parsed2.redCount == 2)
        let layout2 = try #require(bytes2.withUnsafeBytes { parsed2.parsePayloadLayout($0) })
        #expect(layout2.redCount == 2 && layout2.red0Offset == 1 && layout2.red1Offset == 3 && layout2.maxRedOffset == 3)
        #expect(Array(bytes2[layout2.red0Start..<(layout2.red0Start + layout2.red0Length)]) == red0)
        #expect(Array(bytes2[layout2.red1Start..<(layout2.red1Start + layout2.red1Length)]) == red1)
        #expect(Array(bytes2[layout2.primaryStart..<(layout2.primaryStart + layout2.primaryLength)]) == primary)

        // 3) Malformed RED rejection (INV-6).
        for (offset, byte) in [
            (11, UInt8(0)), // hasRedundancy with redCount == 0
            (11, UInt8(3)), // redCount > 2
            (20, UInt8(0)), // red0 offset == 0
            (20, UInt8(9)), // red0 offset > 8
            (21, UInt8(0)), // red0 length == 0
            (21, UInt8(1)), // red0 length < minRedPayloadBytes (2)
            (21, UInt8(red0.count + primary.count)), // leaves 0 primary bytes
            (21, UInt8(255)), // overflows datagram
        ] {
            var bad = bytes1
            bad[offset] = byte
            #expect(bad.withUnsafeBytes { AudioExtendedDatagram.parse($0) } == nil)
        }
        // redStereoFallback set without hasRedundancy must be rejected.
        var badFlag = bytes1
        badFlag[10] = AudioDatagramFlags.redStereoFallback
        #expect(badFlag.withUnsafeBytes { AudioExtendedDatagram.parse($0) } == nil)
        // Truncating inside RED or leaving no primary payload fails.
        for trunc in 0...(AudioExtendedDatagram.headerSize + 2 + red0.count) {
            #expect(bytes1.prefix(trunc).withUnsafeBytes { AudioExtendedDatagram.parse($0) } == nil)
        }
        // Oversized combined datagram (> 1200 B) returns nil cleanly.
        let hugePrimary = [UInt8](repeating: 0xAA, count: AudioExtendedDatagram.maxPayloadBytes - 2)
        let over = hugePrimary.withUnsafeBytes { pRaw in
            red0.withUnsafeBytes { r0Raw in
                AudioExtendedDatagram.encodeWithRedundancy(
                    sequence: 1, generation: 1, codec: AudioCodec.opus71,
                    frameDuration: .ms10, captureTimestampUS: 100,
                    primary: pRaw, redFirst: (offset: 1, payload: r0Raw),
                    redSecond: nil, redStereoFallback: true
                )
            }
        }
        #expect(over == nil)
    }
}
