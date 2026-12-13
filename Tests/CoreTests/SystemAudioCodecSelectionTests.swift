import Foundation
import GlassActWire
import Testing
@testable import GlassActCore

/// A test-only codec with a different packet shape and cadence. Its two
/// bytes can't pass Opus validation, and its lookahead is zero.
@Suite struct SystemAudioCodecSelectionTests {
    private final class Alternate: AudioPacketEncoder, AudioPacketDecoder {
        func reset() {}

        func encode(_ pcm: UnsafeBufferPointer<Float>, into packet: UnsafeMutableRawBufferPointer) -> Int {
            guard pcm.count == 2048, packet.count == 2 else { return 0 }
            packet[0] = 0xAB
            packet[1] = pcm[0] < 0 ? 0 : 1
            return 2
        }

        func decode(_ packet: UnsafeRawBufferPointer?, into pcm: UnsafeMutableBufferPointer<Float>) -> Bool {
            guard pcm.count == 2048 else { return false }
            pcm.update(repeating: packet.map { $0[1] == 0 ? -0.5 : 0.5 } ?? 0)
            return true
        }
    }

    private static let alternate = SystemAudioCodec(
        id: 0x7e, capability: 1 << 17,
        frames: 1024, maxPacketBytes: 2, trailingPackets: 0,
        validate: { $0.count == 2 && $0[0] == 0xAB && $0[1] <= 1 },
        makeEncoder: { Alternate() }, makeDecoder: { Alternate() }
    )

    @Test func selectionControlsCaptureValidationConcealmentAndTiming() throws {
        let codec = Self.alternate
        let encoder = try #require(SystemAudioEncoder(codec: codec))
        let playout = try #require(SystemAudioPlayout(codec: codec))
        var packets: [[UInt8]] = []
        var starts: [Bool] = []
        for value: Float in [0.5, -0.5, 0, 0.5] {
            let samples = [Float](repeating: value, count: codec.samples)
            samples.withUnsafeBufferPointer { input in
                encoder.push(input) { bytes, start in
                    packets.append(Array(bytes))
                    starts.append(start)
                }
            }
        }
        #expect(starts == [true, false, true])
        try #require(packets == [[0xAB, 1], [0xAB, 0], [0xAB, 1]])
        #expect(!packets[0].withUnsafeBytes { SystemAudioCodec.opus.accepts($0) })

        // Neither Opus nor oversized alternate packets can claim a slot.
        for invalid: [UInt8] in [[0xf4, 1], [0xAB, 1, 0], [0xAB, 2], []] {
            let accepted = invalid.withUnsafeBytes { playout.insert($0, index: 0, nowUS: 0) }
            #expect(!accepted)
        }
        #expect(playout.deadlineUS == nil)
        for (i, index) in [UInt32(0), 2].enumerated() {
            let accepted = packets[i].withUnsafeBytes { playout.insert($0, index: index, nowUS: 0) }
            #expect(accepted)
        }
        var pcm = [Float](repeating: .nan, count: codec.samples)
        for (i, expected) in [Float(0.5), 0, -0.5].enumerated() {
            let due = 20_000 + UInt64(i) * 1024 * 1_000_000 / 48_000
            #expect(playout.deadlineUS == due)
            let block = pcm.withUnsafeMutableBufferPointer { playout.read(nowUS: due, into: $0) }
            #expect(block?.concealed == (i == 1))
            #expect(pcm.allSatisfy { $0 == expected })
        }
        // Three packets span exactly 64 ms, even though each is 21⅓ ms.
        #expect(playout.deadlineUS == 84_000)
    }

    @Test func livePreferenceCannotEnableAnUnnegotiatedCodec() {
        let choices = [Self.alternate, SystemAudioCodec.opus]
        let both = Self.alternate.capability | WireCaps.audioOpus
        func choose(_ allowed: UInt32, _ id: UInt8?) -> UInt8? {
            SystemAudioCodec.select(from: choices, allowed: allowed, preferred: id)?.id
        }
        #expect(choose(0, AudioCodec.opus) == nil)
        #expect(choose(both, nil) == Self.alternate.id)
        #expect(choose(both, AudioCodec.opus) == AudioCodec.opus)
        #expect(choose(WireCaps.audioOpus, Self.alternate.id) == AudioCodec.opus)
        #expect(choose(Self.alternate.capability, AudioCodec.opus) == Self.alternate.id)
    }

    @Test func lostSwitchPacketLateOldCodecAndGenerationWrap() throws {
        let alternate = Self.alternate
        let receiver = SystemAudioReceiver(codecs: [.opus, alternate])
        let both = WireCaps.audioOpus | alternate.capability
        #expect(receiver.capabilities == both)
        func submit(_ generation: UInt16, _ id: UInt8, _ payload: [UInt8], allowed: UInt32? = nil,
                    sequence: UInt32 = 1) throws -> Bool {
            let header = AudioDatagram(sequence: sequence, generation: generation, codec: id)
            let data = try #require(payload.withUnsafeBytes { header.encode($0) })
            let parsed = try #require(data.withUnsafeBytes { AudioDatagram.parse($0) })
            return receiver.insert(parsed, data: data, allowed: allowed ?? both, nowUS: 0)
        }
        let opus: [UInt8] = [0xf4, 1]
        let alt: [UInt8] = [0xab, 1]
        #expect(try submit(.max, AudioCodec.opus, opus))
        let old = try #require(receiver.playout)
        #expect(try !submit(.max, alternate.id, alt, sequence: 2))
        #expect(try !submit(0, alternate.id, alt, allowed: WireCaps.audioOpus))
        #expect(try !submit(0, alternate.id, opus))
        #expect(try !submit(0, 0x7f, alt))
        #expect(try !submit(0x7fff, alternate.id, alt))
        #expect(old.deadlineUS == 20_000)

        // Sequence 0 of generation 0 was lost. The next packet is enough.
        #expect(try submit(0, alternate.id, alt))
        #expect(old.deadlineUS == nil)
        #expect(receiver.codec?.id == alternate.id)
        #expect(try !submit(.max, AudioCodec.opus, opus, sequence: 3))
        #expect(try !submit(0, AudioCodec.opus, opus, sequence: 2))
        var pcm = [Float](repeating: 0, count: alternate.samples)
        let block = pcm.withUnsafeMutableBufferPointer { receiver.playout?.read(nowUS: 20_000, into: $0) }
        #expect(block?.index == 1)
        #expect(pcm.allSatisfy { $0 == 0.5 })
        receiver.reset()
        #expect(try !submit(0, alternate.id, alt, sequence: 2))
        #expect(try submit(1, AudioCodec.opus, opus))
        #expect(receiver.codec?.id == AudioCodec.opus)
    }

    @Test func packetizerStartsNewGenerationsOnCodecChangeAndRestart() throws {
        var sender = SystemAudioPacketizer()
        func emit(_ codec: SystemAudioCodec, first: Bool = false) throws -> AudioDatagram {
            let data = try #require([UInt8(1)].withUnsafeBytes { sender.packet($0, codec: codec, first: first) })
            return try #require(data.withUnsafeBytes { AudioDatagram.parse($0) })
        }
        #expect(try emit(.opus, first: true) == AudioDatagram(sequence: 0, generation: 1, codec: 1))
        #expect(try emit(.opus) == AudioDatagram(sequence: 1, generation: 1, codec: 1))
        #expect(try emit(Self.alternate) == AudioDatagram(sequence: 0, generation: 2, codec: Self.alternate.id))
        #expect(try emit(.opus) == AudioDatagram(sequence: 0, generation: 3, codec: 1))
        #expect(try emit(.opus, first: true) == AudioDatagram(sequence: 0, generation: 4, codec: 1))
    }

    @Test func unavailableCodecNeverFallsBackImplicitly() {
        let unavailable = SystemAudioCodec(
            id: 0x7f, capability: 1 << 18,
            frames: 480, maxPacketBytes: 32, trailingPackets: 0,
            validate: { _ in false }, makeEncoder: { nil }, makeDecoder: { nil }
        )
        #expect(SystemAudioEncoder(codec: unavailable) == nil)
        #expect(SystemAudioPlayout(codec: unavailable) == nil)
    }
}
