import Foundation
import GlassActTestSupport
import GlassActWire
import Testing
@testable import GlassActCore

@Suite struct SystemAudioCodecTests {
    // Two distinct tones with integral cycles in 10 ms. Correlation at
    // either phase catches a channel swap, downmix or stale output.
    private func tone(_ hz: Double, frames: Int = SystemAudioCodec.opus.frames) -> [Float] {
        (0..<frames).map { 0.4 * Float(sin(2 * .pi * hz * Double($0) / 48_000)) }
    }

    private func amplitude(_ samples: [Float], _ channel: Int, at hz: Double) -> Double {
        var real = 0.0
        var imaginary = 0.0
        for i in 0..<SystemAudioCodec.opus.frames {
            let angle = 2 * .pi * hz * Double(i) / 48_000
            let sample = Double(samples[i * 2 + channel])
            real += sample * cos(angle)
            imaginary += sample * sin(angle)
        }
        return 2 * hypot(real, imaginary) / Double(SystemAudioCodec.opus.frames)
    }

    @Test func roundTripStereoAndConcealMissingPackets() throws {
        let encoder = try #require(SystemAudioEncoder(codec: .opus))
        let decoder = try #require(SystemAudioCodec.opus.makeDecoder())
        let left = tone(500)
        let right = tone(900)
        var pcm = [Float](repeating: .nan, count: SystemAudioCodec.opus.samples)
        var packets = 0
        for i in 0..<30 {
            left.withUnsafeBufferPointer { l in
                right.withUnsafeBufferPointer { r in
                    encoder.push(l, right: r) { bytes, first in
                        #expect(first == (i == 0))
                        #expect(SystemAudioCodec.opus.accepts(bytes))
                        packets += 1
                        let lost = (10...12).contains(i)
                        pcm.withUnsafeMutableBufferPointer { output in
                            output.update(repeating: .nan)
                            let ok = decoder.decode(lost ? nil : bytes, into: output)
                            #expect(ok)
                        }
                        #expect(pcm.allSatisfy { $0.isFinite })
                        if i == 10 { #expect(pcm.contains { abs($0) > 0.02 }) }
                        if i == 9 || i == 29 {
                            #expect(amplitude(pcm, 0, at: 500) > 0.25)
                            #expect(amplitude(pcm, 0, at: 900) < 0.10)
                            #expect(amplitude(pcm, 1, at: 900) > 0.25)
                            #expect(amplitude(pcm, 1, at: 500) < 0.10)
                        }
                    }
                }
            }
        }
        #expect(packets == 30)
    }

    @Test func INV_10_silenceAndPartialCaptureSlices() throws {
        let encoder = try #require(SystemAudioEncoder(codec: .opus))
        let decoder = try #require(SystemAudioCodec.opus.makeDecoder())
        var blocks: [Bool] = []
        var pcm = [Float](repeating: 0, count: SystemAudioCodec.opus.samples)
        func push(_ values: [Float]) {
            values.withUnsafeBufferPointer { samples in
                encoder.push(samples) { packet, first in
                    if first { decoder.reset() }
                    let ok = pcm.withUnsafeMutableBufferPointer { decoder.decode(packet, into: $0) }
                    #expect(ok)
                    blocks.append(first)
                }
            }
        }

        let quiet = [Float](repeating: 0, count: 48_000 * 2)
        push(quiet)
        push([Float](repeating: 0.000001, count: 960))
        push([Float](repeating: .nan, count: 960))
        #expect(blocks.isEmpty)

        let stereo = tone(500).flatMap { [$0, $0] }
        let hangover = SystemAudioCodec.opus.trailingPackets
        push(Array(stereo.prefix(622)))
        #expect(blocks.isEmpty)
        push(Array(stereo.dropFirst(622)) + stereo)
        #expect(blocks == [true, false])
        push(quiet)
        // Hold through the hangover window (draining lookahead), then emit zero idle packets.
        #expect(blocks == [true, false] + [Bool](repeating: false, count: hangover))
        push(quiet)
        #expect(blocks.count == 2 + hangover)
        push(stereo)
        #expect(blocks.count == 3 + hangover && blocks.last == true)
        push(Array(stereo.prefix(958)))
        encoder.reset() // no samples from the previous capture survive
        push(quiet)
        #expect(blocks.count == 3 + hangover)
        push(stereo)
        #expect(blocks.last == true && blocks.count == 4 + hangover)
    }

    @Test func shortPauseStaysContinuousAndHangoverShrinksToIdle() throws {
        let encoder = try #require(SystemAudioEncoder(codec: .opus))
        let decoder = try #require(SystemAudioCodec.opus.makeDecoder())
        let left = tone(500)
        let right = tone(900)
        let stereo = zip(left, right).flatMap { [$0, $1] }
        let quietBlock = [Float](repeating: 0, count: SystemAudioCodec.opus.samples)
        var pcm = [Float](repeating: 0, count: SystemAudioCodec.opus.samples)
        var starts: [Bool] = []
        var sizes: [Int] = []
        func push(_ samples: [Float]) {
            samples.withUnsafeBufferPointer { input in
                encoder.push(input) { packet, first in
                    if first { decoder.reset() }
                    let ok = pcm.withUnsafeMutableBufferPointer { decoder.decode(packet, into: $0) }
                    #expect(ok)
                    starts.append(first)
                    sizes.append(packet.count)
                }
            }
        }

        // 30 ms tone -> 150 ms pause (< 200 ms hangover) -> 50 ms tone: single continuous run.
        for _ in 0..<3 { push(stereo) }
        for _ in 0..<15 { push(quietBlock) }
        for _ in 0..<5 { push(stereo) }
        #expect(starts == [true] + [Bool](repeating: false, count: 22))
        #expect(amplitude(pcm, 0, at: 500) > 0.25)
        #expect(amplitude(pcm, 1, at: 900) > 0.25)

        // 1 s of silence drains exactly the 200 ms hangover (shrinking to 3-byte frames), then idles.
        sizes.removeAll()
        starts.removeAll()
        for _ in 0..<100 { push(quietBlock) }
        #expect(starts == [Bool](repeating: false, count: SystemAudioCodec.opus.trailingPackets))
        #expect((sizes.last ?? 999) <= 8)

        // Sound after sustained silence starts a fresh generation.
        push(stereo)
        #expect(starts.last == true)
    }

    @Test func ditherStaysSilentAndHysteresisHoldsQuietTail() throws {
        let encoder = try #require(SystemAudioEncoder(codec: .opus))
        var starts: [Bool] = []
        func push(_ block: [Float]) {
            block.withUnsafeBufferPointer { input in
                encoder.push(input) { _, first in starts.append(first) }
            }
        }
        // 16-bit TPDF dither (~-84 dBFS) and noise inside the hysteresis band (-75 dBFS) must not wake idle capture.
        let dither = (0..<SystemAudioCodec.opus.samples).map { i -> Float in
            let sign: Float = i.isMultiple(of: 2) ? 1 : -1
            return sign * (2.0 / 32_768.0)
        }
        let quietTail = [Float](repeating: 1.5 / 8_192.0, count: SystemAudioCodec.opus.samples)
        let wake = [Float](repeating: 0.001, count: SystemAudioCodec.opus.samples)
        for _ in 0..<10 { push(dither) }
        for _ in 0..<10 { push(quietTail) }
        #expect(starts.isEmpty)

        // Once woken above wakeThreshold, signal in the hysteresis band stays active past the hangover window.
        push(wake)
        for _ in 0..<30 { push(quietTail) }
        #expect(starts == [true] + [Bool](repeating: false, count: 30))

        // Dropping back to 16-bit dither (below holdThreshold) drains hangover, then stops sending.
        starts.removeAll()
        for _ in 0..<100 { push(dither) }
        #expect(starts == [Bool](repeating: false, count: SystemAudioCodec.opus.trailingPackets))
    }

    @Test func INV_6_mutatedOpusIsBounded() throws {
        let decoder = try #require(SystemAudioCodec.opus.makeDecoder())
        var rng = SplitMix64(seed: 0x0a0d10)
        var scratch = [Float](repeating: 42, count: SystemAudioCodec.opus.samples + 2)
        for i in 0..<512 {
            var packet = rng.bytes(Int(rng.next() % 1_300))
            // Exercise the system decoder too, beyond the framing checks.
            if i.isMultiple(of: 2), !packet.isEmpty { packet[0] = 0xf4 }
            let decoded = scratch.withUnsafeMutableBufferPointer { buf in
                let samples = UnsafeMutableBufferPointer(rebasing: buf[1..<(buf.count - 1)])
                samples.update(repeating: .nan)
                return packet.withUnsafeBytes { decoder.decode($0, into: samples) }
            }
            #expect(scratch.first == 42 && scratch.last == 42)
            if decoded { #expect(scratch.allSatisfy { $0.isFinite }) }
        }
    }

    @Test func rejectsWrongDurationsAndInvalidBuffers() throws {
        let decoder = try #require(SystemAudioCodec.opus.makeDecoder())
        var output = [Float](repeating: 42, count: SystemAudioCodec.opus.samples)
        let invalid: [[UInt8]] = [[], [0xf4], [0xfc, 0], [0xf5, 1, 1], [0xf7, 0],
                                  [UInt8](repeating: 0xf4, count: 1277)]
        output.withUnsafeMutableBufferPointer { pcm in
            #expect(!decoder.decode(nil, into: pcm))
            for bytes in invalid {
                let accepted = bytes.withUnsafeBytes { decoder.decode($0, into: pcm) }
                #expect(!accepted)
            }
        }
        #expect(output.allSatisfy { $0 == 42 })
    }

    @Test func surround51And71EncoderSilenceGateAndLiveStepDown() throws {
        // LFE-only signal wakes 5.1/7.1 silence gate, and all-channel silence drops to 0 idle packets (INV-10).
        for codec in [SystemAudioCodec.opus51, SystemAudioCodec.opus71] {
            let encoder = try #require(SystemAudioEncoder(codec: codec))
            let decoder = try #require(codec.makeDecoder())
            var starts: [Bool] = []
            var decoded = [Float](repeating: 0, count: codec.samples)
            let quiet = [Float](repeating: 0, count: codec.samples)
            for _ in 0..<5 {
                quiet.withUnsafeBufferPointer { inp in
                    encoder.pushInterleaved(inp) { _, first in starts.append(first) }
                }
            }
            #expect(starts.isEmpty)

            // Feed planar signal on LFE channel (index 3 in MPEG_5_1_A / MPEG_7_1_C) only.
            let zeros = [Float](repeating: 0, count: codec.frames)
            let lfeTone = tone(100)
            var planes = Array(repeating: zeros, count: codec.channels)
            planes[3] = lfeTone
            func pushPlanes() {
                var ptrs: [UnsafeBufferPointer<Float>] = []
                func recurse(_ idx: Int) {
                    if idx == planes.count {
                        ptrs.withUnsafeBufferPointer { buf in
                            encoder.pushPlanar(buf) { pkt, first in
                                #expect(codec.accepts(pkt))
                                let ok = decoded.withUnsafeMutableBufferPointer { decoder.decode(pkt, into: $0) }
                                #expect(ok)
                                starts.append(first)
                            }
                        }
                        return
                    }
                    planes[idx].withUnsafeBufferPointer { ptr in
                        ptrs.append(ptr)
                        recurse(idx + 1)
                        ptrs.removeLast()
                    }
                }
                recurse(0)
            }
            for _ in 0..<5 { pushPlanes() }
            #expect(starts == [true, false, false, false, false])

            // Drain hangover then verify zero idle packets.
            starts.removeAll()
            for _ in 0..<100 {
                quiet.withUnsafeBufferPointer { inp in
                    encoder.pushInterleaved(inp) { _, first in starts.append(first) }
                }
            }
            #expect(starts.count == codec.trailingPackets)
        }

        // Receiver switches cleanly 7.1 -> 5.1 -> 2.0 across generations without reconnecting.
        let receiver = SystemAudioReceiver(codecs: SystemAudioCodec.supported)
        let allowed = WireCaps.audioCodecs
        var sender = SystemAudioPacketizer()
        var time: UInt64 = 0
        for codec in [SystemAudioCodec.opus71, .opus51, .opus] {
            let encoder = try #require(SystemAudioEncoder(codec: codec))
            let block = (0..<codec.samples).map { Float(0.3 * sin(Double($0) / 17.0)) }
            var emitted: Data?
            block.withUnsafeBufferPointer { inp in
                encoder.pushInterleaved(inp) { bytes, first in
                    emitted = sender.packet(bytes, codec: codec, first: first)
                }
            }
            let datagram = try #require(emitted)
            let header = try #require(datagram.withUnsafeBytes { AudioDatagram.parse($0) })
            #expect(receiver.insert(header, data: datagram, allowed: allowed, nowUS: time))
            #expect(receiver.codec?.id == codec.id)
            #expect(receiver.codec?.channels == codec.channels)
            var out = [Float](repeating: 0, count: codec.samples)
            let due = try #require(receiver.playout?.deadlineUS)
            let blockOut = out.withUnsafeMutableBufferPointer { receiver.playout?.read(nowUS: due, into: $0) }
            #expect(blockOut != nil)
            #expect(out.allSatisfy { $0.isFinite })
            time = due + 10_000
        }
    }
}
