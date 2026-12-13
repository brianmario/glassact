import Foundation
import GlassActTestSupport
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
        push(Array(stereo.prefix(622)))
        #expect(blocks.isEmpty)
        push(Array(stereo.dropFirst(622)) + stereo)
        #expect(blocks == [true, false])
        push(quiet)
        #expect(blocks == [true, false, false]) // flush the lookahead once
        push(quiet)
        push(stereo)
        #expect(blocks == [true, false, false, true])
        push(Array(stereo.prefix(958)))
        encoder.reset() // no samples from the previous capture survive
        push(quiet)
        #expect(blocks.count == 4)
        push(stereo)
        #expect(blocks.last == true && blocks.count == 5)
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
}
