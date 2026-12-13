import Foundation
import GlassActTestSupport
import Testing
@testable import GlassActCore

@Suite(.serialized) struct RustOpusTests {
    private func stereoTone(leftHz: Double, rightHz: Double, frames: Int = 480, startFrame: Int = 0) -> [Float] {
        var pcm = [Float](repeating: 0, count: frames * 2)
        for i in 0..<frames {
            let t = Double(startFrame + i) / 48_000.0
            pcm[i * 2] = Float(0.4 * sin(2 * .pi * leftHz * t))
            pcm[i * 2 + 1] = Float(0.4 * sin(2 * .pi * rightHz * t))
        }
        return pcm
    }

    private func amplitude(_ samples: [Float], channel: Int, at hz: Double, frames: Int = 480) -> Double {
        var real = 0.0
        var imag = 0.0
        for i in 0..<frames {
            let angle = 2 * .pi * hz * Double(i) / 48_000.0
            let sample = Double(samples[i * 2 + channel])
            real += sample * cos(angle)
            imag += sample * sin(angle)
        }
        return 2 * hypot(real, imag) / Double(frames)
    }

    @Test func rustEncodeDecodeRoundTripWithExactRangeAndPLC() throws {
        let enc = try #require(RustOpusEncoder(channels: 2, bitrate: 96_000, framesPerPacket: 480))
        let dec = try #require(RustOpusDecoder(channels: 2, framesPerPacket: 480))
        #expect(enc.lookahead == 120)

        var packet = [UInt8](repeating: 0, count: SystemAudioCodec.opus.maxPacketBytes)
        var pcmOut = [Float](repeating: 0, count: 480 * 2)

        for i in 0..<30 {
            let pcmIn = stereoTone(leftHz: 500, rightHz: 900, frames: 480, startFrame: i * 480)
            let len = pcmIn.withUnsafeBufferPointer { input in
                packet.withUnsafeMutableBytes { enc.encode(input, frameSamples: 480, into: $0) }
            }
            #expect(len >= 3 && len <= SystemAudioCodec.opus.maxPacketBytes)
            #expect(packet[0] == 0xF4) // CELT FB 10 ms stereo code-0

            let lost = (10...12).contains(i)
            let decoded: Int = pcmOut.withUnsafeMutableBufferPointer { out in
                if lost {
                    return dec.decode(nil, into: out, frameSamples: 480)
                }
                return packet.withUnsafeBytes { raw in
                    dec.decode(UnsafeRawBufferPointer(rebasing: raw[..<len]), into: out, frameSamples: 480)
                }
            }
            #expect(decoded == 480)
            #expect(pcmOut.allSatisfy { $0.isFinite })
            if !lost {
                #expect(dec.finalRange == enc.finalRange)
            }
            if i == 10 {
                #expect(pcmOut.contains { abs($0) > 0.02 })
            }
            if i == 9 || i == 29 {
                #expect(amplitude(pcmOut, channel: 0, at: 500) > 0.30)
                #expect(amplitude(pcmOut, channel: 0, at: 900) < 0.08)
                #expect(amplitude(pcmOut, channel: 1, at: 900) > 0.30)
                #expect(amplitude(pcmOut, channel: 1, at: 500) < 0.08)
            }
        }
    }

    @Test func rustEncoderInteroperatesWithAudioToolboxDecoderAndViceVersa() throws {
        // Direction 1: RustOpusEncoder (Host) -> AudioToolbox OpusConverter decoder (Viewer).
        let rustEnc = try #require(RustOpusEncoder(channels: 2, bitrate: 96_000, framesPerPacket: 480))
        let atDec = try #require(OpusConverter(encoding: false))
        var packet = [UInt8](repeating: 0, count: SystemAudioCodec.opus.maxPacketBytes)
        var decoded = [Float](repeating: 0, count: 480 * 2)

        for i in 0..<25 {
            let pcmIn = stereoTone(leftHz: 500, rightHz: 900, frames: 480, startFrame: i * 480)
            let len = pcmIn.withUnsafeBufferPointer { input in
                packet.withUnsafeMutableBytes { rustEnc.encode(input, frameSamples: 480, into: $0) }
            }
            #expect(len >= 3)
            let ok = packet.withUnsafeBytes { raw in
                decoded.withUnsafeMutableBufferPointer { out in
                    atDec.decode(UnsafeRawBufferPointer(rebasing: raw[..<len]), into: out)
                }
            }
            #expect(ok)
            #expect(decoded.allSatisfy { $0.isFinite })
            if i == 24 {
                #expect(amplitude(decoded, channel: 0, at: 500) > 0.30)
                #expect(amplitude(decoded, channel: 0, at: 900) < 0.08)
                #expect(amplitude(decoded, channel: 1, at: 900) > 0.30)
                #expect(amplitude(decoded, channel: 1, at: 500) < 0.08)
            }
        }

        // Direction 2: AudioToolbox OpusConverter encoder -> RustOpusDecoder (for CELT packets).
        let atEnc = try #require(OpusConverter(encoding: true))
        let rustDec = try #require(RustOpusDecoder(channels: 2, framesPerPacket: 480))
        var celtPacketsDecoded = 0
        for i in 0..<25 {
            // Stereo tonal + high-frequency content keeps AudioToolbox in Fullband CELT mode.
            let pcmIn = stereoTone(leftHz: 500, rightHz: 900, frames: 480, startFrame: i * 480)
            let len = pcmIn.withUnsafeBufferPointer { input in
                packet.withUnsafeMutableBytes { atEnc.encode(input, into: $0) }
            }
            #expect(len >= 2)
            let cfg = packet[0] >> 3
            if cfg >= 16 {
                let n = packet.withUnsafeBytes { raw in
                    decoded.withUnsafeMutableBufferPointer { out in
                        rustDec.decode(UnsafeRawBufferPointer(rebasing: raw[..<len]), into: out, frameSamples: 480)
                    }
                }
                #expect(n == 480)
                #expect(decoded.allSatisfy { $0.isFinite })
                celtPacketsDecoded += 1
            }
        }
        #expect(celtPacketsDecoded > 0, "expected AudioToolbox 96 kbit/s stereo tone to emit CELT packets")
        #expect(amplitude(decoded, channel: 0, at: 500) > 0.25)
        #expect(amplitude(decoded, channel: 1, at: 900) > 0.25)
    }

    @Test func silenceDrainsToThreeByteFramesAndRecovers() throws {
        let enc = try #require(RustOpusEncoder(channels: 2, bitrate: 96_000, framesPerPacket: 480))
        let dec = try #require(RustOpusDecoder(channels: 2, framesPerPacket: 480))
        var packet = [UInt8](repeating: 0, count: SystemAudioCodec.opus.maxPacketBytes)
        var out = [Float](repeating: 0, count: 480 * 2)
        let zeros = [Float](repeating: 0, count: 480 * 2)

        for i in 0..<5 {
            let tone = stereoTone(leftHz: 500, rightHz: 900, frames: 480, startFrame: i * 480)
            let len = tone.withUnsafeBufferPointer { input in
                packet.withUnsafeMutableBytes { enc.encode(input, frameSamples: 480, into: $0) }
            }
            #expect(len > 40)
        }

        var silentSizes: [Int] = []
        for _ in 0..<10 {
            let len = zeros.withUnsafeBufferPointer { input in
                packet.withUnsafeMutableBytes { enc.encode(input, frameSamples: 480, into: $0) }
            }
            silentSizes.append(len)
            let n = packet.withUnsafeBytes { raw in
                out.withUnsafeMutableBufferPointer { dst in
                    dec.decode(UnsafeRawBufferPointer(rebasing: raw[..<len]), into: dst, frameSamples: 480)
                }
            }
            #expect(n == 480)
            #expect(dec.finalRange == enc.finalRange)
        }
        #expect(silentSizes.last == 3)
        #expect(silentSizes.dropFirst(2).allSatisfy { $0 == 3 })
    }

    @Test func INV_6_mutatedPacketsStayBoundedAndFinite() throws {
        let dec = try #require(RustOpusDecoder(channels: 2, framesPerPacket: 480))
        var rng = SplitMix64(seed: 0x0905_F022)
        var scratch = [Float](repeating: 42, count: 960 * 2 + 4)

        for i in 0..<1024 {
            var packet = rng.bytes(Int(rng.next() % 1_300))
            if i.isMultiple(of: 2), !packet.isEmpty {
                let cfg = UInt8(16 + (rng.next() % 16))
                let stereo = UInt8((rng.next() & 1) << 2)
                let code = UInt8(rng.next() & 3)
                packet[0] = (cfg << 3) | stereo | code
            }
            scratch[0] = 42
            scratch[1] = 42
            scratch[scratch.count - 2] = 42
            scratch[scratch.count - 1] = 42
            let decoded = scratch.withUnsafeMutableBufferPointer { buf in
                let inner = UnsafeMutableBufferPointer(rebasing: buf[2..<(buf.count - 2)])
                inner.update(repeating: .nan)
                return packet.withUnsafeBytes { raw in
                    dec.decode(raw, into: inner, frameSamples: 960)
                }
            }
            #expect(scratch[0] == 42 && scratch[1] == 42)
            #expect(scratch[scratch.count - 2] == 42 && scratch[scratch.count - 1] == 42)
            if decoded > 0 {
                #expect(decoded <= 960)
                #expect(scratch[2..<(2 + decoded * 2)].allSatisfy { $0.isFinite })
            }
        }
    }

    @Test func INV_7_zeroSteadyStateAllocationsOnEncodeAndDecode() throws {
        switch MallocCounter.install() {
        case .installed: break
        case .missing:
            Issue.record("libmalloc exports no malloc_logger")
            return
        case .busy: return // MallocStackLogging or Instruments owns the hook
        }
        defer { MallocCounter.uninstall() }
        let boundary = try #require(ScrollAllocationTests.boundaryAllocations())

        let enc = try #require(RustOpusEncoder(channels: 2, bitrate: 96_000, framesPerPacket: 480))
        let dec = try #require(RustOpusDecoder(channels: 2, framesPerPacket: 480))
        let pcmIn = stereoTone(leftHz: 500, rightHz: 900, frames: 480)
        var packet = [UInt8](repeating: 0, count: SystemAudioCodec.opus.maxPacketBytes)
        var pcmOut = [Float](repeating: 0, count: 480 * 2)

        // Warm up OnceLock tables (MDCT trig + FFT twiddles).
        for _ in 0..<4 {
            let len = pcmIn.withUnsafeBufferPointer { input in
                packet.withUnsafeMutableBytes { enc.encode(input, frameSamples: 480, into: $0) }
            }
            #expect(len >= 3)
            let n = packet.withUnsafeBytes { raw in
                pcmOut.withUnsafeMutableBufferPointer { out in
                    dec.decode(UnsafeRawBufferPointer(rebasing: raw[..<len]), into: out, frameSamples: 480)
                }
            }
            #expect(n == 480)
        }

        // Steady-state encode + decode + PLC must perform 0 heap allocations in release builds (INV-7).
        var lastLen = 0
        let allocs = try #require(pcmIn.withUnsafeBufferPointer { input in
            packet.withUnsafeMutableBytes { pktBuf in
                pcmOut.withUnsafeMutableBufferPointer { outBuf in
                    MallocCounter.count {
                        for i in 0..<50 {
                            lastLen = enc.encode(input, frameSamples: 480, into: pktBuf)
                            let slice = i == 25 ? nil : UnsafeRawBufferPointer(rebasing: pktBuf[..<lastLen])
                            _ = dec.decode(slice, into: outBuf, frameSamples: 480)
                        }
                    }
                }
            }
        })
        #expect(lastLen >= 3)
        #if !DEBUG
        if boundary > 0 {
            #expect(allocs == 0, "expected 0 steady-state heap allocations across 50 encode+decode frames, got \(allocs)")
        }
        #else
        _ = (allocs, boundary)
        #endif
    }
}
