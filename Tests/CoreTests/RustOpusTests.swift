import AudioToolbox
import Foundation
import GlassActTestSupport
import Testing
@testable import GlassActCore

/// Test-only AudioToolbox Opus wrapper used strictly for §12 backward-compatibility
/// interop verification against older Glass Act Hosts and Viewers.
private final class AudioToolboxOpus {
    private let converter: AudioConverterRef
    private let storage: UnsafeMutableRawBufferPointer
    private let description: UnsafeMutablePointer<AudioStreamPacketDescription>
    private let encoding: Bool
    private static let needInput: OSStatus = 1

    init?(encoding: Bool, bitrate: UInt32 = 96_000) {
        let pcm = AudioStreamBasicDescription(
            mSampleRate: Double(SystemAudioCodec.sampleRate), mFormatID: kAudioFormatLinearPCM,
            mFormatFlags: kAudioFormatFlagsNativeFloatPacked, mBytesPerPacket: 8, mFramesPerPacket: 1,
            mBytesPerFrame: 8, mChannelsPerFrame: 2, mBitsPerChannel: 32, mReserved: 0)
        let opus = AudioStreamBasicDescription(
            mSampleRate: pcm.mSampleRate, mFormatID: kAudioFormatOpus, mFormatFlags: 0,
            mBytesPerPacket: 0, mFramesPerPacket: UInt32(SystemAudioCodec.opus.frames), mBytesPerFrame: 0,
            mChannelsPerFrame: 2, mBitsPerChannel: 0, mReserved: 0)
        var source = encoding ? pcm : opus
        var target = encoding ? opus : pcm
        var ref: AudioConverterRef?
        guard AudioConverterNew(&source, &target, &ref) == noErr, let ref else { return nil }
        if encoding {
            var rate = bitrate
            guard AudioConverterSetProperty(ref, kAudioConverterEncodeBitRate, 4, &rate) == noErr else {
                AudioConverterDispose(ref)
                return nil
            }
        }
        self.encoding = encoding
        self.converter = ref
        self.storage = .allocate(
            byteCount: encoding ? SystemAudioCodec.opus.samples * 4 : SystemAudioCodec.opus.maxPacketBytes,
            alignment: 16
        )
        self.description = .allocate(capacity: 1)
        self.description.initialize(to: AudioStreamPacketDescription())
    }

    deinit {
        AudioConverterDispose(converter)
        description.deinitialize(count: 1)
        description.deallocate()
        storage.deallocate()
    }

    private struct Input {
        var bytes: UnsafeRawBufferPointer
        var storage: UnsafeMutableRawBufferPointer
        var description: UnsafeMutablePointer<AudioStreamPacketDescription>?
        var consumed = false
    }

    private static let pull: AudioConverterComplexInputDataProc = { _, count, list, desc, context in
        guard let input = context?.assumingMemoryBound(to: Input.self), !input.pointee.consumed else {
            count.pointee = 0
            return needInput
        }
        input.pointee.consumed = true
        let bytes = input.pointee.bytes
        let buffer = input.pointee.storage
        if !bytes.isEmpty { buffer.copyMemory(from: bytes) }
        list.pointee.mNumberBuffers = 1
        list.pointee.mBuffers = AudioBuffer(
            mNumberChannels: 2, mDataByteSize: UInt32(bytes.count), mData: buffer.baseAddress)
        if let description = input.pointee.description {
            description.pointee = AudioStreamPacketDescription(
                mStartOffset: 0,
                mVariableFramesInPacket: UInt32(SystemAudioCodec.opus.frames),
                mDataByteSize: UInt32(bytes.count)
            )
            desc?.pointee = description
            count.pointee = 1
        } else {
            count.pointee = UInt32(SystemAudioCodec.opus.frames)
        }
        return noErr
    }

    func encode(_ pcm: UnsafeBufferPointer<Float>, into packet: UnsafeMutableRawBufferPointer) -> Int {
        guard encoding, pcm.count == SystemAudioCodec.opus.samples else { return 0 }
        var input = Input(bytes: UnsafeRawBufferPointer(pcm), storage: storage, description: nil)
        var list = AudioBufferList(
            mNumberBuffers: 1,
            mBuffers: AudioBuffer(mNumberChannels: 2, mDataByteSize: UInt32(packet.count), mData: packet.baseAddress)
        )
        var count: UInt32 = 1
        var desc = AudioStreamPacketDescription()
        let status = withUnsafeMutablePointer(to: &desc) { ptr in
            AudioConverterFillComplexBuffer(converter, Self.pull, &input, &count, &list, ptr)
        }
        guard input.consumed, status == noErr || status == Self.needInput, count == 1 else { return 0 }
        return Int(desc.mDataByteSize)
    }

    func decode(_ packet: UnsafeRawBufferPointer, into pcm: UnsafeMutableBufferPointer<Float>) -> Int {
        guard !encoding, pcm.count == SystemAudioCodec.opus.samples else { return 0 }
        var input = Input(bytes: packet, storage: storage, description: description)
        var list = AudioBufferList(
            mNumberBuffers: 1,
            mBuffers: AudioBuffer(
                mNumberChannels: 2,
                mDataByteSize: UInt32(pcm.count * 4),
                mData: pcm.baseAddress
            )
        )
        var count = UInt32(SystemAudioCodec.opus.frames)
        let status = AudioConverterFillComplexBuffer(converter, Self.pull, &input, &count, &list, nil)
        guard input.consumed, status == noErr || status == Self.needInput else { return 0 }
        return Int(count)
    }
}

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

    private func speechLikeStereo(frames: Int = 480, startFrame: Int = 0) -> [Float] {
        var pcm = [Float](repeating: 0, count: frames * 2)
        for i in 0..<frames {
            let t = Double(startFrame + i) / 48_000.0
            let f0 = 150.0 + 20.0 * sin(2 * .pi * 2.0 * t)
            let s = 0.25 * sin(2 * .pi * f0 * t)
                + 0.18 * sin(2 * .pi * 2.0 * f0 * t)
                + 0.12 * sin(2 * .pi * 3.0 * f0 * t)
                + 0.08 * sin(2 * .pi * 5.0 * f0 * t)
            pcm[i * 2] = Float(s)
            pcm[i * 2 + 1] = Float(0.9 * s)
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

    @Test func rustCodecInteroperatesWithAudioToolboxAcrossAllModes() throws {
        // Direction 1 (§12): RustOpusEncoder (Host) -> AudioToolbox Opus decoder (older Viewer).
        let rustEnc = try #require(RustOpusEncoder(channels: 2, bitrate: 96_000, framesPerPacket: 480))
        let atDec = try #require(AudioToolboxOpus(encoding: false))
        var packet = [UInt8](repeating: 0, count: SystemAudioCodec.opus.maxPacketBytes)
        var decoded = [Float](repeating: 0, count: 480 * 2)

        for i in 0..<25 {
            let pcmIn = stereoTone(leftHz: 500, rightHz: 900, frames: 480, startFrame: i * 480)
            let len = pcmIn.withUnsafeBufferPointer { input in
                packet.withUnsafeMutableBytes { rustEnc.encode(input, frameSamples: 480, into: $0) }
            }
            #expect(len >= 3)
            let frames = packet.withUnsafeBytes { raw in
                decoded.withUnsafeMutableBufferPointer { out in
                    atDec.decode(UnsafeRawBufferPointer(rebasing: raw[..<len]), into: out)
                }
            }
            #expect(frames > 0 && (i == 0 || frames == 480))
            #expect(decoded.allSatisfy { $0.isFinite })
            if i == 24 {
                #expect(amplitude(decoded, channel: 0, at: 500) > 0.30)
                #expect(amplitude(decoded, channel: 0, at: 900) < 0.08)
                #expect(amplitude(decoded, channel: 1, at: 900) > 0.30)
                #expect(amplitude(decoded, channel: 1, at: 500) < 0.08)
            }
        }

        // Direction 2 (§12): AudioToolbox encoder (older Host) -> RustOpusDecoder (Viewer)
        // across both high-bitrate CELT (96 kbit/s) and low-bitrate SILK/Hybrid (24 kbit/s).
        let atEncHigh = try #require(AudioToolboxOpus(encoding: true, bitrate: 96_000))
        let rustDec = try #require(RustOpusDecoder(channels: 2, framesPerPacket: 480))
        for i in 0..<25 {
            let pcmIn = stereoTone(leftHz: 500, rightHz: 900, frames: 480, startFrame: i * 480)
            let len = pcmIn.withUnsafeBufferPointer { input in
                packet.withUnsafeMutableBytes { atEncHigh.encode(input, into: $0) }
            }
            #expect(len >= 2)
            let n = packet.withUnsafeBytes { raw in
                decoded.withUnsafeMutableBufferPointer { out in
                    rustDec.decode(UnsafeRawBufferPointer(rebasing: raw[..<len]), into: out, frameSamples: 480)
                }
            }
            #expect(n == 480)
            #expect(decoded.allSatisfy { $0.isFinite })
        }
        #expect(amplitude(decoded, channel: 0, at: 500) > 0.25)
        #expect(amplitude(decoded, channel: 1, at: 900) > 0.25)

        // Low-bitrate voice-like signal forces AudioToolbox into SILK / Hybrid packets and mode transitions.
        let atEncLow = try #require(AudioToolboxOpus(encoding: true, bitrate: 24_000))
        let atDecLow = try #require(AudioToolboxOpus(encoding: false))
        rustDec.reset()
        var silkOrHybridSeen = 0
        var atRef = [Float](repeating: 0, count: 480 * 2)
        for i in 0..<35 {
            let pcmIn = speechLikeStereo(frames: 480, startFrame: i * 480)
            let len = pcmIn.withUnsafeBufferPointer { input in
                packet.withUnsafeMutableBytes { atEncLow.encode(input, into: $0) }
            }
            #expect(len >= 2)
            let cfg = packet[0] >> 3
            if cfg < 16 { silkOrHybridSeen += 1 }
            let n = packet.withUnsafeBytes { raw in
                decoded.withUnsafeMutableBufferPointer { out in
                    rustDec.decode(UnsafeRawBufferPointer(rebasing: raw[..<len]), into: out, frameSamples: 480)
                }
            }
            #expect(n == 480)
            #expect(decoded.allSatisfy { $0.isFinite })
            _ = packet.withUnsafeBytes { raw in
                atRef.withUnsafeMutableBufferPointer { out in
                    atDecLow.decode(UnsafeRawBufferPointer(rebasing: raw[..<len]), into: out)
                }
            }
        }
        #expect(silkOrHybridSeen > 0, "expected AudioToolbox 24 kbit/s voice-like stream to emit SILK/Hybrid frames")
        // Verify non-trivial reconstructed speech energy matching AudioToolbox's level.
        let rustRMS = sqrt(decoded.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(decoded.count))
        let atRMS = sqrt(atRef.reduce(0.0) { $0 + Double($1) * Double($1) } / Double(atRef.count))
        #expect(rustRMS > 0.08 && atRMS > 0.08)
        #expect(abs(rustRMS - atRMS) < 0.04)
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
        var scratch = [Float](repeating: 42, count: 5760 * 2 + 4)

        for i in 0..<1024 {
            var packet = rng.bytes(Int(rng.next() % 1_300))
            if !packet.isEmpty {
                // Stress all 32 TOC configs: SILK (0..11), Hybrid (12..15), and CELT (16..31).
                let cfg: UInt8 = switch i % 4 {
                case 0: UInt8(rng.next() % 12)
                case 1: UInt8(12 + (rng.next() % 4))
                case 2: UInt8(16 + (rng.next() % 16))
                default: UInt8(rng.next() % 32)
                }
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
                    dec.decode(raw, into: inner, frameSamples: 5760)
                }
            }
            #expect(scratch[0] == 42 && scratch[1] == 42)
            #expect(scratch[scratch.count - 2] == 42 && scratch[scratch.count - 1] == 42)
            if decoded > 0 {
                #expect(decoded <= 5760)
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

        // Also prepare representative 10 ms SILK WB and Hybrid FB stereo packets so all 3 decode modes are verified.
        let silkPacket: [UInt8] = [0x44, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE]
        let hybridPacket: [UInt8] = [0x74, 0x21, 0x43, 0x65, 0x87, 0xA9, 0xCB, 0xED, 0x11, 0x22, 0x33, 0x44]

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

        // Steady-state encode + decode (CELT, SILK, Hybrid) + PLC must perform 0 heap allocations in release builds (INV-7).
        var lastLen = 0
        let allocs = try #require(pcmIn.withUnsafeBufferPointer { input in
            packet.withUnsafeMutableBytes { pktBuf in
                pcmOut.withUnsafeMutableBufferPointer { outBuf in
                    silkPacket.withUnsafeBytes { silkRaw in
                        hybridPacket.withUnsafeBytes { hybRaw in
                            MallocCounter.count {
                                for i in 0..<60 {
                                    lastLen = enc.encode(input, frameSamples: 480, into: pktBuf)
                                    let slice: UnsafeRawBufferPointer? = switch i {
                                    case 20: nil
                                    case 30..<35: silkRaw
                                    case 35: nil
                                    case 40..<45: hybRaw
                                    case 45: nil
                                    default: UnsafeRawBufferPointer(rebasing: pktBuf[..<lastLen])
                                    }
                                    _ = dec.decode(slice, into: outBuf, frameSamples: 480)
                                }
                            }
                        }
                    }
                }
            }
        })
        #expect(lastLen >= 3)
        #if !DEBUG
        if boundary > 0 {
            #expect(allocs == 0, "expected 0 steady-state heap allocations across 60 encode+decode frames, got \(allocs)")
        }
        #else
        _ = (allocs, boundary)
        #endif
    }

    private func channelAmplitude(_ samples: [Float], channels: Int, channel: Int, at hz: Double, frames: Int = 480) -> Double {
        var real = 0.0
        var imag = 0.0
        for i in 0..<frames {
            let angle = 2 * .pi * hz * Double(i) / 48_000.0
            let sample = Double(samples[i * channels + channel])
            real += sample * cos(angle)
            imag += sample * sin(angle)
        }
        return 2 * hypot(real, imag) / Double(frames)
    }

    @Test func rustMultistream51And71RoundTripLiveBitrateAndVorbisWireParity() throws {
        // Core Audio order -> Vorbis order index maps for wire-parity check:
        // 5.1 CA [FL, FR, FC, LFE, Ls, Rs] vs Vorbis [FL, FC, FR, RL, RR, LFE]
        // 7.1 CA [FL, FR, FC, LFE, Ls, Rs, Rls, Rrs] vs Vorbis [FL, FC, FR, SL, SR, RL, RR, LFE]
        let configs: [(RustOpusMultistreamLayout, RustOpusMultistreamLayout, UInt32, [Double], [Int])] = [
            (.surround51, .vorbis51, 256_000, [400, 600, 500, 75, 700, 900], [0, 2, 1, 4, 5, 3]),
            (.surround71, .vorbis71, 450_000, [400, 600, 500, 75, 700, 800, 900, 1000], [0, 2, 1, 4, 5, 6, 7, 3]),
        ]

        for (caLayout, vorbisLayout, bitrate, freqs, vorbisFromCA) in configs {
            let ch = caLayout.channels
            let encCA = try #require(RustOpusMultistreamEncoder(layout: caLayout, bitrate: bitrate))
            let encVorbis = try #require(RustOpusMultistreamEncoder(layout: vorbisLayout, bitrate: bitrate))
            let decCA = try #require(RustOpusMultistreamDecoder(layout: caLayout))
            #expect(encCA.lookahead == 120)

            var pktCA = [UInt8](repeating: 0, count: 1190)
            var pktVorbis = [UInt8](repeating: 0, count: 1190)
            var pcmOut = [Float](repeating: 0, count: 480 * ch)

            for frame in 0..<20 {
                var pcmCA = [Float](repeating: 0, count: 480 * ch)
                var pcmVorbis = [Float](repeating: 0, count: 480 * ch)
                for i in 0..<480 {
                    let t = Double(frame * 480 + i) / 48_000.0
                    for c in 0..<ch {
                        pcmCA[i * ch + c] = Float(0.35 * sin(2 * .pi * freqs[c] * t))
                    }
                    for v in 0..<ch {
                        pcmVorbis[i * ch + v] = pcmCA[i * ch + vorbisFromCA[v]]
                    }
                }
                // Exercise live bitrate adjustment mid-stream without reset.
                if frame == 12 {
                    #expect(encCA.setBitrate(bitrate - 32_000))
                    #expect(encVorbis.setBitrate(bitrate - 32_000))
                }
                let lenCA = pcmCA.withUnsafeBufferPointer { inp in
                    pktCA.withUnsafeMutableBytes { encCA.encode(inp, frameSamples: 480, into: $0) }
                }
                let lenVorbis = pcmVorbis.withUnsafeBufferPointer { inp in
                    pktVorbis.withUnsafeMutableBytes { encVorbis.encode(inp, frameSamples: 480, into: $0) }
                }
                #expect(lenCA > 0 && lenCA <= 1190)
                // Core Audio native mapping must emit the BIT-FOR-BIT identical RFC 7845 wire packet as Vorbis.
                #expect(lenCA == lenVorbis)
                #expect(Array(pktCA.prefix(lenCA)) == Array(pktVorbis.prefix(lenVorbis)))

                let valid = pktCA.withUnsafeBytes { raw in
                    RustOpusMultistream.validatePacket(
                        UnsafeRawBufferPointer(rebasing: raw[..<lenCA]),
                        streams: caLayout.streams, expectedSamples: 480
                    )
                }
                #expect(valid)

                let lost = frame == 10
                let n = pcmOut.withUnsafeMutableBufferPointer { out in
                    if lost {
                        return decCA.decode(nil, into: out, frameSamples: 480)
                    }
                    return pktCA.withUnsafeBytes { raw in
                        decCA.decode(UnsafeRawBufferPointer(rebasing: raw[..<lenCA]), into: out, frameSamples: 480)
                    }
                }
                #expect(n == 480)
                #expect(pcmOut.allSatisfy { $0.isFinite })
                if !lost {
                    #expect(decCA.finalRange == encCA.finalRange)
                }
            }
            for c in 0..<ch {
                #expect(channelAmplitude(pcmOut, channels: ch, channel: c, at: freqs[c]) > 0.22)
            }
        }
    }

    @Test func INV_6_mutatedMultistreamPacketsStayBoundedAndFinite() throws {
        var rng = SplitMix64(seed: 0x5171_F022)
        for layout in [RustOpusMultistreamLayout.surround51, .surround71] {
            let dec = try #require(RustOpusMultistreamDecoder(layout: layout))
            let ch = layout.channels
            var scratch = [Float](repeating: 42, count: 480 * ch + 4)
            for _ in 0..<512 {
                let packet = rng.bytes(Int(rng.next() % 1_200))
                scratch[0] = 42; scratch[1] = 42
                scratch[scratch.count - 2] = 42; scratch[scratch.count - 1] = 42
                let decoded = scratch.withUnsafeMutableBufferPointer { buf in
                    let inner = UnsafeMutableBufferPointer(rebasing: buf[2..<(buf.count - 2)])
                    inner.update(repeating: .nan)
                    return packet.withUnsafeBytes { dec.decode($0, into: inner, frameSamples: 480) }
                }
                #expect(scratch[0] == 42 && scratch[1] == 42)
                #expect(scratch[scratch.count - 2] == 42 && scratch[scratch.count - 1] == 42)
                if decoded > 0 {
                    #expect(decoded <= 480)
                    #expect(scratch[2..<(2 + decoded * ch)].allSatisfy { $0.isFinite })
                }
            }
        }
    }

    @Test func INV_7_zeroSteadyStateAllocationsOnMultistreamEncodeAndDecode() throws {
        switch MallocCounter.install() {
        case .installed: break
        case .missing:
            Issue.record("libmalloc exports no malloc_logger")
            return
        case .busy: return
        }
        defer { MallocCounter.uninstall() }
        let boundary = try #require(ScrollAllocationTests.boundaryAllocations())

        for (layout, bitrate) in [(RustOpusMultistreamLayout.surround51, UInt32(256_000)),
                                  (RustOpusMultistreamLayout.surround71, UInt32(450_000))] {
            let ch = layout.channels
            let enc = try #require(RustOpusMultistreamEncoder(layout: layout, bitrate: bitrate))
            let dec = try #require(RustOpusMultistreamDecoder(layout: layout))
            var pcmIn = [Float](repeating: 0, count: 480 * ch)
            for i in 0..<480 {
                let t = Double(i) / 48_000.0
                for c in 0..<ch {
                    pcmIn[i * ch + c] = Float(0.35 * sin(2 * .pi * (200.0 + 90.0 * Double(c)) * t))
                }
            }
            var packet = [UInt8](repeating: 0, count: 1190)
            var pcmOut = [Float](repeating: 0, count: 480 * ch)

            // Warm up tables.
            for _ in 0..<4 {
                let len = pcmIn.withUnsafeBufferPointer { inp in
                    packet.withUnsafeMutableBytes { enc.encode(inp, frameSamples: 480, into: $0) }
                }
                #expect(len > 0)
                let n = packet.withUnsafeBytes { raw in
                    pcmOut.withUnsafeMutableBufferPointer { out in
                        dec.decode(UnsafeRawBufferPointer(rebasing: raw[..<len]), into: out, frameSamples: 480)
                    }
                }
                #expect(n == 480)
            }

            var lastLen = 0
            let allocs = try #require(pcmIn.withUnsafeBufferPointer { inp in
                packet.withUnsafeMutableBytes { pktBuf in
                    pcmOut.withUnsafeMutableBufferPointer { outBuf in
                        MallocCounter.count {
                            for i in 0..<60 {
                                lastLen = enc.encode(inp, frameSamples: 480, into: pktBuf)
                                let slice: UnsafeRawBufferPointer? = i == 25
                                    ? nil
                                    : UnsafeRawBufferPointer(rebasing: pktBuf[..<lastLen])
                                if let slice {
                                    _ = RustOpusMultistream.validatePacket(
                                        slice, streams: layout.streams, expectedSamples: 480
                                    )
                                }
                                _ = dec.decode(slice, into: outBuf, frameSamples: 480)
                            }
                        }
                    }
                }
            })
            #expect(lastLen > 0)
            #if !DEBUG
            if boundary > 0 {
                #expect(allocs == 0, "expected 0 steady-state allocations for \(ch)ch multistream, got \(allocs)")
            }
            #else
            _ = (allocs, boundary)
            #endif
        }
    }
}
