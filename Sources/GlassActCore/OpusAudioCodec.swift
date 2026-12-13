import AudioToolbox
import Foundation
import GlassActWire

extension SystemAudioCodec {
    /// One 10 ms Opus frame per packet. Hold for 200 ms of quiet audio so brief
    /// pauses stay continuous without resetting the codec; after ~20 ms VBR
    /// shrinks quiet frames to 3 bytes, then silence stops sending (INV-10).
    /// Encodes with Glass Act's in-house Rust CELT encoder (`rust/opus`, 2.5 ms
    /// `RESTRICTED_LOWDELAY` lookahead); decoding stays on AudioToolbox until
    /// Stage 2 adds SILK + Hybrid decode for older Hosts (§12).
    package static let opus: SystemAudioCodec = SystemAudioCodec(
        id: AudioCodec.opus, capability: WireCaps.audioOpus,
        frames: 480, maxPacketBytes: 1 + 1275, trailingPackets: 20,
        validate: { packet in
            // RFC 6716 §3.1 Table 2 and §3.2.2. The stereo encoder may
            // choose mono for a particular frame. Require a payload.
            guard packet.count >= 2, packet[0] & 3 == 0 else { return false }
            switch packet[0] >> 3 {
            case 0, 4, 8, 12, 14, 18, 22, 26, 30: return true
            default: return false
            }
        },
        makeEncoder: {
            RustOpusEncoder(
                channels: 2, bitrate: 96_000, bandwidth: .fullband,
                vbr: true, constrainedVBR: true, complexity: 10,
                framesPerPacket: 480
            )
        },
        makeDecoder: { OpusConverter(encoding: false) }
    )
}

/// One serial queue per converter. AudioConverter can keep the input from
/// one pull until the *next* pull, even across FillComplexBuffer calls.
/// Copy inside the callback into storage that lives as long as the converter.
final class OpusConverter: AudioPacketEncoder, AudioPacketDecoder {
    private var priming = true
    private let converter: AudioConverterRef
    private let storage: UnsafeMutableRawBufferPointer
    private let description: UnsafeMutablePointer<AudioStreamPacketDescription>
    private let encoding: Bool
    private static let needInput: OSStatus = 1

    init?(encoding: Bool) {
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
            var rate: UInt32 = 96_000
            guard AudioConverterSetProperty(ref, kAudioConverterEncodeBitRate, 4, &rate) == noErr else {
                AudioConverterDispose(ref)
                return nil
            }
        }
        self.encoding = encoding
        converter = ref
        storage = .allocate(byteCount: encoding ? SystemAudioCodec.opus.samples * 4 : SystemAudioCodec.opus.maxPacketBytes,
                            alignment: 16)
        description = .allocate(capacity: 1)
        description.initialize(to: AudioStreamPacketDescription())
    }

    deinit {
        AudioConverterDispose(converter)
        description.deinitialize(count: 1)
        description.deallocate()
        storage.deallocate()
    }

    func reset() {
        AudioConverterReset(converter)
        priming = true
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
            return needInput // temporary starvation, never signal end of stream
        }
        input.pointee.consumed = true
        let bytes = input.pointee.bytes
        let buffer = input.pointee.storage
        if !bytes.isEmpty { buffer.copyMemory(from: bytes) }
        list.pointee.mNumberBuffers = 1
        list.pointee.mBuffers = AudioBuffer(mNumberChannels: 2, mDataByteSize: UInt32(bytes.count),
                                           mData: buffer.baseAddress)
        if let description = input.pointee.description {
            // One packet with zero bytes asks Apple's Opus decoder to conceal a loss.
            description.pointee = AudioStreamPacketDescription(mStartOffset: 0,
                mVariableFramesInPacket: UInt32(SystemAudioCodec.opus.frames), mDataByteSize: UInt32(bytes.count))
            desc?.pointee = description
            count.pointee = 1
        } else {
            count.pointee = UInt32(SystemAudioCodec.opus.frames)
        }
        return noErr
    }

    /// Encoded bytes or decoded PCM frames. A first decode can produce
    /// fewer frames while the converter primes (360 on macOS 27).
    private func convert(_ bytes: UnsafeRawBufferPointer, into output: UnsafeMutableRawBufferPointer) -> Int {
        guard bytes.count <= storage.count else { return 0 }
        var input = Input(bytes: bytes, storage: storage, description: encoding ? nil : description)
        var list = AudioBufferList(mNumberBuffers: 1, mBuffers: AudioBuffer(
            mNumberChannels: 2, mDataByteSize: UInt32(output.count), mData: output.baseAddress))
        var count: UInt32 = encoding ? 1 : UInt32(SystemAudioCodec.opus.frames)
        var packet = AudioStreamPacketDescription()
        let status = withUnsafeMutablePointer(to: &packet) { desc in
            AudioConverterFillComplexBuffer(converter, Self.pull, &input, &count, &list, encoding ? desc : nil)
        }
        guard input.consumed, status == noErr || status == Self.needInput else { return 0 }
        if encoding {
            guard count == 1, packet.mStartOffset == 0, packet.mDataByteSize <= output.count else { return 0 }
            return Int(packet.mDataByteSize)
        }
        guard count <= SystemAudioCodec.opus.frames, list.mBuffers.mDataByteSize == count * 8 else { return 0 }
        return Int(count)
    }

    func encode(_ pcm: UnsafeBufferPointer<Float>, into packet: UnsafeMutableRawBufferPointer) -> Int {
        guard encoding, pcm.count == SystemAudioCodec.opus.samples,
              packet.count == SystemAudioCodec.opus.maxPacketBytes else { return 0 }
        return convert(UnsafeRawBufferPointer(pcm), into: packet)
    }

    func decode(_ packet: UnsafeRawBufferPointer?, into pcm: UnsafeMutableBufferPointer<Float>) -> Bool {
        guard !encoding, pcm.count == SystemAudioCodec.opus.samples else { return false }
        if let packet {
            guard SystemAudioCodec.opus.accepts(packet) else { return false }
        } else if priming {
            return false
        }
        let frames = convert(packet ?? .init(start: nil, count: 0), into: UnsafeMutableRawBufferPointer(pcm))
        guard frames > 0, priming || frames == SystemAudioCodec.opus.frames else {
            reset()
            return false
        }
        priming = false
        // Front-pad the very first block so the next one joins it without a gap.
        if frames < SystemAudioCodec.opus.frames {
            let padding = pcm.count - frames * 2
            let base = pcm.baseAddress!
            memmove(base + padding, base, frames * 8)
            base.update(repeating: 0, count: padding)
        }
        return true
    }
}
