import AVFAudio
import AudioToolbox
import GlassActCore
import GlassActSync

/// AVAudioEngine handles routing, spatialization, and downmixing from the fixed
/// 48 kHz stream (2.0 Stereo, 5.1 `MPEG_5_1_A`, or 7.1 `MPEG_7_1_C`). The device
/// can pull any number of frames per render. Scheduling individual 10 ms player
/// buffers on their deadlines left a silent quantum between them, even in an
/// offline render.
final class SystemAudioOutput {
    private let engine: AVAudioEngine
    private let fifo: PCMQueue

    static func audioFormat(for channels: Int) -> AVAudioFormat? {
        let rate = Double(SystemAudioCodec.sampleRate)
        switch channels {
        case 2:
            return AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2)
        case 6:
            guard let layout = AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_MPEG_5_1_A) else { return nil }
            return AVAudioFormat(standardFormatWithSampleRate: rate, channelLayout: layout)
        case 8:
            guard let layout = AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_MPEG_7_1_C) else { return nil }
            return AVAudioFormat(standardFormatWithSampleRate: rate, channelLayout: layout)
        default:
            return nil
        }
    }

    init?(codec: SystemAudioCodec, engine: AVAudioEngine = AVAudioEngine()) {
        let channels = codec.channels
        guard let format = Self.audioFormat(for: channels) else { return nil }
        self.engine = engine
        fifo = PCMQueue(frames: codec.frames, channels: channels)
        let node = AVAudioSourceNode(format: format) { [fifo] silent, _, frames, output in
            let planes = UnsafeMutableAudioBufferListPointer(output)
            let frameCount = Int(frames)
            let requiredBytes = frameCount * MemoryLayout<Float>.stride
            guard planes.count == channels else { return kAudio_ParamError }
            for ch in 0..<channels {
                guard planes[ch].mNumberChannels == 1,
                      Int(planes[ch].mDataByteSize) >= requiredBytes,
                      planes[ch].mData != nil else { return kAudio_ParamError }
            }
            let supplied = fifo.read(frameCount, into: planes)
            silent.pointee = ObjCBool(supplied == 0)
            return noErr
        }
        engine.attach(node)
        let connect: (AVAudioNode, AVAudioNode, AVAudioFormat?) -> Bool = { src, dst, fmt in
            if #available(macOS 27, iOS 27, *) {
                do { try engine.connectNode(src, to: dst, format: fmt); return true }
                catch { return false }
            } else {
                engine.connect(src, to: dst, format: fmt)
                return true
            }
        }
        guard connect(node, engine.mainMixerNode, format) else { return nil }
        if channels > 2 {
            // AVAudioEngine's default mainMixerNode -> outputNode connection is 2-channel stereo,
            // which downmixes multichannel inputs unless re-connected with a multichannel format.
            // Match the output node's sample rate while preserving the stream's discrete channel
            // layout when the output supports it (5.1/7.1 HDMI/USB or Spatial Audio), falling back
            // to the output node's native format (automatic stereo downmix) otherwise.
            let outFmt = engine.outputNode.outputFormat(forBus: 0)
            let mixerOutFormat: AVAudioFormat
            if outFmt.channelCount >= AVAudioChannelCount(channels), let streamLayout = format.channelLayout {
                let targetRate = outFmt.sampleRate > 0 ? outFmt.sampleRate : format.sampleRate
                mixerOutFormat = AVAudioFormat(standardFormatWithSampleRate: targetRate, channelLayout: streamLayout)
            } else {
                mixerOutFormat = outFmt
            }
            if !connect(engine.mainMixerNode, engine.outputNode, mixerOutFormat) {
                guard connect(engine.mainMixerNode, engine.outputNode, outFmt) else { return nil }
            }
        }
    }

    /// Playback queue. Stop rendering before discarding unread samples.
    func stop() {
        engine.stop()
        fifo.clear()
    }

    func play(_ pcm: UnsafeBufferPointer<Float>) throws -> Bool {
        if engine.isRunning { return fifo.write(pcm) }
        fifo.clear()
        guard fifo.write(pcm) else { return false }
        try engine.start()
        return true
    }
}

/// One producer on the playback queue, one consumer on the engine's render
/// thread. Publish only complete writes and release only consumed frames.
/// The callback never takes a lock, allocates memory or invokes the codec.
private final class PCMQueue: @unchecked Sendable {
    private let framesPerBlock: Int
    private let channels: Int
    private let capacity: Int
    private let samples: UnsafeMutablePointer<Float>
    private let head = Atomic(0)
    private let tail = Atomic(0)

    init(frames: Int, channels: Int) {
        framesPerBlock = frames
        self.channels = channels
        capacity = 3 * frames
        samples = .allocate(capacity: capacity * channels)
    }

    deinit { samples.deallocate() }

    func clear() {
        head.store(tail.load(ordering: .sequentiallyConsistent), ordering: .sequentiallyConsistent)
    }

    func write(_ input: UnsafeBufferPointer<Float>) -> Bool {
        let start = tail.load(ordering: .relaxed)
        let queued = start - head.load(ordering: .sequentiallyConsistent)
        guard input.count == framesPerBlock * channels,
              let base = input.baseAddress,
              queued <= capacity - framesPerBlock else { return false }
        // The ring is an integral number of blocks, so writes never straddle its end.
        (samples + (start % capacity) * channels).update(from: base, count: input.count)
        tail.store(start + framesPerBlock, ordering: .sequentiallyConsistent)
        return true
    }

    func read(_ frames: Int, into planes: UnsafeMutableAudioBufferListPointer) -> Int {
        let start = head.load(ordering: .relaxed)
        let n = min(frames, tail.load(ordering: .sequentiallyConsistent) - start)
        let ch = channels
        if ch == 2 {
            let left = planes[0].mData!.assumingMemoryBound(to: Float.self)
            let right = planes[1].mData!.assumingMemoryBound(to: Float.self)
            for i in 0..<n {
                let offset = ((start + i) % capacity) * 2
                left[i] = samples[offset]
                right[i] = samples[offset + 1]
            }
            if n < frames {
                (left + n).update(repeating: 0, count: frames - n)
                (right + n).update(repeating: 0, count: frames - n)
            }
        } else {
            for c in 0..<ch {
                let dst = planes[c].mData!.assumingMemoryBound(to: Float.self)
                for i in 0..<n {
                    let offset = ((start + i) % capacity) * ch + c
                    dst[i] = samples[offset]
                }
                if n < frames {
                    (dst + n).update(repeating: 0, count: frames - n)
                }
            }
        }
        head.store(start + n, ordering: .sequentiallyConsistent)
        return n
    }
}
