import AVFAudio
import AudioToolbox
import GlassActCore
import GlassActSync

/// AVAudioEngine handles routing, spatialization, and downmixing from the fixed
/// 48 kHz stream (2.0 Stereo, 5.1 `MPEG_5_1_A`, or 7.1 `MPEG_7_1_C`). The device
/// can pull any number of frames per render. Scheduling individual player
/// buffers on their deadlines left a silent quantum between them, even in an
/// offline render.
///
/// The internal lock-free SPSC ring (`PCMQueue`) wraps across boundaries so it
/// accepts both 5 ms (240-frame) and 10 ms (480-frame) blocks as well as
/// ±1-frame micro-scaled blocks (`AudioTimeScaler`) without tearing down
/// `AVAudioEngine`.
final class SystemAudioOutput {
    /// Fixed 30 ms ring (1,440 frames at 48 kHz = 3 × 10 ms = 6 × 5 ms).
    static let ringCapacityFrames = 1_440

    private let engine: AVAudioEngine
    private let fifo: PCMQueue
    let channels: Int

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
        self.channels = channels
        let capFrames = max(Self.ringCapacityFrames, 3 * codec.frames)
        fifo = PCMQueue(capacityFrames: capFrames, channels: channels)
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

    /// Estimated duration (µs) of unread PCM currently queued in the render ring.
    var queuedDurationUS: UInt64 {
        UInt64(fifo.queuedFrames) * 1_000_000 / UInt64(SystemAudioCodec.sampleRate)
    }

    /// Estimated hardware output presentation latency (µs); `0` in offline rendering.
    var outputLatencyUS: UInt64 {
        let sec = engine.outputNode.presentationLatency
        guard sec.isFinite, sec > 0, sec < 1.0 else { return 0 }
        return UInt64(sec * 1_000_000)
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

/// Zero-allocation linear micro-resampler (`±1` sample per ~480 frames = ±0.2 % pitch shift,
/// well below human JND) that preserves exact start/end boundary samples so continuous audio
/// slews smoothly for clock-drift compensation and adaptive buffer convergence without clicks.
final class AudioTimeScaler {
    private var scratch: [Float] = []

    /// Resamples `input` (`inFrames * channels`) to `(inFrames + deltaFrames) * channels`
    /// and invokes `body` with a zero-copy view of the result. `deltaFrames == 0` invokes
    /// `body` directly on `input` with zero copy.
    @discardableResult
    func scale<R>(
        _ input: UnsafeBufferPointer<Float>,
        channels: Int,
        deltaFrames: Int,
        _ body: (UnsafeBufferPointer<Float>) throws -> R
    ) rethrows -> R {
        guard deltaFrames != 0, channels > 0, input.count.isMultiple(of: channels) else {
            return try body(input)
        }
        let inFrames = input.count / channels
        let outFrames = inFrames + deltaFrames
        guard inFrames >= 2, outFrames >= 2 else {
            return try body(input)
        }
        let needed = outFrames * channels
        if scratch.count < needed {
            scratch = [Float](repeating: 0, count: needed)
        }
        let scaleStep = Double(inFrames - 1) / Double(outFrames - 1)
        scratch.withUnsafeMutableBufferPointer { dst in
            // Exact endpoints preserve continuity across adjacent blocks.
            for c in 0..<channels {
                dst[c] = input[c]
                dst[(outFrames - 1) * channels + c] = input[(inFrames - 1) * channels + c]
            }
            for j in 1..<(outFrames - 1) {
                let pos = Double(j) * scaleStep
                let i0 = Int(pos)
                let i1 = min(i0 + 1, inFrames - 1)
                let t = Float(pos - Double(i0))
                let omt = 1.0 - t
                let dstBase = j * channels
                let src0 = i0 * channels
                let src1 = i1 * channels
                for c in 0..<channels {
                    dst[dstBase + c] = input[src0 + c] * omt + input[src1 + c] * t
                }
            }
        }
        return try scratch.withUnsafeBufferPointer { buf in
            try body(UnsafeBufferPointer(rebasing: buf[0..<needed]))
        }
    }
}

/// One producer on the playback queue, one consumer on the engine's render
/// thread. Publish only complete writes and release only consumed frames.
/// Supports arbitrary frame block counts (240, 480, or micro-scaled ±1 blocks)
/// wrapping cleanly across the ring boundary.
/// The callback never takes a lock, allocates memory or invokes the codec.
private final class PCMQueue: @unchecked Sendable {
    private let channels: Int
    private let capacity: Int
    private let samples: UnsafeMutablePointer<Float>
    private let head = Atomic(0)
    private let tail = Atomic(0)

    init(capacityFrames: Int, channels: Int) {
        self.channels = channels
        self.capacity = capacityFrames
        samples = .allocate(capacity: capacityFrames * channels)
    }

    deinit { samples.deallocate() }

    var queuedFrames: Int {
        max(0, tail.load(ordering: .sequentiallyConsistent) - head.load(ordering: .sequentiallyConsistent))
    }

    func clear() {
        head.store(tail.load(ordering: .sequentiallyConsistent), ordering: .sequentiallyConsistent)
    }

    func write(_ input: UnsafeBufferPointer<Float>) -> Bool {
        guard channels > 0, input.count > 0, input.count.isMultiple(of: channels),
              let base = input.baseAddress else { return false }
        let frameCount = input.count / channels
        let start = tail.load(ordering: .relaxed)
        let queued = start - head.load(ordering: .sequentiallyConsistent)
        guard frameCount <= capacity - queued else { return false }

        let pos = start % capacity
        let firstFrames = min(frameCount, capacity - pos)
        let firstSamples = firstFrames * channels
        (samples + pos * channels).update(from: base, count: firstSamples)
        let secondFrames = frameCount - firstFrames
        if secondFrames > 0 {
            samples.update(from: base + firstSamples, count: secondFrames * channels)
        }
        tail.store(start + frameCount, ordering: .sequentiallyConsistent)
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
