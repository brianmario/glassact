import AVFAudio
import AudioToolbox
import GlassActCore
import GlassActSync

/// AVAudioEngine handles routing and conversion from the fixed 48 kHz
/// stereo stream. The device can pull any number of frames per render.
/// Scheduling individual 10 ms player buffers on their deadlines left a
/// silent quantum between them, even in an offline render.
final class SystemAudioOutput {
    private let engine: AVAudioEngine
    private let fifo: PCMQueue

    init?(codec: SystemAudioCodec, engine: AVAudioEngine = AVAudioEngine()) {
        guard let format = AVAudioFormat(standardFormatWithSampleRate: Double(SystemAudioCodec.sampleRate),
                                         channels: 2) else { return nil }
        self.engine = engine
        fifo = PCMQueue(frames: codec.frames)
        let node = AVAudioSourceNode(format: format) { [fifo] silent, _, frames, output in
            let planes = UnsafeMutableAudioBufferListPointer(output)
            guard planes.count == 2, planes[0].mNumberChannels == 1, planes[1].mNumberChannels == 1,
                  Int(planes[0].mDataByteSize) >= Int(frames) * 4, Int(planes[1].mDataByteSize) >= Int(frames) * 4,
                  let left = planes[0].mData, let right = planes[1].mData else { return kAudio_ParamError }
            let supplied = fifo.read(Int(frames), left: left.assumingMemoryBound(to: Float.self),
                                     right: right.assumingMemoryBound(to: Float.self))
            silent.pointee = ObjCBool(supplied == 0)
            return noErr
        }
        engine.attach(node)
        if #available(macOS 27, iOS 27, *) {
            do { try engine.connectNode(node, to: engine.mainMixerNode, format: format) }
            catch { return nil }
        } else {
            engine.connect(node, to: engine.mainMixerNode, format: format)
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
    private let capacity: Int
    private let samples: UnsafeMutablePointer<Float>
    private let head = Atomic(0)
    private let tail = Atomic(0)

    init(frames: Int) {
        framesPerBlock = frames
        capacity = 3 * frames
        samples = .allocate(capacity: capacity * 2)
    }

    deinit { samples.deallocate() }

    func clear() {
        head.store(tail.load(ordering: .sequentiallyConsistent), ordering: .sequentiallyConsistent)
    }

    func write(_ input: UnsafeBufferPointer<Float>) -> Bool {
        let start = tail.load(ordering: .relaxed)
        let queued = start - head.load(ordering: .sequentiallyConsistent)
        guard input.count == framesPerBlock * 2, queued <= capacity - framesPerBlock else { return false }
        // The ring is an integral number of blocks, so writes never straddle its end.
        (samples + (start % capacity) * 2).update(from: input.baseAddress!, count: input.count)
        tail.store(start + framesPerBlock, ordering: .sequentiallyConsistent)
        return true
    }

    func read(_ frames: Int, left: UnsafeMutablePointer<Float>, right: UnsafeMutablePointer<Float>) -> Int {
        let start = head.load(ordering: .relaxed)
        let n = min(frames, tail.load(ordering: .sequentiallyConsistent) - start)
        for i in 0..<n {
            let offset = ((start + i) % capacity) * 2
            left[i] = samples[offset]
            right[i] = samples[offset + 1]
        }
        if n < frames {
            (left + n).update(repeating: 0, count: frames - n)
            (right + n).update(repeating: 0, count: frames - n)
        }
        head.store(start + n, ordering: .sequentiallyConsistent)
        return n
    }
}
