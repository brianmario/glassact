package import CoreAudio
import Foundation
import GlassActSync

/// Lock-free single-producer, single-consumer (SPSC) Float32 PCM ring buffer
/// bridging Core Audio's real-time `AudioDeviceIOProc` thread to the serial
/// `glassact.host.audio` encoding queue with zero steady-state allocations (INV-7).
///
/// Producer side (RT thread): `writeInterleaved`, `writeAudioBufferList`, `noteDiscontinuity`.
/// Consumer side (`glassact.host.audio` queue): `drain`, `resetForConsumer`.
package final class AudioPCMRingBuffer: @unchecked Sendable {
    /// 65,536 Float32 samples = 256 KiB (~170 ms at 8ch 48 kHz, ~680 ms at 2ch 48 kHz).
    package static let defaultCapacity = 1 << 16

    package let capacity: Int
    private let mask: Int
    private let storage: UnsafeMutablePointer<Float>

    private let writeIndex = Atomic<UInt64>(0)
    private let readIndex = Atomic<UInt64>(0)
    private let discontinuityEpoch = Atomic<UInt64>(0)

    /// Consumer-only bookmark for detecting producer-side overruns or timestamp jumps.
    private var observedDiscontinuity: UInt64 = 0

    package init(capacity: Int = defaultCapacity) {
        precondition(capacity > 0 && (capacity & (capacity - 1)) == 0, "capacity must be a power of two")
        self.capacity = capacity
        self.mask = capacity - 1
        self.storage = .allocate(capacity: capacity)
        self.storage.initialize(repeating: 0, count: capacity)
    }

    deinit {
        storage.deallocate()
    }

    /// Producer thread: marks a sample-time jump or format interruption so the
    /// consumer resets the encoder before encoding subsequent samples.
    package func noteDiscontinuity() {
        _ = discontinuityEpoch.add(1, ordering: .sequentiallyConsistent)
    }

    /// Producer thread: writes `count` packed interleaved Float32 samples.
    /// Returns `false` (and records a discontinuity) if there is insufficient room.
    @discardableResult
    package func writeInterleaved(_ samples: UnsafePointer<Float>, count: Int) -> Bool {
        guard count > 0, count <= capacity else {
            if count > capacity { noteDiscontinuity() }
            return false
        }
        let w = writeIndex.load(ordering: .relaxed)
        let r = readIndex.load(ordering: .sequentiallyConsistent)
        let used = w &- r
        guard used <= UInt64(capacity), UInt64(capacity) - used >= UInt64(count) else {
            noteDiscontinuity()
            return false
        }

        let start = Int(w) & mask
        let firstPart = min(count, capacity - start)
        storage.advanced(by: start).update(from: samples, count: firstPart)
        let remaining = count - firstPart
        if remaining > 0 {
            storage.update(from: samples.advanced(by: firstPart), count: remaining)
        }
        writeIndex.store(w &+ UInt64(count), ordering: .sequentiallyConsistent)
        return true
    }

    /// Producer RT thread: validates and ingests either 1 interleaved Float32 buffer
    /// or `expectedChannels` non-interleaved planar Float32 buffers directly from a
    /// Core Audio `AudioBufferList` with zero allocations and strict bounds checks (INV-6).
    /// Returns the number of frames written (`0` if invalid or dropped on overrun).
    @discardableResult
    package func writeAudioBufferList(
        _ bufferList: UnsafePointer<AudioBufferList>,
        expectedChannels: Int
    ) -> Int {
        guard (1...8).contains(expectedChannels) else { return 0 }
        let bufferCount = Int(bufferList.pointee.mNumberBuffers)
        guard bufferCount > 0,
              let buffersOffset = MemoryLayout<AudioBufferList>.offset(of: \.mBuffers) else {
            return 0
        }
        let buffers = UnsafeBufferPointer<AudioBuffer>(
            start: UnsafeRawPointer(bufferList).advanced(by: buffersOffset).assumingMemoryBound(to: AudioBuffer.self),
            count: bufferCount
        )

        if bufferCount == 1 {
            let buf = buffers[0]
            let frameBytes = expectedChannels * MemoryLayout<Float>.size
            guard Int(buf.mNumberChannels) == expectedChannels,
                  let rawData = buf.mData,
                  Int(bitPattern: rawData).isMultiple(of: MemoryLayout<Float>.alignment),
                  buf.mDataByteSize > 0,
                  Int(buf.mDataByteSize).isMultiple(of: frameBytes) else {
                noteDiscontinuity()
                return 0
            }
            let sampleCount = Int(buf.mDataByteSize) / MemoryLayout<Float>.size
            let floats = rawData.assumingMemoryBound(to: Float.self)
            guard writeInterleaved(floats, count: sampleCount) else { return 0 }
            return sampleCount / expectedChannels
        }

        guard bufferCount == expectedChannels else {
            noteDiscontinuity()
            return 0
        }

        let byteSize = Int(buffers[0].mDataByteSize)
        guard byteSize > 0, byteSize.isMultiple(of: MemoryLayout<Float>.size) else {
            noteDiscontinuity()
            return 0
        }
        let frames = byteSize / MemoryLayout<Float>.size
        let totalSamples = frames * expectedChannels
        guard totalSamples <= capacity else {
            noteDiscontinuity()
            return 0
        }

        // Validate all planes up front before touching the ring (INV-6).
        for ch in 0..<expectedChannels {
            let buf = buffers[ch]
            guard buf.mNumberChannels == 1,
                  Int(buf.mDataByteSize) == byteSize,
                  let rawData = buf.mData,
                  Int(bitPattern: rawData).isMultiple(of: MemoryLayout<Float>.alignment) else {
                noteDiscontinuity()
                return 0
            }
        }

        let w = writeIndex.load(ordering: .relaxed)
        let r = readIndex.load(ordering: .sequentiallyConsistent)
        let used = w &- r
        guard used <= UInt64(capacity), UInt64(capacity) - used >= UInt64(totalSamples) else {
            noteDiscontinuity()
            return 0
        }

        var dstPos = Int(w) & mask
        for frame in 0..<frames {
            for ch in 0..<expectedChannels {
                let plane = buffers[ch].mData!.assumingMemoryBound(to: Float.self)
                storage[dstPos] = plane[frame]
                dstPos = (dstPos + 1) & mask
            }
        }
        writeIndex.store(w &+ UInt64(totalSamples), ordering: .sequentiallyConsistent)
        return frames
    }

    /// Consumer thread: drains packed interleaved Float32 samples into `destination`,
    /// always rounding down to a whole multiple of `channels`.
    package func drain(
        into destination: UnsafeMutableBufferPointer<Float>,
        channels: Int
    ) -> (sampleCount: Int, discontinuity: Bool) {
        guard channels > 0, let dstBase = destination.baseAddress, destination.count >= channels else {
            return (0, false)
        }
        let discNow = discontinuityEpoch.load(ordering: .sequentiallyConsistent)
        let hadDiscontinuity = discNow != observedDiscontinuity
        observedDiscontinuity = discNow

        let r = readIndex.load(ordering: .relaxed)
        let w = writeIndex.load(ordering: .sequentiallyConsistent)
        let available = w &- r
        if available == 0 || available > UInt64(capacity) {
            if available > UInt64(capacity) {
                readIndex.store(w, ordering: .sequentiallyConsistent)
                return (0, true)
            }
            return (0, hadDiscontinuity)
        }

        let maxSamples = (min(Int(available), destination.count) / channels) * channels
        guard maxSamples > 0 else {
            return (0, hadDiscontinuity)
        }

        let start = Int(r) & mask
        let firstPart = min(maxSamples, capacity - start)
        dstBase.update(from: storage.advanced(by: start), count: firstPart)
        let remaining = maxSamples - firstPart
        if remaining > 0 {
            dstBase.advanced(by: firstPart).update(from: storage, count: remaining)
        }
        readIndex.store(r &+ UInt64(maxSamples), ordering: .sequentiallyConsistent)
        return (maxSamples, hadDiscontinuity)
    }

    /// Consumer thread (when producer is stopped or switching streams): discards queued samples.
    package func resetConsumer() {
        let w = writeIndex.load(ordering: .sequentiallyConsistent)
        readIndex.store(w, ordering: .sequentiallyConsistent)
        observedDiscontinuity = discontinuityEpoch.load(ordering: .sequentiallyConsistent)
    }
}
