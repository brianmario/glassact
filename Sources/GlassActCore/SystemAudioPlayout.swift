import GlassActWire

/// Incoming packets and playout both run on the playback queue. Only decoded
/// PCM crosses to the render callback. Local arrival time anchors the first
/// deadline. Subsequent deadlines advance by sample count, independent of
/// sender clock offset and the timing of individual arrivals.
package final class SystemAudioPlayout {
    package struct Block: Equatable {
        package let index: UInt32
        package let concealed: Bool
    }

    private static let capacity = 8
    private static let concealLimit = 3
    private let delayUS: UInt64
    private let codec: SystemAudioCodec
    private let decoder: any AudioPacketDecoder
    private let windowUS: UInt64
    private var fractionalUS: UInt64 = 0
    private var bytes: [UInt8]
    private var lengths = [Int](repeating: 0, count: capacity)
    private var next: UInt32 = 0
    private var newest: UInt32 = 0
    private var playedThrough: UInt32?
    private var consecutiveLosses = 0
    private var starting = true
    package private(set) var deadlineUS: UInt64?

    package init?(codec: SystemAudioCodec, delayUS: UInt64 = 20_000) {
        windowUS = UInt64(Self.capacity * codec.frames) * 1_000_000 / UInt64(SystemAudioCodec.sampleRate)
        guard delayUS < windowUS, let decoder = codec.makeDecoder() else { return nil }
        self.delayUS = delayUS
        self.codec = codec
        self.decoder = decoder
        bytes = [UInt8](repeating: 0, count: Self.capacity * codec.maxPacketBytes)
    }

    /// Some codecs have packet periods that are fractional microseconds.
    /// Keep the remainder so rounding never accumulates across a run.
    private func advance(from due: UInt64, packets: Int) {
        let period = UInt64(packets * codec.frames) * 1_000_000 + fractionalUS
        let rate = UInt64(SystemAudioCodec.sampleRate)
        deadlineUS = due &+ period / rate
        fractionalUS = period % rate
    }

    /// Forget a whole run, including partially decoded sound and the late
    /// packet cutoff. Call on a discontinuity, pause or session change.
    package func reset() {
        clear()
        playedThrough = nil
    }

    /// Shift the opening playout deadline forward when lazy output setup
    /// runs after the first packet arrives (only before any block is read).
    package func reanchor(nowUS: UInt64) {
        guard starting, deadlineUS != nil else { return }
        deadlineUS = nowUS &+ delayUS
    }

    private func clear() {
        decoder.reset()
        for i in lengths.indices { lengths[i] = 0 }
        starting = true
        consecutiveLosses = 0
        fractionalUS = 0
        deadlineUS = nil
    }

    private func discardBacklog() {
        // A concealed block can already be newer than the last arrival.
        // A stalled device must not reopen a slot we have already played.
        if playedThrough.map({ Serial.newer(newest, than: $0) }) ?? true {
            playedThrough = newest
        }
        clear()
    }

    @discardableResult
    package func insert(_ packet: UnsafeRawBufferPointer, index: UInt32, nowUS: UInt64) -> Bool {
        guard codec.accepts(packet) else { return false }
        if let playedThrough, !Serial.newer(index, than: playedThrough) { return false }
        if let deadlineUS {
            if nowUS >= deadlineUS, nowUS - deadlineUS >= windowUS {
                guard Serial.newer(index, than: newest) else { return false }
                discardBacklog()
            } else if Serial.newer(next, than: index) {
                // The first arrival can itself have overtaken its predecessor.
                guard starting, newest &- index < Self.capacity else { return false }
                next = index
            } else if index &- next >= Self.capacity {
                // A large jump starts a new window at the incoming packet.
                guard Serial.newer(index, than: newest) else { return false }
                discardBacklog()
            } else if Serial.newer(index, than: newest) {
                newest = index
            }
        }
        if deadlineUS == nil {
            next = index
            newest = index
            deadlineUS = nowUS &+ delayUS
        }
        let slot = Int(index) % Self.capacity
        guard lengths[slot] == 0 else { return false }
        let start = slot * codec.maxPacketBytes
        bytes.withUnsafeMutableBytes { storage in
            UnsafeMutableRawBufferPointer(rebasing: storage[start..<(start + packet.count)]).copyMemory(from: packet)
        }
        lengths[slot] = packet.count
        return true
    }

    /// Pull one block when due. Nil leaves the output unused. Once the loss
    /// budget runs out, sleep until the next queued block or a fresh arrival.
    package func read(nowUS: UInt64, into pcm: UnsafeMutableBufferPointer<Float>) -> Block? {
        guard let due = deadlineUS, nowUS >= due, pcm.count == codec.samples else { return nil }
        if nowUS - due >= windowUS {
            discardBacklog()
            return nil
        }
        let slot = Int(next) % Self.capacity
        let count = lengths[slot]
        if count == 0, consecutiveLosses == Self.concealLimit {
            // At most seven positions to inspect, regardless of the size of a gap.
            for skip in 1..<Self.capacity {
                let candidate = next &+ UInt32(skip)
                if lengths[Int(candidate) % Self.capacity] > 0 {
                    next = candidate
                    playedThrough = candidate &- 1
                    advance(from: due, packets: skip)
                    decoder.reset()
                    consecutiveLosses = 0
                    return nil
                }
            }
            clear()
            return nil
        }
        let start = slot * codec.maxPacketBytes
        let decoded = bytes.withUnsafeBytes { storage in
            let packet = UnsafeRawBufferPointer(rebasing: storage[start..<(start + count)])
            return decoder.decode(count == 0 ? nil : packet, into: pcm)
        }
        let index = next
        lengths[slot] = 0
        playedThrough = index
        next &+= 1
        starting = false
        consecutiveLosses = count == 0 ? consecutiveLosses + 1 : 0
        advance(from: due, packets: 1)
        guard decoded else { return nil }
        return Block(index: index, concealed: count == 0)
    }
}
