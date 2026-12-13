import GlassActTestSupport
import Testing
@testable import GlassActCore

@Suite struct SystemAudioPlayoutTests {
    private typealias Block = SystemAudioPlayout.Block
    private final class Fixture {
        let playout: SystemAudioPlayout
        private let packet: [UInt8]
        private var pcm = [Float](repeating: 0, count: SystemAudioCodec.opus.samples)

        init() throws {
            playout = try #require(SystemAudioPlayout(codec: .opus))
            let encoder = try #require(SystemAudioEncoder(codec: .opus))
            var compressed: [UInt8]?
            let samples = (0..<SystemAudioCodec.opus.samples).map { Float(($0 / 2) % 48) / 96 - 0.25 }
            samples.withUnsafeBufferPointer { encoder.push($0) { bytes, _ in compressed = Array(bytes) } }
            packet = try #require(compressed)
        }

        @discardableResult
        func insert(_ index: UInt32, _ now: UInt64) -> Bool {
            packet.withUnsafeBytes { playout.insert($0, index: index, nowUS: now) }
        }

        func read(_ now: UInt64) -> Block? {
            pcm.withUnsafeMutableBufferPointer { playout.read(nowUS: now, into: $0) }
        }
    }

    @Test func reorderBeforePlaybackWrapAndRejectDuplicates() throws {
        let f = try Fixture()
        #expect(f.insert(0, 1_000))
        #expect(f.insert(.max, 1_500))
        #expect(!f.insert(.max, 1_501))
        #expect(f.insert(2, 19_000))
        #expect(f.read(20_999) == nil)
        #expect(f.read(21_000) == Block(index: .max, concealed: false))
        #expect(f.read(31_000) == Block(index: 0, concealed: false))
        #expect(f.read(41_000) == Block(index: 1, concealed: true))
        #expect(!f.insert(1, 42_000))
        #expect(f.read(51_000) == Block(index: 2, concealed: false))
        #expect(!f.insert(2, 52_000))
        #expect(!f.insert(2 &+ 0x8000_0000, 52_000))
    }

    @Test func boundedLossBurstAndIdleRestart() throws {
        let f = try Fixture()
        f.insert(10, 0)
        #expect(f.read(20_000)?.index == 10)
        for i in 1...3 {
            #expect(f.read(20_000 + UInt64(i) * 10_000)?.concealed == true)
        }
        #expect(f.read(60_000) == nil)
        #expect(f.playout.deadlineUS == nil)
        #expect(!f.insert(13, 61_000))
        #expect(f.insert(50, 500_000))
        #expect(f.read(519_999) == nil)
        #expect(f.read(520_000) == Block(index: 50, concealed: false))

        f.insert(56, 540_000)
        for i in 1...3 {
            #expect(f.read(520_000 + UInt64(i) * 10_000)?.concealed == true)
        }
        #expect(f.read(560_000) == nil)
        #expect(f.playout.deadlineUS == 580_000)
        #expect(f.read(580_000) == Block(index: 56, concealed: false))
    }

    @Test func resetAndLargeJumpsDiscardStaleAudio() throws {
        let f = try Fixture()
        f.insert(1, 0)
        f.insert(2, 1_000)
        f.playout.reset()
        #expect(f.read(25_000) == nil)
        f.insert(1, 26_000)
        #expect(f.insert(1_000_000, 30_000))
        #expect(!f.insert(2, 31_000))
        #expect(f.read(46_000) == nil)
        #expect(f.read(50_000)?.index == 1_000_000)
        f.insert(1_000_001, 51_000)
        #expect(f.read(500_000) == nil)
        #expect(f.playout.deadlineUS == nil)
        #expect(!f.insert(1_000_001, 501_000))
        #expect(f.insert(1_000_002, 502_000))
        #expect(f.read(522_000)?.index == 1_000_002)
        #expect(f.read(532_000)?.concealed == true)
        #expect(f.read(700_000) == nil)
        #expect(!f.insert(1_000_003, 701_000)) // already concealed
    }

    @Test func seededLossReorderAndDuplicateArrivals() throws {
        let f = try Fixture()
        var rng = SplitMix64(seed: 255)
        var dropped = Set<UInt32>()
        var arrivals: [(UInt64, UInt32)] = []
        for index in UInt32(0)..<300 {
            // Each group of ten has at most one drop. Even an overtaken
            // predecessor arrives before its deadline.
            if index % 10 == 5 && rng.next() % 2 == 0 {
                dropped.insert(index)
                continue
            }
            let arrival = UInt64(index) * 10_000 + (index == 0 ? 0 : rng.next() % 19_000)
            arrivals.append((arrival, index))
            if rng.next() % 8 == 0 { arrivals.append((arrival + 5_000, index)) }
        }
        arrivals.sort { $0.0 < $1.0 }
        var cursor = 0
        for index in UInt32(0)..<300 {
            let now = UInt64(index) * 10_000 + 20_000
            while cursor < arrivals.count, arrivals[cursor].0 <= now {
                f.insert(arrivals[cursor].1, arrivals[cursor].0)
                cursor += 1
            }
            #expect(f.read(now) == Block(index: index, concealed: dropped.contains(index)))
        }
        #expect(!dropped.isEmpty)
    }

    @Test func reanchorOnlyShiftsOpeningDeadlineBeforeFirstRead() throws {
        let f = try Fixture()
        f.playout.reanchor(nowUS: 500_000)
        #expect(f.playout.deadlineUS == nil)

        #expect(f.insert(0, 1_000))
        #expect(f.playout.deadlineUS == 21_000)
        f.playout.reanchor(nowUS: 150_000)
        #expect(f.playout.deadlineUS == 170_000)
        #expect(f.insert(1, 151_000))
        #expect(f.read(169_999) == nil)
        #expect(f.read(170_000) == Block(index: 0, concealed: false))

        // Once playback has started, reanchor must not disturb steady-state deadlines.
        f.playout.reanchor(nowUS: 900_000)
        #expect(f.playout.deadlineUS == 180_000)
        #expect(f.read(180_000) == Block(index: 1, concealed: false))
    }
}
