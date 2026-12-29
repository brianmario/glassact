import GlassActTestSupport
import GlassActWire
import Testing
@testable import GlassActCore

/// Prefer Smooth Motion makes a still `GSC4` picture exact sooner (`HostEngine.losslessSettleQuietUS`, §4.6).
@Suite struct SmoothSettleTests {
    /// `GSC4` as the engine sees it: owes exact slices after any other frame, and learns what is left from each.
    final class SettlingEncoder: VideoRegionEncoder {
        let codecID = VideoCodec.gsc4
        let supportsInStreamLosslessSettle = true
        private(set) var needsLosslessSettle = false
        private(set) var remainingInexactSuperblocks32 = 0
        /// Inexact superblocks a frame of motion leaves.
        var left = 0
        /// Budgets asked for since the last frame of motion, and when.
        private(set) var slices: [(budget: Int, us: UInt64)] = []
        var now: () -> UInt64 = { 0 }
        private var armed: Int?, owed = 0, first = true
        private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?

        func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
            (self.onFrame, first) = (onFrame, true)
            return true
        }
        func armProgressiveLosslessSettle(maxWakeSuperblocks32: Int) -> Bool {
            armed = maxWakeSuperblocks32
            slices.append((maxWakeSuperblocks32, now()))
            return true
        }
        func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
            if let budget = armed {
                owed = max(0, owed - budget)
                remainingInexactSuperblocks32 = owed
            } else {
                (owed, remainingInexactSuperblocks32, slices) = (left, 1, [])
            }
            (armed, needsLosslessSettle) = (nil, owed > 0)
            let config: [UInt8]? = first ? [0x47, 0x53, 0x43, 0x34, 1, 8, 1, 0] : nil
            let sync = first || forceSync
            first = false
            onFrame?([0x47, 0x53, 0x43, 0x34], sync, config)
        }
        func stop() { onFrame = nil }
    }

    final class BlindDecoder: VideoRegionDecoder {
        func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool { true }
        func decode(_ data: [UInt8], sync: Bool, onPixels: (UnsafeRawBufferPointer, Int) -> Void) -> Bool { true }
        func stop() {}
    }

    /// Plays motion that leaves `left` superblocks inexact, then holds still. Slices as (budget, ms after the
    /// last change).
    private func settle(left: Int, smooth: Bool, sharp: Bool = false, stillMS: Int = 1500)
        -> (slices: [(budget: Int, ms: Int)], full: Int) {
        var rng = SplitMix64(seed: 1229)
        let encoder = SettlingEncoder()
        let h = Harness(width: 1920, height: 1152, video: true,
                        hostCodecs: [VideoCodec.gsc4], viewerCodecs: [VideoCodec.gsc4],
                        encoderFactory: { _ in encoder }, decoderFactory: { BlindDecoder() })
        encoder.now = { h.now }
        encoder.left = left
        h.host.applyQualityPolicy(scalePct: 100, floor: QualityFloor.automatic, preferSharpness: sharp,
                                  preferSmoothness: smooth)
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        var last: UInt64 = 0
        for _ in 0..<30 {
            h.frame.fillRect(x: 0, y: 0, w: 1024, h: 768, &rng)
            last = h.now
            h.encodeFrame()
            h.run(untilUS: h.now + 16_667)
        }
        #expect(h.host.activeVideoCodec == VideoCodec.gsc4, "setup")
        for _ in 0..<(stillMS * 60 / 1000) {
            h.encodeFrame(dirtyRects: [])
            h.run(untilUS: h.now + 16_667)
        }
        let full = h.host.progressiveLosslessSettleSliceBudget(slotIndex: 0)
        return (encoder.slices.map { ($0.budget, Int(($0.us &- last) / 1000)) }, full)
    }

    /// Little to send: exact within a few slices of 300 ms, the first a small one.
    @Test func aSmallSettleFinishesAtOnce() {
        let probe = settle(left: 40, smooth: true)
        #expect(probe.slices.count >= 1)
        let (slices, full) = settle(left: probe.full, smooth: true)
        #expect(slices.first.map { (300..<340).contains($0.ms) } == true, "\(slices)")
        #expect(slices.first?.budget == max(32, full / HostEngine.smoothSettleFirstSliceDivisor))
        #expect(slices.count == 2 && slices.last.map { $0.ms < 420 } == true, "\(slices)")
    }

    /// Much to send: one small slice, then nothing until the screen has been still as long as ever.
    @Test func aLargeSettleWaitsAfterItsFirstSlice() {
        let full = settle(left: 40, smooth: true).full
        let (slices, _) = settle(left: 6 * full, smooth: true)
        #expect(slices.first.map { (300..<340).contains($0.ms) } == true, "\(slices)")
        #expect(slices.count > 3)
        #expect(slices.dropFirst().allSatisfy { $0.ms >= 700 }, "\(slices)")
        #expect(slices.dropFirst().prefix(3).last.map { $0.ms < 900 } == true, "60 ms apart, not 120: \(slices)")
    }

    /// Motion that resumes within 700 ms has cost one small slice.
    @Test func aShortPauseCostsOneSmallSlice() {
        let full = settle(left: 40, smooth: true).full
        #expect(settle(left: 6 * full, smooth: true, stillMS: 600).slices.count == 1)
    }

    /// Balanced and Prefer Sharpness keep 700 ms, full slices and 120 ms between them.
    @Test func otherPreferencesSettleAsBefore() {
        for sharp in [false, true] {
            let full = settle(left: 40, smooth: false, sharp: sharp).full
            let (slices, _) = settle(left: 3 * full, smooth: false, sharp: sharp)
            let small = settle(left: 3 * full, smooth: true).slices[0].budget
            #expect(slices.count == 3 && small == max(32, slices[0].budget / HostEngine.smoothSettleFirstSliceDivisor), "\(slices)")
            #expect(slices.first.map { (700..<740).contains($0.ms) } == true, "\(slices)")
            #expect(zip(slices, slices.dropFirst()).allSatisfy { $1.ms - $0.ms >= 119 }, "\(slices)")
        }
    }
}
