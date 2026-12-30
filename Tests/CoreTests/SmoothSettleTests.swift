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

    /// A `GSC4` session. Each `play` is motion that leaves `left` superblocks inexact, then a still screen;
    /// it returns the slices that asked for, as (budget, ms after the last change).
    final class Session {
        let encoder = SettlingEncoder(), h: Harness
        var rng = SplitMix64(seed: 1229)

        init(smooth: Bool = true, sharp: Bool = false) {
            let encoder = encoder
            let h = Harness(width: 1920, height: 1152, video: true,
                            hostCodecs: [VideoCodec.gsc4], viewerCodecs: [VideoCodec.gsc4],
                            encoderFactory: { _ in encoder }, decoderFactory: { BlindDecoder() })
            self.h = h
            encoder.now = { [unowned h] in h.now }
            h.host.applyQualityPolicy(scalePct: 100, floor: QualityFloor.automatic, preferSharpness: sharp,
                                      preferSmoothness: smooth)
            h.frame.fillRandom(&rng)
            h.encodeFrame()
        }

        func play(left: Int, stillMS: Int = 1500) -> [(budget: Int, ms: Int)] {
            encoder.left = left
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
            return encoder.slices.map { ($0.budget, Int(($0.us &- last) / 1000)) }
        }
    }

    /// More than the slices after the first can finish soon (the region has 2160 superblocks).
    static let much = 2000

    /// Little to send: exact within a few slices of 300 ms, every time.
    @Test func aSmallSettleFinishesAtOnce() {
        let session = Session()
        for _ in 0..<3 {
            let slices = session.play(left: 150)
            #expect(slices.first.map { (300..<340).contains($0.ms) } == true, "\(slices)")
            #expect(slices.count >= 2 && slices.allSatisfy { $0.ms < 450 }, "\(slices)")
            #expect(!session.encoder.needsLosslessSettle)
        }
    }

    /// Paging through photos: one early slice, then none on the pages after it. A picture that finishes brings
    /// the early start back.
    @Test func pagingThroughLargePicturesCostsOneEarlySlice() {
        let session = Session()
        #expect(session.play(left: Self.much, stillMS: 600).count == 1)
        for _ in 0..<2 { #expect(session.play(left: Self.much, stillMS: 600).isEmpty) }

        let slices = session.play(left: Self.much, stillMS: 3000)
        #expect(slices.first.map { (700..<740).contains($0.ms) } == true, "\(slices)")
        #expect(zip(slices, slices.dropFirst()).allSatisfy { $1.ms - $0.ms < 90 }, "60 ms apart: \(slices)")
        #expect(!session.encoder.needsLosslessSettle, "exact")
        #expect(session.play(left: 150).first.map { (300..<340).contains($0.ms) } == true)
    }

    /// It tries again after 4 s, so one large picture that never finished doesn't end the early start for good.
    @Test func theEarlyStartComesBack() {
        let session = Session()
        // A page is 1.1 s.
        let pages = (0..<6).map { _ in session.play(left: Self.much, stillMS: 600).count }
        #expect(pages == [1, 0, 0, 0, 1, 0], "\(pages)")
    }

    /// Balanced and Prefer Sharpness keep 700 ms, and 120 ms between slices.
    @Test func otherPreferencesSettleAsBefore() {
        for sharp in [false, true] {
            let session = Session(smooth: false, sharp: sharp)
            for left in [150, Self.much, 150] {
                let slices = session.play(left: left, stillMS: 3000)
                #expect(slices.count >= (left == Self.much ? 2 : 1), "\(slices)")
                #expect(slices.first.map { (700..<740).contains($0.ms) } == true, "\(slices)")
                #expect(zip(slices, slices.dropFirst()).allSatisfy { $1.ms - $0.ms >= 119 }, "\(slices)")
            }
        }
    }
}
