import Testing
import GlassActWire
@testable import GlassActCore
import GlassActTestSupport

/// Prefer Smooth Motion asks the encoder for latency over quality (`setLatencyPriority`, §4.6).
/// VideoToolbox only reads that at a stream's start, so a live region's encoder is replaced.
@Suite struct LatencyPriorityTests {
    /// As `VTHEVCRegionEncoder`: what it started with is what it runs with.
    final class StartOnlyEncoder: VideoRegionEncoder {
        let inner: MockVideoEncoder
        let refuses: Bool
        var wanted = false, running: Bool?, stopped = false
        init(codecID: UInt8, refuses: Bool = false) {
            inner = MockVideoEncoder(codecID: codecID)
            self.refuses = refuses
        }
        var codecID: UInt8 { inner.codecID }
        func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
            guard !refuses, inner.start(width: width, height: height, onFrame: onFrame) else { return false }
            running = wanted
            return true
        }
        func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
            inner.encode(bgra: bgra, forceSync: forceSync, timeUS: timeUS)
        }
        func setLatencyPriority(_ on: Bool) -> Bool {
            wanted = on
            return running != nil && running != on
        }
        func stop() { stopped = true; inner.stop() }
    }

    final class Made { var encoders: [StartOnlyEncoder] = []; var refuse = false }

    private func session(_ made: Made) -> (Harness, SplitMix64) {
        var rng = SplitMix64(seed: 1225)
        let h = Harness(width: 640, height: 384, video: true, encoderFactory: { codec in
            let encoder = StartOnlyEncoder(codecID: codec, refuses: made.refuse)
            made.encoders.append(encoder)
            return encoder
        })
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        h.run(untilUS: h.now + 100_000)
        return (h, rng)
    }

    private func prefer(_ h: Harness, sharp: Bool = false, smooth: Bool = false) {
        h.host.applyQualityPolicy(scalePct: 100, floor: QualityFloor.automatic, preferSharpness: sharp,
                                  preferSmoothness: smooth)
    }

    /// The first region forms before the preference arrives; it follows within a second, in place,
    /// and back again.
    @Test func aLiveRegionFollowsThePreferenceInPlace() {
        let made = Made()
        var (h, rng) = session(made)
        #expect(made.encoders.map(\.running) == [false], "setup: one region, on quality")
        prefer(h, smooth: true)
        CodecUpgradeTests.motion(h, frames: 90, &rng)
        #expect(made.encoders.map(\.running) == [false, true])
        #expect(made.encoders.map(\.stopped) == [true, false])
        #expect(h.host.stats.videoLatencyRestarts == 1, "once, not every second")
        prefer(h)
        CodecUpgradeTests.motion(h, frames: 90, &rng)
        #expect(made.encoders.map(\.running) == [false, true, false])
        #expect(h.host.stats.videoLatencyRestarts == 2)
        #expect(h.host.stats.videoRegionsFormed == 1 && h.host.stats.videoRegionsDissolved == 0, "in place")
        #expect(h.viewer.stats.videoStarts == 3)
        #expect(h.viewer.stats.videoDecodeFailures == 0 && h.viewer.stats.videoDropped == 0)
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())
    }

    /// Balanced and Prefer Sharpness both encode for quality: moving between them restarts nothing.
    @Test func balancedAndSharpnessNeverRestart() {
        let made = Made()
        var (h, rng) = session(made)
        prefer(h, sharp: true)
        CodecUpgradeTests.motion(h, frames: 90, &rng)
        prefer(h)
        CodecUpgradeTests.motion(h, frames: 90, &rng)
        #expect(made.encoders.map(\.running) == [false])
        #expect(h.host.stats.videoLatencyRestarts == 0)
    }

    /// The replacement won't start: the stream there is goes on, and isn't retried every second.
    @Test func aReplacementThatWontStartLeavesTheStream() {
        let made = Made()
        var (h, rng) = session(made)
        made.refuse = true
        prefer(h, smooth: true)
        CodecUpgradeTests.motion(h, frames: 180, &rng)
        #expect(made.encoders.count == 2, "one try")
        #expect(!made.encoders[0].stopped)
        #expect(h.host.stats.videoLatencyRestarts == 0)
        #expect(h.viewer.stats.videoDecodeFailures == 0)
        #expect(h.settle())
        #expect(h.canvasMatchesFrame())
    }
}
