import Testing
import GlassActWire
@testable import GlassActCore
import GlassActTestSupport

/// Prefer Smooth Motion codes dense motion in fast HEVC and the rest in `GSC4`
/// (`HostEngine.followContentCodec`, `ContentCodecPolicy`, §4.6).
@Suite struct ContentCodecTests {
    static let (gsc4, hevc) = (VideoCodec.gsc4, VideoCodec.hevc)

    /// The mock under a real codec's id, with the frame cost the test gives it.
    final class ScriptedEncoder: VideoRegionEncoder {
        final class Script { var frameUS = 8_000, holds = false, maxFrameQP: Int?; var made: [UInt8] = [] }
        let inner: MockVideoEncoder, script: Script
        init(_ codec: UInt8, _ script: Script) {
            (inner, self.script) = (MockVideoEncoder(codecID: codec), script)
            script.made.append(codec)
        }
        var codecID: UInt8 { inner.codecID }
        var recentFrameUS: Int { codecID == VideoCodec.gsc4 ? script.frameUS : 0 }
        func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
            inner.start(width: width, height: height, onFrame: onFrame)
        }
        func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
            if !encoding { (encoding, sessionQP, sessionLatency) = (true, qp, latency) }
            if !script.holds { inner.encode(bgra: bgra, forceSync: forceSync, timeUS: timeUS) }
        }
        // As VideoToolbox: HEVC keeps what its first frame had.
        var qp: Int?, latency = false, sessionQP: Int?, sessionLatency = false, encoding = false, stopped = false
        func setMaxFrameQP(_ qp: Int?) { script.maxFrameQP = qp; self.qp = qp }
        var pendingMaxFrameQPChange: Int {
            codecID == VideoCodec.hevc && encoding && !stopped ? (qp ?? 34) - (sessionQP ?? 34) : 0
        }
        func setLatencyPriority(_ on: Bool) -> Bool {
            latency = on
            return codecID == VideoCodec.hevc && encoding && !stopped && on != sessionLatency
        }
        func stop() { stopped = true; inner.stop() }
    }

    final class AnyIDDecoder: VideoRegionDecoder {
        let inner = MockVideoDecoder()
        func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
            let id = MockVideoEncoder.mockCodecID
            return config == MockVideoEncoder.config(codecID: codec, width: width, height: height)
                && inner.start(codec: id, config: MockVideoEncoder.config(codecID: id, width: width, height: height),
                               width: width, height: height)
        }
        func decode(_ data: [UInt8], sync: Bool,
                    onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
            inner.decode(data, sync: sync, onPixels: onPixels)
        }
        func stop() { inner.stop() }
    }

    final class Session {
        let script = ScriptedEncoder.Script()
        let h: Harness
        var rng = SplitMix64(seed: 1228)
        /// 94 ms away, and never seen carrying 20 Mbit/s.
        var far = false

        /// A 640x384 region (60 tiles) on `GSC4`, on a link with room.
        init(smooth: Bool = true) {
            let script = script
            h = Harness(width: 640, height: 384, video: true,
                        hostCodecs: [gsc4, hevc], viewerCodecs: [gsc4, hevc],
                        encoderFactory: { ScriptedEncoder($0, script) }, decoderFactory: { AnyIDDecoder() })
            prefer(smooth: smooth)
            CodecUpgradeTests.roomy(h)
            h.host.updateSmoothFloor()
            h.frame.fillRandom(&rng)
            h.encodeFrame()
            h.run(untilUS: h.now + 100_000)
            #expect(h.host.activeVideoCodec == gsc4, "setup")
        }

        func prefer(smooth: Bool, sharp: Bool = false) {
            h.host.applyQualityPolicy(scalePct: 100, floor: QualityFloor.automatic, preferSharpness: sharp,
                                      preferSmoothness: smooth)
        }

        /// 60 Hz captures: motion over most of the screen, or in one tile.
        func play(ms: Int, dense: Bool) {
            for _ in 0..<(ms * 60 / 1000) {
                h.frame.fillRect(x: 0, y: 0, w: dense ? 512 : 64, h: dense ? 384 : 64, &rng)
                if far { (h.host.srttUS, h.host.linkEstimate) = (94_000, LinkEstimate()) }
                h.encodeFrame()
                h.run(untilUS: h.now + 16_667)
            }
        }

        /// Dense motion `GSC4` can't keep up with, until the region is on HEVC.
        func fallBehind() {
            script.frameUS = 24_000
            play(ms: 1500, dense: true)
            script.frameUS = 8_000
        }
        var codec: UInt8? { h.host.activeVideoCodec }
        var swaps: Int { h.host.stats.videoContentSwaps }
    }

    /// There and back in one region: the Viewer decodes all three streams, and the still screen ends exact.
    @Test func denseMotionGoesToHEVCAndACalmScreenComesBack() {
        let s = Session()
        s.play(ms: 1500, dense: true)
        #expect(s.codec == Self.gsc4 && s.swaps == 0, "GSC4 keeps up")
        #expect(s.h.host.regionMaxFrameQP == nil)
        s.fallBehind()
        #expect(s.codec == Self.hevc && s.swaps == 1)
        #expect(s.script.maxFrameQP == ContentCodecPolicy.maxFrameQP)
        #expect(s.h.host.videoRate.maxRateBytesPerSecond == VideoRateController.gsc4MaxRate, "the send rate stays GSC4's")
        s.play(ms: 3000, dense: true)
        #expect(s.codec == Self.hevc && s.swaps == 1, "the 1 Hz codec upgrade leaves it there")
        s.play(ms: 1300, dense: false)
        #expect(s.codec == Self.gsc4 && s.swaps == 2)
        #expect(s.h.host.regionMaxFrameQP == nil)
        #expect(s.script.made == [Self.gsc4, Self.hevc, Self.gsc4])
        let (host, viewer) = (s.h.host.stats, s.h.viewer.stats)
        #expect(host.videoRegionsFormed == 1 && host.videoRegionsDissolved == 0, "in place")
        #expect(viewer.videoStarts == 3 && viewer.videoDecodeFailures == 0 && viewer.videoDropped == 0)
        #expect(s.h.settle())
        #expect(s.h.canvasMatchesFrame())
    }

    /// Captures stop altogether: the region is back on `GSC4` before it would dissolve.
    @Test func aStillScreenComesBackWithoutADissolve() {
        let s = Session()
        s.fallBehind()
        s.play(ms: 1000, dense: true)
        s.h.run(untilUS: s.h.now + 1_100_000)
        #expect(s.codec == Self.gsc4 && s.swaps == 2)
        #expect(s.h.host.stats.videoRegionsDissolved == 0)
    }

    /// A map being panned rests between moves.
    @Test func aShortRestStaysOnHEVC() {
        let s = Session()
        s.fallBehind()
        for _ in 0..<4 {
            s.play(ms: 900, dense: true)
            s.play(ms: 700, dense: false)
        }
        #expect(s.codec == Self.hevc && s.swaps == 1)
    }

    /// Motion whose frames the encoder has no room for is still motion.
    @Test func skippedFramesAreNotCalm() {
        let s = Session()
        s.fallBehind()
        s.play(ms: 500, dense: true)
        s.script.holds = true // its queue fills, and later captures are skipped
        let sent = s.h.host.stats.videoFramesSent
        s.play(ms: 1500, dense: true)
        #expect(s.h.host.stats.videoFramesSent == sent && s.h.host.stats.videoEncoderFullSkips > 60, "setup")
        #expect(s.codec == Self.hevc && s.swaps == 1)
    }

    /// The report outlives its motion: it falls only with the next frame.
    @Test func aStaleReportDoesNotMoveAStillScreen() {
        let s = Session()
        s.play(ms: 500, dense: true)
        s.h.run(untilUS: s.h.now + 300_000)
        s.script.frameUS = 40_000
        s.h.run(untilUS: s.h.now + 700_000)
        #expect(s.codec == Self.gsc4 && s.swaps == 0)
    }

    @Test func otherPreferencesNeverSwap() {
        for sharp in [false, true] {
            let s = Session(smooth: false)
            s.prefer(smooth: false, sharp: sharp)
            s.script.frameUS = 40_000
            s.play(ms: 1500, dense: true)
            #expect(s.codec == Self.gsc4 && s.swaps == 0)
        }
    }

    /// A sync frame mid-motion costs most on a thin link.
    @Test func aThinLinkStaysOnGSC4() {
        let capped = Session()
        capped.h.host.rateLimit = .capped(bytesPerSecond: ContentCodecPolicy.minLinkBytesPerSecond - 1)
        let noRoom = Session()
        noRoom.h.host.linkRoom = LinkRoomPolicy()
        let far = Session()
        far.far = true
        for s in [capped, noRoom, far] {
            s.fallBehind()
            #expect(s.codec == Self.gsc4 && s.swaps == 0)
        }
    }

    @Test func turningThePreferenceOffGoesBackToGSC4() {
        let s = Session()
        s.fallBehind()
        #expect(s.codec == Self.hevc)
        s.prefer(smooth: false)
        s.play(ms: 1200, dense: true)
        #expect(s.codec == Self.gsc4 && s.swaps == 1, "by the codec upgrade")
        #expect(s.script.made == [Self.gsc4, Self.hevc, Self.gsc4], "one sync frame, not two")
    }

    /// The same cost a frame is too much at 60 captures a second and fine at 20; a film's 24 are
    /// HEVC's only once each frame costs more than HEVC's.
    @Test func theCaptureRateDecides() {
        func swapsAfter(frameUS: Int, hz: UInt64, seconds: UInt64 = 3) -> UInt64? {
            var p = ContentCodecPolicy()
            for i in 0..<(hz * seconds) {
                let now = 1_000_000 + i * 1_000_000 / hz
                p.noteCapture(changedShare: 0.6, nowUS: now)
                if p.wantsHEVC(frameUS: frameUS, nowUS: now) { return now - 1_000_000 }
            }
            return nil
        }
        #expect(swapsAfter(frameUS: 24_000, hz: 20) == nil, "photos")
        #expect(swapsAfter(frameUS: 24_000, hz: 24) == nil)
        #expect(swapsAfter(frameUS: 14_000, hz: 60) == nil, "scrolling")
        #expect((1_000_000...1_400_000).contains(swapsAfter(frameUS: 24_000, hz: 60) ?? 0), "maps, video")
        #expect((1_200_000...1_500_000).contains(swapsAfter(frameUS: 28_000, hz: 24) ?? 0), "a film")
        #expect(swapsAfter(frameUS: 40_000, hz: 10) == nil)
        #expect(swapsAfter(frameUS: 0, hz: 60) == nil, "not known yet")
    }

    /// A burst shorter than the hold doesn't move the region, however slow.
    @Test func aBurstDoesNotSwap() {
        var p = ContentCodecPolicy()
        for i in 0..<240 as Range<UInt64> {
            let now = 1_000_000 + i * 16_667
            p.noteCapture(changedShare: 0.9, nowUS: now)
            let wants = p.wantsHEVC(frameUS: i % 60 < 25 ? 60_000 : 6_000, nowUS: now)
            #expect(!wants)
        }
    }

    /// Back to back returns make the next stay longer; a long time on `GSC4` forgets that.
    @Test func quickReturnsStayLonger() {
        var p = ContentCodecPolicy()
        var now: UInt64 = 1_000_000
        for stay: UInt64 in [1, 2, 4, 8, 8] {
            p.enter(nowUS: now)
            #expect(p.stayUS == stay * 1_000_000)
            #expect(!p.isCalm(nowUS: now + p.stayUS - 1) && p.isCalm(nowUS: now + p.stayUS))
            now += p.stayUS
            p.leave(nowUS: now)
            #expect(!p.onHEVC && !p.isCalm(nowUS: now + 9_000_000))
            now += 1_000_000
        }
        now += ContentCodecPolicy.quickReturnUS
        p.enter(nowUS: now)
        #expect(p.stayUS == ContentCodecPolicy.minStayUS)
    }
}
