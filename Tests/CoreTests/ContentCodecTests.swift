import Testing
import GlassActWire
@testable import GlassActCore
import GlassActTestSupport

/// Prefer Smooth Motion codes dense motion in fast HEVC and the rest in `GSC4`
/// (`HostEngine.followContentCodec`, `ContentCodecPolicy`, §4.6).
@Suite struct ContentCodecTests {
    static let (gsc4, hevc) = (VideoCodec.gsc4, VideoCodec.hevc)

    /// The mock under a real codec's id, saying it is behind when the test says so.
    final class ScriptedEncoder: VideoRegionEncoder {
        final class Script { var behind = false, holds = false; var made: [UInt8] = [] }
        let inner: MockVideoEncoder, script: Script
        init(_ codec: UInt8, _ script: Script) {
            (inner, self.script) = (MockVideoEncoder(codecID: codec), script)
            script.made.append(codec)
        }
        var codecID: UInt8 { inner.codecID }
        var staysBehind: Bool { codecID == VideoCodec.gsc4 && script.behind }
        func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
            inner.start(width: width, height: height, onFrame: onFrame)
        }
        func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
            if !script.holds { inner.encode(bgra: bgra, forceSync: forceSync, timeUS: timeUS) }
        }
        func stop() { inner.stop() }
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

        /// A 640x384 region (60 tiles) on `GSC4`, on a link with room.
        init(smooth: Bool = true) {
            let script = script
            h = Harness(width: 640, height: 384, video: true,
                        hostCodecs: [gsc4, hevc], viewerCodecs: [gsc4, hevc],
                        encoderFactory: { ScriptedEncoder($0, script) }, decoderFactory: { AnyIDDecoder() })
            prefer(smooth: smooth)
            CodecUpgradeTests.roomy(h)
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
                h.encodeFrame()
                h.run(untilUS: h.now + 16_667)
            }
        }

        /// Dense motion `GSC4` can't keep up with, until the region is on HEVC.
        func fallBehind() {
            script.behind = true
            play(ms: 200, dense: true)
            script.behind = false
        }
        var codec: UInt8? { h.host.activeVideoCodec }
        var swaps: Int { h.host.stats.videoContentSwaps }
    }

    /// There and back in one region: the Viewer decodes all three streams, and the still screen ends exact.
    @Test func denseMotionGoesToHEVCAndACalmScreenComesBack() {
        let s = Session()
        s.play(ms: 1500, dense: true)
        #expect(s.codec == Self.gsc4 && s.swaps == 0, "GSC4 keeps up")
        s.fallBehind()
        #expect(s.codec == Self.hevc && s.swaps == 1)
        s.play(ms: 3000, dense: true)
        #expect(s.codec == Self.hevc && s.swaps == 1, "the 1 Hz codec upgrade leaves it there")
        s.play(ms: 1300, dense: false)
        #expect(s.codec == Self.gsc4 && s.swaps == 2)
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
        s.script.behind = true
        s.h.run(untilUS: s.h.now + 300_000)
        #expect(s.codec == Self.gsc4 && s.swaps == 0)
    }

    @Test func otherPreferencesNeverSwap() {
        for sharp in [false, true] {
            let s = Session(smooth: false)
            s.prefer(smooth: false, sharp: sharp)
            s.script.behind = true
            s.play(ms: 1500, dense: true)
            #expect(s.codec == Self.gsc4 && s.swaps == 0)
        }
    }

    /// A sync frame mid-motion costs most on a thin link.
    @Test func aThinLinkStaysOnGSC4() {
        let capped = Session()
        capped.h.host.rateLimit = .capped(bytesPerSecond: HostEngine.tandemMinLinkBytesPerSecond - 1)
        let noRoom = Session()
        noRoom.h.host.linkRoom = LinkRoomPolicy()
        for s in [capped, noRoom] {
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
