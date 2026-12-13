import Foundation
import Testing
@testable import GlassActCore
import GlassActTransport
import GlassActWire

/// §3.8 and §4.6. The link clock is the only clock in these tests.
@Suite struct HighRefreshTests {
    @Test func theViewerOnlyEchoesAnOfferOnAFastScreen() throws {
        #expect(WireCaps.highRefresh == 1 << 14)
        for offer in [false, true] {
            for request in [false, true] {
                let wire = CaptureTransport()
                let viewer = ViewerEngine(transport: wire)
                viewer.requestHighRefresh = request
                viewer.requestedGeometry = (GeometryMode.virtualDisplay, 800, 600, 2)
                let caps = WireCaps.virtualDisplay | (offer ? WireCaps.highRefresh : 0)
                let hello = ControlMessage.hello(ver: WireVersion.current, width: 320, height: 240, tileSize: 64,
                                                 pixfmt: PixelFormat.bgra8sRGB, caps: caps)
                viewer.handleControl(Data(hello.encoded()), nowUS: 1_000)
                let reply = try #require(controlMessages(wire.sentControl).first)
                guard case let .helloOK(_, bits, mode, _, _, _) = reply else {
                    Issue.record("missing HELLO_OK")
                    return
                }
                #expect(mode == GeometryMode.virtualDisplay)
                #expect((bits & WireCaps.highRefresh != 0) == (offer && request))

                let host = HostEngine(width: 320, height: 240, transport: CaptureTransport())
                host.extraHelloCaps = caps
                var rateAtResize: Int?
                host.onResizeRequested = { [weak host] _, _, _, _ in rateAtResize = host?.captureFramesPerSecond }
                host.start(nowUS: 0)
                host.handleControlMessage(reply, nowUS: 2_000)
                #expect(rateAtResize == (offer && request ? 120 : 60))
                #expect(host.state == .helloSent)
            }
        }
    }

    @Test func anUnsolicitedBitDoesNotRaiseCaptureRate() {
        let host = HostEngine(width: 320, height: 240, transport: CaptureTransport())
        host.start(nowUS: 0)
        host.handleControlMessage(.helloOK(ver: WireVersion.current, caps: WireCaps.highRefresh,
                                           geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 0), nowUS: 1)
        #expect(host.state == .running)
        #expect(!host.highRefreshNegotiated)
        #expect(host.captureFramesPerSecond == 60)
    }

    @Test func pauseResizeAndResumeUseTheNegotiatedCeiling() {
        for high in [false, true] {
            let h = Harness(highRefresh: high)
            #expect(h.host.captureFramesPerSecond == (high ? 120 : 60))
            h.viewer.setContentPaused(true)
            h.run(untilUS: h.now + 10_000)
            #expect(h.host.captureFramesPerSecond == 1)
            h.reconfigure(width: 640, height: 480)
            #expect(h.host.captureFramesPerSecond == 1)
            #expect(h.host.highRefreshNegotiated == high)
            h.viewer.setContentPaused(false)
            h.run(untilUS: h.now + 10_000)
            #expect(h.host.captureFramesPerSecond == (high ? 120 : 60))
            h.viewer.requestHighRefresh = false
            h.reconfigure(width: 320, height: 240)
            #expect(h.host.captureFramesPerSecond == 60)
        }
    }

    @Test func fastCapturesCannotExhaustTheQuietWindow() {
        for hz in [60, 90, 120] {
            let h = Harness(width: 512, height: 512, video: true, highRefresh: true)
            h.host.crispLANMotionGating = false
            h.encodeFrame()
            let start = h.now
            for i in 1..<(hz * 2) {
                h.run(untilUS: start + UInt64(i) * 1_000_000 / UInt64(hz))
                h.encodeFrame(dirtyRects: [])
            }
            h.run(untilUS: start + 2_099_999)
            #expect(h.host.activeVideoRegionCount == 1)
            h.run(untilUS: start + 2_100_000)
            #expect(h.host.activeVideoRegionCount == 0)
            #expect(!h.host.canReformVideo(nowUS: h.now + 49_999))
            #expect(h.host.canReformVideo(nowUS: h.now + 50_000))
            #expect(!h.host.recentlyDissolvedMotion(nowUS: h.now + 50_000))
            #expect(h.settle(maxSimMS: 5_000))
            #expect(h.canvasMatchesFrame())
        }
    }

    @Test func coldLANStillWaitsFourHundredMilliseconds() {
        var lan = FaultConfig()
        lan.latencyMinUS = 1_000
        lan.latencyMaxUS = 2_000
        let h = Harness(width: 512, height: 512, faults: lan, video: true, fastLink: true, highRefresh: true)
        h.encodeFrame()
        let start = h.now
        #expect(h.host.effectiveRegionQuietUSLimit(nowUS: start) == 400_000)
        for i in 1...47 {
            h.run(untilUS: start + UInt64(i) * 1_000_000 / 120)
            h.encodeFrame(dirtyRects: [])
        }
        h.run(untilUS: start + 399_999)
        #expect(h.host.activeVideoRegionCount == 1)
        h.run(untilUS: start + 400_000)
        #expect(h.host.activeVideoRegionCount == 0)
    }

    @Test func motionReformUsesWallTimeEvenWithNoCaptures() {
        let h = Harness(width: 512, height: 512, video: true, highRefresh: true)
        h.encodeFrame()
        h.host.regionFromColdStart = false
        h.host.dissolveRegion(nowUS: h.now)
        #expect(h.host.recentlyDissolvedMotion(nowUS: h.now + 2_000_000))
        #expect(!h.host.recentlyDissolvedMotion(nowUS: h.now + 2_000_001))
    }

    @Test func bandwidthPressureCannotStepTwiceAsFast() {
        let h = Harness(highRefresh: true)
        for i in 0..<60 {
            h.host.lastEncodeNowUS = UInt64(i) * 1_000_000 / 120
            h.host.notePressure(bandwidth: true, cpu: false)
            h.host.evaluateQualityPressure()
        }
        #expect(h.host.qualityLevel == 0)
        h.host.lastEncodeNowUS = 500_000
        h.host.notePressure(bandwidth: true, cpu: false)
        h.host.evaluateQualityPressure()
        #expect(h.host.qualityLevel == 1)
    }

    @Test func failedEncodesNeedHalfASecondAtHighRefresh() {
        let h = Harness(width: 512, height: 512, video: true, encoderFactory: { _ in
            SessionLifecycleTests.ConfiglessEncoder()
        }, highRefresh: true)
        h.host.crispLANMotionGating = false
        let start = h.now
        for i in 0..<60 {
            h.run(untilUS: start + UInt64(i) * 1_000_000 / 120)
            h.frame.bytes[0] &+= 1
            h.encodeFrame()
        }
        #expect(h.host.regionEmptyDeliveries > 30)
        #expect(h.host.stats.videoEncoderFailures == 0)
        h.run(untilUS: start + 500_000)
        h.frame.bytes[0] &+= 1
        h.encodeFrame()
        #expect(h.host.stats.videoEncoderFailures == 1)
        #expect(h.host.activeVideoRegionCount == 0)
    }
}
