import Foundation
import GlassActCore
import GlassActWire
import Testing

/// `HostVideoEncoderSuite`: injectable video encoder configuration for `HostEngine`
/// and `GlassActShare` without coupling either to `GlassActHybridVideo`.
@Suite struct HostVideoEncoderSuiteTests {
    static let queue = DispatchQueue(label: "test.host-video-suite")

    @Test func tileOnlyOffersNoEncoders() {
        let suite = HostVideoEncoderSuite.tileOnly
        #expect(!suite.videoEnabled)
        #expect(suite.preference.isEmpty)
        #expect(!suite.av1FromGlassAct)
        #expect(suite.factory(callbackQueue: Self.queue) == nil)
        #expect(suite.encoder(forCodec: VideoCodec.hevc, callbackQueue: Self.queue) == nil)
        #expect(suite.encoder(forCodec: VideoCodec.av1, callbackQueue: Self.queue) == nil)
    }

    @Test func hevcOnlyOffersHEVCAndRejectsAV1() {
        let suite = HostVideoEncoderSuite.hevcOnly()
        #expect(suite.videoEnabled)
        #expect(suite.preference == [VideoCodec.hevc])
        #expect(!suite.av1FromGlassAct)
        #expect(suite.summary == "HEVC")
        let factory = suite.factory(callbackQueue: Self.queue)
        #expect(factory != nil)
        #expect(factory?(VideoCodec.hevc) is VTHEVCRegionEncoder)
        #expect(factory?(VideoCodec.av1) == nil)
    }

    @Test func customSuiteForwardsPrepareAndFactory() {
        final class Box: @unchecked Sendable {
            var prepared = false
            var gotReady = false
            var gotDetail: String?
            var requestedCodecs: [UInt8] = []
        }
        let box = Box()
        let suite = HostVideoEncoderSuite(
            preference: [VideoCodec.av1, VideoCodec.hevc],
            av1FromGlassAct: true,
            summary: "custom",
            prepare: { done in
                box.prepared = true
                done(true, "ok")
            },
            make: { codec, queue in
                box.requestedCodecs.append(codec)
                return codec == VideoCodec.hevc ? VTHEVCRegionEncoder(callbackQueue: queue) : nil
            }
        )
        suite.prepare { ready, detail in
            box.gotReady = ready
            box.gotDetail = detail
        }
        #expect(box.prepared)
        #expect(box.gotReady)
        #expect(box.gotDetail == "ok")

        let factory = suite.factory(callbackQueue: Self.queue)
        #expect(factory?(VideoCodec.av1) == nil)
        #expect(factory?(VideoCodec.hevc) is VTHEVCRegionEncoder)
        #expect(box.requestedCodecs == [VideoCodec.av1, VideoCodec.hevc])
    }
}
