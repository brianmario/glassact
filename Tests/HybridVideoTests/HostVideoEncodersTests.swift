import Foundation
import Testing
import GlassActCore
@testable import GlassActHybridVideo
import GlassActWire

/// The Host's choice of video encoders (§4.6): Glass Act's AV1 where it runs, HEVC alone otherwise;
/// and which Viewers AV1 may go to (§3.8).
@Suite struct HostVideoEncodersTests {
    static let queue = DispatchQueue(label: "test.host-encoders")

    @Test(arguments: [true, false])
    func theChosenAV1RunsWhereItCan(glassAct: Bool) {
        func make(_ choice: HostVideoEncoders.AV1) -> HostVideoEncoders {
            HostVideoEncoders(choice: choice, callbackQueue: Self.queue, glassActAvailable: glassAct)
        }
        let ours = make(.glassAct)
        #expect(ours.av1 == (glassAct ? .glassAct : .none))
        #expect(ours.preference == (glassAct ? [VideoCodec.av1, VideoCodec.hevc] : [VideoCodec.hevc]))
        #expect(ours.av1FromGlassAct == glassAct)
        #expect(make(.none).preference == [VideoCodec.hevc])
        #expect(!make(.none).av1FromGlassAct)
    }

    @Test func eachCodecGetsItsEncoder() {
        let hevcOnly = HostVideoEncoders(choice: .glassAct, callbackQueue: Self.queue, glassActAvailable: false)
        #expect(hevcOnly.encoder(forCodec: VideoCodec.hevc) is VTHEVCRegionEncoder)
        #expect(hevcOnly.encoder(forCodec: VideoCodec.av1) == nil)
        #expect(hevcOnly.encoder(forCodec: VideoCodec.reservedH264) == nil)
    }

    /// Glass Act's AV1 only once its kernels have compiled: before, a region takes HEVC (the
    /// engine's next codec) instead of waiting on the compile in the engine's queue.
    @Test(.enabled(if: HostVideoEncoders.glassActAvailable, "needs an Apple-silicon GPU"))
    func glassActsEncoderOnceItsKernelsHaveCompiled() async throws {
        let ours = HostVideoEncoders(choice: .glassAct, callbackQueue: Self.queue)
        #expect(ours.av1 == .glassAct)
        if !HybridRegionEncoder.isReady { #expect(ours.encoder(forCodec: VideoCodec.av1) == nil) }
        let t0 = Date()
        let ready = await withCheckedContinuation { (c: CheckedContinuation<Bool, Never>) in
            HostVideoEncoders.prepare(.glassAct) { c.resume(returning: $0) }
        }
        #expect(ready && HybridRegionEncoder.isReady)
        let again = await withCheckedContinuation { (c: CheckedContinuation<Bool, Never>) in
            HybridRegionEncoder.prepare { c.resume(returning: $0) }
        }
        #expect(again, "a later prepare hears at once")
        #expect(ours.encoder(forCodec: VideoCodec.av1) is HybridRegionEncoder)
        let summary = try #require(HostVideoEncoders.glassActReadinessSummary)
        #expect(summary.contains("mma "))
        print("HostVideoEncoders: kernels ready \(Int(Date().timeIntervalSince(t0) * 1000)) ms after prepare (\(summary))")
    }

    @Test(arguments: [true, false])
    func videoEncoderSuiteBridgeMatchesHostVideoEncoders(glassAct: Bool) {
        let suite = HostVideoEncoderSuite.glassAct(av1: .glassAct, glassActAvailable: glassAct)
        #expect(suite.videoEnabled)
        #expect(suite.av1FromGlassAct == glassAct)
        #expect(suite.preference == (glassAct ? [VideoCodec.av1, VideoCodec.hevc] : [VideoCodec.hevc]))
        #expect(suite.summary == (glassAct ? "AV1 (Glass Act) + HEVC" : "HEVC"))
        #expect(suite.encoder(forCodec: VideoCodec.hevc, callbackQueue: Self.queue) is VTHEVCRegionEncoder)
        if !glassAct {
            #expect(suite.encoder(forCodec: VideoCodec.av1, callbackQueue: Self.queue) == nil)
        }

        let noneSuite = HostVideoEncoderSuite.glassAct(av1: .none, glassActAvailable: glassAct)
        #expect(noneSuite.preference == [VideoCodec.hevc])
        #expect(!noneSuite.av1FromGlassAct)
        #expect(noneSuite.summary == "HEVC")
    }
}
