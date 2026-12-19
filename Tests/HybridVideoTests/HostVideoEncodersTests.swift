import Foundation
import Testing
import GlassActCore
import GlassActGSCVideo
@testable import GlassActHybridVideo
import GlassActWire

/// The Host's choice of video encoders (§4.6): Glass Act's `GSC4` (8-bit 4:4:4) and Hybrid AV1
/// where Apple-silicon Metal 3.1 GPUs run them, HEVC alone otherwise; `GLASSACT_NO_GSC4=1` kill
/// switch; and async pipeline preparation.
@Suite struct HostVideoEncodersTests {
    static let queue = DispatchQueue(label: "test.host-encoders")

    @Test(arguments: [true, false])
    func theChosenEncodersRunWhereTheyCan(glassAct: Bool) {
        func make(_ choice: HostVideoEncoders.AV1, gsc4: HostVideoEncoders.GSC4 = .glassAct,
                  gsc4Avail: Bool? = nil) -> HostVideoEncoders {
            HostVideoEncoders(choice: choice, gsc4: gsc4, callbackQueue: Self.queue,
                              glassActAvailable: glassAct, gsc4Available: gsc4Avail)
        }
        let both = make(.glassAct)
        #expect(both.av1 == (glassAct ? .glassAct : .none))
        #expect(both.gsc4 == (glassAct ? .glassAct : .none))
        #expect(both.preference == (glassAct ? [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc] : [VideoCodec.hevc]))
        #expect(both.av1FromGlassAct == glassAct)

        let av1Only = make(.glassAct, gsc4: .none)
        #expect(av1Only.preference == (glassAct ? [VideoCodec.av1, VideoCodec.hevc] : [VideoCodec.hevc]))
        #expect(av1Only.av1FromGlassAct == glassAct)

        let gsc4Only = make(.none, gsc4: .glassAct)
        #expect(gsc4Only.preference == (glassAct ? [VideoCodec.gsc4, VideoCodec.hevc] : [VideoCodec.hevc]))
        #expect(!gsc4Only.av1FromGlassAct)

        let hevcOnly = make(.none, gsc4: .none)
        #expect(hevcOnly.preference == [VideoCodec.hevc])
        #expect(!hevcOnly.av1FromGlassAct)
    }

    @Test func environmentFlagDisablesGSC4() {
        #expect(HostVideoEncoders.gsc4Available(environment: [:], gpuAvailable: true))
        #expect(HostVideoEncoders.gsc4Available(environment: ["GLASSACT_NO_GSC4": "0"], gpuAvailable: true))
        #expect(!HostVideoEncoders.gsc4Available(environment: ["GLASSACT_NO_GSC4": "1"], gpuAvailable: true))
        #expect(!HostVideoEncoders.gsc4Available(environment: [:], gpuAvailable: false))

        let disabled = HostVideoEncoders(choice: .glassAct, gsc4: .glassAct, callbackQueue: Self.queue,
                                         glassActAvailable: true, gsc4Available: false)
        #expect(disabled.gsc4 == .none)
        #expect(disabled.av1 == .glassAct)
        #expect(disabled.preference == [VideoCodec.av1, VideoCodec.hevc])
        #expect(disabled.summary == "AV1 (Glass Act) + HEVC")
        #expect(disabled.encoder(forCodec: VideoCodec.gsc4) == nil)
    }

    @Test func eachCodecGetsItsEncoder() {
        let hevcOnly = HostVideoEncoders(choice: .glassAct, callbackQueue: Self.queue, glassActAvailable: false)
        #expect(hevcOnly.encoder(forCodec: VideoCodec.hevc) is VTHEVCRegionEncoder)
        #expect(hevcOnly.encoder(forCodec: VideoCodec.av1) == nil)
        #expect(hevcOnly.encoder(forCodec: VideoCodec.gsc4) == nil)
        #expect(hevcOnly.encoder(forCodec: VideoCodec.reservedH264) == nil)
    }

    /// Glass Act's AV1 and `GSC4` encoders are offered once their Metal pipelines have compiled:
    /// before, a region takes the next codec instead of waiting on compilation on `encodeQueue`.
    @Test(.enabled(if: HostVideoEncoders.glassActAvailable, "needs an Apple-silicon GPU"))
    func glassActsEncodersOnceTheirKernelsHaveCompiled() async throws {
        let ours = HostVideoEncoders(choice: .glassAct, gsc4: .glassAct, callbackQueue: Self.queue,
                                     glassActAvailable: true, gsc4Available: GSCRegionEncoder.isAvailable)
        #expect(ours.av1 == .glassAct)
        if !HybridRegionEncoder.isReady { #expect(ours.encoder(forCodec: VideoCodec.av1) == nil) }
        if GSCRegionEncoder.isAvailable && !GSCRegionEncoder.isReady {
            #expect(ours.encoder(forCodec: VideoCodec.gsc4) == nil)
        }
        let t0 = Date()
        if GSCRegionEncoder.isAvailable {
            let gscReady = await withCheckedContinuation { (c: CheckedContinuation<Bool, Never>) in
                GSCRegionEncoder.prepare { c.resume(returning: $0) }
            }
            #expect(gscReady && GSCRegionEncoder.isReady)
            #expect(HostVideoEncoders.gsc4PreparationError == nil)
            #expect(ours.encoder(forCodec: VideoCodec.gsc4) is GSCRegionEncoder)
        }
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
        let suite = HostVideoEncoderSuite.glassAct(av1: .glassAct, gsc4: .glassAct, glassActAvailable: glassAct)
        #expect(suite.videoEnabled)
        #expect(suite.av1FromGlassAct == glassAct)
        #expect(suite.preference == (glassAct ? [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc] : [VideoCodec.hevc]))
        #expect(suite.summary == (glassAct ? "GSC4 + AV1 (Glass Act) + HEVC" : "HEVC"))
        #expect(suite.encoder(forCodec: VideoCodec.hevc, callbackQueue: Self.queue) is VTHEVCRegionEncoder)
        if !glassAct {
            #expect(suite.encoder(forCodec: VideoCodec.av1, callbackQueue: Self.queue) == nil)
            #expect(suite.encoder(forCodec: VideoCodec.gsc4, callbackQueue: Self.queue) == nil)
        }

        let noGSCSuite = HostVideoEncoderSuite.glassAct(av1: .glassAct, gsc4: .none, glassActAvailable: glassAct)
        #expect(noGSCSuite.preference == (glassAct ? [VideoCodec.av1, VideoCodec.hevc] : [VideoCodec.hevc]))
        #expect(noGSCSuite.summary == (glassAct ? "AV1 (Glass Act) + HEVC" : "HEVC"))

        let noneSuite = HostVideoEncoderSuite.glassAct(av1: .none, gsc4: .none, glassActAvailable: glassAct)
        #expect(noneSuite.preference == [VideoCodec.hevc])
        #expect(!noneSuite.av1FromGlassAct)
        #expect(noneSuite.summary == "HEVC")
    }

    @Test func gsc4StatusLineSurfacesSummaryAndCompilerDiagnostic() {
        #expect(
            HostVideoEncoders.gsc4StatusLine(
                ready: true,
                readinessSummary: "Apple M1, 2.41 s",
                preparationError: nil
            ) == "GSC4: Glass Act's 4:4:4 encoder ready (Apple M1, 2.41 s)"
        )
        #expect(
            HostVideoEncoders.gsc4StatusLine(
                ready: true,
                readinessSummary: nil,
                preparationError: nil
            ) == "GSC4: Glass Act's 4:4:4 encoder ready"
        )
        #expect(
            HostVideoEncoders.gsc4StatusLine(
                ready: false,
                readinessSummary: nil,
                preparationError: "Apple M1: pipeline 'k_enc_build_ref_hash': unsupported feature"
            ) == "GSC4: Glass Act's 4:4:4 encoder didn't start (its kernels didn't compile — Apple M1: pipeline 'k_enc_build_ref_hash': unsupported feature)"
        )
        #expect(
            HostVideoEncoders.gsc4StatusLine(
                ready: false,
                readinessSummary: nil,
                preparationError: nil
            ) == "GSC4: Glass Act's 4:4:4 encoder didn't start (its kernels didn't compile)"
        )
    }
}
