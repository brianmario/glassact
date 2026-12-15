import AV1Core
import Foundation
@testable import GlassActAV1
import Metal
import Testing
import libaom

/// Per-picture `AV1HybridEncoder.EffortProfile` (adaptive Tier 0 / Tier 1 / Tier 2), mid-stream
/// tier transitions, sub-900-SB learned pruning, fast key frames, and `compileKernels(includeGeneral: false)`.
@Suite(.serialized, .enabled(if: AV1ShaderSource.hasCapableGPU && glassact_aom_available() != 0,
                             "needs an Apple-silicon GPU and libaom"))
struct EffortProfileTests {
    private static func decodeWithAOM(_ obus: [[UInt8]], width: Int, height: Int) throws {
        guard let dec = glassact_aom_dec_create(2) else { throw AV1HybridEncoder.Failure.encode("no aom decoder") }
        defer { glassact_aom_dec_destroy(dec) }
        for (i, obu) in obus.enumerated() {
            var out = glassact_aom_frame()
            let rc = obu.withUnsafeBufferPointer { glassact_aom_dec_decode(dec, $0.baseAddress, $0.count, &out) }
            try #require(rc == 0, "libaom failed on frame \(i) (rc=\(rc))")
            #expect(Int(out.width) == width && Int(out.height) == height)
        }
    }

    private static func decodeWithOwn(_ obus: [[UInt8]], width: Int, height: Int) throws {
        guard let dec = av1g_decoder_create(2) else { throw AV1HybridEncoder.Failure.encode("no own decoder") }
        defer { av1g_decoder_destroy(dec) }
        var pic = av1g_dec_picture()
        for (i, obu) in obus.enumerated() {
            let rc = obu.withUnsafeBufferPointer { av1g_decoder_decode(dec, $0.baseAddress, $0.count, &pic, nil, 0) }
            try #require(rc == AV1G_OK, "own decoder failed on frame \(i) (rc=\(rc))")
            #expect(Int(pic.width) == width && Int(pic.height) == height)
        }
    }

    /// A single stream switching mid-flight across Tier 0 (nil) → Tier 1 (.fast) → Tier 2 (.fastest) → Tier 1 → Tier 0,
    /// including a fast key frame and non-multiple-of-64 dimensions under 900 superblocks (920×594 = 150 SBs,
    /// and 1280×720 = 240 SBs where learned pruning activates at Tier 1/2), decodes cleanly in both libaom
    /// and Glass Act's own decoder.
    @Test(arguments: [(920, 594), (1280, 720)])
    func midStreamTierSwitchesAndFastKeyFramesDecodeCleanly(width: Int, height: Int) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let encoder = try AV1HybridEncoder(device: device)
        try encoder.compileKernels(includeGeneral: false)
        encoder.interFrames = true
        encoder.returnsPlanes = false
        encoder.tiling = (2, 0)

        let pictures = HybridStreamTests.pictures(10, width: width, height: height, seed: 0xA11CE)
        let profiles: [AV1HybridEncoder.EffortProfile?] = [
            .fast,     // frame 0: fast key frame
            .fast,     // frame 1: Tier 1 inter (run 1)
            .fast,     // frame 2: Tier 1 inter (run 2 → runShapeMask 0x1240 + runModeEps 0.60)
            .fastest,  // frame 3: mid-stream switch to Tier 2
            .fastest,  // frame 4: Tier 2 inter
            .fastest,  // frame 5: forced fastest key frame (mid-stream)
            .fast,     // frame 6: step down to Tier 1
            nil,       // frame 7: step down to Tier 0 (standard)
            nil,       // frame 8: Tier 0 inter
            .fastest,  // frame 9: jump straight 0 → 2
        ]

        let done = DispatchSemaphore(value: 0)
        final class Collector: @unchecked Sendable {
            let lock = NSLock()
            var frames: [Int: AV1HybridEncoder.Frame] = [:]
            var errors: [any Error] = []
        }
        let collector = Collector()
        encoder.startStream { index, result in
            collector.lock.withLock {
                switch result {
                case let .success(frame): collector.frames[index] = frame
                case let .failure(error): collector.errors.append(error)
                }
            }
            done.signal()
        }
        for i in pictures.indices {
            encoder.submit(pictures[i], qindex: 96, forceKey: i == 5, effort: profiles[i])
        }
        for _ in pictures.indices {
            try #require(done.wait(timeout: .now() + 20) == .success)
        }
        encoder.endStream()

        try #require(collector.errors.isEmpty, "encode errors: \(collector.errors)")
        let ordered = try pictures.indices.map { try #require(collector.frames[$0]) }
        let obus = ordered.map(\.obu)
        try Self.decodeWithAOM(obus, width: width, height: height)
        try Self.decodeWithOwn(obus, width: width, height: height)

        // Frame 0 (fast key, delta -8): q = 96 - 8 = 88; Frame 5 (fastest key, delta 0): q = 96
        #expect(ordered[0].timing.qindex == 88)
        #expect(ordered[5].timing.qindex == 96)
        // Frame 3 (fastest inter, delta +12): q = 96 + 12 = 108
        #expect(ordered[3].timing.qindex == 108)
        #expect(ordered[3].timing.fast)
    }

    /// `compileKernels(includeGeneral: false)` produces bit-identical output to `compileKernels(includeGeneral: true)`
    /// for the hybrid encoder's default `.turbo` preset, and lazy `reconPipeline()` still works on `AV1MetalEncoder.encode`.
    @Test func fixedOnlyCompileMatchesFullCompileAndLazyReconWorks() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let pictures = HybridStreamTests.pictures(4, width: 640, height: 360, seed: 0xBEEF)

        func run(includeGeneral: Bool) throws -> [[UInt8]] {
            let e = try AV1HybridEncoder(device: device)
            try e.compileKernels(includeGeneral: includeGeneral)
            e.interFrames = true
            e.tiling = (1, 0)
            var out: [[UInt8]] = []
            try e.encode(count: pictures.count, qindex: 80, picture: { pictures[$0] }, output: { _, f in out.append(f.obu) })
            return out
        }
        #expect(try run(includeGeneral: false) == run(includeGeneral: true))

        // Lazy `k_recon` compilation still works when `AV1MetalEncoder.encode` (GPU closed loop) is called.
        let metal = try AV1MetalEncoder(device: device)
        let p = pictures[0]
        let encoded = try p.y.withUnsafeBufferPointer { y in
            try p.u.withUnsafeBufferPointer { u in
                try p.v.withUnsafeBufferPointer { v in
                    try metal.encode(y: y.baseAddress!, u: u.baseAddress!, v: v.baseAddress!,
                                     width: p.width, height: p.height, qindex: 80)
                }
            }
        }
        #expect(encoded.reconstruction.count == 3 && !encoded.blocks.isEmpty)
    }
}
