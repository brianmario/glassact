import Foundation
import Testing
import GlassActWire
@testable import GlassActCore
@testable import GlassActLibaom
import GlassActTestSupport

/// Software AV1 (vendored libaom, arm64) through the region codec
/// interfaces. Lossy like HEVC: the bar is structural (the av1C config on
/// the first frame, a key frame first, one delivery per submit) plus a PSNR
/// floor; byte exactness is the dissolve repaint's job.
@Suite(.enabled(if: AOMRegionEncoder.isAvailable, "libaom is arm64 only"))
struct AOMVideoTests {
    struct Delivered {
        var data: [UInt8]
        var sync: Bool
        var config: [UInt8]?
    }

    /// Encodes `frames` and waits for every delivery. Paced like the engine
    /// (one frame in flight); unpaced, submits outrun the encoder.
    private func encode(_ frames: [[UInt8]], width: Int, height: Int, paced: Bool = true,
                        configure: (AOMRegionEncoder) -> Void = { _ in }) throws -> [Delivered] {
        let encoder = AOMRegionEncoder(callbackQueue: DispatchQueue(label: "test.av1.callback"))
        var delivered: [Delivered] = []
        let lock = NSLock()
        let arrived = DispatchSemaphore(value: 0)
        try #require(encoder.start(width: width, height: height) { data, sync, config in
            lock.withLock { delivered.append(Delivered(data: data, sync: sync, config: config)) }
            arrived.signal()
        })
        configure(encoder)
        var waited = 0
        for (i, frame) in frames.enumerated() {
            frame.withUnsafeBytes { encoder.encode(bgra: $0, forceSync: false, timeUS: UInt64(i) * 16_667) }
            if paced {
                #expect(arrived.wait(timeout: .now() + 30) == .success, "frame \(i) must be delivered")
                waited += 1
            }
        }
        while waited < frames.count {
            #expect(arrived.wait(timeout: .now() + 30) == .success, "the encoder must deliver every frame")
            waited += 1
        }
        encoder.stop()
        return lock.withLock { delivered }
    }

    @Test func av1RoundTrip() throws {
        let width = 640, height = 384, count = 12
        let frames = VTVideoTests.makeFrames(width: width, height: height, count: count)
        let out = try encode(frames, width: width, height: height)
        try #require(out.count == count)
        let config = try #require(out[0].config, "the first frame carries the av1C record")
        #expect(out.dropFirst().allSatisfy { $0.config == nil })
        #expect(out[0].sync, "the first frame is a key frame, though nobody forced it")
        #expect(out.dropFirst().allSatisfy { !$0.sync }, "no periodic key frames")
        #expect(out.allSatisfy { !$0.data.isEmpty })
        // av1C: marker and version, profile 0, 8-bit 4:2:0, then the sequence
        // header OBU (type 1).
        #expect(config[0] == 0x81 && config[1] >> 5 == 0 && config[2] & 0x7F == 0x0C)
        #expect((config[4] >> 3) & 0x0F == 1)

        let decoder = AOMRegionDecoder()
        try #require(decoder.start(codec: VideoCodec.av1, config: config, width: width, height: height))
        var decoded = 0
        var lastPSNR = 0.0
        for (i, d) in out.enumerated() {
            decoder.decode(d.data, sync: d.sync) { pixels, bytesPerRow in
                decoded += 1
                lastPSNR = VTVideoTests.psnr(frames[i], tightPixels(pixels, bytesPerRow: bytesPerRow,
                                                                    width: width, height: height), width: width)
            }
        }
        decoder.stop()
        #expect(decoded == count, "every frame decodes")
        #expect(lastPSNR > 30, "predictable content decodes close to the source (PSNR \(lastPSNR))")
        #expect(!AOMRegionDecoder().start(codec: VideoCodec.hevc, config: config, width: width, height: height))
    }

    /// What the Viewer actually runs: libaom's stream through VideoToolbox's
    /// hardware AV1 decoder (M3 and later), with the av1C record as the
    /// format description, exactly as VIDEO_START carries it.
    @Test(.enabled(if: VTRegionDecoder.canDecodeAV1, "needs hardware AV1 decode (M3 or later)"))
    func hardwareDecodesTheEncodersStream() throws {
        let width = 640, height = 384, count = 12
        let frames = VTVideoTests.makeFrames(width: width, height: height, count: count)
        let out = try encode(frames, width: width, height: height)
        let decoder = VTRegionDecoder()
        try #require(decoder.start(codec: VideoCodec.av1, config: try #require(out.first?.config),
                                   width: width, height: height))
        var decoded = 0
        var lastPSNR = 0.0
        for (i, d) in out.enumerated() {
            decoder.decode(d.data, sync: d.sync) { pixels, bytesPerRow in
                decoded += 1
                lastPSNR = VTVideoTests.psnr(frames[i], tightPixels(pixels, bytesPerRow: bytesPerRow,
                                                                    width: width, height: height), width: width)
            }
        }
        decoder.stop()
        #expect(decoded == count, "every frame decodes in hardware")
        #expect(lastPSNR > 30, "PSNR \(lastPSNR)")
        #expect(VTRegionDecoder.supportedCodecs(av1: true) == [VideoCodec.av1, VideoCodec.hevc])
        #expect(VTRegionDecoder.supportedCodecs(av1: false) == [VideoCodec.hevc])
    }

    /// The probe's built-in av1C is what the vendored libaom writes for a
    /// 64×64 stream, so it stays a stream this decoder would really get.
    @Test func theDecodeProbeIsLibaomsRecord() throws {
        let encoder = AOMRegionEncoder(callbackQueue: DispatchQueue(label: "test.av1.probe"))
        var config: [UInt8]?
        let arrived = DispatchSemaphore(value: 0)
        try #require(encoder.start(width: 64, height: 64) { _, _, record in
            if let record { config = record }
            arrived.signal()
        })
        let frame = [UInt8](repeating: 128, count: 64 * 64 * 4)
        frame.withUnsafeBytes { encoder.encode(bgra: $0, forceSync: true, timeUS: 0) }
        #expect(arrived.wait(timeout: .now() + 30) == .success)
        encoder.stop()
        #expect(config == VTRegionDecoder.probeAV1C)
    }

    /// The engine's pacing counts one delivery per submit, so a starved
    /// buffer pool still answers (with an empty frame).
    @Test func everySubmitIsAnswered() throws {
        let width = 320, height = 192
        let frames = VTVideoTests.makeFrames(width: width, height: height, count: 40)
        let out = try encode(frames, width: width, height: height, paced: false)
        #expect(out.count == frames.count)
        #expect(out.contains { !$0.data.isEmpty })
    }

    /// A lower quality level and a link cap spend fewer bytes; a tighter
    /// frame-QP ceiling spends more.
    @Test func rateControlFollowsTheEngine() throws {
        let width = 640, height = 384
        let frames = VTVideoTests.makeFrames(width: width, height: height, count: 30)
        func bytes(_ configure: @escaping (AOMRegionEncoder) -> Void) throws -> Int {
            try encode(frames, width: width, height: height, configure: configure).reduce(0) { $0 + $1.data.count }
        }
        let base = try bytes { _ in }
        let capped = try bytes { $0.setBitrateCap(400_000) }
        let lowest = try bytes { $0.setQualityLevel(3) }
        #expect(capped < base, "cap \(capped) vs \(base)")
        #expect(lowest < base, "level 3 \(lowest) vs \(base)")
    }

    /// Smooth motion replaces the frame-QP mapping with its own looser
    /// ceiling and aims higher; off, both come back, under whatever ceiling
    /// the engine set meanwhile.
    @Test func smoothMotionLoosensTheCeilingAndAimsHigher() {
        let encoder = AOMRegionEncoder(callbackQueue: DispatchQueue(label: "test.av1.callback"))
        let target = AOMRegionEncoder.target(base: 20_000_000, level: 0, cap: nil) // the unstarted base
        #expect(encoder.maxQuantizer == 42)
        #expect(encoder.aimedBitrate == target * encoder.targetPercent / 100)
        encoder.setSmoothMotion(true)
        encoder.setMaxFrameQP(HostEngine.smoothMaxFrameQP)
        #expect(encoder.maxQuantizer == encoder.smoothQuantizerCeiling)
        #expect(encoder.aimedBitrate == target * encoder.smoothTargetPercent / 100)
        encoder.setSmoothMotion(false)
        #expect(encoder.maxQuantizer == AOMRegionEncoder.quantizer(forFrameQP: HostEngine.smoothMaxFrameQP))
        #expect(encoder.aimedBitrate == target * encoder.targetPercent / 100)
    }

    @Test func frameQPMapsOntoLibaomsScale() {
        #expect(AOMRegionEncoder.quantizer(forFrameQP: 34) == 42)
        #expect(AOMRegionEncoder.quantizer(forFrameQP: 28) == 35)
        #expect(AOMRegionEncoder.quantizer(forFrameQP: 51) == 63)
        #expect(AOMRegionEncoder.quantizer(forFrameQP: 0) == 0)
    }

    @Test func av1CRejectsWhatIsntASequenceHeader() {
        #expect(AV1Config.build(sequenceHeaderOBU: []) == nil)
        #expect(AV1Config.build(sequenceHeaderOBU: [0x12, 0x00]) == nil) // a temporal delimiter
    }
}
