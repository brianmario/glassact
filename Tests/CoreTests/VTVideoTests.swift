import CoreMedia
import Foundation
import Testing
import GlassActWire
@testable import GlassActCore
import GlassActTestSupport

/// VideoToolbox HEVC round trip on real hardware (Apple Silicon media
/// engine). Lossy by design: the bar is structural (config on first frame,
/// sync flags, dimensions) plus a PSNR floor, never byte equality — byte
/// exactness is the dissolve repaint's job.
@Suite struct VTVideoTests {
    static func makeFrames(width: Int, height: Int, count: Int) -> [[UInt8]] {
        var rng = SplitMix64(seed: 71)
        var frames: [[UInt8]] = []
        var frame = [UInt8](repeating: 0, count: width * height * 4)
        // Photographic-ish base: smooth gradients + noise patches, then a
        // moving rect so inter frames have real motion.
        for py in 0..<height {
            for px in 0..<width {
                let o = (py * width + px) * 4
                frame[o] = UInt8((px * 255) / width)
                frame[o + 1] = UInt8((py * 255) / height)
                frame[o + 2] = UInt8(((px + py) * 255) / (width + height))
                frame[o + 3] = 255
            }
        }
        for f in 0..<count {
            let bx = (f * 16) % max(1, width - 96)
            for py in 40..<min(height, 104) {
                for px in bx..<(bx + 96) {
                    let o = (py * width + px) * 4
                    frame[o] = UInt8(truncatingIfNeeded: rng.next())
                    frame[o + 1] = UInt8(truncatingIfNeeded: rng.next())
                    frame[o + 2] = UInt8(truncatingIfNeeded: rng.next())
                }
            }
            frames.append(frame)
        }
        return frames
    }

    /// PSNR over BGR, excluding the moving noise band (rows 40..<104): random
    /// noise is information-theoretically unreproducible at any sane bitrate
    /// and would dominate the metric — the quality bar belongs on the
    /// predictable content.
    static func psnr(_ a: [UInt8], _ b: [UInt8], width: Int) -> Double {
        precondition(a.count == b.count)
        var sumSq = 0.0
        var n = 0
        for i in stride(from: 0, to: a.count, by: 4) {
            let row = (i / 4) / width
            if (40..<104).contains(row) { continue }
            for c in 0..<3 {
                let d = Double(Int(a[i + c]) - Int(b[i + c]))
                sumSq += d * d
                n += 1
            }
        }
        let mse = sumSq / Double(n)
        return mse == 0 ? .infinity : 10 * log10(255.0 * 255.0 / mse)
    }

    @Test func hevcRoundTripOnHardware() {
        let width = 640
        let height = 384
        let queue = DispatchQueue(label: "test.vt.callback")
        let encoder = VTHEVCRegionEncoder(callbackQueue: queue)

        struct Delivered {
            var data: [UInt8]
            var sync: Bool
            var config: [UInt8]?
        }
        var delivered: [Delivered] = []
        let lock = NSLock()
        let firstArrived = DispatchSemaphore(value: 0)
        let allArrived = DispatchSemaphore(value: 0)
        let frameCount = 12

        let ok = encoder.start(width: width, height: height) { data, sync, config in
            lock.lock()
            delivered.append(Delivered(data: data, sync: sync, config: config))
            let count = delivered.count
            lock.unlock()
            if count == 1 { firstArrived.signal() }
            if count == frameCount { allArrived.signal() }
        }
        #expect(ok, "VT HEVC session must start on Apple Silicon")
        guard ok else { return }

        let frames = Self.makeFrames(width: width, height: height, count: frameCount)
        for (i, frame) in frames.enumerated() {
            frame.withUnsafeBytes { encoder.encode(bgra: $0, forceSync: i == 0, timeUS: UInt64(i) * 16_667) }
        }
        #expect(allArrived.wait(timeout: .now() + 15) == .success, "encoder must deliver all frames")
        encoder.stop()

        lock.lock()
        let out = delivered
        lock.unlock()
        guard out.count == frameCount else { return }
        #expect(out[0].config != nil, "first frame must carry the parameter sets")
        #expect(out[0].sync, "first frame must be IDR")
        #expect(out.allSatisfy { !$0.data.isEmpty })
        let totalBytes = out.reduce(0) { $0 + $1.data.count }
        let rawBytes = frameCount * width * height * 4
        #expect(totalBytes < rawBytes / 10, "HEVC must be far below RAW (got \(totalBytes) of \(rawBytes))")

        // Decode side.
        let decoder = VTRegionDecoder()
        #expect(decoder.start(codec: VideoCodec.hevc, config: out[0].config ?? [],
                              width: width, height: height))
        var decodedCount = 0
        var lastPSNR = 0.0
        for (i, d) in out.enumerated() {
            decoder.decode(d.data, sync: d.sync) { pixels, bytesPerRow in
                decodedCount += 1
                lastPSNR = Self.psnr(frames[i], tightPixels(pixels, bytesPerRow: bytesPerRow,
                                                       width: width, height: height), width: width)
            }
        }
        decoder.stop()
        #expect(decodedCount == frameCount, "every frame must decode")
        #expect(decoder.stats.submitted == UInt64(frameCount))
        #expect(decoder.stats.delivered == UInt64(frameCount))
        #expect(decoder.stats.stalls == 0)
        #expect(decoder.stats.rebuilds == 0)
        #expect(lastPSNR > 30, "decoded quality on predictable content must be high (PSNR \(lastPSNR))")

        // Corrupt frame mid-stream must trigger rebuild, drop non-sync frames,
        // and recover cleanly on the next real IDR sync frame.
        let recovery = VTRegionDecoder()
        #expect(recovery.start(codec: VideoCodec.hevc, config: out[0].config ?? [],
                               width: width, height: height))
        #expect(recovery.decode(out[0].data, sync: true) { _, _ in })
        #expect(!recovery.decode([0x00, 0x00, 0x00, 0x04, 0xFF, 0xFF, 0xFF, 0xFF], sync: false) { _, _ in })
        #expect(recovery.stats.rebuilds == 1)
        let submittedAfterFail = recovery.stats.submitted
        // Non-sync frame while awaiting sync is dropped before hitting VT.
        #expect(!recovery.decode(out[1].data, sync: false) { _, _ in })
        #expect(recovery.stats.submitted == submittedAfterFail)
        // Fresh IDR recovers the rebuilt session in place.
        var recoveredPixels = false
        #expect(recovery.decode(out[0].data, sync: true) { _, _ in recoveredPixels = true })
        #expect(recoveredPixels)
        #expect(recovery.stats.delivered == 2)
        recovery.stop()

        // Wrong codec id and garbage config must be rejected cleanly.
        #expect(!VTRegionDecoder().start(codec: VideoCodec.reservedH264,
                                             config: out[0].config ?? [], width: width, height: height))
        #expect(!VTRegionDecoder().start(codec: VideoCodec.hevc,
                                             config: [3, 1, 0, 9], width: width, height: height))
    }

    /// Sync detection reads NotSync's value. The Apple silicon encoder omits
    /// the key on sync frames; the software encoder (used under Rosetta and
    /// on Macs without a hardware HEVC encoder) writes NotSync = false.
    @Test func syncFlagReadsNotSyncValue() throws {
        func sample(notSync: Bool?) throws -> CMSampleBuffer {
            var sb: CMSampleBuffer?
            #expect(CMSampleBufferCreate(allocator: nil, dataBuffer: nil, dataReady: true,
                                         makeDataReadyCallback: nil, refcon: nil, formatDescription: nil,
                                         sampleCount: 1, sampleTimingEntryCount: 0, sampleTimingArray: nil,
                                         sampleSizeEntryCount: 0, sampleSizeArray: nil, sampleBufferOut: &sb) == noErr)
            let buffer = try #require(sb)
            if let notSync {
                let attachments = try #require(CMSampleBufferGetSampleAttachmentsArray(buffer, createIfNecessary: true))
                let dict = unsafeBitCast(CFArrayGetValueAtIndex(attachments, 0), to: CFMutableDictionary.self)
                CFDictionarySetValue(dict, Unmanaged.passUnretained(kCMSampleAttachmentKey_NotSync).toOpaque(),
                                     Unmanaged.passUnretained(notSync ? kCFBooleanTrue : kCFBooleanFalse).toOpaque())
            }
            return buffer
        }
        #expect(VTHEVCRegionEncoder.isSync(try sample(notSync: nil)))
        #expect(VTHEVCRegionEncoder.isSync(try sample(notSync: false)))
        #expect(!VTHEVCRegionEncoder.isSync(try sample(notSync: true)))
    }

    /// The frame-QP ceiling can change on a running session (prefer
    /// sharpness switches it as link headroom comes and goes).
    /// Prefer Smooth Motion's speed settings are only read at a session's start, so a running
    /// stream says it needs a new one; the same setting again, or a stopped encoder, doesn't.
    @Test func latencyPriorityAppliesAtStartAndAsksForARestartAfter() {
        let encoder = VTHEVCRegionEncoder(callbackQueue: DispatchQueue(label: "vt.latency.test"))
        #expect(!encoder.setLatencyPriority(false))
        #expect(encoder.start(width: 640, height: 360) { _, _, _ in })
        #expect(!encoder.latencyPriorityAccepted, "quality is the default")
        #expect(encoder.setLatencyPriority(true), "a running stream has to restart")
        #expect(!encoder.setLatencyPriority(false), "back to what it runs with")
        encoder.stop()
        #expect(!encoder.setLatencyPriority(true), "nothing runs")
        #expect(encoder.start(width: 640, height: 360) { _, _, _ in })
        #expect(encoder.latencyPriorityAccepted)
        #expect(!encoder.setLatencyPriority(true))
        encoder.stop()
    }

    @Test func aRunningStreamRestartsForANewMaxFrameQP() {
        let encoder = VTHEVCRegionEncoder(callbackQueue: DispatchQueue(label: "vt.qp.test"))
        #expect(encoder.start(width: 640, height: 360) { _, _, _ in })
        #expect(encoder.maxFrameQPAccepted, "the default ceiling applies at start")
        encoder.setMaxFrameQP(HostEngine.sharpMaxFrameQP)
        #expect(encoder.maxFrameQP == HostEngine.sharpMaxFrameQP)
        #expect(encoder.pendingMaxFrameQPChange == 0, "nothing encoded yet: this stream takes it")
        let frame = [UInt8](repeating: 128, count: 640 * 360 * 4)
        frame.withUnsafeBytes { encoder.encode(bgra: $0, forceSync: true, timeUS: 0) }
        #expect(encoder.pendingMaxFrameQPChange == 0)
        encoder.setMaxFrameQP(nil)
        #expect(encoder.maxFrameQP == VTHEVCRegionEncoder.defaultMaxFrameQP)
        #expect(encoder.pendingMaxFrameQPChange == VTHEVCRegionEncoder.defaultMaxFrameQP - HostEngine.sharpMaxFrameQP, "a running stream has to restart")
        encoder.setMaxFrameQP(HostEngine.sharpMaxFrameQP)
        #expect(encoder.pendingMaxFrameQPChange == 0, "back to what it runs with")
        encoder.setMaxFrameQP(nil)
        encoder.stop()
        #expect(encoder.pendingMaxFrameQPChange == 0, "nothing runs")
    }

    @Test func av1ConfigAndTenBitHardwareProbeAgree() throws {
        // 8-bit probe sequence header produces 0x0C; 10-bit probe sequence header produces 0x4C.
        let seq8 = Array(VTRegionDecoder.probeAV1C.dropFirst(4))
        let seq10 = Array(VTRegionDecoder.probeAV1C_10Bit.dropFirst(4))
        let built8 = try #require(AV1Config.build(sequenceHeaderOBU: seq8))
        let built10 = try #require(AV1Config.build(sequenceHeaderOBU: seq10))
        #expect(built8 == VTRegionDecoder.probeAV1C)
        #expect(built8[2] == 0x0C)
        #expect(built10 == VTRegionDecoder.probeAV1C_10Bit)
        #expect(built10[2] == 0x4C)
        // On Apple silicon M3+ (where hardware AV1 exists), 10-bit hardware AV1 probe succeeds too.
        if VTRegionDecoder.canDecodeAV1 {
            #expect(VTRegionDecoder.canDecodeAV1_10Bit, "M3+ hardware AV1 must support 10-bit Main Profile")
        } else {
            #expect(!VTRegionDecoder.canDecodeAV1_10Bit)
        }
    }
}
