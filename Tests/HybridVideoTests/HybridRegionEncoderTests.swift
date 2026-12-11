import Foundation
import GlassActAV1
import GlassActCore
import GlassActHybridVideo
import GlassActLibaom
import GlassActWire
import Testing
import AV1Core

/// The hybrid behind the VideoRegionEncoder contract, as the Host's engine drives it: one delivery
/// per submit on the engine's queue, the config with the first frame, key frames on demand, and
/// regions of other sizes one after another on the one shared encoder.
@Suite(.serialized, .enabled(if: AV1ShaderSource.hasCapableGPU, "needs an Apple-silicon GPU (not a VM's paravirtual one)"))
struct HybridRegionEncoderTests {
    final class Engine: @unchecked Sendable {
        let queue = DispatchQueue(label: "test.engine")
        let delivered = DispatchSemaphore(value: 0)
        var frames: [(data: [UInt8], sync: Bool, config: [UInt8]?)] = []
    }

    static func picture(_ i: Int, width: Int, height: Int) -> [UInt8] {
        var p = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let o = (y * width + x) * 4
                // a gradient, with a band that moves and text-like stripes
                p[o] = UInt8(truncatingIfNeeded: x + i * 8)
                p[o + 1] = UInt8(truncatingIfNeeded: y * 2)
                p[o + 2] = (x / 3 + y) % 7 == 0 ? 250 : UInt8(truncatingIfNeeded: (x + y + i * 16) / 4)
                p[o + 3] = 255
            }
        }
        return p
    }

    @Test func deliversOncePerSubmitWithTheConfigFirst() throws {
        let engine = Engine()
        let encoder = HybridRegionEncoder(callbackQueue: engine.queue)
        for (width, height, n) in [(640, 360, 6), (334, 202, 4)] {
            engine.frames = []
            let started = engine.queue.sync {
                encoder.start(width: width, height: height) { data, sync, config in
                    engine.frames.append((data, sync, config))
                    engine.delivered.signal()
                }
            }
            try #require(started)
            for i in 0..<n {
                let p = Self.picture(i, width: width, height: height)
                engine.queue.sync {
                    p.withUnsafeBytes { encoder.encode(bgra: $0, forceSync: i == n - 1, timeUS: UInt64(i) * 16_667) }
                }
                // (each comes out alone: nothing after it is submitted until it does)
                #expect(engine.delivered.wait(timeout: .now() + 20) == .success, "\(width)×\(height): picture \(i) didn't come out")
            }
            engine.queue.sync { encoder.stop() }
            let frames = engine.queue.sync { engine.frames }
            try #require(frames.count == n)
            #expect(frames.allSatisfy { !$0.data.isEmpty })
            #expect(frames.map(\.sync) == (0..<n).map { $0 == 0 || $0 == n - 1 }, "\(width)×\(height): key frames \(frames.map(\.sync))")
            let config = try #require(frames[0].config, "the first frame carries no config")
            let header = try #require(AV1Config.sequenceHeaderOBU(inTemporalUnit: frames[0].data))
            #expect(config == AV1Config.build(sequenceHeaderOBU: header))
            #expect(frames.dropFirst().allSatisfy { $0.config == nil })
            // (the key frame on demand carries the region's sequence header again, unchanged)
            #expect(AV1Config.sequenceHeaderOBU(inTemporalUnit: frames[n - 1].data) == header)
        }
    }

    /// A 4:4:4 region (`chroma444`): one delivery per submit, an av1C saying High profile with
    /// no chroma subsampling (`AV1Config.build444`), 4:4:4 key and inter frames our decoder decodes
    /// (AV1Core's) with the colours the converter made: luma and chroma near the source's
    /// conversion (`YCbCr444Converter`, BT.709 full range).
    @Test func a444RegionIsHighProfileAndKeepsItsChroma() throws {
        let engine = Engine()
        let encoder = HybridRegionEncoder(callbackQueue: engine.queue, chroma444: true)
        encoder.fixedQindex = 40
        let (width, height, n) = (640, 360, 6)
        let started = engine.queue.sync {
            encoder.start(width: width, height: height) { data, sync, config in
                engine.frames.append((data, sync, config))
                engine.delivered.signal()
            }
        }
        try #require(started)
        let pictures = (0..<n).map { Self.picture($0, width: width, height: height) }
        for i in 0..<n {
            engine.queue.sync { pictures[i].withUnsafeBytes { encoder.encode(bgra: $0, forceSync: false, timeUS: UInt64(i) * 16_667) } }
            #expect(engine.delivered.wait(timeout: .now() + 20) == .success, "picture \(i) didn't come out")
        }
        engine.queue.sync { encoder.stop() }
        let frames = engine.queue.sync { engine.frames }
        try #require(frames.count == n && frames.allSatisfy { !$0.data.isEmpty })
        #expect(frames.map(\.sync) == (0..<n).map { $0 == 0 })
        let config = try #require(frames[0].config)
        let header = try #require(AV1Config.sequenceHeaderOBU(inTemporalUnit: frames[0].data))
        #expect(config == AV1Config.build444(sequenceHeaderOBU: header))
        #expect(config[1] >> 5 == 1 && config[2] & 0x7F == 0, "av1C \(config.prefix(4)): not High profile 8-bit 4:4:4")
        // (the wire's builder is untouched: it says 4:2:0 whatever the header is; stage 2's to decide)
        #expect(AV1Config.build(sequenceHeaderOBU: header)?[2] == 0x0C)
        let converter = try #require(YCbCr444Converter())
        let decoder = try #require(av1g_decoder_create(2))
        defer { av1g_decoder_destroy(decoder) }
        for (i, f) in frames.enumerated() {
            var p = av1g_dec_picture()
            try #require(f.data.withUnsafeBufferPointer { av1g_decoder_decode(decoder, $0.baseAddress, $0.count, &p, nil, 0) } == AV1G_OK,
                         "frame \(i) doesn't decode")
            #expect(p.chroma_format == UInt8(AV1G_CHROMA_444) && p.matrix_coefficients == 1 && p.color_range == 1)
            var (sy, su, sv) = ([UInt8](repeating: 0, count: width * height), [UInt8](repeating: 0, count: width * height),
                                [UInt8](repeating: 0, count: width * height))
            let ok = pictures[i].withUnsafeBytes { b in
                sy.withUnsafeMutableBytes { y in
                    su.withUnsafeMutableBytes { u in
                        sv.withUnsafeMutableBytes { v in
                            converter.convert(bgra: b, width: width, height: height, y: y.baseAddress!, u: u.baseAddress!, v: v.baseAddress!)
                        }
                    }
                }
            }
            try #require(ok)
            let src = [sy, su, sv]
            let planes = [p.planes.0, p.planes.1, p.planes.2], strides = [p.stride.0, p.stride.1, p.stride.2]
            for k in 0..<3 {
                let base = try #require(planes[k])
                var sse = 0
                for r in 0..<height { for c in 0..<width { let d = Int(base[r * Int(strides[k]) + c]) - Int(src[k][r * width + c]); sse += d * d } }
                let mse = Double(sse) / Double(width * height)
                #expect(mse < 30, "frame \(i) plane \(k): MSE \(mse) against the conversion")
            }
        }
    }

    /// A picture that fails in the encoder's stream, with two more submitted behind it, as the
    /// engine pipelines them: each gets one delivery, the failed ones empty; the next picture
    /// starts a new stream with a key frame (a decoder holding only the region's START decodes
    /// from it); and the stale failures of the old stream's later pictures, delivered after that
    /// restart, don't restart it again.
    @Test func aFailedPictureRestartsTheStreamOnceWithAKeyFrame() throws {
        let engine = Engine()
        let encoder = HybridRegionEncoder(callbackQueue: engine.queue)
        final class Once: @unchecked Sendable {
            let lock = NSLock()
            var streams = 0
        }
        let once = Once()
        encoder.configure = { e in
            // (the region's first stream only: the restart's runs `configure` again)
            e.failingPicture = once.lock.withLock { once.streams += 1; return once.streams == 1 } ? 3 : nil
        }
        let (width, height) = (640, 360)
        let pictures = (0..<8).map { Self.picture($0, width: width, height: height) }
        func submit(_ i: Int) {
            pictures[i].withUnsafeBytes { encoder.encode(bgra: $0, forceSync: false, timeUS: UInt64(i) * 16_667) }
        }
        let started = engine.queue.sync {
            encoder.start(width: width, height: height) { data, sync, config in
                engine.frames.append((data, sync, config))
                // the failure's delivery: the engine's next submit, before the old stream's later
                // failures are delivered
                if engine.frames.count == 4 { submit(6) }
                engine.delivered.signal()
            }
        }
        try #require(started)
        engine.queue.sync { for i in 0..<6 { submit(i) } }  // (0–5 in flight at once)
        for i in 0..<7 {
            try #require(engine.delivered.wait(timeout: .now() + 20) == .success, "delivery \(i) didn't come")
        }
        engine.queue.sync { submit(7) }
        try #require(engine.delivered.wait(timeout: .now() + 20) == .success, "delivery 7 didn't come")
        engine.queue.sync { encoder.stop() }
        let frames = engine.queue.sync { engine.frames }
        try #require(frames.count == 8)
        // 0–2 out, 3 failed and 4–5 behind it, 6 the restart's key frame, 7 an inter frame after it
        #expect(frames.map { !$0.data.isEmpty } == [true, true, true, false, false, false, true, true])
        #expect(frames.map(\.sync) == [true, false, false, false, false, false, true, false], "\(frames.map(\.sync))")
        #expect(frames.filter { $0.config != nil }.count == 1, "the config goes with the region's first frame only")
        let config = try #require(frames[0].config)
        let decoder = AOMRegionDecoder()
        try #require(decoder.start(codec: VideoCodec.av1, config: config, width: width, height: height))
        defer { decoder.stop() }
        for i in [6, 7] {
            #expect(decoder.decode(frames[i].data, sync: frames[i].sync) { _, _ in }, "frame \(i) doesn't decode from the restart")
        }
    }

    /// Exercises `PlanePool` recycling, incremental `I420Converter.convertRect` over partial
    /// `changed` superblock masks (plus `changed: nil` full-frame fallback), and zero-copy
    /// `PooledPlanes` handoff into `AV1MetalEncoder` on both 64×64-aligned (`640×384`) and
    /// non-aligned (`334×202`) regions, verifying decoded luma matches the converted BGRA frames.
    @Test func pooledIncrementalConversionMatchesConvertedFrames() throws {
        let converter = try #require(I420Converter(.bt709Full))
        for (width, height) in [(640, 384), (334, 202)] {
            let engine = Engine()
            let encoder = HybridRegionEncoder(callbackQueue: engine.queue)
            encoder.fixedQindex = 24
            let started = engine.queue.sync {
                encoder.start(width: width, height: height) { data, sync, config in
                    engine.frames.append((data, sync, config))
                    engine.delivered.signal()
                }
            }
            try #require(started)

            let sbCols = (width + 63) / 64, sbRows = (height + 63) / 64
            var cur = Self.picture(0, width: width, height: height)
            var snapshots: [[UInt8]] = []
            // Submit 12 frames so pooled MTLBuffers recycle multiple times across partial updates,
            // a zero-change frame, a `changed: nil` full-frame reset, and a full-frame swipe.
            for i in 0..<12 {
                var mask: [UInt8]?
                if i == 0 || i == 7 {
                    if i == 7 { cur = Self.picture(7, width: width, height: height) }
                    mask = nil
                } else if i == 4 {
                    mask = [UInt8](repeating: 0, count: sbCols * sbRows) // unchanged
                } else if i == 10 {
                    cur = Self.picture(10, width: width, height: height)
                    mask = [UInt8](repeating: 1, count: sbCols * sbRows) // >= 75 % full-frame path
                } else {
                    var m = [UInt8](repeating: 0, count: sbCols * sbRows)
                    let sc = i % sbCols, sr = (i / 2) % sbRows
                    m[sr * sbCols + sc] = 1
                    let x0 = sc * 64, y0 = sr * 64
                    let x1 = min(x0 + 64, width), y1 = min(y0 + 64, height)
                    for y in y0..<y1 {
                        for x in x0..<x1 {
                            let o = (y * width + x) * 4
                            cur[o] = UInt8(truncatingIfNeeded: x &+ i * 29)
                            cur[o + 1] = UInt8(truncatingIfNeeded: y &+ i * 17)
                            cur[o + 2] = UInt8(truncatingIfNeeded: (x ^ y) &+ i * 11)
                            cur[o + 3] = 255
                        }
                    }
                    mask = m
                }
                snapshots.append(cur)
                let frameBytes = cur
                let changedMask = mask
                engine.queue.sync {
                    frameBytes.withUnsafeBytes { raw in
                        if let changedMask {
                            changedMask.withUnsafeBufferPointer { ch in
                                encoder.encode(bgra: raw, forceSync: false, timeUS: UInt64(i) * 16_667, changed: ch)
                            }
                        } else {
                            encoder.encode(bgra: raw, forceSync: false, timeUS: UInt64(i) * 16_667, changed: nil)
                        }
                    }
                }
                try #require(engine.delivered.wait(timeout: .now() + 20) == .success, "\(width)×\(height) frame \(i) stalled")
            }
            engine.queue.sync { encoder.stop() }
            let frames = engine.queue.sync { engine.frames }
            try #require(frames.count == 12 && frames.allSatisfy { !$0.data.isEmpty })

            let decoder = try #require(av1g_decoder_create(2))
            defer { av1g_decoder_destroy(decoder) }
            var sy = [UInt8](repeating: 0, count: width * height)
            var su = [UInt8](repeating: 0, count: (width / 2) * (height / 2))
            var sv = [UInt8](repeating: 0, count: (width / 2) * (height / 2))
            for (i, f) in frames.enumerated() {
                var p = av1g_dec_picture()
                try #require(f.data.withUnsafeBufferPointer {
                    av1g_decoder_decode(decoder, $0.baseAddress, $0.count, &p, nil, 0)
                } == AV1G_OK, "\(width)×\(height) frame \(i) failed decode")
                let ok = snapshots[i].withUnsafeBytes { b in
                    sy.withUnsafeMutableBytes { y in su.withUnsafeMutableBytes { u in sv.withUnsafeMutableBytes { v in
                        converter.convert(bgra: b, width: width, height: height,
                                          y: y.baseAddress!, u: u.baseAddress!, v: v.baseAddress!)
                    } } }
                }
                try #require(ok)
                let base = try #require(p.planes.0)
                let stride = Int(p.stride.0)
                var sse = 0
                for r in 0..<height {
                    for c in 0..<width {
                        let d = Int(base[r * stride + c]) - Int(sy[r * width + c])
                        sse += d * d
                    }
                }
                let mse = Double(sse) / Double(width * height)
                #expect(mse < 25, "\(width)×\(height) frame \(i): luma MSE \(mse) too high (stale pooled buffer?)")
            }
        }
    }
}
