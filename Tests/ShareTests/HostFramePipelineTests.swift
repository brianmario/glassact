import CoreMedia
import CoreVideo
import Foundation
import GlassActCore
import GlassActShare
import GlassActTransport
import GlassActWire
import Testing

@Suite("HostFramePipeline")
struct HostFramePipelineTests {
    private final class StatusCollector: @unchecked Sendable {
        private let lock = NSLock()
        private var lines: [String] = []
        func append(_ line: String) { lock.withLock { lines.append(line) } }
        var all: [String] { lock.withLock { lines } }
    }

    private static func makeBGRA(width: Int, height: Int, seed: UInt8) -> [UInt8] {
        var buf = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let i = (y * width + x) * 4
                buf[i + 0] = seed &+ UInt8(x & 0xFF)
                buf[i + 1] = seed &+ UInt8(y & 0xFF)
                buf[i + 2] = seed &+ UInt8((x ^ y) & 0xFF)
                buf[i + 3] = 255
            }
        }
        return buf
    }

    private static func makeSampleBuffer(width: Int, height: Int, bgra: [UInt8]) throws -> CMSampleBuffer {
        var pixelBuffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            kCVPixelFormatType_32BGRA,
            [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary,
            &pixelBuffer
        )
        try #require(status == kCVReturnSuccess)
        let pb = try #require(pixelBuffer)
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        let dstBase = try #require(CVPixelBufferGetBaseAddress(pb))
        let dstBPR = CVPixelBufferGetBytesPerRow(pb)
        let srcBPR = width * 4
        bgra.withUnsafeBytes { src in
            guard let srcBase = src.baseAddress else { return }
            for row in 0..<height {
                memcpy(dstBase.advanced(by: row * dstBPR), srcBase.advanced(by: row * srcBPR), srcBPR)
            }
        }
        var formatDesc: CMVideoFormatDescription?
        let fmtStatus = CMVideoFormatDescriptionCreateForImageBuffer(
            allocator: kCFAllocatorDefault, imageBuffer: pb, formatDescriptionOut: &formatDesc)
        try #require(fmtStatus == noErr)
        let desc = try #require(formatDesc)
        var timing = CMSampleTimingInfo(
            duration: CMTime(value: 1, timescale: 60),
            presentationTimeStamp: CMTime(value: 10, timescale: 1000),
            decodeTimeStamp: .invalid
        )
        var sampleBuffer: CMSampleBuffer?
        let sbStatus = CMSampleBufferCreateReadyWithImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pb,
            formatDescription: desc,
            sampleTiming: &timing,
            sampleBufferOut: &sampleBuffer
        )
        try #require(sbStatus == noErr)
        return try #require(sampleBuffer)
    }

    private static func pump(
        link: InProcLink,
        host: HostEngine,
        viewer: ViewerEngine,
        startUS: UInt64,
        steps: Int = 20
    ) {
        var t = startUS
        for _ in 0..<steps {
            t += 10_000
            host.tick(nowUS: t)
            link.advance(toUS: t)
            viewer.tick(nowUS: t)
            link.advance(toUS: t)
        }
    }

    private static func makeConnectedEngines(width: Int, height: Int) -> (InProcLink, HostEngine, ViewerEngine) {
        let link = InProcLink()
        let host = HostEngine(width: width, height: height, transport: link.a, clock: { link.nowUS })
        host.assumeFastLinkForTests()
        host.extraHelloCaps = WireCaps.geometryFinal
        let viewer = ViewerEngine(transport: link.b, videoDecoders: nil, advertiseCursor: false, advertiseLossyTiles: false)
        link.a.onControl = { host.handleControl($0, nowUS: link.nowUS) }
        link.b.onControl = { viewer.handleControl($0, nowUS: link.nowUS) }
        link.b.onDatagram = { viewer.handleDatagram($0, nowUS: link.nowUS) }
        link.b.onVideo = { viewer.handleVideo($0, nowUS: link.nowUS) }
        link.establish()
        host.start(nowUS: 1_000_000)
        pump(link: link, host: host, viewer: viewer, startUS: 1_000_000, steps: 5)
        return (link, host, viewer)
    }

    @Test("ingestRawFrame drops frames until acceptsFrames is true, then delivers byte-exact pixels and static drain")
    func rawIngestAndStaticDrain() {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-pipeline-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let statuses = StatusCollector()
        let slot = LatestFrameSlot()
        let pipeline = HostFramePipeline(slot: slot, tracesDirectory: dir, onStatus: { statuses.append($0) })

        let width = 128, height = 64
        let bgra = Self.makeBGRA(width: width, height: height, seed: 19)

        // Dropped while acceptsFrames == false
        var providerCalls = 0
        bgra.withUnsafeBytes { raw in
            pipeline.ingestRawFrame(raw, bytesPerRow: width * 4, width: width, height: height, nowUS: 1_000_000) { _, _ in
                providerCalls += 1
                return nil
            }
        }
        #expect(providerCalls == 0)
        #expect(pipeline.frameCount == 0)
        #expect(pipeline.frameWidth == 0)

        // Start a session where frame #1 arrives BEFORE HELLO_OK completes, then static drain finishes it!
        let link = InProcLink()
        let viewer = ViewerEngine(transport: link.b, videoDecoders: nil, advertiseCursor: false, advertiseLossyTiles: false)
        var hostEngine: HostEngine?
        link.a.onControl = { data in hostEngine?.handleControl(data, nowUS: link.nowUS) }
        link.b.onControl = { data in viewer.handleControl(data, nowUS: link.nowUS) }
        link.b.onDatagram = { data in viewer.handleDatagram(data, nowUS: link.nowUS) }
        link.b.onVideo = { data in viewer.handleVideo(data, nowUS: link.nowUS) }
        link.establish()

        pipeline.acceptsFrames = true
        bgra.withUnsafeBytes { raw in
            pipeline.ingestRawFrame(raw, bytesPerRow: width * 4, width: width, height: height, nowUS: 1_000_000) { w, h in
                if hostEngine == nil {
                    let made = HostEngine(width: w, height: h, transport: link.a, clock: { link.nowUS })
                    made.assumeFastLinkForTests()
                    made.extraHelloCaps = WireCaps.geometryFinal
                    hostEngine = made
                    made.start(nowUS: 1_000_000)
                }
                return hostEngine
            }
        }
        #expect(pipeline.frameCount == 1)
        #expect(pipeline.frameWidth == width)
        #expect(pipeline.frameHeight == height)
        #expect(statuses.all.contains { $0.contains("capturing 128×64 — 1 frames") })

        // Complete HELLO / HELLO_OK
        link.advance(toUS: 1_050_000)
        #expect(hostEngine?.state == .running)
        #expect(viewer.state == .running)

        // Static drain > 100 ms after lastCaptureUS paints the full retained raw frame
        if let hostEngine {
            pipeline.drainPendingWhileStatic(engine: hostEngine, nowUS: 1_200_000)
            Self.pump(link: link, host: hostEngine, viewer: viewer, startUS: 1_200_000)
            #expect(viewer.withCanvas { Array($0) } == bgra)
        } else {
            Issue.record("expected HostEngine to be lazily created on first frame")
        }

        // clearForDisplayTransition drops retained frames & dimensions while keeping acceptsFrames
        pipeline.clearForDisplayTransition()
        #expect(pipeline.acceptsFrames)
        #expect(pipeline.frameWidth == 0)
        #expect(pipeline.frameHeight == 0)

        // Reset clears dimensions and acceptsFrames
        pipeline.resetForCaptureStop()
        #expect(!pipeline.acceptsFrames)
        #expect(pipeline.frameWidth == 0)
        #expect(pipeline.frameHeight == 0)
    }

    @Test("drain reads CVPixelBuffer from LatestFrameSlot with byte-exact delivery")
    func drainSampleBufferFromSlot() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-pipeline-sb-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let slot = LatestFrameSlot()
        let pipeline = HostFramePipeline(slot: slot, tracesDirectory: dir, onStatus: { _ in })
        pipeline.acceptsFrames = true

        let width = 128, height = 64
        let bgra = Self.makeBGRA(width: width, height: height, seed: 73)
        let (link, host, viewer) = Self.makeConnectedEngines(width: width, height: height)
        #expect(host.state == .running)

        let sb = try Self.makeSampleBuffer(width: width, height: height, bgra: bgra)
        slot.publish(sb)
        pipeline.drain(nowUS: 2_000_000) { _, _ in host }
        Self.pump(link: link, host: host, viewer: viewer, startUS: 2_000_000)

        #expect(pipeline.frameCount == 1)
        #expect(viewer.withCanvas { Array($0) } == bgra)
    }

    @Test("reportTelemetry emits 2 s rolling summary and resets cleanly across fresh engines without negative rates")
    func telemetryRollingAndEngineSwap() {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-pipeline-tele-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let statuses = StatusCollector()
        let pipeline = HostFramePipeline(slot: LatestFrameSlot(), tracesDirectory: dir, onStatus: { statuses.append($0) })
        pipeline.acceptsFrames = true

        let width = 64, height = 64
        let bgra = Self.makeBGRA(width: width, height: height, seed: 5)
        let (link1, host1, _) = Self.makeConnectedEngines(width: width, height: height)

        bgra.withUnsafeBytes { raw in
            pipeline.ingestRawFrame(raw, bytesPerRow: width * 4, width: width, height: height, nowUS: 1_000_000) { _, _ in host1 }
            link1.advance(toUS: 1_050_000)
            // Advance 2.5 s to trigger heartbeat
            pipeline.ingestRawFrame(raw, bytesPerRow: width * 4, width: width, height: height, nowUS: 3_500_000) { _, _ in host1 }
        }
        let teleLines = statuses.all.filter { $0.contains("bw ") && $0.contains("tiles ") }
        #expect(teleLines.count == 1)

        // Swap to a brand-new engine (0 counters) and advance another 2.5 s: must NOT print negative bw/tiles!
        let (_, host2, _) = Self.makeConnectedEngines(width: width, height: height)
        bgra.withUnsafeBytes { raw in
            pipeline.ingestRawFrame(raw, bytesPerRow: width * 4, width: width, height: height, nowUS: 4_000_000) { _, _ in host2 }
            pipeline.ingestRawFrame(raw, bytesPerRow: width * 4, width: width, height: height, nowUS: 6_500_000) { _, _ in host2 }
        }
        let allTele = statuses.all.filter { $0.contains("bw ") && $0.contains("tiles ") }
        #expect(allTele.count == 2)
        for line in allTele {
            #expect(!line.contains("bw -"))
            #expect(!line.contains("tiles -"))
        }
    }

    @Test("recording arms, writes .scapraw, and compresses to .scap on disarm")
    func traceRecordingCompressesToScap() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-pipeline-rec-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let statuses = StatusCollector()
        let queue = DispatchQueue(label: "test.pipeline.rec")
        let pipeline = HostFramePipeline(slot: LatestFrameSlot(), tracesDirectory: dir, onStatus: { statuses.append($0) })
        pipeline.acceptsFrames = true

        let width = 64, height = 64
        let frame1 = Self.makeBGRA(width: width, height: height, seed: 1)
        let frame2 = Self.makeBGRA(width: width, height: height, seed: 2)

        queue.sync {
            pipeline.armRecording(status: "recording armed")
            frame1.withUnsafeBytes { raw in
                pipeline.ingestRawFrame(raw, bytesPerRow: width * 4, width: width, height: height,
                                        captureTimestampUS: 100_000, nowUS: 100_000) { _, _ in nil }
            }
            frame2.withUnsafeBytes { raw in
                pipeline.ingestRawFrame(raw, bytesPerRow: width * 4, width: width, height: height,
                                        captureTimestampUS: 116_000, nowUS: 116_000) { _, _ in nil }
            }
            pipeline.disarmAndCloseRecorder(savedStatus: { "trace saved: \($0)" },
                                            noFramesStatus: "cancelled",
                                            encodeQueue: queue)
        }
        pipeline.drainTraceQueue()
        queue.sync {}

        let files = try FileManager.default.contentsOfDirectory(atPath: dir.path)
        #expect(files.contains { $0.hasSuffix(".scap") })
        #expect(statuses.all.contains { $0.contains("trace saved:") })
    }
}
