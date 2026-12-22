public import CoreMedia
import CoreVideo
public import Foundation
public import GlassActCore
public import GlassActTransport
import GlassActWire
import ScreenCaptureKit

/// The Host's §8.8 `encodeQueue`-confined pixel pipeline: drains `LatestFrameSlot`
/// (or directly ingested synthetic BGRA frames), merges superseded dirty rects,
/// drives `HostEngine.encodeTick`, serves quiet-screen static drain ticks, emits
/// lifecycle + 2 s rolling telemetry lines, and manages optional `.scap` trace
/// recording and background compression.
///
/// Concurrency (§8.8, INV-7): all mutable state is confined to the caller's
/// `encodeQueue` (except `traceQueue` compression handoff). No actors, no
/// `async`/`await`, and zero per-frame allocations on the `CMSampleBuffer` hot path.
public final class HostFramePipeline: @unchecked Sendable {
    private struct RetainedRawFrame {
        var bytes: [UInt8]
        var bytesPerRow: Int
        var width: Int
        var height: Int
    }

    private let slot: LatestFrameSlot
    private let tracesDirectory: URL
    private let onStatus: @Sendable (String) -> Void
    private let onRecordingDisarmed: @Sendable () -> Void

    /// Compresses finished `.scapraw` captures off `encodeQueue`.
    private let traceQueue = DispatchQueue(label: "glassact.host.traces", qos: .utility)

    /// `encodeQueue`: capture is active and has not been stopped. Guards against
    /// late straggler frames from a stopped `SCStream` seeding stale dimensions.
    public var acceptsFrames = false

    public private(set) var frameWidth = 0
    public private(set) var frameHeight = 0
    public private(set) var frameCount = 0
    public private(set) var framesWithRects = 0
    public private(set) var supersededFrames = 0

    // Static-screen drain (`encodeQueue`-confined).
    private var lastFrame: CMSampleBuffer?
    private var lastRawFrame: RetainedRawFrame?
    private var lastCaptureUS: UInt64 = 0
    private var lastFramePTSUS: UInt64 = 0
    private var lastSyntheticTickUS: UInt64 = 0
    private var lastRectsVerdict = FrameInfo.DirtyRectVerdict.ok

    // Telemetry snapshot (`encodeQueue`-confined).
    private var telePrevStats = HostStats()
    private var telePrevUS: UInt64 = 0
    private var telePrevEngine: ObjectIdentifier?
    private var changeHotspots = ChangeHotspots()

    // §7 trace recorder (`encodeQueue`-confined).
    private var recordingArmed = false
    private var recorder: ScapRawWriter?
    private var recordName = ""
    private var recordRaw: URL?

    public init(
        slot: LatestFrameSlot,
        tracesDirectory: URL,
        onStatus: @escaping @Sendable (String) -> Void,
        onRecordingDisarmed: @escaping @Sendable () -> Void = {}
    ) {
        self.slot = slot
        self.tracesDirectory = tracesDirectory
        self.onStatus = onStatus
        self.onRecordingDisarmed = onRecordingDisarmed
    }

    // MARK: - Hot path: drain & raw ingest (`encodeQueue` only)

    /// Drains the latest `CMSampleBuffer` from `slot`, merges superseded dirty
    /// rects, invokes `engineProvider(width, height)` so the session can lazily
    /// instantiate its engine on the first frame, records if armed, encodes the
    /// tick, and emits telemetry.
    public func drain(
        nowUS: UInt64 = MonotonicClock.nowUS,
        engineProvider: (_ width: Int, _ height: Int) -> HostEngine?
    ) {
        guard let taken = slot.take() else { return }
        guard acceptsFrames else { return }
        let sampleBuffer = taken.buffer
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard pixelFormat == kCVPixelFormatType_32BGRA
            || pixelFormat == kCVPixelFormatType_ARGB2101010LEPacked else { return }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }
        let frame = UnsafeRawBufferPointer(start: base, count: bytesPerRow * height)
        var rects = dirtyRects(from: sampleBuffer, width: width, height: height)
        if taken.overflowed {
            rects = nil
        } else if rects != nil {
            for attachments in taken.superseded {
                guard let more = dirtyRects(attachments: attachments, width: width, height: height) else {
                    rects = nil
                    break
                }
                rects! += more
            }
        }
        supersededFrames += taken.superseded.count
        let pts = sampleBuffer.presentationTimeStamp
        let captureUS = pts.isValid && pts.seconds > 0 ? UInt64(pts.seconds * 1_000_000) : nowUS
        if width > 0 && height > 0 {
            lastFrame = sampleBuffer
            lastRawFrame = nil
            lastCaptureUS = nowUS
            lastFramePTSUS = captureUS
        }
        _ = processFrame(
            frame: frame,
            bytesPerRow: bytesPerRow,
            width: width,
            height: height,
            pixelFormat: pixelFormat,
            dirtyRects: rects,
            captureUS: captureUS,
            nowUS: nowUS,
            engineProvider: engineProvider
        )
    }

    /// Ingests a raw BGRA frame directly (for custom/synthetic capture embedders
    /// and deterministic tests that do not use ScreenCaptureKit). Retains a
    /// reusable buffer copy so `drainPendingWhileStatic` can finish painting
    /// static frames after `HELLO_OK` completes.
    public func ingestRawFrame(
        _ frame: UnsafeRawBufferPointer,
        bytesPerRow: Int,
        width: Int,
        height: Int,
        dirtyRects rects: [DirtyRect]? = nil,
        captureTimestampUS: UInt64? = nil,
        nowUS: UInt64 = MonotonicClock.nowUS,
        engineProvider: (_ width: Int, _ height: Int) -> HostEngine?
    ) {
        guard acceptsFrames, width > 0, height > 0, bytesPerRow >= width * 4,
              frame.count >= bytesPerRow * height else { return }
        lastRectsVerdict = .ok
        let captureUS = captureTimestampUS ?? nowUS
        let needed = bytesPerRow * height
        if lastRawFrame?.width == width, lastRawFrame?.height == height,
           lastRawFrame?.bytesPerRow == bytesPerRow, lastRawFrame?.bytes.count == needed {
            lastRawFrame!.bytes.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: UnsafeRawBufferPointer(start: frame.baseAddress, count: needed))
            }
        } else {
            var copy = [UInt8](repeating: 0, count: needed)
            copy.withUnsafeMutableBytes { dst in
                dst.copyMemory(from: UnsafeRawBufferPointer(start: frame.baseAddress, count: needed))
            }
            lastRawFrame = RetainedRawFrame(bytes: copy, bytesPerRow: bytesPerRow, width: width, height: height)
        }
        lastFrame = nil
        lastCaptureUS = nowUS
        lastFramePTSUS = captureUS
        _ = processFrame(
            frame: frame,
            bytesPerRow: bytesPerRow,
            width: width,
            height: height,
            dirtyRects: rects,
            captureUS: captureUS,
            nowUS: nowUS,
            engineProvider: engineProvider
        )
    }

    /// Common frame-processing core (`encodeQueue` only). Returns `true` when
    /// an active matching engine encoded the frame.
    private func processFrame(
        frame: UnsafeRawBufferPointer,
        bytesPerRow: Int,
        width: Int,
        height: Int,
        pixelFormat: OSType? = nil,
        dirtyRects rects: [DirtyRect]?,
        captureUS: UInt64,
        nowUS: UInt64,
        engineProvider: (_ width: Int, _ height: Int) -> HostEngine?
    ) -> Bool {
        frameCount += 1
        if rects != nil { framesWithRects += 1 }
        if frameCount == 1 || frameCount % 120 == 0 {
            let recording = recorder != nil ? ", recording \(recordName) (\(recorder!.frameCount) frames)" : ""
            onStatus("capturing \(width)×\(height) — \(frameCount) frames, rects on \(framesWithRects), "
                     + "superseded \(supersededFrames)\(recording)")
        }

        frameWidth = width
        frameHeight = height
        let engine = engineProvider(width, height)
        if pixelFormat == nil || pixelFormat == kCVPixelFormatType_32BGRA {
            record(frame: frame, bytesPerRow: bytesPerRow, width: width, height: height,
                   rects: rects ?? [], nowUS: captureUS)
        }
        guard let engine, engine.grid.width == width, engine.grid.height == height else { return false }
        if let pixelFormat {
            let expected: OSType = engine.colorMode.is10Bit
                ? kCVPixelFormatType_ARGB2101010LEPacked
                : kCVPixelFormatType_32BGRA
            guard pixelFormat == expected else { return false }
        }
        changeHotspots.note(rects, verdict: lastRectsVerdict)
        engine.encodeTick(frame: frame, bytesPerRow: bytesPerRow, dirtyRects: rects,
                          captureTimestampUS: captureUS, nowUS: nowUS)
        reportTelemetry(engine, nowUS: nowUS)
        return true
    }

    /// Synthetic encode tick (~30 Hz idle, 100 Hz during fast LAN post-dissolve
    /// repaint drain) from the retained frame while captures are quiet and the
    /// engine still has pending work (governor backlog, post-dissolve repaint,
    /// cold start). Passes `dirtyRects: []` so unchanged tiles are never
    /// re-hashed or re-diffed.
    public func drainPendingWhileStatic(engine: HostEngine, nowUS: UInt64) {
        let fastLAN = engine.isFastStaticRepaintDrainEligible
        let minCaptureQuietUS: UInt64 = fastLAN ? 20_000 : 100_000
        let minSyntheticGapUS: UInt64 = fastLAN ? 9_500 : 33_000
        guard engine.state == .running,
              nowUS >= lastCaptureUS,
              nowUS - lastCaptureUS > minCaptureQuietUS,
              lastSyntheticTickUS == 0 || (nowUS >= lastSyntheticTickUS && nowUS - lastSyntheticTickUS > minSyntheticGapUS),
              engine.hasPendingWork else { return }
        _ = encodeRetainedFrame(engine: engine, dirtyRects: [], captureTimestampUS: nowUS, nowUS: nowUS)
    }

    /// Immediately encodes a matching retained frame once handshake completes
    /// (`batchesSent == 0 && videoRegionsFormed == 0 && keyframesSent == 0`), avoiding
    /// a `100 ms` `drainPendingWhileStatic` wait when `SCStream` delivered its
    /// first frame while `HELLO_OK` was still in flight on a static desktop.
    @discardableResult
    public func drainRetainedImmediatelyIfReady(engine: HostEngine, nowUS: UInt64) -> Bool {
        guard engine.state == .running,
              engine.stats.batchesSent == 0,
              engine.stats.videoRegionsFormed == 0,
              engine.stats.keyframesSent == 0 else { return false }
        let stampUS = lastFramePTSUS > 0 ? lastFramePTSUS : nowUS
        return encodeRetainedFrame(engine: engine, dirtyRects: nil, captureTimestampUS: stampUS, nowUS: nowUS)
    }

    @discardableResult
    private func encodeRetainedFrame(
        engine: HostEngine,
        dirtyRects: [DirtyRect]?,
        captureTimestampUS stampUS: UInt64,
        nowUS: UInt64
    ) -> Bool {
        if let sampleBuffer = lastFrame {
            let expected: OSType = engine.colorMode.is10Bit
                ? kCVPixelFormatType_ARGB2101010LEPacked
                : kCVPixelFormatType_32BGRA
            guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer),
                  CVPixelBufferGetPixelFormatType(pixelBuffer) == expected,
                  CVPixelBufferGetWidth(pixelBuffer) == engine.grid.width,
                  CVPixelBufferGetHeight(pixelBuffer) == engine.grid.height else { return false }
            lastSyntheticTickUS = nowUS
            CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return false }
            let height = CVPixelBufferGetHeight(pixelBuffer)
            let bytesPerRow = CVPixelBufferGetBytesPerRow(pixelBuffer)
            let frame = UnsafeRawBufferPointer(start: base, count: bytesPerRow * height)
            engine.encodeTick(frame: frame, bytesPerRow: bytesPerRow, dirtyRects: dirtyRects,
                              captureTimestampUS: stampUS, nowUS: nowUS)
            reportTelemetry(engine, nowUS: nowUS)
            return true
        } else if let raw = lastRawFrame,
                  raw.width == engine.grid.width,
                  raw.height == engine.grid.height {
            lastSyntheticTickUS = nowUS
            raw.bytes.withUnsafeBytes { frame in
                engine.encodeTick(frame: frame, bytesPerRow: raw.bytesPerRow, dirtyRects: dirtyRects,
                                  captureTimestampUS: stampUS, nowUS: nowUS)
            }
            reportTelemetry(engine, nowUS: nowUS)
            return true
        }
        return false
    }

    /// Clears retained static-drain frames (called when capture restarts at new dims).
    public func clearRetainedFrame() {
        lastFrame = nil
        lastRawFrame = nil
        lastFramePTSUS = 0
    }

    /// Clears retained frames and cached dimensions across a display teardown
    /// without disabling `acceptsFrames`, so removed virtual-display dimensions
    /// cannot seed a new session before the replacement stream delivers a frame.
    public func clearForDisplayTransition() {
        lastFrame = nil
        lastRawFrame = nil
        lastFramePTSUS = 0
        frameWidth = 0
        frameHeight = 0
    }

    /// Resets capture-active state and retained frames (`encodeQueue` only).
    public func resetForCaptureStop() {
        acceptsFrames = false
        lastFrame = nil
        lastRawFrame = nil
        lastCaptureUS = 0
        lastFramePTSUS = 0
        lastSyntheticTickUS = 0
        frameWidth = 0
        frameHeight = 0
    }

    // MARK: - Telemetry (`encodeQueue` only)

    /// Emits immediate lines on video lifecycle transitions and rolling rate
    /// summaries every ~2 s.
    public func reportTelemetry(_ engine: HostEngine, nowUS: UInt64) {
        let s = engine.stats
        let p0 = telePrevStats
        if telePrevEngine != ObjectIdentifier(engine) || s.bytesOut < p0.bytesOut
            || s.tilesSent < p0.tilesSent || s.videoFramesSent < p0.videoFramesSent {
            telePrevEngine = ObjectIdentifier(engine)
            telePrevStats = HostStats()
            telePrevUS = nowUS
        }
        let p = telePrevStats
        if s.videoRegionsFormed != p.videoRegionsFormed {
            let label = engine.isVideoTandem ? "HEVC+AV1 tandem" : VideoCodec.name(engine.activeVideoCodec)
            onStatus("▶ video region FORMED — codec \(label)")
        }
        if s.videoRegionsDissolved != p.videoRegionsDissolved {
            onStatus("■ video region DISSOLVED — lossless repaint queued")
        }
        if s.videoRefreshes != p.videoRefreshes {
            let cap = engine.videoRate.bitrateCap.map { String(format: "%.2f Mbps", Double($0) / 1e6) } ?? "none"
            onStatus("◆ video RE-SHARPENED — keyframe after the screen settled (vcap \(cap))")
        }
        if telePrevUS == 0 { telePrevUS = nowUS }
        let dtUS = nowUS &- telePrevUS
        if dtUS >= 2_000_000 {
            let dt = Double(dtUS) / 1_000_000
            let kbps = Double(s.bytesOut - p.bytesOut) * 8 / dt / 1000
            let videoKbps = Double(s.videoBytesSent - p.videoBytesSent) * 8 / dt / 1000
            let tiles = s.tilesSent - p.tilesSent
            let refs = s.cacheRefsSent - p.cacheRefsSent
            let scrolls = s.scrollsSent - p.scrollsSent
            let dropped = s.batchesDropped - p.batchesDropped
            var line = kbps >= 1000
                ? String(format: "bw %.1f Mbps", kbps / 1000)
                : String(format: "bw %.0f Kbps", kbps)
            if engine.activeVideoRegionCount > 0 {
                let fps = Double(s.videoFramesSent - p.videoFramesSent) / dt / Double(max(1, engine.activeVideoRegionCount))
                let video = videoKbps >= 1000
                    ? String(format: "%.1f Mbps", videoKbps / 1000)
                    : String(format: "%.0f Kbps", videoKbps)
                let label = engine.isVideoTandem ? "HEVC+AV1 tandem" : VideoCodec.name(engine.activeVideoCodec)
                line += String(format: " (video %@, %.0f fps, %@)", video, fps, label)
            }
            line += " · tiles \(tiles)"
            if refs > 0 { line += " · cache-refs \(refs)" }
            if scrolls > 0 { line += " · scrolls \(scrolls)" }
            if dropped > 0 { line += " · capture-drops \(dropped)" }
            let qdown = s.qualityDowngrades - p.qualityDowngrades
            let qup = s.qualityUpgrades - p.qualityUpgrades
            if qdown > 0 { line += " · quality↓\(qdown)" }
            if qup > 0 { line += " · quality↑\(qup)" }
            let sharpOn = s.sharpCeilingOn - p.sharpCeilingOn
            let sharpOff = s.sharpCeilingOff - p.sharpCeilingOff
            if sharpOn > 0 { line += " · sharp on" }
            let inputs = s.inputUpdateCount - p.inputUpdateCount
            if inputs > 0 {
                let avgMS = Double(s.inputUpdateUSSum &- p.inputUpdateUSSum) / Double(inputs) / 1000
                line += String(format: " · input→update %.0f ms (%d)", avgMS, inputs)
            }
            if sharpOff > 0 { line += " · sharp off (pressure)" }
            if s.smoothFloorOn > p.smoothFloorOn { line += " · smooth on (thin link)" }
            if s.smoothFloorOff > p.smoothFloorOff { line += " · smooth off (link has room)" }
            let reveals = s.overlayHandoffReveals - p.overlayHandoffReveals
            let records = s.overlayHandoffRecords - p.overlayHandoffRecords
            if reveals > 0 || records > 0 { line += " · handoff reveal \(reveals) record \(records)" }
            let nacks = s.deltaNacksRepaired - p.deltaNacksRepaired
            let digests = s.scrollDigestRepairs - p.scrollDigestRepairs
            let deferred = s.governorDeferredTiles - p.governorDeferredTiles
            if nacks > 0 { line += " · nack-repairs \(nacks)" }
            if digests > 0 { line += " · digest-repairs \(digests)" }
            if deferred > 0 { line += " · gov-deferred \(deferred)" }
            line += String(format: " · srtt %.1f ms · path %.0f ms · pace %.0f MB/s · rate %.1f MB/s · encode %d%%",
                           Double(engine.srttUS) / 1000, Double(engine.ackDelayUS) / 1000,
                           Double(s.datagramPaceRate) / 1e6, Double(s.governorRate) / 1e6, s.encodeDutyPercent)
            let reading = engine.linkReading(nowUS: nowUS)
            if reading.reports > 0 {
                func mbps(_ v: Int) -> String { v == 0 ? "—" : String(format: "%.2f", Double(v) * 8 / 1e6) }
                line += " · link rx \(mbps(reading.delivered)) cap \(mbps(reading.recentCapacity))/\(mbps(reading.capacity)) Mbps"
            }
            if engine.activeVideoRegionCount > 0 {
                let skips = s.videoBacklogSkips - p.videoBacklogSkips
                let paces = s.videoPacingSkips - p.videoPacingSkips
                let link = engine.videoRate.rate == 0 ? "unmeasured"
                    : String(format: "%.2f Mbps", Double(engine.videoRate.rate * 8) / 1e6)
                let cap = engine.videoRate.bitrateCap.map { String(format: "%.2f Mbps", Double($0) / 1e6) } ?? "none"
                line += " · vlink \(link) · vcap \(cap)"
                line += String(format: " · netq %.0f ms · vskips %d",
                               Double(engine.videoNetworkQueueUS ?? 0) / 1000, skips)
                if paces > 0 { line += " · vpace \(paces)" }
                let encoded = s.videoEncodeCount - p.videoEncodeCount
                let encodeMS = encoded > 0
                    ? Double(s.videoEncodeUSSum &- p.videoEncodeUSSum) / Double(encoded) / 1000 : 0
                line += String(format: " · vfull %d · venc %.1f ms",
                               s.videoEncoderFullSkips - p.videoEncoderFullSkips, encodeMS)
                let effortTier = engine.activeVideoEffortTier
                if effortTier > 0 { line += " · veffort \(effortTier)" }
            }
            line += " · " + changeHotspots.summaryAndReset()
            onStatus(line)
            telePrevStats = s
            telePrevUS = nowUS
        } else {
            telePrevStats.videoRegionsFormed = s.videoRegionsFormed
            telePrevStats.videoRegionsDissolved = s.videoRegionsDissolved
            telePrevStats.videoRefreshes = s.videoRefreshes
        }
    }

    // MARK: - Dirty-rect attachment parsing (`encodeQueue` only)

    private func dirtyRects(from sampleBuffer: CMSampleBuffer, width: Int, height: Int) -> [DirtyRect]? {
        guard let attachments = FrameInfo.attachments(of: sampleBuffer) else {
            lastRectsVerdict = .noAttachments
            return nil
        }
        return dirtyRects(attachments: attachments, width: width, height: height)
    }

    private func dirtyRects(attachments: [SCStreamFrameInfo: Any], width: Int, height: Int) -> [DirtyRect]? {
        if frameCount < 3 {
            let value = attachments[.dirtyRects]
            print("glassact-host: dirtyRects attachment type=\(value.map { String(describing: type(of: $0)) } ?? "ABSENT") "
                + "value=\(String(describing: value).prefix(400))")
        }
        let read = FrameInfo.dirtyRects(attachments, frameWidth: width, frameHeight: height)
        lastRectsVerdict = read.verdict
        return read.rects
    }

    // MARK: - §7 trace recording (`encodeQueue` + `traceQueue`)

    /// `encodeQueue` only: whether recording is armed or currently writing a trace.
    public var isRecordingActive: Bool { recordingArmed || recorder != nil }

    /// `encodeQueue` only: arms recording without starting a writer until frames arrive.
    public func armRecording(status: String) {
        recordingArmed = true
        onStatus(status)
    }

    /// `encodeQueue` only: disarms recording and finishes/compresses any active raw trace.
    public func disarmAndCloseRecorder(
        savedStatus: (_ name: String) -> String,
        noFramesStatus: String,
        encodeQueue: DispatchQueue
    ) {
        recordingArmed = false
        let status = recorder != nil ? savedStatus(recordName) : noFramesStatus
        closeRecorder(status: status, encodeQueue: encodeQueue)
    }

    /// `encodeQueue` only: finishes any active trace during `stop()`, else logs `"stopped"`.
    public func finishOnStop(encodeQueue: DispatchQueue) -> Bool {
        guard recordingArmed || recorder != nil else {
            onStatus("stopped")
            return false
        }
        recordingArmed = false
        closeRecorder(status: recorder != nil ? "stopped — trace saved: \(recordName)" : "stopped",
                      encodeQueue: encodeQueue)
        return true
    }

    /// Any thread: compresses interrupted `.scapraw` leftovers from earlier runs.
    public func recoverInterruptedTraces(encodeQueue: DispatchQueue) {
        for raw in ScapRaw.leftovers(in: tracesDirectory) {
            onStatus("compressing \(raw.lastPathComponent), left from an earlier run")
            compressTrace(raw,
                          status: "trace saved: \(raw.deletingPathExtension().lastPathComponent).scap",
                          encodeQueue: encodeQueue)
        }
    }

    /// Drains pending background trace compression work (used before uninstall).
    public func drainTraceQueue() {
        traceQueue.sync {}
    }

    private func record(frame: UnsafeRawBufferPointer, bytesPerRow: Int,
                        width: Int, height: Int, rects: [DirtyRect], nowUS: UInt64) {
        guard recordingArmed else { return }
        if let current = recorder, current.header.width != width || current.header.height != height {
            closeRecorder(status: "geometry changed — trace saved: \(recordName); continuing in a new file",
                          encodeQueue: nil)
        }
        if recorder == nil {
            let name = "glassact-\(Int(Date().timeIntervalSince1970)).scap"
            do {
                try FileManager.default.createDirectory(at: tracesDirectory, withIntermediateDirectories: true)
                let raw = tracesDirectory.appendingPathComponent(name).deletingPathExtension()
                    .appendingPathExtension(ScapRawWriter.fileExtension)
                recorder = try ScapRawWriter(url: raw, width: width, height: height)
                recordRaw = raw
                recordName = name
                onStatus("recording \(name)")
            } catch {
                disarmRecording(reason: "recording failed to start: \(error)")
                return
            }
        }
        guard let recorder else { return }
        if recorder.frameCount % 60 == 59, !recorder.hasRoomToFinish {
            disarmRecording(reason: "recording stopped, the disk is nearly full — trace saved: \(recordName)")
            return
        }
        do {
            try recorder.appendFrame(timestampUS: nowUS, dirtyRects: rects, frame: frame, bytesPerRow: bytesPerRow)
        } catch {
            disarmRecording(reason: "recording failed mid-trace (frame \(recorder.frameCount)): \(error)")
        }
    }

    private func disarmRecording(reason: String) {
        recordingArmed = false
        onRecordingDisarmed()
        closeRecorder(status: reason, encodeQueue: nil)
    }

    private func closeRecorder(status: String, encodeQueue: DispatchQueue?) {
        guard let recorder, let raw = recordRaw else {
            onStatus(status)
            return
        }
        onStatus("compressing \(recordName) (\(recorder.frameCount) frames)")
        self.recorder = nil
        recordRaw = nil
        compressTrace(raw, status: status, encodeQueue: encodeQueue)
    }

    private func compressTrace(_ raw: URL, status: String, encodeQueue: DispatchQueue?) {
        let onStatus = self.onStatus
        traceQueue.async {
            let trace = raw.deletingPathExtension().appendingPathExtension("scap")
            let result = Result { try ScapRaw.finish(raw: raw, to: trace) }
            let emit: @Sendable () -> Void = {
                switch result {
                case .success:
                    onStatus(status)
                case let .failure(error):
                    onStatus("trace compression failed, raw capture kept (\(raw.lastPathComponent)): \(error)")
                }
            }
            if let encodeQueue {
                encodeQueue.async(execute: emit)
            } else {
                emit()
            }
        }
    }
}
