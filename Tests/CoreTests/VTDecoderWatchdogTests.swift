import CoreMedia
import Foundation
import GlassActSync
import GlassActTestSupport
import GlassActWire
import Testing
import VideoToolbox
@testable import GlassActCore

/// `VTRegionDecoder` off-queue XPC isolation and silent-stall watchdog (§5):
/// verifies that a wedged or silently dropping VideoToolbox decompression
/// session never freezes `applyQueue`, rebuilds on a fresh queue, drives
/// `SYNC_REQUEST`, recovers in place on the next sync frame, and escalates
/// cleanly past `undecodableLimitUS` when recovery never arrives.
@Suite struct VTDecoderWatchdogTests {
    private final class FakeHandle: VTDecodeSessionHandle {
        let id: Int
        init(_ id: Int) { self.id = id }
    }

    /// Programmable `VTDecodeBackend` for deterministic timeout, silent-drop,
    /// late-unblock, and rebuild tests without relying on a real wedged
    /// `VTDecoderXPCService`.
    private final class ScriptedBackend: VTDecodeBackend, @unchecked Sendable {
        enum Action: Sendable {
            case pixels(fill: UInt8)
            case mockDecode
            case blockUntilSignaled(DispatchSemaphore)
            case dropped(VTDecodeInfoFlags)
            case error(OSStatus)
        }

        struct State {
            var nextID = 0
            var createBlock: DispatchSemaphore?
            var createFails = false
            var actions: [Action] = []
            var defaultAction: Action = .pixels(fill: 0x55)
            var createdIDs: [Int] = []
            var invalidatedIDs: [Int] = []
            var decodedSessionIDs: [Int] = []
        }

        let width: Int
        let height: Int
        let state = Mutex(State())
        let invalidateEvent = DispatchSemaphore(value: 0)
        private let mockLock = NSLock()
        private let mockInner = MockVideoDecoder()

        init(width: Int, height: Int, useMock: Bool = false) {
            self.width = width
            self.height = height
            if useMock {
                _ = mockInner.start(codec: MockVideoEncoder.mockCodecID,
                                    config: MockVideoEncoder.config(codecID: MockVideoEncoder.mockCodecID,
                                                                    width: width, height: height),
                                    width: width, height: height)
                state.withLock { $0.defaultAction = .mockDecode }
            }
        }

        func createSession(formatDescription: CMVideoFormatDescription,
                           width: Int, height: Int, scalesToRegion: Bool) -> (any VTDecodeSessionHandle)? {
            let (blocker, fails) = state.withLock { s -> (DispatchSemaphore?, Bool) in
                let b = s.createBlock
                s.createBlock = nil
                return (b, s.createFails)
            }
            blocker?.wait()
            if fails { return nil }
            let id = state.withLock { s -> Int in
                s.nextID += 1
                s.createdIDs.append(s.nextID)
                return s.nextID
            }
            return FakeHandle(id)
        }

        func decodeFrame(session: any VTDecodeSessionHandle,
                         formatDescription: CMVideoFormatDescription,
                         data: [UInt8]) -> VTDecodeOutcome {
            let handle = session as! FakeHandle
            let action: Action = state.withLock { s in
                s.decodedSessionIDs.append(handle.id)
                return s.actions.isEmpty ? s.defaultAction : s.actions.removeFirst()
            }
            switch action {
            case let .pixels(fill):
                return .rawPixels(bytes: [UInt8](repeating: fill, count: width * height * 4),
                                  bytesPerRow: width * 4)
            case .mockDecode:
                var decoded: [UInt8]?
                mockLock.lock()
                let ok = mockInner.decode(data, sync: true) { buf, _ in
                    decoded = Array(buf.bindMemory(to: UInt8.self))
                }
                mockLock.unlock()
                guard ok, let decoded else { return .error(-1) }
                return .rawPixels(bytes: decoded, bytesPerRow: width * 4)
            case let .blockUntilSignaled(sem):
                sem.wait()
                return .rawPixels(bytes: [UInt8](repeating: 0xEE, count: width * height * 4),
                                  bytesPerRow: width * 4)
            case let .dropped(flags):
                return .dropped(status: noErr, infoFlags: flags)
            case let .error(code):
                return .error(code)
            }
        }

        func invalidate(session: any VTDecodeSessionHandle) {
            let handle = session as! FakeHandle
            state.withLock { $0.invalidatedIDs.append(handle.id) }
            invalidateEvent.signal()
        }
    }

    private static func syntheticFormatDescription(width: Int, height: Int) throws -> CMVideoFormatDescription {
        var desc: CMVideoFormatDescription?
        let status = CMVideoFormatDescriptionCreate(
            allocator: nil, codecType: kCMVideoCodecType_HEVC,
            width: Int32(width), height: Int32(height),
            extensions: nil, formatDescriptionOut: &desc)
        #expect(status == noErr)
        return try #require(desc)
    }

    /// A blocking XPC hang in `VTDecompressionSessionDecodeFrame` times out
    /// promptly, abandons the wedged session off-queue, pre-warms a fresh
    /// session on a brand-new queue, drops non-sync frames, recovers cleanly
    /// on the next sync frame while the old thread is STILL blocked, and
    /// invalidates the abandoned session once the old thread eventually wakes.
    @Test func timeoutAbandonsWedgedSessionAndRecoversOnFreshQueue() throws {
        let w = 64, h = 64
        let backend = ScriptedBackend(width: w, height: h)
        let hang = DispatchSemaphore(value: 0)
        backend.state.withLock {
            $0.actions = [
                .pixels(fill: 0x11),
                .blockUntilSignaled(hang),
                .pixels(fill: 0x22),
                .pixels(fill: 0x33),
            ]
        }

        let decoder = VTRegionDecoder(backend: backend,
                                      startTimeout: .milliseconds(500),
                                      decodeTimeout: .milliseconds(40))
        let desc = try Self.syntheticFormatDescription(width: w, height: h)
        #expect(decoder.startWithFormatDescriptionForTesting(desc, width: w, height: h))

        // Frame 1: healthy decode on session #1.
        var byte: UInt8 = 0
        #expect(decoder.decode([1], sync: true) { pixels, _ in byte = pixels[0] })
        #expect(byte == 0x11)
        #expect(decoder.stats == .init(submitted: 1, delivered: 1, stalls: 0, rebuilds: 0))
        #expect(!decoder.lastDecodeStalled)

        // Frame 2: session #1 hangs inside decodeFrame → must time out quickly.
        let t0 = DispatchTime.now().uptimeNanoseconds
        var deliveredDuringHang = false
        let ok2 = decoder.decode([2], sync: false) { _, _ in deliveredDuringHang = true }
        let elapsedMS = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        #expect(!ok2 && !deliveredDuringHang)
        #expect(elapsedMS < 400, "hung VT decode must not block caller (took \(elapsedMS) ms)")
        #expect(decoder.lastDecodeStalled)
        #expect(decoder.stats == .init(submitted: 2, delivered: 1, stalls: 1, rebuilds: 1))

        // While session #1 is STILL hung: non-sync frames drop immediately
        // without submitting to VT or tripping another timeout.
        #expect(!decoder.decode([3], sync: false) { _, _ in })
        #expect(!decoder.lastDecodeStalled)
        #expect(decoder.stats.submitted == 2)

        // Sync frame arrives while session #1 is STILL hung: decodes on fresh
        // session #2 (independent queue!).
        #expect(decoder.decode([4], sync: true) { pixels, _ in byte = pixels[0] })
        #expect(byte == 0x22)
        #expect(!decoder.lastDecodeStalled)
        #expect(decoder.stats == .init(submitted: 3, delivered: 2, stalls: 1, rebuilds: 1))

        // Follow-up inter frame continues smoothly on session #2.
        #expect(decoder.decode([5], sync: false) { pixels, _ in byte = pixels[0] })
        #expect(byte == 0x33)
        #expect(decoder.stats == .init(submitted: 4, delivered: 3, stalls: 1, rebuilds: 1))

        // Session #1's late XPC wake-up: must drop its late pixels and
        // invalidate session #1 without affecting session #2.
        hang.signal()
        #expect(backend.invalidateEvent.wait(timeout: .now() + 2) == .success)
        let (created, invalidated, decodedOn) = backend.state.withLock {
            ($0.createdIDs, $0.invalidatedIDs, $0.decodedSessionIDs)
        }
        #expect(created == [1, 2])
        #expect(invalidated == [1])
        #expect(decodedOn == [1, 1, 2, 2])

        decoder.stop()
        #expect(backend.invalidateEvent.wait(timeout: .now() + 2) == .success)
        #expect(backend.state.withLock { Set($0.invalidatedIDs) } == [1, 2])
    }

    /// A `VTDecompressionSessionCreate` XPC hang times out cleanly in `start`
    /// and invalidates the late-created session once it wakes up.
    @Test func startTimeoutAbandonsHungCreateAndReturnsFalse() throws {
        let w = 64, h = 64
        let backend = ScriptedBackend(width: w, height: h)
        let hang = DispatchSemaphore(value: 0)
        backend.state.withLock { $0.createBlock = hang }

        let decoder = VTRegionDecoder(backend: backend,
                                      startTimeout: .milliseconds(40),
                                      decodeTimeout: .milliseconds(40))
        let desc = try Self.syntheticFormatDescription(width: w, height: h)
        let t0 = DispatchTime.now().uptimeNanoseconds
        let started = decoder.startWithFormatDescriptionForTesting(desc, width: w, height: h)
        let elapsedMS = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        #expect(!started)
        #expect(elapsedMS < 400, "hung VT create must time out promptly (took \(elapsedMS) ms)")
        #expect(!decoder.decode([1], sync: true) { _, _ in }, "failed start clears formatDescription")

        // Late completion of createSession must immediately invalidate the abandoned session.
        hang.signal()
        #expect(backend.invalidateEvent.wait(timeout: .now() + 2) == .success)
        #expect(backend.state.withLock { $0.invalidatedIDs } == [1])
    }

    /// Silent non-delivery (`kVTDecodeInfo_FrameDropped` or `noErr` with nil
    /// image) counts as a silent stall, rebuilds the session, drops inter
    /// frames until sync, and recovers on the next sync frame.
    @Test func silentFrameDropAndNilImageTriggerStallRebuildAndResync() throws {
        let w = 64, h = 64
        let backend = ScriptedBackend(width: w, height: h)
        backend.state.withLock {
            $0.actions = [
                .pixels(fill: 0x01),
                .dropped([.frameDropped]),
                .dropped([]), // noErr + nil image on sync frame
                .pixels(fill: 0x77),
            ]
        }
        let decoder = VTRegionDecoder(backend: backend,
                                      startTimeout: .milliseconds(500),
                                      decodeTimeout: .milliseconds(200))
        let desc = try Self.syntheticFormatDescription(width: w, height: h)
        #expect(decoder.startWithFormatDescriptionForTesting(desc, width: w, height: h))

        #expect(decoder.decode([1], sync: true) { _, _ in })
        // Frame 2 silently dropped by VT.
        #expect(!decoder.decode([2], sync: false) { _, _ in })
        #expect(decoder.lastDecodeStalled)
        #expect(decoder.stats == .init(submitted: 2, delivered: 1, stalls: 1, rebuilds: 1))
        // P-frame dropped while awaitingSync.
        #expect(!decoder.decode([3], sync: false) { _, _ in })
        #expect(!decoder.lastDecodeStalled)
        // Sync frame returns noErr + nil image → second stall + rebuild.
        #expect(!decoder.decode([4], sync: true) { _, _ in })
        #expect(decoder.lastDecodeStalled)
        #expect(decoder.stats == .init(submitted: 3, delivered: 1, stalls: 2, rebuilds: 2))
        // Next sync frame recovers.
        var got: UInt8 = 0
        #expect(decoder.decode([5], sync: true) { pixels, _ in got = pixels[0] })
        #expect(got == 0x77)
        #expect(!decoder.lastDecodeStalled)
        #expect(decoder.stats == .init(submitted: 4, delivered: 2, stalls: 2, rebuilds: 2))
        decoder.stop()
    }

    /// Tick-polled silent stall (`VideoRegionDecoder.checkStall(nowUS:)`):
    /// `ViewerEngine.tick` detects the stall even when no new frames arrive,
    /// calls `resetAfterStall()`, sends `SYNC_REQUEST`, recovers in place on a
    /// sync frame, and escalates to `.failed` past `undecodableLimitUS` when
    /// no sync frame arrives.
    @Test func tickWatchdogDetectsAsyncStallResetsAndEscalatesWhenUnanswered() {
        final class PollingStallDecoder: VideoRegionDecoder {
            let inner = MockVideoDecoder()
            var stalled = false
            var resets = 0
            var awaitingSync = false

            func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
                inner.start(codec: codec, config: config, width: width, height: height)
            }

            func decode(_ data: [UInt8], sync: Bool,
                        onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
                if awaitingSync && !sync { return false }
                let ok = inner.decode(data, sync: sync, onPixels: onPixels)
                if ok {
                    awaitingSync = false
                    stalled = false
                }
                return ok
            }

            func stop() { inner.stop() }
            func checkStall(nowUS: UInt64) -> Bool { stalled }
            func resetAfterStall() {
                resets += 1
                stalled = false
                awaitingSync = true
            }
        }

        let decoder = PollingStallDecoder()
        let capture = CaptureTransport()
        let viewer = ViewerEngine(transport: capture,
                                  videoDecoderFactory: { decoder },
                                  supportedVideoCodecs: [MockVideoEncoder.mockCodecID])
        viewer.handleControl(Data(ControlMessage.hello(
            ver: WireVersion.current, width: 128, height: 64,
            tileSize: 64, pixfmt: PixelFormat.bgra8sRGB, caps: 0).encoded()), nowUS: 0)
        #expect(viewer.state == .running)

        let start = VideoMessage.start(
            region: 0, generation: 1, x: 0, y: 0, width: 128, height: 64,
            codec: MockVideoEncoder.mockCodecID,
            config: MockVideoEncoder.config(codecID: MockVideoEncoder.mockCodecID, width: 128, height: 64))
        viewer.handleVideo(Data(start.encoded()), nowUS: 1_000)

        func validFrame(_ seq: UInt32, sync: Bool) -> Data {
            Data(VideoMessage.frame(region: 0, generation: 1, seq: seq, sync: sync, captureUS: 0,
                                    data: [0] + [UInt8](repeating: 0x30, count: 128 * 64 * 4)).encoded())
        }
        viewer.handleVideo(validFrame(1, sync: true), nowUS: 2_000)
        #expect(viewer.stats.videoFramesApplied == 1)

        // Healthy tick sends nothing (INV-10).
        let sentBefore = capture.sentControl.count
        viewer.tick(nowUS: 50_000)
        #expect(capture.sentControl.count == sentBefore)
        #expect(viewer.stats.videoDecoderStalls == 0)

        // Decoder reports a silent stall on tick: resets and sends SYNC_REQUEST.
        decoder.stalled = true
        viewer.tick(nowUS: 100_000)
        #expect(decoder.resets == 1)
        #expect(viewer.stats.videoDecoderStalls == 1)
        #expect(viewer.stats.videoSyncRequests == 1)
        #expect(viewer.state == .running)

        // P-frame dropped while awaiting sync; sync frame recovers cleanly.
        viewer.handleVideo(validFrame(2, sync: false), nowUS: 120_000)
        #expect(viewer.stats.videoFramesApplied == 1)
        viewer.handleVideo(validFrame(3, sync: true), nowUS: 140_000)
        #expect(viewer.stats.videoFramesApplied == 2)
        #expect(viewer.state == .running)

        // Second stall with NO answering sync frame: tick keeps pacing
        // SYNC_REQUEST every 500 ms and fails the session past 2 s.
        decoder.stalled = true
        let stallStart: UInt64 = 1_000_000
        let reqBefore = viewer.stats.videoSyncRequests
        var t = stallStart
        while viewer.state == .running && t <= stallStart + VideoRegionTable.undecodableLimitUS + 100_000 {
            viewer.tick(nowUS: t)
            t += 50_000
        }
        #expect(viewer.state == .failed)
        #expect(decoder.resets == 2)
        #expect(viewer.stats.videoDecoderStalls == 2)
        // Asked at 0, 500, 1000, 1500, 2000 ms (5 requests) before failing at > 2 s.
        #expect(viewer.stats.videoSyncRequests - reqBefore == 5)
    }

    /// End-to-end `Harness` recovery: a hung `VTRegionDecoder` mid-motion times
    /// out, abandons its wedged session, sends `SYNC_REQUEST`, recovers in
    /// place on the Host's IDR without reconnecting, and settles byte-exact.
    @Test func harnessStalledVTDecoderRecoversViaSyncRequestAndSettlesExact() throws {
        final class MockBackedVTDecoder: VideoRegionDecoder {
            let vt: VTRegionDecoder
            let desc: CMVideoFormatDescription

            init(backend: ScriptedBackend, width: Int, height: Int) throws {
                desc = try VTDecoderWatchdogTests.syntheticFormatDescription(width: width, height: height)
                vt = VTRegionDecoder(backend: backend,
                                     startTimeout: .milliseconds(500),
                                     decodeTimeout: .milliseconds(40))
            }

            func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
                vt.startWithFormatDescriptionForTesting(desc, width: width, height: height)
            }

            func decode(_ data: [UInt8], sync: Bool,
                        onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
                vt.decode(data, sync: sync, onPixels: onPixels)
            }

            func stop() { vt.stop() }
            var lastDecodeStalled: Bool { vt.lastDecodeStalled }
            func checkStall(nowUS: UInt64) -> Bool { vt.checkStall(nowUS: nowUS) }
            func resetAfterStall() { vt.resetAfterStall() }
        }

        let side = 512
        let whole = DirtyRect(x: 0, y: 0, width: side, height: side)
        var rng = SplitMix64(seed: 4201)
        let backend = ScriptedBackend(width: side, height: side, useMock: true)
        let wrapper = try MockBackedVTDecoder(backend: backend, width: side, height: side)
        let encoder = VideoRefreshTests.SyncRecordingEncoder()
        let h = Harness(width: side, height: side, video: true,
                        encoderFactory: { _ in encoder },
                        decoderFactory: { wrapper })

        // Cold start + steady motion.
        h.frame.fillRandom(&rng)
        h.encodeFrame()
        h.run(untilUS: h.now + 50_000)
        for _ in 0..<4 {
            h.frame.fillRandom(&rng)
            h.encodeFrame(dirtyRects: [whole])
            h.run(untilUS: h.now + 50_000)
        }
        #expect(h.host.activeVideoRegionCount == 1)
        #expect(h.viewer.stats.videoStarts == 1)
        #expect(h.viewer.stats.videoDecoderStalls == 0)
        #expect(h.viewer.stats.videoSyncRequests == 0)

        // Inject a blocking VT hang on the next frame!
        let hang = DispatchSemaphore(value: 0)
        backend.state.withLock { $0.actions = [.blockUntilSignaled(hang)] }

        for _ in 0..<6 {
            h.frame.fillRandom(&rng)
            h.encodeFrame(dirtyRects: [whole])
            h.run(untilUS: h.now + 50_000)
        }

        #expect(h.viewer.state == .running)
        #expect(h.viewer.stats.videoStarts == 1, "recovered in place without a new START")
        #expect(h.viewer.stats.videoDecoderStalls == 1)
        #expect(h.viewer.stats.videoSyncRequests == 1)
        #expect(h.host.stats.videoSyncRequestSyncs == 1)
        #expect(wrapper.vt.stats.stalls == 1)
        #expect(wrapper.vt.stats.rebuilds == 1)

        // Unblock the abandoned session's hung thread and verify clean teardown.
        hang.signal()
        #expect(backend.invalidateEvent.wait(timeout: .now() + 2) == .success)

        // Dissolve and settle: canvas must converge byte-exact (INV-8).
        #expect(h.settle(maxSimMS: 120_000))
        #expect(h.canvasMatchesFrame())
    }
}
