import CoreGraphics
import Foundation
import GlassActCore
import GlassActSession
import GlassActShare
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import IOSurface
import Testing

@Suite("HostShareServer")
struct HostShareServerTests {
    private final class Box<T>: @unchecked Sendable {
        private let lock = NSLock()
        private var _value: T
        init(_ value: T) { _value = value }
        var value: T {
            get { lock.withLock { _value } }
            set { lock.withLock { _value = newValue } }
        }
    }

    private final class FakePasteboard: HostPasteboard, @unchecked Sendable {
        private let lock = NSLock()
        private var _changeCount = 0
        private var _string: String?
        private var _written: [String] = []

        var changeCount: Int { lock.withLock { _changeCount } }
        var typeIdentifiers: [String] { ["public.utf8-plain-text"] }
        func readString() -> String? { lock.withLock { _string } }
        var written: [String] { lock.withLock { _written } }

        func writeString(_ text: String) {
            lock.withLock {
                _string = text
                _changeCount += 1
                _written.append(text)
            }
        }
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

    private static func waitUntil(_ seconds: Double, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }

    @MainActor
    private static func waitUntilMain(_ seconds: Double, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }

    @Test("in-process HostShareServer delivers byte-exact frames, updates, clipboard, device info, and clean disconnect")
    func inProcEndToEndSession() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-server-inproc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let listener = InProcHostListener(port: 4433, datagramPort: 4434)
        let pasteboard = FakePasteboard()
        let deviceNames = Box<[String]>([])
        let phases = Box<[HostShareServer.Phase]>([])

        let options = HostShareServer.Options(
            videoEncoders: .tileOnly,
            capabilities: [.clipboard, .viewerLogs],
            dataDirectory: dir,
            viewerLogsDirectory: dir.appendingPathComponent("logs"),
            startCaptureOnConnect: false,
            requireScreenRecordingPreflight: false,
            agentPolicyStore: InMemoryAgentPolicyStore(),
            pasteboard: pasteboard
        )
        let server = HostShareServer(options: options) { listener }
        server.onPhase = { phase in phases.value.append(phase) }
        server.onViewerDeviceName = { _, name in deviceNames.value.append(name) }

        await MainActor.run { server.startListening() }
        let isListening = await Self.waitUntil(2.0) { server.phase == .listening }
        #expect(isListening)

        // Connect a ViewerEngine over InProcLink
        let link = InProcLink()
        let viewerQueue = DispatchQueue(label: "test.hostserver.viewer")
        let viewer = ViewerEngine(transport: link.b, videoDecoders: nil, advertiseCursor: false, advertiseLossyTiles: false)
        viewer.deviceName = "UnitTestViewer"
        let hostEnded = Box(false)
        viewer.onHostEndedSession = { _ in hostEnded.value = true }
        link.b.onControl = { data in
            viewerQueue.async { viewer.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }
        link.b.onDatagram = { data in
            viewerQueue.async { viewer.handleDatagram(data, nowUS: MonotonicClock.nowUS) }
        }
        link.b.onVideo = { data in
            viewerQueue.async { viewer.handleVideo(data, nowUS: MonotonicClock.nowUS) }
        }

        let peer = QUICTransport.PeerCertificate(fingerprint: "aabbccddeeff0011", commonName: "glassact-viewer")
        listener.accept(link: link, peer: peer, remoteAddress: "127.0.0.1", autoEstablishOnStart: true)

        let connected = await Self.waitUntil(2.0) { server.phase == .viewerConnected }
        #expect(connected)

        // Submit frame #1 (128x64 BGRA) and pump InProcLink delivery
        let width = 128, height = 64
        let frame1 = Self.makeBGRA(width: width, height: height, seed: 31)
        server.submitBGRAFrame(frame1, bytesPerRow: width * 4, width: width, height: height)

        let converged1 = await Self.waitUntil(3.0) {
            link.advance(toUS: MonotonicClock.nowUS)
            return viewerQueue.sync {
                viewer.state == .running && viewer.withCanvas { Array($0) } == frame1
            }
        }
        #expect(converged1)

        // Verify VIEWER_INFO reached HostShareServer
        let gotDeviceName = await Self.waitUntil(2.0) {
            link.advance(toUS: MonotonicClock.nowUS)
            return deviceNames.value.contains("UnitTestViewer")
        }
        #expect(gotDeviceName)

        // Submit an incremental dirty-rect update on tile (1, 0)
        var frame2 = frame1
        for y in 0..<64 {
            for x in 64..<128 {
                let i = (y * width + x) * 4
                frame2[i + 0] = 0x10
                frame2[i + 1] = 0x90
                frame2[i + 2] = 0xE0
                frame2[i + 3] = 0xFF
            }
        }
        server.submitBGRAFrame(
            frame2,
            bytesPerRow: width * 4,
            width: width,
            height: height,
            dirtyRects: [DirtyRect(x: 64, y: 0, width: 64, height: 64)]
        )
        let converged2 = await Self.waitUntil(3.0) {
            link.advance(toUS: MonotonicClock.nowUS)
            return viewerQueue.sync { viewer.withCanvas { Array($0) } == frame2 }
        }
        #expect(converged2)

        // Send clipboard from viewer → HostShareServer → FakePasteboard
        viewerQueue.sync {
            viewer.sendClipboard(format: 1, data: Array("hello host".utf8))
        }
        let gotClip = await Self.waitUntil(2.0) {
            link.advance(toUS: MonotonicClock.nowUS)
            return pasteboard.written.contains("hello host")
        }
        #expect(gotClip)

        // Disconnect from Host side → sends WindowAction.endSession to viewer
        await MainActor.run { server.disconnectViewer(status: "test disconnect") }
        let sawHostEnd = await Self.waitUntil(2.0) {
            link.advance(toUS: MonotonicClock.nowUS)
            return hostEnded.value
        }
        #expect(sawHostEnd)

        let backToListening = await Self.waitUntil(2.0) { server.phase == .listening }
        #expect(backToListening)

        await MainActor.run { server.stopAndDrainForUninstall() }
        #expect(server.phase == .stopped)
    }

    @Test("admitReadyPeer returning nil rejects peer atomically at .ready without entering viewerConnected")
    func revokedPeerRejectedAtReady() async {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-server-reject-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let listener = InProcHostListener()
        let options = HostShareServer.Options(
            videoEncoders: .tileOnly,
            capabilities: [],
            dataDirectory: dir,
            viewerLogsDirectory: dir.appendingPathComponent("logs"),
            startCaptureOnConnect: false,
            requireScreenRecordingPreflight: false,
            agentPolicyStore: InMemoryAgentPolicyStore()
        )
        let server = HostShareServer(options: options) { listener }
        let sawConnectedPhase = Box(false)
        server.onPhase = { phase in
            if phase == .viewerConnected { sawConnectedPhase.value = true }
        }
        server.admitReadyPeer = { _ in nil }

        await MainActor.run { server.startListening() }
        _ = await Self.waitUntil(2.0) { server.phase == .listening }

        let link = InProcLink()
        let peer = QUICTransport.PeerCertificate(fingerprint: "deadbeef00001111", commonName: "revoked")
        listener.accept(link: link, peer: peer, autoEstablishOnStart: true)

        let cancelled = await Self.waitUntil(2.0) {
            !server.hasViewer && listener.currentTransport == nil
        }
        #expect(cancelled)
        #expect(!sawConnectedPhase.value)
        #expect(server.phase == .listening)

        await MainActor.run { server.stopAndDrainForUninstall() }
    }

    /// Thread-safe custom transport pair implementing both `HostSessionTransport`
    /// and `ViewerSessionTransport` (proving an embedder's own channel — WebRTC,
    /// custom QUIC, SFU — connects `HostShareServer` straight to `GlassActCanvasView`).
    private final class CustomPipeEndpoint: HostSessionTransport, ViewerSessionTransport, @unchecked Sendable {
        private let lock = NSLock()
        private let queue: DispatchQueue
        weak var peer: CustomPipeEndpoint?

        private var _onControl: (Data) -> Void = { _ in }
        private var _onDatagram: (Data) -> Void = { _ in }
        private var _onVideo: (Data) -> Void = { _ in }
        private var _onVideoReset: () -> Void = {}
        private var _onState: (TransportState) -> Void = { _ in }
        private var _state: TransportState = .connecting
        private var _started = false
        private var _closed = false
        private var _mediaRevoked = false
        private var _peerClosedCleanly = false

        var peerCertificate: QUICTransport.PeerCertificate?
        var observedHostFingerprint: String?
        var remoteAddress = "custom-pipe"
        var lastFailReason = ""

        init(queue: DispatchQueue) { self.queue = queue }

        var maxDatagramSize: Int { 1452 }
        var videoBacklogBytes: Int { 0 }
        var peerClosedCleanly: Bool { lock.withLock { _peerClosedCleanly } }

        var onControl: (Data) -> Void {
            get { lock.withLock { _onControl } }
            set { lock.withLock { _onControl = newValue } }
        }
        var onDatagram: (Data) -> Void {
            get { lock.withLock { _onDatagram } }
            set { lock.withLock { _onDatagram = newValue } }
        }
        var onVideo: (Data) -> Void {
            get { lock.withLock { _onVideo } }
            set { lock.withLock { _onVideo = newValue } }
        }
        var onVideoReset: () -> Void {
            get { lock.withLock { _onVideoReset } }
            set { lock.withLock { _onVideoReset = newValue } }
        }
        var onState: (TransportState) -> Void {
            get { lock.withLock { _onState } }
            set { lock.withLock { _onState = newValue } }
        }

        func start() {
            let shouldReady: Bool = lock.withLock {
                guard !_started, !_closed else { return false }
                _started = true
                return true
            }
            guard shouldReady else { return }
            emit(.ready)
        }

        func emit(_ next: TransportState) {
            let shouldEmit: Bool = lock.withLock {
                switch (_state, next) {
                case (.connecting, .ready), (.connecting, .failed), (.connecting, .cancelled),
                     (.ready, .failed), (.ready, .cancelled):
                    _state = next
                    return true
                default:
                    return false
                }
            }
            if shouldEmit {
                queue.async {
                    let cb = self.lock.withLock { self._onState }
                    cb(next)
                }
            }
        }

        func sendControl(_ data: Data) {
            guard !lock.withLock({ _closed }), let peer else { return }
            queue.async {
                let cb = peer.lock.withLock { peer._closed ? nil : peer._onControl }
                cb?(data)
            }
        }

        func sendDatagram(_ data: Data) {
            guard !lock.withLock({ _closed || _mediaRevoked }), let peer else { return }
            queue.async {
                let cb = peer.lock.withLock { peer._closed ? nil : peer._onDatagram }
                cb?(data)
            }
        }

        func sendVideo(_ data: Data) {
            guard !lock.withLock({ _closed || _mediaRevoked }), let peer else { return }
            queue.async {
                let cb = peer.lock.withLock { peer._closed ? nil : peer._onVideo }
                cb?(data)
            }
        }

        func revokeMedia() {
            lock.withLock { _mediaRevoked = true }
        }

        func cancel() {
            lock.withLock { _closed = true }
            emit(.cancelled)
            peer?.lock.withLock { self.peer?._closed = true }
            peer?.emit(.failed)
        }

        func close(after last: Data, grace: TimeInterval) {
            let already: Bool = lock.withLock {
                if _closed { return true }
                _closed = true
                return false
            }
            guard !already else { return }
            let peerRef = peer
            queue.async {
                if let peerRef {
                    let cb: ((Data) -> Void)? = peerRef.lock.withLock {
                        peerRef._peerClosedCleanly = true
                        return peerRef._closed ? nil : peerRef._onControl
                    }
                    cb?(last)
                    self.emit(.cancelled)
                    peerRef.lock.withLock { peerRef._closed = true }
                    peerRef.emit(.failed)
                } else {
                    self.emit(.cancelled)
                }
            }
        }
    }

    private final class CustomPipeListener: HostSessionListener, @unchecked Sendable {
        private let lock = NSLock()
        private var _onSessionTransport: (any HostSessionTransport) -> Void = { _ in }
        private var _onReady: () -> Void = {}
        private var _onFailed: (String) -> Void = { _ in }
        private var current: CustomPipeEndpoint?

        let port: UInt16? = nil
        let datagramPort: UInt16? = nil

        var onSessionTransport: (any HostSessionTransport) -> Void {
            get { lock.withLock { _onSessionTransport } }
            set { lock.withLock { _onSessionTransport = newValue } }
        }
        var onReady: () -> Void {
            get { lock.withLock { _onReady } }
            set { lock.withLock { _onReady = newValue } }
        }
        var onFailed: (String) -> Void {
            get { lock.withLock { _onFailed } }
            set { lock.withLock { _onFailed = newValue } }
        }

        func start() { onReady() }
        func resetSession() {
            let prev: CustomPipeEndpoint? = lock.withLock {
                let p = current
                current = nil
                return p
            }
            prev?.cancel()
        }
        func cancel() { resetSession() }

        func accept(_ endpoint: CustomPipeEndpoint) {
            let handler: (any HostSessionTransport) -> Void = lock.withLock {
                current = endpoint
                return _onSessionTransport
            }
            handler(endpoint)
        }
    }

    @Test("embeddable HostShareServer streams byte-exact IOSurface to GlassActCanvasView over a custom transport")
    @MainActor
    func embeddableServerToCanvasViewEndToEnd() async {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-embed-e2e-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let pipeQueue = DispatchQueue(label: "test.embed.pipe")
        let hostEndpoint = CustomPipeEndpoint(queue: pipeQueue)
        let viewerEndpoint = CustomPipeEndpoint(queue: pipeQueue)
        hostEndpoint.peer = viewerEndpoint
        viewerEndpoint.peer = hostEndpoint

        let listener = CustomPipeListener()
        let options = HostShareServer.Options(
            videoEncoders: .tileOnly,
            capabilities: [],
            dataDirectory: dir,
            viewerLogsDirectory: dir.appendingPathComponent("logs"),
            startCaptureOnConnect: false,
            requireScreenRecordingPreflight: false,
            agentPolicyStore: InMemoryAgentPolicyStore()
        )
        let server = HostShareServer(options: options) { listener }
        server.startListening()

        let listening = await Self.waitUntilMain(2.0) { server.phase == .listening }
        #expect(listening)

        let viewerSession = ViewerSession(
            transport: viewerEndpoint,
            deliversOnQueue: false,
            target: "custom-embed",
            options: .init(cursorMetadata: false, video: false, deviceName: "EmbedCanvas")
        )
        let canvasView = GlassActCanvasView(session: viewerSession, isInputEnabled: false)
        viewerSession.start()
        listener.accept(hostEndpoint)

        let connected = await Self.waitUntilMain(2.0) { server.phase == .viewerConnected }
        #expect(connected)

        let width = 128, height = 64
        let frame = Self.makeBGRA(width: width, height: height, seed: 77)
        server.submitBGRAFrame(frame, bytesPerRow: width * 4, width: width, height: height)

        let surfaceMatched = await Self.waitUntilMain(3.0) {
            canvasView.stepPresent()
            guard let surface = canvasView.presenter.currentSurface,
                  canvasView.grid?.width == width, canvasView.grid?.height == height else {
                return false
            }
            surface.lock(options: .readOnly, seed: nil)
            defer { surface.unlock(options: .readOnly, seed: nil) }
            var out = [UInt8](repeating: 0, count: width * height * 4)
            let srcBase = surface.baseAddress
            let srcStride = surface.bytesPerRow
            out.withUnsafeMutableBytes { dst in
                let dstBase = dst.baseAddress!
                for row in 0..<height {
                    dstBase.advanced(by: row * width * 4)
                        .copyMemory(from: srcBase.advanced(by: row * srcStride), byteCount: width * 4)
                }
            }
            return out == frame
        }
        #expect(surfaceMatched)

        viewerSession.stop()
        _ = viewerSession.waitUntilClosed(timeout: 2.0)
        server.stopAndDrainForUninstall()
        #expect(server.phase == .stopped)
    }

    private final class RecordingInputSink: InputEventSink, @unchecked Sendable {
        private let lock = NSLock()
        private var _keysDown: [CGKeyCode] = []
        private var _keyReleases: [CGKeyCode] = []

        var isTrusted: Bool { true }
        func currentPointerLocation() -> CGPoint? { .zero }
        func postMouse(type: CGEventType, at point: CGPoint, button: CGMouseButton, clickState: Int64, heldKeyCodes: Set<Int>) {}
        func postScroll(pixels: Bool, deltaX: Int32, deltaY: Int32, heldKeyCodes: Set<Int>) {}
        func postKey(code: CGKeyCode, keyDown: Bool, repeated: Bool, rawFlags: UInt32, heldKeyCodes: Set<Int>) {
            lock.withLock {
                if keyDown { _keysDown.append(code) } else { _keyReleases.append(code) }
            }
        }
        func postKeyPress(code: CGKeyCode) {}
        func postUnicodeChunk(_ utf16: [UInt16]) {}
        func postKeyRelease(code: CGKeyCode) {
            lock.withLock { _keyReleases.append(code) }
        }

        var keysDown: [CGKeyCode] { lock.withLock { _keysDown } }
        var keyReleases: [CGKeyCode] { lock.withLock { _keyReleases } }
    }

    @Test("pauseAgent releases any modifier key held in HostInputInjector")
    func pauseAgentReleasesHeldModifiers() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-server-pause-agent-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let listener = InProcHostListener(port: 4445, datagramPort: 4446)
        let sink = RecordingInputSink()
        let options = HostShareServer.Options(
            videoEncoders: .tileOnly,
            capabilities: [.input, .agentControl],
            dataDirectory: dir,
            viewerLogsDirectory: dir.appendingPathComponent("logs"),
            startCaptureOnConnect: false,
            requireScreenRecordingPreflight: false,
            agentPolicyStore: InMemoryAgentPolicyStore(allowControl: true, timeLimitMinutes: 60),
            inputSink: sink
        )
        let server = HostShareServer(options: options) { listener }
        await MainActor.run { server.startListening() }
        let isListening = await Self.waitUntil(2.0) { server.phase == .listening }
        #expect(isListening)

        let link = InProcLink()
        let viewerQueue = DispatchQueue(label: "test.hostserver.pause-agent")
        let viewer = ViewerEngine(transport: link.b, videoDecoders: nil, advertiseCursor: false, advertiseLossyTiles: false)
        link.b.onControl = { data in
            viewerQueue.async { viewer.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }
        link.b.onDatagram = { data in
            viewerQueue.async { viewer.handleDatagram(data, nowUS: MonotonicClock.nowUS) }
        }
        let peer = QUICTransport.PeerCertificate(fingerprint: "1122334455667788", commonName: "glassact-viewer")
        listener.accept(link: link, peer: peer, remoteAddress: "127.0.0.1", autoEstablishOnStart: true)

        let connected = await Self.waitUntil(2.0) { server.phase == .viewerConnected }
        #expect(connected)

        let frame = Self.makeBGRA(width: 64, height: 64, seed: 7)
        server.submitBGRAFrame(frame, bytesPerRow: 64 * 4, width: 64, height: 64)
        let running = await Self.waitUntil(2.0) {
            link.advance(toUS: MonotonicClock.nowUS)
            return viewerQueue.sync { viewer.state == .running }
        }
        #expect(running)

        // Agent announces itself and holds Left ⌘ (55) down; person at Host Mac pauses agent.
        viewerQueue.sync {
            viewer.sendAgentState(active: true, label: "test-agent")
            viewer.sendInput(kind: 5, x: 55, y: 0, a: 1 << 20, b: 0)
        }
        let sawCmdDown = await Self.waitUntil(2.0) {
            link.advance(toUS: MonotonicClock.nowUS)
            return sink.keysDown == [55]
        }
        #expect(sawCmdDown)

        await MainActor.run { server.pauseAgent() }
        let sawCmdReleased = await Self.waitUntil(2.0) {
            sink.keyReleases.contains(55)
        }
        #expect(sawCmdReleased)

        await MainActor.run { server.stopAndDrainForUninstall() }
        #expect(server.phase == .stopped)
    }
}

@Suite("HostShareServer QUIC Loopback", .serialized, .tags(.quic), .notInFastLane)
struct HostShareServerQUICTests {
    private final class Box<T>: @unchecked Sendable {
        private let lock = NSLock()
        private var _value: T
        init(_ value: T) { _value = value }
        var value: T {
            get { lock.withLock { _value } }
            set { lock.withLock { _value = newValue } }
        }
    }

    private static func waitUntil(_ seconds: Double, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return condition()
    }

    @Test("HostShareServer and ViewerSession exchange byte-exact frames and clean disconnect over loopback QUIC")
    func loopbackQUICEndToEnd() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-server-quic-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let hostID = try QUICIdentity.loadOrCreate(directory: dir, name: "host", commonName: "glassact-host")
        let hostFP = try QUICIdentity.fingerprint(of: hostID)
        let viewerID = try QUICIdentity.loadOrCreate(directory: dir, name: "viewer", commonName: "glassact-viewer")
        let viewerFP = try QUICIdentity.fingerprint(of: viewerID)

        let deviceNames = Box<[String]>([])
        let options = HostShareServer.Options(
            videoEncoders: .tileOnly,
            capabilities: [.viewerLogs],
            dataDirectory: dir,
            viewerLogsDirectory: dir.appendingPathComponent("logs"),
            startCaptureOnConnect: false,
            requireScreenRecordingPreflight: false,
            agentPolicyStore: InMemoryAgentPolicyStore()
        )
        let server = HostShareServer(options: options) {
            try QUICServer(port: 0, identity: hostID, authorizePeer: { peer in
                peer.fingerprint == viewerFP
            })
        }
        server.admitReadyPeer = { peer in
            guard let peer, peer.fingerprint == viewerFP else { return nil }
            return HostShareServer.SessionAdmission(viewOnly: false, isAgent: false, allowRemoteUnlock: false)
        }
        server.onViewerDeviceName = { _, name in deviceNames.value.append(name) }

        await MainActor.run { server.startListening() }
        let ready = await Self.waitUntil(5.0) {
            server.phase == .listening && server.boundPort != nil && server.boundDatagramPort != nil
        }
        try #require(ready)
        let port = try #require(server.boundPort)
        let dgramPort = try #require(server.boundDatagramPort)

        let session = ViewerSession(
            host: "127.0.0.1",
            port: port,
            fingerprint: hostFP,
            identity: viewerID,
            datagramPort: dgramPort,
            options: ViewerSession.Options(cursorMetadata: false, video: false, deviceName: "QUICLoopbackMac")
        )
        let sessionRunning = Box(false)
        let hostEndedReason = Box<String?>(nil)
        session.onRunning = { _ in sessionRunning.value = true }
        session.onHostEndedSession = { reason in hostEndedReason.value = reason }
        session.start()

        let stopped = Box(false)
        defer {
            session.stop()
            if !stopped.value {
                DispatchQueue.main.async { server.stopAndDrainForUninstall() }
            }
        }

        let connected = await Self.waitUntil(5.0) { server.phase == .viewerConnected }
        #expect(connected)

        // Push a synthetic 128x64 BGRA frame into HostShareServer
        let width = 128, height = 64
        var frame = [UInt8](repeating: 0, count: width * height * 4)
        var rng = SplitMix64(seed: 42)
        for i in stride(from: 0, to: frame.count, by: 4) {
            let v = rng.next()
            frame[i + 0] = UInt8(truncatingIfNeeded: v)
            frame[i + 1] = UInt8(truncatingIfNeeded: v >> 8)
            frame[i + 2] = UInt8(truncatingIfNeeded: v >> 16)
            frame[i + 3] = 0xFF
        }
        server.submitBGRAFrame(frame, bytesPerRow: width * 4, width: width, height: height)

        let running = await Self.waitUntil(5.0) { sessionRunning.value }
        #expect(running)

        // Submit once more after running (plus static drain) and verify exact canvas match
        server.submitBGRAFrame(frame, bytesPerRow: width * 4, width: width, height: height)
        let exactPixels = await Self.waitUntil(5.0) {
            session.queue.sync {
                session.engine.grid?.width == width
                    && session.engine.grid?.height == height
                    && session.engine.withCanvas { Array($0) } == frame
            }
        }
        #expect(exactPixels)

        let gotName = await Self.waitUntil(2.0) { deviceNames.value.contains("QUICLoopbackMac") }
        #expect(gotName)

        // Host-initiated disconnect notifies ViewerSession.onHostEndedSession
        await MainActor.run { server.disconnectViewer(status: "test complete") }
        let ended = await Self.waitUntil(5.0) { hostEndedReason.value != nil }
        #expect(ended)

        session.stop()
        stopped.value = true
        await MainActor.run { server.stopAndDrainForUninstall() }
    }

    #if os(macOS)
    @Test("HostShareServer and ViewerSession exchange byte-exact frames over sandboxed XPCHostListener + HostNetworkService")
    func loopbackXPCNetworkServiceEndToEnd() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-server-xpc-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let hostID = try QUICIdentity.loadOrCreate(directory: dir, name: "host", commonName: "glassact-host")
        let hostFP = try QUICIdentity.fingerprint(of: hostID)
        let viewerID = try QUICIdentity.loadOrCreate(directory: dir, name: "viewer", commonName: "glassact-viewer")
        let viewerFP = try QUICIdentity.fingerprint(of: viewerID)

        let networkService = HostNetworkService()
        defer { networkService.stop() }
        let endpoint = networkService.makeAnonymousEndpoint()

        let deviceNames = Box<[String]>([])
        let options = HostShareServer.Options(
            videoEncoders: .tileOnly,
            capabilities: [.viewerLogs],
            dataDirectory: dir,
            viewerLogsDirectory: dir.appendingPathComponent("logs"),
            startCaptureOnConnect: false,
            requireScreenRecordingPreflight: false,
            agentPolicyStore: InMemoryAgentPolicyStore()
        )
        let server = HostShareServer(options: options) {
            try XPCHostListener(
                endpoint: endpoint,
                port: 0,
                identity: hostID,
                approvedFingerprints: [viewerFP]
            )
        }
        server.admitReadyPeer = { peer in
            guard let peer, peer.fingerprint == viewerFP else { return nil }
            return HostShareServer.SessionAdmission(viewOnly: false, isAgent: false, allowRemoteUnlock: false)
        }
        server.onViewerDeviceName = { _, name in deviceNames.value.append(name) }

        await MainActor.run { server.startListening() }
        let ready = await Self.waitUntil(5.0) {
            server.phase == .listening && server.boundPort != nil && server.boundDatagramPort != nil
        }
        try #require(ready)
        let port = try #require(server.boundPort)
        let dgramPort = try #require(server.boundDatagramPort)

        let session = ViewerSession(
            host: "127.0.0.1",
            port: port,
            fingerprint: hostFP,
            identity: viewerID,
            datagramPort: dgramPort,
            options: ViewerSession.Options(cursorMetadata: false, video: false, deviceName: "XPCLoopbackMac")
        )
        let sessionRunning = Box(false)
        let hostEndedReason = Box<String?>(nil)
        session.onRunning = { _ in sessionRunning.value = true }
        session.onHostEndedSession = { reason in hostEndedReason.value = reason }
        session.start()

        let stopped = Box(false)
        defer {
            session.stop()
            if !stopped.value {
                DispatchQueue.main.async { server.stopAndDrainForUninstall() }
            }
        }

        let connected = await Self.waitUntil(5.0) { server.phase == .viewerConnected }
        #expect(connected)

        let width = 128, height = 64
        var frame1 = [UInt8](repeating: 0, count: width * height * 4)
        var rng = SplitMix64(seed: 99)
        for i in stride(from: 0, to: frame1.count, by: 4) {
            let v = rng.next()
            frame1[i + 0] = UInt8(truncatingIfNeeded: v)
            frame1[i + 1] = UInt8(truncatingIfNeeded: v >> 8)
            frame1[i + 2] = UInt8(truncatingIfNeeded: v >> 16)
            frame1[i + 3] = 0xFF
        }
        server.submitBGRAFrame(frame1, bytesPerRow: width * 4, width: width, height: height)

        let running = await Self.waitUntil(5.0) { sessionRunning.value }
        #expect(running)

        server.submitBGRAFrame(frame1, bytesPerRow: width * 4, width: width, height: height)
        let exactPixels1 = await Self.waitUntil(5.0) {
            session.queue.sync {
                session.engine.grid?.width == width
                    && session.engine.grid?.height == height
                    && session.engine.withCanvas { Array($0) } == frame1
            }
        }
        #expect(exactPixels1)

        // Incremental dirty-rect update on tile (1, 0)
        var frame2 = frame1
        for y in 0..<64 {
            for x in 64..<128 {
                let i = (y * width + x) * 4
                frame2[i + 0] = 0x22
                frame2[i + 1] = 0x88
                frame2[i + 2] = 0xCC
                frame2[i + 3] = 0xFF
            }
        }
        server.submitBGRAFrame(
            frame2,
            bytesPerRow: width * 4,
            width: width,
            height: height,
            dirtyRects: [DirtyRect(x: 64, y: 0, width: 64, height: 64)]
        )
        let exactPixels2 = await Self.waitUntil(5.0) {
            session.queue.sync { session.engine.withCanvas { Array($0) } == frame2 }
        }
        #expect(exactPixels2)

        let gotName = await Self.waitUntil(2.0) { deviceNames.value.contains("XPCLoopbackMac") }
        #expect(gotName)

        await MainActor.run { server.disconnectViewer(status: "xpc test complete") }
        let ended = await Self.waitUntil(5.0) { hostEndedReason.value != nil }
        #expect(ended)

        session.stop()
        stopped.value = true
        await MainActor.run { server.stopAndDrainForUninstall() }
    }
    #endif
}
