import CoreGraphics
import Foundation
import GlassActCore
import GlassActSession
import GlassActShare
import GlassActTestSupport
import GlassActTransport
import GlassActWire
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
}
