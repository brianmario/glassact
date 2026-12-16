import CoreGraphics
import Foundation
import GlassActCore
import GlassActSession
import GlassActShare
import GlassActTransport
import GlassActWire
import Testing

@Suite("DiagnosticsBundleSession")
struct DiagnosticsBundleSessionTests {
    private final class Box<T>: @unchecked Sendable {
        private let lock = NSLock()
        private var _value: T
        init(_ value: T) { _value = value }
        var value: T {
            get { lock.withLock { _value } }
            set { lock.withLock { _value = newValue } }
        }
    }

    private final class PipeEndpoint: HostSessionTransport, ViewerSessionTransport, @unchecked Sendable {
        private let lock = NSLock()
        private let queue: DispatchQueue
        weak var peer: PipeEndpoint?
        var dropDiagnosticsCollect = false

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
        var remoteAddress = "diag-pipe"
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
            if shouldReady { emit(.ready) }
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
            if dropDiagnosticsCollect, data.first == 0x22 { return }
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

        func revokeMedia() { lock.withLock { _mediaRevoked = true } }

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

    private final class PipeListener: HostSessionListener, @unchecked Sendable {
        private let lock = NSLock()
        private var _onSessionTransport: (any HostSessionTransport) -> Void = { _ in }
        private var _onReady: () -> Void = {}
        private var _onFailed: (String) -> Void = { _ in }
        private var current: PipeEndpoint?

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
            let prev: PipeEndpoint? = lock.withLock {
                let p = current
                current = nil
                return p
            }
            prev?.cancel()
        }
        func cancel() { resetSession() }

        func accept(_ endpoint: PipeEndpoint) {
            let handler: (any HostSessionTransport) -> Void = lock.withLock {
                current = endpoint
                return _onSessionTransport
            }
            handler(endpoint)
        }
    }

    private static func makeBGRA(width: Int, height: Int, seed: UInt8) -> [UInt8] {
        var buf = [UInt8](repeating: 0, count: width * height * 4)
        for i in stride(from: 0, to: buf.count, by: 4) {
            buf[i + 0] = seed
            buf[i + 1] = seed &+ 17
            buf[i + 2] = seed &+ 43
            buf[i + 3] = 255
        }
        return buf
    }

    @MainActor
    private static func waitUntil(_ seconds: Double, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }

    @Test("Viewer-initiated and Host-initiated diagnostics bundles package both sides and respect single-host privacy")
    @MainActor
    func bidirectionalDiagnosticsBundleEndToEnd() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-diag-session-\(UUID().uuidString)", isDirectory: true)
        let suiteName = "glassact.test.diag.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer {
            defaults.removePersistentDomain(forName: suiteName)
            try? FileManager.default.removeItem(at: dir)
        }

        let hostDataDir = dir.appendingPathComponent("host-data", isDirectory: true)
        let hostLogsDir = dir.appendingPathComponent("host-logs", isDirectory: true)
        let viewerLogsDir = dir.appendingPathComponent("viewer-logs", isDirectory: true)
        try FileManager.default.createDirectory(at: viewerLogsDir, withIntermediateDirectories: true)

        // Seed Viewer logs: current log, an earlier log for this same host (included),
        // an earlier log containing another host (MUST be excluded per §13!), and a crash report.
        let currentViewerLog = viewerLogsDir.appendingPathComponent("viewer-20261216-091500.log")
        try Data("t=0.010 session_start host=10.0.0.5 port=4433 host_fp=1122334455667788 viewer_fp=aabbccdd\n".utf8)
            .write(to: currentViewerLog)

        let sameHostOldLog = viewerLogsDir.appendingPathComponent("viewer-20261216-080000.log")
        try Data("t=0.020 session_start host=10.0.0.5 port=4433 host_fp=1122334455667788 viewer_fp=aabbccdd\n".utf8)
            .write(to: sameHostOldLog)

        let foreignHostOldLog = viewerLogsDir.appendingPathComponent("viewer-20261216-070000.log")
        try Data("t=0.020 session_start host=192.168.1.99 port=4433 host_fp=deadbeefcafebabe viewer_fp=aabbccdd\n".utf8)
            .write(to: foreignHostOldLog)

        let viewerCrashStore = CrashReportStore(
            directory: viewerLogsDir.appendingPathComponent("CrashReports", isDirectory: true),
            prefix: "viewer"
        )
        _ = viewerCrashStore.save(
            Data("{\"hangDiagnostics\":[{\"diagnosticMetaData\":{\"hangDuration\":\"3 sec\"}}]}".utf8),
            timestamp: Date(timeIntervalSince1970: 1_797_400_000)
        )

        let pipeQueue = DispatchQueue(label: "test.diag.pipe")
        let hostEP = PipeEndpoint(queue: pipeQueue)
        let viewerEP = PipeEndpoint(queue: pipeQueue)
        hostEP.peer = viewerEP
        viewerEP.peer = hostEP
        hostEP.peerCertificate = .init(fingerprint: "aabbccdd00112233", commonName: "glassact-viewer")
        viewerEP.observedHostFingerprint = "11223344556677889900aabbccddeeff"

        let listener = PipeListener()
        let server = HostShareServer(
            options: .init(
                videoEncoders: .tileOnly,
                capabilities: [.viewerLogs],
                dataDirectory: hostDataDir,
                viewerLogsDirectory: hostLogsDir.appendingPathComponent("from-viewer", isDirectory: true),
                persistStatusLog: true,
                startCaptureOnConnect: false,
                requireScreenRecordingPreflight: false,
                agentPolicyStore: InMemoryAgentPolicyStore()
            )
        ) { listener }

        server.startListening()
        let controller = ViewerController(
            transport: viewerEP,
            target: "host=10.0.0.5 port=4433",
            pinnedHostFingerprint: "11223344556677889900aabbccddeeff",
            viewerFingerprint: "aabbccdd00112233",
            video: false
        )
        controller.diagnosticsCurrentLogURL = currentViewerLog
        controller.diagnosticsCrashReportStore = viewerCrashStore
        controller.diagnosticsLedgerDefaults = defaults
        controller.logChunkIntervalOverride = 0.001
        controller.start()
        listener.accept(hostEP)

        let frame = Self.makeBGRA(width: 128, height: 64, seed: 42)
        let hostReady = await Self.waitUntil(2.0) { server.phase == .viewerConnected }
        #expect(hostReady)
        server.submitBGRAFrame(frame, bytesPerRow: 128 * 4, width: 128, height: 64)

        let sessionReady = await Self.waitUntil(2.0) {
            controller.configuredGrid() != nil
        }
        #expect(sessionReady)

        // 1. Viewer-initiated bundle
        let viewerProgress = Box<[String]>([])
        controller.requestDiagnosticsBundle { msg in
            viewerProgress.value.append(msg)
        }

        let viewerSavedDone = await Self.waitUntil(3.0) {
            viewerProgress.value.contains { $0.hasPrefix("saved diagnostics bundle on the host: ") }
        }
        #expect(viewerSavedDone, "Progress messages: \(viewerProgress.value)")

        let bundlesAfterViewer = DiagnosticsBundleStore(directory: server.diagnosticsDirectory).bundles()
        #expect(bundlesAfterViewer.count == 1)
        let firstZip = try Data(contentsOf: bundlesAfterViewer[0])
        let extracted1 = try ZipArchive.extract(firstZip)
        let root1 = String(bundlesAfterViewer[0].lastPathComponent.dropLast(4))

        #expect(extracted1["\(root1)/manifest.json"] != nil)
        #expect(extracted1["\(root1)/host-snapshot.json"] != nil)
        #expect(extracted1["\(root1)/host-events.log"] != nil)
        #expect(extracted1["\(root1)/viewer/viewer-snapshot.json"] != nil)
        #expect(extracted1["\(root1)/viewer/viewer-20261216-091500.log"] != nil)
        #expect(extracted1["\(root1)/viewer/viewer-20261216-080000.log"] != nil)
        // Foreign host's log MUST NOT be uploaded or bundled (§13)!
        #expect(extracted1["\(root1)/viewer/viewer-20261216-070000.log"] == nil)
        #expect(extracted1.keys.contains { $0.hasPrefix("\(root1)/viewer-crash-reports/viewer-hang-") })

        let decodedHostSnap = try JSONDecoder().decode(
            HostDiagnosticsSnapshot.self,
            from: #require(extracted1["\(root1)/host-snapshot.json"])
        )
        #expect(decodedHostSnap.hasViewer)
        #expect(decodedHostSnap.engine?.diagnosticsBundleNegotiated == true)
        #expect(decodedHostSnap.engine?.width == 128)
        #expect(decodedHostSnap.engine?.height == 64)

        let decodedViewerSnap = try JSONDecoder().decode(
            ViewerDiagnosticsSnapshot.self,
            from: #require(extracted1["\(root1)/viewer/viewer-snapshot.json"])
        )
        #expect(decodedViewerSnap.engine.width == 128)
        #expect(decodedViewerSnap.engine.hostSupportsDiagnosticsBundle)

        // 2. Host-initiated bundle while Viewer is live (`DIAGNOSTICS_COLLECT` → Viewer uploads & replies)
        let hostResultBox = Box<Result<DiagnosticsBundleStore.SavedBundle, any Error>?>(nil)
        server.saveDiagnosticsBundle(collectTimeoutSeconds: 3.0) { res in
            hostResultBox.value = res
        }
        let hostSavedDone = await Self.waitUntil(3.0) { hostResultBox.value != nil }
        #expect(hostSavedDone)
        let hostSaved = try #require(hostResultBox.value).get()
        #expect(hostSaved.includesViewerSnapshot)
        let extracted2 = try ZipArchive.extract(Data(contentsOf: hostSaved.url))
        let root2 = String(hostSaved.name.dropLast(4))
        let manifest2 = try JSONDecoder().decode(
            HostDiagnosticsManifest.self,
            from: #require(extracted2["\(root2)/manifest.json"])
        )
        #expect(manifest2.trigger == "host")
        #expect(manifest2.viewerBundleNegotiated)

        // 3. Unresponsive Viewer timeout still produces a Host diagnostics bundle cleanly
        hostEP.dropDiagnosticsCollect = true
        let timeoutBox = Box<Result<DiagnosticsBundleStore.SavedBundle, any Error>?>(nil)
        server.saveDiagnosticsBundle(collectTimeoutSeconds: 0.1) { res in
            timeoutBox.value = res
        }
        let timeoutDone = await Self.waitUntil(2.0) { timeoutBox.value != nil }
        #expect(timeoutDone)
        let timedOutSaved = try #require(timeoutBox.value).get()
        let extracted3 = try ZipArchive.extract(Data(contentsOf: timedOutSaved.url))
        let root3 = String(timedOutSaved.name.dropLast(4))
        let manifest3 = try JSONDecoder().decode(
            HostDiagnosticsManifest.self,
            from: #require(extracted3["\(root3)/manifest.json"])
        )
        #expect(manifest3.trigger == "host-timeout")

        controller.stop()
        server.stopAndDrainForUninstall()
    }

    @Test("Offline Host export and older non-diagnosticsBundle Viewer fallback (§12)")
    @MainActor
    func offlineAndLegacyPeerFallback() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-diag-offline-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let listener = PipeListener()
        let server = HostShareServer(
            options: .init(
                videoEncoders: .tileOnly,
                capabilities: [.viewerLogs],
                dataDirectory: dir.appendingPathComponent("data", isDirectory: true),
                viewerLogsDirectory: dir.appendingPathComponent("logs/from-viewer", isDirectory: true),
                startCaptureOnConnect: false,
                requireScreenRecordingPreflight: false,
                agentPolicyStore: InMemoryAgentPolicyStore()
            )
        ) { listener }
        server.startListening()

        // Offline export (no Viewer connected) completes immediately without waiting.
        let offlineBox = Box<Result<DiagnosticsBundleStore.SavedBundle, any Error>?>(nil)
        server.saveDiagnosticsBundle(collectTimeoutSeconds: 5.0) { res in
            offlineBox.value = res
        }
        let offlineDone = await Self.waitUntil(2.0) { offlineBox.value != nil }
        #expect(offlineDone)
        let offlineBundle = try #require(offlineBox.value).get()
        let extractedOffline = try ZipArchive.extract(Data(contentsOf: offlineBundle.url))
        let offlineRoot = String(offlineBundle.name.dropLast(4))
        let offlineManifest = try JSONDecoder().decode(
            HostDiagnosticsManifest.self,
            from: #require(extractedOffline["\(offlineRoot)/manifest.json"])
        )
        #expect(offlineManifest.trigger == "host-offline")
        #expect(!offlineManifest.viewerBundleNegotiated)

        // Connect an older Viewer that omits `WireCaps.diagnosticsBundle`: Host exports immediately
        // without blocking on `collectTimeoutSeconds`.
        let pipeQueue = DispatchQueue(label: "test.diag.legacy")
        let hostEP = PipeEndpoint(queue: pipeQueue)
        let viewerEP = PipeEndpoint(queue: pipeQueue)
        hostEP.peer = viewerEP
        viewerEP.peer = hostEP

        let legacyViewer = ViewerController(transport: viewerEP, video: false)
        legacyViewer.queue.sync {
            legacyViewer.engine.advertiseDiagnosticsBundle = false
        }
        legacyViewer.start()
        listener.accept(hostEP)

        let frame = Self.makeBGRA(width: 64, height: 64, seed: 7)
        let connected = await Self.waitUntil(2.0) { server.phase == .viewerConnected }
        #expect(connected)
        server.submitBGRAFrame(frame, bytesPerRow: 64 * 4, width: 64, height: 64)
        let gridReady = await Self.waitUntil(2.0) { legacyViewer.configuredGrid() != nil }
        #expect(gridReady)

        let legacyBox = Box<Result<DiagnosticsBundleStore.SavedBundle, any Error>?>(nil)
        let t0 = Date()
        server.saveDiagnosticsBundle(collectTimeoutSeconds: 5.0) { res in
            legacyBox.value = res
        }
        let legacyDone = await Self.waitUntil(1.5) { legacyBox.value != nil }
        #expect(legacyDone)
        #expect(Date().timeIntervalSince(t0) < 1.5)
        let legacySaved = try #require(legacyBox.value).get()
        let extractedLegacy = try ZipArchive.extract(Data(contentsOf: legacySaved.url))
        let legacyRoot = String(legacySaved.name.dropLast(4))
        let legacyManifest = try JSONDecoder().decode(
            HostDiagnosticsManifest.self,
            from: #require(extractedLegacy["\(legacyRoot)/manifest.json"])
        )
        #expect(legacyManifest.trigger == "host")
        #expect(!legacyManifest.viewerBundleNegotiated)

        legacyViewer.stop()
        server.stopAndDrainForUninstall()
    }
}
