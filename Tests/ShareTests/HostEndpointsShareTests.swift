import CoreGraphics
import Foundation
import GlassActCore
import GlassActShare
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import Testing

@Suite("HostShareServer HOST_ENDPOINTS push")
struct HostEndpointsShareTests {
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
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }

    @Test("HostShareServer pushes HOST_ENDPOINTS after HELLO_OK and on mid-session Tailscale interface change")
    func pushesEndpointsOnHandshakeAndRefresh() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-hostendpoints-share-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let listener = InProcHostListener(port: 4533, datagramPort: 4534)
        let currentEndpoints = Box<[WireHostEndpoint]>([
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4533, host: "192.168.1.50"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4533, host: "Studio.local"),
        ])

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
        server.hostEndpointsProvider = { _ in currentEndpoints.value }

        await MainActor.run { server.startListening() }
        defer { Task { @MainActor in server.stop() } }
        #expect(await Self.waitUntil(2.0) { server.phase == .listening })

        let link = InProcLink()
        let viewerQueue = DispatchQueue(label: "test.hostendpoints.viewer")
        let viewer = ViewerEngine(transport: link.b, videoDecoders: nil, advertiseCursor: false, advertiseLossyTiles: false)
        let received = Box<[[WireHostEndpoint]]>([])
        viewer.onHostEndpoints = { list in
            var copy = received.value
            copy.append(list)
            received.value = copy
        }
        link.b.onControl = { data in
            viewerQueue.async { viewer.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }
        link.b.onDatagram = { data in
            viewerQueue.async { viewer.handleDatagram(data, nowUS: MonotonicClock.nowUS) }
        }

        let peer = QUICTransport.PeerCertificate(
            fingerprint: String(repeating: "c", count: 64),
            commonName: "glassact-viewer"
        )
        listener.accept(link: link, peer: peer, remoteAddress: "127.0.0.1", autoEstablishOnStart: true)
        #expect(await Self.waitUntil(2.0) { server.phase == .viewerConnected })

        let frame = [UInt8](repeating: 0x7F, count: 64 * 64 * 4)
        server.submitBGRAFrame(frame, bytesPerRow: 64 * 4, width: 64, height: 64)

        let gotInitial = await Self.waitUntil(3.0) {
            link.advance(toUS: MonotonicClock.nowUS)
            return received.value.count == 1
        }
        #expect(gotInitial)
        #expect(received.value.first == [
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4533, host: "192.168.1.50"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4533, host: "Studio.local"),
        ])

        // Tailscale `utun*` comes online mid-session -> `refreshAdvertisedEndpoints()` pushes updated list.
        let withTailscale = [
            WireHostEndpoint(kind: HostEndpointKind.tailscale, port: 4533, host: "100.99.8.7"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4533, host: "192.168.1.50"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4533, host: "Studio.local"),
        ]
        currentEndpoints.value = withTailscale
        server.refreshAdvertisedEndpoints()

        let gotUpdate = await Self.waitUntil(2.0) {
            link.advance(toUS: MonotonicClock.nowUS)
            return received.value.count == 2
        }
        #expect(gotUpdate)
        #expect(received.value.last == withTailscale)
    }
}
