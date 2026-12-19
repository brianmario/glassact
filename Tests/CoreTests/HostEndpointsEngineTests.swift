import GlassActCore
import GlassActTransport
import GlassActWire
import Testing

@Suite("HostEngine & ViewerEngine HOST_ENDPOINTS negotiation (§3.5, §3.8, §12)")
struct HostEndpointsEngineTests {
    @Test func engineNegotiatesHostEndpointsAndEmitsOnlyOnChange_INV10() {
        let link = InProcLink()
        let host = HostEngine(width: 64, height: 64, transport: link.a)
        host.extraHelloCaps |= WireCaps.hostEndpoints
        let initial = [
            WireHostEndpoint(kind: HostEndpointKind.tailscale, port: 4433, host: "100.64.1.8"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4433, host: "192.168.1.8"),
        ]
        host.setHostEndpoints(initial)

        let viewer = ViewerEngine(transport: link.b, videoDecoders: nil, advertiseCursor: false, advertiseLossyTiles: false)
        var receivedLists: [[WireHostEndpoint]] = []
        viewer.onHostEndpoints = { receivedLists.append($0) }

        link.a.onControl = { host.handleControl($0, nowUS: 1_000) }
        link.b.onControl = { viewer.handleControl($0, nowUS: 1_000) }

        host.start(nowUS: 1_000)
        link.advance(toUS: 2_000)

        #expect(host.state == .running)
        #expect(viewer.state == .running)
        #expect(host.hostEndpointsNegotiated)
        #expect(viewer.hostSupportsEndpoints)
        #expect(receivedLists == [initial])

        // Re-setting the exact same list (even with duplicate entries) emits zero control traffic (INV-10).
        host.setHostEndpoints(initial + initial)
        link.advance(toUS: 3_000)
        #expect(receivedLists.count == 1)

        // Adding a newly discovered LAN address pushes exactly one update.
        let updated = initial + [WireHostEndpoint(kind: HostEndpointKind.lan, port: 4433, host: "studio.local")]
        host.setHostEndpoints(updated)
        link.advance(toUS: 4_000)
        #expect(receivedLists == [initial, updated])

        // In-session rebuild (`continueSession`) preserves `lastSentHostEndpoints` without re-sending unchanged list.
        let rebuilt = HostEngine(width: 128, height: 64, transport: link.a)
        rebuilt.extraHelloCaps |= WireCaps.hostEndpoints | WireCaps.geometryFinal
        rebuilt.continueSession(from: host)
        link.a.onControl = { rebuilt.handleControl($0, nowUS: 5_000) }
        rebuilt.start(nowUS: 5_000)
        link.advance(toUS: 6_000)
        #expect(rebuilt.state == .running)
        #expect(rebuilt.hostEndpointsNegotiated)
        #expect(receivedLists.count == 2)
    }

    @Test func olderViewerWithoutCapNeverReceivesHostEndpoints_Section12() {
        let link = InProcLink()
        let host = HostEngine(width: 64, height: 64, transport: link.a)
        host.extraHelloCaps |= WireCaps.hostEndpoints
        host.setHostEndpoints([WireHostEndpoint(kind: HostEndpointKind.tailscale, port: 4433, host: "100.64.1.8")])

        let olderViewer = ViewerEngine(transport: link.b, videoDecoders: nil, advertiseCursor: false, advertiseLossyTiles: false)
        olderViewer.advertiseHostEndpoints = false
        var saw0x25OnWire = false
        var callbackCount = 0
        olderViewer.onHostEndpoints = { _ in callbackCount += 1 }

        link.a.onControl = { host.handleControl($0, nowUS: 1_000) }
        link.b.onControl = { data in
            var d = ControlDeframer()
            d.append(Array(data))
            while let ev = d.next() {
                if case .message(.hostEndpoints) = ev { saw0x25OnWire = true }
            }
            olderViewer.handleControl(data, nowUS: 1_000)
        }

        host.start(nowUS: 1_000)
        link.advance(toUS: 2_000)
        host.setHostEndpoints([WireHostEndpoint(kind: HostEndpointKind.lan, port: 4433, host: "10.0.0.2")])
        link.advance(toUS: 3_000)

        #expect(host.state == .running)
        #expect(!host.hostEndpointsNegotiated)
        #expect(!olderViewer.hostSupportsEndpoints)
        #expect(!saw0x25OnWire)
        #expect(callbackCount == 0)
    }
}
