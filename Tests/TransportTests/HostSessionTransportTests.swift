import Foundation
import GlassActTransport
import Testing

/// `HostSessionTransport`, `HostSessionListener`, `InProcHostListener`, and
/// `InProcTransport` lifecycle/revocation/graceful-close contracts (#42).
@Suite struct HostSessionTransportTests {
    @Test func inProcHostListenerAcceptSupersedeResetFailAndCancel() {
        let listener = InProcHostListener(port: 4990, datagramPort: 4991)
        #expect(listener.port == 4990)
        #expect(listener.datagramPort == 4991)
        #expect(!listener.isStarted)

        var readyCount = 0
        var accepted: [any HostSessionTransport] = []
        var failures: [String] = []
        listener.onReady = { readyCount += 1 }
        listener.onSessionTransport = { accepted.append($0) }
        listener.onFailed = { failures.append($0) }

        listener.start()
        listener.start() // idempotent
        #expect(readyCount == 1)
        #expect(listener.isStarted)

        let peer1 = QUICTransport.PeerCertificate(fingerprint: "aa:bb", commonName: "viewer-1")
        let link1 = listener.accept(peer: peer1, remoteAddress: "10.0.0.1", autoEstablishOnStart: true)
        #expect(accepted.count == 1)
        #expect(accepted[0].peerCertificate == peer1)
        #expect(accepted[0].remoteAddress == "10.0.0.1")
        accepted[0].start()
        #expect(link1.a.state == .ready)
        #expect(link1.b.state == .ready)

        // Accepting a second session cancels the prior session (single-session contract).
        let peer2 = QUICTransport.PeerCertificate(fingerprint: "cc:dd", commonName: "glassact-agent")
        let link2 = listener.accept(peer: peer2, remoteAddress: "10.0.0.2")
        #expect(link1.a.state == .cancelled)
        #expect(link1.b.state == .failed)
        #expect(accepted.count == 2)
        #expect(accepted[1].peerCertificate?.isAgent == true)

        // resetSession cancels the active transport without stopping the listener.
        listener.resetSession()
        #expect(link2.a.state == .cancelled)
        #expect(listener.isStarted)

        // cancel shuts down the listener and cancels any subsequent accept immediately.
        let link3 = listener.accept()
        listener.cancel()
        #expect(link3.a.state == .cancelled)
        #expect(!listener.isStarted)
        let link4 = listener.accept()
        #expect(link4.a.state == .cancelled)
        #expect(accepted.count == 3)

        // fail emits onFailed and tears down active session.
        let listener2 = InProcHostListener()
        listener2.onFailed = { failures.append($0) }
        listener2.start()
        let link5 = listener2.accept()
        listener2.fail("bind failed")
        #expect(link5.a.state == .cancelled)
        #expect(failures == ["bind failed"])
        #expect(!listener2.isStarted)
    }

    @Test func inProcTransportRevokeMediaDropsDatagramsAndVideoKeepsControl() {
        let link = InProcLink(faults: .none)
        link.establish()

        var controls: [Data] = []
        var datagrams: [Data] = []
        var videos: [Data] = []
        link.b.onControl = { controls.append($0) }
        link.b.onDatagram = { datagrams.append($0) }
        link.b.onVideo = { videos.append($0) }

        let host: any HostSessionTransport = link.a
        host.sendControl(Data([1]))
        host.sendDatagram(Data([2]))
        host.sendVideo(Data([3]))
        link.advance(toUS: 100_000)
        #expect(controls == [Data([1])])
        #expect(datagrams == [Data([2])])
        #expect(videos == [Data([3])])

        host.revokeMedia()
        #expect(link.a.mediaRevoked)
        host.sendControl(Data([4]))
        host.sendDatagram(Data([5]))
        host.sendVideo(Data([6]))
        link.advance(toUS: 200_000)
        #expect(controls == [Data([1]), Data([4])])
        #expect(datagrams == [Data([2])])
        #expect(videos == [Data([3])])
    }

    @Test func inProcTransportGracefulCloseDeliversFinalControlAndMarksPeerClean() {
        var faults = FaultConfig()
        faults.latencyMinUS = 10_000
        faults.latencyMaxUS = 10_000
        let link = InProcLink(faults: faults)
        link.establish()

        var peerControls: [Data] = []
        var hostStates: [TransportState] = []
        var viewerStates: [TransportState] = []
        link.b.onControl = { peerControls.append($0) }
        link.a.onState = { hostStates.append($0) }
        link.b.onState = { viewerStates.append($0) }

        let host: any HostSessionTransport = link.a
        host.close(after: Data([0x99, 0x01]))
        // Further control writes after close are ignored.
        host.sendControl(Data([0xAA]))
        link.advance(toUS: 50_000)

        #expect(peerControls == [Data([0x99, 0x01])])
        #expect(link.b.peerClosedCleanly)
        #expect(link.a.lastFailReason == "closed locally")
        #expect(hostStates == [.cancelled])
        #expect(viewerStates == [.failed])
    }

    @Test func inProcTransportSilencedGracefulCloseCompletesAfterGrace() {
        let link = InProcLink(faults: .none)
        link.establish()
        link.silenceAToB = true

        var hostStates: [TransportState] = []
        link.a.onState = { hostStates.append($0) }
        link.a.close(after: Data([1]), grace: 0.25)

        link.advance(toUS: 200_000)
        #expect(hostStates.isEmpty)
        link.advance(toUS: 250_000)
        #expect(hostStates == [.cancelled])
        #expect(!link.b.peerClosedCleanly)
    }

    @Test func inProcTransportVideoResetCallbackFires() {
        let link = InProcLink(faults: .none)
        var resets = 0
        let host: any HostSessionTransport = link.a
        host.onVideoReset = { resets += 1 }
        link.a.triggerVideoReset()
        #expect(resets == 1)
    }

    @Test func quicTypesConformToHostSessionProtocols() {
        func requireTransport<T: HostSessionTransport>(_: T.Type) {}
        func requireListener<T: HostSessionListener>(_: T.Type) {}
        requireTransport(QUICTransport.self)
        requireTransport(InProcTransport.self)
        requireListener(QUICServer.self)
        requireListener(InProcHostListener.self)
    }
}
