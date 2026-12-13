import Foundation
import GlassActCore
import GlassActWire
import Testing

@Suite struct SystemAudioNegotiationTests {
    private let both = WireCaps.systemAudio | WireCaps.audioOpus

    private func hello(_ caps: UInt32) -> Data {
        Data(ControlMessage.hello(ver: WireVersion.current, width: 128, height: 64, tileSize: 64,
                                  pixfmt: PixelFormat.bgra8sRGB, caps: caps).encoded())
    }

    @Test func bothFlagsRequiredInBothDirectionsIncludingOldPeers() throws {
        for hostBits in [0, WireCaps.systemAudio, WireCaps.audioOpus, both] {
            for viewerBits in [0, WireCaps.systemAudio, WireCaps.audioOpus, both] {
                let wire = CaptureTransport()
                let viewer = ViewerEngine(transport: wire)
                viewer.audioCapabilities = viewerBits
                viewer.handleControl(hello(hostBits), nowUS: 1)
                let reply = try #require(controlMessages(wire.sentControl).first)
                guard case let .helloOK(_, bits, _, _, _, _) = reply else {
                    Issue.record("expected HELLO_OK")
                    return
                }
                let enabled = hostBits == both && viewerBits == both
                #expect(bits & both == (enabled ? both : 0))
                let host = HostEngine(width: 128, height: 64, transport: CaptureTransport())
                host.extraHelloCaps = hostBits
                host.start(nowUS: 0)
                // An unsolicited codec bit must not activate the Host, either.
                host.handleControlMessage(.helloOK(ver: WireVersion.current, caps: viewerBits,
                                                   geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 0), nowUS: 2)
                #expect(host.state == .running)
                #expect(host.negotiatedAudioCodecs == (enabled ? WireCaps.audioOpus : 0))
            }
        }
    }

    @Test func geometryRequestDoesNotStartCapture() {
        let host = HostEngine(width: 128, height: 64, transport: CaptureTransport())
        host.extraHelloCaps = both
        host.start(nowUS: 0)
        host.handleControlMessage(.helloOK(ver: WireVersion.current, caps: both, geoMode: GeometryMode.scale,
                                           geoWidth: 64, geoHeight: 64, geoScale: 1), nowUS: 1)
        #expect(host.state == .helloSent)
        #expect(host.negotiatedAudioCodecs == 0)
    }

    @Test func unlockDuringRebuildClearsMuteOnTheFinalHandshake() {
        let wire = CaptureTransport()
        let previous = HostEngine(width: 128, height: 64, transport: wire)
        let reply = ControlMessage.helloOK(ver: WireVersion.current, caps: both,
                                           geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 0)
        previous.extraHelloCaps = both
        previous.start(nowUS: 0)
        previous.handleControlMessage(reply, nowUS: 1)
        previous.setHostNotice(HostNotice.screenLocked)
        let next = HostEngine(width: 256, height: 128, transport: wire)
        next.extraHelloCaps = both
        next.setHostNotice(HostNotice.screenLocked)
        next.continueSession(from: previous)
        next.start(nowUS: 2)
        next.setHostNotice(HostNotice.none)
        next.handleControlMessage(reply, nowUS: 3)
        let notices = controlMessages(wire.sentControl).compactMap { message -> UInt8? in
            if case let .hostNotice(code) = message { return code }
            return nil
        }
        #expect(notices == [HostNotice.screenLocked, HostNotice.none])
        #expect(next.negotiatedAudioCodecs == WireCaps.audioOpus)
    }

    @Test func noAudioACKsOrPlaybackDuringPauseLockRebuildOrTeardown() throws {
        let wire = CaptureTransport()
        let viewer = ViewerEngine(transport: wire)
        viewer.audioCapabilities = both
        var arrivals = 0, resets = 0
        viewer.onAudioPacket = { _, _, codecs, _ in
            #expect(codecs == WireCaps.audioOpus)
            arrivals += 1
        }
        viewer.onAudioReset = { resets += 1 }
        let header = AudioDatagram(sequence: 1, generation: 1, codec: AudioCodec.opus)
        let packet = try #require(Data(repeating: 0xf4, count: 120).withUnsafeBytes { header.encode($0) })
        func send() { viewer.handleDatagram(packet, nowUS: 100) }
        func notice(_ code: UInt8) { viewer.handleControl(Data(ControlMessage.hostNotice(code: code).encoded()), nowUS: 5) }
        send()
        viewer.handleControl(hello(both), nowUS: 1)
        let bytes = viewer.stats.bytesIn
        send()
        #expect(arrivals == 1)
        #expect(viewer.stats.bytesIn == bytes)
        viewer.setContentPaused(true)
        send()
        viewer.setContentPaused(false)
        notice(HostNotice.screenLocked)
        send()
        notice(HostNotice.sessionOffScreen)
        send()
        #expect(arrivals == 1)
        notice(HostNotice.none)
        send()
        #expect(arrivals == 2)
        viewer.handleControl(hello(0), nowUS: 6)
        send()
        #expect(arrivals == 2)
        viewer.handleControl(hello(both), nowUS: 7)
        viewer.stopAudio()
        send()
        #expect(arrivals == 2)
        #expect(resets == 6)
        viewer.tick(nowUS: 100_000)
        #expect(viewer.stats.datagramsReceived == 0)
        #expect(viewer.stats.malformedDatagrams == 0)
        #expect(!controlMessages(wire.sentControl).contains { if case .ack = $0 { true } else { false } })
    }
}
