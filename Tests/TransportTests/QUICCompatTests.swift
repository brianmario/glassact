import Foundation
import GlassActSync
import GlassActTestSupport
@testable import GlassActTransport
import Network
import Security
import Testing

/// Additive cross-release compatibility (§12):
/// - New Viewer ↔ New Host negotiates `glassact-2` (one QUIC connection, never dials `port + 1`).
/// - New Viewer ↔ Legacy Apple `Network.framework` Host (`glassact` only) falls back to two tunnels.
/// - Legacy Apple `Network.framework` Viewer (`glassact` two tunnels) ↔ New Rust Host pairs and runs.
@Suite(.serialized, .tags(.quic), .notInFastLane) struct QUICCompatTests {
    private static func legacyOptions(datagram: Bool) -> NWProtocolQUIC.Options {
        let options = NWProtocolQUIC.Options(alpn: ["glassact"])
        options.idleTimeout = QUICTransport.idleTimeoutMS
        if datagram {
            options.isDatagram = true
            options.maxDatagramFrameSize = QUICTransport.requestedDatagramFrameSize
        } else {
            options.initialMaxStreamsBidirectional = 64
            options.initialMaxData = 64 * 1024 * 1024
            options.initialMaxStreamDataBidirectionalLocal = 24 * 1024 * 1024
            options.initialMaxStreamDataBidirectionalRemote = 24 * 1024 * 1024
        }
        return options
    }

    /// New Viewer ↔ New Host negotiates `glassact-2` and runs control, video, and datagrams
    /// on one QUIC connection without ever dialing `datagramPort` (verified by pointing it at port 9).
    @Test func oneConnectionNegotiatesGlassAct2() throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()
        let serverQ = DispatchQueue(label: "test.compat.v2.server")
        let clientQ = DispatchQueue(label: "test.compat.v2.client")

        let server = try QUICServer(port: 0, identity: hostID, queue: serverQ,
                                    authorizeViewer: { $0 == viewerFP })
        defer { server.cancel() }
        let listening = DispatchSemaphore(value: 0)
        let hostReady = DispatchSemaphore(value: 0)
        let controlEchoed = DispatchSemaphore(value: 0)
        let hostBox = Mutex<QUICTransport?>(nil)
        server.onReady = { listening.signal() }
        server.onTransport = { transport in
            hostBox.withLock { $0 = transport }
            transport.onControl = { data in
                if data == Data("HELLO_V2".utf8) { controlEchoed.signal() }
            }
            transport.onState = { if $0 == .ready { hostReady.signal() } }
            transport.start()
        }
        server.start()
        #expect(listening.wait(timeout: .now() + 5) == .success)
        let port = try #require(server.port)

        // Pass dead datagramPort: 9 — proves glassact-2 never needs port + 1.
        let client = QUICTransport.connect(host: "127.0.0.1", port: port, fingerprint: hostFP,
                                           datagramPort: 9, identity: viewerID, queue: clientQ)
        defer { client.cancel() }
        let clientReady = DispatchSemaphore(value: 0)
        let gotVideo = DispatchSemaphore(value: 0)
        let gotDatagram = DispatchSemaphore(value: 0)
        let videoAcc = Mutex<Data>(Data())
        client.onControl = { client.sendControl($0) }
        client.onVideo = { data in
            let done = videoAcc.withLock { buf -> Bool in
                buf.append(data)
                return buf.count >= 64 * 1024
            }
            if done { gotVideo.signal() }
        }
        client.onDatagram = { data in
            if data == Data("TILE_V2".utf8) { gotDatagram.signal() }
        }
        client.onState = { if $0 == .ready { clientReady.signal() } }
        client.start()

        #expect(clientReady.wait(timeout: .now() + 5) == .success)
        #expect(hostReady.wait(timeout: .now() + 5) == .success)
        let host = try #require(hostBox.withLock { $0 })
        defer { host.cancel() }

        #expect(clientQ.sync { client.negotiatedALPN } == "glassact-2")
        #expect(clientQ.sync { client.oneConnection })
        #expect(serverQ.sync { host.negotiatedALPN } == "glassact-2")
        #expect(serverQ.sync { host.oneConnection })
        let expectedGroup: UInt16
        if #available(macOS 26, iOS 26, *) {
            expectedGroup = RustQUICConnection.groupX25519MLKEM768
        } else {
            expectedGroup = RustQUICConnection.groupSecp256r1
        }
        #expect(clientQ.sync { client.negotiatedKeyExchangeGroup } == expectedGroup)
        #expect(serverQ.sync { host.negotiatedKeyExchangeGroup } == expectedGroup)

        host.sendControl(Data("HELLO_V2".utf8))
        #expect(controlEchoed.wait(timeout: .now() + 5) == .success)

        let videoPayload = Data(repeating: 0x3C, count: 64 * 1024)
        host.sendVideo(videoPayload)
        #expect(gotVideo.wait(timeout: .now() + 5) == .success)
        #expect(videoAcc.withLock { $0 } == videoPayload)

        for _ in 0..<10 { host.sendDatagram(Data("TILE_V2".utf8)) }
        #expect(gotDatagram.wait(timeout: .now() + 5) == .success)
    }

    /// New Viewer ↔ Legacy Apple `NWListener` Host (offers `"glassact"` only on `port` and
    /// `port + 1`): Viewer negotiates `"glassact"`, falls back to two tunnels, and exchanges
    /// control, video, and datagrams with mutual TLS.
    @Test func newViewerInteropsWithLegacyAppleHost() throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()
        let secHostID = try #require(sec_identity_create(hostID))
        let appleQ = DispatchQueue(label: "test.compat.apple.host")
        let clientQ = DispatchQueue(label: "test.compat.rust.client")

        func makeLegacyListener(datagram: Bool) throws -> NWListener {
            let opts = Self.legacyOptions(datagram: datagram)
            sec_protocol_options_set_local_identity(opts.securityProtocolOptions, secHostID)
            sec_protocol_options_set_peer_authentication_required(opts.securityProtocolOptions, true)
            sec_protocol_options_set_verify_block(opts.securityProtocolOptions, { _, trust, complete in
                complete(QUICIdentity.leafFingerprint(of: trust) == viewerFP)
            }, appleQ)
            return try NWListener(using: NWParameters(quic: opts), on: .any)
        }

        let ctlListener = try makeLegacyListener(datagram: false)
        let dgListener = try makeLegacyListener(datagram: true)
        defer { ctlListener.cancel(); dgListener.cancel() }

        let ctlListening = DispatchSemaphore(value: 0)
        let dgListening = DispatchSemaphore(value: 0)
        let echoed = DispatchSemaphore(value: 0)
        let hold = Mutex<[AnyObject]>([])

        ctlListener.stateUpdateHandler = { if case .ready = $0 { ctlListening.signal() } }
        dgListener.stateUpdateHandler = { if case .ready = $0 { dgListening.signal() } }

        ctlListener.newConnectionGroupHandler = { group in
            hold.withLock { $0.append(group) }
            group.newConnectionHandler = { $0.cancel() }
            group.stateUpdateHandler = { state in
                guard case .ready = state else { return }
                guard let ctl = group.extract() else { return }
                hold.withLock { $0.append(ctl) }
                ctl.stateUpdateHandler = { s in
                    guard case .ready = s else { return }
                    ctl.send(content: Data("LEGACY_HOST_CTL".utf8), completion: .contentProcessed { _ in })
                    ctl.receive(minimumIncompleteLength: 1, maximumLength: 1024) { data, _, _, _ in
                        if data == Data("LEGACY_HOST_CTL".utf8) { echoed.signal() }
                    }
                }
                ctl.start(queue: appleQ)

                guard let vid = group.extract() else { return }
                hold.withLock { $0.append(vid) }
                vid.stateUpdateHandler = { s in
                    guard case .ready = s else { return }
                    var payload = Data([0x56])
                    payload.append(Data(repeating: 0x7A, count: 32 * 1024))
                    vid.send(content: payload, completion: .contentProcessed { _ in })
                }
                vid.start(queue: appleQ)
            }
            group.start(queue: appleQ)
        }

        dgListener.newConnectionHandler = { conn in
            hold.withLock { $0.append(conn) }
            conn.stateUpdateHandler = { state in
                guard case .ready = state else { return }
                for _ in 0..<10 {
                    conn.send(content: Data("LEGACY_HOST_DG".utf8), completion: .contentProcessed { _ in })
                }
            }
            conn.start(queue: appleQ)
        }

        ctlListener.start(queue: appleQ)
        dgListener.start(queue: appleQ)
        #expect(ctlListening.wait(timeout: .now() + 5) == .success)
        #expect(dgListening.wait(timeout: .now() + 5) == .success)
        let ctlPort = try #require(ctlListener.port?.rawValue)
        let dgPort = try #require(dgListener.port?.rawValue)

        // Default connect (offers ["glassact-2", "glassact"]) — must automatically fall back.
        let client = QUICTransport.connect(host: "127.0.0.1", port: ctlPort, fingerprint: hostFP,
                                           datagramPort: dgPort, identity: viewerID, queue: clientQ)
        defer { client.cancel() }
        let clientReady = DispatchSemaphore(value: 0)
        let gotVideo = DispatchSemaphore(value: 0)
        let gotDg = DispatchSemaphore(value: 0)
        let videoAcc = Mutex<Data>(Data())

        client.onControl = { client.sendControl($0) }
        client.onVideo = { data in
            let done = videoAcc.withLock { buf -> Bool in
                buf.append(data)
                return buf.count >= 32 * 1024
            }
            if done { gotVideo.signal() }
        }
        client.onDatagram = { data in
            if data == Data("LEGACY_HOST_DG".utf8) { gotDg.signal() }
        }
        client.onState = { if $0 == .ready { clientReady.signal() } }
        client.start()

        #expect(clientReady.wait(timeout: .now() + 10) == .success)
        #expect(clientQ.sync { client.negotiatedALPN } == "glassact")
        #expect(!clientQ.sync { client.oneConnection })
        let appleHostGroup = clientQ.sync { client.negotiatedKeyExchangeGroup }
        #expect(appleHostGroup == RustQUICConnection.groupX25519MLKEM768
                || appleHostGroup == RustQUICConnection.groupSecp256r1)
        #expect(echoed.wait(timeout: .now() + 5) == .success)
        #expect(gotVideo.wait(timeout: .now() + 5) == .success)
        #expect(videoAcc.withLock { $0 } == Data(repeating: 0x7A, count: 32 * 1024))
        #expect(gotDg.wait(timeout: .now() + 5) == .success)

        // Release Apple connections before leaving scope.
        let held = hold.withLock { let h = $0; $0 = []; return h }
        for obj in held {
            if let g = obj as? NWConnectionGroup { g.cancel() }
            if let c = obj as? NWConnection { c.cancel() }
        }
    }

    /// Legacy Apple `NWConnectionGroup` + `NWConnection(isDatagram: true)` Viewer (`"glassact"`)
    /// ↔ New Rust `QUICServer`: server negotiates `"glassact"`, pairs the two tunnels under
    /// mutual TLS, and delivers control, video (`0x56` preamble), and datagrams.
    @Test func legacyAppleViewerInteropsWithNewRustHost() throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()
        let secViewerID = try #require(sec_identity_create(viewerID))
        let serverQ = DispatchQueue(label: "test.compat.rust.host")
        let appleQ = DispatchQueue(label: "test.compat.apple.client")

        let server = try QUICServer(port: 0, identity: hostID, queue: serverQ,
                                    authorizeViewer: { $0 == viewerFP })
        defer { server.cancel() }
        let listening = DispatchSemaphore(value: 0)
        let hostReady = DispatchSemaphore(value: 0)
        let hostEchoed = DispatchSemaphore(value: 0)
        let hostBox = Mutex<QUICTransport?>(nil)
        server.onReady = { listening.signal() }
        server.onTransport = { transport in
            hostBox.withLock { $0 = transport }
            transport.onControl = { data in
                if data == Data("RUST_HOST_CTL".utf8) { hostEchoed.signal() }
            }
            transport.onState = { if $0 == .ready { hostReady.signal() } }
            transport.start()
        }
        server.start()
        #expect(listening.wait(timeout: .now() + 5) == .success)
        let ctlPort = try #require(server.port)
        let dgPort = try #require(server.datagramPort)

        func configureClientOptions(_ opts: NWProtocolQUIC.Options) {
            sec_protocol_options_set_local_identity(opts.securityProtocolOptions, secViewerID)
            sec_protocol_options_set_verify_block(opts.securityProtocolOptions, { _, trust, complete in
                complete(QUICIdentity.leafFingerprint(of: trust) == hostFP)
            }, appleQ)
        }

        let ctlOpts = Self.legacyOptions(datagram: false)
        configureClientOptions(ctlOpts)
        let group = NWConnectionGroup(
            with: NWMultiplexGroup(to: .hostPort(host: "127.0.0.1", port: try #require(NWEndpoint.Port(rawValue: ctlPort)))),
            using: NWParameters(quic: ctlOpts))
        let dgOpts = Self.legacyOptions(datagram: true)
        configureClientOptions(dgOpts)
        let dgConn = NWConnection(
            to: .hostPort(host: "127.0.0.1", port: try #require(NWEndpoint.Port(rawValue: dgPort))),
            using: NWParameters(quic: dgOpts))
        defer { group.cancel(); dgConn.cancel() }

        let gotVideo = DispatchSemaphore(value: 0)
        let gotDg = DispatchSemaphore(value: 0)
        let videoAcc = Mutex<Data>(Data())
        let holdStreams = Mutex<[NWConnection]>([])

        @Sendable func drainVideo(_ stream: NWConnection) {
            stream.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { data, _, isComplete, err in
                if let data, !data.isEmpty {
                    let done = videoAcc.withLock { buf -> Bool in
                        buf.append(data)
                        return buf.count >= 32 * 1024
                    }
                    if done { gotVideo.signal(); return }
                }
                if err == nil && !isComplete { drainVideo(stream) }
            }
        }

        group.newConnectionHandler = { stream in
            holdStreams.withLock { $0.append(stream) }
            stream.stateUpdateHandler = { state in
                guard case .ready = state else { return }
                stream.receive(minimumIncompleteLength: 1, maximumLength: 65_536) { data, _, _, _ in
                    guard let data, !data.isEmpty else { return }
                    if data[data.startIndex] == 0x56 {
                        let rest = Data(data.dropFirst())
                        let done = videoAcc.withLock { buf -> Bool in
                            buf.append(rest)
                            return buf.count >= 32 * 1024
                        }
                        if done { gotVideo.signal() } else { drainVideo(stream) }
                    } else {
                        stream.send(content: data, completion: .contentProcessed { _ in })
                    }
                }
            }
            stream.start(queue: appleQ)
        }

        @Sendable func drainDg() {
            dgConn.receiveMessage { data, _, _, err in
                if data == Data("RUST_HOST_DG".utf8) {
                    gotDg.signal()
                    return
                }
                if err == nil { drainDg() }
            }
        }
        dgConn.stateUpdateHandler = { state in
            if case .ready = state { drainDg() }
        }

        group.start(queue: appleQ)
        dgConn.start(queue: appleQ)

        #expect(hostReady.wait(timeout: .now() + 10) == .success)
        let host = try #require(hostBox.withLock { $0 })
        defer { host.cancel() }

        #expect(serverQ.sync { host.negotiatedALPN } == "glassact")
        #expect(!serverQ.sync { host.oneConnection })
        let appleClientGroup = serverQ.sync { host.negotiatedKeyExchangeGroup }
        #expect(appleClientGroup == RustQUICConnection.groupX25519MLKEM768
                || appleClientGroup == RustQUICConnection.groupSecp256r1)

        host.sendControl(Data("RUST_HOST_CTL".utf8))
        #expect(hostEchoed.wait(timeout: .now() + 5) == .success)

        let expectedVideo = Data(repeating: 0x4E, count: 32 * 1024)
        host.sendVideo(expectedVideo)
        #expect(gotVideo.wait(timeout: .now() + 5) == .success)
        #expect(videoAcc.withLock { $0 } == expectedVideo)

        for _ in 0..<10 { host.sendDatagram(Data("RUST_HOST_DG".utf8)) }
        #expect(gotDg.wait(timeout: .now() + 5) == .success)

        for s in holdStreams.withLock({ let x = $0; $0 = []; return x }) { s.cancel() }
    }

    /// Hybrid post-quantum (`X25519MLKEM768`) falls back to classical `secp256r1` cleanly in both
    /// directions so older releases and macOS 14.4–15.x Macs remain compatible.
    @Test func postQuantumFallbackToClassicalBothWays() throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()

        for (clientPQ, serverPQ) in [(true, false), (false, true)] {
            let serverQ = DispatchQueue(label: "test.compat.pq.server.\(clientPQ).\(serverPQ)")
            let clientQ = DispatchQueue(label: "test.compat.pq.client.\(clientPQ).\(serverPQ)")

            let server = try QUICServer(port: 0, identity: hostID, queue: serverQ,
                                        authorizeViewer: { $0 == viewerFP })
            server.allowPostQuantum = serverPQ
            defer { server.cancel() }

            let listening = DispatchSemaphore(value: 0)
            let hostReady = DispatchSemaphore(value: 0)
            let echoed = DispatchSemaphore(value: 0)
            let hostBox = Mutex<QUICTransport?>(nil)
            server.onReady = { listening.signal() }
            server.onTransport = { transport in
                hostBox.withLock { $0 = transport }
                transport.onControl = { data in
                    if data == Data("PQ_FALLBACK".utf8) { echoed.signal() }
                }
                transport.onState = { if $0 == .ready { hostReady.signal() } }
                transport.start()
            }
            server.start()
            #expect(listening.wait(timeout: .now() + 5) == .success)
            let port = try #require(server.port)

            let client = QUICTransport.connect(host: "127.0.0.1", port: port, fingerprint: hostFP,
                                               datagramPort: 9, identity: viewerID, queue: clientQ)
            client.allowPostQuantum = clientPQ
            defer { client.cancel() }

            let clientReady = DispatchSemaphore(value: 0)
            let gotDatagram = DispatchSemaphore(value: 0)
            client.onControl = { client.sendControl($0) }
            client.onDatagram = { data in
                if data == Data("DG_FALLBACK".utf8) { gotDatagram.signal() }
            }
            client.onState = { if $0 == .ready { clientReady.signal() } }
            client.start()

            #expect(clientReady.wait(timeout: .now() + 5) == .success)
            #expect(hostReady.wait(timeout: .now() + 5) == .success)
            let host = try #require(hostBox.withLock { $0 })
            defer { host.cancel() }

            #expect(clientQ.sync { client.negotiatedALPN } == "glassact-2")
            #expect(clientQ.sync { client.negotiatedKeyExchangeGroup } == RustQUICConnection.groupSecp256r1)
            #expect(serverQ.sync { host.negotiatedKeyExchangeGroup } == RustQUICConnection.groupSecp256r1)

            host.sendControl(Data("PQ_FALLBACK".utf8))
            #expect(echoed.wait(timeout: .now() + 5) == .success)
            for _ in 0..<10 { host.sendDatagram(Data("DG_FALLBACK".utf8)) }
            #expect(gotDatagram.wait(timeout: .now() + 5) == .success)
        }
    }
}
