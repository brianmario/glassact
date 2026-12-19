import Darwin
import Foundation
import GlassActSync
import Security
import Testing
import GlassActTestSupport
@testable import GlassActTransport

/// Transport lifecycle contract (real QUIC over loopback): one terminal
/// state per transport, however the session ends; a half-built dial never
/// wedges the listener; a lost video stream recovers in-session.
@Suite(.serialized, .tags(.quic), .notInFastLane) struct QUICLifecycleTests {
    final class StateLog: @unchecked Sendable {
        private let lock = NSLock()
        private var states: [TransportState] = []
        func append(_ s: TransportState) { lock.lock(); states.append(s); lock.unlock() }
        var all: [TransportState] { lock.lock(); defer { lock.unlock() }; return states }
        var terminal: [TransportState] { all.filter { $0 == .failed || $0 == .cancelled } }
    }

    private func waitUntil(_ seconds: Double, _ condition: () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while !condition() {
            if Date() >= deadline { return false }
            usleep(10_000)
        }
        return true
    }

    /// cancel() must tear down before setting `finished`; otherwise the
    /// terminal state never fires and the viewer's connect-timeout redial
    /// hangs forever.
    @Test func localCancelEmitsExactlyOneTerminalState() throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let clientLog = StateLog()
        let hostLog = StateLog()
        guard let session = try QUICLoopbackTests.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { $0.onState = { hostLog.append($0) } },
            configureClient: { $0.onState = { clientLog.append($0) } }
        ) else {
            Issue.record("session failed to become ready")
            return
        }
        defer { session.server.cancel() }
        session.client.cancel()
        session.client.cancel() // idempotent
        #expect(waitUntil(5) { clientLog.terminal.count == 1 }, "local cancel must report .cancelled")
        #expect(clientLog.terminal == [.cancelled])
        // The peer sees the close as a failure of an established session.
        #expect(waitUntil(10) { hostLog.terminal.count == 1 }, "the peer must observe the close")
        usleep(200_000)
        #expect(clientLog.terminal.count == 1 && hostLog.terminal.count == 1, "exactly one terminal state each")
    }

    /// close(after:) (the viewer's goodbye): the last message reaches the
    /// peer ahead of a clean end of the stream, and each side ends once.
    @Test func closeAfterDeliversTheLastMessage() throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let clientLog = StateLog(), hostLog = StateLog()
        let gotControl = DispatchSemaphore(value: 0)
        let received = NSMutableData()
        let lock = NSLock()
        guard let session = try QUICLoopbackTests.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { host in
                host.onState = { hostLog.append($0) }
                host.onControl = { data in lock.lock(); received.append(data); lock.unlock() }
            },
            configureClient: { client in
                client.onState = { clientLog.append($0) }
                client.onControl = { _ in gotControl.signal() }
            }
        ) else {
            Issue.record("session failed to become ready")
            return
        }
        defer { session.server.cancel() }
        session.host.sendControl(Data("hello".utf8)) // materializes the viewer's control stream
        #expect(gotControl.wait(timeout: .now() + 5) == .success)
        session.client.close(after: Data("bye".utf8))
        session.client.sendControl(Data("late".utf8)) // after the end: dropped
        #expect(waitUntil(5) { hostLog.terminal.count == 1 }, "the peer must observe the close")
        lock.lock(); let bytes = received as Data; lock.unlock()
        #expect(bytes == Data("bye".utf8))
        #expect(session.host.peerClosedCleanly)
        #expect(waitUntil(5) { clientLog.terminal.count == 1 })
        usleep(1_200_000) // past the grace: still exactly one terminal state each
        #expect(clientLog.terminal.count == 1 && hostLog.terminal.count == 1)
    }

    /// Idle = zero bytes (INV-10) is safe only if QUIC's own keepalive holds
    /// both tunnels open: a session with no application traffic at all for
    /// longer than the idle timeout must still be alive and deliver on both
    /// channels. (This is why the host needs no app-level keepalive
    /// datagram.)
    @Test(.tags(.slow), .notInFastLane) func silentSessionOutlivesTheIdleTimeout() throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let hostLog = StateLog(), clientLog = StateLog()
        let gotControl = DispatchSemaphore(value: 0), gotDatagram = DispatchSemaphore(value: 0)
        guard let session = try QUICLoopbackTests.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { $0.onState = { hostLog.append($0) } },
            configureClient: { client in
                client.onState = { clientLog.append($0) }
                client.onControl = { _ in gotControl.signal() }
                client.onDatagram = { _ in gotDatagram.signal() }
            }
        ) else {
            Issue.record("QUIC loopback session failed to become ready")
            return
        }
        defer {
            session.client.cancel()
            session.host.cancel()
            session.server.cancel()
        }
        session.host.sendControl(Data("hello".utf8)) // materializes the viewer's control stream
        #expect(gotControl.wait(timeout: .now() + 5) == .success)

        Thread.sleep(forTimeInterval: Double(QUICTransport.idleTimeoutMS) / 1000 + 5) // total silence

        #expect(hostLog.terminal.isEmpty && clientLog.terminal.isEmpty, "an idle session must not time out")
        session.host.sendControl(Data("still here".utf8))
        #expect(gotControl.wait(timeout: .now() + 5) == .success, "control must still deliver")
        for _ in 0..<5 { session.host.sendDatagram(Data([0xAB])) }
        #expect(gotDatagram.wait(timeout: .now() + 5) == .success, "datagrams must still deliver")
    }

    /// A dial whose datagram tunnel never arrives (port + 1 blocked) must
    /// fail by the establishment deadline on both sides, and must not wedge
    /// the listener's single session slot against the next, working dial.
    @Test func halfBuiltDialNeverWedgesTheListener() throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let serverQueue = DispatchQueue(label: "test.quic.server.lifecycle")
        let server = try QUICServer(port: 0, identity: identity, queue: serverQueue)
        defer { server.cancel() }
        let listening = DispatchSemaphore(value: 0)
        server.onReady = { listening.signal() }
        let hostLogs = StateLog() // every host transport, in order
        let hostReady = DispatchSemaphore(value: 0)
        server.onTransport = { transport in
            transport.onState = { state in
                hostLogs.append(state)
                if state == .ready { hostReady.signal() }
            }
            transport.start()
        }
        server.start()
        guard listening.wait(timeout: .now() + 5) == .success,
              let port = server.port, let datagramPort = server.datagramPort else {
            Issue.record("listener failed to come up")
            return
        }

        // Dial 1: legacy two-tunnel dial with correct control port, dead datagram port.
        let brokenLog = StateLog()
        let broken = QUICTransport.connect(host: "127.0.0.1", port: port, fingerprint: fingerprint,
                                           datagramPort: 9, queue: DispatchQueue(label: "test.broken"))
        broken.forceLegacyTwoTunnel = true
        broken.onState = { brokenLog.append($0) }
        broken.start()
        let limit = QUICTransport.establishTimeoutS + 5
        #expect(waitUntil(limit) { brokenLog.terminal.count == 1 }, "half-built dial must fail by the deadline")
        #expect(broken.lastFailReason.contains("not established"))
        #expect(waitUntil(limit) { hostLogs.terminal.count >= 1 }, "host side must give up too")

        // Dial 2: everything right — the listener must accept it.
        let goodLog = StateLog()
        let good = QUICTransport.connect(host: "127.0.0.1", port: port, fingerprint: fingerprint,
                                         datagramPort: datagramPort, queue: DispatchQueue(label: "test.good"))
        good.onState = { goodLog.append($0) }
        good.start()
        defer { good.cancel() }
        #expect(waitUntil(10) { goodLog.all.contains(.ready) }, "the listener must accept the next dial")
        #expect(hostReady.wait(timeout: .now() + 10) == .success)
    }

    /// A lost video stream degrades, not ends, the session: both sides are
    /// told (onVideoReset), and the next video rides a fresh stream the
    /// viewer adopts. Ignoring the replacement would leave video dead for the
    /// rest of the session.
    @Test func lostVideoStreamRecoversInSession() throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let lock = NSLock()
        var received = Data()
        var hostResets = 0
        var clientResets = 0
        var hostRef: QUICTransport?
        guard let session = try QUICLoopbackTests.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { host in
                hostRef = host
                host.onVideoReset = { lock.lock(); hostResets += 1; lock.unlock() }
            },
            configureClient: { client in
                client.onVideo = { data in lock.lock(); received.append(data); lock.unlock() }
                client.onVideoReset = {
                    lock.lock(); clientResets += 1; received.removeAll(); lock.unlock()
                }
            }
        ) else {
            Issue.record("session failed to become ready")
            return
        }
        defer {
            session.client.cancel()
            session.host.cancel()
            session.server.cancel()
        }
        _ = hostRef
        session.host.sendVideo(Data(repeating: 0xA1, count: 1000))
        #expect(waitUntil(5) { lock.lock(); defer { lock.unlock() }; return received.count == 1000 })

        session.host.testKillVideoStream()
        #expect(waitUntil(5) { lock.lock(); defer { lock.unlock() }; return hostResets == 1 && clientResets >= 1 },
                "both sides must learn the video stream is gone")

        let second = Data(repeating: 0xB2, count: 5000)
        session.host.sendVideo(second)
        #expect(waitUntil(5) { lock.lock(); defer { lock.unlock() }; return received == second },
                "video must flow again on a fresh stream the viewer adopts")
    }

    /// Live 1-RTT QUIC path migration (`migratePath`), unauthenticated address-spoof rejection,
    /// and automatic rollback when a candidate path blackholes 1-RTT packets.
    @Test func livePathMigrationRejectsSpoofedPacketsAndRollsBackOnBlackhole() throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let lock = NSLock()
        var viewerControl = Data()
        var hostControl = Data()
        var viewerDgrams = 0
        guard let session = try QUICLoopbackTests.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { host in
                host.onControl = { d in lock.withLock { hostControl.append(d) } }
            },
            configureClient: { client in
                client.onControl = { d in lock.withLock { viewerControl.append(d) } }
                client.onDatagram = { _ in lock.withLock { viewerDgrams += 1 } }
            }
        ) else {
            Issue.record("session failed to become ready")
            return
        }
        defer {
            session.client.cancel()
            session.host.cancel()
            session.server.cancel()
        }

        let port = session.server.port ?? 0
        #expect(port > 0)

        session.host.sendControl(Data("init".utf8))
        #expect(waitUntil(5) { lock.withLock { viewerControl == Data("init".utf8) } })

        // 1. Send unauthenticated 1-RTT-shaped garbage packets from a separate UDP socket to the server:
        //    even if a spoofer guesses the short-header byte, `QUICServer` must NOT hijack `peerAddress`
        //    unless `gq_recv` AEAD-authenticates the packet.
        let spoofFD = Darwin.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        #expect(spoofFD >= 0)
        if spoofFD >= 0 {
            defer { Darwin.close(spoofFD) }
            var dst = sockaddr_in()
            dst.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            dst.sin_family = sa_family_t(AF_INET)
            dst.sin_port = port.bigEndian
            _ = inet_pton(AF_INET, "127.0.0.1", &dst.sin_addr)
            var bogus = [UInt8](repeating: 0x43, count: 64)
            bogus[0] = 0x43 // 1-RTT short header form
            _ = bogus.withUnsafeBytes { raw in
                withUnsafePointer(to: &dst) { ptr in
                    ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                        Darwin.sendto(spoofFD, raw.baseAddress, raw.count, 0, sa, socklen_t(MemoryLayout<sockaddr_in>.size))
                    }
                }
            }
        }
        usleep(50_000)
        session.host.sendDatagram(Data([1, 2, 3, 4]))
        #expect(waitUntil(3) { lock.withLock { viewerDgrams == 1 } },
                "spoofed short-header UDP packet must never hijack the Host's peerAddress")

        // 2. Migrate to an unresponsive blackhole UDP listener -> must roll back within ~600 ms
        //    and keep the live session completely intact!
        let blackholeFD = Darwin.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        #expect(blackholeFD >= 0)
        defer { if blackholeFD >= 0 { Darwin.close(blackholeFD) } }
        var bhAddr = sockaddr_in()
        bhAddr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        bhAddr.sin_family = sa_family_t(AF_INET)
        bhAddr.sin_port = 0
        _ = inet_pton(AF_INET, "127.0.0.1", &bhAddr.sin_addr)
        _ = withUnsafePointer(to: &bhAddr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.bind(blackholeFD, sa, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        var bhLen = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &bhAddr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.getsockname(blackholeFD, sa, &bhLen)
            }
        }
        let blackholePort = UInt16(bigEndian: bhAddr.sin_port)

        let rollbackDone = DispatchSemaphore(value: 0)
        let rollbackOK = Mutex<Bool?>(nil)
        session.client.migratePath(toHost: "127.0.0.1", port: blackholePort, boundInterfaceIndex: 0) { ok in
            rollbackOK.withLock { $0 = ok }
            rollbackDone.signal()
        }
        #expect(rollbackDone.wait(timeout: .now() + 3) == .success)
        #expect(rollbackOK.withLock { $0 } == false, "blackhole target must report false and roll back")

        // Session must still carry bidirectional traffic after rollback!
        session.client.sendControl(Data("still-alive".utf8))
        #expect(waitUntil(3) { lock.withLock { hostControl == Data("still-alive".utf8) } })

        // 3. Migrate live session onto IPv6 `::1` pinned to `lo0` -> succeeds in 1 RTT with zero drop!
        let lo0 = if_nametoindex("lo0")
        let migrateDone = DispatchSemaphore(value: 0)
        let migrateOK = Mutex<Bool?>(nil)
        session.client.migratePath(toHost: "::1", port: port, boundInterfaceIndex: lo0) { ok in
            migrateOK.withLock { $0 = ok }
            migrateDone.signal()
        }
        #expect(migrateDone.wait(timeout: .now() + 3) == .success)
        #expect(migrateOK.withLock { $0 } == true)

        session.host.sendControl(Data("+after".utf8))
        session.client.sendControl(Data("+v6".utf8))
        session.host.sendDatagram(Data([9, 9, 9]))
        #expect(waitUntil(3) {
            lock.withLock {
                viewerControl == Data("init+after".utf8)
                    && hostControl == Data("still-alive+v6".utf8)
                    && viewerDgrams == 2
            }
        })
    }

    /// Walk-out-the-door LAN -> Tailnet failover: the SAME authenticated viewer key supersedes
    /// its own stale established session immediately in 1 RTT, while a DIFFERENT approved viewer
    /// key is still refused while a session is active.
    @Test func sameAuthenticatedViewerSupersedesStaleEstablishedSessionWhileOtherViewerRefused() throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerAID, viewerAFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerBID, viewerBFP) = try QUICLoopbackTests.makeTestIdentity()
        let allowed: Set<String> = [viewerAFP, viewerBFP]

        let lock = NSLock()
        var adoptedHosts: [QUICTransport] = []
        let server = try QUICServer(
            port: 0,
            identity: hostID,
            queue: DispatchQueue(label: "test.supersede.server"),
            authorizeViewer: { allowed.contains($0) }
        )
        let listening = DispatchSemaphore(value: 0)
        server.onReady = { listening.signal() }
        server.onTransport = { t in
            lock.withLock { adoptedHosts.append(t) }
            t.start()
        }
        server.start()
        defer { server.cancel() }
        #expect(listening.wait(timeout: .now() + 5) == .success)
        let port = server.port ?? 0

        // 1. Viewer A connects and establishes session #1.
        let logA1 = StateLog()
        let clientA1 = QUICTransport.connect(host: "127.0.0.1", port: port, fingerprint: hostFP, identity: viewerAID)
        clientA1.onState = { logA1.append($0) }
        clientA1.start()
        defer { clientA1.cancel() }
        #expect(waitUntil(5) { logA1.all.contains(.ready) && lock.withLock { adoptedHosts.count == 1 && adoptedHosts[0].isEstablished } })

        // 2. Viewer B (also approved, DIFFERENT certificate!) tries to dial while A1 is live -> refused!
        let logB = StateLog()
        let clientB = QUICTransport.connect(host: "127.0.0.1", port: port, fingerprint: hostFP, identity: viewerBID)
        clientB.onState = { logB.append($0) }
        clientB.start()
        defer { clientB.cancel() }
        #expect(waitUntil(5) { !logB.terminal.isEmpty })
        #expect(lock.withLock { adoptedHosts.count == 1 && !adoptedHosts[0].isFinished },
                "a different viewer must never displace Viewer A's active session")

        // 3. Viewer A reconnects over a new socket (e.g. Tailscale after Wi-Fi vanished without FIN) ->
        //    immediately supersedes A1 without waiting 30 s for idle timeout!
        let logA2 = StateLog()
        let clientA2 = QUICTransport.connect(host: "::1", port: port, fingerprint: hostFP, identity: viewerAID)
        clientA2.onState = { logA2.append($0) }
        clientA2.start()
        defer { clientA2.cancel() }
        #expect(waitUntil(5) {
            logA2.all.contains(.ready) && lock.withLock {
                adoptedHosts.count == 2 && adoptedHosts[0].isFinished && adoptedHosts[1].isEstablished
            }
        })
    }

    /// Regression for multi-NIC interface-binding failure: if a Viewer session dial passes a
    /// pre-DNS physical `boundInterfaceIndex` that mismatches the resolved target's interface/route
    /// (such as `en0` against `::1` or a secondary NIC's link-local scope), `QUICTransport.connect`
    /// reconciles/unbinds cleanly instead of failing every `send()` with `EHOSTUNREACH`.
    @Test func viewerSessionDialRecoversFromMismatchedBoundInterfaceIndex() throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()

        let server = try QUICServer(
            port: 0,
            identity: hostID,
            queue: DispatchQueue(label: "test.multinic.server"),
            authorizeViewer: { $0 == viewerFP }
        )
        let listening = DispatchSemaphore(value: 0)
        server.onReady = { listening.signal() }
        server.onTransport = { t in t.start() }
        server.start()
        defer { server.cancel() }
        #expect(listening.wait(timeout: .now() + 5) == .success)
        let port = server.port ?? 0

        let nonLoopbackIf: UInt32 = NetworkEndpoints.activePhysicalLANInterfaces().first?.index ?? 999
        let stateLog = StateLog()
        let client = QUICTransport.connect(
            host: "[::1]",
            port: port,
            fingerprint: hostFP,
            identity: viewerID,
            boundInterfaceIndex: nonLoopbackIf
        )
        client.onState = { stateLog.append($0) }
        client.start()
        defer { client.cancel() }

        #expect(waitUntil(5) { stateLog.all.contains(.ready) })
    }
}
