import Darwin
import Foundation
import Security
import GlassActSync
import Testing
import GlassActWire
import GlassActTestSupport
@testable import GlassActTransport

/// §13 — signing in with the host Mac's account instead of a host-side
/// prompt: the throttle, the host's policy, and the real exchange over QUIC.
@Suite struct SignInThrottleTests {
    @Test func backsOffPerAddressAndClearsOnSuccess() {
        var t = SignInThrottle()
        #expect(t.retryAfter(address: "a", now: 0) == nil)
        t.noteFailure(address: "a", now: 0)
        #expect(t.retryAfter(address: "a", now: 0) == nil, "the first failure is free")
        t.noteFailure(address: "a", now: 0)
        #expect(t.retryAfter(address: "a", now: 1) == 4)
        #expect(t.retryAfter(address: "b", now: 1) == nil, "another address isn't held back")
        #expect(t.retryAfter(address: "a", now: 5) == nil)
        t.noteFailure(address: "a", now: 5)
        #expect(t.retryAfter(address: "a", now: 5) == 30)
        t.noteSuccess(address: "a")
        #expect(t.retryAfter(address: "a", now: 6) == nil)
    }

    @Test func capsFailuresAcrossAllAddresses() {
        var t = SignInThrottle()
        for i in 0..<SignInThrottle.maxFailuresPerWindow {
            #expect(t.retryAfter(address: "addr\(i)", now: Double(i)) == nil)
            t.noteFailure(address: "addr\(i)", now: Double(i))
        }
        // Full window: everyone waits until the oldest failure ages out.
        #expect(t.globalRetryAfter(now: 10) == SignInThrottle.windowSeconds - 10)
        #expect(t.retryAfter(address: "fresh", now: 10) == SignInThrottle.windowSeconds - 10)
        #expect(t.retryAfter(address: "fresh", now: SignInThrottle.windowSeconds) == nil)
    }

    @Test func trackedAddressesAreBounded() {
        var t = SignInThrottle()
        for i in 0..<(SignInThrottle.maxTrackedAddresses * 4) {
            t.noteFailure(address: "addr\(i)", now: Double(i) * 10_000) // never fills the window
        }
        // Bounded memory; the most recent addresses are still tracked.
        let last = "addr\(SignInThrottle.maxTrackedAddresses * 4 - 1)"
        t.noteFailure(address: last, now: 1e9)
        #expect(t.retryAfter(address: last, now: 1e9) != nil)
    }
}

@Suite struct SignInGateTests {
    struct FixedPassword: PasswordVerifier {
        func verify(user: String, password: String) -> Bool { user == "alex" && password == "right" }
    }

    final class World: @unchecked Sendable {
        let lock = NSLock()
        var policy = NewViewerPolicy.signIn
        var approved: [String: String] = [:] // fingerprint → device
        var events: [SignInGate.Event] = []
        var clock = 0.0
        var verifications = 0

        func gate() -> SignInGate {
            SignInGate(
                verifier: Counting(world: self),
                policy: { [self] in lock.withLock { policy } },
                isApproved: { [self] fp in lock.withLock { approved[fp] != nil } },
                approve: { [self] a in lock.withLock { approved[a.fingerprint] = a.device }; return true },
                onEvent: { [self] e in lock.withLock { events.append(e) } },
                now: { [self] in lock.withLock { clock } },
                failureDelaySeconds: 0)
        }

        struct Counting: PasswordVerifier {
            let world: World
            func verify(user: String, password: String) -> Bool {
                world.lock.withLock { world.verifications += 1 }
                return FixedPassword().verify(user: user, password: password)
            }
        }
    }

    let viewer = QUICTransport.PeerCertificate(fingerprint: "aa11", commonName: "glassact-viewer")
    let agent = QUICTransport.PeerCertificate(fingerprint: "bb22", commonName: "glassact-agent")

    @Test func rightPasswordApprovesThisKey() {
        let world = World()
        let gate = world.gate()
        #expect(gate.answerNow(SignInRequest(op: .query), peer: viewer, address: "1.2.3.4").status == .signInAvailable)
        let response = gate.answerNow(SignInRequest(op: .signIn, user: "alex", password: "right", device: "Air"),
                                      peer: viewer, address: "1.2.3.4")
        #expect(response.status == .approved)
        #expect(world.approved == ["aa11": "Air"])
        // Approved now: a query says so, and no password is checked again.
        #expect(gate.answerNow(SignInRequest(op: .query), peer: viewer, address: "1.2.3.4").status == .approved)
        #expect(gate.answerNow(SignInRequest(op: .signIn, user: "x", password: "y"), peer: viewer,
                               address: "1.2.3.4").status == .approved)
        #expect(world.verifications == 1)
    }

    @Test func wrongPasswordApprovesNothingAndIsThrottled() {
        let world = World()
        let gate = world.gate()
        let wrong = SignInRequest(op: .signIn, user: "alex", password: "wrong")
        #expect(gate.answerNow(wrong, peer: viewer, address: "5.6.7.8").status == .wrongCredentials)
        #expect(gate.answerNow(wrong, peer: viewer, address: "5.6.7.8").status == .wrongCredentials)
        let held = gate.answerNow(SignInRequest(op: .signIn, user: "alex", password: "right"), peer: viewer,
                                  address: "5.6.7.8")
        #expect(held.status == .tooManyAttempts && held.retryAfterSeconds == 5,
                "even the right password waits out the backoff")
        #expect(world.verifications == 2, "a throttled attempt never reaches the password check")
        #expect(world.approved.isEmpty)
    }

    @Test func policyDecidesWhatANewKeyHears() {
        let world = World()
        let gate = world.gate()
        let signIn = SignInRequest(op: .signIn, user: "alex", password: "right")
        world.policy = .ask
        #expect(gate.answerNow(SignInRequest(op: .query), peer: viewer, address: "a").status == .askOnHost)
        #expect(gate.answerNow(signIn, peer: viewer, address: "a").status == .askOnHost)
        world.policy = .closed
        #expect(gate.answerNow(SignInRequest(op: .query), peer: viewer, address: "a").status == .closed)
        #expect(gate.answerNow(signIn, peer: viewer, address: "a").status == .closed)
        #expect(world.verifications == 0 && world.approved.isEmpty)
    }

    /// Agents never get this Mac's password: their keys go to the prompt.
    @Test func agentsCannotSignIn() {
        let world = World()
        let gate = world.gate()
        let signIn = SignInRequest(op: .signIn, user: "alex", password: "right")
        #expect(gate.answerNow(signIn, peer: agent, address: "a").status == .askOnHost)
        world.policy = .closed
        #expect(gate.answerNow(signIn, peer: agent, address: "a").status == .closed)
        #expect(world.verifications == 0 && world.approved.isEmpty)
    }

    @Test func fullWindowReportsThrottledOnce() {
        let world = World()
        let gate = world.gate()
        for i in 0..<SignInThrottle.maxFailuresPerWindow {
            _ = gate.answerNow(SignInRequest(op: .signIn, user: "alex", password: "no"), peer: viewer,
                               address: "host\(i)")
        }
        let throttled = world.events.filter { if case .throttled = $0 { true } else { false } }
        #expect(throttled.count == 1)
        #expect(gate.answerNow(SignInRequest(op: .signIn, user: "alex", password: "right"), peer: viewer,
                               address: "new").status == .tooManyAttempts)
    }
}

/// The real exchange over loopback QUIC: an unapproved key is refused on the
/// session ALPN, signs in on the sign-in ALPN, and is then admitted.
@Suite(.serialized, .tags(.quic), .notInFastLane) struct SignInQUICTests {
    final class Approvals: Sendable {
        let keys = Mutex<Set<String>>([])
    }

    struct Harness {
        let server: QUICServer
        let port: UInt16
        let datagramPort: UInt16
        let hostFingerprint: String
        let approvals: Approvals
    }

    final class Counter: Sendable {
        let value = Atomic<Int>(0)
        /// Signalled when a host-side session transport becomes ready — the
        /// proof of admission (a refused viewer still sees its own TLS 1.3
        /// handshake finish before the host's refusal lands).
        let hostReady = DispatchSemaphore(value: 0)
    }

    func makeServer(policy: NewViewerPolicy = .signIn, signIn: Bool = true,
                    counter: Counter = Counter()) throws -> (Harness, Counter) {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let approvals = Approvals()
        let gate = SignInGate(verifier: SignInGateTests.FixedPassword(), policy: { policy },
                              isApproved: { fp in approvals.keys.withLock { $0.contains(fp) } },
                              approve: { a in approvals.keys.withLock { _ = $0.insert(a.fingerprint) }; return true },
                              failureDelaySeconds: 0)
        let handler: QUICServer.SignInHandler = { request, peer, address, reply in
            gate.handle(request, peer: peer, address: address, reply: reply)
        }
        let server = try QUICServer(
            port: 0, identity: hostID, queue: DispatchQueue(label: "test.signin.server"),
            authorizeViewer: { fp in approvals.keys.withLock { $0.contains(fp) } },
            signIn: signIn ? handler : nil)
        let listening = DispatchSemaphore(value: 0)
        server.onReady = { listening.signal() }
        server.onTransport = { (transport: QUICTransport) in
            counter.value.add(1, ordering: .relaxed)
            transport.onState = { if $0 == .ready { counter.hostReady.signal() } }
            transport.start()
        }
        server.start()
        #expect(listening.wait(timeout: .now() + 5) == .success)
        return (Harness(server: server, port: server.port ?? 0, datagramPort: server.datagramPort ?? 0,
                        hostFingerprint: hostFP, approvals: approvals), counter)
    }

    func exchange(_ request: SignInRequest, _ h: Harness, identity: SecIdentity?,
                  pin: String? = nil) -> SignInClient.Outcome? {
        let done = DispatchSemaphore(value: 0)
        let box = Mutex<SignInClient.Outcome?>(nil)
        SignInClient.send(request, host: "127.0.0.1", port: h.port, pinnedFingerprint: pin ?? h.hostFingerprint,
                          identity: identity, timeout: 8) { outcome in
            box.withLock { $0 = outcome }
            done.signal()
        }
        _ = done.wait(timeout: .now() + 10)
        return box.withLock { $0 }
    }

    /// Whether the host admitted a session from this key.
    func dialSession(_ h: Harness, _ counter: Counter, identity: SecIdentity) -> Bool {
        let client = QUICTransport.connect(host: "127.0.0.1", port: h.port, fingerprint: h.hostFingerprint,
                                           datagramPort: h.datagramPort, identity: identity)
        client.start()
        defer { client.cancel() }
        return counter.hostReady.wait(timeout: .now() + 4) == .success
    }

    @Test func unapprovedViewerSignsInThenConnects() throws {
        let (h, transports) = try makeServer()
        defer { h.server.cancel() }
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()

        #expect(!dialSession(h, transports, identity: viewerID), "an unknown key is refused on the session ALPN")
        let query = exchange(SignInRequest(op: .query, device: "Air"), h, identity: viewerID)
        #expect(query?.response?.status == .signInAvailable)
        #expect(query?.hostFingerprint == h.hostFingerprint)

        let wrong = exchange(SignInRequest(op: .signIn, user: "alex", password: "nope"), h, identity: viewerID)
        #expect(wrong?.response?.status == .wrongCredentials)
        #expect(!h.approvals.keys.withLock { $0.contains(viewerFP) })

        let right = exchange(SignInRequest(op: .signIn, user: "alex", password: "right", device: "Air"),
                             h, identity: viewerID)
        #expect(right?.response?.status == .approved)
        #expect(h.approvals.keys.withLock { $0.contains(viewerFP) }, "the key on the sign-in connection is approved")
        #expect(dialSession(h, transports, identity: viewerID), "the approved key now connects")
        #expect(transports.value.load(ordering: .relaxed) == 1,
                "sign-in connections never become session transports")
    }

    /// The password goes only to the key the viewer expects: a pinned key
    /// that doesn't match stops the exchange before anything is sent.
    @Test func wrongHostKeyIsRefusedBeforeSending() throws {
        let (h, _) = try makeServer()
        defer { h.server.cancel() }
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()
        let (_, otherFP) = try QUICLoopbackTests.makeTestIdentity()
        let outcome = exchange(SignInRequest(op: .signIn, user: "alex", password: "right"), h,
                               identity: viewerID, pin: otherFP)
        #expect(outcome?.response == nil)
        #expect(outcome?.hostKeyMismatch == true)
        #expect(!h.approvals.keys.withLock { $0.contains(viewerFP) })
    }

    @Test func hostWithoutSignInRefusesTheALPN() throws {
        let (h, _) = try makeServer(signIn: false)
        defer { h.server.cancel() }
        let (viewerID, _) = try QUICLoopbackTests.makeTestIdentity()
        let outcome = exchange(SignInRequest(op: .query), h, identity: viewerID)
        #expect(outcome?.response == nil, "an older or locked-down host has no sign-in channel")
    }

    @Test func noClientCertificateNoSignIn() throws {
        let (h, _) = try makeServer()
        defer { h.server.cancel() }
        let outcome = exchange(SignInRequest(op: .query), h, identity: nil)
        #expect(outcome?.response == nil, "there must be a key to approve")
    }

    @Test func badCertTLSStatusWithPinnedKeyFlagsHostKeyMismatch() {
        let pin = String(repeating: "a", count: 64)
        let other = String(repeating: "b", count: 64)
        // errSSLBadCert (-9808) with a pin set and nil leaf extraction must still report hostKeyMismatch.
        #expect(SignInClient.isHostKeyMismatch(pin: pin, presented: nil, tlsStatus: errSSLBadCert))
        // Non-certificate TLS/transport failure with nil presented key is not a key mismatch.
        #expect(!SignInClient.isHostKeyMismatch(pin: pin, presented: nil, tlsStatus: nil))
        #expect(!SignInClient.isHostKeyMismatch(pin: pin, presented: nil, tlsStatus: errSSLClosedAbort))
        // TOFU (empty pin) never flags hostKeyMismatch even on errSSLBadCert.
        #expect(!SignInClient.isHostKeyMismatch(pin: "", presented: nil, tlsStatus: errSSLBadCert))
        #expect(!SignInClient.isHostKeyMismatch(pin: "", presented: other, tlsStatus: errSSLBadCert))
        // Explicit leaf comparison always wins when `presented` was extracted.
        #expect(!SignInClient.isHostKeyMismatch(pin: pin, presented: pin, tlsStatus: errSSLBadCert))
        #expect(SignInClient.isHostKeyMismatch(pin: pin, presented: other, tlsStatus: nil))
    }

    /// Full-MTU (`1,200 B`) + `IP_BOUND_IF` (`lo0`) 1-RTT `.query` probe succeeds concurrently
    /// with an active session without disturbing the session.
    @Test func fullMTUBoundInterfaceQueryProbesConcurrentlyWithActiveSession() throws {
        let (h, transports) = try makeServer()
        defer { h.server.cancel() }
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()
        h.approvals.keys.withLock { _ = $0.insert(viewerFP) }

        let sessionClient = QUICTransport.connect(
            host: "127.0.0.1", port: h.port, fingerprint: h.hostFingerprint,
            datagramPort: h.datagramPort, identity: viewerID
        )
        sessionClient.start()
        defer { sessionClient.cancel() }
        #expect(transports.hostReady.wait(timeout: .now() + 5) == .success)

        let lo0 = if_nametoindex("lo0")
        #expect(lo0 > 0)

        let done = DispatchSemaphore(value: 0)
        let box = Mutex<SignInClient.Outcome?>(nil)
        SignInClient.send(
            SignInRequest(op: .query, device: "Probe"),
            host: "127.0.0.1",
            port: h.port,
            pinnedFingerprint: h.hostFingerprint,
            identity: viewerID,
            timeout: 5,
            boundInterfaceIndex: lo0,
            padToFullMTU: true
        ) { outcome in
            box.withLock { $0 = outcome }
            done.signal()
        }
        #expect(done.wait(timeout: .now() + 6) == .success)
        let outcome = box.withLock { $0 }
        #expect(outcome?.response?.status == .approved)
        #expect(outcome?.hostFingerprint == h.hostFingerprint)
        #expect(outcome?.hostKeyMismatch == false)
        #expect((outcome?.rttUS ?? 0) > 0)
        #expect(transports.value.load(ordering: .relaxed) == 1,
                "concurrent 1-RTT Tailnet/LAN probe must not disturb or replace the live session")
    }

    /// `SignInClient.send` discards `sendCancellable`'s cancellation closure immediately:
    /// `Exchange.retainSelf` must keep the exchange alive across async DNS resolution and a
    /// delayed server reply even after the caller's stack frame and autorelease pool unwind.
    @Test func sendRetainsExchangeAcrossAsyncReplyWhenCallerDiscardsHandle() throws {
        let (hostID, hostFP) = try QUICLoopbackTests.makeTestIdentity()
        let (viewerID, viewerFP) = try QUICLoopbackTests.makeTestIdentity()
        let handlerQueue = DispatchQueue(label: "test.signin.delayed-reply")
        let server = try QUICServer(
            port: 0,
            identity: hostID,
            queue: DispatchQueue(label: "test.signin.retain-server"),
            authorizeViewer: { $0 == viewerFP },
            signIn: { _, _, _, reply in
                handlerQueue.asyncAfter(deadline: .now() + 0.035) {
                    reply(SignInResponse(.approved))
                }
            }
        )
        let listening = DispatchSemaphore(value: 0)
        server.onReady = { listening.signal() }
        server.start()
        defer { server.cancel() }
        #expect(listening.wait(timeout: .now() + 5) == .success)
        let port = try #require(server.port)

        let done = DispatchSemaphore(value: 0)
        let box = Mutex<SignInClient.Outcome?>(nil)

        @inline(never)
        func fireAndReturn() {
            autoreleasepool {
                SignInClient.send(
                    SignInRequest(op: .query, device: "TransientScope"),
                    host: "127.0.0.1",
                    port: port,
                    pinnedFingerprint: hostFP,
                    identity: viewerID,
                    timeout: 5
                ) { outcome in
                    box.withLock { $0 = outcome }
                    done.signal()
                }
            }
        }

        fireAndReturn()
        #expect(done.wait(timeout: .now() + 6) == .success,
                "SignInClient.send exchange must not deallocate before async QUIC exchange finishes")
        let outcome = box.withLock { $0 }
        #expect(outcome?.response?.status == .approved)
        #expect(outcome?.hostFingerprint == hostFP)
        #expect(outcome?.hostKeyMismatch == false)
        #expect((outcome?.rttUS ?? 0) > 0)
    }

    /// `SignInClient.sendCancellable` aborts an in-flight QUIC probe against a silent UDP peer
    /// immediately (without waiting out `timeout` and without falsely flagging `hostKeyMismatch`
    /// when `pinnedFingerprint` is set), and invoking the cancel closure multiple times is idempotent.
    @Test func sendCancellableAbortsInFlightExchangeImmediatelyAndIsIdempotent() throws {
        let fd = Darwin.socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        #expect(fd >= 0)
        defer { _ = Darwin.close(fd) }

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let bindRC = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.bind(fd, sa, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        #expect(bindRC == 0)

        var bound = sockaddr_in()
        var boundLen = socklen_t(MemoryLayout<sockaddr_in>.size)
        let nameRC = withUnsafeMutablePointer(to: &bound) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                Darwin.getsockname(fd, sa, &boundLen)
            }
        }
        #expect(nameRC == 0)
        let blackholePort = UInt16(bigEndian: bound.sin_port)
        #expect(blackholePort > 0)

        let (viewerID, _) = try QUICLoopbackTests.makeTestIdentity()
        let syntheticPin = String(repeating: "c", count: 64)
        let done = DispatchSemaphore(value: 0)
        let outcomes = Mutex<[SignInClient.Outcome]>([])
        let started = ContinuousClock.now

        let cancel = SignInClient.sendCancellable(
            SignInRequest(op: .query, device: "PreflightLoser"),
            host: "127.0.0.1",
            port: blackholePort,
            pinnedFingerprint: syntheticPin,
            identity: viewerID,
            timeout: 8.0,
            padToFullMTU: true
        ) { outcome in
            outcomes.withLock { $0.append(outcome) }
            done.signal()
        }

        // Give async resolve + UDP dial + QUIC Initial transmit time to enter flight, then cancel twice.
        Thread.sleep(forTimeInterval: 0.03)
        cancel()
        cancel()

        #expect(done.wait(timeout: .now() + 2) == .success)
        let elapsed = ContinuousClock.now - started
        #expect(elapsed < .seconds(2),
                "cancelled probe must finish immediately instead of waiting out 8 s timeout (took \(elapsed))")

        // Give the client queue a brief moment to prove no duplicate completion or timer fires.
        Thread.sleep(forTimeInterval: 0.03)
        let recorded = outcomes.withLock { $0 }
        #expect(recorded.count == 1, "completion must fire once across repeated cancel() calls")
        #expect(recorded.first?.response == nil)
        #expect(recorded.first?.error == "cancelled")
        #expect(recorded.first?.hostKeyMismatch == false,
                "cancelling an unfinished pinned probe must never report a false hostKeyMismatch")
    }

    @Test func tailscaleIPv6ClampsMaxPacketTo1200AndSignInPadsExactSessionPayload() throws {
        #expect(NetworkEndpoints.isTailscaleIPv4Host("100.88.1.9"))
        #expect(!NetworkEndpoints.isTailscaleIPv6Host("100.88.1.9"))
        #expect(NetworkEndpoints.isTailscaleIPv6Host("fd7a:115c:a1e0::99"))
        #expect(NetworkEndpoints.isTailscaleIPv6Host("[fd7a:115c:a1e0:ab12:4843:cd96:6258:1209]"))
        #expect(!NetworkEndpoints.isTailscaleIPv6Host("fe80::1%en0"))
        #expect(!NetworkEndpoints.isTailscaleIPv6Host("::1"))

        let tsV6 = try #require(UDPAddress.parseLiteral(host: "fd7a:115c:a1e0::99", port: 4433))
        let tsV4 = try #require(UDPAddress.parseLiteral(host: "100.88.1.9", port: 4433))
        let mappedTsV4 = try #require(UDPAddress.parseLiteral(host: "::ffff:100.88.1.9", port: 4433))
        let nonTsLow = try #require(UDPAddress.parseLiteral(host: "100.63.255.254", port: 4433))
        let nonTsHigh = try #require(UDPAddress.parseLiteral(host: "100.128.0.1", port: 4433))
        let lanV4 = try #require(UDPAddress.parseLiteral(host: "192.168.1.9", port: 4433))
        let loopV6 = try #require(UDPAddress.parseLiteral(host: "::1", port: 4433))

        #expect(tsV6.isTailscaleIPv6 && tsV6.isTailscale)
        #expect(tsV4.isTailscaleIPv4 && !tsV4.isTailscaleIPv6 && tsV4.isTailscale)
        #expect(mappedTsV4.isTailscaleIPv4 && !mappedTsV4.isTailscaleIPv6 && mappedTsV4.isTailscale)
        #expect(!nonTsLow.isTailscale && !nonTsHigh.isTailscale)
        #expect(!lanV4.isTailscale && !loopV6.isTailscale)

        #expect(RustQUICConnection.maxPacketSize(for: tsV6) == 1_200,
                "Tailscale IPv6 utun must clamp QUIC UDP payload to 1200 B")
        #expect(RustQUICConnection.maxPacketSize(for: tsV4) == 1_200,
                "Tailscale IPv4 utun + WireGuard underlay must also clamp QUIC UDP payload to 1200 B")
        #expect(RustQUICConnection.maxPacketSize(for: mappedTsV4) == 1_200,
                "Dual-stack [::] listener IPv4-mapped Tailscale peers must also clamp to 1200 B")
        #expect(RustQUICConnection.maxPacketSize(for: nonTsLow) == RustQUICConnection.defaultMaxPacket)
        #expect(RustQUICConnection.maxPacketSize(for: nonTsHigh) == RustQUICConnection.defaultMaxPacket)
        #expect(RustQUICConnection.maxPacketSize(for: lanV4) == RustQUICConnection.defaultMaxPacket)
        #expect(RustQUICConnection.maxPacketSize(for: loopV6) == RustQUICConnection.defaultMaxPacket)

        // SignInClient.paddedRequestBytes must test the exact outer UDP payload size the session will use!
        #expect(SignInClient.paddedRequestBytes(forMaxPacket: 1_232) == 1_199)
        #expect(SignInClient.paddedRequestBytes(forMaxPacket: 1_200) == 1_167)
    }
}
