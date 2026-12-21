public import Foundation
import GlassActQUICC
public import GlassActWire
#if os(macOS)
import OpenDirectory
#endif
public import Security
import GlassActSync

// §13 — signing in with the host Mac's account. A viewer the host doesn't
// know is refused on the session ALPN during the TLS handshake (no prompt).
// It may then open a short sign-in connection (`glassact-signin`, same port)
// and send this Mac's user name and password. If they check out, the key it
// presented on that connection is approved, and its next dial is admitted.
// The sign-in connection can do nothing else: the server never builds a
// session on it (QUICServer classifies by ALPN once the handshake is done).

/// What the host does with a viewer key it hasn't approved.
public enum NewViewerPolicy: String, Sendable, CaseIterable {
    /// The viewer signs in with this Mac's account (no dialog here).
    case signIn
    /// This Mac's user is asked, with the verification code.
    case ask
    /// Refused, silently.
    case closed
}

// MARK: - Password check

public protocol PasswordVerifier: Sendable {
    /// Blocking. True iff `user`/`password` are an account allowed to sign in.
    func verify(user: String, password: String) -> Bool
}

#if os(macOS)
/// The account running this process — the one whose screen is shared — and
/// no other. `user` may be its short name or its full name (any case).
/// A name that doesn't match is refused without asking OpenDirectory, so it
/// never counts toward the account's failed-login tally; a wrong password
/// does (`failedLoginCount`), which is why SignInThrottle stays far below
/// any lockout policy.
public struct LocalAccountVerifier: PasswordVerifier {
    public init() {}

    public func verify(user: String, password: String) -> Bool {
        let name = user.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !password.isEmpty, !name.isEmpty,
              name.caseInsensitiveCompare(NSUserName()) == .orderedSame
                || name.caseInsensitiveCompare(NSFullUserName()) == .orderedSame else { return false }
        do {
            let node = try ODNode(session: ODSession.default(), type: ODNodeType(kODNodeTypeLocalNodes))
            let record = try node.record(withRecordType: kODRecordTypeUsers, name: NSUserName(), attributes: nil)
            try record.verifyPassword(password)
            return true
        } catch {
            return false
        }
    }
}
#endif

// MARK: - Throttle

/// Bounds password guessing. Per address, consecutive failures back off
/// (free, 5 s, 30 s, then 2 min); across all addresses, at most
/// `maxFailuresPerWindow` failures per `windowSeconds`, after which sign-in
/// waits for the window to roll. A success clears its address. Pure; time
/// is passed in.
public struct SignInThrottle: Sendable {
    public static let windowSeconds = 15.0 * 60
    public static let maxFailuresPerWindow = 5
    static let maxTrackedAddresses = 256

    private struct Address {
        var consecutiveFailures = 0
        var lastFailure = 0.0
    }
    private var addresses: [String: Address] = [:]
    private var recentFailures: [Double] = []

    public init() {}

    static func backoff(afterFailures n: Int) -> Double {
        switch n {
        case ..<2: 0
        case 2: 5
        case 3: 30
        default: 120
        }
    }

    /// Seconds until anyone may try again (the shared window is full); nil
    /// when the window has room.
    public mutating func globalRetryAfter(now: Double) -> Double? {
        recentFailures.removeAll { now - $0 >= Self.windowSeconds }
        guard recentFailures.count >= Self.maxFailuresPerWindow, let oldest = recentFailures.first else { return nil }
        let wait = oldest + Self.windowSeconds - now
        return wait > 0 ? wait : nil
    }

    /// Seconds until `address` may try again; nil when it may now.
    public mutating func retryAfter(address: String, now: Double) -> Double? {
        var wait = globalRetryAfter(now: now) ?? 0
        if let a = addresses[address] {
            wait = max(wait, a.lastFailure + Self.backoff(afterFailures: a.consecutiveFailures) - now)
        }
        return wait > 0 ? wait : nil
    }

    public mutating func noteFailure(address: String, now: Double) {
        recentFailures.append(now)
        if addresses[address] == nil, addresses.count >= Self.maxTrackedAddresses,
           let stalest = addresses.min(by: { $0.value.lastFailure < $1.value.lastFailure })?.key {
            addresses[stalest] = nil
        }
        addresses[address, default: Address()].consecutiveFailures += 1
        addresses[address]?.lastFailure = now
    }

    public mutating func noteSuccess(address: String) {
        addresses[address] = nil
    }
}

// MARK: - Host policy

/// The host's answer to each sign-in request. Requests are handled one at a
/// time on the gate's own serial queue (password checks block), so guesses
/// can't run in parallel. The app supplies the policy, what's approved, and
/// how to approve.
public final class SignInGate: @unchecked Sendable {
    public struct Approval: Sendable {
        public let fingerprint: String
        public let device: String
        public let address: String
    }

    public enum Event: Sendable {
        case signedIn(Approval)
        case wrongPassword(address: String)
        /// Sign-in is paused for everyone (too many failures in the window).
        case throttled(retryAfterSeconds: Int)
    }

    private let queue = DispatchQueue(label: "glassact.signin.gate", qos: .userInitiated)
    private let verifier: any PasswordVerifier
    private let policy: @Sendable () -> NewViewerPolicy
    private let isApproved: @Sendable (String) -> Bool
    private let approve: @Sendable (Approval) -> Bool
    private let onEvent: @Sendable (Event) -> Void
    private let now: @Sendable () -> Double
    /// Every wrong answer takes at least this long (slows guessing; hides
    /// whether the name or the password was wrong).
    private let failureDelaySeconds: Double
    private var throttle = SignInThrottle() // queue

    public init(verifier: any PasswordVerifier,
                policy: @escaping @Sendable () -> NewViewerPolicy,
                isApproved: @escaping @Sendable (String) -> Bool,
                approve: @escaping @Sendable (Approval) -> Bool,
                onEvent: @escaping @Sendable (Event) -> Void = { _ in },
                now: @escaping @Sendable () -> Double = { Date().timeIntervalSinceReferenceDate },
                failureDelaySeconds: Double = 1) {
        self.verifier = verifier
        self.policy = policy
        self.isApproved = isApproved
        self.approve = approve
        self.onEvent = onEvent
        self.now = now
        self.failureDelaySeconds = failureDelaySeconds
    }

    /// Any thread; `reply` fires once, on the gate's queue.
    public func handle(_ request: SignInRequest, peer: QUICTransport.PeerCertificate, address: String,
                       reply: @escaping @Sendable (SignInResponse) -> Void) {
        queue.async { [self] in reply(decide(request, peer: peer, address: address)) }
    }

    /// Synchronous form for tests. Blocks on the gate's queue.
    public func answerNow(_ request: SignInRequest, peer: QUICTransport.PeerCertificate,
                       address: String) -> SignInResponse {
        dispatchPrecondition(condition: .notOnQueue(queue))
        return queue.sync { decide(request, peer: peer, address: address) }
    }

    /// `queue` only.
    private func decide(_ request: SignInRequest, peer: QUICTransport.PeerCertificate,
                        address: String) -> SignInResponse {
        let policy = policy()
        // Agents never hold this Mac's password: their keys go to the prompt.
        if peer.isAgent { return SignInResponse(policy == .closed ? .closed : .askOnHost) }
        if isApproved(peer.fingerprint) { return SignInResponse(.approved) }
        switch policy {
        case .ask: return SignInResponse(.askOnHost)
        case .closed: return SignInResponse(.closed)
        case .signIn: break
        }
        guard request.op == .signIn else { return SignInResponse(.signInAvailable) }

        let started = now()
        if let wait = throttle.retryAfter(address: address, now: started) {
            return SignInResponse(.tooManyAttempts, retryAfterSeconds: Self.seconds(wait))
        }
        if verifier.verify(user: request.user, password: request.password) {
            throttle.noteSuccess(address: address)
            let approval = Approval(fingerprint: peer.fingerprint, device: request.device, address: address)
            guard approve(approval) else { return SignInResponse(.closed) }
            onEvent(.signedIn(approval))
            return SignInResponse(.approved)
        }
        throttle.noteFailure(address: address, now: started)
        onEvent(.wrongPassword(address: address))
        if let wait = throttle.globalRetryAfter(now: started) {
            onEvent(.throttled(retryAfterSeconds: Int(Self.seconds(wait))))
        }
        let elapsed = now() - started
        if elapsed < failureDelaySeconds { Thread.sleep(forTimeInterval: failureDelaySeconds - elapsed) }
        return SignInResponse(.wrongCredentials)
    }

    static func seconds(_ wait: Double) -> UInt16 {
        UInt16(min(Double(UInt16.max), max(1, wait.rounded(.up))))
    }
}

// MARK: - Viewer side

/// One sign-in or path-validation exchange from the viewer over `RustQUICConnection`:
/// dial `glassact-signin`, check the host's key exactly as a session dial would
/// (pinned, or trust on first use), optionally pin the physical NIC (`IP_BOUND_IF` /
/// `IPV6_BOUND_IF`) and pad the 1-RTT stream payload to full QUIC MTU (`1,200 B`),
/// send the request, read the answer, hang up.
public enum SignInClient {
    public struct Outcome: Sendable {
        /// Nil when no answer came back (unreachable, timed out, the host
        /// refused the key, or the host doesn't offer sign-in).
        public let response: SignInResponse?
        /// The key the host presented, if the handshake got that far.
        public let hostFingerprint: String?
        /// The pin was set and the host presented a different key: nothing
        /// was sent.
        public let hostKeyMismatch: Bool
        public let error: String?
        /// Measured QUIC 1-RTT sample in microseconds when the exchange completed.
        public let rttUS: UInt64?

        public init(
            response: SignInResponse?,
            hostFingerprint: String?,
            hostKeyMismatch: Bool,
            error: String?,
            rttUS: UInt64? = nil
        ) {
            self.response = response
            self.hostFingerprint = hostFingerprint
            self.hostKeyMismatch = hostKeyMismatch
            self.error = error
            self.rttUS = rttUS
        }
    }

    public static let timeoutSeconds = 15.0
    /// Short-header 1-RTT `STREAM` framing overhead (`13 B` short header + `4 B` stream header + `16 B` AEAD tag).
    static let oneRTTStreamOverheadBytes = 33
    /// Stream payload size (`<= SignInRequest.maxEncodedBytes == 1349`) that pads a 1-RTT
    /// short-header QUIC `STREAM` packet to the RFC 9000 `1,200 B` floor (`SignInRequest.parse`
    /// ignores trailing bytes, §12).
    public static let fullMTUPaddedRequestBytes = 1_167

    /// Stream payload size padding a 1-RTT `.query` probe packet to `maxPacket` UDP bytes
    /// (`1,232 B` on IPv4/LAN, `1,200 B` on Tailscale IPv6) so preflight probes test the exact
    /// UDP payload size that session video and multi-fragment tile datagrams will transmit.
    public static func paddedRequestBytes(forMaxPacket maxPacket: Int) -> Int {
        min(
            SignInRequest.maxEncodedBytes,
            max(fullMTUPaddedRequestBytes, maxPacket - oneRTTStreamOverheadBytes)
        )
    }

    /// `completion` fires exactly once, on `queue`.
    public static func send(
        _ request: SignInRequest,
        host: String,
        port: UInt16,
        pinnedFingerprint: String,
        identity: SecIdentity?,
        queue: DispatchQueue = DispatchQueue(label: "glassact.signin.client"),
        timeout: Double = timeoutSeconds,
        boundInterfaceIndex: UInt32 = 0,
        padToFullMTU: Bool = false,
        completion: @escaping @Sendable (Outcome) -> Void
    ) {
        _ = sendCancellable(
            request,
            host: host,
            port: port,
            pinnedFingerprint: pinnedFingerprint,
            identity: identity,
            queue: queue,
            timeout: timeout,
            boundInterfaceIndex: boundInterfaceIndex,
            padToFullMTU: padToFullMTU,
            completion: completion
        )
    }

    /// Starts an asynchronous sign-in / `.query` exchange and returns an idempotent
    /// cancellation closure. Calling the returned closure closes any in-flight QUIC
    /// connection and UDP socket on `queue` and completes once with `"cancelled"`.
    @discardableResult
    public static func sendCancellable(
        _ request: SignInRequest,
        host: String,
        port: UInt16,
        pinnedFingerprint: String,
        identity: SecIdentity?,
        queue: DispatchQueue = DispatchQueue(label: "glassact.signin.client"),
        timeout: Double = timeoutSeconds,
        boundInterfaceIndex: UInt32 = 0,
        padToFullMTU: Bool = false,
        completion: @escaping @Sendable (Outcome) -> Void
    ) -> (@Sendable () -> Void) {
        let exchange = Exchange(
            request: request,
            host: host,
            port: port,
            pin: QUICIdentity.normalize(pinnedFingerprint),
            identity: identity,
            boundInterfaceIndex: boundInterfaceIndex,
            padToFullMTU: padToFullMTU,
            queue: queue,
            completion: completion
        )
        exchange.start(timeout: timeout)
        return { exchange.cancel() }
    }

    /// True when a pinned sign-in exchange failed due to a certificate mismatch —
    /// including `errSSLBadCert` (`-9808`) when TLS rejected the peer's certificate
    /// before a leaf fingerprint could be extracted.
    static func isHostKeyMismatch(pin: String, presented: String?, tlsStatus: OSStatus?) -> Bool {
        guard !pin.isEmpty else { return false }
        if let presented { return presented != pin }
        return tlsStatus == errSSLBadCert
    }

    private final class ObservedKey: Sendable {
        let value = Mutex<String?>(nil)
    }

    /// One exchange's state over `RustQUICConnection` + `UDPSocket`. Confined to `queue`.
    private final class Exchange: @unchecked Sendable {
        private let request: SignInRequest
        private let host: String
        private let port: UInt16
        private let pin: String
        private let identity: SecIdentity?
        private let boundInterfaceIndex: UInt32
        private let padToFullMTU: Bool
        private let queue: DispatchQueue
        private let completion: @Sendable (Outcome) -> Void

        private let observed = ObservedKey()
        private var socket: UDPSocket?
        private var conn: RustQUICConnection?
        private var streamID: UInt64?
        private var received: [UInt8] = []
        private var startedUS: UInt64 = 0
        private var timeoutWork: DispatchWorkItem?
        private var retainSelf: Exchange?
        private var finished = false

        init(
            request: SignInRequest,
            host: String,
            port: UInt16,
            pin: String,
            identity: SecIdentity?,
            boundInterfaceIndex: UInt32,
            padToFullMTU: Bool,
            queue: DispatchQueue,
            completion: @escaping @Sendable (Outcome) -> Void
        ) {
            self.request = request
            self.host = host
            self.port = port
            self.pin = pin
            self.identity = identity
            self.boundInterfaceIndex = boundInterfaceIndex
            self.padToFullMTU = padToFullMTU
            self.queue = queue
            self.completion = completion
            self.retainSelf = self
        }

        func start(timeout: Double) {
            queue.async { [self] in
                guard !finished else { return }
                let timer = DispatchWorkItem { [weak self] in
                    self?.finish(nil, "timed out")
                }
                timeoutWork = timer
                queue.asyncAfter(deadline: .now() + timeout, execute: timer)
                UDPAddress.resolve(
                    host: host,
                    port: port,
                    boundInterfaceIndex: boundInterfaceIndex,
                    queue: queue
                ) { [self] address in
                    guard !finished else { return }
                    guard let address else {
                        finish(nil, "failed to resolve \(host):\(port)")
                        return
                    }
                    dial(to: address, timeout: timeout)
                }
            }
        }

        func cancel() {
            queue.async { [self] in
                finish(nil, "cancelled", cancelled: true)
            }
        }

        private func dial(to address: UDPAddress, timeout: Double) {
            let udp: UDPSocket
            do {
                udp = try UDPSocket.dial(
                    to: address,
                    boundInterfaceIndex: boundInterfaceIndex,
                    queue: queue
                )
            } catch {
                finish(nil, "sign-in socket failed: \(error)")
                return
            }

            let expected = pin
            let observed = observed
            let sni = UDPAddress.parseLiteral(host: host, port: 0) == nil ? host : nil
            let idleMS = UInt64(max(1_000, Int((timeout * 1_000).rounded(.up))))

            guard let quic = RustQUICConnection.makeClient(
                alpns: [QUICTransport.signInALPN],
                identity: identity,
                serverName: sni,
                idleTimeoutMS: idleMS,
                peerAddress: address,
                queue: queue,
                socket: udp,
                verifyPeer: { keyID, _, _ in
                    observed.value.withLock { $0 = keyID }
                    return expected.isEmpty || keyID == expected
                }
            ) else {
                udp.cancel()
                finish(nil, "sign-in QUIC client init failed")
                return
            }

            self.socket = udp
            self.conn = quic
            self.startedUS = MonotonicClock.nowUS

            quic.onEstablished = { [weak self] in
                self?.sendRequest()
            }
            quic.onStreamData = { [weak self] sid, data in
                self?.receiveStreamData(sid, data)
            }
            quic.onStreamFinished = { [weak self] sid, wasReset in
                self?.receiveStreamFinished(sid, wasReset: wasReset)
            }
            quic.onClosed = { [weak self] info, reason in
                self?.finish(nil, "sign-in closed (kind=\(info.kind) err=\(info.error) \(reason))")
            }

            udp.onClientPacket = { [weak quic] ptr, count, nowUS in
                quic?.receiveOnly(ptr, count: count, nowUS: nowUS)
            }
            udp.onDrainComplete = { [weak quic] nowUS in
                quic?.finishReceiveBatch(nowUS: nowUS)
            }
            udp.start()
            quic.flush()
        }

        private func sendRequest() {
            guard !finished, streamID == nil, let quic = conn else { return }
            guard let sid = quic.openStream(bidi: true, controlPriority: true) else {
                finish(nil, "failed to open sign-in stream")
                return
            }
            streamID = sid
            var bytes = request.encoded()
            if padToFullMTU {
                let targetBytes = SignInClient.paddedRequestBytes(
                    forMaxPacket: RustQUICConnection.maxPacketSize(for: quic.peerAddress)
                )
                if bytes.count < targetBytes {
                    bytes.append(contentsOf: repeatElement(0, count: targetBytes - bytes.count))
                }
            }
            quic.writeStream(sid, data: Data(bytes))
            quic.finishStream(sid)
            if request.op == .signIn {
                for i in bytes.indices { bytes[i] = 0 }
            }
        }

        private func receiveStreamData(_ sid: UInt64, _ data: Data) {
            guard !finished, sid == streamID else { return }
            received.append(contentsOf: data)
            if let response = SignInResponse.parse(received) {
                finish(response, nil)
            } else if received.count >= SignInResponse.encodedBytes {
                finish(nil, "the host's answer was malformed")
            }
        }

        private func receiveStreamFinished(_ sid: UInt64, wasReset: Bool) {
            guard !finished, sid == streamID else { return }
            if !wasReset, let response = SignInResponse.parse(received) {
                finish(response, nil)
            } else {
                finish(nil, wasReset ? "stream reset" : "the host's answer was malformed")
            }
        }

        private func finish(_ response: SignInResponse?, _ error: String?, cancelled: Bool = false) {
            guard !finished else { return }
            finished = true
            defer { retainSelf = nil }
            timeoutWork?.cancel()
            timeoutWork = nil
            let sampledRTT: UInt64?
            if response != nil {
                if let rtt = conn?.rtt {
                    sampledRTT = rtt.minUS > 0 ? rtt.minUS : rtt.smoothedUS
                } else if startedUS > 0 {
                    sampledRTT = max(1, (MonotonicClock.nowUS &- startedUS) / 2)
                } else {
                    sampledRTT = nil
                }
            } else {
                sampledRTT = nil
            }
            if let quic = conn {
                quic.closeAndFlush(app: true, error: 0)
                quic.invalidate()
            }
            conn = nil
            socket?.cancel()
            socket = nil
            let presented = observed.value.withLock { $0 }
            completion(Outcome(
                response: response,
                hostFingerprint: presented,
                hostKeyMismatch: cancelled ? false : SignInClient.isHostKeyMismatch(
                    pin: pin,
                    presented: presented,
                    tlsStatus: nil
                ),
                error: error,
                rttUS: sampledRTT
            ))
        }
    }
}
