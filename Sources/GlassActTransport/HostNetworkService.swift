#if os(macOS)
import Dispatch
import Foundation
import GlassActSync
import GlassActWire
public import XPC

/// Sandboxed Host network service engine (§13, #35).
///
/// Owns all network-facing state for the Host: `QUICServer` / `QUICTransport`
/// UDP sockets, TLS 1.3 + post-quantum key exchange, pre-auth `glassact-signin`
/// framing, the cached allowlist of approved viewer fingerprints, inbound
/// `ControlDeframer` wire parsing, and outbound datagram pacing.
///
/// Runs inside a sandboxed XPC service (`HostNetworkService.xpc`) with ONLY
/// `app-sandbox`, `network.server`, and `network.client` entitlements — zero
/// keychain access, zero private key, zero Screen Recording / Accessibility /
/// user files. Signs TLS 1.3 `CertificateVerify` transcripts by asking the
/// privileged Host app's domain-separated signing oracle over XPC, and hands
/// the app only typed, sandbox-validated `ControlMessage` payloads.
///
/// Also supports anonymous in-process XPC listeners (`makeAnonymousEndpoint`)
/// so `swift test` exercises the exact Mach IPC boundary end to end.
public final class HostNetworkService: @unchecked Sendable {
    private final class SessionSlot: @unchecked Sendable {
        let id: UInt64
        let transport: QUICTransport
        /// Confined to `quicQueue` (where `transport.onControl` fires).
        var deframer = ControlDeframer()
        var malformed = false
        /// Confined to `quicQueue` (where `onControl` and `onStatsActivity` run).
        var lastPushedStats = HostXPCWire.TransportStats()
        var lastStatsPushUS: UInt64 = 0

        init(id: UInt64, transport: QUICTransport) {
            self.id = id
            self.transport = transport
        }

        func snapshotStatsWithBacklog() -> (
            stats: HostXPCWire.TransportStats,
            videoBacklog: Int,
            videoInFlight: Int,
            dgramBacklog: Int
        ) {
            let vBacklog = max(0, transport.videoBacklogBytes)
            let vInFlight = max(0, transport.videoInFlightBytes)
            let dBacklog = max(0, transport.queuedDatagramBytes)
            let rtt = transport.transportRTT
            let stats = HostXPCWire.TransportStats(
                videoDrainedBytes: UInt64(max(0, transport.videoDrainedBytes)),
                videoAckedBytes: UInt64(max(0, transport.videoAckedBytes)),
                dgramDrainedBytes: UInt64(max(0, transport.datagramDrainedBytes)),
                maxDatagramSize: transport.maxDatagramSize,
                canAbortVideo: transport.canAbortVideoStream,
                hasRTT: rtt != nil,
                rttSmoothedUS: rtt?.smoothedUS ?? 0,
                rttMinUS: rtt?.minUS ?? 0
            )
            return (stats, vBacklog, vInFlight, dBacklog)
        }

        /// Event-driven, coalesced stats push on `quicQueue` (zero timers, zero idle IPC).
        func pushStatsIfNeeded(peer: xpc_connection_t) {
            let (stats, vBacklog, vInFlight, dBacklog) = snapshotStatsWithBacklog()
            guard stats != lastPushedStats else { return }
            let nowUS = MonotonicClock.nowUS
            let drainedJump = (stats.videoDrainedBytes &- lastPushedStats.videoDrainedBytes)
                &+ (stats.videoAckedBytes &- lastPushedStats.videoAckedBytes)
                &+ (stats.dgramDrainedBytes &- lastPushedStats.dgramDrainedBytes)
            let videoBacklogCleared = vBacklog == 0 && stats.videoDrainedBytes != lastPushedStats.videoDrainedBytes
            let videoFlightCleared = vInFlight == 0 && stats.videoAckedBytes != lastPushedStats.videoAckedBytes
            let dgramBacklogCleared = dBacklog == 0 && stats.dgramDrainedBytes != lastPushedStats.dgramDrainedBytes
            let drainedToZero = (vBacklog == 0 && dBacklog == 0)
                || vInFlight == 0
                || videoBacklogCleared
                || videoFlightCleared
                || dgramBacklogCleared
            let gainedRTT = !lastPushedStats.hasRTT && stats.hasRTT
            let abortChanged = stats.canAbortVideo != lastPushedStats.canAbortVideo
            guard drainedToZero || gainedRTT || abortChanged || drainedJump >= 8_192 || nowUS &- lastStatsPushUS >= 1_000 else {
                return
            }
            lastPushedStats = stats
            lastStatsPushUS = nowUS
            let msg = HostXPCWire.makeMessage(.transportStats)
            xpc_dictionary_set_uint64(msg, "sid", id)
            HostXPCWire.writeStats(stats, to: msg)
            xpc_connection_send_message(peer, msg)
        }
    }

    private let serviceQueue = DispatchQueue(label: "glassact.host.network.xpc", qos: .userInteractive)
    private let quicQueue = DispatchQueue(label: "glassact.quic.server", qos: .userInteractive)
    /// Cached allowlist of normalized viewer key fingerprints pushed by the Host app.
    private let approvedFingerprints = Mutex<Set<String>>([])

    // Confined to `serviceQueue`.
    private var clientPeer: xpc_connection_t?
    private var anonymousListener: xpc_connection_t?
    private var quicServer: QUICServer?
    private var sessions: [UInt64: SessionSlot] = [:]
    private var activeSessionID: UInt64 = 0
    private var nextSessionID: UInt64 = 0

    public init() {}

    deinit {
        teardownLocked()
        if let peer = clientPeer {
            xpc_connection_cancel(peer)
        }
        if let listener = anonymousListener {
            xpc_connection_cancel(listener)
        }
    }

    /// Accepts a client connection from `xpc_main` (the privileged Host app).
    public func acceptClient(_ peer: xpc_connection_t) {
        let peerBox = XPCBox(peer)
        serviceQueue.async { [self] in
            let conn = peerBox.raw
            if let old = clientPeer {
                teardownLocked()
                xpc_connection_cancel(old)
            }
            clientPeer = conn
            xpc_connection_set_target_queue(conn, serviceQueue)
            xpc_connection_set_event_handler(conn) { [weak self] event in
                self?.handlePeerEvent(peer: peerBox.raw, event: event)
            }
            xpc_connection_resume(conn)
        }
    }

    /// Creates an anonymous Mach XPC listener backed by this service instance
    /// (for `swift test` and in-process benchmarks without an `.xpc` bundle).
    public func makeAnonymousEndpoint() -> xpc_endpoint_t {
        let listener = xpc_connection_create(nil, serviceQueue)
        xpc_connection_set_event_handler(listener) { [weak self] event in
            guard let self else { return }
            if xpc_get_type(event) == XPC_TYPE_CONNECTION {
                self.acceptClient(event)
            }
        }
        xpc_connection_resume(listener)
        serviceQueue.sync {
            if let old = anonymousListener { xpc_connection_cancel(old) }
            anonymousListener = listener
        }
        return xpc_endpoint_create(listener)
    }

    /// Cancels the active client connection (for testing `XPC_ERROR_CONNECTION_INTERRUPTED`
    /// crash/restart recovery without killing the test process).
    public func simulateServiceCrashForTesting() {
        serviceQueue.sync {
            teardownLocked()
            if let peer = clientPeer {
                clientPeer = nil
                xpc_connection_cancel(peer)
            }
            if let listener = anonymousListener {
                anonymousListener = nil
                xpc_connection_cancel(listener)
            }
        }
    }

    /// Stops all QUIC sockets, timers, and listeners.
    public func stop() {
        serviceQueue.sync {
            teardownLocked()
            if let peer = clientPeer {
                clientPeer = nil
                xpc_connection_cancel(peer)
            }
            if let listener = anonymousListener {
                anonymousListener = nil
                xpc_connection_cancel(listener)
            }
        }
    }

    // MARK: - XPC event dispatch (`serviceQueue`)

    private func handlePeerEvent(peer: xpc_connection_t, event: xpc_object_t) {
        guard clientPeer === peer else { return }
        let kind = xpc_get_type(event)
        if kind == XPC_TYPE_ERROR {
            teardownLocked()
            if clientPeer === peer {
                clientPeer = nil
            }
            return
        }
        guard kind == XPC_TYPE_DICTIONARY, let op = HostXPCWire.op(of: event) else { return }

        switch op {
        case .startListener:
            handleStartListener(peer: peer, msg: event)
        case .updateApproved:
            if let data = HostXPCWire.getData(event, "approved") {
                let fps = HostXPCWire.decodeFingerprints(data)
                approvedFingerprints.withLock { $0 = fps }
            }
        case .resetSession:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            if sid == 0 || sid == activeSessionID {
                quicServer?.resetSession()
            }
        case .stopListener:
            teardownLocked()
        case .startSession:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            if let slot = sessions[sid] {
                slot.transport.start()
            }
        case .sendControl:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            if let slot = sessions[sid], let data = HostXPCWire.getData(event, "data") {
                slot.transport.sendControl(data)
            }
        case .sendAudio:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            if let slot = sessions[sid], let data = HostXPCWire.getData(event, "data") {
                slot.transport.sendAudioDatagram(data, createdUS: xpc_dictionary_get_uint64(event, "createdUS"))
            }
        case .sendDatagrams:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            if let slot = sessions[sid], let batch = HostXPCWire.decodeDatagramBatch(from: event) {
                slot.transport.sendDatagrams(batch)
            }
        case .sendVideo:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            if let slot = sessions[sid], let data = HostXPCWire.getData(event, "data") {
                slot.transport.sendVideo(data)
            }
        case .abortVideo:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            if let slot = sessions[sid] {
                slot.transport.abortVideoStream()
            }
        case .setPaceRate:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            let bps = Int(min(UInt64(Int.max), xpc_dictionary_get_uint64(event, "bps")))
            if let slot = sessions[sid], bps > 0 {
                slot.transport.setDatagramPaceRate(bytesPerSecond: bps)
            }
        case .revokeMedia:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            if let slot = sessions[sid] {
                slot.transport.revokeMedia()
            }
        case .closeSession:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            let graceMS = xpc_dictionary_get_uint64(event, "graceMS")
            if let slot = sessions[sid], let last = HostXPCWire.getData(event, "last") {
                slot.transport.close(after: last, grace: Double(graceMS) / 1000.0)
            }
        case .cancelSession:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            if let slot = sessions[sid] {
                slot.transport.cancel()
            }
        case .signHandshake, .signInRequest, .unapprovedPeer, .sessionAdopted, .sessionState,
             .inboundControl, .controlMalformed, .videoReset, .transportStats, .listenerFailed:
            break // Service → App ops
        }
    }

    private func handleStartListener(peer: xpc_connection_t, msg: xpc_object_t) {
        teardownLocked()

        let rawPort = xpc_dictionary_get_uint64(msg, "port")
        guard rawPort < UInt64(UInt16.max),
              let certDER = HostXPCWire.getData(msg, "certDER"), !certDER.isEmpty else {
            sendStartReply(for: msg, peer: peer, ok: false, port: 0, dgramPort: 0, error: "invalid listener config")
            return
        }
        let port = UInt16(rawPort)
        let hasSignIn = xpc_dictionary_get_bool(msg, "hasSignIn")
        let allowPQ = xpc_dictionary_get_bool(msg, "allowPQ")
        let requireAuth = xpc_dictionary_get_bool(msg, "requireAuth")
        if let approvedData = HostXPCWire.getData(msg, "approved") {
            let fps = HostXPCWire.decodeFingerprints(approvedData)
            approvedFingerprints.withLock { $0 = fps }
        } else {
            approvedFingerprints.withLock { $0 = [] }
        }

        let peerBox = XPCBox(peer)
        let msgBox = XPCBox(msg)

        let authorizePeer: (@Sendable (QUICTransport.PeerCertificate) -> Bool)?
        if requireAuth {
            authorizePeer = { [weak self] peerCert in
                guard let self else { return false }
                let allowed = self.approvedFingerprints.withLock { $0.contains(peerCert.fingerprint) }
                if allowed { return true }
                let notice = HostXPCWire.makeMessage(.unapprovedPeer)
                HostXPCWire.setString(notice, "fp", peerCert.fingerprint)
                HostXPCWire.setString(notice, "cn", peerCert.commonName)
                xpc_connection_send_message(peerBox.raw, notice)
                return false
            }
        } else {
            authorizePeer = nil
        }

        let signInHandler: QUICServer.SignInHandler?
        if requireAuth && hasSignIn {
            signInHandler = { [weak self] request, peerCert, address, reply in
                guard let self else {
                    reply(SignInResponse(.closed))
                    return
                }
                let xpcReq = HostXPCWire.makeSignInRequestMessage(request, peer: peerCert, address: address)
                xpc_connection_send_message_with_reply(peerBox.raw, xpcReq, self.serviceQueue) { [weak self] xpcReply in
                    guard let self,
                          xpc_get_type(xpcReply) == XPC_TYPE_DICTIONARY,
                          let decoded = HostXPCWire.decodeSignInReply(from: xpcReply) else {
                        reply(SignInResponse(.closed))
                        return
                    }
                    // Update local allowlist BEFORE sending SignInResponse(.approved) on the wire
                    // so the viewer's immediate reconnect handshake succeeds without a race.
                    if let approvedFP = decoded.approvedFingerprint {
                        let norm = QUICIdentity.normalize(approvedFP)
                        if !norm.isEmpty {
                            self.approvedFingerprints.withLock { _ = $0.insert(norm) }
                        }
                    }
                    reply(decoded.response)
                }
            }
        } else {
            signInHandler = nil
        }

        let signHandshake: @Sendable (Data) -> Data? = { message in
            // Enforce RFC 8446 §4.4.3 server CertificateVerify structure before crossing XPC.
            guard let transcriptHash = HostHandshakeSigner.extractServerTranscriptHash(from: message) else {
                return nil
            }
            let req = HostXPCWire.makeMessage(.signHandshake)
            HostXPCWire.setData(req, "hash", transcriptHash)
            let reply = xpc_connection_send_message_with_reply_sync(peerBox.raw, req)
            guard xpc_get_type(reply) == XPC_TYPE_DICTIONARY,
                  let sig = HostXPCWire.getData(reply, "sig"), !sig.isEmpty else {
                return nil
            }
            return sig
        }

        let server: QUICServer
        do {
            server = try QUICServer(
                port: port,
                certificateDER: certDER,
                signHandshake: signHandshake,
                queue: quicQueue,
                authorizePeer: authorizePeer,
                signIn: signInHandler
            )
            server.allowPostQuantum = allowPQ
        } catch {
            sendStartReply(for: msg, peer: peer, ok: false, port: 0, dgramPort: 0, error: "\(error)")
            return
        }

        let replySent = Atomic<Int>(0)
        server.onReady = { [weak self, weak server] in
            guard let self, let server else { return }
            let boundPort = server.port ?? 0
            let boundDgram = server.datagramPort ?? 0
            if replySent.add(1, ordering: .sequentiallyConsistent).oldValue == 0 {
                self.sendStartReply(for: msgBox.raw, peer: peerBox.raw, ok: true, port: boundPort, dgramPort: boundDgram, error: "")
            }
        }
        server.onFailed = { [weak self] reason in
            guard let self else { return }
            if replySent.add(1, ordering: .sequentiallyConsistent).oldValue == 0 {
                self.sendStartReply(for: msgBox.raw, peer: peerBox.raw, ok: false, port: 0, dgramPort: 0, error: reason)
            } else {
                let failMsg = HostXPCWire.makeMessage(.listenerFailed)
                HostXPCWire.setString(failMsg, "err", reason)
                xpc_connection_send_message(peerBox.raw, failMsg)
            }
        }
        server.onTransport = { [weak self] transport in
            self?.serviceQueue.async { [weak self] in
                self?.adoptTransportLocked(transport, peer: peerBox.raw)
            }
        }

        quicServer = server
        server.start()
    }

    private func sendStartReply(
        for request: xpc_object_t,
        peer: xpc_connection_t,
        ok: Bool,
        port: UInt16,
        dgramPort: UInt16,
        error: String
    ) {
        guard let reply = xpc_dictionary_create_reply(request) else { return }
        xpc_dictionary_set_bool(reply, "ok", ok)
        xpc_dictionary_set_uint64(reply, "port", UInt64(port))
        xpc_dictionary_set_uint64(reply, "dgramPort", UInt64(dgramPort))
        if !error.isEmpty {
            HostXPCWire.setString(reply, "err", error)
        }
        xpc_connection_send_message(peer, reply)
    }

    // MARK: - Session lifecycle & in-sandbox wire parsing (`serviceQueue`)

    private func adoptTransportLocked(_ transport: QUICTransport, peer: xpc_connection_t) {
        guard clientPeer === peer else {
            transport.cancel()
            return
        }
        nextSessionID &+= 1
        let sid = nextSessionID
        let slot = SessionSlot(id: sid, transport: transport)
        sessions[sid] = slot
        activeSessionID = sid

        let peerBox = XPCBox(peer)

        // Inbound control bytes are deframed and strictly validated INSIDE the sandbox
        // on `quicQueue` — raw untrusted stream bytes never leave this process.
        transport.onControl = { [weak slot] data in
            guard let slot, !slot.malformed else { return }
            slot.deframer.append(data)
            var sentAny = false
            while let event = slot.deframer.next() {
                switch event {
                case let .message(message):
                    let stats: HostXPCWire.TransportStats?
                    if !sentAny {
                        let snap = slot.snapshotStatsWithBacklog().stats
                        slot.lastPushedStats = snap
                        slot.lastStatsPushUS = MonotonicClock.nowUS
                        stats = snap
                    } else {
                        stats = nil
                    }
                    if let xpcMsg = HostXPCWire.makeInboundControlMessage(
                        sessionID: sid, message: message, stats: stats
                    ) {
                        xpc_connection_send_message(peerBox.raw, xpcMsg)
                        sentAny = true
                    }
                case .skippedUnknown:
                    continue
                }
            }
            if slot.deframer.isMalformed {
                slot.malformed = true
                let malformedMsg = HostXPCWire.makeMessage(.controlMalformed)
                xpc_dictionary_set_uint64(malformedMsg, "sid", sid)
                xpc_connection_send_message(peerBox.raw, malformedMsg)
                slot.transport.cancel()
            }
        }

        transport.onVideoReset = {
            let msg = HostXPCWire.makeMessage(.videoReset)
            xpc_dictionary_set_uint64(msg, "sid", sid)
            xpc_connection_send_message(peerBox.raw, msg)
        }

        transport.onStatsActivity = { [weak slot] in
            slot?.pushStatsIfNeeded(peer: peerBox.raw)
        }

        transport.onState = { [weak self, weak transport] state in
            let failReason = transport?.lastFailReason ?? ""
            let cleanClose = transport?.peerClosedCleanly ?? false
            let maxDgram = transport?.maxDatagramSize ?? 1200
            let msg = HostXPCWire.makeMessage(.sessionState)
            xpc_dictionary_set_uint64(msg, "sid", sid)
            xpc_dictionary_set_uint64(msg, "st", HostXPCWire.encodeState(state))
            if !failReason.isEmpty { HostXPCWire.setString(msg, "err", failReason) }
            xpc_dictionary_set_bool(msg, "clean", cleanClose)
            xpc_dictionary_set_uint64(msg, "maxDgram", UInt64(max(0, maxDgram)))
            xpc_connection_send_message(peerBox.raw, msg)

            if state == .failed || state == .cancelled {
                self?.serviceQueue.async { [weak self] in
                    guard let self else { return }
                    self.sessions.removeValue(forKey: sid)
                    if self.activeSessionID == sid {
                        self.activeSessionID = 0
                    }
                }
            }
        }

        // Tell the Host app to adopt this session; the app wires callbacks and
        // sends `startSession(sid)` before we call `transport.start()`.
        let adopted = HostXPCWire.makeMessage(.sessionAdopted)
        xpc_dictionary_set_uint64(adopted, "sid", sid)
        if let peerCert = transport.peerCertificate {
            HostXPCWire.setString(adopted, "fp", peerCert.fingerprint)
            HostXPCWire.setString(adopted, "cn", peerCert.commonName)
        }
        HostXPCWire.setString(adopted, "addr", transport.remoteAddress)
        xpc_dictionary_set_uint64(adopted, "maxDgram", UInt64(max(0, transport.maxDatagramSize)))
        xpc_connection_send_message(peer, adopted)
    }

    private func teardownLocked() {
        quicServer?.cancel()
        quicServer = nil
        for (_, slot) in sessions {
            slot.transport.cancel()
        }
        sessions.removeAll()
        activeSessionID = 0
    }
}
#endif
