#if os(macOS)
public import Foundation
import GlassActSync
public import GlassActWire
public import Security
public import XPC

/// App-side `HostSessionTransport` proxy over C `libxpc` (§13, #35).
///
/// Sends encoded tile datagram batches, video frames, and outbound control
/// messages asynchronously to the sandboxed `HostNetworkService` over Mach IPC.
/// Receives only pre-validated `ControlMessage`s via `onValidatedControl` (raw
/// untrusted wire bytes never enter the privileged Host process).
///
/// Hot-path properties (`videoBacklogBytes`, `queuedDatagramBytes`,
/// `maxDatagramSize`, `transportRTT`) are lock-free or mutex-cached from
/// monotonic drained-byte counters pushed by the sandbox — zero synchronous
/// XPC calls on `encodeQueue`.
public final class XPCHostTransport: HostSessionTransport, @unchecked Sendable {
    private struct CallbackState {
        var onControl: (Data) -> Void = { _ in }
        var onValidatedControl: ((ControlMessage) -> Void)?
        var onControlMalformed: (() -> Void)?
        var onVideoReset: () -> Void = {}
        var onState: (TransportState) -> Void = { _ in }
        var lastFailReason = ""
        var peerClosedCleanly = false
        var state: TransportState = .connecting
        var started = false
        var pendingStates: [TransportState] = []
        var pendingControls: [ControlMessage] = []
        var pendingMalformed = false
        var pendingVideoReset = false
        var mediaRevoked = false
        var closed = false
        var transportRTT: (smoothedUS: UInt64, minUS: UInt64)?
    }

    public let sessionID: UInt64
    public let peerCertificate: QUICTransport.PeerCertificate?
    public let remoteAddress: String

    private let connection: xpc_connection_t
    private let state = Mutex(CallbackState())
    private let maxDatagramAtomic: Atomic<Int>
    private let videoEnqueuedBytes = Atomic<Int>(0)
    private let videoDrainedBytes = Atomic<Int>(0)
    private let videoAckedBytes = Atomic<Int>(0)
    private let canAbortVideoAtomic = Atomic<Bool>(true)
    private let dgramEnqueuedBytes = Atomic<Int>(0)
    private let dgramDrainedBytes = Atomic<Int>(0)

    init(
        sessionID: UInt64,
        connection: xpc_connection_t,
        peerCertificate: QUICTransport.PeerCertificate?,
        remoteAddress: String,
        maxDatagramSize: Int
    ) {
        self.sessionID = sessionID
        self.connection = connection
        self.peerCertificate = peerCertificate
        self.remoteAddress = remoteAddress
        self.maxDatagramAtomic = Atomic<Int>(maxDatagramSize > 0 ? maxDatagramSize : 1200)
    }

    // MARK: - GlassActTransport

    public var maxDatagramSize: Int {
        maxDatagramAtomic.load(ordering: .relaxed)
    }

    public var pacesDatagrams: Bool { true }

    public var videoBacklogBytes: Int {
        max(0, videoEnqueuedBytes.load(ordering: .relaxed) - videoDrainedBytes.load(ordering: .relaxed))
    }

    public var videoInFlightBytes: Int {
        max(0, videoEnqueuedBytes.load(ordering: .relaxed) - videoAckedBytes.load(ordering: .relaxed))
    }

    public var tracksVideoInFlight: Bool { true }

    public var canAbortVideoStream: Bool {
        canAbortVideoAtomic.load(ordering: .relaxed)
    }

    /// Must be called while holding `state` so concurrent `applyStats` (`xpcQueue`) and
    /// `abortVideoStream` / `revokeMedia` (`encodeQueue`) advance monotonic byte counters
    /// without losing a larger value, while hot-path readers remain lock-free `.relaxed` loads.
    private static func raiseAtomicMaxLocked(_ target: Int, in atomic: Atomic<Int>) {
        if target > atomic.load(ordering: .relaxed) {
            atomic.store(target, ordering: .relaxed)
        }
    }

    public func abortVideoStream() {
        let canAbort = state.withLock { s -> Bool in
            guard !s.closed, !s.mediaRevoked else { return false }
            let enqueued = videoEnqueuedBytes.load(ordering: .relaxed)
            Self.raiseAtomicMaxLocked(enqueued, in: videoDrainedBytes)
            Self.raiseAtomicMaxLocked(enqueued, in: videoAckedBytes)
            return true
        }
        guard canAbort else { return }
        let msg = HostXPCWire.makeMessage(.abortVideo)
        xpc_dictionary_set_uint64(msg, "sid", sessionID)
        xpc_connection_send_message(connection, msg)
    }

    public var queuedDatagramBytes: Int {
        max(0, dgramEnqueuedBytes.load(ordering: .relaxed) - dgramDrainedBytes.load(ordering: .relaxed))
    }

    public var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? {
        state.withLock { $0.transportRTT }
    }

    public func sendControl(_ data: Data) {
        guard !state.withLock({ $0.closed }) else { return }
        let msg = HostXPCWire.makeMessage(.sendControl)
        xpc_dictionary_set_uint64(msg, "sid", sessionID)
        HostXPCWire.setData(msg, "data", data)
        xpc_connection_send_message(connection, msg)
    }

    public func sendAudioDatagram(_ data: Data) {
        guard data.count <= AudioDatagram.maximumSize,
              !state.withLock({ $0.closed || $0.mediaRevoked }) else { return }
        let msg = HostXPCWire.makeMessage(.sendAudio)
        xpc_dictionary_set_uint64(msg, "sid", sessionID)
        xpc_dictionary_set_uint64(msg, "createdUS", MonotonicClock.nowUS)
        HostXPCWire.setData(msg, "data", data)
        xpc_connection_send_message(connection, msg)
    }

    public func sendDatagram(_ data: Data) {
        sendDatagrams([data])
    }

    public func sendDatagrams(_ batch: [Data]) {
        guard !batch.isEmpty, !state.withLock({ $0.closed || $0.mediaRevoked }) else { return }
        let (msg, totalBytes) = HostXPCWire.makeDatagramBatchMessage(sessionID: sessionID, batch: batch)
        if totalBytes > 0 {
            _ = dgramEnqueuedBytes.add(totalBytes, ordering: .relaxed)
        }
        xpc_connection_send_message(connection, msg)
    }

    public func sendVideo(_ data: Data) {
        guard !state.withLock({ $0.closed || $0.mediaRevoked }) else { return }
        if !data.isEmpty {
            _ = videoEnqueuedBytes.add(data.count, ordering: .relaxed)
        }
        let msg = HostXPCWire.makeMessage(.sendVideo)
        xpc_dictionary_set_uint64(msg, "sid", sessionID)
        HostXPCWire.setData(msg, "data", data)
        xpc_connection_send_message(connection, msg)
    }

    public func setDatagramPaceRate(bytesPerSecond: Int) {
        guard bytesPerSecond > 0, !state.withLock({ $0.closed }) else { return }
        let msg = HostXPCWire.makeMessage(.setPaceRate)
        xpc_dictionary_set_uint64(msg, "sid", sessionID)
        xpc_dictionary_set_uint64(msg, "bps", UInt64(bytesPerSecond))
        xpc_connection_send_message(connection, msg)
    }

    // MARK: - HostSessionTransport

    public var onControl: (Data) -> Void {
        get { state.withLock { $0.onControl } }
        set { state.withLock { $0.onControl = newValue } }
    }

    public var onValidatedControl: ((ControlMessage) -> Void)? {
        get { state.withLock { $0.onValidatedControl } }
        set { state.withLock { $0.onValidatedControl = newValue } }
    }

    public var onControlMalformed: (() -> Void)? {
        get { state.withLock { $0.onControlMalformed } }
        set { state.withLock { $0.onControlMalformed = newValue } }
    }

    public var onVideoReset: () -> Void {
        get { state.withLock { $0.onVideoReset } }
        set { state.withLock { $0.onVideoReset = newValue } }
    }

    public var onState: (TransportState) -> Void {
        get { state.withLock { $0.onState } }
        set { state.withLock { $0.onState = newValue } }
    }

    public var lastFailReason: String {
        state.withLock { $0.lastFailReason }
    }

    public var peerClosedCleanly: Bool {
        state.withLock { $0.peerClosedCleanly }
    }

    public func start() {
        let pending = state.withLock { s -> (
            shouldSendStart: Bool,
            states: [TransportState],
            controls: [ControlMessage],
            malformed: Bool,
            videoReset: Bool,
            onState: (TransportState) -> Void,
            onValidated: ((ControlMessage) -> Void)?,
            onMalformed: (() -> Void)?,
            onVideoReset: () -> Void
        ) in
            guard !s.started else {
                return (false, [], [], false, false, { _ in }, nil, nil, {})
            }
            s.started = true
            let states = s.pendingStates
            let controls = s.pendingControls
            let malformed = s.pendingMalformed
            let videoReset = s.pendingVideoReset
            s.pendingStates.removeAll()
            s.pendingControls.removeAll()
            s.pendingMalformed = false
            s.pendingVideoReset = false
            return (!s.closed, states, controls, malformed, videoReset,
                    s.onState, s.onValidatedControl, s.onControlMalformed, s.onVideoReset)
        }
        if pending.shouldSendStart {
            let msg = HostXPCWire.makeMessage(.startSession)
            xpc_dictionary_set_uint64(msg, "sid", sessionID)
            xpc_connection_send_message(connection, msg)
        }
        for st in pending.states { pending.onState(st) }
        for ctrl in pending.controls { pending.onValidated?(ctrl) }
        if pending.malformed { pending.onMalformed?() }
        if pending.videoReset { pending.onVideoReset() }
    }

    public func revokeMedia() {
        let shouldSend = state.withLock { s -> Bool in
            guard !s.mediaRevoked else { return false }
            s.mediaRevoked = true
            let enqueued = videoEnqueuedBytes.load(ordering: .relaxed)
            Self.raiseAtomicMaxLocked(enqueued, in: videoDrainedBytes)
            Self.raiseAtomicMaxLocked(enqueued, in: videoAckedBytes)
            return !s.closed
        }
        guard shouldSend else { return }
        let msg = HostXPCWire.makeMessage(.revokeMedia)
        xpc_dictionary_set_uint64(msg, "sid", sessionID)
        xpc_connection_send_message(connection, msg)
    }

    public func close(after last: Data, grace: TimeInterval) {
        let shouldSend = state.withLock { s -> Bool in
            guard !s.closed else { return false }
            return true
        }
        guard shouldSend else { return }
        let msg = HostXPCWire.makeMessage(.closeSession)
        xpc_dictionary_set_uint64(msg, "sid", sessionID)
        HostXPCWire.setData(msg, "last", last)
        xpc_dictionary_set_uint64(msg, "graceMS", UInt64(max(0, grace) * 1000.0))
        xpc_connection_send_message(connection, msg)
    }

    public func cancel() {
        let emit = state.withLock { s -> (shouldSend: Bool, notify: ((TransportState) -> Void)?) in
            let wasClosed = s.closed
            s.closed = true
            if s.lastFailReason.isEmpty { s.lastFailReason = "cancelled locally" }
            let canEmit = s.state == .connecting || s.state == .ready
            if canEmit { s.state = .cancelled }
            let cb: ((TransportState) -> Void)?
            if canEmit {
                if s.started {
                    cb = s.onState
                } else {
                    s.pendingStates.append(.cancelled)
                    cb = nil
                }
            } else {
                cb = nil
            }
            return (!wasClosed, cb)
        }
        if emit.shouldSend {
            let msg = HostXPCWire.makeMessage(.cancelSession)
            xpc_dictionary_set_uint64(msg, "sid", sessionID)
            xpc_connection_send_message(connection, msg)
        }
        emit.notify?(.cancelled)
    }

    // MARK: - Internal delivery from `XPCHostListener` (`xpcQueue`)

    func applyStats(_ stats: HostXPCWire.TransportStats) {
        if stats.maxDatagramSize > 0 {
            maxDatagramAtomic.store(stats.maxDatagramSize, ordering: .relaxed)
        }
        let vDrained = Int(min(UInt64(Int.max), stats.videoDrainedBytes))
        let vAcked = Int(min(UInt64(Int.max), stats.videoAckedBytes))
        canAbortVideoAtomic.store(stats.canAbortVideo, ordering: .relaxed)
        let dDrained = Int(min(UInt64(Int.max), stats.dgramDrainedBytes))
        state.withLock { s in
            Self.raiseAtomicMaxLocked(vDrained, in: videoDrainedBytes)
            Self.raiseAtomicMaxLocked(vAcked, in: videoAckedBytes)
            Self.raiseAtomicMaxLocked(dDrained, in: dgramDrainedBytes)
            s.transportRTT = stats.hasRTT ? (stats.rttSmoothedUS, stats.rttMinUS) : nil
        }
    }

    func deliverState(_ next: TransportState, failReason: String, peerClosedCleanly: Bool, maxDatagramSize: Int) {
        if maxDatagramSize > 0 {
            maxDatagramAtomic.store(maxDatagramSize, ordering: .relaxed)
        }
        let cb: ((TransportState) -> Void)? = state.withLock { s in
            if !failReason.isEmpty { s.lastFailReason = failReason }
            if peerClosedCleanly { s.peerClosedCleanly = true }
            let allowed: Bool
            switch (s.state, next) {
            case (.connecting, .ready), (.connecting, .failed), (.connecting, .cancelled),
                 (.ready, .failed), (.ready, .cancelled):
                allowed = true
            default:
                allowed = false
            }
            guard allowed else { return nil }
            s.state = next
            if next == .failed || next == .cancelled {
                s.closed = true
            }
            if s.started {
                return s.onState
            }
            s.pendingStates.append(next)
            return nil
        }
        cb?(next)
    }

    func deliverValidatedControl(_ message: ControlMessage) {
        let cb: ((ControlMessage) -> Void)? = state.withLock { s in
            guard !s.closed else { return nil }
            if s.started {
                return s.onValidatedControl
            }
            s.pendingControls.append(message)
            return nil
        }
        cb?(message)
    }

    func deliverControlMalformed() {
        let cb: (() -> Void)? = state.withLock { s in
            guard !s.closed else { return nil }
            if s.started {
                return s.onControlMalformed
            }
            s.pendingMalformed = true
            return nil
        }
        cb?()
    }

    func deliverVideoReset() {
        let cb: (() -> Void)? = state.withLock { s in
            guard !s.closed else { return nil }
            if s.started {
                return s.onVideoReset
            }
            s.pendingVideoReset = true
            return nil
        }
        cb?()
    }
}

/// App-side `HostSessionListener` that drives the sandboxed `HostNetworkService`
/// over C `libxpc` (§13, #35).
///
/// The privileged Host app holds `SecIdentity` and authoritative `AuthorizedViewers`,
/// answering TLS 1.3 server `CertificateVerify` signing requests (32-byte transcript
/// hashes only) and pre-auth `glassact-signin` requests over XPC while all QUIC/UDP
/// sockets and untrusted wire parsing run inside the sandboxed XPC service.
///
/// If the XPC service crashes (`XPC_ERROR_CONNECTION_INTERRUPTED`), `XPCHostListener`
/// fails the active session cleanly so `HostShareServer` restores displays/lock state,
/// then automatically restarts the listener in a fresh XPC service process (with a
/// bounded crash-loop guard).
public final class XPCHostListener: HostSessionListener, @unchecked Sendable {
    public typealias SignInHandler = @Sendable (
        _ request: SignInRequest,
        _ peer: QUICTransport.PeerCertificate,
        _ address: String,
        _ reply: @escaping @Sendable (_ response: SignInResponse, _ approvedFingerprint: String?) -> Void
    ) -> Void

    private enum ConnectionTarget {
        case serviceName(String)
        case endpoint(xpc_endpoint_t, reconnect: (@Sendable () -> xpc_endpoint_t?)?)
    }

    private struct Callbacks {
        var onSessionTransport: (any HostSessionTransport) -> Void = { _ in }
        var onReady: () -> Void = {}
        var onFailed: (String) -> Void = { _ in }
        var onServiceRestarted: () -> Void = {}
    }

    private let target: ConnectionTarget
    private let requestedPort: UInt16
    private let identity: SecIdentity
    private let certificateDER: Data
    private let requireClientAuth: Bool
    private let allowPostQuantum: Bool
    private let onUnapprovedPeer: (@Sendable (QUICTransport.PeerCertificate) -> Void)?
    private let signInHandler: SignInHandler?

    private let xpcQueue = DispatchQueue(label: "glassact.host.xpc.client", qos: .userInteractive)
    private let callbacks = Mutex(Callbacks())
    private let approvedFingerprints: Mutex<Set<String>>
    private let boundControlPort = Atomic<Int>(0)
    private let boundDatagramPort = Atomic<Int>(0)

    // Confined to `xpcQueue`.
    private var connection: xpc_connection_t?
    private var started = false
    private var cancelled = false
    private var readyReported = false
    private var sessions: [UInt64: XPCHostTransport] = [:]
    private var activeSessionID: UInt64 = 0
    private var recentRestartTimestamps: [UInt64] = []

    /// Crash-loop guard: at most 5 automatic service restarts within 10 seconds.
    static let maxRestartsInWindow = 5
    static let restartWindowUS: UInt64 = 10_000_000

    /// Connects to a bundled macOS XPC service (in `Contents/XPCServices/`).
    public init(
        serviceName: String,
        port: UInt16,
        identity: SecIdentity,
        approvedFingerprints: Set<String> = [],
        requireClientAuth: Bool = true,
        allowPostQuantum: Bool = true,
        onUnapprovedPeer: (@Sendable (QUICTransport.PeerCertificate) -> Void)? = nil,
        signIn: SignInHandler? = nil
    ) throws {
        guard port < UInt16.max else { throw QUICError.invalidPort }
        let certDER = HostHandshakeSigner.certificateDER(of: identity)
        guard !certDER.isEmpty else { throw QUICError.identityImportFailed }
        self.target = .serviceName(serviceName)
        self.requestedPort = port
        self.identity = identity
        self.certificateDER = certDER
        self.requireClientAuth = requireClientAuth
        self.allowPostQuantum = allowPostQuantum
        self.approvedFingerprints = Mutex(Set(approvedFingerprints.map { QUICIdentity.normalize($0) }))
        self.onUnapprovedPeer = onUnapprovedPeer
        self.signInHandler = requireClientAuth ? signIn : nil
    }

    /// Connects to an anonymous `xpc_endpoint_t` (for `swift test` and benchmarks).
    public init(
        endpoint: xpc_endpoint_t,
        reconnectEndpoint: (@Sendable () -> xpc_endpoint_t?)? = nil,
        port: UInt16,
        identity: SecIdentity,
        approvedFingerprints: Set<String> = [],
        requireClientAuth: Bool = true,
        allowPostQuantum: Bool = true,
        onUnapprovedPeer: (@Sendable (QUICTransport.PeerCertificate) -> Void)? = nil,
        signIn: SignInHandler? = nil
    ) throws {
        guard port < UInt16.max else { throw QUICError.invalidPort }
        let certDER = HostHandshakeSigner.certificateDER(of: identity)
        guard !certDER.isEmpty else { throw QUICError.identityImportFailed }
        self.target = .endpoint(endpoint, reconnect: reconnectEndpoint)
        self.requestedPort = port
        self.identity = identity
        self.certificateDER = certDER
        self.requireClientAuth = requireClientAuth
        self.allowPostQuantum = allowPostQuantum
        self.approvedFingerprints = Mutex(Set(approvedFingerprints.map { QUICIdentity.normalize($0) }))
        self.onUnapprovedPeer = onUnapprovedPeer
        self.signInHandler = requireClientAuth ? signIn : nil
    }

    deinit {
        if let conn = connection {
            xpc_connection_cancel(conn)
        }
    }

    // MARK: - HostSessionListener

    public var onSessionTransport: (any HostSessionTransport) -> Void {
        get { callbacks.withLock { $0.onSessionTransport } }
        set { callbacks.withLock { $0.onSessionTransport = newValue } }
    }

    public var onReady: () -> Void {
        get { callbacks.withLock { $0.onReady } }
        set { callbacks.withLock { $0.onReady = newValue } }
    }

    public var onFailed: (String) -> Void {
        get { callbacks.withLock { $0.onFailed } }
        set { callbacks.withLock { $0.onFailed = newValue } }
    }

    /// Fired after the sandboxed XPC service crashed and was automatically restarted.
    public var onServiceRestarted: () -> Void {
        get { callbacks.withLock { $0.onServiceRestarted } }
        set { callbacks.withLock { $0.onServiceRestarted = newValue } }
    }

    public var port: UInt16? {
        let p = boundControlPort.load(ordering: .relaxed)
        return p == 0 ? nil : UInt16(p)
    }

    public var datagramPort: UInt16? {
        let p = boundDatagramPort.load(ordering: .relaxed)
        return p == 0 ? nil : UInt16(p)
    }

    /// Pushes an updated allowlist of approved viewer fingerprints to the sandboxed
    /// service (call whenever `AuthorizedViewers` changes).
    public func updateApprovedFingerprints(_ fingerprints: Set<String>) {
        let normalized = Set(fingerprints.map { QUICIdentity.normalize($0) }.filter { !$0.isEmpty })
        approvedFingerprints.withLock { $0 = normalized }
        xpcQueue.async { [weak self] in
            guard let self, !self.cancelled, let conn = self.connection else { return }
            let msg = HostXPCWire.makeMessage(.updateApproved)
            HostXPCWire.setData(msg, "approved", HostXPCWire.encodeFingerprints(normalized))
            xpc_connection_send_message(conn, msg)
        }
    }

    public func start() {
        xpcQueue.async { [self] in
            guard !started, !cancelled else { return }
            started = true
            let conn = makeInitialConnectionLocked()
            attachAndSendStartLocked(conn, isRestart: false)
        }
    }

    public func resetSession() {
        xpcQueue.async { [self] in
            guard !cancelled else { return }
            if let active = sessions.removeValue(forKey: activeSessionID) {
                activeSessionID = 0
                active.cancel()
            }
            if let conn = connection {
                let msg = HostXPCWire.makeMessage(.resetSession)
                xpc_dictionary_set_uint64(msg, "sid", 0)
                xpc_connection_send_message(conn, msg)
            }
        }
    }

    public func cancel() {
        xpcQueue.async { [self] in
            guard !cancelled else { return }
            cancelled = true
            boundControlPort.store(0, ordering: .relaxed)
            boundDatagramPort.store(0, ordering: .relaxed)
            failAllSessionsLocked(reason: "listener cancelled")
            if let conn = connection {
                let stop = HostXPCWire.makeMessage(.stopListener)
                xpc_connection_send_message(conn, stop)
                xpc_connection_cancel(conn)
                connection = nil
            }
        }
    }

    // MARK: - Connection setup & recovery (`xpcQueue`)

    private func makeInitialConnectionLocked() -> xpc_connection_t {
        switch target {
        case let .serviceName(name):
            return name.withCString { xpc_connection_create($0, xpcQueue) }
        case let .endpoint(endpoint, _):
            let conn = xpc_connection_create_from_endpoint(endpoint)
            xpc_connection_set_target_queue(conn, xpcQueue)
            return conn
        }
    }

    private func attachAndSendStartLocked(_ conn: xpc_connection_t, isRestart: Bool) {
        let connBox = XPCBox(conn)
        connection = conn
        xpc_connection_set_event_handler(conn) { [weak self] event in
            self?.handleEventLocked(conn: connBox.raw, event: event)
        }
        xpc_connection_resume(conn)
        sendStartListenerLocked(conn, isRestart: isRestart)
    }

    private func sendStartListenerLocked(_ conn: xpc_connection_t, isRestart: Bool) {
        let connBox = XPCBox(conn)
        let msg = HostXPCWire.makeMessage(.startListener)
        xpc_dictionary_set_uint64(msg, "port", UInt64(requestedPort))
        HostXPCWire.setData(msg, "certDER", certificateDER)
        let approved = approvedFingerprints.withLock { $0 }
        HostXPCWire.setData(msg, "approved", HostXPCWire.encodeFingerprints(approved))
        xpc_dictionary_set_bool(msg, "requireAuth", requireClientAuth)
        xpc_dictionary_set_bool(msg, "hasSignIn", signInHandler != nil)
        xpc_dictionary_set_bool(msg, "allowPQ", allowPostQuantum)

        xpc_connection_send_message_with_reply(conn, msg, xpcQueue) { [weak self] reply in
            guard let self, !self.cancelled, self.connection === connBox.raw else { return }
            guard xpc_get_type(reply) == XPC_TYPE_DICTIONARY else {
                // Connection interrupted/invalidated before reply; error handler drives recovery.
                return
            }
            let ok = xpc_dictionary_get_bool(reply, "ok")
            if ok {
                let p = Int(min(UInt64(UInt16.max), xpc_dictionary_get_uint64(reply, "port")))
                let dp = Int(min(UInt64(UInt16.max), xpc_dictionary_get_uint64(reply, "dgramPort")))
                self.boundControlPort.store(p, ordering: .relaxed)
                self.boundDatagramPort.store(dp, ordering: .relaxed)
                if isRestart {
                    let cb = self.callbacks.withLock { $0.onServiceRestarted }
                    cb()
                } else if !self.readyReported {
                    self.readyReported = true
                    let cb = self.callbacks.withLock { $0.onReady }
                    cb()
                }
            } else {
                let err = HostXPCWire.getString(reply, "err") ?? "network service failed to start"
                let cb = self.callbacks.withLock { $0.onFailed }
                cb(err)
            }
        }
    }

    private func handleEventLocked(conn: xpc_connection_t, event: xpc_object_t) {
        guard connection === conn, !cancelled else { return }
        let kind = xpc_get_type(event)
        if kind == XPC_TYPE_ERROR {
            handleConnectionErrorLocked(conn: conn, error: event)
            return
        }
        guard kind == XPC_TYPE_DICTIONARY, let op = HostXPCWire.op(of: event) else { return }

        switch op {
        case .signHandshake:
            handleSignHandshakeLocked(conn: conn, msg: event)
        case .signInRequest:
            handleSignInRequestLocked(conn: conn, msg: event)
        case .unapprovedPeer:
            if let fp = HostXPCWire.getString(event, "fp"), !fp.isEmpty,
               let cn = HostXPCWire.getString(event, "cn") {
                onUnapprovedPeer?(QUICTransport.PeerCertificate(fingerprint: fp, commonName: cn))
            }
        case .sessionAdopted:
            handleSessionAdoptedLocked(conn: conn, msg: event)
        case .sessionState:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            guard let transport = sessions[sid],
                  let next = HostXPCWire.decodeState(xpc_dictionary_get_uint64(event, "st")) else { return }
            let err = HostXPCWire.getString(event, "err") ?? ""
            let clean = xpc_dictionary_get_bool(event, "clean")
            let maxDgram = Int(min(UInt64(65535), xpc_dictionary_get_uint64(event, "maxDgram")))
            if next == .failed || next == .cancelled {
                sessions.removeValue(forKey: sid)
                if activeSessionID == sid { activeSessionID = 0 }
            }
            transport.deliverState(next, failReason: err, peerClosedCleanly: clean, maxDatagramSize: maxDgram)
        case .inboundControl:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            guard let transport = sessions[sid] else { return }
            if let stats = HostXPCWire.readStats(from: event) {
                transport.applyStats(stats)
            }
            if let message = HostXPCWire.decodeInboundControl(from: event) {
                transport.deliverValidatedControl(message)
            }
        case .controlMalformed:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            sessions[sid]?.deliverControlMalformed()
        case .videoReset:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            sessions[sid]?.deliverVideoReset()
        case .transportStats:
            let sid = xpc_dictionary_get_uint64(event, "sid")
            if let transport = sessions[sid], let stats = HostXPCWire.readStats(from: event) {
                transport.applyStats(stats)
            }
        case .listenerFailed:
            let err = HostXPCWire.getString(event, "err") ?? "network service listener failed"
            let cb = callbacks.withLock { $0.onFailed }
            cb(err)
        case .startListener, .updateApproved, .resetSession, .stopListener, .startSession,
             .sendControl, .sendDatagrams, .sendAudio, .sendVideo, .abortVideo, .setPaceRate, .revokeMedia,
             .closeSession, .cancelSession:
            break // App → Service ops
        }
    }

    /// Domain-separated TLS 1.3 signing oracle: accepts ONLY a 32-byte SHA-256
    /// transcript hash and prepends the fixed RFC 8446 server `CertificateVerify`
    /// context before signing with `identity`.
    private func handleSignHandshakeLocked(conn: xpc_connection_t, msg: xpc_object_t) {
        guard let reply = xpc_dictionary_create_reply(msg) else { return }
        if let hash = HostXPCWire.getData(msg, "hash"),
           hash.count == HostHandshakeSigner.transcriptHashLength,
           let sig = HostHandshakeSigner.signServerTranscriptHash(hash, identity: identity) {
            HostXPCWire.setData(reply, "sig", sig)
        }
        xpc_connection_send_message(conn, reply)
    }

    private func handleSignInRequestLocked(conn: xpc_connection_t, msg: xpc_object_t) {
        guard let reply = xpc_dictionary_create_reply(msg) else { return }
        guard let handler = signInHandler,
              let decoded = HostXPCWire.decodeSignInRequest(from: msg) else {
            HostXPCWire.writeSignInReply(SignInResponse(.closed), approvedFingerprint: nil, to: reply)
            xpc_connection_send_message(conn, reply)
            return
        }
        let replyBox = XPCBox(reply)
        let connBox = XPCBox(conn)
        handler(decoded.request, decoded.peer, decoded.address) { [weak self] response, approvedFP in
            if let approvedFP {
                let norm = QUICIdentity.normalize(approvedFP)
                if !norm.isEmpty {
                    self?.approvedFingerprints.withLock { _ = $0.insert(norm) }
                }
            }
            HostXPCWire.writeSignInReply(response, approvedFingerprint: approvedFP, to: replyBox.raw)
            xpc_connection_send_message(connBox.raw, replyBox.raw)
        }
    }

    private func handleSessionAdoptedLocked(conn: xpc_connection_t, msg: xpc_object_t) {
        let sid = xpc_dictionary_get_uint64(msg, "sid")
        guard sid != 0 else { return }
        let fp = HostXPCWire.getString(msg, "fp")
        let cn = HostXPCWire.getString(msg, "cn") ?? ""
        let peerCert = fp.flatMap { $0.isEmpty ? nil : QUICTransport.PeerCertificate(fingerprint: $0, commonName: cn) }
        let addr = HostXPCWire.getString(msg, "addr") ?? ""
        let maxDgram = Int(min(UInt64(65535), xpc_dictionary_get_uint64(msg, "maxDgram")))

        if let prev = sessions.removeValue(forKey: activeSessionID), prev.sessionID != sid {
            prev.deliverState(.failed, failReason: "superseded by new viewer", peerClosedCleanly: false, maxDatagramSize: prev.maxDatagramSize)
        }

        let transport = XPCHostTransport(
            sessionID: sid,
            connection: conn,
            peerCertificate: peerCert,
            remoteAddress: addr,
            maxDatagramSize: maxDgram
        )
        sessions[sid] = transport
        activeSessionID = sid
        let cb = callbacks.withLock { $0.onSessionTransport }
        cb(transport)
    }

    private func handleConnectionErrorLocked(conn: xpc_connection_t, error: xpc_object_t) {
        failAllSessionsLocked(reason: "network service interrupted")
        boundControlPort.store(0, ordering: .relaxed)
        boundDatagramPort.store(0, ordering: .relaxed)

        let isInterrupted = xpc_equal(error, XPC_ERROR_CONNECTION_INTERRUPTED)
        let now = MonotonicClock.nowUS
        recentRestartTimestamps.removeAll { now &- $0 > Self.restartWindowUS }

        switch target {
        case .serviceName:
            guard isInterrupted, recentRestartTimestamps.count < Self.maxRestartsInWindow else {
                let cb = callbacks.withLock { $0.onFailed }
                cb(isInterrupted ? "network service crashed repeatedly" : "network service connection invalidated")
                return
            }
            recentRestartTimestamps.append(now)
            // Named XPC services are automatically respawned by launchd on the next message.
            sendStartListenerLocked(conn, isRestart: true)

        case let .endpoint(_, reconnect):
            guard let reconnect,
                  recentRestartTimestamps.count < Self.maxRestartsInWindow,
                  let nextEndpoint = reconnect() else {
                let cb = callbacks.withLock { $0.onFailed }
                cb("network service connection lost")
                return
            }
            recentRestartTimestamps.append(now)
            xpc_connection_cancel(conn)
            let nextConn = xpc_connection_create_from_endpoint(nextEndpoint)
            xpc_connection_set_target_queue(nextConn, xpcQueue)
            attachAndSendStartLocked(nextConn, isRestart: true)
        }
    }

    private func failAllSessionsLocked(reason: String) {
        let all = Array(sessions.values)
        sessions.removeAll()
        activeSessionID = 0
        for transport in all {
            transport.deliverState(.failed, failReason: reason, peerClosedCleanly: false, maxDatagramSize: transport.maxDatagramSize)
        }
    }
}
#endif
