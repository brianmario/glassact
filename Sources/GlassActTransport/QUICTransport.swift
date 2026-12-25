import CryptoKit
public import Foundation
import GlassActQUICC
import GlassActSync
public import GlassActWire
public import Security

// ## Deviations
//
// Glass Act runs its own sans-IO QUIC v1 + TLS 1.3 transport (`rust/quic`,
// linked via `GlassActQUICC` / `libglassact_rust.a`) over POSIX UDP sockets,
// keeping asymmetric crypto (`X25519MLKEM768` hybrid post-quantum key exchange
// on macOS 26+ / iPadOS 26+, classical P-256 ECDH fallback, and P-256 ECDSA)
// on Apple CryptoKit + Security.framework (so Secure Enclave and keychain
// identities stay native).
//
// Negotiation is additive (DESIGN §12):
//   - New peers negotiate ALPN `glassact-2` on `port`: **one QUIC connection**
//     carrying control (stream 1, priority Control), video (stream 5+, priority
//     Normal, 0x56 'V' preamble), and RFC 9221 datagrams together, with
//     `DeliveryRate` congestion control and control-stream cwnd reservation.
//   - Legacy peers (older releases on Apple `Network.framework`) negotiate ALPN
//     `glassact`: two QUIC tunnels (`port` for control + video streams,
//     `port + 1` for datagrams), paired by host address or mutual-TLS viewer key.
//   - Sign-in (`glassact-signin`, §3.9) rides the same `port` on its own short
//     connection; `SignInClient` continues to interoperate directly with it.
//
// The *video stream* (§3.7) is a host-opened bidirectional stream prefixed with
// `0x56` ('V') before its first TLV (bidirectional so older Apple
// `NWConnectionGroup` viewers, which advertise 0 unidirectional streams, accept
// it too). Control speaks HELLO (TLV 0x01) first, so the first byte demuxes.

public enum QUICError: Error {
    case identityImportFailed
    /// A file identity (`QUICIdentity.loadOrCreate`) needs macOS 15: before
    /// it, importing the PKCS#12 would add the key to the login keychain
    /// (no memory-only import). Team-signed apps use the keychain identity.
    case fileIdentityNeedsMacOS15
    case invalidPort
    case invalidFingerprint
}

/// Monotonic wall-clock microseconds for real-transport wiring (engines take
/// injected time; the trace rig injects virtual time instead).
public enum MonotonicClock {
    @inline(__always)
    public static var nowUS: UInt64 {
        DispatchTime.now().uptimeNanoseconds / 1_000
    }
}

private let quicDebugEnabled = ProcessInfo.processInfo.environment["GLASSACT_QUIC_DEBUG"] != nil

func quicDebug(_ message: @autoclosure () -> String) {
    if quicDebugEnabled {
        FileHandle.standardError.write(Data(("[quic] " + message() + "\n").utf8))
    }
}

/// §6 — QUIC v1 transport backed by `rust/quic` (`GlassActQUICC`).
///
/// Threading: all callbacks (`onControl`/`onDatagram`/`onVideo`/`onState`) fire
/// on the `queue` passed at construction — the app hops to engine queues from
/// there. Obtain via `QUICServer` (host) or `connect` (viewer), set callbacks,
/// then call `start()`.
public final class QUICTransport: GlassActTransport, @unchecked Sendable {
    /// One-connection ALPN: control + video streams + RFC 9221 datagrams on `port`.
    static let oneConnALPN = "glassact-2"
    /// Legacy two-tunnel ALPN (interop with released Apple Network.framework peers).
    static let alpn = "glassact"
    /// §3.9 — the sign-in connection's ALPN (same port as the session port).
    static let signInALPN = "glassact-signin"
    static let requestedDatagramFrameSize = 1400

    enum Role { case host, viewer }

    static let videoPreamble: UInt8 = 0x56 // 'V'

    public var onControl: (Data) -> Void = { _ in }
    public var onDatagram: (Data) -> Void = { _ in }
    public var onVideo: (Data) -> Void = { _ in }
    public var onState: (TransportState) -> Void = { _ in }
    /// The video stream was lost or replaced mid-session (either side). Any
    /// partially received video TLV is garbage and in-flight video/keyframes
    /// are gone: the viewer resets its video deframer, the host dissolves its
    /// region (fresh START + sync frame on re-formation). Fires on `queue`.
    public var onVideoReset: () -> Void = {}

    /// Lifecycle contract: `onState(.ready)` at most once, then exactly one
    /// terminal `.failed`/`.cancelled` — whether the peer, the network, the
    /// establishment deadline, or a local `cancel()` ended it. After the
    /// terminal state every callback is released (breaking owner → transport
    /// → closure → owner cycles) and nothing fires again.
    static let establishTimeoutS = 10.0
    /// QUIC idle timeout with keepalives every `keepAliveS`: a dead peer, a
    /// dead path, or a half-open legacy session fails within ~idleTimeout
    /// instead of lingering.
    public static let idleTimeoutMS = 30_000
    static let keepAliveS = 5

    /// Effective QUIC datagram payload size, updated from the peer's negotiated
    /// transport parameters once ready; conservative until then.
    public var maxDatagramSize: Int {
        maxDatagramSizeAtomic.load(ordering: .relaxed)
    }
    private let maxDatagramSizeAtomic = Atomic<Int>(1200)

    private let role: Role
    private let queue: DispatchQueue
    private var started = false
    private var finished = false
    /// `close(after:)` ended the control stream: nothing more goes on it.
    private var closing = false

    // Primary QUIC connection (`glassact-2` carries everything; legacy `glassact` carries control + video).
    private var controlConn: RustQUICConnection?
    private var controlSocket: UDPSocket? // viewer-owned; server owns its listener socket
    private var controlCleanup: (@Sendable () -> Void)?
    private var controlConnConfirmed = false
    private var controlStreamID: UInt64?
    private var controlReady = false
    private var pendingControl: [Data] = []
    private var ignoredStreams: Set<UInt64> = []
    private(set) var oneConnection = false

    /// Negotiated ALPN once established (`queue` only; internal for tests).
    var negotiatedALPN: String? { controlConn?.negotiatedALPN }
    /// Negotiated TLS 1.3 key-exchange NamedGroup once established (`queue` only; internal for tests).
    var negotiatedKeyExchangeGroup: UInt16 { controlConn?.negotiatedGroup ?? 0 }

    // Path RTT updated on every ACK from `rust/quic`'s RFC 9002 recovery estimator.
    private let rttSmoothedUS = Atomic<UInt64>(0)
    private let rttMinUS = Atomic<UInt64>(0)

    // Video stream (§3.7): opened lazily by the host on first sendVideo; the
    // viewer adopts the inbound stream whose first byte is the preamble.
    private var videoStreamID: UInt64?
    /// `queue` only: set by `revokeMedia()` during local disconnect/revocation
    /// grace so no further video or datagrams leave while a final control
    /// close notice drains.
    private var mediaRevoked = false
    private let pendingAudio = DispatchSemaphore(value: 8)
    private let pendingVideoBytesAtomic = Atomic<Int>(0)
    private let streamUnsentVideoAtomic = Atomic<Int>(0)
    private let streamUnackedVideoAtomic = Atomic<Int>(0)
    private let canAbortVideoAtomic = Atomic<Bool>(true)

    // Legacy datagram tunnel (`glassact` fallback only; nil when `oneConnection == true`).
    private var datagramConn: RustQUICConnection?
    private var datagramSocket: UDPSocket?
    private var datagramCleanup: (@Sendable () -> Void)?
    private var datagramReady = false

    // Sender-side datagram pacing ring (32,768 slots; overflow drops oldest per INV-5).
    static let maxQueuedDatagrams = 32_768
    private var datagramRing = [Data?](repeating: nil, count: QUICTransport.maxQueuedDatagrams)
    private var datagramRingHead = 0
    private var datagramRingCount = 0
    private let pendingDatagramBytesAtomic = Atomic<Int>(0)
    private let queuedDatagramBytesAtomic = Atomic<Int>(0)
    private let nativeQueuedDatagramBytesAtomic = Atomic<Int>(0)
    private var dgramProcessedBytes = 0
    private let dgramDrainedBytesAtomic = Atomic<Int>(0)
    private var videoProcessedBytes = 0
    private let videoDrainedBytesAtomic = Atomic<Int>(0)
    private let videoAckedBytesAtomic = Atomic<Int>(0)

    public var queuedDatagramBytes: Int {
        max(0, pendingDatagramBytesAtomic.load(ordering: .relaxed)
            + queuedDatagramBytesAtomic.load(ordering: .relaxed)
            + nativeQueuedDatagramBytesAtomic.load(ordering: .relaxed))
    }

    /// Monotonic count of video bytes accepted and drained onto the wire (or discarded on close/revoke/abort).
    var videoDrainedBytes: Int { videoDrainedBytesAtomic.load(ordering: .relaxed) }
    /// Monotonic count of video bytes acknowledged by the peer (or discarded on close/revoke/abort).
    var videoAckedBytes: Int { videoAckedBytesAtomic.load(ordering: .relaxed) }
    /// Monotonic count of datagram bytes sent onto the wire (or discarded on overflow/close/revoke).
    var datagramDrainedBytes: Int { dgramDrainedBytesAtomic.load(ordering: .relaxed) }

    /// Internal hook for `HostNetworkService` (#35): fired on `queue` whenever
    /// outbound backlog or RTT updates after sending/flushing. Zero cost when nil.
    var onStatsActivity: (() -> Void)?
    /// Bounded `dg_out` congestion-window hold (`30 ms`, well under the Viewer's `250 ms`
    /// `reasm_expired` deadline) so an already-admitted multi-fragment tile datagram is not
    /// killed immediately if a concurrent stream frame briefly consumes `cwnd` ahead of `flush()`.
    static let datagramCwndHoldUS: UInt64 = 30_000
    /// Rate-proportional instant token-bucket ceiling (`5 ms` of `rate`, clamped to
    /// `[4.8 KB, 256 KiB]`): preserves the full `250–256 KiB` LAN burst at `50 MB/s` while
    /// capping `16–32 Mbps` WAN micro-bursts to `~8–16` UDP packets so Tailscale `utun` and
    /// ISP uplinks never tail-drop multi-datagram VP8L tile fragments.
    static func effectiveBurstBytes(forRate rate: Int) -> Int {
        max(4 * 1200, min(DatagramPacing.burstBytes, max(250_000, rate) / 200))
    }

    private var paceTokens = DatagramPacing.burstBytes
    private let paceRateAtomic = Atomic<Int>(DatagramPacing.bytesPerSecond)
    public var pacesDatagrams: Bool { true }
    public func setDatagramPaceRate(bytesPerSecond: Int) {
        paceRateAtomic.store(max(250_000, bytesPerSecond), ordering: .relaxed)
    }
    private var paceRefillNS: UInt64 = 0
    private var paceTimer: (any DispatchSourceTimer)?
    private var paceTimerArmed = false
    /// Datagrams dropped by the pacing queue (overflow). `queue` only.
    public private(set) var pacingDroppedDatagrams = 0
    /// Datagrams dropped inside the native QUIC connection (`dg_out` / `audio_out` expiry or overflow). `queue` only.
    package var nativeDatagramsDroppedSend: UInt64 { activeDatagramConn?.datagramsDroppedSend ?? 0 }

    private var announcedReady = false
    /// Server pairing: remote host string of the control connection (host role).
    var remoteHostString: String = ""
    /// Host side: viewer SPKI key ID from the control connection, for legacy two-tunnel pairing.
    var pairingKey: String?
    /// Host side: the viewer's address as dialed from ("100.64.0.7", "fe80::…").
    public var remoteAddress: String { remoteHostString }

    /// Server bookkeeping hook (internal): fires once, after the terminal state.
    var onTeardown: ((QUICTransport) -> Void)?
    /// `queue` only.
    var isEstablished: Bool { announcedReady }
    /// `queue` only.
    var isFinished: Bool { finished }
    /// Why the session ended — set at the fail site, for the app's log.
    public private(set) var lastFailReason = ""
    /// The peer ended the session on purpose: it closed the control stream
    /// cleanly (Disconnect, or quitting), rather than the connection failing
    /// or timing out.
    public private(set) var peerClosedCleanly = false

    // Viewer dial target & live 1-RTT path migration state (`queue` only)
    private struct PendingMigration {
        let oldSocket: UDPSocket
        let oldPeerAddress: UDPAddress
        let newSocket: UDPSocket
        let targetHost: String
        let targetPort: UInt16
        let boundInterfaceIndex: UInt32
        let completion: @Sendable (Bool) -> Void
        let rollbackWork: DispatchWorkItem
    }

    static let migrationVerifyTimeoutS = 0.6
    static let retiringSocketDrainS = 1.5

    private var dialHost: String = ""
    private var dialControlPort: UInt16 = 0
    private var dialDatagramPort: UInt16 = 0
    private var dialBoundInterfaceIndex: UInt32 = 0
    private var pendingMigration: PendingMigration?
    private var retiringSockets: [UDPSocket] = []
    /// Tests: dial the legacy datagram tunnel at another address than the control
    /// tunnel (`dialHost`), forcing legacy two-tunnel ALPN `"glassact"`.
    var dialDatagramHost: String?
    /// Tests: force legacy two-tunnel ALPN `"glassact"` even when the peer supports `"glassact-2"`.
    var forceLegacyTwoTunnel = false
    /// Tests: disable hybrid post-quantum `X25519MLKEM768` to exercise classical `secp256r1` fallback.
    var allowPostQuantum = true
    private var pinnedFingerprint: String = ""
    private var clientIdentity: SecIdentity?
    private let observedHost = ObservedFingerprint()

    /// The certificate fingerprint the host actually presented on this dial
    /// (nil until its TLS handshake got that far).
    public var observedHostFingerprint: String? { observedHost.value.withLock { $0 } }

    private final class ObservedFingerprint: Sendable {
        let value = Mutex<String?>(nil)
    }

    /// Host side: the certificate the viewer presented on the control
    /// connection (mutual TLS) — its SHA-256 SPKI fingerprint and subject CN.
    public var peerCertificate: PeerCertificate? { peer.withLock { $0 } }
    private let peer = Mutex<PeerCertificate?>(nil)

    public struct PeerCertificate: Sendable, Equatable {
        public let fingerprint: String
        public let commonName: String
        public init(fingerprint: String, commonName: String) {
            self.fingerprint = fingerprint
            self.commonName = commonName
        }
        /// Headless Glass Act agents present this common name.
        public var isAgent: Bool { commonName == "glassact-agent" }
    }

    // MARK: - Construction

    /// Viewer side: dial `host:port` offering `glassact-2` (one connection) with
    /// automatic fallback to legacy `glassact` + `datagramPort` (`port + 1`),
    /// pinning the host's certificate fingerprint and optionally binding to a
    /// physical NIC index (`IP_BOUND_IF` / `IPV6_BOUND_IF`). Set callbacks, then `start()`.
    public static func connect(
        host: String, port: UInt16, fingerprint: String,
        datagramPort: UInt16? = nil, identity: SecIdentity? = nil,
        boundInterfaceIndex: UInt32 = 0,
        queue: DispatchQueue = DispatchQueue(label: "glassact.quic.client")
    ) -> QUICTransport {
        let transport = QUICTransport(role: .viewer, queue: queue)
        transport.clientIdentity = identity
        transport.dialHost = host
        transport.dialControlPort = port
        transport.dialDatagramPort = datagramPort ?? port &+ 1
        transport.dialBoundInterfaceIndex = boundInterfaceIndex
        transport.pinnedFingerprint = QUICIdentity.normalize(fingerprint)
        return transport
    }

    init(role: Role, queue: DispatchQueue) {
        self.role = role
        self.queue = queue
    }

    /// Host side (called by QUICServer): adopt the established control connection.
    func attachControl(_ conn: RustQUICConnection, oneConnection: Bool, cleanup: @escaping @Sendable () -> Void) {
        self.controlConn = conn
        self.oneConnection = oneConnection
        self.controlCleanup = cleanup
        // Populate peerCertificate immediately so callers reading it right
        // after `onTransport` (e.g., warm-capture engine creation before
        // `start()`) never observe a transient nil.
        self.peer.withLock { $0 = conn.peerCertificate }
    }

    /// Host side (server, `queue`): an establishing legacy session hands its
    /// datagram tunnel to a newer dial replacing it from the same host.
    func takeDatagramForHandoff() -> (RustQUICConnection, @Sendable () -> Void)? {
        guard !announcedReady, !oneConnection, let conn = datagramConn, let cleanup = datagramCleanup else {
            return nil
        }
        datagramConn = nil
        datagramCleanup = nil
        datagramReady = false
        conn.onClosed = nil
        conn.onDatagram = nil
        conn.onAfterStep = nil
        return (conn, cleanup)
    }

    /// Host side (called by QUICServer): adopt an established legacy datagram tunnel.
    func attachDatagram(_ conn: RustQUICConnection, cleanup: @escaping @Sendable () -> Void) {
        queue.async { [self] in
            guard !finished, !oneConnection else {
                conn.closeAndFlush(app: true, error: 0)
                conn.invalidate()
                cleanup()
                return
            }
            if let existing = datagramConn {
                guard !announcedReady, existing !== conn else {
                    conn.closeAndFlush(app: true, error: 0)
                    conn.invalidate()
                    cleanup()
                    return
                }
                existing.onClosed = nil
                existing.closeAndFlush(app: true, error: 0)
                existing.invalidate()
                datagramCleanup?()
                datagramCleanup = nil
                datagramReady = false
            }
            datagramConn = conn
            datagramCleanup = cleanup
            if started {
                configureHostDatagram(conn)
            }
        }
    }

    public func start() {
        queue.async { [self] in
            guard !started else { return }
            started = true
            switch role {
            case .host:
                startHost()
            case .viewer:
                startViewer()
            }
            queue.asyncAfter(deadline: .now() + Self.establishTimeoutS) { [weak self] in
                guard let self, !self.finished, !self.announcedReady else { return }
                self.fail("not established within \(Int(Self.establishTimeoutS)) s")
            }
        }
    }

    /// Local teardown. Emits `.cancelled` exactly once (unless already ended).
    public func cancel() {
        queue.async { [self] in
            if lastFailReason.isEmpty { lastFailReason = "cancelled locally" }
            teardown(.cancelled)
        }
    }

    /// Graceful local end: `last` goes out as the control stream's final bytes,
    /// then the stream ends (FIN), giving the peer `grace` to hang up cleanly.
    public func close(after last: Data, grace: TimeInterval = 1) {
        queue.async { [self] in
            guard !finished, !closing else { return }
            guard controlReady, let ctlID = controlStreamID, let conn = controlConn else { return cancel() }
            closing = true
            if lastFailReason.isEmpty { lastFailReason = "closed locally" }
            if !last.isEmpty {
                conn.writeStream(ctlID, data: last)
            }
            conn.finishStream(ctlID)
            conn.flush()
            // Strong: the owner may drop this transport now; it lives out the grace.
            queue.asyncAfter(deadline: .now() + grace) { [self] in teardown(.cancelled) }
        }
    }

    /// Seamlessly migrates an established `glassact-2` Viewer session onto a verified direct-LAN
    /// UDP socket (`toHost:port`, optionally pinned to `boundInterfaceIndex` via `IP_BOUND_IF`).
    /// Keeps the prior socket draining in-flight packets for `retiringSocketDrainS` (`1.5 s`) and
    /// rolls back automatically without dropping the session if no authenticated packet returns
    /// on the new socket within `migrationVerifyTimeoutS` (`600 ms`).
    public func migratePath(
        toHost host: String,
        port: UInt16,
        boundInterfaceIndex: UInt32 = 0,
        completion: @escaping @Sendable (Bool) -> Void
    ) {
        queue.async { [self] in
            guard !finished, !closing, role == .viewer, announcedReady, oneConnection,
                  pendingMigration == nil,
                  controlConn != nil, controlSocket != nil else {
                completion(false)
                return
            }
            UDPAddress.resolve(
                host: host,
                port: port,
                boundInterfaceIndex: boundInterfaceIndex,
                queue: queue
            ) { [weak self] resolved in
                guard let self, !self.finished, !self.closing,
                      self.announcedReady, self.oneConnection,
                      self.pendingMigration == nil,
                      let conn = self.controlConn,
                      let oldSocket = self.controlSocket,
                      let newAddress = resolved else {
                    completion(false)
                    return
                }
                self.beginSocketMigration(
                    conn: conn,
                    oldSocket: oldSocket,
                    newAddress: newAddress,
                    targetHost: host,
                    targetPort: port,
                    boundInterfaceIndex: boundInterfaceIndex,
                    completion: completion
                )
            }
        }
    }

    private func beginSocketMigration(
        conn: RustQUICConnection,
        oldSocket: UDPSocket,
        newAddress: UDPAddress,
        targetHost: String,
        targetPort: UInt16,
        boundInterfaceIndex: UInt32,
        completion: @escaping @Sendable (Bool) -> Void
    ) {
        let newSocket: UDPSocket
        do {
            newSocket = try UDPSocket.dial(
                to: newAddress,
                boundInterfaceIndex: boundInterfaceIndex,
                queue: queue
            )
        } catch {
            quicDebug("viewer path migration socket failed: \(error)")
            completion(false)
            return
        }

        let oldPeerAddress = conn.peerAddress
        let rollback = DispatchWorkItem { [weak self, weak newSocket] in
            guard let self, let mig = self.pendingMigration, mig.newSocket === newSocket else { return }
            self.pendingMigration = nil
            quicDebug("viewer path migration timed out on \(mig.targetHost):\(mig.targetPort); rolling back")
            if !self.finished, let liveConn = self.controlConn {
                liveConn.rebindSocket(mig.oldSocket, peerAddress: mig.oldPeerAddress)
                self.controlSocket = mig.oldSocket
                liveConn.sendMTUPing()
                liveConn.flush()
            }
            mig.newSocket.cancel()
            mig.completion(false)
        }

        pendingMigration = PendingMigration(
            oldSocket: oldSocket,
            oldPeerAddress: oldPeerAddress,
            newSocket: newSocket,
            targetHost: targetHost,
            targetPort: targetPort,
            boundInterfaceIndex: boundInterfaceIndex,
            completion: completion,
            rollbackWork: rollback
        )

        newSocket.onClientPacket = { [weak self, weak conn, weak newSocket] ptr, count, nowUS in
            guard let conn else { return }
            let accepted = conn.receiveOnly(ptr, count: count, nowUS: nowUS)
            if accepted, let self, let newSocket, self.pendingMigration?.newSocket === newSocket {
                self.confirmSocketMigration()
            }
        }
        newSocket.onDrainComplete = { [weak conn] nowUS in
            conn?.finishReceiveBatch(nowUS: nowUS)
        }

        controlSocket = newSocket
        conn.rebindSocket(newSocket, peerAddress: newAddress)
        newSocket.start()
        conn.sendMTUPing()
        conn.flush()
        queue.asyncAfter(deadline: .now() + Self.migrationVerifyTimeoutS, execute: rollback)
    }

    private func confirmSocketMigration() {
        guard let mig = pendingMigration else { return }
        pendingMigration = nil
        mig.rollbackWork.cancel()
        dialHost = mig.targetHost
        dialControlPort = mig.targetPort
        dialBoundInterfaceIndex = mig.boundInterfaceIndex
        quicDebug("viewer path migration confirmed -> \(mig.targetHost):\(mig.targetPort) (ifindex=\(mig.boundInterfaceIndex))")

        let retiring = mig.oldSocket
        retiringSockets.append(retiring)
        queue.asyncAfter(deadline: .now() + Self.retiringSocketDrainS) { [weak self, weak retiring] in
            guard let self, let retiring else { return }
            if let idx = self.retiringSockets.firstIndex(where: { $0 === retiring }) {
                self.retiringSockets.remove(at: idx)
            }
            retiring.cancel()
        }
        mig.completion(true)
    }

    // MARK: - GlassActTransport

    public func sendControl(_ data: Data) {
        queue.async { [self] in
            guard !finished, !closing else { return }
            let redacted = data.first == 0x67
            if controlReady, let ctlID = controlStreamID, let conn = controlConn {
                conn.writeStream(ctlID, data: data)
                conn.flush()
                quicDebug(redacted ? "\(role) control send <redacted>" : "\(role) control send \(data.count) B")
            } else {
                pendingControl.append(data)
                quicDebug(redacted ? "\(role) control send <redacted> -> pending (stream not ready)"
                                   : "\(role) control send \(data.count) B -> pending (stream not ready)")
            }
        }
    }

    /// Bytes handed to the video stream but not yet sent onto the wire
    /// (queued before dispatch + unsent/retransmit bytes waiting on QUIC's
    /// congestion window). Excludes bytes already in flight awaiting peer ACK
    /// so `VideoRateController` does not mistake propagation BDP for backlog.
    public var videoBacklogBytes: Int {
        max(0, pendingVideoBytesAtomic.load(ordering: .relaxed)
            + streamUnsentVideoAtomic.load(ordering: .relaxed))
    }

    public var videoInFlightBytes: Int {
        max(0, pendingVideoBytesAtomic.load(ordering: .relaxed)
            + streamUnackedVideoAtomic.load(ordering: .relaxed))
    }

    public var tracksVideoInFlight: Bool { true }

    public var canAbortVideoStream: Bool {
        canAbortVideoAtomic.load(ordering: .relaxed)
    }

    public func abortVideoStream() {
        queue.async { [self] in
            guard !finished, !mediaRevoked, role == .host, let conn = controlConn else { return }
            if let vidID = videoStreamID {
                videoStreamID = nil
                streamUnsentVideoAtomic.store(0, ordering: .relaxed)
                streamUnackedVideoAtomic.store(0, ordering: .relaxed)
                conn.resetStream(vidID, error: 1)
                conn.flush()
            }
            videoDrainedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
            videoAckedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
            canAbortVideoAtomic.store(conn.videoAbortCredits > 0, ordering: .relaxed)
            onStatsActivity?()
        }
    }

    /// Stops accepting or pacing new media (datagrams and video), drops queued
    /// datagrams, and resets the video stream while leaving the control stream
    /// open so a final close notice can drain before `cancel()`.
    public func revokeMedia() {
        queue.async { [self] in
            guard !finished else { return }
            mediaRevoked = true
            activeDatagramConn?.discardAudio()
            activeDatagramConn?.discardDatagrams()
            for i in 0..<datagramRingCount {
                datagramRing[(datagramRingHead + i) % Self.maxQueuedDatagrams] = nil
            }
            datagramRingHead = 0
            datagramRingCount = 0
            queuedDatagramBytesAtomic.store(0, ordering: .relaxed)
            syncDatagramDrainState()
            paceTimer?.cancel()
            paceTimer = nil
            if role == .host, let conn = controlConn, let vidID = videoStreamID {
                videoStreamID = nil
                streamUnsentVideoAtomic.store(0, ordering: .relaxed)
                streamUnackedVideoAtomic.store(0, ordering: .relaxed)
                videoDrainedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
                videoAckedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
                conn.resetStream(vidID, error: 1)
                conn.flush()
            }
            onStatsActivity?()
        }
    }

    public func sendVideo(_ data: Data) {
        pendingVideoBytesAtomic.add(data.count, ordering: .relaxed)
        queue.async { [self] in
            videoProcessedBytes += data.count
            guard !finished, !mediaRevoked, role == .host, let conn = controlConn else {
                pendingVideoBytesAtomic.subtract(data.count, ordering: .relaxed)
                videoDrainedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
                videoAckedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
                onStatsActivity?()
                return
            }
            if videoStreamID == nil {
                // Bidirectional so older Apple NWConnectionGroup viewers (which advertise
                // 0 unidirectional streams) accept the stream too.
                guard let vidID = conn.openStream(bidi: true, controlPriority: false) else {
                    pendingVideoBytesAtomic.subtract(data.count, ordering: .relaxed)
                    videoDrainedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
                    videoAckedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
                    canAbortVideoAtomic.store(false, ordering: .relaxed)
                    quicDebug("host: video stream open failed")
                    onStatsActivity?()
                    return
                }
                videoStreamID = vidID
                canAbortVideoAtomic.store(conn.videoAbortCredits > 0, ordering: .relaxed)
                conn.writeStream(vidID, data: Data([Self.videoPreamble]))
            }
            if let vidID = videoStreamID {
                conn.writeStream(vidID, data: data)
                conn.flush()
                // Update unsent/unacked BEFORE clearing pending so a concurrent reader never
                // sees a transient zero dip when bytes remain queued or in flight.
                let unsent = Int(conn.streamUnsent(vidID))
                let unacked = Int(conn.streamUnacked(vidID))
                streamUnsentVideoAtomic.store(unsent, ordering: .relaxed)
                streamUnackedVideoAtomic.store(unacked, ordering: .relaxed)
                let drained = max(videoDrainedBytesAtomic.load(ordering: .relaxed), max(0, videoProcessedBytes - unsent))
                let acked = max(videoAckedBytesAtomic.load(ordering: .relaxed), max(0, videoProcessedBytes - unacked))
                videoDrainedBytesAtomic.store(drained, ordering: .relaxed)
                videoAckedBytesAtomic.store(acked, ordering: .relaxed)
                canAbortVideoAtomic.store(conn.videoAbortCredits > 0, ordering: .relaxed)
                pendingVideoBytesAtomic.subtract(data.count, ordering: .relaxed)
                onStatsActivity?()
            } else {
                pendingVideoBytesAtomic.subtract(data.count, ordering: .relaxed)
                videoDrainedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
                videoAckedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
                onStatsActivity?()
            }
        }
    }

    public var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? {
        let smoothed = rttSmoothedUS.load(ordering: .relaxed)
        guard smoothed > 0 else { return nil }
        return (smoothed, rttMinUS.load(ordering: .relaxed))
    }

    /// Tests only: reset the host's video stream as a mid-session stream failure would.
    func testKillVideoStream() {
        queue.async { [self] in
            guard !finished, let conn = controlConn, let vidID = videoStreamID else { return }
            videoStreamID = nil
            streamUnsentVideoAtomic.store(0, ordering: .relaxed)
            streamUnackedVideoAtomic.store(0, ordering: .relaxed)
            videoDrainedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
            videoAckedBytesAtomic.store(videoProcessedBytes, ordering: .relaxed)
            conn.resetStream(vidID, error: 1)
            conn.flush()
            onVideoReset()
        }
    }

    public func sendAudioDatagram(_ data: Data) {
        sendAudioDatagram(data, createdUS: MonotonicClock.nowUS)
    }

    /// Bypass the tile pacer and its backlog counters. The QUIC scheduler
    /// applies the congestion window and a 20 ms age limit, including IPC.
    func sendAudioDatagram(_ data: Data, createdUS: UInt64) {
        guard data.count <= AudioDatagram.maximumSize, pendingAudio.wait(timeout: .now()) == .success else { return }
        queue.async { [self] in
            defer { pendingAudio.signal() }
            let now = MonotonicClock.nowUS
            guard !finished, !mediaRevoked, role == .host, datagramReady, let conn = activeDatagramConn,
                  createdUS <= now, now - createdUS < 20_000,
                  conn.sendAudioDatagram(data, createdUS: createdUS) else { return }
            conn.flush(nowUS: now)
        }
    }

    public func sendDatagram(_ data: Data) {
        pendingDatagramBytesAtomic.add(data.count, ordering: .relaxed)
        queue.async { [self] in
            let dropped = enqueueDatagram(data)
            pendingDatagramBytesAtomic.subtract(data.count, ordering: .relaxed)
            if !pumpDatagrams() && dropped {
                onStatsActivity?()
            }
        }
    }

    /// One hop onto the transport queue for a whole batch; the pacer + QUIC
    /// congestion window release it without overflowing UDP receive buffers.
    public func sendDatagrams(_ batch: [Data]) {
        guard !batch.isEmpty else { return }
        var totalBytes = 0
        for data in batch { totalBytes += data.count }
        let batchBytes = totalBytes
        pendingDatagramBytesAtomic.add(batchBytes, ordering: .relaxed)
        queue.async { [self] in
            var dropped = false
            for data in batch {
                if enqueueDatagram(data) { dropped = true }
            }
            pendingDatagramBytesAtomic.subtract(batchBytes, ordering: .relaxed)
            if !pumpDatagrams() && dropped {
                onStatsActivity?()
            }
        }
    }

    /// `queue` only.
    private var activeDatagramConn: RustQUICConnection? {
        oneConnection ? controlConn : datagramConn
    }

    /// `queue` only. Reconciles native `dg_out` queued payload bytes with monotonic `dgramDrainedBytesAtomic`.
    private func syncDatagramDrainState() {
        let nativeQueued = (finished || mediaRevoked)
            ? 0
            : Int(activeDatagramConn?.queuedDatagramPayloadBytes ?? 0)
        nativeQueuedDatagramBytesAtomic.store(nativeQueued, ordering: .relaxed)
        let ringQueued = queuedDatagramBytesAtomic.load(ordering: .relaxed)
        let drained = max(
            dgramDrainedBytesAtomic.load(ordering: .relaxed),
            max(0, dgramProcessedBytes - (ringQueued + nativeQueued))
        )
        dgramDrainedBytesAtomic.store(drained, ordering: .relaxed)
    }

    /// `queue` only. Returns true if bytes were immediately counted as drained
    /// (dropped on closed/revoked/unready state or ring overflow).
    @discardableResult
    private func enqueueDatagram(_ data: Data) -> Bool {
        dgramProcessedBytes += data.count
        guard !finished, !mediaRevoked, datagramReady, activeDatagramConn != nil else {
            syncDatagramDrainState()
            return true
        }
        var droppedOldest = false
        if datagramRingCount == Self.maxQueuedDatagrams { // full: drop the oldest (INV-5)
            let dropped = datagramRing[datagramRingHead]!
            datagramRing[datagramRingHead] = nil
            datagramRingHead = (datagramRingHead + 1) % Self.maxQueuedDatagrams
            datagramRingCount -= 1
            queuedDatagramBytesAtomic.subtract(dropped.count, ordering: .relaxed)
            pacingDroppedDatagrams += 1
            droppedOldest = true
        }
        datagramRing[(datagramRingHead + datagramRingCount) % Self.maxQueuedDatagrams] = data
        datagramRingCount += 1
        queuedDatagramBytesAtomic.add(data.count, ordering: .relaxed)
        if droppedOldest { syncDatagramDrainState() }
        return droppedOldest
    }

    /// Releases queued datagrams as far as the token bucket and QUIC congestion
    /// window room (above the control-stream reserve) allow. `queue` only.
    /// Returns true if `onStatsActivity` was already triggered.
    @discardableResult
    private func pumpDatagrams() -> Bool {
        guard !finished, !mediaRevoked, datagramRingCount > 0, let dgConn = activeDatagramConn else { return false }
        let now = DispatchTime.now().uptimeNanoseconds
        let rate = paceRateAtomic.load(ordering: .relaxed)
        let burstCap = Self.effectiveBurstBytes(forRate: rate)
        if paceRefillNS != 0 {
            let elapsed = min(now &- paceRefillNS, 1_000_000_000)
            paceTokens = min(paceTokens + Int(elapsed) * rate / 1_000_000_000, burstCap)
        } else {
            paceTokens = min(paceTokens, burstCap)
        }
        paceRefillNS = now
        guard paceTokens > 0 else {
            armPaceTimer()
            return false
        }
        var sentAny = false
        let nowUS = now / 1_000
        while paceTokens > 0, datagramRingCount > 0 {
            let next = datagramRing[datagramRingHead]!
            let neededRoom = UInt64(next.count + 32)
            guard dgConn.datagramRoom >= neededRoom else { break }
            datagramRing[datagramRingHead] = nil
            datagramRingHead = (datagramRingHead + 1) % Self.maxQueuedDatagrams
            datagramRingCount -= 1
            queuedDatagramBytesAtomic.subtract(next.count, ordering: .relaxed)
            paceTokens -= next.count // may dip below zero by one datagram
            _ = dgConn.sendDatagram(next, nowUS: nowUS)
            sentAny = true
        }
        if sentAny {
            dgConn.flush(nowUS: nowUS)
            syncDatagramDrainState()
            onStatsActivity?()
        }
        if datagramRingCount > 0 && paceTokens <= 0 {
            armPaceTimer()
        }
        // (If stopped on `datagramRoom < neededRoom`, incoming ACKs / PTO fire `onAfterStep` and re-pump.)
        return sentAny
    }

    /// `queue` only.
    private func armPaceTimer() {
        guard !paceTimerArmed, !finished, paceTokens <= 0 else { return }
        let timer: any DispatchSourceTimer
        if let paceTimer {
            timer = paceTimer
        } else {
            timer = DispatchSource.makeTimerSource(queue: queue)
            timer.setEventHandler { [weak self] in
                guard let self else { return }
                self.paceTimerArmed = false
                self.pumpDatagrams()
            }
            timer.schedule(deadline: .distantFuture)
            timer.resume()
            paceTimer = timer
        }
        let deficit = 1 - paceTokens + 1200
        let waitNS = max(1_000_000, deficit * 1_000_000_000 / paceRateAtomic.load(ordering: .relaxed))
        paceTimerArmed = true
        timer.schedule(deadline: .now() + .nanoseconds(waitNS), leeway: .microseconds(250))
    }

    // MARK: - Host

    private func startHost() {
        guard let conn = controlConn else {
            fail("host: no control connection")
            return
        }
        if conn.isClosed {
            fail("host: control connection closed before start")
            return
        }
        self.peer.withLock { $0 = conn.peerCertificate }
        conn.enableKeepAlive()
        controlConnConfirmed = true

        guard let ctlID = conn.openStream(bidi: true, controlPriority: true) else {
            fail("host: control stream open failed")
            return
        }
        controlStreamID = ctlID
        conn.scrubReadStreamID = ctlID
        controlReady = true

        conn.onStreamData = { [weak self] streamID, data in
            guard let self, !self.finished else { return }
            if streamID == self.controlStreamID {
                self.onControl(data)
            }
        }
        conn.onStreamFinished = { [weak self] streamID, wasReset in
            guard let self, !self.finished else { return }
            if streamID == self.controlStreamID {
                if !wasReset { self.peerClosedCleanly = true }
                self.fail("control stream ended (reset=\(wasReset))")
            } else if streamID == self.videoStreamID {
                self.videoStreamID = nil
                self.streamUnsentVideoAtomic.store(0, ordering: .relaxed)
                self.onVideoReset()
            }
        }
        conn.onClosed = { [weak self] info, reason in
            self?.fail("control connection closed (kind=\(info.kind) err=\(info.error) \(reason))")
        }
        conn.onAfterStep = { [weak self] in
            self?.refreshAfterStep()
        }

        if oneConnection {
            conn.setDatagramMaxWaitUS(Self.datagramCwndHoldUS)
            conn.onDatagram = { [weak self] data in
                guard let self, !self.finished else { return }
                self.onDatagram(data)
            }
            let maxDg = conn.maxDatagramPayload
            if maxDg > 0 {
                maxDatagramSizeAtomic.store(maxDg, ordering: .relaxed)
            }
            datagramReady = true
        } else if let dgConn = datagramConn {
            configureHostDatagram(dgConn)
        }

        flushPendingControl()
        conn.drainPendingAppEvents()
        conn.flush()
        refreshAfterStep()
        announceReadyIfComplete()
    }

    private func configureHostDatagram(_ conn: RustQUICConnection) {
        guard !finished, datagramConn === conn else { return }
        if conn.isClosed {
            fail("host: datagram connection already closed")
            return
        }
        conn.enableKeepAlive()
        conn.setDatagramMaxWaitUS(Self.datagramCwndHoldUS)
        conn.onDatagram = { [weak self] data in
            guard let self, !self.finished else { return }
            self.onDatagram(data)
        }
        conn.onClosed = { [weak self] info, reason in
            guard let self, self.datagramConn === conn else { return }
            self.fail("datagram connection closed (kind=\(info.kind) err=\(info.error) \(reason))")
        }
        conn.onAfterStep = { [weak self] in
            guard let self, !self.finished else { return }
            self.syncDatagramDrainState()
            if self.datagramRingCount > 0 && !self.paceTimerArmed {
                if !self.pumpDatagrams() {
                    self.onStatsActivity?()
                }
            } else {
                self.onStatsActivity?()
            }
        }
        let maxDg = conn.maxDatagramPayload
        if maxDg > 0 {
            maxDatagramSizeAtomic.store(maxDg, ordering: .relaxed)
        }
        datagramReady = true
        conn.drainPendingAppEvents()
        announceReadyIfComplete()
    }

    // MARK: - Viewer

    private func startViewer() {
        onState(.connecting)
        let host = dialHost
        let port = dialControlPort
        let bindIf = dialBoundInterfaceIndex
        UDPAddress.resolve(host: host, port: port, boundInterfaceIndex: bindIf, queue: queue) { [weak self] address in
            guard let self, !self.finished else { return }
            guard let address else {
                self.fail("failed to resolve \(host):\(port)")
                return
            }
            self.dialViewerControl(to: address)
        }
    }

    private func dialViewerControl(to address: UDPAddress) {
        let socket: UDPSocket
        do {
            socket = try UDPSocket.dial(
                to: address,
                boundInterfaceIndex: dialBoundInterfaceIndex,
                allowUnboundFallback: true,
                queue: queue
            )
        } catch {
            fail("viewer control socket failed: \(error)")
            return
        }
        let expected = pinnedFingerprint
        let observed = observedHost
        let useLegacyOnly = forceLegacyTwoTunnel || dialDatagramHost != nil
        let alpns = useLegacyOnly ? [Self.alpn] : [Self.oneConnALPN, Self.alpn]
        let sni = UDPAddress.parseLiteral(host: dialHost, port: 0) == nil ? dialHost : nil

        guard let conn = RustQUICConnection.makeClient(
            alpns: alpns,
            identity: clientIdentity,
            serverName: sni,
            allowPostQuantum: allowPostQuantum,
            peerAddress: address,
            queue: queue,
            socket: socket,
            verifyPeer: { keyID, _, _ in
                observed.value.withLock { $0 = keyID }
                return expected.isEmpty || keyID == expected
            }
        ) else {
            socket.cancel()
            fail("viewer QUIC client init failed (AES hardware required)")
            return
        }
        controlSocket = socket
        controlConn = conn

        conn.onEstablished = { [weak self] in
            guard let self, !self.finished else { return }
            let alpn = conn.negotiatedALPN
            quicDebug("viewer control established, alpn=\(alpn ?? "none") kex=\(RustQUICConnection.groupName(conn.negotiatedGroup))")
            if alpn == Self.oneConnALPN {
                self.oneConnection = true
                let maxDg = conn.maxDatagramPayload
                if maxDg > 0 {
                    self.maxDatagramSizeAtomic.store(maxDg, ordering: .relaxed)
                }
                conn.onDatagram = { [weak self] data in
                    guard let self, !self.finished else { return }
                    self.onDatagram(data)
                }
            } else {
                self.oneConnection = false
                self.startViewerLegacyDatagram()
            }
        }
        conn.onConfirmed = { [weak self] in
            guard let self, !self.finished else { return }
            self.controlConnConfirmed = true
            conn.enableKeepAlive()
            if self.oneConnection {
                let maxDg = conn.maxDatagramPayload
                if maxDg > 0 {
                    self.maxDatagramSizeAtomic.store(maxDg, ordering: .relaxed)
                }
                self.datagramReady = true
            }
            self.announceReadyIfComplete()
        }
        conn.onStreamData = { [weak self] streamID, data in
            self?.viewerReceiveStreamData(streamID, data)
        }
        conn.onStreamFinished = { [weak self] streamID, wasReset in
            self?.viewerReceiveStreamFinished(streamID, wasReset: wasReset)
        }
        conn.onClosed = { [weak self] info, reason in
            self?.fail("viewer control closed (kind=\(info.kind) err=\(info.error) \(reason))")
        }
        conn.onAfterStep = { [weak self] in
            self?.refreshAfterStep()
        }

        socket.onClientPacket = { [weak conn] ptr, count, nowUS in
            conn?.receiveOnly(ptr, count: count, nowUS: nowUS)
        }
        socket.onDrainComplete = { [weak conn] nowUS in
            conn?.finishReceiveBatch(nowUS: nowUS)
        }
        socket.start()
        conn.flush()
    }

    /// Fallback when dialing an older Host that only supports legacy ALPN `"glassact"`.
    private func startViewerLegacyDatagram() {
        guard !finished, datagramConn == nil else { return }
        let host = dialDatagramHost ?? dialHost
        let port = dialDatagramPort
        let bindIf: UInt32 = dialDatagramHost == nil ? dialBoundInterfaceIndex : 0
        UDPAddress.resolve(host: host, port: port, boundInterfaceIndex: bindIf, queue: queue) { [weak self] address in
            guard let self, !self.finished else { return }
            guard let address else {
                self.fail("failed to resolve datagram host \(host):\(port)")
                return
            }
            self.dialViewerLegacyDatagram(to: address)
        }
    }

    private func dialViewerLegacyDatagram(to address: UDPAddress) {
        let socket: UDPSocket
        let bindIf: UInt32 = dialDatagramHost == nil ? dialBoundInterfaceIndex : 0
        do {
            socket = try UDPSocket.dial(
                to: address,
                boundInterfaceIndex: bindIf,
                allowUnboundFallback: true,
                queue: queue
            )
        } catch {
            fail("viewer datagram socket failed: \(error)")
            return
        }
        let expected = pinnedFingerprint
        let observed = observedHost
        let dgHost = dialDatagramHost ?? dialHost
        let sni = UDPAddress.parseLiteral(host: dgHost, port: 0) == nil ? dgHost : nil

        guard let conn = RustQUICConnection.makeClient(
            alpns: [Self.alpn],
            identity: clientIdentity,
            serverName: sni,
            allowPostQuantum: allowPostQuantum,
            peerAddress: address,
            queue: queue,
            socket: socket,
            verifyPeer: { keyID, _, _ in
                observed.value.withLock { if $0 == nil { $0 = keyID } }
                return expected.isEmpty || keyID == expected
            }
        ) else {
            socket.cancel()
            fail("viewer datagram QUIC client init failed")
            return
        }
        datagramSocket = socket
        datagramConn = conn

        conn.onConfirmed = { [weak self] in
            guard let self, !self.finished else { return }
            conn.enableKeepAlive()
            let maxDg = conn.maxDatagramPayload
            if maxDg > 0 {
                self.maxDatagramSizeAtomic.store(maxDg, ordering: .relaxed)
            }
            self.datagramReady = true
            self.announceReadyIfComplete()
        }
        conn.onDatagram = { [weak self] data in
            guard let self, !self.finished else { return }
            self.onDatagram(data)
        }
        conn.onClosed = { [weak self] info, reason in
            self?.fail("viewer datagram closed (kind=\(info.kind) err=\(info.error) \(reason))")
        }
        conn.onAfterStep = { [weak self] in
            guard let self, !self.finished else { return }
            self.syncDatagramDrainState()
            if self.datagramRingCount > 0 && !self.paceTimerArmed {
                if !self.pumpDatagrams() {
                    self.onStatsActivity?()
                }
            } else {
                self.onStatsActivity?()
            }
        }

        socket.onClientPacket = { [weak conn] ptr, count, nowUS in
            conn?.receiveOnly(ptr, count: count, nowUS: nowUS)
        }
        socket.onDrainComplete = { [weak conn] nowUS in
            conn?.finishReceiveBatch(nowUS: nowUS)
        }
        socket.start()
        conn.flush()
    }

    /// `queue` only. First byte on a host-opened stream demuxes video (`0x56`) vs control.
    private func viewerReceiveStreamData(_ streamID: UInt64, _ data: Data) {
        guard !finished, !data.isEmpty else { return }
        if streamID == controlStreamID {
            onControl(data)
            return
        }
        if streamID == videoStreamID {
            onVideo(data)
            return
        }
        if ignoredStreams.contains(streamID) {
            return
        }
        if data[data.startIndex] == Self.videoPreamble {
            quicDebug("viewer: adopted video stream \(streamID)")
            if let old = videoStreamID, old != streamID {
                ignoredStreams.insert(old)
                onVideoReset()
            }
            videoStreamID = streamID
            let rest = data.dropFirst()
            if !rest.isEmpty { onVideo(Data(rest)) }
            return
        }
        if controlStreamID == nil {
            quicDebug("viewer: adopted control stream \(streamID)")
            controlStreamID = streamID
            controlConn?.scrubReadStreamID = streamID
            controlConn?.setStreamPriority(streamID, controlPriority: true)
            controlReady = true
            flushPendingControl()
            onControl(data)
            return
        }
        ignoredStreams.insert(streamID)
    }

    private func viewerReceiveStreamFinished(_ streamID: UInt64, wasReset: Bool) {
        guard !finished else { return }
        if streamID == controlStreamID {
            if !wasReset { peerClosedCleanly = true }
            fail("control stream ended (reset=\(wasReset))")
        } else if streamID == videoStreamID {
            quicDebug("viewer video stream \(streamID) ended (reset=\(wasReset))")
            ignoredStreams.insert(streamID)
            videoStreamID = nil
            onVideoReset()
        }
    }

    // MARK: - Shared plumbing

    private func refreshAfterStep() {
        guard !finished, let conn = controlConn else { return }
        if let rtt = conn.rtt {
            rttSmoothedUS.store(rtt.smoothedUS, ordering: .relaxed)
            rttMinUS.store(rtt.minUS, ordering: .relaxed)
        }
        if role == .host {
            canAbortVideoAtomic.store(conn.videoAbortCredits > 0, ordering: .relaxed)
        }
        if let vidID = videoStreamID {
            let unsent = Int(conn.streamUnsent(vidID))
            let unacked = Int(conn.streamUnacked(vidID))
            streamUnsentVideoAtomic.store(unsent, ordering: .relaxed)
            streamUnackedVideoAtomic.store(unacked, ordering: .relaxed)
            let drained = max(videoDrainedBytesAtomic.load(ordering: .relaxed), max(0, videoProcessedBytes - unsent))
            let acked = max(videoAckedBytesAtomic.load(ordering: .relaxed), max(0, videoProcessedBytes - unacked))
            videoDrainedBytesAtomic.store(drained, ordering: .relaxed)
            videoAckedBytesAtomic.store(acked, ordering: .relaxed)
        }
        syncDatagramDrainState()
        if oneConnection && datagramRingCount > 0 && !paceTimerArmed {
            pumpDatagrams()
        }
        onStatsActivity?()
    }

    private func flushPendingControl() {
        guard controlReady, let ctlID = controlStreamID, let conn = controlConn, !pendingControl.isEmpty else {
            return
        }
        for data in pendingControl {
            let sensitive = data.first == 0x67
            quicDebug(sensitive ? "\(role) control flush (sensitive)" : "\(role) control flush \(data.count) B")
            conn.writeStream(ctlID, data: data)
        }
        pendingControl.removeAll()
        conn.flush()
    }

    private func announceReadyIfComplete() {
        guard !announcedReady, datagramReady else { return }
        switch role {
        case .host:
            guard controlReady else { return }
        case .viewer:
            guard controlConnConfirmed else { return }
        }
        announcedReady = true
        onState(.ready)
    }

    private func fail(_ reason: String) {
        guard !finished else { return }
        if lastFailReason.isEmpty { lastFailReason = reason }
        quicDebug("\(role) FAIL: \(reason)")
        teardown(closing ? .cancelled : (announcedReady ? .failed : .cancelled))
    }

    /// `queue` only. Single end-of-session path: emit terminal state once,
    /// flush QUIC `CONNECTION_CLOSE`, invalidate connections & sockets, release callbacks.
    private func teardown(_ terminal: TransportState) {
        guard !finished else { return }
        finished = true
        onState(terminal)

        if let mig = pendingMigration {
            pendingMigration = nil
            mig.rollbackWork.cancel()
            mig.oldSocket.cancel()
            mig.newSocket.cancel()
            mig.completion(false)
        }
        for sock in retiringSockets {
            sock.cancel()
        }
        retiringSockets.removeAll()

        if let conn = controlConn {
            conn.closeAndFlush(app: true, error: 0)
            conn.invalidate()
        }
        controlConn = nil
        controlCleanup?()
        controlCleanup = nil
        controlSocket?.cancel()
        controlSocket = nil

        if let dg = datagramConn {
            dg.closeAndFlush(app: true, error: 0)
            dg.invalidate()
        }
        datagramConn = nil
        datagramCleanup?()
        datagramCleanup = nil
        datagramSocket?.cancel()
        datagramSocket = nil

        videoStreamID = nil
        pendingVideoBytesAtomic.store(0, ordering: .relaxed)
        streamUnsentVideoAtomic.store(0, ordering: .relaxed)
        streamUnackedVideoAtomic.store(0, ordering: .relaxed)
        pendingControl.removeAll()
        ignoredStreams.removeAll()
        for i in datagramRing.indices { datagramRing[i] = nil }
        datagramRingHead = 0
        datagramRingCount = 0
        queuedDatagramBytesAtomic.store(0, ordering: .relaxed)
        syncDatagramDrainState()
        paceTimer?.cancel()
        paceTimer = nil
        onControl = { _ in }
        onDatagram = { _ in }
        onVideo = { _ in }
        onVideoReset = {}
        onState = { _ in }
        onStatsActivity = nil
        let hook = onTeardown
        onTeardown = nil
        hook?(self)
    }
}

// MARK: - Sign-in exchange (Host side)

/// Host side of one sign-in connection (§3.9) over `RustQUICConnection`.
private final class SignInExchange: @unchecked Sendable {
    typealias Handler = (SignInRequest, @escaping @Sendable (SignInResponse) -> Void) -> Void

    private let conn: RustQUICConnection
    private let queue: DispatchQueue
    private let onEnd: () -> Void
    private var handle: Handler?
    private var streamID: UInt64?
    private var received: [UInt8] = []
    private var ended = false

    init(conn: RustQUICConnection, queue: DispatchQueue, handle: @escaping Handler, onEnd: @escaping () -> Void) {
        self.conn = conn
        self.queue = queue
        self.handle = handle
        self.onEnd = onEnd
    }

    func start() {
        conn.onStreamData = { [weak self] id, data in
            self?.receiveData(streamID: id, data: data)
        }
        conn.onStreamFinished = { [weak self] id, wasReset in
            self?.receiveFinished(streamID: id, wasReset: wasReset)
        }
        conn.onClosed = { [weak self] _, _ in
            self?.end()
        }
        conn.drainPendingAppEvents()
    }

    private func receiveData(streamID id: UInt64, data: Data) {
        guard !ended else { return }
        if streamID == nil { streamID = id }
        guard streamID == id else { return }
        received.append(contentsOf: data)
        if received.count > SignInRequest.maxEncodedBytes {
            end()
        }
    }

    private func receiveFinished(streamID id: UInt64, wasReset: Bool) {
        guard !ended else { return }
        if streamID == nil { streamID = id }
        guard streamID == id else { return }
        guard !wasReset, received.count <= SignInRequest.maxEncodedBytes else { return end() }
        let request = SignInRequest.parse(received)
        received = [] // don't keep the password around
        guard let request, let handle else { return end() }
        self.handle = nil
        handle(request) { [self] response in
            queue.async { [self] in send(response) }
        }
    }

    private func send(_ response: SignInResponse) {
        guard !ended, let streamID else { return }
        conn.writeStream(streamID, data: Data(response.encoded()))
        conn.finishStream(streamID)
        conn.flush()
        // Give the answer time to reach the viewer before closing.
        queue.asyncAfter(deadline: .now() + 1) { [self] in end() }
    }

    func end() {
        guard !ended else { return }
        ended = true
        handle = nil
        conn.closeAndFlush(app: true, error: 0)
        conn.invalidate()
        onEnd()
    }
}

// MARK: - Host server

/// Host-side QUIC listener (`port` for `glassact-2`, legacy `glassact` control,
/// and `glassact-signin`; `port + 1` for legacy `glassact` datagram tunnels).
/// With `port == 0`, both are ephemeral — read `port` / `datagramPort` once
/// `onReady` fires.
public final class QUICServer: @unchecked Sendable {
    public typealias SignInHandler = @Sendable (
        _ request: SignInRequest, _ peer: QUICTransport.PeerCertificate, _ address: String,
        _ reply: @escaping @Sendable (SignInResponse) -> Void) -> Void

    public var onTransport: (QUICTransport) -> Void = { _ in }
    public var onSessionTransport: (any HostSessionTransport) -> Void = { _ in }
    public var onReady: () -> Void = {}
    public var onFailed: (String) -> Void = { _ in }

    public var port: UInt16? {
        let p = boundControlPort.load(ordering: .relaxed)
        return p == 0 ? nil : UInt16(p)
    }
    public var datagramPort: UInt16? {
        let p = boundDatagramPort.load(ordering: .relaxed)
        return p == 0 ? nil : UInt16(p)
    }

    private final class ConnEntry: @unchecked Sendable {
        let conn: RustQUICConnection
        let cids: [Data]
        init(conn: RustQUICConnection, cids: [Data]) {
            self.conn = conn
            self.cids = cids
        }
    }

    private enum IdentitySource {
        case local(SecIdentity)
        case external(certificateDER: Data, signHandshake: @Sendable (Data) -> Data?)
    }

    private let requestedPort: UInt16
    private let identitySource: IdentitySource
    private let queue: DispatchQueue
    private let authorize: (@Sendable (QUICTransport.PeerCertificate) -> Bool)?
    private let signIn: SignInHandler?
    /// Tests: disable hybrid post-quantum `X25519MLKEM768` to exercise classical `secp256r1` fallback.
    var allowPostQuantum = true

    private let boundControlPort = Atomic<Int>(0)
    private let boundDatagramPort = Atomic<Int>(0)
    private var controlSocket: UDPSocket?
    private var datagramSocket: UDPSocket?
    private var started = false
    private var failed = false

    private var controlConnsByCID: [Data: ConnEntry] = [:]
    private var datagramConnsByCID: [Data: ConnEntry] = [:]
    private var fastControlCID: UInt64 = 0
    private var fastControlConn: RustQUICConnection?
    private var fastDatagramCID: UInt64 = 0
    private var fastDatagramConn: RustQUICConnection?
    private var pendingControlBatch: RustQUICConnection?
    private var pendingDatagramBatch: RustQUICConnection?
    private var classifying: [ObjectIdentifier: ConnEntry] = [:]
    private var signIns: [ObjectIdentifier: SignInExchange] = [:]
    private var current: QUICTransport?
    private var pendingDatagram: ConnEntry?

    static let maxClassifying = 16
    static let maxSignIns = 4
    static let classifyTimeoutS = 10.0
    static let signInTimeoutS = 15.0

    public init(
        port: UInt16, identity: SecIdentity,
        queue: DispatchQueue = DispatchQueue(label: "glassact.quic.server", qos: .userInteractive),
        authorizeViewer: (@Sendable (String) -> Bool)? = nil,
        authorizePeer: (@Sendable (QUICTransport.PeerCertificate) -> Bool)? = nil,
        signIn: SignInHandler? = nil
    ) throws {
        guard port < UInt16.max else { throw QUICError.invalidPort }
        guard !QUICCryptoContext.certificateDER(of: identity).isEmpty else {
            throw QUICError.identityImportFailed
        }
        let authorize: (@Sendable (QUICTransport.PeerCertificate) -> Bool)? =
            authorizePeer ?? authorizeViewer.map { check in { @Sendable peer in check(peer.fingerprint) } }
        self.requestedPort = port
        self.identitySource = .local(identity)
        self.queue = queue
        self.authorize = authorize
        self.signIn = authorize == nil ? nil : signIn
    }

    /// Creates a QUIC server backed by a public certificate DER and an external
    /// TLS 1.3 handshake signing callback (used by the sandboxed network XPC
    /// service so the private key never leaves the privileged Host app, #35).
    public init(
        port: UInt16,
        certificateDER: Data,
        signHandshake: @escaping @Sendable (Data) -> Data?,
        queue: DispatchQueue = DispatchQueue(label: "glassact.quic.server", qos: .userInteractive),
        authorizeViewer: (@Sendable (String) -> Bool)? = nil,
        authorizePeer: (@Sendable (QUICTransport.PeerCertificate) -> Bool)? = nil,
        signIn: SignInHandler? = nil
    ) throws {
        guard port < UInt16.max else { throw QUICError.invalidPort }
        guard !certificateDER.isEmpty else { throw QUICError.identityImportFailed }
        let authorize: (@Sendable (QUICTransport.PeerCertificate) -> Bool)? =
            authorizePeer ?? authorizeViewer.map { check in { @Sendable peer in check(peer.fingerprint) } }
        self.requestedPort = port
        self.identitySource = .external(certificateDER: certificateDER, signHandshake: signHandshake)
        self.queue = queue
        self.authorize = authorize
        self.signIn = authorize == nil ? nil : signIn
    }

    public func start() {
        queue.async { [self] in
            guard !started, !failed else { return }
            started = true
            do {
                let ctl = try UDPSocket.listen(port: requestedPort, queue: queue)
                let dgPort: UInt16 = requestedPort == 0 ? 0 : requestedPort + 1
                let dg: UDPSocket
                do {
                    dg = try UDPSocket.listen(port: dgPort, queue: queue)
                } catch {
                    ctl.cancel()
                    throw error
                }
                controlSocket = ctl
                datagramSocket = dg
                boundControlPort.store(Int(ctl.boundPort), ordering: .relaxed)
                boundDatagramPort.store(Int(dg.boundPort), ordering: .relaxed)

                ctl.onServerPacket = { [weak self] ptr, count, from, fromLen, local, nowUS in
                    self?.handlePacket(ptr, count: count, from: from, fromLen: fromLen, local: local, nowUS: nowUS, isDatagramPort: false)
                }
                ctl.onDrainComplete = { [weak self] nowUS in
                    guard let self, let conn = self.pendingControlBatch else { return }
                    self.pendingControlBatch = nil
                    conn.finishReceiveBatch(nowUS: nowUS)
                }
                dg.onServerPacket = { [weak self] ptr, count, from, fromLen, local, nowUS in
                    self?.handlePacket(ptr, count: count, from: from, fromLen: fromLen, local: local, nowUS: nowUS, isDatagramPort: true)
                }
                dg.onDrainComplete = { [weak self] nowUS in
                    guard let self, let conn = self.pendingDatagramBatch else { return }
                    self.pendingDatagramBatch = nil
                    conn.finishReceiveBatch(nowUS: nowUS)
                }
                ctl.start()
                dg.start()
                onReady()
            } catch {
                failed = true
                onFailed("listener failed: \(error)")
            }
        }
    }

    public func resetSession() {
        queue.async { [self] in
            current?.cancel()
            current = nil
            if let pending = pendingDatagram {
                pendingDatagram = nil
                removeDatagramEntry(pending)
                pending.conn.closeAndFlush(app: true, error: 0)
                pending.conn.invalidate()
            }
        }
    }

    public func cancel() {
        queue.async { [self] in
            failed = true
            controlSocket?.cancel()
            controlSocket = nil
            datagramSocket?.cancel()
            datagramSocket = nil
            boundControlPort.store(0, ordering: .relaxed)
            boundDatagramPort.store(0, ordering: .relaxed)

            signIns.values.forEach { $0.end() }
            signIns.removeAll()
            for entry in classifying.values {
                entry.conn.invalidate()
            }
            classifying.removeAll()
            current?.cancel()
            current = nil
            if let pending = pendingDatagram {
                pendingDatagram = nil
                pending.conn.invalidate()
            }
            controlConnsByCID.removeAll()
            datagramConnsByCID.removeAll()
            fastControlConn = nil
            fastControlCID = 0
            fastDatagramConn = nil
            fastDatagramCID = 0
            pendingControlBatch = nil
            pendingDatagramBatch = nil
        }
    }

    // MARK: - Packet demux & handshake classification

    private func handlePacket(
        _ ptr: UnsafeMutablePointer<UInt8>, count: Int,
        from: UnsafePointer<sockaddr_storage>, fromLen: socklen_t, local: UDPLocalAddress,
        nowUS: UInt64, isDatagramPort: Bool
    ) {
        guard !failed else { return }

        // Steady-state fast path: 1-RTT short header (`0x40` set, `0x80` clear) with our
        // 8-byte local CID at offset 1. Zero allocation, zero FFI peek, zero dictionary lookup.
        // Peer address updates strictly AFTER `receiveServerPacket` verifies the AEAD tag.
        if count >= 9 && (ptr[0] & 0xC0) == 0x40 {
            let cid64 = UnsafeRawPointer(ptr).loadUnaligned(fromByteOffset: 1, as: UInt64.self)
            if !isDatagramPort {
                if let fast = fastControlConn, cid64 == fastControlCID {
                    if let prev = pendingControlBatch, prev !== fast {
                        pendingControlBatch = nil
                        prev.finishReceiveBatch(nowUS: nowUS)
                    }
                    pendingControlBatch = fast
                    _ = fast.receiveServerPacket(ptr, count: count, from: from, fromLen: fromLen, local: local, nowUS: nowUS)
                    return
                }
            } else if let fast = fastDatagramConn, cid64 == fastDatagramCID {
                if let prev = pendingDatagramBatch, prev !== fast {
                    pendingDatagramBatch = nil
                    prev.finishReceiveBatch(nowUS: nowUS)
                }
                pendingDatagramBatch = fast
                _ = fast.receiveServerPacket(ptr, count: count, from: from, fromLen: fromLen, local: local, nowUS: nowUS)
                return
            }
        }

        guard let (dcid, isInitial) = RustQUICConnection.peekDCID(ptr, count: count) else { return }

        if isDatagramPort {
            if let entry = datagramConnsByCID[dcid] {
                if let prev = pendingDatagramBatch, prev !== entry.conn {
                    pendingDatagramBatch = nil
                    prev.finishReceiveBatch(nowUS: nowUS)
                }
                pendingDatagramBatch = entry.conn
                _ = entry.conn.receiveServerPacket(ptr, count: count, from: from, fromLen: fromLen, local: local, nowUS: nowUS)
                return
            }
            guard isInitial, count >= 1200, dcid.count >= 8 else { return }
            acceptNewDatagramConnection(
                initialPacket: ptr, count: count, clientDCID: dcid,
                from: UDPAddress(storage: from.pointee, length: fromLen), local: local, nowUS: nowUS
            )
        } else {
            if let entry = controlConnsByCID[dcid] {
                if let prev = pendingControlBatch, prev !== entry.conn {
                    pendingControlBatch = nil
                    prev.finishReceiveBatch(nowUS: nowUS)
                }
                pendingControlBatch = entry.conn
                _ = entry.conn.receiveServerPacket(ptr, count: count, from: from, fromLen: fromLen, local: local, nowUS: nowUS)
                return
            }
            guard isInitial, count >= 1200, dcid.count >= 8 else { return }
            acceptNewControlConnection(
                initialPacket: ptr, count: count, clientDCID: dcid,
                from: UDPAddress(storage: from.pointee, length: fromLen), local: local, nowUS: nowUS
            )
        }
    }

    private func acceptNewControlConnection(
        initialPacket: UnsafeMutablePointer<UInt8>, count: Int,
        clientDCID: Data, from: UDPAddress, local: UDPLocalAddress, nowUS: UInt64
    ) {
        guard classifying.count < Self.maxClassifying, let socket = controlSocket else { return }
        let acceptsSignIn = signIn != nil
        let alpns = acceptsSignIn
            ? [QUICTransport.oneConnALPN, QUICTransport.alpn, QUICTransport.signInALPN]
            : [QUICTransport.oneConnALPN, QUICTransport.alpn]
        let authorize = self.authorize

        guard let conn = makeServerConnection(
            alpns: alpns,
            requireClientAuth: authorize != nil,
            peerAddress: from,
            socket: socket,
            verifyPeer: { keyID, commonName, alpn in
                guard let authorize else { return true }
                if acceptsSignIn && alpn == QUICTransport.signInALPN {
                    return true
                }
                return authorize(QUICTransport.PeerCertificate(fingerprint: keyID, commonName: commonName))
            }
        ) else { return }

        conn.localAddress = local
        let entry = ConnEntry(conn: conn, cids: [conn.localCID, clientDCID])
        let id = ObjectIdentifier(conn)
        for cid in entry.cids { controlConnsByCID[cid] = entry }
        classifying[id] = entry

        conn.onEstablished = { [weak self] in
            guard let self, let readyEntry = self.classifying.removeValue(forKey: id) else { return }
            let alpn = conn.negotiatedALPN
            quicDebug("server: control connection established, alpn=\(alpn ?? "none") kex=\(RustQUICConnection.groupName(conn.negotiatedGroup))")
            switch alpn {
            case QUICTransport.oneConnALPN?:
                self.adoptSession(readyEntry, oneConnection: true)
            case QUICTransport.alpn?:
                self.adoptSession(readyEntry, oneConnection: false)
            case QUICTransport.signInALPN? where self.signIn != nil:
                self.answerSignIn(readyEntry)
            default:
                self.removeControlEntry(readyEntry)
                conn.closeAndFlush(app: true, error: 0)
                conn.invalidate()
            }
        }
        conn.onClosed = { [weak self] _, _ in
            guard let self else { return }
            if let stale = self.classifying.removeValue(forKey: id) {
                self.removeControlEntry(stale)
                stale.conn.invalidate()
            }
        }

        let accepted = conn.receive(initialPacket, count: count, nowUS: nowUS)
        if !accepted {
            if let stale = classifying.removeValue(forKey: id) {
                removeControlEntry(stale)
                stale.conn.invalidate()
            }
            return
        }

        queue.asyncAfter(deadline: .now() + Self.classifyTimeoutS) { [weak self] in
            guard let self, let stale = self.classifying.removeValue(forKey: id) else { return }
            self.removeControlEntry(stale)
            stale.conn.closeAndFlush(app: true, error: 0)
            stale.conn.invalidate()
        }
    }

    private func acceptNewDatagramConnection(
        initialPacket: UnsafeMutablePointer<UInt8>, count: Int,
        clientDCID: Data, from: UDPAddress, local: UDPLocalAddress, nowUS: UInt64
    ) {
        guard classifying.count < Self.maxClassifying, let socket = datagramSocket else { return }
        let authorize = self.authorize

        guard let conn = makeServerConnection(
            alpns: [QUICTransport.alpn],
            requireClientAuth: authorize != nil,
            peerAddress: from,
            socket: socket,
            verifyPeer: { keyID, commonName, _ in
                guard let authorize else { return true }
                return authorize(QUICTransport.PeerCertificate(fingerprint: keyID, commonName: commonName))
            }
        ) else { return }

        conn.localAddress = local
        let entry = ConnEntry(conn: conn, cids: [conn.localCID, clientDCID])
        let id = ObjectIdentifier(conn)
        for cid in entry.cids { datagramConnsByCID[cid] = entry }
        classifying[id] = entry

        conn.onEstablished = { [weak self] in
            guard let self, let readyEntry = self.classifying.removeValue(forKey: id) else { return }
            self.acceptEstablishedDatagram(readyEntry)
        }
        conn.onClosed = { [weak self] _, _ in
            guard let self else { return }
            if let stale = self.classifying.removeValue(forKey: id) {
                self.removeDatagramEntry(stale)
                stale.conn.invalidate()
            }
        }

        let accepted = conn.receive(initialPacket, count: count, nowUS: nowUS)
        if !accepted {
            if let stale = classifying.removeValue(forKey: id) {
                removeDatagramEntry(stale)
                stale.conn.invalidate()
            }
            return
        }

        queue.asyncAfter(deadline: .now() + Self.classifyTimeoutS) { [weak self] in
            guard let self, let stale = self.classifying.removeValue(forKey: id) else { return }
            self.removeDatagramEntry(stale)
            stale.conn.closeAndFlush(app: true, error: 0)
            stale.conn.invalidate()
        }
    }

    private func makeServerConnection(
        alpns: [String],
        requireClientAuth: Bool,
        peerAddress: UDPAddress,
        socket: UDPSocket,
        verifyPeer: @escaping (_ keyIDHex: String, _ commonName: String, _ alpn: String) -> Bool
    ) -> RustQUICConnection? {
        switch identitySource {
        case let .local(identity):
            return RustQUICConnection.makeServer(
                alpns: alpns,
                identity: identity,
                requireClientAuth: requireClientAuth,
                allowPostQuantum: allowPostQuantum,
                peerAddress: peerAddress,
                queue: queue,
                socket: socket,
                verifyPeer: verifyPeer
            )
        case let .external(certificateDER, signHandshake):
            return RustQUICConnection.makeServer(
                alpns: alpns,
                certificateDER: certificateDER,
                signHandshake: signHandshake,
                requireClientAuth: requireClientAuth,
                allowPostQuantum: allowPostQuantum,
                peerAddress: peerAddress,
                queue: queue,
                socket: socket,
                verifyPeer: verifyPeer
            )
        }
    }

    // MARK: - Session adoption & legacy pairing

    private static func sameHost(_ a: String, _ b: String) -> Bool {
        if a.isEmpty || b.isEmpty { return true }
        return a == b
    }

    /// Whether a legacy two-tunnel datagram connection or superseding control
    /// dial belongs to the same peer. When client authentication is enabled (or
    /// either side presents an authenticated key ID), matching requires equal
    /// authenticated fingerprints so two approved peers behind the same NAT
    /// never pair each other's control and datagram tunnels.
    static func legacyPeerMatches(requireClientAuth: Bool, hostA: String, keyA: String?,
                                  hostB: String, keyB: String?) -> Bool {
        if requireClientAuth || keyA != nil || keyB != nil {
            guard let keyA, let keyB else { return false }
            return keyA == keyB
        }
        return sameHost(hostA, hostB)
    }

    private func pairs(_ entry: ConnEntry, with transport: QUICTransport) -> Bool {
        Self.legacyPeerMatches(requireClientAuth: authorize != nil,
                               hostA: entry.conn.peerAddress.hostString,
                               keyA: entry.conn.peerCertificate?.fingerprint,
                               hostB: transport.remoteHostString,
                               keyB: transport.pairingKey)
    }

    private func adoptSession(_ entry: ConnEntry, oneConnection: Bool) {
        let remoteHost = entry.conn.peerAddress.hostString
        let incomingKey = entry.conn.peerCertificate?.fingerprint
        var handoff: (RustQUICConnection, @Sendable () -> Void)?
        if let current, !current.isFinished {
            if current.isEstablished {
                // Allow the SAME authenticated viewer certificate to supersede its own stale
                // session immediately (e.g. walk-out-the-door LAN -> Tailnet failover before
                // the dead LAN path's 30 s idle timeout fires), while continuing to refuse
                // any other viewer while a session is active.
                let sameAuthenticatedViewer = incomingKey != nil
                    && !(incomingKey?.isEmpty ?? true)
                    && incomingKey == current.pairingKey
                guard sameAuthenticatedViewer else {
                    removeControlEntry(entry)
                    entry.conn.closeAndFlush(app: true, error: 0)
                    entry.conn.invalidate()
                    return
                }
                quicDebug("server: authenticated viewer \(incomingKey!.prefix(12)) superseded its active session from \(remoteHost)")
            } else {
                quicDebug("server: newer dial supersedes a session still establishing")
                if !oneConnection,
                   Self.legacyPeerMatches(requireClientAuth: authorize != nil,
                                          hostA: current.remoteHostString,
                                          keyA: current.pairingKey,
                                          hostB: remoteHost,
                                          keyB: incomingKey) {
                    handoff = current.takeDatagramForHandoff()
                }
            }
            current.cancel()
        }

        let transport = QUICTransport(role: .host, queue: queue)
        transport.remoteHostString = remoteHost
        transport.pairingKey = entry.conn.peerCertificate?.fingerprint
        fastControlCID = entry.conn.localCID64
        fastControlConn = entry.conn
        transport.attachControl(entry.conn, oneConnection: oneConnection) { [weak self] in
            self?.removeControlEntry(entry)
        }

        if !oneConnection {
            if let pending = pendingDatagram, pairs(pending, with: transport) {
                pendingDatagram = nil
                if let (oldConn, oldCleanup) = handoff {
                    oldConn.closeAndFlush(app: true, error: 0)
                    oldConn.invalidate()
                    oldCleanup()
                }
                fastDatagramCID = pending.conn.localCID64
                fastDatagramConn = pending.conn
                transport.attachDatagram(pending.conn) { [weak self] in
                    self?.removeDatagramEntry(pending)
                }
            } else if let (hConn, hCleanup) = handoff {
                fastDatagramCID = hConn.localCID64
                fastDatagramConn = hConn
                transport.attachDatagram(hConn, cleanup: hCleanup)
            }
        }

        transport.onTeardown = { [weak self] finished in
            if self?.current === finished { self?.current = nil }
        }
        current = transport
        onTransport(transport)
        onSessionTransport(transport)
    }

    private func acceptEstablishedDatagram(_ entry: ConnEntry) {
        if let current, !current.isFinished, !current.isEstablished, !current.oneConnection,
           pairs(entry, with: current) {
            quicDebug("server: legacy datagram tunnel paired")
            fastDatagramCID = entry.conn.localCID64
            fastDatagramConn = entry.conn
            current.attachDatagram(entry.conn) { [weak self] in
                self?.removeDatagramEntry(entry)
            }
            return
        }
        if let old = pendingDatagram {
            removeDatagramEntry(old)
            old.conn.closeAndFlush(app: true, error: 0)
            old.conn.invalidate()
        }
        pendingDatagram = entry
        entry.conn.onClosed = { [weak self] _, _ in
            guard let self, self.pendingDatagram === entry else { return }
            self.pendingDatagram = nil
            self.removeDatagramEntry(entry)
            entry.conn.invalidate()
        }
    }

    private func answerSignIn(_ entry: ConnEntry) {
        guard let signIn, signIns.count < Self.maxSignIns,
              let peer = entry.conn.peerCertificate
        else {
            removeControlEntry(entry)
            entry.conn.closeAndFlush(app: true, error: 0)
            entry.conn.invalidate()
            return
        }
        let id = ObjectIdentifier(entry.conn)
        let address = entry.conn.peerAddress.hostString
        let exchange = SignInExchange(conn: entry.conn, queue: queue, handle: { request, reply in
            signIn(request, peer, address, reply)
        }, onEnd: { [weak self] in
            self?.signIns[id] = nil
            self?.removeControlEntry(entry)
        })
        signIns[id] = exchange
        exchange.start()
        queue.asyncAfter(deadline: .now() + Self.signInTimeoutS) { [weak exchange] in
            exchange?.end()
        }
    }

    private func removeControlEntry(_ entry: ConnEntry) {
        if fastControlConn === entry.conn {
            fastControlConn = nil
            fastControlCID = 0
        }
        if pendingControlBatch === entry.conn {
            pendingControlBatch = nil
        }
        for cid in entry.cids where controlConnsByCID[cid] === entry {
            controlConnsByCID[cid] = nil
        }
    }

    private func removeDatagramEntry(_ entry: ConnEntry) {
        if fastDatagramConn === entry.conn {
            fastDatagramConn = nil
            fastDatagramCID = 0
        }
        if pendingDatagramBatch === entry.conn {
            pendingDatagramBatch = nil
        }
        for cid in entry.cids where datagramConnsByCID[cid] === entry {
            datagramConnsByCID[cid] = nil
        }
    }
}
