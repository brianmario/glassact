public import Foundation
import GlassActSync
public import GlassActWire

/// Session-level transport contract for a Host sharing a screen (§6, #42).
///
/// Extends `GlassActTransport` (the engine's control/datagram/video pipe) with
/// lifecycle callbacks, graceful close, media revocation, and peer identity so
/// `GlassActShare` and embedders are decoupled from `QUICTransport`.
public protocol HostSessionTransport: GlassActTransport, Sendable {
    var onControl: (Data) -> Void { get set }
    /// Optional validated-control callback used when wire deframing & parsing
    /// happen inside a sandboxed network process (`XPCHostTransport`, #35).
    /// When set on a transport that parses in-sandbox, raw `onControl` bytes
    /// never enter the privileged Host process.
    var onValidatedControl: ((ControlMessage) -> Void)? { get set }
    /// Signals a malformed inbound control stream detected inside a sandboxed
    /// transport (#35).
    var onControlMalformed: (() -> Void)? { get set }
    var onVideoReset: () -> Void { get set }
    var onState: (TransportState) -> Void { get set }

    /// Mutual-TLS peer certificate identity (fingerprint + common name), if any.
    var peerCertificate: QUICTransport.PeerCertificate? { get }
    /// Human-readable remote address (for logs and status lines).
    var remoteAddress: String { get }
    /// Human-readable reason the session ended (set at fail/cancel time).
    var lastFailReason: String { get }
    /// True when the peer ended the session intentionally (graceful FIN).
    var peerClosedCleanly: Bool { get }

    func start()
    func cancel()
    func close(after last: Data, grace: TimeInterval)
    /// Stops accepting/pacing new media (datagrams and video) while leaving the
    /// control stream open so a final close notice can drain before teardown.
    func revokeMedia()
    /// Latency-sensitive, never retransmitted. QUIC gives these priority
    /// over video and tiles. Custom transports can share a datagram path.
    func sendAudioDatagram(_ data: Data)
}

public extension HostSessionTransport {
    func sendAudioDatagram(_ data: Data) { sendDatagram(data) }

    var onValidatedControl: ((ControlMessage) -> Void)? {
        get { nil }
        set {}
    }

    var onControlMalformed: (() -> Void)? {
        get { nil }
        set {}
    }

    func close(after last: Data) {
        close(after: last, grace: 1)
    }
}

/// Server-side listener contract for accepting Host sharing sessions (§6, #42).
///
/// Abstracts `QUICServer` so `GlassActShare` (and embedders using custom
/// transports or `InProcHostListener` in tests) can accept viewer sessions
/// without depending on UDP/QUIC.
public protocol HostSessionListener: AnyObject, Sendable {
    var onSessionTransport: (any HostSessionTransport) -> Void { get set }
    var onReady: () -> Void { get set }
    var onFailed: (String) -> Void { get set }
    var port: UInt16? { get }
    var datagramPort: UInt16? { get }

    func start()
    func resetSession()
    func cancel()
}

extension QUICTransport: HostSessionTransport {}
extension QUICServer: HostSessionListener {}
extension InProcTransport: HostSessionTransport {}

/// In-process `HostSessionListener` backed by `InProcLink` for deterministic,
/// network-free Host session tests and embedders.
public final class InProcHostListener: HostSessionListener, @unchecked Sendable {
    private struct State {
        var onSessionTransport: (any HostSessionTransport) -> Void = { _ in }
        var onReady: () -> Void = {}
        var onFailed: (String) -> Void = { _ in }
        var started = false
        var cancelled = false
        var current: InProcTransport?
    }

    private let state = Mutex(State())
    public let port: UInt16?
    public let datagramPort: UInt16?

    public init(port: UInt16? = nil, datagramPort: UInt16? = nil) {
        self.port = port
        self.datagramPort = datagramPort
    }

    public var onSessionTransport: (any HostSessionTransport) -> Void {
        get { state.withLock { $0.onSessionTransport } }
        set { state.withLock { $0.onSessionTransport = newValue } }
    }

    public var onReady: () -> Void {
        get { state.withLock { $0.onReady } }
        set { state.withLock { $0.onReady = newValue } }
    }

    public var onFailed: (String) -> Void {
        get { state.withLock { $0.onFailed } }
        set { state.withLock { $0.onFailed = newValue } }
    }

    public var isStarted: Bool {
        state.withLock { $0.started && !$0.cancelled }
    }

    public var currentTransport: InProcTransport? {
        state.withLock { $0.current }
    }

    public func start() {
        let ready: (() -> Void)? = state.withLock { s in
            guard !s.started, !s.cancelled else { return nil }
            s.started = true
            return s.onReady
        }
        ready?()
    }

    /// Accepts a simulated viewer connection, cancelling any prior active
    /// session (matching `QUICServer`'s single-active-session contract).
    /// When `autoEstablishOnStart` is true, calling `start()` on the adopted
    /// host transport establishes the link automatically.
    @discardableResult
    public func accept(
        link: InProcLink = InProcLink(),
        peer: QUICTransport.PeerCertificate? = nil,
        remoteAddress: String = "inproc",
        autoEstablishOnStart: Bool = false
    ) -> InProcLink {
        link.a.peerCertificate = peer
        link.a.remoteAddress = remoteAddress
        if autoEstablishOnStart {
            link.a.onStart = { [weak link] in link?.establish() }
        }
        let (previous, handler): (InProcTransport?, ((any HostSessionTransport) -> Void)?) = state.withLock { s in
            guard s.started, !s.cancelled else { return (nil, nil) }
            let prev = s.current
            s.current = link.a
            return (prev, s.onSessionTransport)
        }
        previous?.cancel()
        if let handler {
            handler(link.a)
        } else {
            link.a.cancel()
        }
        return link
    }

    /// Simulates a listener failure (e.g. socket bind error).
    public func fail(_ reason: String) {
        let (previous, handler): (InProcTransport?, ((String) -> Void)?) = state.withLock { s in
            guard !s.cancelled else { return (nil, nil) }
            s.cancelled = true
            let prev = s.current
            s.current = nil
            return (prev, s.onFailed)
        }
        previous?.cancel()
        handler?(reason)
    }

    public func resetSession() {
        let previous: InProcTransport? = state.withLock { s in
            let prev = s.current
            s.current = nil
            return prev
        }
        previous?.cancel()
    }

    public func cancel() {
        let previous: InProcTransport? = state.withLock { s in
            s.cancelled = true
            let prev = s.current
            s.current = nil
            s.onSessionTransport = { _ in }
            s.onReady = {}
            s.onFailed = { _ in }
            return prev
        }
        previous?.cancel()
    }
}
