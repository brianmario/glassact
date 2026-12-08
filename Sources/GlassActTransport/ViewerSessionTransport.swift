public import Foundation

/// Session-level transport contract for a Viewer receiving a shared screen (§6, #42).
///
/// Extends `GlassActTransport` (the engine's control/datagram/video pipe) with
/// inbound channel callbacks, lifecycle state, and graceful close so
/// `ViewerSession`, `ViewerController`, and `GlassActShareView` can run over
/// `QUICTransport`, `InProcTransport`, or an embedder's own transport (WebRTC
/// data channels, custom QUIC, SFU) without requiring Glass Act's TLS identity.
public protocol ViewerSessionTransport: GlassActTransport, Sendable {
    var onControl: (Data) -> Void { get set }
    var onDatagram: (Data) -> Void { get set }
    var onVideo: (Data) -> Void { get set }
    var onVideoReset: () -> Void { get set }
    var onState: (TransportState) -> Void { get set }

    /// Host key fingerprint observed during the TLS handshake (nil when the
    /// transport brings its own authentication instead of Glass Act's mTLS).
    var observedHostFingerprint: String? { get }
    /// Human-readable reason the transport ended (for logs / reconnect UI).
    var lastFailReason: String { get }

    func start()
    func cancel()
    func close(after last: Data, grace: TimeInterval)
}

public extension ViewerSessionTransport {
    var observedHostFingerprint: String? { nil }
    var lastFailReason: String { "" }

    func close(after last: Data) {
        close(after: last, grace: 1)
    }
}

extension QUICTransport: ViewerSessionTransport {}
extension InProcTransport: ViewerSessionTransport {}
