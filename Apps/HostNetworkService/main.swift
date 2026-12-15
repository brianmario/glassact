import GlassActTransport
import XPC

// Sandboxed Host network XPC service (§13, #35).
//
// Runs with only `app-sandbox`, `network.server`, and `network.client`
// entitlements — zero keychain access, zero private key, zero Screen
// Recording / Accessibility / user files. All QUIC/UDP sockets, TLS 1.3 +
// post-quantum key exchange, pre-auth `glassact-signin` framing, and inbound
// `ControlDeframer` wire parsing live here; the privileged Host app keeps
// `SecIdentity` behind a domain-separated RFC 8446 §4.4.3 signing oracle.
private let service = HostNetworkService()

private func handleClientConnection(_ peer: xpc_connection_t) {
    service.acceptClient(peer)
}

xpc_main(handleClientConnection)
