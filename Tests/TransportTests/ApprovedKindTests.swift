import CryptoKit
import Foundation
import Security
import Testing
@testable import GlassActTransport

/// Approval is keyed by the public key (SPKI hash), while the `glassact-agent`
/// vs viewer common name lives on the self-signed certificate that the key's
/// holder can reissue at will. `AuthorizedViewers.Entry.approvedAs` pins what
/// the host's user approved the key as, so an approved agent can never present
/// a viewer certificate to escape agent controls.
@Suite struct ApprovedKindTests {
    static func makeList() -> (AuthorizedViewers, URL) {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-approved-as-\(UInt64.random(in: 0...UInt64.max))")
        return (AuthorizedViewers(url: url), url)
    }

    /// One P-256 key, reissued from an agent certificate to a viewer
    /// certificate: the host keeps treating it as an agent across `noteSeen`
    /// and across a Host restart.
    @Test func agentApprovalStaysPinnedWhenKeyPresentsAViewerCertificate() throws {
        let key = P256.Signing.PrivateKey()
        let agentDER = try SelfSignedIdentity.makeCertificate(key: key, commonName: "glassact-agent",
                                                              validFor: 30, now: Date())
        let viewerDER = try SelfSignedIdentity.makeCertificate(key: key, commonName: "glassact-viewer",
                                                               validFor: 30, now: Date())
        let agentCert = try #require(SecCertificateCreateWithData(nil, Data(agentDER) as CFData))
        let viewerCert = try #require(SecCertificateCreateWithData(nil, Data(viewerDER) as CFData))
        let fp = QUICIdentity.fingerprint(of: agentCert)
        #expect(QUICIdentity.fingerprint(of: viewerCert) == fp)

        let asAgent = QUICTransport.PeerCertificate(fingerprint: fp, commonName: "glassact-agent")
        let asViewer = QUICTransport.PeerCertificate(fingerprint: fp, commonName: "glassact-viewer")
        #expect(asAgent.isAgent && !asViewer.isAgent)

        let (viewers, url) = Self.makeList()
        defer { try? FileManager.default.removeItem(at: url) }
        try viewers.add(fp, viewOnly: false, kind: .agent)
        #expect(viewers.approvedAs(fp) == .agent)
        #expect(viewers.isAgentPeer(asAgent))
        #expect(viewers.isAgentPeer(asViewer))

        // Reconnect presenting a viewer certificate: `kind` follows what was
        // presented, while `approvedAs` and `isAgent` stay pinned to `.agent`.
        viewers.noteSeen(fp, kind: .viewer, address: "127.0.0.1")
        let entry = try #require(viewers.all.first { $0.fingerprint == fp })
        #expect(entry.kind == .viewer)
        #expect(entry.approvedAs == .agent)
        #expect(entry.isAgent)
        #expect(viewers.approvedAs(fp) == .agent)
        #expect(viewers.isAgentPeer(asViewer))

        // Persisted (`as=agent`) and survives a restart.
        let text = try String(contentsOf: url, encoding: .utf8)
        #expect(text.contains("as=agent"))
        let reloaded = AuthorizedViewers(url: url)
        #expect(reloaded.approvedAs(fp) == .agent)
        #expect(reloaded.all.first?.isAgent == true)
        #expect(reloaded.isAgentPeer(asViewer))
    }

    @Test func viewerApprovalOnlyGetsStricterWhenPresentingAnAgentCert() throws {
        let (viewers, url) = Self.makeList()
        defer { try? FileManager.default.removeItem(at: url) }
        let fp = String(repeating: "a", count: 64)
        try viewers.add(fp, viewOnly: false, kind: .viewer)
        let asViewer = QUICTransport.PeerCertificate(fingerprint: fp, commonName: "glassact-viewer")
        let asAgent = QUICTransport.PeerCertificate(fingerprint: fp, commonName: "glassact-agent")

        #expect(viewers.approvedAs(fp) == .viewer)
        #expect(!viewers.isAgentPeer(asViewer))
        #expect(viewers.isAgentPeer(asAgent))

        // Presenting an agent cert makes the session stricter without mutating
        // `approvedAs`; presenting a viewer cert again restores viewer display.
        viewers.noteSeen(fp, kind: .agent, address: "10.0.0.2")
        #expect(viewers.approvedAs(fp) == .viewer)
        #expect(viewers.all.first?.isAgent == true)
        viewers.noteSeen(fp, kind: .viewer, address: "10.0.0.2")
        #expect(viewers.approvedAs(fp) == .viewer)
        #expect(viewers.all.first?.isAgent == false)
        #expect(!viewers.isAgentPeer(asViewer))
        #expect(!viewers.isAgentPeer(nil))
    }

    /// Lists saved before `as=` existed: `kind=agent` is pinned to
    /// `approvedAs == .agent` on load, while `kind=viewer` and bare lines stay
    /// `.unknown` (never trusting a self-reported `kind=viewer` as host-owned).
    @Test func legacyListPinsRecordedAgentAndLeavesOthersUnknown() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-legacy-as-\(UInt64.random(in: 0...UInt64.max))")
        defer { try? FileManager.default.removeItem(at: url) }
        let person = String(repeating: "d", count: 64)
        let agent = String(repeating: "e", count: 64)
        let bare = String(repeating: "f", count: 64)
        let watcher = String(repeating: "1", count: 64)
        try """
            \(person) kind=viewer approved=1 seen=2
            \(agent) kind=agent approved=1
            \(bare)
            \(watcher) view kind=viewer
            """.write(to: url, atomically: true, encoding: .utf8)

        let viewers = AuthorizedViewers(url: url)
        for fp in [person, agent, bare, watcher] { #expect(viewers.contains(fp)) }
        #expect(!viewers.isViewOnly(person) && viewers.isViewOnly(watcher))
        #expect(viewers.approvedAs(agent) == .agent)
        #expect(viewers.approvedAs(person) == .unknown)
        #expect(viewers.approvedAs(bare) == .unknown)
        #expect(viewers.approvedAs(watcher) == .unknown)

        // Recorded legacy agent stays an agent even if it reconnects as a viewer.
        let agentAsViewer = QUICTransport.PeerCertificate(fingerprint: agent, commonName: "glassact-viewer")
        #expect(viewers.isAgentPeer(agentAsViewer))
        viewers.noteSeen(agent, kind: .viewer, address: "127.0.0.1")
        #expect(viewers.approvedAs(agent) == .agent)
        #expect(viewers.isAgentPeer(agentAsViewer))

        // Seeing a legacy viewer again does not promote `approvedAs`.
        viewers.noteSeen(person, kind: .viewer, address: "127.0.0.1")
        #expect(viewers.approvedAs(person) == .unknown)
        let text = try String(contentsOf: url, encoding: .utf8)
        #expect(text.contains("\(agent) kind=viewer as=agent"))
        #expect(!text.contains("\(person) kind=viewer as="))
    }

    /// Legacy pre-`as=` entries carrying an agent `label=` pin as `.agent`,
    /// `add()` never loosens `.agent` to `.viewer` without `remove()` first,
    /// and `entry(for:)` returns an atomic snapshot (nil once removed).
    @Test func agentPinIsMonotonicAndLegacyLabelsPinAsAgent() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-agent-monotonic-\(UInt64.random(in: 0...UInt64.max))")
        defer { try? FileManager.default.removeItem(at: url) }
        let labeledAgent = String(repeating: "2", count: 64)
        try "\(labeledAgent) kind=viewer label=claude approved=1\n"
            .write(to: url, atomically: true, encoding: .utf8)

        let viewers = AuthorizedViewers(url: url)
        let loaded = try #require(viewers.entry(for: labeledAgent))
        #expect(loaded.approvedAs == .agent)
        #expect(loaded.isAgent)

        // Re-adding as `.viewer` without removing first must not loosen `.agent`.
        try viewers.add(labeledAgent, viewOnly: false, kind: .viewer)
        #expect(viewers.approvedAs(labeledAgent) == .agent)
        #expect(viewers.entry(for: labeledAgent)?.isAgent == true)

        // Only explicit `remove` clears the entry and its `.agent` pin.
        #expect(try viewers.remove(labeledAgent))
        #expect(viewers.entry(for: labeledAgent) == nil)
        try viewers.add(labeledAgent, viewOnly: false, kind: .viewer)
        #expect(viewers.approvedAs(labeledAgent) == .viewer)

        // In-memory wash test: a legacy `.unknown` entry that connects once as
        // an agent must pin immediately to `.agent` so reconnecting twice as a
        // viewer without a Host restart cannot wash agent status.
        let legacyUnknown = String(repeating: "3", count: 64)
        try "\(legacyUnknown) approved=1\n".write(to: url, atomically: true, encoding: .utf8)
        let inMem = AuthorizedViewers(url: url)
        #expect(inMem.approvedAs(legacyUnknown) == .unknown)
        inMem.noteSeen(legacyUnknown, kind: .agent, address: "10.0.0.1")
        #expect(inMem.approvedAs(legacyUnknown) == .agent)
        inMem.noteSeen(legacyUnknown, kind: .viewer, address: "10.0.0.1")
        inMem.noteSeen(legacyUnknown, kind: .viewer, address: "10.0.0.1")
        let washedAttempt = QUICTransport.PeerCertificate(fingerprint: legacyUnknown, commonName: "glassact-viewer")
        #expect(inMem.approvedAs(legacyUnknown) == .agent)
        #expect(inMem.entry(for: legacyUnknown)?.isAgent == true)
        #expect(inMem.isAgentPeer(washedAttempt))
    }

    /// `confirmAsViewer` upgrades only legacy `.unknown` non-agent entries to
    /// `.viewer` (for remote unlock) and never loosens an `.agent` pin.
    @Test func confirmAsViewerUpgradesOnlyLegacyUnknownEntries() throws {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-confirm-viewer-\(UInt64.random(in: 0...UInt64.max))")
        defer { try? FileManager.default.removeItem(at: url) }
        let legacyViewer = String(repeating: "3", count: 64)
        let legacyAgent = String(repeating: "4", count: 64)
        let bareKey = String(repeating: "5", count: 64)
        try """
            \(legacyViewer) kind=viewer approved=1
            \(legacyAgent) kind=agent approved=1
            \(bareKey)
            """.write(to: url, atomically: true, encoding: .utf8)

        let viewers = AuthorizedViewers(url: url)
        #expect(viewers.approvedAs(legacyViewer) == .unknown)
        #expect(viewers.approvedAs(bareKey) == .unknown)
        #expect(viewers.approvedAs(legacyAgent) == .agent)

        // Legacy viewer and bare key can be confirmed; agent cannot.
        #expect(try viewers.confirmAsViewer(legacyViewer))
        #expect(try viewers.confirmAsViewer(bareKey))
        #expect(try !viewers.confirmAsViewer(legacyAgent))
        // Second call on already-confirmed viewer is a no-op.
        #expect(try !viewers.confirmAsViewer(legacyViewer))

        let reloaded = AuthorizedViewers(url: url)
        #expect(reloaded.approvedAs(legacyViewer) == .viewer)
        #expect(reloaded.approvedAs(bareKey) == .viewer)
        #expect(reloaded.approvedAs(legacyAgent) == .agent)
    }

    /// Concurrent metadata updates (`noteSeen`/`noteDevice`) racing `remove` or
    /// `setViewOnly` must persist in commit order so reloaded disk state always
    /// agrees with in-memory state.
    @Test func concurrentMutationsPersistInCommitOrder() async throws {
        let (viewers, url) = Self.makeList()
        defer { try? FileManager.default.removeItem(at: url) }
        let keys = (0..<8).map { String(repeating: String(format: "%x", $0 + 1), count: 64) }
        for k in keys { try viewers.add(k, viewOnly: false, kind: .viewer) }

        await withTaskGroup(of: Void.self) { group in
            for i in 0..<24 {
                let k = keys[i % keys.count]
                group.addTask {
                    viewers.noteSeen(k, kind: .viewer, address: "10.0.0.\(i)")
                    viewers.noteDevice(k, device: "Mac-\(i)")
                }
            }
            group.addTask {
                for k in keys.prefix(4) { _ = try? viewers.remove(k) }
            }
            group.addTask {
                for k in keys.dropFirst(4) { try? viewers.setViewOnly(k, true) }
            }
        }

        let reloaded = AuthorizedViewers(url: url)
        for k in keys.prefix(4) {
            #expect(!viewers.contains(k))
            #expect(!reloaded.contains(k))
        }
        for k in keys.dropFirst(4) {
            #expect(viewers.isViewOnly(k))
            #expect(reloaded.isViewOnly(k))
        }
    }

    /// Legacy two-tunnel pairing & handoff must require matching authenticated
    /// fingerprints whenever client authentication is active — never pairing
    /// two distinct approved peers behind the same NAT IP.
    @Test func legacyTwoTunnelPairingRequiresMatchingFingerprintsUnderClientAuth() {
        let fpA = String(repeating: "a", count: 64)
        let fpB = String(repeating: "b", count: 64)

        // Same NAT IP, different authenticated keys → MUST NOT pair.
        #expect(!QUICServer.legacyPeerMatches(requireClientAuth: true,
                                              hostA: "203.0.113.5", keyA: fpA,
                                              hostB: "203.0.113.5", keyB: fpB))
        // Same NAT IP, keys present even if flag false → MUST NOT pair.
        #expect(!QUICServer.legacyPeerMatches(requireClientAuth: false,
                                              hostA: "203.0.113.5", keyA: fpA,
                                              hostB: "203.0.113.5", keyB: fpB))
        // Missing key when client auth required → MUST NOT pair.
        #expect(!QUICServer.legacyPeerMatches(requireClientAuth: true,
                                              hostA: "203.0.113.5", keyA: fpA,
                                              hostB: "203.0.113.5", keyB: nil))
        #expect(!QUICServer.legacyPeerMatches(requireClientAuth: true,
                                              hostA: "203.0.113.5", keyA: nil,
                                              hostB: "203.0.113.5", keyB: nil))
        // Matching authenticated fingerprints across dual-stack / changed IPs → pairs.
        #expect(QUICServer.legacyPeerMatches(requireClientAuth: true,
                                             hostA: "203.0.113.5", keyA: fpA,
                                             hostB: "2001:db8::5", keyB: fpA))
        // Unauthenticated mode (tests): IP match only.
        #expect(QUICServer.legacyPeerMatches(requireClientAuth: false,
                                             hostA: "127.0.0.1", keyA: nil,
                                             hostB: "127.0.0.1", keyB: nil))
        #expect(!QUICServer.legacyPeerMatches(requireClientAuth: false,
                                              hostA: "127.0.0.1", keyA: nil,
                                              hostB: "127.0.0.2", keyB: nil))
    }
}
