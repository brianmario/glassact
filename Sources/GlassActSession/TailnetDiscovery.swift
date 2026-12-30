import Dispatch
public import Foundation
public import GlassActTransport
public import GlassActWire
import Network
public import Observation
public import Security

/// Asynchronous 1-RTT `glassact-signin` `.query` probe signature, injectable for deterministic tests.
public typealias EndpointProbeFn = @Sendable (
    _ endpoint: HostEndpoint,
    _ pinnedFingerprint: String,
    _ boundInterfaceIndex: UInt32,
    _ timeout: Double,
    _ completion: @escaping @Sendable (SignInClient.Outcome) -> Void
) -> Void

/// Asynchronous cancellable 1-RTT `glassact-signin` `.query` probe signature.
/// Returns an idempotent `@Sendable () -> Void` cancellation handle that aborts the in-flight probe.
public typealias CancellableEndpointProbeFn = @Sendable (
    _ endpoint: HostEndpoint,
    _ pinnedFingerprint: String,
    _ boundInterfaceIndex: UInt32,
    _ timeout: Double,
    _ completion: @escaping @Sendable (SignInClient.Outcome) -> Void
) -> (@Sendable () -> Void)

/// Production 1-RTT full-MTU (`1,200 B`) endpoint prober backed by `SignInClient` (`RustQUICConnection`).
/// Each probe runs on its own serial `DispatchQueue` so concurrent probes never head-of-line-block
/// behind another candidate's DNS resolution or Secure Enclave handshake signature.
public enum EndpointProber {
    public static func live(identity: SecIdentity?) -> EndpointProbeFn {
        let cancellable = liveCancellable(identity: identity)
        return { endpoint, pinnedFingerprint, boundInterfaceIndex, timeout, completion in
            _ = cancellable(endpoint, pinnedFingerprint, boundInterfaceIndex, timeout, completion)
        }
    }

    public static func liveCancellable(identity: SecIdentity?) -> CancellableEndpointProbeFn {
        let box = UnsafeSendable(identity)
        return { endpoint, pinnedFingerprint, boundInterfaceIndex, timeout, completion in
            let probeQueue = DispatchQueue(label: "glassact.viewer.endpointprobe", qos: .userInitiated)
            return SignInClient.sendCancellable(
                SignInRequest(op: .query),
                host: endpoint.host,
                port: endpoint.port,
                pinnedFingerprint: pinnedFingerprint,
                identity: box.value,
                queue: probeQueue,
                timeout: timeout,
                boundInterfaceIndex: boundInterfaceIndex,
                padToFullMTU: true,
                completion: completion
            )
        }
    }
}

// MARK: - Launcher 1-RTT Tailnet Presence Monitor

/// Launcher-scoped background monitor that silently probes saved Hosts' Tailscale endpoints
/// in 1 RTT (`SignInClient(.query, padToFullMTU: true)`) while the Connect window / screen is
/// visible, and stops completely during active sessions (`0` idle session timers, `INV-10`).
@MainActor @Observable
public final class TailnetPresenceMonitor {
    public static let defaultRefreshInterval: TimeInterval = 20.0
    public static let defaultProbeTimeout: TimeInterval = 2.5
    public static let maxConcurrentProbes = 4

    /// Map of `SavedHost.id` -> verified reachable Tailscale `HostEndpoint`.
    public private(set) var reachableEndpoints: [UUID: HostEndpoint] = [:]
    /// True when this device currently has an active Tailscale `utun*` interface.
    public private(set) var hasLocalTailscale = false

    @ObservationIgnored private let probe: EndpointProbeFn
    @ObservationIgnored private let interfacesProvider: @Sendable () -> [NetworkEndpoints.InterfaceAddress]
    @ObservationIgnored private let refreshInterval: TimeInterval
    @ObservationIgnored private let probeTimeout: TimeInterval
    @ObservationIgnored private let monitorQueue = DispatchQueue(label: "glassact.viewer.tailnet.path", qos: .utility)

    @ObservationIgnored private var pathMonitor: NWPathMonitor?
    @ObservationIgnored private var refreshTimer: Timer?
    @ObservationIgnored private var isRunning = false
    @ObservationIgnored private var generation: UInt64 = 0
    @ObservationIgnored private var inFlightHostIDs: Set<UUID> = []
    @ObservationIgnored private var dataSource: (() -> (saved: [SavedHost], nearby: [NearbyHost], knownHosts: KnownHosts))?

    public init(
        probe: @escaping EndpointProbeFn,
        interfacesProvider: @escaping @Sendable () -> [NetworkEndpoints.InterfaceAddress] = {
            NetworkEndpoints.currentInterfaceAddresses()
        },
        refreshInterval: TimeInterval = TailnetPresenceMonitor.defaultRefreshInterval,
        probeTimeout: TimeInterval = TailnetPresenceMonitor.defaultProbeTimeout
    ) {
        self.probe = probe
        self.interfacesProvider = interfacesProvider
        self.refreshInterval = refreshInterval
        self.probeTimeout = probeTimeout
        self.hasLocalTailscale = NetworkEndpoints.hasActiveTailscaleInterface(in: interfacesProvider())
    }

    /// Starts observing network changes and refreshing Tailnet presence while the launcher is visible.
    public func start(
        source: @escaping @MainActor () -> (saved: [SavedHost], nearby: [NearbyHost], knownHosts: KnownHosts)
    ) {
        self.dataSource = source
        guard !isRunning else {
            refreshFromSource()
            return
        }
        isRunning = true
        generation &+= 1
        let activeGen = generation

        let monitor = NWPathMonitor()
        monitor.pathUpdateHandler = { [weak self] _ in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.isRunning, self.generation == activeGen else { return }
                    self.refreshFromSource()
                }
            }
        }
        pathMonitor = monitor
        monitor.start(queue: monitorQueue)

        if refreshInterval > 0 {
            let timer = Timer(timeInterval: refreshInterval, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self, self.isRunning, self.generation == activeGen else { return }
                    self.refreshFromSource()
                }
            }
            RunLoop.main.add(timer, forMode: .common)
            refreshTimer = timer
        }

        refreshFromSource()
    }

    /// Stops all timers and path observers immediately (e.g. once a full-screen session starts).
    public func stop() {
        guard isRunning else { return }
        isRunning = false
        generation &+= 1
        inFlightHostIDs.removeAll()
        refreshTimer?.invalidate()
        refreshTimer = nil
        pathMonitor?.cancel()
        pathMonitor = nil
    }

    public func refreshFromSource() {
        guard let dataSource else { return }
        let snap = dataSource()
        refreshNow(savedHosts: snap.saved, nearby: snap.nearby, knownHosts: snap.knownHosts)
    }

    /// Runs one immediate presence sweep over `savedHosts` (callable directly in unit tests).
    public func refreshNow(
        savedHosts: [SavedHost],
        nearby: [NearbyHost],
        knownHosts: KnownHosts
    ) {
        let interfaces = interfacesProvider()
        let tailscaleUp = NetworkEndpoints.hasActiveTailscaleInterface(in: interfaces)
        if hasLocalTailscale != tailscaleUp {
            hasLocalTailscale = tailscaleUp
        }

        let validIDs = Set(savedHosts.map(\.id))
        for existingID in Array(reachableEndpoints.keys) where !validIDs.contains(existingID) {
            reachableEndpoints.removeValue(forKey: existingID)
        }

        // Determine which saved hosts are already visible on local Bonjour so we never probe them over Tailnet.
        let resolved = SavedHostsLedger(hosts: savedHosts).resolveDisplayList(
            nearby: nearby,
            nearbyAccess: .allowed,
            knownFingerprint: { knownHosts.fingerprint(host: $0, port: $1) }
        )

        let currentGen = generation
        var launched = inFlightHostIDs.count

        for entry in resolved.saved {
            let saved = entry.host
            if entry.isNearby {
                reachableEndpoints.removeValue(forKey: saved.id)
                continue
            }
            guard !inFlightHostIDs.contains(saved.id) else { continue }

            let matchingTailscale = saved.knownAddresses.filter { ep in
                guard ep.isTailscale else { return false }
                if ep.normalizedHost.hasSuffix(".ts.net") { return true }
                return tailscaleUp
            }
            // Probe Tailscale IPv4 (`100.64.0.0/10`) and MagicDNS (`*.ts.net`) ahead of Tailscale
            // IPv6 (`fd7a:115c:a1e0::/48`) even if an earlier race stored IPv6 at `knownAddresses[0]`,
            // avoiding `utun` `1,280 B` IPv6 header overhead whenever IPv4 is reachable.
            let candidates = matchingTailscale.filter { !$0.isTailscaleIPv6 }
                + matchingTailscale.filter(\.isTailscaleIPv6)
            guard !candidates.isEmpty else {
                reachableEndpoints.removeValue(forKey: saved.id)
                continue
            }

            let pin = Self.pinnedFingerprint(for: saved, knownHosts: knownHosts)
            guard !pin.isEmpty else {
                reachableEndpoints.removeValue(forKey: saved.id)
                continue
            }

            guard launched < Self.maxConcurrentProbes else { continue }
            launched += 1
            inFlightHostIDs.insert(saved.id)
            probeCandidatesSequentially(
                hostID: saved.id,
                candidates: candidates,
                index: 0,
                pin: pin,
                generation: currentGen
            )
        }
    }

    private static func pinnedFingerprint(for saved: SavedHost, knownHosts: KnownHosts) -> String {
        if let fp = saved.fingerprint, !fp.isEmpty { return fp }
        if let fp = SavedHost.normalizeFingerprint(saved.pinnedKey) { return fp }
        for ep in saved.knownAddresses {
            if let fp = SavedHost.normalizeFingerprint(knownHosts.fingerprint(host: ep.host, port: ep.port)) {
                return fp
            }
        }
        return ""
    }

    private func probeCandidatesSequentially(
        hostID: UUID,
        candidates: [HostEndpoint],
        index: Int,
        pin: String,
        generation expectedGen: UInt64
    ) {
        guard index < candidates.count else {
            inFlightHostIDs.remove(hostID)
            if expectedGen == generation {
                reachableEndpoints.removeValue(forKey: hostID)
            }
            return
        }
        let ep = candidates[index]
        let timeout = probeTimeout
        probe(ep, pin, 0, timeout) { [weak self] outcome in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.generation == expectedGen else { return }
                    let ok = outcome.response != nil
                        && !outcome.hostKeyMismatch
                        && outcome.hostFingerprint == pin
                    if ok {
                        self.inFlightHostIDs.remove(hostID)
                        if self.reachableEndpoints[hostID] != ep {
                            self.reachableEndpoints[hostID] = ep
                        }
                    } else {
                        self.probeCandidatesSequentially(
                            hostID: hostID,
                            candidates: candidates,
                            index: index + 1,
                            pin: pin,
                            generation: expectedGen
                        )
                    }
                }
            }
        }
    }
}

// MARK: - Multi-Endpoint Dial Failover & 150 ms LAN-Head-Start Race

/// Pure candidate planner and preflight racer for connecting and reconnecting across
/// physical LAN (`IP_BOUND_IF`) and Tailscale (`utun*`) endpoints.
public enum HostDialPlan {
    public struct Candidate: Equatable, Hashable, Sendable {
        public var endpoint: HostEndpoint
        /// Non-zero physical NIC index (`IP_BOUND_IF` / `IPV6_BOUND_IF`) for direct LAN; `0` for Tailscale/WAN.
        public var boundInterfaceIndex: UInt32
        public var isTailscale: Bool

        public init(endpoint: HostEndpoint, boundInterfaceIndex: UInt32 = 0, isTailscale: Bool = false) {
            self.endpoint = endpoint
            self.boundInterfaceIndex = boundInterfaceIndex
            self.isTailscale = isTailscale
        }
    }

    public enum SelectOutcome: Equatable, Sendable {
        case selected(Candidate)
        case hostKeyMismatch(endpoint: HostEndpoint, expected: String, presented: String?)
    }

    /// Builds an ordered, deduplicated list of dial candidates for `requested` (and its `savedHost`
    /// fallback addresses, if any). Direct-LAN candidates receive the matching local physical NIC's
    /// `boundInterfaceIndex` so probes and dials bypass `utun*` VPN / Tailscale default routes.
    public static func candidates(
        requested: HostEndpoint,
        savedHost: SavedHost?,
        nearbyHost: NearbyHost?,
        verifiedTailnet: HostEndpoint? = nil,
        physicalInterfaces: [NetworkEndpoints.PhysicalLANInterface] = NetworkEndpoints.activePhysicalLANInterfaces(),
        hasLocalTailscale: Bool = NetworkEndpoints.hasActiveTailscaleInterface()
    ) -> [Candidate] {
        var out: [Candidate] = []
        var seen = Set<String>()

        func makeCandidate(_ ep: HostEndpoint) -> Candidate {
            let tailscale = ep.isTailscale
            let ifIndex: UInt32 = (!tailscale && ep.isDirectLAN)
                ? NetworkEndpoints.preferredPhysicalInterfaceIndex(forHost: ep.host, in: physicalInterfaces)
                : 0
            return Candidate(endpoint: ep, boundInterfaceIndex: ifIndex, isTailscale: tailscale)
        }

        func append(_ ep: HostEndpoint) {
            guard !ep.host.isEmpty, ep.port > 0 else { return }
            if seen.insert(ep.normalizedKey).inserted {
                out.append(makeCandidate(ep))
            }
        }

        let hasPhysicalLAN = !physicalInterfaces.isEmpty

        // 1. Prefer any same-L2-subnet direct-LAN IPv4 literal from `requested` or `savedHost`
        //    first: an `IP_BOUND_IF` literal dials in 1 RTT with zero mDNS `getaddrinfo` wait,
        //    so a fast home LAN wins before secondary candidates even launch.
        func isSameSubnetIPv4Literal(_ ep: HostEndpoint) -> Bool {
            guard ep.isDirectLAN, !ep.isLocalBonjour,
                  let targetV4 = NetworkEndpoints.parseIPv4HostOrder(ep.host) else { return false }
            return physicalInterfaces.contains { nic in
                nic.ipv4Addresses.contains { ($0.address & $0.netmask) == (targetV4 & $0.netmask) }
            }
        }
        if hasPhysicalLAN {
            if isSameSubnetIPv4Literal(requested) {
                append(requested)
            }
            if let saved = savedHost {
                for ep in saved.knownAddresses where isSameSubnetIPv4Literal(ep) {
                    append(ep)
                }
            }
        }

        // 2. Live local Bonjour discovery comes next when present (handles DHCP renumbering).
        if let nb = nearbyHost {
            append(HostEndpoint(host: nb.host, port: nb.port))
        }

        func appendTailscaleOrdered(_ endpoints: [HostEndpoint]) {
            for ep in endpoints where ep.isTailscale && !ep.isTailscaleIPv6 {
                append(ep)
            }
            for ep in endpoints where ep.isTailscaleIPv6 {
                append(ep)
            }
        }

        // 3. The explicitly requested / effective endpoint (unless it's `.local` while we have
        //    zero physical LAN interfaces up and an off-LAN fallback exists). If `requested` is
        //    a Tailscale IPv6 literal while a known Tailscale IPv4 / `.ts.net` endpoint exists for
        //    the same Host, order IPv4 ahead of IPv6 so dual-stack Tailnets prefer IPv4's extra
        //    20 B of `utun` MTU headroom.
        let skipUnreachableBonjourFirst = requested.isLocalBonjour
            && nearbyHost == nil
            && !hasPhysicalLAN
            && (savedHost?.knownAddresses.contains(where: { !$0.isLocalBonjour }) == true)
        if !skipUnreachableBonjourFirst {
            if requested.isTailscaleIPv6 {
                if let verifiedTailnet, verifiedTailnet.isTailscale, !verifiedTailnet.isTailscaleIPv6 {
                    append(verifiedTailnet)
                }
                if let saved = savedHost {
                    for ep in saved.knownAddresses where ep.isTailscale && !ep.isTailscaleIPv6 {
                        append(ep)
                    }
                }
            }
            append(requested)
        }

        if let saved = savedHost {
            if let verifiedTailnet {
                if verifiedTailnet.isTailscaleIPv6 {
                    for ep in saved.knownAddresses where ep.isTailscale && !ep.isTailscaleIPv6 {
                        append(ep)
                    }
                }
                append(verifiedTailnet)
            }
            if hasPhysicalLAN && nearbyHost != nil {
                // On LAN: direct LAN literals first, then Tailscale fallbacks (IPv4 before IPv6).
                for ep in saved.knownAddresses where ep.isDirectLAN && !ep.isLocalBonjour {
                    append(ep)
                }
                appendTailscaleOrdered(saved.knownAddresses)
            } else if hasLocalTailscale {
                // Off-LAN (Bonjour absent) with active Tailscale: prioritize Tailscale fallbacks
                // (IPv4 before IPv6) ahead of unverified private LAN literals, then LAN & `.local`.
                appendTailscaleOrdered(saved.knownAddresses)
                if hasPhysicalLAN {
                    for ep in saved.knownAddresses where ep.isDirectLAN && !ep.isLocalBonjour {
                        append(ep)
                    }
                }
            } else if hasPhysicalLAN {
                for ep in saved.knownAddresses where ep.isDirectLAN && !ep.isLocalBonjour {
                    append(ep)
                }
                appendTailscaleOrdered(saved.knownAddresses)
            }
            for ep in saved.knownAddresses where !ep.isTailscaleIPv6 {
                append(ep)
            }
            for ep in saved.knownAddresses where ep.isTailscaleIPv6 {
                append(ep)
            }
        }

        if out.isEmpty {
            append(requested)
        }
        return out
    }

    /// Picks the fallback candidate for 1-based `attempt` during `ReconnectPolicy` retries,
    /// rotating across all known endpoints so reconnects never stall on one dead interface.
    /// `lastWorking`, the address that carried the session just lost, goes first: `candidates` puts
    /// LAN addresses ahead of it, and dialing a dead one costs the whole connect timeout.
    public static func candidate(forAttempt attempt: Int, in candidates: [Candidate],
                                 lastWorking: HostEndpoint? = nil) -> Candidate? {
        guard !candidates.isEmpty else { return nil }
        let idx = (max(1, attempt) - 1) % candidates.count
        guard let lastWorking,
              let first = candidates.firstIndex(where: { $0.endpoint.normalizedKey == lastWorking.normalizedKey })
        else { return candidates[idx] }
        // The rest keep their order behind it.
        return candidates[idx == 0 ? first : idx <= first ? idx - 1 : idx]
    }

    /// Runs `work` after `seconds`, unless it was cancelled by then.
    public typealias TimerFn = @Sendable (_ seconds: Double, _ work: DispatchWorkItem) -> Void

    public static let dispatchTimer: TimerFn = { seconds, work in
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + seconds, execute: work)
    }

    /// A LAN round trip this short is taken at once. Of 20 probes each, 14 over Ethernet were under
    /// it (median 1.5 ms), and none to the same Host's Wi-Fi address (4.3 ms and up, median 5.6 ms).
    static let promptLANRTTUS: UInt64 = 2_000
    /// How long a slower LAN winner waits for the others to answer. A wired probe takes 16–46 ms,
    /// most of it the handshake's signatures.
    static let lanRecheckSeconds = 0.06

    /// Races multiple candidate endpoints with a 150 ms direct-LAN head-start using 1-RTT
    /// full-MTU (`1,200 B`) `SignInClient(.query)` probes before opening the session transport,
    /// staggering secondary LAN candidates and cancelling losing in-flight probes and timers as
    /// soon as a winner finishes (or when the returned cancellation closure is invoked).
    /// Falls back cleanly to `candidate(forAttempt:in:lastWorking:)` if the Host is an older
    /// pre-`26.12.7` build without `glassact-signin` or if all preflight probes time out (§12).
    ///
    /// The first answer wins, with one exception: the order and timing of the probes can favour the
    /// slower of a Host's LAN paths. Its Wi-Fi address may come first in the list, or the wired
    /// probe may be lost because the Host isn't listening yet (QUIC resends it only after 1 s). So
    /// when a LAN path answers first with a round trip over `promptLANRTTUS`, every other LAN
    /// literal that hasn't answered is probed, once more or for the first time, for up to
    /// `lanRecheckSeconds`, and the shortest round trip wins.
    /// `schedule` runs the race's timers; tests pass a clock they advance by hand.
    @discardableResult
    public static func selectBestCandidate(
        candidates: [Candidate],
        pinnedFingerprint: String,
        fallbackAttempt: Int = 1,
        lastWorking: HostEndpoint? = nil,
        lanHeadStartSeconds: Double = 0.15,
        tailscaleIPv6DelaySeconds: Double = 0.05,
        probeTimeoutSeconds: Double = 1.4,
        probe: EndpointProbeFn? = nil,
        cancellableProbe: CancellableEndpointProbeFn? = nil,
        schedule: @escaping TimerFn = HostDialPlan.dispatchTimer,
        completion: @escaping @MainActor (SelectOutcome) -> Void
    ) -> (@Sendable () -> Void) {
        guard let fallback = candidate(forAttempt: fallbackAttempt, in: candidates, lastWorking: lastWorking) else {
            return {}
        }
        let runProbe: CancellableEndpointProbeFn
        if let cancellableProbe {
            runProbe = cancellableProbe
        } else if let probe {
            runProbe = { ep, pin, ifIdx, timeout, done in
                probe(ep, pin, ifIdx, timeout, done)
                return {}
            }
        } else {
            DispatchQueue.main.async { MainActor.assumeIsolated { completion(.selected(fallback)) } }
            return {}
        }
        let pin = QUICIdentity.normalize(pinnedFingerprint)
        guard candidates.count > 1, !pin.isEmpty else {
            DispatchQueue.main.async { MainActor.assumeIsolated { completion(.selected(fallback)) } }
            return {}
        }

        let lanCandidates = candidates.filter { !$0.isTailscale }
        let tailscaleCandidates = candidates.filter(\.isTailscale)
        let primaryTailscaleCandidates = tailscaleCandidates.filter { !$0.endpoint.isTailscaleIPv6 }
        let ipv6TailscaleCandidates = tailscaleCandidates.filter(\.endpoint.isTailscaleIPv6)
        let delayTailscale = !lanCandidates.isEmpty && !tailscaleCandidates.isEmpty && lanHeadStartSeconds > 0
        let delayTailscaleIPv6 = !primaryTailscaleCandidates.isEmpty
            && !ipv6TailscaleCandidates.isEmpty
            && tailscaleIPv6DelaySeconds > 0
        let staggerLAN = lanCandidates.count > 1 && lanHeadStartSeconds > 0
        let lanStaggerSeconds = staggerLAN
            ? min(0.035, max(0.005, (lanHeadStartSeconds * 0.75) / Double(lanCandidates.count - 1)))
            : 0

        final class RaceState: @unchecked Sendable {
            let lock = NSLock()
            var finished = false
            var remaining: Int
            var lanRemaining: Int
            var primaryTailscaleRemaining: Int
            var nextLANIndex = 0
            var tailscaleLaunched = false
            var tailscaleIPv6Launched = false
            var nextProbeID = 0
            var activeProbeIDs = Set<Int>()
            /// Probes the recheck dropped before their cancel closure was stored.
            var droppedProbeIDs = Set<Int>()
            var inFlightCancels: [Int: @Sendable () -> Void] = [:]
            var lanStaggerWork: DispatchWorkItem?
            var tailscaleWork: DispatchWorkItem?
            var tailscaleIPv6Work: DispatchWorkItem?
            var mismatch: (endpoint: HostEndpoint, presented: String?)?
            /// LAN probes not answered yet, by probe ID, as indices into `lanCandidates`.
            var silentLAN: [Int: Int] = [:]
            /// LAN addresses with no outcome yet, probed or not, as indices into `lanCandidates`.
            var unansweredLAN: Set<Int>
            /// LAN addresses probed but silent when the first answer came (for the log).
            var silentAtFirstAnswer: [Int] = []
            /// Set while a slower LAN winner waits for the recheck: the best answer so far.
            var best: (candidate: Candidate, rttUS: UInt64)?
            var recheckRemaining = 0
            var recheckWork: DispatchWorkItem?
            /// The first round is still open: nobody has won it, and nobody cancelled.
            var isRacing: Bool { !finished && best == nil }

            init(total: Int, lanTotal: Int, primaryTailscaleTotal: Int) {
                self.remaining = total
                self.lanRemaining = lanTotal
                self.unansweredLAN = Set(0..<lanTotal)
                self.primaryTailscaleRemaining = primaryTailscaleTotal
            }

            func stopAllPendingLocked() -> [@Sendable () -> Void] {
                lanStaggerWork?.cancel()
                lanStaggerWork = nil
                tailscaleWork?.cancel()
                tailscaleWork = nil
                tailscaleIPv6Work?.cancel()
                tailscaleIPv6Work = nil
                recheckWork?.cancel()
                recheckWork = nil
                let cancels = Array(inFlightCancels.values)
                inFlightCancels.removeAll()
                return cancels
            }
        }

        let state = RaceState(
            total: candidates.count,
            lanTotal: lanCandidates.count,
            primaryTailscaleTotal: primaryTailscaleCandidates.count
        )

        let startedNS = DispatchTime.now().uptimeNanoseconds

        @Sendable func finish(with winner: Candidate, rttUS: UInt64?, silentLAN: [Int], rechecked: Bool) {
            let ms = Double(DispatchTime.now().uptimeNanoseconds - startedNS) / 1_000_000
            SessionLog.shared.write("dial_race", "winner=\(winner.endpoint.normalizedKey)"
                + " rtt_us=\(rttUS.map(String.init) ?? "-") ms=\(String(format: "%.0f", ms))"
                + " rechecked=\(rechecked ? 1 : 0)"
                + " silent=\(silentLAN.map { lanCandidates[$0].endpoint.normalizedKey }.joined(separator: ","))"
                + " order=\(candidates.map(\.endpoint.normalizedKey).joined(separator: ","))")
            DispatchQueue.main.async {
                MainActor.assumeIsolated { completion(.selected(winner)) }
            }
        }

        /// Ends the recheck with the best answer so far.
        @Sendable func finishRecheck() {
            let ended: (best: (candidate: Candidate, rttUS: UInt64), silent: [Int], cancels: [@Sendable () -> Void])? =
                state.lock.withLock {
                    guard !state.finished, let best = state.best else { return nil }
                    state.finished = true
                    return (best, state.silentAtFirstAnswer, state.stopAllPendingLocked())
                }
            guard let ended else { return }
            for cancel in ended.cancels { cancel() }
            finish(with: ended.best.candidate, rttUS: ended.best.rttUS, silentLAN: ended.silent, rechecked: true)
        }

        @Sendable func recheck(_ cand: Candidate) {
            let probeID: Int? = state.lock.withLock {
                guard !state.finished else { return nil }
                let id = state.nextProbeID
                state.nextProbeID += 1
                state.activeProbeIDs.insert(id)
                return id
            }
            guard let probeID else { return }
            let cancelFn = runProbe(cand.endpoint, pin, cand.boundInterfaceIndex, probeTimeoutSeconds) { outcome in
                let done: Bool = state.lock.withLock {
                    state.inFlightCancels.removeValue(forKey: probeID)
                    guard state.activeProbeIDs.remove(probeID) != nil, !state.finished,
                          let best = state.best else { return false }
                    state.recheckRemaining -= 1
                    if outcome.response != nil && !outcome.hostKeyMismatch && outcome.hostFingerprint == pin,
                       let rtt = outcome.rttUS, rtt < best.rttUS {
                        state.best = (cand, rtt)
                        if rtt <= promptLANRTTUS { return true }
                    }
                    return state.recheckRemaining <= 0
                }
                if done { finishRecheck() }
            }
            keepCancel(cancelFn, forProbe: probeID)
        }

        /// Keeps a launched probe's cancel closure, or runs it if the probe was dropped meanwhile.
        @Sendable func keepCancel(_ cancelFn: @escaping @Sendable () -> Void, forProbe probeID: Int) {
            let cancelNow: Bool = state.lock.withLock {
                if state.droppedProbeIDs.remove(probeID) != nil { return true }
                guard state.activeProbeIDs.contains(probeID) else { return false } // already answered
                if state.finished {
                    state.activeProbeIDs.remove(probeID)
                    return true
                }
                state.inFlightCancels[probeID] = cancelFn
                return false
            }
            if cancelNow { cancelFn() }
        }

        @Sendable func launch(_ cand: Candidate, lanIndex: Int? = nil) {
            let probeID: Int? = state.lock.withLock {
                guard state.isRacing else { return nil }
                let id = state.nextProbeID
                state.nextProbeID += 1
                state.activeProbeIDs.insert(id)
                state.silentLAN[id] = lanIndex
                return id
            }
            guard let probeID else { return }

            let cancelFn = runProbe(cand.endpoint, pin, cand.boundInterfaceIndex, probeTimeoutSeconds) { outcome in
                enum Action {
                    case none
                    case advance(lan: Bool, tailscale: Bool, tailscaleIPv6: Bool)
                    case win(Candidate, silentLAN: [Int], [@Sendable () -> Void])
                    case recheck([Candidate], [@Sendable () -> Void])
                    case allFailed((endpoint: HostEndpoint, presented: String?)?, [@Sendable () -> Void])
                }
                let action: Action = state.lock.withLock {
                    state.activeProbeIDs.remove(probeID)
                    state.inFlightCancels.removeValue(forKey: probeID)
                    state.silentLAN.removeValue(forKey: probeID)
                    guard state.isRacing else { return .none }
                    if let lanIndex { state.unansweredLAN.remove(lanIndex) }
                    if outcome.response != nil && !outcome.hostKeyMismatch && outcome.hostFingerprint == pin {
                        state.silentAtFirstAnswer = state.silentLAN.values.sorted()
                        // `lanCandidates` also holds internet hostnames: a win there is taken at once.
                        if cand.endpoint.isDirectLAN, let rtt = outcome.rttUS, rtt > promptLANRTTUS {
                            // Not `.local` names: they resolve to an address already in the list, slowly.
                            let others = state.unansweredLAN.sorted().filter {
                                let endpoint = lanCandidates[$0].endpoint
                                return endpoint.isDirectLAN && !endpoint.isLocalBonjour
                            }
                            if !others.isEmpty {
                                state.best = (cand, rtt)
                                state.recheckRemaining = others.count
                                let cancels = state.stopAllPendingLocked()
                                state.droppedProbeIDs = state.activeProbeIDs
                                state.activeProbeIDs.removeAll()
                                state.silentLAN.removeAll()
                                let work = DispatchWorkItem { finishRecheck() }
                                state.recheckWork = work
                                schedule(lanRecheckSeconds, work)
                                return .recheck(others.map { lanCandidates[$0] }, cancels)
                            }
                        }
                        state.finished = true
                        let cancels = state.stopAllPendingLocked()
                        return .win(cand, silentLAN: state.silentAtFirstAnswer, cancels)
                    }
                    if outcome.hostKeyMismatch, state.mismatch == nil {
                        // Only treat a Tailscale mismatch (or sole mismatch when no candidate answers)
                        // as terminal after all other candidates finish, because a private LAN IP like
                        // 192.168.1.10 on a foreign Wi-Fi could belong to a different machine!
                        if cand.isTailscale {
                            state.mismatch = (cand.endpoint, outcome.hostFingerprint)
                        }
                    }
                    state.remaining -= 1
                    var shouldAdvanceLAN = false
                    var shouldAdvanceTailscale = false
                    var shouldAdvanceTailscaleIPv6 = false
                    if !cand.isTailscale {
                        state.lanRemaining = max(0, state.lanRemaining - 1)
                        if state.nextLANIndex < lanCandidates.count {
                            shouldAdvanceLAN = true
                        }
                        if state.lanRemaining == 0 && !state.tailscaleLaunched && !tailscaleCandidates.isEmpty {
                            shouldAdvanceTailscale = true
                        }
                    } else if !cand.endpoint.isTailscaleIPv6 {
                        state.primaryTailscaleRemaining = max(0, state.primaryTailscaleRemaining - 1)
                        if state.primaryTailscaleRemaining == 0
                            && !state.tailscaleIPv6Launched
                            && !ipv6TailscaleCandidates.isEmpty {
                            shouldAdvanceTailscaleIPv6 = true
                        }
                    }
                    if state.remaining <= 0 {
                        state.finished = true
                        let cancels = state.stopAllPendingLocked()
                        return .allFailed(state.mismatch, cancels)
                    }
                    if shouldAdvanceLAN || shouldAdvanceTailscale || shouldAdvanceTailscaleIPv6 {
                        return .advance(
                            lan: shouldAdvanceLAN,
                            tailscale: shouldAdvanceTailscale,
                            tailscaleIPv6: shouldAdvanceTailscaleIPv6
                        )
                    }
                    return .none
                }

                switch action {
                case .none:
                    break
                case let .advance(lan, tailscale, tailscaleIPv6):
                    if lan {
                        launchNextStaggeredLAN()
                    }
                    if tailscale {
                        launchTailscaleIfNeeded()
                    }
                    if tailscaleIPv6 {
                        launchTailscaleIPv6IfNeeded()
                    }
                case let .win(winner, silentLAN, cancels):
                    for cancel in cancels { cancel() }
                    finish(with: winner, rttUS: outcome.rttUS, silentLAN: silentLAN, rechecked: false)
                case let .recheck(others, cancels):
                    for cancel in cancels { cancel() }
                    for cand in others { recheck(cand) }
                case let .allFailed(mismatch, cancels):
                    for cancel in cancels { cancel() }
                    DispatchQueue.main.async {
                        MainActor.assumeIsolated {
                            if let mismatch {
                                completion(.hostKeyMismatch(
                                    endpoint: mismatch.endpoint,
                                    expected: pin,
                                    presented: mismatch.presented
                                ))
                            } else {
                                SessionLog.shared.write(
                                    "dial_race", "winner=- fallback=\(fallback.endpoint.normalizedKey)")
                                completion(.selected(fallback))
                            }
                        }
                    }
                }
            }

            keepCancel(cancelFn, forProbe: probeID)
        }

        @Sendable func scheduleLANStaggerLocked() {
            state.lanStaggerWork?.cancel()
            state.lanStaggerWork = nil
            guard state.isRacing, state.nextLANIndex < lanCandidates.count else { return }
            let work = DispatchWorkItem {
                launchNextStaggeredLAN()
            }
            state.lanStaggerWork = work
            schedule(lanStaggerSeconds, work)
        }

        @Sendable func launchNextStaggeredLAN() {
            let next: Int? = state.lock.withLock {
                guard state.isRacing, state.nextLANIndex < lanCandidates.count else {
                    state.lanStaggerWork?.cancel()
                    state.lanStaggerWork = nil
                    return nil
                }
                let index = state.nextLANIndex
                state.nextLANIndex += 1
                scheduleLANStaggerLocked()
                return index
            }
            if let next {
                launch(lanCandidates[next], lanIndex: next)
            }
        }

        @Sendable func launchTailscaleIPv6IfNeeded() {
            let shouldLaunch: Bool = state.lock.withLock {
                guard state.isRacing, !state.tailscaleIPv6Launched else { return false }
                state.tailscaleIPv6Launched = true
                state.tailscaleIPv6Work?.cancel()
                state.tailscaleIPv6Work = nil
                return true
            }
            guard shouldLaunch else { return }
            for cand in ipv6TailscaleCandidates {
                launch(cand)
            }
        }

        @Sendable func launchTailscaleIfNeeded() {
            let shouldLaunch: Bool = state.lock.withLock {
                guard state.isRacing, !state.tailscaleLaunched else { return false }
                state.tailscaleLaunched = true
                state.tailscaleWork?.cancel()
                state.tailscaleWork = nil
                if !delayTailscaleIPv6 {
                    state.tailscaleIPv6Launched = true
                }
                return true
            }
            guard shouldLaunch else { return }
            if delayTailscaleIPv6 {
                for cand in primaryTailscaleCandidates {
                    launch(cand)
                }
                state.lock.withLock {
                    guard state.isRacing, !state.tailscaleIPv6Launched else { return }
                    let work = DispatchWorkItem {
                        launchTailscaleIPv6IfNeeded()
                    }
                    state.tailscaleIPv6Work = work
                    schedule(tailscaleIPv6DelaySeconds, work)
                }
            } else {
                for cand in tailscaleCandidates {
                    launch(cand)
                }
            }
        }

        if staggerLAN {
            launchNextStaggeredLAN()
        } else {
            state.lock.withLock { state.nextLANIndex = lanCandidates.count }
            for (index, cand) in lanCandidates.enumerated() {
                launch(cand, lanIndex: index)
            }
        }

        if delayTailscale {
            state.lock.withLock {
                guard state.isRacing, !state.tailscaleLaunched else { return }
                let work = DispatchWorkItem {
                    launchTailscaleIfNeeded()
                }
                state.tailscaleWork = work
                schedule(lanHeadStartSeconds, work)
            }
        } else {
            launchTailscaleIfNeeded()
        }

        return {
            let cancels: [@Sendable () -> Void] = state.lock.withLock {
                guard !state.finished else { return [] }
                state.finished = true
                return state.stopAllPendingLocked()
            }
            for cancel in cancels { cancel() }
        }
    }
}

// MARK: - Automatic Mid-Session Tailnet -> Direct LAN Cutover

/// Session-scoped path upgrade monitor: active ONLY while a live session runs over a Tailscale
/// endpoint (`activeEndpoint.isTailscale == true`). Watches local physical NIC changes, live
/// Bonjour discoveries, and `HOST_ENDPOINTS` (`0x25`); probes candidate LAN endpoints pinned to
/// physical NICs (`IP_BOUND_IF` + full-MTU `1,200 B` 1-RTT `.query`), and seamlessly migrates
/// the active QUIC transport once a lower-RTT pinned Host answers on direct LAN (`INV-10`).
@MainActor
public final class SessionPathMonitor {
    /// Maximum probe RTT (`25 ms`) always considered direct LAN even when current tunnel RTT isn't sampled yet.
    public static let directLANMaxRTTUS: UInt64 = 25_000
    public static let probeTimeoutSeconds: Double = 1.5
    public static let pathSettleDelaySeconds: Double = 0.4

    public private(set) var activeEndpoint: HostEndpoint
    public private(set) var isMonitoring = false

    private let hostFingerprint: String
    private let probe: EndpointProbeFn
    private let physicalInterfacesProvider: @Sendable () -> [NetworkEndpoints.PhysicalLANInterface]
    private let currentRTTProvider: @MainActor () -> UInt64?
    private let migrateTransport: @MainActor (
        _ endpoint: HostEndpoint,
        _ boundInterfaceIndex: UInt32,
        _ completion: @escaping @MainActor (Bool) -> Void
    ) -> Void
    private let onCutover: @MainActor (_ newEndpoint: HostEndpoint, _ probeRTTUS: UInt64?) -> Void

    private let monitorQueue = DispatchQueue(label: "glassact.viewer.sessionpath", qos: .utility)
    private var pathMonitor: NWPathMonitor?
    private var settleWork: DispatchWorkItem?
    private var knownLANEndpoints: [HostEndpoint] = []
    private var nearbyEndpoint: HostEndpoint?
    /// `(physicalInterfaceSignature + "|" + endpoint.normalizedKey)` already probed on the current LAN,
    /// ensuring zero repeated probe polling on a foreign Wi-Fi (`INV-10`).
    private var probedOnCurrentNetwork: Set<String> = []
    private var lastNetworkSignature = ""
    private var probeInFlight = false
    private var migrationInFlight = false
    private var generation: UInt64 = 0

    public init(
        activeEndpoint: HostEndpoint,
        hostFingerprint: String,
        initialKnownAddresses: [HostEndpoint] = [],
        probe: @escaping EndpointProbeFn,
        physicalInterfacesProvider: @escaping @Sendable () -> [NetworkEndpoints.PhysicalLANInterface] = {
            NetworkEndpoints.activePhysicalLANInterfaces()
        },
        currentRTTProvider: @escaping @MainActor () -> UInt64?,
        migrateTransport: @escaping @MainActor (
            _ endpoint: HostEndpoint,
            _ boundInterfaceIndex: UInt32,
            _ completion: @escaping @MainActor (Bool) -> Void
        ) -> Void,
        onCutover: @escaping @MainActor (_ newEndpoint: HostEndpoint, _ probeRTTUS: UInt64?) -> Void
    ) {
        self.activeEndpoint = activeEndpoint
        self.hostFingerprint = QUICIdentity.normalize(hostFingerprint)
        self.probe = probe
        self.physicalInterfacesProvider = physicalInterfacesProvider
        self.currentRTTProvider = currentRTTProvider
        self.migrateTransport = migrateTransport
        self.onCutover = onCutover
        mergeLANEndpoints(initialKnownAddresses)
    }

    /// Starts watching for direct-LAN availability if and only if the active session is on Tailscale
    /// and the Host's 64-hex fingerprint is known (`0` monitors/timers when already on direct LAN).
    public func start(installSystemPathMonitor: Bool = true) {
        guard activeEndpoint.isTailscale, hostFingerprint.count == 64, !isMonitoring else { return }
        isMonitoring = true
        generation &+= 1
        let activeGen = generation

        if installSystemPathMonitor {
            let monitor = NWPathMonitor()
            monitor.pathUpdateHandler = { [weak self] _ in
                DispatchQueue.main.async {
                    MainActor.assumeIsolated {
                        guard let self, self.isMonitoring, self.generation == activeGen else { return }
                        self.scheduleEvaluate(after: Self.pathSettleDelaySeconds)
                    }
                }
            }
            pathMonitor = monitor
            monitor.start(queue: monitorQueue)
        }

        scheduleEvaluate(after: 1.0)
    }

    public func stop() {
        isMonitoring = false
        generation &+= 1
        probeInFlight = false
        migrationInFlight = false
        settleWork?.cancel()
        settleWork = nil
        pathMonitor?.cancel()
        pathMonitor = nil
    }

    /// Feeds newly advertised `HOST_ENDPOINTS` (`0x25`) from the Host and evaluates LAN cutover if needed.
    public func noteAdvertisedEndpoints(_ advertised: [WireHostEndpoint]) {
        let converted = advertised
            .filter { $0.kind != HostEndpointKind.tailscale && $0.port > 0 && ControlMessage.isSafeEndpointHost($0.host) }
            .map { HostEndpoint(host: $0.host, port: $0.port) }
        let before = knownLANEndpoints
        mergeLANEndpoints(converted)
        if isMonitoring, knownLANEndpoints != before {
            evaluateNow()
        }
    }

    /// Feeds a live Bonjour discovery matching this Host and evaluates LAN cutover immediately.
    public func noteMatchedNearbyHost(_ nearby: NearbyHost?) {
        let next = nearby.map { HostEndpoint(host: $0.host, port: $0.port) }
        guard next != nearbyEndpoint else { return }
        nearbyEndpoint = next
        if isMonitoring, next != nil {
            evaluateNow()
        }
    }

    private func mergeLANEndpoints(_ list: [HostEndpoint]) {
        var seen = Set(knownLANEndpoints.map(\.normalizedKey))
        for ep in list where ep.isDirectLAN && !ep.isTailscale && ep.port > 0 {
            if seen.insert(ep.normalizedKey).inserted {
                knownLANEndpoints.append(ep)
            }
        }
    }

    private func scheduleEvaluate(after delay: Double) {
        settleWork?.cancel()
        let activeGen = generation
        let work = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated {
                guard let self, self.isMonitoring, self.generation == activeGen else { return }
                self.evaluateNow()
            }
        }
        settleWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + delay, execute: work)
    }

    /// Evaluates physical NICs and probes unvisited direct-LAN candidates once per network signature.
    public func evaluateNow() {
        guard isMonitoring, activeEndpoint.isTailscale, !probeInFlight, !migrationInFlight else { return }
        let physical = physicalInterfacesProvider()
        guard !physical.isEmpty else { return }

        let sig = Self.networkSignature(for: physical)
        if sig != lastNetworkSignature {
            lastNetworkSignature = sig
            probedOnCurrentNetwork.removeAll()
        }

        // Order candidates: live Bonjour match, same-L2-subnet LAN IPv4s, other LAN IPv4/IPv6s, `.local`.
        var ordered: [(endpoint: HostEndpoint, ifIndex: UInt32)] = []
        var seen = Set<String>()

        func consider(_ ep: HostEndpoint) {
            guard ep.isDirectLAN, !ep.isTailscale else { return }
            let ifIdx = NetworkEndpoints.preferredPhysicalInterfaceIndex(forHost: ep.host, in: physical)
            // Strict requirement: must bind to a real physical NIC (`ifIdx > 0`) so a probe can
            // NEVER route through a Tailscale `utun*` subnet router and masquerade as direct LAN.
            guard ifIdx > 0 else { return }
            let probeKey = "\(sig)|\(ep.normalizedKey)"
            guard !probedOnCurrentNetwork.contains(probeKey) else { return }
            if seen.insert(ep.normalizedKey).inserted {
                ordered.append((ep, ifIdx))
            }
        }

        if let nb = nearbyEndpoint {
            consider(nb)
        }
        for ep in knownLANEndpoints where !ep.isLocalBonjour {
            if let v4 = NetworkEndpoints.parseIPv4HostOrder(ep.host),
               physical.contains(where: { nic in
                   nic.ipv4Addresses.contains { ($0.address & $0.netmask) == (v4 & $0.netmask) }
               }) {
                consider(ep)
            }
        }
        for ep in knownLANEndpoints where !ep.isLocalBonjour {
            consider(ep)
        }
        for ep in knownLANEndpoints where ep.isLocalBonjour {
            consider(ep)
        }

        guard !ordered.isEmpty else { return }
        probeInFlight = true
        probeNextCandidate(ordered, index: 0, networkSignature: sig, generation: generation)
    }

    private static func networkSignature(for physical: [NetworkEndpoints.PhysicalLANInterface]) -> String {
        physical.map { nic in
            let v4s = nic.ipv4Addresses.map { "\($0.text)/\($0.netmask)" }.joined(separator: ",")
            return "\(nic.name)#\(nic.index)[\(v4s);v6=\(nic.hasIPv6 ? 1 : 0)]"
        }.joined(separator: ";")
    }

    private func probeNextCandidate(
        _ candidates: [(endpoint: HostEndpoint, ifIndex: UInt32)],
        index: Int,
        networkSignature: String,
        generation expectedGen: UInt64
    ) {
        guard isMonitoring, expectedGen == generation else {
            probeInFlight = false
            return
        }
        guard index < candidates.count else {
            probeInFlight = false
            return
        }
        let item = candidates[index]
        probedOnCurrentNetwork.insert("\(networkSignature)|\(item.endpoint.normalizedKey)")

        probe(item.endpoint, hostFingerprint, item.ifIndex, Self.probeTimeoutSeconds) { [weak self] outcome in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.isMonitoring, self.generation == expectedGen else { return }
                    let authenticated = outcome.response != nil
                        && !outcome.hostKeyMismatch
                        && outcome.hostFingerprint == self.hostFingerprint
                    let fasterOrDirectLAN: Bool = {
                        guard let probeRTT = outcome.rttUS else { return true }
                        if probeRTT <= Self.directLANMaxRTTUS { return true }
                        if let curRTT = self.currentRTTProvider(), curRTT > 0 {
                            return probeRTT + 2_000 < curRTT
                        }
                        return false
                    }()

                    guard authenticated && fasterOrDirectLAN else {
                        self.probeNextCandidate(
                            candidates,
                            index: index + 1,
                            networkSignature: networkSignature,
                            generation: expectedGen
                        )
                        return
                    }

                    self.probeInFlight = false
                    self.migrationInFlight = true
                    let probeRTT = outcome.rttUS
                    self.migrateTransport(item.endpoint, item.ifIndex) { [weak self] migrated in
                        guard let self, self.generation == expectedGen else { return }
                        self.migrationInFlight = false
                        if migrated {
                            self.activeEndpoint = item.endpoint
                            self.stop()
                            self.onCutover(item.endpoint, probeRTT)
                        } else {
                            // Try remaining LAN candidates if this socket migration rolled back.
                            self.probeInFlight = true
                            self.probeNextCandidate(
                                candidates,
                                index: index + 1,
                                networkSignature: networkSignature,
                                generation: expectedGen
                            )
                        }
                    }
                }
            }
        }
    }
}
