import Foundation
@testable import GlassActSession
import GlassActTransport
import GlassActWire
import Testing

/// A clock the test advances by hand. Timers and fake probe replies run in order, on the thread
/// that advances it, so a busy machine can't reorder them.
private final class ManualClock: @unchecked Sendable {
    private let lock = NSLock()
    private var nowMS = 0
    private var pending: [(dueMS: Int, order: Int, work: DispatchWorkItem)] = []
    private var order = 0

    var timer: HostDialPlan.TimerFn {
        { seconds, work in self.add(ms: Int((seconds * 1000).rounded()), work) }
    }

    var elapsedMS: Int { lock.withLock { nowMS } }

    func after(ms: Int, _ body: @escaping @Sendable () -> Void) {
        add(ms: ms, DispatchWorkItem(block: body))
    }

    private func add(ms: Int, _ work: DispatchWorkItem) {
        lock.withLock {
            pending.append((nowMS + ms, order, work))
            order += 1
        }
    }

    /// Runs everything due in the next `ms` milliseconds, then lets the main queue deliver any
    /// completion that caused. A cancelled work item does nothing when performed.
    @MainActor func advance(ms: Int) async {
        let end = lock.withLock { nowMS + ms }
        while let work = nextDue(by: end) { work.perform() }
        lock.withLock { nowMS = end }
        await drainMainQueue()
    }

    private func nextDue(by end: Int) -> DispatchWorkItem? {
        lock.withLock {
            guard let i = pending.indices.min(by: {
                (pending[$0].dueMS, pending[$0].order) < (pending[$1].dueMS, pending[$1].order)
            }), pending[i].dueMS <= end else { return nil }
            nowMS = pending[i].dueMS
            return pending.remove(at: i).work
        }
    }
}

/// Lets the main queue run what is already on it, and what that queues in turn: each probe result
/// takes one turn, and a failed one starts the next probe.
@MainActor private func drainMainQueue(turns: Int = 10) async {
    for _ in 0..<turns {
        await withCheckedContinuation { done in DispatchQueue.main.async { done.resume() } }
    }
}

@Suite("Tailscale discovery, dial failover race & automatic Tailnet->LAN cutover")
struct TailscaleDiscoverySessionTests {
    private static let fpStudio = String(repeating: "a", count: 64)
    private static let fpOther = String(repeating: "b", count: 64)

    @Test func savedHostPreservesTailscaleAndBonjourAcrossIPv6SLAACFlood() {
        var ledger = SavedHostsLedger()
        _ = ledger.recordConnection(
            host: "studio.local",
            port: 4433,
            fingerprint: Self.fpStudio,
            bonjourName: "Studio",
            settings: .standard,
            now: Date(timeIntervalSince1970: 1_000)
        )

        // Host advertises Tailscale v4 + v6, LAN v4, and 10 SLAAC IPv6 addresses (> maxKnownAddresses == 8).
        var advertised: [WireHostEndpoint] = [
            .init(kind: HostEndpointKind.tailscale, port: 4433, host: "100.88.1.5"),
            .init(kind: HostEndpointKind.tailscale, port: 4433, host: "fd7a:115c:a1e0::5"),
            .init(kind: HostEndpointKind.lan, port: 4433, host: "192.168.1.5"),
        ]
        for i in 1...10 {
            advertised.append(.init(kind: HostEndpointKind.lan, port: 4433, host: "fd12:3456::\(i)"))
        }

        let changed = ledger.recordAdvertisedEndpoints(
            fingerprint: Self.fpStudio,
            activeHost: "studio.local",
            activePort: 4433,
            advertised: advertised
        )
        #expect(changed)
        let saved = ledger.hosts[0]
        #expect(saved.knownAddresses.count == SavedHost.maxKnownAddresses)
        #expect(saved.preferredAddress == HostEndpoint(host: "studio.local", port: 4433))
        #expect(saved.knownAddresses.contains(HostEndpoint(host: "100.88.1.5", port: 4433)))
        #expect(saved.knownAddresses.contains(HostEndpoint(host: "fd7a:115c:a1e0::5", port: 4433)))
        #expect(saved.knownAddresses.contains(HostEndpoint(host: "192.168.1.5", port: 4433)))
        #expect(saved.knownAddresses.contains(HostEndpoint(host: "studio.local", port: 4433)))

        // Off-LAN with verified 1-RTT Tailnet presence: card resolves to Tailscale with `isOnTailnet == true`.
        let tsEP = HostEndpoint(host: "100.88.1.5", port: 4433)
        let offLAN = ledger.resolveDisplayList(
            nearby: [],
            nearbyAccess: .allowed,
            tailnetReachable: [saved.id: tsEP],
            hasLocalTailscale: true,
            knownFingerprint: { _, _ in nil }
        )
        #expect(offLAN.saved.count == 1)
        #expect(!offLAN.saved[0].isNearby)
        #expect(offLAN.saved[0].isOnTailnet)
        #expect(offLAN.saved[0].effectiveEndpoint == tsEP)

        // Once local Bonjour sees Studio, LAN wins (`isNearby == true`, `isOnTailnet == false`).
        let nearby = [NearbyHost(name: "Studio", host: "studio.local", port: 4433, isLaptop: false)]
        let onLAN = ledger.resolveDisplayList(
            nearby: nearby,
            nearbyAccess: .allowed,
            tailnetReachable: [saved.id: tsEP],
            hasLocalTailscale: true,
            knownFingerprint: { _, _ in Self.fpStudio }
        )
        #expect(onLAN.saved[0].isNearby)
        #expect(!onLAN.saved[0].isOnTailnet)
        #expect(onLAN.saved[0].effectiveEndpoint == HostEndpoint(host: "studio.local", port: 4433))
    }

    @Test @MainActor func tailnetPresenceMonitorSkipsNearbyAndVerifiesOffLANTailscaleHosts() async {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("tailnet-presence-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let knownHosts = KnownHosts(url: dir.appendingPathComponent("known_hosts"))

        let nearbyHost = SavedHost(
            name: "Desk Mac",
            fingerprint: Self.fpOther,
            preferredAddress: HostEndpoint(host: "desk.local", port: 4433),
            knownAddresses: [
                HostEndpoint(host: "desk.local", port: 4433),
                HostEndpoint(host: "100.88.1.2", port: 4433),
            ]
        )
        let remoteHost = SavedHost(
            name: "Home Studio",
            fingerprint: Self.fpStudio,
            preferredAddress: HostEndpoint(host: "studio.local", port: 4433),
            knownAddresses: [
                HostEndpoint(host: "studio.local", port: 4433),
                HostEndpoint(host: "100.88.1.9", port: 4433),
            ]
        )

        final class ProbeRecorder: @unchecked Sendable {
            let lock = NSLock()
            var probed: [HostEndpoint] = []
        }
        let recorder = ProbeRecorder()

        let p2pFlags = UInt32(0x1 | 0x40 | 0x10) // IFF_UP | IFF_RUNNING | IFF_POINTOPOINT
        let utunIfaces: [NetworkEndpoints.InterfaceAddress] = [
            .init(
                interfaceName: "utun5",
                interfaceIndex: 18,
                flags: p2pFlags,
                family: 2, // AF_INET
                address: "100.88.9.9",
                ipv4AddressHostOrder: NetworkEndpoints.parseIPv4HostOrder("100.88.9.9"),
                ipv4NetmaskHostOrder: 0xFFFF_FFFF
            )
        ]

        let monitor = TailnetPresenceMonitor(
            probe: { endpoint, pin, _, _, completion in
                recorder.lock.withLock { recorder.probed.append(endpoint) }
                if endpoint.host == "100.88.1.9" {
                    completion(.init(
                        response: SignInResponse(.approved),
                        hostFingerprint: pin,
                        hostKeyMismatch: false,
                        error: nil,
                        rttUS: 18_000
                    ))
                } else {
                    completion(.init(response: nil, hostFingerprint: nil, hostKeyMismatch: false, error: "unreachable"))
                }
            },
            interfacesProvider: { utunIfaces },
            refreshInterval: 0
        )

        monitor.refreshNow(
            savedHosts: [nearbyHost, remoteHost],
            nearby: [NearbyHost(name: "Desk Mac", host: "desk.local", port: 4433, isLaptop: false)],
            knownHosts: knownHosts
        )
        await drainMainQueue()

        // Nearby host must NOT be probed over Tailscale; off-LAN Studio must be marked reachable.
        let probedHosts = recorder.lock.withLock { recorder.probed.map(\.host) }
        #expect(probedHosts == ["100.88.1.9"])
        #expect(monitor.reachableEndpoints[remoteHost.id] == HostEndpoint(host: "100.88.1.9", port: 4433))
        #expect(monitor.reachableEndpoints[nearbyHost.id] == nil)
    }

    @Test @MainActor func hostDialPlanPinsPhysicalNICAndRacesLANWithHeadStart() async {
        let saved = SavedHost(
            name: "Studio",
            fingerprint: Self.fpStudio,
            preferredAddress: HostEndpoint(host: "100.88.1.9", port: 4433),
            knownAddresses: [
                HostEndpoint(host: "100.88.1.9", port: 4433),
                HostEndpoint(host: "192.168.1.9", port: 4433),
                HostEndpoint(host: "studio.local", port: 4433),
            ]
        )
        let en0 = NetworkEndpoints.PhysicalLANInterface(
            name: "en0",
            index: 7,
            ipv4Addresses: [(
                address: NetworkEndpoints.parseIPv4HostOrder("192.168.1.20")!,
                netmask: 0xFFFF_FF00,
                text: "192.168.1.20"
            )],
            hasIPv6: false
        )

        // Even though `preferredAddress` was last Tailscale, being on the same 192.168.1.0/24 subnet
        // puts 192.168.1.9 (bound to en0 index 7) first!
        let cands = HostDialPlan.candidates(
            requested: saved.preferredAddress,
            savedHost: saved,
            nearbyHost: nil,
            verifiedTailnet: HostEndpoint(host: "100.88.1.9", port: 4433),
            physicalInterfaces: [en0],
            hasLocalTailscale: true
        )
        #expect(cands.first == HostDialPlan.Candidate(
            endpoint: HostEndpoint(host: "192.168.1.9", port: 4433),
            boundInterfaceIndex: 7,
            isTailscale: false
        ))
        #expect(cands.contains(HostDialPlan.Candidate(
            endpoint: HostEndpoint(host: "100.88.1.9", port: 4433),
            boundInterfaceIndex: 0,
            isTailscale: true
        )))

        // Case 1: Foreign coffee-shop Wi-Fi where 192.168.1.9 belongs to a DIFFERENT Mac (cert mismatch!),
        // while Tailscale 100.88.1.9 answers with the pinned Studio key -> Tailscale wins without false mismatch error!
        let clock1 = ManualClock()
        var outcome1: HostDialPlan.SelectOutcome?
        HostDialPlan.selectBestCandidate(
            candidates: cands,
            pinnedFingerprint: Self.fpStudio,
            lanHeadStartSeconds: 0.03,
            probeTimeoutSeconds: 0.3,
            probe: { ep, _, ifIdx, _, done in
                if !ep.isTailscale {
                    #expect(ifIdx == 7)
                    done(.init(
                        response: nil,
                        hostFingerprint: Self.fpOther,
                        hostKeyMismatch: true,
                        error: "mismatch"
                    ))
                } else {
                    #expect(ifIdx == 0)
                    done(.init(
                        response: SignInResponse(.approved),
                        hostFingerprint: Self.fpStudio,
                        hostKeyMismatch: false,
                        error: nil,
                        rttUS: 22_000
                    ))
                }
            },
            schedule: clock1.timer,
            completion: { outcome1 = $0 }
        )
        // Every probe answers at once, so no timer may be needed.
        await clock1.advance(ms: 0)
        #expect(outcome1 == .selected(HostDialPlan.Candidate(
            endpoint: HostEndpoint(host: "100.88.1.9", port: 4433),
            boundInterfaceIndex: 0,
            isTailscale: true
        )))

        // Case 2: Older pre-26.12.7 Host without `glassact-signin` (all probes return nil, no mismatch)
        // -> falls back cleanly to attempt-rotated candidate (`attempt 2` -> second candidate).
        let clock2 = ManualClock()
        var outcome2: HostDialPlan.SelectOutcome?
        HostDialPlan.selectBestCandidate(
            candidates: cands,
            pinnedFingerprint: Self.fpStudio,
            fallbackAttempt: 2,
            lanHeadStartSeconds: 0.01,
            probeTimeoutSeconds: 0.1,
            probe: { _, _, _, _, done in
                done(.init(response: nil, hostFingerprint: nil, hostKeyMismatch: false, error: "no alpn"))
            },
            schedule: clock2.timer,
            completion: { outcome2 = $0 }
        )
        // Every probe answers at once, so no timer may be needed.
        await clock2.advance(ms: 0)
        #expect(outcome2 == .selected(cands[1]))
    }

    /// A session over Tailscale is lost and no probe answers: the redials begin with the address that
    /// carried it, not the LAN one listed first, and still go round all of them.
    @Test @MainActor func redialsAfterALostSessionBeginWithTheAddressThatCarriedIt() async {
        let cands: [HostDialPlan.Candidate] = [
            .init(endpoint: HostEndpoint(host: "192.168.1.9", port: 4433), boundInterfaceIndex: 7),
            .init(endpoint: HostEndpoint(host: "studio.local", port: 4433)),
            .init(endpoint: HostEndpoint(host: "100.88.1.9", port: 4433), isTailscale: true),
            .init(endpoint: HostEndpoint(host: "192.168.1.44", port: 4433), boundInterfaceIndex: 7),
        ]
        func order(_ lastWorking: HostEndpoint?) -> [HostDialPlan.Candidate?] {
            (1...5).map { HostDialPlan.candidate(forAttempt: $0, in: cands, lastWorking: lastWorking) }
        }
        #expect(order(cands[2].endpoint) == [cands[2], cands[0], cands[1], cands[3], cands[2]])
        #expect(order(cands[0].endpoint) == [cands[0], cands[1], cands[2], cands[3], cands[0]])
        #expect(order(cands[3].endpoint) == [cands[3], cands[0], cands[1], cands[2], cands[3]])
        #expect(order(nil) == [cands[0], cands[1], cands[2], cands[3], cands[0]])
        #expect(order(HostEndpoint(host: "10.0.0.5", port: 4433)) == order(nil), "an address no longer known")

        let clock = ManualClock()
        var outcome: HostDialPlan.SelectOutcome?
        HostDialPlan.selectBestCandidate(
            candidates: cands,
            pinnedFingerprint: Self.fpStudio,
            lastWorking: cands[2].endpoint,
            probe: { _, _, _, _, done in
                done(.init(response: nil, hostFingerprint: nil, hostKeyMismatch: false, error: "timed out"))
            },
            schedule: clock.timer,
            completion: { outcome = $0 }
        )
        await clock.advance(ms: 0)
        #expect(outcome == .selected(cands[2]))
    }

    @Test @MainActor func sessionPathMonitorProbesOncePerNetworkAndCutsOverFromTailnetToLAN() async {
        // 1. Direct-LAN session stays completely inert (`0` probes, `INV-10`).
        final class Counter: @unchecked Sendable {
            let lock = NSLock()
            var count = 0
        }
        let inertProbes = Counter()
        let lanMon = SessionPathMonitor(
            activeEndpoint: HostEndpoint(host: "192.168.1.9", port: 4433),
            hostFingerprint: Self.fpStudio,
            probe: { _, _, _, _, done in
                inertProbes.lock.withLock { inertProbes.count += 1 }
                done(.init(response: nil, hostFingerprint: nil, hostKeyMismatch: false, error: nil))
            },
            currentRTTProvider: { 1_500 },
            migrateTransport: { _, _, done in done(false) },
            onCutover: { _, _ in }
        )
        lanMon.start(installSystemPathMonitor: false)
        #expect(!lanMon.isMonitoring)
        #expect(inertProbes.lock.withLock { inertProbes.count } == 0)

        // 2. Tailnet session starts on coffee-shop Wi-Fi (`en0` = 192.168.88.0/24), fails once,
        //    never re-polls on the same network signature (`INV-10`), then moves to home Wi-Fi
        //    (`en0` = 192.168.1.0/24), verifies 192.168.1.9 with `IP_BOUND_IF`, and cuts over!
        final class Env: @unchecked Sendable {
            let lock = NSLock()
            var nic = NetworkEndpoints.PhysicalLANInterface(
                name: "en0",
                index: 6,
                ipv4Addresses: [(
                    address: NetworkEndpoints.parseIPv4HostOrder("192.168.88.14")!,
                    netmask: 0xFFFF_FF00,
                    text: "192.168.88.14"
                )]
            )
            var atHome = false
            var probeCalls: [(host: String, ifIndex: UInt32)] = []
        }
        let env = Env()
        var cutoverResult: (HostEndpoint, UInt64?)?

        let mon = SessionPathMonitor(
            activeEndpoint: HostEndpoint(host: "100.88.1.9", port: 4433),
            hostFingerprint: Self.fpStudio,
            probe: { ep, pin, ifIdx, _, done in
                let isHome = env.lock.withLock { () -> Bool in
                    env.probeCalls.append((ep.host, ifIdx))
                    return env.atHome
                }
                if isHome && ep.host == "192.168.1.9" && ifIdx == 6 {
                    done(.init(
                        response: SignInResponse(.approved),
                        hostFingerprint: pin,
                        hostKeyMismatch: false,
                        error: nil,
                        rttUS: 1_400
                    ))
                } else {
                    done(.init(response: nil, hostFingerprint: nil, hostKeyMismatch: false, error: "timed out"))
                }
            },
            physicalInterfacesProvider: { env.lock.withLock { [env.nic] } },
            currentRTTProvider: { 32_000 },
            migrateTransport: { ep, ifIdx, done in
                #expect(ep == HostEndpoint(host: "192.168.1.9", port: 4433))
                #expect(ifIdx == 6)
                done(true)
            },
            onCutover: { ep, rtt in cutoverResult = (ep, rtt) }
        )

        mon.start(installSystemPathMonitor: false)
        #expect(mon.isMonitoring)

        // Host pushes HOST_ENDPOINTS over Tailnet: triggers 1 probe on coffee-shop Wi-Fi (fails).
        mon.noteAdvertisedEndpoints([
            WireHostEndpoint(kind: HostEndpointKind.tailscale, port: 4433, host: "100.88.1.9"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4433, host: "192.168.1.9"),
        ])
        await drainMainQueue()
        #expect(env.lock.withLock { env.probeCalls.count } == 1)
        #expect(cutoverResult == nil)

        // Re-evaluating on the SAME coffee-shop Wi-Fi does ZERO repeat probes (INV-10).
        mon.evaluateNow()
        await drainMainQueue()
        #expect(env.lock.withLock { env.probeCalls.count } == 1)

        // Laptop joins home Wi-Fi (new physical subnet signature) -> probes with IP_BOUND_IF (6) and cuts over!
        env.lock.withLock {
            env.atHome = true
            env.nic = NetworkEndpoints.PhysicalLANInterface(
                name: "en0",
                index: 6,
                ipv4Addresses: [(
                    address: NetworkEndpoints.parseIPv4HostOrder("192.168.1.22")!,
                    netmask: 0xFFFF_FF00,
                    text: "192.168.1.22"
                )]
            )
        }
        mon.evaluateNow()
        await drainMainQueue()

        #expect(cutoverResult?.0 == HostEndpoint(host: "192.168.1.9", port: 4433))
        #expect(cutoverResult?.1 == 1_400)
        #expect(!mon.isMonitoring, "monitor must disarm itself once running on direct LAN")
        #expect(mon.activeEndpoint == HostEndpoint(host: "192.168.1.9", port: 4433))
    }

    @Test @MainActor func sameSubnetIPv4OrdersAheadOfBonjourAndFastWinnerLaunchesSingleProbe() async {
        let saved = SavedHost(
            name: "Studio",
            fingerprint: Self.fpStudio,
            preferredAddress: HostEndpoint(host: "studio.local", port: 4433),
            knownAddresses: [
                HostEndpoint(host: "studio.local", port: 4433),
                HostEndpoint(host: "192.168.1.9", port: 4433),
                HostEndpoint(host: "192.168.50.9", port: 4433),
                HostEndpoint(host: "100.88.1.9", port: 4433),
            ]
        )
        let en0 = NetworkEndpoints.PhysicalLANInterface(
            name: "en0",
            index: 7,
            ipv4Addresses: [(
                address: NetworkEndpoints.parseIPv4HostOrder("192.168.1.20")!,
                netmask: 0xFFFF_FF00,
                text: "192.168.1.20"
            )],
            hasIPv6: true
        )
        let nearby = NearbyHost(name: "Studio", host: "studio.local", port: 4433, isLaptop: false)

        // Even when `requested` is `.local` and live Bonjour (`nearbyHost`) is present, the
        // same-L2-subnet IPv4 literal (`192.168.1.9` on `en0`) must come first so a fast home LAN
        // avoids mDNS `getaddrinfo` latency and wins in 1 RTT before secondary probes even start.
        let cands = HostDialPlan.candidates(
            requested: HostEndpoint(host: "studio.local", port: 4433),
            savedHost: saved,
            nearbyHost: nearby,
            verifiedTailnet: HostEndpoint(host: "100.88.1.9", port: 4433),
            physicalInterfaces: [en0],
            hasLocalTailscale: true
        )
        #expect(cands.count >= 4)
        #expect(cands[0] == HostDialPlan.Candidate(
            endpoint: HostEndpoint(host: "192.168.1.9", port: 4433),
            boundInterfaceIndex: 7,
            isTailscale: false
        ))
        #expect(cands[1].endpoint == HostEndpoint(host: "studio.local", port: 4433))

        final class RaceLog: @unchecked Sendable {
            let lock = NSLock()
            var launched: [String] = []
            var cancelled: [String] = []
        }
        let log = RaceLog()
        let clock = ManualClock()
        var outcome: HostDialPlan.SelectOutcome?

        HostDialPlan.selectBestCandidate(
            candidates: cands,
            pinnedFingerprint: Self.fpStudio,
            lanHeadStartSeconds: 0.15,
            probeTimeoutSeconds: 0.5,
            cancellableProbe: { ep, pin, _, _, done in
                log.lock.withLock { log.launched.append(ep.host) }
                if ep.host == "192.168.1.9" {
                    clock.after(ms: 4) {
                        done(.init(
                            response: SignInResponse(.approved),
                            hostFingerprint: pin,
                            hostKeyMismatch: false,
                            error: nil,
                            rttUS: 1_800
                        ))
                    }
                }
                return {
                    log.lock.withLock { log.cancelled.append(ep.host) }
                }
            },
            schedule: clock.timer,
            completion: { outcome = $0 }
        )

        await clock.advance(ms: 4)
        #expect(outcome == .selected(cands[0]))

        // Go past the 150 ms LAN head-start and stagger intervals to ensure cancelled timers
        // never launch secondary `.local`, secondary VLAN, or Tailscale probes after the win.
        await clock.advance(ms: 1_000)
        let launched = log.lock.withLock { log.launched }
        #expect(launched == ["192.168.1.9"],
                "fast primary LAN winner must launch only 1 probe instead of blasting all candidates (launched \(launched))")
    }

    @Test @MainActor func staggeredLANAdvancesOnFailureAndCancelsInFlightLosersOnWinOrCallerCancel() async {
        let cands: [HostDialPlan.Candidate] = [
            .init(endpoint: HostEndpoint(host: "192.168.1.9", port: 4433), boundInterfaceIndex: 7, isTailscale: false),
            .init(endpoint: HostEndpoint(host: "studio.local", port: 4433), boundInterfaceIndex: 0, isTailscale: false),
            .init(endpoint: HostEndpoint(host: "192.168.1.44", port: 4433), boundInterfaceIndex: 7, isTailscale: false),
            .init(endpoint: HostEndpoint(host: "100.88.1.9", port: 4433), boundInterfaceIndex: 0, isTailscale: true),
        ]

        // Case 1: Candidate 0 fails immediately -> Candidate 1 launches right away (hangs);
        // Candidate 2 launches on stagger and wins -> Candidate 1's cancel closure fires immediately
        // and Tailscale never launches.
        final class Tracker: @unchecked Sendable {
            let lock = NSLock()
            var launched: [String] = []
            var cancelled: [String] = []
        }
        let t1 = Tracker()
        let clock1 = ManualClock()
        var outcome1: HostDialPlan.SelectOutcome?

        HostDialPlan.selectBestCandidate(
            candidates: cands,
            pinnedFingerprint: Self.fpStudio,
            lanHeadStartSeconds: 0.16,
            probeTimeoutSeconds: 1.0,
            cancellableProbe: { ep, pin, _, _, done in
                t1.lock.withLock { t1.launched.append(ep.host) }
                switch ep.host {
                case "192.168.1.9":
                    clock1.after(ms: 2) {
                        done(.init(response: nil, hostFingerprint: nil, hostKeyMismatch: false, error: "unreachable"))
                    }
                case "studio.local":
                    // Hang in flight (e.g. slow mDNS) until cancelled by winner.
                    break
                case "192.168.1.44":
                    clock1.after(ms: 5) {
                        done(.init(
                            response: SignInResponse(.approved),
                            hostFingerprint: pin,
                            hostKeyMismatch: false,
                            error: nil,
                            rttUS: 2_100
                        ))
                    }
                default:
                    break
                }
                return {
                    t1.lock.withLock { t1.cancelled.append(ep.host) }
                }
            },
            schedule: clock1.timer,
            completion: { outcome1 = $0 }
        )

        await clock1.advance(ms: 2)
        #expect(t1.lock.withLock { t1.launched } == ["192.168.1.9", "studio.local"],
                "a failed LAN probe must start the next one at once")
        // The next stagger is 35 ms after that, and its probe answers 5 ms later.
        await clock1.advance(ms: 34)
        #expect(t1.lock.withLock { t1.launched.count } == 2)
        await clock1.advance(ms: 6)
        #expect(outcome1 == .selected(cands[2]))
        await clock1.advance(ms: 1_000)
        let cancelled1 = t1.lock.withLock { t1.cancelled }
        let launched1 = t1.lock.withLock { t1.launched }
        #expect(cancelled1 == ["studio.local"],
                "in-flight losing mDNS probe must be cancelled immediately on win (cancelled \(cancelled1))")
        #expect(launched1 == ["192.168.1.9", "studio.local", "192.168.1.44"],
                "Tailscale timer must be cancelled once LAN wins (launched \(launched1))")

        // Case 2: All LAN candidates fail immediately -> Tailscale advances right away without
        // waiting out a long `lanHeadStartSeconds` (0.60 s).
        let clock2 = ManualClock()
        var outcome2: HostDialPlan.SelectOutcome?
        HostDialPlan.selectBestCandidate(
            candidates: [cands[0], cands[2], cands[3]],
            pinnedFingerprint: Self.fpStudio,
            lanHeadStartSeconds: 0.60,
            probeTimeoutSeconds: 1.0,
            cancellableProbe: { ep, pin, _, _, done in
                if !ep.isTailscale {
                    clock2.after(ms: 2) {
                        done(.init(response: nil, hostFingerprint: nil, hostKeyMismatch: false, error: "enetunreach"))
                    }
                } else {
                    clock2.after(ms: 4) {
                        done(.init(
                            response: SignInResponse(.approved),
                            hostFingerprint: pin,
                            hostKeyMismatch: false,
                            error: nil,
                            rttUS: 21_000
                        ))
                    }
                }
                return {}
            },
            schedule: clock2.timer,
            completion: { outcome2 = $0 }
        )
        // Two LAN failures 2 ms apart, then Tailscale's 4 ms reply.
        await clock2.advance(ms: 8)
        #expect(outcome2 == .selected(cands[3]),
                "Tailscale probe must launch immediately once all LAN probes fail")

        // Case 3: Caller invokes returned cancellation closure (e.g. user Disconnect / new dial ticket)
        // -> cancels active in-flight probes, stops stagger/Tailscale timers, and never fires completion.
        let t3 = Tracker()
        let clock3 = ManualClock()
        var outcome3: HostDialPlan.SelectOutcome?
        let cancelRace = HostDialPlan.selectBestCandidate(
            candidates: cands,
            pinnedFingerprint: Self.fpStudio,
            lanHeadStartSeconds: 0.08,
            probeTimeoutSeconds: 1.0,
            cancellableProbe: { ep, _, _, _, _ in
                t3.lock.withLock { t3.launched.append(ep.host) }
                return {
                    t3.lock.withLock { t3.cancelled.append(ep.host) }
                }
            },
            schedule: clock3.timer,
            completion: { outcome3 = $0 }
        )
        await clock3.advance(ms: 5)
        cancelRace()
        cancelRace() // idempotent second call
        await clock3.advance(ms: 1_000)
        let launched3 = t3.lock.withLock { t3.launched }
        let cancelled3 = t3.lock.withLock { t3.cancelled }
        #expect(outcome3 == nil, "cancelled preflight must not deliver a stale outcome")
        #expect(cancelled3 == launched3 && !cancelled3.isEmpty,
                "every launched probe must be cancelled when caller cancels race (launched=\(launched3), cancelled=\(cancelled3))")
        #expect(!launched3.contains("100.88.1.9"),
                "pending Tailscale head-start timer must not fire after caller cancels race")
    }

    /// How one address behaves in `raceAgainstRestartingHost`: when it starts answering, how long
    /// each probe takes, and the round trip it reports.
    private struct FakePath {
        var answersFromMS: Int
        var probeMS: Int
        var rttUS: UInt64
    }

    /// Races `paths`, in order, against a Host that is silent on each until `answersFromMS` (a probe
    /// sent earlier is lost, as an Initial sent to a closed port is: QUIC resends it only after 1 s).
    /// Returns the winner, when it was known, and every probe launched.
    @MainActor private func raceAgainstRestartingHost(
        _ paths: [(host: String, path: FakePath)]
    ) async -> (winner: String?, atMS: Int?, launched: [String], cancelled: [String]) {
        final class Log: @unchecked Sendable {
            let lock = NSLock()
            var launched: [String] = []
            var cancelled: [String] = []
        }
        let log = Log()
        let clock = ManualClock()
        let table = Dictionary(uniqueKeysWithValues: paths.map { ($0.host, $0.path) })
        var winner: String?
        HostDialPlan.selectBestCandidate(
            candidates: paths.map { .init(endpoint: HostEndpoint(host: $0.host, port: 4433), boundInterfaceIndex: 7) },
            pinnedFingerprint: Self.fpStudio,
            cancellableProbe: { ep, pin, _, _, done in
                log.lock.withLock { log.launched.append(ep.host) }
                if let path = table[ep.host], clock.elapsedMS >= path.answersFromMS {
                    clock.after(ms: path.probeMS) {
                        done(.init(response: SignInResponse(.approved), hostFingerprint: pin,
                                   hostKeyMismatch: false, error: nil, rttUS: path.rttUS))
                    }
                }
                return { log.lock.withLock { log.cancelled.append(ep.host) } }
            },
            schedule: clock.timer,
            completion: { outcome in
                if case let .selected(candidate) = outcome { winner = candidate.endpoint.host }
            }
        )
        var atMS: Int?
        for ms in 1...400 {
            await clock.advance(ms: 1)
            if winner != nil {
                atMS = ms
                break
            }
        }
        await clock.advance(ms: 2_000)
        return log.lock.withLock { (winner, atMS, log.launched, log.cancelled) }
    }

    @Test @MainActor func lanWinnerRechecksTheEarlierPathARestartingHostMissed() async {
        // The Host starts listening 50 ms into the race: the wired probe (0 ms) is lost, and the
        // Wi-Fi one (56 ms) is the first to be answered.
        let race = await raceAgainstRestartingHost([
            ("192.168.1.9", FakePath(answersFromMS: 50, probeMS: 20, rttUS: 1_500)),
            ("192.168.1.44", FakePath(answersFromMS: .max, probeMS: 0, rttUS: 0)),
            ("fd00::44", FakePath(answersFromMS: 50, probeMS: 30, rttUS: 5_600)),
        ])
        #expect(race.winner == "192.168.1.9", "the wired path must win once the Host answers on it")
        // Wi-Fi answers at 100 ms (70 + 30); the wired recheck takes 20 ms more.
        #expect(race.atMS == 120)
        #expect(race.launched == ["192.168.1.9", "192.168.1.44", "fd00::44", "192.168.1.9", "192.168.1.44"])
        #expect(race.cancelled == ["192.168.1.9", "192.168.1.44", "192.168.1.44"]
            || race.cancelled == ["192.168.1.44", "192.168.1.9", "192.168.1.44"],
            "both lost probes, then the recheck that never answered (cancelled \(race.cancelled))")
    }

    @Test @MainActor func lanRecheckIsBoundedAndKeepsAFasterFirstWinner() async {
        // The earlier path is dead: the winner stands, 60 ms later.
        let dead = await raceAgainstRestartingHost([
            ("192.168.1.9", FakePath(answersFromMS: .max, probeMS: 0, rttUS: 0)),
            ("fd00::44", FakePath(answersFromMS: 0, probeMS: 30, rttUS: 5_600)),
        ])
        #expect(dead.winner == "fd00::44")
        #expect(dead.atMS == 125, "35 ms stagger + 30 ms probe + 60 ms recheck")

        // The earlier path answers the recheck, but slower: the first winner stands.
        let slower = await raceAgainstRestartingHost([
            ("192.168.1.9", FakePath(answersFromMS: 20, probeMS: 10, rttUS: 9_000)),
            ("fd00::44", FakePath(answersFromMS: 0, probeMS: 30, rttUS: 5_600)),
        ])
        #expect(slower.winner == "fd00::44")
        #expect(slower.atMS == 75, "nothing left to wait for once the recheck answers")

        // A winner that is already as fast as a wired LAN is taken at once.
        let fast = await raceAgainstRestartingHost([
            ("192.168.1.9", FakePath(answersFromMS: .max, probeMS: 0, rttUS: 0)),
            ("fd00::44", FakePath(answersFromMS: 0, probeMS: 30, rttUS: 1_500)),
        ])
        #expect(fast.winner == "fd00::44")
        #expect(fast.atMS == 65)
        #expect(fast.launched == ["192.168.1.9", "fd00::44"])
    }

    @Test @MainActor func lanWinnerOverTwoMSIsComparedWithTheAddressesListedAfterIt() async {
        // Both of the Host's addresses answer, and Wi-Fi is first in the list. It answers before the
        // wired probe is launched (25 ms), or while that probe is in flight (45 ms).
        for (wifiMS, doneMS) in [(25, 45), (45, 65)] {
            let race = await raceAgainstRestartingHost([
                ("192.168.1.5", FakePath(answersFromMS: 0, probeMS: wifiMS, rttUS: 5_600)),
                ("192.168.1.9", FakePath(answersFromMS: 0, probeMS: 20, rttUS: 1_500)),
            ])
            #expect(race.winner == "192.168.1.9", "Wi-Fi answered first, at \(wifiMS) ms")
            #expect(race.atMS == doneMS, "the wired probe starts when Wi-Fi answers, and takes 20 ms")
        }

        // The usual order costs nothing: a prompt wired answer is taken before Wi-Fi is probed.
        let wiredFirst = await raceAgainstRestartingHost([
            ("192.168.1.9", FakePath(answersFromMS: 0, probeMS: 20, rttUS: 1_500)),
            ("192.168.1.5", FakePath(answersFromMS: 0, probeMS: 25, rttUS: 5_600)),
        ])
        #expect(wiredFirst.winner == "192.168.1.9")
        #expect(wiredFirst.atMS == 20)
        #expect(wiredFirst.launched == ["192.168.1.9"])

        // A saved address that no longer answers holds a slower winner for 60 ms, no longer.
        let stale = await raceAgainstRestartingHost([
            ("192.168.1.5", FakePath(answersFromMS: 0, probeMS: 25, rttUS: 5_600)),
            ("192.168.1.9", FakePath(answersFromMS: .max, probeMS: 0, rttUS: 0)),
        ])
        #expect(stale.winner == "192.168.1.5")
        #expect(stale.atMS == 85)

        // `.local` names aren't waited for: they resolve to an address already in the list, slowly.
        let bonjour = await raceAgainstRestartingHost([
            ("192.168.1.5", FakePath(answersFromMS: 0, probeMS: 25, rttUS: 5_600)),
            ("studio.local", FakePath(answersFromMS: 0, probeMS: 40, rttUS: 1_500)),
        ])
        #expect(bonjour.winner == "192.168.1.5")
        #expect(bonjour.atMS == 25)

        // Nor does a Host reached by an internet name wait for its LAN addresses, or the reverse.
        for hosts in [["host.example.com", "192.168.1.9"], ["192.168.1.9", "host.example.com"]] {
            let away = await raceAgainstRestartingHost([
                (hosts[0], FakePath(answersFromMS: 0, probeMS: 25, rttUS: 18_000)),
                (hosts[1], FakePath(answersFromMS: .max, probeMS: 0, rttUS: 0)),
            ])
            #expect(away.winner == hosts[0])
            #expect(away.atMS == 25)
        }
    }

    @Test @MainActor func cancellingDuringTheLANRecheckDeliversNothing() async {
        let clock = ManualClock()
        var outcome: HostDialPlan.SelectOutcome?
        final class Log: @unchecked Sendable {
            let lock = NSLock()
            var launched = 0
            var cancelled = 0
        }
        let log = Log()
        let cancelRace = HostDialPlan.selectBestCandidate(
            candidates: ["192.168.1.9", "fd00::44"].map {
                .init(endpoint: HostEndpoint(host: $0, port: 4433), boundInterfaceIndex: 7)
            },
            pinnedFingerprint: Self.fpStudio,
            cancellableProbe: { ep, pin, _, _, done in
                log.lock.withLock { log.launched += 1 }
                if ep.host == "fd00::44" {
                    clock.after(ms: 30) {
                        done(.init(response: SignInResponse(.approved), hostFingerprint: pin,
                                   hostKeyMismatch: false, error: nil, rttUS: 5_600))
                    }
                }
                return { log.lock.withLock { log.cancelled += 1 } }
            },
            schedule: clock.timer,
            completion: { outcome = $0 }
        )
        await clock.advance(ms: 80) // Wi-Fi answered at 65 ms; the recheck runs until 125 ms.
        #expect(log.lock.withLock { log.launched } == 3)
        cancelRace()
        await clock.advance(ms: 1_000)
        #expect(outcome == nil)
        #expect(log.lock.withLock { log.cancelled } == 2, "the lost probe and its recheck")
    }

    @Test @MainActor func tailscaleIPv4OrdersAheadOfIPv6WithHeadStartAndSelfHealsLatchedIPv6() async {
        let tsV4 = HostEndpoint(host: "100.88.1.9", port: 4433)
        let tsV6 = HostEndpoint(host: "fd7a:115c:a1e0::9", port: 4433)
        #expect(tsV4.isTailscaleIPv4 && !tsV4.isTailscaleIPv6)
        #expect(tsV6.isTailscaleIPv6 && !tsV6.isTailscaleIPv4)

        // Simulate a SavedHost whose `preferredAddress` had latched onto Tailscale IPv6 (`fd7a:…`)
        // while `knownAddresses` also holds Tailscale IPv4 (`100.88.1.9`).
        let latchedSaved = SavedHost(
            name: "Studio",
            fingerprint: Self.fpStudio,
            preferredAddress: tsV6,
            knownAddresses: [tsV6, tsV4]
        )

        // 1. Offline & Tailnet display list prefers Tailscale IPv4 over latched Tailscale IPv6.
        let ledger = SavedHostsLedger(hosts: [latchedSaved])
        let offlineRows = ledger.resolveDisplayList(
            nearby: [],
            nearbyAccess: .allowed,
            tailnetReachable: [:],
            hasLocalTailscale: true,
            knownFingerprint: { _, _ in nil }
        )
        #expect(offlineRows.saved.first?.effectiveEndpoint == tsV4)

        // 2. TailnetPresenceMonitor probes Tailscale IPv4 ahead of latched Tailscale IPv6 so the
        //    launcher self-heals back onto 100.x.x.x (1232 B MTU headroom) in 1 probe!
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("tailnet-v4-first-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let knownHosts = KnownHosts(url: dir.appendingPathComponent("known_hosts"))

        final class ProbeRecorder: @unchecked Sendable {
            let lock = NSLock()
            var probed: [HostEndpoint] = []
        }
        let recorder = ProbeRecorder()
        let p2pFlags = UInt32(0x1 | 0x40 | 0x10)
        let utunIfaces: [NetworkEndpoints.InterfaceAddress] = [
            .init(
                interfaceName: "utun5",
                interfaceIndex: 18,
                flags: p2pFlags,
                family: 2,
                address: "100.88.9.9",
                ipv4AddressHostOrder: NetworkEndpoints.parseIPv4HostOrder("100.88.9.9"),
                ipv4NetmaskHostOrder: 0xFFFF_FFFF
            )
        ]
        let monitor = TailnetPresenceMonitor(
            probe: { ep, pin, _, _, done in
                recorder.lock.withLock { recorder.probed.append(ep) }
                done(.init(
                    response: SignInResponse(.approved),
                    hostFingerprint: pin,
                    hostKeyMismatch: false,
                    error: nil,
                    rttUS: 3_500
                ))
            },
            interfacesProvider: { utunIfaces },
            refreshInterval: 0
        )
        monitor.refreshNow(savedHosts: [latchedSaved], nearby: [], knownHosts: knownHosts)
        await drainMainQueue()
        let monitorProbed = recorder.lock.withLock { recorder.probed }
        #expect(monitorProbed == [tsV4],
                "TailnetPresenceMonitor must probe Tailscale IPv4 before latched IPv6 (probed \(monitorProbed))")
        #expect(monitor.reachableEndpoints[latchedSaved.id] == tsV4)

        // 3. HostDialPlan.candidates orders Tailscale IPv4 ahead of Tailscale IPv6 even when
        //    `requested` and `verifiedTailnet` are both `fd7a:…`.
        let cands = HostDialPlan.candidates(
            requested: tsV6,
            savedHost: latchedSaved,
            nearbyHost: nil,
            verifiedTailnet: tsV6,
            physicalInterfaces: [],
            hasLocalTailscale: true
        )
        #expect(cands.map(\.endpoint) == [tsV4, tsV6])

        // 4. `tailscaleIPv6DelaySeconds` gives Tailscale IPv4 a head-start so a fast IPv4 reply wins
        //    without ever launching the 1280-MTU IPv6 probe.
        final class ProbeLog: @unchecked Sendable {
            let lock = NSLock()
            var launched: [HostEndpoint] = []
        }
        let logWinV4 = ProbeLog()
        let clockV4 = ManualClock()
        var outcomeV4: HostDialPlan.SelectOutcome?
        HostDialPlan.selectBestCandidate(
            candidates: cands,
            pinnedFingerprint: Self.fpStudio,
            lanHeadStartSeconds: 0.05,
            tailscaleIPv6DelaySeconds: 0.12,
            probeTimeoutSeconds: 1.0,
            cancellableProbe: { ep, pin, _, _, done in
                logWinV4.lock.withLock { logWinV4.launched.append(ep) }
                clockV4.after(ms: 4) {
                    done(.init(
                        response: SignInResponse(.approved),
                        hostFingerprint: pin,
                        hostKeyMismatch: false,
                        error: nil,
                        rttUS: 3_000
                    ))
                }
                return {}
            },
            schedule: clockV4.timer,
            completion: { outcomeV4 = $0 }
        )
        // Past the reply, then well past the IPv6 delay.
        await clockV4.advance(ms: 4)
        await clockV4.advance(ms: 1_000)
        #expect(outcomeV4 == .selected(HostDialPlan.Candidate(endpoint: tsV4, boundInterfaceIndex: 0, isTailscale: true)))
        #expect(logWinV4.lock.withLock { logWinV4.launched } == [tsV4],
                "Tailscale IPv6 timer must be cancelled once Tailscale IPv4 wins")

        // 5. If Tailscale IPv4 fails early (e.g. IPv6-only cellular/NAT64), Tailscale IPv6 advances
        //    immediately without waiting out `tailscaleIPv6DelaySeconds`.
        let clockV6 = ManualClock()
        var outcomeV6: HostDialPlan.SelectOutcome?
        HostDialPlan.selectBestCandidate(
            candidates: cands,
            pinnedFingerprint: Self.fpStudio,
            lanHeadStartSeconds: 0.05,
            tailscaleIPv6DelaySeconds: 0.60,
            probeTimeoutSeconds: 1.0,
            cancellableProbe: { ep, pin, _, _, done in
                if ep == tsV4 {
                    clockV6.after(ms: 3) {
                        done(.init(response: nil, hostFingerprint: nil, hostKeyMismatch: false, error: "enetunreach"))
                    }
                } else {
                    clockV6.after(ms: 4) {
                        done(.init(
                            response: SignInResponse(.approved),
                            hostFingerprint: pin,
                            hostKeyMismatch: false,
                            error: nil,
                            rttUS: 18_000
                        ))
                    }
                }
                return {}
            },
            schedule: clockV6.timer,
            completion: { outcomeV6 = $0 }
        )
        // IPv4 fails after 3 ms and IPv6 answers 4 ms later.
        await clockV6.advance(ms: 7)
        #expect(outcomeV6 == .selected(HostDialPlan.Candidate(endpoint: tsV6, boundInterfaceIndex: 0, isTailscale: true)),
                "Tailscale IPv6 fallback must launch immediately when IPv4 fails")
    }
}
