import Foundation
@testable import GlassActSession
import GlassActTransport
import GlassActWire
import Testing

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
        try? await Task.sleep(for: .milliseconds(40))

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
            completion: { outcome1 = $0 }
        )
        for _ in 0..<40 where outcome1 == nil {
            try? await Task.sleep(for: .milliseconds(10))
        }
        #expect(outcome1 == .selected(HostDialPlan.Candidate(
            endpoint: HostEndpoint(host: "100.88.1.9", port: 4433),
            boundInterfaceIndex: 0,
            isTailscale: true
        )))

        // Case 2: Older pre-26.12.7 Host without `glassact-signin` (all probes return nil, no mismatch)
        // -> falls back cleanly to attempt-rotated candidate (`attempt 2` -> second candidate).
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
            completion: { outcome2 = $0 }
        )
        for _ in 0..<30 where outcome2 == nil {
            try? await Task.sleep(for: .milliseconds(10))
        }
        #expect(outcome2 == .selected(cands[1]))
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
        try? await Task.sleep(for: .milliseconds(40))
        #expect(env.lock.withLock { env.probeCalls.count } == 1)
        #expect(cutoverResult == nil)

        // Re-evaluating on the SAME coffee-shop Wi-Fi does ZERO repeat probes (INV-10).
        mon.evaluateNow()
        try? await Task.sleep(for: .milliseconds(30))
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
        for _ in 0..<30 where cutoverResult == nil {
            try? await Task.sleep(for: .milliseconds(10))
        }

        #expect(cutoverResult?.0 == HostEndpoint(host: "192.168.1.9", port: 4433))
        #expect(cutoverResult?.1 == 1_400)
        #expect(!mon.isMonitoring, "monitor must disarm itself once running on direct LAN")
        #expect(mon.activeEndpoint == HostEndpoint(host: "192.168.1.9", port: 4433))
    }
}
