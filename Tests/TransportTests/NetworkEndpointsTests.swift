import Darwin
import Foundation
@testable import GlassActTransport
import GlassActWire
import Testing

@Suite("NetworkEndpoints classification, physical NIC pinning & Host discovery")
struct NetworkEndpointsTests {
    @Test func classifiesTailscaleAndDirectLANAddressesAccurately() {
        // Tailscale CGNAT 100.64.0.0/10, ULA fd7a:115c:a1e0::/48, and MagicDNS *.ts.net
        #expect(NetworkEndpoints.isTailscaleHost("100.64.0.0"))
        #expect(NetworkEndpoints.isTailscaleHost("100.101.45.22"))
        #expect(NetworkEndpoints.isTailscaleHost("100.127.255.255"))
        #expect(NetworkEndpoints.isTailscaleHost("fd7a:115c:a1e0::1"))
        #expect(NetworkEndpoints.isTailscaleHost("[fd7a:115c:a1e0:ab12:0:1::9]"))
        #expect(NetworkEndpoints.isTailscaleHost("studio.tail9999.ts.net"))
        #expect(NetworkEndpoints.isTailscaleHost("STUDIO.tail9999.ts.net."))

        // Non-Tailscale boundaries
        #expect(!NetworkEndpoints.isTailscaleHost("100.63.255.255"))
        #expect(!NetworkEndpoints.isTailscaleHost("100.128.0.0"))
        #expect(!NetworkEndpoints.isTailscaleHost("192.168.1.50"))
        #expect(!NetworkEndpoints.isTailscaleHost("10.0.0.5"))
        #expect(!NetworkEndpoints.isTailscaleHost("fe80::1"))
        #expect(!NetworkEndpoints.isTailscaleHost("127.0.0.1"))
        #expect(!NetworkEndpoints.isTailscaleHost("studio.local"))

        // Direct LAN vs loopback / link-local / Tailscale
        #expect(NetworkEndpoints.isDirectLANHost("192.168.1.50"))
        #expect(NetworkEndpoints.isDirectLANHost("10.20.30.40"))
        #expect(NetworkEndpoints.isDirectLANHost("172.16.0.8"))
        #expect(NetworkEndpoints.isDirectLANHost("fd12:3456:789a::10"))
        #expect(NetworkEndpoints.isDirectLANHost("studio.local"))
        #expect(!NetworkEndpoints.isDirectLANHost("100.88.1.9"))
        #expect(!NetworkEndpoints.isDirectLANHost("fd7a:115c:a1e0::9"))
        #expect(!NetworkEndpoints.isDirectLANHost("127.0.0.1"))
        #expect(!NetworkEndpoints.isDirectLANHost("::1"))
        #expect(!NetworkEndpoints.isDirectLANHost("169.254.10.20"))
        #expect(!NetworkEndpoints.isDirectLANHost("fe80::1234"))
    }

    @Test func filtersPhysicalInterfacesAndPinsMatchingSubnetNIC() {
        #expect(NetworkEndpoints.isPhysicalLANInterfaceName("en0"))
        #expect(NetworkEndpoints.isPhysicalLANInterfaceName("en1"))
        #expect(NetworkEndpoints.isPhysicalLANInterfaceName("bridge0"))
        #expect(!NetworkEndpoints.isPhysicalLANInterfaceName("utun4"))
        #expect(!NetworkEndpoints.isPhysicalLANInterfaceName("awdl0"))
        #expect(!NetworkEndpoints.isPhysicalLANInterfaceName("llw0"))
        #expect(!NetworkEndpoints.isPhysicalLANInterfaceName("anpi0"))
        #expect(!NetworkEndpoints.isPhysicalLANInterfaceName("ipsec0"))
        #expect(!NetworkEndpoints.isPhysicalLANInterfaceName("lo0"))
        #expect(!NetworkEndpoints.isPhysicalLANInterfaceName("bridge100"))

        let upFlags = UInt32(IFF_UP | IFF_RUNNING)
        let p2pFlags = UInt32(IFF_UP | IFF_RUNNING | IFF_POINTOPOINT)

        let synthetic: [NetworkEndpoints.InterfaceAddress] = [
            // Wi-Fi en0 on 192.168.1.0/24 (index 6)
            .init(
                interfaceName: "en0", interfaceIndex: 6, flags: upFlags, family: AF_INET,
                address: "192.168.1.25",
                ipv4AddressHostOrder: NetworkEndpoints.parseIPv4HostOrder("192.168.1.25"),
                ipv4NetmaskHostOrder: 0xFFFF_FF00
            ),
            // Ethernet en1 on 10.10.50.0/24 + IPv6 (index 11)
            .init(
                interfaceName: "en1", interfaceIndex: 11, flags: upFlags, family: AF_INET,
                address: "10.10.50.12",
                ipv4AddressHostOrder: NetworkEndpoints.parseIPv4HostOrder("10.10.50.12"),
                ipv4NetmaskHostOrder: 0xFFFF_FF00
            ),
            .init(
                interfaceName: "en1", interfaceIndex: 11, flags: upFlags, family: AF_INET6,
                address: "fd12:3456:789a::12"
            ),
            // Apple AWDL peer-to-peer & link-local noise (must be ignored)
            .init(
                interfaceName: "awdl0", interfaceIndex: 14, flags: upFlags, family: AF_INET6,
                address: "fe80::1"
            ),
            .init(
                interfaceName: "anpi0", interfaceIndex: 4, flags: upFlags, family: AF_INET,
                address: "169.254.20.1",
                ipv4AddressHostOrder: NetworkEndpoints.parseIPv4HostOrder("169.254.20.1"),
                ipv4NetmaskHostOrder: 0xFFFF_0000
            ),
            // Tailscale utun4 (index 19)
            .init(
                interfaceName: "utun4", interfaceIndex: 19, flags: p2pFlags, family: AF_INET,
                address: "100.90.12.7",
                ipv4AddressHostOrder: NetworkEndpoints.parseIPv4HostOrder("100.90.12.7"),
                ipv4NetmaskHostOrder: 0xFFFF_FFFF
            ),
            .init(
                interfaceName: "utun4", interfaceIndex: 19, flags: p2pFlags, family: AF_INET6,
                address: "fd7a:115c:a1e0::7"
            ),
        ]

        #expect(NetworkEndpoints.hasActiveTailscaleInterface(in: synthetic))
        let physical = NetworkEndpoints.activePhysicalLANInterfaces(in: synthetic)
        #expect(physical.map(\.name) == ["en0", "en1"])

        // Exact L2 subnet match selects en1 (11) for 10.10.50.99 and en0 (6) for 192.168.1.80.
        #expect(NetworkEndpoints.preferredPhysicalInterfaceIndex(forHost: "10.10.50.99", in: physical) == 11)
        #expect(NetworkEndpoints.preferredPhysicalInterfaceIndex(forHost: "192.168.1.80", in: physical) == 6)
        // Routed office VLAN falls back to primary IPv4 physical NIC (en0 = 6), still bypassing utun4!
        #expect(NetworkEndpoints.preferredPhysicalInterfaceIndex(forHost: "172.20.4.5", in: physical) == 6)
        // IPv6 LAN target picks the IPv6-capable physical NIC (en1 = 11).
        #expect(NetworkEndpoints.preferredPhysicalInterfaceIndex(forHost: "fd12:3456:789a::99", in: physical) == 11)
        // Tailscale target never pins a physical NIC (`0`).
        #expect(NetworkEndpoints.preferredPhysicalInterfaceIndex(forHost: "100.90.12.99", in: physical) == 0)
        #expect(NetworkEndpoints.preferredPhysicalInterfaceIndex(forHost: "studio.tail.ts.net", in: physical) == 0)

        // Host endpoint advertisement ordering: Tailscale v4, Tailscale v6, LAN v4s, .local, LAN v6s.
        let discovered = NetworkEndpoints.discoverHostEndpoints(
            port: 4433,
            localBonjourHost: "Studio.local.",
            interfaces: synthetic
        )
        #expect(discovered == [
            WireHostEndpoint(kind: HostEndpointKind.tailscale, port: 4433, host: "100.90.12.7"),
            WireHostEndpoint(kind: HostEndpointKind.tailscale, port: 4433, host: "fd7a:115c:a1e0::7"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4433, host: "10.10.50.12"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4433, host: "192.168.1.25"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4433, host: "Studio.local"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4433, host: "fd12:3456:789a::12"),
        ])
    }

    @Test func reconcilesMultiNICScopedIPv6AndSubnetMismatches() {
        #expect(!NetworkEndpoints.isPhysicalLANInterfaceName("anri0"))
        #expect(!NetworkEndpoints.isPhysicalLANInterfaceName("nan0"))

        let physical: [NetworkEndpoints.PhysicalLANInterface] = [
            .init(
                name: "en0",
                index: 18,
                ipv4Addresses: [(NetworkEndpoints.parseIPv4HostOrder("192.168.3.195")!, 0xFFFF_FC00, "192.168.3.195")],
                hasIPv6: true
            ),
            .init(
                name: "en1",
                index: 15,
                ipv4Addresses: [(NetworkEndpoints.parseIPv4HostOrder("10.10.50.12")!, 0xFFFF_FF00, "10.10.50.12")],
                hasIPv6: true
            ),
        ]
        let isPhys: (UInt32) -> Bool = { $0 == 15 || $0 == 18 }
        let isLoop: (UInt32) -> Bool = { $0 == 1 }

        // 1. Regression for multi-NIC `.local` failure: pre-DNS picked en0 (18), mDNS resolved
        //    `fe80::...%en1` (scope = 15). Must clamp to 15 (en1), never leave at 18 (EHOSTUNREACH)!
        let fe80 = NetworkEndpoints.parseIPv6Bytes("fe80::1891:5385:2a75:f9d1")
        #expect(NetworkEndpoints.reconcileBoundInterfaceIndex(
            family: AF_INET6, ipv4HostOrder: nil, ipv6Bytes: fe80, ipv6ScopeID: 15,
            requested: 18, allowUnboundFallback: false,
            physicalInterfaces: physical, isPhysicalIndex: isPhys, isLoopbackIndex: isLoop
        ) == 15)
        #expect(NetworkEndpoints.reconcileBoundInterfaceIndex(
            family: AF_INET6, ipv4HostOrder: nil, ipv6Bytes: fe80, ipv6ScopeID: 15,
            requested: 18, allowUnboundFallback: true,
            physicalInterfaces: physical, isPhysicalIndex: isPhys, isLoopbackIndex: isLoop
        ) == 15)

        // 2. Scoped link-local on a tunnel (`utun8` = 28): strict LAN probe rejects (`nil`),
        //    while session dial (`allowUnboundFallback: true`) clears to `0`.
        #expect(NetworkEndpoints.reconcileBoundInterfaceIndex(
            family: AF_INET6, ipv4HostOrder: nil, ipv6Bytes: fe80, ipv6ScopeID: 28,
            requested: 18, allowUnboundFallback: false,
            physicalInterfaces: physical, isPhysicalIndex: isPhys, isLoopbackIndex: isLoop
        ) == nil)
        #expect(NetworkEndpoints.reconcileBoundInterfaceIndex(
            family: AF_INET6, ipv4HostOrder: nil, ipv6Bytes: fe80, ipv6ScopeID: 28,
            requested: 18, allowUnboundFallback: true,
            physicalInterfaces: physical, isPhysicalIndex: isPhys, isLoopbackIndex: isLoop
        ) == 0)

        // 3. `.local` resolving to IPv4 on secondary physical NIC (10.10.50.99 on en1 = 15)
        //    switches cleanly from pre-DNS guess en0 (18) to en1 (15).
        #expect(NetworkEndpoints.reconcileBoundInterfaceIndex(
            family: AF_INET,
            ipv4HostOrder: NetworkEndpoints.parseIPv4HostOrder("10.10.50.99"),
            ipv6Bytes: nil,
            requested: 18,
            allowUnboundFallback: false,
            physicalInterfaces: physical, isPhysicalIndex: isPhys, isLoopbackIndex: isLoop
        ) == 15)

        // 4. Loopback `127.0.0.1` / `::1`: stays `lo0` (1) when `lo0` was explicitly requested,
        //    clears to `0` on session fallback when a physical NIC (18) was guessed, and returns
        //    `nil` on strict physical-LAN probes.
        let loV4 = NetworkEndpoints.parseIPv4HostOrder("127.0.0.1")
        let loV6 = NetworkEndpoints.parseIPv6Bytes("::1")
        #expect(NetworkEndpoints.reconcileBoundInterfaceIndex(
            family: AF_INET, ipv4HostOrder: loV4, ipv6Bytes: nil,
            requested: 1, allowUnboundFallback: false,
            physicalInterfaces: physical, isPhysicalIndex: isPhys, isLoopbackIndex: isLoop
        ) == 1)
        #expect(NetworkEndpoints.reconcileBoundInterfaceIndex(
            family: AF_INET, ipv4HostOrder: loV4, ipv6Bytes: nil,
            requested: 18, allowUnboundFallback: true,
            physicalInterfaces: physical, isPhysicalIndex: isPhys, isLoopbackIndex: isLoop
        ) == 0)
        #expect(NetworkEndpoints.reconcileBoundInterfaceIndex(
            family: AF_INET6, ipv4HostOrder: nil, ipv6Bytes: loV6,
            requested: 18, allowUnboundFallback: false,
            physicalInterfaces: physical, isPhysicalIndex: isPhys, isLoopbackIndex: isLoop
        ) == nil)
    }

    @Test func selectPreferredResolvedAddressPrefersMatchingPhysicalNIC() {
        func makeScopedV6(_ ip: String, scope: UInt32, port: UInt16 = 4433) -> UDPAddress {
            var sin6 = sockaddr_in6()
            sin6.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
            sin6.sin6_family = sa_family_t(AF_INET6)
            sin6.sin6_port = port.bigEndian
            sin6.sin6_scope_id = scope
            _ = inet_pton(AF_INET6, ip, &sin6.sin6_addr)
            var storage = sockaddr_storage()
            withUnsafeMutableBytes(of: &storage) { dst in
                withUnsafeBytes(of: &sin6) { src in dst.copyMemory(from: src) }
            }
            return UDPAddress(storage: storage, length: socklen_t(MemoryLayout<sockaddr_in6>.size))
        }

        let physical: [NetworkEndpoints.PhysicalLANInterface] = [
            .init(
                name: "en0",
                index: 18,
                ipv4Addresses: [(NetworkEndpoints.parseIPv4HostOrder("192.168.3.195")!, 0xFFFF_FC00, "192.168.3.195")],
                hasIPv6: true
            ),
            .init(
                name: "en1",
                index: 15,
                ipv4Addresses: [(NetworkEndpoints.parseIPv4HostOrder("10.10.50.12")!, 0xFFFF_FF00, "10.10.50.12")],
                hasIPv6: true
            ),
        ]

        let wifiScoped = makeScopedV6("fe80::1891:5385:2a75:f9d1", scope: 15)
        let ethernetScoped = makeScopedV6("fe80::1891:5385:2a75:f9d1", scope: 18)
        let tunnelScoped = makeScopedV6("fe80::d211:e5ff:fe18:2dc8", scope: 28)
        let lanV4OnEn1 = UDPAddress.parseLiteral(host: "10.10.50.99", port: 4433)!

        // When mDNS lists Wi-Fi (15) ahead of Gigabit Ethernet (18), requesting en0 (18) selects scope 18.
        let pickedExact = UDPAddress.selectPreferred(
            from: [wifiScoped, ethernetScoped, lanV4OnEn1],
            boundInterfaceIndex: 18,
            physicalInterfaces: physical,
            isPhysicalIndex: { $0 == 15 || $0 == 18 },
            isTunnelIndex: { $0 == 28 }
        )
        #expect(pickedExact?.ipv6ScopeID == 18)

        // When peer is only on Wi-Fi (15) and getaddrinfo also lists a tunnel scope (28) first,
        // Tier 2 selects the active physical Wi-Fi NIC (15).
        let pickedFallbackPhys = UDPAddress.selectPreferred(
            from: [tunnelScoped, wifiScoped],
            boundInterfaceIndex: 18,
            physicalInterfaces: physical,
            isPhysicalIndex: { $0 == 15 || $0 == 18 },
            isTunnelIndex: { $0 == 28 }
        )
        #expect(pickedFallbackPhys?.ipv6ScopeID == 15)

        // Bracketed IPv6 literals parse cleanly.
        let bracketed = UDPAddress.parseLiteral(host: "[fd12:3456:789a::12]", port: 4433)
        #expect(bracketed != nil)
        #expect(bracketed?.port == 4433)
    }
}
