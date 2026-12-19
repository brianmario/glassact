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
}
