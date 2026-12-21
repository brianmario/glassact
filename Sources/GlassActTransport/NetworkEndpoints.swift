import Darwin
import Foundation
public import GlassActWire

/// Network interface classification, Tailscale (`utun*`) & physical LAN endpoint
/// enumeration via `getifaddrs()`, and `IP_BOUND_IF` / `IPV6_BOUND_IF` physical NIC
/// selection for direct-LAN probes and QUIC path cutover (§3.5, §6).
public enum NetworkEndpoints {
    /// One local network interface address observed on this device.
    public struct InterfaceAddress: Equatable, Hashable, Sendable {
        public var interfaceName: String
        public var interfaceIndex: UInt32
        public var flags: UInt32
        public var family: Int32
        public var address: String
        public var ipv4AddressHostOrder: UInt32?
        public var ipv4NetmaskHostOrder: UInt32?

        public init(
            interfaceName: String,
            interfaceIndex: UInt32,
            flags: UInt32,
            family: Int32,
            address: String,
            ipv4AddressHostOrder: UInt32? = nil,
            ipv4NetmaskHostOrder: UInt32? = nil
        ) {
            self.interfaceName = interfaceName
            self.interfaceIndex = interfaceIndex
            self.flags = flags
            self.family = family
            self.address = address
            self.ipv4AddressHostOrder = ipv4AddressHostOrder
            self.ipv4NetmaskHostOrder = ipv4NetmaskHostOrder
        }

        public var isUpAndRunning: Bool {
            let need = UInt32(IFF_UP | IFF_RUNNING)
            return (flags & need) == need && (flags & UInt32(IFF_LOOPBACK)) == 0
        }

        public var isPointToPoint: Bool {
            (flags & UInt32(IFF_POINTOPOINT)) != 0
        }
    }

    /// Summary of an active physical (non-tunnel, non-peer-to-peer) local LAN interface,
    /// used to pin direct-LAN probes and cutover sockets via `IP_BOUND_IF` / `IPV6_BOUND_IF`.
    public struct PhysicalLANInterface: Equatable, Hashable, Sendable {
        public var name: String
        public var index: UInt32
        public var ipv4Addresses: [(address: UInt32, netmask: UInt32, text: String)]
        public var hasIPv6: Bool

        public init(
            name: String,
            index: UInt32,
            ipv4Addresses: [(address: UInt32, netmask: UInt32, text: String)] = [],
            hasIPv6: Bool = false
        ) {
            self.name = name
            self.index = index
            self.ipv4Addresses = ipv4Addresses
            self.hasIPv6 = hasIPv6
        }

        public static func == (lhs: PhysicalLANInterface, rhs: PhysicalLANInterface) -> Bool {
            guard lhs.name == rhs.name, lhs.index == rhs.index, lhs.hasIPv6 == rhs.hasIPv6,
                  lhs.ipv4Addresses.count == rhs.ipv4Addresses.count else { return false }
            for (a, b) in zip(lhs.ipv4Addresses, rhs.ipv4Addresses) {
                if a.address != b.address || a.netmask != b.netmask || a.text != b.text { return false }
            }
            return true
        }

        public func hash(into hasher: inout Hasher) {
            hasher.combine(name)
            hasher.combine(index)
            hasher.combine(hasIPv6)
            for item in ipv4Addresses {
                hasher.combine(item.address)
                hasher.combine(item.netmask)
                hasher.combine(item.text)
            }
        }
    }

    // MARK: - Pure Address Classification

    /// True if `rawHost` is a Tailscale CGNAT IPv4 literal (`100.64.0.0/10`).
    public static func isTailscaleIPv4Host(_ rawHost: String) -> Bool {
        let host = stripBracketsAndZone(rawHost).lowercased()
        guard !host.isEmpty else { return false }
        var trimmed = host
        while trimmed.hasSuffix(".") { trimmed.removeLast() }
        guard let v4 = parseIPv4HostOrder(trimmed) else { return false }
        return (v4 & 0xFFC0_0000) == 0x6440_0000
    }

    /// True if `rawHost` is a Tailscale IPv6 ULA literal (`fd7a:115c:a1e0::/48`).
    public static func isTailscaleIPv6Host(_ rawHost: String) -> Bool {
        let host = stripBracketsAndZone(rawHost).lowercased()
        guard !host.isEmpty else { return false }
        var trimmed = host
        while trimmed.hasSuffix(".") { trimmed.removeLast() }
        guard let v6 = parseIPv6Bytes(trimmed) else { return false }
        return v6.0 == 0xfd && v6.1 == 0x7a && v6.2 == 0x11
            && v6.3 == 0x5c && v6.4 == 0xa1 && v6.5 == 0xe0
    }

    /// True if `rawHost` is a Tailscale IPv4 (`100.64.0.0/10`), Tailscale IPv6 ULA
    /// (`fd7a:115c:a1e0::/48`), or Tailscale MagicDNS name (`*.ts.net`).
    public static func isTailscaleHost(_ rawHost: String) -> Bool {
        let host = stripBracketsAndZone(rawHost).lowercased()
        guard !host.isEmpty else { return false }
        var trimmed = host
        while trimmed.hasSuffix(".") { trimmed.removeLast() }
        if trimmed.hasSuffix(".ts.net") { return true }
        return isTailscaleIPv4Host(trimmed) || isTailscaleIPv6Host(trimmed)
    }

    /// True if `rawHost` is a `.local` Bonjour hostname or a non-Tailscale, non-loopback,
    /// non-link-local unicast LAN IP literal (RFC 1918 IPv4 or ULA/global IPv6).
    public static func isDirectLANHost(_ rawHost: String) -> Bool {
        let host = stripBracketsAndZone(rawHost).lowercased()
        guard !host.isEmpty, !isTailscaleHost(host) else { return false }
        var trimmed = host
        while trimmed.hasSuffix(".") { trimmed.removeLast() }
        if trimmed.hasSuffix(".local") { return true }
        if let v4 = parseIPv4HostOrder(trimmed) {
            return isDialableLANIPv4(v4)
        }
        if let v6 = parseIPv6Bytes(trimmed) {
            return isDialableLANIPv6(v6)
        }
        return false
    }

    /// Parses a dotted-quad IPv4 literal into host-byte-order `UInt32`.
    public static func parseIPv4HostOrder(_ rawHost: String) -> UInt32? {
        let clean = stripBracketsAndZone(rawHost)
        var addr = in_addr()
        guard inet_pton(AF_INET, clean, &addr) == 1 else { return nil }
        return UInt32(bigEndian: addr.s_addr)
    }

    public typealias IPv6Bytes = (
        UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8,
        UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8, UInt8
    )

    public static func parseIPv6Bytes(_ rawHost: String) -> IPv6Bytes? {
        let clean = stripBracketsAndZone(rawHost)
        var addr6 = in6_addr()
        guard inet_pton(AF_INET6, clean, &addr6) == 1 else { return nil }
        return withUnsafeBytes(of: &addr6) { buf in
            (
                buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7],
                buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15]
            )
        }
    }

    private static func stripBracketsAndZone(_ raw: String) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.hasPrefix("["), s.hasSuffix("]"), s.count >= 2 {
            s.removeFirst()
            s.removeLast()
        }
        if let pct = s.firstIndex(of: "%") {
            s = String(s[..<pct])
        }
        return s
    }

    /// True for unicast IPv4 addresses usable across a LAN (excludes `0.0.0.0/8`,
    /// loopback `127.0.0.0/8`, link-local `169.254.0.0/16`, Tailscale CGNAT `100.64.0.0/10`,
    /// and multicast/broadcast `224.0.0.0/3`).
    public static func isDialableLANIPv4(_ hostOrder: UInt32) -> Bool {
        let top8 = hostOrder >> 24
        if top8 == 0 || top8 == 127 || top8 >= 224 { return false }
        if (hostOrder & 0xFFFF_0000) == 0xA9FE_0000 { return false } // 169.254.0.0/16
        if (hostOrder & 0xFFC0_0000) == 0x6440_0000 { return false } // 100.64.0.0/10
        return true
    }

    /// True for unicast non-loopback, non-link-local, non-Tailscale IPv6 addresses.
    /// Excludes `::`, `::1`, IPv4-mapped `::ffff:0:0/96`, link-local `fe80::/10`,
    /// multicast `ff00::/8`, and Tailscale `fd7a:115c:a1e0::/48`.
    public static func isDialableLANIPv6(_ b: IPv6Bytes) -> Bool {
        if b.0 == 0xff { return false } // multicast
        if b.0 == 0xfe && (b.1 & 0xc0) == 0x80 { return false } // fe80::/10 link-local
        if b.0 == 0xfd && b.1 == 0x7a && b.2 == 0x11 && b.3 == 0x5c && b.4 == 0xa1 && b.5 == 0xe0 {
            return false // Tailscale ULA
        }
        let allZeroPrefix = b.0 == 0 && b.1 == 0 && b.2 == 0 && b.3 == 0 && b.4 == 0
            && b.5 == 0 && b.6 == 0 && b.7 == 0 && b.8 == 0 && b.9 == 0
        if allZeroPrefix {
            // Unspecified ::, loopback ::1, or IPv4-mapped ::ffff:a.b.c.d
            if b.10 == 0 && b.11 == 0 && b.12 == 0 && b.13 == 0 && b.14 == 0 && (b.15 == 0 || b.15 == 1) {
                return false
            }
            if b.10 == 0xff && b.11 == 0xff {
                return false
            }
        }
        return true
    }

    /// Interface names excluded from physical LAN discovery/binding: tunnels (`utun*`,
    /// `ipsec*`, `ppp*`, `gif*`, `stf*`), Apple peer-to-peer / internal links (`awdl*`,
    /// `llw*`, `anpi*`, `anri*`, `nan*`, `ap*`), and hypervisor virtual bridges (`vmenet*`, `bridge100`).
    public static func isPhysicalLANInterfaceName(_ name: String) -> Bool {
        let n = name.lowercased()
        let excludedPrefixes = [
            "lo", "utun", "tun", "tap", "ipsec", "ppp", "gif", "stf",
            "awdl", "llw", "anpi", "anri", "nan", "ap", "vmenet", "vmnet", "pktap", "ipddp", "feth",
        ]
        for p in excludedPrefixes where n.hasPrefix(p) {
            return false
        }
        if n == "bridge100" {
            return false
        }
        if n.hasPrefix("bridge") && n != "bridge0" {
            return false
        }
        return true
    }

    public static func isTunnelInterfaceName(_ name: String) -> Bool {
        let n = name.lowercased()
        return n.hasPrefix("utun") || n.hasPrefix("tun") || n.hasPrefix("wg") || n.hasPrefix("tailscale")
    }

    /// Resolves a kernel interface index (`1..N`) to its BSD interface name (`"en0"`, `"utun4"`, etc.).
    public static func interfaceName(forIndex index: UInt32) -> String? {
        guard index > 0 else { return nil }
        var buf = [CChar](repeating: 0, count: Int(IF_NAMESIZE) + 1)
        guard if_indextoname(index, &buf) != nil else { return nil }
        let name = String(decoding: buf.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self)
        return name.isEmpty ? nil : name
    }

    public static func isPhysicalLANInterfaceIndex(_ index: UInt32) -> Bool {
        guard let name = interfaceName(forIndex: index) else { return false }
        return isPhysicalLANInterfaceName(name)
    }

    public static func isLoopbackInterfaceIndex(_ index: UInt32) -> Bool {
        guard let name = interfaceName(forIndex: index) else { return false }
        return name.lowercased().hasPrefix("lo")
    }

    public static func isTunnelInterfaceIndex(_ index: UInt32) -> Bool {
        guard let name = interfaceName(forIndex: index) else { return false }
        return isTunnelInterfaceName(name)
    }

    // MARK: - Live System Enumeration (`getifaddrs`)

    /// Captures all active non-loopback `AF_INET` and `AF_INET6` interface addresses via `getifaddrs()`.
    public static func currentInterfaceAddresses() -> [InterfaceAddress] {
        var head: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&head) == 0, let first = head else { return [] }
        defer { freeifaddrs(first) }

        var results: [InterfaceAddress] = []
        var cur: UnsafeMutablePointer<ifaddrs>? = first
        while let ifa = cur?.pointee {
            defer { cur = ifa.ifa_next }
            guard let sa = ifa.ifa_addr else { continue }
            let family = Int32(sa.pointee.sa_family)
            guard family == AF_INET || family == AF_INET6 else { continue }
            let flags = ifa.ifa_flags
            guard (flags & UInt32(IFF_UP)) != 0, (flags & UInt32(IFF_LOOPBACK)) == 0 else { continue }
            let name = String(cString: ifa.ifa_name)
            let ifIndex = if_nametoindex(ifa.ifa_name)

            if family == AF_INET {
                let sin = sa.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
                var addrCopy = sin.sin_addr
                var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
                guard inet_ntop(AF_INET, &addrCopy, &buf, socklen_t(buf.count)) != nil else { continue }
                let text = String(decoding: buf.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self)
                let v4Host = UInt32(bigEndian: sin.sin_addr.s_addr)
                var maskHost: UInt32?
                if let maskSA = ifa.ifa_netmask, Int32(maskSA.pointee.sa_family) == AF_INET {
                    let maskSin = maskSA.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
                    maskHost = UInt32(bigEndian: maskSin.sin_addr.s_addr)
                }
                results.append(InterfaceAddress(
                    interfaceName: name,
                    interfaceIndex: ifIndex,
                    flags: flags,
                    family: AF_INET,
                    address: text,
                    ipv4AddressHostOrder: v4Host,
                    ipv4NetmaskHostOrder: maskHost
                ))
            } else if family == AF_INET6 {
                let sin6 = sa.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { $0.pointee }
                if sin6.sin6_scope_id != 0 { continue } // scoped link-local cannot be dialed remotely
                var addr6 = sin6.sin6_addr
                var buf = [CChar](repeating: 0, count: Int(INET6_ADDRSTRLEN))
                guard inet_ntop(AF_INET6, &addr6, &buf, socklen_t(buf.count)) != nil else { continue }
                let text = String(decoding: buf.prefix(while: { $0 != 0 }).map { UInt8(bitPattern: $0) }, as: UTF8.self)
                results.append(InterfaceAddress(
                    interfaceName: name,
                    interfaceIndex: ifIndex,
                    flags: flags,
                    family: AF_INET6,
                    address: text
                ))
            }
        }
        return results
    }

    // MARK: - Derived Views (Pure + Testable Over `[InterfaceAddress]`)

    /// True if any active `utun*`/tunnel interface currently holds a Tailscale IPv4 or IPv6 address.
    public static func hasActiveTailscaleInterface(
        in interfaces: [InterfaceAddress] = currentInterfaceAddresses()
    ) -> Bool {
        interfaces.contains { ifa in
            ifa.isUpAndRunning && isTunnelInterfaceName(ifa.interfaceName) && isTailscaleHost(ifa.address)
        }
    }

    /// Active physical LAN interfaces (`en0`, `en1`, etc.) suitable for `IP_BOUND_IF` / `IPV6_BOUND_IF`.
    public static func activePhysicalLANInterfaces(
        in interfaces: [InterfaceAddress] = currentInterfaceAddresses()
    ) -> [PhysicalLANInterface] {
        var byName: [String: PhysicalLANInterface] = [:]
        var order: [String] = []

        for ifa in interfaces {
            guard ifa.isUpAndRunning, !ifa.isPointToPoint, ifa.interfaceIndex > 0,
                  isPhysicalLANInterfaceName(ifa.interfaceName) else { continue }

            if ifa.family == AF_INET,
               let v4 = ifa.ipv4AddressHostOrder,
               isDialableLANIPv4(v4) {
                let mask = ifa.ipv4NetmaskHostOrder ?? 0xFFFF_FF00
                if byName[ifa.interfaceName] == nil {
                    order.append(ifa.interfaceName)
                    byName[ifa.interfaceName] = PhysicalLANInterface(name: ifa.interfaceName, index: ifa.interfaceIndex)
                }
                byName[ifa.interfaceName]?.ipv4Addresses.append((v4, mask, ifa.address))
            } else if ifa.family == AF_INET6,
                      let v6 = parseIPv6Bytes(ifa.address),
                      isDialableLANIPv6(v6) {
                if byName[ifa.interfaceName] == nil {
                    order.append(ifa.interfaceName)
                    byName[ifa.interfaceName] = PhysicalLANInterface(name: ifa.interfaceName, index: ifa.interfaceIndex)
                }
                byName[ifa.interfaceName]?.hasIPv6 = true
            }
        }

        // Prefer `en0`, `en1`, ... in deterministic natural interface order.
        return order.sorted { $0.localizedStandardCompare($1) == .orderedAscending }
            .compactMap { byName[$0] }
    }

    /// Chooses the best physical LAN interface index (`IP_BOUND_IF` / `IPV6_BOUND_IF`) to
    /// reach `targetHost` while bypassing `utun*` VPN / Tailscale default routes.
    /// Returns `0` when `targetHost` is a Tailscale address or no matching physical NIC is up.
    public static func preferredPhysicalInterfaceIndex(
        forHost targetHost: String,
        in physicalInterfaces: [PhysicalLANInterface] = activePhysicalLANInterfaces()
    ) -> UInt32 {
        guard !isTailscaleHost(targetHost), !physicalInterfaces.isEmpty else { return 0 }

        if let targetV4 = parseIPv4HostOrder(targetHost) {
            guard isDialableLANIPv4(targetV4) else { return 0 }
            // 1. Exact L2 subnet match (`(local & mask) == (target & mask)`).
            for nic in physicalInterfaces {
                for entry in nic.ipv4Addresses where entry.netmask != 0 {
                    if (entry.address & entry.netmask) == (targetV4 & entry.netmask) {
                        return nic.index
                    }
                }
            }
            // 2. Fallback to the primary IPv4 physical NIC (for routed multi-VLAN office LANs).
            if let firstV4 = physicalInterfaces.first(where: { !$0.ipv4Addresses.isEmpty }) {
                return firstV4.index
            }
            return 0
        }

        if let targetV6 = parseIPv6Bytes(targetHost) {
            guard isDialableLANIPv6(targetV6) else { return 0 }
            return physicalInterfaces.first(where: \.hasIPv6)?.index ?? 0
        }

        // Hostname (e.g. `studio.local`): bind to the primary IPv4-capable physical NIC if present.
        // Post-resolution `reconcileBoundInterfaceIndex` adapts to the actual resolved IPv4 subnet
        // or scoped link-local IPv6 `sin6_scope_id` on multi-NIC devices.
        if targetHost.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: ".")).hasSuffix(".local") {
            return (physicalInterfaces.first(where: { !$0.ipv4Addresses.isEmpty }) ?? physicalInterfaces.first)?.index ?? 0
        }
        return 0
    }

    /// Reconciles a pre-DNS `requested` physical interface index (`IP_BOUND_IF` / `IPV6_BOUND_IF`)
    /// against the actual resolved `AF_INET` or `AF_INET6` socket address:
    /// - Scoped link-local IPv6 (`ipv6ScopeID != 0`, e.g. mDNS `.local` `fe80::%en1`) must never
    ///   bind `IPV6_BOUND_IF` to a different interface index (`EHOSTUNREACH` on `send()`); clamps
    ///   to `ipv6ScopeID` when it is a physical LAN NIC (or matching loopback).
    /// - Resolved `AF_INET` LAN addresses re-match `physicalInterfaces` by L2 subnet so a `.local`
    ///   hostname resolving onto a secondary physical NIC (`en1`) switches cleanly from `en0`.
    /// - Returns `nil` only when `requested > 0`, `!allowUnboundFallback` (strict physical-LAN
    ///   probe / cutover), and the resolved address cannot bind to a valid physical LAN NIC.
    public static func reconcileBoundInterfaceIndex(
        family: Int32,
        ipv4HostOrder: UInt32?,
        ipv6Bytes: IPv6Bytes?,
        ipv6ScopeID: UInt32 = 0,
        requested: UInt32,
        allowUnboundFallback: Bool,
        physicalInterfaces: [PhysicalLANInterface] = activePhysicalLANInterfaces(),
        isPhysicalIndex: (UInt32) -> Bool = isPhysicalLANInterfaceIndex,
        isLoopbackIndex: (UInt32) -> Bool = isLoopbackInterfaceIndex
    ) -> UInt32? {
        guard requested > 0 else { return 0 }

        if family == AF_INET6 {
            if ipv6ScopeID != 0 {
                if ipv6ScopeID == requested {
                    return ipv6ScopeID
                }
                if physicalInterfaces.contains(where: { $0.index == ipv6ScopeID }) || isPhysicalIndex(ipv6ScopeID) {
                    return ipv6ScopeID
                }
                if isLoopbackIndex(ipv6ScopeID) {
                    return isLoopbackIndex(requested) ? ipv6ScopeID : (allowUnboundFallback ? 0 : nil)
                }
                return allowUnboundFallback ? 0 : nil
            }
            guard let v6 = ipv6Bytes else { return allowUnboundFallback ? 0 : nil }
            if !isDialableLANIPv6(v6) {
                if isLoopbackIndex(requested) { return requested }
                return allowUnboundFallback ? 0 : nil
            }
            if physicalInterfaces.contains(where: { $0.index == requested && $0.hasIPv6 }) {
                return requested
            }
            if let firstV6 = physicalInterfaces.first(where: \.hasIPv6) {
                return firstV6.index
            }
            if isPhysicalIndex(requested) {
                return requested
            }
            return allowUnboundFallback ? 0 : nil
        }

        if family == AF_INET {
            guard let v4 = ipv4HostOrder else { return allowUnboundFallback ? 0 : nil }
            if !isDialableLANIPv4(v4) {
                if isLoopbackIndex(requested) { return requested }
                return allowUnboundFallback ? 0 : nil
            }
            if let reqNIC = physicalInterfaces.first(where: { $0.index == requested }),
               reqNIC.ipv4Addresses.contains(where: { $0.netmask != 0 && ($0.address & $0.netmask) == (v4 & $0.netmask) }) {
                return requested
            }
            if let matchingNIC = physicalInterfaces.first(where: { nic in
                nic.ipv4Addresses.contains(where: { $0.netmask != 0 && ($0.address & $0.netmask) == (v4 & $0.netmask) })
            }) {
                return matchingNIC.index
            }
            if physicalInterfaces.contains(where: { $0.index == requested && !$0.ipv4Addresses.isEmpty }) {
                return requested
            }
            if let firstV4 = physicalInterfaces.first(where: { !$0.ipv4Addresses.isEmpty }) {
                return firstV4.index
            }
            if isLoopbackIndex(requested) || isPhysicalIndex(requested) {
                return requested
            }
            return allowUnboundFallback ? 0 : nil
        }

        return allowUnboundFallback ? 0 : requested
    }

    /// Builds the Host's deterministic, bounded `HOST_ENDPOINTS` (`0x25`) advertisement list
    /// from local interfaces (`Tailscale IPv4`, `Tailscale IPv6`, `LAN IPv4`s, `.local` mDNS, `LAN IPv6`s).
    public static func discoverHostEndpoints(
        port: UInt16,
        localBonjourHost: String? = nil,
        interfaces: [InterfaceAddress] = currentInterfaceAddresses(),
        maxEndpoints: Int = ControlMessage.maxHostEndpoints
    ) -> [WireHostEndpoint] {
        guard port > 0, maxEndpoints > 0 else { return [] }

        var tailscaleV4: [String] = []
        var tailscaleV6: [String] = []
        var lanV4: [String] = []
        var lanV6: [String] = []

        for ifa in interfaces where ifa.isUpAndRunning {
            if isTunnelInterfaceName(ifa.interfaceName) && isTailscaleHost(ifa.address) {
                if ifa.family == AF_INET {
                    tailscaleV4.append(ifa.address)
                } else if ifa.family == AF_INET6 {
                    tailscaleV6.append(ifa.address)
                }
                continue
            }
            guard !ifa.isPointToPoint, isPhysicalLANInterfaceName(ifa.interfaceName) else { continue }
            if ifa.family == AF_INET, let v4 = ifa.ipv4AddressHostOrder, isDialableLANIPv4(v4) {
                lanV4.append(ifa.address)
            } else if ifa.family == AF_INET6, let v6 = parseIPv6Bytes(ifa.address), isDialableLANIPv6(v6) {
                lanV6.append(ifa.address)
            }
        }

        tailscaleV4.sort()
        tailscaleV6.sort()
        lanV4.sort()
        lanV6.sort()

        var out: [WireHostEndpoint] = []
        var seenHosts = Set<String>()

        func append(kind: UInt8, host raw: String) {
            guard out.count < maxEndpoints else { return }
            var clean = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            while clean.hasSuffix(".") { clean.removeLast() }
            guard ControlMessage.isSafeEndpointHost(clean) else { return }
            let key = clean.lowercased()
            if seenHosts.insert(key).inserted {
                out.append(WireHostEndpoint(kind: kind, port: port, host: clean))
            }
        }

        for h in tailscaleV4 { append(kind: HostEndpointKind.tailscale, host: h) }
        for h in tailscaleV6 { append(kind: HostEndpointKind.tailscale, host: h) }
        for h in lanV4 { append(kind: HostEndpointKind.lan, host: h) }
        if let bonjour = localBonjourHost,
           bonjour.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: ".")).hasSuffix(".local") {
            append(kind: HostEndpointKind.lan, host: bonjour)
        }
        for h in lanV6 { append(kind: HostEndpointKind.lan, host: h) }

        return out
    }
}
