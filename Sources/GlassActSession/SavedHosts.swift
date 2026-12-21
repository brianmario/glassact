public import CoreGraphics
public import Foundation
public import GlassActTransport
public import GlassActWire
import ImageIO
public import Observation
import UniformTypeIdentifiers

/// Per-host (and global default) connection preferences stored alongside each saved host.
/// Raw integer values match the Viewer's existing `UserDefaults` schema so settings migrate cleanly.
public struct ConnectionSettings: Codable, Equatable, Hashable, Sendable {
    /// `0` = Entire Display, `1` = One Window (Mac Viewer).
    public var shareMode: Int
    /// Mac: `0` = Match This Mac, `1` = Scale Down, `2` = Native, `3` = Fit to Window.
    /// iPad: `0` = Fit to iPad, `1` = Scale Down, `2` = Native.
    public var resolution: Int
    /// `0` = automatic, `1` = keep high, `2` = keep medium, `3` = keep low.
    public var qualityFloor: Int
    /// `0` = balanced, `1` = prefer sharpness, `2` = prefer smooth motion.
    public var motionPreference: Int
    /// Opt in to AV1 video instead of hardware HEVC.
    public var videoAV1: Bool
    /// Opt in to GPU-native 8-bit 4:4:4 `GSC4` video on SDR connections.
    public var videoGSC4: Bool
    /// `0` = Automatic (Display P3), `1` = 10-bit Color, `2` = HDR (`ColorPreference.rawValue`).
    public var colorPreference: Int
    /// `0` = Stereo (default), `1` = 5.1 Surround, `2` = 7.1 Surround (`AudioChannelLayout.rawValue`).
    public var audioChannelLayout: Int
    /// `0` = Balanced (default), `1` = Low, `2` = High, `3` = Studio (`AudioBitratePreset.rawValue`).
    public var audioBitratePreset: Int
    /// `0` = Standard 10 ms (default), `1` = Low Latency 5 ms (`AudioFrameDuration.rawValue`).
    public var audioFrameDuration: Int
    /// Ask the host to match this display's aspect in full screen (Scale Down / Match This Mac).
    public var fullScreenReshapesHost: Bool
    /// Forward macOS system shortcuts (⌘Space, ⌘Tab, F1–F16…) while a session window has focus.
    public var sendSystemShortcuts: Bool

    public static let standard = ConnectionSettings()

    public init(
        shareMode: Int = 0,
        resolution: Int = 0,
        qualityFloor: Int = 0,
        motionPreference: Int = 0,
        videoAV1: Bool = false,
        videoGSC4: Bool = false,
        colorPreference: Int = 0,
        audioChannelLayout: Int = 0,
        audioBitratePreset: Int = 0,
        audioFrameDuration: Int = 0,
        fullScreenReshapesHost: Bool = false,
        sendSystemShortcuts: Bool = false
    ) {
        self.shareMode = shareMode
        self.resolution = resolution
        self.qualityFloor = qualityFloor
        self.motionPreference = motionPreference
        self.videoAV1 = videoAV1
        self.videoGSC4 = videoGSC4
        self.colorPreference = colorPreference
        self.audioChannelLayout = audioChannelLayout
        self.audioBitratePreset = audioBitratePreset
        self.audioFrameDuration = audioFrameDuration
        self.fullScreenReshapesHost = fullScreenReshapesHost
        self.sendSystemShortcuts = sendSystemShortcuts
    }

    private enum CodingKeys: String, CodingKey {
        case shareMode, resolution, qualityFloor, motionPreference
        case videoAV1, videoGSC4, colorPreference, audioChannelLayout, audioBitratePreset, audioFrameDuration
        case fullScreenReshapesHost, sendSystemShortcuts
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.shareMode = try c.decodeIfPresent(Int.self, forKey: .shareMode) ?? 0
        self.resolution = try c.decodeIfPresent(Int.self, forKey: .resolution) ?? 0
        self.qualityFloor = try c.decodeIfPresent(Int.self, forKey: .qualityFloor) ?? 0
        self.motionPreference = try c.decodeIfPresent(Int.self, forKey: .motionPreference) ?? 0
        self.videoAV1 = try c.decodeIfPresent(Bool.self, forKey: .videoAV1) ?? false
        self.videoGSC4 = try c.decodeIfPresent(Bool.self, forKey: .videoGSC4) ?? false
        self.colorPreference = try c.decodeIfPresent(Int.self, forKey: .colorPreference) ?? 0
        self.audioChannelLayout = try c.decodeIfPresent(Int.self, forKey: .audioChannelLayout) ?? 0
        self.audioBitratePreset = try c.decodeIfPresent(Int.self, forKey: .audioBitratePreset) ?? 0
        self.audioFrameDuration = try c.decodeIfPresent(Int.self, forKey: .audioFrameDuration) ?? 0
        self.fullScreenReshapesHost = try c.decodeIfPresent(Bool.self, forKey: .fullScreenReshapesHost) ?? false
        self.sendSystemShortcuts = try c.decodeIfPresent(Bool.self, forKey: .sendSystemShortcuts) ?? false
    }
}

/// One network address (`host` + `port`) at which a host can be reached.
public struct HostEndpoint: Codable, Equatable, Hashable, Sendable {
    public static let defaultPort: UInt16 = 4433

    public var host: String
    public var port: UInt16

    public init(host: String, port: UInt16 = HostEndpoint.defaultPort) {
        self.host = host.trimmingCharacters(in: .whitespacesAndNewlines)
        self.port = port
    }

    /// Lowercased hostname without trailing DNS root dot (`"studio.local"`).
    public var normalizedHost: String {
        Self.normalizeHost(host)
    }

    /// Canonical `host:port` key matching `KnownHosts.key(host:port:)`.
    public var normalizedKey: String {
        KnownHosts.key(host: normalizedHost, port: port)
    }

    /// True when this endpoint is an mDNS `.local` address.
    public var isLocalBonjour: Bool {
        normalizedHost.hasSuffix(".local")
    }

    /// True when this endpoint is a Tailscale address (`100.64.0.0/10`, `fd7a:115c:a1e0::/48`, or `*.ts.net`).
    public var isTailscale: Bool {
        NetworkEndpoints.isTailscaleHost(normalizedHost)
    }

    /// True when this endpoint is a Tailscale CGNAT IPv4 literal (`100.64.0.0/10`).
    public var isTailscaleIPv4: Bool {
        NetworkEndpoints.isTailscaleIPv4Host(normalizedHost)
    }

    /// True when this endpoint is a Tailscale IPv6 ULA literal (`fd7a:115c:a1e0::/48`).
    public var isTailscaleIPv6: Bool {
        NetworkEndpoints.isTailscaleIPv6Host(normalizedHost)
    }

    /// True when this endpoint is a `.local` Bonjour hostname or non-Tailscale unicast LAN IP literal.
    public var isDirectLAN: Bool {
        NetworkEndpoints.isDirectLANHost(normalizedHost)
    }

    /// Human-readable display address (`"studio.local"` or `"studio.local:4434"`).
    public var displayAddress: String {
        port == Self.defaultPort ? host : "\(host):\(port)"
    }

    public static func normalizeHost(_ raw: String) -> String {
        var h = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        while h.hasSuffix(".") { h.removeLast() }
        return h
    }

    /// Parse `"host"` or `"host:port"` (or `"[::1]:port"`), defaulting to `defaultPort`.
    public static func parse(_ raw: String, defaultPort: UInt16 = HostEndpoint.defaultPort) -> HostEndpoint? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        if trimmed.hasPrefix("["), let close = trimmed.firstIndex(of: "]") {
            let host = String(trimmed[trimmed.index(after: trimmed.startIndex)..<close])
            guard !host.isEmpty else { return nil }
            let after = trimmed[trimmed.index(after: close)...]
            if after.hasPrefix(":"), let port = UInt16(after.dropFirst()), port > 0 {
                return HostEndpoint(host: host, port: port)
            }
            return HostEndpoint(host: host, port: defaultPort)
        }
        // Only split on a single colon so bare IPv6 literals remain intact.
        if let firstColon = trimmed.firstIndex(of: ":"),
           trimmed.lastIndex(of: ":") == firstColon {
            let host = String(trimmed[..<firstColon])
            let portStr = String(trimmed[trimmed.index(after: firstColon)...])
            if !host.isEmpty, let port = UInt16(portStr), port > 0 {
                return HostEndpoint(host: host, port: port)
            }
        }
        return HostEndpoint(host: trimmed, port: defaultPort)
    }
}

/// Visual icon category for a saved host card.
public enum SavedHostDeviceKind: String, Codable, Equatable, Hashable, Sendable, CaseIterable, Identifiable {
    case macDesktop
    case macLaptop
    case linux
    case other

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .macDesktop: "Mac Desktop"
        case .macLaptop: "MacBook"
        case .linux: "Linux PC"
        case .other: "Computer"
        }
    }

    public var symbol: String {
        switch self {
        case .macDesktop: "desktopcomputer"
        case .macLaptop: "laptopcomputer"
        case .linux: "server.rack"
        case .other: "display"
        }
    }
}

/// A saved/recent host with its known network endpoints, identity key, and per-host settings.
public struct SavedHost: Identifiable, Codable, Equatable, Sendable {
    public static let maxKnownAddresses = 8

    public var id: UUID
    public var name: String
    /// True once the user explicitly renamed this host; Bonjour renames won't overwrite it.
    public var hasCustomName: Bool
    /// Normalized 64-hex SHA-256 SPKI fingerprint once observed or pinned (canonical cross-interface ID).
    public var fingerprint: String?
    /// Explicit host key entered by the user (hex or `ga1…`); empty means TOFU / `KnownHosts`.
    public var pinnedKey: String
    /// Primary address to dial when not overridden by a live Bonjour discovery.
    public var preferredAddress: HostEndpoint
    /// All known endpoints this host has answered on (most recently used first).
    public var knownAddresses: [HostEndpoint]
    public var deviceKind: SavedHostDeviceKind
    public var isPinned: Bool
    public var lastConnectedAt: Date?
    public var settings: ConnectionSettings
    /// Whether this host advertised AV1 video (`WireCaps.videoAV1` / `videoAV1GlassAct`)
    /// on its last HELLO: `nil` before a connection observes it, `false` when it offered
    /// HEVC only (so the launcher hides the `AV1` badge and qualifies its tooltip).
    public var hostSupportsAV1: Bool?
    /// Whether this host advertised 8-bit 4:4:4 `GSC4` video (`WireCaps.videoGSC4`) on HELLO.
    public var hostSupportsGSC4: Bool?
    /// Whether this host advertised 10-bit color (`WireCaps.color10Bit`) on its last HELLO.
    public var hostSupports10Bit: Bool?
    /// Whether this host advertised HDR (`WireCaps.colorHDR`) on its last HELLO.
    public var hostSupportsHDR: Bool?
    /// Whether this host advertised 5.1 / 7.1 surround audio (`WireCaps.audioOpus51` / `audioOpus71`)
    /// on its last HELLO: `nil` before observed, `false` when stereo-only.
    public var hostSupportsSurround51: Bool?
    public var hostSupportsSurround71: Bool?

    public init(
        id: UUID = UUID(),
        name: String,
        hasCustomName: Bool = false,
        fingerprint: String? = nil,
        pinnedKey: String = "",
        preferredAddress: HostEndpoint,
        knownAddresses: [HostEndpoint]? = nil,
        deviceKind: SavedHostDeviceKind = .macDesktop,
        isPinned: Bool = false,
        lastConnectedAt: Date? = nil,
        settings: ConnectionSettings = .standard,
        hostSupportsAV1: Bool? = nil,
        hostSupportsGSC4: Bool? = nil,
        hostSupports10Bit: Bool? = nil,
        hostSupportsHDR: Bool? = nil,
        hostSupportsSurround51: Bool? = nil,
        hostSupportsSurround71: Bool? = nil
    ) {
        self.id = id
        self.name = name
        self.hasCustomName = hasCustomName
        self.fingerprint = Self.normalizeFingerprint(fingerprint)
        self.pinnedKey = pinnedKey.trimmingCharacters(in: .whitespacesAndNewlines)
        self.preferredAddress = preferredAddress
        let initialAddrs = knownAddresses ?? [preferredAddress]
        self.knownAddresses = Self.deduplicatedEndpoints([preferredAddress] + initialAddrs)
        self.deviceKind = deviceKind
        self.isPinned = isPinned
        self.lastConnectedAt = lastConnectedAt.map { Date(timeIntervalSince1970: floor($0.timeIntervalSince1970)) }
        self.settings = settings
        self.hostSupportsAV1 = hostSupportsAV1
        self.hostSupportsGSC4 = hostSupportsGSC4
        self.hostSupports10Bit = hostSupports10Bit
        self.hostSupportsHDR = hostSupportsHDR
        self.hostSupportsSurround51 = hostSupportsSurround51
        self.hostSupportsSurround71 = hostSupportsSurround71
    }

    public func matchesAddress(host: String, port: UInt16) -> Bool {
        let key = HostEndpoint(host: host, port: port).normalizedKey
        return preferredAddress.normalizedKey == key
            || knownAddresses.contains { $0.normalizedKey == key }
    }

    public static func normalizeFingerprint(_ raw: String?) -> String? {
        guard let raw, !raw.isEmpty else { return nil }
        let normalized = QUICIdentity.normalize(raw)
        guard normalized.count == 64, normalized.allSatisfy(\.isHexDigit) else { return nil }
        return normalized
    }

    /// Prioritize cross-interface diversity when capping `knownAddresses` to `maxKnownAddresses`:
    /// keeps the leading (active/preferred) address first, then preserves at least one `.local`
    /// Bonjour address, Tailscale IPv4/IPv6 addresses, and LAN IPv4 addresses before secondary IPv6s
    /// so multiple SLAAC addresses never evict a Tailscale or `.local` fallback.
    public static func deduplicatedEndpoints(_ list: [HostEndpoint]) -> [HostEndpoint] {
        var seen = Set<String>()
        var unique: [HostEndpoint] = []
        for ep in list where !ep.host.isEmpty && ep.port > 0 {
            if seen.insert(ep.normalizedKey).inserted {
                unique.append(ep)
            }
        }
        guard unique.count > maxKnownAddresses else { return unique }

        var chosen: [HostEndpoint] = []
        var chosenKeys = Set<String>()
        func takeFirst(where predicate: (HostEndpoint) -> Bool) {
            guard chosen.count < maxKnownAddresses else { return }
            if let hit = unique.first(where: { !chosenKeys.contains($0.normalizedKey) && predicate($0) }) {
                chosenKeys.insert(hit.normalizedKey)
                chosen.append(hit)
            }
        }

        // 1. Always keep the leading (preferred/most-recent) endpoint at index 0.
        takeFirst { _ in true }
        // 2. Preserve key cross-path fallbacks: Tailscale IPv4, `.local` mDNS, LAN IPv4, Tailscale IPv6.
        takeFirst { $0.isTailscale && NetworkEndpoints.parseIPv4HostOrder($0.normalizedHost) != nil }
        takeFirst { $0.isLocalBonjour }
        takeFirst { $0.isDirectLAN && NetworkEndpoints.parseIPv4HostOrder($0.normalizedHost) != nil }
        takeFirst { $0.isTailscale }
        // 3. Fill remaining slots in recency/input order.
        for ep in unique where chosen.count < maxKnownAddresses {
            if chosenKeys.insert(ep.normalizedKey).inserted {
                chosen.append(ep)
            }
        }
        return chosen
    }
}

/// A saved host enriched with live Bonjour presence (if reachable on the local network right now)
/// and live 1-RTT Tailnet presence (when verified off-LAN via `SignInClient(.query)`).
public struct ResolvedSavedHost: Identifiable, Equatable, Sendable {
    public var id: UUID { host.id }
    public let host: SavedHost
    public let nearby: NearbyHost?
    /// Verified live Tailscale endpoint from a silent 1-RTT `SignInClient(.query)` probe, if reachable.
    public let tailnetEndpoint: HostEndpoint?
    /// Active endpoint to dial: live Bonjour address on LAN, verified Tailnet address when off-LAN,
    /// non-`.local` fallback when off-LAN, else `host.preferredAddress`.
    public let effectiveEndpoint: HostEndpoint

    public init(
        host: SavedHost,
        nearby: NearbyHost?,
        tailnetEndpoint: HostEndpoint? = nil,
        effectiveEndpoint: HostEndpoint
    ) {
        self.host = host
        self.nearby = nearby
        self.tailnetEndpoint = tailnetEndpoint
        self.effectiveEndpoint = effectiveEndpoint
    }

    public var isNearby: Bool { nearby != nil }
    /// True when off-LAN (`!isNearby`) and confirmed reachable right now over Tailscale.
    public var isOnTailnet: Bool { nearby == nil && tailnetEndpoint != nil }

    /// Display name: user's custom nickname, else live Bonjour name, else saved name.
    public var displayName: String {
        if host.hasCustomName, !host.name.isEmpty { return host.name }
        if let nearby, !nearby.name.isEmpty { return nearby.name }
        return host.name.isEmpty ? effectiveEndpoint.host : host.name
    }

    /// Icon symbol reflecting live Bonjour hardware hint when available.
    public var symbol: String {
        if let nearby { return nearby.symbol }
        return host.deviceKind.symbol
    }
}

/// Pure, testable value-type ledger of saved hosts with cross-interface deduplication by host key.
public struct SavedHostsLedger: Equatable, Sendable {
    public static let defaultMaxHosts = 64

    public private(set) var hosts: [SavedHost]
    public let maxHosts: Int

    public init(hosts: [SavedHost] = [], maxHosts: Int = defaultMaxHosts) {
        self.maxHosts = max(1, maxHosts)
        self.hosts = Array(hosts.prefix(self.maxHosts))
    }

    /// Result of recording or merging a host, naming any duplicate IDs that were absorbed
    /// so the store can clean up orphaned thumbnails.
    public struct UpsertResult: Equatable, Sendable {
        public let host: SavedHost
        public let absorbedIDs: [UUID]
    }

    /// Record a successful (or saved) connection. Deduplicates across interfaces by normalized
    /// host key fingerprint first, then by normalized `host:port`, merging duplicate records
    /// into one entry while preserving custom nickname, pinned status, and per-host settings.
    @discardableResult
    public mutating func recordConnection(
        host rawHost: String,
        port: UInt16,
        fingerprint rawFingerprint: String? = nil,
        pinnedKey: String = "",
        bonjourName: String? = nil,
        isLaptop: Bool? = nil,
        settings: ConnectionSettings,
        updateSettings: Bool = false,
        hostSupportsAV1: Bool? = nil,
        hostSupportsGSC4: Bool? = nil,
        hostSupports10Bit: Bool? = nil,
        hostSupportsHDR: Bool? = nil,
        hostSupportsSurround51: Bool? = nil,
        hostSupportsSurround71: Bool? = nil,
        now: Date = Date()
    ) -> UpsertResult? {
        let stamp = Date(timeIntervalSince1970: floor(now.timeIntervalSince1970))
        let endpoint = HostEndpoint(host: rawHost, port: port)
        guard !endpoint.host.isEmpty, port > 0 else { return nil }
        let fp = SavedHost.normalizeFingerprint(rawFingerprint)
            ?? SavedHost.normalizeFingerprint(pinnedKey)

        // Find every existing record that refers to this machine (same fingerprint OR same endpoint).
        let matchingIndices = hosts.indices.filter { idx in
            let existing = hosts[idx]
            if let fp, existing.fingerprint == fp { return true }
            if existing.matchesAddress(host: endpoint.host, port: endpoint.port) {
                // Only merge an address match if it has no conflicting fingerprint.
                if let fp, let existingFP = existing.fingerprint, existingFP != fp {
                    return false
                }
                return true
            }
            return false
        }

        if let primaryIndex = matchingIndices.first {
            var merged = hosts[primaryIndex]
            var absorbed: [UUID] = []

            // Absorb any additional duplicates discovered once a fingerprint bridges two addresses.
            for idx in matchingIndices.dropFirst() {
                let dup = hosts[idx]
                absorbed.append(dup.id)
                if !merged.hasCustomName, dup.hasCustomName {
                    merged.name = dup.name
                    merged.hasCustomName = true
                }
                if !merged.isPinned, dup.isPinned {
                    merged.isPinned = true
                }
                if merged.pinnedKey.isEmpty, !dup.pinnedKey.isEmpty {
                    merged.pinnedKey = dup.pinnedKey
                }
                if merged.deviceKind == .other, dup.deviceKind != .other {
                    merged.deviceKind = dup.deviceKind
                }
                if merged.hostSupportsAV1 == nil, let dupAV1 = dup.hostSupportsAV1 {
                    merged.hostSupportsAV1 = dupAV1
                }
                if merged.hostSupportsGSC4 == nil, let dupGSC4 = dup.hostSupportsGSC4 {
                    merged.hostSupportsGSC4 = dupGSC4
                }
                if merged.hostSupports10Bit == nil, let dup10 = dup.hostSupports10Bit {
                    merged.hostSupports10Bit = dup10
                }
                if merged.hostSupportsHDR == nil, let dupHDR = dup.hostSupportsHDR {
                    merged.hostSupportsHDR = dupHDR
                }
                if merged.hostSupportsSurround51 == nil, let dup51 = dup.hostSupportsSurround51 {
                    merged.hostSupportsSurround51 = dup51
                }
                if merged.hostSupportsSurround71 == nil, let dup71 = dup.hostSupportsSurround71 {
                    merged.hostSupportsSurround71 = dup71
                }
                merged.knownAddresses = SavedHost.deduplicatedEndpoints(
                    merged.knownAddresses + [dup.preferredAddress] + dup.knownAddresses
                )
            }

            if let fp { merged.fingerprint = fp }
            let trimmedPin = pinnedKey.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmedPin.isEmpty { merged.pinnedKey = trimmedPin }
            merged.preferredAddress = endpoint
            merged.knownAddresses = SavedHost.deduplicatedEndpoints([endpoint] + merged.knownAddresses)
            if !merged.hasCustomName, let bName = bonjourName, !bName.isEmpty {
                merged.name = bName
            }
            if let isLaptop {
                merged.deviceKind = isLaptop ? .macLaptop : .macDesktop
            }
            merged.lastConnectedAt = stamp
            if updateSettings {
                merged.settings = settings
            }
            if let hostSupportsAV1 {
                merged.hostSupportsAV1 = hostSupportsAV1
            }
            if let hostSupportsGSC4 {
                merged.hostSupportsGSC4 = hostSupportsGSC4
            }
            if let hostSupports10Bit {
                merged.hostSupports10Bit = hostSupports10Bit
            }
            if let hostSupportsHDR {
                merged.hostSupportsHDR = hostSupportsHDR
            }
            if let hostSupportsSurround51 {
                merged.hostSupportsSurround51 = hostSupportsSurround51
            }
            if let hostSupportsSurround71 {
                merged.hostSupportsSurround71 = hostSupportsSurround71
            }

            // Remove all old matching indices (descending) and insert updated record.
            for idx in matchingIndices.reversed() {
                hosts.remove(at: idx)
            }
            hosts.insert(merged, at: 0)
            sortAndTrim()
            return UpsertResult(host: merged, absorbedIDs: absorbed)
        }

        let displayName = (bonjourName?.isEmpty == false ? bonjourName! : endpoint.host)
        let kind: SavedHostDeviceKind = isLaptop.map { $0 ? .macLaptop : .macDesktop } ?? .macDesktop
        let created = SavedHost(
            name: displayName,
            hasCustomName: false,
            fingerprint: fp,
            pinnedKey: pinnedKey,
            preferredAddress: endpoint,
            knownAddresses: [endpoint],
            deviceKind: kind,
            isPinned: false,
            lastConnectedAt: stamp,
            settings: settings,
            hostSupportsAV1: hostSupportsAV1,
            hostSupportsGSC4: hostSupportsGSC4,
            hostSupports10Bit: hostSupports10Bit,
            hostSupportsHDR: hostSupportsHDR,
            hostSupportsSurround51: hostSupportsSurround51,
            hostSupportsSurround71: hostSupportsSurround71
        )
        hosts.insert(created, at: 0)
        sortAndTrim()
        return UpsertResult(host: created, absorbedIDs: [])
    }

    /// Update an existing saved host's editable properties (from the Host Settings sheet).
    @discardableResult
    public mutating func update(_ updated: SavedHost) -> Bool {
        guard let idx = hosts.firstIndex(where: { $0.id == updated.id }) else { return false }
        var normalized = updated
        normalized.fingerprint = SavedHost.normalizeFingerprint(updated.fingerprint)
            ?? SavedHost.normalizeFingerprint(updated.pinnedKey)
        normalized.pinnedKey = updated.pinnedKey.trimmingCharacters(in: .whitespacesAndNewlines)
        normalized.knownAddresses = SavedHost.deduplicatedEndpoints(
            [updated.preferredAddress] + updated.knownAddresses
        )
        hosts[idx] = normalized
        sortAndTrim()
        return true
    }

    /// Update only the `settings` of a saved host (e.g. toggling Send System Shortcuts mid-session).
    @discardableResult
    public mutating func updateSettings(id: UUID, _ mutate: (inout ConnectionSettings) -> Void) -> Bool {
        guard let idx = hosts.firstIndex(where: { $0.id == id }) else { return false }
        let before = hosts[idx].settings
        mutate(&hosts[idx].settings)
        return hosts[idx].settings != before
    }

    /// Toggle pinned/favorite status for a saved host.
    @discardableResult
    public mutating func togglePinned(id: UUID) -> Bool {
        guard let idx = hosts.firstIndex(where: { $0.id == id }) else { return false }
        hosts[idx].isPinned.toggle()
        sortAndTrim()
        return true
    }

    /// Remove a saved host by ID. Returns the removed record if present.
    @discardableResult
    public mutating func remove(id: UUID) -> SavedHost? {
        guard let idx = hosts.firstIndex(where: { $0.id == id }) else { return nil }
        return hosts.remove(at: idx)
    }

    /// Look up the saved host matching a fingerprint or address (fingerprint preferred).
    public func find(fingerprint: String? = nil, host: String? = nil, port: UInt16 = HostEndpoint.defaultPort) -> SavedHost? {
        if let fp = SavedHost.normalizeFingerprint(fingerprint),
           let match = hosts.first(where: { $0.fingerprint == fp }) {
            return match
        }
        if let host, !host.isEmpty {
            return hosts.first(where: { $0.matchesAddress(host: host, port: port) })
        }
        return nil
    }

    /// Merge endpoints advertised by the Host in `HOST_ENDPOINTS` (`0x25`) into the matching
    /// saved host record without overwriting `preferredAddress` or `lastConnectedAt`.
    /// Returns `true` when `knownAddresses` changed.
    @discardableResult
    public mutating func recordAdvertisedEndpoints(
        fingerprint rawFingerprint: String?,
        activeHost: String,
        activePort: UInt16,
        advertised: [WireHostEndpoint]
    ) -> Bool {
        guard !advertised.isEmpty else { return false }
        let fp = SavedHost.normalizeFingerprint(rawFingerprint)
        let idx: Int?
        if let fp, let hit = hosts.firstIndex(where: { $0.fingerprint == fp }) {
            idx = hit
        } else {
            idx = hosts.firstIndex(where: { $0.matchesAddress(host: activeHost, port: activePort) })
        }
        guard let idx else { return false }

        let converted = advertised.compactMap { ep -> HostEndpoint? in
            guard ep.port > 0, ControlMessage.isSafeEndpointHost(ep.host) else { return nil }
            return HostEndpoint(host: ep.host, port: ep.port)
        }
        guard !converted.isEmpty else { return false }

        let activeEP = HostEndpoint(host: activeHost, port: activePort)
        let before = hosts[idx].knownAddresses
        var seed: [HostEndpoint] = [hosts[idx].preferredAddress]
        if !activeEP.host.isEmpty && activeEP.port > 0 {
            seed.append(activeEP)
        }
        let merged = SavedHost.deduplicatedEndpoints(seed + converted + before)
        guard merged != before else { return false }
        hosts[idx].knownAddresses = merged
        return true
    }

    /// Reconcile saved hosts with live Bonjour discoveries, live 1-RTT Tailnet presence,
    /// and `KnownHosts` fingerprints, ensuring the same physical host never appears twice.
    public func resolveDisplayList(
        nearby: [NearbyHost],
        nearbyAccess: NearbyHosts.Access,
        tailnetReachable: [UUID: HostEndpoint] = [:],
        hasLocalTailscale: Bool = false,
        knownFingerprint: (_ host: String, _ port: UInt16) -> String?
    ) -> (saved: [ResolvedSavedHost], unvisitedNearby: [NearbyHost]) {
        var claimedNearby = Set<Int>()
        var resolved: [ResolvedSavedHost] = []
        resolved.reserveCapacity(hosts.count)

        for saved in hosts {
            // Find the best live Bonjour match for this saved host.
            var matchedIndex: Int?
            for (idx, nb) in nearby.enumerated() where !claimedNearby.contains(idx) {
                if let savedFP = saved.fingerprint,
                   let nbFP = SavedHost.normalizeFingerprint(knownFingerprint(nb.host, nb.port)),
                   nbFP == savedFP {
                    matchedIndex = idx
                    break
                }
                if saved.matchesAddress(host: nb.host, port: nb.port) {
                    matchedIndex = idx
                    break
                }
                if saved.fingerprint == nil,
                   saved.preferredAddress.port == nb.port,
                   !saved.hasCustomName,
                   saved.name.caseInsensitiveCompare(nb.name) == .orderedSame {
                    matchedIndex = idx
                    break
                }
            }

            let matchedNearby = matchedIndex.map { idx -> NearbyHost in
                claimedNearby.insert(idx)
                return nearby[idx]
            }
            let verifiedTailnet = tailnetReachable[saved.id]

            let preferredTailscale = saved.knownAddresses.first(where: { $0.isTailscale && !$0.isTailscaleIPv6 })
                ?? saved.knownAddresses.first(where: \.isTailscale)
            let effective: HostEndpoint
            if let nb = matchedNearby {
                effective = HostEndpoint(host: nb.host, port: nb.port)
            } else if let verifiedTailnet {
                effective = verifiedTailnet
            } else if nearbyAccess == .allowed,
                      hasLocalTailscale,
                      let tsAddr = preferredTailscale {
                effective = tsAddr
            } else if saved.preferredAddress.isLocalBonjour,
                      nearbyAccess == .allowed,
                      let offLan = saved.knownAddresses.first(where: { !$0.isLocalBonjour && !$0.isTailscaleIPv6 })
                        ?? saved.knownAddresses.first(where: { !$0.isLocalBonjour }) {
                effective = offLan
            } else if saved.preferredAddress.isTailscaleIPv6,
                      let tsV4 = saved.knownAddresses.first(where: { $0.isTailscale && !$0.isTailscaleIPv6 }) {
                effective = tsV4
            } else {
                effective = saved.preferredAddress
            }

            resolved.append(ResolvedSavedHost(
                host: saved,
                nearby: matchedNearby,
                tailnetEndpoint: verifiedTailnet,
                effectiveEndpoint: effective
            ))
        }

        let remainingNearby = nearby.enumerated()
            .filter { !claimedNearby.contains($0.offset) }
            .map(\.element)
        return (resolved, remainingNearby)
    }

    /// One-time migration from legacy `glassact.viewer.recents` (`[String]`) and last-used host fields.
    public mutating func importLegacyRecents(
        recents: [String],
        lastHost: String?,
        lastPort: UInt16,
        lastHostName: String?,
        lastPinnedKey: String?,
        defaultSettings: ConnectionSettings,
        knownFingerprint: (_ host: String, _ port: UInt16) -> String?,
        baseDate: Date = Date()
    ) {
        var ordered: [(endpoint: HostEndpoint, name: String?, pin: String)] = []
        if let lastHost, let ep = HostEndpoint.parse(lastHost, defaultPort: lastPort) {
            ordered.append((ep, lastHostName, lastPinnedKey ?? ""))
        }
        for raw in recents {
            guard let ep = HostEndpoint.parse(raw) else { continue }
            if !ordered.contains(where: { $0.endpoint.normalizedKey == ep.normalizedKey }) {
                ordered.append((ep, nil, ""))
            }
        }
        // Insert oldest first so the newest ends up with the latest timestamp and top rank.
        let total = ordered.count
        for (offset, item) in ordered.reversed().enumerated() {
            let fp = knownFingerprint(item.endpoint.host, item.endpoint.port)
            let stamp = baseDate.addingTimeInterval(TimeInterval(-(total - 1 - offset)))
            _ = recordConnection(
                host: item.endpoint.host,
                port: item.endpoint.port,
                fingerprint: fp,
                pinnedKey: item.pin,
                bonjourName: item.name,
                settings: defaultSettings,
                updateSettings: false,
                now: stamp
            )
        }
    }

    private mutating func sortAndTrim() {
        hosts.sort { a, b in
            if a.isPinned != b.isPinned { return a.isPinned }
            switch (a.lastConnectedAt, b.lastConnectedAt) {
            case let (da?, db?) where da != db: return da > db
            case (_?, nil): return true
            case (nil, _?): return false
            default: break
            }
            return a.name.localizedStandardCompare(b.name) == .orderedAscending
        }
        // Never evict pinned hosts when trimming over capacity.
        while hosts.count > maxHosts {
            if let dropIndex = hosts.lastIndex(where: { !$0.isPinned }) {
                hosts.remove(at: dropIndex)
            } else {
                break
            }
        }
    }
}

/// Thumbnail encoding helper for saved host cards (JPEG, aspect-preserved, blank-frame rejection).
public enum HostThumbnail {
    public static let maxWidth = 640
    public static let maxHeight = 400
    public static let jpegQuality: CGFloat = 0.78

    /// Encode a captured screen frame as a compact JPEG thumbnail, returning `nil` if the frame
    /// is empty or solid black (e.g. disconnected before first paint).
    public static func encodeJPEG(
        from frame: ScreenFrame,
        maxWidth: Int = HostThumbnail.maxWidth,
        maxHeight: Int = HostThumbnail.maxHeight,
        quality: CGFloat = HostThumbnail.jpegQuality
    ) -> Data? {
        guard frame.width > 0, frame.height > 0, !isBlank(frame),
              let cgImage = frame.image() else { return nil }
        return encodeJPEG(cgImage, maxWidth: maxWidth, maxHeight: maxHeight, quality: quality)
    }

    public static func encodeJPEG(
        _ image: CGImage,
        maxWidth: Int = HostThumbnail.maxWidth,
        maxHeight: Int = HostThumbnail.maxHeight,
        quality: CGFloat = HostThumbnail.jpegQuality
    ) -> Data? {
        let srcW = image.width, srcH = image.height
        guard srcW > 0, srcH > 0, maxWidth > 0, maxHeight > 0 else { return nil }
        let scale = min(1.0, min(Double(maxWidth) / Double(srcW), Double(maxHeight) / Double(srcH)))
        let outW = max(1, Int((Double(srcW) * scale).rounded()))
        let outH = max(1, Int((Double(srcH) * scale).rounded()))

        let rendered: CGImage
        if outW == srcW && outH == srcH && image.bitsPerComponent <= 8 {
            rendered = image
        } else {
            guard let ctx = CGContext(
                data: nil, width: outW, height: outH, bitsPerComponent: 8,
                bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue
                    | CGBitmapInfo.byteOrder32Little.rawValue
            ) else { return nil }
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: outW, height: outH))
            guard let scaled = ctx.makeImage() else { return nil }
            rendered = scaled
        }

        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(
            data as CFMutableData, UTType.jpeg.identifier as CFString, 1, nil
        ) else { return nil }
        let options: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
        CGImageDestinationAddImage(dest, rendered, options as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }

    /// Reject solid-black frames by sampling a 16×16 grid across the image.
    private static func isBlank(_ frame: ScreenFrame) -> Bool {
        let w = frame.width, h = frame.height
        guard frame.bgra.count >= w * h * 4 else { return true }
        let stepX = max(1, w / 16)
        let stepY = max(1, h / 16)
        for y in stride(from: 0, to: h, by: stepY) {
            for x in stride(from: 0, to: w, by: stepX) {
                let off = (y * w + x) * 4
                if frame.colorMode.is10Bit {
                    let word = UInt32(frame.bgra[off])
                        | (UInt32(frame.bgra[off + 1]) << 8)
                        | (UInt32(frame.bgra[off + 2]) << 16)
                        | (UInt32(frame.bgra[off + 3]) << 24)
                    if (word & 0x3FF) > 16 || ((word >> 10) & 0x3FF) > 16 || ((word >> 20) & 0x3FF) > 16 {
                        return false
                    }
                } else if frame.bgra[off] > 4 || frame.bgra[off + 1] > 4 || frame.bgra[off + 2] > 4 {
                    return false
                }
            }
        }
        return true
    }
}

/// JSON + thumbnail file-backed `@Observable` store for saved hosts (shared by Mac and iPad Viewers).
@MainActor @Observable
public final class SavedHostStore {
    public static let fileName = "saved_hosts.json"
    public static let thumbnailsFolderName = "thumbnails"

    public private(set) var hosts: [SavedHost] = []
    /// Incremented whenever any thumbnail is saved or deleted so SwiftUI cards refresh.
    public private(set) var thumbnailRevision: Int = 0

    @ObservationIgnored private let fileURL: URL
    @ObservationIgnored private let thumbnailsURL: URL
    @ObservationIgnored private var ledger: SavedHostsLedger

    public init(directory: URL = AppPaths.dataDirectoryURL) {
        self.fileURL = directory.appendingPathComponent(Self.fileName)
        self.thumbnailsURL = directory.appendingPathComponent(Self.thumbnailsFolderName, isDirectory: true)
        let loaded = Self.load(from: fileURL)
        self.ledger = SavedHostsLedger(hosts: loaded)
        self.hosts = ledger.hosts
    }

    /// True if `saved_hosts.json` does not exist yet (first run after upgrade).
    public var needsLegacyMigration: Bool {
        hosts.isEmpty && !FileManager.default.fileExists(atPath: fileURL.path)
    }

    public func migrateLegacyRecentsIfNeeded(
        recents: [String],
        lastHost: String?,
        lastPort: UInt16,
        lastHostName: String?,
        lastPinnedKey: String?,
        defaultSettings: ConnectionSettings,
        knownHosts: KnownHosts
    ) {
        guard needsLegacyMigration else { return }
        ledger.importLegacyRecents(
            recents: recents,
            lastHost: lastHost,
            lastPort: lastPort,
            lastHostName: lastHostName,
            lastPinnedKey: lastPinnedKey,
            defaultSettings: defaultSettings,
            knownFingerprint: { knownHosts.fingerprint(host: $0, port: $1) }
        )
        hosts = ledger.hosts
        persist()
    }

    @discardableResult
    public func recordConnection(
        host: String,
        port: UInt16,
        fingerprint: String? = nil,
        pinnedKey: String = "",
        bonjourName: String? = nil,
        isLaptop: Bool? = nil,
        settings: ConnectionSettings,
        updateSettings: Bool = false,
        hostSupportsAV1: Bool? = nil,
        hostSupportsGSC4: Bool? = nil,
        hostSupports10Bit: Bool? = nil,
        hostSupportsHDR: Bool? = nil,
        hostSupportsSurround51: Bool? = nil,
        hostSupportsSurround71: Bool? = nil,
        now: Date = Date()
    ) -> SavedHost? {
        guard let result = ledger.recordConnection(
            host: host,
            port: port,
            fingerprint: fingerprint,
            pinnedKey: pinnedKey,
            bonjourName: bonjourName,
            isLaptop: isLaptop,
            settings: settings,
            updateSettings: updateSettings,
            hostSupportsAV1: hostSupportsAV1,
            hostSupportsGSC4: hostSupportsGSC4,
            hostSupports10Bit: hostSupports10Bit,
            hostSupportsHDR: hostSupportsHDR,
            hostSupportsSurround51: hostSupportsSurround51,
            hostSupportsSurround71: hostSupportsSurround71,
            now: now
        ) else { return nil }
        for staleID in result.absorbedIDs {
            removeThumbnailFile(for: staleID)
        }
        hosts = ledger.hosts
        persist()
        return result.host
    }

    public func update(_ host: SavedHost) {
        guard ledger.update(host) else { return }
        hosts = ledger.hosts
        persist()
    }

    public func updateSettings(id: UUID, _ mutate: (inout ConnectionSettings) -> Void) {
        guard ledger.updateSettings(id: id, mutate) else { return }
        hosts = ledger.hosts
        persist()
    }

    public func togglePinned(id: UUID) {
        guard ledger.togglePinned(id: id) else { return }
        hosts = ledger.hosts
        persist()
    }

    @discardableResult
    public func remove(id: UUID) -> SavedHost? {
        guard let removed = ledger.remove(id: id) else { return nil }
        removeThumbnailFile(for: id)
        hosts = ledger.hosts
        persist()
        thumbnailRevision &+= 1
        return removed
    }

    public func find(fingerprint: String? = nil, host: String? = nil, port: UInt16 = HostEndpoint.defaultPort) -> SavedHost? {
        ledger.find(fingerprint: fingerprint, host: host, port: port)
    }

    @discardableResult
    public func recordAdvertisedEndpoints(
        fingerprint: String?,
        activeHost: String,
        activePort: UInt16,
        advertised: [WireHostEndpoint]
    ) -> Bool {
        guard ledger.recordAdvertisedEndpoints(
            fingerprint: fingerprint,
            activeHost: activeHost,
            activePort: activePort,
            advertised: advertised
        ) else { return false }
        hosts = ledger.hosts
        persist()
        return true
    }

    public func resolveDisplayList(
        nearby: [NearbyHost],
        nearbyAccess: NearbyHosts.Access,
        tailnetReachable: [UUID: HostEndpoint] = [:],
        hasLocalTailscale: Bool = false,
        knownHosts: KnownHosts
    ) -> (saved: [ResolvedSavedHost], unvisitedNearby: [NearbyHost]) {
        ledger.resolveDisplayList(
            nearby: nearby,
            nearbyAccess: nearbyAccess,
            tailnetReachable: tailnetReachable,
            hasLocalTailscale: hasLocalTailscale,
            knownFingerprint: { knownHosts.fingerprint(host: $0, port: $1) }
        )
    }

    // MARK: - Thumbnails

    public func thumbnailURL(for id: UUID) -> URL {
        thumbnailsURL.appendingPathComponent("\(id.uuidString).jpg")
    }

    public func thumbnailData(for id: UUID) -> Data? {
        try? Data(contentsOf: thumbnailURL(for: id))
    }

    /// Persist a pre-encoded JPEG thumbnail for `id` (0600 permissions inside `thumbnails/`).
    public func saveThumbnail(_ jpegData: Data, for id: UUID) {
        guard !jpegData.isEmpty, hosts.contains(where: { $0.id == id }) else { return }
        let fm = FileManager.default
        try? fm.createDirectory(at: thumbnailsURL, withIntermediateDirectories: true,
                                attributes: [.posixPermissions: 0o700])
        let dst = thumbnailURL(for: id)
        do {
            try jpegData.write(to: dst, options: .atomic)
            try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: dst.path)
            thumbnailRevision &+= 1
        } catch {}
    }

    /// Delete any thumbnail files whose host ID is no longer in `hosts`.
    public func pruneOrphanedThumbnails() {
        let valid = Set(hosts.map { "\($0.id.uuidString).jpg" })
        guard let files = try? FileManager.default.contentsOfDirectory(atPath: thumbnailsURL.path) else { return }
        for name in files where !valid.contains(name) {
            try? FileManager.default.removeItem(at: thumbnailsURL.appendingPathComponent(name))
        }
    }

    private func removeThumbnailFile(for id: UUID) {
        try? FileManager.default.removeItem(at: thumbnailURL(for: id))
    }

    // MARK: - Disk I/O

    private static func load(from url: URL) -> [SavedHost] {
        guard let data = try? Data(contentsOf: url) else { return [] }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return (try? decoder.decode([SavedHost].self, from: data)) ?? []
    }

    private func persist() {
        let fm = FileManager.default
        let dir = fileURL.deletingLastPathComponent()
        try? fm.createDirectory(at: dir, withIntermediateDirectories: true,
                                attributes: [.posixPermissions: 0o700])
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        guard let data = try? encoder.encode(hosts) else { return }
        do {
            try data.write(to: fileURL, options: .atomic)
            try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: fileURL.path)
        } catch {}
    }
}
