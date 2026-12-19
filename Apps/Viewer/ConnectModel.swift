import Foundation
import GlassActSession
import GlassActTransport
import Observation
import Security

/// What the connect window shows and edits. The app delegate owns the
/// session and drives `phase`; the view only reads it and triggers connect /
/// cancel / edit actions. Main thread.
@MainActor @Observable
final class ConnectModel {
    enum ShareMode: Int, CaseIterable, Identifiable {
        case display = 0, window = 1
        var id: Int { rawValue }
    }

    /// Raw values are persisted, so keep them stable; the RESIZE geometry
    /// mode is `rawValue + 1`.
    enum Resolution: Int, CaseIterable, Identifiable {
        case matchThisMac = 0, scaleToFit = 1, native = 2, fillWindow = 3
        var id: Int { rawValue }
        /// Picker order: most to least common.
        static let ordered: [Resolution] = [.matchThisMac, .fillWindow, .scaleToFit, .native]

        var title: String {
            switch self {
            case .matchThisMac: "Match This Mac"
            case .fillWindow: "Fit to Window"
            case .scaleToFit: "Scale Down"
            case .native: "Native"
            }
        }

        var explanation: String {
            switch self {
            case .matchThisMac: "The host switches to this display’s resolution, for a sharp, pixel-for-pixel picture."
            case .fillWindow: "The host adds a virtual display the size of your window, and follows it as you resize."
            case .scaleToFit: "The host’s display stays as it is; its picture is scaled down to fit your window, and re-fitted when you make the window bigger or clearly smaller."
            case .native: "Every pixel at full size. Move the pointer to an edge to pan around."
            }
        }
    }

    enum Phase: Equatable {
        case idle
        case connecting
        /// The host is asking its user; both screens show `code`.
        case awaitingApproval(code: String)
        /// The host takes new viewers that sign in with its Mac's account.
        case signingIn
        case reconnecting(attempt: Int)
        case choosingWindow
        /// Connected; the session window opens once the first picture has
        /// arrived, so it never shows black.
        case loadingPicture
        case inSession

        var approvalCode: String? {
            if case let .awaitingApproval(code) = self { code } else { nil }
        }
    }

    struct Notice: Equatable {
        enum Kind { case info, problem }
        var kind: Kind
        var text: String
        /// The raw reason, for the curious (tooltip).
        var detail: String?
    }

    // Active dial target (populated from a saved card, a nearby card, the New Connection sheet, or CLI args).
    var host = "" {
        didSet { if host != oldValue, host != chosenNearby?.host { chosenNearby = nil } }
    }
    var port = "4433"
    var hostKey = ""
    var shareMode: ShareMode = .display
    var resolution: Resolution = .matchThisMac
    var showAdvanced = false
    /// The nearby Mac the address came from, for its name and hardware hint.
    private(set) var chosenNearby: NearbyHost?
    /// The saved host currently being dialed or in session, if any.
    var activeHostID: UUID?
    /// Per-host settings resolved for the active dial/session.
    var activeSettings: ConnectionSettings = ViewerSettings.shared.defaultConnectionSettings
    /// Whether `activeSettings` should overwrite an existing saved host's settings on connect
    /// (true when explicitly configured in the New Connection sheet, false when reconnecting via a card
    /// with a one-off mode override like "Connect to One Window").
    var persistActiveSettingsOnConnect = false

    // Launcher UI state
    var searchQuery = ""
    var showingNewConnection = false
    var editingHost: SavedHost?

    var phase: Phase = .idle
    var notice: Notice?
    /// The last run crashed or hung, and the report waits for an answer (§13).
    var crashNotice: CrashNotice?
    /// Secondary line under "Connecting…" once a dial has failed quietly.
    var connectHint: String?
    private(set) var recents: [String] = []
    let nearby = NearbyHosts()
    private(set) var tailnetPresence: TailnetPresenceMonitor?
    let savedHosts: SavedHostStore
    let knownHosts: KnownHosts
    let permissions: ViewerPermissions

    // Sign in (phase .signingIn): the host Mac's account. The password is
    // cleared after every attempt.
    var signInUser = ""
    var signInPassword = ""
    var signInSaveUnlockPassword = false
    var signInError: String?
    var signInBusy = false
    /// The host's key, shown on a first connection so it can be compared.
    var signInHostKey: String?

    var canSignIn: Bool {
        phase == .signingIn && !signInBusy
            && !signInUser.trimmingCharacters(in: .whitespaces).isEmpty && !signInPassword.isEmpty
    }

    @ObservationIgnored var onConnect: () -> Void = {}
    @ObservationIgnored var onCancel: () -> Void = {}
    @ObservationIgnored var onSignIn: () -> Void = {}
    @ObservationIgnored var onReportCrash: () -> Void = {}
    @ObservationIgnored var onDismissCrash: () -> Void = {}
    @ObservationIgnored var onOpenSettings: () -> Void = {}
    @ObservationIgnored var onForgetHostKey: (_ host: SavedHost) -> Void = { _ in }

    init(savedHosts: SavedHostStore, knownHosts: KnownHosts, permissions: ViewerPermissions) {
        self.savedHosts = savedHosts
        self.knownHosts = knownHosts
        self.permissions = permissions
    }

    var trimmedHost: String { host.trimmingCharacters(in: .whitespaces) }
    var canConnect: Bool { phase == .idle && !trimmedHost.isEmpty }
    /// "Alex’s Mac mini" when picked from saved/nearby hosts, else the address.
    var displayName: String {
        if let id = activeHostID, let saved = savedHosts.hosts.first(where: { $0.id == id }), !saved.name.isEmpty {
            return saved.name
        }
        let name = chosenNearby?.name ?? trimmedHost
        return name.isEmpty ? "the host" : name
    }

    func configureTailnetPresence(identity: SecIdentity?) {
        tailnetPresence?.stop()
        tailnetPresence = TailnetPresenceMonitor(probe: EndpointProber.live(identity: identity))
    }

    func startTailnetPresence() {
        tailnetPresence?.start { [weak self] in
            guard let self else { return ([], [], KnownHosts(url: URL(fileURLWithPath: "/dev/null"))) }
            return (self.savedHosts.hosts, self.nearby.hosts, self.knownHosts)
        }
    }

    func stopTailnetPresence() {
        tailnetPresence?.stop()
    }

    /// Deduplicated display list of saved hosts (enriched with live Bonjour + 1-RTT Tailnet status)
    /// and unvisited nearby hosts, filtered by `searchQuery`.
    var resolvedLists: (saved: [ResolvedSavedHost], unvisitedNearby: [NearbyHost]) {
        let raw = savedHosts.resolveDisplayList(
            nearby: nearby.hosts,
            nearbyAccess: nearby.access,
            tailnetReachable: tailnetPresence?.reachableEndpoints ?? [:],
            hasLocalTailscale: tailnetPresence?.hasLocalTailscale ?? false,
            knownHosts: knownHosts
        )
        let q = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return raw }
        let filteredSaved = raw.saved.filter { item in
            item.displayName.localizedCaseInsensitiveContains(q)
                || item.effectiveEndpoint.host.localizedCaseInsensitiveContains(q)
                || item.host.knownAddresses.contains { $0.host.localizedCaseInsensitiveContains(q) }
        }
        let filteredNearby = raw.unvisitedNearby.filter { nb in
            nb.name.localizedCaseInsensitiveContains(q) || nb.host.localizedCaseInsensitiveContains(q)
        }
        return (filteredSaved, filteredNearby)
    }

    func choose(_ nearbyHost: NearbyHost) {
        chosenNearby = nearbyHost
        host = nearbyHost.host
        port = String(nearbyHost.port)
        notice = nil
    }

    func isChosen(_ nearbyHost: NearbyHost) -> Bool {
        chosenNearby?.name == nearbyHost.name && trimmedHost == nearbyHost.host
    }

    /// Connect directly to a saved host card using its per-host settings (with optional one-off share-mode override).
    func connectToSaved(_ resolved: ResolvedSavedHost, shareModeOverride: ShareMode? = nil) {
        guard phase == .idle else { return }
        activeHostID = resolved.host.id
        chosenNearby = resolved.nearby
        host = resolved.effectiveEndpoint.host
        port = String(resolved.effectiveEndpoint.port)
        hostKey = resolved.host.pinnedKey
        var s = resolved.host.settings
        if let override = shareModeOverride {
            s.shareMode = override.rawValue
        }
        activeSettings = s
        shareMode = ShareMode(rawValue: s.shareMode) ?? .display
        resolution = Resolution(rawValue: s.resolution) ?? .matchThisMac
        persistActiveSettingsOnConnect = false
        notice = nil
        onConnect()
    }

    /// Connect directly to a live Bonjour host that isn't saved yet, using the global defaults for new connections.
    func connectToNearby(_ nearbyHost: NearbyHost, shareModeOverride: ShareMode? = nil) {
        guard phase == .idle else { return }
        activeHostID = nil
        chosenNearby = nearbyHost
        host = nearbyHost.host
        port = String(nearbyHost.port)
        hostKey = ""
        var s = ViewerSettings.shared.defaultConnectionSettings
        if let override = shareModeOverride {
            s.shareMode = override.rawValue
        }
        activeSettings = s
        shareMode = ShareMode(rawValue: s.shareMode) ?? .display
        resolution = Resolution(rawValue: s.resolution) ?? .matchThisMac
        persistActiveSettingsOnConnect = false
        notice = nil
        onConnect()
    }

    /// Connect from the New Connection sheet with explicit address + connection settings.
    func connectNew(
        address: String,
        port: String,
        hostKey: String,
        settings: ConnectionSettings,
        deviceKind: SavedHostDeviceKind? = nil
    ) {
        guard phase == .idle else { return }
        let trimmedAddress = address.trimmingCharacters(in: .whitespacesAndNewlines)
        let parsed = HostEndpoint.parse(trimmedAddress, defaultPort: UInt16(port.trimmingCharacters(in: .whitespaces)) ?? 4433)
        let dialHost = parsed?.host ?? trimmedAddress
        let dialPort = parsed?.port ?? (UInt16(port.trimmingCharacters(in: .whitespaces)) ?? 4433)

        // Check if this address matches an already-saved host (e.g. user typed an existing host).
        let existing = savedHosts.find(
            fingerprint: SavedHost.normalizeFingerprint(hostKey) ?? knownHosts.fingerprint(host: dialHost, port: dialPort),
            host: dialHost,
            port: dialPort
        )
        activeHostID = existing?.id
        chosenNearby = nearby.hosts.first {
            HostEndpoint.normalizeHost($0.host) == HostEndpoint.normalizeHost(dialHost) && $0.port == dialPort
        }
        host = dialHost
        self.port = String(dialPort)
        self.hostKey = hostKey.trimmingCharacters(in: .whitespacesAndNewlines)
        activeSettings = settings
        shareMode = ShareMode(rawValue: settings.shareMode) ?? .display
        resolution = Resolution(rawValue: settings.resolution) ?? .matchThisMac
        persistActiveSettingsOnConnect = true
        if let kind = deviceKind, var existing {
            existing.deviceKind = kind
            savedHosts.update(existing)
        }
        showingNewConnection = false
        notice = nil
        onConnect()
    }

    /// Create a saved entry for an unvisited nearby host and immediately open its Host Settings editor.
    func saveAndEditNearby(_ nearbyHost: NearbyHost) {
        let fp = knownHosts.fingerprint(host: nearbyHost.host, port: nearbyHost.port)
        let saved = savedHosts.recordConnection(
            host: nearbyHost.host,
            port: nearbyHost.port,
            fingerprint: fp,
            bonjourName: nearbyHost.name,
            isLaptop: nearbyHost.isLaptop,
            settings: ViewerSettings.shared.defaultConnectionSettings,
            updateSettings: false
        )
        if let saved {
            editingHost = saved
        }
    }

    func removeSavedHost(_ host: SavedHost, forgetKey: Bool) {
        savedHosts.remove(id: host.id)
        if activeHostID == host.id { activeHostID = nil }
        if forgetKey {
            onForgetHostKey(host)
        }
    }

    // MARK: - Persistence (stored keys; keep them stable)

    private static let keys = (host: "glassact.viewer.host", port: "glassact.viewer.port",
                               fingerprint: "glassact.viewer.fingerprint",
                               displayMode: "glassact.viewer.displayMode",
                               singleWindow: "glassact.viewer.singleWindow",
                               hostName: "glassact.viewer.hostName",
                               recents: "glassact.viewer.recents")

    func restore() {
        let d = UserDefaults.standard, k = Self.keys
        if let v = d.string(forKey: k.host), !v.isEmpty { host = v }
        if let v = d.string(forKey: k.port), !v.isEmpty { port = v }
        if let v = d.string(forKey: k.fingerprint) { hostKey = v }
        resolution = Resolution(rawValue: d.integer(forKey: k.displayMode)) ?? .matchThisMac
        shareMode = d.bool(forKey: k.singleWindow) ? .window : .display
        if let name = d.string(forKey: k.hostName), !name.isEmpty, !host.isEmpty,
           let port = UInt16(port) {
            chosenNearby = NearbyHost(name: name, host: host, port: port, isLaptop: false)
        }
        recents = d.stringArray(forKey: k.recents) ?? []
        showAdvanced = !hostKey.isEmpty || port != "4433"
        activeSettings = ViewerSettings.shared.defaultConnectionSettings

        // One-time migration of legacy `glassact.viewer.recents` into `SavedHostStore`.
        let legacyPort = UInt16(port.trimmingCharacters(in: .whitespaces)) ?? HostEndpoint.defaultPort
        savedHosts.migrateLegacyRecentsIfNeeded(
            recents: recents,
            lastHost: host.isEmpty ? nil : host,
            lastPort: legacyPort,
            lastHostName: d.string(forKey: k.hostName),
            lastPinnedKey: hostKey.isEmpty ? nil : hostKey,
            defaultSettings: ViewerSettings.shared.defaultConnectionSettings,
            knownHosts: knownHosts
        )
    }

    func save() {
        let d = UserDefaults.standard, k = Self.keys
        d.set(trimmedHost, forKey: k.host)
        d.set(port.trimmingCharacters(in: .whitespaces), forKey: k.port)
        d.set(hostKey.trimmingCharacters(in: .whitespaces), forKey: k.fingerprint)
        d.set(chosenNearby?.name ?? "", forKey: k.hostName)
    }

    /// Recent addresses that match what's typed (used in the New Connection sheet).
    func addressSuggestions(for typedRaw: String) -> [String] {
        let typed = typedRaw.trimmingCharacters(in: .whitespaces)
        guard !typed.isEmpty else { return [] }
        var candidates = recents
        for saved in savedHosts.hosts {
            for addr in saved.knownAddresses where !candidates.contains(where: { $0.caseInsensitiveCompare(addr.host) == .orderedSame }) {
                candidates.append(addr.host)
            }
        }
        return candidates.filter {
            $0.localizedCaseInsensitiveContains(typed) && $0.caseInsensitiveCompare(typed) != .orderedSame
        }
    }

    /// A session came up: record/deduplicate the host in `SavedHostStore` and keep legacy recents updated.
    @discardableResult
    func noteConnected(fingerprint: String?, hostSupportsAV1: Bool? = nil,
                       hostSupportsGSC4: Bool? = nil,
                       hostSupports10Bit: Bool? = nil, hostSupportsHDR: Bool? = nil,
                       hostSupportsSurround51: Bool? = nil, hostSupportsSurround71: Bool? = nil) -> SavedHost? {
        let address = trimmedHost
        guard !address.isEmpty else { return nil }
        let dialPort = UInt16(port.trimmingCharacters(in: .whitespaces)) ?? HostEndpoint.defaultPort
        recents = [address] + recents.filter { $0.caseInsensitiveCompare(address) != .orderedSame }
        recents = Array(recents.prefix(8))
        UserDefaults.standard.set(recents, forKey: Self.keys.recents)

        let matchedNearby = chosenNearby ?? nearby.hosts.first {
            HostEndpoint.normalizeHost($0.host) == HostEndpoint.normalizeHost(address) && $0.port == dialPort
        }
        let saved = savedHosts.recordConnection(
            host: address,
            port: dialPort,
            fingerprint: fingerprint,
            pinnedKey: hostKey,
            bonjourName: matchedNearby?.name,
            isLaptop: matchedNearby?.isLaptop,
            settings: activeSettings,
            updateSettings: persistActiveSettingsOnConnect,
            hostSupportsAV1: hostSupportsAV1,
            hostSupportsGSC4: hostSupportsGSC4,
            hostSupports10Bit: hostSupports10Bit,
            hostSupportsHDR: hostSupportsHDR,
            hostSupportsSurround51: hostSupportsSurround51,
            hostSupportsSurround71: hostSupportsSurround71
        )
        persistActiveSettingsOnConnect = false
        if let saved {
            activeHostID = saved.id
            activeSettings = saved.settings
        }
        return saved
    }
}

/// App-wide defaults (Settings window) that apply to all **new** connections;
/// each saved host keeps its own customizable copy in `SavedHostStore`.
/// Stored keys stay stable across releases.
@MainActor @Observable
final class ViewerSettings {
    static let shared = ViewerSettings()

    private static let displayModeKey = "glassact.viewer.displayMode"
    private static let singleWindowKey = "glassact.viewer.singleWindow"
    private static let qualityKey = "glassact.viewer.qualityFloor"
    /// Read once, to carry the old toggle into `motionPreference`.
    private static let sharpnessKey = "glassact.viewer.preferSharpness"
    private static let motionKey = "glassact.viewer.motionPreference"

    /// Default Show mode for new connections: `0` = Entire Display, `1` = One Window.
    var defaultShareMode: Int = UserDefaults.standard.bool(forKey: ViewerSettings.singleWindowKey) ? 1 : 0 {
        didSet { UserDefaults.standard.set(defaultShareMode == 1, forKey: Self.singleWindowKey) }
    }
    /// Default Resolution for new connections (`ConnectModel.Resolution.rawValue`).
    var defaultResolution: Int = UserDefaults.standard.integer(forKey: ViewerSettings.displayModeKey) {
        didSet { UserDefaults.standard.set(defaultResolution, forKey: Self.displayModeKey) }
    }

    /// 0 = automatic, 1…3 = keep quality high / medium / low.
    var qualityFloor: Int = UserDefaults.standard.integer(forKey: ViewerSettings.qualityKey) {
        didSet { UserDefaults.standard.set(qualityFloor, forKey: Self.qualityKey) }
    }
    /// Moving content: 0 = balanced, 1 = prefer sharpness, 2 = prefer smooth
    /// motion on a slow network (QUALITY preference, §4.6).
    var motionPreference: Int = UserDefaults.standard.object(forKey: ViewerSettings.motionKey) as? Int
        ?? (UserDefaults.standard.bool(forKey: ViewerSettings.sharpnessKey) ? 1 : 0) {
        didSet { UserDefaults.standard.set(motionPreference, forKey: Self.motionKey) }
    }

    private static let av1Key = "glassact.viewer.videoAV1"
    /// Ask for AV1 video instead of hardware HEVC on new connections.
    var videoAV1: Bool = UserDefaults.standard.bool(forKey: ViewerSettings.av1Key) {
        didSet { UserDefaults.standard.set(videoAV1, forKey: Self.av1Key) }
    }

    private static let gsc4Key = "glassact.viewer.videoGSC4"
    /// Ask for GPU-native 8-bit 4:4:4 `GSC4` video on new SDR connections.
    var videoGSC4: Bool = UserDefaults.standard.bool(forKey: ViewerSettings.gsc4Key) {
        didSet { UserDefaults.standard.set(videoGSC4, forKey: Self.gsc4Key) }
    }

    private static let colorKey = "glassact.viewer.colorPreference"
    /// 0 = Automatic (Display P3), 1 = 10-bit Color, 2 = HDR (`ColorPreference.rawValue`).
    var colorPreference: Int = UserDefaults.standard.integer(forKey: ViewerSettings.colorKey) {
        didSet { UserDefaults.standard.set(colorPreference, forKey: Self.colorKey) }
    }

    private static let audioChannelsKey = "glassact.viewer.audioChannelLayout"
    /// 0 = Stereo (default), 1 = 5.1 Surround, 2 = 7.1 Surround (`AudioChannelLayout.rawValue`).
    var audioChannelLayout: Int = UserDefaults.standard.integer(forKey: ViewerSettings.audioChannelsKey) {
        didSet { UserDefaults.standard.set(audioChannelLayout, forKey: Self.audioChannelsKey) }
    }

    private static let audioBitrateKey = "glassact.viewer.audioBitratePreset"
    /// 0 = Balanced (default), 1 = Low, 2 = High, 3 = Studio (`AudioBitratePreset.rawValue`).
    var audioBitratePreset: Int = UserDefaults.standard.integer(forKey: ViewerSettings.audioBitrateKey) {
        didSet { UserDefaults.standard.set(audioBitratePreset, forKey: Self.audioBitrateKey) }
    }

    private static let audioFrameDurationKey = "glassact.viewer.audioFrameDuration"
    /// 0 = Standard 10 ms (default), 1 = Low Latency 5 ms (`AudioFrameDuration.rawValue`).
    var audioFrameDuration: Int = UserDefaults.standard.integer(forKey: ViewerSettings.audioFrameDurationKey) {
        didSet { UserDefaults.standard.set(audioFrameDuration, forKey: Self.audioFrameDurationKey) }
    }

    private static let fullScreenReshapeKey = "glassact.viewer.fullScreenReshapesHost"
    /// In full screen, ask the host to take this screen's shape (default for new connections).
    var fullScreenReshapesHost: Bool = UserDefaults.standard.bool(forKey: ViewerSettings.fullScreenReshapeKey) {
        didSet { UserDefaults.standard.set(fullScreenReshapesHost, forKey: Self.fullScreenReshapeKey) }
    }

    private static let allowAgentsKey = "glassact.viewer.allowAgents"
    static let allowAgentsChanged = Notification.Name("glassact.viewer.allowAgentsChanged")
    /// Agents on this Mac (the `glassact` CLI, an MCP client) may drive the
    /// session open here. Off by default.
    var allowAgents: Bool = UserDefaults.standard.bool(forKey: ViewerSettings.allowAgentsKey) {
        didSet {
            UserDefaults.standard.set(allowAgents, forKey: Self.allowAgentsKey)
            NotificationCenter.default.post(name: Self.allowAgentsChanged, object: nil)
        }
    }

    private static let sendSystemShortcutsKey = "glassact.viewer.sendSystemShortcuts"
    static let sendSystemShortcutsChanged = Notification.Name("glassact.viewer.sendSystemShortcutsChanged")
    /// Forward macOS system shortcuts (⌘Space, ⌘Tab, ⌘`, F1–F16…) by default on new connections (#47).
    var sendSystemShortcuts: Bool = UserDefaults.standard.bool(forKey: ViewerSettings.sendSystemShortcutsKey) {
        didSet {
            guard sendSystemShortcuts != oldValue else { return }
            UserDefaults.standard.set(sendSystemShortcuts, forKey: Self.sendSystemShortcutsKey)
            NotificationCenter.default.post(name: Self.sendSystemShortcutsChanged, object: nil)
        }
    }

    /// Snapshot of all connection defaults applied to new hosts.
    var defaultConnectionSettings: ConnectionSettings {
        ConnectionSettings(
            shareMode: defaultShareMode,
            resolution: defaultResolution,
            qualityFloor: qualityFloor,
            motionPreference: motionPreference,
            videoAV1: videoAV1,
            videoGSC4: videoGSC4,
            colorPreference: colorPreference,
            audioChannelLayout: audioChannelLayout,
            audioBitratePreset: audioBitratePreset,
            audioFrameDuration: audioFrameDuration,
            fullScreenReshapesHost: fullScreenReshapesHost,
            sendSystemShortcuts: sendSystemShortcuts
        )
    }

    /// Pre-release update channel preference in Sparkle (Settings › Updates).
    var updateChannel: UpdateChannel.Preference = AppUpdater.preference {
        didSet {
            guard updateChannel != oldValue else { return }
            AppUpdater.preference = updateChannel
        }
    }
}
