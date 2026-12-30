import AppKit
import GlassActAV1Decode
import GlassActCore
import GlassActSession
import GlassActTransport
import GlassActWire
import SwiftUI
import os

/// Viewer app (§9): dial the host, render. Thin — engine logic is in the package.
///
/// One connect window does double duty: the form (nearby Macs, address,
/// what to show) and, while a connection is in progress, its live status —
/// connecting, waiting for the host's approval, reconnecting. The session
/// itself gets its own window, titled with the host's name.
@main
@MainActor
final class ViewerAppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuItemValidation, NSMenuDelegate {
    /// Status paper trail. stdout only exists under Xcode/terminal; os_log
    /// makes `log show --predicate 'subsystem == "app.glassact.viewer"'` work
    /// for Finder-launched instances too.
    nonisolated static let log = Logger(subsystem: "app.glassact.viewer", category: "status")

    nonisolated(unsafe) private static var signalSources: [any DispatchSourceSignal] = []

    static func main() {
        setvbuf(stdout, nil, _IOLBF, 0) // stream prints when stdout is a pipe
        print("glassact-viewer: build \(BuildInfo.stamp)")
        log.notice("build \(BuildInfo.stamp, privacy: .public)")
        let app = NSApplication.shared
        let delegate = ViewerAppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        // `kill` / Ctrl-C quit through NSApp, so the session log still gets
        // its end-of-session summary.
        for sig in [SIGTERM, SIGINT] {
            signal(sig, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: sig, queue: .main)
            source.setEventHandler { MainActor.assumeIsolated { NSApp.terminate(nil) } }
            source.resume()
            signalSources.append(source)
        }
        app.run()
    }

    private let settings = ViewerSettings.shared
    private let permissions = ViewerPermissions()
    /// Remembered host keys (trust on first use, ~/Library/Application Support/Glass Act/known_host_keys).
    private let knownHosts = KnownHosts(
        url: AppPaths.dataDirectory.appendingPathComponent(IdentityFiles.knownHosts))
    /// Saved/recent hosts with cross-interface deduplication, thumbnails, and per-host settings.
    private let savedHosts = SavedHostStore(directory: AppPaths.dataDirectoryURL)
    private lazy var model = ConnectModel(savedHosts: savedHosts, knownHosts: knownHosts, permissions: permissions)
    private let recentHostsMenu = NSMenu(title: "Connect to Recent")
    private var thumbnailTimer: Timer?
    /// MetricKit crash and hang reports, and the notice after one (§13).
    private var crashReporter: CrashReporter!
    /// Sparkle updates (§13).
    private var updater: AppUpdater!
    private var connectWindow: NSWindow?
    private var connectHosting: NSHostingController<ConnectView>?
    private var setupWindow: NSWindow?
    private var setupHosting: NSHostingController<SetupView>?
    private var setupTimer: Timer?
    private var setupRefitPending = false
    /// True while showing first-launch / upgrade Setup before Connect has appeared.
    private var isInitialSetup = false
    private static let setupVersionKey = "glassact.viewer.setupVersion"
    private static let currentSetupVersion = 1
    private var settingsWindow: NSWindow?
    private var settingsTimer: Timer?
    private var uninstallWindow: NSWindow?
    private var uninstallHosting: NSHostingController<UninstallView>?
    private var uninstallRefitPending = false
    private var isUninstalling = false
    private var canvasWindow: NSWindow?
    private var controller: ViewerController?
    private var configurePoll: Timer?
    /// Connected, waiting for the first picture before showing the session
    /// window (`presentOnFirstPicture`).
    private var picturePoll: Timer?
    private var picturePollInFlight = false
    private var picturePollGeneration = 0
    private var picturePollSharedWindow = false
    /// The scheduled automatic redial, cancellable from the connect window.
    private var pendingRedial: DispatchWorkItem?
    /// When this run of approval-wait redials began (nil when not waiting).
    private var approvalWaitStarted: Date?
    private static let approvalWaitLimit: TimeInterval = 180
    /// This viewer's TLS identity (in the keychain; a file in unsigned
    /// builds), presented to hosts; they admit it once their user approves
    /// its key.
    private var viewerIdentity: SecIdentity?
    private var viewerIdentitySource = ""
    private var viewerFingerprint = ""
    /// Remembered session window content sizes per host and display mode (#194).
    private let windowSizes = SessionWindowSizeStore()
    private var dialHost = ""
    private var dialPort: UInt16 = 0
    /// The key this dial pinned ("" = trust on first use).
    private var dialPin = ""
    private var dialTicket: UInt64 = 0
    private var preflightInProgress = false
    private var cancelPreflight: (@Sendable () -> Void)?
    private var currentReconnectAttempt = 1
    /// The address that carried this session, for the redials after it is lost.
    private var lastWorkingEndpoint: HostEndpoint?
    private var pendingAdvertisedEndpoints: [WireHostEndpoint] = []
    private var sessionPathMonitor: SessionPathMonitor?
    /// This Connect already asked the host how new viewers get in (§3.9);
    /// later redials don't ask again.
    private var askedHowToJoin = false
    private var hostConfirmedViewerApproved = false
    /// Bumped by endSession: an answer for an abandoned attempt is dropped.
    private var signInGeneration = 0
    /// What the session window is called: the nearby Mac's name, else the address.
    private var sessionName = ""
    private var trustingOnFirstUse = false
    // Per-canvas-window session state, released in teardownCanvasWindow().
    private var titleTimer: Timer?
    private var occlusionObserver: NSObjectProtocol?

    private var noPause = false
    private var cursorMetadata = true
    private var reconnect = ReconnectPolicy()
    // Single-window mode + Host screen-lock flow (§4.10)
    private var singleWindowFlow = SingleWindowFlow()
    private var singleWindowMode: Bool { singleWindowFlow.sharingSingleWindow }
    private var selectedWindowID: UInt32 { singleWindowFlow.selectedWindowID }
    private var selectedWindowTitle = ""
    private var windowPicker: WindowPicker?
    /// Display choice (§4.10): the title bar's Displays overview popover and View ▸ Displays.
    private let displaysMenu = DisplaysMenu()
    // Remote unlock (§4.10): interactive Lock Screen banner + optional sheet + pending Keychain save.
    private let unlockModel = RemoteUnlockModel()
    private var unlockSheetWindow: NSWindow?
    private var pendingUnlockSaveSecret: SecretBytes?
    private var pendingUnlockSaveFingerprint: String?
    private var pendingUnlockSaveTimer: Timer?
    private var unlockSendTimeoutWork: DispatchWorkItem?
    private var pendingSignInSecret: SecretBytes?
    /// The picture's grid now: the window's first, then each in-session change (a display
    /// pick, a refit), for the live subtitle's size.
    private var shownGrid: TileGrid?
    // Agents (Settings › Agents): the socket other programs on this Mac use
    // to drive this session, and whether one is driving right now.
    private let agentTarget = AgentTarget()
    private var agentServer: AgentSocketServer?
    private var agentActive = false
    private var agentIdleTimer: Timer?
    // System shortcuts (View › Send System Shortcuts, Settings › Keyboard, #47).
    private let systemShortcutTap = SystemShortcutTap()
    private var menuTracking = false
    private var voiceOverObserver: NSKeyValueObservation?

    func applicationDidFinishLaunching(_ notification: Notification) {
        do {
            let dir = AppPaths.dataDirectory
            let (identity, source) = try QUICIdentity.loadForApp(directory: dir, name: "viewer-identity",
                                                                 commonName: "glassact-viewer")
            viewerIdentity = identity
            viewerIdentitySource = source.description
            viewerFingerprint = try QUICIdentity.fingerprint(of: identity)
            print("glassact-viewer key: \(QUICIdentity.keyString(viewerFingerprint)) (\(source.description))")
        } catch {
            print("glassact-viewer: identity error: \(error)")
        }
        SessionLog.shared.writeHeader(arguments: CommandLine.arguments, displays: NSScreen.screens.map { s in
            "\(Int(s.frame.width))x\(Int(s.frame.height))@\(Int(s.backingScaleFactor))x"
        })
        SessionLog.shared.write("identity", "viewer_fp=\(viewerFingerprint) source=\(viewerIdentitySource)")
        print("glassact-viewer: session log \(SessionLog.shared.url.path)")
        crashReporter = CrashReporter(appName: "Glass Act Viewer", prefix: "viewer") { [weak self] text in
            self?.note(text)
        }
        crashReporter.onNotice = { [weak self] notice in self?.model.crashNotice = notice }
        model.onReportCrash = { [weak self] in self?.crashReporter.report() }
        model.onDismissCrash = { [weak self] in self?.crashReporter.dismiss() }
        crashReporter.start()
        updater = AppUpdater { [weak self] text in self?.note(text) }
        updater.start()
        ViewerVideoDecoders.prepareGSC4Metal()
        model.restore()
        model.configureTailnetPresence(identity: viewerIdentity)
        let isUpgrade = !model.host.isEmpty || !model.recents.isEmpty || !savedHosts.hosts.isEmpty
        model.onConnect = { [weak self] in self?.connect() }
        model.onCancel = { [weak self] in self?.cancelConnecting() }
        model.onSignIn = { [weak self] in self?.signIn() }
        model.onOpenSettings = { [weak self] in self?.showSettings() }
        model.onForgetHostKey = { [weak self] host in self?.forgetKeysForSavedHost(host) }
        permissions.onAccessibilityGranted = { [weak self] in
            guard let self else { return }
            if (self.setupWindow != nil || self.settingsWindow?.isVisible == true)
                && !self.settings.sendSystemShortcuts {
                self.settings.sendSystemShortcuts = true
            }
            self.updateSystemShortcutCapture()
        }
        buildMainMenu()
        NotificationCenter.default.addObserver(forName: ViewerSettings.allowAgentsChanged, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.updateAgentSharing() }
        }
        updateAgentSharing()
        systemShortcutTap.onKey = { [weak self] key in
            self?.handleCapturedSystemKey(key)
        }
        systemShortcutTap.onEvent = { detail in
            SessionLog.shared.write("system_shortcuts", detail)
        }
        systemShortcutTap.onInterruption = { [weak self] hadCapturedKeys in
            self?.handleSystemShortcutTapInterruption(hadCapturedKeys: hadCapturedKeys)
        }
        NotificationCenter.default.addObserver(forName: ViewerSettings.sendSystemShortcutsChanged, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.updateSystemShortcutCapture(promptIfNeeded: self.settings.sendSystemShortcuts)
            }
        }
        NotificationCenter.default.addObserver(forName: NSMenu.didBeginTrackingNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.menuTracking = true
                self?.controller?.releaseHeldInput()
                self?.updateSystemShortcutCapture()
            }
        }
        NotificationCenter.default.addObserver(forName: NSMenu.didEndTrackingNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.menuTracking = false
                self?.updateSystemShortcutCapture()
            }
        }
        NSWorkspace.shared.notificationCenter.addObserver(
            forName: NSWorkspace.activeSpaceDidChangeNotification, object: nil, queue: .main
        ) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.controller?.releaseHeldInput()
                self?.updateSystemShortcutCapture()
            }
        }
        voiceOverObserver = NSWorkspace.shared.observe(\.isVoiceOverEnabled) { [weak self] _, _ in
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.updateSystemShortcutCapture() } }
        }
        if viewerFingerprint.isEmpty {
            model.notice = .init(kind: .problem,
                                 text: "This viewer has no identity, so hosts will refuse it. See the session log.")
        }
        // Scriptable demos: --host H --port P --fingerprint F auto-connects.
        let args = CommandLine.arguments
        func value(of flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        noPause = args.contains("--no-pause")
        // Cursor as metadata (§5) is client policy: the metadata cursor
        // (default) wins on pointer latency; --burned-cursor keeps the host
        // drawing it into pixels
        // (exact transient shapes, e.g. drag badges, at frame latency).
        cursorMetadata = !args.contains("--burned-cursor")
        // Quality policy: floor + sharpness preference (presented-scale is
        // automatic). --quality-floor auto|high|medium|low ; --prefer-sharpness ; --prefer-smoothness
        switch value(of: "--quality-floor") {
        case "auto": settings.qualityFloor = 0
        case "high": settings.qualityFloor = 1
        case "medium": settings.qualityFloor = 2
        case "low": settings.qualityFloor = 3
        default: break
        }
        if args.contains("--prefer-sharpness") { settings.motionPreference = 1 }
        if args.contains("--prefer-smoothness") { settings.motionPreference = 2 }
        if args.contains("--gsc4") { settings.videoGSC4 = true }
        switch value(of: "--color") {
        case "auto", "p3": settings.colorPreference = ColorPreference.automatic.rawValue
        case "10bit": settings.colorPreference = ColorPreference.tenBit.rawValue
        case "hdr": settings.colorPreference = ColorPreference.hdr.rawValue
        default: break
        }
        // Prefill from args, but only auto-dial when explicitly asked
        // (--auto-connect / --connect) — otherwise wait for the Connect button.
        if let host = value(of: "--host") {
            model.host = host
            model.activeHostID = nil
            model.activeSettings = settings.defaultConnectionSettings
        }
        if let port = value(of: "--port") { model.port = port }
        if let fp = value(of: "--fingerprint") { model.hostKey = fp }
        if args.contains("--prefer-sharpness") || args.contains("--prefer-smoothness") || args.contains("--gsc4")
            || value(of: "--quality-floor") != nil || value(of: "--color") != nil {
            model.activeSettings = settings.defaultConnectionSettings
        }
        let autoConnect = args.contains("--auto-connect") || args.contains("--connect")
        let seenSetup = UserDefaults.standard.integer(forKey: Self.setupVersionKey)
        let needsSetup = seenSetup < Self.currentSetupVersion
            && !autoConnect
            && !(isUpgrade && permissions.accessibility)
        if needsSetup {
            isInitialSetup = true
            // Upgrading users likely already granted Local Network; check silently
            // so the Setup row starts green instead of showing Allow….
            if isUpgrade { model.nearby.start() }
            showSetup(mode: isUpgrade ? .upgrade : .firstLaunch)
        } else {
            if seenSetup < Self.currentSetupVersion && !autoConnect {
                UserDefaults.standard.set(Self.currentSetupVersion, forKey: Self.setupVersionKey)
            }
            showConnectWindow()
            if autoConnect { connect() }
        }
    }

    /// Clicking the Dock icon with nothing on screen brings back the connect window.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            if isInitialSetup, let setupWindow {
                setupWindow.makeKeyAndOrderFront(nil)
            } else {
                showConnectWindow()
            }
        }
        return true
    }

    /// A status line: the session log and the console, not the UI — the
    /// UI shows phases (ConnectModel), not the protocol's narration.
    private func note(_ text: String) {
        print("glassact-viewer: \(text)")
        SessionLog.shared.text("status", text)
    }

    @objc private func showSessionLogs() {
        NSWorkspace.shared.activateFileViewerSelecting([SessionLog.shared.url])
    }

    @objc private func showCrashReports() {
        crashReporter.revealReports()
    }

    @objc private func openCurrentLog() {
        SessionLog.shared.flush()
        NSWorkspace.shared.open(SessionLog.shared.url)
    }

    /// Help › Send Logs to Host: this launch's log, the crash and hang
    /// reports (§13), and other logs from the last 24 h of sessions with
    /// this host only, over the live session.
    /// Whether an earlier launch's log was only about this host: it has a
    /// session, and every session in it was with this host (by address, or
    /// by its key when the address differs). Another host's address, key
    /// and session details stay off this one.
    nonisolated static func logIsOnlyAbout(_ url: URL, target: String, hostKey: String) -> Bool {
        SessionLogUploadSelector.logIsOnlyAbout(url, target: target, hostKey: hostKey)
    }

    @objc private func saveDiagnosticsBundleOnHost() {
        guard let controller else {
            model.notice = .init(kind: .info, text: "Connect to a host first, then save diagnostics on it.")
            showConnectWindow()
            return
        }
        controller.diagnosticsCrashReportStore = crashReporter.store
        controller.requestDiagnosticsBundle { [weak self] text in
            MainActor.assumeIsolated { self?.note(text) }
        }
    }

    @objc private func sendLogsToHost() {
        guard let controller else {
            model.notice = .init(kind: .info, text: "Connect to a host first, then send it your logs.")
            showConnectWindow()
            return
        }
        SessionLog.shared.flush()
        let (target, hostKey) = (controller.logTarget, controller.uploadHostKey)
        let selection = SessionLogUploadSelector.selectFiles(
            currentLogURL: SessionLog.shared.url,
            crashReports: crashReporter.store.reports(),
            target: target,
            hostKey: hostKey,
            sentSizes: SessionLogUploadSelector.uploadedLogs(for: hostKey)
        )
        let picked = selection.picked
        SessionLog.shared.write("log_upload", "files=\(picked.count) already_sent=\(selection.skippedAlreadySent)")
        controller.sendLogs(picked, onFileSent: { name, size in
            MainActor.assumeIsolated { SessionLogUploadSelector.noteUploadedLog(name, size: size, for: hostKey) }
        }) { [weak self] text in
            MainActor.assumeIsolated { self?.note(text) } // delivered on main
        }
    }

    @objc private func showConnectWindow() {
        if connectWindow == nil {
            buildConnectWindow()
        }
        if canvasWindow == nil {
            model.startTailnetPresence()
        }
        connectWindow?.makeKeyAndOrderFront(nil)
        NSApp.activate()
    }

    @objc private func showNewConnectionSheet() {
        showConnectWindow()
        if model.phase == .idle {
            model.showingNewConnection = true
        }
    }

    @objc private func showPermissions() {
        showSetup(mode: .manage)
    }

    private func showSetup(mode: SetupView.Mode) {
        permissions.refresh()
        if let setupWindow {
            setupWindow.makeKeyAndOrderFront(nil)
            NSApp.activate()
            return
        }
        let view = SetupView(permissions: permissions, nearby: model.nearby, mode: mode,
                             onContentSizeChanged: { [weak self] in self?.scheduleSetupWindowRefit() },
                             onDone: { [weak self] in self?.finishSetup() })
        let hosting = NSHostingController(rootView: view)
        hosting.sizingOptions = HostedWindowSizing.sizingOptions
        let window = NSWindow(contentViewController: hosting)
        window.styleMask = [.titled, .closable, .fullSizeContentView]
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.title = mode == .manage ? "Permissions" : "Set Up Glass Act Viewer"
        window.isMovableByWindowBackground = true
        window.isReleasedWhenClosed = false
        window.delegate = self
        HostedWindowSizing.fitInitial(window, hosting)
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate()
        setupWindow = window
        setupHosting = hosting
        setupTimer?.invalidate()
        setupTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.permissions.refresh()
                self?.scheduleSetupWindowRefit()
            }
        }
    }

    private func finishSetup() {
        setupWindow?.close() // windowWillClose marks completion and opens Connect on initial setup
    }

    private func scheduleSetupWindowRefit() {
        guard !HostedWindowSizing.swiftUISizesWindows, !setupRefitPending else { return }
        setupRefitPending = true
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.setupRefitPending = false
            guard let window = self.setupWindow, let hosting = self.setupHosting else { return }
            HostedWindowSizing.fit(window, hosting)
        }
    }

    @objc private func showSettings() {
        permissions.refresh()
        if settingsWindow == nil {
            let view = SettingsView(settings: settings, permissions: permissions, viewerFingerprint: viewerFingerprint,
                                    knownHosts: knownHosts, nearby: model.nearby) { [weak self] key, fingerprint in
                self?.forgetRememberedWindowSizes(addressKey: key, fingerprint: fingerprint)
            }
            let hosting = NSHostingController(rootView: view)
            // A scrolling grouped Form shouldn't fight user resizing (or trip
            // the macOS < 27 update-constraints loop, #173): give the window
            // explicit bounds and let the user resize freely.
            hosting.sizingOptions = []
            let window = NSWindow(contentViewController: hosting)
            window.title = "Settings"
            window.styleMask = [.titled, .closable, .resizable]
            window.contentMinSize = NSSize(width: 460, height: 380)
            let initialHeight = min(640, (NSScreen.main?.visibleFrame.height ?? 720) - 80)
            window.setContentSize(NSSize(width: 540, height: max(420, initialHeight)))
            if !window.setFrameUsingName("GlassActViewerSettings") {
                window.center()
            }
            window.setFrameAutosaveName("GlassActViewerSettings")
            window.isReleasedWhenClosed = false
            window.delegate = self
            settingsWindow = window
        }
        if settingsTimer == nil {
            settingsTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated { self?.permissions.refresh() }
            }
        }
        settingsWindow?.makeKeyAndOrderFront(nil)
        NSApp.activate()
    }

    @objc private func showAbout() {
        AboutPanel.show(tagline: "Shows and controls another Mac’s screen — pixel-exact, over a lossy network.")
    }

    @objc private func showUninstall() {
        if let uninstallWindow {
            uninstallWindow.makeKeyAndOrderFront(nil)
            NSApp.activate()
            return
        }
        permissions.refresh()
        let privacyAnchor: String? = permissions.accessibility ? "Privacy_Accessibility" : nil
        let privacyActions: [UninstallConfig.PrivacyAction] = permissions.accessibility
            ? [
                .init(title: "Device Control…", anchor: "Privacy_Accessibility"),
                .init(title: "Privacy & Security…", anchor: nil),
            ]
            : [.init(title: "Privacy & Security…", anchor: nil)]
        let config = UninstallConfig(
            appName: "Glass Act Viewer",
            subtitle: "Removes Glass Act Viewer’s key, data, logs, and preferences, then reveals the app in Finder so you can drag it to the Trash.",
            activeSessionWarning: controller != nil
                ? "Your active session will be disconnected."
                : nil,
            items: [
                .init(symbol: "key.fill", tint: .orange, title: "Keychain Identity & Passwords",
                      detail: "This Mac’s viewer key and any saved Remote Unlock passwords in the keychain. If you reinstall later, hosts will ask you to sign in or approve again."),
                .init(symbol: "folder.fill", tint: .blue, title: "Viewer Data & Logs",
                      detail: "Remembered host keys, session logs, crash reports, and the local agent socket."),
                .init(symbol: "gearshape.fill", tint: .gray, title: "Preferences",
                      detail: "Saved hosts, recent connections, window sizes, and Viewer settings."),
                .init(symbol: "folder.fill", tint: .red, title: "Glass Act Viewer.app",
                      detail: "Revealed in Finder so you can drag it to the Trash (macOS doesn’t let sandboxed apps trash themselves)."),
            ],
            privacyDetail: "macOS doesn’t let apps remove their own privacy permissions. If you granted Glass Act Viewer "
                + "permissions (such as \(UninstallConfig.deviceControlPaneName), Local Network, or Paste from Other Apps), "
                + "remove them in System Settings.",
            privacyActions: privacyActions,
            defaultOpenPrivacy: permissions.accessibility
                || model.nearby.access == .allowed
                || permissions.clipboard == .alwaysAllow,
            defaultPrivacyAnchor: privacyAnchor,
            fallbackTitle: "Glass Act Viewer Data Removed",
            fallbackDetail: "Drag Glass Act Viewer from Finder to the Trash, then quit."
        )
        let view = UninstallView(
            config: config,
            onContentSizeChanged: { [weak self] in self?.scheduleUninstallWindowRefit() },
            onCancel: { [weak self] in self?.uninstallWindow?.close() },
            onUninstall: { [weak self] openPrivacy, finish in
                self?.performUninstall(openPrivacy: openPrivacy, privacyAnchor: privacyAnchor, finish: finish)
            },
            onQuit: { NSApp.terminate(nil) }
        )
        let hosting = NSHostingController(rootView: view)
        hosting.sizingOptions = HostedWindowSizing.sizingOptions
        let window = NSWindow(contentViewController: hosting)
        window.styleMask = [.titled, .closable, .fullSizeContentView]
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.title = "Uninstall Glass Act Viewer"
        window.isMovableByWindowBackground = true
        window.isReleasedWhenClosed = false
        window.delegate = self
        HostedWindowSizing.fitInitial(window, hosting)
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate()
        uninstallWindow = window
        uninstallHosting = hosting
    }

    private func scheduleUninstallWindowRefit() {
        guard !HostedWindowSizing.swiftUISizesWindows, !uninstallRefitPending else { return }
        uninstallRefitPending = true
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.uninstallRefitPending = false
            guard let window = self.uninstallWindow, let hosting = self.uninstallHosting else { return }
            HostedWindowSizing.fit(window, hosting)
        }
    }

    private func performUninstall(openPrivacy: Bool, privacyAnchor: String?,
                                  finish: @escaping @MainActor (Bool) -> Void) {
        isUninstalling = true
        pendingRedial?.cancel(); pendingRedial = nil
        dialTicket &+= 1
        cancelPreflight?()
        cancelPreflight = nil
        preflightInProgress = false
        currentReconnectAttempt = 1
        lastWorkingEndpoint = nil
        pendingAdvertisedEndpoints.removeAll()
        sessionPathMonitor?.stop()
        sessionPathMonitor = nil
        configurePoll?.invalidate(); configurePoll = nil
        stopPicturePoll()
        setupTimer?.invalidate(); setupTimer = nil
        settingsTimer?.invalidate(); settingsTimer = nil
        agentIdleTimer?.invalidate(); agentIdleTimer = nil
        model.nearby.stop()
        model.stopTailnetPresence()
        sessionPathMonitor?.stop()
        sessionPathMonitor = nil
        systemShortcutTap.stop()
        controller?.agentDriver?.endAgentSession()
        agentServer?.stop(); agentServer = nil
        controller?.stop(bye: ViewerBye.quit)
        controller?.waitUntilClosed(timeout: 1)
        controller = nil
        crashReporter.stop()
        SessionLog.shared.close()
        windowPicker?.close(); windowPicker = nil
        teardownCanvasWindow()
        connectWindow?.close()
        settingsWindow?.close()
        setupWindow?.close()

        Uninstaller.removeKeychainIdentity(name: "viewer-identity")
        HostUnlockCredentials.deleteAllPasswords()
        _ = Uninstaller.removeViewerData(viewerSocket: AgentPaths.viewerSocket)
        Uninstaller.removePreferences()

        if openPrivacy {
            UninstallView.openPrivacyPane(privacyAnchor)
        }
        NSWorkspace.shared.activateFileViewerSelecting([Bundle.main.bundleURL])
        finish(true)
        NSApp.terminate(nil)
    }

    /// The standard menus. Key equivalents are safe while a session has
    /// focus: CanvasView claims every key equivalent first
    /// (performKeyEquivalent) and forwards it to the host, so ⌘C, ⌘Q… act on
    /// the remote Mac; these menus are for the mouse and the other windows.
    private func buildMainMenu() {
        let main = NSMenu()
        @discardableResult
        func submenu(_ title: String, _ items: [NSMenuItem]) -> NSMenu {
            let holder = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            let menu = NSMenu(title: title)
            items.forEach(menu.addItem)
            holder.submenu = menu
            main.addItem(holder)
            return menu
        }
        func item(_ title: String, _ action: Selector?, _ key: String = "",
                  _ modifiers: NSEvent.ModifierFlags = .command, target: AnyObject? = nil) -> NSMenuItem {
            let i = NSMenuItem(title: title, action: action, keyEquivalent: key)
            i.keyEquivalentModifierMask = modifiers
            i.target = target
            return i
        }
        let services = NSMenu()
        let servicesItem = NSMenuItem(title: "Services", action: nil, keyEquivalent: "")
        servicesItem.submenu = services
        NSApp.servicesMenu = services
        submenu("Glass Act Viewer", [
            item("About Glass Act Viewer", #selector(showAbout), target: self),
        ] + (updater.isEnabled ? [updater.menuItem()] : []) + [
            .separator(),
            item("Settings…", #selector(showSettings), ",", target: self),
            item("Permissions…", #selector(showPermissions), target: self),
            .separator(),
            servicesItem,
            .separator(),
            item("Hide Glass Act Viewer", #selector(NSApplication.hide(_:)), "h", target: NSApp),
            item("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option],
                 target: NSApp),
            item("Show All", #selector(NSApplication.unhideAllApplications(_:)), target: NSApp),
            .separator(),
            item("Uninstall Glass Act…", #selector(showUninstall), target: self),
            .separator(),
            item("Quit Glass Act Viewer", #selector(NSApplication.terminate(_:)), "q", target: NSApp),
        ])
        recentHostsMenu.delegate = self
        let recentItem = NSMenuItem(title: "Connect to Recent", action: nil, keyEquivalent: "")
        recentItem.submenu = recentHostsMenu
        submenu("Connection", [
            item("Hosts…", #selector(showConnectWindow), "k", target: self),
            item("New Connection…", #selector(showNewConnectionSheet), "n", target: self),
            recentItem,
            .separator(),
            item("Disconnect", #selector(disconnect), "d", [.command, .shift], target: self),
            item("Stop Agent", #selector(stopAgent), "", target: self),
            .separator(),
            item("Close Window", #selector(NSWindow.performClose(_:)), "w"),
        ])
        submenu("Edit", [
            item("Undo", Selector(("undo:")), "z"),
            item("Redo", Selector(("redo:")), "z", [.command, .shift]),
            .separator(),
            item("Cut", #selector(NSText.cut(_:)), "x"),
            item("Copy", #selector(NSText.copy(_:)), "c"),
            item("Paste", #selector(NSText.paste(_:)), "v"),
            item("Select All", #selector(NSText.selectAll(_:)), "a"),
        ])
        displaysMenu.onPick = { [weak self] id in self?.controller?.selectDisplay(id) }
        displaysMenu.onRequestSnapshots = { [weak self] in self?.controller?.requestDisplaySnapshots(maxSide: 640) }
        displaysMenu.onWillShowPopover = { [weak self] in self?.controller?.releaseHeldInput() }
        wireUnlockModel()
        let audioMenu = NSMenu(title: "Audio")
        for preset in AudioBitratePreset.allCases {
            let mi = item("Quality: \(preset.title)", #selector(selectAudioBitratePreset(_:)), target: self)
            mi.tag = preset.rawValue
            audioMenu.addItem(mi)
        }
        audioMenu.addItem(.separator())
        audioMenu.addItem(item("Low-Latency 5 ms Packets", #selector(toggleAudioLowLatency5ms), target: self))
        let audioMenuItem = NSMenuItem(title: "Audio", action: nil, keyEquivalent: "")
        audioMenuItem.submenu = audioMenu
        submenu("View", [
            // Hidden unless the host has displays to pick from (DisplaysMenu).
            displaysMenu.viewMenuItem,
            // Mouse-driven while a session has focus: every key equivalent
            // goes to the host (CanvasView.performKeyEquivalent).
            item("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control]),
            .separator(),
            audioMenuItem,
            item("Send System Shortcuts", #selector(toggleSendSystemShortcuts), target: self),
        ])
        let window = submenu("Window", [
            item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
            item("Zoom", #selector(NSWindow.performZoom(_:))),
            .separator(),
            item("Bring All to Front", #selector(NSApplication.arrangeInFront(_:)), target: NSApp),
        ])
        NSApp.windowsMenu = window
        let help = submenu("Help", [
            item("Save Diagnostics Bundle on Host", #selector(saveDiagnosticsBundleOnHost), target: self),
            item("Send Logs to Host", #selector(sendLogsToHost), target: self),
            .separator(),
            item("Open Current Log", #selector(openCurrentLog), target: self),
            item("Show Logs in Finder", #selector(showSessionLogs), target: self),
            item("Show Crash Reports in Finder", #selector(showCrashReports), target: self),
            .separator(),
            item("Copy Viewer ID", #selector(copyViewerFingerprint), target: self),
        ])
        NSApp.helpMenu = help
        NSApp.mainMenu = main
    }

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        switch menuItem.action {
        case #selector(disconnect), #selector(sendLogsToHost), #selector(saveDiagnosticsBundleOnHost):
            return controller != nil
        case #selector(stopAgent):
            return agentActive
        case #selector(copyViewerFingerprint):
            return !viewerFingerprint.isEmpty
        case #selector(showNewConnectionSheet):
            return model.phase == .idle
        case #selector(connectToRecentMenuItem(_:)):
            return controller == nil && model.phase == .idle
        case #selector(toggleSendSystemShortcuts):
            menuItem.state = effectiveSendSystemShortcuts ? .on : .off
            return true
        case #selector(selectAudioBitratePreset(_:)):
            let preset = AudioBitratePreset(rawValue: menuItem.tag) ?? .balanced
            let activeLayout = currentEffectiveAudioLayout()
            menuItem.title = preset.label(for: activeLayout)
            menuItem.state = effectiveAudioBitratePreset == preset ? .on : .off
            return true
        case #selector(toggleAudioLowLatency5ms):
            menuItem.state = effectiveAudioFrameDuration == .ms5 ? .on : .off
            return true
        default:
            return true
        }
    }

    private var effectiveSendSystemShortcuts: Bool {
        controller != nil ? model.activeSettings.sendSystemShortcuts : settings.sendSystemShortcuts
    }

    private var effectiveAudioBitratePreset: AudioBitratePreset {
        let raw = controller != nil ? model.activeSettings.audioBitratePreset : settings.audioBitratePreset
        return AudioBitratePreset(rawValue: raw) ?? .balanced
    }

    private var effectiveAudioFrameDuration: AudioFrameDuration {
        let raw = controller != nil ? model.activeSettings.audioFrameDuration : settings.audioFrameDuration
        return AudioFrameDuration(rawValue: raw) ?? .ms10
    }

    private func currentEffectiveAudioLayout() -> AudioChannelLayout {
        if let telemetry = controller?.audioTelemetry() {
            switch telemetry.channels {
            case 8: return .surround71
            case 6: return .surround51
            default: return .stereo
            }
        }
        let raw = controller != nil ? model.activeSettings.audioChannelLayout : settings.audioChannelLayout
        return AudioChannelLayout(rawValue: raw) ?? .stereo
    }

    private func applyLiveAudioConfig() {
        guard let controller else { return }
        let preset = effectiveAudioBitratePreset
        let duration = effectiveAudioFrameDuration
        let layout = currentEffectiveAudioLayout()
        let bps: UInt32 = preset == .balanced ? 0 : preset.bitrateBPS(for: layout)
        controller.sendAudioConfig(AudioConfig(bitrateBPS: bps, frameDuration: duration, fecMode: .automatic))
    }

    @objc private func selectAudioBitratePreset(_ sender: NSMenuItem) {
        let raw = sender.tag
        if controller != nil {
            model.activeSettings.audioBitratePreset = raw
            if let hostID = model.activeHostID {
                savedHosts.updateSettings(id: hostID) { $0.audioBitratePreset = raw }
            }
            applyLiveAudioConfig()
        } else {
            settings.audioBitratePreset = raw
        }
    }

    @objc private func toggleAudioLowLatency5ms() {
        let next: AudioFrameDuration = effectiveAudioFrameDuration == .ms5 ? .ms10 : .ms5
        if controller != nil {
            model.activeSettings.audioFrameDuration = next.rawValue
            if let hostID = model.activeHostID {
                savedHosts.updateSettings(id: hostID) { $0.audioFrameDuration = next.rawValue }
            }
            applyLiveAudioConfig()
        } else {
            settings.audioFrameDuration = next.rawValue
        }
    }

    @objc private func toggleSendSystemShortcuts() {
        if controller != nil {
            model.activeSettings.sendSystemShortcuts.toggle()
            if let hostID = model.activeHostID {
                savedHosts.updateSettings(id: hostID) { $0.sendSystemShortcuts = model.activeSettings.sendSystemShortcuts }
            }
            updateSystemShortcutCapture(promptIfNeeded: model.activeSettings.sendSystemShortcuts)
        } else {
            settings.sendSystemShortcuts.toggle()
        }
    }

    // MARK: - Recent Connections menu & Dock menu

    func menuNeedsUpdate(_ menu: NSMenu) {
        guard menu === recentHostsMenu else { return }
        populateRecentHostsMenu(menu, limit: 15)
    }

    func applicationDockMenu(_ sender: NSApplication) -> NSMenu? {
        let menu = NSMenu(title: "Glass Act")
        let saved = model.resolvedLists.saved
        if !saved.isEmpty {
            let header = NSMenuItem(title: "Recent Connections", action: nil, keyEquivalent: "")
            header.isEnabled = false
            menu.addItem(header)
            populateRecentHostsMenu(menu, limit: 8, clearFirst: false)
            menu.addItem(.separator())
        }
        let newItem = NSMenuItem(title: "New Connection…", action: #selector(showNewConnectionSheet), keyEquivalent: "")
        newItem.target = self
        newItem.isEnabled = model.phase == .idle
        menu.addItem(newItem)
        return menu
    }

    private func populateRecentHostsMenu(_ menu: NSMenu, limit: Int, clearFirst: Bool = true) {
        if clearFirst { menu.removeAllItems() }
        let saved = Array(model.resolvedLists.saved.prefix(limit))
        if saved.isEmpty {
            let empty = NSMenuItem(title: "No Recent Connections", action: nil, keyEquivalent: "")
            empty.isEnabled = false
            menu.addItem(empty)
            return
        }
        for resolved in saved {
            let title = resolved.displayName
            let item = NSMenuItem(title: title, action: #selector(connectToRecentMenuItem(_:)), keyEquivalent: "")
            item.target = self
            item.representedObject = resolved.id
            item.image = NSImage(systemSymbolName: resolved.symbol, accessibilityDescription: nil)
            if resolved.host.id == model.activeHostID, controller != nil {
                item.state = .on
            }
            menu.addItem(item)
        }
    }

    @objc private func connectToRecentMenuItem(_ sender: NSMenuItem) {
        guard controller == nil, model.phase == .idle,
              let id = sender.representedObject as? UUID,
              let resolved = model.resolvedLists.saved.first(where: { $0.id == id })
        else { return }
        showConnectWindow()
        model.connectToSaved(resolved)
    }

    private func forgetKeysForSavedHost(_ host: SavedHost) {
        for ep in host.knownAddresses {
            try? knownHosts.forget(host: ep.host, port: ep.port)
            windowSizes.forget(fingerprint: host.fingerprint, addressKey: ep.normalizedKey)
        }
        if let fp = host.fingerprint {
            for entry in knownHosts.all where entry.fingerprint == fp {
                try? knownHosts.forget(key: entry.key)
            }
            windowSizes.forget(fingerprint: fp, addressKey: nil)
            HostUnlockCredentials.deletePassword(forFingerprint: fp)
        }
    }

    @objc private func copyViewerFingerprint() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(viewerFingerprint, forType: .string)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        !isInitialSetup && !isUninstalling
    }

    private func buildConnectWindow() {
        let view = ConnectView(model: model)
        let hosting = NSHostingController(rootView: view)
        hosting.sizingOptions = []
        let window = NSWindow(contentViewController: hosting)
        window.styleMask = [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView]
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.title = "Glass Act" // Window menu
        window.minSize = NSSize(width: 580, height: 440)
        window.setContentSize(NSSize(width: 780, height: 560))
        window.isMovableByWindowBackground = true
        window.isReleasedWhenClosed = false // ARC owns it; avoid AppKit double-release on close
        window.center()
        window.setFrameAutosaveName("GlassActConnectWindow")
        window.makeKeyAndOrderFront(nil)
        connectWindow = window
        connectHosting = hosting
    }

    @objc private func connect() {
        guard controller == nil, !preflightInProgress else { return }
        pendingRedial?.cancel()
        pendingRedial = nil
        let host = model.trimmedHost
        guard !host.isEmpty else { return }
        guard let port = UInt16(model.port.trimmingCharacters(in: .whitespaces)), port > 0 else {
            model.notice = .init(kind: .problem, text: "Enter a port number from 1 to 65535.")
            model.showAdvanced = true
            return
        }
        let typed = model.hostKey.trimmingCharacters(in: .whitespaces)
        // Pin: what the user typed, else the key remembered for this
        // host:port (or the SavedHost card's key if its IP changed), else
        // trust on first use (remembered once a session actually comes up).
        let savedRecord: SavedHost? = {
            if let id = model.activeHostID,
               let match = savedHosts.hosts.first(where: { $0.id == id }) {
                return match
            }
            return savedHosts.find(fingerprint: nil, host: host, port: port)
        }()
        let savedFingerprint = savedRecord?.fingerprint
        let fingerprint = typed.isEmpty
            ? (knownHosts.fingerprint(host: host, port: port) ?? savedFingerprint ?? "")
            : typed
        trustingOnFirstUse = fingerprint.isEmpty
        sessionName = model.displayName
        model.save()
        model.notice = nil
        if model.phase == .idle { model.phase = .connecting }

        let matchedNearby: NearbyHost? = model.chosenNearby ?? model.nearby.hosts.first { nb in
            if HostEndpoint.normalizeHost(nb.host) == HostEndpoint.normalizeHost(host) && nb.port == port {
                return true
            }
            if let savedRecord, savedRecord.matchesAddress(host: nb.host, port: nb.port) {
                return true
            }
            if !fingerprint.isEmpty,
               let nbFP = SavedHost.normalizeFingerprint(knownHosts.fingerprint(host: nb.host, port: nb.port)),
               nbFP == QUICIdentity.normalize(fingerprint) {
                return true
            }
            return false
        }
        let verifiedTailnet = savedRecord.flatMap { model.tailnetPresence?.reachableEndpoints[$0.id] }
        let candidates = HostDialPlan.candidates(
            requested: HostEndpoint(host: host, port: port),
            savedHost: savedRecord,
            nearbyHost: matchedNearby,
            verifiedTailnet: verifiedTailnet
        )

        dialTicket &+= 1
        let ticket = dialTicket
        if candidates.count > 1 && !fingerprint.isEmpty {
            cancelPreflight?()
            preflightInProgress = true
            cancelPreflight = HostDialPlan.selectBestCandidate(
                candidates: candidates,
                pinnedFingerprint: fingerprint,
                fallbackAttempt: currentReconnectAttempt,
                lastWorking: lastWorkingEndpoint,
                cancellableProbe: EndpointProber.liveCancellable(identity: viewerIdentity)
            ) { [weak self] outcome in
                guard let self, self.dialTicket == ticket else { return }
                self.cancelPreflight = nil
                self.preflightInProgress = false
                switch outcome {
                case let .selected(winner):
                    self.beginSessionDial(candidate: winner, fingerprint: fingerprint)
                case let .hostKeyMismatch(ep, expected, presented):
                    self.dialHost = ep.host
                    self.dialPort = ep.port
                    self.dialPin = fingerprint
                    self.handleHostKeyChanged(expected: expected, presented: presented ?? "")
                }
            }
        } else {
            let candidate = HostDialPlan.candidate(forAttempt: currentReconnectAttempt, in: candidates,
                                                   lastWorking: lastWorkingEndpoint)
                ?? HostDialPlan.Candidate(endpoint: HostEndpoint(host: host, port: port))
            beginSessionDial(candidate: candidate, fingerprint: fingerprint)
        }
    }

    private func beginSessionDial(candidate: HostDialPlan.Candidate, fingerprint: String) {
        guard controller == nil else { return }
        let host = candidate.endpoint.host
        let port = candidate.endpoint.port
        dialHost = host
        dialPort = port
        dialPin = fingerprint
        pendingAdvertisedEndpoints.removeAll()
        note(trustingOnFirstUse
            ? "connecting to a new host (trust on first use)…"
            : "connecting to \(candidate.endpoint.displayAddress)…")
        let sessionSettings = model.activeSettings
        let screen = NSScreen.main ?? connectWindow?.screen ?? NSScreen.screens.first
        let colorPref = ColorPreference(rawValue: sessionSettings.colorPreference) ?? .automatic
        let displaySupportsP3 = screen?.canRepresent(.p3) ?? false
        let displaySupportsEDR = (screen?.maximumPotentialExtendedDynamicRangeColorComponentValue ?? 1.0) > 1.0
        let requestedColorCaps = colorPref.requestedCaps(displaySupportsP3: displaySupportsP3,
                                                         displaySupportsEDR: displaySupportsEDR)
        let audioLayout = AudioChannelLayout(rawValue: sessionSettings.audioChannelLayout) ?? .stereo
        let audioBitrate = AudioBitratePreset(rawValue: sessionSettings.audioBitratePreset) ?? .balanced
        let audioFrameDuration = AudioFrameDuration(rawValue: sessionSettings.audioFrameDuration) ?? .ms10
        let controller = ViewerController(host: host, port: port, fingerprint: fingerprint,
                                          identity: viewerIdentity,
                                          boundInterfaceIndex: candidate.boundInterfaceIndex,
                                          cursorMetadata: cursorMetadata,
                                          videoDecoders: .glassAct(av1: sessionSettings.videoAV1,
                                                                   gsc4: sessionSettings.videoGSC4),
                                          maximumFramesPerSecond: screen?.maximumFramesPerSecond ?? 60,
                                          // The Host is still sharing a display while the picker opens.
                                          systemAudio: model.shareMode != .window,
                                          audioChannelLayout: audioLayout,
                                          audioBitratePreset: audioBitrate,
                                          audioFrameDuration: audioFrameDuration,
                                          requestedColorCaps: requestedColorCaps)
        controller.pasteboard = MacPasteboard()
        controller.onStatus = { text in
            print("glassact-viewer: \(text)")
            SessionLog.shared.text("status", text)
            Self.log.notice("\(text, privacy: .public)")
        }
        canvasNotice = nil
        resetRemoteUnlockForNewDial()
        displaysMenu.clearSnapshots()
        controller.onHostNotice = { [weak self, weak controller] code in
            guard let self, let controller, self.controller === controller else { return }
            self.hostNoticeChanged(code)
        }
        controller.onUnlockState = { [weak self, weak controller] state in
            guard let self, let controller, self.controller === controller else { return }
            self.handleUnlockState(state)
        }
        controller.onHostEndpoints = { [weak self, weak controller] endpoints in
            guard let self, let controller, self.controller === controller else { return }
            self.handleHostEndpoints(endpoints)
        }
        controller.onDisplaySnapshot = { [weak self, weak controller] snapshot in
            guard let self, let controller, self.controller === controller else { return }
            self.displaysMenu.receiveSnapshot(snapshot)
        }
        // Identity-checked: a late failure from a controller we already
        // replaced must not tear down the new session.
        controller.onConnectionFailed = { [weak self, weak controller] in
            guard let self, let controller, self.controller === controller else { return }
            self.handleConnectionFailure()
        }
        controller.onHostKeyChanged = { [weak self, weak controller] expected, presented in
            guard let self, let controller, self.controller === controller else { return }
            self.handleHostKeyChanged(expected: expected, presented: presented)
        }
        controller.onWindowList = { [weak self, weak controller] windows in
            guard let self, let controller, self.controller === controller,
                  self.singleWindowFlow.receivedWindowList() else { return }
            self.showWindowPicker(windows)
        }
        controller.onHostEndedSession = { [weak self, weak controller] reason in
            guard let self, let controller, self.controller === controller else { return }
            self.handleHostEndedSession(reason)
        }
        controller.onIncompatibleHost = { [weak self, weak controller] version in
            guard let self, let controller, self.controller === controller else { return }
            self.handleIncompatibleHost(version)
        }
        controller.onGeometryChanged = { [weak self, weak controller] w, h in
            guard let self, let controller, self.controller === controller else { return }
            self.handleGeometryChanged(w, h)
        }
        controller.onDisplayPickerChanged = { [weak self, weak controller] in
            guard let self, let controller, self.controller === controller else { return }
            self.displaysMenu.update(controller.displayPicker)
        }
        controller.diagnosticsCrashReportStore = crashReporter.store
        controller.onDiagnosticsProgress = { [weak self, weak controller] text in
            MainActor.assumeIsolated {
                guard let self, let controller, self.controller === controller else { return }
                self.note(text)
            }
        }
        singleWindowFlow.beginSession(singleWindow: model.shareMode == .window)
        controller.singleWindow = singleWindowFlow.userChoseSingleWindow
        controller.setQualityPrefs(floor: sessionSettings.qualityFloor,
                                   motionPreference: sessionSettings.motionPreference)
        self.controller = controller
        updateAgentSharing() // a new dial gets a new driver; agents keep their socket
        if noPause {
            controller.setPauseEnabled(false)
            print("glassact-viewer: --no-pause — pausing while occluded disabled (demo mode)")
        }
        if hostConfirmedViewerApproved {
            controller.setViewerAlreadyApproved(true)
        }

        // Handshake geometry (set BEFORE start): the request rides HELLO_OK,
        // the host holds pixels until settled — no data at a rejected size.
        // Single-window mode skips this: the canvas is the window's own pixels,
        // so there's no display resolution to negotiate.
        handshakeUsedRememberedSize = false
        if !singleWindowFlow.userChoseSingleWindow,
           let screen {
            let mode = model.resolution.rawValue + 1 // 1=ClientRes 2=Scale 3=Native 4=Virtual
            let scale = Int(screen.backingScaleFactor)
            // frame, not visibleFrame: display MODES are full-screen sizes.
            var pts = screen.frame.size
            if mode == Int(GeometryMode.virtualDisplay) || mode == Int(GeometryMode.scale) {
                // A virtual display the size of the session window (it then
                // follows the window — see requestVirtualDisplaySize): the
                // remembered windowed size clamped to this screen, else most of
                // the screen. Scale Down fits the same window, so its picture
                // shows 1:1: scaled to the full screen, it overflowed the
                // visible area (menu bar, Dock) and opened a pan viewport instead.
                let screenMax = Self.largestWindowContentSize(on: screen)
                if let windowMode = SessionWindowMode(geometryMode: UInt8(mode)) {
                    if let remembered = windowSizes.size(fingerprint: activeHostFingerprint,
                                                         addressKey: activeAddressKey,
                                                         mode: windowMode) {
                        windowSizes.promote(fingerprint: activeHostFingerprint, addressKey: activeAddressKey, mode: windowMode)
                        pts = SessionWindowSizing.handshakeContentSize(remembered: remembered,
                                                                       mode: windowMode,
                                                                       screenMax: screenMax)
                        handshakeUsedRememberedSize = true
                    } else {
                        pts = screenMax
                        // On unpinned / new-IP dials where the host fingerprint is only learned
                        // during TLS verification, resolve any remembered `fp:` window size
                        // lazily when the initial HELLO arrives so HELLO_OK carries it immediately.
                        let sizesSnapshot = windowSizes.snapshot()
                        let addrKey = activeAddressKey
                        let rawMode = UInt8(mode)
                        controller.setRequestedGeometryResolver { [weak self, weak controller] observedFP in
                            guard let observedFP, !observedFP.isEmpty,
                                  let remembered = sizesSnapshot.size(fingerprint: observedFP,
                                                                      addressKey: addrKey,
                                                                      mode: windowMode)
                            else { return nil }
                            let resolved = SessionWindowSizing.handshakeContentSize(remembered: remembered,
                                                                                    mode: windowMode,
                                                                                    screenMax: screenMax)
                            let w = Int(resolved.width), h = Int(resolved.height)
                            DispatchQueue.main.async {
                                MainActor.assumeIsolated {
                                    guard let self, let controller, self.controller === controller else { return }
                                    self.handshakeUsedRememberedSize = true
                                    self.requestedGeometry = (rawMode, w, h, scale)
                                    self.windowSizes.promote(fingerprint: observedFP,
                                                             addressKey: addrKey,
                                                             mode: windowMode)
                                }
                            }
                            return (rawMode, w, h, scale)
                        }
                    }
                } else {
                    pts = screenMax
                }
            }
            let name = ["", "Client Resolution", "Scale", "Native", "Virtual Display"][mode]
            print("glassact-viewer: geometry request: \(name) \(Int(pts.width))×\(Int(pts.height)) @\(scale)x"
                  + (handshakeUsedRememberedSize ? " (remembered)" : ""))
            controller.setRequestedGeometry(mode: UInt8(mode),
                                            widthPoints: Int(pts.width),
                                            heightPoints: Int(pts.height), scale: scale)
            requestedGeometry = (UInt8(mode), Int(pts.width), Int(pts.height), scale)
        }
        controller.onConfigured = { [weak self, weak controller] grid in
            MainActor.assumeIsolated {
                guard let self, self.controller === controller, self.configurePoll != nil else { return }
                self.configured(grid: grid)
            }
        }
        controller.onFirstPictureAvailable = { [weak self, weak controller] in
            MainActor.assumeIsolated {
                guard let self, self.controller === controller, self.picturePoll != nil else { return }
                self.picturePollFired(sharedWindow: self.picturePollSharedWindow,
                                      generation: self.picturePollGeneration)
            }
        }
        controller.start()
        // Main-runloop timers fire on the main thread; the bodies are
        // main-actor methods (assumeIsolated also checks that at runtime).
        configurePoll = Timer.scheduledTimer(withTimeInterval: 0.1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.configurePollFired() }
        }
    }

    private func configurePollFired() {
        guard !configurePollInFlight, let controller else { return }
        configurePollInFlight = true
        controller.configuredGrid { [weak self] grid in
            guard let self else { return }
            self.configurePollInFlight = false
            // A stale answer from a session that has since been replaced.
            guard let grid, self.controller === controller, self.configurePoll != nil else { return }
            self.configured(grid: grid)
        }
    }

    private var configurePollInFlight = false

    private func configured(grid: TileGrid) {
        configurePoll?.invalidate()
        configurePoll = nil
        approvalWaitStarted = nil
        rememberHostKeyIfNew()
        let supportsWindowList = controller?.hostSupportsWindowList() == true
        if singleWindowFlow.userChoseSingleWindow && singleWindowFlow.selectedWindowID == 0
            && !supportsWindowList && singleWindowFlow.hostNotice != HostNotice.screenLocked {
            note("host did not offer window list — showing full display")
        }
        let actions = singleWindowFlow.sessionConfigured(hostSupportsWindowList: supportsWindowList)
        applySingleWindowActions(actions)
    }

    private func stopPicturePoll() {
        picturePoll?.invalidate()
        picturePoll = nil
        picturePollInFlight = false
        picturePollGeneration += 1
    }

    /// Show the session window only once the canvas has content: on a slow
    /// link the first tiles or video frame can take seconds, and a window
    /// shown at the handshake sat black meanwhile. The connect window says
    /// what's happening until then. Uses the canvas as configured when the
    /// picture arrives (an in-session resize before it only changes the size).
    private func presentOnFirstPicture(sharedWindow: Bool) {
        if picturePoll != nil && picturePollSharedWindow == sharedWindow { return }
        stopPicturePoll()
        picturePollSharedWindow = sharedWindow
        let generation = picturePollGeneration
        model.phase = .loadingPicture
        picturePoll = Timer.scheduledTimer(withTimeInterval: 0.05, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.picturePollFired(sharedWindow: sharedWindow, generation: generation)
            }
        }
        picturePollFired(sharedWindow: sharedWindow, generation: generation)
    }

    private func picturePollFired(sharedWindow: Bool, generation: Int) {
        guard !picturePollInFlight, let controller else { return }
        picturePollInFlight = true
        controller.hasPicture { [weak self] ready in
            guard let self, self.picturePollGeneration == generation else { return }
            self.picturePollInFlight = false
            guard ready, self.controller === controller, self.picturePoll != nil,
                  let grid = controller.configuredGrid() else { return }
            self.stopPicturePoll()
            self.openCanvasWindow(grid: grid, sharedWindow: sharedWindow)
            if sharedWindow { self.maybeRequestHostFit(grid: grid) }
        }
    }

    /// Trust on first use: the first session with an unpinned host proved
    /// out (both TLS directions + the HELLO), so remember the key it used.
    private func rememberHostKeyIfNew() {
        guard trustingOnFirstUse, let presented = controller?.observedHostFingerprint else { return }
        trustingOnFirstUse = false
        do {
            try knownHosts.remember(host: dialHost, port: dialPort, fingerprint: presented)
            windowSizes.migrateAddressToFingerprint(addressKey: KnownHosts.key(host: dialHost, port: dialPort),
                                                    fingerprint: presented)
            let code = controller?.verificationCode().map { " · code \($0)" } ?? ""
            note("trusted new host key \(presented) for \(dialHost):\(dialPort)\(code)")
        } catch {
            note("couldn't remember the host key: \(error.localizedDescription)")
        }
    }

    /// The host ended the session on purpose (single-window mode: the shared
    /// window closed or its app quit). Back to the connect window — no
    /// redial: there's nothing to reconnect to.
    private func handleHostEndedSession(_ reason: String) {
        SessionLog.shared.write("ended_by_host", "reason=\"\(reason)\"")
        endSession()
        model.notice = .init(kind: .info, text: "“\(sessionName)” ended the session: \(reason).")
    }

    /// The host runs a different build (another wire version): the two
    /// ends must match (until 1.0 the protocol changes between builds), so
    /// redialing can't help. Say which side is behind, and offer to update.
    private func handleIncompatibleHost(_ hostVersion: UInt8) {
        SessionLog.shared.write("incompatible_host", "host_wire=\(hostVersion) viewer_wire=\(WireVersion.current)")
        endSession()
        let hostNewer = hostVersion > WireVersion.current
        let which = hostNewer ? "this Viewer" : "Glass Act Host on “\(sessionName)”"
        model.notice = .init(kind: .problem,
                             text: "Didn’t connect: “\(sessionName)” runs a \(hostNewer ? "newer" : "older") "
                                 + "version of Glass Act. Update \(which).",
                             detail: "host protocol \(hostVersion), this Viewer \(WireVersion.current)")
        let alert = NSAlert()
        alert.messageText = "“\(sessionName)” runs a different version of Glass Act"
        alert.informativeText = "This Host and Viewer are too far apart in version to work together. "
            + (hostNewer ? "The Host is newer: update this Viewer."
                         : "This Viewer is newer: update Glass Act Host on “\(sessionName)” (its menu › Check for Updates…).")
        if hostNewer && updater.isEnabled {
            alert.addButton(withTitle: "Check for Updates…")
            alert.addButton(withTitle: "Not Now")
            if alert.runModal() == .alertFirstButtonReturn { updater.checkForUpdates(nil) }
        } else {
            alert.runModal()
        }
    }

    /// A pinned host presented a different key: never redial into it. Like
    /// SSH, re-trusting is a deliberate act (forget, then connect again).
    private func handleHostKeyChanged(expected: String, presented: String) {
        endSession()
        let remembered = knownHosts.fingerprint(host: dialHost, port: dialPort) == expected
        model.notice = .init(kind: .problem, text: "Didn’t connect: “\(sessionName)” presented a different key.",
                             detail: "expected \(expected), presented \(presented)")
        let alert = NSAlert()
        alert.alertStyle = .critical
        alert.messageText = remembered ? "“\(sessionName)” has a new identity"
                                       : "The host key doesn’t match"
        let source = remembered ? "the one remembered from earlier connections" : "the host key you entered"
        alert.informativeText = """
            \(dialHost) presented a different key than \(source).

            Expected:  \(SettingsView.abbreviated(expected))
            Presented: \(SettingsView.abbreviated(presented))

            This happens when the host’s identity was reset — and it’s also exactly \
            what someone listening in between would look like. Only continue if you \
            know why it changed.
            """
        alert.addButton(withTitle: "Cancel")
        if remembered {
            let forget = alert.addButton(withTitle: "Forget Saved Key")
            forget.hasDestructiveAction = true
        }
        guard alert.runModal() == .alertSecondButtonReturn else { return }
        try? knownHosts.forget(host: dialHost, port: dialPort)
        HostUnlockCredentials.deletePassword(forFingerprint: expected)
        forgetRememberedWindowSizes(addressKey: KnownHosts.key(host: dialHost, port: dialPort),
                                    fingerprint: expected)
        model.notice = .init(kind: .info,
                             text: "Forgot the saved key. Connect again to trust the host’s new key — "
                                + "then check the code it shows matches.")
    }

    /// The user cancelled from the connect window (connecting, waiting for
    /// approval, reconnecting, or choosing a window).
    private func cancelConnecting() {
        note("cancelled")
        endSession()
    }

    /// Connection › Disconnect, or the session window closed.
    @objc private func disconnect() {
        guard controller != nil || preflightInProgress else { return }
        note("disconnected by the user")
        let name = sessionName
        endSession()
        model.notice = .init(kind: .info, text: "Disconnected from “\(name)”.")
    }

    /// Drop the session (whatever stage it reached) and return to the
    /// connect window, ready for the next Connect.
    private func endSession() {
        thumbnailTimer?.invalidate(); thumbnailTimer = nil
        if !isUninstalling, canvasWindow != nil, !singleWindowFlow.awaitingUnlockForPicker {
            captureActiveHostThumbnail()
        }
        pendingRedial?.cancel(); pendingRedial = nil
        dialTicket &+= 1
        cancelPreflight?()
        cancelPreflight = nil
        preflightInProgress = false
        currentReconnectAttempt = 1
        lastWorkingEndpoint = nil
        pendingAdvertisedEndpoints.removeAll()
        sessionPathMonitor?.stop()
        sessionPathMonitor = nil
        configurePoll?.invalidate(); configurePoll = nil
        stopPicturePoll()
        windowPicker?.close(); windowPicker = nil
        teardownCanvasWindow()
        controller?.agentDriver?.endAgentSession()
        controller?.stop(); controller = nil
        updateAgentSharing()
        reconnect.reset()
        approvalWaitStarted = nil
        askedHowToJoin = false
        hostConfirmedViewerApproved = false
        signInGeneration += 1
        pendingSignInSecret?.wipe()
        pendingSignInSecret = nil
        model.signInPassword = ""
        model.signInSaveUnlockPassword = false
        model.signInError = nil
        model.signInBusy = false
        model.signInHostKey = nil
        model.connectHint = nil
        singleWindowFlow.reset() // the next Connect re-picks a window
        selectedWindowTitle = ""
        canvasNotice = nil
        resetRemoteUnlockForNewDial()
        displaysMenu.clearSnapshots()
        handshakeUsedRememberedSize = false
        model.phase = .idle
        showConnectWindow()
    }

    /// The host sent its shareable-window list → show the picker. On pick, tell
    /// the host to swap its capture to that window: the host reconfigures in
    /// place (no reconnect) and re-HELLOs at the window's dimensions, which
    /// arrives as onGeometryChanged and waits for the picked window's first
    /// frame before opening the presentation window.
    private func showWindowPicker(_ windows: [WireWindow]) {
        let picker = WindowPicker()
        windowPicker = picker
        picker.show(windows: windows, hostName: sessionName, onPick: { [weak self] id in
            guard let self else { return }
            self.windowPicker = nil
            self.singleWindowFlow.pickedWindow(id)
            self.syncSingleWindowControllerFlag()
            self.selectedWindowTitle = windows.first { $0.windowID == id }.map {
                [$0.appName, $0.title].filter { !$0.isEmpty }.joined(separator: " — ")
            } ?? "Shared window"
            self.note("sharing \(self.selectedWindowTitle)…")
            self.model.phase = .loadingPicture
            self.controller?.selectWindow(id)
        }, onCancel: { [weak self] in
            guard let self else { return }
            self.windowPicker = nil
            self.singleWindowFlow.cancelledPicker()
            self.cancelConnecting()
        })
    }

    /// In-session geometry change (§4.10; window pick / resize / fullscreen /
    /// revert): the canvas was reconfigured on the live connection. After a
    /// pick (when no canvas is up yet), wait for the picked window's first
    /// real frame so no stale Lock Screen frame flashes; otherwise rebuild its
    /// present surfaces to the new grid in place — no reconnect, no window
    /// recreation.
    private func handleGeometryChanged(_ width: Int, _ height: Int) {
        guard let grid = controller?.configuredGrid() else { return }
        note("geometry \(width)×\(height)")
        if canvasWindow == nil {
            if let action = singleWindowFlow.receivedGeometryChanged(canvasOpen: false) {
                applySingleWindowActions([action])
            }
        } else {
            shownGrid = grid
            rebuildCanvasContent(grid: grid)
        }
    }

    /// If the shared window's native size is larger than the viewer's screen,
    /// ask the host to resize the real window down to fit (preserving
    /// aspect). The host resizes + re-HELLOs, and the content settles crisp at
    /// native pixels instead of pan-scrolling or minifying. Sent once per open;
    /// a window that already fits is left at native (crispest).
    private func maybeRequestHostFit(grid: TileGrid) {
        guard let visible = NSScreen.main?.visibleFrame.size else { return }
        let scale = NSScreen.main?.backingScaleFactor ?? 2
        let naturalW = CGFloat(grid.width) / scale
        let naturalH = CGFloat(grid.height) / scale
        let maxW = visible.width * 0.9, maxH = visible.height * 0.9
        guard naturalW > maxW || naturalH > maxH else { return } // already fits → keep native
        let fit = min(maxW / naturalW, maxH / naturalH)
        let tw = Int((naturalW * fit).rounded())
        let th = Int((naturalH * fit).rounded())
        note("fitting window to screen (\(tw)×\(th))…")
        controller?.windowControl(action: WindowAction.resize, width: tw, height: th)
    }

    /// Reconfigure the presentation to a new grid IN PLACE, keeping the same
    /// window (and its user-chosen size) and the same CanvasView — the new-dim
    /// canvas fit-scales into it, crisp once the host's native pixels match.
    /// Swapping the contentView here would crash AppKit's window-transform
    /// animation, so we reconfigure the existing view instead.
    private func rebuildCanvasContent(grid: TileGrid) {
        let colorMode = controller?.configuredColorMode() ?? .sRGB8
        (canvasWindow?.contentView as? CanvasView)?.reconfigure(grid: grid, colorMode: colorMode)
        refitWindow(to: grid)
    }

    static let unlimitedSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)

    /// The remote screen changed size mid-session (someone at the host
    /// picked another resolution, the shared display changed, auto-scale
    /// halved the capture). A fit window keeps its aspect lock on the new
    /// picture, so it stays edge to edge: left on the old one, a new shape
    /// would sit in black bars. Same shape (auto-scale, a Scale Down
    /// re-fit): the window keeps its size and the picture scales to fill
    /// it. A new shape: the window reshapes at about its current area.
    private func refitWindow(to grid: TileGrid) {
        guard let window = canvasWindow, !singleWindowMode, !virtualMode, !canvasPanMode else { return }
        let scale = window.backingScaleFactor
        let natural = NSSize(width: CGFloat(grid.width) / scale, height: CGFloat(grid.height) / scale)
        let fullScreen = window.styleMask.contains(.fullScreen)
        let current = window.contentLayoutRect.size
        let previous = (fullScreen ? windowedLimits?.aspect : window.contentAspectRatio) ?? natural
        let sameShape = previous.width > 0
            && abs((natural.width / natural.height) / (previous.width / previous.height) - 1) < 0.005
        if fullScreen {
            // Applied on leaving full screen; a full-screen reshape's
            // picture isn't the windowed one (its restore re-fits).
            guard !fullScreenReshaped else { return }
            windowedLimits = (Self.unlimitedSize, natural)
            return
        }
        window.contentAspectRatio = natural
        guard !sameShape else { return }
        let bound = window.screen?.visibleFrame.size ?? current
        let area = current.width * current.height
        let wantW = (area * natural.width / natural.height).squareRoot()
        let target = Self.aspectFitSize(natural, within: NSSize(
            width: min(bound.width - 40, wantW),
            height: min(bound.height - 40, wantW * natural.height / natural.width)),
            allowUpscale: true)
        var frame = window.frameRect(forContentRect: NSRect(origin: .zero, size: target))
        frame.origin = NSPoint(x: window.frame.minX, y: window.frame.maxY - frame.height) // keep the top-left
        isProgrammaticResize = true
        window.setFrame(frame, display: true, animate: false)
        openedCanvasSize = window.contentView?.bounds.size
        isProgrammaticResize = false
        // Reshaped programmatically for a new display aspect (e.g. Displays menu);
        // don't overwrite the user's saved size on teardown unless they resize again.
        windowSizeEditedByUser = false
    }

    /// The largest size with `natural`'s aspect that fits `bound`, never
    /// past 1:1 unless `allowUpscale`. The height follows the rounded width, so the aspect is
    /// exact to the point and no sliver of the window goes uncovered.
    static func aspectFitSize(_ natural: NSSize, within bound: NSSize, allowUpscale: Bool = false) -> NSSize {
        SessionWindowSizing.aspectFitSize(natural, within: bound, allowUpscale: allowUpscale)
    }

    /// A flaky radio should cost seconds, not a manual re-dial: tear the
    /// session down and redial with the same parameters, bounded.
    private func handleConnectionFailure() {
        guard let failed = controller else { return }
        let wasInSession = canvasWindow != nil
        // A host that hasn't approved this viewer refuses the handshake until
        // its user answers; keep redialing (outside the retry budget) while
        // both screens show the code, up to a limit.
        let awaitingApproval = failed.lastFailureAwaitsApproval && !wasInSession && !hostConfirmedViewerApproved
        // A refused redial usually fails before the host's key is seen, so
        // without a code; while its user is still deciding, keep the code
        // shown (the same host and key, the same code). Otherwise the wait
        // turned into "Reconnecting" and gave up after the retry budget
        // instead of the approval limit.
        let code = awaitingApproval ? failed.verificationCode() : model.phase.approvalCode
        let presentedKey = failed.observedHostFingerprint
        let reason = failed.lastFailureReason
        configurePoll?.invalidate()
        configurePoll = nil
        sessionPathMonitor?.stop()
        sessionPathMonitor = nil
        stopPicturePoll()
        windowPicker?.close()
        windowPicker = nil
        singleWindowFlow.connectionLost()
        canvasNotice = nil
        teardownCanvasWindow()
        failed.stop()
        controller = nil
        // A first dial that never reached a session may be the host refusing
        // a key it hasn't approved — under TLS 1.3 that can look like any
        // dropped connection from here. Ask it (once per Connect) how new
        // viewers get in: a sign-in with its Mac's account, its user's
        // approval, or not at all.
        if !wasInSession, !askedHowToJoin, model.phase == .connecting {
            askedHowToJoin = true
            askHowToJoin(code: code, presentedKey: presentedKey, reason: reason)
            return
        }
        continueAfterFailure(code: code, wasInSession: wasInSession, reason: reason)
    }

    /// Redial (or give up) after a failed dial or a lost session. `code`:
    /// the host's user is deciding whether to approve this viewer.
    private func continueAfterFailure(code: String?, wasInSession: Bool, reason: String) {
        if let code {
            let started = approvalWaitStarted ?? Date()
            approvalWaitStarted = started
            if Date().timeIntervalSince(started) > Self.approvalWaitLimit {
                SessionLog.shared.write("gave_up", "reason=approval_timeout")
                endSession()
                model.notice = .init(kind: .problem,
                                     text: "“\(sessionName)” didn’t approve this viewer. Connect again, "
                                        + "then click Allow on the host.")
                return
            }
            reconnect.reset()
            model.phase = .awaitingApproval(code: code)
        }
        guard let attempt = reconnect.nextAttempt() else {
            SessionLog.shared.write("gave_up", "attempts=\(ReconnectPolicy.maxAttempts)")
            endSession()
            model.notice = .init(kind: .problem,
                                 text: model.nearby.isBlocked
                                    ? "Couldn’t reach “\(sessionName)”. Glass Act Viewer isn’t allowed on the local "
                                        + "network — turn on Local Network for it in Privacy & Security."
                                    : "Couldn’t reach “\(sessionName)”. Check that Glass Act Host is running "
                                        + "there and that both Macs are on the same network.",
                                 detail: reason.isEmpty ? nil : reason)
            return
        }
        print("glassact-viewer: reconnecting (attempt \(attempt)/\(ReconnectPolicy.maxAttempts))…")
        SessionLog.shared.write("reconnect", "attempt=\(attempt) of=\(ReconnectPolicy.maxAttempts)")
        currentReconnectAttempt = attempt
        if code == nil, wasInSession || model.phase != .connecting {
            model.phase = .reconnecting(attempt: attempt)
        } else if code == nil, trustingOnFirstUse, !hostConfirmedViewerApproved {
            // A host that hasn't approved this viewer can also just hold the
            // handshake while its user decides.
            model.connectHint = "If this is your first time connecting, “\(sessionName)” may be asking "
                + "its user to allow this viewer."
        }
        showConnectWindow()
        let redial = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated { self?.connect() }
        }
        pendingRedial = redial
        DispatchQueue.main.asyncAfter(deadline: .now() + ReconnectPolicy.delaySeconds, execute: redial)
    }

    // MARK: - Signing in to a host (§3.9)

    /// Ask the host how new viewers get in: sign in (show the form), ask its
    /// user (the code), or not at all. No answer (unreachable, or a host
    /// without sign-in) carries on with the usual redial.
    private func askHowToJoin(code: String?, presentedKey: String?, reason: String) {
        let generation = signInGeneration
        // Pin what this dial pinned; on a first connection, the key the host
        // just presented — so the form talks to the same machine.
        let pin = dialPin.isEmpty ? (presentedKey ?? "") : dialPin
        note("asking how new viewers join…")
        SignInClient.send(SignInRequest(op: .query, device: ViewerSession.computerName),
                          host: dialHost, port: dialPort, pinnedFingerprint: pin,
                          identity: viewerIdentity, timeout: 5) { [weak self] outcome in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.signInGeneration == generation, self.controller == nil else { return }
                    self.handleHowToJoin(outcome, code: code, pin: pin, reason: reason)
                }
            }
        }
    }

    private func handleHowToJoin(_ outcome: SignInClient.Outcome, code: String?, pin: String, reason: String) {
        note("join: \(outcome.response.map { "\($0.status)" } ?? "no answer (\(outcome.error ?? "?"))")")
        if outcome.hostKeyMismatch {
            return handleHostKeyChanged(expected: pin, presented: outcome.hostFingerprint ?? "unrecognized certificate")
        }
        switch outcome.response?.status {
        case .signInAvailable?:
            model.signInHostKey = trustingOnFirstUse ? (outcome.hostFingerprint ?? pin) : nil
            if model.signInUser.isEmpty { model.signInUser = NSUserName() }
            pendingSignInSecret?.wipe()
            pendingSignInSecret = nil
            model.signInPassword = ""
            model.signInSaveUnlockPassword = false
            model.signInError = nil
            model.phase = .signingIn
            showConnectWindow()
        case .approved?: // this key is approved: the failure was something else
            hostConfirmedViewerApproved = true
            model.connectHint = nil
            continueAfterFailure(code: nil, wasInSession: false, reason: reason)
        case .closed?:
            hostIsClosed()
        case .askOnHost?: // its user decides; both screens show the code
            let hostKey = outcome.hostFingerprint ?? presentedOrPin(pin)
            let askCode = code ?? hostKey.map {
                QUICIdentity.verificationCode(hostFingerprint: $0, viewerFingerprint: viewerFingerprint)
            }
            continueAfterFailure(code: askCode, wasInSession: false, reason: reason)
        default: // no answer: unreachable, or a host without sign-in
            continueAfterFailure(code: code, wasInSession: false, reason: reason)
        }
    }

    private func presentedOrPin(_ pin: String) -> String? { pin.isEmpty ? nil : pin }

    private func signIn() {
        guard model.canSignIn else { return }
        let generation = signInGeneration
        let pin = dialPin.isEmpty ? (model.signInHostKey ?? "") : dialPin
        let password = model.signInPassword
        let request = SignInRequest(op: .signIn, user: model.signInUser.trimmingCharacters(in: .whitespaces),
                                    password: password, device: ViewerSession.computerName)
        pendingSignInSecret?.wipe()
        if model.signInSaveUnlockPassword, case let .success(secret) = HostUnlockCredentials.secretBytes(fromPassword: password) {
            pendingSignInSecret = secret
        } else {
            pendingSignInSecret = nil
        }
        model.signInPassword = ""
        model.signInBusy = true
        model.signInError = nil
        note("signing in…")
        SignInClient.send(request, host: dialHost, port: dialPort, pinnedFingerprint: pin,
                          identity: viewerIdentity) { [weak self] outcome in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.signInGeneration == generation, self.model.phase == .signingIn else { return }
                    self.handleSignIn(outcome, pin: pin)
                }
            }
        }
    }

    private func handleSignIn(_ outcome: SignInClient.Outcome, pin: String) {
        let signInSecret = pendingSignInSecret
        pendingSignInSecret = nil
        defer { signInSecret?.wipe() }
        model.signInBusy = false
        note("sign in: \(outcome.response.map { "\($0.status)" } ?? "no answer (\(outcome.error ?? "?"))")")
        if outcome.hostKeyMismatch {
            return handleHostKeyChanged(expected: pin, presented: outcome.hostFingerprint ?? "unrecognized certificate")
        }
        switch outcome.response?.status {
        case .approved?:
            // The key the password went to is this host's: remember it now
            // (a first connection would otherwise wait for the session).
            let verifiedKey = outcome.hostFingerprint ?? (pin.isEmpty ? nil : pin)
            if trustingOnFirstUse, let key = outcome.hostFingerprint {
                try? knownHosts.remember(host: dialHost, port: dialPort, fingerprint: key)
                windowSizes.migrateAddressToFingerprint(addressKey: KnownHosts.key(host: dialHost, port: dialPort),
                                                        fingerprint: key)
            }
            if let signInSecret, let verifiedKey {
                if case let .failure(err) = HostUnlockCredentials.savePassword(signInSecret, forFingerprint: verifiedKey) {
                    note("remote unlock password not saved: \(err)")
                } else {
                    note("saved remote unlock password in Keychain")
                }
            }
            model.signInSaveUnlockPassword = false
            model.signInHostKey = nil
            model.signInError = nil
            model.phase = .connecting
            reconnect.reset()
            connect()
        case .wrongCredentials?:
            model.signInError = "The name or password is incorrect."
        case .tooManyAttempts?:
            let minutes = max(1, (Int(outcome.response?.retryAfterSeconds ?? 60) + 59) / 60)
            model.signInError = minutes == 1 ? "Too many attempts. Try again in a minute."
                                             : "Too many attempts. Try again in \(minutes) minutes."
        case .closed?:
            hostIsClosed()
        case .askOnHost?:
            // Its user changed the setting meanwhile: dial, and they'll be asked.
            model.phase = .connecting
            connect()
        default:
            model.signInError = "Couldn’t reach “\(sessionName)”. Check that it’s still on the network and try again."
        }
    }

    private func hostIsClosed() {
        endSession()
        model.notice = .init(kind: .problem,
                             text: "“\(sessionName)” isn’t accepting new viewers. On that Mac, choose who can "
                                + "connect in Glass Act Host › Options › New Viewers.")
    }

    /// Drop the presentation window and everything scoped to it (otherwise
    /// the title timer and occlusion observer would pile up across
    /// reconnects and keep polling the old session).
    private func teardownCanvasWindow() {
        saveWindowSizeOnTeardown()
        activeWindowMode = nil
        windowSizeEditedByUser = false
        openedCanvasSize = nil
        virtualResizeWork?.cancel()
        virtualResizeWork = nil
        scaleRefitWork?.cancel()
        scaleRefitWork = nil
        fullScreenReshaped = false
        titleTimer?.invalidate()
        titleTimer = nil
        if let occlusionObserver {
            NotificationCenter.default.removeObserver(occlusionObserver)
            self.occlusionObserver = nil
        }
        dismissUnlockSheet()
        (canvasWindow?.contentView as? CanvasView)?.stopPresenting()
        canvasWindow?.delegate = nil
        canvasWindow?.orderOut(nil)
        canvasWindow = nil
        displaysMenu.attach(to: nil)
        if systemShortcutTap.isRunning {
            systemShortcutTap.stop()
            SessionLog.shared.write("system_shortcuts", "started=0")
        }
    }

    // MARK: - Agents (Settings › Agents)

    /// The driver agents reach through the socket (swapped per dial).
    private final class AgentTarget: @unchecked Sendable {
        private let lock = NSLock()
        private var current: AgentDriver?
        var driver: AgentDriver? { lock.withLock { current } }
        func set(_ driver: AgentDriver?) { lock.withLock { current = driver } }
    }

    /// Serve `viewer.sock` while agents are allowed, pointed at the current
    /// session's driver (none between sessions).
    private func updateAgentSharing() {
        let allowed = settings.allowAgents
        if let controller {
            if allowed, controller.agentDriver == nil {
                agentActiveChanged(false) // a new session starts with no agent driving
                let driver = AgentDriver(session: controller.session, label: "agent")
                let host = sessionName
                driver.statusExtras = { ["host": host, "via": "Glass Act Viewer"] }
                driver.onActiveChanged = { [weak self] active in
                    DispatchQueue.main.async { MainActor.assumeIsolated { self?.agentActiveChanged(active) } }
                }
                controller.agentDriver = driver
            } else if !allowed, let driver = controller.agentDriver {
                driver.endAgentSession()
                controller.agentDriver = nil
            }
        }
        agentTarget.set(allowed ? controller?.agentDriver : nil)
        if !allowed || controller == nil { agentActiveChanged(false) }
        if allowed, agentServer == nil {
            let target = agentTarget
            let server = AgentSocketServer(path: AgentPaths.viewerSocket) { op, args in
                guard let driver = target.driver else {
                    if op == "status" { return ["connected": false, "via": "Glass Act Viewer", "error": "Glass Act Viewer isn't connected to a host"] }
                    throw AgentDriver.Failure("Glass Act Viewer isn't connected to a host")
                }
                return try driver.perform(op, args)
            }
            do {
                try server.start()
                agentServer = server
                note("agents can use this session (\(AgentPaths.viewerSocket.path))")
            } catch {
                note("agents: \(error)")
            }
            // CLI agents connect per command: an agent quiet for 30 s is done.
            agentIdleTimer = Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self, self.agentActive, let driver = self.agentTarget.driver,
                          driver.idleUS > 30_000_000 else { return }
                    driver.endAgentSession()
                }
            }
        } else if !allowed, let server = agentServer {
            server.stop()
            agentServer = nil
            agentIdleTimer?.invalidate()
            agentIdleTimer = nil
        }
    }

    /// What the host's HOST_NOTICE / Remote Unlock state asks this window to show (nil: nothing).
    private var canvasNotice: CanvasNotice?

    private func syncSingleWindowControllerFlag() {
        controller?.singleWindow = singleWindowFlow.sharingSingleWindow || singleWindowFlow.awaitingUnlockForPicker
    }

    private func applyCanvasBanner(_ banner: SingleWindowFlow.CanvasBanner?) {
        updateCanvasNotice(singleWindowBanner: banner)
    }

    private func updateCanvasNotice(singleWindowBanner: SingleWindowFlow.CanvasBanner? = nil) {
        let banner = singleWindowBanner ?? singleWindowFlow.banner
        switch banner {
        case .sessionOffScreen?:
            canvasNotice = CanvasNotice(
                text: "This Mac switched to another user, so its screen can't be shared right now. "
                    + "Switch back at the Mac, or use Screen Sharing to reach its login window.",
                placement: .center)
        default:
            if unlockModel.state.canShowUnlockBanner {
                unlockModel.hostName = sessionName
                unlockModel.hostFingerprint = activeHostFingerprint
                unlockModel.refreshSavedStatus()
                let title = banner == .unlockToChooseWindow
                    ? "This Mac is locked — unlock it to choose a window."
                    : "This Mac is locked."
                let detail = unlockSheetWindow == nil ? unlockModel.state.feedback?.text : nil
                let detailIsError = unlockModel.state.feedback?.isError ?? false
                var actions: [CanvasNoticeAction] = []
                if unlockModel.isBusy {
                    actions.append(CanvasNoticeAction(
                        title: unlockModel.isAuthenticatingBiometry ? "Authenticating…" : "Unlocking…",
                        symbolName: nil, isPrimary: true, isEnabled: false, handler: {}
                    ))
                } else if unlockModel.hasSavedPassword {
                    actions.append(CanvasNoticeAction(
                        title: "Unlock with \(unlockModel.biometry.label)",
                        symbolName: unlockModel.biometry.symbolName,
                        isPrimary: true,
                        handler: { [weak self] in self?.unlockWithSavedPassword() }
                    ))
                    actions.append(CanvasNoticeAction(
                        title: "Password…",
                        symbolName: nil,
                        isPrimary: false,
                        handler: { [weak self] in self?.presentUnlockSheet() }
                    ))
                } else {
                    actions.append(CanvasNoticeAction(
                        title: "Unlock…",
                        symbolName: "lock.open.fill",
                        isPrimary: true,
                        handler: { [weak self] in self?.presentUnlockSheet() }
                    ))
                }
                canvasNotice = CanvasNotice(
                    text: title,
                    detail: detail,
                    detailIsError: detailIsError,
                    placement: .topBanner,
                    actions: actions
                )
            } else if banner == .unlockToChooseWindow {
                canvasNotice = CanvasNotice(
                    text: "This Mac is locked — unlock it to choose a window.",
                    placement: .topBanner)
            } else {
                canvasNotice = nil
            }
        }
        (canvasWindow?.contentView as? CanvasView)?.showNotice(canvasNotice)
    }

    // MARK: - Remote Unlock (§4.10)

    private func wireUnlockModel() {
        unlockModel.onSubmitPassword = { [weak self] password, save in
            self?.submitTypedUnlockPassword(password, saveInKeychain: save)
        }
        unlockModel.onUnlockWithSaved = { [weak self] in
            self?.unlockWithSavedPassword()
        }
        unlockModel.onRemoveSaved = { [weak self] in
            guard let self else { return }
            HostUnlockCredentials.deletePassword(forFingerprint: self.unlockModel.hostFingerprint)
            self.unlockModel.refreshSavedStatus()
            self.updateCanvasNotice()
        }
        unlockModel.onCancel = { [weak self] in
            self?.dismissUnlockSheet()
        }
    }

    private func resetRemoteUnlockForNewDial() {
        dismissUnlockSheet()
        clearPendingUnlockSave()
        unlockSendTimeoutWork?.cancel()
        unlockSendTimeoutWork = nil
        unlockModel.reset()
    }

    private func clearPendingUnlockSave() {
        pendingUnlockSaveTimer?.invalidate()
        pendingUnlockSaveTimer = nil
        pendingUnlockSaveSecret?.wipe()
        pendingUnlockSaveSecret = nil
        pendingUnlockSaveFingerprint = nil
    }

    private func presentUnlockSheet() {
        guard let window = canvasWindow, unlockSheetWindow == nil, unlockModel.state.canShowUnlockBanner else { return }
        controller?.releaseHeldInput()
        unlockModel.hostName = sessionName
        unlockModel.hostFingerprint = activeHostFingerprint
        unlockModel.passwordInput = ""
        unlockModel.saveInKeychain = false
        unlockModel.refreshSavedStatus()
        let hosting = NSHostingController(rootView: UnlockSheetView(model: unlockModel))
        let sheet = NSWindow(contentViewController: hosting)
        sheet.styleMask = [.titled]
        sheet.isReleasedWhenClosed = false
        unlockSheetWindow = sheet
        updateCanvasNotice()
        window.beginSheet(sheet) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.unlockSheetWindow = nil
                self.unlockModel.passwordInput = ""
                self.updateCanvasNotice()
            }
        }
    }

    private func dismissUnlockSheet() {
        guard let sheet = unlockSheetWindow else { return }
        if let parent = sheet.sheetParent {
            parent.endSheet(sheet)
        } else {
            sheet.orderOut(nil)
        }
        unlockSheetWindow = nil
        unlockModel.passwordInput = ""
    }

    private func submitTypedUnlockPassword(_ password: String, saveInKeychain: Bool) {
        guard let controller else { return }
        switch HostUnlockCredentials.secretBytes(fromPassword: password) {
        case let .failure(err):
            unlockModel.state.showError(err.userMessage)
            updateCanvasNotice()
        case let .success(sendSecret):
            clearPendingUnlockSave()
            if saveInKeychain, let fp = HostUnlockCredentials.accountKey(forFingerprint: activeHostFingerprint) {
                let saveCopy = sendSecret.withUnsafeBytes { SecretBytes(copying: $0) }
                pendingUnlockSaveSecret = saveCopy
                pendingUnlockSaveFingerprint = fp
            }
            sendUnlockSecret(sendSecret, via: controller)
        }
    }

    private func unlockWithSavedPassword() {
        guard let controller, !unlockModel.isBusy else { return }
        let fp = activeHostFingerprint
        guard let normalized = HostUnlockCredentials.accountKey(forFingerprint: fp) else {
            unlockModel.state.showError(HostUnlockCredentials.Failure.invalidHostKey.userMessage ?? "Host key unavailable.")
            updateCanvasNotice()
            return
        }
        controller.releaseHeldInput()
        unlockModel.isAuthenticatingBiometry = true
        unlockModel.state.clearFeedback()
        updateCanvasNotice()
        let name = sessionName.isEmpty ? "your Mac" : sessionName
        HostUnlockCredentials.loadPassword(forFingerprint: normalized, reason: "Unlock “\(name)”") { [weak self, weak controller] result in
            guard let self else { return }
            self.unlockModel.isAuthenticatingBiometry = false
            guard let controller, self.controller === controller else {
                if case let .success(secret) = result { secret.wipe() }
                return
            }
            switch result {
            case let .success(secret):
                guard self.unlockModel.state.canShowUnlockBanner else {
                    secret.wipe()
                    return
                }
                self.clearPendingUnlockSave()
                self.sendUnlockSecret(secret, via: controller)
            case .failure(.cancelled):
                self.updateCanvasNotice()
            case let .failure(err):
                if err == .notFound { self.unlockModel.refreshSavedStatus() }
                if let msg = err.userMessage {
                    self.unlockModel.state.showError(msg)
                }
                self.updateCanvasNotice()
            }
        }
    }

    private func sendUnlockSecret(_ secret: SecretBytes, via controller: ViewerController) {
        unlockModel.state.beginSend()
        updateCanvasNotice()
        controller.sendUnlockPassword(secret)
        unlockSendTimeoutWork?.cancel()
        let timeout = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated {
                guard let self else { return }
                self.clearPendingUnlockSave()
                self.unlockModel.state.sendTimedOut()
                self.updateCanvasNotice()
            }
        }
        unlockSendTimeoutWork = timeout
        DispatchQueue.main.asyncAfter(deadline: .now() + 12, execute: timeout)
    }

    private func handleUnlockState(_ state: UInt8) {
        let outcome = unlockModel.state.receivedUnlockState(state)
        switch outcome {
        case .available:
            note("remote unlock is available for this session")
            unlockModel.hostFingerprint = activeHostFingerprint
            unlockModel.refreshSavedStatus()
        case .typed:
            unlockSendTimeoutWork?.cancel()
            unlockSendTimeoutWork = nil
            note("remote unlock password typed on host")
            if pendingUnlockSaveSecret != nil {
                pendingUnlockSaveTimer?.invalidate()
                pendingUnlockSaveTimer = Timer.scheduledTimer(withTimeInterval: 8, repeats: false) { [weak self] _ in
                    MainActor.assumeIsolated { self?.clearPendingUnlockSave() }
                }
            }
        case .notLocked:
            unlockSendTimeoutWork?.cancel()
            unlockSendTimeoutWork = nil
            clearPendingUnlockSave()
            dismissUnlockSheet()
        case .failed:
            unlockSendTimeoutWork?.cancel()
            unlockSendTimeoutWork = nil
            clearPendingUnlockSave()
            note("remote unlock refused or not ready on host")
        case .ignored:
            return
        }
        updateCanvasNotice()
    }

    private func applySingleWindowActions(_ actions: [SingleWindowFlow.Action]) {
        syncSingleWindowControllerFlag()
        for action in actions {
            switch action {
            case let .updateBanner(banner):
                applyCanvasBanner(banner)
            case .closeWindowPicker:
                windowPicker?.close()
                windowPicker = nil
            case let .requestWindowList(closeTemporaryCanvas):
                stopPicturePoll()
                if closeTemporaryCanvas {
                    teardownCanvasWindow()
                    controller?.windowVisibilityChanged(visible: true)
                    showConnectWindow()
                }
                note("loading window list…")
                model.phase = .choosingWindow
                controller?.requestWindowList()
            case let .presentFullDisplay(closeExistingCanvas):
                if closeExistingCanvas {
                    stopPicturePoll()
                    teardownCanvasWindow()
                    controller?.windowVisibilityChanged(visible: true)
                    showConnectWindow()
                }
                presentOnFirstPicture(sharedWindow: false)
            case .presentPickedWindow:
                presentOnFirstPicture(sharedWindow: true)
            }
        }
    }

    private func hostNoticeChanged(_ code: UInt8) {
        let previous = singleWindowFlow.hostNotice
        switch code {
        case HostNotice.sessionOffScreen:
            if previous != code { note("the host's session went off the screen (another user)") }
        case HostNotice.screenLocked:
            if previous != code { note("the host's screen is locked") }
        case HostNotice.none:
            if previous == HostNotice.sessionOffScreen {
                note("the host's session is back on the screen")
            } else if previous == HostNotice.screenLocked {
                note("the host's screen unlocked")
            }
        default:
            return // a newer host's notice this viewer doesn't know
        }
        let unlocked = unlockModel.state.receivedHostNotice(code)
        displaysMenu.setHostScreenLocked(code == HostNotice.screenLocked)
        if unlocked {
            unlockSendTimeoutWork?.cancel()
            unlockSendTimeoutWork = nil
            if let secret = pendingUnlockSaveSecret, let fp = pendingUnlockSaveFingerprint {
                if case let .failure(err) = HostUnlockCredentials.savePassword(secret, forFingerprint: fp) {
                    note("remote unlock password not saved: \(err)")
                } else {
                    note("saved remote unlock password in Keychain after confirmed unlock")
                }
            }
            clearPendingUnlockSave()
            dismissUnlockSheet()
            unlockModel.refreshSavedStatus()
        } else if code == HostNotice.sessionOffScreen {
            clearPendingUnlockSave()
            dismissUnlockSheet()
        }
        let actions = singleWindowFlow.receivedHostNotice(code, canvasOpen: canvasWindow != nil)
        applySingleWindowActions(actions)
        updateCanvasNotice()
    }

    private func agentActiveChanged(_ active: Bool) {
        guard agentActive != active else { return }
        agentActive = active
        note(active ? "an agent is using this session" : "the agent stopped")
        if let window = canvasWindow {
            let current = window.subtitle
            window.subtitle = active ? "Agent active · " + current : current.replacingOccurrences(of: "Agent active · ", with: "")
        }
    }

    /// Connection › Stop Agent: end the agent's turn and drop its connections.
    @objc private func stopAgent() {
        agentTarget.driver?.endAgentSession()
        agentServer?.stop()
        agentServer = nil
        agentIdleTimer?.invalidate()
        agentIdleTimer = nil
        agentActiveChanged(false)
        updateAgentSharing()
    }

    /// Quit closes the session cleanly (the host otherwise waits out its
    /// liveness timeout before accepting the next viewer), saying why: the
    /// wait (normally one round trip) lets the goodbye out before exit.
    func applicationWillTerminate(_ notification: Notification) {
        if isUninstalling { return }
        systemShortcutTap.stop()
        saveWindowSizeOnTeardown()
        controller?.agentDriver?.endAgentSession()
        agentServer?.stop()
        controller?.stop(bye: ViewerBye.quit)
        controller?.waitUntilClosed(timeout: 1)
        SessionLog.shared.write("quit")
        SessionLog.shared.flush() // the session_end summary must reach disk
    }

    private func openCanvasWindow(grid: TileGrid, sharedWindow: Bool = false) {
        guard let controller else { return }
        teardownCanvasWindow() // never stack a second window's timers/observers
        reconnect.sessionEstablished() // a configured session resets the retry budget
        print("glassact-viewer: HELLO applied — canvas \(grid.width)×\(grid.height), presenting"
              + (sharedWindow ? " (single window)" : ""))
        let screen = NSScreen.main ?? connectWindow?.screen ?? NSScreen.screens.first
        let scale = screen?.backingScaleFactor ?? 2
        let natural = NSSize(width: CGFloat(grid.width) / scale, height: CGFloat(grid.height) / scale)
        // Native mode and the canvas doesn't fit this screen at 1:1 → pan
        // viewport (1:1, edge-scroll). Otherwise fit-scale the whole canvas:
        // only Native promises every pixel at full size, and any other mode's
        // picture that turns out a little too big (the menu bar and Dock
        // aren't part of a display mode) should shrink, not scroll.
        let visible = screen?.visibleFrame.size ?? natural
        let screenMax = screen.map(Self.largestWindowContentSize(on:))
        // Windowed mode always fit-scales into the viewer's screen — never pan
        // (pan is for a full display that exceeds the screen at 1:1). We also
        // ask the host to shrink the real window to fit (see maybeRequestHostFit),
        // so the fit-scale is transient and it settles crisp at native pixels.
        // A temporary full-display Lock Screen while waiting to pick a window
        // also fit-scales cleanly (no pan viewport, no virtual-display resize).
        let temporaryLockDisplay = !sharedWindow && singleWindowFlow.userChoseSingleWindow
        var panMode = !temporaryLockDisplay && model.resolution == .native
            && (natural.width > visible.width || natural.height > visible.height)
        // Virtual Display: the canvas IS the window's size (1:1), never a
        // pan viewport; the window's size drives the host display's.
        virtualMode = !sharedWindow && !temporaryLockDisplay
            && model.resolution.rawValue + 1 == Int(GeometryMode.virtualDisplay)
            && controller.hostSupportsVirtualDisplay()
        lastVirtualRequest = virtualMode ? (Int(natural.width.rounded()), Int(natural.height.rounded())) : nil
        if sharedWindow || virtualMode || temporaryLockDisplay { panMode = false }
        canvasPanMode = panMode
        let sessionMode: SessionWindowMode? = (!sharedWindow && !temporaryLockDisplay)
            ? SessionWindowMode(geometryMode: UInt8(model.resolution.rawValue + 1))
            : nil
        let remembered: CGSize? = sessionMode.flatMap { mode in
            let saved = windowSizes.size(fingerprint: activeHostFingerprint,
                                         addressKey: activeAddressKey,
                                         mode: mode)
            if saved != nil {
                windowSizes.promote(fingerprint: activeHostFingerprint, addressKey: activeAddressKey, mode: mode)
            }
            return saved
        }
        let size = SessionWindowSizing.initialContentSize(
            natural: natural,
            visibleFrameSize: screen?.visibleFrame.size,
            screenMax: screenMax,
            mode: sessionMode,
            virtualMode: virtualMode,
            panMode: panMode,
            remembered: remembered,
            handshakeAppliedRemembered: handshakeUsedRememberedSize
        )
        SessionLog.shared.write("presenting",
                                "canvas=\(grid.width)x\(grid.height) single_window=\(sharedWindow ? 1 : 0)"
                                    + " window=\(Int(size.width))x\(Int(size.height)) remembered=\(remembered != nil ? 1 : 0)")
        let window = NSWindow(contentRect: NSRect(origin: .zero, size: size),
                              styleMask: [.titled, .closable, .miniaturizable, .resizable],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false // ARC owns it; avoid AppKit double-release on close
        if sharedWindow {
            // Present the remote window as a native-feeling local window: its
            // own title, and the traffic-light buttons drive the host window
            // (green → host fullscreen, red → end session, yellow → local
            // minimize + auto-pause). We deliberately do NOT make the viewer
            // window itself fullscreen/zoom — a local window-transform
            // animation over the live present layer crashes AppKit's animation
            // machinery. The host fullscreens; our window fit-scales the result.
            window.title = selectedWindowTitle.isEmpty ? "Shared Window" : selectedWindowTitle
            window.subtitle = sessionName
            window.delegate = self
        } else {
            window.title = sessionName
            window.subtitle = Self.sizeSubtitle(grid, panMode: panMode)
            // Full screen takes over the whole screen (aspect-fit on black;
            // edge to edge with Virtual Display). Pushing the pointer to the
            // very top reveals the menu bar and window controls as usual.
            window.collectionBehavior.insert(.fullScreenPrimary)
            window.delegate = self
        }
        if sharedWindow {
            // Free resize: dragging the frame fit-scales locally, and the
            // committed size drives a host window resize (windowDidEndLiveResize
            // → WINDOW_CONTROL resize) so the host re-captures at native pixels.
            // No aspect/max lock — the host is authoritative over the real size.
            window.contentMinSize = NSSize(width: 160, height: 120)
        } else if virtualMode {
            // Free resize: the committed size becomes the host display's.
            window.contentMinSize = NSSize(width: 320, height: 200)
        } else if panMode {
            window.contentMaxSize = NSSize(width: natural.width, height: natural.height)
        } else {
            // Locked to the picture's shape, any size: a window bigger than
            // the picture upscales it (Scale Down then re-fits the host's
            // picture to the window, `scheduleScaleRefit`).
            window.contentAspectRatio = natural
        }
        window.center()
        let colorMode = controller.configuredColorMode()
        let canvas = CanvasView(controller: controller, grid: grid, colorMode: colorMode, panMode: panMode)
        canvas.frame = NSRect(origin: .zero, size: size)
        canvas.autoresizingMask = [.width, .height]
        canvas.onFirstResponderChanged = { [weak self] in self?.updateSystemShortcutCapture() }
        if !sharedWindow && !temporaryLockDisplay {
            canvas.onSizeSettled = { [weak self] settledSize in
                self?.handleCanvasSizeSettled(settledSize)
            }
        }
        activeWindowMode = sessionMode
        windowSizeEditedByUser = false
        openedCanvasSize = size
        isProgrammaticResize = true
        window.contentView = canvas
        canvas.showNotice(canvasNotice)
        window.makeKeyAndOrderFront(nil)
        window.makeFirstResponder(canvas) // keyboard/mouse capture
        window.acceptsMouseMovedEvents = true
        canvas.startPresenting()
        canvasWindow = window
        updateSystemShortcutCapture()
        openedCanvasSize = canvas.bounds.size
        isProgrammaticResize = false
        if !handshakeUsedRememberedSize, remembered != nil {
            if virtualMode {
                let target = (Int(size.width.rounded()), Int(size.height.rounded()))
                if lastVirtualRequest.map({ $0 != target }) ?? true {
                    scheduleVirtualDisplayResize()
                }
            } else if !virtualMode && !panMode && model.resolution == .scaleToFit {
                scheduleScaleRefit()
            }
        }
        displaysMenu.attach(to: window)
        displaysMenu.update(controller.displayPicker)
        model.phase = .inSession
        model.stopTailnetPresence()
        currentReconnectAttempt = 1
        lastWorkingEndpoint = HostEndpoint(host: dialHost, port: dialPort)
        model.host = dialHost
        model.port = String(dialPort)
        let observedGSC4: Bool? = controller.hostSupportsGSC4()
            ? true
            : (controller.configuredColorMode().is10Bit ? nil : false)
        let saved = model.noteConnected(fingerprint: activeHostFingerprint,
                                        hostSupportsAV1: controller.hostSupportsAV1(),
                                        hostSupportsGSC4: observedGSC4,
                                        hostSupports10Bit: controller.hostSupports10Bit(),
                                        hostSupportsHDR: controller.hostSupportsHDR(),
                                        hostSupportsSurround51: controller.hostSupportsSurround51(),
                                        hostSupportsSurround71: controller.hostSupportsSurround71())
        if !pendingAdvertisedEndpoints.isEmpty {
            _ = savedHosts.recordAdvertisedEndpoints(
                fingerprint: activeHostFingerprint,
                activeHost: dialHost,
                activePort: dialPort,
                advertised: pendingAdvertisedEndpoints
            )
        }
        if let saved {
            sessionName = saved.name
            if !sharedWindow { window.title = saved.name }
        }
        startSessionPathMonitorIfNeeded(for: controller, sharedWindow: sharedWindow)
        displaysMenu.setHostScreenLocked(unlockModel.state.isHostScreenLocked)
        updateCanvasNotice()
        scheduleInitialThumbnailCapture()
        // Content pauses while the window can't be seen (minimized, hidden,
        // fully covered).
        occlusionObserver = NotificationCenter.default.addObserver(
            forName: NSWindow.didChangeOcclusionStateNotification, object: window,
            queue: .main) { [weak self, weak window] _ in
            MainActor.assumeIsolated {
                guard let self, let window else { return }
                let visible = window.occlusionState.contains(.visible)
                if !visible {
                    self.controller?.releaseHeldInput()
                    self.updateSystemShortcutCapture(forceInactive: true)
                } else {
                    self.updateSystemShortcutCapture()
                }
                self.controller?.windowVisibilityChanged(visible: visible)
            }
        }
        connectWindow?.orderOut(nil)
        // Live subtitle: bandwidth (+ codec) for every session; g2g appended
        // on full-display sessions. The title stays the host's (or the shared
        // window's) name.
        shownGrid = grid
        titleTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.refreshSubtitle(grid: self?.shownGrid ?? grid, sharedWindow: sharedWindow) }
        }
    }

    /// The picture's size, and the host display's beside it where they differ (HOST_DISPLAY: Scale
    /// Down, a halved capture): "5120 × 2880 shown at 2896 × 1628".
    private static func sizeText(_ grid: TileGrid, hostDisplay: (width: Int, height: Int)?) -> String {
        guard let d = hostDisplay, d.width != grid.width || d.height != grid.height else { return "\(grid.width) × \(grid.height)" }
        return "\(d.width) × \(d.height) shown at \(grid.width) × \(grid.height)"
    }

    private static func sizeSubtitle(_ grid: TileGrid, panMode: Bool) -> String {
        "\(grid.width) × \(grid.height)" + (panMode ? " · move to an edge to pan" : "")
    }

    private func refreshSubtitle(grid: TileGrid, sharedWindow: Bool) {
        if let mon = sessionPathMonitor, mon.isMonitoring {
            let fp = activeHostFingerprint
            let saved = savedHosts.find(fingerprint: fp, host: dialHost, port: dialPort)
            let matched = model.nearby.hosts.first { nb in
                if let saved, saved.matchesAddress(host: nb.host, port: nb.port) { return true }
                if let fp, let nbFP = SavedHost.normalizeFingerprint(knownHosts.fingerprint(host: nb.host, port: nb.port)) {
                    return nbFP == QUICIdentity.normalize(fp)
                }
                return false
            }
            mon.noteMatchedNearbyHost(matched)
        }
        guard let window = canvasWindow else { return }
        let base = (agentActive ? "Agent active · " : "") + (sharedWindow ? sessionName : Self.sizeText(grid, hostDisplay: controller?.hostDisplaySize))
        let g2g = sharedWindow ? nil : controller?.glassToGlassMedianMS().map { String(format: "%.0f ms latency", $0) }
        let pathTag = HostEndpoint(host: dialHost, port: dialPort).isTailscale ? "Tailscale" : nil
        controller?.bandwidthSummary { [weak window] bw in
            window?.subtitle = ([base] + [bw, g2g, pathTag].compactMap { $0 }).joined(separator: " · ")
        }
    }

    private func handleHostEndpoints(_ endpoints: [WireHostEndpoint]) {
        pendingAdvertisedEndpoints = endpoints
        _ = savedHosts.recordAdvertisedEndpoints(
            fingerprint: activeHostFingerprint,
            activeHost: dialHost,
            activePort: dialPort,
            advertised: endpoints
        )
        sessionPathMonitor?.noteAdvertisedEndpoints(endpoints)
    }

    private func startSessionPathMonitorIfNeeded(for controller: ViewerController, sharedWindow: Bool) {
        sessionPathMonitor?.stop()
        sessionPathMonitor = nil
        let activeEP = HostEndpoint(host: dialHost, port: dialPort)
        guard activeEP.isTailscale,
              let fp = activeHostFingerprint,
              fp.count == 64 else { return }
        let saved = savedHosts.find(fingerprint: fp, host: dialHost, port: dialPort)
        let monitor = SessionPathMonitor(
            activeEndpoint: activeEP,
            hostFingerprint: fp,
            initialKnownAddresses: saved?.knownAddresses ?? [],
            probe: EndpointProber.live(identity: viewerIdentity),
            currentRTTProvider: { [weak controller] in
                guard let rtt = controller?.transportRTT else { return nil }
                return rtt.minUS > 0 ? rtt.minUS : rtt.smoothedUS
            },
            migrateTransport: { [weak self, weak controller] endpoint, ifIndex, done in
                guard let self, let controller, self.controller === controller else {
                    done(false)
                    return
                }
                controller.migratePath(toHost: endpoint.host, port: endpoint.port, boundInterfaceIndex: ifIndex) { ok in
                    MainActor.assumeIsolated { done(ok) }
                }
            },
            onCutover: { [weak self, weak controller] newEndpoint, probeRTTUS in
                guard let self, let controller, self.controller === controller else { return }
                self.dialHost = newEndpoint.host
                self.dialPort = newEndpoint.port
                self.lastWorkingEndpoint = newEndpoint
                self.model.host = newEndpoint.host
                self.model.port = String(newEndpoint.port)
                if !fp.isEmpty {
                    try? self.knownHosts.remember(host: newEndpoint.host, port: newEndpoint.port, fingerprint: fp)
                }
                _ = self.savedHosts.recordAdvertisedEndpoints(
                    fingerprint: fp,
                    activeHost: newEndpoint.host,
                    activePort: newEndpoint.port,
                    advertised: [WireHostEndpoint(kind: HostEndpointKind.lan, port: newEndpoint.port, host: newEndpoint.host)]
                )
                let msText = probeRTTUS.map { String(format: "%.1f ms", Double($0) / 1000.0) } ?? "direct"
                self.note("switched from Tailscale to direct LAN (\(newEndpoint.displayAddress), \(msText))")
                SessionLog.shared.write("path_cutover", "to=\(newEndpoint.normalizedKey) rtt_us=\(probeRTTUS.map(String.init) ?? "-")")
                if let grid = self.shownGrid {
                    self.refreshSubtitle(grid: grid, sharedWindow: sharedWindow)
                }
            }
        )
        if !pendingAdvertisedEndpoints.isEmpty {
            monitor.noteAdvertisedEndpoints(pendingAdvertisedEndpoints)
        }
        let matchedNearby = model.nearby.hosts.first { nb in
            if let saved, saved.matchesAddress(host: nb.host, port: nb.port) { return true }
            if let nbFP = SavedHost.normalizeFingerprint(knownHosts.fingerprint(host: nb.host, port: nb.port)) {
                return nbFP == QUICIdentity.normalize(fp)
            }
            return false
        }
        monitor.noteMatchedNearbyHost(matchedNearby)
        sessionPathMonitor = monitor
        monitor.start()
    }

    // MARK: - Window-chrome control (single-window sessions)

    /// Green → drive the HOST window fullscreen and REFUSE the local zoom
    /// (return false). The host reconfigures in-session and re-HELLOs at
    /// fullscreen dims, which fit-scale crisp into our window — no local
    /// window-transform animation (that path crashes AppKit).
    func windowShouldZoom(_ window: NSWindow, toFrame newFrame: NSRect) -> Bool {
        guard window == canvasWindow, selectedWindowID != 0 else { return true }
        controller?.windowControl(action: WindowAction.fullscreen)
        note("full-screen requested on host…")
        return false
    }

    // MARK: - Full screen (full-display sessions)

    /// The full-screen transition animates the window; presenting into it
    /// mid-animation crashes AppKit (see windowShouldZoom), so presents
    /// pause across the transition. The windowed size limits (≤ 1:1, canvas
    /// aspect) are lifted while full screen — the canvas aspect-fits on
    /// black.
    private var windowedLimits: (max: NSSize, aspect: NSSize)?

    /// Full screen means "I'm using the other Mac": a pointer sweep into a
    /// corner is aimed at the remote screen, so this Mac's hot corners stay
    /// quiet (macOS 27; full screen's auto-hidden Dock satisfies its
    /// precondition).
    func window(_ window: NSWindow,
                willUseFullScreenPresentationOptions proposedOptions: NSApplication.PresentationOptions = [])
        -> NSApplication.PresentationOptions {
        guard window == canvasWindow else { return proposedOptions }
        var options = proposedOptions
        // Hot corners stay live in full screen before macOS 27, which has no option for them.
        if #available(macOS 27, *) { options.formUnion(.disableScreenCornerInteractions) }
        // AppKit raises on hideDock + autoHideDock together; add one only if neither is set.
        if options.isDisjoint(with: [.hideDock, .autoHideDock]) { options.insert(.autoHideDock) }
        return options
    }

    /// Zoom (the green button's option-click, a title-bar double-click)
    /// fills the screen, which can ignore the aspect lock: keep it.
    func windowWillUseStandardFrame(_ window: NSWindow, defaultFrame newFrame: NSRect) -> NSRect {
        guard window == canvasWindow, window.contentAspectRatio.width > 0,
              !virtualMode, !canvasPanMode, !singleWindowMode else { return newFrame }
        let room = window.contentRect(forFrameRect: newFrame).size
        let content = Self.aspectFitSize(window.contentAspectRatio, within: NSSize(
            width: min(room.width, window.contentMaxSize.width), height: min(room.height, window.contentMaxSize.height)))
        var frame = window.frameRect(forContentRect: NSRect(origin: .zero, size: content))
        frame.origin = NSPoint(x: newFrame.midX - frame.width / 2, y: newFrame.maxY - frame.height)
        return frame
    }

    func windowWillEnterFullScreen(_ notification: Notification) {
        guard let window = notification.object as? NSWindow, window == canvasWindow else { return }
        controller?.releaseHeldInput()
        updateSystemShortcutCapture(forceInactive: true)
        inFullScreenTransition = true
        (window.contentView as? CanvasView)?.stopPresenting()
        windowedLimits = (window.contentMaxSize, window.contentAspectRatio)
        window.contentMaxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        window.resizeIncrements = NSSize(width: 1, height: 1) // clears the aspect lock
    }

    func windowDidEnterFullScreen(_ notification: Notification) {
        guard let window = notification.object as? NSWindow, window == canvasWindow else { return }
        inFullScreenTransition = false
        (window.contentView as? CanvasView)?.startPresenting()
        updateSystemShortcutCapture()
        SessionLog.shared.write("full_screen", "on=1 size=\(Int(window.frame.width))x\(Int(window.frame.height))")
        scheduleVirtualDisplayResize()
        reshapeHostForFullScreen(window)
        // Scale Down re-fits to the full-screen window (unless the host took the screen's shape)
        if model.resolution == .scaleToFit, !fullScreenReshaped { scheduleScaleRefit() }
    }

    /// Full screen with a picture of another shape: ask the host to take
    /// this screen's shape, so it fills the screen edge to edge. A virtual
    /// display of the screen's size when the host can make one, else Client
    /// Resolution. Not Native ("every pixel at full size"), Fit to Window
    /// (it already follows the window) or a single shared window.
    private func reshapeHostForFullScreen(_ window: NSWindow) {
        guard model.activeSettings.fullScreenReshapesHost, !virtualMode, !singleWindowMode,
              !singleWindowFlow.userChoseSingleWindow, !canvasPanMode,
              model.resolution != .native, let controller, let screen = window.screen,
              let grid = controller.configuredGrid() else { return }
        let screenSize = screen.frame.size
        let pictureAspect = CGFloat(grid.width) / CGFloat(grid.height)
        let screenAspect = screenSize.width / screenSize.height
        guard abs(pictureAspect / screenAspect - 1) > 0.005 else { return } // already its shape
        let mode = controller.hostSupportsVirtualDisplay() ? GeometryMode.virtualDisplay : GeometryMode.clientResolution
        let scale = Int(screen.backingScaleFactor)
        fullScreenReshaped = true
        SessionLog.shared.write("full_screen_reshape", "on=1 mode=\(mode) size=\(Int(screenSize.width))x\(Int(screenSize.height))")
        controller.requestResize(mode: mode, widthPoints: Int(screenSize.width),
                                 heightPoints: Int(screenSize.height), scale: scale)
    }

    /// Leaving full screen after a reshape: ask for the session's own
    /// geometry again; the window re-fits to it when it arrives.
    private func restoreHostShapeAfterFullScreen() {
        guard fullScreenReshaped else { return }
        fullScreenReshaped = false
        guard let controller, let g = requestedGeometry else { return }
        SessionLog.shared.write("full_screen_reshape", "on=0 mode=\(g.mode) size=\(g.w)x\(g.h)")
        controller.requestResize(mode: g.mode, widthPoints: g.w, heightPoints: g.h, scale: g.scale)
    }

    func windowWillExitFullScreen(_ notification: Notification) {
        guard let window = notification.object as? NSWindow, window == canvasWindow else { return }
        controller?.releaseHeldInput()
        updateSystemShortcutCapture(forceInactive: true)
        inFullScreenTransition = true
        (window.contentView as? CanvasView)?.stopPresenting()
    }

    func windowDidExitFullScreen(_ notification: Notification) {
        guard let window = notification.object as? NSWindow, window == canvasWindow else { return }
        if let limits = windowedLimits {
            window.contentMaxSize = limits.max
            if limits.aspect.width > 0 { window.contentAspectRatio = limits.aspect }
            windowedLimits = nil
        }
        inFullScreenTransition = false
        (window.contentView as? CanvasView)?.startPresenting()
        updateSystemShortcutCapture()
        SessionLog.shared.write("full_screen", "on=0")
        scheduleVirtualDisplayResize()
        // (after a reshape, its restore asks for the session's own geometry; else Scale Down re-fits
        // to the window it's back in)
        let reshaped = fullScreenReshaped
        restoreHostShapeAfterFullScreen()
        if model.resolution == .scaleToFit, !reshaped { scheduleScaleRefit() }
    }

    func windowDidFailToEnterFullScreen(_ window: NSWindow) {
        guard window == canvasWindow else { return }
        inFullScreenTransition = false
        (window.contentView as? CanvasView)?.startPresenting()
        updateSystemShortcutCapture()
    }

    func windowWillMiniaturize(_ notification: Notification) {
        guard let window = notification.object as? NSWindow, window === canvasWindow else { return }
        controller?.releaseHeldInput()
        updateSystemShortcutCapture(forceInactive: true)
    }

    func windowDidDeminiaturize(_ notification: Notification) {
        guard let window = notification.object as? NSWindow, window === canvasWindow else { return }
        updateSystemShortcutCapture()
    }

    // MARK: - Virtual Display follows the window

    /// The session uses a host virtual display sized to this window.
    private var virtualMode = false
    /// The session window is a 1:1 pan viewport (Native on a smaller screen).
    private var canvasPanMode = false
    /// The geometry this session asked for at connect, to ask for again
    /// when a full-screen reshape ends.
    private var requestedGeometry: (mode: UInt8, w: Int, h: Int, scale: Int)?
    /// The host took this screen's shape for full screen
    /// (`ViewerSettings.fullScreenReshapesHost`).
    private var fullScreenReshaped = false
    private var scaleRefitWork: DispatchWorkItem?
    /// The last size (points) asked of the host.
    private var lastVirtualRequest: (Int, Int)?
    private var virtualResizeWork: DispatchWorkItem?
    private var inFullScreenTransition = false
    /// The display mode of the open session window whose size should be remembered
    /// (nil for single-window sessions and the temporary Lock Screen before picking).
    private var activeWindowMode: SessionWindowMode?
    /// True once a non-programmatic resize settled on the current session window, so moving
    /// to a smaller display (clamped on open) doesn't overwrite a larger saved size on close.
    private var windowSizeEditedByUser = false
    /// Guards programmatic frame changes (initial open, aspect refit on display switch) so
    /// they don't look like manual user resizes.
    private var isProgrammaticResize = false
    /// True when `connect()` already applied a remembered size to `setRequestedGeometry`.
    private var handshakeUsedRememberedSize = false
    /// Initial content size of the open canvas window (points), to ignore zero-delta live-resize ends.
    private var openedCanvasSize: CGSize?

    private var activeHostFingerprint: String? {
        controller?.observedHostFingerprint ?? (dialPin.isEmpty ? nil : dialPin)
    }

    private var activeAddressKey: String? {
        guard !dialHost.isEmpty, dialPort > 0 else { return nil }
        return KnownHosts.key(host: dialHost, port: dialPort)
    }

    private func forgetRememberedWindowSizes(addressKey: String, fingerprint: String) {
        let stillKnown = knownHosts.all.contains { $0.fingerprint == fingerprint }
        windowSizes.forget(fingerprint: stillKnown ? nil : fingerprint, addressKey: addressKey)
        if !stillKnown, let norm = SavedHost.normalizeFingerprint(fingerprint) {
            for var saved in savedHosts.hosts where saved.fingerprint == norm {
                saved.fingerprint = nil
                savedHosts.update(saved)
            }
        }
    }

    private func canSaveCanvasWindowSize(_ window: NSWindow) -> Bool {
        activeWindowMode != nil
            && !singleWindowMode
            && !singleWindowFlow.userChoseSingleWindow
            && !inFullScreenTransition
            && !window.styleMask.contains(.fullScreen)
            && !window.isMiniaturized
    }

    private func handleCanvasSizeSettled(_ size: CGSize) {
        if virtualMode {
            scheduleVirtualDisplayResize()
        } else if !singleWindowMode, !singleWindowFlow.userChoseSingleWindow, !canvasPanMode,
                  model.resolution == .scaleToFit {
            scheduleScaleRefit()
        }
        guard !isProgrammaticResize else { return }
        recordWindowSizeIfEligible(size)
    }

    private func recordWindowSizeIfEligible(_ size: CGSize) {
        guard let window = canvasWindow, canSaveCanvasWindowSize(window),
              let mode = activeWindowMode else { return }
        if !windowSizeEditedByUser, let opened = openedCanvasSize,
           Int(size.width.rounded()) == Int(opened.width.rounded()),
           Int(size.height.rounded()) == Int(opened.height.rounded()) {
            return
        }
        windowSizeEditedByUser = true
        windowSizes.save(size, fingerprint: activeHostFingerprint, addressKey: activeAddressKey, mode: mode)
    }

    private func saveWindowSizeOnTeardown() {
        guard !isUninstalling,
              let window = canvasWindow,
              windowSizeEditedByUser || window.inLiveResize,
              canSaveCanvasWindowSize(window),
              let mode = activeWindowMode,
              let size = window.contentView?.bounds.size
        else { return }
        windowSizes.save(size, fingerprint: activeHostFingerprint, addressKey: activeAddressKey, mode: mode)
    }

    /// Once the window's size has settled (end of a drag, full screen in or
    /// out), ask the host for a virtual display that size. Until it arrives
    /// the old picture fit-scales; then it's 1:1 again.
    private func scheduleVirtualDisplayResize() {
        guard virtualMode else { return }
        virtualResizeWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated { self?.requestVirtualDisplaySize() }
        }
        virtualResizeWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.4, execute: work)
    }

    /// Scale Down follows the window: once a resize settles, ask the host to
    /// re-fit its picture to the window, so a bigger window gets more host
    /// pixels instead of an upscaled picture (never past the host display's
    /// own resolution). Not during a full-screen reshape, which asks for the
    /// screen's shape itself.
    private func scheduleScaleRefit() {
        scaleRefitWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated { self?.requestScaleRefit() }
        }
        scaleRefitWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.4, execute: work)
    }

    private func requestScaleRefit() {
        guard model.resolution == .scaleToFit, !fullScreenReshaped, !inFullScreenTransition,
              let window = canvasWindow, let size = window.contentView?.bounds.size,
              let screen = window.screen, let controller else { return }
        // Only when it matters (`ScaleRefit`): the window outgrew the picture
        // (it would upscale) or is clearly smaller, either way. A small
        // difference, like the window's first layout, isn't worth a capture
        // rebuild.
        guard let grid = controller.configuredGrid() else { return }
        let px = (width: Double(size.width * screen.backingScaleFactor), height: Double(size.height * screen.backingScaleFactor))
        guard ScaleRefit.shouldRefit(window: px, picture: (grid.width, grid.height)) else { return }
        let w = Int(size.width.rounded()), h = Int(size.height.rounded())
        let scale = Int(screen.backingScaleFactor)
        if let g = requestedGeometry, g.mode == GeometryMode.scale, g.w == w, g.h == h, g.scale == scale { return }
        requestedGeometry = (GeometryMode.scale, w, h, scale)
        SessionLog.shared.write("scale_refit", "size=\(w)x\(h) scale=\(scale)")
        controller.requestResize(mode: GeometryMode.scale, widthPoints: w, heightPoints: h, scale: scale)
    }

    private func requestVirtualDisplaySize() {
        guard virtualMode, !inFullScreenTransition, let window = canvasWindow,
              let size = window.contentView?.bounds.size, let screen = window.screen else { return }
        let w = Int(size.width.rounded()), h = Int(size.height.rounded())
        let fullScreen = window.styleMask.contains(.fullScreen)
        if let last = lastVirtualRequest, last == (w, h) { return }
        lastVirtualRequest = (w, h)
        let scale = Int(screen.backingScaleFactor)
        let f = window.frame, v = screen.visibleFrame
        SessionLog.shared.write("virtual_resize", "size=\(w)x\(h) scale=\(scale) full_screen=\(fullScreen ? 1 : 0)"
            + " window=\(Int(f.minX)),\(Int(f.minY)),\(Int(f.width))x\(Int(f.height))"
            + " visible=\(Int(v.minX)),\(Int(v.minY)),\(Int(v.width))x\(Int(v.height))")
        controller?.requestResize(mode: GeometryMode.virtualDisplay, widthPoints: w, heightPoints: h, scale: scale)
    }

    /// Like Client Resolution's window: the largest session window that
    /// fits this screen's usable area under its title bar (a small margin
    /// all round, as the Client Resolution window has).
    static func largestWindowContentSize(on screen: NSScreen) -> NSSize {
        let vis = screen.visibleFrame
        let frame = NSWindow.frameRect(forContentRect: NSRect(x: 0, y: 0, width: 100, height: 100),
                                       styleMask: [.titled, .closable, .miniaturizable, .resizable])
        let chromeH = frame.height - 100
        return NSSize(width: (vis.width - 20).rounded(.down), height: (vis.height - chromeH - 20).rounded(.down))
    }

    /// Closing Setup finishes onboarding (opening Connect on first launch);
    /// closing the session window ends the session and returns to Connect.
    func windowWillClose(_ notification: Notification) {
        guard let window = notification.object as? NSWindow else { return }
        if window === settingsWindow {
            settingsTimer?.invalidate()
            settingsTimer = nil
            return
        }
        if window === uninstallWindow {
            uninstallWindow = nil
            uninstallHosting = nil
            return
        }
        if window === setupWindow {
            setupTimer?.invalidate()
            setupTimer = nil
            setupWindow = nil
            setupHosting = nil
            if !isUninstalling {
                UserDefaults.standard.set(Self.currentSetupVersion, forKey: Self.setupVersionKey)
                if isInitialSetup {
                    isInitialSetup = false
                    showConnectWindow()
                }
            }
            return
        }
        guard !isUninstalling, window == canvasWindow else { return }
        disconnect()
    }

    /// Red → tell the host to stop single-window capture (revert to display),
    /// then let the window close (which ends the session).
    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if sender == canvasWindow, selectedWindowID != 0 {
            controller?.windowControl(action: WindowAction.endSession)
        }
        return true
    }

    /// Resize-drag ended → commit the host window to the new size (points).
    /// During the drag the canvas just fit-scales locally (instant); on release
    /// the host re-captures at native pixels and re-HELLOs, and the content
    /// snaps crisp — one round-trip per drag, not per mouse-move.
    func windowDidEndLiveResize(_ notification: Notification) {
        guard let window = notification.object as? NSWindow, window == canvasWindow else { return }
        if selectedWindowID != 0 {
            let size = window.contentView?.frame.size ?? window.frame.size
            controller?.windowControl(action: WindowAction.resize,
                                      width: Int(size.width.rounded()),
                                      height: Int(size.height.rounded()))
            return
        }
        if let size = window.contentView?.bounds.size,
           windowSizeEditedByUser || size != openedCanvasSize {
            recordWindowSizeIfEligible(size)
        }
    }

    // MARK: - System shortcuts (View › Send System Shortcuts, #47)

    func applicationDidBecomeActive(_ notification: Notification) {
        permissions.refresh()
        updateSystemShortcutCapture()
    }

    func applicationWillResignActive(_ notification: Notification) {
        controller?.releaseHeldInput()
        updateSystemShortcutCapture(forceInactive: true)
    }

    func applicationDidResignActive(_ notification: Notification) {
        controller?.releaseHeldInput()
        updateSystemShortcutCapture()
    }

    func windowDidBecomeKey(_ notification: Notification) {
        guard let window = notification.object as? NSWindow else { return }
        if window === setupWindow || window === settingsWindow {
            permissions.refresh()
            return
        }
        guard window === canvasWindow else { return }
        updateSystemShortcutCapture()
    }

    func windowDidResignKey(_ notification: Notification) {
        guard let window = notification.object as? NSWindow, window === canvasWindow else { return }
        controller?.releaseHeldInput()
        updateSystemShortcutCapture()
    }

    func windowWillBeginSheet(_ notification: Notification) {
        guard let window = notification.object as? NSWindow, window === canvasWindow else { return }
        controller?.releaseHeldInput()
        updateSystemShortcutCapture(forceInactive: true)
    }

    func windowDidEndSheet(_ notification: Notification) {
        guard let window = notification.object as? NSWindow, window === canvasWindow else { return }
        updateSystemShortcutCapture()
    }

    private func scheduleInitialThumbnailCapture() {
        thumbnailTimer?.invalidate()
        thumbnailTimer = Timer.scheduledTimer(withTimeInterval: 2.5, repeats: false) { [weak self] _ in
            MainActor.assumeIsolated {
                guard let self, self.canvasWindow != nil, !self.singleWindowFlow.awaitingUnlockForPicker else { return }
                self.captureActiveHostThumbnail()
            }
        }
    }

    private func captureActiveHostThumbnail() {
        guard let controller, let hostID = model.activeHostID else { return }
        let store = savedHosts
        controller.captureThumbnail { jpeg in
            guard let jpeg else { return }
            store.saveThumbnail(jpeg, for: hostID)
        }
    }

    private var isSessionAcceptingSystemShortcuts: Bool {
        guard effectiveSendSystemShortcuts,
              controller != nil,
              NSApp.isActive,
              !menuTracking,
              let window = canvasWindow,
              window.isKeyWindow,
              window.attachedSheet == nil,
              let canvas = window.contentView as? CanvasView,
              window.firstResponder === canvas
        else { return false }
        return true
    }

    private func updateSystemShortcutCapture(promptIfNeeded: Bool = false, forceInactive: Bool = false) {
        permissions.refresh()
        guard effectiveSendSystemShortcuts else {
            if systemShortcutTap.isRunning {
                systemShortcutTap.stop()
                SessionLog.shared.write("system_shortcuts", "started=0")
            }
            return
        }
        if promptIfNeeded && !permissions.accessibility {
            permissions.requestAccessibility()
        }
        guard canvasWindow != nil, controller != nil else {
            if systemShortcutTap.isRunning {
                systemShortcutTap.stop()
                SessionLog.shared.write("system_shortcuts", "started=0")
            }
            return
        }
        let capturing = !forceInactive && isSessionAcceptingSystemShortcuts
        let a11y = ViewerPermissions.localAccessibility()
        if systemShortcutTap.isRunning {
            if !permissions.accessibility {
                // Permission was revoked while the session was open.
                systemShortcutTap.stop()
                SessionLog.shared.write("system_shortcuts", "started=0 revoked=1")
                return
            }
            systemShortcutTap.update(capturing: capturing, localAccessibility: a11y)
            if capturing { systemShortcutTap.checkHealth() }
        } else if permissions.accessibility {
            let started = systemShortcutTap.start(capturing: capturing, localAccessibility: a11y)
            SessionLog.shared.write("system_shortcuts", "started=\(started ? 1 : 0) ax=1")
        }
    }

    private func handleCapturedSystemKey(_ key: SystemShortcutTap.CapturedKey) {
        guard let controller, isSessionAcceptingSystemShortcuts else { return }
        if key.isKeyDown {
            for event in SystemShortcuts.reconcileModifiers(modifierFlags: key.modifierFlags, heldKeys: controller.held.keys) {
                controller.sendInput(kind: event.kind, x: event.x, y: event.y, a: event.a, b: event.b)
            }
        }
        let forwarded = Int(Int32(bitPattern: KeyModifiers.forwarded(key.modifierFlags)))
        controller.sendInput(kind: key.isKeyDown ? 5 : 6, x: Int(key.keyCode), y: 0, a: forwarded, b: 0)
        if !key.isKeyDown {
            // The tap delivers keyDown/keyUp on DispatchQueue.main.async while AppKit delivers
            // flagsChanged on its own event queue. Cross-check live HID modifier state right after
            // the shortcut key goes up (stamping systemUptime so an older queued AppKit
            // flagsChanged(down) cannot re-press a modifier that was already let go).
            controller.releaseStaleLiveModifiers(
                modifierFlags: GlassActCanvasView.currentHIDModifierFlags()
            )
        }
    }

    private func handleSystemShortcutTapInterruption(hadCapturedKeys: Bool) {
        guard let controller else { return }
        if hadCapturedKeys || !isSessionAcceptingSystemShortcuts {
            controller.releaseHeldInput()
        } else {
            controller.releaseStaleLiveModifiers(
                modifierFlags: GlassActCanvasView.currentHIDModifierFlags()
            )
        }
    }
}
