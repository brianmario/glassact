import AppKit
import GlassActShare
import GlassActTransport
import ScreenCaptureKit
import SwiftUI
import os

/// Menu-bar host app (§9): auto-share the main display, listen, show the cert
/// fingerprint. Thin by design — all engine/wire logic lives in the package.
///
/// The host auto-captures the main display on launch (SCShareableContent) —
/// single-window mode already requires Screen Recording, so there's no reason
/// to make the user pick a display first. "Choose Display…" (SCContentSharing-
/// Picker) is the manual override for choosing a non-main display; there is
/// no multi-monitor selection yet.
///
/// The menu is for a glance: is this Mac shareable right now, anything
/// blocking it, how a viewer finds it, and stopping whoever is connected.
/// Everything else is in the settings window (`HostSettingsView`).
@main
@MainActor
final class HostAppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate, NSWindowDelegate {
    /// Status paper trail. stdout only exists under Xcode/terminal; os_log
    /// makes `log show --predicate 'subsystem == "app.glassact.host"'` work for
    /// Finder-launched instances too.
    nonisolated static let log = Logger(subsystem: "app.glassact.host", category: "status")

    /// UTC wall clock with ms, the viewer session log's format — so a host
    /// log line can be matched to the viewer's `wall=` by eye or script.
    nonisolated(unsafe) static let wallFormatter: ISO8601DateFormatter = {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f
    }()
    nonisolated static func stamp() -> String { wallFormatter.string(from: Date()) }

    static func main() {
        if HostSettingsGallery.runIfAsked() { return }
        setvbuf(stdout, nil, _IOLBF, 0) // stream prints when stdout is a pipe
        print("\(stamp()) glassact-host: build \(BuildInfo.stamp)")
        log.notice("build \(BuildInfo.stamp, privacy: .public)")
        let app = NSApplication.shared
        let delegate = HostAppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.accessory)
        app.run()
    }

    private var statusItem: NSStatusItem!
    private let controller = HostController()
    private let advertiser = NearbyAdvertiser()
    private let header = StatusHeaderView()
    private let permissions = HostPermissions()
    private var setupWindow: NSWindow?
    private lazy var settings = HostSettingsWindow(
        model: HostSettingsModel(controller: controller, permissions: permissions))
    /// Last check's answer — a true → false edge means something got
    /// turned off while running, which reopens setup.
    private var requiredWereGranted = false
    private static let setupDoneKey = "glassact.host.setupDone"
    private var identityError: String?
    /// MetricKit crash and hang reports, and the notice after one (§13).
    private var crashReporter: CrashReporter!
    /// Sparkle updates (§13). An update waits while a viewer is connected.
    private var updater: AppUpdater!
    private var crashNoticeWindow: NSWindow?
    private var permissionTimer: Timer?
    private var uninstallWindow: NSWindow?
    private var uninstallHosting: NSHostingController<UninstallView>?
    private var uninstallRefitPending = false
    private var isUninstalling = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        let menu = NSMenu()
        menu.delegate = self
        menu.autoenablesItems = false
        statusItem.menu = menu
        controller.onStatus = { [weak self] text in
            print("\(Self.stamp()) glassact-host: \(text)") // paper trail in the Xcode console
            Self.log.notice("\(text, privacy: .public)")
            DispatchQueue.main.async { self?.settings.model.latestEvent = text }
        }
        controller.recoverInterruptedTraces()
        controller.recoverInterruptedAudioOutput()
        controller.onPhase = { [weak self] _ in
            MainActor.assumeIsolated {
                self?.phaseChanged()
            }
        }
        controller.onPermissionProblem = { [weak self] in
            MainActor.assumeIsolated { self?.showSetup(recheck: true) }
        }
        controller.agentAccess.onChange = { [weak self] in
            MainActor.assumeIsolated {
                self?.controller.agentPolicyChanged()
                self?.phaseChanged()
            }
        }
        crashReporter = CrashReporter(appName: "Glass Act Host", prefix: "host") { [weak self] text in
            self?.controller.onStatus(text)
        }
        crashReporter.onNotice = { [weak self] notice in self?.crashNoticeChanged(notice) }
        crashReporter.start()
        updater = AppUpdater { [weak self] text in self?.controller.onStatus(text) }
        updater.start()
        connectSettings()
        permissions.startLocalNetworkCheck()
        requiredWereGranted = permissions.requiredGranted
        // Cheap no-prompt checks; catches a permission switched off in
        // System Settings while the Host runs, instead of failing quietly.
        permissionTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.checkPermissions() }
        }
        if let error = OpenAtLogin.applyDefault() { controller.onStatus(error) }
        if !UserDefaults.standard.bool(forKey: Self.setupDoneKey) || !permissions.requiredGranted {
            showSetup(recheck: UserDefaults.standard.bool(forKey: Self.setupDoneKey))
        }
        do {
            try controller.loadIdentity()
            // Listening from launch; the screen is captured only while a viewer is connected.
            controller.startListening()
        } catch {
            identityError = error.localizedDescription
            settings.model.identityError = identityError
            settings.model.latestEvent = "identity error: \(error)"
        }
        phaseChanged()
    }

    private func connectSettings() {
        let model = settings.model
        model.updater = updater
        model.onVisibleNearbyChanged = { [weak self] in self?.phaseChanged() }
        model.onShowCrashNotice = { [weak self] in self?.showCrashNotice() }
        model.onShowCrashReports = { [weak self] in self?.crashReporter.revealReports() }
        model.onUninstall = { [weak self] in self?.showUninstall() }
        controller.onApprovalsChanged = { [weak self] in
            MainActor.assumeIsolated { self?.settings.refresh() }
        }
        NSApp.mainMenu = HostSettingsWindow.mainMenu(target: self, settings: #selector(showSettings))
    }

    /// Opening the app again while it runs: there's no Dock icon and the menu
    /// bar may have no room for ours, so this has to lead somewhere.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        if setupWindow == nil { settings.show() } else { showSetup(recheck: false) }
        return false
    }

    @objc private func showSettings() { settings.show() }

    func applicationWillTerminate(_ notification: Notification) {
        if isUninstalling { return }
        advertiser.stop()
        controller.stop() // restores a switched display mode (RESIZE)
    }

    // MARK: - Permissions / setup

    private func checkPermissions() {
        controller.checkCaptureHealth()
        _ = controller.agentAccess.scope() // expires the agent time limit on time, not on the next input
        permissions.refresh()
        let capturing = controller.phase == .listening || controller.phase == .viewerConnected
        if capturing {
            permissions.captureNeedsRelaunch = false
        } else if permissions.screenRecording && controller.phase == .needsScreenRecording {
            permissions.captureNeedsRelaunch = true // granted, but only a fresh launch can use it
        }
        let granted = permissions.requiredGranted
        if requiredWereGranted && !granted { showSetup(recheck: true) }
        requiredWereGranted = granted
        refitHandSizedWindows()
        settings.refresh()
    }

    /// Below macOS 27, from the one-second check: the setup and crash-notice
    /// windows follow rows that grew or shrank, as SwiftUI does on 27
    /// (`HostedWindowSizing`).
    private func refitHandSizedWindows() {
        guard !HostedWindowSizing.swiftUISizesWindows else { return }
        if let window = setupWindow, let hosting = window.contentViewController as? NSHostingController<SetupView> {
            HostedWindowSizing.fit(window, hosting)
        }
        if let window = crashNoticeWindow, let hosting = window.contentViewController as? NSHostingController<AnyView> {
            HostedWindowSizing.fit(window, hosting)
        }
    }

    private func showSetup(recheck: Bool) {
        if let setupWindow {
            setupWindow.makeKeyAndOrderFront(nil)
            NSApp.activate()
            return
        }
        let view = SetupView(permissions: permissions, isRecheck: recheck) { [weak self] in self?.finishSetup() }
        let hosting = NSHostingController(rootView: view)
        hosting.sizingOptions = HostedWindowSizing.sizingOptions
        let window = NSWindow(contentViewController: hosting)
        window.styleMask = [.titled, .closable, .fullSizeContentView]
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.title = "Glass Act Host Setup"
        window.isMovableByWindowBackground = true
        window.isReleasedWhenClosed = false
        window.delegate = self
        HostedWindowSizing.fitInitial(window, hosting)
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate()
        setupWindow = window
    }

    private func finishSetup() {
        setupWindow?.close() // windowWillClose records completion
    }

    func windowWillClose(_ notification: Notification) {
        if let window = notification.object as? NSWindow, window === uninstallWindow {
            uninstallWindow = nil
            uninstallHosting = nil
            if isUninstalling { NSApp.terminate(nil) }
            return
        }
        if let window = notification.object as? NSWindow, window === crashNoticeWindow {
            crashNoticeWindow = nil // closed unanswered: the menu keeps it, and so does the next launch
            return
        }
        guard let window = notification.object as? NSWindow, window === setupWindow else { return }
        if !isUninstalling && permissions.requiredGranted { UserDefaults.standard.set(true, forKey: Self.setupDoneKey) }
        setupWindow = nil
    }

    // MARK: - Crash notice

    /// A small window of its own, in front but without taking focus from
    /// whatever the person is doing; closing it leaves the report waiting
    /// (the menu's first rows offer it until it's answered).
    private func crashNoticeChanged(_ notice: CrashNotice?) {
        settings.model.crashNoticeTitle = notice?.title
        guard let notice else {
            crashNoticeWindow?.close()
            return
        }
        let view = CrashNoticeContent(notice: notice,
                                      onReport: { [weak self] in self?.crashReporter.report() },
                                      onDismiss: { [weak self] in self?.crashReporter.dismiss() })
            .padding(.horizontal, 20)
            .padding(.top, 30) // under the transparent title bar
            .padding(.bottom, 18)
            .frame(width: 400)
            .fixedSize(horizontal: false, vertical: true)
        if let window = crashNoticeWindow, let hosting = window.contentViewController as? NSHostingController<AnyView> {
            hosting.rootView = AnyView(view)
            HostedWindowSizing.fit(window, hosting)
            return
        }
        let hosting = NSHostingController(rootView: AnyView(view))
        hosting.sizingOptions = HostedWindowSizing.sizingOptions
        let window = NSWindow(contentViewController: hosting)
        window.styleMask = [.titled, .closable, .fullSizeContentView]
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.title = "Glass Act Host"
        window.isMovableByWindowBackground = true
        window.isReleasedWhenClosed = false
        window.delegate = self
        HostedWindowSizing.fitInitial(window, hosting)
        window.center()
        window.orderFrontRegardless()
        crashNoticeWindow = window
    }

    @objc private func showCrashNotice() {
        if crashNoticeWindow == nil { crashNoticeChanged(crashReporter.notice) }
        crashNoticeWindow?.makeKeyAndOrderFront(nil)
        NSApp.activate()
    }

    @objc private func showSetupFromMenu() {
        showSetup(recheck: false)
    }

    // MARK: - State → icon, header, Bonjour

    private func phaseChanged() {
        updateStatusIcon()
        updateAdvertising()
        refreshHeader() // live, if the menu is open
        settings.refresh()
    }

    private func updateStatusIcon() {
        guard let button = statusItem.button else { return }
        let (symbol, description): (String, String)
        switch (identityError != nil, controller.phase) {
        case (true, _):
            (symbol, description) = ("rectangle.on.rectangle.slash", "Glass Act Host can’t start")
        case (_, .viewerConnected) where controller.agentAccess.snapshot.agentActive:
            (symbol, description) = ("cursorarrow.rays", "Glass Act Host — an agent is using this Mac")
        case (_, .viewerConnected):
            (symbol, description) = ("rectangle.fill.on.rectangle.fill", "Glass Act Host — sharing this screen")
        case (_, .needsScreenRecording):
            (symbol, description) = ("rectangle.on.rectangle.slash", "Glass Act Host needs Screen Recording")
        case (_, .stopped):
            (symbol, description) = ("rectangle.on.rectangle.slash", "Glass Act Host — sharing is off")
        case (_, .starting), (_, .listening):
            (symbol, description) = ("rectangle.on.rectangle", "Glass Act Host — ready; not capturing until a viewer connects")
        }
        let image = NSImage(systemSymbolName: symbol, accessibilityDescription: description)
        image?.isTemplate = true
        button.image = image
        button.appearsDisabled = controller.phase == .stopped || controller.phase == .starting
        button.toolTip = description
    }

    /// Announce only while a viewer could actually connect.
    private func updateAdvertising() {
        let reachable = controller.phase == .listening || controller.phase == .viewerConnected
        if HostPresence.visibleNearby && reachable {
            advertiser.start(port: HostController.controlPort)
        } else {
            advertiser.stop()
        }
    }

    private func refreshHeader() {
        let status = HostStatus.current(controller, identityError: identityError)
        header.update(symbol: status.symbol, tint: status.tint, title: status.title, subtitle: status.subtitle)
    }

    // MARK: - Menu

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        refreshHeader()
        let headerItem = NSMenuItem()
        headerItem.view = header
        menu.addItem(headerItem)
        menu.addItem(.separator())

        if let notice = crashReporter.notice {
            let hang = notice.summary.kind == .hang
            menu.addItem(item(hang ? "Report Last Hang…" : "Report Last Crash…", symbol: "exclamationmark.bubble",
                              tint: .systemOrange, action: #selector(showCrashNotice), subtitle: notice.title))
            menu.addItem(.separator())
        }

        // Anything blocking sharing comes first, with the way to fix it.
        permissions.refresh()
        if !permissions.requiredGranted || controller.phase == .needsScreenRecording {
            menu.addItem(item("Finish Setting Up…", symbol: "exclamationmark.triangle.fill",
                              tint: .systemOrange, action: #selector(showSetupFromMenu),
                              subtitle: permissions.missingSummary ?? "Restart Glass Act Host to start recording"))
            menu.addItem(.separator())
        }

        let agent = controller.agentAccess.snapshot
        if agent.agentActive && !agent.viewOnly {
            if agent.paused {
                menu.addItem(item("Resume Agent", symbol: "play.circle", action: #selector(resumeAgent),
                                  subtitle: "Let the agent use the mouse and keyboard again"))
            } else {
                menu.addItem(item("Pause Agent", symbol: "pause.circle", action: #selector(pauseAgent),
                                  subtitle: "It keeps watching; its input waits until you resume"))
            }
            menu.addItem(.separator())
        }

        if controller.hasViewer {
            menu.addItem(item("Disconnect Viewer", symbol: "xmark.circle", action: #selector(disconnectViewer),
                              subtitle: "Ends the session; the viewer can connect again"))
        }
        // A trace keeps capture running on its own, so it can always be stopped from here.
        if controller.isRecording {
            menu.addItem(item("Stop Recording Trace", symbol: "stop.circle.fill", tint: .systemRed,
                              action: #selector(stopRecording)))
        }
        if identityError == nil {
            menu.addItem(item("Copy Address", symbol: "doc.on.doc", action: #selector(copyAddress),
                              subtitle: HostPresence.localAddress))
        }
        menu.addItem(.separator())
        let settingsItem = item("Settings…", symbol: "gearshape", action: #selector(showSettings))
        settingsItem.keyEquivalent = ","
        menu.addItem(settingsItem)
        let quit = NSMenuItem(title: "Quit Glass Act Host", action: #selector(NSApplication.terminate(_:)),
                              keyEquivalent: "q")
        menu.addItem(quit)
    }

    private func item(_ title: String, symbol: String?, tint: NSColor? = nil, action: Selector?,
                      subtitle: String? = nil) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: "")
        item.target = self
        if let symbol {
            var image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
            if let tint {
                image = image?.withSymbolConfiguration(.init(paletteColors: [tint]))
            }
            item.image = image
        }
        item.subtitle = subtitle
        return item
    }

    // MARK: - Actions

    @objc private func disconnectViewer() {
        controller.disconnectViewer()
        phaseChanged()
    }

    @objc private func stopRecording() {
        if controller.isRecording { controller.toggleRecording() }
    }

    @objc private func pauseAgent() {
        controller.pauseAgent()
    }

    @objc private func resumeAgent() {
        controller.resumeAgent()
    }

    @objc private func copyAddress() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(HostPresence.localAddress, forType: .string)
    }

    @objc private func showUninstall() {
        if let uninstallWindow {
            uninstallWindow.makeKeyAndOrderFront(nil)
            NSApp.activate()
            return
        }
        permissions.refresh()
        let privacyAnchor: String? = if permissions.screenRecording {
            "Privacy_ScreenCapture"
        } else if permissions.accessibility {
            "Privacy_Accessibility"
        } else {
            nil
        }
        var uninstallItems: [UninstallConfig.Item] = [
            .init(symbol: "key.fill", tint: .orange, title: "Keychain Identity",
                  detail: "This Mac’s host key in the keychain. If you reinstall later, viewers will see a new key."),
            .init(symbol: "folder.fill", tint: .blue, title: "Host Data & Logs",
                  detail: "Approved viewers, agent activity log, recorded traces, uploaded viewer logs, and crash reports. Your glassact CLI files are kept."),
            .init(symbol: "gearshape.fill", tint: .gray, title: "Preferences & Login Item",
                  detail: "Glass Act Host settings and its Open at Login entry."),
        ]
        if controller.virtualAudioDriverStatus().isInstalledOnDisk {
            uninstallItems.append(
                .init(symbol: "speaker.wave.3.fill", tint: .purple, title: "Surround Audio Driver",
                      detail: "Removes /Library/Audio/Plug-Ins/HAL/GlassActAudio.driver and reloads macOS audio (prompts for admin permission).")
            )
        }
        uninstallItems.append(
            .init(symbol: "trash.fill", tint: .red, title: "Glass Act Host.app",
                  detail: "Moved to the Trash.")
        )
        let config = UninstallConfig(
            appName: "Glass Act Host",
            subtitle: "Removes Glass Act Host’s key, data, preferences, and login item, and moves the app to the Trash.",
            activeSessionWarning: controller.hasViewer
                ? "A viewer is currently connected and will be disconnected."
                : nil,
            items: uninstallItems,
            privacyDetail: "macOS doesn’t let apps remove their own privacy permissions. Remove Glass Act Host from "
                + "\(HostPermissions.PaneName.screenRecording) and \(UninstallConfig.deviceControlPaneName) in System Settings.",
            privacyActions: [
                .init(title: "Screen Recording…", anchor: "Privacy_ScreenCapture"),
                .init(title: "Device Control…", anchor: "Privacy_Accessibility"),
            ],
            defaultOpenPrivacy: permissions.screenRecording || permissions.accessibility,
            defaultPrivacyAnchor: privacyAnchor,
            fallbackTitle: "Glass Act Host Data Removed",
            fallbackDetail: "All Host data, preferences, and keys were removed, but macOS couldn’t move the app "
                + "to the Trash automatically. Drag Glass Act Host from Finder to the Trash, then quit."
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
        window.title = "Uninstall Glass Act Host"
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
        permissionTimer?.invalidate()
        permissionTimer = nil
        advertiser.stop()
        controller.stopAndDrainForUninstall()
        crashReporter.stop()
        setupWindow?.close()
        settings.close()
        crashNoticeWindow?.close()

        let removeDriver = controller.virtualAudioDriverStatus().isInstalledOnDisk
        let bundleURL = Bundle.main.bundleURL
        let finishRecycle: @MainActor () -> Void = {
            Uninstaller.removeKeychainIdentity(name: "identity")
            _ = Uninstaller.removeHostData()
            OpenAtLogin.unregisterIfNeeded()
            Uninstaller.removePreferences()

            NSWorkspace.shared.recycle([bundleURL]) { _, error in
                Task { @MainActor in
                    if openPrivacy {
                        UninstallView.openPrivacyPane(privacyAnchor)
                    }
                    if error == nil {
                        finish(true)
                        NSApp.terminate(nil)
                    } else {
                        NSWorkspace.shared.activateFileViewerSelecting([bundleURL])
                        finish(false)
                    }
                }
            }
        }
        if removeDriver {
            DispatchQueue.global(qos: .userInitiated).async {
                _ = VirtualAudioDriverInstaller.uninstall(hostBundleURL: bundleURL)
                DispatchQueue.main.async {
                    MainActor.assumeIsolated { finishRecycle() }
                }
            }
        } else {
            finishRecycle()
        }
    }
}

/// The menu's first row: what the Host is doing. It updates in place while
/// the menu is open.
final class StatusHeaderView: NSView {
    private let badge = NSView()
    private let glyph = NSImageView()
    private let titleLabel = NSTextField(labelWithString: "")
    private let subtitleLabel = NSTextField(labelWithString: "")

    init() {
        super.init(frame: NSRect(x: 0, y: 0, width: 300, height: 62))
        badge.wantsLayer = true
        badge.layer?.cornerRadius = 15
        glyph.symbolConfiguration = .init(pointSize: 13, weight: .semibold)
        glyph.contentTintColor = .white
        titleLabel.font = .systemFont(ofSize: NSFont.systemFontSize, weight: .semibold)
        subtitleLabel.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        subtitleLabel.textColor = .secondaryLabelColor
        subtitleLabel.lineBreakMode = .byWordWrapping
        subtitleLabel.maximumNumberOfLines = 2
        subtitleLabel.preferredMaxLayoutWidth = 230
        for v in [badge, glyph, titleLabel, subtitleLabel] as [NSView] {
            v.translatesAutoresizingMaskIntoConstraints = false
        }
        addSubview(badge)
        badge.addSubview(glyph)
        addSubview(titleLabel)
        addSubview(subtitleLabel)
        NSLayoutConstraint.activate([
            badge.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 14),
            badge.centerYAnchor.constraint(equalTo: centerYAnchor),
            badge.widthAnchor.constraint(equalToConstant: 30),
            badge.heightAnchor.constraint(equalToConstant: 30),
            glyph.centerXAnchor.constraint(equalTo: badge.centerXAnchor),
            glyph.centerYAnchor.constraint(equalTo: badge.centerYAnchor),
            titleLabel.leadingAnchor.constraint(equalTo: badge.trailingAnchor, constant: 10),
            titleLabel.trailingAnchor.constraint(lessThanOrEqualTo: trailingAnchor, constant: -14),
            titleLabel.topAnchor.constraint(equalTo: topAnchor, constant: 10),
            subtitleLabel.leadingAnchor.constraint(equalTo: titleLabel.leadingAnchor),
            subtitleLabel.widthAnchor.constraint(equalToConstant: 230),
            subtitleLabel.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 1),
        ])
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

    func update(symbol: String, tint: NSColor, title: String, subtitle: String) {
        badge.layer?.backgroundColor = tint.cgColor
        glyph.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
        titleLabel.stringValue = title
        subtitleLabel.stringValue = subtitle
        subtitleLabel.toolTip = subtitle
        setAccessibilityElement(true)
        setAccessibilityRole(.staticText)
        setAccessibilityLabel("\(title). \(subtitle)")
    }

    override func viewDidChangeEffectiveAppearance() {
        super.viewDidChangeEffectiveAppearance()
        needsDisplay = true
    }
}
