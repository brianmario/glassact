import AppKit
import GlassActTransport
import Sparkle

/// Updates through Sparkle (§13), shared by both apps.
///
/// Each app reads its own combined appcast (`SUFeedURL`) from the repo's
/// `appcast` branch (carrying the newest published stable release on the
/// default channel and, when newer, the newest published pre-release on the
/// `prerelease` channel), and installs only an update signed with the release
/// key (`SUPublicEDKey`) and code-signed by the same team. Sparkle asks the
/// person once whether to check automatically; **Check for Updates…** works
/// either way. A build without an update key (a fork, or before the key
/// exists) never checks.
///
/// Pre-release channel behavior (`UpdateChannel`):
/// - Opt-in (`Include Pre-release Updates`): follows `prerelease` across cycles.
/// - Running a pre-release (`-rc`) with the toggle off: follows `prerelease`
///   only until a newer stable release is out, then prefers that stable release
///   via `bestValidUpdate(in:for:)` and drops back to the stable channel.
///
/// `GLASSACT_UPDATE_FEED` overrides the feed, for trying an update from a
/// local server; an update still has to carry the release key's signature.
@MainActor
final class AppUpdater: NSObject, SPUUpdaterDelegate {
    nonisolated static let includePrereleasesKey = "glassact.updates.includePrereleases"

    nonisolated static var includePrereleases: Bool {
        get { UserDefaults.standard.bool(forKey: includePrereleasesKey) }
        set { UserDefaults.standard.set(newValue, forKey: includePrereleasesKey) }
    }

    nonisolated static var currentShortVersion: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? ""
    }

    nonisolated static var currentBuildVersion: String {
        Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? ""
    }

    nonisolated static var isRunningPrerelease: Bool {
        UpdateChannel.isPrerelease(shortVersion: currentShortVersion)
    }

    private let log: (String) -> Void
    private var controller: SPUStandardUpdaterController?

    init(log: @escaping (String) -> Void) {
        self.log = log
    }

    var isEnabled: Bool { controller != nil }

    func start() {
        let key = Bundle.main.object(forInfoDictionaryKey: "SUPublicEDKey") as? String ?? ""
        guard !key.isEmpty else {
            log("updates: off (this build has no update key)")
            return
        }
        controller = SPUStandardUpdaterController(startingUpdater: true, updaterDelegate: self,
                                                  userDriverDelegate: nil)
    }

    /// The Check for Updates… menu item's action.
    @objc func checkForUpdates(_ sender: Any?) {
        controller?.checkForUpdates(sender)
    }

    /// A menu item for both apps' menus, targeting this updater.
    func menuItem() -> NSMenuItem {
        let item = NSMenuItem(title: "Check for Updates…", action: #selector(checkForUpdates(_:)),
                              keyEquivalent: "")
        item.target = self
        return item
    }

    /// Host menu toggle for opting into release candidates.
    func prereleaseMenuItem() -> NSMenuItem {
        let item = NSMenuItem(title: "Include Pre-release Updates", action: #selector(toggleIncludePrereleases(_:)),
                              keyEquivalent: "")
        item.target = self
        item.state = Self.includePrereleases ? .on : .off
        if Self.isRunningPrerelease && !Self.includePrereleases {
            item.subtitle = "Following pre-releases until next full release"
        }
        item.toolTip = "Offer release candidates before full releases. Turn off anytime to return to regular "
            + "releases once the next full release is out."
        return item
    }

    @objc func toggleIncludePrereleases(_ sender: Any?) {
        let next = !Self.includePrereleases
        Self.includePrereleases = next
        log("updates: pre-release channel \(next ? "on" : "off")")
    }

    // MARK: - SPUUpdaterDelegate

    nonisolated func allowedChannels(for updater: SPUUpdater) -> Set<String> {
        UpdateChannel.allowedChannels(currentShortVersion: Self.currentShortVersion,
                                      includePrereleases: Self.includePrereleases)
    }

    nonisolated func bestValidUpdate(in appcast: SUAppcast, for updater: SPUUpdater) -> SUAppcastItem? {
        let candidates = appcast.items.map { item in
            UpdateChannel.Candidate(
                buildVersion: item.versionString,
                shortVersion: item.displayVersionString,
                channel: item.channel,
                isEligible: item.isMacOsUpdate
                    && !item.isDeltaUpdate
                    && item.minimumOperatingSystemVersionIsOK
                    && item.maximumOperatingSystemVersionIsOK
                    && item.arm64HardwareRequirementIsOK
                    && item.minimumUpdateVersionIsOK
            )
        }
        guard let index = UpdateChannel.preferredStableIndex(
            in: candidates,
            currentBuildVersion: Self.currentBuildVersion,
            currentShortVersion: Self.currentShortVersion,
            includePrereleases: Self.includePrereleases
        ) else {
            return nil
        }
        return appcast.items[index]
    }

    /// `GLASSACT_UPDATE_FEED`, for testing an update from a local server:
    /// Debug builds only. In a release, any process of this user could set
    /// it (`launchctl setenv`) and put its own release notes and links in
    /// the trusted update dialog, even though the archive still needs the
    /// release key's signature.
    nonisolated func feedURLString(for updater: SPUUpdater) -> String? {
        #if DEBUG
        ProcessInfo.processInfo.environment["GLASSACT_UPDATE_FEED"]
        #else
        nil
        #endif
    }

    /// Sparkle relaunches only when someone chose Install and Relaunch
    /// (automatic updates install when the app quits), so the choice goes
    /// ahead even with a viewer connected: often it's the viewer who chose,
    /// and holding it until they left made the button look dead. The
    /// Viewer reconnects once the Host is back.
    nonisolated func updaterWillRelaunchApplication(_ updater: SPUUpdater) {
        MainActor.assumeIsolated { log("updates: relaunching into the update") }
    }

    nonisolated func updater(_ updater: SPUUpdater, didAbortWithError error: any Error) {
        let message = error.localizedDescription
        MainActor.assumeIsolated { log("updates: \(message)") }
    }
}
