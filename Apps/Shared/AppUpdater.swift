import AppKit
import GlassActTransport
import Sparkle

/// Updates through Sparkle (§13), shared by both apps.
///
/// Stable updates (`.regular`) read GitHub's
/// `/releases/latest/download/<app>-appcast.xml` (`SUFeedURL`, `cache-control:
/// no-cache`, native to GitHub Immutable Releases). Pre-release modes
/// (`.prereleaseOnce` and `.prerelease`) read `GlassActPrereleaseFeedURL` on
/// the `appcast` branch, updated by `.github/workflows/appcast.yml` to carry
/// the newest published stable release on the default channel and, when newer,
/// the newest published pre-release on the `prerelease` channel without
/// mutating immutable release assets. Each app installs only an update signed
/// with the release key (`SUPublicEDKey`) and code-signed by the same team. Sparkle asks
/// the person once whether to check automatically; **Check for Updates…** works
/// either way. Silent background download/staging (`SUAllowsAutomaticUpdates =
/// NO`) is disabled so Sparkle never stages an older archive that hijacks manual
/// **Check for Updates…** (Sparkle #2469), and launching into a newly installed
/// build triggers one immediate background check in case a newer release is
/// already live. A build without an update key (a fork, or before the key
/// exists) never checks.
///
/// Pre-release channel behavior (`UpdateChannel.Preference`):
/// - `.regular` ("Off"): full releases only (even on an `-rc` build, waits for
///   the next full release).
/// - `.prereleaseOnce` ("Until Next Full Release"): follows `prerelease` until
///   a newer full release ships, prefers that full release via
///   `bestValidUpdate(in:for:)`, and returns to `.regular` once the full
///   release launches. Also the default when launching an `-rc` build with no
///   stored preference yet.
/// - `.prerelease` ("Always"): follows `prerelease` across release cycles.
///
/// `GLASSACT_UPDATE_FEED` overrides the feed, for trying an update from a
/// local server; an update still has to carry the release key's signature.
@MainActor
final class AppUpdater: NSObject, SPUUpdaterDelegate {
    nonisolated static let channelPreferenceKey = "glassact.updates.channel"
    nonisolated static let armedBuildKey = "glassact.updates.prereleaseOnceArmedBuild"
    nonisolated static let lastLaunchedBuildKey = "glassact.updates.lastLaunchedBuild"
    /// Legacy boolean key from early `26.12.1-rc` builds; migrated on read.
    nonisolated static let legacyIncludePrereleasesKey = "glassact.updates.includePrereleases"

    nonisolated static var preference: UpdateChannel.Preference {
        get {
            let defaults = UserDefaults.standard
            let stored = defaults.string(forKey: channelPreferenceKey)
                .flatMap(UpdateChannel.Preference.init(rawValue:))
            let legacyOptIn = defaults.bool(forKey: legacyIncludePrereleasesKey)
            let armedBuild = defaults.string(forKey: armedBuildKey)
            return UpdateChannel.resolvedPreference(
                stored: stored,
                legacyIncludePrereleases: legacyOptIn,
                armedBuildVersion: armedBuild,
                currentShortVersion: currentShortVersion,
                currentBuildVersion: currentBuildVersion
            )
        }
        set {
            let defaults = UserDefaults.standard
            defaults.set(newValue.rawValue, forKey: channelPreferenceKey)
            if newValue == .prereleaseOnce {
                defaults.set(currentBuildVersion, forKey: armedBuildKey)
            } else {
                defaults.removeObject(forKey: armedBuildKey)
            }
            defaults.removeObject(forKey: legacyIncludePrereleasesKey)
        }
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

    nonisolated static var prereleaseFeedURL: String? {
        Bundle.main.object(forInfoDictionaryKey: "GlassActPrereleaseFeedURL") as? String
    }

    private let log: (String) -> Void
    private var controller: SPUStandardUpdaterController?

    init(log: @escaping (String) -> Void) {
        self.log = log
    }

    var isEnabled: Bool { controller != nil }

    func start() {
        reconcileGraduatedPreference()
        let defaults = UserDefaults.standard
        let previousBuild = defaults.string(forKey: Self.lastLaunchedBuildKey)
        let currentBuild = Self.currentBuildVersion
        let isReleaseBuild = !currentBuild.isEmpty && currentBuild != "1"
        if isReleaseBuild {
            defaults.set(currentBuild, forKey: Self.lastLaunchedBuildKey)
        }
        let key = Bundle.main.object(forInfoDictionaryKey: "SUPublicEDKey") as? String ?? ""
        guard !key.isEmpty else {
            log("updates: off (this build has no update key)")
            return
        }
        let started = SPUStandardUpdaterController(startingUpdater: true, updaterDelegate: self,
                                                   userDriverDelegate: nil)
        controller = started
        if isReleaseBuild, UpdateChannel.shouldCheckOnLaunchAfterUpdate(
            currentBuildVersion: currentBuild,
            lastLaunchedBuildVersion: previousBuild
        ), started.updater.automaticallyChecksForUpdates {
            log("updates: checking after update (\(previousBuild ?? "") → \(currentBuild))")
            started.updater.checkForUpdatesInBackground()
        }
    }

    /// Persists the automatic return to `.regular` once an explicit
    /// `.prereleaseOnce` selection has graduated onto a newer full release.
    private func reconcileGraduatedPreference() {
        let defaults = UserDefaults.standard
        guard defaults.string(forKey: Self.channelPreferenceKey)
            == UpdateChannel.Preference.prereleaseOnce.rawValue else { return }
        if UpdateChannel.hasGraduatedPrereleaseOnce(
            currentShortVersion: Self.currentShortVersion,
            currentBuildVersion: Self.currentBuildVersion,
            armedBuildVersion: defaults.string(forKey: Self.armedBuildKey)
        ) {
            defaults.set(UpdateChannel.Preference.regular.rawValue, forKey: Self.channelPreferenceKey)
            defaults.removeObject(forKey: Self.armedBuildKey)
        }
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

    /// Host menu submenu for choosing how pre-release updates are offered.
    func prereleaseMenuItem() -> NSMenuItem {
        let current = Self.preference
        let summary: String = switch current {
        case .regular: "Off"
        case .prereleaseOnce: "Until next full release"
        case .prerelease: "Always"
        }
        let holder = NSMenuItem(title: "Pre-release Updates", action: nil, keyEquivalent: "")
        holder.subtitle = summary
        let sub = NSMenu()
        let choices: [(UpdateChannel.Preference, String, String)] = [
            (.regular, "Off",
             Self.isRunningPrerelease
                ? "Stay on this pre-release until the next full release"
                : "Full releases only"),
            (.prereleaseOnce, "Until Next Full Release",
             "Follow release candidates, then switch back to Off"),
            (.prerelease, "Always",
             "Offer release candidates before every full release"),
        ]
        for (value, title, explanation) in choices {
            let choice = NSMenuItem(title: title, action: #selector(setPrereleasePreference(_:)), keyEquivalent: "")
            choice.target = self
            choice.representedObject = value.rawValue
            choice.state = current == value ? .on : .off
            choice.subtitle = explanation
            sub.addItem(choice)
        }
        holder.submenu = sub
        return holder
    }

    @objc func setPrereleasePreference(_ sender: NSMenuItem) {
        guard let raw = sender.representedObject as? String,
              let next = UpdateChannel.Preference(rawValue: raw) else { return }
        Self.preference = next
        log("updates: pre-release mode \(next.rawValue)")
    }

    // MARK: - SPUUpdaterDelegate

    nonisolated func allowedChannels(for updater: SPUUpdater) -> Set<String> {
        UpdateChannel.allowedChannels(for: Self.preference)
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
            preference: Self.preference
        ) else {
            return nil
        }
        return appcast.items[index]
    }

    nonisolated func updater(_ updater: SPUUpdater, didFinishLoading appcast: SUAppcast) {
        let items = appcast.items.map { item in
            "\(item.displayVersionString) (\(item.versionString), \(item.channel ?? "default"))"
        }.joined(separator: ", ")
        let mode = Self.preference.rawValue
        MainActor.assumeIsolated { log("updates: feed [\(items)] mode=\(mode)") }
    }

    /// Selects the Sparkle feed URL for the current channel preference:
    /// - `.regular`: `nil` → `SUFeedURL` (`/releases/latest/download/`, zero-cache
    ///   and compatible with GitHub Immutable Releases).
    /// - `.prereleaseOnce` / `.prerelease`: `GlassActPrereleaseFeedURL` on the
    ///   `appcast` branch (combined stable + prerelease feed).
    ///
    /// `GLASSACT_UPDATE_FEED` overrides the feed in Debug builds only. In a
    /// release, any process of this user could set it (`launchctl setenv`) and
    /// put its own release notes and links in the trusted update dialog, even
    /// though the archive still needs the release key's signature.
    nonisolated func feedURLString(for updater: SPUUpdater) -> String? {
        #if DEBUG
        if let override = ProcessInfo.processInfo.environment["GLASSACT_UPDATE_FEED"] {
            return override
        }
        #endif
        return UpdateChannel.feedURLString(
            for: Self.preference,
            prereleaseFeedURL: Self.prereleaseFeedURL
        )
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
