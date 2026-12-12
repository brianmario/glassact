import Foundation

/// Sparkle update channel selection and pre-release graduation policy (DESIGN §13, RELEASING.md).
///
/// Three explicit modes (`Preference`), so what the UI shows always matches what Sparkle does:
/// - **`.regular` ("Off"):** default (stable) channel only. Even if currently running an `-rc`
///   build, waits for the next full release instead of offering further release candidates.
/// - **`.prereleaseOnce` ("Until Next Full Release"):** follows `prerelease` so `rc1` updates to
///   `rc2` (or a regular build tries the upcoming release's RCs), prefers the newest eligible full
///   release as soon as one ships (even if a newer RC for a later cycle is already in the feed),
///   and returns to `.regular` once a newer full release launches. This is also the default when
///   running an `-rc` build and the user has not chosen a preference yet.
/// - **`.prerelease` ("Always"):** follows `prerelease` across release cycles
///   (`26.12.0 → 26.12.1-rc1 → 26.12.1-rc2 → 26.12.1 → 26.12.2-rc1`).
public enum UpdateChannel {
    /// Sparkle `<sparkle:channel>` value for release candidates.
    public static let prereleaseName = "prerelease"

    /// User-visible pre-release update preference. Raw values are persisted in `UserDefaults`.
    public enum Preference: String, CaseIterable, Equatable, Hashable, Sendable {
        /// Full releases only.
        case regular
        /// Follow pre-releases until the next full release installs, then return to `.regular`.
        case prereleaseOnce
        /// Follow pre-releases across release cycles.
        case prerelease
    }

    /// Value mirror of `SUAppcastItem` fields needed for channel selection (unit-testable).
    public struct Candidate: Equatable, Sendable {
        public let buildVersion: String
        public let shortVersion: String
        public let channel: String?
        public let isEligible: Bool

        public init(buildVersion: String, shortVersion: String, channel: String?, isEligible: Bool = true) {
            self.buildVersion = buildVersion
            self.shortVersion = shortVersion
            self.channel = channel
            self.isEligible = isEligible
        }
    }

    /// True when `shortVersion` carries a pre-release suffix (`YY.M.N-rcK`).
    public static func isPrerelease(shortVersion: String) -> Bool {
        shortVersion.contains("-")
    }

    /// True when an explicit `.prereleaseOnce` choice has graduated because a newer full
    /// release is now running.
    ///
    /// When `armedBuildVersion` was recorded on a full release (e.g. a user on `26.12.0` chose
    /// `.prereleaseOnce` to test `26.12.1-rc1`), staying on `26.12.0` has not graduated yet;
    /// launching a newer full release (`26.12.1`) has graduated.
    public static func hasGraduatedPrereleaseOnce(
        currentShortVersion: String,
        currentBuildVersion: String,
        armedBuildVersion: String?
    ) -> Bool {
        guard !isPrerelease(shortVersion: currentShortVersion) else { return false }
        guard let armedBuildVersion, !armedBuildVersion.isEmpty else { return true }
        return isNewer(currentBuildVersion, than: armedBuildVersion)
    }

    /// Resolves the effective preference from persisted settings and the running build.
    ///
    /// - Explicit `.regular` or `.prerelease` is always honored verbatim.
    /// - Explicit `.prereleaseOnce` resolves to `.regular` once `hasGraduatedPrereleaseOnce` is true.
    /// - When unset (`stored == nil`):
    ///   - Migrates legacy `legacyIncludePrereleases == true` to `.prerelease`.
    ///   - Otherwise defaults to `.prereleaseOnce` when running a pre-release build (`-rc`),
    ///     or `.regular` when running a full release.
    public static func resolvedPreference(
        stored: Preference?,
        legacyIncludePrereleases: Bool = false,
        armedBuildVersion: String? = nil,
        currentShortVersion: String,
        currentBuildVersion: String
    ) -> Preference {
        if let stored {
            switch stored {
            case .regular, .prerelease:
                return stored
            case .prereleaseOnce:
                return hasGraduatedPrereleaseOnce(
                    currentShortVersion: currentShortVersion,
                    currentBuildVersion: currentBuildVersion,
                    armedBuildVersion: armedBuildVersion
                ) ? .regular : .prereleaseOnce
            }
        }
        if legacyIncludePrereleases {
            return .prerelease
        }
        return isPrerelease(shortVersion: currentShortVersion) ? .prereleaseOnce : .regular
    }

    /// Sparkle channels to return from `allowedChannels(for:)`.
    /// Sparkle always includes the default (stable) channel implicitly.
    public static func allowedChannels(for preference: Preference) -> Set<String> {
        switch preference {
        case .regular: []
        case .prereleaseOnce, .prerelease: [prereleaseName]
        }
    }

    /// Feed URL override for Sparkle's `feedURLString(for:)`.
    ///
    /// - `.regular` returns `nil`, keeping Sparkle on `SUFeedURL`
    ///   (`/releases/latest/download/<app>-appcast.xml`, zero CDN cache and native
    ///   to GitHub Immutable Releases).
    /// - `.prereleaseOnce` and `.prerelease` return `prereleaseFeedURL`
    ///   (`raw.githubusercontent.com/.../appcast/<app>-appcast.xml`), which
    ///   `.github/workflows/appcast.yml` keeps updated with both the newest stable
    ///   and newest pre-release items without mutating immutable release assets.
    public static func feedURLString(
        for preference: Preference,
        prereleaseFeedURL: String?
    ) -> String? {
        switch preference {
        case .regular:
            return nil
        case .prereleaseOnce, .prerelease:
            guard let url = prereleaseFeedURL, !url.isEmpty else { return nil }
            return url
        }
    }

    /// Returns the index in `candidates` of the newest eligible stable release to
    /// prefer over Sparkle's default selection, or `nil` to let Sparkle pick natively.
    ///
    /// Only intervenes in `.prereleaseOnce` mode when a newer eligible stable release
    /// (`channel == nil`) is available: returns the newest such stable candidate so the app
    /// graduates back to the stable channel instead of jumping onto a pre-release for a later
    /// release cycle.
    public static func preferredStableIndex(
        in candidates: [Candidate],
        currentBuildVersion: String,
        preference: Preference
    ) -> Int? {
        guard preference == .prereleaseOnce else { return nil }
        var bestIndex: Int?
        for (index, candidate) in candidates.enumerated() {
            guard candidate.isEligible, candidate.channel == nil else { continue }
            guard isNewer(candidate.buildVersion, than: currentBuildVersion) else { continue }
            if let existing = bestIndex {
                if isNewer(candidate.buildVersion, than: candidates[existing].buildVersion) {
                    bestIndex = index
                }
            } else {
                bestIndex = index
            }
        }
        return bestIndex
    }

    /// True when the app just launched into a newer build than the previous launch,
    /// so Sparkle should run a fresh background check immediately on startup in case
    /// another release already shipped ahead of the update just installed.
    public static func shouldCheckOnLaunchAfterUpdate(
        currentBuildVersion: String,
        lastLaunchedBuildVersion: String?
    ) -> Bool {
        guard !currentBuildVersion.isEmpty,
              let previous = lastLaunchedBuildVersion, !previous.isEmpty else { return false }
        return isNewer(currentBuildVersion, than: previous)
    }

    /// Numeric version comparison matching Sparkle's comparator for `YYYYMMDDHHMM` build versions.
    public static func isNewer(_ a: String, than b: String) -> Bool {
        a.compare(b, options: .numeric) == .orderedDescending
    }
}
