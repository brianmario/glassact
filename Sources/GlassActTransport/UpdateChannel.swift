import Foundation

/// Sparkle update channel selection and pre-release graduation policy (DESIGN §13, RELEASING.md).
///
/// Two ways an app follows pre-releases:
/// 1. **Opt-in (`includePrereleases == true`):** the app stays on the `prerelease`
///    channel across releases (`26.12.0 → 26.12.1-rc1 → 26.12.1-rc2 → 26.12.1 → 26.12.2-rc1`).
/// 2. **Automatic RC graduation (`includePrereleases == false` while running an `-rc`
///    build):** the app follows `prerelease` so `rc1` updates to `rc2`, and as soon as
///    any newer stable release ships it prefers that latest stable release (even if a
///    newer RC for the next cycle is also in the feed). Once installed, the stable
///    build no longer carries `-rc` and is back on the stable channel automatically.
public enum UpdateChannel {
    /// Sparkle `<sparkle:channel>` value for release candidates.
    public static let prereleaseName = "prerelease"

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

    /// Sparkle channels to return from `allowedChannels(for:)`.
    /// Sparkle always includes the default (stable) channel implicitly.
    public static func allowedChannels(currentShortVersion: String, includePrereleases: Bool) -> Set<String> {
        if includePrereleases || isPrerelease(shortVersion: currentShortVersion) {
            return [prereleaseName]
        }
        return []
    }

    /// Returns the index in `candidates` of the newest eligible stable release to
    /// prefer over Sparkle's default selection, or `nil` to let Sparkle pick natively.
    ///
    /// Only intervenes when running a pre-release build with `includePrereleases == false`
    /// and a newer eligible stable release (`channel == nil`) is available: returns the
    /// newest such stable candidate so the app graduates back to the stable channel
    /// instead of jumping onto a pre-release for a later release cycle.
    public static func preferredStableIndex(
        in candidates: [Candidate],
        currentBuildVersion: String,
        currentShortVersion: String,
        includePrereleases: Bool
    ) -> Int? {
        guard !includePrereleases, isPrerelease(shortVersion: currentShortVersion) else {
            return nil
        }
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

    /// Numeric version comparison matching Sparkle's comparator for `YYYYMMDDHHMM` build versions.
    public static func isNewer(_ a: String, than b: String) -> Bool {
        a.compare(b, options: .numeric) == .orderedDescending
    }
}
