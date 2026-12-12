import Testing
import GlassActTransport

@Suite struct UpdateChannelTests {
    @Test func prereleaseDetectionMatchesHyphenatedVersions() {
        #expect(UpdateChannel.isPrerelease(shortVersion: "26.12.1-rc1"))
        #expect(UpdateChannel.isPrerelease(shortVersion: "26.12.1-rc12"))
        #expect(!UpdateChannel.isPrerelease(shortVersion: "26.12.1"))
        #expect(!UpdateChannel.isPrerelease(shortVersion: "26.12.0"))
        #expect(!UpdateChannel.isPrerelease(shortVersion: ""))
    }

    @Test func unsetPreferenceDefaultsToPrereleaseOnceOnRCAndRegularOnStable() {
        #expect(UpdateChannel.resolvedPreference(
            stored: nil,
            currentShortVersion: "26.12.0",
            currentBuildVersion: "202612011539"
        ) == .regular)
        #expect(UpdateChannel.resolvedPreference(
            stored: nil,
            currentShortVersion: "26.12.1-rc2",
            currentBuildVersion: "202612022220"
        ) == .prereleaseOnce)
    }

    @Test func legacyIncludePrereleasesMigratesToAlwaysWhenTrue() {
        #expect(UpdateChannel.resolvedPreference(
            stored: nil,
            legacyIncludePrereleases: true,
            currentShortVersion: "26.12.0",
            currentBuildVersion: "202612011539"
        ) == .prerelease)
        #expect(UpdateChannel.resolvedPreference(
            stored: nil,
            legacyIncludePrereleases: true,
            currentShortVersion: "26.12.1-rc2",
            currentBuildVersion: "202612022220"
        ) == .prerelease)
        // Explicit choice always supersedes the legacy boolean.
        #expect(UpdateChannel.resolvedPreference(
            stored: .regular,
            legacyIncludePrereleases: true,
            currentShortVersion: "26.12.1-rc2",
            currentBuildVersion: "202612022220"
        ) == .regular)
    }

    @Test func explicitRegularOnRCStopsFollowingPrereleases() {
        let pref = UpdateChannel.resolvedPreference(
            stored: .regular,
            currentShortVersion: "26.12.1-rc2",
            currentBuildVersion: "202612022220"
        )
        #expect(pref == .regular)
        #expect(UpdateChannel.allowedChannels(for: pref).isEmpty)
    }

    @Test func explicitPrereleaseOnceArmedOnStableStaysArmedUntilNewerFullRelease() {
        // Armed while running 26.12.0: stays armed on 26.12.0 across restarts.
        #expect(UpdateChannel.resolvedPreference(
            stored: .prereleaseOnce,
            armedBuildVersion: "202612011539",
            currentShortVersion: "26.12.0",
            currentBuildVersion: "202612011539"
        ) == .prereleaseOnce)

        // Updates to 26.12.1-rc1: still armed while on any pre-release.
        #expect(UpdateChannel.resolvedPreference(
            stored: .prereleaseOnce,
            armedBuildVersion: "202612011539",
            currentShortVersion: "26.12.1-rc1",
            currentBuildVersion: "202612021600"
        ) == .prereleaseOnce)

        // Updates to 26.12.1 (newer full release): graduates back to .regular.
        #expect(UpdateChannel.resolvedPreference(
            stored: .prereleaseOnce,
            armedBuildVersion: "202612011539",
            currentShortVersion: "26.12.1",
            currentBuildVersion: "202612041200"
        ) == .regular)
    }

    @Test func allowedChannelsMatchResolvedPreferenceDirectly() {
        #expect(UpdateChannel.allowedChannels(for: .regular).isEmpty)
        #expect(UpdateChannel.allowedChannels(for: .prereleaseOnce) == ["prerelease"])
        #expect(UpdateChannel.allowedChannels(for: .prerelease) == ["prerelease"])
    }

    @Test func feedURLRoutesOnlyPrereleaseModesToCombinedAppcastBranch() {
        let combined = "https://raw.githubusercontent.com/brianmario/glassact/appcast/host-appcast.xml"
        #expect(UpdateChannel.feedURLString(for: .regular, prereleaseFeedURL: combined) == nil)
        #expect(UpdateChannel.feedURLString(for: .prereleaseOnce, prereleaseFeedURL: combined) == combined)
        #expect(UpdateChannel.feedURLString(for: .prerelease, prereleaseFeedURL: combined) == combined)
        #expect(UpdateChannel.feedURLString(for: .prerelease, prereleaseFeedURL: nil) == nil)
        #expect(UpdateChannel.feedURLString(for: .prerelease, prereleaseFeedURL: "") == nil)
    }

    @Test func prereleaseOnceUpdatesToNewerRCWhenNoNewerStableExists() {
        let feed: [UpdateChannel.Candidate] = [
            .init(buildVersion: "202612011539", shortVersion: "26.12.0", channel: nil),
            .init(buildVersion: "202612031000", shortVersion: "26.12.1-rc2", channel: "prerelease"),
        ]
        // No stable item is newer than 26.12.1-rc1 (202612021600): return nil so Sparkle picks rc2.
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612021600",
            preference: .prereleaseOnce
        ) == nil)
        // Same when armed on 26.12.0 and only a newer RC exists.
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612011539",
            preference: .prereleaseOnce
        ) == nil)
    }

    @Test func prereleaseOnceGraduatesToLatestStableEvenIfNextCycleRCExists() {
        let feed: [UpdateChannel.Candidate] = [
            .init(buildVersion: "202612041200", shortVersion: "26.12.1", channel: nil),
            .init(buildVersion: "202612081000", shortVersion: "26.12.2-rc1", channel: "prerelease"),
        ]
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612021600",
            preference: .prereleaseOnce
        ) == 0)
    }

    @Test func prereleaseOncePicksNewestEligibleStableRelease() {
        let feed: [UpdateChannel.Candidate] = [
            .init(buildVersion: "202612041200", shortVersion: "26.12.1", channel: nil),
            .init(buildVersion: "202612061200", shortVersion: "26.12.2", channel: nil),
            .init(buildVersion: "202612071200", shortVersion: "26.12.3", channel: nil, isEligible: false),
            .init(buildVersion: "202612081000", shortVersion: "26.12.4-rc1", channel: "prerelease"),
        ]
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612021600",
            preference: .prereleaseOnce
        ) == 1)
    }

    @Test func alwaysPrereleaseAndRegularNeverTriggerStableOverride() {
        let feed: [UpdateChannel.Candidate] = [
            .init(buildVersion: "202612041200", shortVersion: "26.12.1", channel: nil),
            .init(buildVersion: "202612081000", shortVersion: "26.12.2-rc1", channel: "prerelease"),
        ]
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612021600",
            preference: .prerelease
        ) == nil)
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612011539",
            preference: .regular
        ) == nil)
    }

    @Test func launchCheckAfterUpdateFiresOnlyWhenBuildAdvanced() {
        // First launch ever (no recorded prior build): don't force an extra launch check.
        #expect(!UpdateChannel.shouldCheckOnLaunchAfterUpdate(
            currentBuildVersion: "202612061659",
            lastLaunchedBuildVersion: nil
        ))
        #expect(!UpdateChannel.shouldCheckOnLaunchAfterUpdate(
            currentBuildVersion: "202612061659",
            lastLaunchedBuildVersion: ""
        ))
        // Normal relaunch of the same build: let Sparkle's regular schedule run.
        #expect(!UpdateChannel.shouldCheckOnLaunchAfterUpdate(
            currentBuildVersion: "202612061659",
            lastLaunchedBuildVersion: "202612061659"
        ))
        // Downgrade or local dev build ("1") after a release build: don't trigger.
        #expect(!UpdateChannel.shouldCheckOnLaunchAfterUpdate(
            currentBuildVersion: "1",
            lastLaunchedBuildVersion: "202612061659"
        ))
        // Relaunched into a newer build after updating: check right away.
        #expect(UpdateChannel.shouldCheckOnLaunchAfterUpdate(
            currentBuildVersion: "202612061659",
            lastLaunchedBuildVersion: "202612042046"
        ))
    }
}
