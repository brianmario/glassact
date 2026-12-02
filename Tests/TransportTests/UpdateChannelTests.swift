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

    @Test func allowedChannelsFollowSettingOrRunningPrerelease() {
        #expect(UpdateChannel.allowedChannels(currentShortVersion: "26.12.0", includePrereleases: false).isEmpty)
        #expect(UpdateChannel.allowedChannels(currentShortVersion: "26.12.0", includePrereleases: true) == ["prerelease"])
        #expect(UpdateChannel.allowedChannels(currentShortVersion: "26.12.1-rc1", includePrereleases: false) == ["prerelease"])
        #expect(UpdateChannel.allowedChannels(currentShortVersion: "26.12.1-rc1", includePrereleases: true) == ["prerelease"])
    }

    @Test func oneOffRCUserUpdatesToNewerRCWhenNoNewerStableExists() {
        let feed: [UpdateChannel.Candidate] = [
            .init(buildVersion: "202612011539", shortVersion: "26.12.0", channel: nil),
            .init(buildVersion: "202612031000", shortVersion: "26.12.1-rc2", channel: "prerelease"),
        ]
        // No stable item is newer than 26.12.1-rc1 (202612021600): return nil so Sparkle picks rc2.
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612021600",
            currentShortVersion: "26.12.1-rc1",
            includePrereleases: false
        ) == nil)
    }

    @Test func oneOffRCUserGraduatesToLatestStableEvenIfNextCycleRCExists() {
        let feed: [UpdateChannel.Candidate] = [
            .init(buildVersion: "202612041200", shortVersion: "26.12.1", channel: nil),
            .init(buildVersion: "202612081000", shortVersion: "26.12.2-rc1", channel: "prerelease"),
        ]
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612021600",
            currentShortVersion: "26.12.1-rc1",
            includePrereleases: false
        ) == 0)
    }

    @Test func oneOffRCUserPicksNewestEligibleStableRelease() {
        let feed: [UpdateChannel.Candidate] = [
            .init(buildVersion: "202612041200", shortVersion: "26.12.1", channel: nil),
            .init(buildVersion: "202612061200", shortVersion: "26.12.2", channel: nil),
            .init(buildVersion: "202612071200", shortVersion: "26.12.3", channel: nil, isEligible: false),
            .init(buildVersion: "202612081000", shortVersion: "26.12.4-rc1", channel: "prerelease"),
        ]
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612021600",
            currentShortVersion: "26.12.1-rc1",
            includePrereleases: false
        ) == 1)
    }

    @Test func optInUserAlwaysDefersToSparkleForNewestItemAcrossChannels() {
        let feed: [UpdateChannel.Candidate] = [
            .init(buildVersion: "202612041200", shortVersion: "26.12.1", channel: nil),
            .init(buildVersion: "202612081000", shortVersion: "26.12.2-rc1", channel: "prerelease"),
        ]
        // With opt-in enabled, never override Sparkle so 26.12.2-rc1 is offered.
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612021600",
            currentShortVersion: "26.12.1-rc1",
            includePrereleases: true
        ) == nil)
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612011539",
            currentShortVersion: "26.12.0",
            includePrereleases: true
        ) == nil)
    }

    @Test func stableUserNeverTriggersOverride() {
        let feed: [UpdateChannel.Candidate] = [
            .init(buildVersion: "202612041200", shortVersion: "26.12.1", channel: nil),
            .init(buildVersion: "202612081000", shortVersion: "26.12.2-rc1", channel: "prerelease"),
        ]
        #expect(UpdateChannel.preferredStableIndex(
            in: feed,
            currentBuildVersion: "202612011539",
            currentShortVersion: "26.12.0",
            includePrereleases: false
        ) == nil)
    }
}
