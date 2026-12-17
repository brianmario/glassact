import CoreGraphics
import Foundation
@testable import GlassActSession
import GlassActTransport
import Testing

@Suite struct SavedHostsTests {
    private static let fpA = String(repeating: "a", count: 64)
    private static let fpB = String(repeating: "b", count: 64)

    @Test func endpointParsingAndNormalization() {
        #expect(HostEndpoint.parse("studio.local") == HostEndpoint(host: "studio.local", port: 4433))
        #expect(HostEndpoint.parse("studio.local:4434") == HostEndpoint(host: "studio.local", port: 4434))
        #expect(HostEndpoint.parse("[::1]:4444") == HostEndpoint(host: "::1", port: 4444))
        #expect(HostEndpoint.parse("fe80::1") == HostEndpoint(host: "fe80::1", port: 4433))
        #expect(HostEndpoint.parse("   ") == nil)

        let a = HostEndpoint(host: "Studio.Local.", port: 4433)
        let b = HostEndpoint(host: "studio.local", port: 4433)
        #expect(a.normalizedKey == b.normalizedKey)
        #expect(a.isLocalBonjour)
        #expect(!HostEndpoint(host: "100.64.0.9", port: 4433).isLocalBonjour)
    }

    @Test func deduplicatesSameHostAcrossInterfacesByFingerprint() {
        var ledger = SavedHostsLedger()
        let t1 = Date(timeIntervalSince1970: 1000)
        let t2 = Date(timeIntervalSince1970: 2000)
        let custom = ConnectionSettings(
            shareMode: 0, resolution: 3, qualityFloor: 1, motionPreference: 1,
            videoAV1: true, fullScreenReshapesHost: true, sendSystemShortcuts: true
        )

        let first = ledger.recordConnection(
            host: "studio.local", port: 4433, fingerprint: Self.fpA,
            bonjourName: "Studio Mac", isLaptop: false, settings: custom, now: t1
        )
        #expect(first != nil)
        #expect(ledger.hosts.count == 1)

        // Customize nickname & pin it.
        var edited = ledger.hosts[0]
        edited.name = "Work Studio"
        edited.hasCustomName = true
        edited.isPinned = true
        ledger.update(edited)

        // Reconnect over Tailscale IP with the same host fingerprint: must merge into one entry.
        let second = ledger.recordConnection(
            host: "100.64.0.9", port: 4433, fingerprint: Self.fpA,
            settings: .standard, updateSettings: false, now: t2
        )
        #expect(ledger.hosts.count == 1)
        #expect(second?.host.id == edited.id)
        #expect(ledger.hosts[0].name == "Work Studio")
        #expect(ledger.hosts[0].hasCustomName)
        #expect(ledger.hosts[0].isPinned)
        #expect(ledger.hosts[0].settings == custom)
        #expect(ledger.hosts[0].preferredAddress == HostEndpoint(host: "100.64.0.9", port: 4433))
        #expect(ledger.hosts[0].knownAddresses == [
            HostEndpoint(host: "100.64.0.9", port: 4433),
            HostEndpoint(host: "studio.local", port: 4433),
        ])
    }

    @Test func absorbsPreviouslyUnfingerprintedDuplicateOnceFingerprintObserved() {
        var ledger = SavedHostsLedger()
        // Host recorded by two addresses before fingerprints were known.
        let a = ledger.recordConnection(host: "studio.local", port: 4433, settings: .standard,
                                        now: Date(timeIntervalSince1970: 100))!.host
        let b = ledger.recordConnection(host: "100.64.0.9", port: 4433, settings: .standard,
                                        now: Date(timeIntervalSince1970: 200))!.host
        #expect(ledger.hosts.count == 2)

        // First connection learns fpA for studio.local.
        _ = ledger.recordConnection(host: "studio.local", port: 4433, fingerprint: Self.fpA,
                                    settings: .standard, now: Date(timeIntervalSince1970: 300))
        #expect(ledger.hosts.count == 2)

        // Connecting to 100.64.0.9 observes the same fpA → absorbs the second record cleanly.
        let merged = ledger.recordConnection(host: "100.64.0.9", port: 4433, fingerprint: Self.fpA,
                                             settings: .standard, now: Date(timeIntervalSince1970: 400))!
        #expect(ledger.hosts.count == 1)
        #expect(Set([merged.host.id] + merged.absorbedIDs) == Set([a.id, b.id]))
        #expect(merged.absorbedIDs.count == 1)
        #expect(merged.host.knownAddresses.count == 2)
    }

    @Test func distinctFingerprintsAtSameAddressDoNotMerge() {
        var ledger = SavedHostsLedger()
        _ = ledger.recordConnection(host: "192.168.1.50", port: 4433, fingerprint: Self.fpA,
                                    bonjourName: "Mac A", settings: .standard, now: Date(timeIntervalSince1970: 100))
        _ = ledger.recordConnection(host: "192.168.1.50", port: 4433, fingerprint: Self.fpB,
                                    bonjourName: "Mac B", settings: .standard, now: Date(timeIntervalSince1970: 200))
        #expect(ledger.hosts.count == 2)
    }

    @Test func resolveDisplayListDeduplicatesNearbyAndSelectsSmartEndpoint() {
        var ledger = SavedHostsLedger()
        _ = ledger.recordConnection(
            host: "100.64.0.9", port: 4433, fingerprint: Self.fpA,
            bonjourName: "Studio Mac", isLaptop: false, settings: .standard,
            now: Date(timeIntervalSince1970: 100)
        )
        _ = ledger.recordConnection(
            host: "studio.local", port: 4433, fingerprint: Self.fpA,
            bonjourName: "Studio Mac", isLaptop: false, settings: .standard,
            now: Date(timeIntervalSince1970: 200)
        )
        let nearbyStudio = NearbyHost(name: "Studio Mac", host: "studio.local", port: 4433, isLaptop: false)
        let nearbyLaptop = NearbyHost(name: "MacBook Air", host: "mba.local", port: 4433, isLaptop: true)

        // On LAN: Studio Mac merges with Nearby and dials studio.local; unvisited laptop stays in Nearby.
        let onLAN = ledger.resolveDisplayList(
            nearby: [nearbyStudio, nearbyLaptop],
            nearbyAccess: .allowed,
            knownFingerprint: { host, port in host == "studio.local" && port == 4433 ? Self.fpA : nil }
        )
        #expect(onLAN.saved.count == 1)
        #expect(onLAN.saved[0].isNearby)
        #expect(onLAN.saved[0].effectiveEndpoint == HostEndpoint(host: "studio.local", port: 4433))
        #expect(onLAN.unvisitedNearby == [nearbyLaptop])

        // Away from LAN (Bonjour allowed, Studio Mac not seen): auto-switches to non-.local Tailscale IP!
        let offLAN = ledger.resolveDisplayList(
            nearby: [],
            nearbyAccess: .allowed,
            knownFingerprint: { _, _ in nil }
        )
        #expect(offLAN.saved.count == 1)
        #expect(!offLAN.saved[0].isNearby)
        #expect(offLAN.saved[0].effectiveEndpoint == HostEndpoint(host: "100.64.0.9", port: 4433))

        // When Local Network is blocked, keep preferredAddress (.local) rather than guessing off-LAN.
        let blocked = ledger.resolveDisplayList(
            nearby: [],
            nearbyAccess: .blocked,
            knownFingerprint: { _, _ in nil }
        )
        #expect(blocked.saved[0].effectiveEndpoint == HostEndpoint(host: "studio.local", port: 4433))
    }

    @Test func legacyMigrationImportsAndDeduplicatesWithKnownHosts() {
        var ledger = SavedHostsLedger()
        let defaults = ConnectionSettings(videoAV1: true, sendSystemShortcuts: true)
        ledger.importLegacyRecents(
            recents: ["studio.local", "100.64.0.9", "linux.home:4434"],
            lastHost: "studio.local",
            lastPort: 4433,
            lastHostName: "Studio Mac",
            lastPinnedKey: "",
            defaultSettings: defaults,
            knownFingerprint: { host, port in
                if (host == "studio.local" || host == "100.64.0.9") && port == 4433 { return Self.fpA }
                return nil
            }
        )
        // studio.local and 100.64.0.9 share fpA, so they merge into one saved host!
        #expect(ledger.hosts.count == 2)
        #expect(ledger.hosts[0].name == "Studio Mac")
        #expect(ledger.hosts[0].fingerprint == Self.fpA)
        #expect(ledger.hosts[0].knownAddresses.count == 2)
        #expect(ledger.hosts[0].settings == defaults)
        #expect(ledger.hosts[1].preferredAddress == HostEndpoint(host: "linux.home", port: 4434))
    }

    @Test func pinningAndCapacityTrimNeverEvictsPinnedHosts() {
        var ledger = SavedHostsLedger(maxHosts: 2)
        let first = ledger.recordConnection(host: "a.local", port: 4433, settings: .standard,
                                            now: Date(timeIntervalSince1970: 10))!.host
        ledger.togglePinned(id: first.id)
        _ = ledger.recordConnection(host: "b.local", port: 4433, settings: .standard,
                                    now: Date(timeIntervalSince1970: 20))
        _ = ledger.recordConnection(host: "c.local", port: 4433, settings: .standard,
                                    now: Date(timeIntervalSince1970: 30))

        #expect(ledger.hosts.count == 2)
        #expect(ledger.hosts[0].id == first.id)
        #expect(ledger.hosts[1].preferredAddress.host == "c.local")
    }

    @MainActor
    @Test func storePersistsJSONAndThumbnailsAndRejectsBlankFrames() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-savedhosts-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = SavedHostStore(directory: dir)
        let settings = ConnectionSettings(qualityFloor: 1, motionPreference: 1, videoAV1: true, sendSystemShortcuts: true)
        let saved = try #require(store.recordConnection(
            host: "studio.local", port: 4433, fingerprint: Self.fpA,
            bonjourName: "Studio", isLaptop: false, settings: settings
        ))

        // Blank black frame is rejected.
        let blackFrame = ScreenFrame(width: 64, height: 64, bgra: [UInt8](repeating: 0, count: 64 * 64 * 4))
        #expect(HostThumbnail.encodeJPEG(from: blackFrame) == nil)

        // Real non-black frame encodes to JPEG and persists.
        var pixels = [UInt8](repeating: 255, count: 128 * 80 * 4)
        for i in stride(from: 0, to: pixels.count, by: 4) {
            pixels[i] = 40; pixels[i + 1] = 160; pixels[i + 2] = 90; pixels[i + 3] = 255
        }
        let colorFrame = ScreenFrame(width: 128, height: 80, bgra: pixels)
        let jpeg = try #require(HostThumbnail.encodeJPEG(from: colorFrame))
        store.saveThumbnail(jpeg, for: saved.id)
        #expect(store.thumbnailData(for: saved.id) == jpeg)

        // Reload from disk.
        let reloaded = SavedHostStore(directory: dir)
        #expect(reloaded.hosts.count == 1)
        #expect(reloaded.hosts[0] == saved)
        #expect(reloaded.thumbnailData(for: saved.id) == jpeg)

        // Removing the host also deletes its thumbnail file.
        reloaded.remove(id: saved.id)
        #expect(reloaded.hosts.isEmpty)
        #expect(reloaded.thumbnailData(for: saved.id) == nil)
    }

    @Test func recordsHostAV1SupportUpdatesOnReconnectAndDecodesLegacyJSON() throws {
        var ledger = SavedHostsLedger()
        let settings = ConnectionSettings(videoAV1: true)

        // First connection to an HEVC-only host records `hostSupportsAV1 == false` and `hostSupportsGSC4 == false`.
        let firstResult = ledger.recordConnection(
            host: "m1-sonoma.local", port: 4433, fingerprint: Self.fpA,
            settings: settings, hostSupportsAV1: false, hostSupportsGSC4: false,
            now: Date(timeIntervalSince1970: 100)
        )
        let first = try #require(firstResult)
        #expect(first.host.hostSupportsAV1 == false)
        #expect(first.host.hostSupportsGSC4 == false)

        // Reconnecting without observing caps preserves the recorded flags.
        let preservedResult = ledger.recordConnection(
            host: "100.64.0.12", port: 4433, fingerprint: Self.fpA,
            settings: .standard, updateSettings: false, hostSupportsAV1: nil, hostSupportsGSC4: nil,
            now: Date(timeIntervalSince1970: 200)
        )
        let preserved = try #require(preservedResult)
        #expect(preserved.host.hostSupportsAV1 == false)
        #expect(preserved.host.hostSupportsGSC4 == false)

        // Once the host upgrades and offers AV1 + GSC4, both flags flip to `true`.
        let upgradedResult = ledger.recordConnection(
            host: "m1-sonoma.local", port: 4433, fingerprint: Self.fpA,
            settings: ConnectionSettings(videoAV1: true, videoGSC4: true),
            updateSettings: true, hostSupportsAV1: true, hostSupportsGSC4: true,
            now: Date(timeIntervalSince1970: 300)
        )
        let upgraded = try #require(upgradedResult)
        #expect(upgraded.host.hostSupportsAV1 == true)
        #expect(upgraded.host.hostSupportsGSC4 == true)
        #expect(upgraded.host.settings.videoGSC4 == true)

        // Legacy saved-hosts JSON written before `hostSupportsAV1` / `videoGSC4` existed decodes cleanly.
        let legacyJSON = """
        {
          "id": "11111111-2222-3333-4444-555555555555",
          "name": "Legacy Mac",
          "hasCustomName": false,
          "pinnedKey": "",
          "preferredAddress": { "host": "legacy.local", "port": 4433 },
          "knownAddresses": [{ "host": "legacy.local", "port": 4433 }],
          "deviceKind": "macDesktop",
          "isPinned": false,
          "settings": { "videoAV1": true }
        }
        """
        let decoded = try JSONDecoder().decode(SavedHost.self, from: Data(legacyJSON.utf8))
        #expect(decoded.name == "Legacy Mac")
        #expect(decoded.settings.videoAV1 == true)
        #expect(decoded.settings.videoGSC4 == false)
        #expect(decoded.hostSupportsAV1 == nil)
        #expect(decoded.hostSupportsGSC4 == nil)
    }
}
