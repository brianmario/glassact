import CoreGraphics
import Foundation
import GlassActShare
import Testing

/// `HostCursorPositionTracker` and `HostCursorImageTracker`: metadata activation,
/// coordinate mapping, deduplication, reconnect reset, and shape-flap rate limiting.
@Suite struct HostCursorTrackerTests {
    private final class FakeCursorProvider: SystemCursorProvider {
        var isAvailable = true
        var cursor: RasterizedCursor?
        func currentCursor() -> RasterizedCursor? { cursor }
    }

    @Test func positionTrackerEnablesOnceMapsClampsDeduplicatesAndResets() {
        var tracker = HostCursorPositionTracker()
        let scope = CaptureScopeState.Snapshot(
            singleWindowID: 0,
            captureActive: true,
            contentOrigin: CGPoint(x: 100, y: 200),
            pixelScale: 2,
            captureWidth: 800,
            captureHeight: 600
        )
        var enableCalls = 0
        var published: [(x: Int, y: Int, visible: Bool)] = []

        // Not negotiated -> no-op.
        tracker.tick(cursorNegotiated: false, pointerLocation: CGPoint(x: 150, y: 250),
                     scope: scope, mappingScale: 2, frameWidth: 800, frameHeight: 600,
                     onEnableMetadata: { enableCalls += 1 },
                     onPublishPosition: { published.append(($0, $1, $2)) })
        #expect(enableCalls == 0)
        #expect(published.isEmpty)

        // First negotiated tick enables metadata and publishes mapped position.
        tracker.tick(cursorNegotiated: true, pointerLocation: CGPoint(x: 150, y: 250),
                     scope: scope, mappingScale: 2, frameWidth: 800, frameHeight: 600,
                     onEnableMetadata: { enableCalls += 1 },
                     onPublishPosition: { published.append(($0, $1, $2)) })
        #expect(enableCalls == 1)
        #expect(published.count == 1)
        #expect(published[0] == (100, 100, true))

        // Identical position -> suppressed.
        tracker.tick(cursorNegotiated: true, pointerLocation: CGPoint(x: 150, y: 250),
                     scope: scope, mappingScale: 2, frameWidth: 800, frameHeight: 600,
                     onEnableMetadata: { enableCalls += 1 },
                     onPublishPosition: { published.append(($0, $1, $2)) })
        #expect(enableCalls == 1)
        #expect(published.count == 1)

        // Outside picture (negative) -> visible: false, clamped x/y >= 0.
        tracker.tick(cursorNegotiated: true, pointerLocation: CGPoint(x: 50, y: 150),
                     scope: scope, mappingScale: 2, frameWidth: 800, frameHeight: 600,
                     onEnableMetadata: { enableCalls += 1 },
                     onPublishPosition: { published.append(($0, $1, $2)) })
        #expect(published.count == 2)
        #expect(published[1] == (0, 0, false))

        // Reset for a new session re-enables metadata and re-publishes initial coordinates.
        tracker.reset()
        tracker.tick(cursorNegotiated: true, pointerLocation: CGPoint(x: 150, y: 250),
                     scope: scope, mappingScale: 2, frameWidth: 800, frameHeight: 600,
                     onEnableMetadata: { enableCalls += 1 },
                     onPublishPosition: { published.append(($0, $1, $2)) })
        #expect(enableCalls == 2)
        #expect(published.count == 3)
        #expect(published[2] == (100, 100, true))
    }

    @Test func imageTrackerUnavailableLeavesCursorInPixels() {
        let provider = FakeCursorProvider()
        provider.isAvailable = false
        let tracker = HostCursorImageTracker(provider: provider, pollInterval: 60)
        defer { tracker.stop() }

        var showsCursorCalls: [Bool] = []
        var statuses: [String] = []
        var images: [RasterizedCursor] = []
        let ok = tracker.enable(
            setShowsCursor: { showsCursorCalls.append($0) },
            onStatus: { statuses.append($0) },
            onImage: { images.append($0) }
        )
        #expect(!ok)
        #expect(showsCursorCalls.isEmpty)
        #expect(statuses.count == 1)
        #expect(images.isEmpty)
    }

    @Test func imageTrackerDeduplicatesAndRateLimitsFlappingShapes() {
        let provider = FakeCursorProvider()
        let shapeA = RasterizedCursor(width: 2, height: 2, hotspotX: 0, hotspotY: 0, scale: 2,
                                      bgra: [UInt8](repeating: 1, count: 16))
        let shapeB = RasterizedCursor(width: 2, height: 2, hotspotX: 1, hotspotY: 1, scale: 2,
                                      bgra: [UInt8](repeating: 2, count: 16))
        provider.cursor = shapeA

        var now = Date(timeIntervalSince1970: 1_700_000_000)
        let tracker = HostCursorImageTracker(provider: provider, pollInterval: 60, minSendInterval: 0.05,
                                             now: { now })
        defer { tracker.stop() }

        var showsCursorCalls: [Bool] = []
        var images: [RasterizedCursor] = []
        let ok = tracker.enable(
            setShowsCursor: { showsCursorCalls.append($0) },
            onStatus: { _ in },
            onImage: { images.append($0) }
        )
        #expect(ok)
        #expect(showsCursorCalls == [false])
        #expect(images == [shapeA])

        // New shape within minSendInterval (0.02 s after shapeA) -> throttled.
        provider.cursor = shapeB
        now = now.addingTimeInterval(0.02)
        tracker.pollIfChanged()
        #expect(images.count == 1)

        // Once minSendInterval has elapsed (> 0.05 s since last send), shapeB ships.
        now = now.addingTimeInterval(0.04)
        tracker.pollIfChanged()
        #expect(images == [shapeA, shapeB])

        // Same shape after interval -> deduplicated.
        now = now.addingTimeInterval(0.1)
        tracker.pollIfChanged()
        #expect(images == [shapeA, shapeB])

        var restored = false
        tracker.stop { restored = true }
        #expect(restored)
    }
}
