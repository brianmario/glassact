import CoreGraphics
import GlassActCore
import GlassActShare
import Testing

/// `CaptureScopeState`: synchronized capture scope, generation monotonicity,
/// fail-closed display/UI-tree queries, and atomic geometry updates.
@Suite struct CaptureScopeStateTests {
    private final class DummyTransport {}

    @Test func generationMonotonicityAndIdempotentSetters() {
        let state = CaptureScopeState()
        #expect(state.generation == 0)
        #expect(!state.captureActive)

        state.setCaptureActive(true)
        #expect(state.captureActive)
        #expect(state.generation == 1)

        // Setting same value returns false and does not bump generation.
        #expect(!state.setSingleWindowID(0))
        #expect(state.generation == 1)
        #expect(state.setSingleWindowID(42))
        #expect(state.singleWindowID == 42)
        #expect(state.generation == 2)
        #expect(!state.setSingleWindowID(42))
        #expect(state.generation == 2)

        #expect(state.setSharedDisplayID(10))
        #expect(state.generation == 3)
        #expect(!state.setSharedDisplayID(10))
        #expect(state.generation == 3)

        #expect(state.setVirtualDisplayID(20))
        #expect(state.generation == 4)
        #expect(state.snapshot().activeDisplayID == 20)

        state.bumpGeneration()
        #expect(state.generation == 5)

        state.resetCapture(clearLiveTransport: false)
        #expect(!state.captureActive)
        #expect(state.snapshot().virtualDisplayID == 0)
        #expect(state.snapshot().activeDisplayID == 10)
        #expect(state.generation == 6)
    }

    @Test func displayBoundsAndGenerationFailsClosed() {
        let state = CaptureScopeState()
        let boundsMap: [CGDirectDisplayID: CGRect] = [
            10: CGRect(x: 0, y: 0, width: 1920, height: 1080),
            20: CGRect(x: 1920, y: 0, width: 1470, height: 918),
            30: CGRect(x: 0, y: 0, width: 0, height: 100),
        ]
        let online: Set<CGDirectDisplayID> = [10, 20, 30]

        // Inactive capture -> nil
        state.setSharedDisplayID(10)
        #expect(state.displayBoundsAndGeneration(displayIsOnline: { online.contains($0) },
                                                 displayBounds: { boundsMap[$0] ?? .zero }) == nil)

        // Active with online physical display -> returns physical bounds + generation
        state.setCaptureActive(true)
        let phys = state.displayBoundsAndGeneration(displayIsOnline: { online.contains($0) },
                                                    displayBounds: { boundsMap[$0] ?? .zero })
        #expect(phys?.bounds == CGRect(x: 0, y: 0, width: 1920, height: 1080))
        #expect(phys?.generation == state.generation)

        // Virtual display overrides physical
        state.setVirtualDisplayID(20)
        let virt = state.displayBoundsAndGeneration(displayIsOnline: { online.contains($0) },
                                                    displayBounds: { boundsMap[$0] ?? .zero })
        #expect(virt?.bounds == CGRect(x: 1920, y: 0, width: 1470, height: 918))
        #expect(virt?.generation == state.generation)

        // Offline virtual display fails closed (does not fall back to physical)
        state.setVirtualDisplayID(99)
        #expect(state.displayBoundsAndGeneration(displayIsOnline: { online.contains($0) },
                                                 displayBounds: { boundsMap[$0] ?? .zero }) == nil)

        // Zero-width display bounds fails closed
        state.setVirtualDisplayID(30)
        #expect(state.displayBoundsAndGeneration(displayIsOnline: { online.contains($0) },
                                                 displayBounds: { boundsMap[$0] ?? .zero }) == nil)
    }

    @Test func uiTreeScopeSnapshotWindowPrecedenceAndFailClosed() {
        let state = CaptureScopeState()
        let displayRect = CGRect(x: 100, y: 50, width: 1440, height: 900)

        // Inactive -> nil even when window ID is set
        state.setSingleWindowID(77)
        #expect(state.uiTreeScopeSnapshot(displayIsOnline: { _ in true },
                                          displayBounds: { _ in displayRect }) == nil)

        // Active single-window -> .window(77) regardless of display state
        state.setCaptureActive(true)
        let winSnap = state.uiTreeScopeSnapshot(displayIsOnline: { _ in false },
                                                displayBounds: { _ in .zero })
        #expect(winSnap?.scope == .window(77))
        #expect(winSnap?.generation == state.generation)

        // Clearing single-window falls back to shared display
        state.setSingleWindowID(0)
        #expect(state.uiTreeScopeSnapshot(displayIsOnline: { _ in true },
                                          displayBounds: { _ in displayRect }) == nil) // displayID == 0
        state.setSharedDisplayID(5)
        let dispSnap = state.uiTreeScopeSnapshot(displayIsOnline: { $0 == 5 },
                                                 displayBounds: { _ in displayRect })
        #expect(dispSnap?.scope == .display(minX: 100, minY: 50, width: 1440, height: 900))
        #expect(dispSnap?.generation == state.generation)
    }

    @Test func geometryAndLiveTransportLifecycle() {
        let state = CaptureScopeState()
        state.setGeometry(origin: CGPoint(x: -1440, y: 0), pixelScale: 2.0, captureWidth: 2880, captureHeight: 1800)
        let s1 = state.snapshot()
        #expect(s1.contentOrigin == CGPoint(x: -1440, y: 0))
        #expect(s1.pixelScale == 2.0)
        #expect(s1.captureWidth == 2880)
        #expect(s1.captureHeight == 1800)

        state.setContentOrigin(CGPoint(x: 0, y: 100))
        state.setCaptureSize(width: 1920, height: 1080)
        let s2 = state.snapshot()
        #expect(s2.contentOrigin == CGPoint(x: 0, y: 100))
        #expect(s2.pixelScale == 2.0)
        #expect(s2.captureWidth == 1920)
        #expect(s2.captureHeight == 1080)

        let t1 = DummyTransport()
        let t2 = DummyTransport()
        let id1 = ObjectIdentifier(t1)
        let id2 = ObjectIdentifier(t2)

        state.setLiveTransportID(id1)
        #expect(state.isLiveTransport(id1))
        #expect(!state.isLiveTransport(id2))

        // Clearing with a stale ID does not clobber the active transport.
        state.clearLiveTransportID(ifMatching: id2)
        #expect(state.liveTransportID == id1)

        // Clearing with matching ID clears it.
        state.clearLiveTransportID(ifMatching: id1)
        #expect(state.liveTransportID == nil)

        // resetCapture(clearLiveTransport: true) clears active transport too.
        state.setLiveTransportID(id2)
        state.resetCapture(clearLiveTransport: true)
        #expect(state.liveTransportID == nil)
    }

    @Test func snapshotMappingScaleMeasuresDisplayWidthAndPreservesWindowScale() {
        var snap = CaptureScopeState.Snapshot(
            singleWindowID: 0,
            contentOrigin: CGPoint(x: 100, y: 50),
            pixelScale: 2.0,
            captureWidth: 2880,
            captureHeight: 1800
        )
        var probedPoint: CGPoint?
        // Full display: uses live display width (e.g. lock-screen 2560 pt -> 2880/2560 = 1.125).
        let liveScale = snap.mappingScale { pt in
            probedPoint = pt
            return 2560
        }
        let expectedScale: CGFloat = 2880.0 / 2560.0
        #expect(probedPoint == CGPoint(x: 101, y: 51))
        #expect(liveScale == expectedScale)

        // Zero width falls back to stored pixelScale.
        #expect(snap.mappingScale { _ in 0 } == 2.0)

        // Single-window capture always uses stored pixelScale.
        snap.singleWindowID = 42
        #expect(snap.mappingScale { _ in 2560 } == 2.0)
    }
}
