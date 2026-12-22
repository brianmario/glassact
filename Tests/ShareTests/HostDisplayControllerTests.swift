import CoreGraphics
import Foundation
import GlassActCore
@testable import GlassActShare
import GlassActTransport
import GlassActWire
import Testing

@Suite("HostDisplayController")
struct HostDisplayControllerTests {
    // MARK: - Pure mode selection, geometry, backoff, and rate-limit tests

    @Test("bestFittingModeIndex picks largest usable desktop mode and prefers HiDPI on tie")
    func bestFittingModeSelection() {
        let modes: [HostDisplayController.DisplayModeDescriptor] = [
            // Too wide
            .init(width: 2560, height: 1440, pixelWidth: 5120, pixelHeight: 2880, isUsableForDesktopGUI: true),
            // Fits, 1x
            .init(width: 1440, height: 900, pixelWidth: 1440, pixelHeight: 900, isUsableForDesktopGUI: true),
            // Fits, 2x HiDPI same logical size — should beat 1x
            .init(width: 1440, height: 900, pixelWidth: 2880, pixelHeight: 1800, isUsableForDesktopGUI: true),
            // Larger logical size within bounds, but NOT desktop-usable — must be ignored
            .init(width: 1470, height: 956, pixelWidth: 2940, pixelHeight: 1912, isUsableForDesktopGUI: false),
            // Smaller logical size
            .init(width: 1280, height: 800, pixelWidth: 2560, pixelHeight: 1600, isUsableForDesktopGUI: true),
        ]
        let pick = HostDisplayController.bestFittingModeIndex(in: modes, widthPoints: 1470, heightPoints: 956)
        #expect(pick == 2)

        let none = HostDisplayController.bestFittingModeIndex(in: modes, widthPoints: 800, heightPoints: 600)
        #expect(none == nil)
    }

    @Test("virtualDisplaySize preserves odd points at 2x, forces even at 1x, and clamps bounds")
    func virtualDisplaySizeClamping() {
        let oddRetina = HostDisplayController.virtualDisplaySize(widthPoints: 1470, heightPoints: 923, scale: 2)
        #expect(oddRetina.width == 1470)
        #expect(oddRetina.height == 923)
        #expect(oddRetina.scale == 2)

        let odd1x = HostDisplayController.virtualDisplaySize(widthPoints: 1471, heightPoints: 923, scale: 1)
        #expect(odd1x.width == 1470)
        #expect(odd1x.height == 922)
        #expect(odd1x.scale == 1)

        let tiny = HostDisplayController.virtualDisplaySize(widthPoints: 100, heightPoints: 50, scale: 0)
        #expect(tiny.width == 320)
        #expect(tiny.height == 200)
        #expect(tiny.scale == 1)

        let huge = HostDisplayController.virtualDisplaySize(widthPoints: 20000, heightPoints: 20000, scale: 3)
        #expect(huge.scale == 2)
        #expect(huge.width == TileGrid.maxDimension / 2)
        #expect(huge.height == TileGrid.maxDimension / 2)
    }

    @Test("halvedSize rounds to even dimensions and halves pointScale")
    func autoScaleHalving() {
        let half = HostDisplayController.halvedSize(width: 2941, height: 1837, pointScale: 2.0)
        #expect(half.width == 1470)
        #expect(half.height == 918)
        let expectedScale: CGFloat = 1.0
        #expect(half.pointScale == expectedScale)
    }

    @Test("nextAutoScaleRecoverHoldSeconds backs off on flap and caps at 960 s")
    func autoScaleHoldBackoff() {
        #expect(HostDisplayController.nextAutoScaleRecoverHoldSeconds(current: 60, didRecoverBefore: false) == 60)
        #expect(HostDisplayController.nextAutoScaleRecoverHoldSeconds(current: 60, didRecoverBefore: true) == 120)
        #expect(HostDisplayController.nextAutoScaleRecoverHoldSeconds(current: 480, didRecoverBefore: true) == 960)
        #expect(HostDisplayController.nextAutoScaleRecoverHoldSeconds(current: 960, didRecoverBefore: true) == 960)
    }

    @Test("displayRestoreGraceSeconds is immediate on clean or closed window, 5 s on drop")
    func restoreGraceSeconds() {
        #expect(HostDisplayController.displayRestoreGraceSeconds(clean: true, closedSharedWindow: false) == 0)
        #expect(HostDisplayController.displayRestoreGraceSeconds(clean: false, closedSharedWindow: true) == 0)
        #expect(HostDisplayController.displayRestoreGraceSeconds(clean: false, closedSharedWindow: false) == 5)
    }

    @Test("pruneAndCheckReapplyBudget enforces 3 re-applies per 60 s sliding window")
    func reapplyBudget() {
        var stamps: [Date] = []
        let t0 = Date(timeIntervalSinceReferenceDate: 1_000)
        #expect(HostDisplayController.pruneAndCheckReapplyBudget(&stamps, now: t0))
        #expect(HostDisplayController.pruneAndCheckReapplyBudget(&stamps, now: t0.addingTimeInterval(10)))
        #expect(HostDisplayController.pruneAndCheckReapplyBudget(&stamps, now: t0.addingTimeInterval(20)))
        #expect(!HostDisplayController.pruneAndCheckReapplyBudget(&stamps, now: t0.addingTimeInterval(30)))
        // Once t0 expires past 60 s, budget opens again.
        #expect(HostDisplayController.pruneAndCheckReapplyBudget(&stamps, now: t0.addingTimeInterval(61)))
        #expect(stamps.count == 3)
    }

    // MARK: - Controller policy & lifecycle tests

    private final class TestHarness: @unchecked Sendable {
        let scope = CaptureScopeState()
        let policyStore: InMemoryAgentPolicyStore
        let agentAccess: AgentAccess
        let auditDir: URL
        let agentAudit: AgentAudit
        let transport: InProcTransport
        let peerTransport: InProcTransport

        var isRunning = true
        var isLive = true
        var hasNoActiveViewer = false
        var isCapturing = true
        var isLocked = false
        var isOffScreen = false

        var refreshLockCount = 0
        var reofferedCount = 0
        var sentDisplayLists: [[WireDisplay]] = []
        var sentSelections: [WireDisplaySelection] = []
        var autoScaleRecovery: (pixels: Int, holdUS: UInt64)?
        var statuses: [String] = []
        var scheduledWork: [(delay: TimeInterval, work: DispatchWorkItem)] = []
        var activeColorMode: ColorMode = .sRGB8
        var hdrEnabled = false
        var suspendCount = 0
        var retryNowCount = 0
        var captureWanted = true
        var nowSeconds: TimeInterval = 100.0

        var controller: HostDisplayController!

        init(viewOnly: Bool = false, isAgent: Bool = false, allowAgentControl: Bool = false) {
            policyStore = InMemoryAgentPolicyStore(allowControl: allowAgentControl, timeLimitMinutes: 60)
            agentAccess = AgentAccess(store: policyStore, localHIDAge: { .infinity }, notify: { $0() })
            auditDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("glassact-display-tests-\(UUID().uuidString)")
            agentAudit = AgentAudit(directory: auditDir)
            let link = InProcLink()
            transport = link.a
            peerTransport = link.b
            let peer = QUICTransport.PeerCertificate(
                fingerprint: "0011223344556677", commonName: isAgent ? "glassact-agent" : "glassact-viewer")
            agentAccess.beginSession(transportID: ObjectIdentifier(transport), peer: peer,
                                     viewOnly: viewOnly, isAgent: isAgent)
            if isAgent {
                _ = agentAccess.agentState(transportID: ObjectIdentifier(transport), active: true, label: "tester")
            }

            controller = HostDisplayController(
                captureScope: scope,
                agentAccess: agentAccess,
                agentAudit: agentAudit,
                environment: HostDisplayController.Environment(
                    isRunning: { [weak self] in self?.isRunning ?? false },
                    isLiveSession: { [weak self] t in (self?.isLive ?? false) && t === self?.transport },
                    activeTransport: { [weak self] in (self?.isLive ?? false) ? self?.transport : nil },
                    hasNoActiveViewer: { [weak self] in self?.hasNoActiveViewer ?? false },
                    isCapturing: { [weak self] in self?.isCapturing ?? false },
                    isScreenLocked: { [weak self] in self?.isLocked ?? false },
                    isSessionOffScreen: { [weak self] in self?.isOffScreen ?? false },
                    refreshScreenLockState: { [weak self] in self?.refreshLockCount += 1 },
                    restartCaptureStream: { _, _, _ in false },
                    retryCaptureNow: { [weak self] in self?.retryNowCount += 1 },
                    displayMayBeBack: {},
                    onScopeChanged: {},
                    runOnEncodeQueue: { block in block() },
                    isLiveEngine: { [weak self] t in t === self?.transport },
                    onCaptureRestartedOnEncodeQueue: { _, _, _ in },
                    setAutoScaleRecoveryOnEncodeQueue: { [weak self] r in self?.autoScaleRecovery = r },
                    updateAutoScaleRecoveryPixelsOnEncodeQueue: { [weak self] px in
                        if self?.autoScaleRecovery != nil { self?.autoScaleRecovery?.pixels = px }
                    },
                    setHostDisplaySizeOnEncodeQueue: { _, _ in },
                    sendDisplayListOnEncodeQueue: { [weak self] list, _ in self?.sentDisplayLists.append(list) },
                    sendDisplaySelectedOnEncodeQueue: { [weak self] sel, _ in self?.sentSelections.append(sel) },
                    sendDisplaySnapshotOnEncodeQueue: { _, _ in },
                    reofferGeometryFinalOnEncodeQueue: { [weak self] _ in self?.reofferedCount += 1 },
                    placePointerOnEncodeQueue: { _ in },
                    disconnectViewer: { _ in },
                    onStatus: { [weak self] s in self?.statuses.append(s) },
                    scheduleMainAfter: { [weak self] delay, work in
                        self?.scheduledWork.append((delay, work))
                    },
                    activeCaptureColorMode: { [weak self] in self?.activeColorMode ?? .sRGB8 },
                    setCaptureColorMode: { [weak self] mode in self?.activeColorMode = mode },
                    displaySupportsHDR: { [weak self] _ in self?.hdrEnabled ?? false },
                    suspendCaptureStream: { [weak self] in self?.suspendCount += 1 },
                    isCaptureWanted: { [weak self] in self?.captureWanted ?? true },
                    monotonicSeconds: { [weak self] in self?.nowSeconds ?? 0 }
                )
            )
        }

        deinit {
            agentAudit.close()
            try? FileManager.default.removeItem(at: auditDir)
        }
    }

    @Test("applyResize during single-window mode settles geometry and re-offers final HELLO")
    func resizeIgnoredDuringSingleWindow() {
        let h = TestHarness()
        h.scope.setSingleWindowID(42)

        h.controller.applyResize(mode: Int(GeometryMode.scale), widthPoints: 1280, heightPoints: 720,
                                 scale: 2, for: h.transport)

        #expect(h.controller.geometrySettled)
        #expect(h.reofferedCount == 1)
        #expect(h.statuses.contains { $0.contains("ignored while sharing a single window") })
    }

    @Test("handleDisplaySelectFromEngine refuses View Only peers immediately on encodeQueue")
    func displaySelectRefusedForViewOnly() {
        let h = TestHarness(viewOnly: true)

        h.controller.handleDisplaySelectFromEngine(displayID: 0, placePointer: false, x: 0, y: 0, transport: h.transport)
        #expect(h.sentDisplayLists.count == 1)
        #expect(h.sentDisplayLists[0].isEmpty)

        h.controller.handleDisplaySelectFromEngine(displayID: 7, placePointer: true, x: 10, y: 20, transport: h.transport)
        #expect(h.sentSelections.count == 1)
        #expect(h.sentSelections[0].requestedID == 7)
        #expect(h.sentSelections[0].status == .notOffered)
    }

    @Test("handleDisplaySelectFromEngine refuses locked agent display switches with .notNow")
    func displaySelectRefusedForLockedAgent() {
        let h = TestHarness(viewOnly: false, isAgent: true, allowAgentControl: true)
        h.isLocked = true

        h.controller.handleDisplaySelectFromEngine(displayID: 5, placePointer: false, x: 0, y: 0, transport: h.transport)
        #expect(h.sentSelections.count == 1)
        #expect(h.sentSelections[0].status == .notNow)
    }

    @Test("handleDisplaySelect main-thread gates handle single-window, locked list subscription, and missing filter")
    func displaySelectMainThreadGates() {
        let h = TestHarness()
        h.scope.setSingleWindowID(99)

        h.controller.handleDisplaySelect(0, pointer: nil, for: h.transport)
        #expect(h.sentDisplayLists.count == 1)
        #expect(h.sentDisplayLists[0].isEmpty)
        #expect(!h.controller.viewerWantsDisplayList)

        h.controller.handleDisplaySelect(3, pointer: nil, for: h.transport)
        #expect(h.sentSelections.count == 1)
        #expect(h.sentSelections[0].status == .notNow)

        // Full display while locked: id 0 records subscription and sends empty list without enumerating.
        h.scope.setSingleWindowID(0)
        h.isLocked = true
        h.controller.handleDisplaySelect(0, pointer: nil, for: h.transport)
        #expect(h.controller.viewerWantsDisplayList)
        #expect(h.sentDisplayLists.count == 2)
        #expect(h.sentDisplayLists[1].isEmpty)

        // Unlocked, full display, no capture filter: non-zero display pick refuses with .notNow.
        h.isLocked = false
        h.controller.handleDisplaySelect(3, pointer: nil, for: h.transport)
        #expect(h.sentSelections.count == 2)
        #expect(h.sentSelections[1].status == .notNow)
    }

    @Test("auto-scale pressure halves >= 1920px capture, ignores small/window captures, and doubles hold on flap")
    func autoScalePressureAndBackoff() {
        let h = TestHarness()
        // Small capture (< 1920) is ignored
        h.scope.setGeometry(origin: .zero, pixelScale: 2, captureWidth: 1440, captureHeight: 900)
        h.controller.handleScalePressureConstrained(why: "test small")
        #expect(!h.controller.autoScaledDown)

        // Single window is ignored
        h.scope.setGeometry(origin: .zero, pixelScale: 2, captureWidth: 3840, captureHeight: 2160)
        h.scope.setSingleWindowID(12)
        h.controller.handleScalePressureConstrained(why: "test window")
        #expect(!h.controller.autoScaledDown)

        // Full display >= 1920 engages rung and arms 60 s recovery
        h.scope.setSingleWindowID(0)
        h.controller.handleScalePressureConstrained(why: "thin link")
        #expect(h.controller.autoScaledDown)
        #expect(h.controller.captureModified)
        #expect(h.controller.autoScaleRecoverHoldS == 60)
        #expect(h.autoScaleRecovery?.pixels == 3840 * 2160)
        #expect(h.autoScaleRecovery?.holdUS == 60_000_000)

        // Recovery clears rung and marks recovered
        h.controller.handleScaleRecovery(why: "headroom")
        #expect(!h.controller.autoScaledDown)
        #expect(h.autoScaleRecovery == nil)

        // Second pressure (flap) doubles recovery hold to 120 s
        h.controller.handleScalePressureConstrained(why: "thin again")
        #expect(h.controller.autoScaledDown)
        #expect(h.controller.autoScaleRecoverHoldS == 120)
        #expect(h.autoScaleRecovery?.holdUS == 120_000_000)

        // resetCaptureState restores defaults
        h.controller.resetCaptureState()
        #expect(!h.controller.autoScaledDown)
        #expect(!h.controller.captureModified)
        #expect(!h.controller.geometrySettled)
        #expect(h.controller.autoScaleRecoverHoldS == 60)
        #expect(h.autoScaleRecovery == nil)
    }

    @Test("scheduleRestore runs immediately on clean/closed window and delays 5 s with cancellation on drop")
    func scheduleRestoreGraceAndCancellation() {
        let h = TestHarness()
        h.isLive = false
        h.hasNoActiveViewer = true

        // Clean disconnect with active single window restores immediately without timer.
        var restoreCalls = 0
        h.controller.scheduleRestore(
            clean: true,
            windowState: .init(singleWindowID: 77, hasOriginalWindowFrame: true, hasSavedDisplayFilter: false),
            onPerformWindowRestore: { restoreCalls += 1; return nil }
        )
        #expect(restoreCalls == 1)
        #expect(h.scheduledWork.isEmpty)

        // Closed shared window (singleWindowID == 0, hasSavedDisplayFilter == true) restores immediately even if dirty.
        h.controller.scheduleRestore(
            clean: false,
            windowState: .init(singleWindowID: 0, hasOriginalWindowFrame: false, hasSavedDisplayFilter: true),
            onPerformWindowRestore: { restoreCalls += 1; return nil }
        )
        #expect(restoreCalls == 2)
        #expect(h.scheduledWork.isEmpty)

        // Unexpected drop with active window schedules a 5 s work item.
        h.controller.scheduleRestore(
            clean: false,
            windowState: .init(singleWindowID: 77, hasOriginalWindowFrame: false, hasSavedDisplayFilter: false),
            onPerformWindowRestore: { restoreCalls += 1; return nil }
        )
        #expect(restoreCalls == 2)
        #expect(h.scheduledWork.count == 1)
        #expect(h.scheduledWork[0].delay == 5.0)

        // Cancelling (as on viewer reconnect) prevents the restore from executing.
        h.controller.cancelPendingRestore()
        #expect(h.scheduledWork[0].work.isCancelled)

        // Without cancel, performing the work item executes the restore.
        h.controller.scheduleRestore(
            clean: false,
            windowState: .init(singleWindowID: 77, hasOriginalWindowFrame: false, hasSavedDisplayFilter: false),
            onPerformWindowRestore: { restoreCalls += 1; return nil }
        )
        #expect(h.scheduledWork.count == 2)
        h.scheduledWork[1].work.perform()
        #expect(restoreCalls == 3)
    }

    @Test("effectiveColorMode clamps HDR on SDR displays and single-window mode, and passes through lower tiers")
    func effectiveColorModeClampingAndSessionReset() {
        let h = TestHarness()

        // SDR display clamps p3HDR10 -> p3_10, leaves lower modes unchanged.
        h.hdrEnabled = false
        #expect(h.controller.effectiveColorMode(for: .p3HDR10) == .p3_10)
        #expect(h.controller.effectiveColorMode(for: .p3_10) == .p3_10)
        #expect(h.controller.effectiveColorMode(for: .p3_8) == .p3_8)
        #expect(h.controller.effectiveColorMode(for: .sRGB8) == .sRGB8)

        // HDR full display allows p3HDR10.
        h.hdrEnabled = true
        #expect(h.controller.effectiveColorMode(for: .p3HDR10) == .p3HDR10)

        // Single-window mode clamps p3HDR10 -> p3_10 even on an HDR display.
        h.scope.setSingleWindowID(99)
        #expect(h.controller.effectiveColorMode(for: .p3HDR10) == .p3_10)
        #expect(h.controller.effectiveColorMode(for: .p3_10) == .p3_10)
        h.scope.setSingleWindowID(0)
        #expect(h.controller.effectiveColorMode(for: .p3HDR10) == .p3HDR10)

        // handleColorModeRequestFromEngine sets requestedColorMode, settles geometry, and re-offers final HELLO.
        h.controller.handleColorModeRequestFromEngine(.p3_10, transport: h.transport)
        let done = DispatchSemaphore(value: 0)
        DispatchQueue.main.async { done.signal() }
        _ = done.wait(timeout: .now() + 2)
        #expect(h.controller.requestedColorMode == .p3_10)
        #expect(h.controller.geometrySettled)
        #expect(h.reofferedCount == 1)

        // endSession resets requestedColorMode to sRGB8 and clears geometrySettled so a warm
        // Host waits for the next Viewer's HELLO_OK geometry instead of prematurely advertising geometryFinal.
        h.controller.endSession()
        #expect(h.controller.requestedColorMode == .sRGB8)
        #expect(!h.controller.geometrySettled)
    }

    @Test("idle post-disconnect restore suspends capture without throwaway restart, and reconnect honours virtual-display settle window")
    func idleDisconnectSuspendsAndReconnectHonoursSettleWindow() {
        let h = TestHarness()
        h.scope.setGeometry(origin: .zero, pixelScale: 2, captureWidth: 3840, captureHeight: 2160)
        h.activeColorMode = .p3_8
        h.controller.handleScalePressureConstrained(why: "engage captureModified")
        #expect(h.controller.captureModified)

        // Viewer disconnects cleanly with no active recording (`captureWanted == false`).
        h.isLive = false
        h.hasNoActiveViewer = true
        h.captureWanted = false
        h.controller.restoreToNative(status: "viewer gone — display/capture restored to native")

        #expect(h.suspendCount == 1)
        #expect(h.retryNowCount == 0, "must not start a throwaway native stream while nobody is watching")
        #expect(h.scheduledWork.isEmpty)
        #expect(h.activeColorMode == .sRGB8)
        #expect(h.controller.needsNativeCaptureOnNextViewer)

        // Simulate virtual-display teardown timestamp at t = 100.0 s, then a viewer
        // reconnecting 0.2 s later (inside the 0.5 s WindowServer settle window).
        h.nowSeconds = 100.0
        h.controller.recordVirtualDisplayTeardownForTesting()
        #expect(h.suspendCount == 2)
        #expect(h.scope.snapshot().captureWidth == 0)

        h.nowSeconds = 100.2
        h.isLive = true
        h.hasNoActiveViewer = false
        h.captureWanted = true
        #expect(h.controller.prepareNativeDisplayOnSessionReadyIfNeeded())
        #expect(h.retryNowCount == 0, "waits out remaining 0.3 s virtual-display settle window")
        #expect(h.scheduledWork.count == 1)
        #expect(abs(h.scheduledWork[0].delay - 0.3) < 0.001)

        // Once the settle timer fires, native capture rebuilds and clears the pending flag.
        h.nowSeconds = 100.5
        h.scheduledWork[0].work.perform()
        #expect(h.retryNowCount == 1)
        #expect(!h.controller.needsNativeCaptureOnNextViewer)
        #expect(!h.controller.prepareNativeDisplayOnSessionReadyIfNeeded())

        // Reconnecting >= 0.5 s after virtual-display teardown rebuilds immediately with no timer.
        h.scheduledWork.removeAll()
        h.controller.recordVirtualDisplayTeardownForTesting()
        h.nowSeconds = 101.2
        #expect(h.controller.prepareNativeDisplayOnSessionReadyIfNeeded())
        #expect(h.scheduledWork.isEmpty)
        #expect(h.retryNowCount == 2)
        #expect(!h.controller.needsNativeCaptureOnNextViewer)

        // `resetCaptureState()` (idle stop at +1 s) clears pending teardown state cleanly.
        h.controller.recordVirtualDisplayTeardownForTesting()
        #expect(h.controller.needsNativeCaptureOnNextViewer)
        h.controller.resetCaptureState()
        #expect(!h.controller.needsNativeCaptureOnNextViewer)
    }

    @Test("VirtualDisplay retry wake cancels delayed DispatchWorkItem and fires action once across orderings")
    @MainActor
    func virtualDisplayRetryWakeFiresOnceAndHonorsGeneration() async {
        let h = TestHarness()
        defer { try? FileManager.default.removeItem(at: h.auditDir) }

        // (a) Notification arrives BEFORE timer fires: cancels scheduled work AND executes action once.
        var firesA = 0
        let workA = h.controller.armVirtualDisplayRetry(generation: 7, delay: 0.100) { firesA += 1 }
        let wokeA = h.controller.triggerVirtualDisplayWakeIfMatching(
            display: 42, flags: [.addFlag], virtualDisplayID: 42, expectedGeneration: 7
        )
        #expect(wokeA)
        let deadline = Date().addingTimeInterval(1.0)
        while Date() < deadline {
            if firesA == 1 { break }
            try? await Task.sleep(for: .milliseconds(5))
        }
        #expect(firesA == 1)
        #expect(workA.isCancelled, "wakeup must cancel the scheduled DispatchWorkItem")
        workA.perform()
        #expect(firesA == 1)

        // (b) Timer fires BEFORE wake notification: action executes once, late wake is a no-op.
        var firesB = 0
        let workB = h.controller.armVirtualDisplayRetry(generation: 8, delay: 0.016) { firesB += 1 }
        workB.perform()
        #expect(firesB == 1)
        let wokeB = h.controller.triggerVirtualDisplayWakeIfMatching(
            display: 42, flags: [.setModeFlag], virtualDisplayID: 42, expectedGeneration: 8
        )
        #expect(!wokeB)
        #expect(firesB == 1)

        // (c) Generation supersession: stale generation mismatch never fires or clobbers the newer wake.
        var firesC = 0
        _ = h.controller.armVirtualDisplayRetry(generation: 10, delay: 0.100) { firesC += 1 }
        let staleWake = h.controller.triggerVirtualDisplayWakeIfMatching(
            display: 42, flags: [.addFlag], virtualDisplayID: 42, expectedGeneration: 9
        )
        #expect(!staleWake && firesC == 0)
    }
}
