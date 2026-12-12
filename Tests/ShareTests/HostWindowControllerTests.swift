import CoreGraphics
import Foundation
import GlassActCore
import GlassActShare
import GlassActTransport
import GlassActWire
import Testing

@Suite("HostWindowController")
struct HostWindowControllerTests {
    // MARK: - Pure candidate filtering, sizing, and AX matching tests

    @Test("filterAndSortCandidates excludes own PID, non-zero layers, tiny windows, and untitled off-screen windows")
    func candidateFilteringAndSorting() {
        let ownPID: pid_t = 100
        let candidates: [HostWindowController.WindowCandidate] = [
            // Own process — excluded
            .init(windowID: 1, ownerPID: ownPID, windowLayer: 0,
                  frame: CGRect(x: 0, y: 0, width: 800, height: 600), isOnScreen: true, title: "Glass Act"),
            // System chrome (layer != 0) — excluded
            .init(windowID: 2, ownerPID: 200, windowLayer: 25,
                  frame: CGRect(x: 0, y: 0, width: 1440, height: 100), isOnScreen: true, title: "Menu Bar"),
            // Tiny (< 80x80) — excluded
            .init(windowID: 3, ownerPID: 200, windowLayer: 0,
                  frame: CGRect(x: 0, y: 0, width: 79, height: 200), isOnScreen: true, title: "Tiny"),
            // Untitled off-screen plumbing — excluded
            .init(windowID: 4, ownerPID: 200, windowLayer: 0,
                  frame: CGRect(x: 0, y: 0, width: 600, height: 400), isOnScreen: false, title: ""),
            // Titled off-screen — included, sorted AFTER on-screen
            .init(windowID: 5, ownerPID: 201, windowLayer: 0,
                  frame: CGRect(x: 0, y: 0, width: 1920, height: 1080), isOnScreen: false, title: "Hidden Large"),
            // Smaller on-screen, untitled — included (on-screen may be untitled)
            .init(windowID: 6, ownerPID: 202, windowLayer: 0,
                  frame: CGRect(x: 0, y: 0, width: 400, height: 300), isOnScreen: true, title: ""),
            // Larger on-screen — should come FIRST
            .init(windowID: 7, ownerPID: 203, windowLayer: 0,
                  frame: CGRect(x: 0, y: 0, width: 1200, height: 800), isOnScreen: true, title: "Editor"),
            // Smaller titled off-screen — should come LAST
            .init(windowID: 8, ownerPID: 204, windowLayer: 0,
                  frame: CGRect(x: 0, y: 0, width: 300, height: 200), isOnScreen: false, title: "Hidden Small"),
        ]

        let result = HostWindowController.filterAndSortCandidates(candidates, ownPID: ownPID)
        #expect(result.map(\.windowID) == [7, 6, 5, 8])
    }

    @Test("filterAndSortCandidates caps results to 24 windows")
    func candidateCap() {
        let candidates = (1...40).map { i in
            HostWindowController.WindowCandidate(
                windowID: UInt32(i),
                ownerPID: 500,
                windowLayer: 0,
                frame: CGRect(x: 0, y: 0, width: 100 + i * 10, height: 100),
                isOnScreen: true,
                title: "Window \(i)"
            )
        }
        let result = HostWindowController.filterAndSortCandidates(candidates, ownPID: 1)
        #expect(result.count == HostWindowController.WindowCandidate.maxEnumeratedWindows)
        #expect(result.first?.windowID == 40)
        #expect(result.last?.windowID == 17)
    }

    @Test("matchAXWindowIndex enforces 2 pt tolerance, verifies non-empty title, and rejects ambiguity")
    func axWindowExactMatching() {
        let target = CGRect(x: 100, y: 200, width: 800, height: 600)

        // Tolerance: < 2 pt matches, >= 2 pt fails
        let near = [HostWindowController.AXWindowCandidate(frame: CGRect(x: 101.5, y: 198.5, width: 801.0, height: 599.0), title: "Doc")]
        #expect(HostWindowController.matchAXWindowIndex(targetFrame: target, expectedTitle: "Doc", candidates: near) == 0)

        let tooFar = [HostWindowController.AXWindowCandidate(frame: CGRect(x: 102.0, y: 200, width: 800, height: 600), title: "Doc")]
        #expect(HostWindowController.matchAXWindowIndex(targetFrame: target, expectedTitle: "Doc", candidates: tooFar) == nil)

        // Sole frame match with mismatched expected title must be rejected
        #expect(HostWindowController.matchAXWindowIndex(targetFrame: target, expectedTitle: "Other", candidates: near) == nil)

        // Overlapping identical frames disambiguated by title
        let overlapping: [HostWindowController.AXWindowCandidate] = [
            .init(frame: target, title: "Alpha"),
            .init(frame: target, title: "Beta"),
        ]
        #expect(HostWindowController.matchAXWindowIndex(targetFrame: target, expectedTitle: "Beta", candidates: overlapping) == 1)

        // Ambiguous without title (or duplicate title) returns nil
        #expect(HostWindowController.matchAXWindowIndex(targetFrame: target, expectedTitle: nil, candidates: overlapping) == nil)
        let dupTitle: [HostWindowController.AXWindowCandidate] = [
            .init(frame: target, title: "Same"),
            .init(frame: target, title: "Same"),
        ]
        #expect(HostWindowController.matchAXWindowIndex(targetFrame: target, expectedTitle: "Same", candidates: dupTitle) == nil)
    }

    @Test("windowCapturePixelSize scales and rounds down to even >= 2")
    func windowPixelSizing() {
        let size = HostWindowController.windowCapturePixelSize(
            contentRect: CGRect(x: 10, y: 20, width: 333.5, height: 221.5),
            pointPixelScale: 2.0
        )
        #expect(size.width == 666)
        #expect(size.height == 442)

        let tiny = HostWindowController.windowCapturePixelSize(
            contentRect: CGRect(x: 0, y: 0, width: 0.5, height: 0.5),
            pointPixelScale: 1.0
        )
        #expect(tiny.width == 2)
        #expect(tiny.height == 2)
    }

    // MARK: - Controller policy & permission gate tests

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
        var isLocked = false
        var isOffScreen = false
        var hasScreenCaptureAccess = true

        var refreshLockCount = 0
        var permissionProblemCount = 0
        var sentWindowLists: [[WireWindow]] = []
        var statuses: [String] = []
        var restoredReasons: [String] = []

        var controller: HostWindowController!

        init(viewOnly: Bool = false, isAgent: Bool = false, allowAgentControl: Bool = false) {
            policyStore = InMemoryAgentPolicyStore(allowControl: allowAgentControl, timeLimitMinutes: 60)
            agentAccess = AgentAccess(store: policyStore, localHIDAge: { .infinity }, notify: { $0() })
            auditDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("glassact-window-tests-\(UUID().uuidString)")
            agentAudit = AgentAudit(directory: auditDir)
            let link = InProcLink()
            transport = link.a
            peerTransport = link.b
            let peer = QUICTransport.PeerCertificate(
                fingerprint: "8899aabbccddeeff", commonName: isAgent ? "glassact-agent" : "glassact-viewer")
            agentAccess.beginSession(transportID: ObjectIdentifier(transport), peer: peer,
                                     viewOnly: viewOnly, isAgent: isAgent)
            if isAgent {
                _ = agentAccess.agentState(transportID: ObjectIdentifier(transport), active: true, label: "bot")
            }

            controller = HostWindowController(
                captureScope: scope,
                agentAccess: agentAccess,
                agentAudit: agentAudit,
                environment: HostWindowController.Environment(
                    isRunning: { [weak self] in self?.isRunning ?? false },
                    isLiveSession: { [weak self] t in (self?.isLive ?? false) && t === self?.transport },
                    isScreenLocked: { [weak self] in self?.isLocked ?? false },
                    isSessionOffScreen: { [weak self] in self?.isOffScreen ?? false },
                    refreshScreenLockState: { [weak self] in self?.refreshLockCount += 1 },
                    hasScreenCaptureAccess: { [weak self] in self?.hasScreenCaptureAccess ?? false },
                    ensureAccessibility: { false },
                    onPermissionProblem: { [weak self] in self?.permissionProblemCount += 1 },
                    onScopeChanged: {},
                    onRefreshTextFocusGate: {},
                    runOnEncodeQueue: { block in block() },
                    isLiveEngine: { [weak self] t in t === self?.transport },
                    sendWindowListOnEncodeQueue: { [weak self] list, _ in self?.sentWindowLists.append(list) },
                    currentLastFilter: { nil },
                    setLastFilter: { _ in },
                    invalidateVirtualDisplayRequests: {},
                    restartCapture: { _, _, _, _, _ in false },
                    restoreDisplayAfterWindow: { [weak self] _, reason in self?.restoredReasons.append(reason) },
                    onStatus: { [weak self] s in self?.statuses.append(s) }
                )
            )
        }

        deinit {
            agentAudit.close()
            try? FileManager.default.removeItem(at: auditDir)
        }
    }

    @Test("handleWindowSelectFromEngine refuses locked screen and View Only immediately on encodeQueue")
    func windowSelectEngineGates() {
        let lockedHarness = TestHarness()
        lockedHarness.isLocked = true
        lockedHarness.controller.handleWindowSelectFromEngine(0, transport: lockedHarness.transport)
        #expect(lockedHarness.sentWindowLists.count == 1)
        #expect(lockedHarness.sentWindowLists[0].isEmpty)

        lockedHarness.controller.handleWindowSelectFromEngine(42, transport: lockedHarness.transport)
        #expect(lockedHarness.sentWindowLists.count == 1) // non-zero pick does not send list
        #expect(lockedHarness.statuses.contains { $0.contains("window select 42 refused") })

        let viewOnlyHarness = TestHarness(viewOnly: true)
        viewOnlyHarness.controller.handleWindowSelectFromEngine(0, transport: viewOnlyHarness.transport)
        #expect(viewOnlyHarness.sentWindowLists.count == 1)
        #expect(viewOnlyHarness.sentWindowLists[0].isEmpty)
    }

    @Test("handleWindowSelect refuses when Screen Recording access is missing and notifies setup")
    func windowSelectWithoutScreenRecording() {
        let h = TestHarness()
        h.hasScreenCaptureAccess = false

        h.controller.handleWindowSelect(0, for: h.transport)
        #expect(h.permissionProblemCount == 1)
        #expect(h.sentWindowLists.count == 1)
        #expect(h.sentWindowLists[0].isEmpty)
        #expect(h.statuses.contains { $0.contains("needs Screen Recording") })
    }

    @Test("handleWindowControlFromEngine blocks locked screen, View Only, and paused agents")
    func windowControlPermissionGates() {
        let locked = TestHarness()
        locked.isLocked = true
        locked.controller.handleWindowControlFromEngine(
            action: WindowAction.resize, width: 800, height: 600, transport: locked.transport)
        #expect(locked.statuses.contains { $0.contains("ignored: the screen is locked") })

        let agentLocked = TestHarness(isAgent: true, allowAgentControl: true)
        agentLocked.isLocked = true
        agentLocked.controller.handleWindowControlFromEngine(
            action: WindowAction.endSession, width: 0, height: 0, transport: agentLocked.transport)
        #expect(agentLocked.restoredReasons.isEmpty)

        let viewOnly = TestHarness(viewOnly: true)
        viewOnly.controller.handleWindowControl(WindowAction.endSession, width: 0, height: 0, for: viewOnly.transport)
        #expect(viewOnly.restoredReasons.isEmpty)
    }

    @Test("resetForStop and clearWindowForClosedSession keep pinnedAXWindow and singleWindowID clean")
    func resetAndClearState() {
        let h = TestHarness()
        #expect(h.controller.singleWindowID == 0)
        #expect(h.controller.pinnedAXWindow == nil)
        #expect(!h.controller.restoreState.needsWindowRestore)

        h.controller.clearWindowForClosedSession()
        #expect(h.controller.singleWindowID == 0)
        #expect(h.controller.pinnedAXWindow == nil)

        h.controller.resetForStop()
        #expect(h.controller.singleWindowID == 0)
        #expect(h.controller.pinnedAXWindow == nil)
        #expect(h.controller.savedDisplayFilter == nil)
    }
}
