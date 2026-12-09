import Foundation
import Testing
@testable import GlassActCore
import GlassActWire

/// Control bytes and resets are authorized by the transport that delivered
/// them, not by whichever session happens to be current when a queued block
/// runs (`HostControlDelivery`).
@Suite struct HostControlDeliveryTests {
    static func running(on transport: CaptureTransport) -> HostEngine {
        let host = HostEngine(width: 64, height: 64, transport: transport)
        host.start(nowUS: 0)
        host.handleControl(Data(ControlMessage.helloOK(ver: WireVersion.current, caps: 0, geoMode: 0,
                                                       geoWidth: 0, geoHeight: 0, geoScale: 0).encoded()),
                           nowUS: 1_000)
        return host
    }

    /// Viewer A's control callback fires and is delayed before reaching
    /// `encodeQueue`; Viewer B is adopted and handshakes; A's bytes arrive now.
    /// Nothing from A may reach B's engine or handlers.
    @Test func anEarlierViewersDelayedBytesNeverReachTheNewViewersEngine() {
        let tA = CaptureTransport(), tB = CaptureTransport()
        let delayedFromA: [Data] = [
            Data(ControlMessage.input(kind: 5, x: 0, y: 0, a: 36, b: 0).encoded()),
            Data(ControlMessage.clipboard(format: 1, data: Array("from-a".utf8)).encoded()),
            Data(ControlMessage.displaySelect(displayID: 2, placePointer: false, pointerX: 0, pointerY: 0).encoded()),
            Data(ControlMessage.displaySnapshotRequest(maxSide: 480).encoded()),
            Data(ControlMessage.uiTreeRequest(requestID: 9, windowID: 0, maxNodes: 100).encoded()),
        ]
        var engine: HostEngine? = Self.running(on: tA)
        var sessionTransport: AnyObject? = tA

        let engineB = Self.running(on: tB)
        var heardByB: [String] = []
        engineB.onInput = { k, _, _, _, _ in heardByB.append("input \(k)") }
        engineB.onClipboard = { _, _ in heardByB.append("clipboard") }
        engineB.onDisplaySelect = { id, _, _, _ in heardByB.append("display \(id)") }
        engineB.onDisplaySnapshotRequest = { side in heardByB.append("snapshot \(side)") }
        engineB.onUITreeRequest = { id, _, _ in heardByB.append("uitree \(id)") }
        engine = engineB
        sessionTransport = tB

        for bytes in delayedFromA {
            HostControlDelivery.engine(current: engine, sessionTransport: sessionTransport, deliveredBy: tA)?
                .handleControl(bytes, nowUS: 2_000)
        }
        #expect(heardByB.isEmpty)
        #expect(HostControlDelivery.engine(current: engine, sessionTransport: sessionTransport, deliveredBy: tA) == nil)

        // B's own messages still reach B.
        HostControlDelivery.engine(current: engine, sessionTransport: sessionTransport, deliveredBy: tB)?
            .handleControl(Data(ControlMessage.displaySelect(displayID: 3, placePointer: false,
                                                             pointerX: 0, pointerY: 0).encoded()),
                           nowUS: 3_000)
        #expect(heardByB == ["display 3"])
    }

    /// An in-session geometry rebuild replaces the engine on the SAME
    /// transport: bytes from that transport transparently flow to the new
    /// engine, while the superseded engine is rejected if checked against it.
    @Test func inSessionRebuildOnSameTransportKeepsReceivingBytes() {
        let tB = CaptureTransport()
        let first = Self.running(on: tB)
        let rebuilt = Self.running(on: tB)
        var seen: [UInt16] = []
        rebuilt.onDisplaySnapshotRequest = { seen.append($0) }

        #expect(HostControlDelivery.engine(current: rebuilt, sessionTransport: tB, deliveredBy: tB) === rebuilt)
        #expect(first.isBound(to: tB) && rebuilt.isBound(to: tB))
        HostControlDelivery.engine(current: rebuilt, sessionTransport: tB, deliveredBy: tB)?
            .handleControl(Data(ControlMessage.displaySnapshotRequest(maxSide: 320).encoded()), nowUS: 2_000)
        #expect(seen == [320])
    }

    @Test func anEngineNotBoundToTheDeliveringTransportReadsNothing() {
        let tA = CaptureTransport(), tB = CaptureTransport()
        let engineA = Self.running(on: tA)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: tB, deliveredBy: tB) == nil)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: tB, deliveredBy: tA) == nil)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: tA, deliveredBy: tB) == nil)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: tA, deliveredBy: tA) === engineA)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: tA, deliveredBy: nil) == nil)
        #expect(HostControlDelivery.engine(current: nil, sessionTransport: tA, deliveredBy: tA) == nil)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: nil, deliveredBy: tA) == nil)
    }

    /// Opposite ordering of the cross-session race: `main` switches `HostSessionPolicy`
    /// from View-Only / Agent Viewer A to controlling human Viewer B while A's queued
    /// input block still runs ahead of `encodeQueue`'s teardown (`sessionTransport`
    /// and `engine` still point to A). Because policy is bound to `ObjectIdentifier(transport)`,
    /// A's queued callbacks are denied `.noSession` rather than inheriting B's full control.
    @Test func queuedInputFromRetiringViewOnlySessionCannotInheritNextViewersPolicy() {
        let tA = CaptureTransport(), tB = CaptureTransport()
        let idA = ObjectIdentifier(tA), idB = ObjectIdentifier(tB)
        var policy = HostSessionPolicy()

        // Session A starts as View Only.
        policy.begin(transportID: idA, viewOnly: true, isAgent: false)
        let aViewOnly = policy.admit(transportID: idA, agentInput: false, allowControl: true,
                                     timeLimitMinutes: 60, localHumanActive: { false }).denial
        #expect(aViewOnly == .viewOnly)

        // Main tears down A and immediately begins full-control human session B
        // before `encodeQueue` runs A's queued control block.
        policy.end(transportID: idA)
        policy.begin(transportID: idB, viewOnly: false, isAgent: false)

        // A's queued callbacks arrive carrying `idA`: every single one must fail closed.
        let aInput = policy.admit(transportID: idA, agentInput: false, allowControl: true,
                                  timeLimitMinutes: 60, localHumanActive: { false }).denial
        let aShare = policy.admitShare(transportID: idA, allowControl: true, timeLimitMinutes: 60).denial
        let aRead = policy.admitRead(transportID: idA, allowControl: true, timeLimitMinutes: 60).denial
        let aState = policy.agentState(transportID: idA, active: true, label: "rogue")
        #expect(aInput == .noSession)
        #expect(aShare == .noSession)
        #expect(aRead == .noSession)
        #expect(!aState.accepted)
        #expect(!policy.isAgentDriving(for: idB))
        // A late `end(transportID: idA)` must not clear B's active session.
        let staleEnd = policy.end(transportID: idA)
        #expect(!staleEnd)
        #expect(policy.matches(idB))

        // Session B's own actions still work.
        let bInput = policy.admit(transportID: idB, agentInput: false, allowControl: true,
                                  timeLimitMinutes: 60, localHumanActive: { false }).denial
        let bShare = policy.admitShare(transportID: idB, allowControl: true, timeLimitMinutes: 60).denial
        #expect(bInput == nil)
        #expect(bShare == nil)

        // Downgrading B to View Only immediately blocks share + input on B.
        let downgraded = policy.setViewOnly(true, for: idB)
        let bInputAfter = policy.admit(transportID: idB, agentInput: false, allowControl: true,
                                       timeLimitMinutes: 60, localHumanActive: { false }).denial
        let bShareAfter = policy.admitShare(transportID: idB, allowControl: true, timeLimitMinutes: 60).denial
        #expect(downgraded)
        #expect(bInputAfter == .viewOnly)
        #expect(bShareAfter == .viewOnly)
    }

    /// `UI_TREE_REQUEST` capture-scope enforcement and secure-field redaction.
    @Test func uiTreeScopeIsolatesSingleWindowDisplayBoundsAndSecureFields() {
        let single = UITreeAccessScope.window(42)
        // ID 0 must resolve to the shared window, never the frontmost desktop window.
        #expect(single.resolve(requestedWindowID: 0) == .exactWindow(42))
        #expect(single.resolve(requestedWindowID: 42) == .exactWindow(42))
        // Any other window ID is refused.
        #expect(single.resolve(requestedWindowID: 99) == .refused)

        let display = UITreeAccessScope.display(minX: 0, minY: 0, width: 1920, height: 1080)
        #expect(display.resolve(requestedWindowID: 0)
            == .frontmostOnDisplay(minX: 0, minY: 0, width: 1920, height: 1080))
        #expect(display.resolve(requestedWindowID: 7)
            == .windowOnDisplay(7, minX: 0, minY: 0, width: 1920, height: 1080))
        // Window on primary display intersects; window wholly on second monitor does not.
        #expect(UITreeAccessScope.windowIntersectsDisplay(
            axMinX: 100, axMinY: 100, axWidth: 600, axHeight: 400,
            displayMinX: 0, displayMinY: 0, displayWidth: 1920, displayHeight: 1080))
        #expect(!UITreeAccessScope.windowIntersectsDisplay(
            axMinX: 1920, axMinY: 0, axWidth: 600, axHeight: 400,
            displayMinX: 0, displayMinY: 0, displayWidth: 1920, displayHeight: 1080))
        #expect(!UITreeAccessScope.windowIntersectsDisplay(
            axMinX: .nan, axMinY: 0, axWidth: 600, axHeight: 400,
            displayMinX: 0, displayMinY: 0, displayWidth: 1920, displayHeight: 1080))

        // Secure password fields, unknown focus during Secure Event Input, and
        // AX metadata errors never query `kAXValueAttribute`.
        #expect(!UITreeAccessScope.mayReadValue(subrole: "AXSecureTextField", focused: false, secureInputEnabled: false))
        #expect(!UITreeAccessScope.mayReadValue(subrole: nil, focused: true, secureInputEnabled: true))
        #expect(!UITreeAccessScope.mayReadValue(subrole: nil, focused: nil, secureInputEnabled: true))
        #expect(UITreeAccessScope.mayReadValue(subrole: nil, focused: nil, secureInputEnabled: false))
        #expect(!UITreeAccessScope.mayReadValue(subrole: nil, focused: false, secureInputEnabled: false,
                                                subroleKnown: false, focusedKnown: true))
        #expect(!UITreeAccessScope.mayReadValue(subrole: nil, focused: false, secureInputEnabled: false,
                                                subroleKnown: true, focusedKnown: false))
        #expect(UITreeAccessScope.mayReadValue(subrole: nil, focused: false, secureInputEnabled: true))
        #expect(UITreeAccessScope.mayReadValue(subrole: "AXStandardWindow", focused: true, secureInputEnabled: false))
    }

    /// View-Only agents still enforce agent restrictions (`allowControl`,
    /// `paused`, time limit) on `admitRead`, while View-Only human viewers may
    /// read the shared surface.
    @Test func viewOnlyDoesNotMaskAgentRestrictionsOnRead() {
        let t = CaptureTransport()
        let tid = ObjectIdentifier(t)
        let t0 = Date(timeIntervalSince1970: 1_000)
        var policy = HostSessionPolicy()

        // View-Only headless agent: control off / paused / expired must all deny admitRead.
        policy.begin(transportID: tid, viewOnly: true, isAgent: true, now: t0)
        let allowedRead = policy.admitRead(transportID: tid, allowControl: true, timeLimitMinutes: 15, now: t0).denial
        #expect(allowedRead == nil)
        let controlOffRead = policy.admitRead(transportID: tid, allowControl: false, timeLimitMinutes: 15, now: t0).denial
        #expect(controlOffRead == .controlOff)

        policy.pause("paused by host")
        let pausedRead = policy.admitRead(transportID: tid, allowControl: true, timeLimitMinutes: 15, now: t0).denial
        #expect(pausedRead == .paused("paused by host"))

        policy.resume(now: t0)
        let expiredRes = policy.admitRead(transportID: tid, allowControl: true, timeLimitMinutes: 15,
                                          now: t0.addingTimeInterval(15 * 60 + 1))
        #expect(expiredRes.expired)
        if case .paused = expiredRes.denial { /* expected */ } else {
            Issue.record("expected expired pause denial, got \(String(describing: expiredRes.denial))")
        }

        // View-Only human viewer (no agent driving) may still read when allowControl is false.
        policy.begin(transportID: tid, viewOnly: true, isAgent: false, now: t0)
        let humanRead = policy.admitRead(transportID: tid, allowControl: false, timeLimitMinutes: 15, now: t0).denial
        #expect(humanRead == nil)
    }

    /// An embedded agent toggling `AGENT_STATE(false)` → `AGENT_STATE(true)`
    /// cannot clear a host-imposed pause or reset the accumulated time limit.
    @Test func agentStateToggleCannotClearHostPauseOrResetTimeLimit() {
        let t = CaptureTransport()
        let tid = ObjectIdentifier(t)
        let t0 = Date(timeIntervalSince1970: 2_000)
        var policy = HostSessionPolicy()

        policy.begin(transportID: tid, viewOnly: false, isAgent: false, now: t0)
        _ = policy.agentState(transportID: tid, active: true, label: "claude", now: t0)

        // Host pauses agent; toggling inactive → active must NOT clear pause.
        policy.pause("host paused")
        _ = policy.agentState(transportID: tid, active: false, label: "", now: t0.addingTimeInterval(10))
        _ = policy.agentState(transportID: tid, active: true, label: "claude", now: t0.addingTimeInterval(20))
        let stillPaused = policy.admit(transportID: tid, agentInput: true, allowControl: true,
                                       timeLimitMinutes: 15, localHumanActive: { false },
                                       now: t0.addingTimeInterval(25)).denial
        #expect(stillPaused == .paused("host paused"))

        // Explicit host resume clears pause and resets accumulated budget.
        policy.resume(now: t0.addingTimeInterval(30))
        // 10 min active, pause via agentState(false) for 5 min, then 6 min active → 16 min total > 15 min limit.
        _ = policy.agentState(transportID: tid, active: false, label: "", now: t0.addingTimeInterval(30 + 600))
        _ = policy.agentState(transportID: tid, active: true, label: "claude", now: t0.addingTimeInterval(30 + 900))
        let beforeLimit = policy.admit(transportID: tid, agentInput: true, allowControl: true,
                                       timeLimitMinutes: 15, localHumanActive: { false },
                                       now: t0.addingTimeInterval(30 + 900 + 299)).denial
        #expect(beforeLimit == nil)
        let afterLimit = policy.admit(transportID: tid, agentInput: true, allowControl: true,
                                      timeLimitMinutes: 15, localHumanActive: { false },
                                      now: t0.addingTimeInterval(30 + 900 + 301))
        #expect(afterLimit.expired)
        if case .paused = afterLimit.denial { /* expected */ } else {
            Issue.record("expected accumulated time-limit pause, got \(String(describing: afterLimit.denial))")
        }
    }

    /// `HostEngine.revokeMedia()` immediately halts outbound pixels and cursor
    /// updates during the disconnect grace while still allowing the close notice.
    @Test func revokeMediaStopsPixelsAndCursorWhileAllowingCloseNotice() {
        let t = CaptureTransport()
        let host = HostEngine(width: 64, height: 64, transport: t)
        host.start(nowUS: 0)
        host.handleControl(Data(ControlMessage.helloOK(ver: WireVersion.current, caps: WireCaps.cursor,
                                                       geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 0).encoded()),
                           nowUS: 1_000)
        host.revokeMedia()
        let controlBefore = t.sentControl.count
        let dgramsBefore = t.sentDatagrams.count
        let videoBefore = t.sentVideo.count

        let pixels = [UInt8](repeating: 0xAA, count: 64 * 64 * 4)
        pixels.withUnsafeBytes { buf in
            host.encodeTick(frame: buf, bytesPerRow: 64 * 4, dirtyRects: nil,
                            captureTimestampUS: 2_000, nowUS: 2_000)
        }
        host.publishCursor(x: 10, y: 10, visible: true)
        host.tick(nowUS: 2_000_000)
        #expect(t.sentDatagrams.count == dgramsBefore)
        #expect(t.sentVideo.count == videoBefore)
        #expect(t.sentControl.count == controlBefore)

        // Inbound control bytes after `revokeMedia()` are ignored (never
        // dispatching callbacks or failing the stream during the close grace).
        var inputAfterRevoke = 0
        var failedAfterRevoke = false
        host.onInput = { _, _, _, _, _ in inputAfterRevoke += 1 }
        host.onFailed = { _ in failedAfterRevoke = true }
        host.handleControl(Data(ControlMessage.input(kind: 5, x: 1, y: 0, a: 0, b: 0).encoded()), nowUS: 2_100_000)
        host.handleControl(Data([0x01, 0x01, 0xFF]), nowUS: 2_100_100) // malformed bytes
        #expect(inputAfterRevoke == 0)
        #expect(!failedAfterRevoke)

        // Close notice still sends cleanly so the viewer stops redialling.
        host.sendSharedWindowClosed()
        #expect(t.sentControl.count == controlBefore + 1)
    }

    /// `HostViewerByeSlot` preserves a retiring transport's `VIEWER_BYE` reason
    /// without colliding across transports.
    @Test func viewerByeSlotDeliversReasonOnlyToMatchingRetiringTransport() {
        let tA = CaptureTransport(), tB = CaptureTransport()
        let idA = ObjectIdentifier(tA), idB = ObjectIdentifier(tB)
        var slot = HostViewerByeSlot()

        slot.record(transportID: idA, reason: ViewerBye.disconnected)
        // Wrong transport cannot steal A's reason.
        let wrong = slot.consume(for: idB)
        #expect(wrong == nil)
        // Matching retiring transport consumes it once.
        let first = slot.consume(for: idA)
        let second = slot.consume(for: idA)
        #expect(first == ViewerBye.disconnected)
        #expect(second == nil)
    }

    /// In-session rebuild carries both partial inbound TLV bytes (`deframer`)
    /// and `contentPaused` across `continueSession(from:)`.
    @Test func continueSessionPreservesDeframerAndPausedState() {
        let t = CaptureTransport()
        let first = Self.running(on: t)

        // Pause the first engine, then feed only the first half of an INPUT TLV.
        first.handleControl(Data(ControlMessage.pauseHint(paused: true).encoded()), nowUS: 2_000)
        #expect(first.contentPaused)

        let fullInput = ControlMessage.input(kind: 5, x: 42, y: 0, a: 0, b: 0).encoded()
        let split = fullInput.count / 2
        first.handleControl(Data(fullInput[..<split]), nowUS: 2_100)

        // Swap to a rebuilt engine on the same transport.
        let rebuilt = HostEngine(width: 128, height: 128, transport: t, startFrameSeq: first.currentFrameSeq)
        rebuilt.continueSession(from: first)
        #expect(rebuilt.contentPaused)

        var heardKeys: [Int] = []
        var pauseChanges: [Bool] = []
        rebuilt.onInput = { _, x, _, _, _ in heardKeys.append(x) }
        rebuilt.onPausedChanged = { pauseChanges.append($0) }
        rebuilt.start(nowUS: 2_200)

        // Feed the remaining half of the split TLV + a resume PAUSE_HINT(false).
        rebuilt.handleControl(Data(fullInput[split...]), nowUS: 2_300)
        rebuilt.handleControl(Data(ControlMessage.pauseHint(paused: false).encoded()), nowUS: 2_400)

        #expect(rebuilt.state != .failed)
        #expect(heardKeys == [42])
        #expect(!rebuilt.contentPaused)
        #expect(pauseChanges == [false])
    }

    /// Pre-validated control delivery (`handleControlMessage` / `handleControlStreamMalformed`,
    /// used when inbound wire parsing runs inside the sandboxed network service, #35)
    /// drives handshake, input, pause, clipboard, ping/pong, revokeMedia gating, and
    /// malformed teardown identically to `handleControl`.
    @Test func handleControlMessageAndMalformedMatchWirePath() {
        let t = CaptureTransport()
        let host = HostEngine(width: 64, height: 64, transport: t)
        host.start(nowUS: 0)
        #expect(host.state == .helloSent)

        var inputs: [Int] = []
        var clipboards: [String] = []
        var pauseChanges: [Bool] = []
        var viewerNames: [String] = []
        var failReasons: [String] = []
        host.onInput = { _, x, _, _, _ in inputs.append(x) }
        host.onClipboard = { _, bytes in clipboards.append(String(decoding: bytes, as: UTF8.self)) }
        host.onPausedChanged = { pauseChanges.append($0) }
        host.onViewerInfo = { viewerNames.append($0) }
        host.onFailed = { failReasons.append($0) }

        host.handleControlMessage(
            .helloOK(ver: WireVersion.current, caps: 0, geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 0),
            nowUS: 1_000
        )
        #expect(host.state == .running)

        host.handleControlMessage(.viewerInfo(name: "SandboxedPeer"), nowUS: 2_000)
        host.handleControlMessage(.input(kind: 5, x: 77, y: 0, a: 0, b: 0), nowUS: 3_000)
        host.handleControlMessage(.clipboard(format: 1, data: Array("hi".utf8)), nowUS: 4_000)
        host.handleControlMessage(.pauseHint(paused: true), nowUS: 5_000)
        #expect(viewerNames == ["SandboxedPeer"])
        #expect(inputs == [77])
        #expect(clipboards == ["hi"])
        #expect(host.contentPaused)
        #expect(pauseChanges == [true])

        // Malformed signal from sandbox fails the engine cleanly.
        host.handleControlStreamMalformed()
        #expect(host.state == .failed)
        #expect(failReasons.count == 1)

        // Revoked engine ignores late pre-validated controls and malformed notices.
        let t2 = CaptureTransport()
        let revoked = Self.running(on: t2)
        var lateInput = 0
        var lateFail = false
        revoked.onInput = { _, _, _, _, _ in lateInput += 1 }
        revoked.onFailed = { _ in lateFail = true }
        revoked.revokeMedia()
        revoked.handleControlMessage(.input(kind: 5, x: 1, y: 0, a: 0, b: 0), nowUS: 2_000)
        revoked.handleControlStreamMalformed()
        #expect(lateInput == 0)
        #expect(!lateFail)
    }
}
