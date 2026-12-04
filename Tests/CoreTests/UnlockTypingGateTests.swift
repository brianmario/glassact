import Foundation
import Testing
@testable import GlassActCore
import GlassActWire

/// Remote unlock gate (`UnlockTypingGate`), rate-limiting (`UnlockCooldown`),
/// password validation/UTF-16 transcoding (`UnlockPasswordValidation`), and
/// engine wiring for `TEXT_FOCUS` (0x64) and `UNLOCK_TYPE`/`UNLOCK_STATE`
/// (0x67/0x68).
@Suite struct UnlockTypingGateTests {
    private func run(_ screen: (Double) -> UnlockLockScreen, until: Double = 15)
        -> (types: [Double], wakes: [Double], end: UnlockTypingGate.Step?) {
        var gate = UnlockTypingGate(now: 0)
        var types: [Double] = [], wakes: [Double] = [], end: UnlockTypingGate.Step?
        var t: Double = 0
        while t <= until {
            switch gate.step(now: t, screen(t)) {
            case .type: types.append(t)
            case .wakeDisplay: wakes.append(t)
            case .notLocked: end = .notLocked
            case .notReady: end = .notReady
            case .wait, .finished: break
            }
            t = ((t + UnlockTypingGate.interval) * 10).rounded() / 10
        }
        return (types, wakes, end)
    }

    @Test func typesOnceOnlyAfterFieldReadyAndSettled() {
        let r = run { t in UnlockLockScreen(locked: true, displayAwake: true, fieldReady: t >= 0.8) }
        #expect(r.types.count == 1)
        #expect(abs(r.types[0] - (0.8 + UnlockTypingGate.settle)) <= 0.11)
        #expect(r.wakes.isEmpty)
    }

    @Test func fieldMustHoldForSettle() {
        let r = run { t in
            UnlockLockScreen(locked: true, displayAwake: true, fieldReady: t >= 0.2 && !(0.4...0.5).contains(t))
        }
        #expect(r.types.count == 1)
        #expect(r.types[0] >= 0.6 + UnlockTypingGate.settle - 0.01)
    }

    @Test func asleepDisplayIsWokenFirst() {
        let r = run { t in UnlockLockScreen(locked: true, displayAwake: t >= 1.0, fieldReady: t >= 1.3) }
        #expect(r.wakes.first == 0)
        #expect(r.types.count == 1)
        #expect(r.types[0] >= 1.3 + UnlockTypingGate.settle - 0.01)
    }

    /// Fail closed: with no verified `loginwindow` password-field signal, the
    /// gate NEVER falls back to blind typing — it gives up at `deadline`.
    @Test func neverTypesBlindlyWithoutFieldSignal() {
        let r = run { _ in UnlockLockScreen(locked: true, displayAwake: true, fieldReady: false) }
        #expect(r.types.isEmpty)
        #expect(r.end == .notReady)
    }

    /// A stalled main thread whose tick lands at or after `deadline` MUST NOT
    /// type, even if a ready sample was seen earlier.
    @Test func lateTimerPastDeadlineNeverTypes() {
        var gate = UnlockTypingGate(now: 0)
        let first = gate.step(now: 0, UnlockLockScreen(locked: true, displayAwake: true, fieldReady: true))
        #expect(first == .wait)
        // Main thread stalls past the 10 s deadline; next tick arrives at 12 s.
        let late = gate.step(now: 12.0, UnlockLockScreen(locked: true, displayAwake: true, fieldReady: true))
        #expect(late == .notReady)
        #expect(gate.finished)
        let after = gate.step(now: 12.1, UnlockLockScreen(locked: true, displayAwake: true, fieldReady: true))
        #expect(after == .finished)
    }

    @Test func neverAwakeGivesUp() {
        var gate = UnlockTypingGate(now: 0)
        var steps: [UnlockTypingGate.Step] = []
        var t: Double = 0
        while t <= 12 {
            steps.append(gate.step(now: t, UnlockLockScreen(locked: true, displayAwake: false, fieldReady: false)))
            t = ((t + 0.1) * 10).rounded() / 10
        }
        #expect(!steps.contains(.type))
        #expect(steps.contains(.notReady))
        #expect(steps.filter { $0 == .wakeDisplay }.count > 1)
        #expect(steps.last == .finished)
    }

    @Test func unlockedMeanwhileTypesNothing() {
        var gate = UnlockTypingGate(now: 0)
        let s0 = gate.step(now: 0, UnlockLockScreen(locked: true, displayAwake: true, fieldReady: false))
        let s1 = gate.step(now: 0.1, UnlockLockScreen(locked: false, displayAwake: true, fieldReady: true))
        let s2 = gate.step(now: 0.6, UnlockLockScreen(locked: true, displayAwake: true, fieldReady: true))
        #expect(s0 == .wait)
        #expect(s1 == .notLocked)
        #expect(s2 == .finished)
    }

    /// Fast User Switching: when this session is not on console, the gate
    /// refuses immediately with `.notReady` and never types (even if locked
    /// and a field signal is present).
    @Test func offConsoleStopsImmediatelyWithNotReady() {
        var gate = UnlockTypingGate(now: 0)
        let s0 = gate.step(now: 0, UnlockLockScreen(onConsole: false, locked: true, displayAwake: true,
                                                    fieldReady: true))
        #expect(s0 == .notReady)
        #expect(gate.finished)
        let s1 = gate.step(now: 0.5, UnlockLockScreen(onConsole: true, locked: true, displayAwake: true,
                                                      fieldReady: true))
        #expect(s1 == .finished)
    }

    @Test func offConsoleMidWaitStopsWithoutTyping() {
        var gate = UnlockTypingGate(now: 0)
        let s0 = gate.step(now: 0, UnlockLockScreen(onConsole: true, locked: true, displayAwake: true,
                                                    fieldReady: true))
        let s1 = gate.step(now: 0.2, UnlockLockScreen(onConsole: false, locked: true, displayAwake: true,
                                                      fieldReady: true))
        #expect(s0 == .wait)
        #expect(s1 == .notReady)
        #expect(gate.finished)
    }

    /// Exponential backoff (4 s → 8 s → 16 s → 30 s → 60 s), rolling 15-min
    /// cap of 5 attempts, and reset on observed unlock.
    @Test func cooldownAppliesBackoffWindowCapAndResetsOnUnlock() {
        var cd = UnlockCooldown()
        var now = 100.0
        func allowed(_ t: Double) -> Bool { cd.isAllowed(now: t) }
        #expect(allowed(now))

        // Attempt 1 → 4 s backoff
        cd.recordAttempt(now: now)
        #expect(!allowed(now + 3.9))
        #expect(allowed(now + 4.0))

        // Attempt 2 → 8 s backoff
        now += 4.0
        cd.recordAttempt(now: now)
        #expect(!allowed(now + 7.9))
        #expect(allowed(now + 8.0))

        // Attempt 3 → 16 s backoff
        now += 8.0
        cd.recordAttempt(now: now)
        #expect(!allowed(now + 15.9))
        #expect(allowed(now + 16.0))

        // Attempt 4 → 30 s backoff
        now += 16.0
        cd.recordAttempt(now: now)
        #expect(!allowed(now + 29.9))
        #expect(allowed(now + 30.0))

        // Attempt 5 hits the 5-per-15-min rolling window cap even after 60 s.
        now += 30.0
        cd.recordAttempt(now: now)
        #expect(!allowed(now + 120.0))

        // Observed unlock clears both backoff and window cap immediately.
        cd.recordObservedUnlock()
        #expect(allowed(now + 1.0))
    }

    /// Rejects C0 controls (`\r`, `\n`, `\t`, NUL), DEL (`0x7F`), empty,
    /// oversized, and invalid UTF-8; transcodes printable UTF-8 (including
    /// multi-byte and surrogate-pair emoji) directly to UTF-16 without `String`.
    @Test func passwordValidationRejectsControlsAndTranscodesUTF16() {
        func checkValid(_ bytes: [UInt8]) -> Bool {
            bytes.withUnsafeBytes { UnlockPasswordValidation.isValidUTF8($0) }
        }
        #expect(!checkValid([]))
        #expect(!checkValid([0x00]))
        #expect(!checkValid(Array("pass\rwhoami".utf8)))
        #expect(!checkValid(Array("pass\nwhoami".utf8)))
        #expect(!checkValid(Array("pass\t123".utf8)))
        #expect(!checkValid([0x61, 0x7F]))
        #expect(!checkValid([0xFF, 0xFE])) // invalid UTF-8
        #expect(!checkValid([UInt8](repeating: 0x61, count: 257)))

        let sample = "café-🔑-42!"
        let sampleUTF8 = Array(sample.utf8)
        #expect(checkValid(sampleUTF8))
        let out = UnsafeMutableBufferPointer<UInt16>.allocate(capacity: 256)
        defer { out.deallocate() }
        let n = sampleUTF8.withUnsafeBytes { UnlockPasswordValidation.transcodeUTF16(utf8: $0, into: out) }
        #expect(n == sample.utf16.count)
        let decoded = Array(out[0 ..< (n ?? 0)])
        #expect(decoded == Array(sample.utf16))
    }

    @Test func engineForwardsTextFocusAndUnlockMessagesAndGatesUnavailable() {
        let hostT = CaptureTransport(), viewerT = CaptureTransport()
        let host = HostEngine(width: 64, height: 64, transport: hostT)
        let viewer = ViewerEngine(transport: viewerT)
        host.unlockAvailable = true

        var seenFocus: [WireTextFocus] = []
        var seenStates: [UInt8] = []
        var receivedPasswords: [[UInt8]] = []
        viewer.onTextFocus = { seenFocus.append($0) }
        viewer.onUnlockState = { seenStates.append($0) }
        host.onUnlockType = { secret in
            secret.withUnsafeBytes { raw in receivedPasswords.append(Array(raw)) }
            secret.wipe()
        }

        func pump(_ nowUS: UInt64) {
            while !hostT.sentControl.isEmpty || !viewerT.sentControl.isEmpty {
                let h = hostT.sentControl; hostT.sentControl.removeAll()
                for d in h { viewer.handleControl(d, nowUS: nowUS) }
                let v = viewerT.sentControl; viewerT.sentControl.removeAll()
                for d in v { host.handleControl(d, nowUS: nowUS) }
            }
        }

        host.start(nowUS: 0)
        pump(1_000)
        #expect(seenStates == [UnlockState.available])

        let focus = WireTextFocus(hasText: true, fieldX: 10, fieldY: 20, fieldW: 300, fieldH: 40,
                                  caretX: 15, caretY: 25, caretW: 1, caretH: 14)
        host.setTextFocus(focus)
        #expect(viewer.sendUnlockType(Array("secret".utf8)))
        #expect(!viewer.sendUnlockType([]))
        pump(2_000)
        #expect(seenFocus == [focus])
        #expect(receivedPasswords == [Array("secret".utf8)])

        host.sendUnlockState(UnlockState.typed)
        pump(3_000)
        #expect(seenStates == [UnlockState.available, UnlockState.typed])

        // When unlockAvailable is false, no UNLOCK_STATE(available) is sent and
        // UNLOCK_TYPE is rejected inside HostEngine (callback never runs, secret wiped).
        let hostT2 = CaptureTransport(), viewerT2 = CaptureTransport()
        let host2 = HostEngine(width: 64, height: 64, transport: hostT2)
        let viewer2 = ViewerEngine(transport: viewerT2)
        var seenStates2: [UInt8] = []
        var called2 = false
        viewer2.onUnlockState = { seenStates2.append($0) }
        host2.onUnlockType = { _ in called2 = true }
        host2.start(nowUS: 0)
        func pump2(_ nowUS: UInt64) {
            while !hostT2.sentControl.isEmpty || !viewerT2.sentControl.isEmpty {
                let h = hostT2.sentControl; hostT2.sentControl.removeAll()
                for d in h { viewer2.handleControl(d, nowUS: nowUS) }
                let v = viewerT2.sentControl; viewerT2.sentControl.removeAll()
                for d in v { host2.handleControl(d, nowUS: nowUS) }
            }
        }
        pump2(1_000)
        #expect(seenStates2.isEmpty)
        #expect(viewer2.sendUnlockType(Array("denied".utf8)))
        pump2(2_000)
        #expect(!called2)
        #expect(seenStates2 == [UnlockState.failed])
    }

    /// In-session rebuilds keep engine-owned `textFocus` (including a clear to
    /// `.none` while `.helloSent`, e.g. switching into single-window mode) and
    /// flush a terminal `UNLOCK_STATE` queued during re-HELLO.
    @Test func inSessionRebuildFlushesTextFocusClearAndPendingUnlockState() {
        let hostT = CaptureTransport(), viewerT = CaptureTransport()
        let first = HostEngine(width: 64, height: 64, transport: hostT)
        let viewer = ViewerEngine(transport: viewerT)
        first.unlockAvailable = true

        var seenFocus: [WireTextFocus] = []
        var seenStates: [UInt8] = []
        viewer.onTextFocus = { seenFocus.append($0) }
        viewer.onUnlockState = { seenStates.append($0) }

        func pump(_ host: HostEngine, _ nowUS: UInt64) {
            while !hostT.sentControl.isEmpty || !viewerT.sentControl.isEmpty {
                let h = hostT.sentControl; hostT.sentControl.removeAll()
                for d in h { viewer.handleControl(d, nowUS: nowUS) }
                let v = viewerT.sentControl; viewerT.sentControl.removeAll()
                for d in v { host.handleControl(d, nowUS: nowUS) }
            }
        }

        first.start(nowUS: 0)
        pump(first, 1_000)
        let active = WireTextFocus(hasText: true, fieldX: 50, fieldY: 50, fieldW: 200, fieldH: 30,
                                   caretX: 60, caretY: 55, caretW: 1, caretH: 14)
        first.setTextFocus(active)
        pump(first, 2_000)
        #expect(seenFocus == [active])

        // Swap to a rebuilt engine on the same transport; before HELLO_OK lands,
        // text focus clears to `.none` and an in-flight unlock finishes `.typed`.
        let rebuilt = HostEngine(width: 128, height: 128, transport: hostT, startFrameSeq: first.currentFrameSeq)
        rebuilt.continueSession(from: first)
        rebuilt.start(nowUS: 3_000)
        rebuilt.setTextFocus(.none)
        rebuilt.sendUnlockState(UnlockState.typed)
        pump(rebuilt, 4_000)

        #expect(seenFocus == [active, WireTextFocus.none])
        #expect(seenStates == [UnlockState.available, UnlockState.available, UnlockState.typed])
    }
}
