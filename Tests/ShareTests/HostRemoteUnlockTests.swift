import Foundation
import GlassActCore
@testable import GlassActShare
import GlassActTransport
import GlassActWire
import Testing

/// `HostRemoteUnlock`: fail-closed authorization, UTF-8 validation, `SecretBytes`
/// wiping, single-slot concurrency, display wake + `UnlockTypingGate` settle,
/// mid-typing abort, cooldown enforcement, and cancellation cleanup.
@Suite struct HostRemoteUnlockTests {
    private final class State: @unchecked Sendable {
        var canRemoteUnlock = true
        var isAgentPeer = false
        var isAgentDriving = false
        var humanDenial: HostSessionPolicy.Denial?
        var isLiveTransport = true
        var isLiveSession = true
        var unlockPendingClear = false
        var offScreen = false
        var locked = true
        var displayAwake = true
        var fieldSignal: String? = "loginwindow secure entry (pid verified)"
        var accessible = true
        var uptime: TimeInterval = 100.0
        var statuses: [String] = []
        var auditDenials: [(String, String)] = []
        var replies: [UInt8] = []
        var rechecks = 0
    }

    private final class FakeUnlockSink: HostUnlockSink, @unchecked Sendable {
        var nextWakeID: UInt32 = 77
        var wakeCalls = 0
        var releasedWakeIDs: [UInt32] = []
        var typedUTF16: [[UInt16]] = []
        var abortBeforeChunk = false
        var abortBeforeReturn = false
        var onBeforePost: (() -> Void)?

        func wakeDisplay() -> UInt32 {
            wakeCalls += 1
            return nextWakeID
        }

        func releaseWakeAssertion(_ assertionID: UInt32) {
            releasedWakeIDs.append(assertionID)
        }

        func postPassword(
            utf16: UnsafeBufferPointer<UInt16>,
            stillAuthorizedAndLocked: () -> Bool
        ) -> HostRemoteUnlock.PostResult {
            onBeforePost?()
            if abortBeforeChunk {
                guard stillAuthorizedAndLocked() else {
                    return .nothingTyped(reason: "lock screen or authorization state changed before typing")
                }
            }
            guard stillAuthorizedAndLocked() else {
                return .nothingTyped(reason: "lock screen or authorization state changed before typing")
            }
            typedUTF16.append(Array(utf16))
            if abortBeforeReturn {
                return .typedWithoutReturn
            }
            guard stillAuthorizedAndLocked() else {
                return .typedWithoutReturn
            }
            return .typed
        }
    }

    private func makeUnlock(state: State, sink: FakeUnlockSink) -> HostRemoteUnlock {
        let env = HostRemoteUnlock.Environment(
            canRemoteUnlock: { _ in state.canRemoteUnlock },
            isAgentPeer: { _ in state.isAgentPeer },
            isAgentDriving: { _ in state.isAgentDriving },
            admitHumanInput: { _ in state.humanDenial },
            isLiveTransport: { _ in state.isLiveTransport },
            isLiveSession: { _ in state.isLiveSession },
            isUnlockNotificationPendingClear: { state.unlockPendingClear },
            isSessionOffScreen: { state.offScreen },
            isScreenLocked: { state.locked },
            isDisplayAwake: { state.displayAwake },
            lockScreenFieldSignal: { state.fieldSignal },
            ensureAccessibility: { state.accessible },
            uptime: { state.uptime },
            onStatus: { state.statuses.append($0) },
            onAuditDenied: { state.auditDenials.append(($0, $1)) },
            onReply: { reply, _ in state.replies.append(reply) },
            onTypedScheduleRecheck: { state.rechecks += 1 }
        )
        return HostRemoteUnlock(environment: env, sink: sink, dispatchMain: { $0() }, armTimer: false)
    }

    private func isWiped(_ secret: SecretBytes) -> Bool {
        secret.withUnsafeBytes { raw in
            raw.allSatisfy { $0 == 0 }
        }
    }

    @Test func refusesAgentOrInvalidUTF8AndWipesSecret() {
        let state = State()
        let sink = FakeUnlockSink()
        let unlock = makeUnlock(state: state, sink: sink)
        let link = InProcLink(faults: .none)
        link.a.peerCertificate = QUICTransport.PeerCertificate(fingerprint: "aa:bb", commonName: "glassact-agent")

        // Agent peer is refused, audited, and secret is wiped.
        state.canRemoteUnlock = false
        state.isAgentPeer = true
        let secret1 = SecretBytes(copying: Array("hunter2".utf8))
        var immediate: [UInt8] = []
        unlock.handleRequest(secret1, from: link.a) { immediate.append($0) }
        #expect(immediate == [UnlockState.failed])
        #expect(state.auditDenials.count == 1)
        #expect(!unlock.isSlotBusy)
        #expect(isWiped(secret1))

        // Invalid UTF-8 is refused before reserving slot and secret is wiped.
        state.canRemoteUnlock = true
        state.isAgentPeer = false
        let badSecret = SecretBytes(copying: [0xFF, 0xFE, 0xFD])
        immediate.removeAll()
        unlock.handleRequest(badSecret, from: link.a) { immediate.append($0) }
        #expect(immediate == [UnlockState.failed])
        #expect(!unlock.isSlotBusy)
        #expect(isWiped(badSecret))
    }

    @Test func wakesDisplayTypesAfterSettleAndEnforcesSingleSlotAndCooldown() {
        let state = State()
        state.displayAwake = false
        state.fieldSignal = nil
        let sink = FakeUnlockSink()
        let unlock = makeUnlock(state: state, sink: sink)
        let link = InProcLink(faults: .none)
        link.a.peerCertificate = QUICTransport.PeerCertificate(fingerprint: "11:22", commonName: "viewer")

        let secret1 = SecretBytes(copying: Array("p@ss🚀".utf8))
        var immediate: [UInt8] = []
        unlock.handleRequest(secret1, from: link.a) { immediate.append($0) }
        #expect(immediate.isEmpty)
        #expect(unlock.isSlotBusy)

        // Concurrent second request is ignored and wiped immediately while first holds slot.
        let secret2 = SecretBytes(copying: Array("second".utf8))
        unlock.handleRequest(secret2, from: link.a) { immediate.append($0) }
        #expect(isWiped(secret2))
        #expect(unlock.isSlotBusy)

        // Tick 1 (display asleep): wakes display and acquires assertion 77.
        state.uptime += 0.1
        unlock.tickNowForTesting()
        #expect(sink.wakeCalls == 1)
        #expect(sink.typedUTF16.isEmpty)

        // Display wakes and loginwindow secure field appears: gate waits for settle window.
        state.displayAwake = true
        state.fieldSignal = "loginwindow secure entry (pid verified)"
        state.uptime += 0.1
        unlock.tickNowForTesting()
        #expect(sink.typedUTF16.isEmpty)

        // Advance past UnlockTypingGate settle window -> posts UTF-16 password + Return, wipes, releases wake assertion.
        state.uptime += 1.0
        unlock.tickNowForTesting()
        #expect(sink.typedUTF16 == [Array("p@ss🚀".utf16)])
        #expect(sink.releasedWakeIDs == [77])
        #expect(!unlock.isSlotBusy)
        #expect(isWiped(secret1))
        #expect(state.replies == [UnlockState.typed])
        #expect(state.rechecks == 1)

        // Immediate retry within backoff (4 s) is throttled until recordObservedUnlock().
        let throttled = SecretBytes(copying: Array("blocked".utf8))
        unlock.handleRequest(throttled, from: link.a) { _ in }
        #expect(isWiped(throttled))
        #expect(!unlock.isSlotBusy)
        #expect(state.replies.last == UnlockState.failed)

        // Observed unlock clears cooldown so a future lock can unlock again.
        unlock.recordObservedUnlock()
        let allowed = SecretBytes(copying: Array("after-reset".utf8))
        unlock.handleRequest(allowed, from: link.a) { _ in }
        #expect(unlock.isSlotBusy)
        unlock.cancelPending(replyState: UnlockState.notLocked)
        #expect(isWiped(allowed))
        #expect(!unlock.isSlotBusy)
        #expect(state.replies.last == UnlockState.notLocked)
    }

    @Test func midTypingAuthorizationLossReturnsFailedAndWipesSecret() {
        let state = State()
        let sink = FakeUnlockSink()
        sink.abortBeforeReturn = true
        let unlock = makeUnlock(state: state, sink: sink)
        let link = InProcLink(faults: .none)
        link.a.peerCertificate = QUICTransport.PeerCertificate(fingerprint: "11:22", commonName: "viewer")

        let secret = SecretBytes(copying: Array("secret".utf8))
        unlock.handleRequest(secret, from: link.a) { _ in }
        state.uptime += 0.1
        unlock.tickNowForTesting()
        state.uptime += 1.0
        unlock.tickNowForTesting()

        #expect(isWiped(secret))
        #expect(!unlock.isSlotBusy)
        #expect(state.replies == [UnlockState.failed])
        #expect(state.rechecks == 0)
    }

    @Test func cancelPendingReleasesWakeAssertionAndRepliesNotLocked() {
        let state = State()
        state.displayAwake = false
        state.fieldSignal = nil
        let sink = FakeUnlockSink()
        let unlock = makeUnlock(state: state, sink: sink)
        let link = InProcLink(faults: .none)
        link.a.peerCertificate = QUICTransport.PeerCertificate(fingerprint: "11:22", commonName: "viewer")

        let secret = SecretBytes(copying: Array("cancel-me".utf8))
        unlock.handleRequest(secret, from: link.a) { _ in }
        state.uptime += 0.1
        unlock.tickNowForTesting()
        #expect(sink.wakeCalls == 1)

        unlock.cancelPending(replyState: UnlockState.notLocked)
        #expect(isWiped(secret))
        #expect(sink.releasedWakeIDs == [77])
        #expect(!unlock.isSlotBusy)
        #expect(state.replies == [UnlockState.notLocked])
    }
}
