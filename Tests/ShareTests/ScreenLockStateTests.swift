import Testing
import GlassActShare

/// `ScreenLockState`: reconciles `com.apple.screenIsLocked` /
/// `com.apple.screenIsUnlocked` notifications with `CGSessionCopyCurrentDictionary`
/// polls without race-induced false unlocks or premature unlock announcements.
@Suite struct ScreenLockStateTests {
    @Test func lockNotificationHoldsUntilSystemCatchesUp() {
        var state = ScreenLockState(systemLocked: false)
        #expect(!state.isLocked)

        // Notification fires before CGSession flips to true: lock down immediately.
        let lockedChanged = state.noteLockNotification(systemLocked: false, nowUS: 1_000_000)
        #expect(lockedChanged)
        #expect(state.isLocked)

        // A 1 Hz poll inside the settle window that still sees false must NOT clear the lock.
        let earlyPoll = state.sync(systemLocked: false, nowUS: 1_500_000)
        #expect(!earlyPoll)
        #expect(state.isLocked)

        // Once CGSession catches up to true, a later false genuinely means unlocked.
        let caughtUp = state.sync(systemLocked: true, nowUS: 1_800_000)
        #expect(!caughtUp)
        #expect(state.isLocked)
        let unlocked = state.sync(systemLocked: false, nowUS: 2_000_000)
        #expect(unlocked)
        #expect(!state.isLocked)
    }

    @Test func unlockNotificationWaitsWhenSystemStillReportsLocked() {
        var state = ScreenLockState(systemLocked: true)
        #expect(state.isLocked)

        // Notification arrives while CGSession still says true: don't announce unlock yet.
        let r1 = state.noteUnlockNotification(systemLocked: true)
        #expect(!r1.changed && r1.needsRecheck)
        #expect(state.isLocked)

        // Short re-poll sees CGSession clear → now transition to unlocked.
        let cleared = state.sync(systemLocked: false, nowUS: 500_000)
        #expect(cleared)
        #expect(!state.isLocked)
    }

    @Test func unlockNotificationWhileAwaitingSystemLockClearsImmediatelyOnceSystemFalse() {
        var state = ScreenLockState(systemLocked: false)
        let locked = state.noteLockNotification(systemLocked: false, nowUS: 1_000_000)
        #expect(locked)
        #expect(state.isLocked)

        // Quick unlock inside the lock settle window succeeds immediately when CGSession is false.
        let r = state.noteUnlockNotification(systemLocked: false)
        #expect(r.changed && !r.needsRecheck)
        #expect(!state.isLocked)
    }

    @Test func unlockNotificationClearsSettleGuardEvenWhenSystemLags() {
        var state = ScreenLockState(systemLocked: false)
        let locked = state.noteLockNotification(systemLocked: false, nowUS: 1_000_000)
        #expect(locked)
        let r = state.noteUnlockNotification(systemLocked: true)
        #expect(!r.changed && r.needsRecheck)

        // 100 ms later (still within lockSettleUS) CGSession is false → must unlock right away.
        let unlocked = state.sync(systemLocked: false, nowUS: 1_100_000)
        #expect(unlocked)
        #expect(!state.isLocked)
    }

    @Test func pollCatchesMissedLockNotification() {
        var state = ScreenLockState(systemLocked: false)
        let locked = state.sync(systemLocked: true, nowUS: 5_000_000)
        #expect(locked)
        #expect(state.isLocked)
        let unchanged = state.sync(systemLocked: true, nowUS: 6_000_000)
        #expect(!unchanged)
    }

    @Test func spuriousLockNotificationRecoversAfterSettleWindow() {
        var state = ScreenLockState(systemLocked: false)
        let locked = state.noteLockNotification(systemLocked: false, nowUS: 1_000_000)
        #expect(locked)
        let beforeEdge = state.sync(systemLocked: false, nowUS: 1_000_000 + ScreenLockState.lockSettleUS - 1)
        #expect(!beforeEdge)
        #expect(state.isLocked)
        let atEdge = state.sync(systemLocked: false, nowUS: 1_000_000 + ScreenLockState.lockSettleUS)
        #expect(atEdge)
        #expect(!state.isLocked)
    }
}
