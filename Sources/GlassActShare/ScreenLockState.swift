/// Tracks whether the Host's macOS login session is currently locked,
/// reconciling `com.apple.screenIsLocked` / `com.apple.screenIsUnlocked`
/// distributed notifications with `CGSessionCopyCurrentDictionary` polls.
///
/// Both sources can lag the other by tens of milliseconds:
/// - `screenIsLocked` can fire slightly before `CGSSessionScreenIsLocked`
///   flips to `true`; we lock down immediately and hold the locked state for
///   up to `lockSettleUS` so an intervening poll doesn't falsely clear it.
/// - `screenIsUnlocked` can fire slightly before `CGSSessionScreenIsLocked`
///   flips to `false`; we stay locked and ask the caller to re-poll briefly
///   so `HOST_NOTICE(none)` doesn't race a viewer's `WINDOW_SELECT(0)` while
///   `CGSession` still reports locked.
public struct ScreenLockState: Equatable, Sendable {
    /// How long a `screenIsLocked` notification holds over a lagging `CGSession` poll.
    public static let lockSettleUS: UInt64 = 2_000_000

    public private(set) var isLocked: Bool
    /// True after `com.apple.screenIsUnlocked` fired while `CGSession` still
    /// reported locked. Stays true across lagging polls (including retry
    /// exhaustion) until `com.apple.screenIsLocked` arrives or `CGSession`
    /// confirms `systemLocked == false`.
    public private(set) var unlockPendingClear = false
    private var awaitingSystemLock = false
    private var notifiedLockAtUS: UInt64 = 0

    public init(systemLocked: Bool = false) {
        isLocked = systemLocked
    }

    /// `com.apple.screenIsLocked` arrived. Returns true when `isLocked` changed.
    @discardableResult
    public mutating func noteLockNotification(systemLocked: Bool, nowUS: UInt64) -> Bool {
        let wasLocked = isLocked
        isLocked = true
        unlockPendingClear = false
        awaitingSystemLock = !systemLocked
        notifiedLockAtUS = nowUS
        return !wasLocked
    }

    /// `com.apple.screenIsUnlocked` arrived.
    /// When `systemLocked` is still true, stays locked, latches
    /// `unlockPendingClear = true`, and returns `needsRecheck: true` so the
    /// caller re-polls until `CGSession` clears.
    public mutating func noteUnlockNotification(systemLocked: Bool) -> (changed: Bool, needsRecheck: Bool) {
        awaitingSystemLock = false
        if systemLocked {
            unlockPendingClear = true
            return (false, true)
        }
        let wasLocked = isLocked
        isLocked = false
        unlockPendingClear = false
        return (wasLocked, false)
    }

    /// Reconcile against a `CGSessionCopyCurrentDictionary` reading.
    /// Returns true when `isLocked` changed.
    @discardableResult
    public mutating func sync(systemLocked: Bool, nowUS: UInt64) -> Bool {
        if systemLocked {
            awaitingSystemLock = false
            let wasLocked = isLocked
            isLocked = true
            return !wasLocked
        }
        if awaitingSystemLock, nowUS &- notifiedLockAtUS < Self.lockSettleUS {
            return false
        }
        awaitingSystemLock = false
        unlockPendingClear = false
        let wasLocked = isLocked
        isLocked = false
        return wasLocked
    }
}
