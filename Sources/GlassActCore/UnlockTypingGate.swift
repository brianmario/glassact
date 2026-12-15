/// Remote unlock timing gate, rate limiter, and password validation (§4.10):
/// decides WHEN and WHETHER the Host may type a lock-screen password received
/// via `UNLOCK_TYPE` (0x67).
///
/// Fail-closed rules:
/// - The gate waits until this session owns the console (`onConsole == true`),
///   is still locked, the display is awake (waking an asleep display first),
///   and a `loginwindow`-verified secure password field signal has held
///   continuously for `settle` (0.4 s).
/// - There is NO blind fallback: if no verified lock-screen password field
///   appears before `deadline` (10 s), the gate emits `.notReady` and types
///   nothing.
/// - `deadline` is checked before `.type`, so a stalled main thread can never
///   post a stale password past the 10 s window.
/// - Pure and step-driven so tests exercise every state transition without a
///   real lock screen.

/// Observable state of the lock screen right now (no extra TCC grant needed).
public struct UnlockLockScreen: Equatable, Sendable {
    /// True when this login session owns the console (not Fast User Switched
    /// away to another user or the login window).
    public var onConsole: Bool
    /// The console session reports the screen locked and no unlock notification
    /// has been observed since.
    public var locked: Bool
    /// The main display is awake.
    public var displayAwake: Bool
    /// Both a `loginwindow` lock window (>= screen-saver layer) and
    /// `IsSecureEventInputEnabled()` (matching `loginwindow` when the session
    /// reports `CGSSessionSecureInputPID`) are active right now.
    public var fieldReady: Bool

    public init(onConsole: Bool = true, locked: Bool, displayAwake: Bool, fieldReady: Bool) {
        self.onConsole = onConsole
        self.locked = locked
        self.displayAwake = displayAwake
        self.fieldReady = fieldReady
    }
}

public struct UnlockTypingGate: Sendable {
    public enum Step: Equatable, Sendable {
        /// Not ready yet: poll again on the next interval.
        case wait
        /// The display is asleep: wake it and keep waiting.
        case wakeDisplay
        /// Verified lock-screen password field settled before deadline: type
        /// the password and Return now (emitted at most once).
        case type
        /// The screen is no longer locked: type nothing.
        case notLocked
        /// Off console, or verified lock screen did not become ready before
        /// deadline: type nothing.
        case notReady
        /// The gate already reached a terminal decision.
        case finished
    }

    /// Poll interval while waiting.
    public static let interval: Double = 0.1
    /// How long the verified lock-screen field signal must hold continuously
    /// before typing.
    public static let settle: Double = 0.4
    /// Overall deadline before giving up (type nothing).
    public static let deadline: Double = 10
    /// Minimum gap between display-wake assertions while asleep.
    public static let wakeEvery: Double = 2

    private let start: Double
    private var fieldSince: Double?
    private var lastWake: Double?
    public private(set) var finished = false

    public init(now: Double) { start = now }

    public mutating func step(now: Double, _ s: UnlockLockScreen) -> Step {
        guard !finished else { return .finished }
        guard s.onConsole else { finished = true; return .notReady }
        guard s.locked else { finished = true; return .notLocked }
        // Check deadline BEFORE any `.type` decision so a stalled main thread
        // never posts a stale password after the 10 s window has expired.
        if now - start >= Self.deadline { finished = true; return .notReady }
        guard s.displayAwake else {
            fieldSince = nil
            if let w = lastWake, now - w < Self.wakeEvery { return .wait }
            lastWake = now
            return .wakeDisplay
        }
        if s.fieldReady {
            if fieldSince == nil { fieldSince = now }
        } else {
            fieldSince = nil
        }
        if let f = fieldSince, now - f >= Self.settle {
            finished = true
            return .type
        }
        return .wait
    }
}

/// Rate limiter for remote unlock attempts so a buggy retry loop or compromised
/// viewer cannot hammer macOS's `failedLoginCount` / MDM account-lockout
/// policy: exponential spacing (4 s → 8 s → 16 s → 30 s → 60 s) plus a hard cap
/// of `maxAttemptsPerWindow` (5) within a rolling `windowSeconds` (15 min)
/// window. An observed screen unlock resets both counters.
public struct UnlockCooldown: Sendable {
    public static let defaultBackoffSeconds: [Double] = [4, 8, 16, 30, 60]
    public static let defaultMaxAttemptsPerWindow = 5
    public static let defaultWindowSeconds: Double = 15 * 60

    public let backoffSeconds: [Double]
    public let maxAttemptsPerWindow: Int
    public let windowSeconds: Double
    private var attempts: [Double] = []
    private var consecutiveFailures = 0

    public init(backoffSeconds: [Double] = defaultBackoffSeconds,
                maxAttemptsPerWindow: Int = defaultMaxAttemptsPerWindow,
                windowSeconds: Double = defaultWindowSeconds) {
        self.backoffSeconds = backoffSeconds.isEmpty ? Self.defaultBackoffSeconds : backoffSeconds
        self.maxAttemptsPerWindow = max(1, maxAttemptsPerWindow)
        self.windowSeconds = max(1, windowSeconds)
    }

    /// True if a new unlock attempt may start at `now` (monotonic uptime).
    public mutating func isAllowed(now: Double) -> Bool {
        prune(now: now)
        if attempts.count >= maxAttemptsPerWindow { return false }
        guard let last = attempts.last else { return true }
        let idx = min(max(0, consecutiveFailures - 1), backoffSeconds.count - 1)
        return now - last >= backoffSeconds[idx]
    }

    /// Records a remote unlock attempt at `now`.
    public mutating func recordAttempt(now: Double) {
        prune(now: now)
        attempts.append(now)
        consecutiveFailures += 1
    }

    /// Resets backoff and window history once the Mac actually unlocks.
    public mutating func recordObservedUnlock() {
        attempts.removeAll(keepingCapacity: true)
        consecutiveFailures = 0
    }

    private mutating func prune(now: Double) {
        let cutoff = now - windowSeconds
        attempts.removeAll { $0 <= cutoff }
    }
}

/// Strict UTF-8 validation and direct UTF-16 transcoding for `UNLOCK_TYPE`
/// payloads without allocating a Swift `String` or intermediate slices.
///
/// Rejects empty or oversized (> 256 B) payloads, invalid UTF-8 sequences,
/// NUL, all C0 control characters (`< 0x20`, including `\r`/`\n` which would
/// submit early and smuggle trailing keystrokes into the unlocked desktop),
/// and DEL (`0x7F`).
public enum UnlockPasswordValidation {
    /// Returns true iff `utf8` is a valid remote-unlock password payload.
    public static func isValidUTF8(_ utf8: UnsafeRawBufferPointer, maxBytes: Int = 256) -> Bool {
        guard !utf8.isEmpty, utf8.count <= maxBytes else { return false }
        for b in utf8 {
            if b < 0x20 || b == 0x7F { return false }
        }
        var iter = utf8.makeIterator()
        var decoder = UTF8()
        while true {
            switch decoder.decode(&iter) {
            case .scalarValue:
                continue
            case .emptyInput:
                return true
            case .error:
                return false
            }
        }
    }

    /// Validates `utf8` strictly and writes its UTF-16 code units directly
    /// into `out`, returning the number of UTF-16 code units written, or `nil`
    /// if invalid or `out` is too small. Never constructs a `String`.
    public static func transcodeUTF16(utf8: UnsafeRawBufferPointer,
                                      into out: UnsafeMutableBufferPointer<UInt16>,
                                      maxBytes: Int = 256) -> Int? {
        guard !utf8.isEmpty, utf8.count <= maxBytes else { return nil }
        for b in utf8 {
            if b < 0x20 || b == 0x7F { return nil }
        }
        var iter = utf8.makeIterator()
        var decoder = UTF8()
        var written = 0
        while true {
            switch decoder.decode(&iter) {
            case let .scalarValue(scalar):
                for unit in scalar.utf16 {
                    guard written < out.count else { return nil }
                    out[written] = unit
                    written += 1
                }
            case .emptyInput:
                return written > 0 ? written : nil
            case .error:
                return nil
            }
        }
    }
}
