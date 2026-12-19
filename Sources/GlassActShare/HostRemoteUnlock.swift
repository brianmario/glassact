import CoreGraphics
import Darwin
public import Foundation
public import GlassActCore
public import GlassActTransport
public import GlassActWire
import IOKit.pwr_mgt

/// Low-level display wake and password-typing HID sink for `HostRemoteUnlock`.
///
/// Production macOS Hosts use `CGEventUnlockSink`; tests inject a recording
/// fake to verify lock-screen gating, mid-typing cancellation, cooldowns,
/// `SecretBytes` wiping, and single-slot concurrency without touching HID.
public protocol HostUnlockSink: AnyObject, Sendable {
    /// Declares user activity to wake a sleeping display for unlock.
    /// Returns a non-zero assertion ID if held, or `0` if none.
    func wakeDisplay() -> UInt32
    /// Releases a previously returned wake assertion ID.
    func releaseWakeAssertion(_ assertionID: UInt32)
    /// Pre-builds and posts UTF-16 password chunks (<= 20 units, surrogate-safe)
    /// and Return (keyCode 36), invoking `stillAuthorizedAndLocked()` right
    /// before every chunk pair and right before Return.
    func postPassword(
        utf16: UnsafeBufferPointer<UInt16>,
        stillAuthorizedAndLocked: () -> Bool
    ) -> HostRemoteUnlock.PostResult
}

/// Default macOS unlock sink posting through `CGEvent.post(tap: .cghidEventTap)`
/// on a dedicated main-thread `CGEventSource(stateID: .privateState)` so it
/// never races `HostInputInjector`'s `encodeQueue` event source.
public final class CGEventUnlockSink: HostUnlockSink, @unchecked Sendable {
    private let unlockKeySource = CGEventSource(stateID: .privateState)

    public init() {}

    public func wakeDisplay() -> UInt32 {
        var activity: IOPMAssertionID = 0
        guard IOPMAssertionDeclareUserActivity("Glass Act unlock" as CFString,
                                               kIOPMUserActiveLocal, &activity) == kIOReturnSuccess else {
            return 0
        }
        return activity
    }

    public func releaseWakeAssertion(_ assertionID: UInt32) {
        guard assertionID != 0 else { return }
        IOPMAssertionRelease(assertionID)
    }

    public func postPassword(
        utf16: UnsafeBufferPointer<UInt16>,
        stillAuthorizedAndLocked: () -> Bool
    ) -> HostRemoteUnlock.PostResult {
        guard let unitBase = utf16.baseAddress, !utf16.isEmpty else {
            return .nothingTyped(reason: "invalid password text")
        }
        let unitCount = utf16.count
        // Pre-build every CGEvent before posting anything so a construction
        // failure never submits a partial password or omits Return.
        var chunkPairs: [(down: CGEvent, up: CGEvent)] = []
        var i = 0
        while i < unitCount {
            var end = min(i + 20, unitCount)
            if end < unitCount, UTF16.isTrailSurrogate(utf16[end]) { end -= 1 }
            let len = end - i
            guard len > 0 else { return .nothingTyped(reason: "invalid UTF-16 chunk boundary") }
            guard let down = CGEvent(keyboardEventSource: unlockKeySource, virtualKey: 0, keyDown: true),
                  let up = CGEvent(keyboardEventSource: unlockKeySource, virtualKey: 0, keyDown: false) else {
                return .nothingTyped(reason: "failed to construct keyboard event")
            }
            down.flags = CGEventFlags(rawValue: down.flags.rawValue & ~KeyModifiers.clearedCGEventModifierBits)
            up.flags = CGEventFlags(rawValue: up.flags.rawValue & ~KeyModifiers.clearedCGEventModifierBits)
            down.keyboardSetUnicodeString(stringLength: len, unicodeString: unitBase + i)
            up.keyboardSetUnicodeString(stringLength: len, unicodeString: unitBase + i)
            chunkPairs.append((down, up))
            i = end
        }
        guard let returnDown = CGEvent(keyboardEventSource: unlockKeySource, virtualKey: 36, keyDown: true),
              let returnUp = CGEvent(keyboardEventSource: unlockKeySource, virtualKey: 36, keyDown: false) else {
            return .nothingTyped(reason: "failed to construct Return event")
        }
        returnDown.flags = CGEventFlags(rawValue: returnDown.flags.rawValue & ~KeyModifiers.clearedCGEventModifierBits)
        returnUp.flags = CGEventFlags(rawValue: returnUp.flags.rawValue & ~KeyModifiers.clearedCGEventModifierBits)

        var postedAny = false
        for pair in chunkPairs {
            guard stillAuthorizedAndLocked() else {
                return postedAny
                    ? .typedWithoutReturn
                    : .nothingTyped(reason: "lock screen or authorization state changed before typing")
            }
            pair.down.post(tap: .cghidEventTap)
            pair.up.post(tap: .cghidEventTap)
            postedAny = true
        }
        guard stillAuthorizedAndLocked() else {
            return .typedWithoutReturn
        }
        returnDown.post(tap: .cghidEventTap)
        returnUp.post(tap: .cghidEventTap)
        return .typed
    }
}

/// Coordinates remote lock-screen unlock (`UNLOCK_TYPE 0x67` / `UNLOCK_STATE 0x68`, §4.10).
///
/// Enforces single-slot concurrency across `encodeQueue` and `main`, wipes
/// `SecretBytes` in place on every exit path (and wipes transcoded UTF-16
/// scratch buffers via `memset_s`), never logs password content or length,
/// waits on `UnlockTypingGate` for a verified `loginwindow` secure entry field,
/// enforces `UnlockCooldown`, and re-verifies authorization + lock state before
/// every chunk pair and before Return.
public final class HostRemoteUnlock: @unchecked Sendable {
    public enum PostResult: Equatable, Sendable {
        case typed
        case nothingTyped(reason: String)
        case typedWithoutReturn
    }

    /// Host callbacks and live-state probes consumed by `HostRemoteUnlock`.
    public struct Environment: @unchecked Sendable {
        public var canRemoteUnlock: @Sendable (_ peer: QUICTransport.PeerCertificate?) -> Bool
        public var isAgentPeer: @Sendable (_ peer: QUICTransport.PeerCertificate?) -> Bool
        public var isAgentDriving: @Sendable (_ transportID: ObjectIdentifier) -> Bool
        public var admitHumanInput: @Sendable (_ transportID: ObjectIdentifier) -> HostSessionPolicy.Denial?
        public var isLiveTransport: @Sendable (_ transportID: ObjectIdentifier) -> Bool
        public var isLiveSession: @Sendable (_ transport: any HostSessionTransport) -> Bool
        public var isUnlockNotificationPendingClear: @Sendable () -> Bool
        public var isSessionOffScreen: @Sendable () -> Bool
        public var isScreenLocked: @Sendable () -> Bool
        public var isDisplayAwake: @Sendable () -> Bool
        public var lockScreenFieldSignal: @Sendable () -> String?
        public var ensureAccessibility: @Sendable () -> Bool
        public var uptime: @Sendable () -> TimeInterval
        public var onStatus: @Sendable (String) -> Void
        public var onAuditDenied: @Sendable (_ what: String, _ reason: String) -> Void
        public var onReply: @Sendable (_ state: UInt8, _ transport: any HostSessionTransport) -> Void
        public var onTypedScheduleRecheck: @Sendable () -> Void

        public init(
            canRemoteUnlock: @escaping @Sendable (_ peer: QUICTransport.PeerCertificate?) -> Bool,
            isAgentPeer: @escaping @Sendable (_ peer: QUICTransport.PeerCertificate?) -> Bool,
            isAgentDriving: @escaping @Sendable (_ transportID: ObjectIdentifier) -> Bool,
            admitHumanInput: @escaping @Sendable (_ transportID: ObjectIdentifier) -> HostSessionPolicy.Denial?,
            isLiveTransport: @escaping @Sendable (_ transportID: ObjectIdentifier) -> Bool,
            isLiveSession: @escaping @Sendable (_ transport: any HostSessionTransport) -> Bool,
            isUnlockNotificationPendingClear: @escaping @Sendable () -> Bool,
            isSessionOffScreen: @escaping @Sendable () -> Bool,
            isScreenLocked: @escaping @Sendable () -> Bool = { ConsoleSession.screenIsLocked },
            isDisplayAwake: @escaping @Sendable () -> Bool = HostRemoteUnlock.defaultIsDisplayAwake,
            lockScreenFieldSignal: @escaping @Sendable () -> String? = TextFocusWatch.lockScreenFieldSignal,
            ensureAccessibility: @escaping @Sendable () -> Bool,
            uptime: @escaping @Sendable () -> TimeInterval = { ProcessInfo.processInfo.systemUptime },
            onStatus: @escaping @Sendable (String) -> Void,
            onAuditDenied: @escaping @Sendable (_ what: String, _ reason: String) -> Void,
            onReply: @escaping @Sendable (_ state: UInt8, _ transport: any HostSessionTransport) -> Void,
            onTypedScheduleRecheck: @escaping @Sendable () -> Void
        ) {
            self.canRemoteUnlock = canRemoteUnlock
            self.isAgentPeer = isAgentPeer
            self.isAgentDriving = isAgentDriving
            self.admitHumanInput = admitHumanInput
            self.isLiveTransport = isLiveTransport
            self.isLiveSession = isLiveSession
            self.isUnlockNotificationPendingClear = isUnlockNotificationPendingClear
            self.isSessionOffScreen = isSessionOffScreen
            self.isScreenLocked = isScreenLocked
            self.isDisplayAwake = isDisplayAwake
            self.lockScreenFieldSignal = lockScreenFieldSignal
            self.ensureAccessibility = ensureAccessibility
            self.uptime = uptime
            self.onStatus = onStatus
            self.onAuditDenied = onAuditDenied
            self.onReply = onReply
            self.onTypedScheduleRecheck = onTypedScheduleRecheck
        }
    }

    private let env: Environment
    private let sink: any HostUnlockSink
    private let dispatchMain: @Sendable (@escaping @Sendable () -> Void) -> Void
    private let armTimer: Bool

    /// Guards `slotBusy` across `encodeQueue` (reservation) and `main` (release).
    private let slotLock = NSLock()
    private var slotBusy = false

    // Main-thread state (at most one pending unlock request in flight).
    private var pendingSecret: SecretBytes?
    private var pendingTransport: (any HostSessionTransport)?
    private var gate: UnlockTypingGate?
    private var gateTimer: (any DispatchSourceTimer)?
    private var gateStart: TimeInterval = 0
    private var fieldSignal: String?
    private var wakeAssertion: UInt32 = 0
    private var cooldown = UnlockCooldown()

    public static func defaultIsDisplayAwake() -> Bool {
        CGDisplayIsAsleep(CGMainDisplayID()) == 0
    }

    public init(
        environment: Environment,
        sink: any HostUnlockSink = CGEventUnlockSink(),
        dispatchMain: @escaping @Sendable (@escaping @Sendable () -> Void) -> Void = { DispatchQueue.main.async(execute: $0) },
        armTimer: Bool = true
    ) {
        self.env = environment
        self.sink = sink
        self.dispatchMain = dispatchMain
        self.armTimer = armTimer
    }

    deinit {
        gateTimer?.cancel()
        gateTimer = nil
        pendingSecret?.wipe()
        pendingSecret = nil
        if wakeAssertion != 0 {
            sink.releaseWakeAssertion(wakeAssertion)
            wakeAssertion = 0
        }
    }

    /// True while a request currently owns the single unlock slot.
    public var isSlotBusy: Bool {
        slotLock.withLock { slotBusy }
    }

    /// `encodeQueue`: enforces eligibility, validates UTF-8, reserves the single
    /// in-flight slot so ineligible/duplicate frames never queue closures holding
    /// password bytes on `main`, and dispatches the armed request onto `main`.
    /// Takes ownership of `password` and wipes it on every exit path.
    public func handleRequest(
        _ password: SecretBytes,
        from transport: (any HostSessionTransport)?,
        immediateReply: (UInt8) -> Void
    ) {
        guard let transport else {
            password.wipe()
            return
        }
        let tid = ObjectIdentifier(transport)
        let peer = transport.peerCertificate
        let agentInvolved = env.isAgentPeer(peer) || env.isAgentDriving(tid)
        guard env.canRemoteUnlock(peer), !env.isAgentDriving(tid),
              env.admitHumanInput(tid) == nil else {
            password.wipe()
            let why = agentInvolved ? "agents cannot unlock this Mac"
                : (env.admitHumanInput(tid)?.reason ?? "not permitted")
            if agentInvolved { env.onAuditDenied("unlock", why) }
            env.onStatus("unlock request: refused (\(why)), nothing typed")
            immediateReply(UnlockState.failed)
            return
        }
        let validUTF8 = password.withUnsafeBytes { UnlockPasswordValidation.isValidUTF8($0) }
        guard validUTF8 else {
            password.wipe()
            env.onStatus("unlock request: invalid password text, nothing typed")
            immediateReply(UnlockState.failed)
            return
        }
        let reserved = slotLock.withLock { () -> Bool in
            guard !slotBusy else { return false }
            slotBusy = true
            return true
        }
        guard reserved else {
            password.wipe()
            env.onStatus("unlock request: another request is already waiting; ignored")
            return
        }
        dispatchMain { [weak self, weak transport] in
            guard let self else { password.wipe(); return }
            guard let transport, self.env.isLiveSession(transport) else {
                password.wipe()
                self.releaseSlot()
                return
            }
            let livePeer = transport.peerCertificate
            let liveAgent = self.env.isAgentPeer(livePeer) || self.env.isAgentDriving(tid)
            guard self.env.canRemoteUnlock(livePeer), !self.env.isAgentDriving(tid),
                  self.env.admitHumanInput(tid) == nil else {
                password.wipe()
                self.releaseSlot()
                let why = liveAgent ? "agents cannot unlock this Mac"
                    : (self.env.admitHumanInput(tid)?.reason ?? "not permitted")
                if liveAgent { self.env.onAuditDenied("unlock", why) }
                self.env.onStatus("unlock request: refused (\(why)), nothing typed")
                self.env.onReply(UnlockState.failed, transport)
                return
            }
            self.armRequest(password, for: transport)
        }
    }

    /// Main thread: resets the unlock cooldown budget once WindowServer
    /// confirms the screen is unlocked.
    public func recordObservedUnlock() {
        cooldown.recordObservedUnlock()
    }

    /// Main thread: drops any pending unlock request, wipes its `SecretBytes`
    /// in place with `memset_s`, releases any wake assertion and the in-flight
    /// slot, and optionally replies with `replyState`.
    public func cancelPending(replyState: UInt8? = nil) {
        let target = pendingTransport
        let hadPending = pendingSecret != nil
        gateTimer?.cancel()
        gateTimer = nil
        gate = nil
        fieldSignal = nil
        pendingTransport = nil
        pendingSecret?.wipe()
        pendingSecret = nil
        if wakeAssertion != 0 {
            sink.releaseWakeAssertion(wakeAssertion)
            wakeAssertion = 0
        }
        if hadPending {
            releaseSlot()
        }
        if let state = replyState, hadPending, let target {
            env.onReply(state, target)
        }
    }

    /// Main thread (tests): advances one `UnlockTypingGate` tick synchronously.
    func tickNowForTesting() {
        gateTick()
    }

    // MARK: - Main-thread unlock gate

    private func releaseSlot() {
        slotLock.withLock { slotBusy = false }
    }

    private func armRequest(_ secret: SecretBytes, for targetTransport: any HostSessionTransport) {
        let now = env.uptime()
        if pendingSecret != nil {
            secret.wipe()
            env.onStatus("unlock request: another request is already waiting; ignored")
        } else if env.isUnlockNotificationPendingClear() {
            secret.wipe()
            releaseSlot()
            env.onStatus("unlock request: screen already unlocking, nothing typed")
            env.onReply(UnlockState.notLocked, targetTransport)
        } else if !cooldown.isAllowed(now: now) {
            secret.wipe()
            releaseSlot()
            env.onStatus("unlock request: throttled (cooldown active); refused")
            env.onReply(UnlockState.failed, targetTransport)
        } else if env.isSessionOffScreen() {
            secret.wipe()
            releaseSlot()
            env.onStatus("unlock request: session is off console, nothing typed")
            env.onReply(UnlockState.failed, targetTransport)
        } else if !env.isScreenLocked() {
            secret.wipe()
            releaseSlot()
            env.onStatus("unlock request: screen not locked, nothing typed")
            env.onReply(UnlockState.notLocked, targetTransport)
        } else if !env.ensureAccessibility() {
            secret.wipe()
            releaseSlot()
            env.onStatus("unlock request: no Accessibility, nothing typed")
            env.onReply(UnlockState.failed, targetTransport)
        } else {
            pendingSecret = secret
            pendingTransport = targetTransport
            gate = UnlockTypingGate(now: now)
            gateStart = now
            fieldSignal = nil
            env.onStatus("unlock request: waiting for the lock screen to be ready")
            if armTimer {
                let t = DispatchSource.makeTimerSource(queue: .main)
                t.schedule(deadline: .now(), repeating: UnlockTypingGate.interval)
                t.setEventHandler { [weak self] in self?.gateTick() }
                gateTimer = t
                t.resume()
            }
        }
    }

    private func gateTick() {
        guard var currentGate = gate else { return }
        guard let targetTransport = pendingTransport, env.isLiveSession(targetTransport) else {
            cancelPending()
            return
        }
        let tid = ObjectIdentifier(targetTransport)
        guard env.canRemoteUnlock(targetTransport.peerCertificate),
              !env.isAgentDriving(tid),
              env.admitHumanInput(tid) == nil else {
            cancelPending(replyState: UnlockState.failed)
            env.onStatus("unlock request: viewer no longer permitted to unlock; cancelled")
            return
        }
        if env.isUnlockNotificationPendingClear() {
            cancelPending(replyState: UnlockState.notLocked)
            env.onStatus("unlock request: screen already unlocking, nothing typed")
            return
        }
        let signal = env.lockScreenFieldSignal()
        if let signal { fieldSignal = signal }
        let onConsole = !env.isSessionOffScreen()
        let screen = UnlockLockScreen(
            onConsole: onConsole,
            locked: env.isScreenLocked() && !env.isUnlockNotificationPendingClear(),
            displayAwake: env.isDisplayAwake(),
            fieldReady: signal != nil)
        let now = env.uptime()
        let step = currentGate.step(now: now, screen)
        gate = currentGate
        let waited = String(format: "%.1f", now - gateStart)
        switch step {
        case .wait, .finished:
            return
        case .wakeDisplay:
            if wakeAssertion != 0 {
                sink.releaseWakeAssertion(wakeAssertion)
                wakeAssertion = 0
            }
            wakeAssertion = sink.wakeDisplay()
            env.onStatus("unlock request: display asleep, waking it")
        case .type:
            // Re-verify immediately before posting events.
            guard !env.isSessionOffScreen() else {
                cancelPending(replyState: UnlockState.failed)
                env.onStatus("unlock request: session left console before typing, nothing typed")
                return
            }
            guard !env.isUnlockNotificationPendingClear(), env.isScreenLocked() else {
                cancelPending(replyState: UnlockState.notLocked)
                env.onStatus("unlock request: screen unlocked before typing, nothing typed")
                return
            }
            guard env.lockScreenFieldSignal() != nil else {
                cancelPending(replyState: UnlockState.failed)
                env.onStatus("unlock request: lock screen password field disappeared before typing, nothing typed")
                return
            }
            env.onStatus("unlock request: lock screen ready after \(waited) s (\(fieldSignal ?? "loginwindow secure entry"))")
            guard let secret = pendingSecret else {
                cancelPending(replyState: UnlockState.failed)
                return
            }
            let result = transcodeAndPost(secret, for: targetTransport)
            cancelPending()
            switch result {
            case .typed:
                cooldown.recordAttempt(now: env.uptime())
                env.onStatus("unlock request: typed unlock password and Return")
                env.onReply(UnlockState.typed, targetTransport)
                env.onTypedScheduleRecheck()
            case let .nothingTyped(reason):
                env.onStatus("unlock request: \(reason), nothing typed")
                env.onReply(UnlockState.failed, targetTransport)
            case .typedWithoutReturn:
                cooldown.recordAttempt(now: env.uptime())
                env.onStatus("unlock request: lock screen state changed mid-typing; Return not posted")
                env.onReply(UnlockState.failed, targetTransport)
            }
        case .notLocked:
            cancelPending(replyState: UnlockState.notLocked)
            env.onStatus("unlock request: screen unlocked while waiting, nothing typed")
        case .notReady:
            let lastSignal = fieldSignal ?? "none"
            cancelPending(replyState: UnlockState.failed)
            env.onStatus("unlock request: lock screen not ready after \(waited) s (on console: \(screen.onConsole), "
                         + "display awake: \(screen.displayAwake), field signal: \(lastSignal)), nothing typed")
        }
    }

    private func transcodeAndPost(_ secret: SecretBytes, for targetTransport: any HostSessionTransport) -> PostResult {
        let tid = ObjectIdentifier(targetTransport)
        func stillAuthorizedAndLocked() -> Bool {
            env.isLiveTransport(tid)
                && env.isLiveSession(targetTransport)
                && env.canRemoteUnlock(targetTransport.peerCertificate)
                && !env.isAgentDriving(tid)
                && env.admitHumanInput(tid) == nil
                && !env.isUnlockNotificationPendingClear()
                && env.isScreenLocked()
                && !env.isSessionOffScreen()
                && env.lockScreenFieldSignal() != nil
        }
        let units = UnsafeMutableBufferPointer<UInt16>.allocate(capacity: UnlockState.maxPasswordBytes)
        defer {
            if let base = units.baseAddress {
                let byteLen = units.count * MemoryLayout<UInt16>.stride
                _ = memset_s(base, byteLen, 0, byteLen)
            }
            units.deallocate()
        }
        let unitCount: Int? = secret.withUnsafeBytes { raw in
            UnlockPasswordValidation.transcodeUTF16(utf8: raw, into: units)
        }
        guard let unitCount, unitCount > 0 else {
            return .nothingTyped(reason: "invalid password text")
        }
        let slice = UnsafeBufferPointer(start: units.baseAddress, count: unitCount)
        return sink.postPassword(utf16: slice, stillAuthorizedAndLocked: stillAuthorizedAndLocked)
    }
}
