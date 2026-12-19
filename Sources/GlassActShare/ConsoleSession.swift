import CoreGraphics
import Darwin
import Foundation
import GlassActCore

/// Console-session and screen-lock queries plus programmatic screen locking for macOS Hosts.
///
/// Extracted so `GlassActShare`, `TextFocusWatch`, remote unlock, and host apps share one
/// authoritative source of truth with zero coupling back to `HostController`.
public enum ConsoleSession {
    /// Live lock-screen reading from `CGSessionCopyCurrentDictionary`, or `nil`
    /// when WindowServer's session dictionary is temporarily unavailable.
    public static var screenLockReading: Bool? {
        guard let info = CGSessionCopyCurrentDictionary() as? [String: Any] else { return nil }
        return (info["CGSSessionScreenIsLocked"] as? Bool) ?? false
    }

    /// The session's screen is locked (`CGSessionCopyCurrentDictionary`).
    public static var screenIsLocked: Bool {
        screenLockReading == true
    }

    /// True only when `CGSessionCopyCurrentDictionary` explicitly confirms this
    /// login session owns the console (fail-closed if unavailable).
    public static var sessionIsOnConsole: Bool {
        guard let info = CGSessionCopyCurrentDictionary() as? [String: Any] else { return false }
        return (info[kCGSessionOnConsoleKey as String] as? Bool) ?? false
    }

    /// login.framework's `SACLockScreenImmediate`, looked up at run time (private
    /// API: nil if a macOS release drops it).
    private static let lockScreenImmediate: (@convention(c) () -> Int32)? = {
        guard let handle = dlopen("/System/Library/PrivateFrameworks/login.framework/Versions/Current/login", RTLD_LAZY),
              let symbol = dlsym(handle, "SACLockScreenImmediate") else { return nil }
        return unsafeBitCast(symbol, to: (@convention(c) () -> Int32).self)
    }()

    /// Main thread. Locks the session with login.framework's private
    /// `SACLockScreenImmediate`, what the Apple menu's Lock Screen calls (present
    /// since 10.13): no shortcut setting, remapper or keyboard layout changes it.
    /// ⌃⌘Q, the shortcut, posted as keystrokes, is the fallback: where the call is
    /// missing, or hasn't locked within a second. A shortcut alone was fragile: it
    /// can be remapped in App Shortcuts, a remapper can take it, the key posted is
    /// Q's position (A on AZERTY), and on a macOS 14.8 Host it didn't lock (#166).
    /// `done` gets whether the screen actually locked, from the system's
    /// `screenIsLocked` notification or the session's state within 3 s.
    @MainActor
    public static func lockScreen(onStatus: @escaping @MainActor (String) -> Void,
                                  then done: @escaping @MainActor (Bool) -> Void) {
        let center = DistributedNotificationCenter.default()
        let immediate: (@MainActor () -> Void)? = if let fn = lockScreenImmediate {
            { _ = fn() }
        } else {
            nil
        }
        let postShortcut: @MainActor () -> Void = {
            for ev in makeLockScreenShortcutEvents() {
                ev.post(tap: .cghidEventTap)
            }
        }
        lockScreen(
            isLocked: { screenIsLocked },
            invokeImmediateLock: immediate,
            postShortcut: postShortcut,
            observeLockNotification: { handler in
                let token = center.addObserver(forName: NSNotification.Name("com.apple.screenIsLocked"),
                                               object: nil, queue: .main) { _ in
                    MainActor.assumeIsolated { handler() }
                }
                return { center.removeObserver(token) }
            },
            schedule: { delay, block in
                DispatchQueue.main.asyncAfter(deadline: .now() + delay) {
                    MainActor.assumeIsolated { block() }
                }
            },
            onStatus: onStatus,
            then: done
        )
    }

    /// Pre-builds the physical 6-event `⌃⌘Q` lock-screen chord on an isolated
    /// `.privateState` `CGEventSource` with `IOLLEvent.h` `NX_DEVICELCTLKEYMASK`
    /// and `NX_DEVICELCMDKEYMASK` lower-16-bit modifier bits. Returns an empty
    /// array if any event fails to construct so modifiers can never be left down.
    static func makeLockScreenShortcutEvents(
        source: CGEventSource? = CGEventSource(stateID: .privateState)
    ) -> [CGEvent] {
        guard let source else { return [] }
        let ctrlFlags = UInt32(KeyModifiers.control)
        let ctrlCmdFlags = UInt32(KeyModifiers.control | KeyModifiers.command)
        let steps: [(code: CGKeyCode, down: Bool, rawFlags: UInt32, held: Set<Int>)] = [
            (59, true, ctrlFlags, [59]),
            (55, true, ctrlCmdFlags, [59, 55]),
            (12, true, ctrlCmdFlags, [59, 55]),
            (12, false, ctrlCmdFlags, [59, 55]),
            (55, false, ctrlFlags, [59]),
            (59, false, 0, []),
        ]
        var events: [CGEvent] = []
        events.reserveCapacity(steps.count)
        for step in steps {
            guard let ev = CGEvent(keyboardEventSource: source, virtualKey: step.code, keyDown: step.down) else {
                return []
            }
            let base = ev.flags.rawValue & ~KeyModifiers.clearedCGEventModifierBits
            let posted = UInt64(KeyModifiers.posted(
                step.rawFlags,
                keyCode: step.code,
                keyDown: step.down,
                heldKeyCodes: step.held
            ))
            ev.flags = CGEventFlags(rawValue: base | posted)
            events.append(ev)
        }
        return events
    }

    /// Testable core for `lockScreen(onStatus:then:)`.
    @MainActor
    static func lockScreen(
        isLocked: @escaping @MainActor () -> Bool,
        invokeImmediateLock: (@MainActor () -> Void)?,
        postShortcut: @escaping @MainActor () -> Void,
        observeLockNotification: @MainActor (@escaping @MainActor () -> Void) -> (@MainActor () -> Void),
        schedule: @MainActor (TimeInterval, @escaping @MainActor () -> Void) -> Void,
        onStatus: @escaping @MainActor (String) -> Void,
        then done: @escaping @MainActor (Bool) -> Void
    ) {
        if isLocked() { done(true); return }
        let state = LockAttempt()
        state.cancelObserver = observeLockNotification {
            state.finish(true, done)
        }
        if let invokeImmediateLock {
            invokeImmediateLock()
        } else {
            onStatus("login.framework's lock isn't there — posting ⌃⌘Q")
            postShortcut()
        }
        // (the notification can come before the session's state says locked, or
        // not at all: also look at the state every quarter second)
        for tick in 1...12 {
            schedule(0.25 * Double(tick)) {
                if isLocked() {
                    state.finish(true, done)
                } else if tick == 4, invokeImmediateLock != nil, !state.answered {
                    onStatus("login.framework's lock didn't lock within 1 s — posting ⌃⌘Q")
                    postShortcut()
                } else if tick == 12 {
                    state.finish(false, done)
                }
            }
        }
    }

    /// One lock attempt: answers once, then stops listening (main thread).
    @MainActor private final class LockAttempt {
        var cancelObserver: (@MainActor () -> Void)?
        private(set) var answered = false
        func finish(_ locked: Bool, _ done: @MainActor (Bool) -> Void) {
            guard !answered else { return }
            answered = true
            cancelObserver?()
            cancelObserver = nil
            done(locked)
        }
    }
}
