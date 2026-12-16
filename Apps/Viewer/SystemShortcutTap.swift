import CoreGraphics
import Foundation
import GlassActSession
import os

/// Session-scoped active `CGEventTap` that swallows macOS system shortcuts
/// matching `SystemShortcuts` while a session window has focus, and delivers
/// them to the main thread for forwarding to the Host (#47).
///
/// The tap runs on its own high-priority run-loop thread so a main-thread
/// hiccup (window resize, Metal drawable wait) never stalls local typing or
/// triggers `tapDisabledByTimeout`. It is created only while a session window
/// is open and the setting is enabled, disabled whenever the window loses
/// focus or a local menu opens, and torn down when the session ends.
@MainActor
final class SystemShortcutTap {
    struct CapturedKey: Sendable {
        let keyCode: UInt16
        let isKeyDown: Bool
        let modifierFlags: UInt
    }

    var onKey: (@MainActor (CapturedKey) -> Void)?
    var onEvent: (@MainActor (String) -> Void)?
    var onInterruption: (@MainActor (_ hadCapturedKeys: Bool) -> Void)?

    private(set) var isRunning = false
    private var context: Context?
    private var healthTimer: Timer?

    private struct TapHandles: @unchecked Sendable {
        let tap: CFMachPort?
        let runLoop: CFRunLoop?
        init(tap: CFMachPort? = nil, runLoop: CFRunLoop? = nil) {
            self.tap = tap
            self.runLoop = runLoop
        }
    }

    private final class Context: @unchecked Sendable {
        struct State: @unchecked Sendable {
            var stopped = false
            var started = false
            var capturing = false
            var localAccessibility: SystemShortcuts.LocalAccessibility = []
            var captureState = SystemShortcuts.CaptureState()
            var tap: CFMachPort?
            var runLoop: CFRunLoop?
        }

        let lock: OSAllocatedUnfairLock<State>
        let onKey: @MainActor (CapturedKey) -> Void
        let onEvent: @MainActor (String) -> Void
        let onInterruption: @MainActor (Bool) -> Void

        init(capturing: Bool,
             localAccessibility: SystemShortcuts.LocalAccessibility,
             onKey: @escaping @MainActor (CapturedKey) -> Void,
             onEvent: @escaping @MainActor (String) -> Void,
             onInterruption: @escaping @MainActor (Bool) -> Void) {
            var initial = State()
            initial.capturing = capturing
            initial.localAccessibility = localAccessibility
            self.lock = OSAllocatedUnfairLock(initialState: initial)
            self.onKey = onKey
            self.onEvent = onEvent
            self.onInterruption = onInterruption
        }

        @MainActor
        func deliver(_ key: CapturedKey) {
            let active = lock.withLock { !$0.stopped && $0.capturing }
            guard active else { return }
            onKey(key)
        }

        func noteEvent(_ message: String) {
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard !self.lock.withLock({ $0.stopped }) else { return }
                    self.onEvent(message)
                }
            }
        }

        func noteInterruption(hadCapturedKeys: Bool) {
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard !self.lock.withLock({ $0.stopped }) else { return }
                    self.onInterruption(hadCapturedKeys)
                }
            }
        }
    }

    /// Start the tap thread if not already running. Returns `false` if macOS
    /// refused tap creation (typically missing Accessibility permission).
    @discardableResult
    func start(capturing: Bool, localAccessibility: SystemShortcuts.LocalAccessibility) -> Bool {
        if isRunning {
            update(capturing: capturing, localAccessibility: localAccessibility)
            return true
        }
        let deliverKey = onKey ?? { _ in }
        let deliverEvent = onEvent ?? { _ in }
        let deliverInterruption = onInterruption ?? { _ in }
        let ctx = Context(capturing: capturing, localAccessibility: localAccessibility,
                          onKey: deliverKey, onEvent: deliverEvent,
                          onInterruption: deliverInterruption)
        let ready = DispatchSemaphore(value: 0)

        let thread = Thread {
            Self.runTapLoop(context: ctx, initialCapturing: capturing, ready: ready)
        }
        thread.name = "app.glassact.viewer.shortcut-tap"
        thread.qualityOfService = .userInteractive
        thread.start()

        ready.wait()
        let started = ctx.lock.withLock { $0.started }
        guard started else { return false }

        context = ctx
        isRunning = true
        healthTimer = Timer.scheduledTimer(withTimeInterval: 60, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.checkHealth() }
        }
        return true
    }

    /// Enable or disable capture and refresh local accessibility exclusions.
    func update(capturing: Bool, localAccessibility: SystemShortcuts.LocalAccessibility) {
        guard let context else { return }
        let handles = context.lock.withLock { state -> TapHandles in
            state.capturing = capturing
            state.localAccessibility = localAccessibility
            if !capturing { state.captureState.reset() }
            return TapHandles(tap: state.stopped ? nil : state.tap)
        }
        if let port = handles.tap {
            CGEvent.tapEnable(tap: port, enable: capturing)
        }
    }

    /// Re-enable the tap if WindowServer quietly disabled it while capturing,
    /// and refresh local accessibility flags (Zoom / VoiceOver).
    func checkHealth() {
        guard let context else { return }
        let a11y = ViewerPermissions.localAccessibility()
        let handles = context.lock.withLock { state -> TapHandles in
            state.localAccessibility = a11y
            return TapHandles(tap: (!state.stopped && state.capturing) ? state.tap : nil)
        }
        if let port = handles.tap, !CGEvent.tapIsEnabled(tap: port) {
            let hadCaptured = context.lock.withLock { state -> Bool in
                let had = !state.captureState.capturedKeysDown.isEmpty
                state.captureState.reset()
                return had
            }
            CGEvent.tapEnable(tap: port, enable: true)
            onEvent?("reenabled=health_check")
            onInterruption?(hadCaptured)
        }
    }

    /// Disable and tear down the tap and its thread. Safe to call repeatedly.
    func stop() {
        healthTimer?.invalidate()
        healthTimer = nil
        guard let context else {
            isRunning = false
            return
        }
        let handles = context.lock.withLock { state -> TapHandles in
            state.stopped = true
            state.capturing = false
            state.captureState.reset()
            return TapHandles(tap: state.tap, runLoop: state.runLoop)
        }
        if let port = handles.tap { CGEvent.tapEnable(tap: port, enable: false) }
        if let runLoop = handles.runLoop { CFRunLoopStop(runLoop) }
        self.context = nil
        isRunning = false
    }

    private nonisolated static func runTapLoop(
        context: Context,
        initialCapturing: Bool,
        ready: DispatchSemaphore
    ) {
        let mask: CGEventMask = (1 << CGEventType.keyDown.rawValue) | (1 << CGEventType.keyUp.rawValue)
        let userInfo = Unmanaged.passUnretained(context).toOpaque()
        guard let port = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: .defaultTap,
            eventsOfInterest: mask,
            callback: Self.eventTapCallback,
            userInfo: userInfo
        ) else {
            ready.signal()
            return
        }

        let runLoop = CFRunLoopGetCurrent()
        let source = CFMachPortCreateRunLoopSource(kCFAllocatorDefault, port, 0)
        if let source {
            CFRunLoopAddSource(runLoop, source, .commonModes)
        }
        CGEvent.tapEnable(tap: port, enable: initialCapturing)
        let handles = TapHandles(tap: port, runLoop: runLoop)
        context.lock.withLock { state in
            state.tap = handles.tap
            state.runLoop = handles.runLoop
            state.started = true
        }
        // Signal from inside the running loop so any subsequent `stop()`
        // calling `CFRunLoopStop` is guaranteed to wake `CFRunLoopRun`.
        CFRunLoopPerformBlock(runLoop, CFRunLoopMode.commonModes.rawValue) {
            ready.signal()
        }
        CFRunLoopRun()

        // `CFMachPortInvalidate` guarantees no further callbacks can fire
        // after it returns, keeping `context` alive for every callback.
        CGEvent.tapEnable(tap: port, enable: false)
        if let source {
            CFRunLoopRemoveSource(runLoop, source, .commonModes)
            CFRunLoopSourceInvalidate(source)
        }
        CFMachPortInvalidate(port)
        context.lock.withLock { state in
            state.tap = nil
            state.runLoop = nil
        }
    }

    private nonisolated static let eventTapCallback: CGEventTapCallBack = { _, type, event, userInfo in
        guard let userInfo else { return Unmanaged.passUnretained(event) }
        let context = Unmanaged<Context>.fromOpaque(userInfo).takeUnretainedValue()

        if type == .tapDisabledByTimeout || type == .tapDisabledByUserInput {
            let (handles, hadCaptured) = context.lock.withLock { state -> (TapHandles, Bool) in
                let had = !state.captureState.capturedKeysDown.isEmpty
                state.captureState.reset()
                let h = TapHandles(tap: (!state.stopped && state.capturing) ? state.tap : nil)
                return (h, had)
            }
            if let portToReenable = handles.tap {
                CGEvent.tapEnable(tap: portToReenable, enable: true)
                context.noteEvent(type == .tapDisabledByTimeout ? "reenabled=timeout" : "reenabled=user_input")
            }
            context.noteInterruption(hadCapturedKeys: hadCaptured)
            return Unmanaged.passUnretained(event)
        }

        guard type == .keyDown || type == .keyUp else {
            return Unmanaged.passUnretained(event)
        }

        let rawKeyCode = event.getIntegerValueField(.keyboardEventKeycode)
        guard (0...Int64(UInt16.max)).contains(rawKeyCode) else {
            return Unmanaged.passUnretained(event)
        }
        let keyCode = UInt16(rawKeyCode)
        let flags = UInt(truncatingIfNeeded: event.flags.rawValue)
        let isKeyDown = (type == .keyDown)

        let shouldSwallow: Bool = context.lock.withLock { state in
            guard !state.stopped, state.capturing else { return false }
            return state.captureState.handle(
                keyCode: keyCode,
                isKeyDown: isKeyDown,
                modifierFlags: flags,
                localAccessibility: state.localAccessibility
            )
        }

        guard shouldSwallow else {
            return Unmanaged.passUnretained(event)
        }

        // Matches Apple's RFBEventHelperd: neutralize the event in place so
        // WindowServer and AppKit do not also act on it locally.
        event.type = .null
        let captured = CapturedKey(keyCode: keyCode, isKeyDown: isKeyDown, modifierFlags: flags)
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                context.deliver(captured)
            }
        }
        return Unmanaged.passUnretained(event)
    }
}
