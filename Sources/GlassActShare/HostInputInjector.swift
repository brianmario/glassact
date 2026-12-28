import ApplicationServices
public import CoreGraphics
import GlassActCore

/// Low-level event posting sink for `HostInputInjector`.
///
/// Production macOS Hosts use `CGEventInputSink`; tests inject a recording fake
/// to verify button/key tracking, clamping, repeats, surrogate-safe Unicode
/// chunking, and disconnect release without touching the WindowServer HID tap.
public protocol InputEventSink: AnyObject, Sendable {
    var isTrusted: Bool { get }
    func currentPointerLocation() -> CGPoint?
    func postMouse(type: CGEventType, at point: CGPoint, button: CGMouseButton, clickState: Int64, heldKeyCodes: Set<Int>)
    func postScroll(pixels: Bool, deltaX: Int32, deltaY: Int32, heldKeyCodes: Set<Int>)
    func postKey(code: CGKeyCode, keyDown: Bool, repeated: Bool, rawFlags: UInt32, heldKeyCodes: Set<Int>)
    func postKeyPress(code: CGKeyCode)
    func postUnicodeChunk(_ utf16: [UInt16])
    func postKeyRelease(code: CGKeyCode)
}

/// Default macOS HID event sink posting through `CGEvent.post(tap: .cghidEventTap)`
/// on a private event source (isolated from physical keyboard and WindowServer
/// `combinedSessionState` races).
public final class CGEventInputSink: InputEventSink, @unchecked Sendable {
    private static let clearedModifierBits: UInt64 = KeyModifiers.clearedCGEventModifierBits
    private static let intrinsicKeyFlagBits: UInt64 =
        CGEventFlags.maskNumericPad.rawValue
        | CGEventFlags.maskSecondaryFn.rawValue
        | CGEventFlags.maskHelp.rawValue

    private let keySource = CGEventSource(stateID: .privateState)

    public init() {}

    public var isTrusted: Bool {
        AXIsProcessTrusted()
    }

    public func currentPointerLocation() -> CGPoint? {
        CGEvent(source: nil)?.location
    }

    /// Constructs a mouse `CGEvent` on the private `keySource` with authoritative
    /// modifier flags derived from `heldKeyCodes` (preserving non-modifier flags
    /// such as `.maskNonCoalesced`). Using `source: nil` would read
    /// `kCGEventSourceStateCombinedSessionState`, which can still carry stale
    /// `.maskCommand` right after an asynchronous `.cghidEventTap` `keyUp(55)`.
    public func makeMouseEvent(
        type: CGEventType,
        at point: CGPoint,
        button: CGMouseButton,
        clickState: Int64,
        heldKeyCodes: Set<Int>
    ) -> CGEvent? {
        guard let ev = CGEvent(mouseEventSource: keySource, mouseType: type,
                               mouseCursorPosition: point, mouseButton: button) else { return nil }
        if clickState > 0 { ev.setIntegerValueField(.mouseEventClickState, value: clickState) }
        Self.stampHeldModifiers(heldKeyCodes, onto: ev)
        return ev
    }

    /// Constructs a scroll `CGEvent` on the private `keySource` with authoritative
    /// modifier flags derived from `heldKeyCodes`.
    public func makeScrollEvent(
        pixels: Bool,
        deltaX: Int32,
        deltaY: Int32,
        heldKeyCodes: Set<Int>
    ) -> CGEvent? {
        guard let ev = CGEvent(scrollWheelEvent2Source: keySource, units: pixels ? .pixel : .line,
                               wheelCount: 2, wheel1: deltaY, wheel2: deltaX, wheel3: 0) else { return nil }
        Self.stampHeldModifiers(heldKeyCodes, onto: ev)
        return ev
    }

    private static func stampHeldModifiers(_ heldKeyCodes: Set<Int>, onto event: CGEvent) {
        let base = event.flags.rawValue & ~clearedModifierBits
        let held = UInt64(KeyModifiers.flags(forHeldKeyCodes: heldKeyCodes))
        event.flags = CGEventFlags(rawValue: base | held)
    }

    public func postMouse(type: CGEventType, at point: CGPoint, button: CGMouseButton, clickState: Int64, heldKeyCodes: Set<Int>) {
        makeMouseEvent(type: type, at: point, button: button, clickState: clickState, heldKeyCodes: heldKeyCodes)?
            .post(tap: .cghidEventTap)
    }

    public func postScroll(pixels: Bool, deltaX: Int32, deltaY: Int32, heldKeyCodes: Set<Int>) {
        makeScrollEvent(pixels: pixels, deltaX: deltaX, deltaY: deltaY, heldKeyCodes: heldKeyCodes)?
            .post(tap: .cghidEventTap)
    }

    /// Constructs a keyboard `CGEvent` on the private `keySource` with
    /// sanitized device-independent flags, lower-16-bit `IOLLEvent.h`
    /// `NX_DEVICE*KEYMASK` modifier bits, and preserved non-modifier and
    /// intrinsic key flags (`.maskNumericPad`, `.maskSecondaryFn`, `.maskHelp`).
    public func makeKeyEvent(
        code: CGKeyCode,
        keyDown: Bool,
        repeated: Bool,
        rawFlags: UInt32,
        heldKeyCodes: Set<Int>
    ) -> CGEvent? {
        guard let ev = CGEvent(keyboardEventSource: keySource, virtualKey: code, keyDown: keyDown) else { return nil }
        if repeated { ev.setIntegerValueField(.keyboardEventAutorepeat, value: 1) }
        // Keep non-modifier flags CoreGraphics initializes on keyboard events
        // (such as 0x2000_0000 and .maskNonCoalesced), plus the flags a
        // non-modifier key carries itself (numeric pad, secondary fn, help on
        // arrows, F1–F20, navigation and keypad keys), which synthetic or agent
        // events may omit. Not for modifier keys (54–63): fn's own flag would
        // keep fn held through its key-up.
        let base = ev.flags.rawValue & ~Self.clearedModifierBits
        let intrinsic: UInt64 = (54...63).contains(Int(code))
            ? 0
            : ((ev.flags.rawValue & Self.intrinsicKeyFlagBits)
               | UInt64(KeyModifiers.intrinsicFlags(forKeyCode: code)))
        let posted = UInt64(KeyModifiers.posted(
            rawFlags,
            keyCode: code,
            keyDown: keyDown,
            heldKeyCodes: heldKeyCodes
        ))
        ev.flags = CGEventFlags(rawValue: base | intrinsic | posted)
        return ev
    }

    /// Constructs a modifier-free Unicode keyboard `CGEvent` on the private
    /// `keySource`, preserving CoreGraphics's non-modifier event bits.
    public func makeUnicodeEvent(_ utf16: [UInt16], keyDown: Bool) -> CGEvent? {
        guard let ev = CGEvent(keyboardEventSource: keySource, virtualKey: 0, keyDown: keyDown) else { return nil }
        ev.flags = CGEventFlags(rawValue: ev.flags.rawValue & ~Self.clearedModifierBits)
        ev.keyboardSetUnicodeString(stringLength: utf16.count, unicodeString: utf16)
        return ev
    }

    public func postKey(code: CGKeyCode, keyDown: Bool, repeated: Bool, rawFlags: UInt32, heldKeyCodes: Set<Int>) {
        makeKeyEvent(code: code, keyDown: keyDown, repeated: repeated, rawFlags: rawFlags, heldKeyCodes: heldKeyCodes)?
            .post(tap: .cghidEventTap)
    }

    public func postKeyPress(code: CGKeyCode) {
        for down in [true, false] {
            makeKeyEvent(code: code, keyDown: down, repeated: false, rawFlags: 0, heldKeyCodes: [])?
                .post(tap: .cghidEventTap)
        }
    }

    public func postUnicodeChunk(_ utf16: [UInt16]) {
        for down in [true, false] {
            makeUnicodeEvent(utf16, keyDown: down)?.post(tap: .cghidEventTap)
        }
    }

    public func postKeyRelease(code: CGKeyCode) {
        makeKeyEvent(code: code, keyDown: false, repeated: false, rawFlags: 0, heldKeyCodes: [])?
            .post(tap: .cghidEventTap)
    }
}

/// Translates wire `INPUT` and `TEXT_INPUT` messages into host HID events while
/// tracking held mouse buttons and keys so disconnects never leave modifiers or
/// clicks stuck down.
///
/// Confined to the engine's serial queue (`encodeQueue`); `@unchecked Sendable`
/// so a Host coordinator can own it across queue hops.
public final class HostInputInjector: @unchecked Sendable {
    public enum TextSegment: Equatable, Sendable {
        case keyPress(CGKeyCode)
        case unicode([UInt16])
    }

    private let sink: any InputEventSink
    private let ensureTrusted: @Sendable () -> Bool
    /// Bitmask of held mouse buttons (bit 0 left, bit 1 right, bit 2 other).
    public private(set) var mouseButtonsDown = 0
    /// Currently held virtual key codes.
    public private(set) var keysDown: Set<Int> = []
    private var heldClickState: Int64 = 1
    private var loggedFirstInject = false

    /// What one open press that carried a character (`b` ≠ 0, §3.8), keyed by
    /// its incoming key code (`x`), resolved to on its down. Repeats, the up and
    /// every release use this, never a new lookup.
    public enum ResolvedPress: Equatable, Sendable {
        /// Post this key. `chord`: the flags came from the viewer (`b` < 0);
        /// otherwise they are the layout's own Shift/Option for the text.
        case key(code: CGKeyCode, flags: UInt32, chord: Bool)
        /// Type this text on down and repeat; the up posts nothing.
        case unicode([UInt16])
        /// Post nothing on down, repeat or up.
        case nothing
    }

    /// The table for the Mac's current layout, or nil (keys that carry a
    /// character then post by position).
    private let layoutTable: @Sendable () -> LayoutKeyTable?
    /// Open presses that carried a character, by incoming key code.
    public private(set) var resolvedPresses: [Int: ResolvedPress] = [:]

    public init(sink: any InputEventSink = CGEventInputSink(),
                ensureTrusted: (@Sendable () -> Bool)? = nil,
                layoutTable: (@Sendable () -> LayoutKeyTable?)? = nil) {
        self.sink = sink
        self.ensureTrusted = ensureTrusted ?? { sink.isTrusted }
        self.layoutTable = layoutTable ?? { LiveKeyboardLayout.shared.table() }
    }

    public var hasHeldInput: Bool {
        !keysDown.isEmpty || mouseButtonsDown != 0
    }

    /// True when `kind` is a mouse-up or key-up releasing input this session
    /// currently holds. Used by policy gates so a paused/denied session can
    /// still release its own held buttons/keys without altering local input.
    public func isReleaseOfHeldInput(kind: Int, canvasX: Int, button: Int) -> Bool {
        (kind == 3 && mouseButtonsDown & (1 << button) != 0) || (kind == 6 && keysDown.contains(canvasX))
    }

    /// Injects a single wire `INPUT` event (already stripped of `InputFlags`).
    /// `encodeQueue` only.
    public func inject(
        kind: Int,
        canvasX: Int,
        canvasY: Int,
        a: Int,
        b: Int,
        scope: CaptureScopeState.Snapshot,
        mappingScale: CGFloat,
        onFirstInject: ((Int) -> Void)? = nil,
        onTextFocusPoke: () -> Void = {}
    ) {
        guard ensureTrusted() else { return }
        if !loggedFirstInject {
            loggedFirstInject = true
            onFirstInject?(kind)
        }
        // Sharing a display, the pointer stays on it: a drag past the picture's
        // edge doesn't land on a neighbouring screen the viewer can't see.
        let (cx, cy) = scope.singleWindowID == 0
            ? PointerInput.onPicture(kind: kind, x: canvasX, y: canvasY,
                                     width: scope.captureWidth, height: scope.captureHeight)
            : (canvasX, canvasY)
        let gx = scope.contentOrigin.x + CGFloat(cx) / mappingScale
        let gy = scope.contentOrigin.y + CGFloat(cy) / mappingScale
        let pt = CGPoint(x: gx, y: gy)
        switch kind {
        case 1: // move (or drag if a button is held)
            if mouseButtonsDown != 0 {
                let (type, button) = draggedTypeForHeldButton()
                sink.postMouse(type: type, at: pt, button: button, clickState: heldClickState, heldKeyCodes: keysDown)
            } else {
                sink.postMouse(type: .mouseMoved, at: pt, button: .left, clickState: 0, heldKeyCodes: keysDown)
            }
        case 2, 3: // mouse down / up
            let button: CGMouseButton = b == 1 ? .right : (b == 2 ? .center : .left)
            let bit = 1 << b
            if kind == 2 { mouseButtonsDown |= bit } else { mouseButtonsDown &= ~bit }
            if kind == 3 { onTextFocusPoke() }
            let type: CGEventType
            switch (kind, button) {
            case (2, .left): type = .leftMouseDown
            case (3, .left): type = .leftMouseUp
            case (2, .right): type = .rightMouseDown
            case (3, .right): type = .rightMouseUp
            case (2, _): type = .otherMouseDown
            default: type = .otherMouseUp
            }
            // The viewer's click count (0 is read as 1): a double-click is
            // two downs/ups with click state 1 then 2 — stamped 1 every
            // time, apps would see only single clicks.
            let clickState = Int64(max(1, min(a, 32)))
            if kind == 2 { heldClickState = clickState }
            sink.postMouse(type: type, at: pt, button: button, clickState: clickState, heldKeyCodes: keysDown)
        case 4, 7: // scroll: 4 = lines (wheel mouse), 7 = points (trackpad)
            sink.postScroll(pixels: kind == 7, deltaX: Int32(a), deltaY: Int32(b), heldKeyCodes: keysDown)
        case 5, 6: // key down / up
            let rawFlags = UInt32(bitPattern: Int32(a))
            // Self-heal any chord modifier (⌘, ⇧, ⌥, ⌃) still recorded in keysDown
            // whose side-less bit is absent from this non-modifier key event's
            // authoritative flags, so a lost modifier-up can never stay latched for
            // subsequent mouse clicks or scrolls.
            if !(54...63).contains(canvasX), !keysDown.isEmpty {
                var stale: [Int] = []
                for code in keysDown where code >= 0 && code <= Int(UInt16.max)
                    && KeyModifiers.isChordModifier(UInt16(code))
                    && (UInt(rawFlags) & KeyModifiers.sideLessBit(forChordModifier: code)) == 0 {
                    stale.append(code)
                }
                if !stale.isEmpty {
                    stale.sort()
                    let capsOnly = rawFlags & KeyModifiers.forwarded(1 << 16)
                    for code in stale {
                        keysDown.remove(code)
                        let remaining = KeyModifiers.forwarded(UInt(KeyModifiers.flags(forHeldKeyCodes: keysDown))) | capsOnly
                        sink.postKey(code: CGKeyCode(code), keyDown: false, repeated: false,
                                     rawFlags: remaining, heldKeyCodes: keysDown)
                    }
                }
            }
            // A key that says which character it means (`b` ≠ 0).
            if injectResolvedKey(down: kind == 5, code: canvasX, rawFlags: rawFlags, b: b,
                                 onTextFocusPoke: onTextFocusPoke) { break }
            // A down for a key already down is the Viewer's key repeat: mark it
            // one, as a keyboard's repeats are (and Screen Sharing's), so apps
            // and VMs don't read it as a fresh press.
            let repeated = kind == 5 && keysDown.contains(canvasX)
            if kind == 5 {
                keysDown.insert(canvasX)
            } else {
                keysDown.remove(canvasX)
                onTextFocusPoke()
            }
            sink.postKey(code: CGKeyCode(canvasX), keyDown: kind == 5, repeated: repeated,
                         rawFlags: rawFlags, heldKeyCodes: keysDown)
        default:
            break
        }
    }

    /// A key that carries a character (`b` ≠ 0 on its down), by one press start
    /// to end: the down resolves it on the Mac's current layout and keeps the
    /// answer; a repeat reuses it; the up releases what it resolved to.
    /// False (nothing done) for a key posted by position: `b` = 0 on a new
    /// press, a down for a press already open without a character, an up of
    /// such a press, or a resolution of `.positional`.
    private func injectResolvedKey(down: Bool, code incoming: Int, rawFlags: UInt32, b: Int,
                                   onTextFocusPoke: () -> Void) -> Bool {
        let repeated = down && keysDown.contains(incoming)
        let press: ResolvedPress
        if let open = resolvedPresses[incoming] {
            press = open
        } else {
            // (a modifier key types nothing: a character on one is ignored)
            guard down, b != 0, !repeated, !(54...63).contains(incoming) else { return false }
            switch layoutTable()?.resolve(b: Int32(truncatingIfNeeded: b), flags: rawFlags) ?? .positional {
            case .positional:
                return false
            case let .key(code, flags):
                press = .key(code: code, flags: flags, chord: b < 0)
            case let .unicodeText(text):
                press = .unicode(Array(text.utf16))
            case .nothing:
                press = .nothing
            }
        }
        if down {
            keysDown.insert(incoming)
            resolvedPresses[incoming] = press
        } else {
            keysDown.remove(incoming)
            resolvedPresses[incoming] = nil
            onTextFocusPoke()
        }
        switch press {
        case let .key(code, flags, chord):
            // A chord posts the viewer's flags, the up its own, as a key without
            // a character does; text posts exactly the layout's Shift/Option.
            let posted = chord && !down ? rawFlags : flags
            sink.postKey(code: code, keyDown: down, repeated: repeated,
                         rawFlags: posted, heldKeyCodes: keysDown)
        case let .unicode(units):
            if down { sink.postUnicodeChunk(units) }
        case .nothing:
            break
        }
        return true
    }

    /// `TEXT_INPUT` → Unicode key events (20 UTF-16 units per event, the most
    /// apps take at once; never splitting a surrogate pair). Newlines and tabs
    /// press Return (36) and Tab (48), so forms submit and fields advance the
    /// way typing does.
    public func injectText(_ text: String) {
        guard ensureTrusted() else { return }
        for segment in Self.textSegments(for: text) {
            switch segment {
            case let .keyPress(code):
                sink.postKeyPress(code: code)
            case let .unicode(chunk):
                sink.postUnicodeChunk(chunk)
            }
        }
    }

    /// Splits text into surrogate-safe UTF-16 chunks (`<= maxUTF16Units`) and
    /// Return/Tab key presses.
    public static func textSegments(for text: String, maxUTF16Units: Int = 20) -> [TextSegment] {
        var result: [TextSegment] = []
        let limit = max(2, maxUTF16Units)
        func appendRun(_ run: Substring) {
            let units = Array(run.utf16)
            var i = 0
            while i < units.count {
                var end = min(i + limit, units.count)
                if end < units.count, UTF16.isTrailSurrogate(units[end]) { end -= 1 }
                if end <= i { end = min(i + 2, units.count) }
                result.append(.unicode(Array(units[i..<end])))
                i = end
            }
        }
        var run = text[...]
        while let idx = run.firstIndex(where: { $0 == "\n" || $0 == "\r" || $0 == "\r\n" || $0 == "\t" }) {
            appendRun(run[..<idx])
            result.append(.keyPress(run[idx] == "\t" ? 48 : 36))
            run = run[run.index(after: idx)...]
        }
        appendRun(run)
        return result
    }

    /// Releases every key and mouse button still held when a session ends, so
    /// a dropped connection never leaves modifiers or clicks stuck down.
    /// Never prompts for Accessibility; checks `sink.isTrusted` directly.
    @discardableResult
    public func releaseHeldInput() -> (keys: Int, mouse: Bool) {
        let releasedKeys = keysDown.count
        let hadMouse = mouseButtonsDown != 0
        defer {
            keysDown.removeAll()
            resolvedPresses.removeAll()
            mouseButtonsDown = 0
        }
        guard (releasedKeys > 0 || hadMouse), sink.isTrusted else { return (0, false) }
        // Release non-modifier keys first, then modifiers, in deterministic key-code
        // order so chorded keys never lift after their modifier has already gone up.
        let nonModifiers = keysDown.filter { !(54...63).contains($0) }.sorted()
        let modifiers = keysDown.filter { (54...63).contains($0) }.sorted()
        for code in nonModifiers + modifiers {
            // A press that carried a character releases what it resolved to.
            switch resolvedPresses[code] {
            case nil: sink.postKeyRelease(code: CGKeyCode(code))
            case let .key(resolved, _, _)?: sink.postKeyRelease(code: resolved)
            case .unicode?, .nothing?: break
            }
        }
        keysDown.removeAll()
        let at = sink.currentPointerLocation() ?? .zero
        for (bit, type, button) in [(0, CGEventType.leftMouseUp, CGMouseButton.left),
                                    (1, .rightMouseUp, .right), (2, .otherMouseUp, .center)]
        where mouseButtonsDown & (1 << bit) != 0 {
            sink.postMouse(type: type, at: at, button: button, clickState: 0, heldKeyCodes: [])
        }
        return (releasedKeys, hadMouse)
    }

    /// Moves the pointer to `point` (global display points), posting a drag
    /// event if this session currently holds a mouse button so a drag can carry
    /// a window across displays after `DISPLAY_SELECT`. Never prompts for
    /// Accessibility; checks `sink.isTrusted` directly.
    public func placePointer(at point: CGPoint) {
        guard sink.isTrusted else { return }
        if mouseButtonsDown != 0 {
            let (type, button) = draggedTypeForHeldButton()
            sink.postMouse(type: type, at: point, button: button, clickState: heldClickState, heldKeyCodes: keysDown)
        } else {
            sink.postMouse(type: .mouseMoved, at: point, button: .left, clickState: 0, heldKeyCodes: keysDown)
        }
    }

    private func draggedTypeForHeldButton() -> (CGEventType, CGMouseButton) {
        if mouseButtonsDown & 0b010 != 0 { return (.rightMouseDragged, .right) }
        if mouseButtonsDown & 0b100 != 0 { return (.otherMouseDragged, .center) }
        return (.leftMouseDragged, .left)
    }

    public static func inputName(_ kind: Int) -> String {
        switch kind {
        case 1: "move"
        case 2: "mouse down"
        case 3: "mouse up"
        case 4, 7: "scroll"
        case 5: "key down"
        case 6: "key up"
        default: "input \(kind)"
        }
    }

    /// INPUT's `b` as the injector may use it. An agent's keys post by position
    /// (`b` = 0): the audit log records the key code sent (§14), so that has to
    /// be the key pressed. Other kinds keep `b` (a button, a scroll's dy).
    public static func admittedB(kind: Int, b: Int, agentInput: Bool) -> Int {
        agentInput && (kind == 5 || kind == 6) ? 0 : b
    }

    /// A key-down for the audit log: shortcuts (⌘, ⌃ or ⌥ held) by key code;
    /// anything else typed is only counted, since the codes in order spell out
    /// what was typed, which may be a password (§14).
    public static func auditKey(code: Int, flags: Int) -> String {
        let raw = CGEventFlags(rawValue: UInt64(UInt32(bitPattern: Int32(truncatingIfNeeded: flags))))
        guard !raw.isDisjoint(with: [.maskCommand, .maskControl, .maskAlternate]) else {
            return "(typing: key not recorded)"
        }
        return "key \(code) flags \(String(raw.rawValue, radix: 16))"
    }
}
