import GlassActCore

/// macOS system shortcuts forwarded to the remote Mac while a session window
/// has focus (#47).
///
/// The captured set matches Apple's built-in Screen Sharing (`RFBEventHelperd`)
/// bit for bit: function keys F1–F16, ⌘H / ⌘Tab / ⌘Space / ⌘` / ⌘Esc,
/// ⇧⌘Q and ⇧⌘3–6, ⌥⌘D / ⌃⌘D, ⌥⌘T / ⌥⌘\, and the Zoom shortcuts (⌥⌘=, ⌥⌘-,
/// and ⌥⌘8 without ⌃). Mission Control arrows (⌃↑ / ⌃↓ / ⌃← / ⌃→) and hardware
/// media/brightness/volume keys stay local, as do ⌘F5 while local VoiceOver is
/// on and ⌥⌘= / ⌥⌘- / ⌥⌘8 while local Zoom is on.
public enum SystemShortcuts {
    /// Local accessibility features that keep their own shortcuts on this Mac.
    public struct LocalAccessibility: OptionSet, Sendable, Equatable {
        public let rawValue: UInt8
        public init(rawValue: UInt8) { self.rawValue = rawValue }

        /// Local VoiceOver is on: ⌘F5 stays local.
        public static let voiceOver = LocalAccessibility(rawValue: 1 << 0)
        /// Local macOS Zoom is on: ⌥⌘=, ⌥⌘- and ⌥⌘8 (without ⌃) stay local.
        public static let zoom = LocalAccessibility(rawValue: 1 << 1)
    }

    private static let capsLockMask: UInt = 1 << 16
    private static let shiftMask: UInt = 1 << 17
    private static let controlMask: UInt = 1 << 18
    private static let optionMask: UInt = 1 << 19
    private static let commandMask: UInt = 1 << 20

    /// Whether a key-down with Mac virtual `keyCode` and `CGEventFlags` /
    /// `NSEvent.ModifierFlags` `modifierFlags` should be swallowed locally and
    /// forwarded to the remote Mac.
    public static func shouldCapture(
        keyCode: UInt16,
        modifierFlags: UInt,
        localAccessibility: LocalAccessibility = []
    ) -> Bool {
        let shift = modifierFlags & shiftMask != 0
        let control = modifierFlags & controlMask != 0
        let option = modifierFlags & optionMask != 0
        let command = modifierFlags & commandMask != 0

        switch keyCode {
        // Function keys F1–F16 (any modifiers), except ⌘F5 when local VoiceOver is on.
        case 0x7A, 0x78, 0x63, 0x76, // F1–F4
             0x60, 0x61, 0x62, 0x64, // F5–F8
             0x65, 0x6D, 0x67, 0x6F, // F9–F12
             0x69, 0x6B, 0x71, 0x6A: // F13–F16
            if keyCode == 0x60, command, localAccessibility.contains(.voiceOver) {
                return false
            }
            return true

        // ⌘ + H (Hide), Tab (App Switcher), Space (Spotlight), ` (Cycle Windows), Esc (Force Quit).
        case 0x04, 0x30, 0x31, 0x32, 0x35:
            return command

        // ⇧⌘ + Q (Log Out), 3/4/5/6 (Screenshots).
        case 0x0C, 0x14, 0x15, 0x16, 0x17:
            return command && shift

        // ⌥⌘D (Dock) and ⌃⌘D (Look Up).
        case 0x02:
            return command && (option || control)

        // ⌥⌘ + T (Toolbar), \ (Zoom Smooth Images).
        case 0x11, 0x2A:
            return command && option

        // ⌥⌘ + = (Zoom In), - (Zoom Out): stay local while local Zoom is enabled.
        case 0x18, 0x1B:
            return command && option && !localAccessibility.contains(.zoom)

        // ⌥⌘8 (Toggle Zoom, without ⌃): stays local while local Zoom is enabled.
        case 0x1C:
            return command && option && !control && !localAccessibility.contains(.zoom)

        default:
            return false
        }
    }

    /// Tracks keys whose key-down was captured so their matching key-up is also
    /// swallowed and forwarded (even if modifiers were released first), while
    /// an orphan key-up (such as ⌘Tabbing *into* the Viewer) passes through
    /// untouched.
    public struct CaptureState: Sendable, Equatable {
        public private(set) var capturedKeysDown: Set<UInt16> = []

        public init() {}

        /// Decide whether to swallow and forward a key-down or key-up event.
        public mutating func handle(
            keyCode: UInt16,
            isKeyDown: Bool,
            modifierFlags: UInt,
            localAccessibility: LocalAccessibility = []
        ) -> Bool {
            if isKeyDown {
                guard SystemShortcuts.shouldCapture(
                    keyCode: keyCode,
                    modifierFlags: modifierFlags,
                    localAccessibility: localAccessibility
                ) else {
                    return false
                }
                capturedKeysDown.insert(keyCode)
                return true
            }
            return capturedKeysDown.remove(keyCode) != nil
        }

        public mutating func reset() {
            capturedKeysDown.removeAll()
        }
    }

    /// Reconcile the Host's held chord modifiers with `modifierFlags` before
    /// sending a tap-captured key-down.
    ///
    /// The event tap intercepts `keyDown` on its own thread before AppKit
    /// delivers the preceding `flagsChanged` event for ⌘/⇧/⌥/⌃ to `CanvasView`.
    /// Synthesizing any missing modifier presses (and releasing any stale ones)
    /// ensures the Host holds the exact modifier keys before the shortcut key
    /// lands (so `KeyModifiers.posted` stamps the right side bits and the Host
    /// sees ⌘ down before Tab/Space).
    public static func reconcileModifiers(
        modifierFlags: UInt,
        heldKeys: Set<Int>
    ) -> [HeldInput.Event] {
        let expected = KeyModifiers.heldChordModifiers(in: modifierFlags, existing: heldKeys)
        let heldChord = heldKeys.filter { $0 >= 0 && $0 <= Int(UInt16.max) && KeyModifiers.isChordModifier(UInt16($0)) }
        let toRelease = heldChord.subtracting(expected).sorted()
        let toPress = expected.subtracting(heldChord).sorted()
        guard !toRelease.isEmpty || !toPress.isEmpty else { return [] }

        var current = heldChord
        let capsBit: UInt = modifierFlags & capsLockMask
        func forwardedFlags(for codes: Set<Int>) -> Int {
            var bits = capsBit
            for c in codes { bits |= KeyModifiers.sideLessBit(forChordModifier: c) }
            return Int(Int32(bitPattern: KeyModifiers.forwarded(bits)))
        }

        var events: [HeldInput.Event] = []
        events.reserveCapacity(toRelease.count + toPress.count)
        for code in toRelease {
            current.remove(code)
            events.append(HeldInput.Event(kind: 6, x: code, y: 0, a: forwardedFlags(for: current), b: 0))
        }
        for code in toPress {
            current.insert(code)
            events.append(HeldInput.Event(kind: 5, x: code, y: 0, a: forwardedFlags(for: current), b: 0))
        }
        return events
    }
}
