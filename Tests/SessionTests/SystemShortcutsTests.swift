import GlassActCore
import GlassActSession
import Testing

/// `SystemShortcuts`: macOS system shortcut matching (exact Screen Sharing /
/// `RFBEventHelperd` table), orphan key-up filtering, and modifier reconciliation.
@Suite struct SystemShortcutsTests {
    static let capsLock: UInt = 1 << 16
    static let shift: UInt = 1 << 17
    static let control: UInt = 1 << 18
    static let option: UInt = 1 << 19
    static let command: UInt = 1 << 20
    static let lCmd: UInt = command | 0x08
    static let rCmd: UInt = command | 0x10
    static let lShift: UInt = shift | 0x02
    static let lOpt: UInt = option | 0x20
    static let rCtrl: UInt = control | 0x2000

    static let functionKeys: Set<UInt16> = [
        0x7A, 0x78, 0x63, 0x76, // F1–F4
        0x60, 0x61, 0x62, 0x64, // F5–F8
        0x65, 0x6D, 0x67, 0x6F, // F9–F12
        0x69, 0x6B, 0x71, 0x6A, // F13–F16
    ]

    /// Exhaustive check across all 128 virtual key codes × 16 modifier subsets ×
    /// 4 accessibility states against the `RFBEventHelperd` truth table.
    @Test func exhaustiveTruthTableMatchesScreenSharing() {
        let allA11y: [SystemShortcuts.LocalAccessibility] = [[], .voiceOver, .zoom, [.voiceOver, .zoom]]
        for a11y in allA11y {
            for kc in UInt16(0)..<128 {
                for mask in 0..<16 {
                    var flags: UInt = 0
                    if mask & 1 != 0 { flags |= Self.shift }
                    if mask & 2 != 0 { flags |= Self.control }
                    if mask & 4 != 0 { flags |= Self.option }
                    if mask & 8 != 0 { flags |= Self.command }

                    let expected = Self.referenceCaptures(keyCode: kc, flags: flags, a11y: a11y)
                    let actual = SystemShortcuts.shouldCapture(keyCode: kc, modifierFlags: flags, localAccessibility: a11y)
                    #expect(actual == expected, "Mismatch kc=0x\(String(kc, radix: 16)) mask=\(mask) a11y=\(a11y.rawValue)")
                }
            }
        }
    }

    /// Named spot checks for common shortcuts and deliberate non-captures.
    @Test func commonShortcutsAndExclusions() {
        // Captured system shortcuts
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x31, modifierFlags: Self.lCmd))                    // ⌘Space
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x30, modifierFlags: Self.lCmd))                    // ⌘Tab
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x30, modifierFlags: Self.lCmd | Self.lShift))      // ⇧⌘Tab
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x32, modifierFlags: Self.lCmd))                    // ⌘`
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x04, modifierFlags: Self.lCmd))                    // ⌘H
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x04, modifierFlags: Self.lCmd | Self.lOpt))        // ⌥⌘H
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x35, modifierFlags: Self.lCmd | Self.lOpt))        // ⌥⌘Esc
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x0C, modifierFlags: Self.lCmd | Self.lShift))      // ⇧⌘Q
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x14, modifierFlags: Self.lCmd | Self.lShift))      // ⇧⌘3
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x15, modifierFlags: Self.lCmd | Self.lShift))      // ⇧⌘4
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x17, modifierFlags: Self.lCmd | Self.lShift))      // ⇧⌘5
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x16, modifierFlags: Self.lCmd | Self.lShift))      // ⇧⌘6
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x02, modifierFlags: Self.lCmd | Self.lOpt))        // ⌥⌘D
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x02, modifierFlags: Self.lCmd | Self.rCtrl))       // ⌃⌘D
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x11, modifierFlags: Self.lCmd | Self.lOpt))        // ⌥⌘T
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x2A, modifierFlags: Self.lCmd | Self.lOpt))        // ⌥⌘\
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x18, modifierFlags: Self.lCmd | Self.lOpt))        // ⌥⌘=
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x1B, modifierFlags: Self.lCmd | Self.lOpt))        // ⌥⌘-
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x1C, modifierFlags: Self.lCmd | Self.lOpt))        // ⌥⌘8
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x67, modifierFlags: 0))                            // F11
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x60, modifierFlags: Self.lCmd))                    // ⌘F5

        // Deliberately left local or left to AppKit performKeyEquivalent
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x7E, modifierFlags: Self.control))                // ⌃↑ Mission Control
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x7D, modifierFlags: Self.control))                // ⌃↓ App Exposé
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x7B, modifierFlags: Self.control))                // ⌃← Space left
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x7C, modifierFlags: Self.control))                // ⌃→ Space right
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x0C, modifierFlags: Self.lCmd))                   // ⌘Q (AppKit)
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x08, modifierFlags: Self.lCmd))                   // ⌘C (AppKit)
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x02, modifierFlags: Self.lCmd))                   // ⌘D (no ⌥/⌃)
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x1C, modifierFlags: Self.lCmd | Self.lOpt | Self.control)) // ⌃⌥⌘8

        // Local accessibility exclusions
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x60, modifierFlags: Self.lCmd, localAccessibility: .voiceOver))
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x60, modifierFlags: 0, localAccessibility: .voiceOver)) // bare F5 still captured
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x18, modifierFlags: Self.lCmd | Self.lOpt, localAccessibility: .zoom))
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x1B, modifierFlags: Self.lCmd | Self.lOpt, localAccessibility: .zoom))
        #expect(!SystemShortcuts.shouldCapture(keyCode: 0x1C, modifierFlags: Self.lCmd | Self.lOpt, localAccessibility: .zoom))
        // ⌥⌘T and ⌥⌘\ stay captured even when Zoom is enabled (matches RFBEventHelperd).
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x11, modifierFlags: Self.lCmd | Self.lOpt, localAccessibility: .zoom))
        #expect(SystemShortcuts.shouldCapture(keyCode: 0x2A, modifierFlags: Self.lCmd | Self.lOpt, localAccessibility: .zoom))
    }

    @Test func captureStateTracksKeyUpsAndIgnoresOrphans() {
        var state = SystemShortcuts.CaptureState()
        func send(_ kc: UInt16, down: Bool, flags: UInt) -> Bool {
            state.handle(keyCode: kc, isKeyDown: down, modifierFlags: flags)
        }

        // Orphan key-up (e.g. ⌘Tabbing into the Viewer) passes through.
        #expect(!send(0x30, down: false, flags: Self.lCmd))
        #expect(state.capturedKeysDown.isEmpty)

        // Matched key-down, autorepeat, and key-up are all captured.
        #expect(send(0x30, down: true, flags: Self.lCmd))
        #expect(send(0x30, down: true, flags: Self.lCmd))
        #expect(state.capturedKeysDown == [0x30])
        #expect(send(0x30, down: false, flags: Self.lCmd))
        #expect(state.capturedKeysDown.isEmpty)

        // Releasing ⌘ before Tab still captures the matching Tab key-up.
        #expect(send(0x30, down: true, flags: Self.lCmd))
        #expect(send(0x30, down: false, flags: 0))
        #expect(state.capturedKeysDown.isEmpty)

        // Unmatched key passes through without polluting capturedKeysDown.
        #expect(!send(0x08, down: true, flags: Self.lCmd))
        #expect(!send(0x08, down: false, flags: Self.lCmd))
        #expect(state.capturedKeysDown.isEmpty)

        // Reset clears in-flight captured keys (focus loss releases keys on Host separately).
        #expect(send(0x31, down: true, flags: Self.lCmd))
        state.reset()
        #expect(state.capturedKeysDown.isEmpty)
        #expect(!send(0x31, down: false, flags: Self.lCmd))
    }

    @Test func reconcileModifiersSynthesizesMissingAndReleasesStale() {
        // Steady state: no extra events.
        #expect(SystemShortcuts.reconcileModifiers(modifierFlags: Self.lCmd, heldKeys: [55]).isEmpty)

        // Fast ⌘Space where tap beat flagsChanged: synthesize Left ⌘ down first.
        let cmdOnly = Int(Int32(bitPattern: KeyModifiers.forwarded(Self.command)))
        #expect(SystemShortcuts.reconcileModifiers(modifierFlags: Self.lCmd, heldKeys: [])
            == [HeldInput.Event(kind: 5, x: 55, y: 0, a: cmdOnly, b: 0)])

        // Right ⌘ preserves exact right-side key code (54).
        #expect(SystemShortcuts.reconcileModifiers(modifierFlags: Self.rCmd, heldKeys: [])
            == [HeldInput.Event(kind: 5, x: 54, y: 0, a: cmdOnly, b: 0)])

        // Multiple missing modifiers press in code order with progressive flags.
        let cmdShift = Int(Int32(bitPattern: KeyModifiers.forwarded(Self.command | Self.shift)))
        #expect(SystemShortcuts.reconcileModifiers(modifierFlags: Self.lCmd | Self.lShift, heldKeys: [])
            == [HeldInput.Event(kind: 5, x: 55, y: 0, a: cmdOnly, b: 0),
                HeldInput.Event(kind: 5, x: 56, y: 0, a: cmdShift, b: 0)])

        // Stale held modifier is released before the shortcut key; non-chord keys (CapsLock 57, Fn 63, Space 49) untouched.
        let cmdCaps = Int(Int32(bitPattern: KeyModifiers.forwarded(Self.command | Self.capsLock)))
        #expect(SystemShortcuts.reconcileModifiers(modifierFlags: Self.lCmd | Self.capsLock,
                                                   heldKeys: [49, 55, 56, 57, 63])
            == [HeldInput.Event(kind: 6, x: 56, y: 0, a: cmdCaps, b: 0)])
    }

    /// Independent mirror of Apple's `RFBEventHelperd` bitmask dispatch logic.
    private static func referenceCaptures(
        keyCode kc: UInt16,
        flags: UInt,
        a11y: SystemShortcuts.LocalAccessibility
    ) -> Bool {
        if flags & 0x100000 != 0, kc == 0x60, a11y.contains(.voiceOver) { return false }
        let cmdOpt = flags & 0x180000
        if cmdOpt == 0x180000, a11y.contains(.zoom) {
            if kc >= 0x60, kc <= 0x7A, ((0x0542_AEBF >> (kc - 0x60)) & 1) != 0 { return true }
            if kc <= 0x35 {
                if ((UInt64(0x00F0_1000) >> kc) & 1) != 0 { return (~flags & 0x120000) == 0 }
                if ((UInt64(0x0027_0000_0000_0010) >> kc) & 1) != 0 { return flags & 0x100000 != 0 }
                if ((UInt64(0x0000_0400_0002_0000) >> kc) & 1) != 0 { return true }
            }
            if kc == 0x02 { return flags & 0x100000 != 0 && flags & 0xC0000 != 0 }
            return false
        }
        if kc > 0x5F {
            return kc <= 0x7A && ((0x0542_AEBF >> (kc - 0x60)) & 1) != 0
        }
        if kc > 0x17 {
            if kc > 0x35 { return false }
            if ((UInt64(0x0027_0000_0000_0000) >> kc) & 1) != 0 { return flags & 0x100000 != 0 }
            if ((UInt64(0x0000_0400_0900_0000) >> kc) & 1) != 0 { return cmdOpt == 0x180000 }
            if kc == 0x1C { return (flags & 0x1C0000) == 0x180000 }
            return false
        }
        if kc > 0x10 {
            if kc >= 0x14, kc <= 0x17 { return (~flags & 0x120000) == 0 }
            if kc == 0x11 { return cmdOpt == 0x180000 }
            return false
        }
        if kc == 0x02 { return flags & 0x100000 != 0 && flags & 0xC0000 != 0 }
        if kc == 0x04 { return flags & 0x100000 != 0 }
        if kc == 0x0C { return (~flags & 0x120000) == 0 }
        return false
    }
}
