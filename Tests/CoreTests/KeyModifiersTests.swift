import Testing
@testable import GlassActCore

/// Modifier keys as the Viewer forwards them: each flags-changed event names
/// one key, and whether it went down or up comes from that key's own bit.
@Suite struct KeyModifiersTests {
    // NSEvent raw flags as a keyboard sends them: device-independent plus
    // the left/right device bit.
    static let lCmd: UInt = KeyModifiers.command | 0x08
    static let rCmd: UInt = KeyModifiers.command | 0x10
    static let lOpt: UInt = KeyModifiers.option | 0x20
    static let lShift: UInt = KeyModifiers.shift | 0x02

    @Test func pressingAndReleasingOneModifier() {
        #expect(KeyModifiers.isDown(keyCode: 55, modifierFlags: Self.lCmd) == true)
        #expect(KeyModifiers.isDown(keyCode: 55, modifierFlags: 0) == false)
    }

    /// ⌘⌥→ then releasing ⌥ first: ⌥ goes up although ⌘ is still held.
    @Test func releasingOneModifierWhileAnotherIsHeld() {
        #expect(KeyModifiers.isDown(keyCode: 58, modifierFlags: Self.lCmd | Self.lOpt) == true)
        #expect(KeyModifiers.isDown(keyCode: 58, modifierFlags: Self.lCmd) == false)
        #expect(KeyModifiers.isDown(keyCode: 55, modifierFlags: 0) == false)
    }

    /// Both ⌘ keys held, then the left one released.
    @Test func leftAndRightAreTrackedApart() {
        #expect(KeyModifiers.isDown(keyCode: 55, modifierFlags: Self.rCmd) == false)
        #expect(KeyModifiers.isDown(keyCode: 54, modifierFlags: Self.rCmd) == true)
    }

    /// No device bits (a synthetic event): the side-less flag decides.
    @Test func withoutDeviceBits() {
        #expect(KeyModifiers.isDown(keyCode: 56, modifierFlags: KeyModifiers.shift) == true)
        #expect(KeyModifiers.isDown(keyCode: 60, modifierFlags: KeyModifiers.command) == false)
    }

    @Test func capsLockAndFunction() {
        #expect(KeyModifiers.isDown(keyCode: 57, modifierFlags: KeyModifiers.capsLock) == true)
        #expect(KeyModifiers.isDown(keyCode: 57, modifierFlags: 0) == false)
        #expect(KeyModifiers.isDown(keyCode: 63, modifierFlags: KeyModifiers.function) == true)
        #expect(KeyModifiers.isDown(keyCode: 63, modifierFlags: Self.lShift) == false)
    }

    @Test func notAModifierKey() {
        #expect(KeyModifiers.isDown(keyCode: 124, modifierFlags: Self.lCmd) == nil)
    }

    /// An arrow keeps its numeric-pad and function flags; device bits and
    /// help are dropped.
    @Test func forwardedFlags() {
        let arrow = Self.lCmd | Self.lOpt | KeyModifiers.numericPad | KeyModifiers.function | (1 << 22)
        #expect(KeyModifiers.forwarded(arrow)
            == UInt32(KeyModifiers.command | KeyModifiers.option | KeyModifiers.numericPad | KeyModifiers.function))
    }

    /// The Host's posted flags: ⌘ held, then V. Both events carry the left
    /// ⌘ device bit, as a keyboard's do (a VM's view reads ⌘ from it).
    @Test func postedFlagsCarryEachHeldModifiersSide() {
        let cmd = UInt32(KeyModifiers.command)
        #expect(KeyModifiers.posted(cmd, heldKeyCodes: [55]) == UInt32(Self.lCmd))
        #expect(KeyModifiers.posted(cmd, heldKeyCodes: [55, 9]) == UInt32(Self.lCmd))
        #expect(KeyModifiers.posted(cmd, heldKeyCodes: [54]) == UInt32(Self.rCmd))
        #expect(KeyModifiers.posted(cmd, heldKeyCodes: [54, 55]) == UInt32(Self.lCmd | 0x10))
        let cmdShift = UInt32(KeyModifiers.command | KeyModifiers.shift)
        #expect(KeyModifiers.posted(cmdShift, heldKeyCodes: [55, 56, 9]) == UInt32(Self.lCmd | Self.lShift))
    }

    /// ⌘'s key-up: the Viewer's flags no longer have ⌘, so no side bit
    /// either, even if the Host's set of held keys disagrees for a moment.
    /// Keys that aren't modifiers, caps lock and fn add nothing.
    @Test func postedFlagsNeverContradictTheSideLessFlags() {
        #expect(KeyModifiers.posted(0, heldKeyCodes: [55]) == 0)
        #expect(KeyModifiers.posted(0, heldKeyCodes: [9, 57, 63]) == 0)
        let fnPad = UInt32(KeyModifiers.function | KeyModifiers.numericPad)
        #expect(KeyModifiers.posted(fnPad, heldKeyCodes: [123]) == fnPad)
        // An agent's ⌘ with no ⌘ key pressed: unchanged, as before.
        #expect(KeyModifiers.posted(UInt32(KeyModifiers.command), heldKeyCodes: [9]) == UInt32(KeyModifiers.command))
    }

    @Test func chordModifierClassification() {
        for code: UInt16 in [54, 55, 56, 58, 59, 60, 61, 62] {
            #expect(KeyModifiers.isChordModifier(code))
        }
        // Caps Lock (57), Fn (63), and ordinary keys are not chord modifiers.
        for code: UInt16 in [0, 48, 49, 57, 63, 123] {
            #expect(!KeyModifiers.isChordModifier(code))
        }
    }

    @Test func heldChordModifiersFromFlags() {
        #expect(KeyModifiers.heldChordModifiers(in: Self.lCmd) == [55])
        #expect(KeyModifiers.heldChordModifiers(in: Self.rCmd) == [54])
        #expect(KeyModifiers.heldChordModifiers(in: Self.lCmd | Self.rCmd) == [54, 55])
        #expect(KeyModifiers.heldChordModifiers(in: Self.lCmd | Self.lShift | Self.lOpt) == [55, 56, 58])
        #expect(KeyModifiers.heldChordModifiers(in: KeyModifiers.control | 0x2000) == [62])
        // Synthetic flags (no device bits): defaults to left, or keeps an existing side.
        #expect(KeyModifiers.heldChordModifiers(in: KeyModifiers.command) == [55])
        #expect(KeyModifiers.heldChordModifiers(in: KeyModifiers.command, existing: [54]) == [54])
        #expect(KeyModifiers.heldChordModifiers(in: KeyModifiers.command, existing: [54, 55]) == [54, 55])
        // A stale device bit without its side-less flag never yields a held modifier.
        #expect(KeyModifiers.heldChordModifiers(in: 0x08).isEmpty)
    }

    /// Another modifier's device bit (e.g. physical Left ⇧ `0x0002`) must not mask a
    /// synthetic/remapped modifier whose pair carries only the side-less flag (`0x0018` ⌘,
    /// `0x0006` ⇧, `0x0060` ⌥, `0x2001` ⌃).
    @Test func perPairDeviceMasksIsolateMixedPhysicalAndSyntheticModifiers() {
        // Physical Left ⇧ held (shift | 0x0002) while synthetic ⌘ is pressed (no 0x0018 device bits).
        let physShiftPlusSynthCmd = Self.lShift | KeyModifiers.command
        #expect(KeyModifiers.isDown(keyCode: 55, modifierFlags: physShiftPlusSynthCmd) == true)
        #expect(KeyModifiers.isDown(keyCode: 54, modifierFlags: physShiftPlusSynthCmd) == true)
        #expect(KeyModifiers.isDown(keyCode: 56, modifierFlags: physShiftPlusSynthCmd) == true)
        #expect(KeyModifiers.isDown(keyCode: 60, modifierFlags: physShiftPlusSynthCmd) == false)

        // Synthetic ⌘ released while physical Left ⇧ stays held -> ⌘ reads up.
        #expect(KeyModifiers.isDown(keyCode: 55, modifierFlags: Self.lShift) == false)
        #expect(KeyModifiers.isDown(keyCode: 54, modifierFlags: Self.lShift) == false)

        // Physical Left ⌘ held (command | 0x0008) while synthetic ⇧, ⌥, or ⌃ is pressed.
        #expect(KeyModifiers.isDown(keyCode: 56, modifierFlags: Self.lCmd | KeyModifiers.shift) == true)
        #expect(KeyModifiers.isDown(keyCode: 58, modifierFlags: Self.lCmd | KeyModifiers.option) == true)
        #expect(KeyModifiers.isDown(keyCode: 59, modifierFlags: Self.lCmd | KeyModifiers.control) == true)
        #expect(KeyModifiers.isDown(keyCode: 62, modifierFlags: Self.lCmd | KeyModifiers.control) == true)

        // Right ⌃ device bit (0x2000) isolates Left vs Right ⌃ without affecting synthetic ⌘.
        let rCtrlPlusSynthCmd: UInt = KeyModifiers.control | 0x2000 | KeyModifiers.command
        #expect(KeyModifiers.isDown(keyCode: 62, modifierFlags: rCtrlPlusSynthCmd) == true)
        #expect(KeyModifiers.isDown(keyCode: 59, modifierFlags: rCtrlPlusSynthCmd) == false)
        #expect(KeyModifiers.isDown(keyCode: 55, modifierFlags: rCtrlPlusSynthCmd) == true)

        // Orphan device bit without its side-less flag never counts as down.
        #expect(KeyModifiers.isDown(keyCode: 55, modifierFlags: 0x0008) == false)
        #expect(KeyModifiers.isDown(keyCode: 56, modifierFlags: 0x0002) == false)
        #expect(KeyModifiers.isDown(keyCode: 58, modifierFlags: 0x0020) == false)
        #expect(KeyModifiers.isDown(keyCode: 62, modifierFlags: 0x2000) == false)
    }

    @Test func flagsForHeldKeyCodesProducesAuthoritativeMouseAndScrollFlags() {
        #expect(KeyModifiers.flags(forHeldKeyCodes: []) == 0)
        #expect(KeyModifiers.flags(forHeldKeyCodes: [0, 9, 49, 57]) == 0)
        #expect(KeyModifiers.flags(forHeldKeyCodes: [55]) == UInt32(Self.lCmd))
        #expect(KeyModifiers.flags(forHeldKeyCodes: [54]) == UInt32(Self.rCmd))
        #expect(KeyModifiers.flags(forHeldKeyCodes: [54, 56]) == UInt32(Self.rCmd | Self.lShift))
        #expect(KeyModifiers.flags(forHeldKeyCodes: [62, 61, 63])
            == UInt32(KeyModifiers.control | 0x2000 | KeyModifiers.option | 0x0040 | KeyModifiers.function))
    }
}
