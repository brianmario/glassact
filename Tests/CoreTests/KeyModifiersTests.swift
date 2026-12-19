import Testing
@testable import GlassActCore
#if os(macOS)
import IOKit.hidsystem
#endif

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
    /// Keys that aren't modifiers, caps lock and fn add nothing, and orphan
    /// device or unknown bits are stripped.
    @Test func postedFlagsNeverContradictTheSideLessFlags() {
        #expect(KeyModifiers.posted(0, heldKeyCodes: [55]) == 0)
        #expect(KeyModifiers.posted(0, heldKeyCodes: [9, 57, 63]) == 0)
        let fnPad = UInt32(KeyModifiers.function | KeyModifiers.numericPad)
        #expect(KeyModifiers.posted(fnPad, heldKeyCodes: [123]) == fnPad)
        // Orphan NX_DEVICE* bits without their side-less high-bit flag are stripped.
        #expect(KeyModifiers.posted(0x207F, heldKeyCodes: [55, 56, 58, 59]) == 0)
    }

    /// Synthetic or unfocused-entry chord shortcuts (high-bit `CGEventFlags`
    /// without a tracked modifier key in `heldKeyCodes`) populate left-side
    /// `NX_DEVICEL*KEYMASK` bits by default while honoring explicit right-side
    /// `NX_DEVICER*KEYMASK` bits when present.
    @Test func postedFlagsPopulateDeviceMasksForSyntheticAndMomentaryModifiers() {
        // Synthetic chord flags with no modifier key in heldKeyCodes default to left NX_DEVICEL* masks.
        #expect(KeyModifiers.posted(UInt32(KeyModifiers.control), heldKeyCodes: [123])
            == UInt32(KeyModifiers.control | KeyModifiers.deviceLeftControl))
        #expect(KeyModifiers.posted(UInt32(KeyModifiers.shift), heldKeyCodes: [0])
            == UInt32(KeyModifiers.shift | KeyModifiers.deviceLeftShift))
        #expect(KeyModifiers.posted(UInt32(KeyModifiers.command), heldKeyCodes: [9])
            == UInt32(KeyModifiers.command | KeyModifiers.deviceLeftCommand))
        #expect(KeyModifiers.posted(UInt32(KeyModifiers.option), heldKeyCodes: [124])
            == UInt32(KeyModifiers.option | KeyModifiers.deviceLeftOption))

        // Explicit valid right-side NX_DEVICER* bits in rawFlags are preserved when heldKeyCodes has neither side.
        let explicitRightCtrl = UInt32(KeyModifiers.control | KeyModifiers.deviceRightControl)
        #expect(KeyModifiers.posted(explicitRightCtrl, heldKeyCodes: [123]) == explicitRightCtrl)

        // Direct momentary modifier key-down (even with rawFlags == 0) stamps its exact side-less + side bit.
        #expect(KeyModifiers.posted(0, keyCode: 62, keyDown: true, heldKeyCodes: [])
            == UInt32(KeyModifiers.control | KeyModifiers.deviceRightControl))
        #expect(KeyModifiers.posted(0, keyCode: 54, keyDown: true, heldKeyCodes: [])
            == UInt32(KeyModifiers.command | KeyModifiers.deviceRightCommand))
        #expect(KeyModifiers.posted(0, keyCode: 63, keyDown: true, heldKeyCodes: [])
            == UInt32(KeyModifiers.function))

        // Releasing a momentary modifier key clears its bit when no sibling remains held
        // (even if rawFlags still carried a stale modifier snapshot), and retains only the
        // sibling's side bit when the other side stays held.
        #expect(KeyModifiers.posted(UInt32(KeyModifiers.command), keyCode: 55, keyDown: false, heldKeyCodes: []) == 0)
        #expect(KeyModifiers.posted(UInt32(KeyModifiers.command), keyCode: 55, keyDown: false, heldKeyCodes: [54])
            == UInt32(KeyModifiers.command | KeyModifiers.deviceRightCommand))
        #expect(KeyModifiers.posted(UInt32(KeyModifiers.function), keyCode: 63, keyDown: false, heldKeyCodes: []) == 0)
    }

    @Test func intrinsicKeyFlagsMatchMacPhysicalKeyCategories() {
        let arrowFlags = UInt32(KeyModifiers.numericPad | KeyModifiers.function)
        for arrow: UInt16 in [0x7B, 0x7C, 0x7D, 0x7E] {
            #expect(KeyModifiers.intrinsicFlags(forKeyCode: arrow) == arrowFlags)
        }
        // Help / Insert carries both Help and SecondaryFn.
        #expect(KeyModifiers.intrinsicFlags(forKeyCode: 0x72) == UInt32(KeyModifiers.help | KeyModifiers.function))
        // F1–F20 (including F20 = 0x5A) and navigation keys carry SecondaryFn.
        for fnKey: UInt16 in [0x7A, 0x6F, 0x69, 0x5A, 0x73, 0x74, 0x75, 0x77, 0x79] {
            #expect(KeyModifiers.intrinsicFlags(forKeyCode: fnKey) == UInt32(KeyModifiers.function))
        }
        // Numeric keypad keys (including Enter 0x4C and JIS comma 0x5F) carry NumericPad.
        for kpKey: UInt16 in [0x41, 0x4C, 0x52, 0x5C, 0x5F] {
            #expect(KeyModifiers.intrinsicFlags(forKeyCode: kpKey) == UInt32(KeyModifiers.numericPad))
        }
        // Modifiers (54..63) and plain typing keys carry zero intrinsic flags.
        for plain: UInt16 in [0, 9, 36, 48, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63] {
            #expect(KeyModifiers.intrinsicFlags(forKeyCode: plain) == 0)
        }
    }

    #if os(macOS)
    @Test func constantsMatchIOKitIOLLEventHeaderDefinitions() {
        #expect(KeyModifiers.capsLock == UInt(NX_ALPHASHIFTMASK))
        #expect(KeyModifiers.shift == UInt(NX_SHIFTMASK))
        #expect(KeyModifiers.control == UInt(NX_CONTROLMASK))
        #expect(KeyModifiers.option == UInt(NX_ALTERNATEMASK))
        #expect(KeyModifiers.command == UInt(NX_COMMANDMASK))
        #expect(KeyModifiers.numericPad == UInt(NX_NUMERICPADMASK))
        #expect(KeyModifiers.help == UInt(NX_HELPMASK))
        #expect(KeyModifiers.function == UInt(NX_SECONDARYFNMASK))

        #expect(KeyModifiers.deviceLeftControl == UInt(NX_DEVICELCTLKEYMASK))
        #expect(KeyModifiers.deviceRightControl == UInt(NX_DEVICERCTLKEYMASK))
        #expect(KeyModifiers.deviceLeftShift == UInt(NX_DEVICELSHIFTKEYMASK))
        #expect(KeyModifiers.deviceRightShift == UInt(NX_DEVICERSHIFTKEYMASK))
        #expect(KeyModifiers.deviceLeftCommand == UInt(NX_DEVICELCMDKEYMASK))
        #expect(KeyModifiers.deviceRightCommand == UInt(NX_DEVICERCMDKEYMASK))
        #expect(KeyModifiers.deviceLeftOption == UInt(NX_DEVICELALTKEYMASK))
        #expect(KeyModifiers.deviceRightOption == UInt(NX_DEVICERALTKEYMASK))
    }
    #endif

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
