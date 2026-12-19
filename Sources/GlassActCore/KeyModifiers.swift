/// Keyboard modifiers as the Viewer forwards them (§3.5 INPUT kinds 5/6).
///
/// Raw values are `NSEvent.ModifierFlags` / `CGEventFlags` bits, which share
/// one layout: the device-independent flags in bits 16–23 (`IOLLEvent.h`
/// `NX_*MASK`), and the device-dependent left/right bits in the lower 16 bits
/// (`NX_DEVICE*KEYMASK`).
public enum KeyModifiers {
    // Device-independent (`IOLLEvent.h` `NX_*MASK` / `CGEventFlags`).
    public static let capsLock: UInt = 1 << 16    // NX_ALPHASHIFTMASK
    public static let shift: UInt = 1 << 17       // NX_SHIFTMASK
    public static let control: UInt = 1 << 18     // NX_CONTROLMASK
    public static let option: UInt = 1 << 19      // NX_ALTERNATEMASK
    public static let command: UInt = 1 << 20     // NX_COMMANDMASK
    public static let numericPad: UInt = 1 << 21  // NX_NUMERICPADMASK
    public static let help: UInt = 1 << 22        // NX_HELPMASK
    public static let function: UInt = 1 << 23    // NX_SECONDARYFNMASK

    // Device-dependent left/right modifier bits (`IOLLEvent.h` `NX_DEVICE*KEYMASK`).
    public static let deviceLeftControl: UInt = 0x0001   // NX_DEVICELCTLKEYMASK
    public static let deviceLeftShift: UInt = 0x0002     // NX_DEVICELSHIFTKEYMASK
    public static let deviceRightShift: UInt = 0x0004    // NX_DEVICERSHIFTKEYMASK
    public static let deviceLeftCommand: UInt = 0x0008   // NX_DEVICELCMDKEYMASK
    public static let deviceRightCommand: UInt = 0x0010  // NX_DEVICERCMDKEYMASK
    public static let deviceLeftOption: UInt = 0x0020    // NX_DEVICELALTKEYMASK
    public static let deviceRightOption: UInt = 0x0040   // NX_DEVICERALTKEYMASK
    public static let deviceRightControl: UInt = 0x2000  // NX_DEVICERCTLKEYMASK

    public static let deviceControlPairMask: UInt = deviceLeftControl | deviceRightControl
    public static let deviceShiftPairMask: UInt = deviceLeftShift | deviceRightShift
    public static let deviceCommandPairMask: UInt = deviceLeftCommand | deviceRightCommand
    public static let deviceOptionPairMask: UInt = deviceLeftOption | deviceRightOption
    public static let deviceModifierMask: UInt =
        deviceControlPairMask | deviceShiftPairMask | deviceCommandPairMask | deviceOptionPairMask

    /// All device-independent and device-dependent modifier bits cleared before
    /// stamping authoritative modifier flags onto a `CGEvent`, preserving
    /// non-modifier flags CoreGraphics sets (such as `0x2000_0000` and
    /// `.maskNonCoalesced` `0x0100`).
    public static let clearedCGEventModifierBits: UInt64 = UInt64(
        capsLock | shift | control | option | command | numericPad | help | function | deviceModifierMask
    )

    /// The flags the Viewer forwards on a key event: the modifiers held, plus
    /// numeric pad and function, which arrow, function and keypad keys carry
    /// themselves. Without those an injected ← isn't quite the key a
    /// keyboard sends.
    public static func forwarded(_ modifierFlags: UInt) -> UInt32 {
        UInt32(truncatingIfNeeded: modifierFlags & (capsLock | shift | control | option | command | numericPad | function))
    }

    /// Intrinsic device-independent flags (`numericPad`, `function`, `help`)
    /// carried by physical macOS keyboard events for non-modifier virtual key
    /// codes (arrows, F1–F20, navigation block, Help/Insert, and keypad keys),
    /// or `0` for modifier keys (`54...63`) and ordinary typing keys.
    public static func intrinsicFlags(forKeyCode keyCode: UInt16) -> UInt32 {
        switch keyCode {
        // Arrow keys (← → ↓ ↑) carry both NumericPad and SecondaryFn.
        case 0x7B, 0x7C, 0x7D, 0x7E:
            UInt32(numericPad | function)
        // Help / Insert carries Help and SecondaryFn.
        case 0x72:
            UInt32(help | function)
        // Navigation block (Home, Page Up, Forward Delete, End, Page Down)
        // and function keys F1–F20 (including F20 = 0x5A).
        case 0x73, 0x74, 0x75, 0x77, 0x79,
             0x7A, 0x78, 0x63, 0x76, 0x60, 0x61, 0x62, 0x64,
             0x65, 0x6D, 0x67, 0x6F, 0x69, 0x6B, 0x71, 0x6A,
             0x40, 0x4F, 0x50, 0x5A:
            UInt32(function)
        // Numeric keypad keys (., *, +, /, Enter, -, =, 0–9, JIS comma 0x5F).
        case 0x41, 0x43, 0x45, 0x4B, 0x4C, 0x4E, 0x51,
             0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5B, 0x5C, 0x5F:
            UInt32(numericPad)
        default:
            0
        }
    }

    /// The sanitized `CGEventFlags` bits (`UInt32`) the Host stamps on a posted
    /// keyboard event: device-independent flags plus the lower-16-bit
    /// `NX_DEVICE*KEYMASK` bit(s) for every active chord modifier (`⌃`, `⇧`,
    /// `⌘`, `⌥`).
    ///
    /// WindowServer symbolic hotkeys (such as `⌃←`/`⌃→` Space switching,
    /// Mission Control, and `⌃⌘Q`) and `Virtualization.framework` guest views
    /// inspect the `NX_DEVICE*` bits alongside the high-bit `kCGEventFlagMask*`
    /// flags. When `heldKeyCodes` tracks which physical left/right modifier key
    /// is down, those exact side bit(s) are stamped; when an active chord
    /// modifier has no tracked key in `heldKeyCodes` (e.g. a synthetic shortcut
    /// or focus entering while a modifier is already held), any valid incoming
    /// side bit for that pair is preserved and otherwise defaults to the left
    /// `NX_DEVICEL*KEYMASK` bit. A side bit is never set without its side-less
    /// flag, and releasing the last held side of a momentary modifier key
    /// (`54...56`, `58...63`) clears its modifier flag so a `flagsChanged`
    /// release can never leave the modifier latched down.
    public static func posted(
        _ rawFlags: UInt32,
        keyCode: UInt16? = nil,
        keyDown: Bool = false,
        heldKeyCodes: Set<Int>
    ) -> UInt32 {
        let raw = UInt(rawFlags)
        var flags = UInt(forwarded(raw))

        if let kc = keyCode {
            switch kc {
            case 59, 62:
                if keyDown {
                    flags |= control
                } else if !heldKeyCodes.contains(kc == 59 ? 62 : 59) {
                    flags &= ~control
                }
            case 56, 60:
                if keyDown {
                    flags |= shift
                } else if !heldKeyCodes.contains(kc == 56 ? 60 : 56) {
                    flags &= ~shift
                }
            case 55, 54:
                if keyDown {
                    flags |= command
                } else if !heldKeyCodes.contains(kc == 55 ? 54 : 55) {
                    flags &= ~command
                }
            case 58, 61:
                if keyDown {
                    flags |= option
                } else if !heldKeyCodes.contains(kc == 58 ? 61 : 58) {
                    flags &= ~option
                }
            case 63:
                if keyDown {
                    flags |= function
                } else if !heldKeyCodes.contains(63) {
                    flags &= ~function
                }
            default:
                break
            }
        }

        @inline(__always)
        func resolvePair(
            either: UInt,
            leftCode: Int,
            leftBit: UInt,
            rightCode: Int,
            rightBit: UInt
        ) {
            guard flags & either != 0 else { return }
            let releasingLeft = !keyDown && keyCode == UInt16(leftCode)
            let releasingRight = !keyDown && keyCode == UInt16(rightCode)
            var sideBits: UInt = 0
            if !releasingLeft && (heldKeyCodes.contains(leftCode) || (keyDown && keyCode == UInt16(leftCode))) {
                sideBits |= leftBit
            }
            if !releasingRight && (heldKeyCodes.contains(rightCode) || (keyDown && keyCode == UInt16(rightCode))) {
                sideBits |= rightBit
            }
            if sideBits == 0 {
                var incoming = raw & (leftBit | rightBit)
                if releasingLeft { incoming &= ~leftBit }
                if releasingRight { incoming &= ~rightBit }
                sideBits = incoming != 0 ? incoming : (releasingLeft ? rightBit : leftBit)
            }
            flags |= sideBits
        }

        resolvePair(either: control, leftCode: 59, leftBit: deviceLeftControl, rightCode: 62, rightBit: deviceRightControl)
        resolvePair(either: shift, leftCode: 56, leftBit: deviceLeftShift, rightCode: 60, rightBit: deviceRightShift)
        resolvePair(either: command, leftCode: 55, leftBit: deviceLeftCommand, rightCode: 54, rightBit: deviceRightCommand)
        resolvePair(either: option, leftCode: 58, leftBit: deviceLeftOption, rightCode: 61, rightBit: deviceRightOption)

        return UInt32(truncatingIfNeeded: flags)
    }

    /// The modifier flags (`CGEventFlags` raw layout, including left/right
    /// device bits) corresponding to the momentary modifier keys currently in
    /// `heldKeyCodes`. Used by the Host to stamp authoritative modifier state
    /// onto mouse and scroll events without reading WindowServer's asynchronous
    /// `combinedSessionState`.
    public static func flags(forHeldKeyCodes heldKeyCodes: Set<Int>) -> UInt32 {
        var raw: UInt = 0
        for code in heldKeyCodes {
            switch code {
            case 59: raw |= control | deviceLeftControl
            case 62: raw |= control | deviceRightControl
            case 56: raw |= shift   | deviceLeftShift
            case 60: raw |= shift   | deviceRightShift
            case 55: raw |= command | deviceLeftCommand
            case 54: raw |= command | deviceRightCommand
            case 58: raw |= option  | deviceLeftOption
            case 61: raw |= option  | deviceRightOption
            case 63: raw |= function
            default: break
            }
        }
        return UInt32(truncatingIfNeeded: raw)
    }

    /// Whether the modifier key `keyCode` is down after a flags-changed
    /// event with `modifierFlags`, or nil if `keyCode` isn't a modifier key.
    ///
    /// Each side is judged by its own modifier pair's device bits, so releasing
    /// ⌥ while still holding ⌘, releasing left ⌘ while holding right ⌘, or
    /// mixing a physical modifier with a synthetic/remapped modifier never
    /// misreads one modifier's state from another's device bits.
    public static func isDown(keyCode: UInt16, modifierFlags: UInt) -> Bool? {
        let bit: UInt
        let pairMask: UInt
        let either: UInt
        switch keyCode {
        case 59: (bit, pairMask, either) = (deviceLeftControl, deviceControlPairMask, control) // left control
        case 62: (bit, pairMask, either) = (deviceRightControl, deviceControlPairMask, control) // right control
        case 56: (bit, pairMask, either) = (deviceLeftShift, deviceShiftPairMask, shift)       // left shift
        case 60: (bit, pairMask, either) = (deviceRightShift, deviceShiftPairMask, shift)      // right shift
        case 55: (bit, pairMask, either) = (deviceLeftCommand, deviceCommandPairMask, command) // left command
        case 54: (bit, pairMask, either) = (deviceRightCommand, deviceCommandPairMask, command) // right command
        case 58: (bit, pairMask, either) = (deviceLeftOption, deviceOptionPairMask, option)    // left option
        case 61: (bit, pairMask, either) = (deviceRightOption, deviceOptionPairMask, option)   // right option
        case 57: return modifierFlags & capsLock != 0 // the lock's state
        case 63: return modifierFlags & function != 0 // fn / 🌐
        default: return nil
        }
        if modifierFlags & pairMask != 0 {
            return (modifierFlags & either != 0) && (modifierFlags & bit != 0)
        }
        // No device bits for this modifier pair (a synthetic event, or both sides up):
        // fall back to the side-less flag.
        return modifierFlags & either != 0
    }

    /// True for the left/right chord modifiers (⌃, ⇧, ⌥, ⌘), excluding the
    /// lock/fn keys (Caps Lock 57, Fn 63).
    public static func isChordModifier(_ keyCode: UInt16) -> Bool {
        switch keyCode {
        case 54, 55, 56, 58, 59, 60, 61, 62: true
        default: false
        }
    }

    /// Side-less flag bit for a chord modifier key code (0 for any other key).
    public static func sideLessBit(forChordModifier keyCode: Int) -> UInt {
        switch keyCode {
        case 59, 62: control
        case 56, 60: shift
        case 55, 54: command
        case 58, 61: option
        default: 0
        }
    }

    /// Which left/right chord modifier key codes are down according to
    /// `modifierFlags` (NSEvent / CGEventFlags raw layout). Uses each side's
    /// device bit when present for that modifier pair; when only the side-less
    /// bit is set (synthetic flags), keeps whichever side is already in
    /// `existing` or defaults to the left key.
    public static func heldChordModifiers(in modifierFlags: UInt, existing: Set<Int> = []) -> Set<Int> {
        var out: Set<Int> = []
        let pairs: [(left: Int, leftBit: UInt, right: Int, rightBit: UInt, either: UInt)] = [
            (59, deviceLeftControl, 62, deviceRightControl, control),
            (56, deviceLeftShift, 60, deviceRightShift, shift),
            (55, deviceLeftCommand, 54, deviceRightCommand, command),
            (58, deviceLeftOption, 61, deviceRightOption, option),
        ]
        for p in pairs {
            guard modifierFlags & p.either != 0 else { continue }
            let sideBits = modifierFlags & (p.leftBit | p.rightBit)
            if sideBits != 0 {
                if modifierFlags & p.leftBit != 0 { out.insert(p.left) }
                if modifierFlags & p.rightBit != 0 { out.insert(p.right) }
            } else {
                var matchedExisting = false
                if existing.contains(p.left) { out.insert(p.left); matchedExisting = true }
                if existing.contains(p.right) { out.insert(p.right); matchedExisting = true }
                if !matchedExisting { out.insert(p.left) }
            }
        }
        return out
    }
}
