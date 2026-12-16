/// Keyboard modifiers as the Viewer forwards them (§3.5 INPUT kinds 5/6).
///
/// Raw values are `NSEvent.ModifierFlags` / `CGEventFlags` bits, which share
/// one layout: the device-independent flags in bits 16–23, and the
/// device-dependent left/right bits below them (IOKit's `NX_DEVICE*KEYMASK`).
public enum KeyModifiers {
    // Device-independent.
    static let capsLock: UInt = 1 << 16
    static let shift: UInt = 1 << 17
    static let control: UInt = 1 << 18
    static let option: UInt = 1 << 19
    static let command: UInt = 1 << 20
    static let numericPad: UInt = 1 << 21
    static let function: UInt = 1 << 23

    /// The flags the host stamps on a key event: the modifiers held, plus
    /// numeric pad and function, which arrow, function and keypad keys carry
    /// themselves. Without those an injected ← isn't quite the key a
    /// keyboard sends.
    public static func forwarded(_ modifierFlags: UInt) -> UInt32 {
        UInt32(truncatingIfNeeded: modifierFlags & (capsLock | shift | control | option | command | numericPad | function))
    }

    /// The flags the Host posts a key event with: `forwarded` (what the
    /// Viewer sent) plus the left/right device bit of each modifier key the
    /// Host holds down (`heldKeyCodes`, Mac virtual key codes), as a
    /// keyboard's events carry them. Most apps read only the side-less
    /// flags, but a virtual machine's view (Virtualization.framework) works
    /// out which keys the guest holds from the device bits: without them it
    /// saw ⌘V as a bare V. A side's bit is set only while its side-less flag
    /// is, so the two never disagree.
    public static func posted(_ forwarded: UInt32, heldKeyCodes: Set<Int>) -> UInt32 {
        var flags = UInt(forwarded)
        for code in heldKeyCodes {
            let (bit, either): (UInt, UInt) = switch code {
            case 59: (0x0001, control)
            case 62: (0x2000, control)
            case 56: (0x0002, shift)
            case 60: (0x0004, shift)
            case 55: (0x0008, command)
            case 54: (0x0010, command)
            case 58: (0x0020, option)
            case 61: (0x0040, option)
            default: (0, 0)
            }
            if bit != 0, flags & either != 0 { flags |= bit }
        }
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
            case 59: raw |= control | 0x0001
            case 62: raw |= control | 0x2000
            case 56: raw |= shift   | 0x0002
            case 60: raw |= shift   | 0x0004
            case 55: raw |= command | 0x0008
            case 54: raw |= command | 0x0010
            case 58: raw |= option  | 0x0020
            case 61: raw |= option  | 0x0040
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
        case 59: (bit, pairMask, either) = (0x0001, 0x2001, control) // left control
        case 62: (bit, pairMask, either) = (0x2000, 0x2001, control) // right control
        case 56: (bit, pairMask, either) = (0x0002, 0x0006, shift)   // left shift
        case 60: (bit, pairMask, either) = (0x0004, 0x0006, shift)   // right shift
        case 55: (bit, pairMask, either) = (0x0008, 0x0018, command) // left command
        case 54: (bit, pairMask, either) = (0x0010, 0x0018, command) // right command
        case 58: (bit, pairMask, either) = (0x0020, 0x0060, option)  // left option
        case 61: (bit, pairMask, either) = (0x0040, 0x0060, option)  // right option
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
            (59, 0x0001, 62, 0x2000, control),
            (56, 0x0002, 60, 0x0004, shift),
            (55, 0x0008, 54, 0x0010, command),
            (58, 0x0020, 61, 0x0040, option),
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
