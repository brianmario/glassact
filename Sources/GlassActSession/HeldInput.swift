import GlassActCore

/// What a Viewer has pressed on the Host and not yet released: key codes and mouse buttons, and the
/// last canvas position it sent. The Host's input is the system's: a key the Viewer pressed and
/// never released stays held there. The Viewer misses a release whenever another app, menu, or
/// system overlay takes the release (⌘-Tab away or canceled, Spotlight, Mission Control, local
/// menu tracking, or an async system-shortcut tap event draining after ⌘ went up), and then every
/// remote click is a ⌘-click (a Dock icon reveals in Finder). So the Viewer releases what it holds
/// whenever the canvas stops taking input, reconciles stale chord modifiers against live
/// `modifierFlags` on every mouse/scroll/key event and captured shortcut release, and always sends
/// a mouse button's release at the last position even after the pointer leaves the picture. Main
/// thread.
public struct HeldInput: Sendable, Equatable {
    /// An input to send (`ViewerController.sendInput`'s arguments).
    public struct Event: Sendable, Equatable {
        public var kind: UInt8, x: Int, y: Int, a: Int, b: Int
        public init(kind: UInt8, x: Int, y: Int, a: Int, b: Int) { (self.kind, self.x, self.y, self.a, self.b) = (kind, x, y, a, b) }
    }

    public private(set) var keys: Set<Int> = []
    /// Mouse buttons down, one bit each (0 left, 1 right, 2 other).
    public private(set) var buttons = 0
    /// The last canvas position sent with a mouse event.
    public private(set) var position: (x: Int, y: Int)?

    public init() {}

    /// True while at least one chord modifier key (⌘, ⇧, ⌥, ⌃) is recorded as held on the Host.
    public var hasHeldModifiers: Bool {
        keys.contains { $0 >= 0 && $0 <= Int(UInt16.max) && KeyModifiers.isChordModifier(UInt16($0)) }
    }

    public static func == (l: HeldInput, r: HeldInput) -> Bool {
        l.keys == r.keys && l.buttons == r.buttons && l.position?.x == r.position?.x && l.position?.y == r.position?.y
    }

    /// An input was sent (kinds as the wire's: 1 move, 2/3 button down/up, 5/6 key down/up).
    public mutating func sent(kind: UInt8, x: Int, y: Int, b: Int) {
        switch kind {
        case 1: position = (x, y)
        case 2: position = (x, y); if (0...2).contains(b) { buttons |= 1 << b }
        case 3: position = (x, y); if (0...2).contains(b) { buttons &= ~(1 << b) }
        case 5: keys.insert(x)
        case 6: keys.remove(x)
        default: break
        }
    }

    /// Release any held chord modifier key (⌘, ⇧, ⌥, ⌃) that is no longer down in
    /// `modifierFlags` (NSEvent / CGEventFlags raw layout, with or without left/right
    /// device bits). Never synthesizes presses and leaves non-chord keys untouched.
    public mutating func releaseStaleModifiers(modifierFlags: UInt) -> [Event] {
        guard !keys.isEmpty else { return [] }
        var heldChord: Set<Int> = []
        for code in keys where code >= 0 && code <= Int(UInt16.max) && KeyModifiers.isChordModifier(UInt16(code)) {
            heldChord.insert(code)
        }
        guard !heldChord.isEmpty else { return [] }
        let active = KeyModifiers.heldChordModifiers(in: modifierFlags, existing: keys)
        let stale = heldChord.subtracting(active).sorted()
        guard !stale.isEmpty else { return [] }

        let capsBit: UInt = modifierFlags & (1 << 16)
        var current = heldChord
        var out: [Event] = []
        out.reserveCapacity(stale.count)
        for code in stale {
            keys.remove(code)
            current.remove(code)
            var bits = capsBit
            for c in current { bits |= KeyModifiers.sideLessBit(forChordModifier: c) }
            let flags = Int(Int32(bitPattern: KeyModifiers.forwarded(bits)))
            out.append(Event(kind: 6, x: code, y: 0, a: flags, b: 0))
        }
        return out
    }

    /// The releases of everything held (keys first, in code order, with no modifier flags; then
    /// the buttons at the last position), and nothing held after.
    public mutating func releaseAll() -> [Event] {
        var out = keys.sorted().map { Event(kind: 6, x: $0, y: 0, a: 0, b: 0) }
        if let p = position {
            for b in 0...2 where buttons & (1 << b) != 0 { out.append(Event(kind: 3, x: p.x, y: p.y, a: 1, b: b)) }
        }
        (keys, buttons) = ([], 0)
        return out
    }
}
