import CoreGraphics
import Foundation
import GlassActCore
@testable import GlassActShare
@testable import GlassActTransport
import GlassActWire
import Testing
import XPC

/// §3.8: `HostInputInjector` with keys that
/// carry a character (INPUT `b` ≠ 0). One press, start to end: the down
/// resolves on the layout in use; repeats, the up and every release use that
/// answer, even after the layout changes. Layout changes are simulated by
/// swapping the table the injector is given; the Mac's input source is never
/// touched. Expected key codes are written by hand (Apple's layouts).
@Suite(.serialized) @MainActor struct LayoutKeyInjectorTests {
    enum Event: Equatable {
        case key(code: CGKeyCode, down: Bool, repeated: Bool, rawFlags: UInt32, held: Set<Int>)
        case keyPress(CGKeyCode)
        case unicode([UInt16])
        case keyRelease(CGKeyCode)
        case other
    }

    final class FakeSink: InputEventSink, @unchecked Sendable {
        var isTrusted = true
        var events: [Event] = []
        func currentPointerLocation() -> CGPoint? { .zero }
        func postMouse(type: CGEventType, at point: CGPoint, button: CGMouseButton, clickState: Int64, heldKeyCodes: Set<Int>) { events.append(.other) }
        func postScroll(pixels: Bool, deltaX: Int32, deltaY: Int32, heldKeyCodes: Set<Int>) { events.append(.other) }
        func postKey(code: CGKeyCode, keyDown: Bool, repeated: Bool, rawFlags: UInt32, heldKeyCodes: Set<Int>) {
            events.append(.key(code: code, down: keyDown, repeated: repeated, rawFlags: rawFlags, held: heldKeyCodes))
        }
        func postKeyPress(code: CGKeyCode) { events.append(.keyPress(code)) }
        func postUnicodeChunk(_ utf16: [UInt16]) { events.append(.unicode(utf16)) }
        func postKeyRelease(code: CGKeyCode) { events.append(.keyRelease(code)) }
    }

    /// The layout the injector sees; tests swap it to simulate an input source change.
    final class LayoutBox: @unchecked Sendable {
        var table: LayoutKeyTable?
    }

    static let shift: UInt32 = 1 << 17
    static let option: UInt32 = 1 << 19
    static let command: UInt32 = 1 << 20

    let scope = CaptureScopeState.Snapshot(singleWindowID: 0, sharedDisplayID: 1, captureActive: true,
                                           contentOrigin: .zero, pixelScale: 1, captureWidth: 100, captureHeight: 100)

    static func table(_ id: String) throws -> LayoutKeyTable {
        let data = try #require(LayoutKeyTable.layoutData(forInputSourceID: id), "no layout \(id)")
        // Keyboard type 40 (ANSI), so the rows don't depend on this Mac's keyboard.
        return try #require(LayoutKeyTable(sourceID: id, layoutData: data, keyboardType: 40), "unusable \(id)")
    }

    func make() -> (FakeSink, LayoutBox, HostInputInjector) {
        let sink = FakeSink()
        let box = LayoutBox()
        let injector = HostInputInjector(sink: sink, ensureTrusted: { true }, layoutTable: { box.table })
        return (sink, box, injector)
    }

    func key(_ injector: HostInputInjector, down: Bool, x: Int, a: UInt32 = 0, b: Int32) {
        injector.inject(kind: down ? 5 : 6, canvasX: x, canvasY: 0, a: Int(Int32(bitPattern: a)), b: Int(b),
                        scope: scope, mappingScale: 1)
    }

    // Hand-written: on Dvorak the key that types "c" is 34 (US "i"); on US it is 8.

    /// The layout changes between down, repeat and up; the repeat
    /// posts the same resolved key and the up releases it. A new press after
    /// the change resolves on the new layout.
    @Test func layoutChangeMidPressKeepsTheResolvedKey() throws {
        let (sink, box, injector) = make()
        box.table = try Self.table("com.apple.keylayout.Dvorak")
        key(injector, down: true, x: 8, b: 99)                 // "c", incoming US C
        #expect(injector.resolvedPresses[8] == .key(code: 34, flags: 0, chord: false))
        box.table = try Self.table("com.apple.keylayout.US")   // input source changes
        key(injector, down: true, x: 8, b: 99)                 // repeat
        #expect(injector.isReleaseOfHeldInput(kind: 6, canvasX: 8, button: 0))
        box.table = try Self.table("com.apple.keylayout.Colemak")
        key(injector, down: false, x: 8, b: 99)                // up
        #expect(injector.resolvedPresses.isEmpty)
        #expect(!injector.hasHeldInput)
        box.table = try Self.table("com.apple.keylayout.US")
        key(injector, down: true, x: 8, b: 99)                 // a new press: US
        key(injector, down: false, x: 8, b: 99)
        #expect(sink.events == [
            .key(code: 34, down: true, repeated: false, rawFlags: 0, held: [8]),
            .key(code: 34, down: true, repeated: true, rawFlags: 0, held: [8]),
            .key(code: 34, down: false, repeated: false, rawFlags: 0, held: []),
            .key(code: 8, down: true, repeated: false, rawFlags: 0, held: [8]),
            .key(code: 8, down: false, repeated: false, rawFlags: 0, held: []),
        ])
    }

    /// Completed text keeps the layout's Shift on repeat and up, not the
    /// viewer's: French "&" is key 18 with no Shift though `a` carries Shift.
    @Test func textPressKeepsItsResolvedFlags() throws {
        let (sink, box, injector) = make()
        box.table = try Self.table("com.apple.keylayout.French")
        key(injector, down: true, x: 26, a: Self.shift, b: 38)  // "&", US Shift-7
        key(injector, down: true, x: 26, a: Self.shift, b: 38)
        key(injector, down: false, x: 26, a: 0, b: 38)
        #expect(sink.events == [
            .key(code: 18, down: true, repeated: false, rawFlags: 0, held: [26]),
            .key(code: 18, down: true, repeated: true, rawFlags: 0, held: [26]),
            .key(code: 18, down: false, repeated: false, rawFlags: 0, held: []),
        ])
    }

    /// A denied or paused-session release (the policy gate lets a
    /// key-up through when `isReleaseOfHeldInput` says it releases held input,
    /// then `inject` runs it), and a disconnect (`releaseHeldInput`, also used
    /// when the viewer turns View Only) release the resolved key, not the
    /// incoming `x`, and clear the mapping; a second release posts nothing.
    @Test func cleanupReleasesTheResolvedKey() throws {
        // Disconnect.
        do {
            let (sink, box, injector) = make()
            box.table = try Self.table("com.apple.keylayout.Dvorak")
            key(injector, down: true, x: 8, b: 99)
            box.table = try Self.table("com.apple.keylayout.US")
            let first = injector.releaseHeldInput()
            #expect(first.keys == 1)
            #expect(injector.resolvedPresses.isEmpty)
            let second = injector.releaseHeldInput()
            #expect(second.keys == 0)
            key(injector, down: false, x: 8, b: 99)             // a late up after the release
            #expect(sink.events == [
                .key(code: 34, down: true, repeated: false, rawFlags: 0, held: [8]),
                .keyRelease(34),
                // The late up is a positional up of an unheld key.
                .key(code: 8, down: false, repeated: false, rawFlags: 0, held: []),
            ])
        }
        // Denied / paused: the gate admits the up as a release of held input.
        do {
            let (sink, box, injector) = make()
            box.table = try Self.table("com.apple.keylayout.Dvorak")
            key(injector, down: true, x: 8, a: Self.command, b: -99)   // ⌘ + base "c"
            box.table = try Self.table("com.apple.keylayout.US")
            #expect(injector.isReleaseOfHeldInput(kind: 6, canvasX: 8, button: 0))
            key(injector, down: false, x: 8, a: 0, b: -99)
            #expect(injector.resolvedPresses.isEmpty)
            #expect(!injector.isReleaseOfHeldInput(kind: 6, canvasX: 8, button: 0))
            #expect(injector.releaseHeldInput().keys == 0)
            #expect(sink.events == [
                .key(code: 34, down: true, repeated: false, rawFlags: Self.command, held: [8]),
                .key(code: 34, down: false, repeated: false, rawFlags: 0, held: []),
            ])
        }
        // Unicode and nothing presses: the release posts nothing for them.
        do {
            let (sink, box, injector) = make()
            box.table = try Self.table("com.apple.keylayout.French")
            key(injector, down: true, x: 22, a: Self.shift, b: 94)     // "^": no key on French
            box.table = try Self.table("com.apple.keylayout.US")
            key(injector, down: true, x: 13, a: Self.command, b: -0x00E9)  // ⌘ + "é": no key on US
            sink.events.removeAll()
            #expect(injector.releaseHeldInput().keys == 2)
            #expect(injector.resolvedPresses.isEmpty)
            #expect(sink.events.isEmpty)
        }
    }

    /// A Unicode press types its text on down and repeat; the up
    /// posts no positional up. A `.nothing` press posts nothing at all.
    @Test func unicodeAndNothingPresses() throws {
        let (sink, box, injector) = make()
        box.table = try Self.table("com.apple.keylayout.French")
        key(injector, down: true, x: 22, a: Self.shift, b: 94)
        key(injector, down: true, x: 22, a: Self.shift, b: 94)
        key(injector, down: false, x: 22, a: 0, b: 94)
        #expect(sink.events == [.unicode([94]), .unicode([94])])
        #expect(injector.resolvedPresses.isEmpty && !injector.hasHeldInput)

        sink.events.removeAll()
        box.table = try Self.table("com.apple.keylayout.US")
        key(injector, down: true, x: 13, a: Self.command, b: -0x00E9)
        key(injector, down: true, x: 13, a: Self.command, b: -0x00E9)
        key(injector, down: false, x: 13, a: 0, b: -0x00E9)
        #expect(sink.events.isEmpty)
        #expect(injector.resolvedPresses.isEmpty && !injector.hasHeldInput)
    }

    /// A chord with a modifier key already down from this viewer
    /// posts the resolved key with the same flags and held keys a key without a
    /// character gets, so `KeyModifiers.posted` merges them the same.
    @Test func chordMergesHeldModifiersAsPositionalKeysDo() throws {
        // By position, `b` = 0: ⌘ down, then C (8) with ⌘.
        let (plainSink, _, plain) = make()
        key(plain, down: true, x: 55, a: Self.command, b: 0)
        key(plain, down: true, x: 8, a: Self.command, b: 0)
        // By character: same, with base "c" on Dvorak and on Dvorak – QWERTY ⌘.
        let (sink, box, injector) = make()
        box.table = try Self.table("com.apple.keylayout.Dvorak")
        key(injector, down: true, x: 55, a: Self.command, b: 0)
        key(injector, down: true, x: 8, a: Self.command, b: -99)
        key(injector, down: false, x: 8, a: Self.command, b: -99)
        box.table = try Self.table("com.apple.keylayout.DVORAK-QWERTYCMD")
        key(injector, down: true, x: 8, a: Self.command | Self.shift, b: -99)

        guard case let .key(_, _, _, plainFlags, plainHeld) = plainSink.events[1] else { Issue.record("no key"); return }
        #expect(plainFlags == Self.command && plainHeld == [55, 8])
        #expect(sink.events == [
            .key(code: 55, down: true, repeated: false, rawFlags: Self.command, held: [55]),
            .key(code: 34, down: true, repeated: false, rawFlags: plainFlags, held: plainHeld),
            .key(code: 34, down: false, repeated: false, rawFlags: Self.command, held: [55]),
            .key(code: 8, down: true, repeated: false, rawFlags: Self.command | Self.shift, held: [55, 8]),
        ])
        // The merge itself (what CGEventInputSink posts): ⌘ plus the left ⌘ device bit.
        #expect(KeyModifiers.posted(plainFlags, heldKeyCodes: plainHeld) == Self.command | 0x0008)
    }

    /// INPUT with `b` ≠ 0 crosses the XPC bridge (the network
    /// service → the Host app) unchanged, and the injector acts on that `b`.
    @Test func characterCrossesTheXPCBridge() throws {
        let sent: [ControlMessage] = [
            .input(kind: 5, x: 8, y: 0, a: 0, b: 99),
            .input(kind: 5, x: 8, y: 0, a: Int32(bitPattern: Self.command), b: -99),
            .input(kind: 6, x: 8, y: 0, a: 0, b: Int32.max),
            .input(kind: 6, x: 8, y: 0, a: 0, b: Int32.min),
        ]
        var received: [ControlMessage] = []
        for message in sent {
            let dict = try #require(HostXPCWire.makeInboundControlMessage(sessionID: 3, message: message))
            received.append(try #require(HostXPCWire.decodeInboundControl(from: dict)))
        }
        #expect(received == sent)

        let (sink, box, injector) = make()
        box.table = try Self.table("com.apple.keylayout.Dvorak")
        guard case let .input(kind, x, _, a, b) = received[0] else { Issue.record("not input"); return }
        #expect(b == 99)
        injector.inject(kind: Int(kind), canvasX: Int(x), canvasY: 0, a: Int(a), b: Int(b), scope: scope, mappingScale: 1)
        #expect(sink.events == [.key(code: 34, down: true, repeated: false, rawFlags: 0, held: [8])])
    }

    /// The audit line is made from the incoming key and flags,
    /// before the injector resolves anything (HostShareServer.injectInput), so
    /// typing whose resolved key needs Option or Shift is still only counted,
    /// and a chord is still recorded.
    @Test func auditCountsTypingAndRecordsChords() throws {
        let (sink, box, injector) = make()
        box.table = try Self.table("com.apple.keylayout.US")
        // "©" as completed text: the layout's key is G (5) with Option.
        #expect(HostInputInjector.auditKey(code: 8, flags: 0) == "(typing: key not recorded)")
        key(injector, down: true, x: 8, a: 0, b: 0xA9)
        #expect(sink.events.last == .key(code: 5, down: true, repeated: false, rawFlags: Self.option, held: [8]))
        // French "1": key 18 with Shift, from an incoming plain US 1 (18).
        box.table = try Self.table("com.apple.keylayout.French")
        #expect(HostInputInjector.auditKey(code: 18, flags: 0) == "(typing: key not recorded)")
        key(injector, down: true, x: 18, a: 0, b: 49)
        #expect(sink.events.last == .key(code: 18, down: true, repeated: false, rawFlags: Self.shift, held: [8, 18]))
        // A chord (⌘C, ⌃C, ⌥C) is still recorded by its incoming key.
        #expect(HostInputInjector.auditKey(code: 8, flags: Int(Self.command)) == "key 8 flags 100000")
        #expect(HostInputInjector.auditKey(code: 8, flags: 1 << 18) == "key 8 flags 40000")
        #expect(HostInputInjector.auditKey(code: 8, flags: Int(Self.option)) == "key 8 flags 80000")
    }

    /// An agent's key ignores its character, so the key the audit log names is
    /// the key pressed: ⌘ on US C with "q" as its character is ⌘C, not ⌘Q.
    @Test func agentKeysPostByPosition() throws {
        #expect(HostInputInjector.admittedB(kind: 5, b: -113, agentInput: true) == 0)
        #expect(HostInputInjector.admittedB(kind: 6, b: -113, agentInput: true) == 0)
        #expect(HostInputInjector.admittedB(kind: 5, b: -113, agentInput: false) == -113)
        #expect(HostInputInjector.admittedB(kind: 2, b: 1, agentInput: true) == 1)
        #expect(HostInputInjector.admittedB(kind: 7, b: -40, agentInput: true) == -40)
        let (sink, box, injector) = make()
        box.table = try Self.table("com.apple.keylayout.US")
        let b = HostInputInjector.admittedB(kind: 5, b: -113, agentInput: true)
        key(injector, down: true, x: 8, a: Self.command, b: Int32(b))
        #expect(sink.events == [.key(code: 8, down: true, repeated: false, rawFlags: Self.command, held: [8])])
    }

    /// No table yet (before the first layout read) or a `.positional` answer:
    /// the incoming key is posted.
    @Test func noTableOrPositionalPostsTheIncomingKey() throws {
        let (sink, box, injector) = make()
        key(injector, down: true, x: 8, b: 99)
        key(injector, down: false, x: 8, b: 99)
        box.table = try Self.table("com.apple.keylayout.Dvorak")
        key(injector, down: true, x: 8, a: Self.command, b: 99)   // text with ⌘: outside the contract
        key(injector, down: false, x: 8, a: Self.command, b: 99)
        #expect(injector.resolvedPresses.isEmpty)
        #expect(sink.events == [
            .key(code: 8, down: true, repeated: false, rawFlags: 0, held: [8]),
            .key(code: 8, down: false, repeated: false, rawFlags: 0, held: []),
            .key(code: 8, down: true, repeated: false, rawFlags: Self.command, held: [8]),
            .key(code: 8, down: false, repeated: false, rawFlags: Self.command, held: []),
        ])
    }

    /// A password with capitals and punctuation, sent as a US keyboard's keys and
    /// their characters, comes out as typed on each layout; without the characters
    /// (a viewer that sends none) the keys are the US positions, as before.
    @Test(arguments: ["US", "Dvorak", "Colemak", "French"]) func everyPrintableCharacterArrivesAsTyped(_ name: String) throws {
        let us = try Self.table("com.apple.keylayout.US")
        let table = try Self.table("com.apple.keylayout.\(name)")
        let (sink, box, injector) = make()
        box.table = table
        var typed = ""
        for v in UInt32(33)...126 {
            let c = Unicode.Scalar(v)!
            guard case let .key(x, a) = us.resolve(b: Int32(v), flags: 0) else { Issue.record("no US key for \(c)"); continue }
            sink.events.removeAll()
            key(injector, down: true, x: Int(x), a: a, b: Int32(v))
            key(injector, down: false, x: Int(x), a: a, b: Int32(v))
            switch sink.events.first {
            case let .key(code, _, _, flags, _):
                let state = (flags & Self.shift != 0 ? LayoutKeyTable.ucShift : 0) | (flags & Self.option != 0 ? LayoutKeyTable.ucOption : 0)
                typed += LayoutKeyTable.translate(table.layoutData, key: code, ucState: state, keyboardType: 40) ?? "?"
            case let .unicode(units): typed += String(decoding: units, as: UTF16.self)
            default: Issue.record("\(c): \(sink.events)")
            }
        }
        #expect(typed == String(String.UnicodeScalarView((UInt32(33)...126).map { Unicode.Scalar($0)! })))
        #expect(!injector.hasHeldInput)
    }

    /// ⌥1 and ⌘1 on French, where a digit needs Shift, press the 1 key.
    @Test func digitChordsOnFrenchPressTheDigitKey() throws {
        for flags in [Self.option, Self.command] {
            let (sink, box, injector) = make()
            box.table = try Self.table("com.apple.keylayout.French")
            key(injector, down: true, x: 18, a: flags, b: -49)
            key(injector, down: false, x: 18, a: flags, b: -49)
            #expect(sink.events == [
                .key(code: 18, down: true, repeated: false, rawFlags: flags, held: [18]),
                .key(code: 18, down: false, repeated: false, rawFlags: flags, held: []),
            ])
        }
    }

    /// A character on a modifier key is ignored: ⌘ goes down and up as ⌘.
    @Test func modifierKeysIgnoreACharacter() throws {
        let (sink, box, injector) = make()
        box.table = try Self.table("com.apple.keylayout.US")
        key(injector, down: true, x: 55, a: Self.command, b: -113)
        key(injector, down: false, x: 55, a: 0, b: -113)
        #expect(injector.resolvedPresses.isEmpty)
        #expect(sink.events == [
            .key(code: 55, down: true, repeated: false, rawFlags: Self.command, held: [55]),
            .key(code: 55, down: false, repeated: false, rawFlags: 0, held: []),
        ])
    }

    /// A lost modifier-up is still healed by a key that carries a character, and
    /// the end-of-session release still lifts keys before modifiers.
    @Test func staleModifierHealsAndReleaseOrderHolds() throws {
        let (sink, box, injector) = make()
        box.table = try Self.table("com.apple.keylayout.Dvorak")
        key(injector, down: true, x: 55, a: Self.command, b: 0)     // ⌘ down; its up is lost
        key(injector, down: true, x: 8, a: 0, b: 99)                // "c"
        #expect(sink.events.suffix(2) == [
            .key(code: 55, down: false, repeated: false, rawFlags: 0, held: []),
            .key(code: 34, down: true, repeated: false, rawFlags: 0, held: [8]),
        ])
        key(injector, down: false, x: 8, b: 99)
        key(injector, down: true, x: 55, a: Self.command, b: 0)
        key(injector, down: true, x: 8, a: Self.command, b: -99)
        sink.events.removeAll()
        injector.releaseHeldInput()
        #expect(sink.events == [.keyRelease(34), .keyRelease(55)])
    }
}
