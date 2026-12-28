import Carbon.HIToolbox
import Foundation
import Testing
@testable import GlassActShare

/// §3.8: the resolver against Apple's own
/// layouts, loaded by input source ID (nothing is selected or enabled).
///
/// The expected rows are written here by hand from Apple's layouts, never
/// produced by the resolver. Each row is also checked on its own with direct
/// `UCKeyTranslate` calls from a neutral dead-key state: a text row by
/// translating its expected key at its output Shift/Option state to the
/// character; a chord row by translating its expected key at its lookup state
/// (Command alone when the flags hold Command or the layout has no Latin
/// letters without it, else no modifiers) to the base
/// character, with the posted flags equal to the event's.
@Suite(.serialized) @MainActor struct LayoutKeyResolverTests {
    static let us = "com.apple.keylayout.US"
    static let dvorak = "com.apple.keylayout.Dvorak"
    static let dvorakCmd = "com.apple.keylayout.DVORAK-QWERTYCMD"
    static let colemak = "com.apple.keylayout.Colemak"
    static let french = "com.apple.keylayout.French"
    static let russian = "com.apple.keylayout.Russian"
    static let allIDs = [us, dvorak, dvorakCmd, colemak, french, russian]

    static let shift: UInt32 = 1 << 17
    static let control: UInt32 = 1 << 18
    static let option: UInt32 = 1 << 19
    static let command: UInt32 = 1 << 20

    enum Expect {
        /// Completed text → this key with exactly these flags.
        case text(code: UInt16, flags: UInt32)
        /// Chord base → this key with the event's flags.
        case chord(code: UInt16)
        case unicode
        case positional
        case nothing
    }

    struct Row: CustomStringConvertible {
        let layout: String
        let b: Int32
        let a: UInt32
        let expect: Expect
        var description: String { "\(layout) b=\(b) a=\(String(a, radix: 16))" }
    }

    static func text(_ layout: String, _ c: Character, a: UInt32 = 0, _ code: UInt16, _ flags: UInt32 = 0) -> Row {
        Row(layout: layout, b: Int32(c.unicodeScalars.first!.value), a: a, expect: .text(code: code, flags: flags))
    }
    static func chord(_ layout: String, _ c: Character, a: UInt32, _ code: UInt16) -> Row {
        Row(layout: layout, b: -Int32(c.unicodeScalars.first!.value), a: a, expect: .chord(code: code))
    }

    /// The hand table.
    static let rows: [Row] = [
        // "hello" on Dvorak: the QWERTY J, D, P, P, S positions, no flags.
        text(dvorak, "h", 38), text(dvorak, "e", 2), text(dvorak, "l", 35), text(dvorak, "l", 35), text(dvorak, "o", 1),
        // ⌘ + base "c".
        chord(dvorak, "c", a: command, 34), chord(dvorakCmd, "c", a: command, 8), chord(us, "c", a: command, 8),
        // ⌃ + base "c" on Dvorak – QWERTY ⌘: the Dvorak C key, not 8.
        chord(dvorakCmd, "c", a: control, 34),
        // ⌘⇧ + base "z": Shift kept.
        chord(dvorak, "z", a: command | shift, 44), chord(dvorakCmd, "z", a: command | shift, 6),
        chord(us, "z", a: command | shift, 6),
        // Punctuation chords: ⌘, and ⌘/ on Dvorak.
        chord(dvorak, ",", a: command, 13), chord(dvorak, "/", a: command, 33),
        // No Latin letters on the ordinary table: ⌘C and ⌃C are still key 8.
        chord(russian, "c", a: command, 8), chord(russian, "c", a: control, 8),
        // Completed text adds and removes Shift; a capital and a punctuation mark per layout.
        text(french, "1", 18, shift), text(french, "&", a: shift, 18, 0),
        text(us, "A", 0, shift), text(us, "!", a: shift, 18, shift), text(us, ";", a: shift, 41, 0),
        text(dvorak, "H", 38, shift), text(dvorak, "?", a: shift, 33, shift), text(dvorak, "-", 39),
        text(dvorakCmd, "H", 38, shift), text(dvorakCmd, ",", 13),
        text(colemak, "E", 40, shift), text(colemak, ";", 35),
        text(french, "A", 12, shift), text(french, "M", 41, shift),
        // Option state from the layout data: © is Option-G on US.
        text(us, "©", 5, option),
        // Dead-key-only characters → Unicode text.
        Row(layout: french, b: Int32(("â" as Unicode.Scalar).value), a: 0, expect: .unicode),
        Row(layout: us, b: Int32(("é" as Unicode.Scalar).value), a: 0, expect: .unicode),
        // Nothing and positional.
        Row(layout: us, b: -Int32(("é" as Unicode.Scalar).value), a: command, expect: .nothing),
        // French digits need Shift: ⌥1 goes by position, not lost.
        Row(layout: french, b: -Int32(("1" as Unicode.Scalar).value), a: option, expect: .positional),
        Row(layout: us, b: 0, a: 0, expect: .positional),
        Row(layout: us, b: 0xD800, a: 0, expect: .positional),
        Row(layout: us, b: -0xD800, a: command, expect: .positional),
        Row(layout: us, b: 0x110000, a: 0, expect: .positional),
        Row(layout: us, b: Int32.min, a: command, expect: .positional),
        Row(layout: us, b: Int32(("c" as Unicode.Scalar).value), a: command, expect: .positional),
        Row(layout: us, b: Int32(("c" as Unicode.Scalar).value), a: control, expect: .positional),
    ]

    // MARK: Independent UCKeyTranslate (not the resolver's code path)

    static func data(_ id: String) throws -> Data {
        let filter = [kTISPropertyInputSourceID as String: id] as CFDictionary
        let list = try #require(TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource],
                                "no input source \(id)")
        let source = try #require(list.first, "no input source \(id)")
        let ptr = try #require(TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData), "no uchr data for \(id)")
        let data = Unmanaged<CFData>.fromOpaque(ptr).takeUnretainedValue() as Data
        try #require(!data.isEmpty, "empty uchr data for \(id)")
        return data
    }

    /// One key down from `deadKeyState`, dead keys on: (text, dead-key state after).
    static func ucTranslate(_ data: Data, key: UInt16, carbonModifiers: Int, deadKeyState start: UInt32 = 0,
                            keyboardType: UInt32 = UInt32(LMGetKbdType())) -> (String, UInt32) {
        data.withUnsafeBytes { raw in
            var dead = start
            var length = 0
            var chars = [UniChar](repeating: 0, count: 8)
            let status = UCKeyTranslate(raw.baseAddress!.assumingMemoryBound(to: UCKeyboardLayout.self), key,
                                        UInt16(kUCKeyActionDown), UInt32((carbonModifiers >> 8) & 0xFF),
                                        keyboardType, 0, &dead, chars.count, &length, &chars)
            return status == noErr ? (String(utf16CodeUnits: chars, count: length), dead) : ("", UInt32.max)
        }
    }

    static func carbon(_ flags: UInt32) -> Int {
        (flags & shift != 0 ? shiftKey : 0) | (flags & option != 0 ? optionKey : 0) | (flags & command != 0 ? cmdKey : 0)
    }

    /// No key, at any of the given states, types `text` directly.
    static func noDirectKey(_ data: Data, _ text: String, states: [Int],
                            keyboardType: UInt32 = UInt32(LMGetKbdType())) -> Bool {
        for key in UInt16(0)...127 {
            for state in states {
                let (out, dead) = ucTranslate(data, key: key, carbonModifiers: state, keyboardType: keyboardType)
                if out == text && dead == 0 { return false }
            }
        }
        return true
    }

    // MARK: Tests

    /// Every layout loads by ID with `uchr` data; a missing one fails.
    @Test func layoutsLoadByID() throws {
        for id in Self.allIDs {
            let data = try Self.data(id)
            let viaResolver = try #require(LayoutKeyTable.layoutData(forInputSourceID: id), "resolver could not load \(id)")
            #expect(viaResolver == data)
            #expect(LayoutKeyTable(sourceID: id, layoutData: data) != nil)
        }
        #expect(LayoutKeyTable.layoutData(forInputSourceID: "com.apple.keylayout.NoSuchLayout") == nil)
    }

    /// The hand table, row by row: independent check first, then the resolver.
    @Test func handTable() throws {
        var tables: [String: LayoutKeyTable] = [:]
        for id in Self.allIDs {
            let data = try Self.data(id)
            let built: LayoutKeyTable = try #require(LayoutKeyTable(sourceID: id, layoutData: data), "no table for \(id)")
            tables[id] = built
        }
        for row in Self.rows {
            let data = try Self.data(row.layout)
            let table = try #require(tables[row.layout])
            let got = table.resolve(b: row.b, flags: row.a)
            switch row.expect {
            case let .text(code, flags):
                let want = String(Character(Unicode.Scalar(UInt32(row.b))!))
                let (out, dead) = Self.ucTranslate(data, key: code, carbonModifiers: Self.carbon(flags))
                #expect(out == want && dead == 0, "independent: \(row) key \(code) types \(out.debugDescription)")
                #expect(got == .key(code: code, flags: flags), "\(row): \(got)")
            case let .chord(code):
                let want = String(Character(Unicode.Scalar(UInt32(-row.b))!))
                let latinOnlyWithCommand = row.layout == Self.russian
                let lookup = row.a & Self.command != 0 || latinOnlyWithCommand ? cmdKey : 0
                let (out, dead) = Self.ucTranslate(data, key: code, carbonModifiers: lookup)
                #expect(out == want && dead == 0, "independent: \(row) key \(code) types \(out.debugDescription)")
                #expect(got == .key(code: code, flags: row.a), "\(row): \(got)")
                if case let .key(_, posted) = got { #expect(posted == row.a, "\(row): flags changed") }
            case .unicode:
                let want = String(Character(Unicode.Scalar(UInt32(row.b))!))
                #expect(got == .unicodeText(want), "\(row): \(got)")
            case .positional:
                #expect(got == .positional, "\(row): \(got)")
            case .nothing:
                #expect(got == .nothing, "\(row): \(got)")
            }
        }
    }

    /// The dead-key rows really are dead-key-only on their layouts: no key at
    /// none/Shift/Option/Shift-Option types them directly, and the dead key
    /// sequence does (French: the circumflex key next to P, then A; US: Option-E,
    /// then E). The resolver does not return the dead key.
    @Test func deadKeyCharactersAreDeadKeyOnly() throws {
        let states = [0, shiftKey, optionKey, shiftKey | optionKey]
        let french = try Self.data(Self.french)
        #expect(Self.noDirectKey(french, "â", states: states))
        let (first, pending) = Self.ucTranslate(french, key: 33, carbonModifiers: 0)
        #expect(first.isEmpty && pending != 0, "French key 33 is a dead key")
        let (composed, _) = Self.ucTranslate(french, key: 12, carbonModifiers: 0, deadKeyState: pending)
        #expect(composed == "â")

        let us = try Self.data(Self.us)
        #expect(Self.noDirectKey(us, "é", states: states))
        let (usFirst, usPending) = Self.ucTranslate(us, key: 14, carbonModifiers: optionKey)
        #expect(usFirst.isEmpty && usPending != 0, "US Option-E is a dead key")
        let (usComposed, _) = Self.ucTranslate(us, key: 14, carbonModifiers: 0, deadKeyState: usPending)
        #expect(usComposed == "é")
        // ⌘ + base "é" on US: no Command-state key types it.
        #expect(Self.noDirectKey(us, "é", states: [cmdKey]))
    }

    /// JIS keyboard type (42): the two JIS printable keys, 93 (`kVK_JIS_Yen`)
    /// and 94 (`kVK_JIS_Underscore`), are used for the characters they type on
    /// US and Colemak, not sent as Unicode text. Rows written by hand from
    /// Apple's layouts; the table and the independent check both use type 42.
    @Test func jisPrintableKeys() throws {
        let jis: UInt32 = 42
        let rows: [(c: Character, code: UInt16, flags: UInt32)] = [
            ("\\", 93, Self.option),
            ("_", 94, 0),
            ("|", 93, Self.shift),
        ]
        for id in [Self.us, Self.colemak] {
            let data = try Self.data(id)
            let table = try #require(LayoutKeyTable(sourceID: id, layoutData: data, keyboardType: jis), "no JIS table for \(id)")
            for row in rows {
                let b = Int32(row.c.unicodeScalars.first!.value)
                let (out, dead) = Self.ucTranslate(data, key: row.code, carbonModifiers: Self.carbon(row.flags), keyboardType: jis)
                #expect(out == String(row.c) && dead == 0, "independent: \(id) key \(row.code) types \(out.debugDescription)")
                let got = table.resolve(b: b, flags: 0)
                #expect(got == .key(code: row.code, flags: row.flags), "\(id) b=\(b): \(got)")
            }
        }
    }

    /// A supported character with no usable key: French "^" (b = 94) at the
    /// ANSI keyboard type (40) is only a dead key there, so it goes as Unicode
    /// text. No key 0–127 types it directly at none/Shift/Option/Shift-Option.
    @Test func supportedCharacterWithNoKey() throws {
        let ansi: UInt32 = 40
        let data = try Self.data(Self.french)
        let states = [0, shiftKey, optionKey, shiftKey | optionKey]
        #expect(Self.noDirectKey(data, "^", states: states, keyboardType: ansi))
        let table = try #require(LayoutKeyTable(sourceID: Self.french, layoutData: data, keyboardType: ansi))
        #expect(table.resolve(b: 94, flags: 0) == .unicodeText("^"))
    }

    /// Tables are cached per layout (ID and data) and rebuilt for a new one.
    @Test func cacheByLayout() throws {
        let cache = LayoutKeyResolverCache()
        let dvorak = try Self.data(Self.dvorak)
        let us = try Self.data(Self.us)
        let first = try #require(cache.table(sourceID: Self.dvorak, layoutData: dvorak))
        #expect(first.resolve(b: Int32(("h" as Unicode.Scalar).value), flags: 0) == .key(code: 38, flags: 0))
        let again = try #require(cache.table(sourceID: Self.dvorak, layoutData: dvorak))
        #expect(again.sourceID == Self.dvorak)
        let other = try #require(cache.table(sourceID: Self.us, layoutData: us))
        #expect(other.resolve(b: Int32(("h" as Unicode.Scalar).value), flags: 0) == .key(code: 4, flags: 0))
        let rebuilt = try #require(cache.rebuild(sourceID: Self.dvorak, layoutData: dvorak))
        #expect(rebuilt.resolve(b: Int32(("h" as Unicode.Scalar).value), flags: 0) == .key(code: 38, flags: 0))
        #expect(cache.table(sourceID: "bad", layoutData: Data()) == nil)
    }
}
