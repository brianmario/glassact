// Finds the key that types a character on a Mac keyboard layout (§3.8), so a
// viewer's typing arrives as typed whatever layout the Mac uses.
// From Duo Desktop's Host (github.com/Stratechery/duo-desktop), MIT,
// Copyright (c) 2026 Ben Thompson: see ThirdParty/THIRD_PARTY.md.
//
// The viewer sends a US key position in INPUT's `x` and may also say which
// character it means in `b` (signed 32-bit):
//   - `b` = 0: positional. The caller posts the event's key and flags.
//   - `b` > 0: completed text, the final character (a capital, `!`, `&`). With
//     Command or Control in the flags it is outside the contract: positional.
//     Otherwise the key is searched in the layout's ordinary table over the
//     states none, Shift, Option, Shift-Option, and posted with exactly that
//     state's Shift/Option flags; the Shift/Option the viewer sent is ignored.
//     No key: Unicode text.
//   - `b` < 0: the base key of a chord; `-b` is the character the key types
//     with no modifiers. With Command in the flags, the layout's Command table
//     at Command state; otherwise the ordinary table at no-modifier state
//     (a layout may move its Command keys, as Dvorak – QWERTY ⌘ does, and
//     Control doesn't follow). A Control chord whose character isn't on the
//     ordinary table takes the Command table's key: a layout without Latin
//     letters (Russian) still has them there, and ⌃C must stay ⌃C.
//     The flags are kept as sent. No key: nothing is posted, as the key at the
//     US position would be some other shortcut. A digit is the exception: a
//     layout that needs Shift for it (French) has it on the same key, so ⌥1
//     posts by position.
// Only the magnitude of `b` is the character; a magnitude that is not a
// Unicode scalar (a surrogate, above U+10FFFF) is treated as `b` = 0.
//
// Dead keys: a key and state is a candidate only if `UCKeyTranslate`, from a
// neutral dead-key state and with dead keys on, gives exactly the character
// and leaves no dead key pending. Characters reached only through a dead key
// sequence are therefore not found (completed text falls back to Unicode).
//
// Pure and quiet: nothing here logs or prints.

import Carbon.HIToolbox
public import Foundation

/// What the Host does with one key event that may carry a character.
public enum LayoutKeyResolution: Equatable, Sendable {
    /// Post the event's own key code and flags.
    case positional
    /// Post this key code with these flags (CGEventFlags bits, as INPUT's `a`).
    case key(code: UInt16, flags: UInt32)
    /// The layout has no key for this completed text: type it as text.
    case unicodeText(String)
    /// A chord's base character with no key on this layout: post nothing.
    case nothing
}

/// One layout's tables, built from its `uchr` data.
public struct LayoutKeyTable: Sendable {
    public let sourceID: String
    public let layoutData: Data

    /// Ordinary table: character → (key, state index), first found in the order
    /// none, Shift, Option, Shift-Option, then by ascending key code.
    let ordinary: [String: (code: UInt16, state: Int)]
    /// Ordinary table at no-modifier state: character → key.
    let plain: [String: UInt16]
    /// Command table at Command state: character → key.
    let command: [String: UInt16]

    /// The keys searched: the main typing block (letters, digits, punctuation,
    /// Return, Tab, Space, and the ISO key next to the left Shift), then the two
    /// JIS printable keys, 93 (`kVK_JIS_Yen`) and 94 (`kVK_JIS_Underscore`). The
    /// keypad and function keys are left out so that a digit or sign goes to its
    /// main key, not a keypad copy of it.
    static let candidateKeys: [UInt16] = Array(0...50) + [93, 94]

    // `UCKeyTranslate` modifier states: Carbon modifier bits shifted right by 8.
    static let ucShift: UInt32 = UInt32(shiftKey >> 8) & 0xFF
    static let ucOption: UInt32 = UInt32(optionKey >> 8) & 0xFF
    static let ucCommand: UInt32 = UInt32(cmdKey >> 8) & 0xFF

    /// The ordinary states searched for completed text, in order of preference,
    /// with the event flags each one posts.
    static let textStates: [(uc: UInt32, flags: UInt32)] = [
        (0, 0),
        (ucShift, eventShift),
        (ucOption, eventOption),
        (ucShift | ucOption, eventShift | eventOption),
    ]

    // CGEventFlags bits, as INPUT's `a` carries them (see KeyModifiers).
    static let eventShift: UInt32 = 1 << 17
    static let eventControl: UInt32 = 1 << 18
    static let eventOption: UInt32 = 1 << 19
    static let eventCommand: UInt32 = 1 << 20

    /// Builds the tables, or nil if the data is not a usable `uchr` layout.
    public init?(sourceID: String, layoutData: Data, keyboardType: UInt32 = LayoutKeyTable.defaultKeyboardType) {
        guard !layoutData.isEmpty else { return nil }
        var ordinary: [String: (code: UInt16, state: Int)] = [:]
        var plain: [String: UInt16] = [:]
        var command: [String: UInt16] = [:]
        var anyOutput = false
        for (index, state) in Self.textStates.enumerated() {
            for code in Self.candidateKeys {
                guard let text = Self.translate(layoutData, key: code, ucState: state.uc, keyboardType: keyboardType) else { continue }
                anyOutput = true
                if ordinary[text] == nil { ordinary[text] = (code, index) }
                if index == 0, plain[text] == nil { plain[text] = code }
            }
        }
        for code in Self.candidateKeys {
            guard let text = Self.translate(layoutData, key: code, ucState: Self.ucCommand, keyboardType: keyboardType) else { continue }
            if command[text] == nil { command[text] = code }
        }
        guard anyOutput else { return nil }
        self.sourceID = sourceID
        self.layoutData = layoutData
        self.ordinary = ordinary
        self.plain = plain
        self.command = command
    }

    /// The hardware keyboard type `UCKeyTranslate` is asked about.
    public static var defaultKeyboardType: UInt32 { UInt32(LMGetKbdType()) }

    /// What one key event should post, by the contract at the top of this file.
    public func resolve(b: Int32, flags a: UInt32) -> LayoutKeyResolution {
        guard b != 0, let scalar = Unicode.Scalar(b.magnitude) else { return .positional }
        let text = String(Character(scalar))
        if b > 0 {
            if a & (Self.eventCommand | Self.eventControl) != 0 { return .positional }
            guard let found = ordinary[text] else { return .unicodeText(text) }
            return .key(code: found.code, flags: Self.textStates[found.state].flags)
        }
        let code = if a & Self.eventCommand != 0 {
            command[text]
        } else if a & Self.eventControl != 0 {
            plain[text] ?? command[text]
        } else {
            plain[text]
        }
        guard let code else {
            // A digit that needs Shift (French): its key is the one at the US position.
            return (48...57).contains(scalar.value) ? .positional : .nothing
        }
        return .key(code: code, flags: a)
    }

    /// `UCKeyTranslate` of one key down at one modifier state, from a neutral
    /// dead-key state with dead keys on. Nil when the key types nothing, leaves a
    /// dead key pending, or the call fails.
    static func translate(_ layoutData: Data, key: UInt16, ucState: UInt32, keyboardType: UInt32) -> String? {
        layoutData.withUnsafeBytes { raw -> String? in
            guard let base = raw.baseAddress else { return nil }
            let layout = base.assumingMemoryBound(to: UCKeyboardLayout.self)
            var deadKeyState: UInt32 = 0
            var length = 0
            var chars = [UniChar](repeating: 0, count: 8)
            let status = UCKeyTranslate(layout, key, UInt16(kUCKeyActionDown), ucState, keyboardType,
                                        0, &deadKeyState, chars.count, &length, &chars)
            guard status == noErr, deadKeyState == 0, length > 0 else { return nil }
            return String(utf16CodeUnits: chars, count: length)
        }
    }

    /// A keyboard layout's `uchr` data by input source ID, whether or not the
    /// source is enabled. Selects nothing and changes nothing. Call on the main
    /// thread: Text Input Sources calls from several threads at once crashed.
    public static func layoutData(forInputSourceID id: String) -> Data? {
        let filter = [kTISPropertyInputSourceID as String: id] as CFDictionary
        guard let list = TISCreateInputSourceList(filter, true)?.takeRetainedValue() as? [TISInputSource] else { return nil }
        for source in list {
            guard let idPtr = TISGetInputSourceProperty(source, kTISPropertyInputSourceID) else { continue }
            let sourceID = Unmanaged<CFString>.fromOpaque(idPtr).takeUnretainedValue() as String
            guard sourceID == id, let dataPtr = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { continue }
            return Unmanaged<CFData>.fromOpaque(dataPtr).takeUnretainedValue() as Data
        }
        return nil
    }

    /// The current keyboard layout's ID and `uchr` data. Main thread, as above.
    public static func currentLayout() -> (id: String, data: Data)? {
        guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
              let idPtr = TISGetInputSourceProperty(source, kTISPropertyInputSourceID),
              let dataPtr = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return nil }
        let id = Unmanaged<CFString>.fromOpaque(idPtr).takeUnretainedValue() as String
        return (id, Unmanaged<CFData>.fromOpaque(dataPtr).takeUnretainedValue() as Data)
    }
}

/// The tables for the layout in use, built once per layout (input source ID and
/// data) and rebuilt when a different one is asked for.
public final class LayoutKeyResolverCache: @unchecked Sendable {
    private let lock = NSLock()
    private var cached: LayoutKeyTable?
    private let keyboardType: UInt32

    public init(keyboardType: UInt32 = LayoutKeyTable.defaultKeyboardType) {
        self.keyboardType = keyboardType
    }

    /// The table for this layout: the cached one when the ID and data match,
    /// otherwise a new one (which replaces it). Nil if the data is unusable.
    public func table(sourceID: String, layoutData: Data) -> LayoutKeyTable? {
        lock.lock(); defer { lock.unlock() }
        if let cached, cached.sourceID == sourceID, cached.layoutData == layoutData { return cached }
        cached = LayoutKeyTable(sourceID: sourceID, layoutData: layoutData, keyboardType: keyboardType)
        return cached
    }

    /// Builds the table for a new source unconditionally (after an input source
    /// change), replacing the cached one.
    @discardableResult
    public func rebuild(sourceID: String, layoutData: Data) -> LayoutKeyTable? {
        lock.lock(); defer { lock.unlock() }
        cached = LayoutKeyTable(sourceID: sourceID, layoutData: layoutData, keyboardType: keyboardType)
        return cached
    }
}
