import Testing
import GlassActWire

/// Wire tests for TEXT_FOCUS (0x64) and remote unlock (0x67 UNLOCK_TYPE,
/// 0x68 UNLOCK_STATE), `SecretBytes` redaction/wiping, `TLVDeframer` scrubbing,
/// and confirming reserved 0x63 stays skipped.
@Suite struct TextFocusAndUnlockWireTests {
    @Test func textFocusRoundTripAndCarriesNoStrings() {
        let f = WireTextFocus(hasText: true, fieldX: -1900, fieldY: 118, fieldW: 656, fieldH: 384,
                              caretX: 223, caretY: 130, caretW: 1, caretH: 13)
        let msg = ControlMessage.textFocus(f)
        let none = ControlMessage.textFocus(.none)
        #expect(msg.tlvType == 0x64)
        #expect(ControlMessage.isKnownType(0x64))
        #expect(!ControlMessage.isKnownType(0x63), "0x63 stays reserved; Glass Act uses 0x1D HOST_NOTICE")

        var d = ControlDeframer()
        d.append(msg.encoded())
        d.append(none.encoded())
        #expect(d.next() == .message(msg))
        #expect(d.next() == .message(none))
        #expect(!d.isMalformed)

        // Privacy invariant: only numbers and a boolean, fixed 25-byte body.
        for child in Mirror(reflecting: f).children {
            #expect(child.value is Int32 || child.value is UInt16 || child.value is Bool,
                    "\(child.label ?? "?") has unexpected type \(type(of: child.value))")
        }
        for sample in [WireTextFocus.none, f] {
            #expect(ControlMessage.textFocus(sample).encoded().count == 2 + WireTextFocus.bodyLength)
        }
    }

    @Test func malformedTextFocusIsRejected() {
        var badFlag = ControlMessage.textFocus(.none).encoded()
        badFlag[2] = 2 // flag must be 0 or 1
        var d1 = ControlDeframer()
        d1.append(badFlag)
        #expect(d1.next() == nil && d1.isMalformed)

        var truncated = Array(ControlMessage.textFocus(.none).encoded().prefix(20))
        truncated[1] = UInt8(truncated.count - 2)
        var d2 = ControlDeframer()
        d2.append(truncated)
        #expect(d2.next() == nil && d2.isMalformed)
    }

    @Test func reserved0x63IsSkippedCleanly() {
        let after = ControlMessage.hostNotice(code: HostNotice.screenLocked)
        var d = ControlDeframer()
        d.append([0x63, 0x01, 0x01])
        d.append(after.encoded())
        #expect(d.next() == .skippedUnknown(type: 0x63))
        #expect(d.next() == .message(after))
        #expect(!d.isMalformed)
    }

    @Test func unlockMessagesRoundTripAndEnforceLengthLimits() {
        let word = Array("pumpernickel-42".utf8)
        let secret = SecretBytes(copying: word)
        let req = ControlMessage.unlockType(password: secret)
        let states = [UnlockState.available, UnlockState.typed, UnlockState.notLocked, UnlockState.failed, 99]
            .map { ControlMessage.unlockState(state: $0) }
        #expect(req.tlvType == 0x67)
        #expect(states[0].tlvType == 0x68)
        #expect(ControlMessage.isKnownType(0x67) && ControlMessage.isKnownType(0x68))
        #expect(ControlMessage.isSensitiveType(0x67))
        #expect(!ControlMessage.isSensitiveType(0x64) && !ControlMessage.isSensitiveType(0x68))

        var d = ControlDeframer()
        d.append(req.encoded())
        for s in states { d.append(s.encoded()) }
        #expect(d.next() == .message(req))
        for s in states { #expect(d.next() == .message(s)) }
        #expect(!d.isMalformed)

        func parseUnlock(_ bytes: [UInt8]) -> ControlMessage? {
            var body = ByteWriter(reserving: bytes.count + 3)
            body.writeVarint(UInt32(bytes.count))
            body.writeBytes(bytes)
            return body.bytes.withUnsafeBytes { ControlMessage.parseBody(type: 0x67, $0) }
        }
        #expect(parseUnlock([]) == nil)
        #expect(parseUnlock([UInt8](repeating: 0x61, count: UnlockState.maxPasswordBytes + 1)) == nil)
        let maxLen = [UInt8](repeating: 0x61, count: UnlockState.maxPasswordBytes)
        #expect(parseUnlock(maxLen) == .unlockType(password: SecretBytes(copying: maxLen)))

        // Empty UNLOCK_STATE body is rejected.
        let emptyState: [UInt8] = []
        #expect(emptyState.withUnsafeBytes { ControlMessage.parseBody(type: 0x68, $0) } == nil)
    }

    /// `SecretBytes` wipes in place (non-COW) and redacts itself across
    /// string interpolation, `debugDescription`, and `Mirror` reflection —
    /// including when wrapped in `ControlMessage.unlockType`.
    @Test func secretBytesWipesInPlaceAndRedactsAllReflection() {
        let sentinel = "super-secret-pass-98765"
        let s = SecretBytes(copying: Array(sentinel.utf8))
        let msg = ControlMessage.unlockType(password: s)

        // Interpolation, debugDescription, and Mirror must never reveal bytes or length.
        for rendered in [String(describing: s), String(reflecting: s),
                         String(describing: msg), String(reflecting: msg)] {
            #expect(!rendered.contains("super"))
            #expect(!rendered.contains("98765"))
            #expect(!rendered.contains("\(sentinel.utf8.count)"))
            #expect(rendered.contains("redacted"))
        }
        for child in Mirror(reflecting: s).children {
            #expect(!String(describing: child.value).contains("super"))
        }
        for child in Mirror(reflecting: msg).children {
            #expect(!String(describing: child.value).contains("super"))
        }

        // Reference semantics: wiping through any reference clears the shared buffer.
        let alias = s
        #expect(!alias.isWiped && alias.count == sentinel.utf8.count)
        s.wipe()
        #expect(alias.isWiped && alias.isEmpty && alias.count == 0)
        alias.withUnsafeBytes { raw in
            #expect(raw.isEmpty)
        }

        // Non-secret ControlMessage cases retain readable descriptions for diagnostics.
        let pingDesc = String(describing: ControlMessage.ping(nonce: 42, tUS: 1234))
        #expect(pingDesc.contains("42") && pingDesc.contains("1234"))
    }

    @Test func controlFramesUnlockTypeMatchesControlMessageEncodedAndDeframerWipes() {
        let scratch = UnsafeMutableRawBufferPointer.allocate(byteCount: ControlFrames.maxUnlockTypeBytes, alignment: 1)
        defer { scratch.deallocate() }
        for length in [1, 16, 127, 128, UnlockState.maxPasswordBytes] {
            let bytes = (0..<length).map { UInt8(0x21 + ($0 % 90)) }
            let secret = SecretBytes(copying: bytes)
            let expected = ControlMessage.unlockType(password: secret).encoded()
            let n = ControlFrames.unlockType(password: secret, into: scratch)
            #expect(n == expected.count)
            if let n {
                #expect(Array(scratch.prefix(n)) == expected)
            }
        }
        // Wiping a shared SecretBytes before encoding must return nil cleanly (never trap).
        let wiped = SecretBytes(copying: Array("gone".utf8))
        wiped.wipe()
        #expect(ControlFrames.unlockType(password: wiped, into: scratch) == nil)

        // Partial 0x67 frame left in deframer is cleared cleanly by `wipeBuffer()`.
        let full = ControlMessage.unlockType(password: SecretBytes(copying: Array("partial-secret".utf8))).encoded()
        var d = ControlDeframer()
        d.append(full.prefix(full.count / 2))
        #expect(d.next() == nil && !d.isMalformed)
        d.wipeBuffer()
        let nextMsg = ControlMessage.ping(nonce: 9, tUS: 10)
        d.append(nextMsg.encoded())
        #expect(d.next() == .message(nextMsg))
        #expect(!d.isMalformed)
    }

    /// Exercises `TLVDeframer` compaction (`readOffset > 4096`) when a partial
    /// sensitive `0x67` frame sits in the unread tail (both short tail and
    /// overlapping tail where `remaining > readOffset`).
    @Test func deframerCompactionPreservesFragmentedUnlockFrames() {
        let padding = ControlMessage.clipboard(format: 1, data: [UInt8](repeating: 0x41, count: 4200))
        let secret = SecretBytes(copying: Array("compacted-unlock-secret-99".utf8))
        let unlock = ControlMessage.unlockType(password: secret)
        let unlockBytes = unlock.encoded()
        let trailing = ControlMessage.ping(nonce: 77, tUS: 88)

        // Case 1: short unread tail (`remaining < readOffset`) triggers compaction
        // mid-0x67, then the remaining bytes complete the frame cleanly.
        var d1 = ControlDeframer()
        let split = unlockBytes.count / 2
        d1.append(padding.encoded() + unlockBytes.prefix(split))
        #expect(d1.next() == .message(padding))
        #expect(d1.next() == nil && !d1.isMalformed)
        d1.append(unlockBytes.dropFirst(split) + trailing.encoded())
        #expect(d1.next() == .message(unlock))
        #expect(d1.next() == .message(trailing))
        #expect(!d1.isMalformed)

        // Case 2: overlapping unread tail (`remaining > readOffset`) exercises
        // overlapping `memmove` + tail scrub without corrupting unread bytes.
        let largeTrailing = ControlMessage.clipboard(format: 1, data: [UInt8](repeating: 0x42, count: 5000))
        var d2 = ControlDeframer()
        d2.append(padding.encoded() + unlockBytes + largeTrailing.encoded())
        #expect(d2.next() == .message(padding))
        #expect(d2.next() == .message(unlock))
        #expect(d2.next() == .message(largeTrailing))
        #expect(!d2.isMalformed)
    }

    @Test func olderPeerSkipsNewTypesByLength() {
        var focus = ControlMessage.textFocus(WireTextFocus(hasText: true, fieldW: 10, fieldH: 10)).encoded()
        focus[0] = 0x7E
        var unlock = ControlMessage.unlockType(password: SecretBytes(copying: Array("pw".utf8))).encoded()
        unlock[0] = 0x7E
        var state = ControlMessage.unlockState(state: UnlockState.available).encoded()
        state[0] = 0x7E
        let after = ControlMessage.ping(nonce: 7, tUS: 9)
        var d = ControlDeframer()
        d.append(focus)
        d.append(unlock)
        d.append(state)
        d.append(after.encoded())
        #expect(d.next() == .skippedUnknown(type: 0x7E))
        #expect(d.next() == .skippedUnknown(type: 0x7E))
        #expect(d.next() == .skippedUnknown(type: 0x7E))
        #expect(d.next() == .message(after))
        #expect(!d.isMalformed)
    }
}
