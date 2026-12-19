import CoreGraphics
import GlassActCore
import GlassActShare
import IOKit.hidsystem
import Testing

/// `HostInputInjector`: coordinate mapping, pointer clamping, mouse/drag click state,
/// key repeats, held-input disconnect release, surrogate-safe text chunking, and audit redaction.
@Suite struct HostInputInjectorTests {
    private enum Event: Equatable {
        case mouse(type: CGEventType, point: CGPoint, button: CGMouseButton, clickState: Int64, held: Set<Int> = [])
        case scroll(pixels: Bool, dx: Int32, dy: Int32, held: Set<Int> = [])
        case key(code: CGKeyCode, down: Bool, repeated: Bool, rawFlags: UInt32, held: Set<Int>)
        case keyPress(CGKeyCode)
        case unicode([UInt16])
        case keyRelease(CGKeyCode)
    }

    private final class FakeSink: InputEventSink, @unchecked Sendable {
        var isTrusted = true
        var pointerLocation: CGPoint? = CGPoint(x: 123, y: 456)
        var events: [Event] = []

        func currentPointerLocation() -> CGPoint? { pointerLocation }
        func postMouse(type: CGEventType, at point: CGPoint, button: CGMouseButton, clickState: Int64, heldKeyCodes: Set<Int>) {
            events.append(.mouse(type: type, point: point, button: button, clickState: clickState, held: heldKeyCodes))
        }
        func postScroll(pixels: Bool, deltaX: Int32, deltaY: Int32, heldKeyCodes: Set<Int>) {
            events.append(.scroll(pixels: pixels, dx: deltaX, dy: deltaY, held: heldKeyCodes))
        }
        func postKey(code: CGKeyCode, keyDown: Bool, repeated: Bool, rawFlags: UInt32, heldKeyCodes: Set<Int>) {
            events.append(.key(code: code, down: keyDown, repeated: repeated, rawFlags: rawFlags, held: heldKeyCodes))
        }
        func postKeyPress(code: CGKeyCode) {
            events.append(.keyPress(code))
        }
        func postUnicodeChunk(_ utf16: [UInt16]) {
            events.append(.unicode(utf16))
        }
        func postKeyRelease(code: CGKeyCode) {
            events.append(.keyRelease(code))
        }
    }

    private let displayScope = CaptureScopeState.Snapshot(
        singleWindowID: 0,
        sharedDisplayID: 1,
        captureActive: true,
        contentOrigin: CGPoint(x: 100, y: 50),
        pixelScale: 2,
        captureWidth: 1000,
        captureHeight: 600
    )

    @Test func mouseMoveClickDragDoubleClickAndFocusPoke() {
        let sink = FakeSink()
        let injector = HostInputInjector(sink: sink)
        var pokes = 0
        var firstKinds: [Int] = []

        // Plain move -> .mouseMoved at (100 + 200/2, 50 + 100/2) = (200, 100)
        injector.inject(kind: 1, canvasX: 200, canvasY: 100, a: 0, b: 0,
                        scope: displayScope, mappingScale: 2,
                        onFirstInject: { firstKinds.append($0) },
                        onTextFocusPoke: { pokes += 1 })
        #expect(firstKinds == [1])
        #expect(pokes == 0)

        // Double-click left down (a = 2, b = 0)
        injector.inject(kind: 2, canvasX: 200, canvasY: 100, a: 2, b: 0,
                        scope: displayScope, mappingScale: 2,
                        onFirstInject: { firstKinds.append($0) },
                        onTextFocusPoke: { pokes += 1 })
        #expect(firstKinds == [1]) // fires only once
        #expect(injector.isReleaseOfHeldInput(kind: 3, canvasX: 0, button: 0))
        #expect(!injector.isReleaseOfHeldInput(kind: 3, canvasX: 0, button: 1))

        // Move while left held -> .leftMouseDragged carrying heldClickState = 2
        injector.inject(kind: 1, canvasX: 240, canvasY: 120, a: 0, b: 0,
                        scope: displayScope, mappingScale: 2)

        // Left up -> clears held bit and pokes text focus
        injector.inject(kind: 3, canvasX: 240, canvasY: 120, a: 2, b: 0,
                        scope: displayScope, mappingScale: 2,
                        onTextFocusPoke: { pokes += 1 })
        #expect(pokes == 1)
        #expect(!injector.hasHeldInput)

        #expect(sink.events == [
            .mouse(type: .mouseMoved, point: CGPoint(x: 200, y: 100), button: .left, clickState: 0),
            .mouse(type: .leftMouseDown, point: CGPoint(x: 200, y: 100), button: .left, clickState: 2),
            .mouse(type: .leftMouseDragged, point: CGPoint(x: 220, y: 110), button: .left, clickState: 2),
            .mouse(type: .leftMouseUp, point: CGPoint(x: 220, y: 110), button: .left, clickState: 2),
        ])
    }

    @Test func fullDisplayClampsPointerWhileSingleWindowDoesNot() {
        let sink = FakeSink()
        let injector = HostInputInjector(sink: sink)

        // Full display: negative canvasX/Y clamps into [0, width-1] x [0, height-1].
        injector.inject(kind: 1, canvasX: -50, canvasY: 2000, a: 0, b: 0,
                        scope: displayScope, mappingScale: 2)
        // Single window: negative coordinates pass through unclamped.
        var windowScope = displayScope
        windowScope.singleWindowID = 77
        injector.inject(kind: 1, canvasX: -50, canvasY: 2000, a: 0, b: 0,
                        scope: windowScope, mappingScale: 2)

        #expect(sink.events == [
            .mouse(type: .mouseMoved, point: CGPoint(x: 100, y: 50 + 599.0 / 2.0), button: .left, clickState: 0),
            .mouse(type: .mouseMoved, point: CGPoint(x: 75, y: 1050), button: .left, clickState: 0),
        ])
    }

    @Test func scrollKeyRepeatAndReleaseHeldInput() {
        let sink = FakeSink()
        let injector = HostInputInjector(sink: sink)
        var pokes = 0

        injector.inject(kind: 4, canvasX: 0, canvasY: 0, a: -3, b: 5, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 7, canvasX: 0, canvasY: 0, a: 10, b: -20, scope: displayScope, mappingScale: 2)

        // Key down, key repeat, then right mouse down left held at disconnect.
        injector.inject(kind: 5, canvasX: 55, canvasY: 0, a: 0x100000, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 5, canvasX: 55, canvasY: 0, a: 0x100000, b: 0, scope: displayScope, mappingScale: 2)
        #expect(injector.isReleaseOfHeldInput(kind: 6, canvasX: 55, button: 0))
        #expect(!injector.isReleaseOfHeldInput(kind: 6, canvasX: 12, button: 0))

        injector.inject(kind: 2, canvasX: 100, canvasY: 100, a: 1, b: 1, scope: displayScope, mappingScale: 2)
        // placePointer while right button held posts .rightMouseDragged
        injector.placePointer(at: CGPoint(x: 300, y: 400))

        let released = injector.releaseHeldInput()
        #expect(released.keys == 1)
        #expect(released.mouse)
        #expect(!injector.hasHeldInput)

        // Key up of a key (after another press) pokes text focus.
        injector.inject(kind: 5, canvasX: 0, canvasY: 0, a: 0, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 6, canvasX: 0, canvasY: 0, a: 0, b: 0, scope: displayScope, mappingScale: 2,
                        onTextFocusPoke: { pokes += 1 })
        #expect(pokes == 1)

        #expect(sink.events.contains(.scroll(pixels: false, dx: -3, dy: 5)))
        #expect(sink.events.contains(.scroll(pixels: true, dx: 10, dy: -20)))
        #expect(sink.events.contains(.key(code: 55, down: true, repeated: false, rawFlags: 0x100000, held: [55])))
        #expect(sink.events.contains(.key(code: 55, down: true, repeated: true, rawFlags: 0x100000, held: [55])))
        #expect(sink.events.contains(.mouse(type: .rightMouseDragged, point: CGPoint(x: 300, y: 400),
                                            button: .right, clickState: 1, held: [55])))
        #expect(sink.events.contains(.keyRelease(55)))
        #expect(sink.events.contains(.mouse(type: .rightMouseUp, point: CGPoint(x: 123, y: 456),
                                            button: .right, clickState: 0, held: [])))
    }

    @Test func backToBackCommandUpAndClickStampsCleanFlagsWithoutCombinedSessionRace() throws {
        let sink = FakeSink()
        let injector = HostInputInjector(sink: sink)

        // Genuine ⌘-click and ⌘-scroll carry held [55].
        injector.inject(kind: 5, canvasX: 55, canvasY: 0, a: 0x100000, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 2, canvasX: 200, canvasY: 100, a: 1, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 3, canvasX: 200, canvasY: 100, a: 1, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 7, canvasX: 200, canvasY: 100, a: 0, b: 12, scope: displayScope, mappingScale: 2)

        // Back-to-back [keyUp(55), leftMouseDown] in the same burst carries held == [] on the click.
        injector.inject(kind: 6, canvasX: 55, canvasY: 0, a: 0, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 2, canvasX: 200, canvasY: 100, a: 1, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 3, canvasX: 200, canvasY: 100, a: 1, b: 0, scope: displayScope, mappingScale: 2)

        #expect(sink.events == [
            .key(code: 55, down: true, repeated: false, rawFlags: 0x100000, held: [55]),
            .mouse(type: .leftMouseDown, point: CGPoint(x: 200, y: 100), button: .left, clickState: 1, held: [55]),
            .mouse(type: .leftMouseUp, point: CGPoint(x: 200, y: 100), button: .left, clickState: 1, held: [55]),
            .scroll(pixels: true, dx: 0, dy: 12, held: [55]),
            .key(code: 55, down: false, repeated: false, rawFlags: 0, held: []),
            .mouse(type: .leftMouseDown, point: CGPoint(x: 200, y: 100), button: .left, clickState: 1, held: []),
            .mouse(type: .leftMouseUp, point: CGPoint(x: 200, y: 100), button: .left, clickState: 1, held: []),
        ])

        // Verify CGEventInputSink builds mouse/scroll CGEvents on private keySource with exact flags
        // and preserves non-modifier flags (e.g. .maskNonCoalesced).
        let cgSink = CGEventInputSink()
        let cmdDownClick = try #require(cgSink.makeMouseEvent(
            type: .leftMouseDown, at: CGPoint(x: 40, y: 50), button: .left, clickState: 1, heldKeyCodes: [55]
        ))
        #expect(cmdDownClick.flags.contains(.maskCommand))
        #expect(cmdDownClick.flags.rawValue & 0x0008 == 0x0008)

        let plainClick = try #require(cgSink.makeMouseEvent(
            type: .leftMouseDown, at: CGPoint(x: 40, y: 50), button: .left, clickState: 1, heldKeyCodes: []
        ))
        #expect(!plainClick.flags.contains(.maskCommand))
        #expect(plainClick.flags.rawValue & 0x00FF_207F == 0)

        let cmdScroll = try #require(cgSink.makeScrollEvent(
            pixels: true, deltaX: 0, deltaY: 10, heldKeyCodes: [54, 56]
        ))
        #expect(cmdScroll.flags.contains(.maskCommand))
        #expect(cmdScroll.flags.contains(.maskShift))
        #expect(cmdScroll.flags.rawValue & 0x0012 == 0x0012)

        let plainScroll = try #require(cgSink.makeScrollEvent(
            pixels: false, deltaX: 0, deltaY: -3, heldKeyCodes: []
        ))
        #expect(plainScroll.flags.rawValue & 0x00FF_207F == 0)
    }

    @Test func nonModifierKeyEventReconcilesStrandedChordModifiersInKeysDown() {
        let sink = FakeSink()
        let injector = HostInputInjector(sink: sink)
        let cmdFlag: Int = 1 << 20
        let shiftFlag: Int = 1 << 17

        // Suppose Left ⌘ (55) and Left ⇧ (56) are both in keysDown, then a non-modifier key (A = 0)
        // arrives with only Shift in rawFlags (proving ⌘ was released without an edge event).
        injector.inject(kind: 5, canvasX: 55, canvasY: 0, a: cmdFlag, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 5, canvasX: 56, canvasY: 0, a: cmdFlag | shiftFlag, b: 0, scope: displayScope, mappingScale: 2)
        sink.events.removeAll()

        injector.inject(kind: 5, canvasX: 0, canvasY: 0, a: shiftFlag, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 6, canvasX: 0, canvasY: 0, a: shiftFlag, b: 0, scope: displayScope, mappingScale: 2)
        #expect(injector.keysDown == [56])
        #expect(sink.events == [
            .key(code: 55, down: false, repeated: false, rawFlags: UInt32(shiftFlag), held: [56]),
            .key(code: 0, down: true, repeated: false, rawFlags: UInt32(shiftFlag), held: [56, 0]),
            .key(code: 0, down: false, repeated: false, rawFlags: UInt32(shiftFlag), held: [56]),
        ])

        // Next plain key with rawFlags == 0 releases the remaining stranded Left ⇧ (56) too,
        // so subsequent mouse clicks carry zero held modifiers.
        sink.events.removeAll()
        injector.inject(kind: 5, canvasX: 0, canvasY: 0, a: 0, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 6, canvasX: 0, canvasY: 0, a: 0, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 2, canvasX: 100, canvasY: 100, a: 1, b: 0, scope: displayScope, mappingScale: 2)
        injector.inject(kind: 3, canvasX: 100, canvasY: 100, a: 1, b: 0, scope: displayScope, mappingScale: 2)
        #expect(injector.keysDown.isEmpty)
        #expect(sink.events == [
            .key(code: 56, down: false, repeated: false, rawFlags: 0, held: []),
            .key(code: 0, down: true, repeated: false, rawFlags: 0, held: [0]),
            .key(code: 0, down: false, repeated: false, rawFlags: 0, held: []),
            .mouse(type: .leftMouseDown, point: CGPoint(x: 150, y: 100), button: .left, clickState: 1, held: []),
            .mouse(type: .leftMouseUp, point: CGPoint(x: 150, y: 100), button: .left, clickState: 1, held: []),
        ])
    }

    @Test func untrustedSinkDropsInjectionAndClearsStateOnRelease() {
        let sink = FakeSink()
        sink.isTrusted = false
        let injector = HostInputInjector(sink: sink)

        injector.inject(kind: 2, canvasX: 10, canvasY: 10, a: 1, b: 0, scope: displayScope, mappingScale: 1)
        injector.injectText("hello")
        injector.placePointer(at: CGPoint(x: 5, y: 5))
        #expect(sink.events.isEmpty)

        // Hold while trusted, then lose trust before disconnect: clears state without posting.
        sink.isTrusted = true
        injector.inject(kind: 5, canvasX: 12, canvasY: 0, a: 0, b: 0, scope: displayScope, mappingScale: 1)
        sink.events.removeAll()
        sink.isTrusted = false
        let res = injector.releaseHeldInput()
        #expect(res.keys == 0 && !res.mouse)
        #expect(!injector.hasHeldInput)
        #expect(sink.events.isEmpty)
    }

    @Test func textSegmentsSplitsNewlinesTabsAndNeverSplitsSurrogatePairs() {
        let segments = HostInputInjector.textSegments(for: "ab\tcd\r\nef\ng")
        #expect(segments == [
            .unicode(Array("ab".utf16)),
            .keyPress(48),
            .unicode(Array("cd".utf16)),
            .keyPress(36),
            .unicode(Array("ef".utf16)),
            .keyPress(36),
            .unicode(Array("g".utf16)),
        ])

        // 19 ASCII units + 1 emoji (2 UTF-16 surrogate units) = 21 UTF-16 units:
        // chunk 1 must stop at 19 so the surrogate pair stays intact in chunk 2.
        let text = String(repeating: "a", count: 19) + "🚀"
        let chunks = HostInputInjector.textSegments(for: text, maxUTF16Units: 20)
        #expect(chunks.count == 2)
        if case let .unicode(first) = chunks[0], case let .unicode(second) = chunks[1] {
            #expect(first.count == 19)
            #expect(second == Array("🚀".utf16))
        } else {
            Issue.record("expected two unicode chunks")
        }
    }

    @Test func auditKeyRedactsPlainTypingAndLogsShortcuts() {
        #expect(HostInputInjector.auditKey(code: 0, flags: 0) == "(typing: key not recorded)")
        #expect(HostInputInjector.auditKey(code: 0, flags: Int(CGEventFlags.maskShift.rawValue))
                == "(typing: key not recorded)")
        let cmdV = HostInputInjector.auditKey(code: 9, flags: Int(CGEventFlags.maskCommand.rawValue))
        #expect(cmdV.hasPrefix("key 9 flags "))
    }

    @Test func makeKeyEventPopulatesNXDeviceMasksAndPreservesIntrinsicAndBaseFlags() throws {
        let cgSink = CGEventInputSink()
        let src = CGEventSource(stateID: .privateState)
        let expectedBase = try #require(CGEvent(keyboardEventSource: src, virtualKey: 0, keyDown: true))
            .flags.rawValue & ~KeyModifiers.clearedCGEventModifierBits

        // 1. Symbolic hotkey Ctrl+Left (123) with synthetic Control flag (no modifier in heldKeyCodes):
        //    must populate NX_DEVICELCTLKEYMASK alongside .maskControl and preserve NumericPad + SecondaryFn + base.
        let synthCtrlLeft = try #require(cgSink.makeKeyEvent(
            code: 123,
            keyDown: true,
            repeated: false,
            rawFlags: UInt32(CGEventFlags.maskControl.rawValue),
            heldKeyCodes: [123]
        ))
        #expect(synthCtrlLeft.type == .keyDown)
        #expect(synthCtrlLeft.flags.contains([.maskControl, .maskNumericPad, .maskSecondaryFn]))
        #expect(synthCtrlLeft.flags.rawValue & UInt64(NX_DEVICELCTLKEYMASK) == UInt64(NX_DEVICELCTLKEYMASK))
        #expect(synthCtrlLeft.flags.rawValue & UInt64(NX_DEVICERCTLKEYMASK) == 0)
        #expect(synthCtrlLeft.flags.rawValue & ~KeyModifiers.clearedCGEventModifierBits == expectedBase)

        // 2. Ctrl+Right (124) while Right Control (62) is held + autorepeat:
        //    stamps NX_DEVICERCTLKEYMASK (0x2000), .keyboardEventAutorepeat == 1, and intrinsic arrow flags.
        let rightCtrlRight = try #require(cgSink.makeKeyEvent(
            code: 124,
            keyDown: true,
            repeated: true,
            rawFlags: UInt32(CGEventFlags.maskControl.rawValue),
            heldKeyCodes: [62, 124]
        ))
        #expect(rightCtrlRight.getIntegerValueField(.keyboardEventAutorepeat) == 1)
        #expect(rightCtrlRight.flags.contains([.maskControl, .maskNumericPad, .maskSecondaryFn]))
        #expect(rightCtrlRight.flags.rawValue & UInt64(NX_DEVICERCTLKEYMASK) == UInt64(NX_DEVICERCTLKEYMASK))
        #expect(rightCtrlRight.flags.rawValue & UInt64(NX_DEVICELCTLKEYMASK) == 0)

        // 3. F20 (90), Help/Insert (114), and JIS keypad comma (95) carry exact intrinsic flags even with rawFlags == 0.
        let f20 = try #require(cgSink.makeKeyEvent(code: 90, keyDown: true, repeated: false, rawFlags: 0, heldKeyCodes: [90]))
        #expect(f20.flags.contains(.maskSecondaryFn))
        #expect(!f20.flags.contains(.maskNumericPad))

        let helpKey = try #require(cgSink.makeKeyEvent(code: 114, keyDown: true, repeated: false, rawFlags: 0, heldKeyCodes: [114]))
        #expect(helpKey.flags.contains([.maskHelp, .maskSecondaryFn]))

        let jisComma = try #require(cgSink.makeKeyEvent(code: 95, keyDown: true, repeated: false, rawFlags: 0, heldKeyCodes: [95]))
        #expect(jisComma.flags.contains(.maskNumericPad))

        // 4. Momentary modifier press & release (Left Command 55, Fn 63) produce .flagsChanged and never latch on key-up.
        let cmdDown = try #require(cgSink.makeKeyEvent(code: 55, keyDown: true, repeated: false, rawFlags: 0, heldKeyCodes: [55]))
        #expect(cmdDown.type == .flagsChanged)
        #expect(cmdDown.flags.contains(.maskCommand))
        #expect(cmdDown.flags.rawValue & UInt64(NX_DEVICELCMDKEYMASK) == UInt64(NX_DEVICELCMDKEYMASK))

        let cmdUpStaleFlags = try #require(cgSink.makeKeyEvent(
            code: 55,
            keyDown: false,
            repeated: false,
            rawFlags: UInt32(CGEventFlags.maskCommand.rawValue),
            heldKeyCodes: []
        ))
        #expect(cmdUpStaleFlags.type == .flagsChanged)
        #expect(cmdUpStaleFlags.flags.rawValue & KeyModifiers.clearedCGEventModifierBits == 0)

        let fnUp = try #require(cgSink.makeKeyEvent(
            code: 63,
            keyDown: false,
            repeated: false,
            rawFlags: UInt32(CGEventFlags.maskSecondaryFn.rawValue),
            heldKeyCodes: []
        ))
        #expect(fnUp.type == .flagsChanged)
        #expect(!fnUp.flags.contains(.maskSecondaryFn))

        // 5. Unicode chunk event strips all modifier bits while preserving base flags and UTF-16 payload.
        let sample = Array("Hi".utf16)
        let uni = try #require(cgSink.makeUnicodeEvent(sample, keyDown: true))
        #expect(uni.flags.rawValue & KeyModifiers.clearedCGEventModifierBits == 0)
        #expect(uni.flags.rawValue & ~KeyModifiers.clearedCGEventModifierBits == expectedBase)
        var actualLen = 0
        var buf = [UniChar](repeating: 0, count: 4)
        uni.keyboardGetUnicodeString(maxStringLength: buf.count, actualStringLength: &actualLen, unicodeString: &buf)
        #expect(Array(buf.prefix(actualLen)) == sample)
    }

    @Test func releaseHeldInputLiftsNonModifiersBeforeModifiersDeterministically() {
        let sink = FakeSink()
        let injector = HostInputInjector(sink: sink)

        // Hold Left Control (59), Left Command (55), Left Arrow (123), and V (9).
        injector.inject(kind: 5, canvasX: 59, canvasY: 0, a: Int(KeyModifiers.control), b: 0,
                        scope: displayScope, mappingScale: 1)
        injector.inject(kind: 5, canvasX: 55, canvasY: 0, a: Int(KeyModifiers.control | KeyModifiers.command), b: 0,
                        scope: displayScope, mappingScale: 1)
        injector.inject(kind: 5, canvasX: 123, canvasY: 0, a: Int(KeyModifiers.control | KeyModifiers.command), b: 0,
                        scope: displayScope, mappingScale: 1)
        injector.inject(kind: 5, canvasX: 9, canvasY: 0, a: Int(KeyModifiers.control | KeyModifiers.command), b: 0,
                        scope: displayScope, mappingScale: 1)
        sink.events.removeAll()

        let released = injector.releaseHeldInput()
        #expect(released == (keys: 4, mouse: false))
        #expect(sink.events == [
            .keyRelease(9),
            .keyRelease(123),
            .keyRelease(55),
            .keyRelease(59),
        ])
    }
}
