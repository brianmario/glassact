import CoreGraphics
import GlassActShare
import Testing

/// `HostInputInjector`: coordinate mapping, pointer clamping, mouse/drag click state,
/// key repeats, held-input disconnect release, surrogate-safe text chunking, and audit redaction.
@Suite struct HostInputInjectorTests {
    private enum Event: Equatable {
        case mouse(type: CGEventType, point: CGPoint, button: CGMouseButton, clickState: Int64)
        case scroll(pixels: Bool, dx: Int32, dy: Int32)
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
        func postMouse(type: CGEventType, at point: CGPoint, button: CGMouseButton, clickState: Int64) {
            events.append(.mouse(type: type, point: point, button: button, clickState: clickState))
        }
        func postScroll(pixels: Bool, deltaX: Int32, deltaY: Int32) {
            events.append(.scroll(pixels: pixels, dx: deltaX, dy: deltaY))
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
                                            button: .right, clickState: 1)))
        #expect(sink.events.contains(.keyRelease(55)))
        #expect(sink.events.contains(.mouse(type: .rightMouseUp, point: CGPoint(x: 123, y: 456),
                                            button: .right, clickState: 0)))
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
}
