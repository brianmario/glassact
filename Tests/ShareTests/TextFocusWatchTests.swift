import CoreGraphics
import Foundation
@testable import GlassActShare
import GlassActTransport
import GlassActWire
import Testing

/// `TextFocusWatch`: display-bounds clipping, off-display caret suppression,
/// and gate-state delivery/deduplication over `HostSessionTransport`.
@Suite struct TextFocusWatchTests {
    private final class Box<T>: @unchecked Sendable {
        private let lock = NSLock()
        private var _value: T
        init(_ value: T) { _value = value }
        var value: T {
            get { lock.withLock { _value } }
            set { lock.withLock { _value = newValue } }
        }
    }

    @Test func clipToDisplayClipsFieldAndSuppressesOffDisplayCaret() {
        let display = CGRect(x: 0, y: 0, width: 1440, height: 900)

        // Inside display: preserved cleanly.
        let inside = TextFocusWatch.clipToDisplay(
            field: CGRect(x: 100, y: 200, width: 300, height: 40),
            caret: CGRect(x: 120, y: 205, width: 2, height: 20),
            displayBounds: display
        )
        #expect(inside.hasText)
        #expect(inside.fieldX == 100 && inside.fieldY == 200 && inside.fieldW == 300 && inside.fieldH == 40)
        #expect(inside.caretX == 120 && inside.caretY == 205 && inside.caretW == 2 && inside.caretH == 20)

        // Straddling field gets clipped to the display edge while in-bounds caret stays valid.
        let straddling = TextFocusWatch.clipToDisplay(
            field: CGRect(x: 1300, y: 100, width: 400, height: 30),
            caret: CGRect(x: 1350, y: 105, width: 0, height: 20),
            displayBounds: display
        )
        #expect(straddling.hasText)
        #expect(straddling.fieldX == 1300 && straddling.fieldW == 140)
        #expect(straddling.caretX == 1350 && straddling.caretW == 1) // min caret width 1

        // Caret wholly on an unshared neighbouring display -> suppress completely to .none!
        let offDisplayCaret = TextFocusWatch.clipToDisplay(
            field: CGRect(x: 1300, y: 100, width: 400, height: 30),
            caret: CGRect(x: 1500, y: 105, width: 2, height: 20),
            displayBounds: display
        )
        #expect(offDisplayCaret == .none)

        // Zero-size display fails closed.
        let zeroDisplay = TextFocusWatch.clipToDisplay(
            field: CGRect(x: 10, y: 10, width: 100, height: 20),
            caret: nil,
            displayBounds: .zero
        )
        #expect(zeroDisplay == .none)
    }

    @Test func gateTransitionsDeduplicateSuppressionAndDeliverGenerations() {
        let link = InProcLink(faults: .none)
        let transport: any HostSessionTransport = link.a
        let bounds = CGRect(x: 0, y: 0, width: 1920, height: 1080)
        let sampleFocus = WireTextFocus(
            hasText: true, fieldX: 10, fieldY: 20, fieldW: 200, fieldH: 30,
            caretX: 15, caretY: 22, caretW: 2, caretH: 18
        )

        let gateBox = Box<TextFocusWatch.Gate>(.inactive)
        let readerCalls = Box(0)
        let delivered = Box<[(ObjectIdentifier, UInt64?, WireTextFocus)]>([])

        let watch = TextFocusWatch(
            queryGate: { reply in reply(gateBox.value) },
            deliver: { t, gen, focus in
                delivered.value.append((ObjectIdentifier(t), gen, focus))
            },
            focusReader: { _ in
                readerCalls.value += 1
                return sampleFocus
            },
            observeWorkspaceActivation: false
        )

        // Before sessionStarted, refreshGateNow is ignored.
        gateBox.value = .active(transport, bounds, 1)
        watch.refreshGateNow()
        watch.flushForTesting()
        #expect(delivered.value.isEmpty)

        // Start session under .inactive -> no delivery, no AX read.
        gateBox.value = .inactive
        watch.sessionStarted()
        watch.refreshGateNow()
        watch.flushForTesting()
        #expect(delivered.value.isEmpty)
        #expect(readerCalls.value == 0)

        // Transition to .suppressed -> emits .none once, deduplicating repeats on same transport.
        gateBox.value = .suppressed(transport)
        watch.refreshGateNow()
        watch.flushForTesting()
        watch.refreshGateNow()
        watch.flushForTesting()
        #expect(delivered.value.count == 1)
        #expect(delivered.value[0].0 == ObjectIdentifier(transport))
        #expect(delivered.value[0].1 == nil)
        #expect(delivered.value[0].2 == .none)
        #expect(readerCalls.value == 0)

        // Transition to .active -> calls focusReader and delivers tagged with generation 7.
        gateBox.value = .active(transport, bounds, 7)
        watch.refreshGateNow()
        watch.flushForTesting()
        #expect(readerCalls.value == 1)
        #expect(delivered.value.count == 2)
        #expect(delivered.value[1].1 == 7)
        #expect(delivered.value[1].2 == sampleFocus)

        // Transition back to .suppressed -> emits .none once again.
        gateBox.value = .suppressed(transport)
        watch.refreshGateNow()
        watch.flushForTesting()
        #expect(delivered.value.count == 3)
        #expect(delivered.value[2].2 == .none)

        // sessionEnded stops further refreshes.
        watch.sessionEnded()
        gateBox.value = .active(transport, bounds, 8)
        watch.refreshGateNow()
        watch.flushForTesting()
        #expect(delivered.value.count == 3)
    }
}
