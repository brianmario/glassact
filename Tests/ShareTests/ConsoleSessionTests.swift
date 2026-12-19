import CoreGraphics
import Foundation
import GlassActCore
@testable import GlassActShare
import IOKit.hidsystem
import Testing

/// `ConsoleSession.lockScreen`: deterministic state-machine verification of immediate lock,
/// notification vs poll resolution, 1 s ⌃⌘Q fallback, missing-symbol fallback, and 3 s timeout.
@Suite @MainActor struct ConsoleSessionTests {
    @MainActor private final class Harness {
        var locked = false
        var immediateCalls = 0
        var shortcutCalls = 0
        var observerCancelled = 0
        var statuses: [String] = []
        var results: [Bool] = []
        var fireNotification: (@MainActor () -> Void)?
        var scheduled: [(delay: TimeInterval, block: @MainActor () -> Void)] = []

        func runScheduled(upTo tickIndex: Int) {
            for i in 0...tickIndex where i < scheduled.count {
                scheduled[i].block()
            }
        }
    }

    @Test func returnsImmediatelyWhenAlreadyLocked() {
        let h = Harness()
        h.locked = true
        ConsoleSession.lockScreen(
            isLocked: { h.locked },
            invokeImmediateLock: { h.immediateCalls += 1 },
            postShortcut: { h.shortcutCalls += 1 },
            observeLockNotification: { handler in
                h.fireNotification = handler
                return { h.observerCancelled += 1 }
            },
            schedule: { delay, block in h.scheduled.append((delay, block)) },
            onStatus: { h.statuses.append($0) },
            then: { h.results.append($0) }
        )

        #expect(h.results == [true])
        #expect(h.immediateCalls == 0)
        #expect(h.shortcutCalls == 0)
        #expect(h.fireNotification == nil)
        #expect(h.scheduled.isEmpty)
    }

    @Test func notificationResolvesOnceAndSuppressesFallback() {
        let h = Harness()
        ConsoleSession.lockScreen(
            isLocked: { h.locked },
            invokeImmediateLock: { h.immediateCalls += 1 },
            postShortcut: { h.shortcutCalls += 1 },
            observeLockNotification: { handler in
                h.fireNotification = handler
                return { h.observerCancelled += 1 }
            },
            schedule: { delay, block in h.scheduled.append((delay, block)) },
            onStatus: { h.statuses.append($0) },
            then: { h.results.append($0) }
        )

        #expect(h.immediateCalls == 1)
        #expect(h.shortcutCalls == 0)
        #expect(h.scheduled.count == 12)

        h.fireNotification?()
        #expect(h.results == [true])
        #expect(h.observerCancelled == 1)

        // Running all scheduled ticks after resolution must not post ⌃⌘Q or answer again.
        h.runScheduled(upTo: 11)
        #expect(h.results == [true])
        #expect(h.shortcutCalls == 0)
        #expect(h.observerCancelled == 1)
    }

    @Test func missingImmediateSymbolPostsShortcutImmediately() {
        let h = Harness()
        ConsoleSession.lockScreen(
            isLocked: { h.locked },
            invokeImmediateLock: nil,
            postShortcut: { h.shortcutCalls += 1 },
            observeLockNotification: { handler in
                h.fireNotification = handler
                return { h.observerCancelled += 1 }
            },
            schedule: { delay, block in h.scheduled.append((delay, block)) },
            onStatus: { h.statuses.append($0) },
            then: { h.results.append($0) }
        )

        #expect(h.shortcutCalls == 1)
        #expect(h.statuses.count == 1)

        // Tick 1: still unlocked; tick 2: system reports locked.
        h.scheduled[0].block()
        #expect(h.results.isEmpty)
        h.locked = true
        h.scheduled[1].block()
        #expect(h.results == [true])
        #expect(h.observerCancelled == 1)
    }

    @Test func fallsBackToShortcutAtOneSecondWhenImmediateDoesNotLock() {
        let h = Harness()
        ConsoleSession.lockScreen(
            isLocked: { h.locked },
            invokeImmediateLock: { h.immediateCalls += 1 },
            postShortcut: { h.shortcutCalls += 1 },
            observeLockNotification: { handler in
                h.fireNotification = handler
                return { h.observerCancelled += 1 }
            },
            schedule: { delay, block in h.scheduled.append((delay, block)) },
            onStatus: { h.statuses.append($0) },
            then: { h.results.append($0) }
        )

        // Ticks 1..3 (0.25s, 0.50s, 0.75s): no fallback yet.
        h.runScheduled(upTo: 2)
        #expect(h.shortcutCalls == 0)
        #expect(h.results.isEmpty)

        // Tick 4 (1.0s): posts fallback shortcut.
        h.scheduled[3].block()
        #expect(h.shortcutCalls == 1)
        #expect(h.statuses.count == 1)
        #expect(h.results.isEmpty)

        // Tick 5 (1.25s): locked after shortcut.
        h.locked = true
        h.scheduled[4].block()
        #expect(h.results == [true])
        #expect(h.observerCancelled == 1)
    }

    @Test func timesOutAfterThreeSeconds() {
        let h = Harness()
        ConsoleSession.lockScreen(
            isLocked: { h.locked },
            invokeImmediateLock: { h.immediateCalls += 1 },
            postShortcut: { h.shortcutCalls += 1 },
            observeLockNotification: { handler in
                h.fireNotification = handler
                return { h.observerCancelled += 1 }
            },
            schedule: { delay, block in h.scheduled.append((delay, block)) },
            onStatus: { h.statuses.append($0) },
            then: { h.results.append($0) }
        )

        h.runScheduled(upTo: 10)
        #expect(h.shortcutCalls == 1)
        #expect(h.results.isEmpty)

        // Tick 12 (3.0s): fails cleanly and removes observer.
        h.scheduled[11].block()
        #expect(h.results == [false])
        #expect(h.observerCancelled == 1)
    }

    @Test func lockScreenShortcutBuildsIsolatedSixEventChordWithDeviceMasks() throws {
        let events = ConsoleSession.makeLockScreenShortcutEvents()
        #expect(events.count == 6)
        guard events.count == 6 else { return }

        let ctrlMask = UInt64(NX_CONTROLMASK | NX_DEVICELCTLKEYMASK)
        let ctrlCmdMask = UInt64(NX_CONTROLMASK | NX_COMMANDMASK | NX_DEVICELCTLKEYMASK | NX_DEVICELCMDKEYMASK)

        let expected: [(type: CGEventType, code: Int64, modBits: UInt64)] = [
            (.flagsChanged, 59, ctrlMask),
            (.flagsChanged, 55, ctrlCmdMask),
            (.keyDown, 12, ctrlCmdMask),
            (.keyUp, 12, ctrlCmdMask),
            (.flagsChanged, 55, ctrlMask),
            (.flagsChanged, 59, 0),
        ]

        for (ev, exp) in zip(events, expected) {
            #expect(ev.type == exp.type)
            #expect(ev.getIntegerValueField(.keyboardEventKeycode) == exp.code)
            #expect(ev.flags.rawValue & KeyModifiers.clearedCGEventModifierBits == exp.modBits)
        }
    }
}
