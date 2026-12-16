#if os(macOS)
import AppKit
import CoreGraphics
import Foundation
@testable import GlassActCore
@testable import GlassActSession
import GlassActSync
import GlassActTransport
import GlassActWire
import Testing

@Suite("MacCanvasModifierTests", .serialized)
struct MacCanvasModifierTests {
    static let command: UInt = 1 << 20
    static let shift: UInt = 1 << 17
    static let lCmd: UInt = command | 0x0008
    static let lShift: UInt = shift | 0x0002

    private final class PipeEndpoint: GlassActTransport, ViewerSessionTransport, @unchecked Sendable {
        let maxDatagramSize = 1200
        private let lock = NSLock()
        weak var peer: PipeEndpoint?

        private var _onControl: (Data) -> Void = { _ in }
        private var _onDatagram: (Data) -> Void = { _ in }
        private var _onVideo: (Data) -> Void = { _ in }
        private var _onVideoReset: () -> Void = {}
        private var _onState: (TransportState) -> Void = { _ in }
        private var started = false
        private var cancelled = false

        var onControl: (Data) -> Void {
            get { lock.withLock { _onControl } }
            set { lock.withLock { _onControl = newValue } }
        }
        var onDatagram: (Data) -> Void {
            get { lock.withLock { _onDatagram } }
            set { lock.withLock { _onDatagram = newValue } }
        }
        var onVideo: (Data) -> Void {
            get { lock.withLock { _onVideo } }
            set { lock.withLock { _onVideo = newValue } }
        }
        var onVideoReset: () -> Void {
            get { lock.withLock { _onVideoReset } }
            set { lock.withLock { _onVideoReset = newValue } }
        }
        var onState: (TransportState) -> Void {
            get { lock.withLock { _onState } }
            set { lock.withLock { _onState = newValue } }
        }
        var peerCertificate: QUICTransport.PeerCertificate? { nil }
        var videoBacklogBytes: Int { 0 }

        func start() {
            let cb: ((TransportState) -> Void)? = lock.withLock {
                guard !started, !cancelled else { return nil }
                started = true
                return _onState
            }
            cb?(.ready)
        }

        func cancel() {
            let cb: ((TransportState) -> Void)? = lock.withLock {
                guard !cancelled else { return nil }
                cancelled = true
                return _onState
            }
            cb?(.cancelled)
        }

        func close(after last: Data, grace: TimeInterval) {
            peer?.onControl(last)
            cancel()
        }

        func sendControl(_ data: Data) { peer?.onControl(data) }
        func sendDatagram(_ data: Data) { peer?.onDatagram(data) }
        func sendDatagrams(_ batch: [Data]) {
            guard let peer else { return }
            for d in batch { peer.onDatagram(d) }
        }
        func sendVideo(_ data: Data) { peer?.onVideo(data) }
    }

    private struct RecordedInput: Equatable, Sendable {
        var kind: Int
        var x: Int
        var a: Int
    }

    @MainActor
    private static func waitUntil(_ seconds: Double, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }

    @MainActor
    private static func waitUntilMain(_ seconds: Double, _ condition: @MainActor () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }

    private static func makeFlagsEvent(keyCode: UInt16, rawFlags: UInt, timestamp: TimeInterval) throws -> NSEvent {
        try #require(NSEvent.keyEvent(
            with: .flagsChanged,
            location: .zero,
            modifierFlags: NSEvent.ModifierFlags(rawValue: rawFlags),
            timestamp: timestamp,
            windowNumber: 0,
            context: nil,
            characters: "",
            charactersIgnoringModifiers: "",
            isARepeat: false,
            keyCode: keyCode
        ))
    }

    private static func makeKeyEvent(
        type: NSEvent.EventType,
        keyCode: UInt16,
        chars: String = "v",
        rawFlags: UInt,
        timestamp: TimeInterval
    ) throws -> NSEvent {
        try #require(NSEvent.keyEvent(
            with: type,
            location: .zero,
            modifierFlags: NSEvent.ModifierFlags(rawValue: rawFlags),
            timestamp: timestamp,
            windowNumber: 0,
            context: nil,
            characters: chars,
            charactersIgnoringModifiers: chars,
            isARepeat: false,
            keyCode: keyCode
        ))
    }

    @Test("reverse async reordering after SystemShortcutTap keyUp suppresses stale AppKit flagsChanged(⌘ down)")
    @MainActor
    func reverseAsyncReorderingAfterSystemShortcutDoesNotRepressCommand() async throws {
        let hostPipe = PipeEndpoint()
        let viewerPipe = PipeEndpoint()
        hostPipe.peer = viewerPipe
        viewerPipe.peer = hostPipe

        let hostQueue = DispatchQueue(label: "test.maccanvas.mod.host")
        let host = HostEngine(width: 128, height: 64, transport: hostPipe)
        let received = Mutex<[RecordedInput]>([])
        host.onInput = { kind, x, _, a, _ in
            received.withLock { $0.append(RecordedInput(kind: kind, x: x, a: a)) }
        }
        hostPipe.onControl = { data in
            hostQueue.async { host.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }

        let controller = ViewerController(transport: viewerPipe, video: false, deviceName: "ModTest")
        controller.start()
        hostQueue.async { host.start(nowUS: MonotonicClock.nowUS) }
        let ready = await Self.waitUntil(2.0) { hostQueue.sync { host.state == .running } }
        #expect(ready)

        let liveFlags = Mutex<UInt>(0)
        let clock = Mutex<TimeInterval>(100.0)
        let grid = TileGrid(width: 128, height: 64)
        let view = GlassActCanvasView(controller: controller, grid: grid, isInputEnabled: true)
        view.liveHIDModifierFlags = { liveFlags.withLock { $0 } }
        view.currentUptime = { clock.withLock { $0 } }
        view.modifierWatchdogInterval = .seconds(10) // disable timer ticks during deterministic ordering steps

        // 1. Simulate T_down + T_up draining on DispatchQueue.main.async at t = 100.018
        //    BEFORE AppKit dequeues the preceding A_down (timestamp = 100.000).
        let cmdForwarded = Int(Int32(bitPattern: KeyModifiers.forwarded(Self.command)))
        for e in SystemShortcuts.reconcileModifiers(modifierFlags: Self.lCmd, heldKeys: controller.held.keys) {
            controller.sendInput(kind: e.kind, x: e.x, y: e.y, a: e.a, b: e.b)
        }
        controller.sendInput(kind: 5, x: 0x31, y: 0, a: cmdForwarded, b: 0) // Space down
        controller.sendInput(kind: 6, x: 0x31, y: 0, a: 0, b: 0)            // Space up
        clock.withLock { $0 = 100.018 }
        liveFlags.withLock { $0 = 0 } // User already lifted ⌘ physically
        controller.releaseStaleLiveModifiers(modifierFlags: 0, atUptime: 100.018)
        #expect(controller.held.keys.isEmpty)
        #expect(!view.isModifierWatchdogArmed)

        // 2. AppKit now delivers the delayed A_down (timestamp = 100.000 <= 100.018) with stale lCmd snapshot.
        let staleCmdDown = try Self.makeFlagsEvent(keyCode: 55, rawFlags: Self.lCmd, timestamp: 100.000)
        view.flagsChanged(with: staleCmdDown)
        #expect(controller.held.keys.isEmpty)
        #expect(!view.isModifierWatchdogArmed)

        // 3. A fast normal queued [A_down (100.030), ⌘V (100.035), A_up (100.040)] burst AFTER 100.018
        //    still forwards ⌘ down, V down/up, and ⌘ up intact even when live HID flags are already 0 at dequeue.
        let win = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 64, height: 32),
                           styleMask: [.borderless], backing: .buffered, defer: false)
        win.isReleasedWhenClosed = false
        win.contentView = view
        _ = win.makeFirstResponder(view)

        view.flagsChanged(with: try Self.makeFlagsEvent(keyCode: 55, rawFlags: Self.lCmd, timestamp: 100.030))
        #expect(controller.held.keys == [55])
        let cmdV = try Self.makeKeyEvent(type: .keyDown, keyCode: 9, rawFlags: Self.lCmd, timestamp: 100.035)
        #expect(view.performKeyEquivalent(with: cmdV))
        view.flagsChanged(with: try Self.makeFlagsEvent(keyCode: 55, rawFlags: 0, timestamp: 100.040))
        #expect(controller.held.keys.isEmpty)
        #expect(!view.isModifierWatchdogArmed)

        let delivered = await Self.waitUntil(2.0) {
            received.withLock { $0.count == 8 }
        }
        #expect(delivered)
        #expect(received.withLock { $0 } == [
            // Shortcut: ⌘ down, Space down, Space up, ⌘ up (and NO ghost re-press from staleCmdDown!)
            RecordedInput(kind: 5, x: 55, a: cmdForwarded),
            RecordedInput(kind: 5, x: 0x31, a: cmdForwarded),
            RecordedInput(kind: 6, x: 0x31, a: 0),
            RecordedInput(kind: 6, x: 55, a: 0),
            // Fast queued ⌘V chord: ⌘ down, V down, V up, ⌘ up
            RecordedInput(kind: 5, x: 55, a: cmdForwarded),
            RecordedInput(kind: 5, x: 9, a: cmdForwarded),
            RecordedInput(kind: 6, x: 9, a: cmdForwarded),
            RecordedInput(kind: 6, x: 55, a: 0),
        ])

        win.contentView = nil
        controller.stop()
        controller.waitUntilClosed(timeout: 2.0)
    }

    @Test("armed-only modifier watchdog heals swallowed flagsChanged(⌘ up) and disarms to zero idle timers")
    @MainActor
    func armedOnlyModifierWatchdogHealsSwallowedReleaseAndStaysIdleOtherwise() async throws {
        let hostPipe = PipeEndpoint()
        let viewerPipe = PipeEndpoint()
        hostPipe.peer = viewerPipe
        viewerPipe.peer = hostPipe

        let hostQueue = DispatchQueue(label: "test.maccanvas.watchdog.host")
        let host = HostEngine(width: 128, height: 64, transport: hostPipe)
        let received = Mutex<[RecordedInput]>([])
        host.onInput = { kind, x, _, a, _ in
            received.withLock { $0.append(RecordedInput(kind: kind, x: x, a: a)) }
        }
        hostPipe.onControl = { data in
            hostQueue.async { host.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }

        let controller = ViewerController(transport: viewerPipe, video: false, deviceName: "WatchdogTest")
        controller.start()
        hostQueue.async { host.start(nowUS: MonotonicClock.nowUS) }
        let ready = await Self.waitUntil(2.0) { hostQueue.sync { host.state == .running } }
        #expect(ready)

        let liveFlags = Mutex<UInt>(0)
        let view = GlassActCanvasView(controller: controller, grid: TileGrid(width: 128, height: 64), isInputEnabled: true)
        view.liveHIDModifierFlags = { liveFlags.withLock { $0 } }
        view.modifierWatchdogInterval = .milliseconds(15)

        // Idle: zero timers armed (INV-10).
        #expect(!view.isModifierWatchdogArmed)

        // Non-chord keys (Space 49, Caps Lock 57, Fn 63) never arm the modifier watchdog.
        view.keyDown(with: try Self.makeKeyEvent(type: .keyDown, keyCode: 49, chars: " ", rawFlags: 0, timestamp: 10.0))
        #expect(!view.isModifierWatchdogArmed)
        view.keyUp(with: try Self.makeKeyEvent(type: .keyUp, keyCode: 49, chars: " ", rawFlags: 0, timestamp: 10.01))
        #expect(!view.isModifierWatchdogArmed)

        // Pressing Left ⌘ (55) arms the watchdog while held.
        liveFlags.withLock { $0 = Self.lCmd }
        view.flagsChanged(with: try Self.makeFlagsEvent(keyCode: 55, rawFlags: Self.lCmd, timestamp: 11.0))
        #expect(controller.held.keys == [55])
        #expect(view.isModifierWatchdogArmed)

        // While ⌘ remains physically held, watchdog ticks emit no spurious releases.
        try? await Task.sleep(for: .milliseconds(45))
        #expect(controller.held.keys == [55])
        #expect(view.isModifierWatchdogArmed)

        // Non-activating overlay (Spotlight / canceled local ⌘Tab) swallows flagsChanged(⌘ up):
        // live HID state drops to 0 without any NSEvent reaching GlassActCanvasView.
        liveFlags.withLock { $0 = 0 }
        let healed = await Self.waitUntilMain(1.0) {
            controller.held.keys.isEmpty && !view.isModifierWatchdogArmed
        }
        #expect(healed)

        let sawReleaseOnHost = await Self.waitUntil(2.0) {
            received.withLock { $0.contains(RecordedInput(kind: 6, x: 55, a: 0)) }
        }
        #expect(sawReleaseOnHost)

        controller.stop()
        controller.waitUntilClosed(timeout: 2.0)
    }

    @Test("fullscreen, miniaturize, resignKey, and activeSpaceDidChange notifications release held modifiers")
    @MainActor
    func windowAndWorkspaceTransitionsReleaseHeldModifiers() async throws {
        let hostPipe = PipeEndpoint()
        let viewerPipe = PipeEndpoint()
        hostPipe.peer = viewerPipe
        viewerPipe.peer = hostPipe

        let hostQueue = DispatchQueue(label: "test.maccanvas.lifecycle.host")
        let host = HostEngine(width: 128, height: 64, transport: hostPipe)
        let releases = Mutex<Int>(0)
        host.onInput = { kind, x, _, _, _ in
            if kind == 6, x == 55 { releases.withLock { $0 += 1 } }
        }
        hostPipe.onControl = { data in
            hostQueue.async { host.handleControl(data, nowUS: MonotonicClock.nowUS) }
        }

        let controller = ViewerController(transport: viewerPipe, video: false, deviceName: "LifecycleTest")
        controller.start()
        hostQueue.async { host.start(nowUS: MonotonicClock.nowUS) }
        let ready = await Self.waitUntil(2.0) { hostQueue.sync { host.state == .running } }
        #expect(ready)

        let view = GlassActCanvasView(controller: controller, grid: TileGrid(width: 128, height: 64), isInputEnabled: true)
        view.liveHIDModifierFlags = { Self.lCmd }
        view.modifierWatchdogInterval = .seconds(10)

        let win = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 64, height: 32),
                           styleMask: [.titled, .miniaturizable, .resizable], backing: .buffered, defer: false)
        win.isReleasedWhenClosed = false
        win.contentView = view

        var ts: TimeInterval = 200.0
        for (center, name, obj) in [
            (NotificationCenter.default, NSWindow.willEnterFullScreenNotification, win as Any?),
            (NotificationCenter.default, NSWindow.willExitFullScreenNotification, win as Any?),
            (NotificationCenter.default, NSWindow.willMiniaturizeNotification, win as Any?),
            (NotificationCenter.default, NSWindow.didResignKeyNotification, win as Any?),
            (NSWorkspace.shared.notificationCenter, NSWorkspace.activeSpaceDidChangeNotification, nil),
        ] {
            ts += 1.0
            view.flagsChanged(with: try Self.makeFlagsEvent(keyCode: 55, rawFlags: Self.lCmd, timestamp: ts))
            #expect(controller.held.keys == [55])
            #expect(view.isModifierWatchdogArmed)

            center.post(name: name, object: obj)
            let cleared = await Self.waitUntilMain(1.0) {
                controller.held.keys.isEmpty && !view.isModifierWatchdogArmed
            }
            #expect(cleared, "Notification \(name.rawValue) did not release held ⌘")
        }

        // Removing the canvas view from its window while ⌘ is held also releases ⌘ and disarms the watchdog.
        ts += 1.0
        view.flagsChanged(with: try Self.makeFlagsEvent(keyCode: 55, rawFlags: Self.lCmd, timestamp: ts))
        #expect(controller.held.keys == [55])
        win.contentView = nil
        #expect(controller.held.keys.isEmpty)
        #expect(!view.isModifierWatchdogArmed)

        let allSixReleased = await Self.waitUntil(2.0) {
            releases.withLock { $0 == 6 }
        }
        #expect(allSixReleased)

        controller.stop()
        controller.waitUntilClosed(timeout: 2.0)
    }
}
#endif
