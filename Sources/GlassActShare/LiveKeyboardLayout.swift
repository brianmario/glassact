// The Mac's current keyboard layout, for `LayoutKeyTable` (§3.8): read on the
// main thread and handed to the input injector on its own queue.
//
// The Text Input Sources calls must run on the main thread, and the injector
// runs on the engine's serial queue (which the main thread sometimes waits on),
// so the injector never asks the system itself: it reads the table last built
// here. The table is built once at start and rebuilt on the system's notice
// that the selected input source changed
// (`kTISNotifySelectedKeyboardInputSourceChanged`). Until the first read is done
// there is no table, and keys that carry a character post by position.
//
// Quiet: nothing here logs or prints.

import Carbon.HIToolbox
import Foundation

public final class LiveKeyboardLayout: @unchecked Sendable {
    public static let shared = LiveKeyboardLayout()

    private let lock = NSLock()
    private var current: LayoutKeyTable?
    private var started = false
    private let cache = LayoutKeyResolverCache()
    private var observer: (any NSObjectProtocol)?

    public init() {}

    /// Any thread. The table for the layout last read, or nil before the first
    /// read (or when the current layout has no usable `uchr` data).
    public func table() -> LayoutKeyTable? {
        lock.lock(); defer { lock.unlock() }
        return current
    }

    /// Main thread. Reads the current layout and starts listening for input
    /// source changes. Once only; later calls do nothing.
    public func start() {
        lock.lock()
        let first = !started
        started = true
        lock.unlock()
        guard first else { return }
        refresh()
        observer = DistributedNotificationCenter.default().addObserver(
            forName: Notification.Name(kTISNotifySelectedKeyboardInputSourceChanged as String),
            object: nil, queue: .main
        ) { [weak self] _ in
            self?.refresh()
        }
    }

    /// Main thread. Rebuilds the table for the current layout.
    public func refresh() {
        let table = LayoutKeyTable.currentLayout().flatMap { cache.table(sourceID: $0.id, layoutData: $0.data) }
        lock.lock(); current = table; lock.unlock()
    }
}
