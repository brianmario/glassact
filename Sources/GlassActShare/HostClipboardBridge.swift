import AppKit
public import Foundation
import GlassActCore

/// Abstraction over macOS's general pasteboard for `HostClipboardBridge`.
/// Production Hosts use `SystemHostPasteboard`; tests inject a fake pasteboard.
public protocol HostPasteboard: AnyObject {
    var changeCount: Int { get }
    var typeIdentifiers: [String] { get }
    func readString() -> String?
    func writeString(_ string: String)
}

/// Default `HostPasteboard` backed by `NSPasteboard.general`.
public final class SystemHostPasteboard: HostPasteboard {
    public init() {}

    public var changeCount: Int {
        NSPasteboard.general.changeCount
    }

    public var typeIdentifiers: [String] {
        NSPasteboard.general.types?.map(\.rawValue) ?? []
    }

    public func readString() -> String? {
        NSPasteboard.general.string(forType: .string)
    }

    public func writeString(_ string: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(string, forType: .string)
    }
}

/// Bidirectional clipboard synchronization for a macOS Host (main-thread confined).
///
/// Polls the pasteboard on a timer for local copies, filters out concealed /
/// transient password-manager entries (`ClipboardSync.mayShare`), suppresses
/// echoes of inbound viewer writes, and allows callers to resync the change
/// counter on screen unlock so nothing copied while locked leaks to a viewer.
/// Main-thread confined; `@unchecked Sendable` so main-thread timers and
/// host coordinators can hold it cleanly.
public final class HostClipboardBridge: @unchecked Sendable {
    private let pasteboard: any HostPasteboard
    private let pollInterval: TimeInterval
    private var timer: Timer?
    private var lastHash = 0
    private var lastChangeCount = -1
    private var canSend: (() -> Bool)?
    private var onOutbound: ((UInt8, [UInt8]) -> Void)?

    public init(pasteboard: any HostPasteboard = SystemHostPasteboard(), pollInterval: TimeInterval = 0.4) {
        self.pasteboard = pasteboard
        self.pollInterval = pollInterval
    }

    deinit {
        stop()
    }

    /// Starts polling for outbound clipboard changes. Snapshots the current
    /// pasteboard change count so pre-existing clipboard contents are not sent
    /// until the user copies something new.
    public func start(canSend: @escaping () -> Bool,
                      send: @escaping (UInt8, [UInt8]) -> Void) {
        stop()
        lastHash = 0
        lastChangeCount = pasteboard.changeCount
        self.canSend = canSend
        self.onOutbound = send
        timer = Timer.scheduledTimer(withTimeInterval: pollInterval, repeats: true) { [weak self] _ in
            self?.pollOnce()
        }
    }

    /// Stops polling and releases session callbacks.
    public func stop() {
        timer?.invalidate()
        timer = nil
        canSend = nil
        onOutbound = nil
    }

    /// Advances the tracked change counter to the pasteboard's current count
    /// without sending (called on screen unlock so items copied while locked
    /// are never forwarded).
    public func syncChangeCount() {
        lastChangeCount = pasteboard.changeCount
    }

    /// Polls the pasteboard once and emits an outbound clipboard update if a
    /// new, shareable, non-echo UTF-8 string appeared.
    public func pollOnce() {
        guard canSend?() ?? true else { return }
        let count = pasteboard.changeCount
        guard count != lastChangeCount else { return }
        lastChangeCount = count
        // Not a password manager's concealed or one-time item (§13).
        guard ClipboardSync.mayShare(types: pasteboard.typeIdentifiers),
              let str = pasteboard.readString() else { return }
        let bytes = Array(str.utf8)
        let hash = Self.contentHash(bytes)
        guard hash != lastHash else { return } // echo of an inbound apply
        lastHash = hash
        onOutbound?(1, bytes)
    }

    /// Applies an inbound clipboard payload from a remote viewer without
    /// triggering an outbound echo on the next poll.
    public func applyInbound(format: UInt8, data: [UInt8]) {
        guard format == 1, let str = String(bytes: data, encoding: .utf8) else { return }
        let hash = Self.contentHash(data)
        guard hash != lastHash else { return }
        lastHash = hash
        pasteboard.writeString(str)
        lastChangeCount = pasteboard.changeCount // our own apply must not re-send
    }

    private static func contentHash(_ bytes: [UInt8]) -> Int {
        var h = Hasher()
        h.combine(bytes)
        return h.finalize()
    }
}
