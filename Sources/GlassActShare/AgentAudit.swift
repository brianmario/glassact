public import Foundation

/// Append-only record of what agents did (`agent-audit.log`, 0600,
/// one line per action, rotated at `maxFileBytes` — default 4 MB).
/// Typed text is counted, never written down — it may be a password.
public final class AgentAudit: @unchecked Sendable {
    private let url: URL
    private let maxFileBytes: Int
    private let nowProvider: @Sendable () -> Date
    private let queue = DispatchQueue(label: "glassact.host.agent-audit")
    private let formatter = ISO8601DateFormatter()
    private var lastDenial = Date.distantPast
    private var closed = false

    public init(directory: URL, maxFileBytes: Int = 4 << 20, now: @escaping @Sendable () -> Date = Date.init) {
        url = directory.appendingPathComponent("agent-audit.log")
        self.maxFileBytes = maxFileBytes
        self.nowProvider = now
    }

    public var fileURL: URL { url }

    public func log(_ line: String) {
        let now = nowProvider()
        queue.async { [self] in
            writeLine(line, at: now)
        }
    }

    /// Stops accepting writes and waits for queued writes to finish (uninstall / teardown).
    public func close() {
        queue.sync { closed = true }
    }

    /// Waits for all queued writes to land on disk (tests).
    public func flush() {
        queue.sync {}
    }

    /// At most one denial line a second (an agent retrying shouldn't flood it).
    /// Throttling runs on `queue` so callers from `main` and `encodeQueue`
    /// never race on `lastDenial` or `formatter`.
    public func denied(_ what: String, _ reason: String) {
        let now = nowProvider()
        queue.async { [self] in
            guard now.timeIntervalSince(lastDenial) >= 1 else { return }
            lastDenial = now
            writeLine("denied \(what): \(reason)", at: now)
        }
    }

    /// `queue` only.
    private func writeLine(_ line: String, at now: Date) {
        guard !closed else { return }
        let stamp = formatter.string(from: now)
        let fm = FileManager.default
        if let size = (try? fm.attributesOfItem(atPath: url.path))?[.size] as? Int, size > maxFileBytes {
            let old = url.appendingPathExtension("1")
            try? fm.removeItem(at: old)
            try? fm.moveItem(at: url, to: old)
        }
        if !fm.fileExists(atPath: url.path) {
            fm.createFile(atPath: url.path, contents: nil, attributes: [.posixPermissions: 0o600])
        }
        guard let handle = try? FileHandle(forWritingTo: url) else { return }
        defer { try? handle.close() }
        _ = try? handle.seekToEnd()
        try? handle.write(contentsOf: Data("\(stamp) \(line)\n".utf8))
    }
}
