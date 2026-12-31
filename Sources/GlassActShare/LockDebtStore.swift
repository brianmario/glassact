import Darwin
package import Foundation
import Security

/// The Mac's screen lock as `HostShareServer` sees it. Tests replace it, so they
/// never read or lock the screen of the Mac they run on.
package struct HostScreenLock: Sendable {
    /// Whether the screen is locked; nil while the system can't say.
    package var reading: @Sendable () -> Bool?
    /// Locks the screen, then answers whether it locked.
    package var lock: @MainActor @Sendable (_ onStatus: @escaping @MainActor (String) -> Void,
                                            _ done: @escaping @MainActor (Bool) -> Void) -> Void
    /// Names this login session of this boot; nil if the system won't say.
    package var loginSession: @Sendable () -> String?
    package var now: @Sendable () -> Date

    package init(
        reading: @escaping @Sendable () -> Bool?,
        lock: @escaping @MainActor @Sendable (_ onStatus: @escaping @MainActor (String) -> Void,
                                              _ done: @escaping @MainActor (Bool) -> Void) -> Void,
        loginSession: @escaping @Sendable () -> String?,
        now: @escaping @Sendable () -> Date = { Date() }
    ) {
        self.reading = reading
        self.lock = lock
        self.loginSession = loginSession
        self.now = now
    }

    package static let system = HostScreenLock(
        reading: { ConsoleSession.screenLockReading },
        lock: { onStatus, done in ConsoleSession.lockScreen(onStatus: onStatus, then: done) },
        loginSession: { LockDebt.currentLoginSession() }
    )
}

/// A lock the Host still owes: a viewer arrived at a locked screen, and hasn't left yet.
package struct LockDebt: Codable, Equatable, Sendable {
    /// How long after the Host was last known to run the debt still counts. It covers
    /// an update or a crash and a relaunch, but not a Host someone opens hours later.
    package static let maxAge: TimeInterval = 300

    package var loginSession: String
    package var lastSeen: Date

    package init(loginSession: String, lastSeen: Date) {
        self.loginSession = loginSession
        self.lastSeen = lastSeen
    }

    package func isOwed(loginSession current: String?, now: Date) -> Bool {
        guard loginSession == current else { return false }
        let age = now.timeIntervalSince(lastSeen)
        return age >= -Self.maxAge && age <= Self.maxAge
    }

    /// The boot and the login session: a restart or a fresh login already asked for the password.
    static func currentLoginSession() -> String? {
        var id = SecuritySessionId()
        var attributes = SessionAttributeBits()
        guard SessionGetInfo(callerSecuritySession, &id, &attributes) == errSecSuccess else { return nil }
        var size = 0
        guard sysctlbyname("kern.bootsessionuuid", nil, &size, nil, 0) == 0, size > 1 else { return nil }
        var bytes = [UInt8](repeating: 0, count: size)
        guard sysctlbyname("kern.bootsessionuuid", &bytes, &size, nil, 0) == 0 else { return nil }
        return String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self) + "/\(id)"
    }
}

/// Keeps `LockDebt` across a Host that quits, updates or crashes mid-session (§13).
package struct LockDebtStore: Sendable {
    package static let fileName = "lock-owed.json"
    package let fileURL: URL

    package init(dataDirectory: URL) {
        fileURL = dataDirectory.appendingPathComponent(Self.fileName)
    }

    package func load() -> LockDebt? {
        guard let data = try? Data(contentsOf: fileURL) else { return nil }
        return try? JSONDecoder().decode(LockDebt.self, from: data)
    }

    /// Returns false when it couldn't be written.
    package func save(_ debt: LockDebt) -> Bool {
        do {
            try FileManager.default.createDirectory(at: fileURL.deletingLastPathComponent(),
                                                    withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
            try JSONEncoder().encode(debt).write(to: fileURL, options: .atomic)
        } catch {
            return false
        }
        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: fileURL.path)
        return true
    }

    package func clear() {
        try? FileManager.default.removeItem(at: fileURL)
    }
}
