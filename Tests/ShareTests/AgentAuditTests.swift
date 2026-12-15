import Foundation
import GlassActShare
import Testing

/// `AgentAudit`: append-only 0600 audit log with 1/s denial throttling,
/// size-based rotation, and clean shutdown.
@Suite struct AgentAuditTests {
    private final class MutableClock: @unchecked Sendable {
        private let lock = NSLock()
        private var current: Date
        init(_ date: Date) { current = date }
        func now() -> Date { lock.withLock { current } }
        func advance(by seconds: TimeInterval) { lock.withLock { current = current.addingTimeInterval(seconds) } }
    }

    private func makeTempDir() throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-agent-audit-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    @Test func creates0600LogAndAppendsFormattedLines() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let clock = MutableClock(Date(timeIntervalSince1970: 1_700_000_000))
        let audit = AgentAudit(directory: dir, now: clock.now)
        audit.log("agent read the UI tree")
        clock.advance(by: 2)
        audit.log("agent clicked (10, 20)")
        audit.flush()

        let attrs = try FileManager.default.attributesOfItem(atPath: audit.fileURL.path)
        let perms = attrs[.posixPermissions] as? Int
        #expect(perms == 0o600)

        let text = try String(contentsOf: audit.fileURL, encoding: .utf8)
        let lines = text.split(separator: "\n")
        #expect(lines.count == 2)
        #expect(lines[0].hasSuffix(" agent read the UI tree"))
        #expect(lines[1].hasSuffix(" agent clicked (10, 20)"))
    }

    @Test func throttlesDenialsToOnePerSecond() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let clock = MutableClock(Date(timeIntervalSince1970: 1_700_000_100))
        let audit = AgentAudit(directory: dir, now: clock.now)
        audit.denied("input", "paused")
        clock.advance(by: 0.4)
        audit.denied("input", "paused retry 1")
        clock.advance(by: 0.59)
        audit.denied("input", "paused retry 2")
        clock.advance(by: 0.02) // total +1.01 s since first denial
        audit.denied("input", "still paused")
        audit.flush()

        let text = try String(contentsOf: audit.fileURL, encoding: .utf8)
        let lines = text.split(separator: "\n")
        #expect(lines.count == 2)
        #expect(lines[0].hasSuffix(" denied input: paused"))
        #expect(lines[1].hasSuffix(" denied input: still paused"))
    }

    @Test func rotatesWhenExceedingMaxFileBytes() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let clock = MutableClock(Date(timeIntervalSince1970: 1_700_000_200))
        let audit = AgentAudit(directory: dir, maxFileBytes: 64, now: clock.now)
        audit.log(String(repeating: "a", count: 80))
        audit.log("after rotation")
        audit.flush()

        let rotatedURL = audit.fileURL.appendingPathExtension("1")
        #expect(FileManager.default.fileExists(atPath: rotatedURL.path))
        let rotated = try String(contentsOf: rotatedURL, encoding: .utf8)
        #expect(rotated.contains(String(repeating: "a", count: 80)))

        let current = try String(contentsOf: audit.fileURL, encoding: .utf8)
        #expect(current.contains("after rotation"))
        #expect(!current.contains(String(repeating: "a", count: 80)))
    }

    @Test func closeStopsFurtherWrites() throws {
        let dir = try makeTempDir()
        defer { try? FileManager.default.removeItem(at: dir) }

        let clock = MutableClock(Date(timeIntervalSince1970: 1_700_000_300))
        let audit = AgentAudit(directory: dir, now: clock.now)
        audit.log("before close")
        audit.close()
        audit.log("after close")
        audit.denied("input", "after close")
        audit.flush()

        let text = try String(contentsOf: audit.fileURL, encoding: .utf8)
        let lines = text.split(separator: "\n")
        #expect(lines.count == 1)
        #expect(lines[0].hasSuffix(" before close"))
    }
}
