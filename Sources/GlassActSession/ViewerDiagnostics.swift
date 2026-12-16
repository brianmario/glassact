import Darwin
public import Foundation
public import GlassActCore
import GlassActWire

/// Shared §13 Viewer log & crash-report picker and per-host upload ledger for Mac and iPad Viewers.
///
/// Privacy invariant (§13): earlier launches' `viewer-*.log` files from the last 24 hours are
/// eligible **only** when every `session_start` line in the file belonged to the currently
/// connected Host (matched by `target` or `host_fp`). Another host's address, key, and session
/// details never leave this device.
public enum SessionLogUploadSelector {
    public static let uploadedLogsDefaultsKey = "glassact.viewer.uploadedLogs"
    public static let defaultBudgetBytes = 512 << 10
    private static let maxLedgerEntriesPerHost = 200

    /// True iff `url` contains at least one session and every session in it was with `(target, hostKey)`.
    public static func logIsOnlyAbout(_ url: URL, target: String, hostKey: String) -> Bool {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { return false }
        var sessions = 0
        for line in text.split(separator: "\n") {
            guard let range = line.range(of: " session_start ") else { continue }
            sessions += 1
            let fields = line[range.upperBound...]
            let sameHost = fields.hasPrefix(target + " ")
                || (!hostKey.isEmpty && fields.contains(" host_fp=\(hostKey) "))
            if !sameHost { return false }
        }
        return sessions > 0
    }

    public struct Selection: Sendable {
        public let picked: [URL]
        public let skippedAlreadySent: Int
    }

    /// Selects MetricKit crash/hang reports (newest first) plus eligible `viewer-*.log` files
    /// from the last 24 hours within `budgetBytes`, always including `currentLogURL`.
    public static func selectFiles(
        currentLogURL: URL,
        logsDirectory: URL? = nil,
        crashReports: [URL],
        target: String,
        hostKey: String,
        sentSizes: [String: Int],
        budgetBytes: Int = defaultBudgetBytes,
        now: Date = Date()
    ) -> Selection {
        let dir = logsDirectory ?? currentLogURL.deletingLastPathComponent()
        let cutoff = now.addingTimeInterval(-24 * 3600)
        let logFiles = ((try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: [.contentModificationDateKey, .fileSizeKey])) ?? [])
            .filter { $0.lastPathComponent.hasPrefix("viewer-") && $0.pathExtension == "log" }
            .compactMap { url -> (URL, Date, Int)? in
                let v = try? url.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
                guard let date = v?.contentModificationDate, date >= cutoff,
                      url == currentLogURL || logIsOnlyAbout(url, target: target, hostKey: hostKey)
                else { return nil }
                return (url, date, v?.fileSize ?? 0)
            }
            .sorted { $0.1 > $1.1 }

        let reports = crashReports.map { url in
            (url, Date.distantPast, (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0)
        }
        let candidates = reports + logFiles

        var picked: [URL] = []
        var budget = budgetBytes
        var skipped = 0
        for (url, _, size) in candidates where size <= budget {
            if url != currentLogURL && sentSizes[url.lastPathComponent] == size {
                skipped += 1
                continue
            }
            if !picked.contains(url) {
                picked.append(url)
                budget -= size
            }
        }
        if !picked.contains(currentLogURL), FileManager.default.fileExists(atPath: currentLogURL.path) {
            picked.insert(currentLogURL, at: 0)
        }
        return Selection(picked: picked, skippedAlreadySent: skipped)
    }

    public static func uploadedLogs(for hostKey: String, defaults: UserDefaults = .standard) -> [String: Int] {
        guard !hostKey.isEmpty else { return [:] }
        let all = defaults.dictionary(forKey: uploadedLogsDefaultsKey) as? [String: [String: Int]] ?? [:]
        return all[hostKey] ?? [:]
    }

    public static func noteUploadedLog(
        _ name: String,
        size: Int,
        for hostKey: String,
        defaults: UserDefaults = .standard
    ) {
        guard !hostKey.isEmpty else { return }
        var all = defaults.dictionary(forKey: uploadedLogsDefaultsKey) as? [String: [String: Int]] ?? [:]
        var mine = all[hostKey] ?? [:]
        mine[name] = size
        if mine.count > maxLedgerEntriesPerHost {
            for key in mine.keys.sorted().prefix(mine.count - maxLedgerEntriesPerHost) {
                mine[key] = nil
            }
        }
        all[hostKey] = mine
        defaults.set(all, forKey: uploadedLogsDefaultsKey)
    }
}

/// Structured, pixel-free instant telemetry snapshot of the connected Viewer (`viewer-snapshot.json`, §13).
/// Contains zero screen pixels, zero clipboard text, zero passwords, zero typed keycodes, and zero
/// addresses/keys of any other Host.
public struct ViewerDiagnosticsSnapshot: Codable, Equatable, Sendable {
    public struct AudioSnapshot: Codable, Equatable, Sendable {
        public var codecID: UInt8
        public var channels: Int
        public var frameDurationMS: Int
        public var targetDelayUS: UInt64
        public var jitterUS: UInt64
        public var fecLookaheadUS: UInt64
        public var avSyncExtraDelayUS: UInt64
        public var fecRecoveredBlocks: UInt64
        public var concealedBlocks: UInt64
        public var decodedBlocks: UInt64

        public init(from t: AudioSessionTelemetry) {
            self.codecID = t.codecID
            self.channels = t.channels
            self.frameDurationMS = t.frameDuration == .ms5 ? 5 : 10
            self.targetDelayUS = t.targetDelayUS
            self.jitterUS = t.jitterUS
            self.fecLookaheadUS = t.fecLookaheadUS
            self.avSyncExtraDelayUS = t.avSyncExtraDelayUS
            self.fecRecoveredBlocks = t.fecRecoveredBlocks
            self.concealedBlocks = t.concealedBlocks
            self.decodedBlocks = t.decodedBlocks
        }
    }

    public static let fileName = "viewer-snapshot.json"

    public var schemaVersion: Int
    public var capturedAtUTC: String
    public var platform: String
    public var hardwareModel: String
    public var osVersion: String
    public var cpuCores: Int
    public var memoryGB: Int
    public var appVersion: String
    public var appBuild: String
    public var qualityFloor: Int
    public var qualityMotionPreference: Int
    public var singleWindow: Bool
    public var hostDisplayWidth: Int?
    public var hostDisplayHeight: Int?
    /// Number of keys currently recorded as held on the Host (count only — zero keycodes).
    public var heldKeyCount: Int
    /// Bitmask of mouse buttons currently recorded as held on the Host.
    public var heldButtonsMask: Int
    public var engine: ViewerEngine.DiagnosticsSnapshot
    public var audio: AudioSnapshot?

    public static func capture(
        engine: ViewerEngine.DiagnosticsSnapshot,
        audio: AudioSessionTelemetry?,
        qualityFloor: Int,
        qualityMotionPreference: Int,
        singleWindow: Bool,
        hostDisplaySize: (width: Int, height: Int)?,
        heldKeyCount: Int,
        heldButtonsMask: Int,
        now: Date = Date()
    ) -> ViewerDiagnosticsSnapshot {
        let info = Bundle.main.infoDictionary
        let version = (info?["CFBundleShortVersionString"] as? String) ?? "dev"
        let build = (info?["CFBundleVersion"] as? String) ?? "0"
        #if os(macOS)
        let platform = "macOS"
        #else
        let platform = "iPadOS"
        #endif
        return ViewerDiagnosticsSnapshot(
            schemaVersion: 1,
            capturedAtUTC: ISO8601DateFormatter().string(from: now),
            platform: platform,
            hardwareModel: sysctlString("hw.model"),
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            cpuCores: ProcessInfo.processInfo.activeProcessorCount,
            memoryGB: Int(ProcessInfo.processInfo.physicalMemory >> 30),
            appVersion: version,
            appBuild: build,
            qualityFloor: qualityFloor,
            qualityMotionPreference: qualityMotionPreference,
            singleWindow: singleWindow,
            hostDisplayWidth: hostDisplaySize?.width,
            hostDisplayHeight: hostDisplaySize?.height,
            heldKeyCount: heldKeyCount,
            heldButtonsMask: heldButtonsMask,
            engine: engine,
            audio: audio.map(AudioSnapshot.init(from:))
        )
    }

    public func encodeJSON() -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return (try? encoder.encode(self)) ?? Data("{}".utf8)
    }

    private static func sysctlString(_ name: String) -> String {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return "unknown" }
        var buf = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return "unknown" }
        return String(decoding: buf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
}
