public import Foundation

/// Removes a Glass Act component's local files (Host, Viewer, or `glassact` CLI)
/// without disturbing sibling components that share `~/Library/Application Support/Glass Act`
/// or `~/Library/Logs/Glass Act` (#36).
public enum Uninstaller {
    public struct Report: Sendable, Equatable {
        /// Paths removed (or that would be removed when `dryRun` is true).
        public var removed: [URL]
        /// Non-fatal removal errors.
        public var errors: [String]

        public init(removed: [URL] = [], errors: [String] = []) {
            self.removed = removed
            self.errors = errors
        }
    }

    /// Removes Glass Act Host's files from `dataDirectory` and `logsDirectory`:
    /// approved viewers, agent audit logs (including rotated `.1`), recorded
    /// traces, fallback file identity (`identity.p12`), uploaded viewer logs
    /// (`from-viewer/`), Host rolling logs (`host-*.log`), assembled diagnostics
    /// bundles (`Diagnostics/`), and Host crash reports (`CrashReports/host-*.json`).
    ///
    /// Leaves `glassact` CLI files (`agent-identity.p12`, `known_host_keys`,
    /// `agent/`) untouched; removes `dataDirectory`, `CrashReports/`, and
    /// `logsDirectory` only when empty afterward.
    public static func removeHostData(
        dataDirectory: URL = AppPaths.dataDirectoryURL,
        logsDirectory: URL = AppPaths.logsDirectoryURL,
        dryRun: Bool = false
    ) -> Report {
        var report = Report()
        removeItems(
            in: dataDirectory,
            matching: { name in
                name == IdentityFiles.approvedViewers
                    || name == "agent-audit.log"
                    || name == "agent-audit.log.1"
                    || name == "traces"
                    || name == "identity.p12"
                    || name == "saved-audio-output.json"
                    || name == "lock-owed.json"
                    || isStagedKey(name, prefix: "identity")
            },
            removeParentIfEmpty: true,
            dryRun: dryRun,
            report: &report
        )
        let crashReportsDir = logsDirectory.appendingPathComponent("CrashReports", isDirectory: true)
        let removedCrashReportsDir = removeHostCrashReports(in: crashReportsDir, dryRun: dryRun, report: &report)
        removeItems(
            in: logsDirectory,
            matching: { name in
                name == "from-viewer"
                    || name == DiagnosticsBundleStore.folderName
                    || HostStatusLog.isHostLogFileName(name)
            },
            alreadyRemovedInDryRun: removedCrashReportsDir ? ["CrashReports"] : [],
            removeParentIfEmpty: true,
            dryRun: dryRun,
            report: &report
        )
        return report
    }

    /// Removes Glass Act Viewer's files inside its container: its data directory,
    /// logs directory, and optional top-level `viewer.sock`.
    public static func removeViewerData(
        dataDirectory: URL = AppPaths.dataDirectoryURL,
        logsDirectory: URL = AppPaths.logsDirectoryURL,
        viewerSocket: URL? = nil,
        dryRun: Bool = false
    ) -> Report {
        var report = Report()
        for url in [dataDirectory, logsDirectory] + (viewerSocket.map { [$0] } ?? []) {
            removeIfExists(url, dryRun: dryRun, report: &report)
        }
        return report
    }

    /// Removes the `glassact` CLI's files from `dataDirectory`: its key
    /// (`agent-identity.p12`), remembered host keys (`known_host_keys`), and
    /// the `agent/` folder (headless sockets and logs).
    ///
    /// Leaves Glass Act Host's files (`approved_viewers`, `agent-audit.log`,
    /// `traces/`, `identity.p12`) untouched; removes `dataDirectory` only when
    /// empty afterward.
    public static func removeCLIData(
        dataDirectory: URL = AppPaths.dataDirectoryURL,
        dryRun: Bool = false
    ) -> Report {
        var report = Report()
        removeItems(
            in: dataDirectory,
            matching: { name in
                name == "agent-identity.p12"
                    || isStagedKey(name, prefix: "agent-identity")
                    || name == IdentityFiles.knownHosts
                    || name == "agent"
            },
            removeParentIfEmpty: true,
            dryRun: dryRun,
            report: &report
        )
        return report
    }

    /// Deletes the app's data-protection keychain identity (`"identity"` for
    /// Host, `"viewer-identity"` for Viewer) when this build is entitled to it.
    public static func removeKeychainIdentity(name: String) {
        guard let group = KeychainIdentity.appAccessGroup else { return }
        KeychainIdentity.delete(accessGroup: group, name: name)
    }

    /// Clears the app's persisted `UserDefaults` domain.
    public static func removePreferences(bundleID: String? = Bundle.main.bundleIdentifier) {
        guard let bundleID, !bundleID.isEmpty else { return }
        UserDefaults.standard.removePersistentDomain(forName: bundleID)
        UserDefaults.standard.synchronize()
    }

    // MARK: - Helpers

    private static func isStagedKey(_ name: String, prefix: String) -> Bool {
        name.hasPrefix(".\(prefix)-") && name.hasSuffix(".p12")
    }

    private static func removeHostCrashReports(in directory: URL, dryRun: Bool, report: inout Report) -> Bool {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: directory.path) else { return false }
        let matched = entries.filter { $0.hasPrefix("host-") && $0.hasSuffix(".json") }.sorted()
        var planned = Set(matched)
        for name in matched {
            removeIfExists(directory.appendingPathComponent(name), dryRun: dryRun, report: &report)
        }
        // Remove `.seen` and `CrashReports/` only if no other app's reports or files remain.
        let leftovers = entries.filter { !planned.contains($0) && $0 != CrashReportStore.seenFile && $0 != ".DS_Store" }
        guard leftovers.isEmpty else { return false }
        if entries.contains(CrashReportStore.seenFile) {
            planned.insert(CrashReportStore.seenFile)
            removeIfExists(directory.appendingPathComponent(CrashReportStore.seenFile), dryRun: dryRun, report: &report)
        }
        if !dryRun, entries.contains(".DS_Store") {
            try? fm.removeItem(at: directory.appendingPathComponent(".DS_Store"))
        }
        return removeIfExists(directory, dryRun: dryRun, report: &report)
    }

    private static func removeItems(
        in directory: URL,
        matching predicate: (String) -> Bool,
        alreadyRemovedInDryRun: Set<String> = [],
        removeParentIfEmpty: Bool,
        dryRun: Bool,
        report: inout Report
    ) {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(atPath: directory.path) else { return }
        let matched = entries.filter(predicate).sorted()
        var removedNames = alreadyRemovedInDryRun
        for name in matched {
            if removeIfExists(directory.appendingPathComponent(name), dryRun: dryRun, report: &report) {
                removedNames.insert(name)
            }
        }
        guard removeParentIfEmpty else { return }
        let remaining: [String]
        if dryRun {
            remaining = entries.filter { !removedNames.contains($0) && $0 != ".DS_Store" }
        } else {
            let current = (try? fm.contentsOfDirectory(atPath: directory.path)) ?? []
            remaining = current.filter { $0 != ".DS_Store" }
        }
        guard remaining.isEmpty else { return }
        if !dryRun {
            let dsStore = directory.appendingPathComponent(".DS_Store")
            if fm.fileExists(atPath: dsStore.path) { try? fm.removeItem(at: dsStore) }
        }
        _ = removeIfExists(directory, dryRun: dryRun, report: &report)
    }

    @discardableResult
    private static func removeIfExists(_ url: URL, dryRun: Bool, report: inout Report) -> Bool {
        let fm = FileManager.default
        // `attributesOfItem` (lstat) detects sockets and broken symlinks too,
        // where `fileExists(atPath:)` can miss a dangling symlink.
        guard (try? fm.attributesOfItem(atPath: url.path)) != nil else { return false }
        if dryRun {
            report.removed.append(url)
            return true
        }
        do {
            try fm.removeItem(at: url)
            report.removed.append(url)
            return true
        } catch {
            report.errors.append("\(url.path): \(error.localizedDescription)")
            return false
        }
    }
}
