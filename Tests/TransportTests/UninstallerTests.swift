import Foundation
import Testing
import GlassActTransport

@Suite struct UninstallerTests {
    private func makeSandbox(_ body: (URL) throws -> Void) throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-uninstall-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try body(root)
    }

    private func touch(_ url: URL, contents: String = "x") throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                withIntermediateDirectories: true)
        try Data(contents.utf8).write(to: url)
    }

    @Test func hostUninstallRemovesHostFilesAndKeepsCLIFiles() throws {
        try makeSandbox { root in
            let data = root.appendingPathComponent("AppSupport/Glass Act", isDirectory: true)
            let logs = root.appendingPathComponent("Logs/Glass Act", isDirectory: true)

            // Host files
            try touch(data.appendingPathComponent(IdentityFiles.approvedViewers))
            try touch(data.appendingPathComponent("agent-audit.log"))
            try touch(data.appendingPathComponent("agent-audit.log.1"))
            try touch(data.appendingPathComponent("identity.p12"))
            try touch(data.appendingPathComponent(".identity-1234.p12"))
            try touch(data.appendingPathComponent("saved-audio-output.json"))
            try touch(data.appendingPathComponent("lock-owed.json"))
            try touch(data.appendingPathComponent("traces/sample.scap"))
            try touch(logs.appendingPathComponent("from-viewer/viewer.log"))
            try touch(logs.appendingPathComponent("host-20261216-090000.log"))
            try touch(logs.appendingPathComponent("Diagnostics/glassact-diagnostics-20261216-090000Z-a1b2c3.zip"))
            try touch(logs.appendingPathComponent("CrashReports/host-crash-20261101-120000-abcdef.json"))
            try touch(logs.appendingPathComponent("CrashReports/.seen"))

            // CLI files sharing the same data folder must survive
            try touch(data.appendingPathComponent("agent-identity.p12"))
            try touch(data.appendingPathComponent(IdentityFiles.knownHosts))
            try touch(data.appendingPathComponent("agent/default.log"))

            // Dry run predicts the exact removals without touching disk
            let preview = Uninstaller.removeHostData(dataDirectory: data, logsDirectory: logs, dryRun: true)
            #expect(preview.errors.isEmpty)
            #expect(FileManager.default.fileExists(atPath: data.appendingPathComponent(IdentityFiles.approvedViewers).path))
            #expect(FileManager.default.fileExists(atPath: logs.path))
            #expect(preview.removed.contains(logs))
            #expect(!preview.removed.contains(data))

            let report = Uninstaller.removeHostData(dataDirectory: data, logsDirectory: logs)
            #expect(report.errors.isEmpty)
            #expect(report.removed == preview.removed)

            // Host files and empty Logs/Glass Act are gone
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent(IdentityFiles.approvedViewers).path))
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent("agent-audit.log").path))
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent("agent-audit.log.1").path))
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent("identity.p12").path))
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent(".identity-1234.p12").path))
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent("saved-audio-output.json").path))
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent("lock-owed.json").path))
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent("traces").path))
            #expect(!FileManager.default.fileExists(atPath: logs.path))

            // CLI files and parent AppSupport/Glass Act remain intact
            #expect(FileManager.default.fileExists(atPath: data.appendingPathComponent("agent-identity.p12").path))
            #expect(FileManager.default.fileExists(atPath: data.appendingPathComponent(IdentityFiles.knownHosts).path))
            #expect(FileManager.default.fileExists(atPath: data.appendingPathComponent("agent/default.log").path))
        }
    }

    @Test func cliUninstallRemovesCLIFilesAndKeepsHostFiles() throws {
        try makeSandbox { root in
            let data = root.appendingPathComponent("AppSupport/Glass Act", isDirectory: true)

            try touch(data.appendingPathComponent("agent-identity.p12"))
            try touch(data.appendingPathComponent(".agent-identity-9999.p12"))
            try touch(data.appendingPathComponent(IdentityFiles.knownHosts))
            try touch(data.appendingPathComponent("agent/default.log"))
            try touch(data.appendingPathComponent(IdentityFiles.approvedViewers))
            try touch(data.appendingPathComponent("traces/keep.scap"))

            let preview = Uninstaller.removeCLIData(dataDirectory: data, dryRun: true)
            #expect(preview.errors.isEmpty)
            #expect(!preview.removed.contains(data))

            let report = Uninstaller.removeCLIData(dataDirectory: data)
            #expect(report.errors.isEmpty)
            #expect(report.removed == preview.removed)

            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent("agent-identity.p12").path))
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent(".agent-identity-9999.p12").path))
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent(IdentityFiles.knownHosts).path))
            #expect(!FileManager.default.fileExists(atPath: data.appendingPathComponent("agent").path))

            // Host files remain
            #expect(FileManager.default.fileExists(atPath: data.appendingPathComponent(IdentityFiles.approvedViewers).path))
            #expect(FileManager.default.fileExists(atPath: data.appendingPathComponent("traces/keep.scap").path))
        }
    }

    @Test func parentDirectoryIsRemovedWhenOnlyDSStoreRemains() throws {
        try makeSandbox { root in
            let data = root.appendingPathComponent("AppSupport/Glass Act", isDirectory: true)
            try touch(data.appendingPathComponent("agent-identity.p12"))
            try touch(data.appendingPathComponent(".DS_Store"))

            let preview = Uninstaller.removeCLIData(dataDirectory: data, dryRun: true)
            #expect(preview.removed.contains(data))
            #expect(FileManager.default.fileExists(atPath: data.path))

            let report = Uninstaller.removeCLIData(dataDirectory: data)
            #expect(report.errors.isEmpty)
            #expect(report.removed == preview.removed)
            #expect(!FileManager.default.fileExists(atPath: data.path))
        }
    }

    @Test func crashReportsFolderSurvivesWhenOtherFilesExist() throws {
        try makeSandbox { root in
            let data = root.appendingPathComponent("AppSupport/Glass Act", isDirectory: true)
            let logs = root.appendingPathComponent("Logs/Glass Act", isDirectory: true)
            try touch(logs.appendingPathComponent("CrashReports/host-crash-20261101-120000-abcdef.json"))
            try touch(logs.appendingPathComponent("CrashReports/viewer-crash-20261101-120000-123456.json"))
            try touch(logs.appendingPathComponent("CrashReports/.seen"))

            let report = Uninstaller.removeHostData(dataDirectory: data, logsDirectory: logs)
            #expect(report.errors.isEmpty)
            #expect(!FileManager.default.fileExists(atPath: logs.appendingPathComponent("CrashReports/host-crash-20261101-120000-abcdef.json").path))
            #expect(FileManager.default.fileExists(atPath: logs.appendingPathComponent("CrashReports/viewer-crash-20261101-120000-123456.json").path))
            #expect(FileManager.default.fileExists(atPath: logs.appendingPathComponent("CrashReports/.seen").path))
        }
    }

    @Test func viewerUninstallRemovesContainerDataLogsAndSocket() throws {
        try makeSandbox { root in
            let data = root.appendingPathComponent("Library/Application Support/Glass Act", isDirectory: true)
            let logs = root.appendingPathComponent("Library/Logs/Glass Act", isDirectory: true)
            let socket = root.appendingPathComponent("viewer.sock")
            try touch(data.appendingPathComponent(IdentityFiles.knownHosts))
            try touch(data.appendingPathComponent("viewer-identity.p12"))
            try touch(logs.appendingPathComponent("viewer-20261101-120000.log"))
            try touch(logs.appendingPathComponent("CrashReports/viewer-crash-20261101-120000-123456.json"))
            try touch(socket)

            let report = Uninstaller.removeViewerData(dataDirectory: data, logsDirectory: logs, viewerSocket: socket)
            #expect(report.errors.isEmpty)
            #expect(report.removed == [data, logs, socket])
            #expect(!FileManager.default.fileExists(atPath: data.path))
            #expect(!FileManager.default.fileExists(atPath: logs.path))
            #expect(!FileManager.default.fileExists(atPath: socket.path))
        }
    }

    @Test func missingDirectoriesAreCleanNoOps() throws {
        try makeSandbox { root in
            let data = root.appendingPathComponent("missing-data", isDirectory: true)
            let logs = root.appendingPathComponent("missing-logs", isDirectory: true)
            #expect(Uninstaller.removeHostData(dataDirectory: data, logsDirectory: logs) == .init())
            #expect(Uninstaller.removeCLIData(dataDirectory: data) == .init())
            #expect(Uninstaller.removeViewerData(dataDirectory: data, logsDirectory: logs) == .init())
            #expect(!FileManager.default.fileExists(atPath: data.path))
            #expect(!FileManager.default.fileExists(atPath: logs.path))
        }
    }
}
