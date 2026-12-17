import Foundation
@testable import GlassActTransport
import GlassActWire
import Testing
#if os(macOS)
import XPC
#endif

@Suite struct DiagnosticsBundleTests {
    private func withTempDir(_ body: (URL) throws -> Void) throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-diag-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try body(dir)
    }

    @Test func zipArchiveRoundTripsEmptyStoredAndDeflatedEntries() throws {
        let empty = Data()
        let tiny = Data("short".utf8)
        let compressible = Data(String(repeating: "t=1.234 status connected fps=120.0 rtt_ms=1.8\n", count: 250).utf8)
        var pseudoRandom = Data(count: 2048)
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        for i in 0..<pseudoRandom.count {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            pseudoRandom[i] = UInt8(truncatingIfNeeded: z ^ (z >> 31))
        }

        let entries: [ZipArchive.Entry] = [
            .init(path: "bundle/empty.txt", data: empty),
            .init(path: "bundle/tiny.txt", data: tiny),
            .init(path: "bundle/host-events.log", data: compressible),
            .init(path: "bundle/viewer/random.bin", data: pseudoRandom),
        ]
        let archive = try ZipArchive.build(entries)
        // Deflate shrinks the 11.5 KB log substantially, so the whole archive is smaller than raw inputs.
        #expect(archive.count < compressible.count + pseudoRandom.count)

        let extracted = try ZipArchive.extract(archive)
        #expect(extracted.count == 4)
        #expect(extracted["bundle/empty.txt"] == empty)
        #expect(extracted["bundle/tiny.txt"] == tiny)
        #expect(extracted["bundle/host-events.log"] == compressible)
        #expect(extracted["bundle/viewer/random.bin"] == pseudoRandom)

        #if os(macOS)
        // Cross-check with macOS /usr/bin/unzip -t to guarantee standard PKZIP interoperability.
        try withTempDir { dir in
            let zipURL = dir.appendingPathComponent("interoperability.zip")
            try archive.write(to: zipURL)
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/unzip")
            proc.arguments = ["-t", "-qq", zipURL.path]
            try proc.run()
            proc.waitUntilExit()
            #expect(proc.terminationStatus == 0)
        }
        #endif
    }

    @Test func zipArchiveRejectsUnsafePathsAndCorruptedPayload() throws {
        for bad in ["", "/etc/passwd", "../outside.txt", "a/../b.txt", "dir/", "a//b.txt", "a\\b.txt"] {
            #expect(!ZipArchive.isValidEntryPath(bad), "Path must be rejected: \(bad)")
            #expect(throws: ZipArchive.ArchiveError.invalidEntryPath(bad)) {
                _ = try ZipArchive.build([.init(path: bad, data: Data("x".utf8))])
            }
        }

        var archive = try ZipArchive.build([
            .init(path: "bundle/manifest.json", data: Data("{\"schema\":1}".utf8))
        ])
        // Flip a payload byte right before the central directory to trigger CRC-32 failure.
        let payloadByteOffset = 30 + "bundle/manifest.json".utf8.count
        archive[payloadByteOffset] ^= 0xFF
        #expect(throws: (any Error).self) {
            _ = try ZipArchive.extract(archive)
        }
    }

    @Test func diagnosticsBundleStorePackagesBothSidesAndEnforcesRetention() throws {
        try withTempDir { root in
            let diagDir = root.appendingPathComponent("Logs/Diagnostics", isDirectory: true)
            let store = DiagnosticsBundleStore(directory: diagDir)

            let hostLogURL = root.appendingPathComponent("host-20261216-090000.log")
            try Data("t=0.001 launch host\n".utf8).write(to: hostLogURL)

            let hostCrashURL = root.appendingPathComponent("host-crash-20261216-080000-aa11bb.json")
            try Data("{\"crashDiagnostics\":[]}".utf8).write(to: hostCrashURL)

            let auditURL = root.appendingPathComponent("agent-audit.log")
            let oversizedAudit = Data(repeating: UInt8(ascii: "A"), count: DiagnosticsBundleStore.agentAuditTailBytes + 5000)
            try oversizedAudit.write(to: auditURL)

            let viewerLogURL = root.appendingPathComponent("viewer-20261216-090100.log")
            try Data("t=0.100 session_start 127.0.0.1:4433\n".utf8).write(to: viewerLogURL)
            let viewerSnapURL = root.appendingPathComponent("viewer-snapshot.json")
            try Data("{\"platform\":\"iPadOS\"}".utf8).write(to: viewerSnapURL)
            let viewerCrashURL = root.appendingPathComponent("viewer-hang-20261215-120000-cc22dd.json")
            try Data("{\"hangDiagnostics\":[]}".utf8).write(to: viewerCrashURL)

            let saved = try store.save(
                trigger: "viewer",
                timestamp: Date(timeIntervalSince1970: 1_797_440_400),
                manifestJSON: Data("{\"schema\":1,\"trigger\":\"viewer\"}".utf8),
                hostSnapshotJSON: Data("{\"phase\":\"sharing\"}".utf8),
                hostEventsLog: Data("t=0.500 status viewer connected\n".utf8),
                hostLogFiles: [hostLogURL],
                hostCrashReports: [hostCrashURL],
                agentAuditLog: auditURL,
                viewerFiles: [viewerLogURL, viewerSnapURL, viewerCrashURL]
            )

            #expect(saved.includesViewerSnapshot)
            #expect(FileManager.default.fileExists(atPath: saved.url.path))
            let zipData = try Data(contentsOf: saved.url)
            let extracted = try ZipArchive.extract(zipData)
            let prefix = String(saved.name.dropLast(4))

            #expect(extracted["\(prefix)/manifest.json"] == Data("{\"schema\":1,\"trigger\":\"viewer\"}".utf8))
            #expect(extracted["\(prefix)/host-snapshot.json"] == Data("{\"phase\":\"sharing\"}".utf8))
            #expect(extracted["\(prefix)/host-events.log"] == Data("t=0.500 status viewer connected\n".utf8))
            #expect(extracted["\(prefix)/host-logs/host-20261216-090000.log"] != nil)
            #expect(extracted["\(prefix)/host-crash-reports/host-crash-20261216-080000-aa11bb.json"] != nil)
            #expect(extracted["\(prefix)/agent-audit-tail.log"]?.count == DiagnosticsBundleStore.agentAuditTailBytes)
            #expect(extracted["\(prefix)/viewer/viewer-20261216-090100.log"] != nil)
            #expect(extracted["\(prefix)/viewer/viewer-snapshot.json"] == Data("{\"platform\":\"iPadOS\"}".utf8))
            #expect(extracted["\(prefix)/viewer-crash-reports/viewer-hang-20261215-120000-cc22dd.json"] != nil)

            // Verify retention cap (`maxBundles = 20`).
            for i in 0..<24 {
                let ts = Date(timeIntervalSince1970: 1_797_441_000 + Double(i * 60))
                _ = try store.save(
                    trigger: "host-\(i)",
                    timestamp: ts,
                    manifestJSON: Data("{\"i\":\(i)}".utf8),
                    hostSnapshotJSON: Data("{}".utf8),
                    hostEventsLog: Data()
                )
            }
            let kept = store.bundles()
            #expect(kept.count == DiagnosticsBundleStore.maxBundles)
        }
    }

    @Test func hostStatusLogMaintainsBoundedRingAndPersists() throws {
        try withTempDir { dir in
            let log = HostStatusLog(directory: dir, persistToDisk: true)
            for i in 0..<(HostStatusLog.maxRingLines + 50) {
                log.record("status", "line-\(i)")
            }
            let snapshot = String(decoding: log.flushAndSnapshot(), as: UTF8.self)
            let lines = snapshot.split(separator: "\n")
            #expect(lines.count == HostStatusLog.maxRingLines)
            #expect(lines.first?.contains("line-50") == true)
            #expect(lines.last?.contains("line-\(HostStatusLog.maxRingLines + 49)") == true)
            #expect(log.recentLogFiles().count == 1)
            log.close()
        }
    }

    @Test func wireDiagnosticsMessagesEnforceBoundsAndAllowAdditiveTrailingBytes() {
        // 0x22 diagnosticsCollect: requestID == 0 is reserved and rejected; trailing bytes are ignored (§12).
        let zeroID: [UInt8] = [0, 0, 0, 0]
        #expect(zeroID.withUnsafeBytes { ControlMessage.parseBody(type: 0x22, $0) } == nil)
        let collectTrailing: [UInt8] = [9, 0, 0, 0, 0xAA, 0xBB]
        let parsedCollect = collectTrailing.withUnsafeBytes { ControlMessage.parseBody(type: 0x22, $0) }
        #expect(parsedCollect == .diagnosticsCollect(requestID: 9))

        // 0x23 diagnosticsBundle: unsafe filenames and >32 count are rejected; trailing bytes ignored.
        var badNameBody: [UInt8] = [1, 0, 0, 0, 1, 7] + Array("../evil".utf8)
        let parsedBadName = badNameBody.withUnsafeBytes { ControlMessage.parseBody(type: 0x23, $0) }
        #expect(parsedBadName == nil)
        badNameBody = [1, 0, 0, 0, 33] + [UInt8](repeating: 0x41, count: 80)
        #expect(badNameBody.withUnsafeBytes { ControlMessage.parseBody(type: 0x23, $0) } == nil)

        let okBundle = ControlMessage.diagnosticsBundle(requestID: 0, files: ["viewer.log"]).encoded()
        // Strip TLV header (type 0x23 + len varint) and append additive future bytes.
        var body23 = Array(okBundle.dropFirst(2))
        body23.append(contentsOf: [0x01, 0x02])
        #expect(body23.withUnsafeBytes { ControlMessage.parseBody(type: 0x23, $0) }
                == .diagnosticsBundle(requestID: 0, files: ["viewer.log"]))

        // 0x24 diagnosticsResult: unknown status codes parse (§12), >160 message length rejected.
        let unknownStatus = ControlMessage.diagnosticsResult(requestID: 4, status: 99, message: "future").encoded()
        var d = ControlDeframer()
        d.append(unknownStatus)
        #expect(d.next() == .message(.diagnosticsResult(requestID: 4, status: 99, message: "future")))

        let oversizeResult: [UInt8] = [4, 0, 0, 0, 0, 161] + [UInt8](repeating: 0x61, count: 161)
        #expect(oversizeResult.withUnsafeBytes { ControlMessage.parseBody(type: 0x24, $0) } == nil)
        _ = okBundle.count

        #if os(macOS)
        // HostXPCWire defense-in-depth rejects unsafe filenames in diagnosticsBundle XPC dict.
        #expect(HostXPCWire.makeInboundControlMessage(
            sessionID: 1,
            message: .diagnosticsBundle(requestID: 1, files: ["../passwd"])
        ) == nil)
        let tampered = HostXPCWire.makeMessage(.inboundControl)
        xpc_dictionary_set_uint64(tampered, "k", HostXPCWire.InboundControlKind.diagnosticsBundle.rawValue)
        xpc_dictionary_set_uint64(tampered, "a", 1)
        HostXPCWire.setString(tampered, "str", "viewer.log\n.hidden")
        #expect(HostXPCWire.decodeInboundControl(from: tampered) == nil)
        #endif

        // DiagnosticsWireCaps human-readable decoder includes videoGSC4 alongside diagnosticsBundle.
        let names = DiagnosticsWireCaps.names(for: WireCaps.diagnosticsBundle | WireCaps.videoGSC4)
        #expect(names == ["diagnosticsBundle", "videoGSC4"])
    }
}
