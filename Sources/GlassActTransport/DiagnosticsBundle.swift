import Compression
import CryptoKit
public import Foundation
import GlassActWire

/// Standard PKZIP (`.zip`) writer and reader backed purely by Apple's `Compression`
/// framework (`COMPRESSION_ZLIB` raw RFC 1951 DEFLATE) and IEEE 802.3 CRC-32.
/// Zero external processes, zero third-party dependencies, available on macOS 14.4+
/// and iPadOS 27+.
public enum ZipArchive {
    public enum ArchiveError: Error, Equatable, Sendable {
        case invalidEntryPath(String)
        case tooManyEntries(Int)
        case entryTooLarge(String, Int)
        case archiveTooLarge
        case corruptArchive(String)
        case crcMismatch(String)
    }

    public struct Entry: Sendable, Equatable {
        public var path: String
        public var data: Data
        public var modified: Date

        public init(path: String, data: Data, modified: Date = Date()) {
            self.path = path
            self.data = data
            self.modified = modified
        }
    }

    private static let localHeaderSignature: UInt32 = 0x0403_4B50
    private static let centralHeaderSignature: UInt32 = 0x0201_4B50
    private static let endOfCentralDirSignature: UInt32 = 0x0605_4B50
    /// General purpose bit 11: filename and comment are UTF-8 encoded.
    private static let utf8Flag: UInt16 = 0x0800
    /// Version made by: Unix (`3 << 8`) + PKZIP 2.0 (`20`).
    private static let versionMadeByUnix20: UInt16 = (3 << 8) | 20
    private static let versionNeeded20: UInt16 = 20
    /// Regular file with `0644` permissions inside the archive.
    private static let unixFileMode0644: UInt32 = 0o100644 << 16

    /// Precomputed IEEE 802.3 CRC-32 lookup table (`0xEDB88320`).
    private static let crcTable: [UInt32] = (0..<256).map { i in
        var c = UInt32(i)
        for _ in 0..<8 {
            c = (c & 1) != 0 ? (0xEDB8_8320 ^ (c >> 1)) : (c >> 1)
        }
        return c
    }

    public static func crc32(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFF_FFFF
        for byte in data {
            let idx = Int((crc ^ UInt32(byte)) & 0xFF)
            crc = crcTable[idx] ^ (crc >> 8)
        }
        return crc ^ 0xFFFF_FFFF
    }

    /// Validates that `path` is a safe relative archive path (`a/b/c.txt`, no leading `/`,
    /// no empty or `.`/`..` segments, no NUL/backslash).
    public static func isValidEntryPath(_ path: String) -> Bool {
        let utf8Len = path.utf8.count
        guard (1...1024).contains(utf8Len),
              !path.hasPrefix("/"),
              !path.hasSuffix("/"),
              !path.contains("\\"),
              !path.utf8.contains(0)
        else { return false }
        let parts = path.split(separator: "/", omittingEmptySubsequences: false)
        guard !parts.isEmpty else { return false }
        return parts.allSatisfy { part in
            !part.isEmpty && part != "." && part != ".."
        }
    }

    /// Builds an in-memory standard PKZIP archive from `entries`.
    public static func build(_ entries: [Entry]) throws -> Data {
        guard entries.count <= Int(UInt16.max) else {
            throw ArchiveError.tooManyEntries(entries.count)
        }

        struct CentralRecord {
            let nameBytes: [UInt8]
            let method: UInt16
            let dosTime: UInt16
            let dosDate: UInt16
            let crc: UInt32
            let compressedSize: UInt32
            let uncompressedSize: UInt32
            let localHeaderOffset: UInt32
        }

        var out = Data()
        var central: [CentralRecord] = []
        central.reserveCapacity(entries.count)

        for entry in entries {
            guard isValidEntryPath(entry.path) else {
                throw ArchiveError.invalidEntryPath(entry.path)
            }
            guard entry.data.count <= Int(UInt32.max) - 65_536 else {
                throw ArchiveError.entryTooLarge(entry.path, entry.data.count)
            }
            guard out.count <= Int(UInt32.max) - 65_536 else {
                throw ArchiveError.archiveTooLarge
            }

            let nameBytes = Array(entry.path.utf8)
            let crc = crc32(entry.data)
            let (dosDate, dosTime) = dosDateTime(entry.modified)
            let (method, payload) = compressPayload(entry.data)
            let localOffset = UInt32(out.count)
            let compSize = UInt32(payload.count)
            let uncompSize = UInt32(entry.data.count)

            // Local File Header (30 bytes + filename)
            out.appendLE32(localHeaderSignature)
            out.appendLE16(versionNeeded20)
            out.appendLE16(utf8Flag)
            out.appendLE16(method)
            out.appendLE16(dosTime)
            out.appendLE16(dosDate)
            out.appendLE32(crc)
            out.appendLE32(compSize)
            out.appendLE32(uncompSize)
            out.appendLE16(UInt16(nameBytes.count))
            out.appendLE16(0) // extra field length
            out.append(contentsOf: nameBytes)
            out.append(payload)

            central.append(CentralRecord(
                nameBytes: nameBytes,
                method: method,
                dosTime: dosTime,
                dosDate: dosDate,
                crc: crc,
                compressedSize: compSize,
                uncompressedSize: uncompSize,
                localHeaderOffset: localOffset
            ))
        }

        guard out.count <= Int(UInt32.max) else {
            throw ArchiveError.archiveTooLarge
        }
        let centralStart = UInt32(out.count)

        for rec in central {
            // Central Directory File Header (46 bytes + filename)
            out.appendLE32(centralHeaderSignature)
            out.appendLE16(versionMadeByUnix20)
            out.appendLE16(versionNeeded20)
            out.appendLE16(utf8Flag)
            out.appendLE16(rec.method)
            out.appendLE16(rec.dosTime)
            out.appendLE16(rec.dosDate)
            out.appendLE32(rec.crc)
            out.appendLE32(rec.compressedSize)
            out.appendLE32(rec.uncompressedSize)
            out.appendLE16(UInt16(rec.nameBytes.count))
            out.appendLE16(0) // extra field length
            out.appendLE16(0) // file comment length
            out.appendLE16(0) // disk number start
            out.appendLE16(0) // internal file attributes
            out.appendLE32(unixFileMode0644)
            out.appendLE32(rec.localHeaderOffset)
            out.append(contentsOf: rec.nameBytes)
        }

        let centralBytes = out.count - Int(centralStart)
        guard centralBytes <= Int(UInt32.max) else {
            throw ArchiveError.archiveTooLarge
        }

        // End of Central Directory Record (22 bytes)
        out.appendLE32(endOfCentralDirSignature)
        out.appendLE16(0) // number of this disk
        out.appendLE16(0) // disk with start of central directory
        out.appendLE16(UInt16(central.count))
        out.appendLE16(UInt16(central.count))
        out.appendLE32(UInt32(centralBytes))
        out.appendLE32(centralStart)
        out.appendLE16(0) // comment length
        return out
    }

    /// Extracts all entries from a standard non-ZIP64 PKZIP archive (Store `0` and Deflate `8`),
    /// verifying CRC-32 and path safety. Primarily used by unit tests to verify generated bundles.
    public static func extract(_ archive: Data, maxUncompressedBytes: Int = 64 << 20) throws -> [String: Data] {
        guard archive.count >= 22 else {
            throw ArchiveError.corruptArchive("archive shorter than EOCD")
        }
        // Locate End of Central Directory record (no comment or <= 64 KB comment).
        let minEOCD = max(0, archive.count - 22 - 65_535)
        var eocdOffset: Int?
        var pos = archive.count - 22
        while pos >= minEOCD {
            if archive.readLE32(at: pos) == endOfCentralDirSignature {
                let commentLen = Int(archive.readLE16(at: pos + 20))
                if pos + 22 + commentLen == archive.count {
                    eocdOffset = pos
                    break
                }
            }
            pos -= 1
        }
        guard let eocd = eocdOffset else {
            throw ArchiveError.corruptArchive("missing EOCD signature")
        }

        let entryCount = Int(archive.readLE16(at: eocd + 10))
        let centralSize = Int(archive.readLE32(at: eocd + 12))
        let centralOffset = Int(archive.readLE32(at: eocd + 16))
        guard centralOffset >= 0, centralSize >= 0, centralOffset + centralSize <= eocd else {
            throw ArchiveError.corruptArchive("central directory out of bounds")
        }

        var cursor = centralOffset
        let centralEnd = centralOffset + centralSize
        var result: [String: Data] = [:]
        var totalOut = 0

        for _ in 0..<entryCount {
            guard cursor + 46 <= centralEnd,
                  archive.readLE32(at: cursor) == centralHeaderSignature else {
                throw ArchiveError.corruptArchive("bad central directory header")
            }
            let method = archive.readLE16(at: cursor + 10)
            let expectedCRC = archive.readLE32(at: cursor + 16)
            let compSize = Int(archive.readLE32(at: cursor + 20))
            let uncompSize = Int(archive.readLE32(at: cursor + 24))
            let nameLen = Int(archive.readLE16(at: cursor + 28))
            let extraLen = Int(archive.readLE16(at: cursor + 30))
            let commentLen = Int(archive.readLE16(at: cursor + 32))
            let localOffset = Int(archive.readLE32(at: cursor + 42))

            let headerEnd = cursor + 46 + nameLen + extraLen + commentLen
            guard headerEnd <= centralEnd else {
                throw ArchiveError.corruptArchive("truncated central header variable fields")
            }
            let nameData = archive.subdata(in: (cursor + 46)..<(cursor + 46 + nameLen))
            guard let path = String(data: nameData, encoding: .utf8), isValidEntryPath(path) else {
                throw ArchiveError.corruptArchive("invalid entry path")
            }
            cursor = headerEnd

            guard uncompSize >= 0, compSize >= 0,
                  totalOut + uncompSize <= maxUncompressedBytes else {
                throw ArchiveError.corruptArchive("uncompressed size exceeds cap")
            }
            totalOut += uncompSize

            guard localOffset >= 0, localOffset + 30 <= centralOffset,
                  archive.readLE32(at: localOffset) == localHeaderSignature else {
                throw ArchiveError.corruptArchive("bad local header offset")
            }
            let localNameLen = Int(archive.readLE16(at: localOffset + 26))
            let localExtraLen = Int(archive.readLE16(at: localOffset + 28))
            let dataStart = localOffset + 30 + localNameLen + localExtraLen
            let dataEnd = dataStart + compSize
            guard dataEnd <= centralOffset else {
                throw ArchiveError.corruptArchive("compressed data out of bounds")
            }
            let compSlice = archive.subdata(in: dataStart..<dataEnd)
            let decoded: Data
            switch method {
            case 0:
                guard compSize == uncompSize else {
                    throw ArchiveError.corruptArchive("store size mismatch")
                }
                decoded = compSlice
            case 8:
                if uncompSize == 0 {
                    decoded = Data()
                } else {
                    var outBuf = Data(count: uncompSize)
                    let written = outBuf.withUnsafeMutableBytes { dstPtr -> Int in
                        compSlice.withUnsafeBytes { srcPtr -> Int in
                            guard let dst = dstPtr.baseAddress?.assumingMemoryBound(to: UInt8.self),
                                  let src = srcPtr.baseAddress?.assumingMemoryBound(to: UInt8.self)
                            else { return 0 }
                            return compression_decode_buffer(dst, uncompSize, src, compSlice.count, nil, COMPRESSION_ZLIB)
                        }
                    }
                    guard written == uncompSize else {
                        throw ArchiveError.corruptArchive("deflate decode length mismatch (\(written) != \(uncompSize))")
                    }
                    decoded = outBuf
                }
            default:
                throw ArchiveError.corruptArchive("unsupported compression method \(method)")
            }
            guard crc32(decoded) == expectedCRC else {
                throw ArchiveError.crcMismatch(path)
            }
            result[path] = decoded
        }
        return result
    }

    private static func compressPayload(_ data: Data) -> (method: UInt16, payload: Data) {
        guard data.count >= 32 else { return (0, data) }
        var dstBuf = Data(count: data.count)
        let encoded = dstBuf.withUnsafeMutableBytes { dstPtr -> Int in
            data.withUnsafeBytes { srcPtr -> Int in
                guard let dst = dstPtr.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let src = srcPtr.baseAddress?.assumingMemoryBound(to: UInt8.self)
                else { return 0 }
                // Output buffer capped at `data.count - 1`: if raw DEFLATE is not strictly smaller,
                // `compression_encode_buffer` returns 0 and we store uncompressed (method 0).
                return compression_encode_buffer(dst, data.count - 1, src, data.count, nil, COMPRESSION_ZLIB)
            }
        }
        if encoded > 0 && encoded < data.count {
            dstBuf.removeSubrange(encoded..<dstBuf.count)
            return (8, dstBuf)
        }
        return (0, data)
    }

    private static func dosDateTime(_ date: Date) -> (date: UInt16, time: UInt16) {
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = TimeZone(secondsFromGMT: 0) ?? .gmt
        let c = cal.dateComponents([.year, .month, .day, .hour, .minute, .second], from: date)
        let year = min(max(c.year ?? 1980, 1980), 2107) - 1980
        let month = min(max(c.month ?? 1, 1), 12)
        let day = min(max(c.day ?? 1, 1), 31)
        let hour = min(max(c.hour ?? 0, 0), 23)
        let minute = min(max(c.minute ?? 0, 0), 59)
        let second = min(max((c.second ?? 0) / 2, 0), 29)
        let dosDate = UInt16((year << 9) | (month << 5) | day)
        let dosTime = UInt16((hour << 11) | (minute << 5) | second)
        return (dosDate, dosTime)
    }
}

private extension Data {
    mutating func appendLE16(_ value: UInt16) {
        var le = value.littleEndian
        Swift.withUnsafeBytes(of: &le) { append(contentsOf: $0) }
    }

    mutating func appendLE32(_ value: UInt32) {
        var le = value.littleEndian
        Swift.withUnsafeBytes(of: &le) { append(contentsOf: $0) }
    }

    func readLE16(at offset: Int) -> UInt16 {
        UInt16(self[offset]) | (UInt16(self[offset + 1]) << 8)
    }

    func readLE32(at offset: Int) -> UInt32 {
        UInt32(self[offset])
            | (UInt32(self[offset + 1]) << 8)
            | (UInt32(self[offset + 2]) << 16)
            | (UInt32(self[offset + 3]) << 24)
    }
}

// MARK: - Host Rolling Status Log (`host-<UTC>.log`)

/// Bounded rolling Host status and session log (`~/Library/Logs/Glass Act/host-<UTC>.log`, `0600`)
/// plus an in-memory ring buffer so unified diagnostics bundles always carry the Host's timeline
/// without requiring admin `/usr/bin/log` access (§13).
public final class HostStatusLog: @unchecked Sendable {
    public static let maxFiles = 20
    public static let maxTotalBytes = 32 << 20
    public static let maxRingLines = 600

    public let directory: URL
    public let url: URL?
    private let queue = DispatchQueue(label: "glassact.host.statuslog", qos: .utility)
    private var handle: FileHandle?
    private var closed = false
    private var ring: [String] = []
    private let startDate = Date()

    /// `persistToDisk == false` keeps only the in-memory ring buffer (default for unit tests).
    public init(directory: URL = AppPaths.logsDirectoryURL, persistToDisk: Bool = true) {
        self.directory = directory
        if persistToDisk {
            try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            Self.pruneOldLogs(in: directory)
            let stamp = Self.fileStampFormatter().string(from: startDate)
            let fileURL = directory.appendingPathComponent("host-\(stamp).log")
            FileManager.default.createFile(
                atPath: fileURL.path,
                contents: nil,
                attributes: [.posixPermissions: 0o600]
            )
            self.url = fileURL
            self.handle = try? FileHandle(forWritingTo: fileURL)
        } else {
            self.url = nil
            self.handle = nil
        }
    }

    public func record(_ kind: String, _ message: String) {
        let now = Date()
        let wall = ISO8601DateFormatter().string(from: now)
        let elapsed = now.timeIntervalSince(startDate)
        let clean = message.replacingOccurrences(of: "\n", with: " ")
        let line = String(format: "t=%.3f wall=%@ %@ %@", elapsed, wall, kind, clean)
        queue.async { [self] in
            if ring.count >= Self.maxRingLines {
                ring.removeFirst(ring.count - Self.maxRingLines + 1)
            }
            ring.append(line)
            guard !closed, let handle else { return }
            try? handle.write(contentsOf: Data((line + "\n").utf8))
        }
    }

    /// Flushes disk writes and returns the in-memory ring buffer as UTF-8 bytes.
    public func flushAndSnapshot() -> Data {
        queue.sync {
            if !closed {
                try? handle?.synchronize()
            }
            if ring.isEmpty { return Data() }
            return Data((ring.joined(separator: "\n") + "\n").utf8)
        }
    }

    public func close() {
        queue.sync {
            closed = true
            try? handle?.close()
            handle = nil
        }
    }

    /// Recent `host-*.log` files in `directory`, newest first.
    public func recentLogFiles(limit: Int = 5) -> [URL] {
        let fm = FileManager.default
        let keys: [URLResourceKey] = [.contentModificationDateKey, .isRegularFileKey]
        guard let urls = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: keys) else {
            return []
        }
        return urls
            .filter { Self.isHostLogFileName($0.lastPathComponent) }
            .compactMap { u -> (URL, Date)? in
                guard let v = try? u.resourceValues(forKeys: Set(keys)), v.isRegularFile == true else { return nil }
                return (u, v.contentModificationDate ?? .distantPast)
            }
            .sorted { $0.1 > $1.1 }
            .prefix(limit)
            .map(\.0)
    }

    public static func isHostLogFileName(_ name: String) -> Bool {
        name.hasPrefix("host-") && name.hasSuffix(".log") && ControlMessage.isSafeLogName(name)
    }

    private static func pruneOldLogs(in directory: URL) {
        let fm = FileManager.default
        let keys: [URLResourceKey] = [.contentModificationDateKey, .fileSizeKey, .isRegularFileKey]
        guard let urls = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: keys) else { return }
        var files = urls.compactMap { u -> (url: URL, date: Date, size: Int)? in
            guard isHostLogFileName(u.lastPathComponent),
                  let v = try? u.resourceValues(forKeys: Set(keys)), v.isRegularFile == true else { return nil }
            return (u, v.contentModificationDate ?? .distantPast, v.fileSize ?? 0)
        }
        files.sort { $0.date < $1.date }
        var count = files.count
        var bytes = files.reduce(0) { $0 + $1.size }
        for file in files where count + 1 > maxFiles || bytes > maxTotalBytes {
            try? fm.removeItem(at: file.url)
            count -= 1
            bytes -= file.size
        }
    }

    private static func fileStampFormatter() -> DateFormatter {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss"
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(secondsFromGMT: 0)
        return f
    }
}

// MARK: - Unified Host-Assembled Diagnostics Bundle Store

/// Packages Host and Viewer telemetry, rolling logs, and MetricKit crash reports into
/// a single bounded `.zip` archive under `~/Library/Logs/Glass Act/Diagnostics/` (§13).
///
/// Privacy & safety invariants:
/// - Zero screen pixels, zero clipboard contents, zero passwords, zero typed keystrokes.
/// - Bounded on disk (`maxBundles = 20`, `maxTotalBytes = 128 MB`) and per archive
///   (`maxUncompressedBytes = 48 MB`), since any approved connected Viewer can request one.
public struct DiagnosticsBundleStore: Sendable {
    public static let folderName = "Diagnostics"
    public static let maxBundles = 20
    public static let maxTotalBytes = 128 << 20
    public static let maxSingleFileBytes = 16 << 20
    public static let maxUncompressedBytes = 48 << 20
    public static let agentAuditTailBytes = 64 << 10

    public let directory: URL

    public init(directory: URL = AppPaths.logsDirectoryURL.appendingPathComponent(Self.folderName, isDirectory: true)) {
        self.directory = directory
    }

    public struct SavedBundle: Sendable, Equatable {
        public let url: URL
        public let name: String
        public let byteCount: Int
        public let entryCount: Int
        public let includesViewerSnapshot: Bool
    }

    /// Existing `.zip` bundles in `directory`, newest first.
    public func bundles() -> [URL] {
        let fm = FileManager.default
        let keys: [URLResourceKey] = [.contentModificationDateKey, .isRegularFileKey]
        guard let urls = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: keys) else {
            return []
        }
        return urls
            .filter { $0.lastPathComponent.hasPrefix("glassact-diagnostics-") && $0.pathExtension == "zip" }
            .compactMap { u -> (URL, Date)? in
                guard let v = try? u.resourceValues(forKeys: Set(keys)), v.isRegularFile == true else { return nil }
                return (u, v.contentModificationDate ?? .distantPast)
            }
            .sorted { $0.1 > $1.1 }
            .map(\.0)
    }

    /// Assembles and atomically writes a unified diagnostics `.zip` bundle.
    public func save(
        trigger: String,
        timestamp: Date = Date(),
        manifestJSON: Data,
        hostSnapshotJSON: Data,
        hostEventsLog: Data,
        hostLogFiles: [URL] = [],
        hostCrashReports: [URL] = [],
        agentAuditLog: URL? = nil,
        viewerFiles: [URL] = []
    ) throws -> SavedBundle {
        let stamp = Self.utcStamp(timestamp)
        let digestInput = manifestJSON + hostSnapshotJSON + Data(stamp.utf8) + Data(trigger.utf8)
        let shortHash = SHA256.hash(data: digestInput).prefix(3).map { String(format: "%02x", $0) }.joined()
        let rootPrefix = "glassact-diagnostics-\(stamp)-\(shortHash)"
        let archiveName = "\(rootPrefix).zip"

        var entries: [ZipArchive.Entry] = []
        var usedBytes = 0
        var seenPaths: Set<String> = []
        var includesViewerSnapshot = false

        func appendEntry(relativePath: String, data: Data, modified: Date = timestamp) {
            guard data.count <= Self.maxSingleFileBytes,
                  usedBytes + data.count <= Self.maxUncompressedBytes else { return }
            let fullPath = "\(rootPrefix)/\(relativePath)"
            guard ZipArchive.isValidEntryPath(fullPath), seenPaths.insert(fullPath).inserted else { return }
            entries.append(ZipArchive.Entry(path: fullPath, data: data, modified: modified))
            usedBytes += data.count
        }

        appendEntry(relativePath: "manifest.json", data: manifestJSON)
        appendEntry(relativePath: "host-snapshot.json", data: hostSnapshotJSON)
        if !hostEventsLog.isEmpty {
            appendEntry(relativePath: "host-events.log", data: hostEventsLog)
        }

        for fileURL in hostLogFiles.prefix(5) {
            let name = fileURL.lastPathComponent
            guard ControlMessage.isSafeLogName(name),
                  let data = Self.readBounded(fileURL, maxBytes: Self.maxSingleFileBytes) else { continue }
            appendEntry(relativePath: "host-logs/\(name)", data: data, modified: Self.modDate(fileURL, fallback: timestamp))
        }

        for reportURL in hostCrashReports.prefix(20) {
            let name = reportURL.lastPathComponent
            guard ControlMessage.isSafeLogName(name),
                  let data = Self.readBounded(reportURL, maxBytes: Self.maxSingleFileBytes) else { continue }
            appendEntry(relativePath: "host-crash-reports/\(name)", data: data,
                        modified: Self.modDate(reportURL, fallback: timestamp))
        }

        if let auditURL = agentAuditLog,
           let tail = Self.readTail(auditURL, maxBytes: Self.agentAuditTailBytes),
           !tail.isEmpty {
            appendEntry(relativePath: "agent-audit-tail.log", data: tail,
                        modified: Self.modDate(auditURL, fallback: timestamp))
        }

        for viewerURL in viewerFiles.prefix(ControlMessage.maxDiagnosticsBundleFiles) {
            let name = viewerURL.lastPathComponent
            guard ControlMessage.isSafeLogName(name),
                  let data = Self.readBounded(viewerURL, maxBytes: Self.maxSingleFileBytes) else { continue }
            if name == "viewer-snapshot.json" {
                includesViewerSnapshot = true
            }
            let subdir = (name.hasPrefix("viewer-") && name.hasSuffix(".json") && name != "viewer-snapshot.json")
                ? "viewer-crash-reports"
                : "viewer"
            appendEntry(relativePath: "\(subdir)/\(name)", data: data,
                        modified: Self.modDate(viewerURL, fallback: timestamp))
        }

        let archiveBytes = try ZipArchive.build(entries)
        try FileManager.default.createDirectory(
            at: directory,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        makeRoom(for: archiveBytes.count, replacing: archiveName)

        let outURL = directory.appendingPathComponent(archiveName)
        try archiveBytes.write(to: outURL, options: .atomic)
        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: outURL.path)

        return SavedBundle(
            url: outURL,
            name: archiveName,
            byteCount: archiveBytes.count,
            entryCount: entries.count,
            includesViewerSnapshot: includesViewerSnapshot
        )
    }

    private func makeRoom(for incomingBytes: Int, replacing name: String) {
        let fm = FileManager.default
        let keys: [URLResourceKey] = [.contentModificationDateKey, .fileSizeKey, .isRegularFileKey]
        guard let urls = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: keys) else { return }
        var files = urls.compactMap { u -> (url: URL, date: Date, size: Int)? in
            guard u.lastPathComponent != name,
                  u.lastPathComponent.hasPrefix("glassact-diagnostics-"),
                  u.pathExtension == "zip",
                  let v = try? u.resourceValues(forKeys: Set(keys)), v.isRegularFile == true else { return nil }
            return (u, v.contentModificationDate ?? .distantPast, v.fileSize ?? 0)
        }
        files.sort { $0.date < $1.date }
        var count = files.count
        var bytes = files.reduce(0) { $0 + $1.size }
        for file in files where count + 1 > Self.maxBundles || bytes + incomingBytes > Self.maxTotalBytes {
            try? fm.removeItem(at: file.url)
            count -= 1
            bytes -= file.size
        }
    }

    private static func readBounded(_ url: URL, maxBytes: Int) -> Data? {
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              values.isRegularFile == true,
              let size = values.fileSize, size >= 0, size <= maxBytes else {
            return nil
        }
        return try? Data(contentsOf: url)
    }

    private static func readTail(_ url: URL, maxBytes: Int) -> Data? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        guard let end = try? handle.seekToEnd() else { return nil }
        let start = end > UInt64(maxBytes) ? end - UInt64(maxBytes) : 0
        try? handle.seek(toOffset: start)
        return try? handle.readToEnd()
    }

    private static func modDate(_ url: URL, fallback: Date) -> Date {
        (try? url.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? fallback
    }

    private static func utcStamp(_ date: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd-HHmmss'Z'"
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = TimeZone(secondsFromGMT: 0)
        return f.string(from: date)
    }
}

/// Human-readable decoder of `WireCaps` bitmasks for diagnostic snapshots.
public enum DiagnosticsWireCaps {
    private static let table: [(UInt32, String)] = [
        (WireCaps.videoHEVC, "videoHEVC"),
        (WireCaps.videoAV1, "videoAV1"),
        (WireCaps.deliveryReports, "deliveryReports"),
        (WireCaps.smoothnessPreference, "smoothnessPreference"),
        (WireCaps.cursor, "cursor"),
        (WireCaps.geometryFinal, "geometryFinal"),
        (WireCaps.windowList, "windowList"),
        (WireCaps.videoAV1GlassAct, "videoAV1GlassAct"),
        (WireCaps.videoReducedFrames, "videoReducedFrames"),
        (WireCaps.logUpload, "logUpload"),
        (WireCaps.virtualDisplay, "virtualDisplay"),
        (WireCaps.agentControl, "agentControl"),
        (WireCaps.hostDisplaySize, "hostDisplaySize"),
        (WireCaps.lossyTiles, "lossyTiles"),
        (WireCaps.highRefresh, "highRefresh"),
        (WireCaps.systemAudio, "systemAudio"),
        (WireCaps.audioOpus, "audioOpus"),
        (WireCaps.colorP3, "colorP3"),
        (WireCaps.color10Bit, "color10Bit"),
        (WireCaps.colorHDR, "colorHDR"),
        (WireCaps.audioOpus51, "audioOpus51"),
        (WireCaps.audioOpus71, "audioOpus71"),
        (WireCaps.audioEnhanced, "audioEnhanced"),
        (WireCaps.videoAV1_10Bit, "videoAV1_10Bit"),
        (WireCaps.audioRedundancy, "audioRedundancy"),
        (WireCaps.webpl10, "webpl10"),
        (WireCaps.videoMultiRegion, "videoMultiRegion"),
        (WireCaps.diagnosticsBundle, "diagnosticsBundle"),
        (WireCaps.videoGSC4, "videoGSC4"),
        (WireCaps.displayList, "displayList"),
    ]

    public static func names(for mask: UInt32) -> [String] {
        table.compactMap { (bit, name) in mask & bit != 0 ? name : nil }
    }

    public static func hex(_ mask: UInt32) -> String {
        String(format: "0x%08x", mask)
    }
}
