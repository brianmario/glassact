import ApplicationServices
import CoreGraphics
import CryptoKit
import Darwin
public import Foundation
public import GlassActCore

public enum DiagnosticsBundleError: LocalizedError, Equatable, Sendable {
    case busy
    case viewerLogsDisabled

    public var errorDescription: String? {
        switch self {
        case .busy:
            "Already assembling a diagnostics bundle."
        case .viewerLogsDisabled:
            "Diagnostics bundles are disabled on this host."
        }
    }
}

/// Static and environment metadata recorded in `manifest.json` inside a Host-assembled
/// diagnostics bundle (§13). Contains zero screen pixels, passwords, clipboard data, or keys.
public struct HostDiagnosticsMetadata: Codable, Equatable, Sendable {
    public struct DisplayInfo: Codable, Equatable, Sendable {
        public var displayID: UInt32
        public var widthPixels: Int
        public var heightPixels: Int
        public var refreshRateHz: Double
        public var isMain: Bool

        public init(displayID: UInt32, widthPixels: Int, heightPixels: Int, refreshRateHz: Double, isMain: Bool) {
            self.displayID = displayID
            self.widthPixels = widthPixels
            self.heightPixels = heightPixels
            self.refreshRateHz = refreshRateHz
            self.isMain = isMain
        }
    }

    public var appVersion: String
    public var appBuild: String
    public var buildSHA256Prefix: String?
    public var hardwareModel: String
    public var osVersion: String
    public var cpuCores: Int
    public var memoryGB: Int
    public var screenRecordingGranted: Bool
    public var accessibilityGranted: Bool
    public var usesSandboxedNetworkService: Bool
    public var surroundAudioDriverStatus: String
    public var displays: [DisplayInfo]

    public init(
        appVersion: String,
        appBuild: String,
        buildSHA256Prefix: String?,
        hardwareModel: String,
        osVersion: String,
        cpuCores: Int,
        memoryGB: Int,
        screenRecordingGranted: Bool,
        accessibilityGranted: Bool,
        usesSandboxedNetworkService: Bool,
        surroundAudioDriverStatus: String,
        displays: [DisplayInfo]
    ) {
        self.appVersion = appVersion
        self.appBuild = appBuild
        self.buildSHA256Prefix = buildSHA256Prefix
        self.hardwareModel = hardwareModel
        self.osVersion = osVersion
        self.cpuCores = cpuCores
        self.memoryGB = memoryGB
        self.screenRecordingGranted = screenRecordingGranted
        self.accessibilityGranted = accessibilityGranted
        self.usesSandboxedNetworkService = usesSandboxedNetworkService
        self.surroundAudioDriverStatus = surroundAudioDriverStatus
        self.displays = displays
    }

    public static func current(
        screenRecordingGranted: Bool? = nil,
        accessibilityGranted: Bool? = nil,
        usesSandboxedNetworkService: Bool = true,
        surroundAudioDriverStatus: String = "unknown"
    ) -> HostDiagnosticsMetadata {
        let resolvedScreenRec = screenRecordingGranted ?? CGPreflightScreenCaptureAccess()
        let resolvedAX = accessibilityGranted ?? AXIsProcessTrusted()
        let info = Bundle.main.infoDictionary
        let version = (info?["CFBundleShortVersionString"] as? String) ?? "dev"
        let build = (info?["CFBundleVersion"] as? String) ?? "0"
        var shaPrefix: String?
        if let exe = Bundle.main.executableURL,
           let data = try? Data(contentsOf: exe, options: .mappedIfSafe) {
            shaPrefix = SHA256.hash(data: data).prefix(6).map { String(format: "%02x", $0) }.joined()
        }
        return HostDiagnosticsMetadata(
            appVersion: version,
            appBuild: build,
            buildSHA256Prefix: shaPrefix,
            hardwareModel: sysctlString("hw.model"),
            osVersion: ProcessInfo.processInfo.operatingSystemVersionString,
            cpuCores: ProcessInfo.processInfo.activeProcessorCount,
            memoryGB: Int(ProcessInfo.processInfo.physicalMemory >> 30),
            screenRecordingGranted: resolvedScreenRec,
            accessibilityGranted: resolvedAX,
            usesSandboxedNetworkService: usesSandboxedNetworkService,
            surroundAudioDriverStatus: surroundAudioDriverStatus,
            displays: enumerateDisplays()
        )
    }

    private static func enumerateDisplays() -> [DisplayInfo] {
        var count: UInt32 = 0
        guard CGGetActiveDisplayList(0, nil, &count) == .success, count > 0 else { return [] }
        let cap = min(Int(count), 16)
        var ids = [CGDirectDisplayID](repeating: 0, count: cap)
        var actual: UInt32 = 0
        guard CGGetActiveDisplayList(UInt32(cap), &ids, &actual) == .success else { return [] }
        let mainID = CGMainDisplayID()
        return ids.prefix(Int(actual)).map { id in
            let mode = CGDisplayCopyDisplayMode(id)
            let w = mode?.pixelWidth ?? CGDisplayPixelsWide(id)
            let h = mode?.pixelHeight ?? CGDisplayPixelsHigh(id)
            let hz = mode?.refreshRate ?? 0
            return DisplayInfo(
                displayID: id,
                widthPixels: w,
                heightPixels: h,
                refreshRateHz: hz,
                isMain: id == mainID
            )
        }
    }

    private static func sysctlString(_ name: String) -> String {
        var size = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return "unknown" }
        var buf = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buf, &size, nil, 0) == 0 else { return "unknown" }
        return String(decoding: buf.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
}

/// Top-level `manifest.json` written inside every unified diagnostics `.zip` bundle (§13).
public struct HostDiagnosticsManifest: Codable, Equatable, Sendable {
    public var schemaVersion: Int
    public var createdAtUTC: String
    public var trigger: String
    public var wireVersion: UInt8
    public var viewerBundleNegotiated: Bool
    public var includedViewerFiles: [String]
    public var host: HostDiagnosticsMetadata

    public func encodeJSON() -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return (try? encoder.encode(self)) ?? Data("{}".utf8)
    }
}

/// Top-level `host-snapshot.json` written inside every unified diagnostics `.zip` bundle (§13).
/// Strictly pixel-free and keystroke-free (`heldKeyCount` records count only, never keycodes).
public struct HostDiagnosticsSnapshot: Codable, Equatable, Sendable {
    public var schemaVersion: Int
    public var capturedAtUTC: String
    public var phase: String
    public var isRunning: Bool
    public var isListening: Bool
    public var isRecording: Bool
    public var hasViewer: Bool
    public var peerSummary: String?
    public var sharesSystemAudio: Bool
    public var lockOnDisconnect: Bool
    public var rateLimit: String
    public var captureFPS: Int
    public var captureColorMode: String
    public var singleWindowMode: Bool
    public var screenLocked: Bool
    public var sessionOffScreen: Bool
    public var heldKeyCount: Int
    public var heldMouseButtonsMask: Int
    public var engine: HostEngine.DiagnosticsSnapshot?

    public func encodeJSON() -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        return (try? encoder.encode(self)) ?? Data("{}".utf8)
    }
}
