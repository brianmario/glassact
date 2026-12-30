package import CoreAudio
public import Foundation

/// Constants shared with `GlassActAudio.driver` (`Sources/GlassActAudioDriverC/include/glassact_audio_driver.h`).
/// `ShareTests` asserts byte-for-byte parity between these constants and the C header.
public enum VirtualAudioDriverConstants {
    public static let defaultBundleID = "app.glassact.audio-driver"
    public static let deviceUID = "app.glassact.audio-driver.device"
    public static let deviceModelUID = "app.glassact.audio-driver.model"
    public static let deviceName = "Glass Act Audio"
    public static let manufacturer = "Glass Act"
    public static let factoryUUID = "7B5C2F1E-9A40-4D3B-8E6A-476C61737341"

    public static let embeddedRelativePath = "Contents/Library/Audio/Plug-Ins/HAL/GlassActAudio.driver"
    public static let installedURL = URL(fileURLWithPath: "/Library/Audio/Plug-Ins/HAL/GlassActAudio.driver")

    package static let configPropertySelector: AudioObjectPropertySelector = 0x67616367 // 'gacg'
    package static let configProtocolVersion: Int32 = 1
    package static let sampleRate: Double = 48_000

    package static let configKeyActive = "active"
    package static let configKeyChannels = "channels"
    package static let configKeyVersion = "version"
    package static let configKeyDeviceUID = "deviceUID"
    package static let configKeyIORunning = "ioRunning"

    /// Derives the expected plug-in bundle ID from the bundled driver's `Info.plist`,
    /// falling back to the Host bundle prefix or `defaultBundleID`.
    public static func driverBundleID(forHostBundleURL hostBundleURL: URL = Bundle.main.bundleURL) -> String {
        let embedded = hostBundleURL.appendingPathComponent(embeddedRelativePath, isDirectory: true)
        if let info = readBundleInfo(at: embedded), !info.bundleID.isEmpty {
            return info.bundleID
        }
        if let installed = readBundleInfo(at: installedURL), !installed.bundleID.isEmpty {
            return installed.bundleID
        }
        if let hostID = Bundle.main.bundleIdentifier, hostID.hasSuffix(".host") {
            return String(hostID.dropLast(5)) + ".audio-driver"
        }
        return defaultBundleID
    }

    package struct BundleInfo: Equatable, Sendable {
        package let bundleID: String
        package let shortVersion: String
        package let buildVersion: String
    }

    package static func readBundleInfo(at driverURL: URL) -> BundleInfo? {
        let plistURL = driverURL.appendingPathComponent("Contents/Info.plist")
        guard let data = try? Data(contentsOf: plistURL),
              let dict = try? PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any] else {
            return nil
        }
        let bundleID = dict["CFBundleIdentifier"] as? String ?? ""
        let shortVersion = dict["CFBundleShortVersionString"] as? String ?? ""
        let buildVersion = dict["CFBundleVersion"] as? String ?? ""
        guard !bundleID.isEmpty else { return nil }
        return BundleInfo(bundleID: bundleID, shortVersion: shortVersion, buildVersion: buildVersion)
    }
}

/// Snapshot of `kGlassActAudioPropertyConfig` read from `GlassActAudio.driver`.
package struct VirtualAudioDriverConfig: Equatable, Sendable {
    package var active: Bool
    package var channels: Int
    package var version: Int32
    package var deviceUID: String
    package var ioRunning: Bool

    package init(active: Bool, channels: Int, version: Int32 = VirtualAudioDriverConstants.configProtocolVersion,
                 deviceUID: String = VirtualAudioDriverConstants.deviceUID, ioRunning: Bool = false) {
        self.active = active
        self.channels = channels
        self.version = version
        self.deviceUID = deviceUID
        self.ioRunning = ioRunning
    }
}

/// Installation & load status of `GlassActAudio.driver` for the Host’s settings and surround negotiation.
public enum VirtualAudioDriverStatus: Equatable, Sendable {
    /// No embedded `GlassActAudio.driver` in this executable (e.g., CLI or test binary).
    case notBundled
    /// Bundled inside `Host.app`, not installed in `/Library/Audio/Plug-Ins/HAL`.
    case notInstalled
    /// Present on disk in `/Library/Audio/Plug-Ins/HAL`, but `coreaudiod` has not loaded it yet.
    case installedNotLoaded(version: String)
    /// Installed on disk, but its version or build differs from the version embedded in `Host.app`.
    case updateAvailable(installedVersion: String, bundledVersion: String)
    /// Installed, version-matched, and loaded in `coreaudiod` — ready for 5.1 / 7.1 surround capture.
    case ready(version: String)

    /// True whenever the driver is installed on disk (even if outdated or awaiting reload).
    public var isInstalledOnDisk: Bool {
        switch self {
        case .notBundled, .notInstalled: false
        case .installedNotLoaded, .updateAvailable, .ready: true
        }
    }
}

/// Errors returned by `VirtualAudioDriverInstaller`.
public enum VirtualAudioDriverError: Error, Equatable, Sendable, LocalizedError {
    case notBundled
    case invalidBundle(String)
    case cancelled
    case commandFailed(String)

    public var errorDescription: String? {
        switch self {
        case .notBundled:
            "GlassActAudio.driver is not embedded in this build of Glass Act Host."
        case .invalidBundle(let reason):
            "Embedded audio driver bundle is invalid: \(reason)"
        case .cancelled:
            "Administrator authorization was cancelled."
        case .commandFailed(let detail):
            detail
        }
    }
}

/// Output device descriptor returned by `VirtualAudioHAL.allOutputDevices()`.
package struct VirtualAudioOutputDevice: Equatable, Sendable {
    package let id: AudioObjectID
    package let uid: String

    package init(id: AudioObjectID, uid: String) {
        self.id = id
        self.uid = uid
    }
}

/// Abstraction over Core Audio HAL calls so driver orchestration, crash-safe output
/// persistence, and `HostShareServer` surround negotiation can be tested deterministically
/// without requiring physical audio hardware or `/Library/Audio/Plug-Ins/HAL` privileges.
package protocol VirtualAudioHAL: AnyObject, Sendable {
    func plugInObjectID(bundleID: String) -> AudioObjectID?
    func readDriverConfig(plugInID: AudioObjectID) -> VirtualAudioDriverConfig?
    @discardableResult
    func writeDriverConfig(plugInID: AudioObjectID, active: Bool, channels: Int) -> OSStatus
    func deviceObjectID(uid: String) -> AudioObjectID?
    func deviceOutputChannelCount(deviceID: AudioObjectID) -> Int?
    func defaultOutputDeviceID() -> AudioObjectID?
    func deviceUID(deviceID: AudioObjectID) -> String?
    @discardableResult
    func setDefaultOutputDevice(deviceID: AudioObjectID) -> OSStatus
    func allOutputDevices() -> [VirtualAudioOutputDevice]
    func waitForDevice(uid: String, channels: Int, timeout: TimeInterval) -> AudioObjectID?
    func observePlugInListChanges(on queue: DispatchQueue, handler: @escaping @Sendable () -> Void) -> (@Sendable () -> Void)?
}

/// Live macOS Core Audio HAL implementation (macOS 14.4+, zero deprecated HAL APIs).
package final class SystemVirtualAudioHAL: VirtualAudioHAL, @unchecked Sendable {
    package init() {}

    package func plugInObjectID(bundleID: String) -> AudioObjectID? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyTranslateBundleIDToPlugIn,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfBundleID: CFString = bundleID as CFString
        var plugInID: AudioObjectID = kAudioObjectUnknown
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        let status: OSStatus = withUnsafePointer(to: &cfBundleID) { qualPtr in
            AudioObjectGetPropertyData(
                AudioObjectID(kAudioObjectSystemObject),
                &address,
                UInt32(MemoryLayout<CFString>.size),
                qualPtr,
                &size,
                &plugInID
            )
        }
        guard status == noErr, plugInID != kAudioObjectUnknown else { return nil }
        return plugInID
    }

    package func readDriverConfig(plugInID: AudioObjectID) -> VirtualAudioDriverConfig? {
        var address = AudioObjectPropertyAddress(
            mSelector: VirtualAudioDriverConstants.configPropertySelector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var rawPlist: Unmanaged<CFPropertyList>?
        var size = UInt32(MemoryLayout<Unmanaged<CFPropertyList>?>.size)
        let status = AudioObjectGetPropertyData(plugInID, &address, 0, nil, &size, &rawPlist)
        guard status == noErr, let cfPlist = rawPlist?.takeRetainedValue(),
              let dict = cfPlist as? [String: Any] else {
            return nil
        }
        guard let active = dict[VirtualAudioDriverConstants.configKeyActive] as? Bool,
              let channels = (dict[VirtualAudioDriverConstants.configKeyChannels] as? NSNumber)?.intValue,
              let version = (dict[VirtualAudioDriverConstants.configKeyVersion] as? NSNumber)?.int32Value else {
            return nil
        }
        let deviceUID = dict[VirtualAudioDriverConstants.configKeyDeviceUID] as? String
            ?? VirtualAudioDriverConstants.deviceUID
        let ioRunning = dict[VirtualAudioDriverConstants.configKeyIORunning] as? Bool ?? false
        return VirtualAudioDriverConfig(
            active: active,
            channels: channels,
            version: version,
            deviceUID: deviceUID,
            ioRunning: ioRunning
        )
    }

    @discardableResult
    package func writeDriverConfig(plugInID: AudioObjectID, active: Bool, channels: Int) -> OSStatus {
        var address = AudioObjectPropertyAddress(
            mSelector: VirtualAudioDriverConstants.configPropertySelector,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let dict: NSDictionary = [
            VirtualAudioDriverConstants.configKeyActive: NSNumber(value: active),
            VirtualAudioDriverConstants.configKeyChannels: NSNumber(value: Int32(channels)),
        ]
        var plist: CFPropertyList = dict
        return withUnsafePointer(to: &plist) { dataPtr in
            AudioObjectSetPropertyData(
                plugInID,
                &address,
                0,
                nil,
                UInt32(MemoryLayout<CFPropertyList>.size),
                dataPtr
            )
        }
    }

    package func deviceObjectID(uid: String) -> AudioObjectID? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyTranslateUIDToDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfUID: CFString = uid as CFString
        var deviceID: AudioObjectID = kAudioObjectUnknown
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        let status: OSStatus = withUnsafePointer(to: &cfUID) { qualPtr in
            AudioObjectGetPropertyData(
                AudioObjectID(kAudioObjectSystemObject),
                &address,
                UInt32(MemoryLayout<CFString>.size),
                qualPtr,
                &size,
                &deviceID
            )
        }
        guard status == noErr, deviceID != kAudioObjectUnknown else { return nil }
        return deviceID
    }

    package func deviceOutputChannelCount(deviceID: AudioObjectID) -> Int? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreamConfiguration,
            mScope: kAudioObjectPropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        var byteSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(deviceID, &address, 0, nil, &byteSize) == noErr,
              byteSize >= UInt32(MemoryLayout<UInt32>.size) else {
            return nil
        }
        let raw = UnsafeMutableRawPointer.allocate(
            byteCount: Int(byteSize),
            alignment: MemoryLayout<AudioBufferList>.alignment
        )
        defer { raw.deallocate() }
        var actualSize = byteSize
        guard AudioObjectGetPropertyData(deviceID, &address, 0, nil, &actualSize, raw) == noErr else {
            return nil
        }
        let abl = UnsafeMutableAudioBufferListPointer(raw.assumingMemoryBound(to: AudioBufferList.self))
        var channels = 0
        for buffer in abl {
            channels += Int(buffer.mNumberChannels)
        }
        return channels
    }

    package func defaultOutputDeviceID() -> AudioObjectID? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var deviceID: AudioObjectID = kAudioObjectUnknown
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &deviceID) == noErr,
              deviceID != kAudioObjectUnknown else {
            return nil
        }
        return deviceID
    }

    package func deviceUID(deviceID: AudioObjectID) -> String? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceUID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var rawUID: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(deviceID, &address, 0, nil, &size, &rawUID) == noErr,
              let uid = rawUID?.takeRetainedValue() as String?, !uid.isEmpty else {
            return nil
        }
        return uid
    }

    @discardableResult
    package func setDefaultOutputDevice(deviceID: AudioObjectID) -> OSStatus {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var id = deviceID
        return AudioObjectSetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            0,
            nil,
            UInt32(MemoryLayout<AudioObjectID>.size),
            &id
        )
    }

    package func allOutputDevices() -> [VirtualAudioOutputDevice] {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var byteSize: UInt32 = 0
        guard AudioObjectGetPropertyDataSize(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &byteSize) == noErr,
              byteSize >= UInt32(MemoryLayout<AudioObjectID>.size) else {
            return []
        }
        let count = Int(byteSize) / MemoryLayout<AudioObjectID>.stride
        var ids = [AudioObjectID](repeating: kAudioObjectUnknown, count: count)
        var actualSize = byteSize
        let status = ids.withUnsafeMutableBytes { buf -> OSStatus in
            guard let base = buf.baseAddress else { return kAudioHardwareUnspecifiedError }
            return AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &actualSize, base)
        }
        guard status == noErr else { return [] }
        let actualCount = Int(actualSize) / MemoryLayout<AudioObjectID>.stride
        var result: [VirtualAudioOutputDevice] = []
        result.reserveCapacity(actualCount)
        for i in 0..<actualCount {
            let id = ids[i]
            guard id != kAudioObjectUnknown,
                  let ch = deviceOutputChannelCount(deviceID: id), ch > 0,
                  let uid = deviceUID(deviceID: id) else {
                continue
            }
            result.append(VirtualAudioOutputDevice(id: id, uid: uid))
        }
        return result
    }

    package func waitForDevice(uid: String, channels: Int, timeout: TimeInterval) -> AudioObjectID? {
        if let id = deviceObjectID(uid: uid), deviceOutputChannelCount(deviceID: id) == channels {
            return id
        }
        let deadline = Date().addingTimeInterval(max(0, timeout))
        let sema = DispatchSemaphore(value: 0)
        let queue = DispatchQueue(label: "glassact.host.audio.hal-wait")
        var devicesAddr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDevices,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let block: AudioObjectPropertyListenerBlock = { _, _ in
            sema.signal()
        }
        let added = AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &devicesAddr,
            queue,
            block
        ) == noErr
        defer {
            if added {
                AudioObjectRemovePropertyListenerBlock(
                    AudioObjectID(kAudioObjectSystemObject),
                    &devicesAddr,
                    queue,
                    block
                )
            }
        }
        while Date() < deadline {
            if let id = deviceObjectID(uid: uid), deviceOutputChannelCount(deviceID: id) == channels {
                return id
            }
            let remaining = deadline.timeIntervalSinceNow
            guard remaining > 0 else { break }
            _ = sema.wait(timeout: .now() + min(remaining, 0.05))
        }
        if let id = deviceObjectID(uid: uid), deviceOutputChannelCount(deviceID: id) == channels {
            return id
        }
        return nil
    }

    private struct ListenerBox: @unchecked Sendable {
        let block: AudioObjectPropertyListenerBlock
    }

    package func observePlugInListChanges(
        on queue: DispatchQueue,
        handler: @escaping @Sendable () -> Void
    ) -> (@Sendable () -> Void)? {
        let plugInAddress = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyPlugInList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let restartAddress = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyServiceRestarted,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let box = ListenerBox(block: { _, _ in handler() })
        var addPlugIn = plugInAddress
        let addedPlugIn = AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &addPlugIn,
            queue,
            box.block
        ) == noErr
        var addRestart = restartAddress
        let addedRestart = AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &addRestart,
            queue,
            box.block
        ) == noErr
        guard addedPlugIn || addedRestart else { return nil }
        return {
            if addedPlugIn {
                var removePlugIn = plugInAddress
                AudioObjectRemovePropertyListenerBlock(
                    AudioObjectID(kAudioObjectSystemObject),
                    &removePlugIn,
                    queue,
                    box.block
                )
            }
            if addedRestart {
                var removeRestart = restartAddress
                AudioObjectRemovePropertyListenerBlock(
                    AudioObjectID(kAudioObjectSystemObject),
                    &removeRestart,
                    queue,
                    box.block
                )
            }
        }
    }
}

/// Checks, installs, updates, and uninstalls `/Library/Audio/Plug-Ins/HAL/GlassActAudio.driver`.
///
/// Installation and removal require writing to `/Library/Audio/Plug-Ins/HAL` and reloading
/// `coreaudiod`, which triggers macOS's standard Touch ID / administrator authorization sheet.
public enum VirtualAudioDriverInstaller {
    /// Returns true if `GlassActAudio.driver` is loaded in `coreaudiod` and responds to its
    /// configuration property with a compatible protocol version.
    public static func isDriverLoaded(
        hostBundleURL: URL = Bundle.main.bundleURL
    ) -> Bool {
        let bundleID = VirtualAudioDriverConstants.driverBundleID(forHostBundleURL: hostBundleURL)
        return isDriverLoaded(bundleID: bundleID, hal: SystemVirtualAudioHAL())
    }

    package static func isDriverLoaded(bundleID: String, hal: any VirtualAudioHAL) -> Bool {
        guard let plugInID = hal.plugInObjectID(bundleID: bundleID),
              let config = hal.readDriverConfig(plugInID: plugInID) else {
            return false
        }
        return config.version == VirtualAudioDriverConstants.configProtocolVersion
    }

    /// Computes the current install/load/version status of `GlassActAudio.driver`.
    public static func status(
        hostBundleURL: URL = Bundle.main.bundleURL,
        installedURL: URL = VirtualAudioDriverConstants.installedURL
    ) -> VirtualAudioDriverStatus {
        status(hostBundleURL: hostBundleURL, installedURL: installedURL, hal: SystemVirtualAudioHAL())
    }

    package static func status(
        hostBundleURL: URL,
        installedURL: URL,
        hal: any VirtualAudioHAL
    ) -> VirtualAudioDriverStatus {
        let embeddedURL = hostBundleURL.appendingPathComponent(
            VirtualAudioDriverConstants.embeddedRelativePath,
            isDirectory: true
        )
        let bundledInfo = VirtualAudioDriverConstants.readBundleInfo(at: embeddedURL)
        let installedInfo = VirtualAudioDriverConstants.readBundleInfo(at: installedURL)

        guard let bundledInfo else {
            if let installedInfo {
                let loaded = isDriverLoaded(bundleID: installedInfo.bundleID, hal: hal)
                return loaded
                    ? .ready(version: installedInfo.shortVersion)
                    : .installedNotLoaded(version: installedInfo.shortVersion)
            }
            return .notBundled
        }

        guard let installedInfo else {
            return .notInstalled
        }

        let versionMatches = installedInfo.shortVersion == bundledInfo.shortVersion
            && installedInfo.buildVersion == bundledInfo.buildVersion
            && installedInfo.bundleID == bundledInfo.bundleID
        if !versionMatches {
            return .updateAvailable(
                installedVersion: installedInfo.shortVersion,
                bundledVersion: bundledInfo.shortVersion
            )
        }

        let loaded = isDriverLoaded(bundleID: bundledInfo.bundleID, hal: hal)
        return loaded
            ? .ready(version: installedInfo.shortVersion)
            : .installedNotLoaded(version: installedInfo.shortVersion)
    }

    /// Validates that `embeddedURL` is a genuine `GlassActAudio.driver` bundle inside `hostBundleURL`.
    package static func validateEmbeddedDriver(in hostBundleURL: URL) -> Result<URL, VirtualAudioDriverError> {
        let resolvedHost = hostBundleURL.standardizedFileURL.resolvingSymlinksInPath()
        let embedded = resolvedHost.appendingPathComponent(
            VirtualAudioDriverConstants.embeddedRelativePath,
            isDirectory: true
        ).standardizedFileURL.resolvingSymlinksInPath()

        let hostPrefix = resolvedHost.path.hasSuffix("/") ? resolvedHost.path : resolvedHost.path + "/"
        guard embedded.path.hasPrefix(hostPrefix), embedded.lastPathComponent == "GlassActAudio.driver" else {
            return .failure(.invalidBundle("driver path escapes app bundle"))
        }
        let fm = FileManager.default
        guard fm.fileExists(atPath: embedded.path) else {
            return .failure(.notBundled)
        }
        let binaryPath = embedded.appendingPathComponent("Contents/MacOS/GlassActAudio").path
        guard fm.fileExists(atPath: binaryPath) else {
            return .failure(.invalidBundle("missing Contents/MacOS/GlassActAudio binary"))
        }
        guard VirtualAudioDriverConstants.readBundleInfo(at: embedded) != nil else {
            return .failure(.invalidBundle("missing or unreadable Contents/Info.plist"))
        }
        return .success(embedded)
    }

    /// Installs or updates `/Library/Audio/Plug-Ins/HAL/GlassActAudio.driver` from `hostBundleURL`
    /// and reloads `coreaudiod`. Blocking — invoke off the main thread.
    public static func install(
        from hostBundleURL: URL = Bundle.main.bundleURL,
        installedURL: URL = VirtualAudioDriverConstants.installedURL
    ) -> Result<VirtualAudioDriverStatus, VirtualAudioDriverError> {
        install(
            from: hostBundleURL,
            installedURL: installedURL,
            hal: SystemVirtualAudioHAL(),
            waitTimeout: 5.0,
            runPrivilegedShell: runElevatedShellCommand
        )
    }

    package static func install(
        from hostBundleURL: URL,
        installedURL: URL,
        hal: any VirtualAudioHAL,
        waitTimeout: TimeInterval = 5.0,
        includeRootOwnership: Bool = true,
        processName: String = "coreaudiod",
        runPrivilegedShell: (_ command: String) -> Result<Void, VirtualAudioDriverError>
    ) -> Result<VirtualAudioDriverStatus, VirtualAudioDriverError> {
        switch validateEmbeddedDriver(in: hostBundleURL) {
        case .failure(let error):
            return .failure(error)
        case .success(let sourceURL):
            switch installShellCommand(
                sourceURL: sourceURL,
                installedURL: installedURL,
                includeRootOwnership: includeRootOwnership,
                processName: processName
            ) {
            case .failure(let error):
                return .failure(error)
            case .success(let command):
                switch runPrivilegedShell(command) {
                case .failure(let error):
                    return .failure(error)
                case .success:
                    let bundleID = VirtualAudioDriverConstants.driverBundleID(forHostBundleURL: hostBundleURL)
                    waitUntil(timeout: waitTimeout) { isDriverLoaded(bundleID: bundleID, hal: hal) }
                    return .success(status(hostBundleURL: hostBundleURL, installedURL: installedURL, hal: hal))
                }
            }
        }
    }

    /// Removes `/Library/Audio/Plug-Ins/HAL/GlassActAudio.driver` and reloads `coreaudiod`.
    /// Blocking — invoke off the main thread.
    public static func uninstall(
        hostBundleURL: URL = Bundle.main.bundleURL,
        installedURL: URL = VirtualAudioDriverConstants.installedURL
    ) -> Result<Void, VirtualAudioDriverError> {
        uninstall(
            hostBundleURL: hostBundleURL,
            installedURL: installedURL,
            hal: SystemVirtualAudioHAL(),
            waitTimeout: 5.0,
            runPrivilegedShell: runElevatedShellCommand
        )
    }

    package static func uninstall(
        hostBundleURL: URL,
        installedURL: URL,
        hal: any VirtualAudioHAL,
        waitTimeout: TimeInterval = 5.0,
        processName: String = "coreaudiod",
        runPrivilegedShell: (_ command: String) -> Result<Void, VirtualAudioDriverError>
    ) -> Result<Void, VirtualAudioDriverError> {
        switch uninstallShellCommand(installedURL: installedURL, processName: processName) {
        case .failure(let error):
            return .failure(error)
        case .success(let command):
            switch runPrivilegedShell(command) {
            case .failure(let error):
                return .failure(error)
            case .success:
                let bundleID = VirtualAudioDriverConstants.driverBundleID(forHostBundleURL: hostBundleURL)
                waitUntil(timeout: waitTimeout) { !isDriverLoaded(bundleID: bundleID, hal: hal) }
                return .success(())
            }
        }
    }

    package static func posixSingleQuoted(_ raw: String) -> Result<String, VirtualAudioDriverError> {
        if raw.utf8.contains(0) {
            return .failure(.invalidBundle("path contains NUL byte"))
        }
        let escaped = raw.replacingOccurrences(of: "'", with: "'\\''")
        return .success("'\(escaped)'")
    }

    private static func validateDestinationDriverURL(_ url: URL) -> Result<URL, VirtualAudioDriverError> {
        let standardized = url.standardizedFileURL
        let parent = standardized.deletingLastPathComponent().path
        guard standardized.path.hasPrefix("/"),
              standardized.pathExtension == "driver",
              !standardized.lastPathComponent.isEmpty,
              parent != "/",
              !parent.isEmpty else {
            return .failure(.invalidBundle("refusing non-driver destination path: \(url.path)"))
        }
        return .success(standardized)
    }

    /// Generates the POSIX `/bin/sh` fragment that restarts `coreaudiod` so it rescans
    /// `/Library/Audio/Plug-Ins/HAL`.
    ///
    /// macOS 14.4+ blocks `launchctl kickstart -k` on SIP-protected `/System/Library/LaunchDaemons/*`
    /// services with error 150 ("Operation not permitted while System Integrity Protection is engaged").
    /// Instead, signal `coreaudiod` via `/usr/bin/killall` (`SIGTERM`, which invokes `coreaudiod`'s
    /// clean `CFRunLoopStop` shutdown handler; `launchd` respawns it on Mach demand), treating
    /// "No matching processes ... were found" as a no-op when the on-demand daemon is idle and
    /// escalating to `SIGKILL` only if a signalled PID remains alive after 1.5 s.
    package static func reloadCoreAudioShellCommand(
        processName: String = "coreaudiod"
    ) -> Result<String, VirtualAudioDriverError> {
        guard !processName.isEmpty else {
            return .failure(.invalidBundle("empty audio daemon process name"))
        }
        switch posixSingleQuoted(processName) {
        case .failure(let error):
            return .failure(error)
        case .success(let quotedProc):
            let cmd = """
            out=$(LC_ALL=C /usr/bin/killall -v -- \(quotedProc) 2>&1) || {
                case "$out" in
                    *"No matching processes"*"were found"*) out="" ;;
                    *) printf '%s\\n' "$out" >&2; exit 1 ;;
                esac
            }
            if [ -n "$out" ]; then
                i=0
                alive=""
                while [ "$i" -lt 15 ]; do
                    alive=""
                    for tok in $out; do
                        case "$tok" in
                            *[!0-9]*|"") ;;
                            *) if /bin/kill -0 "$tok" 2>/dev/null; then alive="$alive $tok"; fi ;;
                        esac
                    done
                    [ -z "$alive" ] && break
                    /bin/sleep 0.1
                    i=$((i + 1))
                done
                if [ -n "$alive" ]; then
                    /bin/kill -KILL $alive 2>/dev/null || true
                fi
            fi
            """
            return .success(cmd)
        }
    }

    package static func installShellCommand(
        sourceURL: URL,
        installedURL: URL,
        includeRootOwnership: Bool = true,
        processName: String = "coreaudiod"
    ) -> Result<String, VirtualAudioDriverError> {
        guard case .success(let dstURL) = validateDestinationDriverURL(installedURL) else {
            return .failure(.invalidBundle("refusing non-driver destination path: \(installedURL.path)"))
        }
        let parentPath = dstURL.deletingLastPathComponent().path
        let stagePath = dstURL.path + ".staging"
        guard case .success(let srcQ) = posixSingleQuoted(sourceURL.path),
              case .success(let dstQ) = posixSingleQuoted(dstURL.path),
              case .success(let parentQ) = posixSingleQuoted(parentPath),
              case .success(let stageQ) = posixSingleQuoted(stagePath),
              case .success(let reloadCmd) = reloadCoreAudioShellCommand(processName: processName) else {
            return .failure(.invalidBundle("invalid driver install path"))
        }
        let chownLine = includeRootOwnership ? "/usr/sbin/chown -R root:wheel \(stageQ)\n" : ""
        let cmd = """
        set -e
        /bin/mkdir -p \(parentQ)
        /bin/rm -rf \(stageQ)
        /usr/bin/ditto \(srcQ) \(stageQ)
        /usr/bin/xattr -dr com.apple.quarantine \(stageQ) 2>/dev/null || true
        \(chownLine)/bin/chmod -R go-w \(stageQ)
        /bin/rm -rf \(dstQ)
        /bin/mv \(stageQ) \(dstQ)
        \(reloadCmd)
        """
        return .success(cmd)
    }

    package static func uninstallShellCommand(
        installedURL: URL,
        processName: String = "coreaudiod"
    ) -> Result<String, VirtualAudioDriverError> {
        guard case .success(let dstURL) = validateDestinationDriverURL(installedURL) else {
            return .failure(.invalidBundle("refusing non-driver destination path: \(installedURL.path)"))
        }
        let stagePath = dstURL.path + ".staging"
        guard case .success(let dstQ) = posixSingleQuoted(dstURL.path),
              case .success(let stageQ) = posixSingleQuoted(stagePath),
              case .success(let reloadCmd) = reloadCoreAudioShellCommand(processName: processName) else {
            return .failure(.invalidBundle("invalid driver uninstall path"))
        }
        let cmd = """
        set -e
        /bin/rm -rf \(dstQ) \(stageQ)
        \(reloadCmd)
        """
        return .success(cmd)
    }

    private static func waitUntil(timeout: TimeInterval, condition: () -> Bool) {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return }
            Thread.sleep(forTimeInterval: 0.05)
        }
    }

    private static let elevatedShellAppleScript = """
    on run argv
        do shell script (item 1 of argv) with administrator privileges
    end run
    """

    private static func runElevatedShellCommand(
        _ command: String
    ) -> Result<Void, VirtualAudioDriverError> {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        process.arguments = ["-e", elevatedShellAppleScript, "--", command]
        let stderrPipe = Pipe()
        process.standardOutput = FileHandle.nullDevice
        process.standardError = stderrPipe
        do {
            try process.run()
        } catch {
            return .failure(.commandFailed("Could not launch osascript: \(error.localizedDescription)"))
        }
        let errData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        let errText = String(data: errData, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        if process.terminationStatus == 0 {
            return .success(())
        }
        if errText.localizedCaseInsensitiveContains("User canceled") || errText.contains("(-128)") {
            return .failure(.cancelled)
        }
        return .failure(.commandFailed(errText.isEmpty ? "Driver command exited with status \(process.terminationStatus)." : errText))
    }
}
