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

/// Installation & load status of `GlassActAudio.driver` for the Host menu and surround negotiation.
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
        let savedAddress = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyPlugInList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var address = savedAddress
        let box = ListenerBox(block: { _, _ in handler() })
        let status = AudioObjectAddPropertyListenerBlock(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            queue,
            box.block
        )
        guard status == noErr else { return nil }
        return {
            var removeAddr = savedAddress
            AudioObjectRemovePropertyListenerBlock(
                AudioObjectID(kAudioObjectSystemObject),
                &removeAddr,
                queue,
                box.block
            )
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
        switch validateEmbeddedDriver(in: hostBundleURL) {
        case .failure(let error):
            return .failure(error)
        case .success(let sourceURL):
            let script = """
            on run argv
                set srcPath to quoted form of (item 1 of argv)
                set dstPath to quoted form of (item 2 of argv)
                set stagePath to quoted form of ((item 2 of argv) & ".staging")
                set cmd to "set -e; " & ¬
                    "/bin/mkdir -p /Library/Audio/Plug-Ins/HAL; " & ¬
                    "/bin/rm -rf " & stagePath & "; " & ¬
                    "/usr/bin/ditto " & srcPath & " " & stagePath & "; " & ¬
                    "(/usr/bin/xattr -dr com.apple.quarantine " & stagePath & " 2>/dev/null || true); " & ¬
                    "/usr/sbin/chown -R root:wheel " & stagePath & "; " & ¬
                    "/bin/chmod -R go-w " & stagePath & "; " & ¬
                    "/bin/rm -rf " & dstPath & "; " & ¬
                    "/bin/mv " & stagePath & " " & dstPath & "; " & ¬
                    "/bin/launchctl kickstart -kp system/com.apple.audio.coreaudiod"
                do shell script cmd with administrator privileges
            end run
            """
            switch runElevatedAppleScript(script, arguments: [sourceURL.path, installedURL.path]) {
            case .failure(let error):
                return .failure(error)
            case .success:
                let hal = SystemVirtualAudioHAL()
                let bundleID = VirtualAudioDriverConstants.driverBundleID(forHostBundleURL: hostBundleURL)
                waitUntil(timeout: 3.0) { isDriverLoaded(bundleID: bundleID, hal: hal) }
                return .success(status(hostBundleURL: hostBundleURL, installedURL: installedURL, hal: hal))
            }
        }
    }

    /// Removes `/Library/Audio/Plug-Ins/HAL/GlassActAudio.driver` and reloads `coreaudiod`.
    /// Blocking — invoke off the main thread.
    public static func uninstall(
        hostBundleURL: URL = Bundle.main.bundleURL,
        installedURL: URL = VirtualAudioDriverConstants.installedURL
    ) -> Result<Void, VirtualAudioDriverError> {
        let script = """
        on run argv
            set dstPath to quoted form of (item 1 of argv)
            set stagePath to quoted form of ((item 1 of argv) & ".staging")
            set cmd to "set -e; " & ¬
                "/bin/rm -rf " & dstPath & " " & stagePath & "; " & ¬
                "/bin/launchctl kickstart -kp system/com.apple.audio.coreaudiod"
            do shell script cmd with administrator privileges
        end run
        """
        switch runElevatedAppleScript(script, arguments: [installedURL.path]) {
        case .failure(let error):
            return .failure(error)
        case .success:
            let hal = SystemVirtualAudioHAL()
            let bundleID = VirtualAudioDriverConstants.driverBundleID(forHostBundleURL: hostBundleURL)
            waitUntil(timeout: 3.0) { !isDriverLoaded(bundleID: bundleID, hal: hal) }
            return .success(())
        }
    }

    private static func waitUntil(timeout: TimeInterval, condition: () -> Bool) {
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            if condition() { return }
            Thread.sleep(forTimeInterval: 0.1)
        }
    }

    private static func runElevatedAppleScript(
        _ script: String,
        arguments: [String]
    ) -> Result<Void, VirtualAudioDriverError> {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        process.arguments = ["-e", script, "--"] + arguments
        let stderrPipe = Pipe()
        process.standardOutput = FileHandle.nullDevice
        process.standardError = stderrPipe
        do {
            try process.run()
        } catch {
            return .failure(.commandFailed("Could not launch osascript: \(error.localizedDescription)"))
        }
        process.waitUntilExit()
        let errData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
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
