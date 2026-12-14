import CoreAudio
package import Foundation

/// Persisted record of the Mac's previous physical default output device before
/// Glass Act switched default output to `GlassActAudio.driver`.
///
/// Written atomically to `dataDirectory/saved-audio-output.json` BEFORE changing
/// macOS's default output device so a crash, `SIGKILL`, or power loss can be
/// cleanly undone on next launch (`recoverOnLaunch`).
package struct SavedAudioOutput: Codable, Equatable, Sendable {
    package var previousDeviceUID: String
    package var hostPID: Int32
    package var savedAtEpochSeconds: Int64

    package init(previousDeviceUID: String, hostPID: Int32, savedAtEpochSeconds: Int64) {
        self.previousDeviceUID = previousDeviceUID
        self.hostPID = hostPID
        self.savedAtEpochSeconds = savedAtEpochSeconds
    }
}

/// Result of restoring or crash-recovering the Mac's default audio output device.
package enum AudioOutputRestoreResult: Equatable, Sendable {
    /// Nothing needed restoration (no saved record and default output was not `GlassActAudio.driver`).
    case nothingToRestore
    /// Restored the saved physical output device UID.
    case restored(deviceUID: String)
    /// Saved device was unavailable; fell back to another physical output device.
    case restoredFallback(deviceUID: String)
    /// Default output had already been moved to another physical device by the user; kept it and hid driver.
    case alreadyOnPhysicalDevice(deviceUID: String)
    /// Hid `GlassActAudio.driver` and cleared persisted state, though no other physical output device existed.
    case clearedWithoutFallback
}

/// Crash-safe store for the user's previous default audio output device UID.
package final class VirtualAudioOutputStore: @unchecked Sendable {
    package static let fileName = "saved-audio-output.json"

    package let fileURL: URL

    package init(dataDirectory: URL) {
        self.fileURL = dataDirectory.appendingPathComponent(Self.fileName)
    }

    package func load() -> SavedAudioOutput? {
        guard let data = try? Data(contentsOf: fileURL),
              let saved = try? JSONDecoder().decode(SavedAudioOutput.self, from: data),
              !saved.previousDeviceUID.isEmpty,
              saved.previousDeviceUID != VirtualAudioDriverConstants.deviceUID else {
            return nil
        }
        return saved
    }

    /// Persists the current physical default output device UID if no record is already saved.
    /// Never overwrites an existing saved physical UID and never records `GlassActAudio.driver`'s
    /// own UID (preserving the true original physical device across mid-session 5.1 ↔ 7.1 switches).
    @discardableResult
    package func recordCurrentOutputIfNeeded(
        hal: any VirtualAudioHAL,
        hostPID: Int32 = getpid(),
        now: Date = Date()
    ) -> SavedAudioOutput? {
        if let existing = load() {
            return existing
        }
        let candidateUID: String?
        if let defaultID = hal.defaultOutputDeviceID(),
           let uid = hal.deviceUID(deviceID: defaultID),
           uid != VirtualAudioDriverConstants.deviceUID {
            candidateUID = uid
        } else {
            candidateUID = hal.allOutputDevices()
                .first(where: { $0.uid != VirtualAudioDriverConstants.deviceUID })?.uid
        }
        guard let previousUID = candidateUID else { return nil }
        let record = SavedAudioOutput(
            previousDeviceUID: previousUID,
            hostPID: hostPID,
            savedAtEpochSeconds: Int64(now.timeIntervalSince1970)
        )
        save(record)
        return record
    }

    package func save(_ record: SavedAudioOutput) {
        guard !record.previousDeviceUID.isEmpty,
              record.previousDeviceUID != VirtualAudioDriverConstants.deviceUID else {
            return
        }
        let dir = fileURL.deletingLastPathComponent()
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true,
                                                 attributes: [.posixPermissions: 0o700])
        guard let data = try? JSONEncoder().encode(record) else { return }
        try? data.write(to: fileURL, options: .atomic)
        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: fileURL.path)
    }

    package func clear() {
        try? FileManager.default.removeItem(at: fileURL)
    }

    /// Restores the saved physical output device (or a physical fallback if unplugged),
    /// hides `GlassActAudio.driver`, and removes the persisted record.
    @discardableResult
    package func restoreAndHideDriver(
        hal: any VirtualAudioHAL,
        driverBundleID: String
    ) -> AudioOutputRestoreResult {
        let saved = load()
        let currentDefaultUID = hal.defaultOutputDeviceID().flatMap { hal.deviceUID(deviceID: $0) }
        let driverActiveInHAL: Bool = {
            guard let plugInID = hal.plugInObjectID(bundleID: driverBundleID),
                  let config = hal.readDriverConfig(plugInID: plugInID) else {
                return false
            }
            return config.active
        }()

        let needsAction = saved != nil
            || currentDefaultUID == VirtualAudioDriverConstants.deviceUID
            || driverActiveInHAL
        guard needsAction else {
            return .nothingToRestore
        }

        var result: AudioOutputRestoreResult = .clearedWithoutFallback

        // Only change DefaultOutputDevice if it is currently still pointing at
        // GlassActAudio.driver (or missing); if the user already manually selected
        // another physical speaker/headphone, leave their choice intact.
        if let currentDefaultUID, currentDefaultUID != VirtualAudioDriverConstants.deviceUID {
            result = .alreadyOnPhysicalDevice(deviceUID: currentDefaultUID)
        } else if let saved,
                  let targetID = hal.deviceObjectID(uid: saved.previousDeviceUID),
                  hal.setDefaultOutputDevice(deviceID: targetID) == noErr {
            // Restore default output BEFORE hiding the driver so macOS switches cleanly to
            // the exact original physical device instead of picking an arbitrary fallback.
            result = .restored(deviceUID: saved.previousDeviceUID)
        } else if currentDefaultUID == VirtualAudioDriverConstants.deviceUID || saved != nil {
            if let fallback = hal.allOutputDevices().first(where: { $0.uid != VirtualAudioDriverConstants.deviceUID }),
               hal.setDefaultOutputDevice(deviceID: fallback.id) == noErr {
                result = .restoredFallback(deviceUID: fallback.uid)
            }
        }

        if let plugInID = hal.plugInObjectID(bundleID: driverBundleID) {
            hal.writeDriverConfig(plugInID: plugInID, active: false, channels: 2)
        }
        clear()
        return result
    }

    /// Called at Host launch to undo any default output change stranded by a prior crash.
    @discardableResult
    package func recoverOnLaunch(
        hal: any VirtualAudioHAL,
        driverBundleID: String
    ) -> AudioOutputRestoreResult {
        restoreAndHideDriver(hal: hal, driverBundleID: driverBundleID)
    }
}
