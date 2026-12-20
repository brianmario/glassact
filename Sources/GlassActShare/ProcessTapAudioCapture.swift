package import CoreAudio
package import Foundation
import GlassActCore
import GlassActSync
import GlassActWire

// ## Deviations
//
// Xcode 27's `CoreAudio.swiftmodule` mis-annotates the `NS_REFINED_FOR_SWIFT`
// `extension CoreAudio.CATapDescription` wrappers (`init(excludingProcesses:deviceUID:stream:)`,
// `processes`, `stream`) as `@available(macOS 14.0, *)` without `$ld$weak` entries in
// `libswiftCoreAudio.tbd`, even though macOS 14.x's `/usr/lib/swift/libswiftCoreAudio.dylib`
// does not export `_$sSo16CATapDescriptionC9CoreAudioE...` (added in macOS 15.0) and aborts at
// launch with `DYLD Code 4: Symbol missing`. `CoreAudioProcessTapBackend.makeTapDescription`
// therefore calls Objective-C `CATapDescription` (`CoreAudio.framework`, `macos(12.0)`) directly
// via `init(__excludingProcesses:andDeviceUID:withStream:)`.

/// Errors raised while starting a Core Audio Process Tap capture session.
package enum ProcessTapError: Error, Equatable, Sendable {
    case driverNotLoaded
    case driverConfigFailed(OSStatus)
    case deviceNotReady(expectedChannels: Int)
    case setDefaultOutputFailed(OSStatus)
    case tapCreationFailed(OSStatus)
    case tapUIDUnavailable(OSStatus)
    case tapFormatMismatch(expectedChannels: Int, actualRate: Double, actualChannels: Int)
    case aggregateDeviceFailed(OSStatus)
    case ioProcFailed(OSStatus)
    case startFailed(OSStatus)

    package var summary: String {
        switch self {
        case .driverNotLoaded:
            "GlassActAudio.driver is not loaded"
        case .driverConfigFailed(let s):
            "driver configuration failed (\(s))"
        case .deviceNotReady(let ch):
            "Glass Act Audio device did not appear in \(ch)-channel mode"
        case .setDefaultOutputFailed(let s):
            "could not switch default audio output (\(s))"
        case .tapCreationFailed(let s):
            "Core Audio Process Tap failed (\(s)) — check System Audio Recording permission"
        case .tapUIDUnavailable(let s):
            "could not read Process Tap UID (\(s))"
        case .tapFormatMismatch(let expected, let rate, let actual):
            "Process Tap format mismatch (got \(Int(rate)) Hz \(actual)ch, expected 48000 Hz \(expected)ch)"
        case .aggregateDeviceFailed(let s):
            "could not create private aggregate device (\(s))"
        case .ioProcFailed(let s):
            "could not attach audio tap IOProc (\(s))"
        case .startFailed(let s):
            "could not start audio tap IO (\(s))"
        }
    }
}

/// Active handle returned by `ProcessTapBackend.startTap`.
package protocol ProcessTapHandle: AnyObject, Sendable {
    func stop()
}

/// Abstraction over macOS Core Audio Process Tap + private Aggregate Device IO so
/// surround capture pipelines can be unit-tested without audio hardware or TCC prompts.
package protocol ProcessTapBackend: AnyObject, Sendable {
    func startTap(
        deviceUID: String,
        streamIndex: UInt,
        channels: Int,
        ringBuffer: AudioPCMRingBuffer,
        onSamplesReady: @escaping @Sendable () -> Void
    ) -> Result<any ProcessTapHandle, ProcessTapError>
}

/// RT-thread IO context passed via opaque pointer to Core Audio's `@convention(c)` IOProc.
/// Owned by `CoreAudioProcessTapHandle` and released strictly AFTER `AudioDeviceStop` and
/// `AudioDeviceDestroyIOProcID` complete (zero RT ARC, zero use-after-free).
private final class TapIOContext: @unchecked Sendable {
    let channels: Int
    let ring: AudioPCMRingBuffer
    let wake: @Sendable () -> Void
    var hasExpectedSampleTime = false
    var expectedNextSampleTime: Double = 0

    init(channels: Int, ring: AudioPCMRingBuffer, wake: @escaping @Sendable () -> Void) {
        self.channels = channels
        self.ring = ring
        self.wake = wake
    }
}

/// Real-time Core Audio `AudioDeviceIOProc`: zero heap allocations, zero blocking locks,
/// zero Swift ARC retain/release (`takeUnretainedValue`).
private let processTapIOProc: AudioDeviceIOProc = { _, _, inInputData, inInputTime, _, _, inClientData in
    guard let inClientData else { return noErr }
    let ctx = Unmanaged<TapIOContext>.fromOpaque(inClientData).takeUnretainedValue()

    let sampleTimeValid = (inInputTime.pointee.mFlags.rawValue & AudioTimeStampFlags.sampleTimeValid.rawValue) != 0
    let sampleTime = inInputTime.pointee.mSampleTime
    if sampleTimeValid && ctx.hasExpectedSampleTime && abs(sampleTime - ctx.expectedNextSampleTime) > 48.0 {
        ctx.ring.noteDiscontinuity()
    }

    let hostTimeValid = (inInputTime.pointee.mFlags.rawValue & AudioTimeStampFlags.hostTimeValid.rawValue) != 0
    let hostTimeUS = hostTimeValid ? MachTimebase.hostTicksToUS(inInputTime.pointee.mHostTime) : 0

    let frames = ctx.ring.writeAudioBufferList(
        inInputData, expectedChannels: ctx.channels, hostTimeUS: hostTimeUS
    )
    if frames > 0 {
        if sampleTimeValid {
            ctx.expectedNextSampleTime = sampleTime + Double(frames)
            ctx.hasExpectedSampleTime = true
        }
        ctx.wake()
    } else if sampleTimeValid {
        ctx.hasExpectedSampleTime = false
    }
    return noErr
}

private final class CoreAudioProcessTapHandle: ProcessTapHandle, @unchecked Sendable {
    private let lock = Mutex<State?>(nil)

    private struct State {
        let tapID: AudioObjectID
        let aggregateDeviceID: AudioObjectID
        let ioProcID: AudioDeviceIOProcID
        let rawContext: UnsafeMutableRawPointer
    }

    init(tapID: AudioObjectID, aggregateDeviceID: AudioObjectID,
         ioProcID: AudioDeviceIOProcID, rawContext: UnsafeMutableRawPointer) {
        lock.withLock {
            $0 = State(
                tapID: tapID,
                aggregateDeviceID: aggregateDeviceID,
                ioProcID: ioProcID,
                rawContext: rawContext
            )
        }
    }

    deinit {
        stop()
    }

    func stop() {
        let state = lock.withLock { current -> State? in
            defer { current = nil }
            return current
        }
        guard let state else { return }
        // Core Audio guarantees the IOProc is quiescent once AudioDeviceStop returns.
        _ = AudioDeviceStop(state.aggregateDeviceID, state.ioProcID)
        _ = AudioDeviceDestroyIOProcID(state.aggregateDeviceID, state.ioProcID)
        _ = AudioHardwareDestroyAggregateDevice(state.aggregateDeviceID)
        _ = AudioHardwareDestroyProcessTap(state.tapID)
        Unmanaged<TapIOContext>.fromOpaque(state.rawContext).release()
    }
}

/// Production macOS 14.4+ Core Audio Process Tap backend targeting `GlassActAudio.driver`'s
/// output stream directly to preserve discrete 2.0 / 5.1 / 7.1 multichannel PCM.
package final class CoreAudioProcessTapBackend: ProcessTapBackend, @unchecked Sendable {
    package init() {}

    package func startTap(
        deviceUID: String,
        streamIndex: UInt,
        channels: Int,
        ringBuffer: AudioPCMRingBuffer,
        onSamplesReady: @escaping @Sendable () -> Void
    ) -> Result<any ProcessTapHandle, ProcessTapError> {
        let excludedProcesses = Self.currentProcessAudioObjectID().map { [$0] } ?? []
        let description = Self.makeTapDescription(
            excludingProcesses: excludedProcesses,
            deviceUID: deviceUID,
            streamIndex: streamIndex
        )

        var tapID: AudioObjectID = kAudioObjectUnknown
        let tapStatus = AudioHardwareCreateProcessTap(description, &tapID)
        guard tapStatus == noErr, tapID != kAudioObjectUnknown else {
            return .failure(.tapCreationFailed(tapStatus))
        }

        var cleanupTap = true
        defer {
            if cleanupTap { _ = AudioHardwareDestroyProcessTap(tapID) }
        }

        // Read tap UID and verify tap stream format matches 48 kHz Float32 N-channel.
        guard let tapUID = Self.readTapUID(tapID: tapID) else {
            return .failure(.tapUIDUnavailable(kAudioHardwareUnspecifiedError))
        }
        if let asbd = Self.readTapFormat(tapID: tapID) {
            let validFloat = asbd.mFormatID == kAudioFormatLinearPCM
                && (asbd.mFormatFlags & kAudioFormatFlagIsFloat) != 0
                && asbd.mBitsPerChannel == 32
            if !validFloat || asbd.mSampleRate != VirtualAudioDriverConstants.sampleRate
                || Int(asbd.mChannelsPerFrame) != channels {
                return .failure(.tapFormatMismatch(
                    expectedChannels: channels,
                    actualRate: asbd.mSampleRate,
                    actualChannels: Int(asbd.mChannelsPerFrame)
                ))
            }
        }

        let aggregateDesc: NSDictionary = [
            kAudioAggregateDeviceNameKey: "Glass Act Audio Capture",
            kAudioAggregateDeviceUIDKey: "app.glassact.audio-tap.\(UUID().uuidString)",
            kAudioAggregateDeviceIsPrivateKey: NSNumber(value: true),
            kAudioAggregateDeviceIsStackedKey: NSNumber(value: false),
            kAudioAggregateDeviceTapAutoStartKey: NSNumber(value: true),
            kAudioAggregateDeviceTapListKey: [
                [
                    kAudioSubTapUIDKey: tapUID,
                    kAudioSubTapDriftCompensationKey: NSNumber(value: true),
                ] as NSDictionary
            ] as NSArray,
        ]

        var aggregateDeviceID: AudioObjectID = kAudioObjectUnknown
        let aggStatus = AudioHardwareCreateAggregateDevice(aggregateDesc, &aggregateDeviceID)
        guard aggStatus == noErr, aggregateDeviceID != kAudioObjectUnknown else {
            return .failure(.aggregateDeviceFailed(aggStatus))
        }

        var cleanupAgg = true
        defer {
            if cleanupAgg { _ = AudioHardwareDestroyAggregateDevice(aggregateDeviceID) }
        }

        let context = TapIOContext(channels: channels, ring: ringBuffer, wake: onSamplesReady)
        let rawContext = Unmanaged.passRetained(context).toOpaque()
        var ioProcID: AudioDeviceIOProcID?
        let ioStatus = AudioDeviceCreateIOProcID(aggregateDeviceID, processTapIOProc, rawContext, &ioProcID)
        guard ioStatus == noErr, let ioProcID else {
            Unmanaged<TapIOContext>.fromOpaque(rawContext).release()
            return .failure(.ioProcFailed(ioStatus))
        }

        let startStatus = AudioDeviceStart(aggregateDeviceID, ioProcID)
        guard startStatus == noErr else {
            _ = AudioDeviceDestroyIOProcID(aggregateDeviceID, ioProcID)
            Unmanaged<TapIOContext>.fromOpaque(rawContext).release()
            return .failure(.startFailed(startStatus))
        }

        cleanupTap = false
        cleanupAgg = false
        return .success(CoreAudioProcessTapHandle(
            tapID: tapID,
            aggregateDeviceID: aggregateDeviceID,
            ioProcID: ioProcID,
            rawContext: rawContext
        ))
    }

    /// Constructs the Core Audio `CATapDescription` directly through Objective-C
    /// `-[CATapDescription initExcludingProcesses:andDeviceUID:withStream:]` in
    /// `CoreAudio.framework` (`macos(12.0)`) so zero `_$sSo16CATapDescription...` symbols are
    /// imported from `/usr/lib/swift/libswiftCoreAudio.dylib` (absent on macOS 14.x).
    package static func makeTapDescription(
        excludingProcesses: [AudioObjectID],
        deviceUID: String,
        streamIndex: UInt
    ) -> CATapDescription {
        let description = CATapDescription(
            __excludingProcesses: excludingProcesses.map { NSNumber(value: $0) },
            andDeviceUID: deviceUID,
            withStream: Int(clamping: streamIndex)
        )
        description.name = "Glass Act Audio Tap"
        description.isPrivate = true
        description.muteBehavior = .unmuted
        description.isMixdown = false
        return description
    }

    private static func currentProcessAudioObjectID() -> AudioObjectID? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyTranslatePIDToProcessObject,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var pid = getpid()
        var processObjectID: AudioObjectID = kAudioObjectUnknown
        var size = UInt32(MemoryLayout<AudioObjectID>.size)
        let status = AudioObjectGetPropertyData(
            AudioObjectID(kAudioObjectSystemObject),
            &address,
            UInt32(MemoryLayout<pid_t>.size),
            &pid,
            &size,
            &processObjectID
        )
        guard status == noErr, processObjectID != kAudioObjectUnknown else { return nil }
        return processObjectID
    }

    private static func readTapUID(tapID: AudioObjectID) -> String? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyUID,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var rawUID: Unmanaged<CFString>?
        var size = UInt32(MemoryLayout<Unmanaged<CFString>?>.size)
        guard AudioObjectGetPropertyData(tapID, &address, 0, nil, &size, &rawUID) == noErr,
              let uid = rawUID?.takeRetainedValue() as String?, !uid.isEmpty else {
            return nil
        }
        return uid
    }

    private static func readTapFormat(tapID: AudioObjectID) -> AudioStreamBasicDescription? {
        var address = AudioObjectPropertyAddress(
            mSelector: kAudioTapPropertyFormat,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var asbd = AudioStreamBasicDescription()
        var size = UInt32(MemoryLayout<AudioStreamBasicDescription>.size)
        guard AudioObjectGetPropertyData(tapID, &address, 0, nil, &size, &asbd) == noErr else {
            return nil
        }
        return asbd
    }
}

/// Orchestrates `GlassActAudio.driver` activation, default output switching with crash-safe
/// restoration, and Process Tap capture into `SystemAudioCapture`.
///
/// All HAL/tap mutations serialize on `controlQueue` so the main thread and `encodeQueue`
/// never block on Core Audio device publication; a monotonic `generation` token discards
/// stale async transitions immediately.
package final class VirtualAudioSessionController: @unchecked Sendable {
    private let hal: any VirtualAudioHAL
    private let tapBackend: any ProcessTapBackend
    private let outputStore: VirtualAudioOutputStore
    private let driverBundleID: String
    private let deviceReadyTimeout: TimeInterval

    private let controlQueue = DispatchQueue(label: "glassact.host.audio.virtual-control")
    private let driverLoadedAtomic = Atomic<Bool>(false)
    private let generation = Atomic<UInt64>(0)

    /// Confined to `controlQueue`.
    private var activeTap: (any ProcessTapHandle)?
    private var activeWakeSource: (any DispatchSourceUserDataOr)?
    private var activeSourceToken: NSObject?
    private var activeAudioCapture: SystemAudioCapture?
    private var activeChannels: Int = 0
    private var isDriverActivated = false

    private let ringBuffer = AudioPCMRingBuffer()
    /// Consumer-only scratch buffer allocated once on `SystemAudioCapture.queue` (INV-7).
    private var consumerScratch = [Float](repeating: 0, count: 4_096 * 8)
    private var removePlugInObserver: (@Sendable () -> Void)?

    package init(
        dataDirectory: URL,
        driverBundleID: String = VirtualAudioDriverConstants.driverBundleID(),
        hal: any VirtualAudioHAL = SystemVirtualAudioHAL(),
        tapBackend: any ProcessTapBackend = CoreAudioProcessTapBackend(),
        deviceReadyTimeout: TimeInterval = 2.0
    ) {
        self.hal = hal
        self.tapBackend = tapBackend
        self.outputStore = VirtualAudioOutputStore(dataDirectory: dataDirectory)
        self.driverBundleID = driverBundleID
        self.deviceReadyTimeout = deviceReadyTimeout
        _ = refreshDriverAvailability()
        self.removePlugInObserver = hal.observePlugInListChanges(on: controlQueue) { [weak self] in
            _ = self?.refreshDriverAvailability()
        }
    }

    deinit {
        removePlugInObserver?()
        stopSync()
    }

    /// Lock-free read safe from `encodeQueue` (`makeEngine`) and main thread.
    package var isDriverAvailable: Bool {
        driverLoadedAtomic.load(ordering: .relaxed)
    }

    /// Re-queries HAL for `GlassActAudio.driver` and updates `isDriverAvailable`.
    @discardableResult
    package func refreshDriverAvailability() -> Bool {
        let loaded = VirtualAudioDriverInstaller.isDriverLoaded(bundleID: driverBundleID, hal: hal)
        driverLoadedAtomic.store(loaded, ordering: .relaxed)
        return loaded
    }

    /// Called at Host startup to undo any default output switch stranded by a prior crash.
    @discardableResult
    package func recoverOnLaunch() -> AudioOutputRestoreResult {
        controlQueue.sync {
            let result = outputStore.recoverOnLaunch(hal: hal, driverBundleID: driverBundleID)
            isDriverActivated = false
            activeChannels = 0
            _ = refreshDriverAvailability()
            return result
        }
    }

    /// Asynchronously activates `GlassActAudio.driver` in `channels` mode (`2`, `6`, or `8`),
    /// persists and switches macOS default output, and begins tapping into `audioCapture`.
    func startSurround(
        channels: Int,
        audioCapture: SystemAudioCapture,
        onFailure: @escaping @Sendable (ProcessTapError) -> Void
    ) {
        let token = generation.add(1, ordering: .sequentiallyConsistent).newValue
        controlQueue.async { [weak self] in
            guard let self else { return }
            guard self.generation.load(ordering: .sequentiallyConsistent) == token else { return }
            if let error = self.activateLocked(channels: channels, audioCapture: audioCapture, token: token) {
                self.deactivateLocked()
                guard self.generation.load(ordering: .sequentiallyConsistent) == token else { return }
                onFailure(error)
            }
        }
    }

    /// Stops any active Process Tap, restores the saved physical output device, and hides
    /// `GlassActAudio.driver`. Pass `wait: true` on clean Host shutdown/uninstall so the
    /// Mac's speakers are guaranteed restored before process exit.
    package func stop(wait: Bool = false) {
        _ = generation.add(1, ordering: .sequentiallyConsistent)
        if wait {
            stopSync()
        } else {
            controlQueue.async { [weak self] in
                self?.deactivateLocked()
            }
        }
    }

    package func stopSync() {
        _ = generation.add(1, ordering: .sequentiallyConsistent)
        controlQueue.sync {
            deactivateLocked()
        }
    }

    // MARK: - `controlQueue`-confined helpers

    private func activateLocked(
        channels: Int,
        audioCapture: SystemAudioCapture,
        token: UInt64
    ) -> ProcessTapError? {
        guard channels == 2 || channels == 6 || channels == 8 else {
            return .deviceNotReady(expectedChannels: channels)
        }
        guard let plugInID = hal.plugInObjectID(bundleID: driverBundleID) else {
            driverLoadedAtomic.store(false, ordering: .relaxed)
            return .driverNotLoaded
        }
        driverLoadedAtomic.store(true, ordering: .relaxed)

        // If already running with the exact same channel count & capture sink, keep running.
        if isDriverActivated && activeChannels == channels && activeTap != nil && activeAudioCapture === audioCapture {
            return nil
        }

        // Stop any existing tap before reconfiguring channel layout (preserving saved physical output UID).
        tearDownTapOnlyLocked()

        // Crash-safety: persist the user's original physical output device UID BEFORE touching HAL.
        _ = outputStore.recordCurrentOutputIfNeeded(hal: hal)

        let cfgStatus = hal.writeDriverConfig(plugInID: plugInID, active: true, channels: channels)
        guard cfgStatus == noErr else {
            return .driverConfigFailed(cfgStatus)
        }
        isDriverActivated = true

        guard generation.load(ordering: .sequentiallyConsistent) == token else { return nil }

        guard let deviceID = hal.waitForDevice(
            uid: VirtualAudioDriverConstants.deviceUID,
            channels: channels,
            timeout: deviceReadyTimeout
        ) else {
            return .deviceNotReady(expectedChannels: channels)
        }

        guard generation.load(ordering: .sequentiallyConsistent) == token else { return nil }

        let currentDefault = hal.defaultOutputDeviceID()
        if currentDefault != deviceID {
            let switchStatus = hal.setDefaultOutputDevice(deviceID: deviceID)
            guard switchStatus == noErr else {
                return .setDefaultOutputFailed(switchStatus)
            }
        }

        let sourceToken = NSObject()
        let sourceID = ObjectIdentifier(sourceToken)
        audioCapture.queue.sync { [self] in
            ringBuffer.resetConsumer()
        }
        audioCapture.select(sourceID, enabled: true)

        let wakeSource = DispatchSource.makeUserDataOrSource(queue: audioCapture.queue)
        wakeSource.setEventHandler { [weak self, weak audioCapture] in
            guard let self, let audioCapture else { return }
            self.drainIntoCaptureOnAudioQueue(audioCapture: audioCapture, sourceID: sourceID, channels: channels)
        }
        wakeSource.resume()

        let tapResult = tapBackend.startTap(
            deviceUID: VirtualAudioDriverConstants.deviceUID,
            streamIndex: 0,
            channels: channels,
            ringBuffer: ringBuffer,
            onSamplesReady: {
                wakeSource.or(data: 1)
            }
        )

        switch tapResult {
        case .failure(let error):
            wakeSource.cancel()
            audioCapture.select(sourceID, enabled: false)
            return error
        case .success(let handle):
            if generation.load(ordering: .sequentiallyConsistent) != token {
                handle.stop()
                wakeSource.cancel()
                audioCapture.select(sourceID, enabled: false)
                return nil
            }
            activeTap = handle
            activeWakeSource = wakeSource
            activeSourceToken = sourceToken
            activeAudioCapture = audioCapture
            activeChannels = channels
            return nil
        }
    }

    private func tearDownTapOnlyLocked() {
        activeTap?.stop()
        activeTap = nil
        activeWakeSource?.cancel()
        activeWakeSource = nil
        if let token = activeSourceToken, let capture = activeAudioCapture {
            capture.select(ObjectIdentifier(token), enabled: false)
            capture.queue.sync { [self] in
                ringBuffer.resetConsumer()
            }
        }
        activeSourceToken = nil
        activeAudioCapture = nil
        activeChannels = 0
    }

    private func deactivateLocked() {
        tearDownTapOnlyLocked()
        if isDriverActivated || outputStore.load() != nil {
            _ = outputStore.restoreAndHideDriver(hal: hal, driverBundleID: driverBundleID)
            isDriverActivated = false
        }
    }

    /// Confined to `audioCapture.queue`. Drains the SPSC ring buffer into `consumerScratch`
    /// with zero steady-state allocations (INV-7).
    private func drainIntoCaptureOnAudioQueue(
        audioCapture: SystemAudioCapture,
        sourceID: ObjectIdentifier,
        channels: Int
    ) {
        while true {
            let drained = consumerScratch.withUnsafeMutableBufferPointer { buf in
                ringBuffer.drainWithTimestamp(into: buf, channels: channels)
            }
            if drained.sampleCount == 0 {
                if drained.discontinuity {
                    audioCapture.receiveInterleavedPCM(
                        UnsafeBufferPointer(start: nil, count: 0),
                        channels: channels,
                        discontinuity: true,
                        captureUS: 0,
                        from: sourceID
                    )
                }
                break
            }
            consumerScratch.withUnsafeBufferPointer { buf in
                let slice = UnsafeBufferPointer(start: buf.baseAddress, count: drained.sampleCount)
                audioCapture.receiveInterleavedPCM(
                    slice,
                    channels: channels,
                    discontinuity: drained.discontinuity,
                    captureUS: drained.captureTimestampUS,
                    from: sourceID
                )
            }
            if drained.sampleCount < (consumerScratch.count / channels) * channels {
                break
            }
        }
    }
}
