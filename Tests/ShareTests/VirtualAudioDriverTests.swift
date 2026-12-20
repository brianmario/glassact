import AudioToolbox
import AVFAudio
import CoreAudio
import Darwin
import Foundation
import GlassActAudioDriverC
import GlassActCore
import GlassActSync
import GlassActTransport
import GlassActWire
@testable import GlassActSession
@testable import GlassActShare
import Testing

// MARK: - Mock AudioServerPlugInHostInterface (for testing GlassActAudio.driver / rust/audio-driver directly)

private final class MockPlugInHostRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var _propertyEvents: [(AudioObjectID, [AudioObjectPropertySelector])] = []
    private var _configRequests: [(AudioObjectID, UInt64, UnsafeMutableRawPointer?)] = []
    let propSignal = DispatchSemaphore(value: 0)
    let configSignal = DispatchSemaphore(value: 0)

    func recordProperties(objectID: AudioObjectID, count: UInt32, addresses: UnsafePointer<AudioObjectPropertyAddress>?) {
        var selectors: [AudioObjectPropertySelector] = []
        if let addresses {
            for i in 0..<Int(count) {
                selectors.append(addresses[i].mSelector)
            }
        }
        lock.withLock {
            _propertyEvents.append((objectID, selectors))
        }
        propSignal.signal()
    }

    func recordConfigRequest(deviceID: AudioObjectID, action: UInt64, info: UnsafeMutableRawPointer?) {
        lock.withLock {
            _configRequests.append((deviceID, action, info))
        }
        configSignal.signal()
    }

    var propertyEvents: [(AudioObjectID, [AudioObjectPropertySelector])] {
        lock.withLock { _propertyEvents }
    }

    var configRequests: [(AudioObjectID, UInt64, UnsafeMutableRawPointer?)] {
        lock.withLock { _configRequests }
    }
}

private struct MockHostBridge {
    let recorder = MockPlugInHostRecorder()
    let hostStorage: UnsafeMutablePointer<AudioServerPlugInHostInterface>

    // Thread-safe static registry keyed by AudioServerPlugInHostRef pointer address.
    private static let registry = Mutex<[UInt: MockPlugInHostRecorder]>([:])

    init() {
        hostStorage = .allocate(capacity: 1)
        hostStorage.initialize(to: AudioServerPlugInHostInterface(
            PropertiesChanged: { inHost, inObjectID, inCount, inAddresses in
                let key = UInt(bitPattern: inHost)
                if let rec = MockHostBridge.registry.withLock({ $0[key] }) {
                    rec.recordProperties(objectID: inObjectID, count: inCount, addresses: inAddresses)
                }
                return noErr
            },
            CopyFromStorage: { _, _, outData in
                outData.pointee = nil
                return kAudioHardwareUnknownPropertyError
            },
            WriteToStorage: { _, _, _ in noErr },
            DeleteFromStorage: { _, _ in noErr },
            RequestDeviceConfigurationChange: { inHost, inDeviceID, inAction, inInfo in
                let key = UInt(bitPattern: inHost)
                if let rec = MockHostBridge.registry.withLock({ $0[key] }) {
                    rec.recordConfigRequest(deviceID: inDeviceID, action: inAction, info: inInfo)
                }
                return noErr
            }
        ))
        let key = UInt(bitPattern: hostStorage)
        Self.registry.withLock { $0[key] = recorder }
    }

    var hostRef: AudioServerPlugInHostRef {
        AudioServerPlugInHostRef(hostStorage)
    }

    func teardown() {
        let key = UInt(bitPattern: hostStorage)
        _ = Self.registry.withLock { $0.removeValue(forKey: key) }
        hostStorage.deallocate()
    }
}

// MARK: - Fake HAL & Process Tap (for deterministic CI tests with zero audio hardware)

private final class FakeVirtualAudioHAL: VirtualAudioHAL, @unchecked Sendable {
    private let lock = NSLock()
    var plugInLoaded: Bool
    var plugInID: AudioObjectID = 100
    var driverActive = false
    var driverChannels = 2
    var driverProtocolVersion: Int32 = VirtualAudioDriverConstants.configProtocolVersion
    var writeConfigStatus: OSStatus = noErr
    var setDefaultStatus: OSStatus = noErr
    var virtualDeviceID: AudioObjectID = 200
    var publishDelayMatchesChannel = true

    var physicalDevices: [VirtualAudioOutputDevice] = [
        VirtualAudioOutputDevice(id: 10, uid: "BuiltInSpeakerDevice"),
        VirtualAudioOutputDevice(id: 11, uid: "ExternalDACDevice"),
    ]
    var currentDefaultDeviceID: AudioObjectID? = 10

    var configWrites: [(active: Bool, channels: Int)] = []
    var defaultOutputSwitches: [AudioObjectID] = []

    init(plugInLoaded: Bool = true) {
        self.plugInLoaded = plugInLoaded
    }

    func plugInObjectID(bundleID: String) -> AudioObjectID? {
        lock.withLock { plugInLoaded ? plugInID : nil }
    }

    func readDriverConfig(plugInID: AudioObjectID) -> VirtualAudioDriverConfig? {
        lock.withLock {
            guard plugInLoaded && plugInID == self.plugInID else { return nil }
            return VirtualAudioDriverConfig(
                active: driverActive,
                channels: driverChannels,
                version: driverProtocolVersion,
                deviceUID: VirtualAudioDriverConstants.deviceUID,
                ioRunning: false
            )
        }
    }

    func writeDriverConfig(plugInID: AudioObjectID, active: Bool, channels: Int) -> OSStatus {
        lock.withLock {
            guard plugInLoaded && plugInID == self.plugInID else { return kAudioHardwareBadObjectError }
            configWrites.append((active, channels))
            guard writeConfigStatus == noErr else { return writeConfigStatus }
            driverActive = active
            driverChannels = channels
            return noErr
        }
    }

    func deviceObjectID(uid: String) -> AudioObjectID? {
        lock.withLock {
            if uid == VirtualAudioDriverConstants.deviceUID {
                return (plugInLoaded && driverActive) ? virtualDeviceID : nil
            }
            return physicalDevices.first(where: { $0.uid == uid })?.id
        }
    }

    func deviceOutputChannelCount(deviceID: AudioObjectID) -> Int? {
        lock.withLock {
            if deviceID == virtualDeviceID && plugInLoaded && driverActive {
                return publishDelayMatchesChannel ? driverChannels : 2
            }
            return physicalDevices.contains(where: { $0.id == deviceID }) ? 2 : nil
        }
    }

    func defaultOutputDeviceID() -> AudioObjectID? {
        lock.withLock { currentDefaultDeviceID }
    }

    func deviceUID(deviceID: AudioObjectID) -> String? {
        lock.withLock {
            if deviceID == virtualDeviceID {
                return VirtualAudioDriverConstants.deviceUID
            }
            return physicalDevices.first(where: { $0.id == deviceID })?.uid
        }
    }

    func setDefaultOutputDevice(deviceID: AudioObjectID) -> OSStatus {
        lock.withLock {
            guard setDefaultStatus == noErr else { return setDefaultStatus }
            currentDefaultDeviceID = deviceID
            defaultOutputSwitches.append(deviceID)
            return noErr
        }
    }

    func allOutputDevices() -> [VirtualAudioOutputDevice] {
        lock.withLock {
            var list = physicalDevices
            if plugInLoaded && driverActive {
                list.append(VirtualAudioOutputDevice(id: virtualDeviceID, uid: VirtualAudioDriverConstants.deviceUID))
            }
            return list
        }
    }

    func waitForDevice(uid: String, channels: Int, timeout: TimeInterval) -> AudioObjectID? {
        guard let id = deviceObjectID(uid: uid),
              deviceOutputChannelCount(deviceID: id) == channels else {
            return nil
        }
        return id
    }

    func observePlugInListChanges(
        on queue: DispatchQueue,
        handler: @escaping @Sendable () -> Void
    ) -> (@Sendable () -> Void)? {
        nil
    }
}

private final class FakeProcessTapHandle: ProcessTapHandle, @unchecked Sendable {
    let channels: Int
    let ringBuffer: AudioPCMRingBuffer
    let onSamplesReady: @Sendable () -> Void
    let stopped = Atomic<Bool>(false)

    init(channels: Int, ringBuffer: AudioPCMRingBuffer, onSamplesReady: @escaping @Sendable () -> Void) {
        self.channels = channels
        self.ringBuffer = ringBuffer
        self.onSamplesReady = onSamplesReady
    }

    func stop() {
        stopped.store(true, ordering: .sequentiallyConsistent)
    }

    func injectInterleaved(_ samples: [Float]) {
        guard !stopped.load(ordering: .sequentiallyConsistent) else { return }
        samples.withUnsafeBufferPointer { ptr in
            if let base = ptr.baseAddress {
                _ = ringBuffer.writeInterleaved(base, count: ptr.count)
            }
        }
        onSamplesReady()
    }
}

private final class FakeProcessTapBackend: ProcessTapBackend, @unchecked Sendable {
    private let lock = NSLock()
    var failWith: ProcessTapError?
    var startedHandles: [FakeProcessTapHandle] = []
    var startRequests: [(deviceUID: String, streamIndex: UInt, channels: Int)] = []

    func startTap(
        deviceUID: String,
        streamIndex: UInt,
        channels: Int,
        ringBuffer: AudioPCMRingBuffer,
        onSamplesReady: @escaping @Sendable () -> Void
    ) -> Result<any ProcessTapHandle, ProcessTapError> {
        lock.withLock {
            startRequests.append((deviceUID, streamIndex, channels))
            if let failWith { return .failure(failWith) }
            let handle = FakeProcessTapHandle(
                channels: channels,
                ringBuffer: ringBuffer,
                onSamplesReady: onSamplesReady
            )
            startedHandles.append(handle)
            return .success(handle)
        }
    }

    var latestHandle: FakeProcessTapHandle? {
        lock.withLock { startedHandles.last }
    }
}

// MARK: - Suite

@Suite("VirtualAudioDriver")
struct VirtualAudioDriverTests {
    // MARK: 1. Swift ↔ C constant parity

    @Test("Swift VirtualAudioDriverConstants match C header glassact_audio_driver.h")
    func swiftAndCConstantsMatch() {
        #expect(VirtualAudioDriverConstants.defaultBundleID == kGlassActAudioDefaultBundleID)
        #expect(VirtualAudioDriverConstants.deviceUID == kGlassActAudioDeviceUID)
        #expect(VirtualAudioDriverConstants.deviceModelUID == kGlassActAudioDeviceModelUID)
        #expect(VirtualAudioDriverConstants.deviceName == kGlassActAudioDeviceName)
        #expect(VirtualAudioDriverConstants.manufacturer == kGlassActAudioManufacturer)
        #expect(VirtualAudioDriverConstants.factoryUUID == kGlassActAudioFactoryUUIDString)
        #expect(VirtualAudioDriverConstants.configPropertySelector == AudioObjectPropertySelector(kGlassActAudioPropertyConfig))
        #expect(VirtualAudioDriverConstants.configProtocolVersion == Int32(kGlassActAudioConfigProtocolVersion))
        #expect(VirtualAudioDriverConstants.sampleRate == Double(kGlassActAudioSampleRate))
        #expect(VirtualAudioDriverConstants.configKeyActive == kGlassActAudioConfigKeyActive)
        #expect(VirtualAudioDriverConstants.configKeyChannels == kGlassActAudioConfigKeyChannels)
        #expect(VirtualAudioDriverConstants.configKeyVersion == kGlassActAudioConfigKeyVersion)
        #expect(VirtualAudioDriverConstants.configKeyDeviceUID == kGlassActAudioConfigKeyDeviceUID)
        #expect(VirtualAudioDriverConstants.configKeyIORunning == kGlassActAudioConfigKeyIORunning)
    }

    // MARK: 2. Rust GlassActAudio.driver (rust/audio-driver) AudioServerPlugIn contract tests

    private func makeDriver() throws -> (driver: AudioServerPlugInDriverRef, vtable: AudioServerPlugInDriverInterface, host: MockHostBridge) {
        let typeUUID = CFUUIDGetConstantUUIDWithBytes(
            nil,
            0x44, 0x3A, 0xBA, 0xB8, 0xE7, 0xB3, 0x49, 0x1A,
            0xB9, 0x85, 0xBE, 0xB9, 0x18, 0x70, 0x30, 0xDB
        )!
        let raw = try #require(GlassActAudio_Create(kCFAllocatorDefault, typeUUID))
        let driver = raw.assumingMemoryBound(to: UnsafeMutablePointer<AudioServerPlugInDriverInterface>?.self)
        let vtable = try #require(driver.pointee).pointee
        let host = MockHostBridge()
        #expect(vtable.Initialize(driver, host.hostRef) == noErr)
        return (driver, vtable, host)
    }

    private func setDriverConfig(
        driver: AudioServerPlugInDriverRef,
        vtable: AudioServerPlugInDriverInterface,
        dict: NSDictionary
    ) -> OSStatus {
        var addr = AudioObjectPropertyAddress(
            mSelector: AudioObjectPropertySelector(kGlassActAudioPropertyConfig),
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var plist: CFPropertyList = dict
        return withUnsafePointer(to: &plist) { ptr in
            vtable.SetPropertyData(
                driver,
                AudioObjectID(kGlassActAudioObjectID_PlugIn),
                getpid(),
                &addr,
                0,
                nil,
                UInt32(MemoryLayout<CFPropertyList>.size),
                ptr
            )
        }
    }

    private func readPreferredChannelLayoutTag(
        driver: AudioServerPlugInDriverRef,
        vtable: AudioServerPlugInDriverInterface
    ) throws -> (tag: AudioChannelLayoutTag, descCount: UInt32) {
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyPreferredChannelLayout,
            mScope: kAudioObjectPropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        var byteSize: UInt32 = 0
        #expect(vtable.GetPropertyDataSize(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &addr, 0, nil, &byteSize) == noErr)
        let raw = UnsafeMutableRawPointer.allocate(byteCount: Int(byteSize), alignment: MemoryLayout<CoreAudioTypes.AudioChannelLayout>.alignment)
        defer { raw.deallocate() }
        var actualSize: UInt32 = 0
        #expect(vtable.GetPropertyData(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &addr, 0, nil, byteSize, &actualSize, raw) == noErr)
        #expect(actualSize == byteSize)
        let layout = raw.assumingMemoryBound(to: CoreAudioTypes.AudioChannelLayout.self)
        #expect(layout.pointee.mChannelLayoutTag == kAudioChannelLayoutTag_UseChannelDescriptions)

        var outTag: AudioChannelLayoutTag = 0
        var outSize = UInt32(MemoryLayout<AudioChannelLayoutTag>.size)
        let st = AudioFormatGetProperty(kAudioFormatProperty_TagForChannelLayout, actualSize, raw, &outSize, &outTag)
        #expect(st == noErr)
        return (outTag, layout.pointee.mNumberChannelDescriptions)
    }

    @Test("GlassActAudio.driver (rust/audio-driver) is output-only (zero input streams), hidden by default, and supports 2.0/5.1/7.1 layouts")
    func driverPlugInContractAndLayouts() throws {
        // Reject wrong factory type UUID
        let bogusUUID = CFUUIDCreate(kCFAllocatorDefault)!
        #expect(GlassActAudio_Create(kCFAllocatorDefault, bogusUUID) == nil)

        let (driver, vtable, host) = try makeDriver()
        defer {
            _ = vtable.Release(driver)
            host.teardown()
        }

        // COM QueryInterface & refcount
        let driverIfaceUUID = CFUUIDGetConstantUUIDWithBytes(
            nil,
            0xEE, 0xA5, 0x77, 0x3D, 0xCC, 0x43, 0x49, 0xF1,
            0x8E, 0x00, 0x8F, 0x96, 0xE7, 0xD2, 0x3B, 0x17
        )!
        var queried: UnsafeMutableRawPointer?
        #expect(vtable.QueryInterface(driver, CFUUIDGetUUIDBytes(driverIfaceUUID), &queried) == S_OK)
        #expect(queried != nil)
        #expect(vtable.Release(driver) == 1)
        var rejected: UnsafeMutableRawPointer?
        #expect(vtable.QueryInterface(driver, CFUUIDGetUUIDBytes(bogusUUID), &rejected) != S_OK)
        #expect(rejected == nil)

        // Hidden by default on Initialize()
        var devListAddr = AudioObjectPropertyAddress(
            mSelector: kAudioPlugInPropertyDeviceList,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var listSize: UInt32 = 99
        #expect(vtable.GetPropertyDataSize(driver, AudioObjectID(kGlassActAudioObjectID_PlugIn), 0, &devListAddr, 0, nil, &listSize) == noErr)
        #expect(listSize == 0)

        // TranslateUIDToDevice returns kAudioObjectUnknown while hidden
        var translateAddr = AudioObjectPropertyAddress(
            mSelector: kAudioPlugInPropertyTranslateUIDToDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var cfUID: CFString = VirtualAudioDriverConstants.deviceUID as CFString
        var translatedID: AudioObjectID = 999
        var outSize: UInt32 = 0
        withUnsafePointer(to: &cfUID) { qualPtr in
            let st = vtable.GetPropertyData(
                driver,
                AudioObjectID(kGlassActAudioObjectID_PlugIn),
                0,
                &translateAddr,
                UInt32(MemoryLayout<CFString>.size),
                qualPtr,
                UInt32(MemoryLayout<AudioObjectID>.size),
                &outSize,
                &translatedID
            )
            #expect(st == noErr)
        }
        #expect(translatedID == kAudioObjectUnknown)

        // Strict output-only checks (zero Microphone TCC / no fake mic)
        var inputStreamsAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyStreams,
            mScope: kAudioObjectPropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain
        )
        var inputStreamSize: UInt32 = 99
        #expect(vtable.GetPropertyDataSize(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &inputStreamsAddr, 0, nil, &inputStreamSize) == noErr)
        #expect(inputStreamSize == 0)

        var canDefaultInAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceCanBeDefaultDevice,
            mScope: kAudioObjectPropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain
        )
        var canDefaultIn: UInt32 = 99
        #expect(vtable.GetPropertyData(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &canDefaultInAddr, 0, nil, 4, &outSize, &canDefaultIn) == noErr)
        #expect(canDefaultIn == 0)

        var canDefaultOutAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceCanBeDefaultDevice,
            mScope: kAudioObjectPropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        var canDefaultOut: UInt32 = 0
        #expect(vtable.GetPropertyData(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &canDefaultOutAddr, 0, nil, 4, &outSize, &canDefaultOut) == noErr)
        #expect(canDefaultOut == 1)

        var layoutInAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyPreferredChannelLayout,
            mScope: kAudioObjectPropertyScopeInput,
            mElement: kAudioObjectPropertyElementMain
        )
        #expect(vtable.HasProperty(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &layoutInAddr) == false)

        var streamDirAddr = AudioObjectPropertyAddress(
            mSelector: kAudioStreamPropertyDirection,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var streamDir: UInt32 = 99
        #expect(vtable.GetPropertyData(driver, AudioObjectID(kGlassActAudioObjectID_StreamOutput), 0, &streamDirAddr, 0, nil, 4, &outSize, &streamDir) == noErr)
        #expect(streamDir == 0) // 0 == output stream

        // WillDoIOOperation: WriteMix only (ReadInput == false)
        var willDo: DarwinBoolean = false
        var inPlace: DarwinBoolean = false
        #expect(vtable.WillDoIOOperation(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, AudioServerPlugInIOOperation.writeMix.rawValue, &willDo, &inPlace) == noErr)
        #expect(willDo.boolValue == true && inPlace.boolValue == true)
        #expect(vtable.WillDoIOOperation(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, AudioServerPlugInIOOperation.readInput.rawValue, &willDo, &inPlace) == noErr)
        #expect(willDo.boolValue == false)

        // Reject invalid channel count (INV-6)
        #expect(setDriverConfig(driver: driver, vtable: vtable, dict: ["active": true, "channels": 5]) == kAudioHardwareIllegalOperationError)
        #expect(setDriverConfig(driver: driver, vtable: vtable, dict: [:]) == kAudioHardwareIllegalOperationError)

        // Activate directly in 5.1 Surround (MPEG_5_1_A)
        #expect(setDriverConfig(driver: driver, vtable: vtable, dict: ["active": true, "channels": 6]) == noErr)
        #expect(host.recorder.propSignal.wait(timeout: .now() + 2) == .success)
        #expect(vtable.GetPropertyDataSize(driver, AudioObjectID(kGlassActAudioObjectID_PlugIn), 0, &devListAddr, 0, nil, &listSize) == noErr)
        #expect(listSize == UInt32(MemoryLayout<AudioObjectID>.size))

        let layout51 = try readPreferredChannelLayoutTag(driver: driver, vtable: vtable)
        #expect(layout51.tag == kAudioChannelLayoutTag_MPEG_5_1_A)
        #expect(layout51.descCount == 6)

        // Stream format matches 48 kHz 6ch Float32 interleaved
        var vfmtAddr = AudioObjectPropertyAddress(
            mSelector: kAudioStreamPropertyVirtualFormat,
            mScope: kAudioObjectPropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        var asbd = AudioStreamBasicDescription()
        #expect(vtable.GetPropertyData(driver, AudioObjectID(kGlassActAudioObjectID_StreamOutput), 0, &vfmtAddr, 0, nil, UInt32(MemoryLayout<AudioStreamBasicDescription>.size), &outSize, &asbd) == noErr)
        #expect(asbd.mSampleRate == 48_000)
        #expect(asbd.mChannelsPerFrame == 6)
        #expect(asbd.mBytesPerFrame == 24)
        #expect(asbd.mBitsPerChannel == 32)

        // Switch 5.1 -> 7.1 while active MUST go through RequestDeviceConfigurationChange
        #expect(setDriverConfig(driver: driver, vtable: vtable, dict: ["active": true, "channels": 8]) == noErr)
        #expect(host.recorder.configSignal.wait(timeout: .now() + 2) == .success)
        let req = try #require(host.recorder.configRequests.last)
        #expect(req.0 == AudioObjectID(kGlassActAudioObjectID_Device))
        // Before PerformDeviceConfigurationChange, layout MUST still be 5.1
        #expect((try readPreferredChannelLayoutTag(driver: driver, vtable: vtable)).tag == kAudioChannelLayoutTag_MPEG_5_1_A)
        // Execute PerformDeviceConfigurationChange
        #expect(vtable.PerformDeviceConfigurationChange(driver, req.0, req.1, req.2) == noErr)
        #expect(host.recorder.propSignal.wait(timeout: .now() + 2) == .success)
        let layout71 = try readPreferredChannelLayoutTag(driver: driver, vtable: vtable)
        #expect(layout71.tag == kAudioChannelLayoutTag_MPEG_7_1_C)
        #expect(layout71.descCount == 8)

        // AbortDeviceConfigurationChange preserves current 7.1 layout
        #expect(setDriverConfig(driver: driver, vtable: vtable, dict: ["active": true, "channels": 2]) == noErr)
        #expect(host.recorder.configSignal.wait(timeout: .now() + 2) == .success)
        let abortedReq = try #require(host.recorder.configRequests.last)
        #expect(vtable.AbortDeviceConfigurationChange(driver, abortedReq.0, abortedReq.1, abortedReq.2) == noErr)
        #expect((try readPreferredChannelLayoutTag(driver: driver, vtable: vtable)).tag == kAudioChannelLayoutTag_MPEG_7_1_C)

        // Device & stream properties are read-only
        var sampleRate: Float64 = 44_100
        var srAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyNominalSampleRate,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        #expect(vtable.SetPropertyData(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &srAddr, 0, nil, 8, &sampleRate) == kAudioHardwareUnsupportedOperationError)

        // StartIO / StopIO refcounting + GetZeroTimeStamp monotonicity
        var isRunningAddr = AudioObjectPropertyAddress(
            mSelector: kAudioDevicePropertyDeviceIsRunning,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        var running: UInt32 = 99
        #expect(vtable.GetPropertyData(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &isRunningAddr, 0, nil, 4, &outSize, &running) == noErr)
        #expect(running == 0)

        #expect(vtable.StartIO(driver, AudioObjectID(kGlassActAudioObjectID_Device), 1) == noErr)
        #expect(vtable.StartIO(driver, AudioObjectID(kGlassActAudioObjectID_Device), 2) == noErr)
        #expect(vtable.GetPropertyData(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &isRunningAddr, 0, nil, 4, &outSize, &running) == noErr)
        #expect(running == 1)

        var st1: Float64 = -1, st2: Float64 = -1
        var ht1: UInt64 = 0, ht2: UInt64 = 0
        var seed1: UInt64 = 0, seed2: UInt64 = 0
        #expect(vtable.GetZeroTimeStamp(driver, AudioObjectID(kGlassActAudioObjectID_Device), 1, &st1, &ht1, &seed1) == noErr)
        #expect(vtable.GetZeroTimeStamp(driver, AudioObjectID(kGlassActAudioObjectID_Device), 1, &st2, &ht2, &seed2) == noErr)
        #expect(st1 >= 0 && st2 >= st1 && ht2 >= ht1 && seed1 == seed2 && seed1 > 0)
        #expect(Int(st1).isMultiple(of: Int(kGlassActAudioZeroTimeStampPeriod)))

        var cycle = AudioServerPlugInIOCycleInfo()
        #expect(vtable.DoIOOperation(driver, AudioObjectID(kGlassActAudioObjectID_Device), AudioObjectID(kGlassActAudioObjectID_StreamOutput), 1, AudioServerPlugInIOOperation.writeMix.rawValue, 480, &cycle, nil, nil) == noErr)
        #expect(vtable.StopIO(driver, AudioObjectID(kGlassActAudioObjectID_Device), 1) == noErr)
        #expect(vtable.GetPropertyData(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &isRunningAddr, 0, nil, 4, &outSize, &running) == noErr)
        #expect(running == 1) // second client still active
        #expect(vtable.StopIO(driver, AudioObjectID(kGlassActAudioObjectID_Device), 2) == noErr)
        #expect(vtable.GetPropertyData(driver, AudioObjectID(kGlassActAudioObjectID_Device), 0, &isRunningAddr, 0, nil, 4, &outSize, &running) == noErr)
        #expect(running == 0)

        // Hide device again
        #expect(setDriverConfig(driver: driver, vtable: vtable, dict: ["active": false, "channels": 2]) == noErr)
        #expect(host.recorder.propSignal.wait(timeout: .now() + 2) == .success)
        #expect(vtable.GetPropertyDataSize(driver, AudioObjectID(kGlassActAudioObjectID_PlugIn), 0, &devListAddr, 0, nil, &listSize) == noErr)
        #expect(listSize == 0)
    }

    // MARK: 3. Lock-free SPSC AudioPCMRingBuffer tests

    @Test("AudioPCMRingBuffer handles wraparound, planar 6ch/8ch AudioBufferList interleaving, and bounds checks")
    func ringBufferWrapAndPlanarIngestion() throws {
        let ring = AudioPCMRingBuffer(capacity: 256)
        var scratch = [Float](repeating: 0, count: 256)

        // Advance write/read near end to force wraparound across capacity boundary
        let prime = [Float](repeating: 0.25, count: 240)
        prime.withUnsafeBufferPointer { ptr in
            #expect(ring.writeInterleaved(ptr.baseAddress!, count: ptr.count))
        }
        let firstDrain = scratch.withUnsafeMutableBufferPointer { ring.drain(into: $0, channels: 6) }
        #expect(firstDrain.sampleCount == 240 && !firstDrain.discontinuity)

        // Planar 6-channel AudioBufferList (8 frames = 48 floats, wraps across 256!)
        let frames = 8
        let channels = 6
        let planes = (0..<channels).map { ch in
            (0..<frames).map { f in Float(ch * 100 + f) / 1000.0 }
        }
        let ablSize = MemoryLayout<AudioBufferList>.offset(of: \.mBuffers)! + channels * MemoryLayout<AudioBuffer>.stride
        let rawABL = UnsafeMutableRawPointer.allocate(byteCount: ablSize, alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { rawABL.deallocate() }
        rawABL.initializeMemory(as: UInt8.self, repeating: 0, count: ablSize)
        let ablPtr = rawABL.assumingMemoryBound(to: AudioBufferList.self)
        ablPtr.pointee.mNumberBuffers = UInt32(channels)
        let bufPtr = rawABL.advanced(by: MemoryLayout<AudioBufferList>.offset(of: \.mBuffers)!).assumingMemoryBound(to: AudioBuffer.self)

        var pinnedPtrs: [UnsafeMutablePointer<Float>] = []
        for ch in 0..<channels {
            let p = UnsafeMutablePointer<Float>.allocate(capacity: frames)
            p.initialize(from: planes[ch], count: frames)
            pinnedPtrs.append(p)
            bufPtr[ch] = AudioBuffer(
                mNumberChannels: 1,
                mDataByteSize: UInt32(frames * MemoryLayout<Float>.size),
                mData: p
            )
        }
        defer { pinnedPtrs.forEach { $0.deallocate() } }

        let writtenFrames = ring.writeAudioBufferList(ablPtr, expectedChannels: channels)
        #expect(writtenFrames == frames)

        let drained = scratch.withUnsafeMutableBufferPointer { ring.drain(into: $0, channels: channels) }
        #expect(drained.sampleCount == frames * channels && !drained.discontinuity)
        for f in 0..<frames {
            for ch in 0..<channels {
                #expect(scratch[f * channels + ch] == planes[ch][f])
            }
        }

        // Invalid mismatched plane byte size rejected cleanly with discontinuity flag (INV-6)
        bufPtr[channels - 1].mDataByteSize = UInt32((frames - 1) * MemoryLayout<Float>.size)
        #expect(ring.writeAudioBufferList(ablPtr, expectedChannels: channels) == 0)
        let afterInvalid = scratch.withUnsafeMutableBufferPointer { ring.drain(into: $0, channels: channels) }
        #expect(afterInvalid.sampleCount == 0 && afterInvalid.discontinuity)

        // Overrun marks discontinuity without crashing
        let huge = [Float](repeating: 0.5, count: 300)
        huge.withUnsafeBufferPointer { ptr in
            #expect(!ring.writeInterleaved(ptr.baseAddress!, count: ptr.count))
        }
        let afterOverrun = scratch.withUnsafeMutableBufferPointer { ring.drain(into: $0, channels: channels) }
        #expect(afterOverrun.sampleCount == 0 && afterOverrun.discontinuity)
    }

    // MARK: 4. Crash-safe VirtualAudioOutputStore tests

    @Test("VirtualAudioOutputStore persists physical UID, survives 5.1->7.1 switches, recovers on crash, and respects user overrides")
    func outputStoreCrashSafetyAndRestore() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-audiostore-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let hal = FakeVirtualAudioHAL(plugInLoaded: true)
        let store = VirtualAudioOutputStore(dataDirectory: dir)

        // Initial clean state: nothing to restore
        #expect(store.recoverOnLaunch(hal: hal, driverBundleID: VirtualAudioDriverConstants.defaultBundleID) == .nothingToRestore)

        // Record BuiltInSpeakerDevice before switching to GlassActAudio.driver
        let saved1 = try #require(store.recordCurrentOutputIfNeeded(hal: hal, hostPID: 1234))
        #expect(saved1.previousDeviceUID == "BuiltInSpeakerDevice")
        #expect(FileManager.default.fileExists(atPath: store.fileURL.path))

        // Activate driver & switch default output to GlassActAudio.driver
        #expect(hal.writeDriverConfig(plugInID: hal.plugInID, active: true, channels: 6) == noErr)
        #expect(hal.setDefaultOutputDevice(deviceID: hal.virtualDeviceID) == noErr)

        // Mid-session 5.1 -> 7.1 switch calls recordCurrentOutputIfNeeded again: MUST preserve original BuiltInSpeakerDevice!
        let saved2 = try #require(store.recordCurrentOutputIfNeeded(hal: hal, hostPID: 1234))
        #expect(saved2.previousDeviceUID == "BuiltInSpeakerDevice")

        // Simulate crash + fresh Host launch -> recoverOnLaunch restores BuiltInSpeakerDevice & hides driver!
        let recovered = store.recoverOnLaunch(hal: hal, driverBundleID: VirtualAudioDriverConstants.defaultBundleID)
        #expect(recovered == .restored(deviceUID: "BuiltInSpeakerDevice"))
        #expect(hal.defaultOutputDeviceID() == 10)
        #expect(!hal.driverActive)
        #expect(!FileManager.default.fileExists(atPath: store.fileURL.path))

        // Unplugged original speaker falls back to ExternalDACDevice
        _ = store.recordCurrentOutputIfNeeded(hal: hal)
        #expect(hal.writeDriverConfig(plugInID: hal.plugInID, active: true, channels: 8) == noErr)
        #expect(hal.setDefaultOutputDevice(deviceID: hal.virtualDeviceID) == noErr)
        hal.physicalDevices.removeAll(where: { $0.uid == "BuiltInSpeakerDevice" })
        let fallback = store.restoreAndHideDriver(hal: hal, driverBundleID: VirtualAudioDriverConstants.defaultBundleID)
        #expect(fallback == .restoredFallback(deviceUID: "ExternalDACDevice"))
        #expect(hal.defaultOutputDeviceID() == 11)
        #expect(!hal.driverActive)

        // If the user manually switched to another physical speaker mid-session, respect their choice & still hide driver!
        _ = store.recordCurrentOutputIfNeeded(hal: hal) // saves ExternalDACDevice
        #expect(hal.writeDriverConfig(plugInID: hal.plugInID, active: true, channels: 6) == noErr)
        #expect(hal.setDefaultOutputDevice(deviceID: hal.virtualDeviceID) == noErr)
        hal.physicalDevices.append(VirtualAudioOutputDevice(id: 12, uid: "AirPodsPro"))
        #expect(hal.setDefaultOutputDevice(deviceID: 12) == noErr)
        let keptManual = store.restoreAndHideDriver(hal: hal, driverBundleID: VirtualAudioDriverConstants.defaultBundleID)
        #expect(keptManual == .alreadyOnPhysicalDevice(deviceUID: "AirPodsPro"))
        #expect(hal.defaultOutputDeviceID() == 12)
        #expect(!hal.driverActive)
        #expect(!FileManager.default.fileExists(atPath: store.fileURL.path))
    }

    // MARK: 5. VirtualAudioDriverInstaller status & validation tests

    private func makeDriverBundle(at url: URL, bundleID: String, version: String, build: String, includeBinary: Bool = true) throws {
        let contents = url.appendingPathComponent("Contents", isDirectory: true)
        try FileManager.default.createDirectory(at: contents.appendingPathComponent("MacOS", isDirectory: true),
                                                withIntermediateDirectories: true)
        let plist: [String: Any] = [
            "CFBundleIdentifier": bundleID,
            "CFBundleShortVersionString": version,
            "CFBundleVersion": build,
        ]
        let data = try PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0)
        try data.write(to: contents.appendingPathComponent("Info.plist"))
        if includeBinary {
            try Data([0xCF, 0xFA, 0xED, 0xFE]).write(to: contents.appendingPathComponent("MacOS/GlassActAudio"))
        }
    }

    @Test("VirtualAudioDriverInstaller reports accurate status transitions and validates embedded bundle")
    func installerStatusAndValidation() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-installer-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let hostApp = root.appendingPathComponent("Glass Act Host.app", isDirectory: true)
        let embedded = hostApp.appendingPathComponent(VirtualAudioDriverConstants.embeddedRelativePath, isDirectory: true)
        let installed = root.appendingPathComponent("HAL/GlassActAudio.driver", isDirectory: true)
        let hal = FakeVirtualAudioHAL(plugInLoaded: false)

        // Not bundled
        #expect(VirtualAudioDriverInstaller.status(hostBundleURL: hostApp, installedURL: installed, hal: hal) == .notBundled)
        if case .failure(.notBundled) = VirtualAudioDriverInstaller.validateEmbeddedDriver(in: hostApp) {
        } else {
            Issue.record("expected .notBundled")
        }

        // Bundled without binary fails validation
        try makeDriverBundle(at: embedded, bundleID: VirtualAudioDriverConstants.defaultBundleID,
                             version: "26.12.7", build: "20261213", includeBinary: false)
        if case .failure(.invalidBundle) = VirtualAudioDriverInstaller.validateEmbeddedDriver(in: hostApp) {
        } else {
            Issue.record("expected .invalidBundle for missing binary")
        }

        // Valid embedded bundle, not installed yet
        try makeDriverBundle(at: embedded, bundleID: VirtualAudioDriverConstants.defaultBundleID,
                             version: "26.12.7", build: "20261213", includeBinary: true)
        #expect((try? VirtualAudioDriverInstaller.validateEmbeddedDriver(in: hostApp).get()) != nil)
        #expect(VirtualAudioDriverInstaller.status(hostBundleURL: hostApp, installedURL: installed, hal: hal) == .notInstalled)

        // Installed older version -> updateAvailable
        try makeDriverBundle(at: installed, bundleID: VirtualAudioDriverConstants.defaultBundleID,
                             version: "26.12.6", build: "20261210", includeBinary: true)
        #expect(
            VirtualAudioDriverInstaller.status(hostBundleURL: hostApp, installedURL: installed, hal: hal)
                == .updateAvailable(installedVersion: "26.12.6", bundledVersion: "26.12.7")
        )

        // Matching version on disk, not yet loaded in coreaudiod -> installedNotLoaded
        try makeDriverBundle(at: installed, bundleID: VirtualAudioDriverConstants.defaultBundleID,
                             version: "26.12.7", build: "20261213", includeBinary: true)
        #expect(
            VirtualAudioDriverInstaller.status(hostBundleURL: hostApp, installedURL: installed, hal: hal)
                == .installedNotLoaded(version: "26.12.7")
        )

        // Loaded in coreaudiod -> ready
        hal.plugInLoaded = true
        #expect(
            VirtualAudioDriverInstaller.status(hostBundleURL: hostApp, installedURL: installed, hal: hal)
                == .ready(version: "26.12.7")
        )
    }

    private func runPosixShell(_ script: String) -> Result<Void, VirtualAudioDriverError> {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/sh")
        proc.arguments = ["-c", script]
        let errPipe = Pipe()
        proc.standardOutput = FileHandle.nullDevice
        proc.standardError = errPipe
        do {
            try proc.run()
        } catch {
            return .failure(.commandFailed(error.localizedDescription))
        }
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        if proc.terminationStatus == 0 {
            return .success(())
        }
        let msg = String(data: errData, encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? "exit \(proc.terminationStatus)"
        return .failure(.commandFailed(msg))
    }

    @Test("VirtualAudioDriverInstaller avoids SIP-blocked launchctl kickstart and executes atomic install/uninstall")
    func installerShellCommandsAvoidSIPKickstartAndExecuteInstallUninstall() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-installer-exec-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }

        // Deliberately include spaces and an apostrophe to exercise POSIX single-quoting.
        let hostApp = root
            .appendingPathComponent("Glass Act's Host", isDirectory: true)
            .appendingPathComponent("Glass Act Host.app", isDirectory: true)
        let embedded = hostApp.appendingPathComponent(VirtualAudioDriverConstants.embeddedRelativePath, isDirectory: true)
        let installed = root
            .appendingPathComponent("Plug-Ins 'HAL'", isDirectory: true)
            .appendingPathComponent("GlassActAudio.driver", isDirectory: true)

        try makeDriverBundle(
            at: embedded,
            bundleID: VirtualAudioDriverConstants.defaultBundleID,
            version: "26.12.8",
            build: "202612172100",
            includeBinary: true
        )

        // Production command includes root:wheel ownership and never invokes SIP-blocked `launchctl kickstart`.
        let prodInstallCmd = try VirtualAudioDriverInstaller.installShellCommand(
            sourceURL: embedded,
            installedURL: installed
        ).get()
        #expect(!prodInstallCmd.contains("launchctl"))
        #expect(!prodInstallCmd.contains("kickstart"))
        #expect(prodInstallCmd.contains("/usr/sbin/chown -R root:wheel"))
        #expect(prodInstallCmd.contains("/usr/bin/killall -v -- 'coreaudiod'"))

        let prodUninstallCmd = try VirtualAudioDriverInstaller.uninstallShellCommand(
            installedURL: installed
        ).get()
        #expect(!prodUninstallCmd.contains("launchctl"))
        #expect(!prodUninstallCmd.contains("kickstart"))
        #expect(prodUninstallCmd.contains("/usr/bin/killall -v -- 'coreaudiod'"))

        // Destination path validation refuses non-.driver or root targets.
        if case .failure(.invalidBundle) = VirtualAudioDriverInstaller.uninstallShellCommand(
            installedURL: URL(fileURLWithPath: "/")
        ) {} else {
            Issue.record("expected destination validation failure for '/'")
        }
        if case .failure(.invalidBundle) = VirtualAudioDriverInstaller.uninstallShellCommand(
            installedURL: URL(fileURLWithPath: "/Library/Audio/Plug-Ins/HAL")
        ) {} else {
            Issue.record("expected destination validation failure for non-.driver directory")
        }
        if case .failure(.invalidBundle) = VirtualAudioDriverInstaller.posixSingleQuoted("/tmp/bad\0path") {
        } else {
            Issue.record("expected NUL-byte path rejection")
        }

        // Execute full install + uninstall against `/bin/sh` in temp directory.
        let hal = FakeVirtualAudioHAL(plugInLoaded: false)
        let idleProc = "ga0" + String(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(8))

        let installResult = VirtualAudioDriverInstaller.install(
            from: hostApp,
            installedURL: installed,
            hal: hal,
            waitTimeout: 0.2,
            includeRootOwnership: false,
            processName: idleProc
        ) { command in
            let res = runPosixShell(command)
            if case .success = res {
                hal.plugInLoaded = true
            }
            return res
        }
        #expect(installResult == .success(.ready(version: "26.12.8")))
        #expect(FileManager.default.fileExists(atPath: installed.appendingPathComponent("Contents/MacOS/GlassActAudio").path))
        #expect(!FileManager.default.fileExists(atPath: installed.path + ".staging"))

        let attrs = try FileManager.default.attributesOfItem(atPath: installed.path)
        if let perms = (attrs[.posixPermissions] as? NSNumber)?.uint16Value {
            #expect((perms & 0o022) == 0, "group/other write bits must be cleared")
        }

        // Plant a stray `.staging` directory to confirm uninstall cleans both paths.
        try FileManager.default.createDirectory(
            atPath: installed.path + ".staging",
            withIntermediateDirectories: true
        )

        let uninstallResult = VirtualAudioDriverInstaller.uninstall(
            hostBundleURL: hostApp,
            installedURL: installed,
            hal: hal,
            waitTimeout: 0.2,
            processName: idleProc
        ) { command in
            let res = runPosixShell(command)
            if case .success = res {
                hal.plugInLoaded = false
            }
            return res
        }
        if case .failure(let err) = uninstallResult {
            Issue.record("unexpected uninstall failure: \(err)")
        }
        #expect(!FileManager.default.fileExists(atPath: installed.path))
        #expect(!FileManager.default.fileExists(atPath: installed.path + ".staging"))
        #expect(VirtualAudioDriverInstaller.status(hostBundleURL: hostApp, installedURL: installed, hal: hal) == .notInstalled)
    }

    @Test("reloadCoreAudioShellCommand handles idle daemon, clean SIGTERM shutdown, and SIGKILL escalation")
    func reloadCoreAudioShellCommandSignalsTermAndEscalatesToKill() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ga-reload-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let suffix = String(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(8))

        // 1. Idle / non-running on-demand daemon exits 0 under `set -e`.
        let idleCmd = try VirtualAudioDriverInstaller.reloadCoreAudioShellCommand(
            processName: "gai" + suffix
        ).get()
        try runPosixShell("set -e\n" + idleCmd).get()

        // 2. Responsive daemon terminates cleanly on SIGTERM (15).
        let termName = "gat" + suffix // <= 11 chars (< BSD MAXCOMLEN 16)
        let termLink = root.appendingPathComponent(termName)
        try FileManager.default.createSymbolicLink(at: termLink, withDestinationURL: URL(fileURLWithPath: "/bin/sleep"))
        let termProc = Process()
        termProc.executableURL = termLink
        termProc.arguments = ["30"]
        try termProc.run()
        defer {
            if termProc.isRunning { termProc.terminate() }
        }

        let termCmd = try VirtualAudioDriverInstaller.reloadCoreAudioShellCommand(
            processName: termName
        ).get()
        try runPosixShell("set -e\n" + termCmd).get()
        termProc.waitUntilExit()
        #expect(termProc.terminationReason == .uncaughtSignal)
        #expect(termProc.terminationStatus == SIGTERM)

        // 3. Hung daemon ignoring SIGTERM escalates cleanly to SIGKILL (9) after grace window.
        let killName = "gak" + suffix
        let killLink = root.appendingPathComponent(killName)
        try FileManager.default.createSymbolicLink(at: killLink, withDestinationURL: URL(fileURLWithPath: "/bin/sh"))
        let readyPipe = Pipe()
        let hungProc = Process()
        hungProc.executableURL = killLink
        hungProc.arguments = ["-c", "trap '' TERM; printf 'R'; while :; do /bin/sleep 0.2; done"]
        hungProc.standardOutput = readyPipe
        hungProc.standardError = FileHandle.nullDevice
        try hungProc.run()
        defer {
            if hungProc.isRunning { kill(hungProc.processIdentifier, SIGKILL) }
        }
        let readyByte = try readyPipe.fileHandleForReading.read(upToCount: 1)
        #expect(readyByte == Data("R".utf8))

        let killCmd = try VirtualAudioDriverInstaller.reloadCoreAudioShellCommand(
            processName: killName
        ).get()
        try runPosixShell("set -e\n" + killCmd).get()
        hungProc.waitUntilExit()
        #expect(hungProc.terminationReason == .uncaughtSignal)
        #expect(hungProc.terminationStatus == SIGKILL)
    }

    // MARK: 6. End-to-end 5.1 & 7.1 Process Tap capture -> Opus Multistream -> AVAudioEngine playback

    @Test("VirtualAudioSessionController captures discrete 5.1 and 7.1 audio through Opus Multistream to offline AVAudioEngine")
    func endToEndSurroundCaptureToPlayback() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-surround-e2e-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let hal = FakeVirtualAudioHAL(plugInLoaded: true)
        let tapBackend = FakeProcessTapBackend()
        let controller = VirtualAudioSessionController(
            dataDirectory: dir,
            driverBundleID: VirtualAudioDriverConstants.defaultBundleID,
            hal: hal,
            tapBackend: tapBackend,
            deviceReadyTimeout: 0.5
        )
        defer { controller.stopSync() }

        let capture = try #require(SystemAudioCapture(codecs: SystemAudioCodec.supported))
        let packets = Mutex<[Data]>([])
        let failures = Mutex<[ProcessTapError]>([])

        // --- Phase 1: 5.1 Surround (6 channels) ---
        capture.setSink(codecs: WireCaps.audioOpus51) { data in
            packets.withLock { $0.append(data) }
        }
        controller.startSurround(channels: 6, audioCapture: capture) { error in
            failures.withLock { $0.append(error) }
        }

        // Wait until fake tap starts
        let started51 = await waitUntil(2.0) { tapBackend.latestHandle?.channels == 6 }
        #expect(started51)
        #expect(failures.withLock { $0.isEmpty })
        #expect(hal.driverActive && hal.driverChannels == 6)
        #expect(hal.defaultOutputDeviceID() == hal.virtualDeviceID)

        // Inject 5 blocks (2,400 frames = 50 ms) of 6-channel discrete sine tones
        let freqs51: [Float] = [220, 330, 440, 80, 550, 660]
        var pcm51 = [Float](repeating: 0, count: 2_400 * 6)
        for f in 0..<2_400 {
            let t = Float(f) / 48_000.0
            for ch in 0..<6 {
                pcm51[f * 6 + ch] = 0.25 * sin(2 * .pi * freqs51[ch] * t)
            }
        }
        try #require(tapBackend.latestHandle).injectInterleaved(pcm51)

        let got51 = await waitUntil(2.0) { packets.withLock { $0.count >= 5 } }
        #expect(got51)

        // Decode & render 5.1 offline through AVAudioEngine to verify discrete channels survive
        let blocks51 = packets.withLock { $0 }
        let receiver51 = SystemAudioReceiver()
        for (i, pkt) in blocks51.prefix(5).enumerated() {
            let header = try #require(pkt.withUnsafeBytes { AudioDatagram.parse($0) })
            #expect(header.codec == AudioCodec.opus51)
            #expect(header.sequence == UInt32(i))
            #expect(receiver51.insert(header, data: pkt, allowed: WireCaps.audioOpus51, nowUS: UInt64(i) * 10_000))
        }
        let layout51 = try #require(AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_MPEG_5_1_A))
        let format51 = AVAudioFormat(standardFormatWithSampleRate: 48_000, channelLayout: layout51)
        let engine51 = AVAudioEngine()
        try engine51.enableManualRenderingMode(.offline, format: format51, maximumFrameCount: 480)
        let player51 = try #require(SystemAudioOutput(codec: .opus51, engine: engine51))
        defer { player51.stop() }
        let out51 = try #require(AVAudioPCMBuffer(pcmFormat: format51, frameCapacity: 480))
        var decoded51 = [Float](repeating: 0, count: SystemAudioCodec.opus51.samples)
        let playout51 = try #require(receiver51.playout)
        var channelPeaks51 = [Float](repeating: 0, count: 6)
        for i in 0..<5 {
            let block = decoded51.withUnsafeMutableBufferPointer {
                playout51.read(nowUS: 20_000 + UInt64(i) * 10_000, into: $0)
            }
            #expect(block?.concealed == false)
            _ = try decoded51.withUnsafeBufferPointer { try player51.play($0) }
            #expect(try engine51.renderOffline(480, to: out51) == .success)
            let planes = try #require(out51.floatChannelData)
            for ch in 0..<6 {
                for f in 0..<480 {
                    channelPeaks51[ch] = max(channelPeaks51[ch], abs(planes[ch][f]))
                }
            }
        }
        for ch in 0..<6 {
            #expect(channelPeaks51[ch] > 0.05, "5.1 channel \(ch) should carry audio signal")
        }

        // --- Phase 2: Mid-session switch 5.1 -> 7.1 (8 channels) ---
        packets.withLock { $0.removeAll() }
        capture.setSink(codecs: WireCaps.audioOpus71) { data in
            packets.withLock { $0.append(data) }
        }
        controller.startSurround(channels: 8, audioCapture: capture) { error in
            failures.withLock { $0.append(error) }
        }
        let started71 = await waitUntil(2.0) { tapBackend.latestHandle?.channels == 8 }
        #expect(started71)
        #expect(hal.driverActive && hal.driverChannels == 8)
        #expect(hal.defaultOutputDeviceID() == hal.virtualDeviceID)

        let freqs71: [Float] = [220, 330, 440, 80, 550, 660, 770, 880]
        var pcm71 = [Float](repeating: 0, count: 1_920 * 8)
        for f in 0..<1_920 {
            let t = Float(f) / 48_000.0
            for ch in 0..<8 {
                pcm71[f * 8 + ch] = 0.25 * sin(2 * .pi * freqs71[ch] * t)
            }
        }
        try #require(tapBackend.latestHandle).injectInterleaved(pcm71)
        let got71 = await waitUntil(2.0) { packets.withLock { $0.count >= 4 } }
        #expect(got71)
        let first71Header = try #require(packets.withLock { $0.first }?.withUnsafeBytes { AudioDatagram.parse($0) })
        #expect(first71Header.codec == AudioCodec.opus71)
        #expect(first71Header.sequence == 0)

        // --- Phase 3: Clean stop restores original BuiltInSpeakerDevice & hides driver ---
        controller.stopSync()
        #expect(hal.defaultOutputDeviceID() == 10)
        #expect(!hal.driverActive)
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent(VirtualAudioOutputStore.fileName).path))
    }

    @Test("VirtualAudioSessionController restores physical output and reports failure when Process Tap fails")
    func tapFailureRestoresOutputImmediately() async {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-tapfail-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let hal = FakeVirtualAudioHAL(plugInLoaded: true)
        let tapBackend = FakeProcessTapBackend()
        tapBackend.failWith = .tapCreationFailed(-10851)
        let controller = VirtualAudioSessionController(
            dataDirectory: dir,
            driverBundleID: VirtualAudioDriverConstants.defaultBundleID,
            hal: hal,
            tapBackend: tapBackend,
            deviceReadyTimeout: 0.5
        )
        let capture = SystemAudioCapture(codecs: SystemAudioCodec.supported)!
        let receivedError = Mutex<ProcessTapError?>(nil)
        controller.startSurround(channels: 6, audioCapture: capture) { err in
            receivedError.withLock { $0 = err }
        }

        let gotErr = await waitUntil(2.0) { receivedError.withLock { $0 != nil } }
        #expect(gotErr)
        #expect(receivedError.withLock { $0 } == .tapCreationFailed(-10851))
        // Speakers MUST be back on BuiltInSpeakerDevice and driver hidden!
        #expect(hal.defaultOutputDeviceID() == 10)
        #expect(!hal.driverActive)
        #expect(!FileManager.default.fileExists(atPath: dir.appendingPathComponent(VirtualAudioOutputStore.fileName).path))
    }

    // MARK: 7. HostShareServer surround capability advertisement & crash recovery

    @Test("HostShareServer advertises audioOpus51|audioOpus71 only when virtual driver is loaded")
    func hostShareServerAdvertisesSurroundOnlyWhenDriverLoaded() {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-server-audio-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let hal = FakeVirtualAudioHAL(plugInLoaded: false)
        let tapBackend = FakeProcessTapBackend()
        let vController = VirtualAudioSessionController(
            dataDirectory: dir,
            driverBundleID: VirtualAudioDriverConstants.defaultBundleID,
            hal: hal,
            tapBackend: tapBackend,
            deviceReadyTimeout: 0.2
        )

        var options = HostShareServer.Options(
            videoEncoders: .tileOnly,
            capabilities: [.systemAudio, .screenLockObservation],
            dataDirectory: dir,
            viewerLogsDirectory: dir.appendingPathComponent("logs"),
            startCaptureOnConnect: true,
            requireScreenRecordingPreflight: false,
            agentPolicyStore: InMemoryAgentPolicyStore()
        )
        options.virtualAudioController = vController

        let server = HostShareServer(options: options) {
            InProcHostListener(port: 4433, datagramPort: 4434)
        }
        defer { server.stop() }

        // Driver NOT loaded: stereo only (systemAudio + audioOpus negotiates enhanced + RED)
        let stereoOnly = server.advertisedAudioCapabilities()
        #expect(stereoOnly == (WireCaps.systemAudio | WireCaps.audioOpus))
        #expect(!server.isVirtualAudioDriverLoaded)

        // Driver becomes loaded: advertises stereo + 5.1 + 7.1
        hal.plugInLoaded = true
        #expect(server.refreshVirtualAudioDriverAvailability())
        #expect(server.isVirtualAudioDriverLoaded)
        let withSurround = server.advertisedAudioCapabilities()
        #expect(withSurround == (WireCaps.systemAudio | WireCaps.audioOpus | WireCaps.audioOpus51 | WireCaps.audioOpus71))

        // Driver uninstalled: drops back to stereo only
        hal.plugInLoaded = false
        #expect(!server.refreshVirtualAudioDriverAvailability())
        #expect(server.advertisedAudioCapabilities() == (WireCaps.systemAudio | WireCaps.audioOpus))

        // Crash recovery hook restores stranded output device on launch
        hal.plugInLoaded = true
        let store = VirtualAudioOutputStore(dataDirectory: dir)
        store.save(SavedAudioOutput(previousDeviceUID: "BuiltInSpeakerDevice", hostPID: 9999, savedAtEpochSeconds: 100))
        _ = hal.writeDriverConfig(plugInID: hal.plugInID, active: true, channels: 8)
        _ = hal.setDefaultOutputDevice(deviceID: hal.virtualDeviceID)
        server.recoverInterruptedAudioOutput()
        #expect(hal.defaultOutputDeviceID() == 10)
        #expect(!hal.driverActive)
    }

    @Test("SystemAudioCapture.receiveInterleavedPCM enforces source selection, channel matching, discontinuities, and INV-10 silence")
    func receiveInterleavedPCMGuardsAndSilence() throws {
        let capture = try #require(SystemAudioCapture(codecs: SystemAudioCodec.supported))
        let srcA = ObjectIdentifier(NSObject.self)
        let srcB = ObjectIdentifier(VirtualAudioOutputStore.self)
        let packets = Mutex<[AudioDatagram]>([])

        capture.setSink(codecs: WireCaps.audioOpus51) { data in
            if let hdr = data.withUnsafeBytes({ AudioDatagram.parse($0) }) {
                packets.withLock { $0.append(hdr) }
            }
        }
        capture.select(srcA, enabled: true)

        let tone = (0..<(480 * 6)).map { i in 0.25 * sin(Float(i) * 0.05) }
        let silence = [Float](repeating: 0, count: 480 * 6)

        // Unselected source ignored
        capture.queue.sync {
            tone.withUnsafeBufferPointer {
                capture.receiveInterleavedPCM($0, channels: 6, discontinuity: false, from: srcB)
            }
        }
        #expect(packets.withLock { $0.isEmpty })

        // Wrong channel count ignored
        capture.queue.sync {
            tone.withUnsafeBufferPointer {
                capture.receiveInterleavedPCM($0, channels: 8, discontinuity: false, from: srcA)
            }
        }
        #expect(packets.withLock { $0.isEmpty })

        // Valid 5.1 tone emits generation N, sequence 0
        capture.queue.sync {
            tone.withUnsafeBufferPointer {
                capture.receiveInterleavedPCM($0, channels: 6, discontinuity: false, from: srcA)
            }
        }
        #expect(packets.withLock { $0.count } == 1)
        let firstGen = try #require(packets.withLock { $0.first?.generation })

        // Discontinuity resets encoder & bumps generation
        capture.queue.sync {
            tone.withUnsafeBufferPointer {
                capture.receiveInterleavedPCM($0, channels: 6, discontinuity: true, from: srcA)
            }
        }
        let afterDisc = packets.withLock { $0 }
        try #require(afterDisc.count == 2)
        #expect(afterDisc[1].generation != firstGen && afterDisc[1].sequence == 0)

        // Sustained silence drains 20-block hangover then emits 0 packets (INV-10)
        packets.withLock { $0.removeAll() }
        capture.queue.sync {
            silence.withUnsafeBufferPointer { buf in
                for _ in 0..<40 {
                    capture.receiveInterleavedPCM(buf, channels: 6, discontinuity: false, from: srcA)
                }
            }
        }
        #expect(packets.withLock { $0.count } == SystemAudioCodec.opus51.trailingPackets)
    }

    @Test("CoreAudioProcessTapBackend builds CATapDescription via Obj-C selectors with zero macOS 15 libswiftCoreAudio symbol imports")
    func processTapDescriptionPropertiesAndMachOSymbols() throws {
        let desc = CoreAudioProcessTapBackend.makeTapDescription(
            excludingProcesses: [42, 777],
            deviceUID: VirtualAudioDriverConstants.deviceUID,
            streamIndex: 0
        )
        #expect(desc.name == "Glass Act Audio Tap")
        #expect(desc.__processes == [NSNumber(value: UInt32(42)), NSNumber(value: UInt32(777))])
        #expect(desc.isExclusive)
        #expect(!desc.isMono)
        #expect(desc.deviceUID == VirtualAudioDriverConstants.deviceUID)
        #expect(desc.__stream == NSNumber(value: 0))
        #expect(desc.isPrivate)
        #expect(desc.muteBehavior == .unmuted)
        #expect(!desc.isMixdown)

        let emptyDesc = CoreAudioProcessTapBackend.makeTapDescription(
            excludingProcesses: [],
            deviceUID: "com.example.surround",
            streamIndex: 2
        )
        #expect(emptyDesc.__processes.isEmpty)
        #expect(emptyDesc.isExclusive)
        #expect(emptyDesc.deviceUID == "com.example.surround")
        #expect(emptyDesc.__stream == NSNumber(value: 2))
        #expect(emptyDesc.isPrivate)
        #expect(emptyDesc.muteBehavior == .unmuted)
        #expect(!emptyDesc.isMixdown)

        // Inspect the loaded Mach-O image containing GlassActShare via nm -mu to guarantee
        // macOS 14.x Hosts never import macOS 15-only CATapDescription Swift overlay symbols
        // from /usr/lib/swift/libswiftCoreAudio.dylib (DYLD Code 4: Symbol missing).
        let classPtr = unsafeBitCast(CoreAudioProcessTapBackend.self as AnyClass, to: UnsafeRawPointer.self)
        var dlInfo = Dl_info()
        #expect(dladdr(classPtr, &dlInfo) != 0)
        let imagePath = try #require(dlInfo.dli_fname.map { String(cString: $0) })
        #expect(FileManager.default.fileExists(atPath: imagePath))

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/nm")
        proc.arguments = ["-mu", imagePath]
        let outPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = FileHandle.nullDevice
        try proc.run()
        let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        #expect(proc.terminationStatus == 0)

        let nmOutput = try #require(String(data: outData, encoding: .utf8))
        #expect(nmOutput.contains("_OBJC_CLASS_$_CATapDescription"))
        #expect(nmOutput.contains("_AudioHardwareCreateProcessTap"))

        let catapOverlayImports = nmOutput
            .split(whereSeparator: \.isNewline)
            .filter { $0.contains("$sSo16CATapDescription") }
        #expect(
            catapOverlayImports.isEmpty,
            "Unexpected CATapDescription Swift overlay imports: \(catapOverlayImports)"
        )

        let allowedMacOS14CoreAudioOverlayPrefixes = [
            "_$s9CoreAudio013UnsafeMutableB17BufferListPointerV",
            "_$sSR9CoreAudio",
            "_$sSr9CoreAudio",
            "_$sSo11AudioBufferV",
            "_$sSo15AudioBufferListV",
            "_$sSo18AudioChannelLayoutV",
            "_$sSo23AudioChannelDescriptionV",
            "_$sSo26AudioObjectPropertyAddressV",
        ]
        let nonWeakCoreAudioOverlayImports = nmOutput
            .split(whereSeparator: \.isNewline)
            .filter { line in
                line.contains("(from libswiftCoreAudio)") && !line.contains("weak external")
            }
        for line in nonWeakCoreAudioOverlayImports {
            let allowed = allowedMacOS14CoreAudioOverlayPrefixes.contains { prefix in
                line.contains(prefix)
            }
            #expect(allowed, "Non-weak libswiftCoreAudio import may be missing on macOS 14.x: \(line)")
        }
    }

    private func waitUntil(_ seconds: Double, _ condition: () -> Bool) async -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            try? await Task.sleep(for: .milliseconds(10))
        }
        return condition()
    }
}
