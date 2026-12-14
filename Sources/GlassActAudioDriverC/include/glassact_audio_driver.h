#ifndef GLASSACT_AUDIO_DRIVER_H
#define GLASSACT_AUDIO_DRIVER_H

#include <TargetConditionals.h>

#if defined(__APPLE__) && TARGET_OS_OSX

#include <CoreAudio/AudioServerPlugIn.h>
#include <CoreFoundation/CoreFoundation.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

/// Default CFPlugIn bundle identifier of `GlassActAudio.driver`.
#define kGlassActAudioDefaultBundleID "app.glassact.audio-driver"

/// Stable Core Audio device UID exposed while the driver is active.
#define kGlassActAudioDeviceUID "app.glassact.audio-driver.device"

/// Stable Core Audio device model UID.
#define kGlassActAudioDeviceModelUID "app.glassact.audio-driver.model"

/// Human-readable device name shown in macOS Sound settings while active.
#define kGlassActAudioDeviceName "Glass Act Audio"

/// Manufacturer string reported on the plug-in and device objects.
#define kGlassActAudioManufacturer "Glass Act"

/// CFPlugIn factory UUID registered in `GlassActAudio-Info.plist`.
#define kGlassActAudioFactoryUUIDString "7B5C2F1E-9A40-4D3B-8E6A-476C61737341"

/// Custom read/write CFPropertyList property on `kAudioObjectPlugInObject` (`'gacg'`).
/// Dictionary keys:
///   - `"active"` (CFBoolean): publish (`true`) or hide (`false`) the virtual output device
///   - `"channels"` (CFNumber int32): `2` (Stereo), `6` (5.1 MPEG_5_1_A), or `8` (7.1 MPEG_7_1_C)
///   - `"version"` (CFNumber int32, read-only): `kGlassActAudioConfigProtocolVersion`
///   - `"deviceUID"` (CFString, read-only): `kGlassActAudioDeviceUID`
///   - `"ioRunning"` (CFBoolean, read-only): whether Core Audio IO is currently running
enum {
    kGlassActAudioPropertyConfig = 0x67616367u, /* 'gacg' */
    kGlassActAudioConfigProtocolVersion = 1,
    kGlassActAudioSampleRate = 48000,
    kGlassActAudioZeroTimeStampPeriod = 16384,
    kGlassActAudioObjectID_PlugIn = kAudioObjectPlugInObject,
    kGlassActAudioObjectID_Device = 2,
    kGlassActAudioObjectID_StreamOutput = 3
};

#define kGlassActAudioConfigKeyActive "active"
#define kGlassActAudioConfigKeyChannels "channels"
#define kGlassActAudioConfigKeyVersion "version"
#define kGlassActAudioConfigKeyDeviceUID "deviceUID"
#define kGlassActAudioConfigKeyIORunning "ioRunning"

/// CFPlugIn factory entry point exported by `GlassActAudio.driver`.
/// Also callable directly in unit tests with a mock `AudioServerPlugInHostInterface`.
__attribute__((visibility("default")))
void * __nullable GlassActAudio_Create(CFAllocatorRef __nullable inAllocator,
                                       CFUUIDRef __nonnull inRequestedTypeUUID);

#if defined(__cplusplus)
}
#endif

#endif /* defined(__APPLE__) && TARGET_OS_OSX */

#endif /* GLASSACT_AUDIO_DRIVER_H */
