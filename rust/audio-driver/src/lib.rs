//! Output-only Core Audio `AudioServerPlugIn` (`GlassActAudio.driver`) for
//! Glass Act macOS Host discrete surround capture (2.0 Stereo, 5.1 `MPEG_5_1_A`,
//! 7.1 `MPEG_7_1_C` at 48 kHz Float32).
//!
//! Key invariants:
//! - **Zero input streams** (`kAudioStreamPropertyDirection == 0` output only,
//!   empty input stream list, `CanBeDefaultDevice(input) == 0`) so macOS never
//!   creates a fake microphone and never triggers Microphone TCC prompts.
//! - **Hidden by default** on `Initialize()` (`kAudioPlugInPropertyDeviceList`
//!   is empty until Glass Act Host activates it via `kGlassActAudioPropertyConfig`).
//! - **Lock-free real-time IO**: `GetZeroTimeStamp`, `BeginIOOperation`,
//!   `DoIOOperation`, and `EndIOOperation` read only `AtomicU64` clock state and
//!   never block, lock mutexes held by property calls, or allocate memory (`INV-7`).
//! - **O(1) no-op `WriteMix` sink**: Host captures discrete multichannel audio
//!   upstream from `coreaudiod`'s mix engine via Core Audio Process Tap targeting
//!   this device's output stream.
//! - **Per-instance heap state** (no mutable global singletons) so unit tests can
//!   instantiate and tear down independent driver instances under ASan.

#![forbid(unsafe_op_in_unsafe_fn)]

/// Default `CFPlugIn` bundle identifier of `GlassActAudio.driver`.
pub const DEFAULT_BUNDLE_ID: &str = "app.glassact.audio-driver";
/// Stable Core Audio device UID exposed while the driver is active.
pub const DEVICE_UID: &str = "app.glassact.audio-driver.device";
/// Stable Core Audio device model UID.
pub const DEVICE_MODEL_UID: &str = "app.glassact.audio-driver.model";
/// Human-readable device name shown in macOS Sound settings while active.
pub const DEVICE_NAME: &str = "Glass Act Audio";
/// Manufacturer string reported on the plug-in and device objects.
pub const MANUFACTURER: &str = "Glass Act";
/// `CFPlugIn` factory UUID registered in `Apps/GlassActAudio-Info.plist`.
pub const FACTORY_UUID_STRING: &str = "7B5C2F1E-9A40-4D3B-8E6A-476C61737341";

/// Custom read/write `CFPropertyList` property selector on `kAudioObjectPlugInObject` (`'gacg'`).
pub const PROPERTY_CONFIG: u32 = 0x6761_6367;
/// Config dictionary schema version (`"version"`).
pub const CONFIG_PROTOCOL_VERSION: i32 = 1;
/// Fixed nominal and physical sample rate in Hz.
pub const SAMPLE_RATE: u32 = 48_000;
/// Frames per zero-timestamp ring period reported to `coreaudiod`.
pub const ZERO_TIMESTAMP_PERIOD: u32 = 16_384;

/// `kAudioObjectPlugInObject` (`1`).
pub const OBJECT_ID_PLUGIN: u32 = 1;
/// Virtual output `AudioDevice` object ID (`2`).
pub const OBJECT_ID_DEVICE: u32 = 2;
/// Single output `AudioStream` object ID (`3`).
pub const OBJECT_ID_STREAM_OUTPUT: u32 = 3;

/// Dictionary key (`CFBoolean`): publish (`true`) or hide (`false`) the virtual output device.
pub const CONFIG_KEY_ACTIVE: &str = "active";
/// Dictionary key (`CFNumber` `SInt32`): `2` (Stereo), `6` (5.1), or `8` (7.1).
pub const CONFIG_KEY_CHANNELS: &str = "channels";
/// Dictionary key (`CFNumber` `SInt32`, read-only): [`CONFIG_PROTOCOL_VERSION`].
pub const CONFIG_KEY_VERSION: &str = "version";
/// Dictionary key (`CFString`, read-only): [`DEVICE_UID`].
pub const CONFIG_KEY_DEVICE_UID: &str = "deviceUID";
/// Dictionary key (`CFBoolean`, read-only): whether Core Audio IO is currently running.
pub const CONFIG_KEY_IO_RUNNING: &str = "ioRunning";

#[cfg(target_os = "macos")]
pub mod ffi;

#[cfg(target_os = "macos")]
pub mod driver;

#[cfg(target_os = "macos")]
pub use driver::create_driver;

/// `CFPlugIn` factory entry point exported by `GlassActAudio.driver`
/// (`Apps/GlassActAudio-Info.plist` → `GlassActAudio_Create`) and linked by
/// `ShareTests` (`VirtualAudioDriverTests`).
///
/// # Safety
/// `in_requested_type_uuid` must be either null or a valid `CFTypeRef`
/// (typically `CFUUIDRef`) passed by `CFPlugIn` or test code.
#[cfg(all(target_os = "macos", feature = "capi"))]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn GlassActAudio_Create(
    in_allocator: ffi::CFAllocatorRef,
    in_requested_type_uuid: ffi::CFUUIDRef,
) -> *mut core::ffi::c_void {
    // SAFETY: Caller upholds the `CFPlugInFactoryFunction` contract.
    unsafe { driver::create_driver(in_allocator, in_requested_type_uuid) }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
