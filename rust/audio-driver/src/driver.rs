//! Per-instance `AudioServerPlugInDriverInterface` COM implementation and
//! lock-free real-time IO clock.

#![allow(non_upper_case_globals)]

use core::ffi::c_void;
use core::mem::{offset_of, size_of};
use core::ptr::{self, NonNull};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::ffi::*;
use crate::{
    CONFIG_KEY_ACTIVE, CONFIG_KEY_CHANNELS, CONFIG_KEY_DEVICE_UID, CONFIG_KEY_IO_RUNNING,
    CONFIG_KEY_VERSION, CONFIG_PROTOCOL_VERSION, DEVICE_MODEL_UID, DEVICE_NAME, DEVICE_UID,
    MANUFACTURER, OBJECT_ID_DEVICE, OBJECT_ID_PLUGIN, OBJECT_ID_STREAM_OUTPUT, PROPERTY_CONFIG,
    SAMPLE_RATE, ZERO_TIMESTAMP_PERIOD,
};

const CONFIG_ACTION_SET_CHANNELS: u64 = 1;
const DEFAULT_HOST_TICKS_PER_FRAME: f64 = 500.0;

const LABELS_STEREO: [AudioChannelLabel; 2] = [kAudioChannelLabel_Left, kAudioChannelLabel_Right];
const LABELS_5_1: [AudioChannelLabel; 6] = [
    kAudioChannelLabel_Left,
    kAudioChannelLabel_Right,
    kAudioChannelLabel_Center,
    kAudioChannelLabel_LFEScreen,
    kAudioChannelLabel_LeftSurround,
    kAudioChannelLabel_RightSurround,
];
const LABELS_7_1: [AudioChannelLabel; 8] = [
    kAudioChannelLabel_Left,
    kAudioChannelLabel_Right,
    kAudioChannelLabel_Center,
    kAudioChannelLabel_LFEScreen,
    kAudioChannelLabel_LeftSurround,
    kAudioChannelLabel_RightSurround,
    kAudioChannelLabel_RearSurroundLeft,
    kAudioChannelLabel_RearSurroundRight,
];

/// Wrapper making `NonNull<AudioServerPlugInHostInterface>` `Send` across the serial notify queue.
#[derive(Clone, Copy)]
struct HostPtr(NonNull<AudioServerPlugInHostInterface>);

// SAFETY: Core Audio guarantees the `AudioServerPlugInHostInterface` passed to `Initialize()`
// remains valid and thread-safe for `PropertiesChanged` and `RequestDeviceConfigurationChange`
// for the lifetime of the plug-in instance.
unsafe impl Send for HostPtr {}

struct DriverState {
    device_visible: bool,
    active_channels: u32,
    pending_channels: u32,
    io_client_count: u32,
}

/// Per-instance heap object backing an `AudioServerPlugInDriverRef`.
///
/// `#[repr(C)]` with `interface` at offset `0` is required by Core Audio's COM ABI:
/// `AudioServerPlugInDriverRef` is `AudioServerPlugInDriverInterface **`, i.e. a pointer
/// to this struct's first field.
#[repr(C)]
pub struct GlassActAudioDriver {
    pub(crate) interface: *const AudioServerPlugInDriverInterface,
    ref_count: AtomicU32,
    state: Mutex<DriverState>,
    host_slot: Arc<Mutex<Option<HostPtr>>>,
    notify_queue: SerialDispatchQueue,
    host_ticks_per_frame_bits: AtomicU64,
    anchor_host_time: AtomicU64,
    clock_seed: AtomicU64,
}

const _: () = assert!(offset_of!(GlassActAudioDriver, interface) == 0);

#[inline]
fn lock_unpoisoned<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

#[inline]
const fn is_valid_channel_count(ch: i32) -> bool {
    ch == 2 || ch == 6 || ch == 8
}

#[inline]
unsafe fn driver_from_raw<'a>(raw: *mut c_void) -> Option<&'a GlassActAudioDriver> {
    let ptr = raw.cast::<GlassActAudioDriver>();
    if ptr.is_null() {
        None
    } else {
        // SAFETY: Caller guarantees non-null `inDriver` points to a live `GlassActAudioDriver`.
        Some(unsafe { &*ptr })
    }
}

#[inline]
unsafe fn driver_from_ref<'a>(
    in_driver: AudioServerPlugInDriverRef,
) -> Option<&'a GlassActAudioDriver> {
    // SAFETY: `AudioServerPlugInDriverRef` is the same address as `*mut GlassActAudioDriver`.
    unsafe { driver_from_raw(in_driver.cast::<c_void>()) }
}

fn fill_stream_format(channels: u32) -> AudioStreamBasicDescription {
    let bytes_per_frame = (size_of::<Float32>() as u32).saturating_mul(channels);
    AudioStreamBasicDescription {
        m_sample_rate: SAMPLE_RATE as Float64,
        m_format_id: kAudioFormatLinearPCM,
        m_format_flags: kAudioFormatFlagIsFloat
            | kAudioFormatFlagsNativeEndian
            | kAudioFormatFlagIsPacked,
        m_bytes_per_packet: bytes_per_frame,
        m_frames_per_packet: 1,
        m_bytes_per_frame: bytes_per_frame,
        m_channels_per_frame: channels,
        m_bits_per_channel: 32,
        m_reserved: 0,
    }
}

#[inline]
const fn preferred_channel_layout_byte_size(channels: u32) -> u32 {
    (size_of::<AudioChannelLayoutHeader>()
        + (channels as usize) * size_of::<AudioChannelDescription>()) as u32
}

/// Writes a zero-initialized `AudioChannelLayout` with `channels` channel descriptions into `out_data`.
///
/// # Safety
/// `out_data` must be writable for at least `preferred_channel_layout_byte_size(channels)` bytes.
unsafe fn write_preferred_channel_layout(out_data: *mut c_void, channels: u32) {
    let labels: &[AudioChannelLabel] = match channels {
        6 => &LABELS_5_1,
        8 => &LABELS_7_1,
        _ => &LABELS_STEREO,
    };
    let total_bytes = preferred_channel_layout_byte_size(channels) as usize;
    // SAFETY: Caller checked `in_data_size >= needed` and `out_data` is non-null.
    unsafe { ptr::write_bytes(out_data.cast::<u8>(), 0, total_bytes) };

    let header = AudioChannelLayoutHeader {
        m_channel_layout_tag: kAudioChannelLayoutTag_UseChannelDescriptions,
        m_channel_bitmap: 0,
        m_number_channel_descriptions: labels.len() as u32,
    };
    // SAFETY: `out_data` has at least `12 + labels.len() * 20` writable bytes.
    unsafe {
        out_data
            .cast::<AudioChannelLayoutHeader>()
            .write_unaligned(header)
    };

    let desc_base = out_data
        .cast::<u8>()
        .wrapping_add(size_of::<AudioChannelLayoutHeader>())
        .cast::<AudioChannelDescription>();
    for (i, &label) in labels.iter().enumerate() {
        let desc = AudioChannelDescription {
            m_channel_label: label,
            m_channel_flags: 0,
            m_coordinates: [0.0; 3],
        };
        // SAFETY: `i < labels.len()` is within the checked `total_bytes` output buffer.
        unsafe { desc_base.add(i).write_unaligned(desc) };
    }
}

fn copy_config_dictionary(
    visible: bool,
    channels: u32,
    io_running: bool,
) -> Option<CFDictionaryRef> {
    let k_active = CfOwned::new_string(CONFIG_KEY_ACTIVE)?;
    let k_channels = CfOwned::new_string(CONFIG_KEY_CHANNELS)?;
    let k_version = CfOwned::new_string(CONFIG_KEY_VERSION)?;
    let k_uid = CfOwned::new_string(CONFIG_KEY_DEVICE_UID)?;
    let k_running = CfOwned::new_string(CONFIG_KEY_IO_RUNNING)?;

    let v_channels = CfOwned::new_i32(channels as i32)?;
    let v_version = CfOwned::new_i32(CONFIG_PROTOCOL_VERSION)?;
    let v_uid = CfOwned::new_string(DEVICE_UID)?;

    // SAFETY: `kCFBooleanTrue` and `kCFBooleanFalse` are immortal CoreFoundation singletons.
    let (v_active, v_running) = unsafe {
        (
            if visible {
                kCFBooleanTrue
            } else {
                kCFBooleanFalse
            },
            if io_running {
                kCFBooleanTrue
            } else {
                kCFBooleanFalse
            },
        )
    };

    let keys: [*const c_void; 5] = [
        k_active.as_ptr(),
        k_channels.as_ptr(),
        k_version.as_ptr(),
        k_uid.as_ptr(),
        k_running.as_ptr(),
    ];
    let values: [*const c_void; 5] = [
        v_active,
        v_channels.as_ptr(),
        v_version.as_ptr(),
        v_uid.as_ptr(),
        v_running,
    ];

    // SAFETY: `keys` and `values` each hold 5 valid `CFTypeRef`s; standard CF callbacks retain them.
    let dict = unsafe {
        CFDictionaryCreate(
            kCFAllocatorDefault,
            keys.as_ptr(),
            values.as_ptr(),
            5,
            &raw const kCFTypeDictionaryKeyCallBacks,
            &raw const kCFTypeDictionaryValueCallBacks,
        )
    };
    // SAFETY: `CFDictionaryCreate` follows the Create rule (+1 ownership) or returns null.
    unsafe { CfOwned::from_created(dict) }.map(CfOwned::into_raw)
}

impl GlassActAudioDriver {
    fn dispatch_properties_changed(
        &self,
        object_id: AudioObjectID,
        addresses: &[AudioObjectPropertyAddress],
    ) {
        if addresses.is_empty() || addresses.len() > 4 {
            return;
        }
        let mut buf = [AudioObjectPropertyAddress {
            m_selector: 0,
            m_scope: 0,
            m_element: 0,
        }; 4];
        let count = addresses.len();
        buf[..count].copy_from_slice(addresses);
        let host_slot = Arc::clone(&self.host_slot);

        self.notify_queue.async_box(move || {
            let host_opt = *lock_unpoisoned(&host_slot);
            if let Some(HostPtr(host_nn)) = host_opt {
                let host_ptr = host_nn.as_ptr().cast_const();
                // SAFETY: `host_ptr` is valid while `host_slot` is `Some` (cleared before `Release` drains).
                if let Some(cb) = unsafe { (*host_ptr).properties_changed } {
                    // SAFETY: `buf` holds `count` initialized `AudioObjectPropertyAddress` entries.
                    let _ = unsafe { cb(host_ptr, object_id, count as u32, buf.as_ptr()) };
                }
            }
        });
    }

    fn dispatch_request_config_change(&self, action: u64, channels: u32) {
        let host_slot = Arc::clone(&self.host_slot);
        self.notify_queue.async_box(move || {
            let host_opt = *lock_unpoisoned(&host_slot);
            if let Some(HostPtr(host_nn)) = host_opt {
                let host_ptr = host_nn.as_ptr().cast_const();
                // SAFETY: `host_ptr` is valid while `host_slot` is `Some`.
                if let Some(cb) = unsafe { (*host_ptr).request_device_configuration_change } {
                    let info = (channels as usize) as *mut c_void;
                    // SAFETY: Invokes host callback on our dedicated serial queue (never holding locks).
                    let _ = unsafe { cb(host_ptr, OBJECT_ID_DEVICE, action, info) };
                }
            }
        });
    }
}

// MARK: - Helper to write typed values cleanly even into unaligned caller buffers

#[inline]
unsafe fn write_out<T: Copy>(
    in_data_size: u32,
    out_data_size: *mut u32,
    out_data: *mut c_void,
    val: T,
) -> OSStatus {
    let needed = size_of::<T>() as u32;
    if in_data_size < needed {
        return kAudioHardwareBadPropertySizeError;
    }
    // SAFETY: Caller verified `out_data` and `out_data_size` are non-null and `in_data_size >= needed`.
    unsafe {
        out_data.cast::<T>().write_unaligned(val);
        out_data_size.write_unaligned(needed);
    }
    kAudioHardwareNoError
}

#[inline]
unsafe fn write_cf_string_out(
    in_data_size: u32,
    out_data_size: *mut u32,
    out_data: *mut c_void,
    s: &str,
) -> OSStatus {
    let needed = size_of::<CFStringRef>() as u32;
    if in_data_size < needed {
        return kAudioHardwareBadPropertySizeError;
    }
    let Some(cf) = CfOwned::new_string(s) else {
        return kAudioHardwareUnspecifiedError;
    };
    // SAFETY: Transfers `+1` retained `CFStringRef` ownership to the Core Audio caller.
    unsafe {
        out_data
            .cast::<CFStringRef>()
            .write_unaligned(cf.into_raw());
        out_data_size.write_unaligned(needed);
    }
    kAudioHardwareNoError
}

// MARK: - IUnknown

unsafe extern "C" fn driver_add_ref(in_driver: *mut c_void) -> ULONG {
    let Some(driver) = (unsafe { driver_from_raw(in_driver) }) else {
        return 0;
    };
    let prev = driver.ref_count.fetch_add(1, Ordering::Relaxed);
    if prev > i32::MAX as u32 {
        std::process::abort();
    }
    prev + 1
}

unsafe extern "C" fn driver_release(in_driver: *mut c_void) -> ULONG {
    if in_driver.is_null() {
        return 0;
    }
    let driver_ptr = in_driver.cast::<GlassActAudioDriver>();
    // SAFETY: `driver_ptr` is non-null and owned by a COM reference holder.
    let prev = unsafe { (*driver_ptr).ref_count.fetch_sub(1, Ordering::AcqRel) };
    if prev == 0 {
        std::process::abort();
    }
    if prev == 1 {
        // Disarm host callbacks and drain already-enqueued notifications before freeing `driver_ptr`.
        // SAFETY: Last reference (`AcqRel` synchronized with all prior `Release` calls); unique ownership.
        let boxed = unsafe { Box::from_raw(driver_ptr) };
        *lock_unpoisoned(&boxed.host_slot) = None;
        boxed.notify_queue.drain();
        drop(boxed);
        return 0;
    }
    prev - 1
}

unsafe extern "C" fn driver_query_interface(
    in_driver: *mut c_void,
    in_uuid: REFIID,
    out_interface: *mut LPVOID,
) -> HRESULT {
    if !out_interface.is_null() {
        // SAFETY: `out_interface` was checked non-null.
        unsafe { out_interface.write_unaligned(ptr::null_mut()) };
    }
    if in_driver.is_null() || out_interface.is_null() {
        return E_POINTER;
    }
    if in_uuid.bytes == IUNKNOWN_UUID_BYTES || in_uuid.bytes == DRIVER_INTERFACE_UUID_BYTES {
        // SAFETY: `in_driver` is non-null and valid.
        unsafe {
            driver_add_ref(in_driver);
            out_interface.write_unaligned(in_driver);
        }
        return S_OK;
    }
    E_NOINTERFACE
}

// MARK: - Basic Operations

unsafe extern "C" fn driver_initialize(
    in_driver: AudioServerPlugInDriverRef,
    in_host: AudioServerPlugInHostRef,
) -> OSStatus {
    let Some(driver) = (unsafe { driver_from_ref(in_driver) }) else {
        return kAudioHardwareIllegalOperationError;
    };
    let Some(host_nn) = NonNull::new(in_host.cast_mut()) else {
        return kAudioHardwareIllegalOperationError;
    };

    let mut tb = mach_timebase_info_data_t { numer: 0, denom: 0 };
    // SAFETY: `tb` is a valid stack struct pointer.
    let kr = unsafe { mach_timebase_info(&raw mut tb) };
    if kr != KERN_SUCCESS || tb.numer == 0 || tb.denom == 0 {
        tb.numer = 1;
        tb.denom = 1;
    }
    let host_clock_frequency = (tb.denom as f64 / tb.numer as f64) * 1_000_000_000.0;
    let ticks_per_frame = host_clock_frequency / (SAMPLE_RATE as f64);

    *lock_unpoisoned(&driver.host_slot) = Some(HostPtr(host_nn));
    {
        let mut st = lock_unpoisoned(&driver.state);
        st.device_visible = false;
        st.active_channels = 2;
        st.pending_channels = 2;
        st.io_client_count = 0;
    }

    driver
        .host_ticks_per_frame_bits
        .store(ticks_per_frame.to_bits(), Ordering::Release);
    // SAFETY: `mach_absolute_time` is lock-free and always safe to call on macOS.
    let now = unsafe { mach_absolute_time() };
    driver.anchor_host_time.store(now, Ordering::Release);
    driver.clock_seed.store(1, Ordering::Release);
    kAudioHardwareNoError
}

unsafe extern "C" fn driver_create_device(
    _in_driver: AudioServerPlugInDriverRef,
    _in_description: CFDictionaryRef,
    _in_client_info: *const AudioServerPlugInClientInfo,
    _out_device_object_id: *mut AudioObjectID,
) -> OSStatus {
    kAudioHardwareUnsupportedOperationError
}

unsafe extern "C" fn driver_destroy_device(
    _in_driver: AudioServerPlugInDriverRef,
    _in_device_object_id: AudioObjectID,
) -> OSStatus {
    kAudioHardwareUnsupportedOperationError
}

unsafe extern "C" fn driver_add_device_client(
    in_driver: AudioServerPlugInDriverRef,
    in_device_object_id: AudioObjectID,
    _in_client_info: *const AudioServerPlugInClientInfo,
) -> OSStatus {
    if in_driver.is_null() || in_device_object_id != OBJECT_ID_DEVICE {
        return kAudioHardwareBadObjectError;
    }
    kAudioHardwareNoError
}

unsafe extern "C" fn driver_remove_device_client(
    in_driver: AudioServerPlugInDriverRef,
    in_device_object_id: AudioObjectID,
    _in_client_info: *const AudioServerPlugInClientInfo,
) -> OSStatus {
    if in_driver.is_null() || in_device_object_id != OBJECT_ID_DEVICE {
        return kAudioHardwareBadObjectError;
    }
    kAudioHardwareNoError
}

unsafe extern "C" fn driver_perform_device_configuration_change(
    in_driver: AudioServerPlugInDriverRef,
    in_device_object_id: AudioObjectID,
    in_change_action: u64,
    in_change_info: *mut c_void,
) -> OSStatus {
    let Some(driver) = (unsafe { driver_from_ref(in_driver) }) else {
        return kAudioHardwareBadObjectError;
    };
    if in_device_object_id != OBJECT_ID_DEVICE {
        return kAudioHardwareBadObjectError;
    }
    if in_change_action != CONFIG_ACTION_SET_CHANNELS {
        return kAudioHardwareIllegalOperationError;
    }
    let requested = (in_change_info as usize) as i32;
    if !is_valid_channel_count(requested) {
        return kAudioHardwareIllegalOperationError;
    }

    {
        let mut st = lock_unpoisoned(&driver.state);
        st.active_channels = requested as u32;
        st.pending_channels = requested as u32;
    }
    driver.clock_seed.fetch_add(1, Ordering::AcqRel);

    let changed = [AudioObjectPropertyAddress {
        m_selector: PROPERTY_CONFIG,
        m_scope: kAudioObjectPropertyScopeGlobal,
        m_element: kAudioObjectPropertyElementMain,
    }];
    driver.dispatch_properties_changed(OBJECT_ID_PLUGIN, &changed);
    kAudioHardwareNoError
}

unsafe extern "C" fn driver_abort_device_configuration_change(
    in_driver: AudioServerPlugInDriverRef,
    in_device_object_id: AudioObjectID,
    _in_change_action: u64,
    _in_change_info: *mut c_void,
) -> OSStatus {
    let Some(driver) = (unsafe { driver_from_ref(in_driver) }) else {
        return kAudioHardwareBadObjectError;
    };
    if in_device_object_id != OBJECT_ID_DEVICE {
        return kAudioHardwareBadObjectError;
    }
    let mut st = lock_unpoisoned(&driver.state);
    st.pending_channels = st.active_channels;
    kAudioHardwareNoError
}

// MARK: - PlugIn Property Operations

fn plugin_has_property(addr: &AudioObjectPropertyAddress) -> bool {
    if addr.m_element != kAudioObjectPropertyElementMain {
        return false;
    }
    match addr.m_selector {
        kAudioObjectPropertyBaseClass
        | kAudioObjectPropertyClass
        | kAudioObjectPropertyOwner
        | kAudioObjectPropertyManufacturer
        | kAudioObjectPropertyOwnedObjects
        | kAudioPlugInPropertyDeviceList
        | kAudioPlugInPropertyTranslateUIDToDevice
        | kAudioPlugInPropertyResourceBundle
        | kAudioObjectPropertyCustomPropertyInfoList
        | PROPERTY_CONFIG => addr.m_scope == kAudioObjectPropertyScopeGlobal,
        _ => false,
    }
}

fn plugin_get_property_data_size(
    driver: &GlassActAudioDriver,
    addr: &AudioObjectPropertyAddress,
) -> Result<u32, OSStatus> {
    if !plugin_has_property(addr) {
        return Err(kAudioHardwareUnknownPropertyError);
    }
    let size = match addr.m_selector {
        kAudioObjectPropertyBaseClass | kAudioObjectPropertyClass => {
            size_of::<AudioClassID>() as u32
        }
        kAudioObjectPropertyOwner | kAudioPlugInPropertyTranslateUIDToDevice => {
            size_of::<AudioObjectID>() as u32
        }
        kAudioObjectPropertyManufacturer | kAudioPlugInPropertyResourceBundle => {
            size_of::<CFStringRef>() as u32
        }
        kAudioObjectPropertyOwnedObjects | kAudioPlugInPropertyDeviceList => {
            let visible = lock_unpoisoned(&driver.state).device_visible;
            if visible {
                size_of::<AudioObjectID>() as u32
            } else {
                0
            }
        }
        kAudioObjectPropertyCustomPropertyInfoList => {
            size_of::<AudioServerPlugInCustomPropertyInfo>() as u32
        }
        PROPERTY_CONFIG => size_of::<CFPropertyListRef>() as u32,
        _ => return Err(kAudioHardwareUnknownPropertyError),
    };
    Ok(size)
}

unsafe fn plugin_get_property_data(
    driver: &GlassActAudioDriver,
    addr: &AudioObjectPropertyAddress,
    in_qualifier_data_size: u32,
    in_qualifier_data: *const c_void,
    in_data_size: u32,
    out_data_size: *mut u32,
    out_data: *mut c_void,
) -> OSStatus {
    if !plugin_has_property(addr) {
        return kAudioHardwareUnknownPropertyError;
    }
    match addr.m_selector {
        kAudioObjectPropertyBaseClass => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, kAudioObjectClassID) }
        }
        kAudioObjectPropertyClass => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, kAudioPlugInClassID) }
        }
        kAudioObjectPropertyOwner => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, kAudioObjectUnknown) }
        }
        kAudioObjectPropertyManufacturer => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_cf_string_out(in_data_size, out_data_size, out_data, MANUFACTURER) }
        }
        kAudioPlugInPropertyResourceBundle => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_cf_string_out(in_data_size, out_data_size, out_data, "") }
        }
        kAudioObjectPropertyOwnedObjects | kAudioPlugInPropertyDeviceList => {
            let visible = lock_unpoisoned(&driver.state).device_visible;
            let item_size = size_of::<AudioObjectID>() as u32;
            let max_items = in_data_size / item_size;
            let count = u32::from(visible);
            let to_copy = count.min(max_items);
            if to_copy == 1 {
                // SAFETY: `max_items >= 1` guarantees `in_data_size >= 4` and `out_data` non-null.
                unsafe {
                    out_data
                        .cast::<AudioObjectID>()
                        .write_unaligned(OBJECT_ID_DEVICE)
                };
            }
            // SAFETY: `out_data_size` is non-null.
            unsafe { out_data_size.write_unaligned(to_copy * item_size) };
            kAudioHardwareNoError
        }
        kAudioPlugInPropertyTranslateUIDToDevice => {
            if in_data_size < size_of::<AudioObjectID>() as u32 {
                return kAudioHardwareBadPropertySizeError;
            }
            if in_qualifier_data_size != size_of::<CFStringRef>() as u32
                || in_qualifier_data.is_null()
            {
                return kAudioHardwareBadPropertySizeError;
            }
            // SAFETY: `in_qualifier_data` is non-null and holds `size_of::<CFStringRef>()` bytes.
            let uid = unsafe { in_qualifier_data.cast::<CFStringRef>().read_unaligned() };
            if uid.is_null() {
                return kAudioHardwareIllegalOperationError;
            }
            // SAFETY: `uid` is a non-null `CFTypeRef` passed by the caller.
            if unsafe { CFGetTypeID(uid) != CFStringGetTypeID() } {
                return kAudioHardwareIllegalOperationError;
            }
            let Some(expected_uid) = CfOwned::new_string(DEVICE_UID) else {
                return kAudioHardwareUnspecifiedError;
            };
            let visible = lock_unpoisoned(&driver.state).device_visible;
            // SAFETY: Both `uid` and `expected_uid` are valid `CFStringRef`s.
            let matches = visible && unsafe { CFEqual(uid, expected_uid.as_ptr()) != CF_FALSE };
            let dev_id = if matches {
                OBJECT_ID_DEVICE
            } else {
                kAudioObjectUnknown
            };
            // SAFETY: `in_data_size >= 4` checked above.
            unsafe { write_out(in_data_size, out_data_size, out_data, dev_id) }
        }
        kAudioObjectPropertyCustomPropertyInfoList => {
            let item_size = size_of::<AudioServerPlugInCustomPropertyInfo>() as u32;
            let max_items = in_data_size / item_size;
            let to_copy = u32::from(max_items >= 1);
            if to_copy == 1 {
                let info = AudioServerPlugInCustomPropertyInfo {
                    m_selector: PROPERTY_CONFIG,
                    m_property_data_type: kAudioServerPlugInCustomPropertyDataTypeCFPropertyList,
                    m_qualifier_data_type: kAudioServerPlugInCustomPropertyDataTypeNone,
                };
                // SAFETY: `in_data_size >= item_size` and `out_data` non-null.
                unsafe {
                    out_data
                        .cast::<AudioServerPlugInCustomPropertyInfo>()
                        .write_unaligned(info);
                }
            }
            // SAFETY: `out_data_size` is non-null.
            unsafe { out_data_size.write_unaligned(to_copy * item_size) };
            kAudioHardwareNoError
        }
        PROPERTY_CONFIG => {
            if in_data_size < size_of::<CFPropertyListRef>() as u32 {
                return kAudioHardwareBadPropertySizeError;
            }
            let (visible, channels, io_running) = {
                let st = lock_unpoisoned(&driver.state);
                (
                    st.device_visible,
                    st.active_channels,
                    st.io_client_count > 0,
                )
            };
            let Some(dict) = copy_config_dictionary(visible, channels, io_running) else {
                return kAudioHardwareUnspecifiedError;
            };
            // SAFETY: Transfers `+1` retained `CFDictionaryRef` to the caller.
            unsafe { write_out(in_data_size, out_data_size, out_data, dict) }
        }
        _ => kAudioHardwareUnknownPropertyError,
    }
}

unsafe fn plugin_set_property_data(
    driver: &GlassActAudioDriver,
    addr: &AudioObjectPropertyAddress,
    in_data_size: u32,
    in_data: *const c_void,
) -> OSStatus {
    if !plugin_has_property(addr) {
        return kAudioHardwareUnknownPropertyError;
    }
    if addr.m_selector != PROPERTY_CONFIG {
        return kAudioHardwareUnsupportedOperationError;
    }
    if in_data_size != size_of::<CFPropertyListRef>() as u32 || in_data.is_null() {
        return kAudioHardwareBadPropertySizeError;
    }
    // SAFETY: `in_data` is non-null with exact `CFPropertyListRef` pointer size.
    let plist = unsafe { in_data.cast::<CFPropertyListRef>().read_unaligned() };
    if plist.is_null() {
        return kAudioHardwareIllegalOperationError;
    }
    // SAFETY: `plist` is a non-null `CFTypeRef` supplied by the caller.
    if unsafe { CFGetTypeID(plist) != CFDictionaryGetTypeID() } {
        return kAudioHardwareIllegalOperationError;
    }

    let (Some(k_active), Some(k_channels)) = (
        CfOwned::new_string(CONFIG_KEY_ACTIVE),
        CfOwned::new_string(CONFIG_KEY_CHANNELS),
    ) else {
        return kAudioHardwareUnspecifiedError;
    };

    let mut requested_active: Option<bool> = None;
    // SAFETY: `plist` was verified to be a `CFDictionaryRef`; `k_active` is a valid `CFStringRef`.
    let active_val = unsafe { CFDictionaryGetValue(plist, k_active.as_ptr()) };
    if !active_val.is_null() {
        // SAFETY: `active_val` is a non-null value stored in `plist`.
        if unsafe { CFGetTypeID(active_val) != CFBooleanGetTypeID() } {
            return kAudioHardwareIllegalOperationError;
        }
        // SAFETY: `active_val` was verified to be a `CFBooleanRef`.
        requested_active = Some(unsafe { CFBooleanGetValue(active_val) != CF_FALSE });
    }

    let mut requested_channels: Option<u32> = None;
    // SAFETY: `plist` is a valid `CFDictionaryRef`; `k_channels` is a valid `CFStringRef`.
    let channels_val = unsafe { CFDictionaryGetValue(plist, k_channels.as_ptr()) };
    if !channels_val.is_null() {
        let mut ch: i32 = 0;
        // SAFETY: `channels_val` is non-null; `CFGetTypeID` guards `CFNumberGetValue`.
        let ok = unsafe {
            CFGetTypeID(channels_val) == CFNumberGetTypeID()
                && CFNumberGetValue(
                    channels_val,
                    kCFNumberSInt32Type,
                    (&raw mut ch).cast::<c_void>(),
                ) != CF_FALSE
        };
        if !ok || !is_valid_channel_count(ch) {
            return kAudioHardwareIllegalOperationError;
        }
        requested_channels = Some(ch as u32);
    }

    if requested_active.is_none() && requested_channels.is_none() {
        return kAudioHardwareIllegalOperationError;
    }

    let mut notify_plugin_list = false;
    let mut notify_config_only = false;
    let mut request_device_reconfig: Option<u32> = None;

    {
        let mut st = lock_unpoisoned(&driver.state);
        let was_visible = st.device_visible;
        let new_visible = requested_active.unwrap_or(was_visible);
        let target_channels = requested_channels.unwrap_or(st.active_channels);

        match (was_visible, new_visible) {
            (false, false) => {
                if st.active_channels != target_channels {
                    st.active_channels = target_channels;
                    st.pending_channels = target_channels;
                    notify_config_only = true;
                }
            }
            (false, true) => {
                // Publish directly in the requested channel layout before any client opens IO.
                st.active_channels = target_channels;
                st.pending_channels = target_channels;
                st.device_visible = true;
                notify_plugin_list = true;
            }
            (true, false) => {
                st.device_visible = false;
                st.active_channels = target_channels;
                st.pending_channels = target_channels;
                notify_plugin_list = true;
            }
            (true, true) => {
                // Already visible: structural channel changes MUST go through
                // `RequestDeviceConfigurationChange` -> `PerformDeviceConfigurationChange`.
                if target_channels != st.active_channels || target_channels != st.pending_channels {
                    st.pending_channels = target_channels;
                    request_device_reconfig = Some(target_channels);
                }
            }
        }
    }

    if notify_plugin_list {
        let changed = [
            AudioObjectPropertyAddress {
                m_selector: kAudioObjectPropertyOwnedObjects,
                m_scope: kAudioObjectPropertyScopeGlobal,
                m_element: kAudioObjectPropertyElementMain,
            },
            AudioObjectPropertyAddress {
                m_selector: kAudioPlugInPropertyDeviceList,
                m_scope: kAudioObjectPropertyScopeGlobal,
                m_element: kAudioObjectPropertyElementMain,
            },
            AudioObjectPropertyAddress {
                m_selector: PROPERTY_CONFIG,
                m_scope: kAudioObjectPropertyScopeGlobal,
                m_element: kAudioObjectPropertyElementMain,
            },
        ];
        driver.dispatch_properties_changed(OBJECT_ID_PLUGIN, &changed);
    } else if let Some(ch) = request_device_reconfig {
        driver.dispatch_request_config_change(CONFIG_ACTION_SET_CHANNELS, ch);
    } else if notify_config_only {
        let changed = [AudioObjectPropertyAddress {
            m_selector: PROPERTY_CONFIG,
            m_scope: kAudioObjectPropertyScopeGlobal,
            m_element: kAudioObjectPropertyElementMain,
        }];
        driver.dispatch_properties_changed(OBJECT_ID_PLUGIN, &changed);
    }

    kAudioHardwareNoError
}

// MARK: - Device Property Operations (Strictly Output-Only)

fn device_has_property(addr: &AudioObjectPropertyAddress) -> bool {
    if addr.m_element != kAudioObjectPropertyElementMain {
        return false;
    }
    match addr.m_selector {
        kAudioObjectPropertyBaseClass
        | kAudioObjectPropertyClass
        | kAudioObjectPropertyOwner
        | kAudioObjectPropertyName
        | kAudioObjectPropertyManufacturer
        | kAudioDevicePropertyDeviceUID
        | kAudioDevicePropertyModelUID
        | kAudioDevicePropertyTransportType
        | kAudioDevicePropertyRelatedDevices
        | kAudioDevicePropertyClockDomain
        | kAudioDevicePropertyDeviceIsAlive
        | kAudioDevicePropertyDeviceIsRunning
        | kAudioDevicePropertyNominalSampleRate
        | kAudioDevicePropertyAvailableNominalSampleRates
        | kAudioDevicePropertyIsHidden
        | kAudioDevicePropertyZeroTimeStampPeriod
        | kAudioDevicePropertyClockAlgorithm
        | kAudioDevicePropertyClockIsStable
        | kAudioDevicePropertyWantsControlsRestored
        | kAudioDevicePropertyWantsStreamFormatsRestored => {
            addr.m_scope == kAudioObjectPropertyScopeGlobal
        }
        kAudioObjectPropertyOwnedObjects
        | kAudioObjectPropertyControlList
        | kAudioDevicePropertyStreams
        | kAudioDevicePropertyDeviceCanBeDefaultDevice
        | kAudioDevicePropertyDeviceCanBeDefaultSystemDevice
        | kAudioDevicePropertyLatency
        | kAudioDevicePropertySafetyOffset => {
            addr.m_scope == kAudioObjectPropertyScopeGlobal
                || addr.m_scope == kAudioObjectPropertyScopeInput
                || addr.m_scope == kAudioObjectPropertyScopeOutput
        }
        kAudioDevicePropertyPreferredChannelsForStereo
        | kAudioDevicePropertyPreferredChannelLayout => {
            // Strictly output-only: input scope has zero channels and zero streams.
            addr.m_scope == kAudioObjectPropertyScopeOutput
        }
        _ => false,
    }
}

fn device_get_property_data_size(
    driver: &GlassActAudioDriver,
    addr: &AudioObjectPropertyAddress,
) -> Result<u32, OSStatus> {
    if !device_has_property(addr) {
        return Err(kAudioHardwareUnknownPropertyError);
    }
    let size = match addr.m_selector {
        kAudioObjectPropertyBaseClass | kAudioObjectPropertyClass => {
            size_of::<AudioClassID>() as u32
        }
        kAudioObjectPropertyOwner | kAudioDevicePropertyRelatedDevices => {
            size_of::<AudioObjectID>() as u32
        }
        kAudioObjectPropertyName
        | kAudioObjectPropertyManufacturer
        | kAudioDevicePropertyDeviceUID
        | kAudioDevicePropertyModelUID => size_of::<CFStringRef>() as u32,
        kAudioDevicePropertyTransportType
        | kAudioDevicePropertyClockDomain
        | kAudioDevicePropertyDeviceIsAlive
        | kAudioDevicePropertyDeviceIsRunning
        | kAudioDevicePropertyDeviceCanBeDefaultDevice
        | kAudioDevicePropertyDeviceCanBeDefaultSystemDevice
        | kAudioDevicePropertyLatency
        | kAudioDevicePropertySafetyOffset
        | kAudioDevicePropertyIsHidden
        | kAudioDevicePropertyZeroTimeStampPeriod
        | kAudioDevicePropertyClockAlgorithm
        | kAudioDevicePropertyClockIsStable
        | kAudioDevicePropertyWantsControlsRestored
        | kAudioDevicePropertyWantsStreamFormatsRestored => size_of::<u32>() as u32,
        kAudioDevicePropertyNominalSampleRate => size_of::<Float64>() as u32,
        kAudioDevicePropertyAvailableNominalSampleRates => size_of::<AudioValueRange>() as u32,
        kAudioObjectPropertyControlList => 0,
        kAudioObjectPropertyOwnedObjects | kAudioDevicePropertyStreams => {
            if addr.m_scope == kAudioObjectPropertyScopeInput {
                0
            } else {
                size_of::<AudioObjectID>() as u32
            }
        }
        kAudioDevicePropertyPreferredChannelsForStereo => 2 * (size_of::<u32>() as u32),
        kAudioDevicePropertyPreferredChannelLayout => {
            let ch = lock_unpoisoned(&driver.state).active_channels;
            preferred_channel_layout_byte_size(ch)
        }
        _ => return Err(kAudioHardwareUnknownPropertyError),
    };
    Ok(size)
}

unsafe fn device_get_property_data(
    driver: &GlassActAudioDriver,
    addr: &AudioObjectPropertyAddress,
    in_data_size: u32,
    out_data_size: *mut u32,
    out_data: *mut c_void,
) -> OSStatus {
    if !device_has_property(addr) {
        return kAudioHardwareUnknownPropertyError;
    }
    match addr.m_selector {
        kAudioObjectPropertyBaseClass => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, kAudioObjectClassID) }
        }
        kAudioObjectPropertyClass => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, kAudioDeviceClassID) }
        }
        kAudioObjectPropertyOwner => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, OBJECT_ID_PLUGIN) }
        }
        kAudioObjectPropertyName => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_cf_string_out(in_data_size, out_data_size, out_data, DEVICE_NAME) }
        }
        kAudioObjectPropertyManufacturer => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_cf_string_out(in_data_size, out_data_size, out_data, MANUFACTURER) }
        }
        kAudioDevicePropertyDeviceUID => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_cf_string_out(in_data_size, out_data_size, out_data, DEVICE_UID) }
        }
        kAudioDevicePropertyModelUID => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_cf_string_out(in_data_size, out_data_size, out_data, DEVICE_MODEL_UID) }
        }
        kAudioDevicePropertyTransportType => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe {
                write_out(
                    in_data_size,
                    out_data_size,
                    out_data,
                    kAudioDeviceTransportTypeVirtual,
                )
            }
        }
        kAudioDevicePropertyRelatedDevices => {
            let item_size = size_of::<AudioObjectID>() as u32;
            let to_copy = u32::from(in_data_size / item_size >= 1);
            if to_copy == 1 {
                // SAFETY: `in_data_size >= 4` and `out_data` non-null.
                unsafe {
                    out_data
                        .cast::<AudioObjectID>()
                        .write_unaligned(OBJECT_ID_DEVICE)
                };
            }
            // SAFETY: `out_data_size` is non-null.
            unsafe { out_data_size.write_unaligned(to_copy * item_size) };
            kAudioHardwareNoError
        }
        kAudioDevicePropertyClockDomain
        | kAudioDevicePropertyLatency
        | kAudioDevicePropertySafetyOffset
        | kAudioDevicePropertyIsHidden
        | kAudioDevicePropertyWantsControlsRestored
        | kAudioDevicePropertyWantsStreamFormatsRestored => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, 0u32) }
        }
        kAudioDevicePropertyDeviceIsAlive | kAudioDevicePropertyClockIsStable => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, 1u32) }
        }
        kAudioDevicePropertyDeviceIsRunning => {
            let running = u32::from(lock_unpoisoned(&driver.state).io_client_count > 0);
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, running) }
        }
        kAudioDevicePropertyDeviceCanBeDefaultDevice
        | kAudioDevicePropertyDeviceCanBeDefaultSystemDevice => {
            let can = u32::from(addr.m_scope != kAudioObjectPropertyScopeInput);
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, can) }
        }
        kAudioDevicePropertyZeroTimeStampPeriod => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, ZERO_TIMESTAMP_PERIOD) }
        }
        kAudioDevicePropertyClockAlgorithm => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe {
                write_out(
                    in_data_size,
                    out_data_size,
                    out_data,
                    kAudioDeviceClockAlgorithmRaw,
                )
            }
        }
        kAudioDevicePropertyNominalSampleRate => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe {
                write_out(
                    in_data_size,
                    out_data_size,
                    out_data,
                    SAMPLE_RATE as Float64,
                )
            }
        }
        kAudioDevicePropertyAvailableNominalSampleRates => {
            let item_size = size_of::<AudioValueRange>() as u32;
            let to_copy = u32::from(in_data_size / item_size >= 1);
            if to_copy == 1 {
                let range = AudioValueRange {
                    m_minimum: SAMPLE_RATE as Float64,
                    m_maximum: SAMPLE_RATE as Float64,
                };
                // SAFETY: `in_data_size >= item_size` and `out_data` non-null.
                unsafe { out_data.cast::<AudioValueRange>().write_unaligned(range) };
            }
            // SAFETY: `out_data_size` is non-null.
            unsafe { out_data_size.write_unaligned(to_copy * item_size) };
            kAudioHardwareNoError
        }
        kAudioObjectPropertyControlList => {
            // SAFETY: `out_data_size` is non-null.
            unsafe { out_data_size.write_unaligned(0) };
            kAudioHardwareNoError
        }
        kAudioObjectPropertyOwnedObjects | kAudioDevicePropertyStreams => {
            if addr.m_scope == kAudioObjectPropertyScopeInput {
                // Output-only: ZERO input streams (no fake microphone, zero Microphone TCC).
                // SAFETY: `out_data_size` is non-null.
                unsafe { out_data_size.write_unaligned(0) };
                return kAudioHardwareNoError;
            }
            let item_size = size_of::<AudioObjectID>() as u32;
            let to_copy = u32::from(in_data_size / item_size >= 1);
            if to_copy == 1 {
                // SAFETY: `in_data_size >= 4` and `out_data` non-null.
                unsafe {
                    out_data
                        .cast::<AudioObjectID>()
                        .write_unaligned(OBJECT_ID_STREAM_OUTPUT);
                }
            }
            // SAFETY: `out_data_size` is non-null.
            unsafe { out_data_size.write_unaligned(to_copy * item_size) };
            kAudioHardwareNoError
        }
        kAudioDevicePropertyPreferredChannelsForStereo => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, [1u32, 2u32]) }
        }
        kAudioDevicePropertyPreferredChannelLayout => {
            let channels = lock_unpoisoned(&driver.state).active_channels;
            let needed = preferred_channel_layout_byte_size(channels);
            if in_data_size < needed {
                return kAudioHardwareBadPropertySizeError;
            }
            // SAFETY: `in_data_size >= needed` and `out_data` non-null.
            unsafe {
                write_preferred_channel_layout(out_data, channels);
                out_data_size.write_unaligned(needed);
            }
            kAudioHardwareNoError
        }
        _ => kAudioHardwareUnknownPropertyError,
    }
}

// MARK: - Output Stream Property Operations

fn stream_has_property(addr: &AudioObjectPropertyAddress) -> bool {
    if addr.m_element != kAudioObjectPropertyElementMain {
        return false;
    }
    if addr.m_scope != kAudioObjectPropertyScopeGlobal
        && addr.m_scope != kAudioObjectPropertyScopeOutput
    {
        return false;
    }
    matches!(
        addr.m_selector,
        kAudioObjectPropertyBaseClass
            | kAudioObjectPropertyClass
            | kAudioObjectPropertyOwner
            | kAudioObjectPropertyOwnedObjects
            | kAudioStreamPropertyIsActive
            | kAudioStreamPropertyDirection
            | kAudioStreamPropertyTerminalType
            | kAudioStreamPropertyStartingChannel
            | kAudioStreamPropertyLatency
            | kAudioStreamPropertyVirtualFormat
            | kAudioStreamPropertyPhysicalFormat
            | kAudioStreamPropertyAvailableVirtualFormats
            | kAudioStreamPropertyAvailablePhysicalFormats
    )
}

fn stream_get_property_data_size(addr: &AudioObjectPropertyAddress) -> Result<u32, OSStatus> {
    if !stream_has_property(addr) {
        return Err(kAudioHardwareUnknownPropertyError);
    }
    let size = match addr.m_selector {
        kAudioObjectPropertyBaseClass | kAudioObjectPropertyClass => {
            size_of::<AudioClassID>() as u32
        }
        kAudioObjectPropertyOwner => size_of::<AudioObjectID>() as u32,
        kAudioObjectPropertyOwnedObjects => 0,
        kAudioStreamPropertyIsActive
        | kAudioStreamPropertyDirection
        | kAudioStreamPropertyTerminalType
        | kAudioStreamPropertyStartingChannel
        | kAudioStreamPropertyLatency => size_of::<u32>() as u32,
        kAudioStreamPropertyVirtualFormat | kAudioStreamPropertyPhysicalFormat => {
            size_of::<AudioStreamBasicDescription>() as u32
        }
        kAudioStreamPropertyAvailableVirtualFormats
        | kAudioStreamPropertyAvailablePhysicalFormats => {
            size_of::<AudioStreamRangedDescription>() as u32
        }
        _ => return Err(kAudioHardwareUnknownPropertyError),
    };
    Ok(size)
}

unsafe fn stream_get_property_data(
    driver: &GlassActAudioDriver,
    addr: &AudioObjectPropertyAddress,
    in_data_size: u32,
    out_data_size: *mut u32,
    out_data: *mut c_void,
) -> OSStatus {
    if !stream_has_property(addr) {
        return kAudioHardwareUnknownPropertyError;
    }
    match addr.m_selector {
        kAudioObjectPropertyBaseClass => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, kAudioObjectClassID) }
        }
        kAudioObjectPropertyClass => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, kAudioStreamClassID) }
        }
        kAudioObjectPropertyOwner => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, OBJECT_ID_DEVICE) }
        }
        kAudioObjectPropertyOwnedObjects => {
            // SAFETY: `out_data_size` is non-null.
            unsafe { out_data_size.write_unaligned(0) };
            kAudioHardwareNoError
        }
        kAudioStreamPropertyIsActive | kAudioStreamPropertyStartingChannel => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, 1u32) }
        }
        kAudioStreamPropertyDirection | kAudioStreamPropertyLatency => {
            // Direction 0 == Output stream.
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, 0u32) }
        }
        kAudioStreamPropertyTerminalType => {
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe {
                write_out(
                    in_data_size,
                    out_data_size,
                    out_data,
                    kAudioStreamTerminalTypeSpeaker,
                )
            }
        }
        kAudioStreamPropertyVirtualFormat | kAudioStreamPropertyPhysicalFormat => {
            if in_data_size < size_of::<AudioStreamBasicDescription>() as u32 {
                return kAudioHardwareBadPropertySizeError;
            }
            let channels = lock_unpoisoned(&driver.state).active_channels;
            let asbd = fill_stream_format(channels);
            // SAFETY: Pointers validated in `driver_get_property_data`.
            unsafe { write_out(in_data_size, out_data_size, out_data, asbd) }
        }
        kAudioStreamPropertyAvailableVirtualFormats
        | kAudioStreamPropertyAvailablePhysicalFormats => {
            let item_size = size_of::<AudioStreamRangedDescription>() as u32;
            let to_copy = u32::from(in_data_size / item_size >= 1);
            if to_copy == 1 {
                let channels = lock_unpoisoned(&driver.state).active_channels;
                let ranged = AudioStreamRangedDescription {
                    m_format: fill_stream_format(channels),
                    m_sample_rate_range: AudioValueRange {
                        m_minimum: SAMPLE_RATE as Float64,
                        m_maximum: SAMPLE_RATE as Float64,
                    },
                };
                // SAFETY: `in_data_size >= item_size` and `out_data` non-null.
                unsafe {
                    out_data
                        .cast::<AudioStreamRangedDescription>()
                        .write_unaligned(ranged);
                }
            }
            // SAFETY: `out_data_size` is non-null.
            unsafe { out_data_size.write_unaligned(to_copy * item_size) };
            kAudioHardwareNoError
        }
        _ => kAudioHardwareUnknownPropertyError,
    }
}

// MARK: - Top-Level Property Dispatch

unsafe extern "C" fn driver_has_property(
    in_driver: AudioServerPlugInDriverRef,
    in_object_id: AudioObjectID,
    _in_client_process_id: pid_t,
    in_address: *const AudioObjectPropertyAddress,
) -> Boolean {
    if in_driver.is_null() || in_address.is_null() {
        return CF_FALSE;
    }
    // SAFETY: `in_address` is non-null; `read_unaligned` handles any caller alignment.
    let addr = unsafe { in_address.read_unaligned() };
    let has = match in_object_id {
        OBJECT_ID_PLUGIN => plugin_has_property(&addr),
        OBJECT_ID_DEVICE => device_has_property(&addr),
        OBJECT_ID_STREAM_OUTPUT => stream_has_property(&addr),
        _ => false,
    };
    if has { CF_TRUE } else { CF_FALSE }
}

unsafe extern "C" fn driver_is_property_settable(
    in_driver: AudioServerPlugInDriverRef,
    in_object_id: AudioObjectID,
    _in_client_process_id: pid_t,
    in_address: *const AudioObjectPropertyAddress,
    out_is_settable: *mut Boolean,
) -> OSStatus {
    if in_driver.is_null() || in_address.is_null() || out_is_settable.is_null() {
        return kAudioHardwareIllegalOperationError;
    }
    // SAFETY: `in_address` is non-null.
    let addr = unsafe { in_address.read_unaligned() };
    let settable = match in_object_id {
        OBJECT_ID_PLUGIN => {
            if !plugin_has_property(&addr) {
                return kAudioHardwareUnknownPropertyError;
            }
            addr.m_selector == PROPERTY_CONFIG
        }
        OBJECT_ID_DEVICE => {
            if !device_has_property(&addr) {
                return kAudioHardwareUnknownPropertyError;
            }
            false
        }
        OBJECT_ID_STREAM_OUTPUT => {
            if !stream_has_property(&addr) {
                return kAudioHardwareUnknownPropertyError;
            }
            false
        }
        _ => return kAudioHardwareBadObjectError,
    };
    // SAFETY: `out_is_settable` was checked non-null.
    unsafe { out_is_settable.write(if settable { CF_TRUE } else { CF_FALSE }) };
    kAudioHardwareNoError
}

unsafe extern "C" fn driver_get_property_data_size(
    in_driver: AudioServerPlugInDriverRef,
    in_object_id: AudioObjectID,
    _in_client_process_id: pid_t,
    in_address: *const AudioObjectPropertyAddress,
    _in_qualifier_data_size: u32,
    _in_qualifier_data: *const c_void,
    out_data_size: *mut u32,
) -> OSStatus {
    let Some(driver) = (unsafe { driver_from_ref(in_driver) }) else {
        return kAudioHardwareIllegalOperationError;
    };
    if in_address.is_null() || out_data_size.is_null() {
        return kAudioHardwareIllegalOperationError;
    }
    // SAFETY: `in_address` is non-null.
    let addr = unsafe { in_address.read_unaligned() };
    let res = match in_object_id {
        OBJECT_ID_PLUGIN => plugin_get_property_data_size(driver, &addr),
        OBJECT_ID_DEVICE => device_get_property_data_size(driver, &addr),
        OBJECT_ID_STREAM_OUTPUT => stream_get_property_data_size(&addr),
        _ => Err(kAudioHardwareBadObjectError),
    };
    match res {
        Ok(sz) => {
            // SAFETY: `out_data_size` is non-null.
            unsafe { out_data_size.write_unaligned(sz) };
            kAudioHardwareNoError
        }
        Err(err) => err,
    }
}

unsafe extern "C" fn driver_get_property_data(
    in_driver: AudioServerPlugInDriverRef,
    in_object_id: AudioObjectID,
    _in_client_process_id: pid_t,
    in_address: *const AudioObjectPropertyAddress,
    in_qualifier_data_size: u32,
    in_qualifier_data: *const c_void,
    in_data_size: u32,
    out_data_size: *mut u32,
    out_data: *mut c_void,
) -> OSStatus {
    let Some(driver) = (unsafe { driver_from_ref(in_driver) }) else {
        return kAudioHardwareIllegalOperationError;
    };
    if in_address.is_null() || out_data_size.is_null() || (in_data_size > 0 && out_data.is_null()) {
        return kAudioHardwareIllegalOperationError;
    }
    // SAFETY: `in_address` is non-null.
    let addr = unsafe { in_address.read_unaligned() };
    match in_object_id {
        OBJECT_ID_PLUGIN => unsafe {
            plugin_get_property_data(
                driver,
                &addr,
                in_qualifier_data_size,
                in_qualifier_data,
                in_data_size,
                out_data_size,
                out_data,
            )
        },
        OBJECT_ID_DEVICE => unsafe {
            device_get_property_data(driver, &addr, in_data_size, out_data_size, out_data)
        },
        OBJECT_ID_STREAM_OUTPUT => unsafe {
            stream_get_property_data(driver, &addr, in_data_size, out_data_size, out_data)
        },
        _ => kAudioHardwareBadObjectError,
    }
}

unsafe extern "C" fn driver_set_property_data(
    in_driver: AudioServerPlugInDriverRef,
    in_object_id: AudioObjectID,
    _in_client_process_id: pid_t,
    in_address: *const AudioObjectPropertyAddress,
    _in_qualifier_data_size: u32,
    _in_qualifier_data: *const c_void,
    in_data_size: u32,
    in_data: *const c_void,
) -> OSStatus {
    let Some(driver) = (unsafe { driver_from_ref(in_driver) }) else {
        return kAudioHardwareIllegalOperationError;
    };
    if in_address.is_null() {
        return kAudioHardwareIllegalOperationError;
    }
    // SAFETY: `in_address` is non-null.
    let addr = unsafe { in_address.read_unaligned() };
    match in_object_id {
        OBJECT_ID_PLUGIN => unsafe {
            plugin_set_property_data(driver, &addr, in_data_size, in_data)
        },
        OBJECT_ID_DEVICE => {
            if device_has_property(&addr) {
                kAudioHardwareUnsupportedOperationError
            } else {
                kAudioHardwareUnknownPropertyError
            }
        }
        OBJECT_ID_STREAM_OUTPUT => {
            if stream_has_property(&addr) {
                kAudioHardwareUnsupportedOperationError
            } else {
                kAudioHardwareUnknownPropertyError
            }
        }
        _ => kAudioHardwareBadObjectError,
    }
}

// MARK: - IO Operations (Lock-Free & Allocation-Free Real-Time Path)

unsafe extern "C" fn driver_start_io(
    in_driver: AudioServerPlugInDriverRef,
    in_device_object_id: AudioObjectID,
    _in_client_id: u32,
) -> OSStatus {
    let Some(driver) = (unsafe { driver_from_ref(in_driver) }) else {
        return kAudioHardwareBadObjectError;
    };
    if in_device_object_id != OBJECT_ID_DEVICE {
        return kAudioHardwareBadObjectError;
    }
    let mut st = lock_unpoisoned(&driver.state);
    if st.io_client_count == u32::MAX {
        return kAudioHardwareIllegalOperationError;
    }
    let first_client = st.io_client_count == 0;
    st.io_client_count += 1;
    if first_client {
        // SAFETY: `mach_absolute_time` is lock-free and always safe.
        let now = unsafe { mach_absolute_time() };
        driver.anchor_host_time.store(now, Ordering::Release);
        driver.clock_seed.fetch_add(1, Ordering::AcqRel);
    }
    kAudioHardwareNoError
}

unsafe extern "C" fn driver_stop_io(
    in_driver: AudioServerPlugInDriverRef,
    in_device_object_id: AudioObjectID,
    _in_client_id: u32,
) -> OSStatus {
    let Some(driver) = (unsafe { driver_from_ref(in_driver) }) else {
        return kAudioHardwareBadObjectError;
    };
    if in_device_object_id != OBJECT_ID_DEVICE {
        return kAudioHardwareBadObjectError;
    }
    let mut st = lock_unpoisoned(&driver.state);
    st.io_client_count = st.io_client_count.saturating_sub(1);
    kAudioHardwareNoError
}

unsafe extern "C" fn driver_get_zero_time_stamp(
    in_driver: AudioServerPlugInDriverRef,
    in_device_object_id: AudioObjectID,
    _in_client_id: u32,
    out_sample_time: *mut Float64,
    out_host_time: *mut u64,
    out_seed: *mut u64,
) -> OSStatus {
    let Some(driver) = (unsafe { driver_from_ref(in_driver) }) else {
        return kAudioHardwareBadObjectError;
    };
    if in_device_object_id != OBJECT_ID_DEVICE
        || out_sample_time.is_null()
        || out_host_time.is_null()
        || out_seed.is_null()
    {
        return kAudioHardwareBadObjectError;
    }

    // Lock-free real-time clock snapshot: `StartIO` stores `anchor_host_time` (`Release`)
    // before incrementing `clock_seed` (`AcqRel`), so checking `clock_seed` around the
    // `anchor_host_time` load avoids pairing a new seed with an older anchor without spinning.
    let mut seed = driver.clock_seed.load(Ordering::Acquire);
    let mut anchor = driver.anchor_host_time.load(Ordering::Acquire);
    let seed2 = driver.clock_seed.load(Ordering::Acquire);
    if seed != seed2 {
        anchor = driver.anchor_host_time.load(Ordering::Acquire);
        seed = seed2;
    }

    let ticks_per_frame = f64::from_bits(driver.host_ticks_per_frame_bits.load(Ordering::Acquire));
    let ticks_per_ring = ticks_per_frame * (ZERO_TIMESTAMP_PERIOD as f64);

    // SAFETY: `mach_absolute_time` is lock-free and real-time safe.
    let now = unsafe { mach_absolute_time() };
    let cycles = if now >= anchor && ticks_per_ring > 0.0 {
        ((now - anchor) as f64 / ticks_per_ring) as u64
    } else {
        0
    };

    let sample_time = (cycles.saturating_mul(u64::from(ZERO_TIMESTAMP_PERIOD))) as Float64;
    let host_time = anchor.saturating_add(((cycles as f64) * ticks_per_ring) as u64);

    // SAFETY: `out_sample_time`, `out_host_time`, and `out_seed` were checked non-null.
    unsafe {
        out_sample_time.write_unaligned(sample_time);
        out_host_time.write_unaligned(host_time);
        out_seed.write_unaligned(seed);
    }
    kAudioHardwareNoError
}

unsafe extern "C" fn driver_will_do_io_operation(
    _in_driver: AudioServerPlugInDriverRef,
    in_device_object_id: AudioObjectID,
    _in_client_id: u32,
    in_operation_id: u32,
    out_will_do: *mut Boolean,
    out_will_do_in_place: *mut Boolean,
) -> OSStatus {
    if in_device_object_id != OBJECT_ID_DEVICE
        || out_will_do.is_null()
        || out_will_do_in_place.is_null()
    {
        return kAudioHardwareBadObjectError;
    }
    let will_do = if in_operation_id == kAudioServerPlugInIOOperationWriteMix {
        CF_TRUE
    } else {
        CF_FALSE
    };
    // SAFETY: Output pointers were checked non-null.
    unsafe {
        out_will_do.write(will_do);
        out_will_do_in_place.write(CF_TRUE);
    }
    kAudioHardwareNoError
}

unsafe extern "C" fn driver_begin_io_operation(
    _in_driver: AudioServerPlugInDriverRef,
    _in_device_object_id: AudioObjectID,
    _in_client_id: u32,
    _in_operation_id: u32,
    _in_io_buffer_frame_size: u32,
    _in_io_cycle_info: *const AudioServerPlugInIOCycleInfo,
) -> OSStatus {
    kAudioHardwareNoError
}

unsafe extern "C" fn driver_do_io_operation(
    _in_driver: AudioServerPlugInDriverRef,
    in_device_object_id: AudioObjectID,
    in_stream_object_id: AudioObjectID,
    _in_client_id: u32,
    in_operation_id: u32,
    _in_io_buffer_frame_size: u32,
    _in_io_cycle_info: *const AudioServerPlugInIOCycleInfo,
    _io_main_buffer: *mut c_void,
    _io_secondary_buffer: *mut c_void,
) -> OSStatus {
    if in_device_object_id != OBJECT_ID_DEVICE || in_stream_object_id != OBJECT_ID_STREAM_OUTPUT {
        return kAudioHardwareBadObjectError;
    }
    // Output-only sink: Core Audio Process Tap taps the stream upstream in `coreaudiod`'s
    // mix engine; `WriteMix` discards rendered frames in O(1) with zero touches.
    if in_operation_id == kAudioServerPlugInIOOperationWriteMix {
        return kAudioHardwareNoError;
    }
    kAudioHardwareUnsupportedOperationError
}

unsafe extern "C" fn driver_end_io_operation(
    _in_driver: AudioServerPlugInDriverRef,
    _in_device_object_id: AudioObjectID,
    _in_client_id: u32,
    _in_operation_id: u32,
    _in_io_buffer_frame_size: u32,
    _in_io_cycle_info: *const AudioServerPlugInIOCycleInfo,
) -> OSStatus {
    kAudioHardwareNoError
}

// MARK: - Static COM Vtable & Factory

pub static DRIVER_VTABLE: AudioServerPlugInDriverInterface = AudioServerPlugInDriverInterface {
    _reserved: ptr::null_mut(),
    query_interface: driver_query_interface,
    add_ref: driver_add_ref,
    release: driver_release,
    initialize: driver_initialize,
    create_device: driver_create_device,
    destroy_device: driver_destroy_device,
    add_device_client: driver_add_device_client,
    remove_device_client: driver_remove_device_client,
    perform_device_configuration_change: driver_perform_device_configuration_change,
    abort_device_configuration_change: driver_abort_device_configuration_change,
    has_property: driver_has_property,
    is_property_settable: driver_is_property_settable,
    get_property_data_size: driver_get_property_data_size,
    get_property_data: driver_get_property_data,
    set_property_data: driver_set_property_data,
    start_io: driver_start_io,
    stop_io: driver_stop_io,
    get_zero_time_stamp: driver_get_zero_time_stamp,
    will_do_io_operation: driver_will_do_io_operation,
    begin_io_operation: driver_begin_io_operation,
    do_io_operation: driver_do_io_operation,
    end_io_operation: driver_end_io_operation,
};

/// Creates a new `GlassActAudioDriver` COM object when `in_requested_type_uuid`
/// equals `kAudioServerPlugInTypeUUID`.
///
/// # Safety
/// `in_requested_type_uuid` must be either null or a valid `CFTypeRef`.
pub unsafe fn create_driver(
    _in_allocator: CFAllocatorRef,
    in_requested_type_uuid: CFUUIDRef,
) -> *mut c_void {
    if in_requested_type_uuid.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: Caller guarantees non-null `in_requested_type_uuid` is a valid `CFTypeRef`.
    let is_uuid = unsafe { CFGetTypeID(in_requested_type_uuid) == CFUUIDGetTypeID() };
    if !is_uuid {
        return ptr::null_mut();
    }
    // SAFETY: `in_requested_type_uuid` was verified to be a `CFUUIDRef`.
    let uuid_bytes = unsafe { CFUUIDGetUUIDBytes(in_requested_type_uuid) };
    if uuid_bytes.bytes != PLUG_IN_TYPE_UUID_BYTES {
        return ptr::null_mut();
    }

    let Some(notify_queue) = SerialDispatchQueue::new(c"app.glassact.audio-driver.notify") else {
        return ptr::null_mut();
    };

    let driver = Box::new(GlassActAudioDriver {
        interface: &raw const DRIVER_VTABLE,
        ref_count: AtomicU32::new(1),
        state: Mutex::new(DriverState {
            device_visible: false,
            active_channels: 2,
            pending_channels: 2,
            io_client_count: 0,
        }),
        host_slot: Arc::new(Mutex::new(None)),
        notify_queue,
        host_ticks_per_frame_bits: AtomicU64::new(DEFAULT_HOST_TICKS_PER_FRAME.to_bits()),
        anchor_host_time: AtomicU64::new(0),
        clock_seed: AtomicU64::new(1),
    });
    Box::into_raw(driver).cast::<c_void>()
}
