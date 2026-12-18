//! Minimal `#[repr(C)]` FFI bindings for `CoreAudio/AudioServerPlugIn.h`,
//! `CoreFoundation`, `mach_time`, and `libdispatch` (`std`-only, zero crates).

#![allow(non_camel_case_types, non_upper_case_globals, dead_code)]

use core::ffi::{c_char, c_void};
use core::ptr::{self, NonNull};

// MARK: - Basic C / COM / CoreAudio scalar types

pub type Boolean = u8;
pub type HRESULT = i32;
pub type ULONG = u32;
pub type OSStatus = i32;
pub type pid_t = i32;
pub type Float32 = f32;
pub type Float64 = f64;

pub type AudioObjectID = u32;
pub type AudioClassID = u32;
pub type AudioObjectPropertySelector = u32;
pub type AudioObjectPropertyScope = u32;
pub type AudioObjectPropertyElement = u32;
pub type AudioChannelLabel = u32;
pub type AudioChannelLayoutTag = u32;
pub type AudioChannelBitmap = u32;
pub type AudioChannelFlags = u32;
pub type AudioFormatID = u32;
pub type AudioFormatFlags = u32;

pub const CF_FALSE: Boolean = 0;
pub const CF_TRUE: Boolean = 1;

// MARK: - COM HRESULTs & UUID bytes (`CFPlugInCOM.h` / `AudioServerPlugIn.h`)

pub const S_OK: HRESULT = 0;
pub const E_NOINTERFACE: HRESULT = -2_147_483_644; // 0x8000_0004
pub const E_POINTER: HRESULT = -2_147_483_643; // 0x8000_0005

/// `IUnknownUUID` (`00000000-0000-0000-C000-000000000046`).
pub const IUNKNOWN_UUID_BYTES: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];

/// `kAudioServerPlugInTypeUUID` (`443ABAB8-E7B3-491A-B985-BEB9187030DB`).
pub const PLUG_IN_TYPE_UUID_BYTES: [u8; 16] = [
    0x44, 0x3A, 0xBA, 0xB8, 0xE7, 0xB3, 0x49, 0x1A, 0xB9, 0x85, 0xBE, 0xB9, 0x18, 0x70, 0x30, 0xDB,
];

/// `kAudioServerPlugInDriverInterfaceUUID` (`EEA5773D-CC43-49F1-8E00-8F96E7D23B17`).
pub const DRIVER_INTERFACE_UUID_BYTES: [u8; 16] = [
    0xEE, 0xA5, 0x77, 0x3D, 0xCC, 0x43, 0x49, 0xF1, 0x8E, 0x00, 0x8F, 0x96, 0xE7, 0xD2, 0x3B, 0x17,
];

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CFUUIDBytes {
    pub bytes: [u8; 16],
}

pub type REFIID = CFUUIDBytes;
pub type LPVOID = *mut c_void;

// MARK: - CoreAudio Error Codes (`AudioHardwareBase.h`)

pub const kAudioHardwareNoError: OSStatus = 0;
pub const kAudioHardwareUnspecifiedError: OSStatus = 0x7768_6174; // 'what'
pub const kAudioHardwareUnknownPropertyError: OSStatus = 0x7768_6F3F; // 'who?'
pub const kAudioHardwareBadPropertySizeError: OSStatus = 0x2173_697A; // '!siz'
pub const kAudioHardwareIllegalOperationError: OSStatus = 0x6E6F_7065; // 'nope'
pub const kAudioHardwareBadObjectError: OSStatus = 0x216F_626A; // '!obj'
pub const kAudioHardwareUnsupportedOperationError: OSStatus = 0x756E_6F70; // 'unop'

// MARK: - CoreAudio Object IDs, Classes, Scopes, Elements & Selectors

pub const kAudioObjectUnknown: AudioObjectID = 0;
pub const kAudioObjectPlugInObject: AudioObjectID = 1;

pub const kAudioObjectClassID: AudioClassID = 0x616F_626A; // 'aobj'
pub const kAudioPlugInClassID: AudioClassID = 0x6170_6C67; // 'aplg'
pub const kAudioDeviceClassID: AudioClassID = 0x6164_6576; // 'adev'
pub const kAudioStreamClassID: AudioClassID = 0x6173_7472; // 'astr'

pub const kAudioObjectPropertyScopeGlobal: AudioObjectPropertyScope = 0x676C_6F62; // 'glob'
pub const kAudioObjectPropertyScopeInput: AudioObjectPropertyScope = 0x696E_7074; // 'inpt'
pub const kAudioObjectPropertyScopeOutput: AudioObjectPropertyScope = 0x6F75_7470; // 'outp'
pub const kAudioObjectPropertyElementMain: AudioObjectPropertyElement = 0;

pub const kAudioObjectPropertyBaseClass: AudioObjectPropertySelector = 0x6263_6C73; // 'bcls'
pub const kAudioObjectPropertyClass: AudioObjectPropertySelector = 0x636C_6173; // 'clas'
pub const kAudioObjectPropertyOwner: AudioObjectPropertySelector = 0x7374_6476; // 'stdv'
pub const kAudioObjectPropertyName: AudioObjectPropertySelector = 0x6C6E_616D; // 'lnam'
pub const kAudioObjectPropertyManufacturer: AudioObjectPropertySelector = 0x6C6D_616B; // 'lmak'
pub const kAudioObjectPropertyOwnedObjects: AudioObjectPropertySelector = 0x6F77_6E64; // 'ownd'
pub const kAudioObjectPropertyControlList: AudioObjectPropertySelector = 0x6374_726C; // 'ctrl'
pub const kAudioObjectPropertyCustomPropertyInfoList: AudioObjectPropertySelector = 0x6375_7374; // 'cust'

pub const kAudioPlugInPropertyDeviceList: AudioObjectPropertySelector = 0x6465_7623; // 'dev#'
pub const kAudioPlugInPropertyTranslateUIDToDevice: AudioObjectPropertySelector = 0x7569_6464; // 'uidd'
pub const kAudioPlugInPropertyResourceBundle: AudioObjectPropertySelector = 0x7273_7263; // 'rsrc'

pub const kAudioDevicePropertyDeviceUID: AudioObjectPropertySelector = 0x7569_6420; // 'uid '
pub const kAudioDevicePropertyModelUID: AudioObjectPropertySelector = 0x6D75_6964; // 'muid'
pub const kAudioDevicePropertyTransportType: AudioObjectPropertySelector = 0x7472_616E; // 'tran'
pub const kAudioDevicePropertyRelatedDevices: AudioObjectPropertySelector = 0x616B_696E; // 'akin'
pub const kAudioDevicePropertyClockDomain: AudioObjectPropertySelector = 0x636C_6B64; // 'clkd'
pub const kAudioDevicePropertyDeviceIsAlive: AudioObjectPropertySelector = 0x6C69_766E; // 'livn'
pub const kAudioDevicePropertyDeviceIsRunning: AudioObjectPropertySelector = 0x676F_696E; // 'goin'
pub const kAudioDevicePropertyDeviceCanBeDefaultDevice: AudioObjectPropertySelector = 0x6466_6C74; // 'dflt'
pub const kAudioDevicePropertyDeviceCanBeDefaultSystemDevice: AudioObjectPropertySelector =
    0x7366_6C74; // 'sflt'
pub const kAudioDevicePropertyLatency: AudioObjectPropertySelector = 0x6C74_6E63; // 'ltnc'
pub const kAudioDevicePropertyStreams: AudioObjectPropertySelector = 0x7374_6D23; // 'stm#'
pub const kAudioDevicePropertySafetyOffset: AudioObjectPropertySelector = 0x7361_6674; // 'saft'
pub const kAudioDevicePropertyNominalSampleRate: AudioObjectPropertySelector = 0x6E73_7274; // 'nsrt'
pub const kAudioDevicePropertyAvailableNominalSampleRates: AudioObjectPropertySelector =
    0x6E73_7223; // 'nsr#'
pub const kAudioDevicePropertyIsHidden: AudioObjectPropertySelector = 0x6869_646E; // 'hidn'
pub const kAudioDevicePropertyPreferredChannelsForStereo: AudioObjectPropertySelector = 0x6463_6832; // 'dch2'
pub const kAudioDevicePropertyPreferredChannelLayout: AudioObjectPropertySelector = 0x7372_6E64; // 'srnd'
pub const kAudioDevicePropertyZeroTimeStampPeriod: AudioObjectPropertySelector = 0x7269_6E67; // 'ring'
pub const kAudioDevicePropertyClockAlgorithm: AudioObjectPropertySelector = 0x636C_6F6B; // 'clok'
pub const kAudioDevicePropertyClockIsStable: AudioObjectPropertySelector = 0x6373_7462; // 'cstb'
pub const kAudioDevicePropertyWantsControlsRestored: AudioObjectPropertySelector = 0x7265_7363; // 'resc'
pub const kAudioDevicePropertyWantsStreamFormatsRestored: AudioObjectPropertySelector = 0x7265_7366; // 'resf'

pub const kAudioStreamPropertyIsActive: AudioObjectPropertySelector = 0x7361_6374; // 'sact'
pub const kAudioStreamPropertyDirection: AudioObjectPropertySelector = 0x7364_6972; // 'sdir'
pub const kAudioStreamPropertyTerminalType: AudioObjectPropertySelector = 0x7465_726D; // 'term'
pub const kAudioStreamPropertyStartingChannel: AudioObjectPropertySelector = 0x7363_686E; // 'schn'
pub const kAudioStreamPropertyLatency: AudioObjectPropertySelector = 0x6C74_6E63; // 'ltnc'
pub const kAudioStreamPropertyVirtualFormat: AudioObjectPropertySelector = 0x7366_6D74; // 'sfmt'
pub const kAudioStreamPropertyAvailableVirtualFormats: AudioObjectPropertySelector = 0x7366_6D61; // 'sfma'
pub const kAudioStreamPropertyPhysicalFormat: AudioObjectPropertySelector = 0x7066_7420; // 'pft '
pub const kAudioStreamPropertyAvailablePhysicalFormats: AudioObjectPropertySelector = 0x7066_7461; // 'pfta'

// MARK: - CoreAudio Property Values & Channel Labels

pub const kAudioServerPlugInCustomPropertyDataTypeNone: u32 = 0;
pub const kAudioServerPlugInCustomPropertyDataTypeCFString: u32 = 0x6366_7374; // 'cfst'
pub const kAudioServerPlugInCustomPropertyDataTypeCFPropertyList: u32 = 0x706C_7374; // 'plst'

pub const kAudioDeviceTransportTypeVirtual: u32 = 0x7669_7274; // 'virt'
pub const kAudioDeviceClockAlgorithmRaw: u32 = 0x7261_7777; // 'raww'
pub const kAudioStreamTerminalTypeSpeaker: u32 = 0x7370_6B72; // 'spkr'
pub const kAudioServerPlugInIOOperationWriteMix: u32 = 0x7269_7465; // 'rite'
pub const kAudioServerPlugInIOOperationReadInput: u32 = 0x7265_6164; // 'read'

pub const kAudioFormatLinearPCM: AudioFormatID = 0x6C70_636D; // 'lpcm'
pub const kAudioFormatFlagIsFloat: AudioFormatFlags = 1 << 0;
pub const kAudioFormatFlagsNativeEndian: AudioFormatFlags = 0;
pub const kAudioFormatFlagIsPacked: AudioFormatFlags = 1 << 3;

pub const kAudioChannelLayoutTag_UseChannelDescriptions: AudioChannelLayoutTag = 0;

pub const kAudioChannelLabel_Left: AudioChannelLabel = 1;
pub const kAudioChannelLabel_Right: AudioChannelLabel = 2;
pub const kAudioChannelLabel_Center: AudioChannelLabel = 3;
pub const kAudioChannelLabel_LFEScreen: AudioChannelLabel = 4;
pub const kAudioChannelLabel_LeftSurround: AudioChannelLabel = 5;
pub const kAudioChannelLabel_RightSurround: AudioChannelLabel = 6;
pub const kAudioChannelLabel_RearSurroundLeft: AudioChannelLabel = 33;
pub const kAudioChannelLabel_RearSurroundRight: AudioChannelLabel = 34;

// MARK: - CoreAudio C Structs

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioObjectPropertyAddress {
    pub m_selector: AudioObjectPropertySelector,
    pub m_scope: AudioObjectPropertyScope,
    pub m_element: AudioObjectPropertyElement,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioStreamBasicDescription {
    pub m_sample_rate: Float64,
    pub m_format_id: AudioFormatID,
    pub m_format_flags: AudioFormatFlags,
    pub m_bytes_per_packet: u32,
    pub m_frames_per_packet: u32,
    pub m_bytes_per_frame: u32,
    pub m_channels_per_frame: u32,
    pub m_bits_per_channel: u32,
    pub m_reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioValueRange {
    pub m_minimum: Float64,
    pub m_maximum: Float64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioStreamRangedDescription {
    pub m_format: AudioStreamBasicDescription,
    pub m_sample_rate_range: AudioValueRange,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioChannelDescription {
    pub m_channel_label: AudioChannelLabel,
    pub m_channel_flags: AudioChannelFlags,
    pub m_coordinates: [Float32; 3],
}

/// Fixed 12-byte header prefix of variable-length `AudioChannelLayout`
/// (`offsetof(AudioChannelLayout, mChannelDescriptions) == 12`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioChannelLayoutHeader {
    pub m_channel_layout_tag: AudioChannelLayoutTag,
    pub m_channel_bitmap: AudioChannelBitmap,
    pub m_number_channel_descriptions: u32,
}

/// Full `AudioChannelLayout` with 1 trailing `AudioChannelDescription` (matching C `sizeof == 32`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioChannelLayout {
    pub header: AudioChannelLayoutHeader,
    pub m_channel_descriptions: [AudioChannelDescription; 1],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioServerPlugInCustomPropertyInfo {
    pub m_selector: AudioObjectPropertySelector,
    pub m_property_data_type: u32,
    pub m_qualifier_data_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AudioServerPlugInClientInfo {
    pub m_client_id: u32,
    pub m_process_id: pid_t,
    pub m_is_native_endian: Boolean,
    pub m_bundle_id: CFStringRef,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SMPTETime {
    pub m_subframes: i16,
    pub m_subframe_divisor: i16,
    pub m_counter: u32,
    pub m_type: u32,
    pub m_flags: u32,
    pub m_hours: i16,
    pub m_minutes: i16,
    pub m_seconds: i16,
    pub m_frames: i16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioTimeStamp {
    pub m_sample_time: Float64,
    pub m_host_time: u64,
    pub m_rate_scalar: Float64,
    pub m_word_clock_time: u64,
    pub m_smpte_time: SMPTETime,
    pub m_flags: u32,
    pub m_reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AudioServerPlugInIOCycleInfo {
    pub m_io_cycle_counter: u64,
    pub m_nominal_io_buffer_frame_size: u32,
    pub m_current_time: AudioTimeStamp,
    pub m_input_time: AudioTimeStamp,
    pub m_output_time: AudioTimeStamp,
    pub m_main_host_ticks_per_frame: Float64,
    pub m_device_host_ticks_per_frame: Float64,
}

// MARK: - AudioServerPlugIn Host & Driver COM Interfaces

pub type AudioServerPlugInHostRef = *const AudioServerPlugInHostInterface;
pub type AudioServerPlugInDriverRef = *mut *const AudioServerPlugInDriverInterface;

#[repr(C)]
pub struct AudioServerPlugInHostInterface {
    pub properties_changed: Option<
        unsafe extern "C" fn(
            in_host: AudioServerPlugInHostRef,
            in_object_id: AudioObjectID,
            in_number_addresses: u32,
            in_addresses: *const AudioObjectPropertyAddress,
        ) -> OSStatus,
    >,
    pub copy_from_storage: Option<
        unsafe extern "C" fn(
            in_host: AudioServerPlugInHostRef,
            in_key: CFStringRef,
            out_data: *mut CFPropertyListRef,
        ) -> OSStatus,
    >,
    pub write_to_storage: Option<
        unsafe extern "C" fn(
            in_host: AudioServerPlugInHostRef,
            in_key: CFStringRef,
            in_data: CFPropertyListRef,
        ) -> OSStatus,
    >,
    pub delete_from_storage: Option<
        unsafe extern "C" fn(in_host: AudioServerPlugInHostRef, in_key: CFStringRef) -> OSStatus,
    >,
    pub request_device_configuration_change: Option<
        unsafe extern "C" fn(
            in_host: AudioServerPlugInHostRef,
            in_device_object_id: AudioObjectID,
            in_change_action: u64,
            in_change_info: *mut c_void,
        ) -> OSStatus,
    >,
}

#[repr(C)]
pub struct AudioServerPlugInDriverInterface {
    pub _reserved: *mut c_void,
    pub query_interface: unsafe extern "C" fn(
        in_driver: *mut c_void,
        in_uuid: REFIID,
        out_interface: *mut LPVOID,
    ) -> HRESULT,
    pub add_ref: unsafe extern "C" fn(in_driver: *mut c_void) -> ULONG,
    pub release: unsafe extern "C" fn(in_driver: *mut c_void) -> ULONG,
    pub initialize: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_host: AudioServerPlugInHostRef,
    ) -> OSStatus,
    pub create_device: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_description: CFDictionaryRef,
        in_client_info: *const AudioServerPlugInClientInfo,
        out_device_object_id: *mut AudioObjectID,
    ) -> OSStatus,
    pub destroy_device: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
    ) -> OSStatus,
    pub add_device_client: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_client_info: *const AudioServerPlugInClientInfo,
    ) -> OSStatus,
    pub remove_device_client: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_client_info: *const AudioServerPlugInClientInfo,
    ) -> OSStatus,
    pub perform_device_configuration_change: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_change_action: u64,
        in_change_info: *mut c_void,
    ) -> OSStatus,
    pub abort_device_configuration_change: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_change_action: u64,
        in_change_info: *mut c_void,
    ) -> OSStatus,
    pub has_property: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_object_id: AudioObjectID,
        in_client_process_id: pid_t,
        in_address: *const AudioObjectPropertyAddress,
    ) -> Boolean,
    pub is_property_settable: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_object_id: AudioObjectID,
        in_client_process_id: pid_t,
        in_address: *const AudioObjectPropertyAddress,
        out_is_settable: *mut Boolean,
    ) -> OSStatus,
    pub get_property_data_size: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_object_id: AudioObjectID,
        in_client_process_id: pid_t,
        in_address: *const AudioObjectPropertyAddress,
        in_qualifier_data_size: u32,
        in_qualifier_data: *const c_void,
        out_data_size: *mut u32,
    ) -> OSStatus,
    pub get_property_data: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_object_id: AudioObjectID,
        in_client_process_id: pid_t,
        in_address: *const AudioObjectPropertyAddress,
        in_qualifier_data_size: u32,
        in_qualifier_data: *const c_void,
        in_data_size: u32,
        out_data_size: *mut u32,
        out_data: *mut c_void,
    ) -> OSStatus,
    pub set_property_data: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_object_id: AudioObjectID,
        in_client_process_id: pid_t,
        in_address: *const AudioObjectPropertyAddress,
        in_qualifier_data_size: u32,
        in_qualifier_data: *const c_void,
        in_data_size: u32,
        in_data: *const c_void,
    ) -> OSStatus,
    pub start_io: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_client_id: u32,
    ) -> OSStatus,
    pub stop_io: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_client_id: u32,
    ) -> OSStatus,
    pub get_zero_time_stamp: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_client_id: u32,
        out_sample_time: *mut Float64,
        out_host_time: *mut u64,
        out_seed: *mut u64,
    ) -> OSStatus,
    pub will_do_io_operation: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_client_id: u32,
        in_operation_id: u32,
        out_will_do: *mut Boolean,
        out_will_do_in_place: *mut Boolean,
    ) -> OSStatus,
    pub begin_io_operation: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_client_id: u32,
        in_operation_id: u32,
        in_io_buffer_frame_size: u32,
        in_io_cycle_info: *const AudioServerPlugInIOCycleInfo,
    ) -> OSStatus,
    pub do_io_operation: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_stream_object_id: AudioObjectID,
        in_client_id: u32,
        in_operation_id: u32,
        in_io_buffer_frame_size: u32,
        in_io_cycle_info: *const AudioServerPlugInIOCycleInfo,
        io_main_buffer: *mut c_void,
        io_secondary_buffer: *mut c_void,
    ) -> OSStatus,
    pub end_io_operation: unsafe extern "C" fn(
        in_driver: AudioServerPlugInDriverRef,
        in_device_object_id: AudioObjectID,
        in_client_id: u32,
        in_operation_id: u32,
        in_io_buffer_frame_size: u32,
        in_io_cycle_info: *const AudioServerPlugInIOCycleInfo,
    ) -> OSStatus,
}

// SAFETY: `AudioServerPlugInDriverInterface` is an immutable static COM vtable of
// function pointers (`_reserved` is always null and never mutated).
unsafe impl Sync for AudioServerPlugInDriverInterface {}

// MARK: - CoreFoundation Bindings

pub type CFTypeRef = *const c_void;
pub type CFAllocatorRef = *const c_void;
pub type CFStringRef = *const c_void;
pub type CFDictionaryRef = *const c_void;
pub type CFPropertyListRef = *const c_void;
pub type CFNumberRef = *const c_void;
pub type CFBooleanRef = *const c_void;
pub type CFUUIDRef = *const c_void;
pub type CFIndex = isize;
pub type CFTypeID = usize;
pub type CFStringEncoding = u32;

pub const kCFAllocatorDefault: CFAllocatorRef = ptr::null();
pub const kCFStringEncodingUTF8: CFStringEncoding = 0x0800_0100;
pub const kCFNumberSInt32Type: CFIndex = 3;

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    pub static kCFBooleanTrue: CFBooleanRef;
    pub static kCFBooleanFalse: CFBooleanRef;
    pub static kCFTypeDictionaryKeyCallBacks: c_void;
    pub static kCFTypeDictionaryValueCallBacks: c_void;

    pub fn CFRelease(cf: CFTypeRef);
    pub fn CFRetain(cf: CFTypeRef) -> CFTypeRef;
    pub fn CFEqual(cf1: CFTypeRef, cf2: CFTypeRef) -> Boolean;
    pub fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;

    pub fn CFUUIDGetTypeID() -> CFTypeID;
    pub fn CFUUIDGetUUIDBytes(uuid: CFUUIDRef) -> CFUUIDBytes;
    pub fn CFUUIDGetConstantUUIDWithBytes(
        alloc: CFAllocatorRef,
        byte0: u8,
        byte1: u8,
        byte2: u8,
        byte3: u8,
        byte4: u8,
        byte5: u8,
        byte6: u8,
        byte7: u8,
        byte8: u8,
        byte9: u8,
        byte10: u8,
        byte11: u8,
        byte12: u8,
        byte13: u8,
        byte14: u8,
        byte15: u8,
    ) -> CFUUIDRef;
    pub fn CFUUIDCreate(alloc: CFAllocatorRef) -> CFUUIDRef;

    pub fn CFStringGetTypeID() -> CFTypeID;
    pub fn CFStringCreateWithBytes(
        alloc: CFAllocatorRef,
        bytes: *const u8,
        num_bytes: CFIndex,
        encoding: CFStringEncoding,
        is_external_representation: Boolean,
    ) -> CFStringRef;

    pub fn CFBooleanGetTypeID() -> CFTypeID;
    pub fn CFBooleanGetValue(boolean: CFBooleanRef) -> Boolean;

    pub fn CFNumberGetTypeID() -> CFTypeID;
    pub fn CFNumberCreate(
        allocator: CFAllocatorRef,
        the_type: CFIndex,
        value_ptr: *const c_void,
    ) -> CFNumberRef;
    pub fn CFNumberGetValue(
        number: CFNumberRef,
        the_type: CFIndex,
        value_ptr: *mut c_void,
    ) -> Boolean;

    pub fn CFDictionaryGetTypeID() -> CFTypeID;
    pub fn CFDictionaryCreate(
        allocator: CFAllocatorRef,
        keys: *const *const c_void,
        values: *const *const c_void,
        num_values: CFIndex,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> CFDictionaryRef;
    pub fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: *const c_void) -> *const c_void;
}

/// RAII wrapper for `+1` owned `CoreFoundation` references.
pub struct CfOwned(NonNull<c_void>);

impl CfOwned {
    /// Wraps a newly created `+1` `CFTypeRef`, returning `None` if null.
    ///
    /// # Safety
    /// `ptr` must be either null or a valid `+1` retained `CoreFoundation` object.
    pub unsafe fn from_created(ptr: CFTypeRef) -> Option<Self> {
        NonNull::new(ptr.cast_mut()).map(Self)
    }

    pub fn new_string(s: &str) -> Option<Self> {
        // SAFETY: `s.as_ptr()` is valid for `s.len()` UTF-8 bytes during the call.
        let raw = unsafe {
            CFStringCreateWithBytes(
                kCFAllocatorDefault,
                s.as_ptr(),
                s.len() as CFIndex,
                kCFStringEncodingUTF8,
                CF_FALSE,
            )
        };
        // SAFETY: `CFStringCreateWithBytes` follows the Create rule (+1 ownership).
        unsafe { Self::from_created(raw) }
    }

    pub fn new_i32(val: i32) -> Option<Self> {
        // SAFETY: `&raw const val` points to an initialized 32-bit signed integer.
        let raw = unsafe {
            CFNumberCreate(
                kCFAllocatorDefault,
                kCFNumberSInt32Type,
                (&raw const val).cast::<c_void>(),
            )
        };
        // SAFETY: `CFNumberCreate` follows the Create rule (+1 ownership).
        unsafe { Self::from_created(raw) }
    }

    pub fn as_ptr(&self) -> CFTypeRef {
        self.0.as_ptr().cast_const()
    }

    /// Transfers `+1` ownership to the caller without calling `CFRelease`.
    pub fn into_raw(self) -> CFTypeRef {
        let p = self.as_ptr();
        core::mem::forget(self);
        p
    }
}

impl Drop for CfOwned {
    fn drop(&mut self) {
        // SAFETY: `self.0` holds a `+1` owned CoreFoundation reference.
        unsafe { CFRelease(self.0.as_ptr().cast_const()) };
    }
}

// MARK: - Mach Time & Grand Central Dispatch (`libSystem.B.dylib`)

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct mach_timebase_info_data_t {
    pub numer: u32,
    pub denom: u32,
}

pub const KERN_SUCCESS: i32 = 0;

pub type dispatch_queue_t = *mut c_void;
pub type dispatch_queue_attr_t = *const c_void;
pub type dispatch_function_t = unsafe extern "C" fn(*mut c_void);

pub const DISPATCH_QUEUE_SERIAL: dispatch_queue_attr_t = ptr::null();

unsafe extern "C" {
    pub fn mach_absolute_time() -> u64;
    pub fn mach_timebase_info(info: *mut mach_timebase_info_data_t) -> i32;

    pub fn dispatch_queue_create(
        label: *const c_char,
        attr: dispatch_queue_attr_t,
    ) -> dispatch_queue_t;
    pub fn dispatch_async_f(
        queue: dispatch_queue_t,
        context: *mut c_void,
        work: dispatch_function_t,
    );
    pub fn dispatch_sync_f(
        queue: dispatch_queue_t,
        context: *mut c_void,
        work: dispatch_function_t,
    );
    pub fn dispatch_queue_set_specific(
        queue: dispatch_queue_t,
        key: *const c_void,
        context: *mut c_void,
        destructor: Option<dispatch_function_t>,
    );
    pub fn dispatch_get_specific(key: *const c_void) -> *mut c_void;
    pub fn dispatch_release(object: dispatch_queue_t);
}

static NOTIFY_QUEUE_SPECIFIC_KEY: u8 = 0;

unsafe extern "C" fn drain_noop(_ctx: *mut c_void) {}

/// RAII serial `libdispatch` queue for asynchronous HAL notifications.
pub struct SerialDispatchQueue {
    raw: NonNull<c_void>,
}

// SAFETY: Grand Central Dispatch serial queues are thread-safe (`Send + Sync`).
unsafe impl Send for SerialDispatchQueue {}
unsafe impl Sync for SerialDispatchQueue {}

impl SerialDispatchQueue {
    pub fn new(label_cstr: &'static core::ffi::CStr) -> Option<Self> {
        // SAFETY: `label_cstr` is a NUL-terminated static C string; `DISPATCH_QUEUE_SERIAL` is null.
        let q = unsafe { dispatch_queue_create(label_cstr.as_ptr(), DISPATCH_QUEUE_SERIAL) };
        let raw = NonNull::new(q)?;
        // Tag the queue with its own pointer so `drain()` can detect re-entrant calls
        // on the same serial queue and never deadlock on `dispatch_sync_f`.
        let key = (&raw const NOTIFY_QUEUE_SPECIFIC_KEY).cast::<c_void>();
        // SAFETY: `raw` is a valid queue, `key` is a static address, destructor is `None`.
        unsafe { dispatch_queue_set_specific(raw.as_ptr(), key, raw.as_ptr(), None) };
        Some(Self { raw })
    }

    pub fn async_box<F>(&self, task: F)
    where
        F: FnOnce() + Send + 'static,
    {
        unsafe extern "C" fn trampoline<F: FnOnce()>(raw_ctx: *mut c_void) {
            // SAFETY: `raw_ctx` was created via `Box::into_raw(Box::new(task))` in `async_box`.
            let task = unsafe { Box::from_raw(raw_ctx.cast::<F>()) };
            task();
        }
        let ctx = Box::into_raw(Box::new(task)).cast::<c_void>();
        // SAFETY: `self.raw` is a valid dispatch queue and `trampoline::<F>` consumes `ctx` once.
        unsafe { dispatch_async_f(self.raw.as_ptr(), ctx, trampoline::<F>) };
    }

    /// Synchronously drains all already-enqueued tasks unless called re-entrantly from this queue.
    pub fn drain(&self) {
        let key = (&raw const NOTIFY_QUEUE_SPECIFIC_KEY).cast::<c_void>();
        // SAFETY: `key` is a valid static address.
        let current = unsafe { dispatch_get_specific(key) };
        if current != self.raw.as_ptr() {
            // SAFETY: Not currently executing on `self.raw`, so `dispatch_sync_f` cannot deadlock.
            unsafe { dispatch_sync_f(self.raw.as_ptr(), ptr::null_mut(), drain_noop) };
        }
    }
}

impl Drop for SerialDispatchQueue {
    fn drop(&mut self) {
        // SAFETY: Balances `dispatch_queue_create` (+1 libdispatch refcount).
        unsafe { dispatch_release(self.raw.as_ptr()) };
    }
}
