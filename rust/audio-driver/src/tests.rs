//! Pure-Rust ABI, contract, layout, real-time clock, and boundary tests for
//! `glassact-audio-driver`.

use core::ffi::c_void;
use core::mem::{align_of, offset_of, size_of};
use core::ptr;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

use crate::driver::GlassActAudioDriver;
use crate::ffi::*;
use crate::*;

#[derive(Default)]
struct RecordedHostEvents {
    prop_events: Vec<(AudioObjectID, Vec<AudioObjectPropertySelector>)>,
    config_requests: Vec<(AudioObjectID, u64, usize)>,
}

struct MockHost {
    iface: AudioServerPlugInHostInterface,
    events: Mutex<RecordedHostEvents>,
    prop_cv: Condvar,
    config_cv: Condvar,
}

impl MockHost {
    fn new() -> Box<Self> {
        Box::new(Self {
            iface: AudioServerPlugInHostInterface {
                properties_changed: Some(Self::on_properties_changed),
                copy_from_storage: Some(Self::on_copy_from_storage),
                write_to_storage: Some(Self::on_write_to_storage),
                delete_from_storage: Some(Self::on_delete_from_storage),
                request_device_configuration_change: Some(Self::on_request_config_change),
            },
            events: Mutex::new(RecordedHostEvents::default()),
            prop_cv: Condvar::new(),
            config_cv: Condvar::new(),
        })
    }

    fn host_ref(&self) -> AudioServerPlugInHostRef {
        &raw const self.iface
    }

    fn wait_prop_count(&self, min_count: usize) {
        let mut g = self.events.lock().unwrap();
        while g.prop_events.len() < min_count {
            let (ng, res) = self
                .prop_cv
                .wait_timeout(g, Duration::from_secs(2))
                .unwrap();
            g = ng;
            assert!(!res.timed_out(), "timed out waiting for PropertiesChanged");
        }
    }

    fn wait_config_count(&self, min_count: usize) -> (AudioObjectID, u64, *mut c_void) {
        let mut g = self.events.lock().unwrap();
        while g.config_requests.len() < min_count {
            let (ng, res) = self
                .config_cv
                .wait_timeout(g, Duration::from_secs(2))
                .unwrap();
            g = ng;
            assert!(
                !res.timed_out(),
                "timed out waiting for RequestDeviceConfigurationChange"
            );
        }
        let &(dev, act, info) = g.config_requests.last().unwrap();
        (dev, act, info as *mut c_void)
    }

    unsafe extern "C" fn on_properties_changed(
        in_host: AudioServerPlugInHostRef,
        in_object_id: AudioObjectID,
        in_count: u32,
        in_addresses: *const AudioObjectPropertyAddress,
    ) -> OSStatus {
        // SAFETY: `iface` is the first field of `#[repr(Rust)]`? Use offset_of! to recover `MockHost`.
        let host_ptr = in_host
            .cast::<u8>()
            .wrapping_sub(offset_of!(MockHost, iface))
            .cast::<MockHost>();
        let host = unsafe { &*host_ptr };
        let mut sels = Vec::with_capacity(in_count as usize);
        for i in 0..(in_count as usize) {
            let addr = unsafe { in_addresses.add(i).read_unaligned() };
            sels.push(addr.m_selector);
        }
        host.events
            .lock()
            .unwrap()
            .prop_events
            .push((in_object_id, sels));
        host.prop_cv.notify_all();
        kAudioHardwareNoError
    }

    unsafe extern "C" fn on_copy_from_storage(
        _in_host: AudioServerPlugInHostRef,
        _in_key: CFStringRef,
        out_data: *mut CFPropertyListRef,
    ) -> OSStatus {
        if !out_data.is_null() {
            unsafe { out_data.write_unaligned(ptr::null()) };
        }
        kAudioHardwareUnknownPropertyError
    }

    unsafe extern "C" fn on_write_to_storage(
        _in_host: AudioServerPlugInHostRef,
        _in_key: CFStringRef,
        _in_data: CFPropertyListRef,
    ) -> OSStatus {
        kAudioHardwareNoError
    }

    unsafe extern "C" fn on_delete_from_storage(
        _in_host: AudioServerPlugInHostRef,
        _in_key: CFStringRef,
    ) -> OSStatus {
        kAudioHardwareNoError
    }

    unsafe extern "C" fn on_request_config_change(
        in_host: AudioServerPlugInHostRef,
        in_device_id: AudioObjectID,
        in_action: u64,
        in_info: *mut c_void,
    ) -> OSStatus {
        let host_ptr = in_host
            .cast::<u8>()
            .wrapping_sub(offset_of!(MockHost, iface))
            .cast::<MockHost>();
        let host = unsafe { &*host_ptr };
        host.events.lock().unwrap().config_requests.push((
            in_device_id,
            in_action,
            in_info as usize,
        ));
        host.config_cv.notify_all();
        kAudioHardwareNoError
    }
}

struct DriverHarness {
    driver: AudioServerPlugInDriverRef,
    vtable: &'static AudioServerPlugInDriverInterface,
    host: Box<MockHost>,
}

impl DriverHarness {
    fn new() -> Self {
        let b = PLUG_IN_TYPE_UUID_BYTES;
        let type_uuid = unsafe {
            CFUUIDGetConstantUUIDWithBytes(
                ptr::null(),
                b[0],
                b[1],
                b[2],
                b[3],
                b[4],
                b[5],
                b[6],
                b[7],
                b[8],
                b[9],
                b[10],
                b[11],
                b[12],
                b[13],
                b[14],
                b[15],
            )
        };
        let raw = unsafe { create_driver(kCFAllocatorDefault, type_uuid) };
        assert!(!raw.is_null());
        let driver = raw.cast::<*const AudioServerPlugInDriverInterface>();
        let vtable = unsafe { &**driver };
        let host = MockHost::new();
        let st = unsafe { (vtable.initialize)(driver, host.host_ref()) };
        assert_eq!(st, kAudioHardwareNoError);
        Self {
            driver,
            vtable,
            host,
        }
    }

    fn set_config(&self, active: Option<bool>, channels: Option<i32>) -> OSStatus {
        let mut keys: Vec<*const c_void> = Vec::new();
        let mut vals: Vec<*const c_void> = Vec::new();
        let mut owned: Vec<CfOwned> = Vec::new();

        if let Some(a) = active {
            let k = CfOwned::new_string(CONFIG_KEY_ACTIVE).unwrap();
            keys.push(k.as_ptr());
            owned.push(k);
            let v = unsafe { if a { kCFBooleanTrue } else { kCFBooleanFalse } };
            vals.push(v);
        }
        if let Some(ch) = channels {
            let k = CfOwned::new_string(CONFIG_KEY_CHANNELS).unwrap();
            let v = CfOwned::new_i32(ch).unwrap();
            keys.push(k.as_ptr());
            vals.push(v.as_ptr());
            owned.push(k);
            owned.push(v);
        }

        let dict = unsafe {
            CfOwned::from_created(CFDictionaryCreate(
                kCFAllocatorDefault,
                keys.as_ptr(),
                vals.as_ptr(),
                keys.len() as CFIndex,
                &raw const kCFTypeDictionaryKeyCallBacks,
                &raw const kCFTypeDictionaryValueCallBacks,
            ))
            .unwrap()
        };
        let addr = AudioObjectPropertyAddress {
            m_selector: PROPERTY_CONFIG,
            m_scope: kAudioObjectPropertyScopeGlobal,
            m_element: kAudioObjectPropertyElementMain,
        };
        let plist: CFPropertyListRef = dict.as_ptr();
        unsafe {
            (self.vtable.set_property_data)(
                self.driver,
                OBJECT_ID_PLUGIN,
                0,
                &raw const addr,
                0,
                ptr::null(),
                size_of::<CFPropertyListRef>() as u32,
                (&raw const plist).cast::<c_void>(),
            )
        }
    }

    fn read_channel_labels(&self) -> Vec<AudioChannelLabel> {
        let addr = AudioObjectPropertyAddress {
            m_selector: kAudioDevicePropertyPreferredChannelLayout,
            m_scope: kAudioObjectPropertyScopeOutput,
            m_element: kAudioObjectPropertyElementMain,
        };
        let mut sz: u32 = 0;
        assert_eq!(
            unsafe {
                (self.vtable.get_property_data_size)(
                    self.driver,
                    OBJECT_ID_DEVICE,
                    0,
                    &raw const addr,
                    0,
                    ptr::null(),
                    &raw mut sz,
                )
            },
            kAudioHardwareNoError
        );
        let mut buf = vec![0u8; sz as usize];
        let mut actual: u32 = 0;
        assert_eq!(
            unsafe {
                (self.vtable.get_property_data)(
                    self.driver,
                    OBJECT_ID_DEVICE,
                    0,
                    &raw const addr,
                    0,
                    ptr::null(),
                    sz,
                    &raw mut actual,
                    buf.as_mut_ptr().cast::<c_void>(),
                )
            },
            kAudioHardwareNoError
        );
        assert_eq!(actual, sz);
        let hdr = unsafe {
            buf.as_ptr()
                .cast::<AudioChannelLayoutHeader>()
                .read_unaligned()
        };
        assert_eq!(
            hdr.m_channel_layout_tag,
            kAudioChannelLayoutTag_UseChannelDescriptions
        );
        let count = hdr.m_number_channel_descriptions as usize;
        assert_eq!(sz as usize, 12 + count * 20);
        let desc_ptr = unsafe { buf.as_ptr().add(12).cast::<AudioChannelDescription>() };
        (0..count)
            .map(|i| unsafe { desc_ptr.add(i).read_unaligned().m_channel_label })
            .collect()
    }
}

impl Drop for DriverHarness {
    fn drop(&mut self) {
        let rem = unsafe { (self.vtable.release)(self.driver.cast::<c_void>()) };
        assert_eq!(rem, 0);
    }
}

#[test]
fn sdk_abi_sizes_and_alignments_match_macos_headers() {
    assert_eq!(DEFAULT_BUNDLE_ID, "app.glassact.audio-driver");
    assert_eq!(DEVICE_UID, "app.glassact.audio-driver.device");
    assert_eq!(DEVICE_MODEL_UID, "app.glassact.audio-driver.model");
    assert_eq!(DEVICE_NAME, "Glass Act Audio");
    assert_eq!(MANUFACTURER, "Glass Act");
    assert_eq!(FACTORY_UUID_STRING, "7B5C2F1E-9A40-4D3B-8E6A-476C61737341");
    assert_eq!(PROPERTY_CONFIG, 0x6761_6367);
    assert_eq!(CONFIG_PROTOCOL_VERSION, 1);
    assert_eq!(SAMPLE_RATE, 48_000);
    assert_eq!(ZERO_TIMESTAMP_PERIOD, 16_384);
    assert_eq!(OBJECT_ID_PLUGIN, 1);
    assert_eq!(OBJECT_ID_DEVICE, 2);
    assert_eq!(OBJECT_ID_STREAM_OUTPUT, 3);

    assert_eq!(size_of::<Boolean>(), 1);
    assert_eq!(size_of::<HRESULT>(), 4);
    assert_eq!(size_of::<ULONG>(), 4);
    assert_eq!(size_of::<OSStatus>(), 4);
    assert_eq!(size_of::<pid_t>(), 4);
    assert_eq!(size_of::<CFUUIDBytes>(), 16);
    assert_eq!(align_of::<CFUUIDBytes>(), 1);
    assert_eq!(size_of::<mach_timebase_info_data_t>(), 8);
    assert_eq!(size_of::<AudioObjectPropertyAddress>(), 12);
    assert_eq!(align_of::<AudioObjectPropertyAddress>(), 4);
    assert_eq!(size_of::<AudioStreamBasicDescription>(), 40);
    assert_eq!(align_of::<AudioStreamBasicDescription>(), 8);
    assert_eq!(size_of::<AudioValueRange>(), 16);
    assert_eq!(size_of::<AudioStreamRangedDescription>(), 56);
    assert_eq!(size_of::<AudioChannelDescription>(), 20);
    assert_eq!(align_of::<AudioChannelDescription>(), 4);
    assert_eq!(size_of::<AudioChannelLayoutHeader>(), 12);
    assert_eq!(size_of::<AudioChannelLayout>(), 32);
    assert_eq!(offset_of!(AudioChannelLayout, m_channel_descriptions), 12);
    assert_eq!(size_of::<AudioServerPlugInCustomPropertyInfo>(), 12);
    assert_eq!(size_of::<AudioServerPlugInClientInfo>(), 24);
    assert_eq!(size_of::<AudioServerPlugInIOCycleInfo>(), 224);
    assert_eq!(size_of::<AudioServerPlugInHostInterface>(), 40);
    assert_eq!(size_of::<AudioServerPlugInDriverInterface>(), 184);
    assert_eq!(offset_of!(GlassActAudioDriver, interface), 0);
}

#[test]
fn factory_and_com_query_interface_contract() {
    // Null UUID and non-UUID CFType (CFString) rejected without crashing.
    assert!(unsafe { create_driver(kCFAllocatorDefault, ptr::null()) }.is_null());
    let not_a_uuid = CfOwned::new_string("not-a-uuid").unwrap();
    assert!(unsafe { create_driver(kCFAllocatorDefault, not_a_uuid.as_ptr()) }.is_null());

    // Random CFUUID rejected.
    let bogus = unsafe { CfOwned::from_created(CFUUIDCreate(kCFAllocatorDefault)).unwrap() };
    assert!(unsafe { create_driver(kCFAllocatorDefault, bogus.as_ptr()) }.is_null());

    let h = DriverHarness::new();

    // QueryInterface null guards.
    let iface_id = CFUUIDBytes {
        bytes: DRIVER_INTERFACE_UUID_BYTES,
    };
    assert_eq!(
        unsafe { (h.vtable.query_interface)(ptr::null_mut(), iface_id, ptr::null_mut()) },
        E_POINTER
    );
    let mut out: LPVOID = ptr::dangling_mut::<c_void>();
    assert_eq!(
        unsafe { (h.vtable.query_interface)(ptr::null_mut(), iface_id, &raw mut out) },
        E_POINTER
    );
    assert!(out.is_null());

    // Both IUnknown and AudioServerPlugInDriverInterface succeed and bump refcount.
    for bytes in [IUNKNOWN_UUID_BYTES, DRIVER_INTERFACE_UUID_BYTES] {
        let mut queried: LPVOID = ptr::null_mut();
        let hr = unsafe {
            (h.vtable.query_interface)(
                h.driver.cast::<c_void>(),
                CFUUIDBytes { bytes },
                &raw mut queried,
            )
        };
        assert_eq!(hr, S_OK);
        assert_eq!(queried, h.driver.cast::<c_void>());
        assert_eq!(unsafe { (h.vtable.release)(queried) }, 1);
    }

    // Unknown interface UUID returns E_NOINTERFACE and zeroes `out`.
    let mut rejected: LPVOID = ptr::dangling_mut::<c_void>();
    let hr = unsafe {
        (h.vtable.query_interface)(
            h.driver.cast::<c_void>(),
            CFUUIDBytes { bytes: [0xAB; 16] },
            &raw mut rejected,
        )
    };
    assert_eq!(hr, E_NOINTERFACE);
    assert!(rejected.is_null());
}

#[test]
fn output_only_hidden_by_default_and_surround_reconfig_lifecycle() {
    let h = DriverHarness::new();

    // 1. Hidden by default on Initialize().
    let dev_list_addr = AudioObjectPropertyAddress {
        m_selector: kAudioPlugInPropertyDeviceList,
        m_scope: kAudioObjectPropertyScopeGlobal,
        m_element: kAudioObjectPropertyElementMain,
    };
    let mut sz: u32 = 99;
    assert_eq!(
        unsafe {
            (h.vtable.get_property_data_size)(
                h.driver,
                OBJECT_ID_PLUGIN,
                0,
                &raw const dev_list_addr,
                0,
                ptr::null(),
                &raw mut sz,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(sz, 0);

    // 2. Output-only checks: zero input streams, cannot be default input, no input layout.
    let in_streams = AudioObjectPropertyAddress {
        m_selector: kAudioDevicePropertyStreams,
        m_scope: kAudioObjectPropertyScopeInput,
        m_element: kAudioObjectPropertyElementMain,
    };
    let mut in_sz: u32 = 99;
    assert_eq!(
        unsafe {
            (h.vtable.get_property_data_size)(
                h.driver,
                OBJECT_ID_DEVICE,
                0,
                &raw const in_streams,
                0,
                ptr::null(),
                &raw mut in_sz,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(in_sz, 0);

    let in_layout = AudioObjectPropertyAddress {
        m_selector: kAudioDevicePropertyPreferredChannelLayout,
        m_scope: kAudioObjectPropertyScopeInput,
        m_element: kAudioObjectPropertyElementMain,
    };
    assert_eq!(
        unsafe { (h.vtable.has_property)(h.driver, OBJECT_ID_DEVICE, 0, &raw const in_layout) },
        CF_FALSE
    );

    let mut will_do: Boolean = 99;
    let mut in_place: Boolean = 99;
    assert_eq!(
        unsafe {
            (h.vtable.will_do_io_operation)(
                h.driver,
                OBJECT_ID_DEVICE,
                0,
                kAudioServerPlugInIOOperationWriteMix,
                &raw mut will_do,
                &raw mut in_place,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!((will_do, in_place), (CF_TRUE, CF_TRUE));

    assert_eq!(
        unsafe {
            (h.vtable.will_do_io_operation)(
                h.driver,
                OBJECT_ID_DEVICE,
                0,
                kAudioServerPlugInIOOperationReadInput,
                &raw mut will_do,
                &raw mut in_place,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!((will_do, in_place), (CF_FALSE, CF_TRUE));

    // 3. Invalid channel counts and empty dictionaries rejected (INV-6).
    for bad in [-2, 0, 1, 3, 4, 5, 7, 9, 16] {
        assert_eq!(
            h.set_config(Some(true), Some(bad)),
            kAudioHardwareIllegalOperationError
        );
    }
    assert_eq!(
        h.set_config(None, None),
        kAudioHardwareIllegalOperationError
    );

    // 4. Activate directly in 5.1 Surround (`MPEG_5_1_A`: L, R, C, LFE, Ls, Rs).
    assert_eq!(h.set_config(Some(true), Some(6)), kAudioHardwareNoError);
    h.host.wait_prop_count(1);
    assert_eq!(h.read_channel_labels(), vec![1, 2, 3, 4, 5, 6]);

    // TranslateUIDToDevice resolves to OBJECT_ID_DEVICE while visible.
    let translate_addr = AudioObjectPropertyAddress {
        m_selector: kAudioPlugInPropertyTranslateUIDToDevice,
        m_scope: kAudioObjectPropertyScopeGlobal,
        m_element: kAudioObjectPropertyElementMain,
    };
    let uid_cf = CfOwned::new_string(DEVICE_UID).unwrap();
    let uid_raw = uid_cf.as_ptr();
    let mut translated: AudioObjectID = 0;
    let mut out_sz: u32 = 0;
    assert_eq!(
        unsafe {
            (h.vtable.get_property_data)(
                h.driver,
                OBJECT_ID_PLUGIN,
                0,
                &raw const translate_addr,
                size_of::<CFStringRef>() as u32,
                (&raw const uid_raw).cast::<c_void>(),
                size_of::<AudioObjectID>() as u32,
                &raw mut out_sz,
                (&raw mut translated).cast::<c_void>(),
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(translated, OBJECT_ID_DEVICE);

    // 5. Live switch 5.1 -> 7.1 while visible requests config change before mutating layout.
    assert_eq!(h.set_config(Some(true), Some(8)), kAudioHardwareNoError);
    let (dev_id, action, info) = h.host.wait_config_count(1);
    assert_eq!(dev_id, OBJECT_ID_DEVICE);
    assert_eq!(h.read_channel_labels(), vec![1, 2, 3, 4, 5, 6]);

    assert_eq!(
        unsafe { (h.vtable.perform_device_configuration_change)(h.driver, dev_id, action, info) },
        kAudioHardwareNoError
    );
    h.host.wait_prop_count(2);
    assert_eq!(h.read_channel_labels(), vec![1, 2, 3, 4, 5, 6, 33, 34]);

    // 6. Aborting a 7.1 -> 2.0 switch keeps 7.1 intact.
    assert_eq!(h.set_config(Some(true), Some(2)), kAudioHardwareNoError);
    let (dev_id2, action2, info2) = h.host.wait_config_count(2);
    assert_eq!(
        unsafe { (h.vtable.abort_device_configuration_change)(h.driver, dev_id2, action2, info2) },
        kAudioHardwareNoError
    );
    assert_eq!(h.read_channel_labels(), vec![1, 2, 3, 4, 5, 6, 33, 34]);

    // 7. Hide device and confirm list is empty again.
    assert_eq!(h.set_config(Some(false), Some(2)), kAudioHardwareNoError);
    h.host.wait_prop_count(3);
    assert_eq!(
        unsafe {
            (h.vtable.get_property_data_size)(
                h.driver,
                OBJECT_ID_PLUGIN,
                0,
                &raw const dev_list_addr,
                0,
                ptr::null(),
                &raw mut sz,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(sz, 0);
}

#[test]
fn realtime_clock_and_unaligned_buffer_safety() {
    let h = DriverHarness::new();

    // StartIO with 2 clients bumps seed once on 0 -> 1 transition.
    let mut st0: Float64 = -1.0;
    let mut ht0: u64 = 0;
    let mut seed0: u64 = 0;
    assert_eq!(
        unsafe {
            (h.vtable.get_zero_time_stamp)(
                h.driver,
                OBJECT_ID_DEVICE,
                0,
                &raw mut st0,
                &raw mut ht0,
                &raw mut seed0,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(seed0, 1);

    assert_eq!(
        unsafe { (h.vtable.start_io)(h.driver, OBJECT_ID_DEVICE, 10) },
        kAudioHardwareNoError
    );
    assert_eq!(
        unsafe { (h.vtable.start_io)(h.driver, OBJECT_ID_DEVICE, 20) },
        kAudioHardwareNoError
    );

    let mut st1: Float64 = -1.0;
    let mut ht1: u64 = 0;
    let mut seed1: u64 = 0;
    let mut st2: Float64 = -1.0;
    let mut ht2: u64 = 0;
    let mut seed2: u64 = 0;
    assert_eq!(
        unsafe {
            (h.vtable.get_zero_time_stamp)(
                h.driver,
                OBJECT_ID_DEVICE,
                10,
                &raw mut st1,
                &raw mut ht1,
                &raw mut seed1,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(
        unsafe {
            (h.vtable.get_zero_time_stamp)(
                h.driver,
                OBJECT_ID_DEVICE,
                10,
                &raw mut st2,
                &raw mut ht2,
                &raw mut seed2,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(seed1, 2);
    assert_eq!(seed2, 2);
    assert!(st1 >= 0.0 && st2 >= st1 && ht2 >= ht1);
    assert_eq!((st1 as u64) % u64::from(ZERO_TIMESTAMP_PERIOD), 0);

    // Unaligned output buffer read of 8-byte Float64 property (`NominalSampleRate`) succeeds cleanly.
    let sr_addr = AudioObjectPropertyAddress {
        m_selector: kAudioDevicePropertyNominalSampleRate,
        m_scope: kAudioObjectPropertyScopeGlobal,
        m_element: kAudioObjectPropertyElementMain,
    };
    let mut raw_buf = [0u8; 17];
    let mut out_sz: u32 = 0;
    let unaligned_out = unsafe { raw_buf.as_mut_ptr().add(1).cast::<c_void>() };
    assert_eq!(
        unsafe {
            (h.vtable.get_property_data)(
                h.driver,
                OBJECT_ID_DEVICE,
                0,
                &raw const sr_addr,
                0,
                ptr::null(),
                8,
                &raw mut out_sz,
                unaligned_out,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(out_sz, 8);
    let sr = unsafe { unaligned_out.cast::<Float64>().read_unaligned() };
    assert_eq!(sr, 48_000.0);

    // Clean IO teardown and multi-instance independence.
    let h2 = DriverHarness::new();
    assert_eq!(h2.set_config(Some(true), Some(6)), kAudioHardwareNoError);
    assert_eq!(h.read_channel_labels(), vec![1, 2]);
    assert_eq!(h2.read_channel_labels(), vec![1, 2, 3, 4, 5, 6]);

    assert_eq!(
        unsafe { (h.vtable.stop_io)(h.driver, OBJECT_ID_DEVICE, 10) },
        kAudioHardwareNoError
    );
    assert_eq!(
        unsafe { (h.vtable.stop_io)(h.driver, OBJECT_ID_DEVICE, 20) },
        kAudioHardwareNoError
    );
}

#[test]
fn all_properties_config_readback_and_boundary_errors() {
    let h = DriverHarness::new();

    // Unsupported dynamic device creation/destruction and bad object IDs.
    assert_eq!(
        unsafe { (h.vtable.create_device)(h.driver, ptr::null(), ptr::null(), ptr::null_mut()) },
        kAudioHardwareUnsupportedOperationError
    );
    assert_eq!(
        unsafe { (h.vtable.destroy_device)(h.driver, OBJECT_ID_DEVICE) },
        kAudioHardwareUnsupportedOperationError
    );
    assert_eq!(
        unsafe { (h.vtable.add_device_client)(h.driver, OBJECT_ID_DEVICE, ptr::null()) },
        kAudioHardwareNoError
    );
    assert_eq!(
        unsafe { (h.vtable.add_device_client)(h.driver, 999, ptr::null()) },
        kAudioHardwareBadObjectError
    );
    assert_eq!(
        unsafe { (h.vtable.remove_device_client)(h.driver, OBJECT_ID_DEVICE, ptr::null()) },
        kAudioHardwareNoError
    );
    assert_eq!(
        unsafe { (h.vtable.remove_device_client)(h.driver, 999, ptr::null()) },
        kAudioHardwareBadObjectError
    );

    // Config dictionary readback (`PROPERTY_CONFIG` on `OBJECT_ID_PLUGIN`) + CFRelease safety.
    let cfg_addr = AudioObjectPropertyAddress {
        m_selector: PROPERTY_CONFIG,
        m_scope: kAudioObjectPropertyScopeGlobal,
        m_element: kAudioObjectPropertyElementMain,
    };
    let mut settable: Boolean = CF_FALSE;
    assert_eq!(
        unsafe {
            (h.vtable.is_property_settable)(
                h.driver,
                OBJECT_ID_PLUGIN,
                0,
                &raw const cfg_addr,
                &raw mut settable,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(settable, CF_TRUE);

    let mut plist_raw: CFPropertyListRef = ptr::null();
    let mut out_sz: u32 = 0;
    assert_eq!(
        unsafe {
            (h.vtable.get_property_data)(
                h.driver,
                OBJECT_ID_PLUGIN,
                0,
                &raw const cfg_addr,
                0,
                ptr::null(),
                size_of::<CFPropertyListRef>() as u32,
                &raw mut out_sz,
                (&raw mut plist_raw).cast::<c_void>(),
            )
        },
        kAudioHardwareNoError
    );
    let plist = unsafe { CfOwned::from_created(plist_raw).expect("non-null config dictionary") };
    assert_eq!(unsafe { CFGetTypeID(plist.as_ptr()) }, unsafe {
        CFDictionaryGetTypeID()
    });
    let k_ver = CfOwned::new_string(CONFIG_KEY_VERSION).unwrap();
    let ver_ref = unsafe { CFDictionaryGetValue(plist.as_ptr(), k_ver.as_ptr()) };
    assert!(!ver_ref.is_null());
    let mut ver_val: i32 = 0;
    assert_ne!(
        unsafe {
            CFNumberGetValue(
                ver_ref,
                kCFNumberSInt32Type,
                (&raw mut ver_val).cast::<c_void>(),
            )
        },
        CF_FALSE
    );
    assert_eq!(ver_val, CONFIG_PROTOCOL_VERSION);

    // Undersized buffer returns `kAudioHardwareBadPropertySizeError`.
    let mut tiny = [0u8; 3];
    let cls_addr = AudioObjectPropertyAddress {
        m_selector: kAudioObjectPropertyClass,
        m_scope: kAudioObjectPropertyScopeGlobal,
        m_element: kAudioObjectPropertyElementMain,
    };
    assert_eq!(
        unsafe {
            (h.vtable.get_property_data)(
                h.driver,
                OBJECT_ID_DEVICE,
                0,
                &raw const cls_addr,
                0,
                ptr::null(),
                3,
                &raw mut out_sz,
                tiny.as_mut_ptr().cast::<c_void>(),
            )
        },
        kAudioHardwareBadPropertySizeError
    );

    // Stream properties & DoIOOperation contract.
    let fmt_addr = AudioObjectPropertyAddress {
        m_selector: kAudioStreamPropertyPhysicalFormat,
        m_scope: kAudioObjectPropertyScopeOutput,
        m_element: kAudioObjectPropertyElementMain,
    };
    assert_eq!(h.set_config(Some(false), Some(8)), kAudioHardwareNoError);
    h.host.wait_prop_count(1);
    let mut asbd = AudioStreamBasicDescription::default();
    assert_eq!(
        unsafe {
            (h.vtable.get_property_data)(
                h.driver,
                OBJECT_ID_STREAM_OUTPUT,
                0,
                &raw const fmt_addr,
                0,
                ptr::null(),
                size_of::<AudioStreamBasicDescription>() as u32,
                &raw mut out_sz,
                (&raw mut asbd).cast::<c_void>(),
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(asbd.m_sample_rate, 48_000.0);
    assert_eq!(asbd.m_channels_per_frame, 8);
    assert_eq!(asbd.m_bytes_per_frame, 32);
    assert_eq!(asbd.m_bits_per_channel, 32);

    let cycle = AudioServerPlugInIOCycleInfo::default();
    assert_eq!(
        unsafe {
            (h.vtable.begin_io_operation)(
                h.driver,
                OBJECT_ID_DEVICE,
                1,
                kAudioServerPlugInIOOperationWriteMix,
                480,
                &raw const cycle,
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(
        unsafe {
            (h.vtable.do_io_operation)(
                h.driver,
                OBJECT_ID_DEVICE,
                OBJECT_ID_STREAM_OUTPUT,
                1,
                kAudioServerPlugInIOOperationWriteMix,
                480,
                &raw const cycle,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        },
        kAudioHardwareNoError
    );
    assert_eq!(
        unsafe {
            (h.vtable.do_io_operation)(
                h.driver,
                OBJECT_ID_DEVICE,
                OBJECT_ID_STREAM_OUTPUT,
                1,
                kAudioServerPlugInIOOperationReadInput,
                480,
                &raw const cycle,
                ptr::null_mut(),
                ptr::null_mut(),
            )
        },
        kAudioHardwareUnsupportedOperationError
    );
    assert_eq!(
        unsafe {
            (h.vtable.end_io_operation)(
                h.driver,
                OBJECT_ID_DEVICE,
                1,
                kAudioServerPlugInIOOperationWriteMix,
                480,
                &raw const cycle,
            )
        },
        kAudioHardwareNoError
    );
}
