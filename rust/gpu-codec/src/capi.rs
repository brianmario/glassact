//! C ABI exported for Swift (`Sources/GlassActGSCC/include/glassact_gsc.h`).
//!
//! Every `extern "C"` entry point checks pointers/bounds and wraps Rust execution in
//! `std::panic::catch_unwind` so untrusted wire bytes or FFI errors never unwind across C (`INV-6`).

use core::ffi::{c_char, c_int, c_void};
use core::ptr;
use core::slice;
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(target_os = "macos")]
use std::sync::Mutex;
use std::time::Instant;

#[cfg(target_os = "macos")]
use crate::codec::EncoderConfig;
use crate::codec::{DecoderSession, GSCC_LEN, encode_gscc, parse_gscc};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use crate::metal::{MetalBuffer, MetalContext};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use crate::metal_decoder::{
    MetalDecoderSession, decoder_pipelines_error, decoder_pipelines_ready, warmup_decoder_pipelines,
};
#[cfg(target_os = "macos")]
use crate::metal_encoder::{
    MetalEncoderSession, MetalRansBackend, MetalRansSlot, NUM_RANS_SLOTS, encoder_pipelines_error,
    encoder_pipelines_ready, warmup_encoder_pipelines,
};
#[cfg(any(target_os = "macos", target_os = "ios"))]
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(target_os = "macos")]
static ENCODER_WARMUP_PANICKED: AtomicBool = AtomicBool::new(false);
#[cfg(any(target_os = "macos", target_os = "ios"))]
static DECODER_WARMUP_PANICKED: AtomicBool = AtomicBool::new(false);

#[inline]
unsafe fn copy_cstr_truncating(src: &str, dst: *mut c_char, dst_cap: usize) -> usize {
    let bytes = src.as_bytes();
    if !dst.is_null() && dst_cap > 0 {
        let copy_len = bytes.len().min(dst_cap - 1);
        // SAFETY: caller guarantees `dst` is writable for `dst_cap` bytes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst.cast::<u8>(), copy_len);
            *dst.add(copy_len) = 0;
        }
    }
    bytes.len()
}

/// Per-frame encode metadata mirrored in `glassact_gsc.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GGSCEncodeInfo {
    pub is_key: u8,
    pub q_used: u8,
    /// `GGSC_REFINE_*` bits.
    pub refine_state: u16,
    pub sb_changed: u32,
    pub sb_total: u32,
    pub sb_non_exact: u32,
    pub gpu_exec_s: f64,
    pub total_s: f64,
}

const _: () = {
    assert!(core::mem::size_of::<GGSCEncodeInfo>() == 32);
};

/// Per-frame decode metadata mirrored in `glassact_gsc.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GGSCDecodeInfo {
    pub is_key: u8,
    pub used_metal: u8,
    pub _pad: u16,
    pub _pad2: u32,
    pub cpu_parse_s: f64,
    pub gpu_exec_s: f64,
    pub total_s: f64,
}

/// C callback receiving a finished `GSC4` frame's `(bytes, len, ctx)` while the rANS slot mutex
/// remains held (`INV-7`: zero intermediate Rust `Vec` clones across FFI).
pub type GGSCBytesCallback = Option<unsafe extern "C" fn(*const u8, usize, *mut c_void)>;

/// Opaque Metal GPU `GSC4` encoder handle (macOS only).
pub struct GGSCMetalEncoder {
    #[cfg(target_os = "macos")]
    inner: MetalEncoderSession,
    #[cfg(target_os = "macos")]
    rans_slots: [Mutex<MetalRansSlot>; NUM_RANS_SLOTS],
    #[cfg(target_os = "macos")]
    rans_backend: Mutex<MetalRansBackend>,
    #[cfg(not(target_os = "macos"))]
    _unused: u8,
}

enum DecoderBackend {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    Metal(Box<MetalDecoderSession>),
    Cpu {
        session: Box<DecoderSession>,
        bgra: Vec<u8>,
    },
}

/// Opaque region-size-capped `GSC4` decoder handle (Metal GPU with bit-exact CPU fallback).
pub struct GGSCDecoder {
    expected_w: usize,
    expected_h: usize,
    backend: DecoderBackend,
    /// Why the last decode failed (`None` after a success), for `ggsc_copy_decoder_last_error`.
    /// Only the failure path allocates (`INV-7`).
    last_error: Option<String>,
}

impl GGSCDecoder {
    /// Runs one decode with panics caught, keeping the reason of a failure for the caller to read.
    fn decode_noting_error<T>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Option<T> {
        self.last_error = None;
        let err = match catch_unwind(AssertUnwindSafe(|| body(self))) {
            Ok(Ok(out)) => return Some(out),
            Ok(Err(err)) => err,
            Err(_) => "decoder panicked".to_string(),
        };
        self.last_error = Some(err);
        None
    }
}

/// Opaque persistent zero-copy `MTLBuffer` wrapping an external page-aligned `IOSurface` (`Stage 5C`).
pub struct GGSCExternalBuffer {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    inner: MetalBuffer,
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    _unused: u8,
}

/// Writes an 8-byte `gscC` `VIDEO_START` configuration record into `out_cfg`.
/// Returns `8` on success, or `0` if `out_cfg` is null or `out_cap < 8`.
///
/// # Safety
/// `out_cfg` must be writable for `out_cap` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_encode_config(
    enable_patch_cache: c_int,
    out_cfg: *mut u8,
    out_cap: usize,
) -> usize {
    if out_cfg.is_null() || out_cap < GSCC_LEN {
        return 0;
    }
    let rec = encode_gscc(enable_patch_cache != 0);
    // SAFETY: caller guarantees `out_cfg` is writable for `out_cap >= GSCC_LEN` bytes.
    unsafe {
        ptr::copy_nonoverlapping(rec.as_ptr(), out_cfg, GSCC_LEN);
    }
    GSCC_LEN
}

/// Validates an 8-byte `gscC` `VIDEO_START` configuration record (`INV-6`).
/// Writes `0` or `1` to `out_patch_cache` when non-null. Returns `1` if valid, `0` otherwise.
///
/// # Safety
/// `cfg` must be readable for `cfg_len` bytes when non-null; `out_patch_cache` writable if non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_validate_config(
    cfg: *const u8,
    cfg_len: usize,
    out_patch_cache: *mut c_int,
) -> c_int {
    if cfg.is_null() || cfg_len != GSCC_LEN {
        return 0;
    }
    // SAFETY: caller guarantees `cfg` is valid for `cfg_len` bytes.
    let bytes = unsafe { slice::from_raw_parts(cfg, cfg_len) };
    let Ok(Ok(parsed)) = catch_unwind(AssertUnwindSafe(|| parse_gscc(bytes))) else {
        return 0;
    };
    if !out_patch_cache.is_null() {
        // SAFETY: caller guarantees `out_patch_cache` is writable.
        unsafe {
            *out_patch_cache = c_int::from(parsed.enable_patch_cache);
        }
    }
    1
}

/// Returns `1` when a physical Apple-silicon `Apple7+` Metal GPU is available, `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn ggsc_has_capable_gpu() -> c_int {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(MetalContext::has_capable_gpu)
            .map(c_int::from)
            .unwrap_or(0)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        0
    }
}

/// Returns `1` on base `Apple7` GPUs (7/8-core M1 / A14 with `<= 4` P-cores), `0` otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn ggsc_is_base_apple7_gpu() -> c_int {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(MetalContext::is_base_apple7_gpu)
            .map(c_int::from)
            .unwrap_or(0)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        0
    }
}

/// Returns `MTLDevice.recommendedMaxWorkingSetSize` in bytes on the default Apple7+ GPU, or `0`.
#[unsafe(no_mangle)]
pub extern "C" fn ggsc_metal_recommended_max_working_set_size() -> u64 {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        catch_unwind(MetalContext::default_recommended_max_working_set_size).unwrap_or(0)
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        0
    }
}

/// Copies the capable Metal GPU's UTF-8 name into `dst` (NUL-terminated when `dst_cap > 0`).
/// Returns the full UTF-8 byte length (excluding NUL), or `0` if no capable GPU is available.
///
/// # Safety
/// `dst` must be writable for `dst_cap` bytes when non-null and `dst_cap > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_copy_gpu_device_name(dst: *mut c_char, dst_cap: usize) -> usize {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let Ok(Some(name)) = catch_unwind(MetalContext::default_capable_device_name) else {
            return 0;
        };
        // SAFETY: forwards caller's `(dst, dst_cap)` contract.
        unsafe { copy_cstr_truncating(&name, dst, dst_cap) }
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dst, dst_cap);
        0
    }
}

/// Compiles and caches the 41 `GSC4` Metal encoder compute pipelines process-wide (macOS).
/// Writes compile duration in seconds to `out_compile_s` when non-null. Returns `1` on success.
/// On failure (`0`), call `ggsc_copy_metal_encoder_warmup_error` for the Metal diagnostic string.
///
/// # Safety
/// `out_compile_s` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_warmup(out_compile_s: *mut f64) -> c_int {
    #[cfg(target_os = "macos")]
    {
        let secs = match catch_unwind(warmup_encoder_pipelines) {
            Ok(Ok((_name, secs))) => secs,
            Ok(Err(_)) => return 0,
            Err(_) => {
                ENCODER_WARMUP_PANICKED.store(true, Ordering::Release);
                return 0;
            }
        };
        if !out_compile_s.is_null() {
            // SAFETY: caller guarantees `out_compile_s` is writable.
            unsafe {
                *out_compile_s = secs;
            }
        }
        1
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = out_compile_s;
        0
    }
}

/// Copies the cached UTF-8 Metal compiler / pipeline error from a failed
/// `ggsc_metal_encoder_warmup` into `dst` (NUL-terminated when `dst_cap > 0`).
/// Returns the full UTF-8 byte length (excluding NUL), or `0` if warmup succeeded or has not failed.
///
/// # Safety
/// `dst` must be writable for `dst_cap` bytes when non-null and `dst_cap > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_copy_metal_encoder_warmup_error(
    dst: *mut c_char,
    dst_cap: usize,
) -> usize {
    #[cfg(target_os = "macos")]
    {
        let msg = if let Some(err) = encoder_pipelines_error() {
            err
        } else if ENCODER_WARMUP_PANICKED.load(Ordering::Acquire) {
            "GSC4 Metal encoder warmup panicked"
        } else {
            return 0;
        };
        // SAFETY: forwards caller's `(dst, dst_cap)` contract.
        unsafe { copy_cstr_truncating(msg, dst, dst_cap) }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (dst, dst_cap);
        0
    }
}

/// Non-blocking check returning `1` once `ggsc_metal_encoder_warmup` has completed, else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn ggsc_metal_encoder_is_ready() -> c_int {
    #[cfg(target_os = "macos")]
    {
        c_int::from(encoder_pipelines_ready())
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

/// Creates a Metal GPU `GSC4` encoder pre-sized for `(width, height)` (`INV-7`), or returns null.
#[unsafe(no_mangle)]
pub extern "C" fn ggsc_metal_encoder_new(
    initial_q: u8,
    enable_patch_cache: c_int,
    width: u32,
    height: u32,
) -> *mut GGSCMetalEncoder {
    #[cfg(target_os = "macos")]
    {
        if width > 16384 || height > 16384 {
            return ptr::null_mut();
        }
        let cfg = EncoderConfig {
            q: initial_q.clamp(1, 63),
            enable_patch_cache: enable_patch_cache != 0,
            ..Default::default()
        };
        let Ok(Ok(inner)) = catch_unwind(AssertUnwindSafe(|| {
            MetalEncoderSession::new_sized(cfg, width as usize, height as usize)
        })) else {
            return ptr::null_mut();
        };
        let Ok(rans_slots) = catch_unwind(|| {
            std::array::from_fn(|_| {
                let mut slot = MetalRansSlot::new();
                slot.ensure_capacity(width as usize, height as usize);
                Mutex::new(slot)
            })
        }) else {
            return ptr::null_mut();
        };
        let Ok(rans_backend) = catch_unwind(|| Mutex::new(MetalRansBackend::new())) else {
            return ptr::null_mut();
        };
        Box::into_raw(Box::new(GGSCMetalEncoder {
            inner,
            rans_slots,
            rans_backend,
        }))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (initial_q, enable_patch_cache, width, height);
        ptr::null_mut()
    }
}

/// Frees a `GGSCMetalEncoder` handle (releasing its 5K DPB `MTLBuffer`s and worker threads).
///
/// # Safety
/// `enc` must be null or a unique pointer returned by `ggsc_metal_encoder_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_free(enc: *mut GGSCMetalEncoder) {
    if !enc.is_null() {
        // SAFETY: caller upholds unique ownership from `ggsc_metal_encoder_new`.
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe { drop(Box::from_raw(enc)) }));
    }
}

/// Resets per-stream DPB, glyph-cache, rANS, and rate-flag state on `enc` in place without
/// freeing or reallocating its unified-memory `MTLBuffer`s or worker threads (`INV-7`).
///
/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_reset(
    enc: *mut GGSCMetalEncoder,
    initial_q: u8,
    enable_patch_cache: c_int,
) {
    #[cfg(target_os = "macos")]
    {
        if !enc.is_null() {
            // SAFETY: caller guarantees exclusive access.
            let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
                (*enc).inner.reset(initial_q, enable_patch_cache != 0);
            }));
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (enc, initial_q, enable_patch_cache);
    }
}

/// Dynamically sets the active quantizer index (`1..=63`) for subsequent frames.
///
/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_set_q(enc: *mut GGSCMetalEncoder, q: u8) {
    #[cfg(target_os = "macos")]
    {
        if !enc.is_null() {
            // SAFETY: caller guarantees exclusive access.
            unsafe { (*enc).inner.set_q(q) };
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (enc, q);
    }
}

/// Arms (`enable != 0`) or clears (`enable == 0`) a one-shot post-motion settle refinement
/// wakeup (`k_enc_wake_refine_sbs`) for the next non-key frame on `enc`.
///
/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_set_refine_pass(
    enc: *mut GGSCMetalEncoder,
    enable: c_int,
) {
    #[cfg(target_os = "macos")]
    {
        if !enc.is_null() {
            // SAFETY: caller guarantees exclusive access.
            unsafe { (*enc).inner.set_refine_next_inter(enable != 0) };
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (enc, enable);
    }
}

/// Updates dynamic rate-control / constrained-link flags (`GGSC_RATE_FLAG_*`) on `enc` (`INV-7`).
///
/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_set_rate_flags(enc: *mut GGSCMetalEncoder, flags: u32) {
    #[cfg(target_os = "macos")]
    {
        if !enc.is_null() {
            // SAFETY: caller guarantees exclusive access.
            unsafe { (*enc).inner.set_rate_flags(flags) };
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (enc, flags);
    }
}

/// Sets the maximum number of non-exact `32x32` superblocks (`0` = wake all) to wake per
/// lossless (`q == 1`) inter frame during progressive in-stream settle (`INV-7`).
///
/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_set_lossless_wake_budget(
    enc: *mut GGSCMetalEncoder,
    max_wake_sbs: u32,
) {
    #[cfg(target_os = "macos")]
    {
        if !enc.is_null() {
            // SAFETY: caller guarantees exclusive access.
            unsafe { (*enc).inner.set_lossless_wake_budget(max_wake_sbs) };
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (enc, max_wake_sbs);
    }
}

/// Limits the next refine pass to `max_wake_sbs` `32x32` superblocks (`0` = wake all), as one step
/// of a sweep that may share its frame with real changes (`GGSC_REFINE_SWEEP_OPEN`); `restart`
/// begins a new sweep.
///
/// # Safety
/// `enc` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_set_refine_wake_budget(
    enc: *mut GGSCMetalEncoder,
    max_wake_sbs: u32,
    restart: c_int,
) {
    #[cfg(target_os = "macos")]
    {
        if !enc.is_null() {
            // SAFETY: caller guarantees exclusive access.
            unsafe {
                (*enc)
                    .inner
                    .set_refine_wake_budget(max_wake_sbs, restart != 0)
            };
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (enc, max_wake_sbs, restart);
    }
}

/// Encodes an 8-bit strided `BGRA8` frame (`src_row_bytes >= width * 4`) on the Metal GPU.
/// On success, returns `1` and sets `*out_ptr` / `*out_len` to the session's reusable bitstream
/// buffer (valid until the next call on `enc`). Returns `0` on error.
///
/// # Safety
/// `enc` must be valid for exclusive access; `bgra` readable for `bgra_len` bytes; `out_ptr` and
/// `out_len` non-null writable pointers; `out_info` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_encode_bgra(
    enc: *mut GGSCMetalEncoder,
    bgra: *const u8,
    bgra_len: usize,
    src_row_bytes: usize,
    width: u32,
    height: u32,
    force_key: c_int,
    out_ptr: *mut *const u8,
    out_len: *mut usize,
    out_info: *mut GGSCEncodeInfo,
) -> c_int {
    #[cfg(target_os = "macos")]
    {
        if enc.is_null()
            || bgra.is_null()
            || out_ptr.is_null()
            || out_len.is_null()
            || bgra_len == 0
            || width == 0
            || height == 0
        {
            return 0;
        }
        // SAFETY: caller guarantees valid disjoint buffers and exclusive encoder access.
        let session = unsafe { &mut (*enc).inner };
        let src = unsafe { slice::from_raw_parts(bgra, bgra_len) };
        let res = catch_unwind(AssertUnwindSafe(|| {
            session
                .encode_bgra_strided_borrow(
                    src,
                    src_row_bytes,
                    width as usize,
                    height as usize,
                    force_key != 0,
                )
                .map(|(bytes, info)| (bytes.as_ptr(), bytes.len(), info))
        }));
        let Ok(Ok((ptr_out, len_out, info))) = res else {
            return 0;
        };
        // SAFETY: caller guarantees `out_ptr`, `out_len`, and optional `out_info` are writable.
        unsafe {
            *out_ptr = ptr_out;
            *out_len = len_out;
            if !out_info.is_null() {
                *out_info = GGSCEncodeInfo {
                    is_key: u8::from(info.is_key),
                    q_used: info.q_used,
                    refine_state: u16::from(info.refine_sweep_open)
                        | u16::from(info.refine_ran) << 1,
                    sb_changed: info.sb_changed,
                    sb_total: info.sb_total,
                    sb_non_exact: info.sb_non_exact,
                    gpu_exec_s: info.timing.gpu_exec_s,
                    total_s: info.timing.total_s,
                };
            }
        }
        1
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            enc,
            bgra,
            bgra_len,
            src_row_bytes,
            width,
            height,
            force_key,
            out_ptr,
            out_len,
            out_info,
        );
        0
    }
}

/// Wraps a caller-owned page-aligned, page-multiple `BGRA8` allocation (such as `GSCRegionEncoder`'s
/// 3-slot input ring) in a persistent zero-copy `GGSCExternalBuffer` (`newBufferWithBytesNoCopy:`).
/// Free with `ggsc_external_buffer_free` before freeing `[base_ptr, base_ptr + byte_len)`.
///
/// # Safety
/// `enc` must be valid for shared access; `[base_ptr, base_ptr + byte_len)` must remain mapped
/// and unmoved until `ggsc_external_buffer_free` destroys the returned handle and any in-flight
/// `ggsc_metal_encoder_prepare_frame` call using it has returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_create_external_buffer(
    enc: *const GGSCMetalEncoder,
    base_ptr: *mut u8,
    byte_len: usize,
) -> *mut GGSCExternalBuffer {
    #[cfg(target_os = "macos")]
    {
        if enc.is_null() || base_ptr.is_null() || byte_len == 0 {
            return ptr::null_mut();
        }
        let session = unsafe { &(*enc).inner };
        let res = catch_unwind(AssertUnwindSafe(|| unsafe {
            session
                .wrap_external_bgra(base_ptr, byte_len)
                .map(|inner| GGSCExternalBuffer { inner })
        }));
        match res {
            Ok(Some(ext)) => Box::into_raw(Box::new(ext)),
            _ => ptr::null_mut(),
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (enc, base_ptr, byte_len);
        ptr::null_mut()
    }
}

/// Stage 1 of 2-slot pipelined `GSC4` encoding: runs GPU CB1 (+ CB2), CPU strip tokenization,
/// probability-table header emission (into `rans_slot < 2`), `PatchCache`, and DPB updates.
/// Once this returns `1`, `src_ext` / `fallback_bgra` is no longer referenced and `rans_slot` is
/// ready for `ggsc_metal_encoder_finish_rans` on a separate serial queue concurrently with the
/// next frame's `ggsc_metal_encoder_prepare_frame`.
///
/// # Safety
/// `enc` must have exclusive Stage-1 access (`inner` not concurrently mutated); `rans_slot < 2`;
/// either `src_ext` is a valid `GGSCExternalBuffer` on `enc`'s device or `fallback_bgra` is
/// readable for `fallback_bgra_len` bytes; `out_info` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_prepare_frame(
    enc: *mut GGSCMetalEncoder,
    rans_slot: u32,
    src_ext: *const GGSCExternalBuffer,
    fallback_bgra: *const u8,
    fallback_bgra_len: usize,
    src_row_bytes: usize,
    width: u32,
    height: u32,
    force_key: c_int,
    out_info: *mut GGSCEncodeInfo,
) -> c_int {
    #[cfg(target_os = "macos")]
    {
        let slot_idx = rans_slot as usize;
        if enc.is_null()
            || slot_idx >= NUM_RANS_SLOTS
            || width == 0
            || height == 0
            || (src_ext.is_null() && (fallback_bgra.is_null() || fallback_bgra_len == 0))
        {
            return 0;
        }
        let handle = unsafe { &mut *enc };
        let session = &mut handle.inner;
        let slot_lock = &handle.rans_slots[slot_idx];
        let res = catch_unwind(AssertUnwindSafe(|| {
            if !src_ext.is_null() {
                let ext = unsafe { &(*src_ext).inner };
                session.prepare_external_buffer_into_slot(
                    ext,
                    src_row_bytes,
                    width as usize,
                    height as usize,
                    force_key != 0,
                    slot_lock,
                )
            } else {
                let src = unsafe { slice::from_raw_parts(fallback_bgra, fallback_bgra_len) };
                session.prepare_bgra_strided_into_slot(
                    src,
                    src_row_bytes,
                    width as usize,
                    height as usize,
                    force_key != 0,
                    slot_lock,
                )
            }
        }));
        let Ok(Ok(info)) = res else {
            return 0;
        };
        if !out_info.is_null() {
            unsafe {
                *out_info = GGSCEncodeInfo {
                    is_key: u8::from(info.is_key),
                    q_used: info.q_used,
                    refine_state: u16::from(info.refine_sweep_open)
                        | u16::from(info.refine_ran) << 1,
                    sb_changed: info.sb_changed,
                    sb_total: info.sb_total,
                    sb_non_exact: info.sb_non_exact,
                    gpu_exec_s: info.timing.gpu_exec_s,
                    total_s: info.timing.total_s,
                };
            }
        }
        1
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            enc,
            rans_slot,
            src_ext,
            fallback_bgra,
            fallback_bgra_len,
            src_row_bytes,
            width,
            height,
            force_key,
            out_info,
        );
        0
    }
}

/// Stage 2 of 2-slot pipelined `GSC4` encoding: finishes the 32-lane rANS payload for `rans_slot`
/// (safe to run concurrently with Stage 1 of Frame `N + 1` on the other `rans_slot`) and invokes
/// `on_bytes(ptr, len, cb_ctx)` while holding `rans_slots[rans_slot]`.
///
/// # Safety
/// `enc` must be a valid `GGSCMetalEncoder` pointer kept alive for the duration of the call;
/// `rans_slot < 2`; `on_bytes` non-null; `out_rans_s` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_finish_rans(
    enc: *const GGSCMetalEncoder,
    rans_slot: u32,
    on_bytes: GGSCBytesCallback,
    cb_ctx: *mut c_void,
    out_rans_s: *mut f64,
) -> c_int {
    #[cfg(target_os = "macos")]
    {
        let slot_idx = rans_slot as usize;
        let Some(cb) = on_bytes else {
            return 0;
        };
        if enc.is_null() || slot_idx >= NUM_RANS_SLOTS {
            return 0;
        }
        let handle = unsafe { &*enc };
        let res = catch_unwind(AssertUnwindSafe(|| -> Option<f64> {
            let mut backend = handle.rans_backend.lock().ok()?;
            let mut slot = handle.rans_slots[slot_idx].lock().ok()?;
            let dt = backend.finish_slot(&mut slot);
            let bytes = slot.bytes();
            if bytes.is_empty() {
                return None;
            }
            unsafe {
                cb(bytes.as_ptr(), bytes.len(), cb_ctx);
            }
            Some(dt)
        }));
        let Ok(Some(dt)) = res else {
            return 0;
        };
        if !out_rans_s.is_null() {
            unsafe {
                *out_rans_s = dt;
            }
        }
        1
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (enc, rans_slot, on_bytes, cb_ctx, out_rans_s);
        0
    }
}

/// Scores each `64x64` tile of `bgra` (`src_row_bytes >= width * 4`) against the encoder's latest
/// reconstructed DPB picture on the Metal GPU (`k_enc_score_tiles_64`), writing `tcols * trows`
/// `u16` perceptual scores (`0` = bit-exact RGB, `1..=65535` = linear perceptual distortion) into
/// `out_scores`. Returns `1` on success, `0` on invalid arguments or when no frame has been encoded.
///
/// # Safety
/// `enc` must be valid for exclusive access; `bgra` readable for `bgra_len` bytes; `out_scores`
/// writable for `out_scores_len` `u16` elements; `out_gpu_s` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_encoder_score_tiles_64(
    enc: *mut GGSCMetalEncoder,
    bgra: *const u8,
    bgra_len: usize,
    src_row_bytes: usize,
    out_scores: *mut u16,
    out_scores_len: usize,
    out_gpu_s: *mut f64,
) -> c_int {
    #[cfg(target_os = "macos")]
    {
        if enc.is_null()
            || bgra.is_null()
            || out_scores.is_null()
            || bgra_len == 0
            || out_scores_len == 0
        {
            return 0;
        }
        // SAFETY: caller upholds disjoint readable `bgra`, writable `out_scores`, and exclusive `enc`.
        let session = unsafe { &mut (*enc).inner };
        let src = unsafe { slice::from_raw_parts(bgra, bgra_len) };
        let dst = unsafe { slice::from_raw_parts_mut(out_scores, out_scores_len) };
        let res = catch_unwind(AssertUnwindSafe(|| {
            session.score_tiles_64_bgra(src, src_row_bytes, dst)
        }));
        let Ok(Ok(gpu_s)) = res else {
            return 0;
        };
        if !out_gpu_s.is_null() {
            // SAFETY: caller guarantees `out_gpu_s` is writable when non-null.
            unsafe {
                *out_gpu_s = gpu_s;
            }
        }
        1
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            enc,
            bgra,
            bgra_len,
            src_row_bytes,
            out_scores,
            out_scores_len,
            out_gpu_s,
        );
        0
    }
}

/// Compiles and caches the 18 `GSC4` Metal decoder compute pipelines process-wide (macOS & iPadOS).
/// Writes compile duration in seconds to `out_compile_s` when non-null. Returns `1` on success.
///
/// # Safety
/// `out_compile_s` must be null or a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_metal_decoder_warmup(out_compile_s: *mut f64) -> c_int {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let secs = match catch_unwind(warmup_decoder_pipelines) {
            Ok(Ok((_name, secs))) => secs,
            Ok(Err(_)) => return 0,
            Err(_) => {
                DECODER_WARMUP_PANICKED.store(true, Ordering::Release);
                return 0;
            }
        };
        if !out_compile_s.is_null() {
            // SAFETY: caller guarantees `out_compile_s` is writable.
            unsafe {
                *out_compile_s = secs;
            }
        }
        1
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = out_compile_s;
        0
    }
}

/// Copies the cached UTF-8 Metal compiler / pipeline error from a failed
/// `ggsc_metal_decoder_warmup` into `dst` (NUL-terminated when `dst_cap > 0`).
/// Returns the full UTF-8 byte length (excluding NUL), or `0` if warmup succeeded or has not failed.
///
/// # Safety
/// `dst` must be writable for `dst_cap` bytes when non-null and `dst_cap > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_copy_metal_decoder_warmup_error(
    dst: *mut c_char,
    dst_cap: usize,
) -> usize {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        let msg = if let Some(err) = decoder_pipelines_error() {
            err
        } else if DECODER_WARMUP_PANICKED.load(Ordering::Acquire) {
            "GSC4 Metal decoder warmup panicked"
        } else {
            return 0;
        };
        // SAFETY: forwards caller's `(dst, dst_cap)` contract.
        unsafe { copy_cstr_truncating(msg, dst, dst_cap) }
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        let _ = (dst, dst_cap);
        0
    }
}

/// Non-blocking check returning `1` once `ggsc_metal_decoder_warmup` has completed, else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn ggsc_metal_decoder_is_ready() -> c_int {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        c_int::from(decoder_pipelines_ready())
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        0
    }
}

/// Creates a region-size-capped `GSC4` decoder validated against the 8-byte `VIDEO_START` `gscC`
/// config (`INV-6`). Uses `MetalDecoderSession` when `allow_metal != 0` and an Apple7+ GPU is
/// present, otherwise falls back seamlessly to bit-exact CPU `DecoderSession`.
///
/// # Safety
/// `cfg` must be readable for `cfg_len` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_decoder_new(
    cfg: *const u8,
    cfg_len: usize,
    expected_width: u32,
    expected_height: u32,
    allow_metal: c_int,
) -> *mut GGSCDecoder {
    // SAFETY: forwards identical invariants with `external_bgra = 0`.
    unsafe {
        ggsc_decoder_new_ex(
            cfg,
            cfg_len,
            expected_width,
            expected_height,
            allow_metal,
            0,
        )
    }
}

/// Like `ggsc_decoder_new`, skipping internal `width * height * 4` `BGRA8` staging buffer
/// allocation when `external_bgra != 0` (used by `GSCRegionDecoder`'s zero-copy `IOSurface` pool).
///
/// # Safety
/// `cfg` must be non-null and readable for `cfg_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_decoder_new_ex(
    cfg: *const u8,
    cfg_len: usize,
    expected_width: u32,
    expected_height: u32,
    allow_metal: c_int,
    external_bgra: c_int,
) -> *mut GGSCDecoder {
    if cfg.is_null()
        || cfg_len != GSCC_LEN
        || expected_width == 0
        || expected_height == 0
        || expected_width > 16384
        || expected_height > 16384
    {
        return ptr::null_mut();
    }
    // SAFETY: caller guarantees `cfg` is readable for `cfg_len == GSCC_LEN` bytes.
    let cfg_bytes = unsafe { slice::from_raw_parts(cfg, cfg_len) };
    let res = catch_unwind(AssertUnwindSafe(|| -> Option<GGSCDecoder> {
        let parsed = parse_gscc(cfg_bytes).ok()?;
        let ew = expected_width as usize;
        let eh = expected_height as usize;
        let bgra_bytes = ew.checked_mul(eh)?.checked_mul(4)?;
        let alloc_own = external_bgra == 0;

        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if allow_metal != 0
            && MetalContext::has_capable_gpu()
            && let Ok(metal_dec) = MetalDecoderSession::new_capped_with_bgra(
                parsed.enable_patch_cache,
                expected_width,
                expected_height,
                alloc_own,
            )
        {
            return Some(GGSCDecoder {
                expected_w: ew,
                expected_h: eh,
                backend: DecoderBackend::Metal(Box::new(metal_dec)),
                last_error: None,
            });
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        let _ = (allow_metal, alloc_own);

        let cpu_dec =
            DecoderSession::new_capped(parsed.enable_patch_cache, expected_width, expected_height)
                .ok()?;
        Some(GGSCDecoder {
            expected_w: ew,
            expected_h: eh,
            backend: DecoderBackend::Cpu {
                session: Box::new(cpu_dec),
                bgra: if alloc_own {
                    vec![0u8; bgra_bytes]
                } else {
                    Vec::new()
                },
            },
            last_error: None,
        })
    }));
    match res {
        Ok(Some(dec)) => Box::into_raw(Box::new(dec)),
        _ => ptr::null_mut(),
    }
}

/// Frees a `GGSCDecoder` handle (releasing DPB buffers immediately).
///
/// # Safety
/// `dec` must be null or a unique pointer returned by `ggsc_decoder_new`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_decoder_free(dec: *mut GGSCDecoder) {
    if !dec.is_null() {
        // SAFETY: caller upholds unique ownership from `ggsc_decoder_new`.
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe { drop(Box::from_raw(dec)) }));
    }
}

/// Resets temporal DPB, glyph cache, and rANS priors after stream loss or decode errors.
///
/// # Safety
/// `dec` must be null or valid for exclusive access.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_decoder_reset(dec: *mut GGSCDecoder) {
    if dec.is_null() {
        return;
    }
    // SAFETY: caller guarantees exclusive access.
    let decoder = unsafe { &mut *dec };
    let _ = catch_unwind(AssertUnwindSafe(|| match &mut decoder.backend {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        DecoderBackend::Metal(m) => m.reset(),
        DecoderBackend::Cpu { session, .. } => session.reset(),
    }));
}

/// Copies why the most recent decode on `dec` failed into `dst` (UTF-8, NUL-terminated when
/// `dst_cap > 0`). Returns the full UTF-8 byte length (excluding NUL), or `0` if it succeeded.
/// `ggsc_decoder_reset` keeps it.
///
/// # Safety
/// `dec` must be null or valid with no decode running on it; `dst` must be writable for `dst_cap`
/// bytes when non-null and `dst_cap > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_copy_decoder_last_error(
    dec: *const GGSCDecoder,
    dst: *mut c_char,
    dst_cap: usize,
) -> usize {
    if dec.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees `dec` is valid for shared access.
    let decoder = unsafe { &*dec };
    match &decoder.last_error {
        // SAFETY: forwards caller's `(dst, dst_cap)` contract.
        Some(err) => unsafe { copy_cstr_truncating(err, dst, dst_cap) },
        None => 0,
    }
}

/// Returns `1` if `dec` is backed by `MetalDecoderSession`, `0` if backed by CPU `DecoderSession`.
///
/// # Safety
/// `dec` must be null or a valid pointer to `GGSCDecoder`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_decoder_is_metal(dec: *const GGSCDecoder) -> c_int {
    if dec.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees `dec` is valid for shared access.
    match unsafe { &(*dec).backend } {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        DecoderBackend::Metal(_) => 1,
        DecoderBackend::Cpu { .. } => 0,
    }
}

/// Decodes one `GSC4` frame into the decoder's persistent unified-memory `BGRA8` buffer (`INV-7`),
/// returning `1` on success and setting `*out_bgra_ptr`, `*out_bgra_len`, and `*out_row_bytes`
/// (valid until the next call on `dec`). Returns `0` on any validation or decode error (`INV-6`).
///
/// # Safety
/// `dec` must be valid for exclusive access; `data` readable for `data_len` bytes; output pointers
/// (`out_bgra_ptr`, `out_bgra_len`, `out_row_bytes`) non-null writable; `out_info` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_decoder_decode_bgra(
    dec: *mut GGSCDecoder,
    data: *const u8,
    data_len: usize,
    out_bgra_ptr: *mut *const u8,
    out_bgra_len: *mut usize,
    out_row_bytes: *mut usize,
    out_info: *mut GGSCDecodeInfo,
) -> c_int {
    if dec.is_null()
        || data.is_null()
        || out_bgra_ptr.is_null()
        || out_bgra_len.is_null()
        || out_row_bytes.is_null()
        || data_len == 0
    {
        return 0;
    }
    // SAFETY: caller guarantees exclusive access and valid input slice.
    let decoder = unsafe { &mut *dec };
    let input = unsafe { slice::from_raw_parts(data, data_len) };
    let row_bytes = decoder.expected_w * 4;

    let res = decoder.decode_noting_error(
        |decoder| -> Result<(*const u8, usize, GGSCDecodeInfo), String> {
            match &mut decoder.backend {
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                DecoderBackend::Metal(m) => {
                    let (slice, is_key, timing) = m.decode_frame_bgra_with_info(input)?;
                    Ok((
                        slice.as_ptr(),
                        slice.len(),
                        GGSCDecodeInfo {
                            is_key: u8::from(is_key),
                            used_metal: 1,
                            _pad: 0,
                            _pad2: 0,
                            cpu_parse_s: timing.cpu_parse_s,
                            gpu_exec_s: timing.gpu_exec_s,
                            total_s: timing.total_s,
                        },
                    ))
                }
                DecoderBackend::Cpu { session, bgra } => {
                    let needed = row_bytes
                        .checked_mul(decoder.expected_h)
                        .ok_or("bgra buffer size overflow")?;
                    if bgra.len() < needed {
                        bgra.resize(needed, 0);
                    }
                    let t0 = Instant::now();
                    let is_key = session.decode_frame_bgra_strided(input, bgra, row_bytes)?;
                    let dt = t0.elapsed().as_secs_f64();
                    Ok((
                        bgra.as_ptr(),
                        bgra.len(),
                        GGSCDecodeInfo {
                            is_key: u8::from(is_key),
                            used_metal: 0,
                            _pad: 0,
                            _pad2: 0,
                            cpu_parse_s: dt,
                            gpu_exec_s: 0.0,
                            total_s: dt,
                        },
                    ))
                }
            }
        },
    );

    let Some((ptr_out, len_out, info)) = res else {
        return 0;
    };
    // SAFETY: caller guarantees writable output pointers.
    unsafe {
        *out_bgra_ptr = ptr_out;
        *out_bgra_len = len_out;
        *out_row_bytes = row_bytes;
        if !out_info.is_null() {
            *out_info = info;
        }
    }
    1
}

/// Decodes one `GSC4` frame directly into a caller-provided strided `BGRA8` buffer
/// (`dst_row_bytes >= expected_width * 4`). Returns `1` on success, `0` on error (`INV-6`).
///
/// # Safety
/// `dec` must be valid for exclusive access; `data` readable for `data_len` bytes; `dst` writable
/// for `dst_len` bytes and disjoint from `data`; `out_info` null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_decoder_decode_into_bgra(
    dec: *mut GGSCDecoder,
    data: *const u8,
    data_len: usize,
    dst: *mut u8,
    dst_len: usize,
    dst_row_bytes: usize,
    out_info: *mut GGSCDecodeInfo,
) -> c_int {
    if dec.is_null() || data.is_null() || dst.is_null() || data_len == 0 || dst_len == 0 {
        return 0;
    }
    // SAFETY: caller guarantees valid disjoint buffers and exclusive decoder access.
    let decoder = unsafe { &mut *dec };
    let input = unsafe { slice::from_raw_parts(data, data_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst, dst_len) };

    let res = decoder.decode_noting_error(|decoder| -> Result<GGSCDecodeInfo, String> {
        match &mut decoder.backend {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            DecoderBackend::Metal(m) => {
                let (is_key, timing) =
                    m.decode_frame_into_bgra_strided(input, output, dst_row_bytes)?;
                Ok(GGSCDecodeInfo {
                    is_key: u8::from(is_key),
                    used_metal: 1,
                    _pad: 0,
                    _pad2: 0,
                    cpu_parse_s: timing.cpu_parse_s,
                    gpu_exec_s: timing.gpu_exec_s,
                    total_s: timing.total_s,
                })
            }
            DecoderBackend::Cpu { session, .. } => {
                let t0 = Instant::now();
                let is_key = session.decode_frame_bgra_strided(input, output, dst_row_bytes)?;
                let dt = t0.elapsed().as_secs_f64();
                Ok(GGSCDecodeInfo {
                    is_key: u8::from(is_key),
                    used_metal: 0,
                    _pad: 0,
                    _pad2: 0,
                    cpu_parse_s: dt,
                    gpu_exec_s: 0.0,
                    total_s: dt,
                })
            }
        }
    });

    let Some(info) = res else {
        return 0;
    };
    if !out_info.is_null() {
        // SAFETY: caller guarantees `out_info` is writable.
        unsafe {
            *out_info = info;
        }
    }
    1
}

/// Wraps a caller-owned page-aligned, page-multiple `BGRA8` allocation (such as an `IOSurface`)
/// in a persistent zero-copy `GGSCExternalBuffer` (`MTLBuffer` via `newBufferWithBytesNoCopy:`).
/// Returns null if `dec` is not backed by Metal or if Metal declines zero-copy wrapping.
///
/// # Safety
/// `dec` must be valid for shared access; `[base_ptr, base_ptr + byte_len)` must remain mapped
/// and unmoved until `ggsc_external_buffer_free` destroys the returned handle and any in-flight
/// `ggsc_decoder_decode_into_external_buffer` call on it has returned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_decoder_create_external_buffer(
    dec: *const GGSCDecoder,
    base_ptr: *mut u8,
    byte_len: usize,
) -> *mut GGSCExternalBuffer {
    if dec.is_null() || base_ptr.is_null() || byte_len == 0 {
        return ptr::null_mut();
    }
    // SAFETY: caller guarantees `dec` is valid for shared access.
    let decoder = unsafe { &*dec };
    let res = catch_unwind(AssertUnwindSafe(|| -> Option<GGSCExternalBuffer> {
        match &decoder.backend {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            DecoderBackend::Metal(m) => {
                // SAFETY: caller upholds `[base_ptr, base_ptr + byte_len)` lifetime.
                let buf = unsafe { m.wrap_external_bgra(base_ptr, byte_len) }?;
                Some(GGSCExternalBuffer { inner: buf })
            }
            DecoderBackend::Cpu { .. } => None,
        }
    }));
    match res {
        Ok(Some(ext)) => Box::into_raw(Box::new(ext)),
        _ => ptr::null_mut(),
    }
}

/// Frees a `GGSCExternalBuffer` handle returned by `ggsc_decoder_create_external_buffer`.
///
/// # Safety
/// `buf` must be null or a unique pointer returned by `ggsc_decoder_create_external_buffer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_external_buffer_free(buf: *mut GGSCExternalBuffer) {
    if !buf.is_null() {
        // SAFETY: caller upholds unique ownership.
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe { drop(Box::from_raw(buf)) }));
    }
}

/// Decodes one `GSC4` frame directly into a persistent `GGSCExternalBuffer` (`dst_row_bytes >=
/// expected_width * 4`) with zero per-frame allocations (`INV-7`) and zero CPU pixel copies.
/// Returns `1` on success, `0` on error (`INV-6`).
///
/// # Safety
/// `dec` must be valid for exclusive access; `data` readable for `data_len` bytes; `dst_buf`
/// valid for shared access and backed by writable memory disjoint from `data`; `out_info` null
/// or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ggsc_decoder_decode_into_external_buffer(
    dec: *mut GGSCDecoder,
    data: *const u8,
    data_len: usize,
    dst_buf: *const GGSCExternalBuffer,
    dst_row_bytes: usize,
    out_info: *mut GGSCDecodeInfo,
) -> c_int {
    if dec.is_null() || data.is_null() || dst_buf.is_null() || data_len == 0 {
        return 0;
    }
    // SAFETY: caller guarantees valid pointers and exclusive decoder access.
    let decoder = unsafe { &mut *dec };
    let input = unsafe { slice::from_raw_parts(data, data_len) };
    let ext = unsafe { &*dst_buf };

    let res = decoder.decode_noting_error(|decoder| -> Result<GGSCDecodeInfo, String> {
        match &mut decoder.backend {
            #[cfg(any(target_os = "macos", target_os = "ios"))]
            DecoderBackend::Metal(m) => {
                let (is_key, timing) =
                    m.decode_frame_into_metal_buffer(input, &ext.inner, dst_row_bytes)?;
                Ok(GGSCDecodeInfo {
                    is_key: u8::from(is_key),
                    used_metal: 1,
                    _pad: 0,
                    _pad2: 0,
                    cpu_parse_s: timing.cpu_parse_s,
                    gpu_exec_s: timing.gpu_exec_s,
                    total_s: timing.total_s,
                })
            }
            DecoderBackend::Cpu { .. } => {
                Err("external buffer needs the Metal decoder".to_string())
            }
        }
    });

    let Some(info) = res else {
        return 0;
    };
    if !out_info.is_null() {
        // SAFETY: caller guarantees `out_info` is writable.
        unsafe {
            *out_info = info;
        }
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{EncoderConfig, EncoderSession};

    #[test]
    fn capi_config_and_decoder_roundtrip_plus_hostile_inputs() {
        unsafe {
            let mut cfg = [0u8; 8];
            assert_eq!(ggsc_encode_config(1, cfg.as_mut_ptr(), cfg.len()), 8);
            let mut pc = 0;
            assert_eq!(ggsc_validate_config(cfg.as_ptr(), cfg.len(), &mut pc), 1);
            assert_eq!(pc, 1);

            // Bad config rejected
            let mut bad_cfg = cfg;
            bad_cfg[4] = 99;
            assert_eq!(
                ggsc_validate_config(bad_cfg.as_ptr(), bad_cfg.len(), ptr::null_mut()),
                0
            );
            assert!(
                ggsc_decoder_new(bad_cfg.as_ptr(), bad_cfg.len(), 64, 64, 1).is_null(),
                "hostile gscC must return null"
            );

            // Encode 2 synthetic frames via CPU EncoderSession and test CPU C-ABI decoder
            let (w, h) = (96usize, 64usize);
            let mut bgra0 = vec![255u8; w * h * 4];
            let mut bgra1 = vec![255u8; w * h * 4];
            for i in 0..(w * h) {
                bgra0[i * 4] = (i & 255) as u8;
                bgra0[i * 4 + 1] = ((i * 3) & 255) as u8;
                bgra0[i * 4 + 2] = ((i * 7) & 255) as u8;
                bgra1[i * 4] = ((i + 11) & 255) as u8;
                bgra1[i * 4 + 1] = ((i * 3 + 5) & 255) as u8;
                bgra1[i * 4 + 2] = ((i * 7) & 255) as u8;
            }
            let mut cpu_enc = EncoderSession::new(EncoderConfig {
                q: 24,
                threads: 1,
                ..Default::default()
            });
            let f0 = cpu_enc.encode_bgra(&bgra0, w, h, true);
            let f1 = cpu_enc.encode_bgra(&bgra1, w, h, false);

            let dec_cpu = ggsc_decoder_new(cfg.as_ptr(), cfg.len(), w as u32, h as u32, 0);
            assert!(!dec_cpu.is_null());
            assert_eq!(ggsc_decoder_is_metal(dec_cpu), 0);

            // Inter before key fails cleanly
            let mut out_p: *const u8 = ptr::null();
            let mut out_l = 0usize;
            let mut out_rb = 0usize;
            let mut dinfo = GGSCDecodeInfo::default();
            assert_eq!(
                ggsc_decoder_decode_bgra(
                    dec_cpu,
                    f1.bytes.as_ptr(),
                    f1.bytes.len(),
                    &mut out_p,
                    &mut out_l,
                    &mut out_rb,
                    &mut dinfo,
                ),
                0
            );

            // 16384x16384 dimension bomb fails cleanly
            let mut bomb = f0.bytes.clone();
            bomb[4..6].copy_from_slice(&16384u16.to_le_bytes());
            bomb[6..8].copy_from_slice(&16384u16.to_le_bytes());
            assert_eq!(
                ggsc_decoder_decode_bgra(
                    dec_cpu,
                    bomb.as_ptr(),
                    bomb.len(),
                    &mut out_p,
                    &mut out_l,
                    &mut out_rb,
                    &mut dinfo,
                ),
                0
            );

            // Valid key + inter decode bit-exact
            assert_eq!(
                ggsc_decoder_decode_bgra(
                    dec_cpu,
                    f0.bytes.as_ptr(),
                    f0.bytes.len(),
                    &mut out_p,
                    &mut out_l,
                    &mut out_rb,
                    &mut dinfo,
                ),
                1
            );
            assert_eq!(dinfo.is_key, 1);
            assert_eq!(out_rb, w * 4);
            assert_eq!(slice::from_raw_parts(out_p, out_l), &f0.recon.to_bgra()[..]);

            assert_eq!(
                ggsc_decoder_decode_bgra(
                    dec_cpu,
                    f1.bytes.as_ptr(),
                    f1.bytes.len(),
                    &mut out_p,
                    &mut out_l,
                    &mut out_rb,
                    &mut dinfo,
                ),
                1
            );
            assert_eq!(dinfo.is_key, 0);
            assert_eq!(slice::from_raw_parts(out_p, out_l), &f1.recon.to_bgra()[..]);

            // A failure leaves its reason, which a reset keeps and a success clears.
            let mut why = [0 as c_char; 64];
            assert_eq!(
                ggsc_copy_decoder_last_error(dec_cpu, why.as_mut_ptr(), why.len()),
                0
            );
            ggsc_decoder_reset(dec_cpu);
            assert_eq!(
                ggsc_decoder_decode_bgra(
                    dec_cpu,
                    f1.bytes.as_ptr(),
                    f1.bytes.len(),
                    &mut out_p,
                    &mut out_l,
                    &mut out_rb,
                    &mut dinfo,
                ),
                0
            );
            ggsc_decoder_reset(dec_cpu);
            let want = "inter frame without key frame";
            assert_eq!(
                ggsc_copy_decoder_last_error(dec_cpu, why.as_mut_ptr(), why.len()),
                want.len()
            );
            assert_eq!(
                slice::from_raw_parts(why.as_ptr().cast::<u8>(), want.len()),
                want.as_bytes()
            );
            assert_eq!(
                ggsc_copy_decoder_last_error(ptr::null(), why.as_mut_ptr(), why.len()),
                0
            );

            // If Metal GPU is available (unsandboxed M4 Pro), also test Metal encoder + Metal decoder C ABI!
            let mut err_buf = [0x7f as c_char; 16];
            assert_eq!(ggsc_copy_metal_encoder_warmup_error(ptr::null_mut(), 0), 0);
            assert_eq!(copy_cstr_truncating("abcdef", ptr::null_mut(), 0), 6);
            assert_eq!(
                copy_cstr_truncating("abcdef", err_buf.as_mut_ptr(), 4),
                6,
                "returns full length while truncating + NUL-terminating dst"
            );
            assert_eq!(
                slice::from_raw_parts(err_buf.as_ptr().cast::<u8>(), 4),
                b"abc\0"
            );
            if ggsc_has_capable_gpu() != 0 {
                let mut name_buf = [0 as c_char; 128];
                assert!(ggsc_copy_gpu_device_name(name_buf.as_mut_ptr(), name_buf.len()) > 0);
                assert!(ggsc_metal_recommended_max_working_set_size() > 0);
                assert_eq!(ggsc_metal_encoder_warmup(ptr::null_mut()), 1);
                assert_eq!(
                    ggsc_copy_metal_encoder_warmup_error(err_buf.as_mut_ptr(), err_buf.len()),
                    0
                );
                assert_eq!(ggsc_metal_encoder_is_ready(), 1);
                assert_eq!(ggsc_metal_decoder_warmup(ptr::null_mut()), 1);

                let menc = ggsc_metal_encoder_new(24, 1, w as u32, h as u32);
                assert!(!menc.is_null());
                let mdec = ggsc_decoder_new(cfg.as_ptr(), cfg.len(), w as u32, h as u32, 1);
                assert!(!mdec.is_null());
                assert_eq!(ggsc_decoder_is_metal(mdec), 1);

                let mut ep: *const u8 = ptr::null();
                let mut el = 0usize;
                let mut einfo = GGSCEncodeInfo::default();
                assert_eq!(
                    ggsc_metal_encoder_encode_bgra(
                        menc,
                        bgra0.as_ptr(),
                        bgra0.len(),
                        w * 4,
                        w as u32,
                        h as u32,
                        1,
                        &mut ep,
                        &mut el,
                        &mut einfo,
                    ),
                    1
                );
                assert_eq!(einfo.is_key, 1);
                let key_pkt = slice::from_raw_parts(ep, el).to_vec();

                ggsc_metal_encoder_set_q(menc, 30);
                assert_eq!(
                    ggsc_metal_encoder_encode_bgra(
                        menc,
                        bgra1.as_ptr(),
                        bgra1.len(),
                        w * 4,
                        w as u32,
                        h as u32,
                        0,
                        &mut ep,
                        &mut el,
                        &mut einfo,
                    ),
                    1
                );
                assert_eq!(einfo.is_key, 0);
                assert_eq!(einfo.q_used, 30);
                let inter_pkt = slice::from_raw_parts(ep, el).to_vec();

                ggsc_decoder_reset(dec_cpu);
                for pkt in [&key_pkt, &inter_pkt] {
                    let mut mp: *const u8 = ptr::null();
                    let mut ml = 0usize;
                    let mut mrb = 0usize;
                    assert_eq!(
                        ggsc_decoder_decode_bgra(
                            mdec,
                            pkt.as_ptr(),
                            pkt.len(),
                            &mut mp,
                            &mut ml,
                            &mut mrb,
                            ptr::null_mut(),
                        ),
                        1
                    );
                    assert_eq!(
                        ggsc_decoder_decode_bgra(
                            dec_cpu,
                            pkt.as_ptr(),
                            pkt.len(),
                            &mut out_p,
                            &mut out_l,
                            &mut out_rb,
                            ptr::null_mut(),
                        ),
                        1
                    );
                    assert_eq!(
                        slice::from_raw_parts(mp, ml),
                        slice::from_raw_parts(out_p, out_l)
                    );
                }

                // Also test persistent zero-copy external buffer wrapping + strided decode!
                let page = 16_384usize;
                let strided_rb = (w * 4 + 63) & !63;
                let min_strided = strided_rb * h;
                let alloc_len = min_strided.div_ceil(page) * page;
                let mut raw_backing = vec![0u8; alloc_len + page];
                let base_addr = (raw_backing.as_mut_ptr() as usize).div_ceil(page) * page;
                let aligned_ptr = base_addr as *mut u8;
                assert!(
                    ggsc_decoder_create_external_buffer(dec_cpu, aligned_ptr, alloc_len).is_null(),
                    "CPU backend returns null external Metal buffer"
                );
                let ext = ggsc_decoder_create_external_buffer(mdec, aligned_ptr, alloc_len);
                assert!(
                    !ext.is_null(),
                    "page-aligned buffer wraps zero-copy on Metal"
                );
                ggsc_decoder_reset(mdec);
                ggsc_decoder_reset(dec_cpu);
                for (fi, pkt) in [&key_pkt, &inter_pkt].iter().enumerate() {
                    let mut ext_info = GGSCDecodeInfo::default();
                    assert_eq!(
                        ggsc_decoder_decode_into_external_buffer(
                            mdec,
                            pkt.as_ptr(),
                            pkt.len(),
                            ext,
                            strided_rb,
                            &mut ext_info,
                        ),
                        1
                    );
                    assert_eq!(ext_info.used_metal, 1);
                    assert_eq!(ext_info.is_key, u8::from(fi == 0));
                    assert_eq!(
                        ggsc_decoder_decode_bgra(
                            dec_cpu,
                            pkt.as_ptr(),
                            pkt.len(),
                            &mut out_p,
                            &mut out_l,
                            &mut out_rb,
                            ptr::null_mut(),
                        ),
                        1
                    );
                    let cpu_bytes = slice::from_raw_parts(out_p, out_l);
                    let ext_bytes = slice::from_raw_parts(aligned_ptr as *const u8, min_strided);
                    for row in 0..h {
                        assert_eq!(
                            &ext_bytes[row * strided_rb..row * strided_rb + w * 4],
                            &cpu_bytes[row * w * 4..(row + 1) * w * 4]
                        );
                    }
                }
                ggsc_external_buffer_free(ext);

                // Exercise thin-link rate flags (`q = 60`, compact sync + 4:2:0/LF chroma clamp) over C ABI.
                ggsc_metal_encoder_set_q(menc, 60);
                ggsc_metal_encoder_set_rate_flags(menc, 0x0F);
                assert_eq!(
                    ggsc_metal_encoder_encode_bgra(
                        menc,
                        bgra1.as_ptr(),
                        bgra1.len(),
                        w * 4,
                        w as u32,
                        h as u32,
                        1,
                        &mut ep,
                        &mut el,
                        &mut einfo,
                    ),
                    1
                );
                assert_eq!(einfo.is_key, 1);
                assert_eq!(einfo.q_used, 60);
                let compact_pkt = slice::from_raw_parts(ep, el).to_vec();
                let mut mp: *const u8 = ptr::null();
                let mut ml = 0usize;
                let mut mrb = 0usize;
                assert_eq!(
                    ggsc_decoder_decode_bgra(
                        mdec,
                        compact_pkt.as_ptr(),
                        compact_pkt.len(),
                        &mut mp,
                        &mut ml,
                        &mut mrb,
                        ptr::null_mut(),
                    ),
                    1
                );
                assert_eq!(
                    ggsc_decoder_decode_bgra(
                        dec_cpu,
                        compact_pkt.as_ptr(),
                        compact_pkt.len(),
                        &mut out_p,
                        &mut out_l,
                        &mut out_rb,
                        ptr::null_mut(),
                    ),
                    1
                );
                assert_eq!(
                    slice::from_raw_parts(mp, ml),
                    slice::from_raw_parts(out_p, out_l)
                );

                // Verify `ggsc_metal_decoder_is_ready`, error query, and bit-exact `ggsc_metal_encoder_reset`.
                assert_eq!(ggsc_metal_decoder_is_ready(), 1);
                assert_eq!(ggsc_copy_metal_decoder_warmup_error(ptr::null_mut(), 0), 0);

                ggsc_metal_encoder_reset(menc, 24, 1);
                // Even with `force_key = 0`, a reset encoder has an empty DPB and must emit a
                // keyframe + clear prior `q = 60` / `rate_flags = 0x0F`, matching `key_pkt` byte-for-byte.
                assert_eq!(
                    ggsc_metal_encoder_encode_bgra(
                        menc,
                        bgra0.as_ptr(),
                        bgra0.len(),
                        w * 4,
                        w as u32,
                        h as u32,
                        0,
                        &mut ep,
                        &mut el,
                        &mut einfo,
                    ),
                    1
                );
                assert_eq!(einfo.is_key, 1);
                assert_eq!(einfo.q_used, 24);
                assert_eq!(slice::from_raw_parts(ep, el), key_pkt.as_slice());

                ggsc_metal_encoder_set_q(menc, 30);
                assert_eq!(
                    ggsc_metal_encoder_encode_bgra(
                        menc,
                        bgra1.as_ptr(),
                        bgra1.len(),
                        w * 4,
                        w as u32,
                        h as u32,
                        0,
                        &mut ep,
                        &mut el,
                        &mut einfo,
                    ),
                    1
                );
                assert_eq!(einfo.is_key, 0);
                assert_eq!(einfo.q_used, 30);
                assert_eq!(slice::from_raw_parts(ep, el), inter_pkt.as_slice());

                // Verify lazy `bgra_in` (4 KiB stub) + pre-wired `GGSCExternalBuffer` + 2-slot
                // pipelined `prepare_frame` / `finish_rans` byte-for-byte parity!
                let menc_pipe = ggsc_metal_encoder_new(24, 1, w as u32, h as u32);
                assert!(!menc_pipe.is_null());
                #[cfg(target_os = "macos")]
                assert_eq!(
                    (*menc_pipe).inner.bgra_in_len(),
                    4096,
                    "bgra_in must remain lazy (4 KiB) when using pre-wired external buffers"
                );
                let in_bytes = w * h * 4;
                let in_alloc = in_bytes.div_ceil(page) * page;
                let mut ring0_raw = vec![0u8; in_alloc + page];
                let mut ring1_raw = vec![0u8; in_alloc + page];
                let ring0_ptr =
                    ((ring0_raw.as_mut_ptr() as usize).div_ceil(page) * page) as *mut u8;
                let ring1_ptr =
                    ((ring1_raw.as_mut_ptr() as usize).div_ceil(page) * page) as *mut u8;
                slice::from_raw_parts_mut(ring0_ptr, in_bytes).copy_from_slice(&bgra0);
                slice::from_raw_parts_mut(ring1_ptr, in_bytes).copy_from_slice(&bgra1);
                let ext0 =
                    ggsc_metal_encoder_create_external_buffer(menc_pipe, ring0_ptr, in_alloc);
                let ext1 =
                    ggsc_metal_encoder_create_external_buffer(menc_pipe, ring1_ptr, in_alloc);
                assert!(!ext0.is_null() && !ext1.is_null());

                unsafe extern "C" fn copy_vec_cb(ptr: *const u8, len: usize, ctx: *mut c_void) {
                    let dst = unsafe { &mut *(ctx as *mut Vec<u8>) };
                    dst.clear();
                    dst.extend_from_slice(unsafe { slice::from_raw_parts(ptr, len) });
                }

                // Prepare slot 0 (keyframe) AND slot 1 (inter frame) BACK-TO-BACK before running
                // `finish_rans` on slot 0, proving true 2-slot overlap & byte-for-byte determinism!
                let mut pinfo0 = GGSCEncodeInfo::default();
                let mut pinfo1 = GGSCEncodeInfo::default();
                assert_eq!(
                    ggsc_metal_encoder_prepare_frame(
                        menc_pipe,
                        0,
                        ext0,
                        ptr::null(),
                        0,
                        w * 4,
                        w as u32,
                        h as u32,
                        1,
                        &mut pinfo0,
                    ),
                    1
                );
                ggsc_metal_encoder_set_q(menc_pipe, 30);
                assert_eq!(
                    ggsc_metal_encoder_prepare_frame(
                        menc_pipe,
                        1,
                        ext1,
                        ptr::null(),
                        0,
                        w * 4,
                        w as u32,
                        h as u32,
                        0,
                        &mut pinfo1,
                    ),
                    1
                );
                #[cfg(target_os = "macos")]
                assert_eq!(
                    (*menc_pipe).inner.bgra_in_len(),
                    4096,
                    "pre-wired external buffer encode must never grow lazy bgra_in"
                );
                let mut pipe_pkt0 = Vec::new();
                let mut pipe_pkt1 = Vec::new();
                let mut rans_s0 = 0.0;
                let mut rans_s1 = 0.0;
                assert_eq!(
                    ggsc_metal_encoder_finish_rans(
                        menc_pipe,
                        0,
                        Some(copy_vec_cb),
                        (&mut pipe_pkt0 as *mut Vec<u8>).cast(),
                        &mut rans_s0,
                    ),
                    1
                );
                assert_eq!(
                    ggsc_metal_encoder_finish_rans(
                        menc_pipe,
                        1,
                        Some(copy_vec_cb),
                        (&mut pipe_pkt1 as *mut Vec<u8>).cast(),
                        &mut rans_s1,
                    ),
                    1
                );
                assert_eq!(
                    pipe_pkt0, key_pkt,
                    "2-slot pipelined keyframe must match byte-exact"
                );
                assert_eq!(
                    pipe_pkt1, inter_pkt,
                    "2-slot pipelined inter frame must match byte-exact"
                );
                assert!(pinfo1.sb_non_exact > 0);

                // Progressive lossless q = 1 settle over C ABI (`max_wake_sbs = 2`) must drain
                // `sb_non_exact` to 0 and decode bit-exact BGRA8!
                ggsc_decoder_reset(mdec);
                for init_pkt in [&pipe_pkt0, &pipe_pkt1] {
                    let mut dptr: *const u8 = ptr::null();
                    let mut dlen = 0usize;
                    let mut drow = 0usize;
                    let mut dinfo = GGSCDecodeInfo::default();
                    assert_eq!(
                        ggsc_decoder_decode_bgra(
                            mdec,
                            init_pkt.as_ptr(),
                            init_pkt.len(),
                            &mut dptr,
                            &mut dlen,
                            &mut drow,
                            &mut dinfo,
                        ),
                        1
                    );
                }
                ggsc_metal_encoder_set_q(menc_pipe, 1);
                ggsc_metal_encoder_set_lossless_wake_budget(menc_pipe, 2);
                let mut settle_pkt = Vec::new();
                let mut settle_info = GGSCEncodeInfo::default();
                let mut slot_toggle = 0u32;
                for _ in 0..16 {
                    assert_eq!(
                        ggsc_metal_encoder_prepare_frame(
                            menc_pipe,
                            slot_toggle,
                            ext1,
                            ptr::null(),
                            0,
                            w * 4,
                            w as u32,
                            h as u32,
                            0,
                            &mut settle_info,
                        ),
                        1
                    );
                    let mut rs = 0.0;
                    assert_eq!(
                        ggsc_metal_encoder_finish_rans(
                            menc_pipe,
                            slot_toggle,
                            Some(copy_vec_cb),
                            (&mut settle_pkt as *mut Vec<u8>).cast(),
                            &mut rs,
                        ),
                        1
                    );
                    let mut dptr: *const u8 = ptr::null();
                    let mut dlen = 0usize;
                    let mut drow = 0usize;
                    let mut dinfo = GGSCDecodeInfo::default();
                    assert_eq!(
                        ggsc_decoder_decode_bgra(
                            mdec,
                            settle_pkt.as_ptr(),
                            settle_pkt.len(),
                            &mut dptr,
                            &mut dlen,
                            &mut drow,
                            &mut dinfo,
                        ),
                        1
                    );
                    slot_toggle ^= 1;
                    if settle_info.sb_non_exact == 0 {
                        let decoded = slice::from_raw_parts(dptr, dlen);
                        assert_eq!(decoded, bgra1.as_slice());
                        break;
                    }
                }
                assert_eq!(settle_info.sb_non_exact, 0);

                ggsc_external_buffer_free(ext0);
                ggsc_external_buffer_free(ext1);
                ggsc_metal_encoder_free(menc_pipe);

                ggsc_decoder_free(mdec);
                ggsc_metal_encoder_free(menc);
            }

            ggsc_decoder_free(dec_cpu);
        }
    }
}
