//! C ABI exported for Swift (`Sources/GlassActWebPC/include/glassact_webp.h`).

use core::ffi::c_int;
use core::slice;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::{Decoder, Encoder, Format, probe};

/// Opaque reusable decoder handle (zero per-tile allocations in steady state).
pub struct GWebPDecoder {
    inner: Decoder,
}

/// Opaque reusable WebP encoder handle (VP8L lossless + VP8 lossy; zero per-tile allocations in steady state).
pub struct GWebPEncoder {
    inner: Encoder,
}

/// Decoded bitstream features mirrored in `glassact_webp.h`.
#[repr(C)]
pub struct GWebPFeatures {
    pub width: u32,
    pub height: u32,
    /// `1` = lossy VP8, `2` = lossless VP8L.
    pub format: u8,
    pub has_alpha: u8,
    pub has_animation: u8,
    pub _pad: u8,
}

#[unsafe(no_mangle)]
pub extern "C" fn gwebp_decoder_new() -> *mut GWebPDecoder {
    Box::into_raw(Box::new(GWebPDecoder { inner: Decoder::new() }))
}

/// # Safety
/// `dec` must be null or a pointer previously returned by `gwebp_decoder_new` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_decoder_free(dec: *mut GWebPDecoder) {
    if !dec.is_null() {
        // SAFETY: caller upholds unique ownership from `gwebp_decoder_new`.
        unsafe { drop(Box::from_raw(dec)) };
    }
}

/// Probes WebP header features. Returns 1 on success, 0 on error.
///
/// # Safety
/// `src` must be valid for `src_len` bytes and `out` must be a valid writable pointer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_probe(src: *const u8, src_len: usize, out: *mut GWebPFeatures) -> c_int {
    if src.is_null() || out.is_null() || src_len == 0 {
        return 0;
    }
    // SAFETY: caller guarantees `src` is valid for `src_len` bytes.
    let data = unsafe { slice::from_raw_parts(src, src_len) };
    let Ok(Ok(f)) = catch_unwind(AssertUnwindSafe(|| probe(data))) else {
        return 0;
    };
    let fmt = match f.format {
        Format::Lossy => 1,
        Format::Lossless => 2,
    };
    // SAFETY: caller guarantees `out` is valid for writes.
    unsafe {
        *out = GWebPFeatures {
            width: f.width,
            height: f.height,
            format: fmt,
            has_alpha: u8::from(f.has_alpha),
            has_animation: u8::from(f.has_animation),
            _pad: 0,
        };
    }
    1
}

/// Decodes a WebP image into tight BGRA using a reusable `GWebPDecoder`.
/// Returns byte count written (`width * height * 4`), or `0` on error.
///
/// # Safety
/// `dec` must be valid for exclusive access, `src` readable for `src_len` bytes,
/// and `dst` writable for `dst_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_decode_bgra(
    dec: *mut GWebPDecoder,
    src: *const u8,
    src_len: usize,
    expected_width: u32,
    expected_height: u32,
    require_lossless: c_int,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    if dec.is_null() || src.is_null() || dst.is_null() || src_len == 0 || dst_len == 0 {
        return 0;
    }
    // SAFETY: caller guarantees disjoint, valid buffers and exclusive decoder access.
    let decoder = unsafe { &mut (*dec).inner };
    let input = unsafe { slice::from_raw_parts(src, src_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
    catch_unwind(AssertUnwindSafe(|| {
        if require_lossless != 0 {
            decoder.decode_lossless_bgra(input, expected_width, expected_height, output)
        } else {
            decoder.decode_bgra(input, expected_width, expected_height, output)
        }
        .unwrap_or(0)
    }))
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn gwebp_encoder_new() -> *mut GWebPEncoder {
    Box::into_raw(Box::new(GWebPEncoder { inner: Encoder::new() }))
}

/// # Safety
/// `enc` must be null or a pointer previously returned by `gwebp_encoder_new` and not yet freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_encoder_free(enc: *mut GWebPEncoder) {
    if !enc.is_null() {
        // SAFETY: caller upholds unique ownership from `gwebp_encoder_new`.
        unsafe { drop(Box::from_raw(enc)) };
    }
}

/// Encodes tight BGRA pixels (`width * height * 4` bytes) as an RFC 9649 lossless
/// `RIFF/WEBP/VP8L` payload (`exact = 1`) using a reusable `GWebPEncoder`.
/// Returns bytes written to `dst`, or `0` on error / when output exceeds `dst_len`.
///
/// # Safety
/// `enc` must be valid for exclusive access, `bgra` readable for `bgra_len` bytes,
/// and `dst` writable for `dst_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_encode_lossless_bgra(
    enc: *mut GWebPEncoder,
    bgra: *const u8,
    bgra_len: usize,
    width: u32,
    height: u32,
    effort: c_int,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    if enc.is_null() || bgra.is_null() || dst.is_null() || bgra_len == 0 || dst_len == 0 {
        return 0;
    }
    // SAFETY: caller guarantees disjoint, valid buffers and exclusive encoder access.
    let encoder = unsafe { &mut (*enc).inner };
    let input = unsafe { slice::from_raw_parts(bgra, bgra_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
    let eff = effort.clamp(0, 9) as u8;
    catch_unwind(AssertUnwindSafe(|| {
        encoder
            .encode_lossless_bgra(input, width, height, eff, output)
            .unwrap_or(0)
    }))
    .unwrap_or(0)
}

/// Encodes strided BGRA pixels (`bytes_per_row >= width * 4`) as an RFC 9649 lossy
/// `RIFF/WEBP/VP8 ` intra keyframe at `quality` (`0.0..=100.0`) using a reusable `GWebPEncoder`.
/// Returns bytes written to `dst`, or `0` on error / when output exceeds `dst_len`.
///
/// # Safety
/// `enc` must be valid for exclusive access, `bgra` readable for `bgra_len` bytes,
/// and `dst` writable for `dst_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_encode_lossy_bgra_strided(
    enc: *mut GWebPEncoder,
    bgra: *const u8,
    bgra_len: usize,
    width: u32,
    height: u32,
    bytes_per_row: usize,
    quality: f32,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    if enc.is_null() || bgra.is_null() || dst.is_null() || bgra_len == 0 || dst_len == 0 {
        return 0;
    }
    // SAFETY: caller guarantees disjoint, valid buffers and exclusive encoder access.
    let encoder = unsafe { &mut (*enc).inner };
    let input = unsafe { slice::from_raw_parts(bgra, bgra_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
    catch_unwind(AssertUnwindSafe(|| {
        encoder
            .encode_lossy_bgra_strided(input, width, height, bytes_per_row, quality, output)
            .unwrap_or(0)
    }))
    .unwrap_or(0)
}

/// Fast single-pass I16x16 + deadzone lossy `RIFF/WEBP/VP8 ` encoder for churning 64×64
/// tiles (`#121`). Returns bytes written to `dst`, or `0` on error / when output exceeds `dst_len`.
///
/// # Safety
/// `enc` must be valid for exclusive access, `bgra` readable for `bgra_len` bytes,
/// and `dst` writable for `dst_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_encode_lossy_fast_bgra(
    enc: *mut GWebPEncoder,
    bgra: *const u8,
    bgra_len: usize,
    width: u32,
    height: u32,
    quality: f32,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    if enc.is_null() || bgra.is_null() || dst.is_null() || bgra_len == 0 || dst_len == 0 {
        return 0;
    }
    // SAFETY: caller guarantees disjoint, valid buffers and exclusive encoder access.
    let encoder = unsafe { &mut (*enc).inner };
    let input = unsafe { slice::from_raw_parts(bgra, bgra_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
    catch_unwind(AssertUnwindSafe(|| {
        encoder
            .encode_lossy_fast_bgra(input, width, height, quality, output)
            .unwrap_or(0)
    }))
    .unwrap_or(0)
}
