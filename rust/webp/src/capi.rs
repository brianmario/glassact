//! C ABI exported for Swift (`Sources/GlassActWebPC/include/glassact_webp.h`).

use core::ffi::c_int;
use core::slice;
use std::panic::{AssertUnwindSafe, catch_unwind};

use crate::{Decoder, Encoder, Format, probe, rgb10a2};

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

/// Splits tight `'l10r'` `RGB10A2` pixels into MSB8 VP8L (`exact = 1`, written to `msb_dst`)
/// and packed 6-bit LSBs (`lsb_dst`). Writes `out_lsb_mode` (`0` = const, `1` = packed6,
/// `4` = msbTop2) and `out_lsb_meta` (const value `0..63` for mode `0`, packed6 byte count
/// for mode `1`, or `0` for mode `4`). Returns MSB8 VP8L bytes written, or `0` on error.
///
/// # Safety
/// All non-null pointers must be valid for their declared lengths and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_encode_lossless_rgb10a2_msb(
    enc: *mut GWebPEncoder,
    rgb10a2: *const u8,
    rgb10a2_len: usize,
    width: u32,
    height: u32,
    effort: c_int,
    msb_dst: *mut u8,
    msb_dst_len: usize,
    lsb_dst: *mut u8,
    lsb_dst_len: usize,
    out_lsb_mode: *mut u8,
    out_lsb_meta: *mut usize,
) -> usize {
    if enc.is_null()
        || rgb10a2.is_null()
        || msb_dst.is_null()
        || lsb_dst.is_null()
        || out_lsb_mode.is_null()
        || out_lsb_meta.is_null()
        || rgb10a2_len == 0
        || msb_dst_len == 0
    {
        return 0;
    }
    // SAFETY: caller guarantees valid, disjoint buffers and exclusive encoder access.
    let encoder = unsafe { &mut (*enc).inner };
    let input = unsafe { slice::from_raw_parts(rgb10a2, rgb10a2_len) };
    let msb_out = unsafe { slice::from_raw_parts_mut(msb_dst, msb_dst_len) };
    let lsb_out = unsafe { slice::from_raw_parts_mut(lsb_dst, lsb_dst_len) };
    let eff = effort.clamp(0, 9) as u8;
    let res = catch_unwind(AssertUnwindSafe(|| {
        encoder.encode_lossless_rgb10a2_msb(input, width, height, eff, msb_out, lsb_out)
    }));
    match res {
        Ok(Ok((msb_len, kind))) => {
            let (mode, meta) = match kind {
                rgb10a2::Lsb6Kind::Const(v) => (rgb10a2::LSB_MODE_CONST, v as usize),
                rgb10a2::Lsb6Kind::Packed6(len) => (rgb10a2::LSB_MODE_PACKED6_RAW, len),
                rgb10a2::Lsb6Kind::MsbTop2 => (rgb10a2::LSB_MODE_MSB_TOP2, 0),
            };
            // SAFETY: caller guarantees valid writable output pointers.
            unsafe {
                *out_lsb_mode = mode;
                *out_lsb_meta = meta;
            }
            msb_len
        }
        _ => 0,
    }
}

/// Extracts and packs only the 6-bit LSBs from tight `'l10r'` `RGB10A2` pixels (for CPU workers
/// paired with Metal GPU MSB8 VP8L). Writes `out_lsb_mode` and `out_lsb_meta`. Returns `1` on
/// success, `0` on error.
///
/// # Safety
/// All pointers must be valid for their declared lengths and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_rgb10a2_extract_lsb6(
    rgb10a2: *const u8,
    rgb10a2_len: usize,
    pixel_count: usize,
    lsb_dst: *mut u8,
    lsb_dst_len: usize,
    out_lsb_mode: *mut u8,
    out_lsb_meta: *mut usize,
) -> c_int {
    if rgb10a2.is_null()
        || lsb_dst.is_null()
        || out_lsb_mode.is_null()
        || out_lsb_meta.is_null()
        || pixel_count == 0
    {
        return 0;
    }
    // SAFETY: caller guarantees valid disjoint buffers.
    let input = unsafe { slice::from_raw_parts(rgb10a2, rgb10a2_len) };
    let lsb_out = unsafe { slice::from_raw_parts_mut(lsb_dst, lsb_dst_len) };
    let res = catch_unwind(AssertUnwindSafe(|| {
        rgb10a2::extract_rgb10a2_lsb6(input, pixel_count, lsb_out)
    }));
    match res {
        Ok(Ok(kind)) => {
            let (mode, meta) = match kind {
                rgb10a2::Lsb6Kind::Const(v) => (rgb10a2::LSB_MODE_CONST, v as usize),
                rgb10a2::Lsb6Kind::Packed6(len) => (rgb10a2::LSB_MODE_PACKED6_RAW, len),
                rgb10a2::Lsb6Kind::MsbTop2 => (rgb10a2::LSB_MODE_MSB_TOP2, 0),
            };
            // SAFETY: caller guarantees valid writable output pointers.
            unsafe {
                *out_lsb_mode = mode;
                *out_lsb_meta = meta;
            }
            1
        }
        _ => 0,
    }
}

/// Extracts top 8 bits of R/G/B from `'l10r'` `RGB10A2` into opaque BGRA8 (`A = 0xFF`).
/// Returns bytes written (`pixel_count * 4`), or `0` on error.
///
/// # Safety
/// `rgb10a2` and `dst_bgra` must be valid for their declared lengths and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_rgb10a2_extract_msb8_bgra(
    rgb10a2: *const u8,
    rgb10a2_len: usize,
    pixel_count: usize,
    dst_bgra: *mut u8,
    dst_bgra_len: usize,
) -> usize {
    if rgb10a2.is_null() || dst_bgra.is_null() || pixel_count == 0 {
        return 0;
    }
    // SAFETY: caller guarantees valid disjoint buffers.
    let input = unsafe { slice::from_raw_parts(rgb10a2, rgb10a2_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst_bgra, dst_bgra_len) };
    catch_unwind(AssertUnwindSafe(|| {
        rgb10a2::extract_rgb10a2_msb8_bgra(input, pixel_count, output).unwrap_or(0)
    }))
    .unwrap_or(0)
}

/// Decodes a lossless VP8L MSB8 bitstream and merges it with `lsb_mode` (`0` = const,
/// `1` = packed6Raw, `4` = msbTop2) directly into tight `'l10r'` `RGB10A2` (`width * height * 4`).
/// Returns bytes written, or `0` on any error or validation failure (`INV-6`).
///
/// # Safety
/// `dec` must be valid for exclusive access; non-empty buffers must be valid and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_decode_lossless_rgb10a2(
    dec: *mut GWebPDecoder,
    msb_src: *const u8,
    msb_len: usize,
    lsb_mode: u8,
    lsb_src: *const u8,
    lsb_len: usize,
    expected_width: u32,
    expected_height: u32,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    if dec.is_null() || msb_src.is_null() || dst.is_null() || msb_len == 0 || dst_len == 0 {
        return 0;
    }
    if lsb_len > 0 && lsb_src.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees valid buffers and exclusive decoder access.
    let decoder = unsafe { &mut (*dec).inner };
    let msb = unsafe { slice::from_raw_parts(msb_src, msb_len) };
    let lsb = if lsb_len == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(lsb_src, lsb_len) }
    };
    let output = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
    catch_unwind(AssertUnwindSafe(|| {
        decoder
            .decode_lossless_rgb10a2(msb, lsb_mode, lsb, expected_width, expected_height, output)
            .unwrap_or(0)
    }))
    .unwrap_or(0)
}

/// Decodes a lossy or lossless WebP image and expands 8-bit channels to opaque `'l10r'` `RGB10A2`
/// (`(v8 << 2) | (v8 >> 6)`, `a2 = 3`). Returns bytes written (`width * height * 4`), or `0` on error.
///
/// # Safety
/// `dec` must be valid for exclusive access; `src` and `dst` must be valid and disjoint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gwebp_decode_bgra_to_rgb10a2(
    dec: *mut GWebPDecoder,
    src: *const u8,
    src_len: usize,
    expected_width: u32,
    expected_height: u32,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    if dec.is_null() || src.is_null() || dst.is_null() || src_len == 0 || dst_len == 0 {
        return 0;
    }
    // SAFETY: caller guarantees valid disjoint buffers and exclusive decoder access.
    let decoder = unsafe { &mut (*dec).inner };
    let input = unsafe { slice::from_raw_parts(src, src_len) };
    let output = unsafe { slice::from_raw_parts_mut(dst, dst_len) };
    catch_unwind(AssertUnwindSafe(|| {
        decoder
            .decode_bgra_to_rgb10a2(input, expected_width, expected_height, output)
            .unwrap_or(0)
    }))
    .unwrap_or(0)
}
