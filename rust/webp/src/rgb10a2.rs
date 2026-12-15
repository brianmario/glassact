//! 8+2 bit-split primitives between Glass Act's packed 10-bit `'l10r'` (`RGB10A2` LE:
//! `A[31:30] R[29:20] G[19:10] B[9:0]`) and standard 8-bit VP8L ARGB (`0xAA_RR_GG_BB`) +
//! 6-bit packed LSBs (`(r2 << 4) | (g2 << 2) | b2`, 4 pixels → 3 LE bytes).
//!
//! Includes baseline `aarch64` NEON and `x86_64` SSE2 SIMD kernels verified bit-exact
//! against the scalar reference across all pixel counts and bit patterns.

#![forbid(unsafe_op_in_unsafe_fn)]

use crate::{Error, Result};

/// Wire `WebPL10LSBMode` constants (must match `Sources/GlassActWire/TilePayloads.swift`).
pub const LSB_MODE_CONST: u8 = 0;
pub const LSB_MODE_PACKED6_RAW: u8 = 1;
pub const LSB_MODE_MSB_TOP2: u8 = 4;

/// Classification of a tile/rect's 6-bit LSBs produced while splitting `RGB10A2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lsb6Kind {
    /// Every pixel satisfies `c10 == (c8 << 2) | (c8 >> 6)` (0 LSB bytes needed).
    MsbTop2,
    /// Every pixel shares the same 6-bit LSB `v` (`0..64`, 1 LSB byte needed).
    Const(u8),
    /// General packed 6-bit LSB stream written to `lsb_out[..len]`.
    Packed6(usize),
}

/// Exact packed 6-bit byte length for `pixel_count` pixels.
#[inline(always)]
pub const fn packed6_byte_count(pixel_count: usize) -> usize {
    (pixel_count * 6).div_ceil(8)
}

#[inline(always)]
fn split_word_scalar(w: u32) -> (u32, u8) {
    let b8 = (w >> 2) & 0xFF;
    let g8 = (w >> 12) & 0xFF;
    let r8 = (w >> 22) & 0xFF;
    let a8 = 0xFC | (w >> 30);
    let argb = (a8 << 24) | (r8 << 16) | (g8 << 8) | b8;
    let lsb6 = (((w >> 16) & 0x30) | ((w >> 8) & 0x0C) | (w & 0x03)) as u8;
    (argb, lsb6)
}

#[inline(always)]
fn merge_word_scalar(argb: u32, lsb6: u8) -> u32 {
    let a2 = (argb & 0x0300_0000) << 6;
    let r10 = ((argb & 0x00FF_0000) << 6) | (((lsb6 as u32) & 0x30) << 16);
    let g10 = ((argb & 0x0000_FF00) << 4) | (((lsb6 as u32) & 0x0C) << 8);
    let b10 = ((argb & 0x0000_00FF) << 2) | ((lsb6 as u32) & 0x03);
    a2 | r10 | g10 | b10
}

#[inline(always)]
fn merge_msb_top2_word_scalar(argb: u32) -> u32 {
    let a2 = (argb & 0x0300_0000) << 6;
    let r10 = ((argb & 0x00FF_0000) << 6) | ((argb & 0x00C0_0000) >> 2);
    let g10 = ((argb & 0x0000_FF00) << 4) | ((argb & 0x0000_C000) >> 4);
    let b10 = ((argb & 0x0000_00FF) << 2) | ((argb & 0x0000_00C0) >> 6);
    a2 | r10 | g10 | b10
}

/// Splits tight `'l10r'` `RGB10A2` bytes into `argb_out` (`0xAARRGGBB`, `A8 = 0xFC | a2`)
/// and packed 6-bit LSBs in `lsb_packed6_out`, classifying whether the LSBs collapse to
/// `MsbTop2` (0 B) or `Const(v)` (1 B).
pub fn split_rgb10a2_to_argb_and_lsb6(
    src: &[u8],
    argb_out: &mut [u32],
    lsb_packed6_out: &mut [u8],
) -> Result<Lsb6Kind> {
    let n = argb_out.len();
    let src_bytes = n.checked_mul(4).ok_or(Error::DimensionMismatch)?;
    let p6_len = packed6_byte_count(n);
    if src.len() < src_bytes {
        return Err(Error::Truncated);
    }
    if lsb_packed6_out.len() < p6_len {
        return Err(Error::BufferTooSmall);
    }
    if n == 0 {
        return Ok(Lsb6Kind::MsbTop2);
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; slice lengths checked above.
        return Ok(unsafe { neon::split_to_argb_and_lsb6(&src[..src_bytes], argb_out, &mut lsb_packed6_out[..p6_len]) });
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64; slice lengths checked above.
        return Ok(unsafe { sse2::split_to_argb_and_lsb6(&src[..src_bytes], argb_out, &mut lsb_packed6_out[..p6_len]) });
    }
    #[allow(unreachable_code)]
    Ok(split_to_argb_and_lsb6_scalar(
        &src[..src_bytes],
        argb_out,
        &mut lsb_packed6_out[..p6_len],
    ))
}

/// Scalar reference for `split_rgb10a2_to_argb_and_lsb6`.
pub fn split_to_argb_and_lsb6_scalar(src: &[u8], argb_out: &mut [u32], lsb_packed6_out: &mut [u8]) -> Lsb6Kind {
    let n = argb_out.len();
    if n == 0 {
        return Lsb6Kind::MsbTop2;
    }
    let w0 = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    let first_lsb = split_word_scalar(w0).1;
    let mut top2_diff: u32 = 0;
    let mut const_diff: u8 = 0;

    let full_groups = n / 4;
    for g in 0..full_groups {
        let base_px = g * 4;
        let base_src = base_px * 4;
        let mut pack: u32 = 0;
        for k in 0..4 {
            let off = base_src + k * 4;
            let w = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
            top2_diff |= (w ^ (w >> 8)) & 0x0030_0C03;
            let (argb, l6) = split_word_scalar(w);
            const_diff |= l6 ^ first_lsb;
            argb_out[base_px + k] = argb;
            pack |= (l6 as u32) << (k * 6);
        }
        let po = g * 3;
        lsb_packed6_out[po] = (pack & 0xFF) as u8;
        lsb_packed6_out[po + 1] = ((pack >> 8) & 0xFF) as u8;
        lsb_packed6_out[po + 2] = ((pack >> 16) & 0xFF) as u8;
    }

    let rem = n & 3;
    if rem > 0 {
        let base_px = full_groups * 4;
        let base_src = base_px * 4;
        let mut pack: u32 = 0;
        for k in 0..rem {
            let off = base_src + k * 4;
            let w = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
            top2_diff |= (w ^ (w >> 8)) & 0x0030_0C03;
            let (argb, l6) = split_word_scalar(w);
            const_diff |= l6 ^ first_lsb;
            argb_out[base_px + k] = argb;
            pack |= (l6 as u32) << (k * 6);
        }
        let po = full_groups * 3;
        let rem_bytes = packed6_byte_count(rem);
        for b in 0..rem_bytes {
            lsb_packed6_out[po + b] = ((pack >> (b * 8)) & 0xFF) as u8;
        }
    }

    if top2_diff == 0 {
        Lsb6Kind::MsbTop2
    } else if const_diff == 0 {
        Lsb6Kind::Const(first_lsb)
    } else {
        Lsb6Kind::Packed6(packed6_byte_count(n))
    }
}

/// Extracts and packs only the 6-bit LSB stream from tight `'l10r'` `RGB10A2` pixels
/// (used on CPU workers when Metal GPU encodes the MSB8 VP8L batch).
pub fn extract_rgb10a2_lsb6(src: &[u8], pixel_count: usize, lsb_packed6_out: &mut [u8]) -> Result<Lsb6Kind> {
    let src_bytes = pixel_count.checked_mul(4).ok_or(Error::DimensionMismatch)?;
    let p6_len = packed6_byte_count(pixel_count);
    if src.len() < src_bytes {
        return Err(Error::Truncated);
    }
    if lsb_packed6_out.len() < p6_len {
        return Err(Error::BufferTooSmall);
    }
    if pixel_count == 0 {
        return Ok(Lsb6Kind::MsbTop2);
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; slice lengths checked above.
        return Ok(unsafe { neon::extract_lsb6(&src[..src_bytes], pixel_count, &mut lsb_packed6_out[..p6_len]) });
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64; slice lengths checked above.
        return Ok(unsafe { sse2::extract_lsb6(&src[..src_bytes], pixel_count, &mut lsb_packed6_out[..p6_len]) });
    }
    #[allow(unreachable_code)]
    Ok(extract_lsb6_scalar(&src[..src_bytes], pixel_count, &mut lsb_packed6_out[..p6_len]))
}

/// Scalar reference for `extract_rgb10a2_lsb6`.
pub fn extract_lsb6_scalar(src: &[u8], pixel_count: usize, lsb_packed6_out: &mut [u8]) -> Lsb6Kind {
    if pixel_count == 0 {
        return Lsb6Kind::MsbTop2;
    }
    let w0 = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    let first_lsb = split_word_scalar(w0).1;
    let mut top2_diff: u32 = 0;
    let mut const_diff: u8 = 0;

    let full_groups = pixel_count / 4;
    for g in 0..full_groups {
        let base_src = g * 16;
        let mut pack: u32 = 0;
        for k in 0..4 {
            let off = base_src + k * 4;
            let w = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
            top2_diff |= (w ^ (w >> 8)) & 0x0030_0C03;
            let l6 = (((w >> 16) & 0x30) | ((w >> 8) & 0x0C) | (w & 0x03)) as u8;
            const_diff |= l6 ^ first_lsb;
            pack |= (l6 as u32) << (k * 6);
        }
        let po = g * 3;
        lsb_packed6_out[po] = (pack & 0xFF) as u8;
        lsb_packed6_out[po + 1] = ((pack >> 8) & 0xFF) as u8;
        lsb_packed6_out[po + 2] = ((pack >> 16) & 0xFF) as u8;
    }

    let rem = pixel_count & 3;
    if rem > 0 {
        let base_src = full_groups * 16;
        let mut pack: u32 = 0;
        for k in 0..rem {
            let off = base_src + k * 4;
            let w = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
            top2_diff |= (w ^ (w >> 8)) & 0x0030_0C03;
            let l6 = (((w >> 16) & 0x30) | ((w >> 8) & 0x0C) | (w & 0x03)) as u8;
            const_diff |= l6 ^ first_lsb;
            pack |= (l6 as u32) << (k * 6);
        }
        let po = full_groups * 3;
        let rem_bytes = packed6_byte_count(rem);
        for b in 0..rem_bytes {
            lsb_packed6_out[po + b] = ((pack >> (b * 8)) & 0xFF) as u8;
        }
    }

    if top2_diff == 0 {
        Lsb6Kind::MsbTop2
    } else if const_diff == 0 {
        Lsb6Kind::Const(first_lsb)
    } else {
        Lsb6Kind::Packed6(packed6_byte_count(pixel_count))
    }
}

/// Extracts top 8 bits of R/G/B from `'l10r'` `RGB10A2` into tight opaque BGRA (`A = 0xFF`),
/// used for transient 10-bit lossy VP8 cold-start first paints.
pub fn extract_rgb10a2_msb8_bgra(src: &[u8], pixel_count: usize, dst_bgra: &mut [u8]) -> Result<usize> {
    let bytes = pixel_count.checked_mul(4).ok_or(Error::DimensionMismatch)?;
    if src.len() < bytes {
        return Err(Error::Truncated);
    }
    if dst_bgra.len() < bytes {
        return Err(Error::BufferTooSmall);
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64; slice lengths checked above.
        unsafe { neon::extract_msb8_bgra(&src[..bytes], &mut dst_bgra[..bytes]) };
        return Ok(bytes);
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64; slice lengths checked above.
        unsafe { sse2::extract_msb8_bgra(&src[..bytes], &mut dst_bgra[..bytes]) };
        return Ok(bytes);
    }
    #[allow(unreachable_code)]
    {
        extract_msb8_bgra_scalar(&src[..bytes], &mut dst_bgra[..bytes]);
        Ok(bytes)
    }
}

pub fn extract_msb8_bgra_scalar(src: &[u8], dst_bgra: &mut [u8]) {
    for (s, d) in src.as_chunks::<4>().0.iter().zip(dst_bgra.as_chunks_mut::<4>().0.iter_mut()) {
        let w = u32::from_le_bytes(*s);
        let b8 = ((w >> 2) & 0xFF) as u8;
        let g8 = ((w >> 12) & 0xFF) as u8;
        let r8 = ((w >> 22) & 0xFF) as u8;
        *d = [b8, g8, r8, 0xFF];
    }
}

/// Merges decoded VP8L ARGB pixels (`0xAA_RR_GG_BB`, `a2 = A8 & 3`) with LSB6 data into
/// tight `'l10r'` `RGB10A2` bytes. `lsb_mode` must be `LSB_MODE_CONST` (0),
/// `LSB_MODE_PACKED6_RAW` (1), or `LSB_MODE_MSB_TOP2` (4); compressed modes (2/3) are
/// decompressed to `LSB_MODE_PACKED6_RAW` by the caller first.
pub fn merge_argb_and_lsb6_to_rgb10a2(
    argb: &[u32],
    lsb_mode: u8,
    lsb_bytes: &[u8],
    dst: &mut [u8],
) -> Result<usize> {
    let n = argb.len();
    let out_bytes = n.checked_mul(4).ok_or(Error::DimensionMismatch)?;
    if dst.len() < out_bytes {
        return Err(Error::BufferTooSmall);
    }
    let out = &mut dst[..out_bytes];
    match lsb_mode {
        LSB_MODE_MSB_TOP2 => {
            if !lsb_bytes.is_empty() {
                return Err(Error::InvalidBitstream);
            }
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is baseline on aarch64.
                unsafe { neon::merge_msb_top2(argb, out) };
                return Ok(out_bytes);
            }
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: SSE2 is baseline on x86_64.
                unsafe { sse2::merge_msb_top2(argb, out) };
                return Ok(out_bytes);
            }
            #[allow(unreachable_code)]
            {
                merge_msb_top2_scalar(argb, out);
                Ok(out_bytes)
            }
        }
        LSB_MODE_CONST => {
            if lsb_bytes.len() != 1 || lsb_bytes[0] >= 64 {
                return Err(Error::InvalidBitstream);
            }
            let l6 = lsb_bytes[0];
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is baseline on aarch64.
                unsafe { neon::merge_const(argb, l6, out) };
                return Ok(out_bytes);
            }
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: SSE2 is baseline on x86_64.
                unsafe { sse2::merge_const(argb, l6, out) };
                return Ok(out_bytes);
            }
            #[allow(unreachable_code)]
            {
                merge_const_scalar(argb, l6, out);
                Ok(out_bytes)
            }
        }
        LSB_MODE_PACKED6_RAW => {
            let expected = packed6_byte_count(n);
            if lsb_bytes.len() != expected {
                return Err(Error::InvalidBitstream);
            }
            // Strict canonical padding validation (INV-6): unused high bits of the
            // final partial byte must be zero.
            let rem = n & 3;
            if rem > 0 {
                let used_bits = rem * 6;
                let last_byte = lsb_bytes[expected - 1];
                let trailing_bits = (expected * 8) - used_bits;
                if trailing_bits > 0 && (last_byte >> (8 - trailing_bits)) != 0 {
                    return Err(Error::InvalidBitstream);
                }
            }
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: NEON is baseline on aarch64; slice lengths checked above.
                unsafe { neon::merge_packed6(argb, lsb_bytes, out) };
                return Ok(out_bytes);
            }
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: SSE2 is baseline on x86_64; slice lengths checked above.
                unsafe { sse2::merge_packed6(argb, lsb_bytes, out) };
                return Ok(out_bytes);
            }
            #[allow(unreachable_code)]
            {
                merge_packed6_scalar(argb, lsb_bytes, out);
                Ok(out_bytes)
            }
        }
        _ => Err(Error::InvalidBitstream),
    }
}

pub fn merge_msb_top2_scalar(argb: &[u32], out: &mut [u8]) {
    for (&px, slot) in argb.iter().zip(out.as_chunks_mut::<4>().0.iter_mut()) {
        *slot = merge_msb_top2_word_scalar(px).to_le_bytes();
    }
}

pub fn merge_const_scalar(argb: &[u32], lsb6: u8, out: &mut [u8]) {
    for (&px, slot) in argb.iter().zip(out.as_chunks_mut::<4>().0.iter_mut()) {
        *slot = merge_word_scalar(px, lsb6).to_le_bytes();
    }
}

pub fn merge_packed6_scalar(argb: &[u32], lsb: &[u8], out: &mut [u8]) {
    let n = argb.len();
    let full_groups = n / 4;
    let out_chunks = out.as_chunks_mut::<4>().0;
    for g in 0..full_groups {
        let po = g * 3;
        let pack = (lsb[po] as u32) | ((lsb[po + 1] as u32) << 8) | ((lsb[po + 2] as u32) << 16);
        let base = g * 4;
        for k in 0..4 {
            let l6 = ((pack >> (k * 6)) & 0x3F) as u8;
            out_chunks[base + k] = merge_word_scalar(argb[base + k], l6).to_le_bytes();
        }
    }
    let rem = n & 3;
    if rem > 0 {
        let po = full_groups * 3;
        let rem_bytes = packed6_byte_count(rem);
        let mut pack: u32 = 0;
        for b in 0..rem_bytes {
            pack |= (lsb[po + b] as u32) << (b * 8);
        }
        let base = full_groups * 4;
        for k in 0..rem {
            let l6 = ((pack >> (k * 6)) & 0x3F) as u8;
            out_chunks[base + k] = merge_word_scalar(argb[base + k], l6).to_le_bytes();
        }
    }
}

/// Converts tight BGRA8 pixels in-place to opaque `'l10r'` `RGB10A2` via
/// `c10 = (c8 << 2) | (c8 >> 6)`, `a2 = 3` (for transient 10-bit lossy VP8 first paints).
pub fn expand_bgra8_to_rgb10a2_inplace(buf: &mut [u8]) {
    let pixels = buf.len() / 4;
    let bytes = pixels * 4;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is baseline on aarch64.
        unsafe { neon::expand_bgra8_inplace(&mut buf[..bytes]) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is baseline on x86_64.
        unsafe { sse2::expand_bgra8_inplace(&mut buf[..bytes]) };
        return;
    }
    #[allow(unreachable_code)]
    expand_bgra8_inplace_scalar(&mut buf[..bytes]);
}

pub fn expand_bgra8_inplace_scalar(buf: &mut [u8]) {
    for slot in buf.as_chunks_mut::<4>().0.iter_mut() {
        let argb = u32::from_le_bytes(*slot) | 0xFF00_0000;
        *slot = merge_msb_top2_word_scalar(argb).to_le_bytes();
    }
}

// ============================================================================
// aarch64 NEON kernels
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;
    use super::{Lsb6Kind, merge_word_scalar, packed6_byte_count, split_word_scalar};

    #[inline(always)]
    unsafe fn load_u32x4(ptr: *const u8) -> uint32x4_t {
        // SAFETY: caller ensures 16 readable bytes at `ptr`.
        unsafe { vreinterpretq_u32_u8(vld1q_u8(ptr)) }
    }

    #[inline(always)]
    unsafe fn store_u32x4(ptr: *mut u8, v: uint32x4_t) {
        // SAFETY: caller ensures 16 writable bytes at `ptr`.
        unsafe { vst1q_u8(ptr, vreinterpretq_u8_u32(v)) }
    }

    #[inline(always)]
    unsafe fn split_argb_vec(w: uint32x4_t) -> uint32x4_t {
        unsafe {
            let m_ff = vdupq_n_u32(0xFF);
            let m_fc = vdupq_n_u32(0xFC);
            let b8 = vandq_u32(vshrq_n_u32::<2>(w), m_ff);
            let g8 = vandq_u32(vshrq_n_u32::<12>(w), m_ff);
            let r8 = vandq_u32(vshrq_n_u32::<22>(w), m_ff);
            let a8 = vorrq_u32(vshrq_n_u32::<30>(w), m_fc);
            vorrq_u32(
                vorrq_u32(vshlq_n_u32::<24>(a8), vshlq_n_u32::<16>(r8)),
                vorrq_u32(vshlq_n_u32::<8>(g8), b8),
            )
        }
    }

    #[inline(always)]
    unsafe fn split_lsb6_vec(w: uint32x4_t) -> uint32x4_t {
        unsafe {
            let r2 = vandq_u32(vshrq_n_u32::<16>(w), vdupq_n_u32(0x30));
            let g2 = vandq_u32(vshrq_n_u32::<8>(w), vdupq_n_u32(0x0C));
            let b2 = vandq_u32(w, vdupq_n_u32(0x03));
            vorrq_u32(vorrq_u32(r2, g2), b2)
        }
    }

    pub unsafe fn split_to_argb_and_lsb6(src: &[u8], argb_out: &mut [u32], lsb_out: &mut [u8]) -> Lsb6Kind {
        let n = argb_out.len();
        let w0 = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        let first_lsb = split_word_scalar(w0).1;

        let full_groups = n / 4;
        let src_ptr = src.as_ptr();
        let argb_ptr = argb_out.as_mut_ptr();
        let lsb_ptr = lsb_out.as_mut_ptr();

        let v_first = unsafe { vdupq_n_u32(first_lsb as u32) };
        let v_top2_mask = unsafe { vdupq_n_u32(0x0030_0C03) };
        let mut v_top2_diff = unsafe { vdupq_n_u32(0) };
        let mut v_const_diff = unsafe { vdupq_n_u32(0) };

        for g in 0..full_groups {
            // SAFETY: g * 16 + 16 <= src.len(), g * 4 + 4 <= argb_out.len(), g * 3 + 3 <= lsb_out.len().
            unsafe {
                let w = load_u32x4(src_ptr.add(g * 16));
                let tdiff = vandq_u32(veorq_u32(w, vshrq_n_u32::<8>(w)), v_top2_mask);
                v_top2_diff = vorrq_u32(v_top2_diff, tdiff);

                let argb = split_argb_vec(w);
                vst1q_u32(argb_ptr.add(g * 4), argb);

                let l6 = split_lsb6_vec(w);
                v_const_diff = vorrq_u32(v_const_diff, veorq_u32(l6, v_first));

                let mut tmp = [0u32; 4];
                vst1q_u32(tmp.as_mut_ptr(), l6);
                let pack = tmp[0] | (tmp[1] << 6) | (tmp[2] << 12) | (tmp[3] << 18);
                let po = lsb_ptr.add(g * 3);
                *po = (pack & 0xFF) as u8;
                *po.add(1) = ((pack >> 8) & 0xFF) as u8;
                *po.add(2) = ((pack >> 16) & 0xFF) as u8;
            }
        }

        let mut top2_diff = unsafe { vmaxvq_u32(v_top2_diff) };
        let mut const_diff = unsafe { vmaxvq_u32(v_const_diff) } as u8;

        let rem = n & 3;
        if rem > 0 {
            let base_px = full_groups * 4;
            let base_src = base_px * 4;
            let mut pack: u32 = 0;
            for k in 0..rem {
                let off = base_src + k * 4;
                let w = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
                top2_diff |= (w ^ (w >> 8)) & 0x0030_0C03;
                let (argb, l6) = split_word_scalar(w);
                const_diff |= l6 ^ first_lsb;
                argb_out[base_px + k] = argb;
                pack |= (l6 as u32) << (k * 6);
            }
            let po = full_groups * 3;
            let rem_bytes = packed6_byte_count(rem);
            for b in 0..rem_bytes {
                lsb_out[po + b] = ((pack >> (b * 8)) & 0xFF) as u8;
            }
        }

        if top2_diff == 0 {
            Lsb6Kind::MsbTop2
        } else if const_diff == 0 {
            Lsb6Kind::Const(first_lsb)
        } else {
            Lsb6Kind::Packed6(packed6_byte_count(n))
        }
    }

    pub unsafe fn extract_lsb6(src: &[u8], n: usize, lsb_out: &mut [u8]) -> Lsb6Kind {
        let w0 = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        let first_lsb = split_word_scalar(w0).1;

        let full_groups = n / 4;
        let src_ptr = src.as_ptr();
        let lsb_ptr = lsb_out.as_mut_ptr();

        let v_first = unsafe { vdupq_n_u32(first_lsb as u32) };
        let v_top2_mask = unsafe { vdupq_n_u32(0x0030_0C03) };
        let mut v_top2_diff = unsafe { vdupq_n_u32(0) };
        let mut v_const_diff = unsafe { vdupq_n_u32(0) };

        for g in 0..full_groups {
            unsafe {
                let w = load_u32x4(src_ptr.add(g * 16));
                let tdiff = vandq_u32(veorq_u32(w, vshrq_n_u32::<8>(w)), v_top2_mask);
                v_top2_diff = vorrq_u32(v_top2_diff, tdiff);

                let l6 = split_lsb6_vec(w);
                v_const_diff = vorrq_u32(v_const_diff, veorq_u32(l6, v_first));

                let mut tmp = [0u32; 4];
                vst1q_u32(tmp.as_mut_ptr(), l6);
                let pack = tmp[0] | (tmp[1] << 6) | (tmp[2] << 12) | (tmp[3] << 18);
                let po = lsb_ptr.add(g * 3);
                *po = (pack & 0xFF) as u8;
                *po.add(1) = ((pack >> 8) & 0xFF) as u8;
                *po.add(2) = ((pack >> 16) & 0xFF) as u8;
            }
        }

        let mut top2_diff = unsafe { vmaxvq_u32(v_top2_diff) };
        let mut const_diff = unsafe { vmaxvq_u32(v_const_diff) } as u8;

        let rem = n & 3;
        if rem > 0 {
            let base_src = full_groups * 16;
            let mut pack: u32 = 0;
            for k in 0..rem {
                let off = base_src + k * 4;
                let w = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
                top2_diff |= (w ^ (w >> 8)) & 0x0030_0C03;
                let l6 = (((w >> 16) & 0x30) | ((w >> 8) & 0x0C) | (w & 0x03)) as u8;
                const_diff |= l6 ^ first_lsb;
                pack |= (l6 as u32) << (k * 6);
            }
            let po = full_groups * 3;
            let rem_bytes = packed6_byte_count(rem);
            for b in 0..rem_bytes {
                lsb_out[po + b] = ((pack >> (b * 8)) & 0xFF) as u8;
            }
        }

        if top2_diff == 0 {
            Lsb6Kind::MsbTop2
        } else if const_diff == 0 {
            Lsb6Kind::Const(first_lsb)
        } else {
            Lsb6Kind::Packed6(packed6_byte_count(n))
        }
    }

    pub unsafe fn extract_msb8_bgra(src: &[u8], dst: &mut [u8]) {
        let n = src.len() / 4;
        let full = n / 4;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let m_ff = unsafe { vdupq_n_u32(0xFF) };
        let v_alpha = unsafe { vdupq_n_u32(0xFF00_0000) };
        for g in 0..full {
            unsafe {
                let w = load_u32x4(sp.add(g * 16));
                let b8 = vandq_u32(vshrq_n_u32::<2>(w), m_ff);
                let g8 = vandq_u32(vshrq_n_u32::<12>(w), m_ff);
                let r8 = vandq_u32(vshrq_n_u32::<22>(w), m_ff);
                let bgra = vorrq_u32(
                    vorrq_u32(v_alpha, vshlq_n_u32::<16>(r8)),
                    vorrq_u32(vshlq_n_u32::<8>(g8), b8),
                );
                store_u32x4(dp.add(g * 16), bgra);
            }
        }
        for i in (full * 4)..n {
            let o = i * 4;
            let w = u32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
            dst[o] = ((w >> 2) & 0xFF) as u8;
            dst[o + 1] = ((w >> 12) & 0xFF) as u8;
            dst[o + 2] = ((w >> 22) & 0xFF) as u8;
            dst[o + 3] = 0xFF;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(argb: uint32x4_t, l6: uint32x4_t) -> uint32x4_t {
        unsafe {
            let a2 = vshlq_n_u32::<6>(vandq_u32(argb, vdupq_n_u32(0x0300_0000)));
            let r_hi = vshlq_n_u32::<6>(vandq_u32(argb, vdupq_n_u32(0x00FF_0000)));
            let g_hi = vshlq_n_u32::<4>(vandq_u32(argb, vdupq_n_u32(0x0000_FF00)));
            let b_hi = vshlq_n_u32::<2>(vandq_u32(argb, vdupq_n_u32(0x0000_00FF)));
            let r_lo = vshlq_n_u32::<16>(vandq_u32(l6, vdupq_n_u32(0x30)));
            let g_lo = vshlq_n_u32::<8>(vandq_u32(l6, vdupq_n_u32(0x0C)));
            let b_lo = vandq_u32(l6, vdupq_n_u32(0x03));
            vorrq_u32(
                vorrq_u32(vorrq_u32(a2, r_hi), vorrq_u32(g_hi, b_hi)),
                vorrq_u32(vorrq_u32(r_lo, g_lo), b_lo),
            )
        }
    }

    #[inline(always)]
    unsafe fn merge_msb_top2_vec(argb: uint32x4_t) -> uint32x4_t {
        unsafe {
            let a2 = vshlq_n_u32::<6>(vandq_u32(argb, vdupq_n_u32(0x0300_0000)));
            let r10 = vorrq_u32(
                vshlq_n_u32::<6>(vandq_u32(argb, vdupq_n_u32(0x00FF_0000))),
                vshrq_n_u32::<2>(vandq_u32(argb, vdupq_n_u32(0x00C0_0000))),
            );
            let g10 = vorrq_u32(
                vshlq_n_u32::<4>(vandq_u32(argb, vdupq_n_u32(0x0000_FF00))),
                vshrq_n_u32::<4>(vandq_u32(argb, vdupq_n_u32(0x0000_C000))),
            );
            let b10 = vorrq_u32(
                vshlq_n_u32::<2>(vandq_u32(argb, vdupq_n_u32(0x0000_00FF))),
                vshrq_n_u32::<6>(vandq_u32(argb, vdupq_n_u32(0x0000_00C0))),
            );
            vorrq_u32(vorrq_u32(a2, r10), vorrq_u32(g10, b10))
        }
    }

    pub unsafe fn merge_msb_top2(argb: &[u32], out: &mut [u8]) {
        let n = argb.len();
        let full = n / 4;
        let ap = argb.as_ptr();
        let dp = out.as_mut_ptr();
        for g in 0..full {
            unsafe {
                let a = vld1q_u32(ap.add(g * 4));
                store_u32x4(dp.add(g * 16), merge_msb_top2_vec(a));
            }
        }
        super::merge_msb_top2_scalar(&argb[full * 4..], &mut out[full * 16..]);
    }

    pub unsafe fn merge_const(argb: &[u32], lsb6: u8, out: &mut [u8]) {
        let n = argb.len();
        let full = n / 4;
        let ap = argb.as_ptr();
        let dp = out.as_mut_ptr();
        let vl6 = unsafe { vdupq_n_u32(lsb6 as u32) };
        for g in 0..full {
            unsafe {
                let a = vld1q_u32(ap.add(g * 4));
                store_u32x4(dp.add(g * 16), merge_vec(a, vl6));
            }
        }
        super::merge_const_scalar(&argb[full * 4..], lsb6, &mut out[full * 16..]);
    }

    pub unsafe fn merge_packed6(argb: &[u32], lsb: &[u8], out: &mut [u8]) {
        let n = argb.len();
        let full = n / 4;
        let ap = argb.as_ptr();
        let lp = lsb.as_ptr();
        let dp = out.as_mut_ptr();
        for g in 0..full {
            unsafe {
                let po = lp.add(g * 3);
                let pack = (*po as u32) | ((*po.add(1) as u32) << 8) | ((*po.add(2) as u32) << 16);
                let tmp = [
                    pack & 0x3F,
                    (pack >> 6) & 0x3F,
                    (pack >> 12) & 0x3F,
                    (pack >> 18) & 0x3F,
                ];
                let vl6 = vld1q_u32(tmp.as_ptr());
                let a = vld1q_u32(ap.add(g * 4));
                store_u32x4(dp.add(g * 16), merge_vec(a, vl6));
            }
        }
        let rem = n & 3;
        if rem > 0 {
            let po = full * 3;
            let rem_bytes = packed6_byte_count(rem);
            let mut pack: u32 = 0;
            for b in 0..rem_bytes {
                pack |= (lsb[po + b] as u32) << (b * 8);
            }
            let base = full * 4;
            for k in 0..rem {
                let l6 = ((pack >> (k * 6)) & 0x3F) as u8;
                let bytes = merge_word_scalar(argb[base + k], l6).to_le_bytes();
                let o = (base + k) * 4;
                out[o..o + 4].copy_from_slice(&bytes);
            }
        }
    }

    pub unsafe fn expand_bgra8_inplace(buf: &mut [u8]) {
        let n = buf.len() / 4;
        let full = n / 4;
        let p = buf.as_mut_ptr();
        let v_opaque = unsafe { vdupq_n_u32(0xFF00_0000) };
        for g in 0..full {
            unsafe {
                let ptr = p.add(g * 16);
                let argb = vorrq_u32(load_u32x4(ptr), v_opaque);
                store_u32x4(ptr, merge_msb_top2_vec(argb));
            }
        }
        super::expand_bgra8_inplace_scalar(&mut buf[full * 16..]);
    }
}

// ============================================================================
// x86_64 SSE2 kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod sse2 {
    use core::arch::x86_64::*;
    use super::{Lsb6Kind, merge_word_scalar, packed6_byte_count, split_word_scalar};

    #[inline(always)]
    unsafe fn split_argb_vec(w: __m128i) -> __m128i {
        unsafe {
            let m_ff = _mm_set1_epi32(0xFF);
            let m_fc = _mm_set1_epi32(0xFC);
            let b8 = _mm_and_si128(_mm_srli_epi32::<2>(w), m_ff);
            let g8 = _mm_and_si128(_mm_srli_epi32::<12>(w), m_ff);
            let r8 = _mm_and_si128(_mm_srli_epi32::<22>(w), m_ff);
            let a8 = _mm_or_si128(_mm_srli_epi32::<30>(w), m_fc);
            _mm_or_si128(
                _mm_or_si128(_mm_slli_epi32::<24>(a8), _mm_slli_epi32::<16>(r8)),
                _mm_or_si128(_mm_slli_epi32::<8>(g8), b8),
            )
        }
    }

    #[inline(always)]
    unsafe fn split_lsb6_vec(w: __m128i) -> __m128i {
        unsafe {
            let r2 = _mm_and_si128(_mm_srli_epi32::<16>(w), _mm_set1_epi32(0x30));
            let g2 = _mm_and_si128(_mm_srli_epi32::<8>(w), _mm_set1_epi32(0x0C));
            let b2 = _mm_and_si128(w, _mm_set1_epi32(0x03));
            _mm_or_si128(_mm_or_si128(r2, g2), b2)
        }
    }

    #[inline(always)]
    unsafe fn h_or_u32(v: __m128i) -> u32 {
        unsafe {
            let mut tmp = [0u32; 4];
            _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, v);
            tmp[0] | tmp[1] | tmp[2] | tmp[3]
        }
    }

    pub unsafe fn split_to_argb_and_lsb6(src: &[u8], argb_out: &mut [u32], lsb_out: &mut [u8]) -> Lsb6Kind {
        let n = argb_out.len();
        let w0 = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        let first_lsb = split_word_scalar(w0).1;

        let full_groups = n / 4;
        let src_ptr = src.as_ptr();
        let argb_ptr = argb_out.as_mut_ptr();
        let lsb_ptr = lsb_out.as_mut_ptr();

        let v_first = unsafe { _mm_set1_epi32(first_lsb as i32) };
        let v_top2_mask = unsafe { _mm_set1_epi32(0x0030_0C03) };
        let mut v_top2_diff = unsafe { _mm_setzero_si128() };
        let mut v_const_diff = unsafe { _mm_setzero_si128() };

        for g in 0..full_groups {
            unsafe {
                let w = _mm_loadu_si128(src_ptr.add(g * 16) as *const __m128i);
                let tdiff = _mm_and_si128(_mm_xor_si128(w, _mm_srli_epi32::<8>(w)), v_top2_mask);
                v_top2_diff = _mm_or_si128(v_top2_diff, tdiff);

                let argb = split_argb_vec(w);
                _mm_storeu_si128(argb_ptr.add(g * 4) as *mut __m128i, argb);

                let l6 = split_lsb6_vec(w);
                v_const_diff = _mm_or_si128(v_const_diff, _mm_xor_si128(l6, v_first));

                let mut tmp = [0u32; 4];
                _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, l6);
                let pack = tmp[0] | (tmp[1] << 6) | (tmp[2] << 12) | (tmp[3] << 18);
                let po = lsb_ptr.add(g * 3);
                *po = (pack & 0xFF) as u8;
                *po.add(1) = ((pack >> 8) & 0xFF) as u8;
                *po.add(2) = ((pack >> 16) & 0xFF) as u8;
            }
        }

        let mut top2_diff = unsafe { h_or_u32(v_top2_diff) };
        let mut const_diff = unsafe { h_or_u32(v_const_diff) } as u8;

        let rem = n & 3;
        if rem > 0 {
            let base_px = full_groups * 4;
            let base_src = base_px * 4;
            let mut pack: u32 = 0;
            for k in 0..rem {
                let off = base_src + k * 4;
                let w = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
                top2_diff |= (w ^ (w >> 8)) & 0x0030_0C03;
                let (argb, l6) = split_word_scalar(w);
                const_diff |= l6 ^ first_lsb;
                argb_out[base_px + k] = argb;
                pack |= (l6 as u32) << (k * 6);
            }
            let po = full_groups * 3;
            let rem_bytes = packed6_byte_count(rem);
            for b in 0..rem_bytes {
                lsb_out[po + b] = ((pack >> (b * 8)) & 0xFF) as u8;
            }
        }

        if top2_diff == 0 {
            Lsb6Kind::MsbTop2
        } else if const_diff == 0 {
            Lsb6Kind::Const(first_lsb)
        } else {
            Lsb6Kind::Packed6(packed6_byte_count(n))
        }
    }

    pub unsafe fn extract_lsb6(src: &[u8], n: usize, lsb_out: &mut [u8]) -> Lsb6Kind {
        let w0 = u32::from_le_bytes([src[0], src[1], src[2], src[3]]);
        let first_lsb = split_word_scalar(w0).1;

        let full_groups = n / 4;
        let src_ptr = src.as_ptr();
        let lsb_ptr = lsb_out.as_mut_ptr();

        let v_first = unsafe { _mm_set1_epi32(first_lsb as i32) };
        let v_top2_mask = unsafe { _mm_set1_epi32(0x0030_0C03) };
        let mut v_top2_diff = unsafe { _mm_setzero_si128() };
        let mut v_const_diff = unsafe { _mm_setzero_si128() };

        for g in 0..full_groups {
            unsafe {
                let w = _mm_loadu_si128(src_ptr.add(g * 16) as *const __m128i);
                let tdiff = _mm_and_si128(_mm_xor_si128(w, _mm_srli_epi32::<8>(w)), v_top2_mask);
                v_top2_diff = _mm_or_si128(v_top2_diff, tdiff);

                let l6 = split_lsb6_vec(w);
                v_const_diff = _mm_or_si128(v_const_diff, _mm_xor_si128(l6, v_first));

                let mut tmp = [0u32; 4];
                _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, l6);
                let pack = tmp[0] | (tmp[1] << 6) | (tmp[2] << 12) | (tmp[3] << 18);
                let po = lsb_ptr.add(g * 3);
                *po = (pack & 0xFF) as u8;
                *po.add(1) = ((pack >> 8) & 0xFF) as u8;
                *po.add(2) = ((pack >> 16) & 0xFF) as u8;
            }
        }

        let mut top2_diff = unsafe { h_or_u32(v_top2_diff) };
        let mut const_diff = unsafe { h_or_u32(v_const_diff) } as u8;

        let rem = n & 3;
        if rem > 0 {
            let base_src = full_groups * 16;
            let mut pack: u32 = 0;
            for k in 0..rem {
                let off = base_src + k * 4;
                let w = u32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
                top2_diff |= (w ^ (w >> 8)) & 0x0030_0C03;
                let l6 = (((w >> 16) & 0x30) | ((w >> 8) & 0x0C) | (w & 0x03)) as u8;
                const_diff |= l6 ^ first_lsb;
                pack |= (l6 as u32) << (k * 6);
            }
            let po = full_groups * 3;
            let rem_bytes = packed6_byte_count(rem);
            for b in 0..rem_bytes {
                lsb_out[po + b] = ((pack >> (b * 8)) & 0xFF) as u8;
            }
        }

        if top2_diff == 0 {
            Lsb6Kind::MsbTop2
        } else if const_diff == 0 {
            Lsb6Kind::Const(first_lsb)
        } else {
            Lsb6Kind::Packed6(packed6_byte_count(n))
        }
    }

    pub unsafe fn extract_msb8_bgra(src: &[u8], dst: &mut [u8]) {
        let n = src.len() / 4;
        let full = n / 4;
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let m_ff = unsafe { _mm_set1_epi32(0xFF) };
        let v_alpha = unsafe { _mm_set1_epi32(0xFF00_0000u32 as i32) };
        for g in 0..full {
            unsafe {
                let w = _mm_loadu_si128(sp.add(g * 16) as *const __m128i);
                let b8 = _mm_and_si128(_mm_srli_epi32::<2>(w), m_ff);
                let g8 = _mm_and_si128(_mm_srli_epi32::<12>(w), m_ff);
                let r8 = _mm_and_si128(_mm_srli_epi32::<22>(w), m_ff);
                let bgra = _mm_or_si128(
                    _mm_or_si128(v_alpha, _mm_slli_epi32::<16>(r8)),
                    _mm_or_si128(_mm_slli_epi32::<8>(g8), b8),
                );
                _mm_storeu_si128(dp.add(g * 16) as *mut __m128i, bgra);
            }
        }
        for i in (full * 4)..n {
            let o = i * 4;
            let w = u32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
            dst[o] = ((w >> 2) & 0xFF) as u8;
            dst[o + 1] = ((w >> 12) & 0xFF) as u8;
            dst[o + 2] = ((w >> 22) & 0xFF) as u8;
            dst[o + 3] = 0xFF;
        }
    }

    #[inline(always)]
    unsafe fn merge_vec(argb: __m128i, l6: __m128i) -> __m128i {
        unsafe {
            let a2 = _mm_slli_epi32::<6>(_mm_and_si128(argb, _mm_set1_epi32(0x0300_0000)));
            let r_hi = _mm_slli_epi32::<6>(_mm_and_si128(argb, _mm_set1_epi32(0x00FF_0000)));
            let g_hi = _mm_slli_epi32::<4>(_mm_and_si128(argb, _mm_set1_epi32(0x0000_FF00)));
            let b_hi = _mm_slli_epi32::<2>(_mm_and_si128(argb, _mm_set1_epi32(0x0000_00FF)));
            let r_lo = _mm_slli_epi32::<16>(_mm_and_si128(l6, _mm_set1_epi32(0x30)));
            let g_lo = _mm_slli_epi32::<8>(_mm_and_si128(l6, _mm_set1_epi32(0x0C)));
            let b_lo = _mm_and_si128(l6, _mm_set1_epi32(0x03));
            _mm_or_si128(
                _mm_or_si128(_mm_or_si128(a2, r_hi), _mm_or_si128(g_hi, b_hi)),
                _mm_or_si128(_mm_or_si128(r_lo, g_lo), b_lo),
            )
        }
    }

    #[inline(always)]
    unsafe fn merge_msb_top2_vec(argb: __m128i) -> __m128i {
        unsafe {
            let a2 = _mm_slli_epi32::<6>(_mm_and_si128(argb, _mm_set1_epi32(0x0300_0000)));
            let r10 = _mm_or_si128(
                _mm_slli_epi32::<6>(_mm_and_si128(argb, _mm_set1_epi32(0x00FF_0000))),
                _mm_srli_epi32::<2>(_mm_and_si128(argb, _mm_set1_epi32(0x00C0_0000))),
            );
            let g10 = _mm_or_si128(
                _mm_slli_epi32::<4>(_mm_and_si128(argb, _mm_set1_epi32(0x0000_FF00))),
                _mm_srli_epi32::<4>(_mm_and_si128(argb, _mm_set1_epi32(0x0000_C000))),
            );
            let b10 = _mm_or_si128(
                _mm_slli_epi32::<2>(_mm_and_si128(argb, _mm_set1_epi32(0x0000_00FF))),
                _mm_srli_epi32::<6>(_mm_and_si128(argb, _mm_set1_epi32(0x0000_00C0))),
            );
            _mm_or_si128(_mm_or_si128(a2, r10), _mm_or_si128(g10, b10))
        }
    }

    pub unsafe fn merge_msb_top2(argb: &[u32], out: &mut [u8]) {
        let n = argb.len();
        let full = n / 4;
        let ap = argb.as_ptr();
        let dp = out.as_mut_ptr();
        for g in 0..full {
            unsafe {
                let a = _mm_loadu_si128(ap.add(g * 4) as *const __m128i);
                _mm_storeu_si128(dp.add(g * 16) as *mut __m128i, merge_msb_top2_vec(a));
            }
        }
        super::merge_msb_top2_scalar(&argb[full * 4..], &mut out[full * 16..]);
    }

    pub unsafe fn merge_const(argb: &[u32], lsb6: u8, out: &mut [u8]) {
        let n = argb.len();
        let full = n / 4;
        let ap = argb.as_ptr();
        let dp = out.as_mut_ptr();
        let vl6 = unsafe { _mm_set1_epi32(lsb6 as i32) };
        for g in 0..full {
            unsafe {
                let a = _mm_loadu_si128(ap.add(g * 4) as *const __m128i);
                _mm_storeu_si128(dp.add(g * 16) as *mut __m128i, merge_vec(a, vl6));
            }
        }
        super::merge_const_scalar(&argb[full * 4..], lsb6, &mut out[full * 16..]);
    }

    pub unsafe fn merge_packed6(argb: &[u32], lsb: &[u8], out: &mut [u8]) {
        let n = argb.len();
        let full = n / 4;
        let ap = argb.as_ptr();
        let lp = lsb.as_ptr();
        let dp = out.as_mut_ptr();
        for g in 0..full {
            unsafe {
                let po = lp.add(g * 3);
                let pack = (*po as u32) | ((*po.add(1) as u32) << 8) | ((*po.add(2) as u32) << 16);
                let tmp = [
                    pack & 0x3F,
                    (pack >> 6) & 0x3F,
                    (pack >> 12) & 0x3F,
                    (pack >> 18) & 0x3F,
                ];
                let vl6 = _mm_loadu_si128(tmp.as_ptr() as *const __m128i);
                let a = _mm_loadu_si128(ap.add(g * 4) as *const __m128i);
                _mm_storeu_si128(dp.add(g * 16) as *mut __m128i, merge_vec(a, vl6));
            }
        }
        let rem = n & 3;
        if rem > 0 {
            let po = full * 3;
            let rem_bytes = packed6_byte_count(rem);
            let mut pack: u32 = 0;
            for b in 0..rem_bytes {
                pack |= (lsb[po + b] as u32) << (b * 8);
            }
            let base = full * 4;
            for k in 0..rem {
                let l6 = ((pack >> (k * 6)) & 0x3F) as u8;
                let bytes = merge_word_scalar(argb[base + k], l6).to_le_bytes();
                let o = (base + k) * 4;
                out[o..o + 4].copy_from_slice(&bytes);
            }
        }
    }

    pub unsafe fn expand_bgra8_inplace(buf: &mut [u8]) {
        let n = buf.len() / 4;
        let full = n / 4;
        let p = buf.as_mut_ptr();
        let v_opaque = unsafe { _mm_set1_epi32(0xFF00_0000u32 as i32) };
        for g in 0..full {
            unsafe {
                let ptr = p.add(g * 16) as *mut __m128i;
                let argb = _mm_or_si128(_mm_loadu_si128(ptr), v_opaque);
                _mm_storeu_si128(ptr, merge_msb_top2_vec(argb));
            }
        }
        super::expand_bgra8_inplace_scalar(&mut buf[full * 16..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_rgb10a2(r: u32, g: u32, b: u32, a: u32) -> [u8; 4] {
        (((a & 3) << 30) | ((r & 0x3FF) << 20) | ((g & 0x3FF) << 10) | (b & 0x3FF)).to_le_bytes()
    }

    #[test]
    fn split_and_merge_simd_matches_scalar_for_all_lengths_and_modes() {
        let mut seed: u64 = 0x10B1_75A5_1234_5678;
        let mut next = || -> u32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };

        for &n in &[1usize, 2, 3, 4, 5, 6, 7, 8, 13, 63, 64, 65, 255, 4096] {
            // 1. General arbitrary 32-bit words (including all 4 alpha values 0..3).
            let mut src = vec![0u8; n * 4];
            for i in 0..n {
                src[i * 4..i * 4 + 4].copy_from_slice(&next().to_le_bytes());
            }
            let p6_len = packed6_byte_count(n);
            let mut argb_simd = vec![0u32; n];
            let mut lsb_simd = vec![0xAAu8; p6_len];
            let kind_simd = split_rgb10a2_to_argb_and_lsb6(&src, &mut argb_simd, &mut lsb_simd).unwrap();

            let mut argb_ref = vec![0u32; n];
            let mut lsb_ref = vec![0xAAu8; p6_len];
            let kind_ref = split_to_argb_and_lsb6_scalar(&src, &mut argb_ref, &mut lsb_ref);
            assert_eq!(kind_simd, kind_ref, "n={n}");
            assert_eq!(argb_simd, argb_ref, "argb n={n}");
            assert_eq!(lsb_simd, lsb_ref, "lsb n={n}");

            // Standalone extract_lsb6 parity.
            let mut lsb_only = vec![0x55u8; p6_len];
            let kind_only = extract_rgb10a2_lsb6(&src, n, &mut lsb_only).unwrap();
            assert_eq!(kind_only, kind_ref, "extract_lsb6 kind n={n}");
            assert_eq!(lsb_only, lsb_ref, "extract_lsb6 bytes n={n}");

            // Merge round-trip must recover all 32 bits identically (including alpha!).
            let mut roundtrip = vec![0u8; n * 4];
            let written = match kind_simd {
                Lsb6Kind::MsbTop2 => merge_argb_and_lsb6_to_rgb10a2(&argb_simd, LSB_MODE_MSB_TOP2, &[], &mut roundtrip),
                Lsb6Kind::Const(v) => merge_argb_and_lsb6_to_rgb10a2(&argb_simd, LSB_MODE_CONST, &[v], &mut roundtrip),
                Lsb6Kind::Packed6(len) => {
                    merge_argb_and_lsb6_to_rgb10a2(&argb_simd, LSB_MODE_PACKED6_RAW, &lsb_simd[..len], &mut roundtrip)
                }
            }
            .unwrap();
            assert_eq!(written, n * 4);
            assert_eq!(roundtrip, src, "roundtrip n={n}");

            // 2. MsbTop2 exact detection (8-bit-origin SDR in 10-bit).
            let mut sdr_src = vec![0u8; n * 4];
            for i in 0..n {
                let b8 = next() & 0xFF;
                let g8 = next() & 0xFF;
                let r8 = next() & 0xFF;
                let a2 = next() & 3;
                let b10 = (b8 << 2) | (b8 >> 6);
                let g10 = (g8 << 2) | (g8 >> 6);
                let r10 = (r8 << 2) | (r8 >> 6);
                sdr_src[i * 4..i * 4 + 4].copy_from_slice(&pack_rgb10a2(r10, g10, b10, a2));
            }
            let kind_sdr = split_rgb10a2_to_argb_and_lsb6(&sdr_src, &mut argb_simd, &mut lsb_simd).unwrap();
            assert_eq!(kind_sdr, Lsb6Kind::MsbTop2, "sdr msbTop2 n={n}");
            assert_eq!(extract_rgb10a2_lsb6(&sdr_src, n, &mut lsb_only).unwrap(), Lsb6Kind::MsbTop2);
            let mut sdr_rt = vec![0u8; n * 4];
            merge_argb_and_lsb6_to_rgb10a2(&argb_simd, LSB_MODE_MSB_TOP2, &[], &mut sdr_rt).unwrap();
            assert_eq!(sdr_rt, sdr_src, "sdr roundtrip n={n}");

            // 3. Const LSB6 detection (non-msbTop2 constant LSB, e.g. PQ desktop UI).
            let mut const_src = vec![0u8; n * 4];
            for i in 0..n {
                // Choose R/G/B MSB8 = 128 (top2 = 2) with fixed LSB2 = (1, 3, 0) -> lsb6 = 0x1C != top2.
                let r10 = (((i as u32 * 7 + 3) & 0xFF) << 2) | 1;
                let g10 = (((i as u32 * 11 + 5) & 0xFF) << 2) | 3;
                let b10 = ((i as u32 * 13 + 7) & 0xFF) << 2;
                const_src[i * 4..i * 4 + 4].copy_from_slice(&pack_rgb10a2(r10, g10, b10, 3));
            }
            // Ensure at least one pixel violates msbTop2 (pixel 0 has b8=7 -> top2=0, r8=3 -> top2=0 != 1).
            let kind_const = split_rgb10a2_to_argb_and_lsb6(&const_src, &mut argb_simd, &mut lsb_simd).unwrap();
            assert_eq!(kind_const, Lsb6Kind::Const((1 << 4) | (3 << 2)), "const n={n}");
            assert_eq!(extract_rgb10a2_lsb6(&const_src, n, &mut lsb_only).unwrap(), kind_const);
            let mut const_rt = vec![0u8; n * 4];
            merge_argb_and_lsb6_to_rgb10a2(&argb_simd, LSB_MODE_CONST, &[(1 << 4) | (3 << 2)], &mut const_rt).unwrap();
            assert_eq!(const_rt, const_src, "const roundtrip n={n}");

            // 4. MSB8 extract + expand_bgra8_to_rgb10a2_inplace parity.
            let mut msb_bgra = vec![0u8; n * 4];
            let mut msb_ref = vec![0u8; n * 4];
            extract_rgb10a2_msb8_bgra(&sdr_src, n, &mut msb_bgra).unwrap();
            extract_msb8_bgra_scalar(&sdr_src, &mut msb_ref);
            assert_eq!(msb_bgra, msb_ref, "msb8 extract n={n}");
            let mut exp_simd = msb_bgra.clone();
            let mut exp_ref = msb_bgra.clone();
            expand_bgra8_to_rgb10a2_inplace(&mut exp_simd);
            expand_bgra8_inplace_scalar(&mut exp_ref);
            assert_eq!(exp_simd, exp_ref, "expand inplace n={n}");
        }
    }

    #[test]
    fn merge_rejects_malformed_lsb_inputs() {
        let argb = vec![0xFF80_4020u32; 5]; // 5 pixels -> packed6 len = 4 bytes, 2 unused top bits
        let mut dst = vec![0u8; 20];
        assert!(merge_argb_and_lsb6_to_rgb10a2(&argb, LSB_MODE_MSB_TOP2, &[0], &mut dst).is_err());
        assert!(merge_argb_and_lsb6_to_rgb10a2(&argb, LSB_MODE_CONST, &[], &mut dst).is_err());
        assert!(merge_argb_and_lsb6_to_rgb10a2(&argb, LSB_MODE_CONST, &[64], &mut dst).is_err());
        assert!(merge_argb_and_lsb6_to_rgb10a2(&argb, LSB_MODE_PACKED6_RAW, &[0; 3], &mut dst).is_err());
        assert!(merge_argb_and_lsb6_to_rgb10a2(&argb, LSB_MODE_PACKED6_RAW, &[0, 0, 0, 0x40], &mut dst).is_err());
        assert!(merge_argb_and_lsb6_to_rgb10a2(&argb, LSB_MODE_PACKED6_RAW, &[0, 0, 0, 0x3F], &mut dst).is_ok());
        assert!(merge_argb_and_lsb6_to_rgb10a2(&argb, 2, &[0; 4], &mut dst).is_err());
    }
}
