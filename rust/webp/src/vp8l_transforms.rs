//! VP8L inverse image transforms (RFC 9649 §3.4).
//!
//! All pixels are represented internally as packed `0xAA_RR_GG_BB` (`u32`) matching
//! RFC 9649 and `libwebp`, then written to tight BGRA on final output.

#![forbid(unsafe_code)]

use crate::simd_vp8l;

pub const ARGB_BLACK: u32 = 0xFF00_0000;

#[inline]
pub fn subsample_size(size: usize, bits: u32) -> usize {
    (size + (1usize << bits) - 1) >> bits
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum TransformKind {
    #[default]
    Predictor,
    CrossColor,
    SubtractGreen,
    ColorIndexing,
}

#[derive(Default)]
pub struct Transform {
    pub kind: TransformKind,
    /// Block size shift (`size_bits` for Predictor/CrossColor, `width_bits` for ColorIndexing).
    pub bits: u32,
    /// Original (pre-transform) width and height that this transform applies to.
    pub xsize: usize,
    pub ysize: usize,
    /// Transform sub-image or 256-entry palette (padded with 0).
    pub data: Vec<u32>,
}

/// Adds two packed ARGB pixels component-wise modulo 256.
#[inline(always)]
pub fn add_pixels(a: u32, b: u32) -> u32 {
    let alpha_and_green = (a & 0xFF00_FF00).wrapping_add(b & 0xFF00_FF00);
    let red_and_blue = (a & 0x00FF_00FF).wrapping_add(b & 0x00FF_00FF);
    (alpha_and_green & 0xFF00_FF00) | (red_and_blue & 0x00FF_00FF)
}

#[inline(always)]
pub(crate) fn average2(a0: u32, a1: u32) -> u32 {
    (((a0 ^ a1) & 0xFEFE_FEFE) >> 1) + (a0 & a1)
}

#[inline(always)]
pub(crate) fn average3(a0: u32, a1: u32, a2: u32) -> u32 {
    average2(average2(a0, a2), a1)
}

#[inline(always)]
pub(crate) fn average4(a0: u32, a1: u32, a2: u32, a3: u32) -> u32 {
    average2(average2(a0, a1), average2(a2, a3))
}

#[inline(always)]
fn clip255(v: i32) -> u32 {
    v.clamp(0, 255) as u32
}

#[inline(always)]
pub(crate) fn clamped_add_subtract_full(c0: u32, c1: u32, c2: u32) -> u32 {
    let a = clip255(((c0 >> 24) & 0xFF) as i32 + ((c1 >> 24) & 0xFF) as i32 - ((c2 >> 24) & 0xFF) as i32);
    let r = clip255(((c0 >> 16) & 0xFF) as i32 + ((c1 >> 16) & 0xFF) as i32 - ((c2 >> 16) & 0xFF) as i32);
    let g = clip255(((c0 >> 8) & 0xFF) as i32 + ((c1 >> 8) & 0xFF) as i32 - ((c2 >> 8) & 0xFF) as i32);
    let b = clip255((c0 & 0xFF) as i32 + (c1 & 0xFF) as i32 - (c2 & 0xFF) as i32);
    (a << 24) | (r << 16) | (g << 8) | b
}

#[inline(always)]
pub(crate) fn clamped_add_subtract_half(c0: u32, c1: u32, c2: u32) -> u32 {
    let ave = average2(c0, c1);
    let calc = |a: i32, b: i32| clip255(a + (a - b) / 2);
    let a = calc(((ave >> 24) & 0xFF) as i32, ((c2 >> 24) & 0xFF) as i32);
    let r = calc(((ave >> 16) & 0xFF) as i32, ((c2 >> 16) & 0xFF) as i32);
    let g = calc(((ave >> 8) & 0xFF) as i32, ((c2 >> 8) & 0xFF) as i32);
    let b = calc((ave & 0xFF) as i32, (c2 & 0xFF) as i32);
    (a << 24) | (r << 16) | (g << 8) | b
}

#[inline(always)]
pub(crate) fn select_predictor(top: u32, left: u32, tl: u32) -> u32 {
    let sub3 = |a: i32, b: i32, c: i32| (b - c).abs() - (a - c).abs();
    let pa_minus_pb = sub3(
        ((top >> 24) & 0xFF) as i32,
        ((left >> 24) & 0xFF) as i32,
        ((tl >> 24) & 0xFF) as i32,
    ) + sub3(
        ((top >> 16) & 0xFF) as i32,
        ((left >> 16) & 0xFF) as i32,
        ((tl >> 16) & 0xFF) as i32,
    ) + sub3(
        ((top >> 8) & 0xFF) as i32,
        ((left >> 8) & 0xFF) as i32,
        ((tl >> 8) & 0xFF) as i32,
    ) + sub3((top & 0xFF) as i32, (left & 0xFF) as i32, (tl & 0xFF) as i32);
    if pa_minus_pb <= 0 { top } else { left }
}

#[inline]
pub(crate) fn predict_pixel(mode: u32, left: u32, tl: u32, top: u32, tr: u32) -> u32 {
    match mode {
        0 => ARGB_BLACK,
        1 => left,
        2 => top,
        3 => tr,
        4 => tl,
        5 => average3(left, top, tr),
        6 => average2(left, tl),
        7 => average2(left, top),
        8 => average2(tl, top),
        9 => average2(top, tr),
        10 => average4(left, tl, top, tr),
        11 => select_predictor(top, left, tl),
        12 => clamped_add_subtract_full(left, top, tl),
        13 => clamped_add_subtract_half(left, top, tl),
        _ => ARGB_BLACK,
    }
}

/// Applies the inverse Predictor transform in place across `pixels[0..xsize*ysize]`.
///
/// Splits each row from the upper row via `split_at_mut`, merges adjacent blocks
/// with the same mode into one span, peels the right-edge wrap pixel `x == width - 1`,
/// and dispatches each mode to a hoisted SIMD/scalar span kernel.
pub fn inverse_predictor(t: &Transform, pixels: &mut [u32]) {
    let width = t.xsize;
    let height = t.ysize;
    if width == 0 || height == 0 {
        return;
    }
    let bits = t.bits;
    let tiles_per_row = subsample_size(width, bits);

    // Row 0: pixel (0, 0) uses ARGB_BLACK, pixels (1..width, 0) use Left.
    simd_vp8l::predictor_row0(&mut pixels[..width]);

    // Rows 1..height.
    for y in 1..height {
        let row_start = y * width;
        let (prev_all, cur_all) = pixels.split_at_mut(row_start);
        let upper = &prev_all[row_start - width..row_start];
        let cur = &mut cur_all[..width];

        // Column 0 always uses Top regardless of predictor mode map.
        cur[0] = add_pixels(cur[0], upper[0]);
        if width == 1 {
            continue;
        }

        let tile_row = (y >> bits) * tiles_per_row;
        let interior_end = width - 1;
        let mut x = 1usize;
        let mut left = cur[0];

        // Process interior pixels `1..(width - 1)` where `upper[x - 1..end + 1]` is contiguous.
        while x < interior_end {
            let mut tile_x = x >> bits;
            let mode = (t.data[tile_row + tile_x] >> 8) & 0x0F;
            // Merge adjacent predictor blocks sharing the same mode for wider SIMD runs.
            let mut block_end = ((tile_x + 1) << bits).min(interior_end);
            while block_end < interior_end {
                tile_x += 1;
                if ((t.data[tile_row + tile_x] >> 8) & 0x0F) != mode {
                    break;
                }
                block_end = ((tile_x + 1) << bits).min(interior_end);
            }
            let span = &mut cur[x..block_end];
            let tl = &upper[x - 1..block_end - 1];
            let top = &upper[x..block_end];
            let tr = &upper[x + 1..block_end + 1];
            left = match mode {
                0 => {
                    simd_vp8l::predictor_mode0(span);
                    cur[block_end - 1]
                }
                1 => simd_vp8l::predictor_mode1(span, left),
                2 => {
                    simd_vp8l::predictor_add_slice(span, top);
                    cur[block_end - 1]
                }
                3 => {
                    simd_vp8l::predictor_add_slice(span, tr);
                    cur[block_end - 1]
                }
                4 => {
                    simd_vp8l::predictor_add_slice(span, tl);
                    cur[block_end - 1]
                }
                5 => simd_vp8l::predictor_mode5(span, top, tr, left),
                6 => simd_vp8l::predictor_mode6(span, tl, left),
                7 => simd_vp8l::predictor_mode7(span, top, left),
                8 => {
                    simd_vp8l::predictor_add_avg2(span, tl, top);
                    cur[block_end - 1]
                }
                9 => {
                    simd_vp8l::predictor_add_avg2(span, top, tr);
                    cur[block_end - 1]
                }
                10 => simd_vp8l::predictor_mode10(span, tl, top, tr, left),
                11 => simd_vp8l::predictor_mode11(span, tl, top, left),
                12 => simd_vp8l::predictor_mode12(span, tl, top, left),
                13 => simd_vp8l::predictor_mode13(span, tl, top, left),
                _ => {
                    simd_vp8l::predictor_mode0(span);
                    cur[block_end - 1]
                }
            };
            x = block_end;
        }

        // Rightmost pixel `x == width - 1`: RFC 9649 right-edge wrap sets `tr = cur[0]`.
        let last = width - 1;
        let last_mode = (t.data[tile_row + (last >> bits)] >> 8) & 0x0F;
        let pred = predict_pixel(last_mode, left, upper[last - 1], upper[last], cur[0]);
        cur[last] = add_pixels(cur[last], pred);
    }
}

/// Applies the inverse Cross-Color transform in place across `pixels[0..xsize*ysize]`.
pub fn inverse_cross_color(t: &Transform, pixels: &mut [u32]) {
    let width = t.xsize;
    let height = t.ysize;
    let bits = t.bits;
    let tiles_per_row = subsample_size(width, bits);

    for y in 0..height {
        let row = &mut pixels[y * width..(y + 1) * width];
        let tile_row = (y >> bits) * tiles_per_row;
        let mut x = 0usize;
        while x < width {
            let mut tile_x = x >> bits;
            let code = t.data[tile_row + tile_x];
            let mut block_end = ((tile_x + 1) << bits).min(width);
            // Merge adjacent blocks sharing identical cross-color multipliers.
            while block_end < width {
                tile_x += 1;
                if t.data[tile_row + tile_x] != code {
                    break;
                }
                block_end = ((tile_x + 1) << bits).min(width);
            }
            let g2r = (code & 0xFF) as u8 as i8;
            let g2b = ((code >> 8) & 0xFF) as u8 as i8;
            let r2b = ((code >> 16) & 0xFF) as u8 as i8;
            if (g2r | g2b | r2b) != 0 {
                simd_vp8l::cross_color_span(&mut row[x..block_end], g2r, g2b, r2b);
            }
            x = block_end;
        }
    }
}

/// Applies the inverse Subtract-Green transform in place.
pub fn inverse_subtract_green(pixels: &mut [u32]) {
    for px in pixels.iter_mut() {
        let argb = *px;
        let green = (argb >> 8) & 0xFF;
        let rb = (argb & 0x00FF_00FF).wrapping_add((green << 16) | green) & 0x00FF_00FF;
        *px = (argb & 0xFF00_FF00) | rb;
    }
}

/// Applies the inverse Color-Indexing transform (with optional bit-unpacking),
/// expanding from `packed_width * height` into `t.xsize * t.ysize` using `scratch`.
pub fn inverse_color_indexing(t: &Transform, pixels: &mut Vec<u32>, scratch: &mut Vec<u32>) {
    let out_w = t.xsize;
    let height = t.ysize;
    let width_bits = t.bits;
    let packed_w = subsample_size(out_w, width_bits);

    // Build a fixed 256-entry palette slice reference when available (zero bounds checks).
    let mut pal_fallback = [0u32; 256];
    let palette: &[u32; 256] = if let Some(arr) = t.data.first_chunk::<256>() {
        arr
    } else {
        let n = t.data.len().min(256);
        pal_fallback[..n].copy_from_slice(&t.data[..n]);
        &pal_fallback
    };

    if width_bits == 0 {
        for px in &mut pixels[..out_w * height] {
            let idx = ((*px >> 8) & 0xFF) as usize;
            *px = palette[idx];
        }
        return;
    }

    let total = out_w * height;
    if scratch.len() < total {
        scratch.resize(total, 0);
    }

    match width_bits {
        1 => {
            // 4-bit packing (2 pixels per u32).
            for y in 0..height {
                let src_row = &pixels[y * packed_w..(y + 1) * packed_w];
                let dst_row = &mut scratch[y * out_w..(y + 1) * out_w];
                let pairs = out_w >> 1;
                for (i, &packed) in src_row[..pairs].iter().enumerate() {
                    let b = (packed >> 8) as usize;
                    dst_row[i * 2] = palette[b & 0x0F];
                    dst_row[i * 2 + 1] = palette[(b >> 4) & 0x0F];
                }
                if (out_w & 1) != 0 {
                    let b = (src_row[pairs] >> 8) as usize;
                    dst_row[out_w - 1] = palette[b & 0x0F];
                }
            }
        }
        2 => {
            // 2-bit packing (4 pixels per u32).
            for y in 0..height {
                let src_row = &pixels[y * packed_w..(y + 1) * packed_w];
                let dst_row = &mut scratch[y * out_w..(y + 1) * out_w];
                let quads = out_w >> 2;
                for (i, &packed) in src_row[..quads].iter().enumerate() {
                    let b = (packed >> 8) as usize;
                    let base = i * 4;
                    dst_row[base] = palette[b & 3];
                    dst_row[base + 1] = palette[(b >> 2) & 3];
                    dst_row[base + 2] = palette[(b >> 4) & 3];
                    dst_row[base + 3] = palette[(b >> 6) & 3];
                }
                let rem = out_w & 3;
                if rem != 0 {
                    let mut b = (src_row[quads] >> 8) as usize;
                    for slot in &mut dst_row[quads * 4..out_w] {
                        *slot = palette[b & 3];
                        b >>= 2;
                    }
                }
            }
        }
        _ => {
            // 1-bit packing (8 pixels per u32, `width_bits == 3`).
            let p0 = palette[0];
            let p1 = palette[1];
            for y in 0..height {
                let src_row = &pixels[y * packed_w..(y + 1) * packed_w];
                let dst_row = &mut scratch[y * out_w..(y + 1) * out_w];
                let octs = out_w >> 3;
                for (i, &packed) in src_row[..octs].iter().enumerate() {
                    let b = (packed >> 8) & 0xFF;
                    let base = i * 8;
                    dst_row[base] = if (b & 1) == 0 { p0 } else { p1 };
                    dst_row[base + 1] = if (b & 2) == 0 { p0 } else { p1 };
                    dst_row[base + 2] = if (b & 4) == 0 { p0 } else { p1 };
                    dst_row[base + 3] = if (b & 8) == 0 { p0 } else { p1 };
                    dst_row[base + 4] = if (b & 16) == 0 { p0 } else { p1 };
                    dst_row[base + 5] = if (b & 32) == 0 { p0 } else { p1 };
                    dst_row[base + 6] = if (b & 64) == 0 { p0 } else { p1 };
                    dst_row[base + 7] = if (b & 128) == 0 { p0 } else { p1 };
                }
                let rem = out_w & 7;
                if rem != 0 {
                    let mut b = (src_row[octs] >> 8) & 0xFF;
                    for slot in &mut dst_row[octs * 8..out_w] {
                        *slot = if (b & 1) == 0 { p0 } else { p1 };
                        b >>= 1;
                    }
                }
            }
        }
    }

    core::mem::swap(pixels, scratch);
}
