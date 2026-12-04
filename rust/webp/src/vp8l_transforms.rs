//! VP8L inverse image transforms (RFC 9649 §3.4).
//!
//! All pixels are represented internally as packed `0xAA_RR_GG_BB` (`u32`) matching
//! RFC 9649 and `libwebp`, then written to tight BGRA on final output.

#![forbid(unsafe_code)]

pub const ARGB_BLACK: u32 = 0xFF00_0000;

#[inline]
pub fn subsample_size(size: usize, bits: u32) -> usize {
    (size + (1usize << bits) - 1) >> bits
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TransformKind {
    Predictor,
    CrossColor,
    SubtractGreen,
    ColorIndexing,
}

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
#[inline]
pub fn add_pixels(a: u32, b: u32) -> u32 {
    let alpha_and_green = (a & 0xFF00_FF00).wrapping_add(b & 0xFF00_FF00);
    let red_and_blue = (a & 0x00FF_00FF).wrapping_add(b & 0x00FF_00FF);
    (alpha_and_green & 0xFF00_FF00) | (red_and_blue & 0x00FF_00FF)
}

#[inline]
fn average2(a0: u32, a1: u32) -> u32 {
    (((a0 ^ a1) & 0xFEFE_FEFE) >> 1) + (a0 & a1)
}

#[inline]
fn average3(a0: u32, a1: u32, a2: u32) -> u32 {
    average2(average2(a0, a2), a1)
}

#[inline]
fn average4(a0: u32, a1: u32, a2: u32, a3: u32) -> u32 {
    average2(average2(a0, a1), average2(a2, a3))
}

#[inline]
fn clip255(v: i32) -> u32 {
    v.clamp(0, 255) as u32
}

#[inline]
fn clamped_add_subtract_full(c0: u32, c1: u32, c2: u32) -> u32 {
    let a = clip255(((c0 >> 24) & 0xFF) as i32 + ((c1 >> 24) & 0xFF) as i32 - ((c2 >> 24) & 0xFF) as i32);
    let r = clip255(((c0 >> 16) & 0xFF) as i32 + ((c1 >> 16) & 0xFF) as i32 - ((c2 >> 16) & 0xFF) as i32);
    let g = clip255(((c0 >> 8) & 0xFF) as i32 + ((c1 >> 8) & 0xFF) as i32 - ((c2 >> 8) & 0xFF) as i32);
    let b = clip255((c0 & 0xFF) as i32 + (c1 & 0xFF) as i32 - (c2 & 0xFF) as i32);
    (a << 24) | (r << 16) | (g << 8) | b
}

#[inline]
fn clamped_add_subtract_half(c0: u32, c1: u32, c2: u32) -> u32 {
    let ave = average2(c0, c1);
    let calc = |a: i32, b: i32| clip255(a + (a - b) / 2);
    let a = calc(((ave >> 24) & 0xFF) as i32, ((c2 >> 24) & 0xFF) as i32);
    let r = calc(((ave >> 16) & 0xFF) as i32, ((c2 >> 16) & 0xFF) as i32);
    let g = calc(((ave >> 8) & 0xFF) as i32, ((c2 >> 8) & 0xFF) as i32);
    let b = calc((ave & 0xFF) as i32, (c2 & 0xFF) as i32);
    (a << 24) | (r << 16) | (g << 8) | b
}

#[inline]
fn select_predictor(top: u32, left: u32, tl: u32) -> u32 {
    let sub3 = |a: i32, b: i32, c: i32| (b - c).abs() - (a - c).abs();
    let pa_minus_pb =
        sub3(((top >> 24) & 0xFF) as i32, ((left >> 24) & 0xFF) as i32, ((tl >> 24) & 0xFF) as i32)
        + sub3(((top >> 16) & 0xFF) as i32, ((left >> 16) & 0xFF) as i32, ((tl >> 16) & 0xFF) as i32)
        + sub3(((top >> 8) & 0xFF) as i32, ((left >> 8) & 0xFF) as i32, ((tl >> 8) & 0xFF) as i32)
        + sub3((top & 0xFF) as i32, (left & 0xFF) as i32, (tl & 0xFF) as i32);
    if pa_minus_pb <= 0 {
        top
    } else {
        left
    }
}

#[inline]
fn predict(mode: u32, left: u32, tl: u32, top: u32, tr: u32) -> u32 {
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
pub fn inverse_predictor(t: &Transform, pixels: &mut [u32]) {
    let width = t.xsize;
    let height = t.ysize;
    if width == 0 || height == 0 {
        return;
    }
    let bits = t.bits;
    let tiles_per_row = subsample_size(width, bits);

    // Row 0: pixel (0, 0) uses ARGB_BLACK, pixels (1..width, 0) use Left.
    pixels[0] = add_pixels(pixels[0], ARGB_BLACK);
    for x in 1..width {
        pixels[x] = add_pixels(pixels[x], pixels[x - 1]);
    }

    // Rows 1..height:
    for y in 1..height {
        let row_start = y * width;
        let prev_start = row_start - width;
        // Column 0 always uses Top.
        pixels[row_start] = add_pixels(pixels[row_start], pixels[prev_start]);

        let tile_row = (y >> bits) * tiles_per_row;
        for x in 1..width {
            let mode = (t.data[tile_row + (x >> bits)] >> 8) & 0x0F;
            let left = pixels[row_start + x - 1];
            let tl = pixels[prev_start + x - 1];
            let top = pixels[prev_start + x];
            // RFC 9649 / libwebp: at x == width - 1, top[1] wraps to pixels[row_start]
            // (the already-reconstructed leftmost pixel of the current row).
            let tr = pixels[prev_start + x + 1];
            let pred = predict(mode, left, tl, top, tr);
            pixels[row_start + x] = add_pixels(pixels[row_start + x], pred);
        }
    }
}

#[inline]
fn color_transform_delta(t: i8, c: i8) -> i32 {
    ((t as i32) * (c as i32)) >> 5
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
        for (x, px) in row.iter_mut().enumerate() {
            let code = t.data[tile_row + (x >> bits)];
            let green_to_red = (code & 0xFF) as u8 as i8;
            let green_to_blue = ((code >> 8) & 0xFF) as u8 as i8;
            let red_to_blue = ((code >> 16) & 0xFF) as u8 as i8;

            let argb = *px;
            let green = ((argb >> 8) & 0xFF) as u8 as i8;
            let mut red = ((argb >> 16) & 0xFF) as i32;
            let mut blue = (argb & 0xFF) as i32;

            red = (red + color_transform_delta(green_to_red, green)) & 0xFF;
            blue += color_transform_delta(green_to_blue, green);
            blue += color_transform_delta(red_to_blue, red as u8 as i8);
            blue &= 0xFF;

            *px = (argb & 0xFF00_FF00) | ((red as u32) << 16) | (blue as u32);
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
    let palette = &t.data; // always 256 entries, unused entries are 0x0000_0000

    if width_bits == 0 {
        for px in &mut pixels[..out_w * height] {
            let idx = ((*px >> 8) & 0xFF) as usize;
            *px = palette[idx];
        }
        return;
    }

    let pixels_per_bundle = 1usize << width_bits;
    let bits_per_pixel = 8u32 >> width_bits;
    let mask = (1u32 << bits_per_pixel) - 1;

    scratch.clear();
    scratch.resize(out_w * height, 0);

    for y in 0..height {
        let src_row = &pixels[y * packed_w..(y + 1) * packed_w];
        let dst_row = &mut scratch[y * out_w..(y + 1) * out_w];
        let mut x = 0usize;
        for &packed in src_row {
            let mut bits = (packed >> 8) & 0xFF;
            let count = pixels_per_bundle.min(out_w - x);
            for slot in &mut dst_row[x..x + count] {
                *slot = palette[(bits & mask) as usize];
                bits >>= bits_per_pixel;
            }
            x += count;
        }
    }

    core::mem::swap(pixels, scratch);
}
