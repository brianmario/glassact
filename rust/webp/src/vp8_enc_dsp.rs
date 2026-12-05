//! VP8 lossy encoder DSP primitives: BT.601 BGRA -> YUV420, forward 4x4 DCT/WHT,
//! tight-buffer intra predictors, SSE, and 4x4 Hadamard SATD.
//!
//! All functions in this module are `#![forbid(unsafe_code)]` scalar references.
//! Hot kernels dispatch to NEON/SSE2 implementations in `simd_vp8_enc` when enabled.

#![forbid(unsafe_code)]

use crate::simd_vp8_enc;
use crate::vp8_tables::{
    B_DC_PRED, B_HD_PRED, B_HE_PRED, B_HU_PRED, B_LD_PRED, B_RD_PRED, B_TM_PRED, B_VE_PRED, B_VL_PRED, B_VR_PRED,
    DC_PRED, H_PRED, TM_PRED, V_PRED,
};

const YUV_FIX: i32 = 16;
const YUV_HALF: i32 = 1 << (YUV_FIX - 1);

#[inline(always)]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline(always)]
fn avg2(a: u8, b: u8) -> u8 {
    (((a as u32) + (b as u32) + 1) >> 1) as u8
}

#[inline(always)]
fn avg3(a: u8, b: u8, c: u8) -> u8 {
    (((a as u32) + 2 * (b as u32) + (c as u32) + 2) >> 2) as u8
}

/// Exact BT.601 limited-range RGB -> Y matching `libwebp` (`dsp/yuv.h`).
#[inline(always)]
pub fn rgb_to_y(r: i32, g: i32, b: i32) -> u8 {
    ((16839 * r + 33059 * g + 6420 * b + YUV_HALF + (16 << YUV_FIX)) >> YUV_FIX) as u8
}

/// Exact BT.601 limited-range 2x2 summed RGB -> U matching `libwebp` (`dsp/yuv.h`).
#[inline(always)]
pub fn rgb4_to_u(sr: i32, sg: i32, sb: i32) -> u8 {
    let u = (-9719 * sr - 19081 * sg + 28800 * sb + (YUV_HALF << 2) + (128 << (YUV_FIX + 2))) >> (YUV_FIX + 2);
    clip_u8(u)
}

/// Exact BT.601 limited-range 2x2 summed RGB -> V matching `libwebp` (`dsp/yuv.h`).
#[inline(always)]
pub fn rgb4_to_v(sr: i32, sg: i32, sb: i32) -> u8 {
    let v = (28800 * sr - 24116 * sg - 4684 * sb + (YUV_HALF << 2) + (128 << (YUV_FIX + 2))) >> (YUV_FIX + 2);
    clip_u8(v)
}

/// Scalar reference converting two BGRA rows of `width` pixels into two Y rows
/// and one subsampled U/V row (`(width + 1) / 2` chroma samples).
/// When `row1` is the same slice as `row0` (odd final row), vertical replication
/// happens automatically.
pub fn bgra_to_yuv420_row_pair_scalar(
    row0: &[u8],
    row1: &[u8],
    width: usize,
    y0: &mut [u8],
    y1: &mut [u8],
    u_out: &mut [u8],
    v_out: &mut [u8],
) {
    let pairs = width / 2;
    for p in 0..pairs {
        let o0 = p * 8;
        let b00 = row0[o0] as i32;
        let g00 = row0[o0 + 1] as i32;
        let r00 = row0[o0 + 2] as i32;
        let b01 = row0[o0 + 4] as i32;
        let g01 = row0[o0 + 5] as i32;
        let r01 = row0[o0 + 6] as i32;

        let b10 = row1[o0] as i32;
        let g10 = row1[o0 + 1] as i32;
        let r10 = row1[o0 + 2] as i32;
        let b11 = row1[o0 + 4] as i32;
        let g11 = row1[o0 + 5] as i32;
        let r11 = row1[o0 + 6] as i32;

        y0[p * 2] = rgb_to_y(r00, g00, b00);
        y0[p * 2 + 1] = rgb_to_y(r01, g01, b01);
        y1[p * 2] = rgb_to_y(r10, g10, b10);
        y1[p * 2 + 1] = rgb_to_y(r11, g11, b11);

        let sr = r00 + r01 + r10 + r11;
        let sg = g00 + g01 + g10 + g11;
        let sb = b00 + b01 + b10 + b11;
        u_out[p] = rgb4_to_u(sr, sg, sb);
        v_out[p] = rgb4_to_v(sr, sg, sb);
    }
    if (width & 1) != 0 {
        let x = pairs * 2;
        let o = x * 4;
        let b0 = row0[o] as i32;
        let g0 = row0[o + 1] as i32;
        let r0 = row0[o + 2] as i32;
        let b1 = row1[o] as i32;
        let g1 = row1[o + 1] as i32;
        let r1 = row1[o + 2] as i32;
        y0[x] = rgb_to_y(r0, g0, b0);
        y1[x] = rgb_to_y(r1, g1, b1);
        u_out[pairs] = rgb4_to_u(2 * (r0 + r1), 2 * (g0 + g1), 2 * (b0 + b1));
        v_out[pairs] = rgb4_to_v(2 * (r0 + r1), 2 * (g0 + g1), 2 * (b0 + b1));
    }
}

/// Converts strided BGRA (`width x height`) into padded planar YUV 4:2:0 (`mb_w*16 x mb_h*16`
/// luma, `mb_w*8 x mb_h*8` chroma), replicating edge pixels out to macroblock boundaries.
#[allow(clippy::too_many_arguments)]
pub fn bgra_to_yuv420_planes(
    bgra: &[u8],
    width: usize,
    height: usize,
    bytes_per_row: usize,
    y_plane: &mut [u8],
    y_stride: usize,
    u_plane: &mut [u8],
    v_plane: &mut [u8],
    uv_stride: usize,
) {
    let mb_w = (width + 15) >> 4;
    let mb_h = (height + 15) >> 4;
    let y_pad_w = mb_w * 16;
    let y_pad_h = mb_h * 16;
    let uv_w = (width + 1) >> 1;
    let uv_h = (height + 1) >> 1;
    let uv_pad_w = mb_w * 8;
    let uv_pad_h = mb_h * 8;

    let mut y = 0usize;
    let mut uv_y = 0usize;
    while y + 1 < height {
        let r0 = &bgra[y * bytes_per_row..y * bytes_per_row + width * 4];
        let r1 = &bgra[(y + 1) * bytes_per_row..(y + 1) * bytes_per_row + width * 4];
        let (y_first, y_rest) = y_plane[y * y_stride..(y + 2) * y_stride].split_at_mut(y_stride);
        let u_row = &mut u_plane[uv_y * uv_stride..uv_y * uv_stride + uv_pad_w];
        let v_row = &mut v_plane[uv_y * uv_stride..uv_y * uv_stride + uv_pad_w];
        simd_vp8_enc::bgra_to_yuv420_row_pair(r0, r1, width, y_first, y_rest, u_row, v_row);

        if width < y_pad_w {
            let last0 = y_first[width - 1];
            let last1 = y_rest[width - 1];
            y_first[width..y_pad_w].fill(last0);
            y_rest[width..y_pad_w].fill(last1);
        }
        if uv_w < uv_pad_w {
            let last_u = u_row[uv_w - 1];
            let last_v = v_row[uv_w - 1];
            u_row[uv_w..uv_pad_w].fill(last_u);
            v_row[uv_w..uv_pad_w].fill(last_v);
        }
        y += 2;
        uv_y += 1;
    }

    // Odd final row: replicate row `height - 1` vertically for chroma.
    if y < height {
        let r0 = &bgra[y * bytes_per_row..y * bytes_per_row + width * 4];
        let mut scratch_y1 = [0u8; 16];
        let y0_row = &mut y_plane[y * y_stride..y * y_stride + y_pad_w];
        let u_row = &mut u_plane[uv_y * uv_stride..uv_y * uv_stride + uv_pad_w];
        let v_row = &mut v_plane[uv_y * uv_stride..uv_y * uv_stride + uv_pad_w];
        // Process in chunks or direct scalar (single row per image).
        let pairs = width / 2;
        for p in 0..pairs {
            let o = p * 8;
            let b0 = r0[o] as i32;
            let g0 = r0[o + 1] as i32;
            let r_0 = r0[o + 2] as i32;
            let b1 = r0[o + 4] as i32;
            let g1 = r0[o + 5] as i32;
            let r_1 = r0[o + 6] as i32;
            y0_row[p * 2] = rgb_to_y(r_0, g0, b0);
            y0_row[p * 2 + 1] = rgb_to_y(r_1, g1, b1);
            u_row[p] = rgb4_to_u(2 * (r_0 + r_1), 2 * (g0 + g1), 2 * (b0 + b1));
            v_row[p] = rgb4_to_v(2 * (r_0 + r_1), 2 * (g0 + g1), 2 * (b0 + b1));
        }
        if (width & 1) != 0 {
            let x = pairs * 2;
            let o = x * 4;
            let b0 = r0[o] as i32;
            let g0 = r0[o + 1] as i32;
            let r_0 = r0[o + 2] as i32;
            y0_row[x] = rgb_to_y(r_0, g0, b0);
            u_row[pairs] = rgb4_to_u(4 * r_0, 4 * g0, 4 * b0);
            v_row[pairs] = rgb4_to_v(4 * r_0, 4 * g0, 4 * b0);
        }
        let _ = &mut scratch_y1;
        if width < y_pad_w {
            let last = y0_row[width - 1];
            y0_row[width..y_pad_w].fill(last);
        }
        if uv_w < uv_pad_w {
            let last_u = u_row[uv_w - 1];
            let last_v = v_row[uv_w - 1];
            u_row[uv_w..uv_pad_w].fill(last_u);
            v_row[uv_w..uv_pad_w].fill(last_v);
        }
    }

    // Replicate final valid luma/chroma rows down to macroblock height.
    if height < y_pad_h {
        let src_start = (height - 1) * y_stride;
        for row in height..y_pad_h {
            let dst_start = row * y_stride;
            y_plane.copy_within(src_start..src_start + y_pad_w, dst_start);
        }
    }
    if uv_h < uv_pad_h {
        let src_start = (uv_h - 1) * uv_stride;
        for row in uv_h..uv_pad_h {
            let dst_start = row * uv_stride;
            u_plane.copy_within(src_start..src_start + uv_pad_w, dst_start);
            v_plane.copy_within(src_start..src_start + uv_pad_w, dst_start);
        }
    }
}

/// Forward 4x4 VP8 DCT of `(src - pred)` for tight 4x4 blocks (`[u8; 16]`, stride 4).
#[inline]
pub fn forward_dct4x4_tight(src: &[u8; 16], pred: &[u8; 16], out: &mut [i16; 16]) {
    simd_vp8_enc::forward_dct4x4_tight(src, pred, out);
}

/// Forward 4x4 VP8 DCT of `(src - pred)` from strided buffers into `out[16]`.
/// Exact integer scale matching RFC 6386 / `vp8_dsp::inverse_dct4x4_add`.
#[inline]
pub fn forward_dct4x4(
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    pred: &[u8],
    pred_off: usize,
    pred_stride: usize,
    out: &mut [i16; 16],
) {
    simd_vp8_enc::forward_dct4x4(src, src_off, src_stride, pred, pred_off, pred_stride, out);
}

/// Scalar reference for `forward_dct4x4`.
pub fn forward_dct4x4_scalar(
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    pred: &[u8],
    pred_off: usize,
    pred_stride: usize,
    out: &mut [i16; 16],
) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let s = src_off + i * src_stride;
        let p = pred_off + i * pred_stride;
        let d0 = src[s] as i32 - pred[p] as i32;
        let d1 = src[s + 1] as i32 - pred[p + 1] as i32;
        let d2 = src[s + 2] as i32 - pred[p + 2] as i32;
        let d3 = src[s + 3] as i32 - pred[p + 3] as i32;
        let a0 = d0 + d3;
        let a1 = d1 + d2;
        let a2 = d1 - d2;
        let a3 = d0 - d3;
        tmp[i * 4] = (a0 + a1) * 8;
        tmp[i * 4 + 1] = (a2 * 2217 + a3 * 5352 + 1812) >> 9;
        tmp[i * 4 + 2] = (a0 - a1) * 8;
        tmp[i * 4 + 3] = (a3 * 2217 - a2 * 5352 + 937) >> 9;
    }
    for i in 0..4 {
        let a0 = tmp[i] + tmp[12 + i];
        let a1 = tmp[4 + i] + tmp[8 + i];
        let a2 = tmp[4 + i] - tmp[8 + i];
        let a3 = tmp[i] - tmp[12 + i];
        out[i] = ((a0 + a1 + 7) >> 4) as i16;
        out[4 + i] = (((a2 * 2217 + a3 * 5352 + 12000) >> 16) + i32::from(a3 != 0)) as i16;
        out[8 + i] = ((a0 - a1 + 7) >> 4) as i16;
        out[12 + i] = ((a3 * 2217 - a2 * 5352 + 51000) >> 16) as i16;
    }
}

/// Forward 4x4 Walsh-Hadamard transform of the 16 luma DC values (`dcs[0..16]` in raster order).
/// Exact dual of `vp8_dsp::inverse_wht4x4`.
#[inline]
pub fn forward_wht4x4(dcs: &[i16; 16], out: &mut [i16; 16]) {
    simd_vp8_enc::forward_wht4x4(dcs, out);
}

/// Scalar reference for `forward_wht4x4`.
pub fn forward_wht4x4_scalar(dcs: &[i16; 16], out: &mut [i16; 16]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let base = i * 4;
        let a0 = dcs[base] as i32 + dcs[base + 2] as i32;
        let a1 = dcs[base + 1] as i32 + dcs[base + 3] as i32;
        let a2 = dcs[base + 1] as i32 - dcs[base + 3] as i32;
        let a3 = dcs[base] as i32 - dcs[base + 2] as i32;
        tmp[base] = a0 + a1;
        tmp[base + 1] = a3 + a2;
        tmp[base + 2] = a3 - a2;
        tmp[base + 3] = a0 - a1;
    }
    for i in 0..4 {
        let a0 = tmp[i] + tmp[8 + i];
        let a1 = tmp[4 + i] + tmp[12 + i];
        let a2 = tmp[4 + i] - tmp[12 + i];
        let a3 = tmp[i] - tmp[8 + i];
        out[i] = ((a0 + a1) >> 1) as i16;
        out[4 + i] = ((a3 + a2) >> 1) as i16;
        out[8 + i] = ((a3 - a2) >> 1) as i16;
        out[12 + i] = ((a0 - a1) >> 1) as i16;
    }
}

/// Sum of squared errors between two tight 4x4 blocks (`[u8; 16]`).
#[inline]
pub fn sse4x4(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    simd_vp8_enc::sse4x4(a, b)
}

/// Scalar reference for `sse4x4`.
#[inline]
pub fn sse4x4_scalar(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    let mut sum = 0u32;
    for i in 0..16 {
        let d = a[i] as i32 - b[i] as i32;
        sum += (d * d) as u32;
    }
    sum
}

/// Sum of squared errors between two tight 8x8 blocks (`[u8; 64]`).
#[inline]
pub fn sse8x8(a: &[u8; 64], b: &[u8; 64]) -> u32 {
    simd_vp8_enc::sse8x8(a, b)
}

/// Scalar reference for `sse8x8`.
pub fn sse8x8_scalar(a: &[u8; 64], b: &[u8; 64]) -> u32 {
    let mut sum = 0u32;
    for i in 0..64 {
        let d = a[i] as i32 - b[i] as i32;
        sum += (d * d) as u32;
    }
    sum
}

/// Sum of squared errors between two tight 16x16 blocks (`[u8; 256]`).
#[inline]
pub fn sse16x16(a: &[u8; 256], b: &[u8; 256]) -> u32 {
    simd_vp8_enc::sse16x16(a, b)
}

/// Scalar reference for `sse16x16`.
pub fn sse16x16_scalar(a: &[u8; 256], b: &[u8; 256]) -> u32 {
    let mut sum = 0u32;
    for i in 0..256 {
        let d = a[i] as i32 - b[i] as i32;
        sum += (d * d) as u32;
    }
    sum
}

/// DC-invariant AC variance (`sum(d^2) - (sum(d)^2 >> 8)`) between two tight 16x16 blocks.
/// Ideal for I16x16 mode pre-screening because a constant DC offset is absorbed cheaply by Y2.
#[inline]
pub fn ac_sse16x16(a: &[u8; 256], b: &[u8; 256]) -> u32 {
    simd_vp8_enc::ac_sse16x16(a, b)
}

/// Scalar reference for `ac_sse16x16`.
pub fn ac_sse16x16_scalar(a: &[u8; 256], b: &[u8; 256]) -> u32 {
    let mut sse = 0u32;
    let mut sum = 0i32;
    for i in 0..256 {
        let d = a[i] as i32 - b[i] as i32;
        sse += (d * d) as u32;
        sum += d;
    }
    let dc = (((sum as i64) * (sum as i64)) >> 8) as u32;
    sse.saturating_sub(dc)
}

/// 4x4 Hadamard transform SAD (SATD) between two tight 4x4 blocks (`[u8; 16]`).
/// Fast frequency-weighted distortion estimate for intra mode pre-screening.
#[inline]
pub fn satd4x4(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    simd_vp8_enc::satd4x4(a, b)
}

/// Computes `satd4x4(src, &preds[m])` for all 10 Intra4 prediction modes in one batched pass.
#[inline]
pub fn satd4x4_all10(src: &[u8; 16], preds: &[[u8; 16]; 10]) -> [u32; 10] {
    simd_vp8_enc::satd4x4_all10(src, preds)
}

/// Scalar reference for `satd4x4_all10`.
pub fn satd4x4_all10_scalar(src: &[u8; 16], preds: &[[u8; 16]; 10]) -> [u32; 10] {
    core::array::from_fn(|m| satd4x4_scalar(src, &preds[m]))
}

/// Scalar reference for `satd4x4`.
pub fn satd4x4_scalar(a: &[u8; 16], b: &[u8; 16]) -> u32 {
    let mut tmp = [0i32; 16];
    for r in 0..4 {
        let o = r * 4;
        let d0 = a[o] as i32 - b[o] as i32;
        let d1 = a[o + 1] as i32 - b[o + 1] as i32;
        let d2 = a[o + 2] as i32 - b[o + 2] as i32;
        let d3 = a[o + 3] as i32 - b[o + 3] as i32;
        let a0 = d0 + d2;
        let a1 = d1 + d3;
        let a2 = d1 - d3;
        let a3 = d0 - d2;
        tmp[o] = a0 + a1;
        tmp[o + 1] = a3 + a2;
        tmp[o + 2] = a3 - a2;
        tmp[o + 3] = a0 - a1;
    }
    let mut sum = 0u32;
    for c in 0..4 {
        let a0 = tmp[c] + tmp[8 + c];
        let a1 = tmp[4 + c] + tmp[12 + c];
        let a2 = tmp[4 + c] - tmp[12 + c];
        let a3 = tmp[c] - tmp[8 + c];
        sum += (a0 + a1).unsigned_abs();
        sum += (a3 + a2).unsigned_abs();
        sum += (a3 - a2).unsigned_abs();
        sum += (a0 - a1).unsigned_abs();
    }
    (sum + 1) >> 1
}

/// Tight 16x16 luma intra prediction into `out[256]` (stride 16).
/// Bit-exact with `vp8_dsp::predict_16x16`.
pub fn predict_16x16_tight(
    mode: u8,
    has_top: bool,
    has_left: bool,
    top: &[u8; 16],
    left: &[u8; 16],
    tl: u8,
    out: &mut [u8; 256],
) {
    match mode {
        DC_PRED => {
            let val = match (has_top, has_left) {
                (true, true) => {
                    let mut sum = 16u32;
                    for i in 0..16 {
                        sum += top[i] as u32 + left[i] as u32;
                    }
                    (sum >> 5) as u8
                }
                (true, false) => {
                    let mut sum = 8u32;
                    for &t in top {
                        sum += t as u32;
                    }
                    (sum >> 4) as u8
                }
                (false, true) => {
                    let mut sum = 8u32;
                    for &l in left {
                        sum += l as u32;
                    }
                    (sum >> 4) as u8
                }
                (false, false) => 128,
            };
            out.fill(val);
        }
        V_PRED => {
            for y in 0..16 {
                out[y * 16..y * 16 + 16].copy_from_slice(top);
            }
        }
        H_PRED => {
            for y in 0..16 {
                out[y * 16..y * 16 + 16].fill(left[y]);
            }
        }
        TM_PRED => {
            simd_vp8_enc::predict_16x16_tm(top, left, tl, out);
        }
        _ => {}
    }
}

/// Scalar reference for tight 16x16 TM prediction.
pub fn predict_16x16_tm_scalar(top: &[u8; 16], left: &[u8; 16], tl: u8, out: &mut [u8; 256]) {
    let tli = tl as i32;
    for (y, &l) in left.iter().enumerate() {
        let li = l as i32 - tli;
        let row = y * 16;
        for (x, &t) in top.iter().enumerate() {
            out[row + x] = clip_u8(t as i32 + li);
        }
    }
}

/// Tight 8x8 chroma intra prediction into `out[64]` (stride 8).
/// Bit-exact with `vp8_dsp::predict_8x8`.
pub fn predict_8x8_tight(
    mode: u8,
    has_top: bool,
    has_left: bool,
    top: &[u8; 8],
    left: &[u8; 8],
    tl: u8,
    out: &mut [u8; 64],
) {
    match mode {
        DC_PRED => {
            let val = match (has_top, has_left) {
                (true, true) => {
                    let mut sum = 8u32;
                    for i in 0..8 {
                        sum += top[i] as u32 + left[i] as u32;
                    }
                    (sum >> 4) as u8
                }
                (true, false) => {
                    let mut sum = 4u32;
                    for &t in top {
                        sum += t as u32;
                    }
                    (sum >> 3) as u8
                }
                (false, true) => {
                    let mut sum = 4u32;
                    for &l in left {
                        sum += l as u32;
                    }
                    (sum >> 3) as u8
                }
                (false, false) => 128,
            };
            out.fill(val);
        }
        V_PRED => {
            for y in 0..8 {
                out[y * 8..y * 8 + 8].copy_from_slice(top);
            }
        }
        H_PRED => {
            for y in 0..8 {
                out[y * 8..y * 8 + 8].fill(left[y]);
            }
        }
        TM_PRED => {
            simd_vp8_enc::predict_8x8_tm(top, left, tl, out);
        }
        _ => {}
    }
}

/// Scalar reference for tight 8x8 TM prediction.
pub fn predict_8x8_tm_scalar(top: &[u8; 8], left: &[u8; 8], tl: u8, out: &mut [u8; 64]) {
    let tli = tl as i32;
    for (y, &l) in left.iter().enumerate() {
        let li = l as i32 - tli;
        let row = y * 8;
        for (x, &t) in top.iter().enumerate() {
            out[row + x] = clip_u8(t as i32 + li);
        }
    }
}

/// Neighbor pixels for a 4x4 subblock.
#[derive(Clone, Copy)]
pub struct Neighbors4x4 {
    pub tl: u8,
    pub top: [u8; 4],
    pub tr: [u8; 4],
    pub left: [u8; 4],
}

/// Tight 4x4 luma intra prediction into `out[16]` (stride 4).
/// Bit-exact with `vp8_dsp::predict_4x4`.
#[inline]
pub fn predict_4x4_tight(mode: u8, nb: &Neighbors4x4, out: &mut [u8; 16]) {
    let x_tl = nb.tl;
    let [a, b, c, d] = nb.top;
    let [e, f, g, h] = nb.tr;
    let [i, j, k, l] = nb.left;

    match mode {
        B_DC_PRED => {
            let sum = (a as u32)
                + (b as u32)
                + (c as u32)
                + (d as u32)
                + (i as u32)
                + (j as u32)
                + (k as u32)
                + (l as u32)
                + 4;
            out.fill((sum >> 3) as u8);
        }
        B_TM_PRED => {
            let tl = x_tl as i32;
            let ta = a as i32 - tl;
            let tb = b as i32 - tl;
            let tc = c as i32 - tl;
            let td = d as i32 - tl;
            let lefts = [i as i32, j as i32, k as i32, l as i32];
            for (r, &lv) in lefts.iter().enumerate() {
                let o = r * 4;
                out[o] = clip_u8(lv + ta);
                out[o + 1] = clip_u8(lv + tb);
                out[o + 2] = clip_u8(lv + tc);
                out[o + 3] = clip_u8(lv + td);
            }
        }
        B_VE_PRED => {
            let row = [avg3(x_tl, a, b), avg3(a, b, c), avg3(b, c, d), avg3(c, d, e)];
            out[0..4].copy_from_slice(&row);
            out[4..8].copy_from_slice(&row);
            out[8..12].copy_from_slice(&row);
            out[12..16].copy_from_slice(&row);
        }
        B_HE_PRED => {
            out[0..4].fill(avg3(x_tl, i, j));
            out[4..8].fill(avg3(i, j, k));
            out[8..12].fill(avg3(j, k, l));
            out[12..16].fill(avg3(k, l, l));
        }
        B_RD_PRED => {
            let v0 = avg3(j, k, l);
            let v1 = avg3(i, j, k);
            let v2 = avg3(x_tl, i, j);
            let v3 = avg3(a, x_tl, i);
            let v4 = avg3(b, a, x_tl);
            let v5 = avg3(c, b, a);
            let v6 = avg3(d, c, b);
            *out = [v3, v4, v5, v6, v2, v3, v4, v5, v1, v2, v3, v4, v0, v1, v2, v3];
        }
        B_VR_PRED => {
            let d0 = avg2(x_tl, a);
            let d1 = avg2(a, b);
            let d2 = avg2(b, c);
            let d3 = avg2(c, d);
            let e0 = avg3(i, x_tl, a);
            let e1 = avg3(x_tl, a, b);
            let e2 = avg3(a, b, c);
            let e3 = avg3(b, c, d);
            *out = [
                d0,
                d1,
                d2,
                d3,
                e0,
                e1,
                e2,
                e3,
                avg3(j, i, x_tl),
                d0,
                d1,
                d2,
                avg3(k, j, i),
                e0,
                e1,
                e2,
            ];
        }
        B_LD_PRED => {
            let v0 = avg3(a, b, c);
            let v1 = avg3(b, c, d);
            let v2 = avg3(c, d, e);
            let v3 = avg3(d, e, f);
            let v4 = avg3(e, f, g);
            let v5 = avg3(f, g, h);
            let v6 = avg3(g, h, h);
            *out = [v0, v1, v2, v3, v1, v2, v3, v4, v2, v3, v4, v5, v3, v4, v5, v6];
        }
        B_VL_PRED => {
            let d0 = avg2(a, b);
            let d1 = avg2(b, c);
            let d2 = avg2(c, d);
            let d3 = avg2(d, e);
            let e0 = avg3(a, b, c);
            let e1 = avg3(b, c, d);
            let e2 = avg3(c, d, e);
            let e3 = avg3(d, e, f);
            *out = [
                d0,
                d1,
                d2,
                d3,
                e0,
                e1,
                e2,
                e3,
                d1,
                d2,
                d3,
                avg3(e, f, g),
                e1,
                e2,
                e3,
                avg3(f, g, h),
            ];
        }
        B_HD_PRED => {
            let d0 = avg2(i, x_tl);
            let d1 = avg2(j, i);
            let d2 = avg2(k, j);
            let d3 = avg2(l, k);
            let e0 = avg3(i, x_tl, a);
            let e1 = avg3(j, i, x_tl);
            let e2 = avg3(k, j, i);
            let e3 = avg3(l, k, j);
            *out = [
                d0,
                e0,
                avg3(x_tl, a, b),
                avg3(a, b, c),
                d1,
                e1,
                d0,
                e0,
                d2,
                e2,
                d1,
                e1,
                d3,
                e3,
                d2,
                e2,
            ];
        }
        B_HU_PRED => {
            let d0 = avg2(i, j);
            let d1 = avg2(j, k);
            let d2 = avg2(k, l);
            let e0 = avg3(i, j, k);
            let e1 = avg3(j, k, l);
            let e2 = avg3(k, l, l);
            *out = [d0, e0, d1, e1, d1, e1, d2, e2, d2, e2, l, l, l, l, l, l];
        }
        _ => {}
    }
}

/// Generates all 10 RFC 6386 4x4 intra predictions at once, sharing every common
/// `avg2`/`avg3` filter term across modes. Bit-exact with `predict_4x4_tight`.
pub fn predict_all_4x4(nb: &Neighbors4x4, out: &mut [[u8; 16]; 10]) {
    let x = nb.tl;
    let [a, b, c, d] = nb.top;
    let [e, f, g, h] = nb.tr;
    let [i, j, k, l] = nb.left;

    // Shared 2-tap and 3-tap filtered edge values.
    let ab2 = avg2(a, b);
    let bc2 = avg2(b, c);
    let cd2 = avg2(c, d);
    let de2 = avg2(d, e);
    let xa2 = avg2(x, a);
    let ix2 = avg2(i, x);
    let ji2 = avg2(j, i);
    let kj2 = avg2(k, j);
    let lk2 = avg2(l, k);

    let xab = avg3(x, a, b);
    let abc = avg3(a, b, c);
    let bcd = avg3(b, c, d);
    let cde = avg3(c, d, e);
    let def = avg3(d, e, f);
    let efg = avg3(e, f, g);
    let fgh = avg3(f, g, h);
    let ghh = avg3(g, h, h);

    let ixa = avg3(i, x, a);
    let jix = avg3(j, i, x);
    let kji = avg3(k, j, i);
    let lkj = avg3(l, k, j);
    let kll = avg3(k, l, l);

    // 0: B_DC_PRED
    let dc = ((a as u32 + b as u32 + c as u32 + d as u32 + i as u32 + j as u32 + k as u32 + l as u32 + 4) >> 3) as u8;
    out[B_DC_PRED as usize].fill(dc);

    // 1: B_TM_PRED
    let tl = x as i32;
    let ta = a as i32 - tl;
    let tb = b as i32 - tl;
    let tc = c as i32 - tl;
    let td = d as i32 - tl;
    let tm = &mut out[B_TM_PRED as usize];
    let lefts = [i as i32, j as i32, k as i32, l as i32];
    for (r, &lv) in lefts.iter().enumerate() {
        let o = r * 4;
        tm[o] = clip_u8(lv + ta);
        tm[o + 1] = clip_u8(lv + tb);
        tm[o + 2] = clip_u8(lv + tc);
        tm[o + 3] = clip_u8(lv + td);
    }

    // 2: B_VE_PRED
    out[B_VE_PRED as usize] = [
        xab, abc, bcd, cde, xab, abc, bcd, cde, xab, abc, bcd, cde, xab, abc, bcd, cde,
    ];

    // 3: B_HE_PRED
    out[B_HE_PRED as usize] = [
        jix, jix, jix, jix, kji, kji, kji, kji, lkj, lkj, lkj, lkj, kll, kll, kll, kll,
    ];

    // 4: B_RD_PRED
    out[B_RD_PRED as usize] = [
        ixa, xab, abc, bcd, jix, ixa, xab, abc, kji, jix, ixa, xab, lkj, kji, jix, ixa,
    ];

    // 5: B_VR_PRED
    out[B_VR_PRED as usize] = [
        xa2, ab2, bc2, cd2, ixa, xab, abc, bcd, jix, xa2, ab2, bc2, kji, ixa, xab, abc,
    ];

    // 6: B_LD_PRED
    out[B_LD_PRED as usize] = [
        abc, bcd, cde, def, bcd, cde, def, efg, cde, def, efg, fgh, def, efg, fgh, ghh,
    ];

    // 7: B_VL_PRED
    out[B_VL_PRED as usize] = [
        ab2, bc2, cd2, de2, abc, bcd, cde, def, bc2, cd2, de2, efg, bcd, cde, def, fgh,
    ];

    // 8: B_HD_PRED
    out[B_HD_PRED as usize] = [
        ix2, ixa, xab, abc, ji2, jix, ix2, ixa, kj2, kji, ji2, jix, lk2, lkj, kj2, kji,
    ];

    // 9: B_HU_PRED
    out[B_HU_PRED as usize] = [
        ji2, kji, kj2, lkj, kj2, lkj, lk2, kll, lk2, kll, l, l, l, l, l, l,
    ];
}
