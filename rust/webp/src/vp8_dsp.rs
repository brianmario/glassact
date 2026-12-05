//! VP8 inverse transforms (iWHT, iDCT) and intra predictors (RFC 6386 §12, §14).

#![forbid(unsafe_code)]

use crate::simd_vp8_dsp;
use crate::vp8_tables::{
    B_DC_PRED, B_HD_PRED, B_HE_PRED, B_HU_PRED, B_LD_PRED, B_RD_PRED, B_TM_PRED, B_VE_PRED, B_VL_PRED, B_VR_PRED,
    DC_PRED, H_PRED, TM_PRED, V_PRED,
};

#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn avg2(a: u8, b: u8) -> u8 {
    (((a as u32) + (b as u32) + 1) >> 1) as u8
}

#[inline]
fn avg3(a: u8, b: u8, c: u8) -> u8 {
    (((a as u32) + 2 * (b as u32) + (c as u32) + 2) >> 2) as u8
}

/// Exact RFC 6386 §14.3 4x4 inverse Walsh-Hadamard transform (Y2 block).
/// Writes the 16 DC outputs into `y_coeffs[k * 16]` for `k in 0..16`.
pub fn inverse_wht4x4(input: &[i16; 16], y_coeffs: &mut [i16; 256]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let a0 = input[i] as i32 + input[12 + i] as i32;
        let a1 = input[4 + i] as i32 + input[8 + i] as i32;
        let a2 = input[4 + i] as i32 - input[8 + i] as i32;
        let a3 = input[i] as i32 - input[12 + i] as i32;
        tmp[i] = a0 + a1;
        tmp[8 + i] = a0 - a1;
        tmp[4 + i] = a3 + a2;
        tmp[12 + i] = a3 - a2;
    }
    for i in 0..4 {
        let dc = tmp[i * 4] + 3;
        let a0 = dc + tmp[3 + i * 4];
        let a1 = tmp[1 + i * 4] + tmp[2 + i * 4];
        let a2 = tmp[1 + i * 4] - tmp[2 + i * 4];
        let a3 = dc - tmp[3 + i * 4];
        let base = i * 64;
        y_coeffs[base] = ((a0 + a1) >> 3) as i16;
        y_coeffs[base + 16] = ((a3 + a2) >> 3) as i16;
        y_coeffs[base + 32] = ((a0 - a1) >> 3) as i16;
        y_coeffs[base + 48] = ((a3 - a2) >> 3) as i16;
    }
}

#[inline]
fn mul1(a: i32) -> i32 {
    a.wrapping_add(a.wrapping_mul(20091) >> 16)
}

#[inline]
fn mul2(a: i32) -> i32 {
    a.wrapping_mul(35468) >> 16
}

/// Exact RFC 6386 §14.4 4x4 inverse DCT added in place to `dst` at `offset` with `stride`.
#[inline]
pub fn inverse_dct4x4_add(input: &[i16; 16], dst: &mut [u8], offset: usize, stride: usize) {
    simd_vp8_dsp::inverse_dct4x4_add(input, dst, offset, stride);
}

/// Scalar reference for `inverse_dct4x4_add` (kept for SIMD verification tests).
pub fn inverse_dct4x4_add_scalar(input: &[i16; 16], dst: &mut [u8], offset: usize, stride: usize) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let i0 = input[i] as i32;
        let i4 = input[4 + i] as i32;
        let i8 = input[8 + i] as i32;
        let i12 = input[12 + i] as i32;
        let a = i0.wrapping_add(i8);
        let b = i0.wrapping_sub(i8);
        let c = mul2(i4).wrapping_sub(mul1(i12));
        let d = mul1(i4).wrapping_add(mul2(i12));
        tmp[i * 4] = a.wrapping_add(d);
        tmp[i * 4 + 1] = b.wrapping_add(c);
        tmp[i * 4 + 2] = b.wrapping_sub(c);
        tmp[i * 4 + 3] = a.wrapping_sub(d);
    }
    for y in 0..4 {
        let dc = tmp[y].wrapping_add(4);
        let a = dc.wrapping_add(tmp[8 + y]);
        let b = dc.wrapping_sub(tmp[8 + y]);
        let c = mul2(tmp[4 + y]).wrapping_sub(mul1(tmp[12 + y]));
        let d = mul1(tmp[4 + y]).wrapping_add(mul2(tmp[12 + y]));
        let row = offset + y * stride;
        dst[row] = clip_u8((dst[row] as i32).wrapping_add(a.wrapping_add(d) >> 3));
        dst[row + 1] = clip_u8((dst[row + 1] as i32).wrapping_add(b.wrapping_add(c) >> 3));
        dst[row + 2] = clip_u8((dst[row + 2] as i32).wrapping_add(b.wrapping_sub(c) >> 3));
        dst[row + 3] = clip_u8((dst[row + 3] as i32).wrapping_add(a.wrapping_sub(d) >> 3));
    }
}

/// Fast DC-only 4x4 inverse DCT add when only `input[0]` is non-zero.
#[inline]
pub fn inverse_dct4x4_dc_add(dc_val: i16, dst: &mut [u8], offset: usize, stride: usize) {
    simd_vp8_dsp::inverse_dct4x4_dc_add(dc_val, dst, offset, stride);
}

/// Scalar reference for `inverse_dct4x4_dc_add`.
pub fn inverse_dct4x4_dc_add_scalar(dc_val: i16, dst: &mut [u8], offset: usize, stride: usize) {
    let delta = (dc_val as i32 + 4) >> 3;
    for y in 0..4 {
        let row = offset + y * stride;
        for x in 0..4 {
            dst[row + x] = clip_u8(dst[row + x] as i32 + delta);
        }
    }
}

/// 16x16 luma intra prediction into `buf` at `offset` with `stride`.
#[inline]
pub fn predict_16x16(mode: u8, has_top: bool, has_left: bool, buf: &mut [u8], offset: usize, stride: usize) {
    simd_vp8_dsp::predict_16x16(mode, has_top, has_left, buf, offset, stride);
}

/// Scalar reference for `predict_16x16`.
pub fn predict_16x16_scalar(mode: u8, has_top: bool, has_left: bool, buf: &mut [u8], offset: usize, stride: usize) {
    match mode {
        DC_PRED => {
            let val = match (has_top, has_left) {
                (true, true) => {
                    let mut sum = 16u32;
                    for i in 0..16 {
                        sum += buf[offset - stride + i] as u32;
                        sum += buf[offset + i * stride - 1] as u32;
                    }
                    (sum >> 5) as u8
                }
                (true, false) => {
                    let mut sum = 8u32;
                    for i in 0..16 {
                        sum += buf[offset - stride + i] as u32;
                    }
                    (sum >> 4) as u8
                }
                (false, true) => {
                    let mut sum = 8u32;
                    for i in 0..16 {
                        sum += buf[offset + i * stride - 1] as u32;
                    }
                    (sum >> 4) as u8
                }
                (false, false) => 128,
            };
            for y in 0..16 {
                let row = offset + y * stride;
                buf[row..row + 16].fill(val);
            }
        }
        V_PRED => {
            let mut top = [0u8; 16];
            top.copy_from_slice(&buf[offset - stride..offset - stride + 16]);
            for y in 0..16 {
                let row = offset + y * stride;
                buf[row..row + 16].copy_from_slice(&top);
            }
        }
        H_PRED => {
            for y in 0..16 {
                let row = offset + y * stride;
                let left = buf[row - 1];
                buf[row..row + 16].fill(left);
            }
        }
        TM_PRED => {
            let tl = buf[offset - stride - 1] as i32;
            let mut top = [0u8; 16];
            top.copy_from_slice(&buf[offset - stride..offset - stride + 16]);
            for y in 0..16 {
                let row = offset + y * stride;
                let left = buf[row - 1] as i32;
                for x in 0..16 {
                    buf[row + x] = clip_u8(left + top[x] as i32 - tl);
                }
            }
        }
        _ => {}
    }
}

/// 8x8 chroma intra prediction into `buf` at `offset` with `stride`.
#[inline]
pub fn predict_8x8(mode: u8, has_top: bool, has_left: bool, buf: &mut [u8], offset: usize, stride: usize) {
    simd_vp8_dsp::predict_8x8(mode, has_top, has_left, buf, offset, stride);
}

/// Scalar reference for `predict_8x8`.
pub fn predict_8x8_scalar(mode: u8, has_top: bool, has_left: bool, buf: &mut [u8], offset: usize, stride: usize) {
    match mode {
        DC_PRED => {
            let val = match (has_top, has_left) {
                (true, true) => {
                    let mut sum = 8u32;
                    for i in 0..8 {
                        sum += buf[offset - stride + i] as u32;
                        sum += buf[offset + i * stride - 1] as u32;
                    }
                    (sum >> 4) as u8
                }
                (true, false) => {
                    let mut sum = 4u32;
                    for i in 0..8 {
                        sum += buf[offset - stride + i] as u32;
                    }
                    (sum >> 3) as u8
                }
                (false, true) => {
                    let mut sum = 4u32;
                    for i in 0..8 {
                        sum += buf[offset + i * stride - 1] as u32;
                    }
                    (sum >> 3) as u8
                }
                (false, false) => 128,
            };
            for y in 0..8 {
                let row = offset + y * stride;
                buf[row..row + 8].fill(val);
            }
        }
        V_PRED => {
            let mut top = [0u8; 8];
            top.copy_from_slice(&buf[offset - stride..offset - stride + 8]);
            for y in 0..8 {
                let row = offset + y * stride;
                buf[row..row + 8].copy_from_slice(&top);
            }
        }
        H_PRED => {
            for y in 0..8 {
                let row = offset + y * stride;
                let left = buf[row - 1];
                buf[row..row + 8].fill(left);
            }
        }
        TM_PRED => {
            let tl = buf[offset - stride - 1] as i32;
            let mut top = [0u8; 8];
            top.copy_from_slice(&buf[offset - stride..offset - stride + 8]);
            for y in 0..8 {
                let row = offset + y * stride;
                let left = buf[row - 1] as i32;
                for x in 0..8 {
                    buf[row + x] = clip_u8(left + top[x] as i32 - tl);
                }
            }
        }
        _ => {}
    }
}

/// All 10 RFC 6386 4x4 luma intra predictors into `buf` at `offset` with `stride`.
/// Requires 1 top-left (`offset - stride - 1`), 4 top (`offset - stride .. +4`),
/// 4 top-right (`tr`), and 4 left (`offset - 1 + (0..4)*stride`) neighbor samples.
pub fn predict_4x4(mode: u8, buf: &mut [u8], offset: usize, stride: usize, tr: [u8; 4]) {
    let x_tl = buf[offset - stride - 1];
    let a = buf[offset - stride];
    let b = buf[offset - stride + 1];
    let c = buf[offset - stride + 2];
    let d = buf[offset - stride + 3];
    let e = tr[0];
    let f = tr[1];
    let g = tr[2];
    let h = tr[3];

    let i = buf[offset - 1];
    let j = buf[offset + stride - 1];
    let k = buf[offset + 2 * stride - 1];
    let l = buf[offset + 3 * stride - 1];

    let mut set = |px: usize, py: usize, v: u8| {
        buf[offset + py * stride + px] = v;
    };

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
            let dc = (sum >> 3) as u8;
            for py in 0..4 {
                let row = offset + py * stride;
                buf[row..row + 4].fill(dc);
            }
        }
        B_TM_PRED => {
            let tl = x_tl as i32;
            let top = [a as i32, b as i32, c as i32, d as i32];
            let left = [i as i32, j as i32, k as i32, l as i32];
            for (py, &lv) in left.iter().enumerate() {
                for (px, &tv) in top.iter().enumerate() {
                    set(px, py, clip_u8(lv + tv - tl));
                }
            }
        }
        B_VE_PRED => {
            let vals = [avg3(x_tl, a, b), avg3(a, b, c), avg3(b, c, d), avg3(c, d, e)];
            for py in 0..4 {
                let row = offset + py * stride;
                buf[row..row + 4].copy_from_slice(&vals);
            }
        }
        B_HE_PRED => {
            let rows = [avg3(x_tl, i, j), avg3(i, j, k), avg3(j, k, l), avg3(k, l, l)];
            for (py, &v) in rows.iter().enumerate() {
                let row = offset + py * stride;
                buf[row..row + 4].fill(v);
            }
        }
        B_RD_PRED => {
            let v0 = avg3(j, k, l);
            let v1 = avg3(i, j, k);
            let v2 = avg3(x_tl, i, j);
            let v3 = avg3(a, x_tl, i);
            let v4 = avg3(b, a, x_tl);
            let v5 = avg3(c, b, a);
            let v6 = avg3(d, c, b);
            set(0, 3, v0);
            set(1, 3, v1);
            set(0, 2, v1);
            set(2, 3, v2);
            set(1, 2, v2);
            set(0, 1, v2);
            set(3, 3, v3);
            set(2, 2, v3);
            set(1, 1, v3);
            set(0, 0, v3);
            set(3, 2, v4);
            set(2, 1, v4);
            set(1, 0, v4);
            set(3, 1, v5);
            set(2, 0, v5);
            set(3, 0, v6);
        }
        B_VR_PRED => {
            let d0 = avg2(x_tl, a);
            let d1 = avg2(a, b);
            let d2 = avg2(b, c);
            let d3 = avg2(c, d);
            set(0, 0, d0);
            set(1, 2, d0);
            set(1, 0, d1);
            set(2, 2, d1);
            set(2, 0, d2);
            set(3, 2, d2);
            set(3, 0, d3);

            set(0, 3, avg3(k, j, i));
            set(0, 2, avg3(j, i, x_tl));
            let e0 = avg3(i, x_tl, a);
            let e1 = avg3(x_tl, a, b);
            let e2 = avg3(a, b, c);
            set(0, 1, e0);
            set(1, 3, e0);
            set(1, 1, e1);
            set(2, 3, e1);
            set(2, 1, e2);
            set(3, 3, e2);
            set(3, 1, avg3(b, c, d));
        }
        B_LD_PRED => {
            let v0 = avg3(a, b, c);
            let v1 = avg3(b, c, d);
            let v2 = avg3(c, d, e);
            let v3 = avg3(d, e, f);
            let v4 = avg3(e, f, g);
            let v5 = avg3(f, g, h);
            let v6 = avg3(g, h, h);
            set(0, 0, v0);
            set(1, 0, v1);
            set(0, 1, v1);
            set(2, 0, v2);
            set(1, 1, v2);
            set(0, 2, v2);
            set(3, 0, v3);
            set(2, 1, v3);
            set(1, 2, v3);
            set(0, 3, v3);
            set(3, 1, v4);
            set(2, 2, v4);
            set(1, 3, v4);
            set(3, 2, v5);
            set(2, 3, v5);
            set(3, 3, v6);
        }
        B_VL_PRED => {
            let d1 = avg2(b, c);
            let d2 = avg2(c, d);
            let d3 = avg2(d, e);
            set(0, 0, avg2(a, b));
            set(1, 0, d1);
            set(0, 2, d1);
            set(2, 0, d2);
            set(1, 2, d2);
            set(3, 0, d3);
            set(2, 2, d3);

            let e1 = avg3(b, c, d);
            let e2 = avg3(c, d, e);
            let e3 = avg3(d, e, f);
            set(0, 1, avg3(a, b, c));
            set(1, 1, e1);
            set(0, 3, e1);
            set(2, 1, e2);
            set(1, 3, e2);
            set(3, 1, e3);
            set(2, 3, e3);
            set(3, 2, avg3(e, f, g));
            set(3, 3, avg3(f, g, h));
        }
        B_HD_PRED => {
            let d0 = avg2(i, x_tl);
            let d1 = avg2(j, i);
            let d2 = avg2(k, j);
            set(0, 0, d0);
            set(2, 1, d0);
            set(0, 1, d1);
            set(2, 2, d1);
            set(0, 2, d2);
            set(2, 3, d2);
            set(0, 3, avg2(l, k));

            let e0 = avg3(i, x_tl, a);
            let e1 = avg3(j, i, x_tl);
            let e2 = avg3(k, j, i);
            set(3, 0, avg3(a, b, c));
            set(2, 0, avg3(x_tl, a, b));
            set(1, 0, e0);
            set(3, 1, e0);
            set(1, 1, e1);
            set(3, 2, e1);
            set(1, 2, e2);
            set(3, 3, e2);
            set(1, 3, avg3(l, k, j));
        }
        B_HU_PRED => {
            let d1 = avg2(j, k);
            let d2 = avg2(k, l);
            let e1 = avg3(j, k, l);
            let e2 = avg3(k, l, l);
            set(0, 0, avg2(i, j));
            set(2, 0, d1);
            set(0, 1, d1);
            set(2, 1, d2);
            set(0, 2, d2);
            set(1, 0, avg3(i, j, k));
            set(3, 0, e1);
            set(1, 1, e1);
            set(3, 1, e2);
            set(1, 2, e2);
            set(3, 2, l);
            set(2, 2, l);
            set(0, 3, l);
            set(1, 3, l);
            set(2, 3, l);
            set(3, 3, l);
        }
        _ => {}
    }
}
