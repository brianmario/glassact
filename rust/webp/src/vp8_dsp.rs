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

#[inline(always)]
fn write4x4(buf: &mut [u8], offset: usize, stride: usize, rows: [[u8; 4]; 4]) {
    let r0 = offset;
    let r1 = r0 + stride;
    let r2 = r1 + stride;
    let r3 = r2 + stride;
    buf[r0..r0 + 4].copy_from_slice(&rows[0]);
    buf[r1..r1 + 4].copy_from_slice(&rows[1]);
    buf[r2..r2 + 4].copy_from_slice(&rows[2]);
    buf[r3..r3 + 4].copy_from_slice(&rows[3]);
}

/// All 10 RFC 6386 4x4 luma intra predictors into `buf` at `offset` with `stride`.
/// Requires 1 top-left (`offset - stride - 1`), 4 top (`offset - stride .. +4`),
/// 4 top-right (`tr`), and 4 left (`offset - 1 + (0..4)*stride`) neighbor samples.
pub fn predict_4x4(mode: u8, buf: &mut [u8], offset: usize, stride: usize, tr: [u8; 4]) {
    assert!(offset > stride && offset + 3 * stride + 4 <= buf.len());
    let top5 = &buf[offset - stride - 1..offset - stride + 4];
    let x_tl = top5[0];
    let a = top5[1];
    let b = top5[2];
    let c = top5[3];
    let d = top5[4];
    let [e, f, g, h] = tr;

    let i = buf[offset - 1];
    let j = buf[offset + stride - 1];
    let k = buf[offset + 2 * stride - 1];
    let l = buf[offset + 3 * stride - 1];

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
            let row = [(sum >> 3) as u8; 4];
            write4x4(buf, offset, stride, [row, row, row, row]);
        }
        B_TM_PRED => {
            let tl = x_tl as i32;
            let ta = a as i32 - tl;
            let tb = b as i32 - tl;
            let tc = c as i32 - tl;
            let td = d as i32 - tl;
            let make_row = |lv: u8| -> [u8; 4] {
                let lv = lv as i32;
                [clip_u8(lv + ta), clip_u8(lv + tb), clip_u8(lv + tc), clip_u8(lv + td)]
            };
            write4x4(
                buf,
                offset,
                stride,
                [make_row(i), make_row(j), make_row(k), make_row(l)],
            );
        }
        B_VE_PRED => {
            let row = [avg3(x_tl, a, b), avg3(a, b, c), avg3(b, c, d), avg3(c, d, e)];
            write4x4(buf, offset, stride, [row, row, row, row]);
        }
        B_HE_PRED => {
            write4x4(
                buf,
                offset,
                stride,
                [
                    [avg3(x_tl, i, j); 4],
                    [avg3(i, j, k); 4],
                    [avg3(j, k, l); 4],
                    [avg3(k, l, l); 4],
                ],
            );
        }
        B_RD_PRED => {
            let v0 = avg3(j, k, l);
            let v1 = avg3(i, j, k);
            let v2 = avg3(x_tl, i, j);
            let v3 = avg3(a, x_tl, i);
            let v4 = avg3(b, a, x_tl);
            let v5 = avg3(c, b, a);
            let v6 = avg3(d, c, b);
            write4x4(
                buf,
                offset,
                stride,
                [[v3, v4, v5, v6], [v2, v3, v4, v5], [v1, v2, v3, v4], [v0, v1, v2, v3]],
            );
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
            write4x4(
                buf,
                offset,
                stride,
                [
                    [d0, d1, d2, d3],
                    [e0, e1, e2, e3],
                    [avg3(j, i, x_tl), d0, d1, d2],
                    [avg3(k, j, i), e0, e1, e2],
                ],
            );
        }
        B_LD_PRED => {
            let v0 = avg3(a, b, c);
            let v1 = avg3(b, c, d);
            let v2 = avg3(c, d, e);
            let v3 = avg3(d, e, f);
            let v4 = avg3(e, f, g);
            let v5 = avg3(f, g, h);
            let v6 = avg3(g, h, h);
            write4x4(
                buf,
                offset,
                stride,
                [[v0, v1, v2, v3], [v1, v2, v3, v4], [v2, v3, v4, v5], [v3, v4, v5, v6]],
            );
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
            write4x4(
                buf,
                offset,
                stride,
                [
                    [d0, d1, d2, d3],
                    [e0, e1, e2, e3],
                    [d1, d2, d3, avg3(e, f, g)],
                    [e1, e2, e3, avg3(f, g, h)],
                ],
            );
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
            write4x4(
                buf,
                offset,
                stride,
                [
                    [d0, e0, avg3(x_tl, a, b), avg3(a, b, c)],
                    [d1, e1, d0, e0],
                    [d2, e2, d1, e1],
                    [d3, e3, d2, e2],
                ],
            );
        }
        B_HU_PRED => {
            let d0 = avg2(i, j);
            let d1 = avg2(j, k);
            let d2 = avg2(k, l);
            let e0 = avg3(i, j, k);
            let e1 = avg3(j, k, l);
            let e2 = avg3(k, l, l);
            write4x4(
                buf,
                offset,
                stride,
                [[d0, e0, d1, e1], [d1, e1, d2, e2], [d2, e2, l, l], [l, l, l, l]],
            );
        }
        _ => {}
    }
}
