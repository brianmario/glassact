//! VP8 intra-only (keyframe) lossy decoder (RFC 6386).

#![forbid(unsafe_code)]

use crate::vp8_bool::BoolDecoder;
use crate::vp8_dsp::{
    inverse_dct4x4_add, inverse_dct4x4_dc_add, inverse_wht4x4, predict_4x4, predict_8x8, predict_16x16,
};
use crate::vp8_loopfilter::{FilterParams, filter_macroblock};
use crate::vp8_tables::{
    AC_QLOOKUP, B_DC_PRED, B_HD_PRED, B_HE_PRED, B_HU_PRED, B_LD_PRED, B_RD_PRED, B_TM_PRED, B_VE_PRED, B_VL_PRED,
    B_VR_PRED, CAT3_PROBS, CAT4_PROBS, CAT5_PROBS, CAT6_PROBS, COEFF_BANDS, COEFF_UPDATE_PROBS, DC_PRED, DC_QLOOKUP,
    DEFAULT_COEFF_PROBS, DEFAULT_FLAT_COEFF_PROBS, H_PRED, KF_BMODE_PROBS, NUM_BANDS, NUM_CTX, NUM_MB_SEGMENTS,
    NUM_PROBAS, NUM_TYPES, TM_PRED, V_PRED, ZIGZAG,
};
use crate::vp8_yuv::yuv420_to_bgra_fancy_band;
use crate::{Error, MAX_DIMENSION, MAX_PIXELS, Result};

const VP8_START_CODE: [u8; 3] = [0x9D, 0x01, 0x2A];
/// Horizontal border padding (16 bytes left + 16 bytes right) keeping every MB
/// column 16-byte aligned and allowing in-place prediction with zero copy-back.
const PLANE_PAD: usize = 16;

#[derive(Debug, Clone, Copy)]
pub struct Vp8Header {
    pub width: u32,
    pub height: u32,
    pub profile: u8,
    pub partition0_len: usize,
}

/// Parses the 10-byte uncompressed VP8 keyframe header (RFC 6386 §9.1–9.2).
pub fn parse_header(data: &[u8]) -> Result<Vp8Header> {
    if data.len() < 10 {
        return Err(Error::Truncated);
    }
    let tag = (data[0] as u32) | ((data[1] as u32) << 8) | ((data[2] as u32) << 16);
    let key_frame = (tag & 1) == 0;
    let profile = ((tag >> 1) & 7) as u8;
    let show_frame = ((tag >> 4) & 1) != 0;
    let partition0_len = (tag >> 5) as usize;
    if !key_frame || profile > 3 || !show_frame {
        return Err(Error::InvalidHeader);
    }
    if data[3..6] != VP8_START_CODE {
        return Err(Error::InvalidHeader);
    }
    let width = (((data[7] as u32) << 8) | (data[6] as u32)) & 0x3FFF;
    let height = (((data[9] as u32) << 8) | (data[8] as u32)) & 0x3FFF;
    if width == 0 || height == 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(Error::InvalidHeader);
    }
    if 10 + partition0_len > data.len() {
        return Err(Error::Truncated);
    }
    Ok(Vp8Header {
        width,
        height,
        profile,
        partition0_len,
    })
}

#[derive(Clone, Copy, Default)]
struct SegmentHeader {
    use_segment: bool,
    update_map: bool,
    absolute_delta: bool,
    quantizer: [i32; NUM_MB_SEGMENTS],
    filter_strength: [i32; NUM_MB_SEGMENTS],
    probs: [u8; 3],
}

#[derive(Clone, Copy, Default)]
struct FilterHeader {
    simple: bool,
    level: i32,
    sharpness: i32,
    use_lf_delta: bool,
    ref_lf_delta: [i32; 4],
    mode_lf_delta: [i32; 4],
}

#[derive(Clone, Copy, Default)]
struct QuantMatrix {
    y1: [i16; 2], // [dc, ac]
    y2: [i16; 2],
    uv: [i16; 2],
}

#[derive(Clone, Copy, Default)]
struct MbNonZero {
    nz: u8,    // bits 0..3: bottom Y 4x4s, bits 4..5: U, bits 6..7: V
    nz_dc: u8, // 0 or 1
}

/// Reusable VP8 intra-only keyframe decoder (zero per-frame allocations once warm).
#[derive(Default)]
pub struct Vp8Decoder {
    y_plane: Vec<u8>,
    u_plane: Vec<u8>,
    v_plane: Vec<u8>,
    top_modes: Vec<u8>,
    top_nz: Vec<MbNonZero>,
    filter_infos: Vec<FilterParams>,
}

impl Vp8Decoder {
    /// Decodes a VP8 intra keyframe bitstream into tight BGRA (`width * height * 4`),
    /// optionally fusing a pre-decoded `alpha` plane (`width * height`) into byte 3.
    pub fn decode_to_bgra(&mut self, data: &[u8], alpha: Option<&[u8]>, dst: &mut [u8]) -> Result<()> {
        let hdr = parse_header(data)?;
        let width = hdr.width as usize;
        let height = hdr.height as usize;
        let pixels = width.checked_mul(height).ok_or(Error::InvalidHeader)?;
        if pixels > MAX_PIXELS {
            return Err(Error::DimensionMismatch);
        }
        if dst.len() < pixels * 4 {
            return Err(Error::BufferTooSmall);
        }

        let mb_w = (width + 15) >> 4;
        let mb_h = (height + 15) >> 4;
        let y_stride = mb_w * 16 + 2 * PLANE_PAD;
        let uv_stride = mb_w * 8 + 2 * PLANE_PAD;

        let part0_end = 10 + hdr.partition0_len;
        let mut p0 = BoolDecoder::new(&data[10..part0_end]);

        // Frame header (RFC 6386 §9.2–9.9).
        let colorspace = p0.read_flag();
        let _clamp_type = p0.read_flag();
        if colorspace {
            // Only YCbCr (0) is defined in RFC 6386.
            return Err(Error::Unsupported);
        }

        let mut seg = SegmentHeader {
            absolute_delta: true,
            probs: [255, 255, 255],
            ..SegmentHeader::default()
        };
        if p0.read_flag() {
            seg.use_segment = true;
            seg.update_map = p0.read_flag();
            if p0.read_flag() {
                seg.absolute_delta = p0.read_flag();
                for q in &mut seg.quantizer {
                    *q = if p0.read_flag() { p0.read_signed_literal(7) } else { 0 };
                }
                for fs in &mut seg.filter_strength {
                    *fs = if p0.read_flag() { p0.read_signed_literal(6) } else { 0 };
                }
            }
            if seg.update_map {
                for pr in &mut seg.probs {
                    *pr = if p0.read_flag() { p0.read_literal(8) as u8 } else { 255 };
                }
            }
        }

        let mut fhdr = FilterHeader {
            simple: p0.read_flag(),
            level: p0.read_literal(6) as i32,
            sharpness: p0.read_literal(3) as i32,
            use_lf_delta: p0.read_flag(),
            ..FilterHeader::default()
        };
        if fhdr.use_lf_delta && p0.read_flag() {
            for d in &mut fhdr.ref_lf_delta {
                if p0.read_flag() {
                    *d = p0.read_signed_literal(6);
                }
            }
            for d in &mut fhdr.mode_lf_delta {
                if p0.read_flag() {
                    *d = p0.read_signed_literal(6);
                }
            }
        }
        let filter_type: u8 = if fhdr.level == 0 {
            0
        } else if fhdr.simple {
            1
        } else {
            2
        };

        // Token partitions (RFC 6386 §9.5).
        let num_parts = 1usize << p0.read_literal(2);
        let rest = &data[part0_end..];
        let sizes_bytes = (num_parts - 1) * 3;
        if rest.len() < sizes_bytes {
            return Err(Error::Truncated);
        }
        let mut part_pos = sizes_bytes;
        let mut token_decoders: [BoolDecoder<'_>; 8] = [BoolDecoder::new(&[]); 8];
        for p in 0..(num_parts - 1) {
            let sz = (rest[p * 3] as usize) | ((rest[p * 3 + 1] as usize) << 8) | ((rest[p * 3 + 2] as usize) << 16);
            let avail = rest.len().saturating_sub(part_pos);
            let psize = sz.min(avail);
            token_decoders[p] = BoolDecoder::new(&rest[part_pos..part_pos + psize]);
            part_pos += psize;
        }
        if part_pos >= rest.len() {
            return Err(Error::Truncated);
        }
        token_decoders[num_parts - 1] = BoolDecoder::new(&rest[part_pos..]);

        // Quantization matrices (RFC 6386 §9.6).
        let base_q0 = p0.read_literal(7) as i32;
        let dqy1_dc = if p0.read_flag() { p0.read_signed_literal(4) } else { 0 };
        let dqy2_dc = if p0.read_flag() { p0.read_signed_literal(4) } else { 0 };
        let dqy2_ac = if p0.read_flag() { p0.read_signed_literal(4) } else { 0 };
        let dquv_dc = if p0.read_flag() { p0.read_signed_literal(4) } else { 0 };
        let dquv_ac = if p0.read_flag() { p0.read_signed_literal(4) } else { 0 };

        let mut dqm = [QuantMatrix::default(); NUM_MB_SEGMENTS];
        for s in 0..NUM_MB_SEGMENTS {
            let q = if seg.use_segment {
                if seg.absolute_delta {
                    seg.quantizer[s]
                } else {
                    base_q0 + seg.quantizer[s]
                }
            } else {
                base_q0
            };
            let y2_ac = (((AC_QLOOKUP[(q + dqy2_ac).clamp(0, 127) as usize] as i32) * 101_581) >> 16).max(8) as i16;
            dqm[s] = QuantMatrix {
                y1: [
                    DC_QLOOKUP[(q + dqy1_dc).clamp(0, 127) as usize],
                    AC_QLOOKUP[q.clamp(0, 127) as usize],
                ],
                y2: [DC_QLOOKUP[(q + dqy2_dc).clamp(0, 127) as usize] * 2, y2_ac],
                uv: [
                    DC_QLOOKUP[(q + dquv_dc).clamp(0, 117) as usize],
                    AC_QLOOKUP[(q + dquv_ac).clamp(0, 127) as usize],
                ],
            };
        }

        // Precompute per-segment/mode loop-filter strengths (RFC 6386 §15).
        let fstrengths = precompute_filter_strengths(&seg, &fhdr);

        // `refresh_entropy_probs` (1 bit, ignored for single keyframes).
        let _refresh_probs = p0.read_flag();

        // Coefficient probability updates (RFC 6386 §13.4), register-cached across all 1,056 checks.
        let mut band_probs = DEFAULT_COEFF_PROBS;
        let mut flat_probs_buf = [[[[0u8; NUM_PROBAS]; NUM_CTX]; 16]; NUM_TYPES];
        let coeff_probs: &[[[[u8; NUM_PROBAS]; NUM_CTX]; 16]; NUM_TYPES] =
            if read_coeff_prob_updates(&mut p0, &mut band_probs) {
                for t in 0..NUM_TYPES {
                    for n in 0..16 {
                        flat_probs_buf[t][n] = band_probs[t][COEFF_BANDS[n]];
                    }
                }
                &flat_probs_buf
            } else {
                &DEFAULT_FLAT_COEFF_PROBS
            };

        let use_skip_proba = p0.read_flag();
        let skip_prob = if use_skip_proba { p0.read_literal(8) as u8 } else { 0 };
        if p0.is_eof() {
            return Err(Error::Truncated);
        }

        // Grow bordered planes lazily (no full-plane zeroing on warm frames):
        // row 0 holds top border `127`, col `PLANE_PAD - 1` of rows `1..` holds `129`.
        let y_len = (mb_h * 16 + 1) * y_stride + PLANE_PAD;
        let uv_len = (mb_h * 8 + 1) * uv_stride + PLANE_PAD;
        if self.y_plane.len() < y_len {
            self.y_plane.resize(y_len, 0);
        }
        if self.u_plane.len() < uv_len {
            self.u_plane.resize(uv_len, 0);
        }
        if self.v_plane.len() < uv_len {
            self.v_plane.resize(uv_len, 0);
        }
        self.y_plane[PLANE_PAD - 1..PLANE_PAD + mb_w * 16 + 4].fill(127);
        self.u_plane[PLANE_PAD - 1..PLANE_PAD + mb_w * 8 + 4].fill(127);
        self.v_plane[PLANE_PAD - 1..PLANE_PAD + mb_w * 8 + 4].fill(127);
        for r in 1..=(mb_h * 16) {
            self.y_plane[r * y_stride + PLANE_PAD - 1] = 129;
        }
        for r in 1..=(mb_h * 8) {
            self.u_plane[r * uv_stride + PLANE_PAD - 1] = 129;
            self.v_plane[r * uv_stride + PLANE_PAD - 1] = 129;
        }

        if self.top_modes.len() < mb_w * 4 {
            self.top_modes.resize(mb_w * 4, B_DC_PRED);
        }
        self.top_modes[..mb_w * 4].fill(B_DC_PRED);
        if self.top_nz.len() < mb_w {
            self.top_nz.resize(mb_w, MbNonZero::default());
        }
        self.top_nz[..mb_w].fill(MbNonZero::default());

        if filter_type > 0 && self.filter_infos.len() < mb_w * mb_h {
            self.filter_infos.resize(mb_w * mb_h, FilterParams::default());
        }

        // Reusable per-MB coefficient arrays (kept all-zero after each coded block).
        let mut y_coeffs = [0i16; 256];
        let mut u_coeffs = [0i16; 64];
        let mut v_coeffs = [0i16; 64];

        let part_mask = num_parts - 1;
        let y_origin = y_stride + PLANE_PAD;
        let uv_origin = uv_stride + PLANE_PAD;
        let mut next_yuv_y = 0usize;

        for mb_y in 0..mb_h {
            let mut left_modes = [B_DC_PRED; 4];
            let mut left_nz = MbNonZero::default();
            let tok_idx = mb_y & part_mask;
            let y_row_base = (mb_y * 16 + 1) * y_stride + PLANE_PAD;
            let uv_row_base = (mb_y * 8 + 1) * uv_stride + PLANE_PAD;

            for mb_x in 0..mb_w {
                // 1. Parse MB modes from Partition 0 (register-cached across the whole MB).
                let mut b_modes = [B_DC_PRED; 16];
                let (segment, mb_skip_flag, is_i4x4, y_mode, uv_mode) = decode_mb_modes(
                    &mut p0,
                    &seg,
                    use_skip_proba,
                    skip_prob,
                    &mut self.top_modes[mb_x * 4..mb_x * 4 + 4],
                    &mut left_modes,
                    &mut b_modes,
                );
                if p0.is_eof() {
                    return Err(Error::Truncated);
                }

                // 2. Parse residual coefficients from token partition `tok_idx` in one
                //    register-cached pass over all 24/25 blocks of the macroblock.
                let masks = if mb_skip_flag {
                    self.top_nz[mb_x].nz = 0;
                    left_nz.nz = 0;
                    if !is_i4x4 {
                        self.top_nz[mb_x].nz_dc = 0;
                        left_nz.nz_dc = 0;
                    }
                    MbMasks::default()
                } else {
                    let tbr = &mut token_decoders[tok_idx];
                    let res = parse_mb_residuals(
                        tbr,
                        coeff_probs,
                        &dqm[segment],
                        is_i4x4,
                        &mut self.top_nz[mb_x],
                        &mut left_nz,
                        &mut y_coeffs,
                        &mut u_coeffs,
                        &mut v_coeffs,
                    );
                    if tbr.is_eof() {
                        return Err(Error::Truncated);
                    }
                    res
                };
                let y_ac_mask = masks.y_ac;
                let y_dc_mask = masks.y_dc;
                let u_ac_mask = masks.u_ac;
                let u_dc_mask = masks.u_dc;
                let v_ac_mask = masks.v_ac;
                let v_dc_mask = masks.v_dc;
                let has_any_nz = masks.has_any_nz;

                // Record loop-filter parameters for this MB.
                if filter_type > 0 {
                    let mut fi = fstrengths[segment][usize::from(is_i4x4)];
                    fi.inner |= has_any_nz;
                    self.filter_infos[mb_y * mb_w + mb_x] = fi;
                }

                // 3. Reconstruct luma and chroma directly in-place in bordered planes.
                let y_off = y_row_base + mb_x * 16;
                let uv_off = uv_row_base + mb_x * 8;

                if is_i4x4 {
                    let tr_row = y_off - y_stride;
                    let mb_tr = if mb_x + 1 < mb_w || mb_y == 0 {
                        [
                            self.y_plane[tr_row + 16],
                            self.y_plane[tr_row + 17],
                            self.y_plane[tr_row + 18],
                            self.y_plane[tr_row + 19],
                        ]
                    } else {
                        [self.y_plane[tr_row + 15]; 4]
                    };
                    for by in 0..4 {
                        for bx in 0..4 {
                            let idx = by * 4 + bx;
                            let sub_off = y_off + by * 4 * y_stride + bx * 4;
                            let sub_tr = if bx < 3 {
                                let r = sub_off - y_stride + 4;
                                [
                                    self.y_plane[r],
                                    self.y_plane[r + 1],
                                    self.y_plane[r + 2],
                                    self.y_plane[r + 3],
                                ]
                            } else {
                                mb_tr
                            };
                            predict_4x4(b_modes[idx], &mut self.y_plane, sub_off, y_stride, sub_tr);
                            let bit = 1u16 << idx;
                            if (y_ac_mask & bit) != 0 {
                                let blk = <&mut [i16; 16]>::try_from(&mut y_coeffs[idx * 16..(idx + 1) * 16]).unwrap();
                                inverse_dct4x4_add(blk, &mut self.y_plane, sub_off, y_stride);
                                blk.fill(0);
                            } else if (y_dc_mask & bit) != 0 {
                                inverse_dct4x4_dc_add(y_coeffs[idx * 16], &mut self.y_plane, sub_off, y_stride);
                                y_coeffs[idx * 16] = 0;
                            }
                        }
                    }
                } else {
                    predict_16x16(y_mode, mb_y > 0, mb_x > 0, &mut self.y_plane, y_off, y_stride);
                    if (y_ac_mask | y_dc_mask) != 0 {
                        for by in 0..4 {
                            for bx in 0..4 {
                                let idx = by * 4 + bx;
                                let bit = 1u16 << idx;
                                if (y_ac_mask & bit) != 0 {
                                    let sub_off = y_off + by * 4 * y_stride + bx * 4;
                                    let blk =
                                        <&mut [i16; 16]>::try_from(&mut y_coeffs[idx * 16..(idx + 1) * 16]).unwrap();
                                    inverse_dct4x4_add(blk, &mut self.y_plane, sub_off, y_stride);
                                    blk.fill(0);
                                } else if (y_dc_mask & bit) != 0 {
                                    let sub_off = y_off + by * 4 * y_stride + bx * 4;
                                    inverse_dct4x4_dc_add(y_coeffs[idx * 16], &mut self.y_plane, sub_off, y_stride);
                                    y_coeffs[idx * 16] = 0;
                                }
                            }
                        }
                    }
                }

                // Reconstruct chroma U and V directly in-place.
                predict_8x8(uv_mode, mb_y > 0, mb_x > 0, &mut self.u_plane, uv_off, uv_stride);
                predict_8x8(uv_mode, mb_y > 0, mb_x > 0, &mut self.v_plane, uv_off, uv_stride);
                if (u_ac_mask | u_dc_mask | v_ac_mask | v_dc_mask) != 0 {
                    for by in 0..2 {
                        for bx in 0..2 {
                            let idx = by * 2 + bx;
                            let bit = 1u8 << idx;
                            let sub_off = uv_off + by * 4 * uv_stride + bx * 4;
                            if (u_ac_mask & bit) != 0 {
                                let blk = <&mut [i16; 16]>::try_from(&mut u_coeffs[idx * 16..(idx + 1) * 16]).unwrap();
                                inverse_dct4x4_add(blk, &mut self.u_plane, sub_off, uv_stride);
                                blk.fill(0);
                            } else if (u_dc_mask & bit) != 0 {
                                inverse_dct4x4_dc_add(u_coeffs[idx * 16], &mut self.u_plane, sub_off, uv_stride);
                                u_coeffs[idx * 16] = 0;
                            }
                            if (v_ac_mask & bit) != 0 {
                                let blk = <&mut [i16; 16]>::try_from(&mut v_coeffs[idx * 16..(idx + 1) * 16]).unwrap();
                                inverse_dct4x4_add(blk, &mut self.v_plane, sub_off, uv_stride);
                                blk.fill(0);
                            } else if (v_dc_mask & bit) != 0 {
                                inverse_dct4x4_dc_add(v_coeffs[idx * 16], &mut self.v_plane, sub_off, uv_stride);
                                v_coeffs[idx * 16] = 0;
                            }
                        }
                    }
                }
            }

            // Row-pipelined in-loop deblocking + YUV->BGRA with 1-MB-row lag:
            // Row `mb_y` has finished reading row `mb_y - 1`'s unfiltered bottom border,
            // so filtering `f = mb_y - 1` is bit-exact and finalizes all luma rows up to
            // `f * 16 + 9` (`uv` rows up to `f * 8 + 4`), keeping active rows in L1/L2 cache.
            if mb_y > 0 {
                let f = mb_y - 1;
                if filter_type > 0 {
                    let y_active = &mut self.y_plane[y_origin..];
                    let u_active = &mut self.u_plane[uv_origin..];
                    let v_active = &mut self.v_plane[uv_origin..];
                    for mb_x in 0..mb_w {
                        let fi = self.filter_infos[f * mb_w + mb_x];
                        filter_macroblock(
                            filter_type,
                            fi,
                            mb_x,
                            f,
                            y_active,
                            y_stride,
                            u_active,
                            v_active,
                            uv_stride,
                        );
                    }
                }
                let end_y = (f * 16 + 9).min(height);
                yuv420_to_bgra_fancy_band(
                    width,
                    height,
                    next_yuv_y,
                    end_y,
                    &self.y_plane[y_origin..],
                    y_stride,
                    &self.u_plane[uv_origin..],
                    &self.v_plane[uv_origin..],
                    uv_stride,
                    alpha,
                    dst,
                );
                next_yuv_y = end_y;
            }
        }

        // Filter final macroblock row and emit remaining BGRA rows.
        if filter_type > 0 {
            let f = mb_h - 1;
            let y_active = &mut self.y_plane[y_origin..];
            let u_active = &mut self.u_plane[uv_origin..];
            let v_active = &mut self.v_plane[uv_origin..];
            for mb_x in 0..mb_w {
                let fi = self.filter_infos[f * mb_w + mb_x];
                filter_macroblock(
                    filter_type,
                    fi,
                    mb_x,
                    f,
                    y_active,
                    y_stride,
                    u_active,
                    v_active,
                    uv_stride,
                );
            }
        }
        yuv420_to_bgra_fancy_band(
            width,
            height,
            next_yuv_y,
            height,
            &self.y_plane[y_origin..],
            y_stride,
            &self.u_plane[uv_origin..],
            &self.v_plane[uv_origin..],
            uv_stride,
            alpha,
            dst,
        );
        Ok(())
    }
}

fn precompute_filter_strengths(seg: &SegmentHeader, fhdr: &FilterHeader) -> [[FilterParams; 2]; NUM_MB_SEGMENTS] {
    let mut out = [[FilterParams::default(); 2]; NUM_MB_SEGMENTS];
    for s in 0..NUM_MB_SEGMENTS {
        let base_level = if seg.use_segment {
            if seg.absolute_delta {
                seg.filter_strength[s]
            } else {
                fhdr.level + seg.filter_strength[s]
            }
        } else {
            fhdr.level
        };
        for (i4x4, slot) in out[s].iter_mut().enumerate() {
            let mut level = base_level;
            if fhdr.use_lf_delta {
                level += fhdr.ref_lf_delta[0];
                if i4x4 != 0 {
                    level += fhdr.mode_lf_delta[0];
                }
            }
            level = level.clamp(0, 63);
            let mut p = FilterParams {
                inner: i4x4 != 0,
                ..FilterParams::default()
            };
            if level > 0 {
                let mut ilevel = level;
                if fhdr.sharpness > 0 {
                    if fhdr.sharpness > 4 {
                        ilevel >>= 2;
                    } else {
                        ilevel >>= 1;
                    }
                    if ilevel > 9 - fhdr.sharpness {
                        ilevel = 9 - fhdr.sharpness;
                    }
                }
                if ilevel < 1 {
                    ilevel = 1;
                }
                p.ilevel = ilevel;
                p.limit = 2 * level + ilevel;
                p.hev_thresh = if level >= 40 {
                    2
                } else if level >= 15 {
                    1
                } else {
                    0
                };
            }
            *slot = p;
        }
    }
    out
}

#[derive(Clone, Copy, Default)]
struct MbMasks {
    y_ac: u16,
    y_dc: u16,
    u_ac: u8,
    u_dc: u8,
    v_ac: u8,
    v_dc: u8,
    has_any_nz: bool,
}

macro_rules! refill_bool_reg {
    ($br:expr, $data:expr, $safe_limit:expr, $pos:expr, $value:expr, $range:expr, $bits:expr) => {
        if $bits < 0 {
            if $pos < $safe_limit {
                let chunk: [u8; 8] = $data[$pos..$pos + 8].try_into().unwrap();
                let word = u64::from_be_bytes(chunk) >> 8;
                $value = word | ($value << 56);
                $pos += 7;
                $bits += 56;
            } else {
                $br.restore($pos, $value, $range, $bits);
                $br.load_bytes_tail_cold();
                ($pos, $value, $range, $bits) = $br.parts();
            }
        }
    };
}

macro_rules! read_bool_reg {
    ($br:expr, $data:expr, $safe_limit:expr, $pos:expr, $value:expr, $range:expr, $bits:expr, $prob:expr) => {{
        refill_bool_reg!($br, $data, $safe_limit, $pos, $value, $range, $bits);
        let bpos = $bits as u32;
        let split = ($range * ($prob as u32)) >> 8;
        let val = ($value >> bpos) as u32;
        let bit = val > split;
        if bit {
            $range -= split;
            $value -= ((split + 1) as u64) << bpos;
        } else {
            $range = split + 1;
        }
        let shift = $range.leading_zeros() - 24;
        $range <<= shift;
        $bits -= shift as i32;
        $range -= 1;
        bit
    }};
}

/// Register-cached coefficient probability update pass over all 1,056 entries in Partition 0.
/// Returns `true` if any probability was updated from its RFC 6386 default.
#[inline(never)]
fn read_coeff_prob_updates(
    br: &mut BoolDecoder<'_>,
    band_probs: &mut [[[[u8; NUM_PROBAS]; NUM_CTX]; NUM_BANDS]; NUM_TYPES],
) -> bool {
    let data = br.data();
    let safe_limit = data.len().saturating_sub(7);
    let (mut pos, mut value, mut range, mut bits) = br.parts();
    let mut any_updated = false;
    for t in 0..NUM_TYPES {
        for b in 0..NUM_BANDS {
            for c in 0..NUM_CTX {
                let upd = &COEFF_UPDATE_PROBS[t][b][c];
                let dst = &mut band_probs[t][b][c];
                for p in 0..NUM_PROBAS {
                    if read_bool_reg!(br, data, safe_limit, pos, value, range, bits, upd[p]) {
                        let mut v = 0u32;
                        for _ in 0..8 {
                            v = (v << 1)
                                | u32::from(read_bool_reg!(br, data, safe_limit, pos, value, range, bits, 128u8));
                        }
                        dst[p] = v as u8;
                        any_updated = true;
                    }
                }
            }
        }
    }
    br.restore(pos, value, range, bits);
    any_updated
}

/// Register-cached Partition 0 macroblock header & intra-mode parser.
#[inline(never)]
fn decode_mb_modes(
    br: &mut BoolDecoder<'_>,
    seg: &SegmentHeader,
    use_skip_proba: bool,
    skip_prob: u8,
    top_modes: &mut [u8],
    left_modes: &mut [u8; 4],
    b_modes: &mut [u8; 16],
) -> (usize, bool, bool, u8, u8) {
    let data = br.data();
    let safe_limit = data.len().saturating_sub(7);
    let (mut pos, mut value, mut range, mut bits) = br.parts();

    macro_rules! rb {
        ($p:expr) => {
            read_bool_reg!(br, data, safe_limit, pos, value, range, bits, $p)
        };
    }

    let segment = if seg.update_map {
        if !rb!(seg.probs[0]) {
            usize::from(rb!(seg.probs[1]))
        } else {
            usize::from(rb!(seg.probs[2])) + 2
        }
    } else {
        0
    };
    let mb_skip_flag = if use_skip_proba { rb!(skip_prob) } else { false };

    let is_i4x4 = !rb!(145u8);
    let mut y_mode = DC_PRED;
    if !is_i4x4 {
        y_mode = if rb!(156u8) {
            if rb!(128u8) { TM_PRED } else { H_PRED }
        } else if rb!(163u8) {
            V_PRED
        } else {
            DC_PRED
        };
        top_modes.fill(y_mode);
        left_modes.fill(y_mode);
    } else {
        for by in 0..4 {
            let mut left_m = left_modes[by];
            for bx in 0..4 {
                let above_m = top_modes[bx];
                let prob = &KF_BMODE_PROBS[above_m as usize][left_m as usize];
                left_m = if !rb!(prob[0]) {
                    B_DC_PRED
                } else if !rb!(prob[1]) {
                    B_TM_PRED
                } else if !rb!(prob[2]) {
                    B_VE_PRED
                } else if !rb!(prob[3]) {
                    if !rb!(prob[4]) {
                        B_HE_PRED
                    } else if !rb!(prob[5]) {
                        B_RD_PRED
                    } else {
                        B_VR_PRED
                    }
                } else if !rb!(prob[6]) {
                    B_LD_PRED
                } else if !rb!(prob[7]) {
                    B_VL_PRED
                } else if !rb!(prob[8]) {
                    B_HD_PRED
                } else {
                    B_HU_PRED
                };
                top_modes[bx] = left_m;
                b_modes[by * 4 + bx] = left_m;
            }
            left_modes[by] = left_m;
        }
    }
    let uv_mode = if !rb!(142u8) {
        DC_PRED
    } else if !rb!(114u8) {
        V_PRED
    } else if rb!(183u8) {
        TM_PRED
    } else {
        H_PRED
    };

    br.restore(pos, value, range, bits);
    (segment, mb_skip_flag, is_i4x4, y_mode, uv_mode)
}

/// Decodes one 4x4 block of quantized coefficients in-register (including `|coeff| >= 2`
/// magnitudes and branchless equiprobable signs) using the caller's live `BoolDecoder` registers.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn decode_block_reg(
    br: &mut BoolDecoder<'_>,
    data: &[u8],
    safe_limit: usize,
    pos: &mut usize,
    value: &mut u64,
    range: &mut u32,
    bits: &mut i32,
    type_probs: &[[[u8; NUM_PROBAS]; NUM_CTX]; 16],
    ctx: usize,
    dq: [i16; 2],
    start: usize,
    out: &mut [i16; 16],
) -> usize {
    macro_rules! rb {
        ($p:expr) => {
            read_bool_reg!(br, data, safe_limit, *pos, *value, *range, *bits, $p)
        };
    }

    let mut n = start;
    let mut p = &type_probs[n & 15][ctx];
    while n < 16 {
        if !rb!(p[0]) {
            return n; // DCT_EOB
        }
        while !rb!(p[1]) {
            n += 1;
            if n == 16 {
                return 16;
            }
            p = &type_probs[n & 15][0];
        }
        let mag = if !rb!(p[2]) {
            if n + 1 < 16 {
                p = &type_probs[(n + 1) & 15][1];
            }
            1i32
        } else {
            let v = if !rb!(p[3]) {
                if !rb!(p[4]) { 2 } else { 3 + i32::from(rb!(p[5])) }
            } else if !rb!(p[6]) {
                if !rb!(p[7]) {
                    5 + i32::from(rb!(159u8))
                } else {
                    7 + 2 * i32::from(rb!(165u8)) + i32::from(rb!(145u8))
                }
            } else {
                let bit1 = usize::from(rb!(p[8]));
                let bit0 = usize::from(rb!(p[9 + bit1]));
                let cat = 2 * bit1 + bit0;
                let table = match cat {
                    0 => CAT3_PROBS,
                    1 => CAT4_PROBS,
                    2 => CAT5_PROBS,
                    _ => CAT6_PROBS,
                };
                let mut extra = 0i32;
                for &prob in table {
                    extra = (extra << 1) + i32::from(rb!(prob));
                }
                extra + 3 + (8 << cat)
            };
            if n + 1 < 16 {
                p = &type_probs[(n + 1) & 15][2];
            }
            v
        };
        // Branchless equiprobable sign bit in registers.
        refill_bool_reg!(br, data, safe_limit, *pos, *value, *range, *bits);
        let signed = if *range < 254 {
            let bpos = *bits as u32;
            let split = *range >> 1;
            let val = (*value >> bpos) as u32;
            let mask = (split.wrapping_sub(val) as i32) >> 31;
            *bits -= 1;
            *range = (*range).wrapping_add(mask as u32) | 1;
            *value -= (((split + 1) & (mask as u32)) as u64) << bpos;
            (mag ^ mask) - mask
        } else if rb!(128u8) {
            -mag
        } else {
            mag
        };
        let q = dq[usize::from(n > 0)] as i32;
        out[ZIGZAG[n & 15] & 15] = (signed * q) as i16;
        n += 1;
    }
    16
}

/// Decodes all 24/25 residual blocks of one macroblock keeping `(pos, value, range, bits)`
/// hot in registers across the entire macroblock (1 load + 1 restore instead of 25 calls).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn parse_mb_residuals(
    tbr: &mut BoolDecoder<'_>,
    coeff_probs: &[[[[u8; NUM_PROBAS]; NUM_CTX]; 16]; NUM_TYPES],
    q: &QuantMatrix,
    is_i4x4: bool,
    top_nz: &mut MbNonZero,
    left_nz: &mut MbNonZero,
    y_coeffs: &mut [i16; 256],
    u_coeffs: &mut [i16; 64],
    v_coeffs: &mut [i16; 64],
) -> MbMasks {
    let data = tbr.data();
    let safe_limit = data.len().saturating_sub(7);
    let (mut pos, mut value, mut range, mut bits) = tbr.parts();
    let mut masks = MbMasks::default();

    let first: usize;
    let y_type: usize;
    if !is_i4x4 {
        let mut dc = [0i16; 16];
        let ctx = (top_nz.nz_dc + left_nz.nz_dc) as usize;
        let nz = decode_block_reg(
            tbr,
            data,
            safe_limit,
            &mut pos,
            &mut value,
            &mut range,
            &mut bits,
            &coeff_probs[1],
            ctx,
            q.y2,
            0,
            &mut dc,
        );
        let dc_flag = u8::from(nz > 0);
        top_nz.nz_dc = dc_flag;
        left_nz.nz_dc = dc_flag;
        if nz > 1 {
            inverse_wht4x4(&dc, y_coeffs);
        } else if nz == 1 {
            let dc0 = ((dc[0] as i32 + 3) >> 3) as i16;
            for k in 0..16 {
                y_coeffs[k * 16] = dc0;
            }
        }
        first = 1;
        y_type = 0;
    } else {
        first = 0;
        y_type = 3;
    }

    let mut tnz = top_nz.nz & 0x0F;
    let mut lnz = left_nz.nz & 0x0F;
    let y_probs = &coeff_probs[y_type];
    for by in 0..4 {
        let mut l = lnz & 1;
        for bx in 0..4 {
            let idx = by * 4 + bx;
            let ctx = (l + (tnz & 1)) as usize;
            let block = <&mut [i16; 16]>::try_from(&mut y_coeffs[idx * 16..(idx + 1) * 16]).unwrap();
            let nz = decode_block_reg(
                tbr, data, safe_limit, &mut pos, &mut value, &mut range, &mut bits, y_probs, ctx, q.y1, first, block,
            );
            l = u8::from(nz > first);
            tnz = (tnz >> 1) | (l << 7);
            if nz > 1 {
                masks.y_ac |= 1u16 << idx;
                masks.has_any_nz = true;
            } else if block[0] != 0 {
                masks.y_dc |= 1u16 << idx;
                masks.has_any_nz = true;
            }
        }
        tnz >>= 4;
        lnz = (lnz >> 1) | (l << 7);
    }
    let mut out_t_nz = tnz;
    let mut out_l_nz = lnz >> 4;

    let uv_probs = &coeff_probs[2];
    for (ch_idx, (plane_coeffs, ac_mask, dc_mask)) in [
        (u_coeffs, &mut masks.u_ac, &mut masks.u_dc),
        (v_coeffs, &mut masks.v_ac, &mut masks.v_dc),
    ]
    .into_iter()
    .enumerate()
    {
        let shift = 4 + ch_idx * 2;
        let mut c_tnz = top_nz.nz >> shift;
        let mut c_lnz = left_nz.nz >> shift;
        for by in 0..2 {
            let mut l = c_lnz & 1;
            for bx in 0..2 {
                let idx = by * 2 + bx;
                let ctx = (l + (c_tnz & 1)) as usize;
                let block = <&mut [i16; 16]>::try_from(&mut plane_coeffs[idx * 16..(idx + 1) * 16]).unwrap();
                let nz = decode_block_reg(
                    tbr, data, safe_limit, &mut pos, &mut value, &mut range, &mut bits, uv_probs, ctx, q.uv, 0, block,
                );
                l = u8::from(nz > 0);
                c_tnz = (c_tnz >> 1) | (l << 3);
                if nz > 1 {
                    *ac_mask |= 1u8 << idx;
                    masks.has_any_nz = true;
                } else if block[0] != 0 {
                    *dc_mask |= 1u8 << idx;
                    masks.has_any_nz = true;
                }
            }
            c_tnz >>= 2;
            c_lnz = (c_lnz >> 1) | (l << 5);
        }
        out_t_nz |= (c_tnz & 0x03) << shift;
        out_l_nz |= ((c_lnz >> 4) & 0x03) << shift;
    }

    top_nz.nz = out_t_nz;
    left_nz.nz = out_l_nz;
    tbr.restore(pos, value, range, bits);
    masks
}
