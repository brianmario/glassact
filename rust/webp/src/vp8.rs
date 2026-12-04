//! VP8 intra-only (keyframe) lossy decoder (RFC 6386).

#![forbid(unsafe_code)]

use crate::vp8_bool::BoolDecoder;
use crate::vp8_dsp::{
    inverse_dct4x4_add, inverse_dct4x4_dc_add, inverse_wht4x4, predict_4x4, predict_8x8,
    predict_16x16,
};
use crate::vp8_loopfilter::{FilterParams, filter_macroblock};
use crate::vp8_tables::{
    AC_QLOOKUP, B_DC_PRED, B_HD_PRED, B_HE_PRED, B_HU_PRED, B_LD_PRED, B_RD_PRED, B_TM_PRED,
    B_VE_PRED, B_VL_PRED, B_VR_PRED, CAT3_PROBS, CAT4_PROBS, CAT5_PROBS, CAT6_PROBS, COEFF_BANDS,
    COEFF_UPDATE_PROBS, DC_PRED, DC_QLOOKUP, DEFAULT_COEFF_PROBS, H_PRED, KF_BMODE_PROBS,
    NUM_BANDS, NUM_CTX, NUM_MB_SEGMENTS, NUM_PROBAS, NUM_TYPES, TM_PRED, V_PRED, ZIGZAG,
};
use crate::vp8_yuv::yuv420_to_bgra_fancy;
use crate::{Error, MAX_DIMENSION, MAX_PIXELS, Result};

const VP8_START_CODE: [u8; 3] = [0x9D, 0x01, 0x2A];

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

/// Working scratchpad stride for a single macroblock: 4 left + 16 MB + 4 top-right = 24.
const MB_STRIDE: usize = 24;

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
    /// Decodes a VP8 intra keyframe bitstream into tight BGRA (`width * height * 4`).
    pub fn decode_to_bgra(&mut self, data: &[u8], dst: &mut [u8]) -> Result<()> {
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
        let y_stride = mb_w * 16;
        let uv_stride = mb_w * 8;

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
                    *q = if p0.read_flag() {
                        p0.read_signed_literal(7)
                    } else {
                        0
                    };
                }
                for fs in &mut seg.filter_strength {
                    *fs = if p0.read_flag() {
                        p0.read_signed_literal(6)
                    } else {
                        0
                    };
                }
            }
            if seg.update_map {
                for pr in &mut seg.probs {
                    *pr = if p0.read_flag() {
                        p0.read_literal(8) as u8
                    } else {
                        255
                    };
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
            let sz = (rest[p * 3] as usize)
                | ((rest[p * 3 + 1] as usize) << 8)
                | ((rest[p * 3 + 2] as usize) << 16);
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
                y2: [
                    DC_QLOOKUP[(q + dqy2_dc).clamp(0, 127) as usize] * 2,
                    y2_ac,
                ],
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

        // Coefficient probability updates (RFC 6386 §13.4).
        let mut coeff_probs = DEFAULT_COEFF_PROBS;
        for t in 0..NUM_TYPES {
            for b in 0..NUM_BANDS {
                for c in 0..NUM_CTX {
                    for p in 0..NUM_PROBAS {
                        if p0.read_bool(COEFF_UPDATE_PROBS[t][b][c][p]) {
                            coeff_probs[t][b][c][p] = p0.read_literal(8) as u8;
                        }
                    }
                }
            }
        }

        let use_skip_proba = p0.read_flag();
        let skip_prob = if use_skip_proba {
            p0.read_literal(8) as u8
        } else {
            0
        };
        if p0.is_eof() {
            return Err(Error::Truncated);
        }

        // Resize reusable planes & per-row state.
        self.y_plane.clear();
        self.y_plane.resize(mb_h * 16 * y_stride, 0);
        self.u_plane.clear();
        self.u_plane.resize(mb_h * 8 * uv_stride, 0);
        self.v_plane.clear();
        self.v_plane.resize(mb_h * 8 * uv_stride, 0);

        self.top_modes.clear();
        self.top_modes.resize(mb_w * 4, B_DC_PRED);
        self.top_nz.clear();
        self.top_nz.resize(mb_w, MbNonZero::default());

        self.filter_infos.clear();
        self.filter_infos.resize(mb_w * mb_h, FilterParams::default());

        // Single-MB scratch buffers (1 top row + 16 rows, stride 24 = 4 left + 16 + 4 top-right).
        let mut y_buf = [0u8; 17 * MB_STRIDE];
        let mut u_buf = [0u8; 9 * MB_STRIDE];
        let mut v_buf = [0u8; 9 * MB_STRIDE];

        let part_mask = num_parts - 1;

        for mb_y in 0..mb_h {
            let mut left_modes = [B_DC_PRED; 4];
            let mut left_nz = MbNonZero::default();
            let tok_idx = mb_y & part_mask;

            for mb_x in 0..mb_w {
                // 1. Parse MB modes from Partition 0.
                let segment = if seg.update_map {
                    if !p0.read_bool(seg.probs[0]) {
                        p0.read_bool(seg.probs[1]) as usize
                    } else {
                        p0.read_bool(seg.probs[2]) as usize + 2
                    }
                } else {
                    0
                };
                let mb_skip_flag = if use_skip_proba {
                    p0.read_bool(skip_prob)
                } else {
                    false
                };

                let is_i4x4 = !p0.read_bool(145);
                let mut y_mode = DC_PRED;
                let mut b_modes = [B_DC_PRED; 16];
                if !is_i4x4 {
                    y_mode = if p0.read_bool(156) {
                        if p0.read_bool(128) { TM_PRED } else { H_PRED }
                    } else if p0.read_bool(163) {
                        V_PRED
                    } else {
                        DC_PRED
                    };
                    self.top_modes[mb_x * 4..mb_x * 4 + 4].fill(y_mode);
                    left_modes.fill(y_mode);
                } else {
                    for by in 0..4 {
                        let mut left_m = left_modes[by];
                        for bx in 0..4 {
                            let above_m = self.top_modes[mb_x * 4 + bx];
                            let prob = &KF_BMODE_PROBS[above_m as usize][left_m as usize];
                            left_m = decode_bmode(&mut p0, prob);
                            self.top_modes[mb_x * 4 + bx] = left_m;
                            b_modes[by * 4 + bx] = left_m;
                        }
                        left_modes[by] = left_m;
                    }
                }
                let uv_mode = if !p0.read_bool(142) {
                    DC_PRED
                } else if !p0.read_bool(114) {
                    V_PRED
                } else if p0.read_bool(183) {
                    TM_PRED
                } else {
                    H_PRED
                };
                if p0.is_eof() {
                    return Err(Error::Truncated);
                }

                // 2. Parse residual coefficients from token partition `tok_idx`.
                let mut y_coeffs = [0i16; 256];
                let mut u_coeffs = [0i16; 64];
                let mut v_coeffs = [0i16; 64];
                let mut y_has_ac = [false; 16];
                let mut y_has_dc = [false; 16];
                let mut u_has_ac = [false; 4];
                let mut u_has_dc = [false; 4];
                let mut v_has_ac = [false; 4];
                let mut v_has_dc = [false; 4];

                let has_any_nz = if mb_skip_flag {
                    self.top_nz[mb_x].nz = 0;
                    left_nz.nz = 0;
                    if !is_i4x4 {
                        self.top_nz[mb_x].nz_dc = 0;
                        left_nz.nz_dc = 0;
                    }
                    false
                } else {
                    let tbr = &mut token_decoders[tok_idx];
                    let q = &dqm[segment];
                    let first: usize;
                    let y_type: usize;
                    if !is_i4x4 {
                        let mut dc = [0i16; 16];
                        let ctx = (self.top_nz[mb_x].nz_dc + left_nz.nz_dc) as usize;
                        let nz = decode_coeffs(tbr, &coeff_probs[1], ctx, q.y2, 0, &mut dc);
                        let dc_flag = u8::from(nz > 0);
                        self.top_nz[mb_x].nz_dc = dc_flag;
                        left_nz.nz_dc = dc_flag;
                        if nz > 1 {
                            inverse_wht4x4(&dc, &mut y_coeffs);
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

                    let mut tnz = self.top_nz[mb_x].nz & 0x0F;
                    let mut lnz = left_nz.nz & 0x0F;
                    let mut any = false;
                    for by in 0..4 {
                        let mut l = lnz & 1;
                        for bx in 0..4 {
                            let idx = by * 4 + bx;
                            let ctx = (l + (tnz & 1)) as usize;
                            let block = <&mut [i16; 16]>::try_from(
                                &mut y_coeffs[idx * 16..(idx + 1) * 16],
                            )
                            .unwrap();
                            let nz = decode_coeffs(tbr, &coeff_probs[y_type], ctx, q.y1, first, block);
                            l = u8::from(nz > first);
                            tnz = (tnz >> 1) | (l << 7);
                            y_has_ac[idx] = nz > 1;
                            y_has_dc[idx] = block[0] != 0;
                            if y_has_ac[idx] || y_has_dc[idx] {
                                any = true;
                            }
                        }
                        tnz >>= 4;
                        lnz = (lnz >> 1) | (l << 7);
                    }
                    let mut out_t_nz = tnz;
                    let mut out_l_nz = lnz >> 4;

                    // U (ch=0) and V (ch=2)
                    for (ch_idx, (plane_coeffs, has_ac, has_dc)) in [
                        (&mut u_coeffs, &mut u_has_ac, &mut u_has_dc),
                        (&mut v_coeffs, &mut v_has_ac, &mut v_has_dc),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let shift = 4 + ch_idx * 2;
                        let mut c_tnz = self.top_nz[mb_x].nz >> shift;
                        let mut c_lnz = left_nz.nz >> shift;
                        for by in 0..2 {
                            let mut l = c_lnz & 1;
                            for bx in 0..2 {
                                let idx = by * 2 + bx;
                                let ctx = (l + (c_tnz & 1)) as usize;
                                let block = <&mut [i16; 16]>::try_from(
                                    &mut plane_coeffs[idx * 16..(idx + 1) * 16],
                                )
                                .unwrap();
                                let nz = decode_coeffs(tbr, &coeff_probs[2], ctx, q.uv, 0, block);
                                l = u8::from(nz > 0);
                                c_tnz = (c_tnz >> 1) | (l << 3);
                                has_ac[idx] = nz > 1;
                                has_dc[idx] = block[0] != 0;
                                if has_ac[idx] || has_dc[idx] {
                                    any = true;
                                }
                            }
                            c_tnz >>= 2;
                            c_lnz = (c_lnz >> 1) | (l << 5);
                        }
                        out_t_nz |= (c_tnz & 0x03) << shift;
                        out_l_nz |= ((c_lnz >> 4) & 0x03) << shift;
                    }

                    self.top_nz[mb_x].nz = out_t_nz;
                    left_nz.nz = out_l_nz;
                    if tbr.is_eof() {
                        return Err(Error::Truncated);
                    }
                    any
                };

                // Record loop-filter parameters for this MB.
                if filter_type > 0 {
                    let mut fi = fstrengths[segment][usize::from(is_i4x4)];
                    fi.inner |= has_any_nz;
                    self.filter_infos[mb_y * mb_w + mb_x] = fi;
                }

                // 3. Populate border neighbors & predict + add residuals into scratch.
                let y_off = MB_STRIDE + 4; // row 1, col 4
                let uv_off = MB_STRIDE + 4;

                // Top & top-left borders.
                if mb_y == 0 {
                    y_buf[3..24].fill(127);
                    u_buf[3..12].fill(127);
                    v_buf[3..12].fill(127);
                } else {
                    let prev_y_row = (mb_y * 16 - 1) * y_stride + mb_x * 16;
                    y_buf[4..20].copy_from_slice(&self.y_plane[prev_y_row..prev_y_row + 16]);
                    y_buf[3] = if mb_x == 0 {
                        129
                    } else {
                        self.y_plane[prev_y_row - 1]
                    };
                    if mb_x + 1 < mb_w {
                        y_buf[20..24].copy_from_slice(&self.y_plane[prev_y_row + 16..prev_y_row + 20]);
                    } else {
                        let edge = self.y_plane[prev_y_row + 15];
                        y_buf[20..24].fill(edge);
                    }

                    let prev_uv_row = (mb_y * 8 - 1) * uv_stride + mb_x * 8;
                    u_buf[4..12].copy_from_slice(&self.u_plane[prev_uv_row..prev_uv_row + 8]);
                    v_buf[4..12].copy_from_slice(&self.v_plane[prev_uv_row..prev_uv_row + 8]);
                    if mb_x == 0 {
                        u_buf[3] = 129;
                        v_buf[3] = 129;
                    } else {
                        u_buf[3] = self.u_plane[prev_uv_row - 1];
                        v_buf[3] = self.v_plane[prev_uv_row - 1];
                    }
                }

                // Left borders.
                if mb_x == 0 {
                    for r in 0..16 {
                        y_buf[y_off + r * MB_STRIDE - 1] = 129;
                    }
                    for r in 0..8 {
                        u_buf[uv_off + r * MB_STRIDE - 1] = 129;
                        v_buf[uv_off + r * MB_STRIDE - 1] = 129;
                    }
                } else {
                    let y_left = mb_y * 16 * y_stride + mb_x * 16 - 1;
                    for r in 0..16 {
                        y_buf[y_off + r * MB_STRIDE - 1] = self.y_plane[y_left + r * y_stride];
                    }
                    let uv_left = mb_y * 8 * uv_stride + mb_x * 8 - 1;
                    for r in 0..8 {
                        u_buf[uv_off + r * MB_STRIDE - 1] = self.u_plane[uv_left + r * uv_stride];
                        v_buf[uv_off + r * MB_STRIDE - 1] = self.v_plane[uv_left + r * uv_stride];
                    }
                }

                // Reconstruct luma.
                if is_i4x4 {
                    // Replicate top-right 4 pixels down to rows 4, 8, 12 (for sub-block rows 1, 2, 3).
                    let tr = [y_buf[20], y_buf[21], y_buf[22], y_buf[23]];
                    for sub_row in 1..4 {
                        let dst_tr = sub_row * 4 * MB_STRIDE + 20;
                        y_buf[dst_tr..dst_tr + 4].copy_from_slice(&tr);
                    }
                    for by in 0..4 {
                        for bx in 0..4 {
                            let idx = by * 4 + bx;
                            let sub_off = y_off + by * 4 * MB_STRIDE + bx * 4;
                            predict_4x4(b_modes[idx], &mut y_buf, sub_off, MB_STRIDE);
                            if y_has_ac[idx] {
                                let blk = <&[i16; 16]>::try_from(&y_coeffs[idx * 16..(idx + 1) * 16])
                                    .unwrap();
                                inverse_dct4x4_add(blk, &mut y_buf, sub_off, MB_STRIDE);
                            } else if y_has_dc[idx] {
                                inverse_dct4x4_dc_add(y_coeffs[idx * 16], &mut y_buf, sub_off, MB_STRIDE);
                            }
                        }
                    }
                } else {
                    predict_16x16(y_mode, mb_y > 0, mb_x > 0, &mut y_buf, y_off, MB_STRIDE);
                    for by in 0..4 {
                        for bx in 0..4 {
                            let idx = by * 4 + bx;
                            let sub_off = y_off + by * 4 * MB_STRIDE + bx * 4;
                            if y_has_ac[idx] {
                                let blk = <&[i16; 16]>::try_from(&y_coeffs[idx * 16..(idx + 1) * 16])
                                    .unwrap();
                                inverse_dct4x4_add(blk, &mut y_buf, sub_off, MB_STRIDE);
                            } else if y_has_dc[idx] {
                                inverse_dct4x4_dc_add(y_coeffs[idx * 16], &mut y_buf, sub_off, MB_STRIDE);
                            }
                        }
                    }
                }

                // Reconstruct chroma U and V.
                predict_8x8(uv_mode, mb_y > 0, mb_x > 0, &mut u_buf, uv_off, MB_STRIDE);
                predict_8x8(uv_mode, mb_y > 0, mb_x > 0, &mut v_buf, uv_off, MB_STRIDE);
                for by in 0..2 {
                    for bx in 0..2 {
                        let idx = by * 2 + bx;
                        let sub_off = uv_off + by * 4 * MB_STRIDE + bx * 4;
                        if u_has_ac[idx] {
                            let blk = <&[i16; 16]>::try_from(&u_coeffs[idx * 16..(idx + 1) * 16])
                                .unwrap();
                            inverse_dct4x4_add(blk, &mut u_buf, sub_off, MB_STRIDE);
                        } else if u_has_dc[idx] {
                            inverse_dct4x4_dc_add(u_coeffs[idx * 16], &mut u_buf, sub_off, MB_STRIDE);
                        }
                        if v_has_ac[idx] {
                            let blk = <&[i16; 16]>::try_from(&v_coeffs[idx * 16..(idx + 1) * 16])
                                .unwrap();
                            inverse_dct4x4_add(blk, &mut v_buf, sub_off, MB_STRIDE);
                        } else if v_has_dc[idx] {
                            inverse_dct4x4_dc_add(v_coeffs[idx * 16], &mut v_buf, sub_off, MB_STRIDE);
                        }
                    }
                }

                // Copy reconstructed MB into frame planes.
                for r in 0..16 {
                    let src_r = y_off + r * MB_STRIDE;
                    let dst_r = (mb_y * 16 + r) * y_stride + mb_x * 16;
                    self.y_plane[dst_r..dst_r + 16].copy_from_slice(&y_buf[src_r..src_r + 16]);
                }
                for r in 0..8 {
                    let src_r = uv_off + r * MB_STRIDE;
                    let dst_r = (mb_y * 8 + r) * uv_stride + mb_x * 8;
                    self.u_plane[dst_r..dst_r + 8].copy_from_slice(&u_buf[src_r..src_r + 8]);
                    self.v_plane[dst_r..dst_r + 8].copy_from_slice(&v_buf[src_r..src_r + 8]);
                }
            }
        }

        // 4. In-loop deblocking filter (RFC 6386 §15: raster order across macroblocks).
        if filter_type > 0 {
            for mb_y in 0..mb_h {
                for mb_x in 0..mb_w {
                    let fi = self.filter_infos[mb_y * mb_w + mb_x];
                    filter_macroblock(
                        filter_type,
                        fi,
                        mb_x,
                        mb_y,
                        &mut self.y_plane,
                        y_stride,
                        &mut self.u_plane,
                        &mut self.v_plane,
                        uv_stride,
                    );
                }
            }
        }

        // 5. YUV 4:2:0 -> BGRA (bit-exact BT.601 fancy upsampling).
        yuv420_to_bgra_fancy(
            width,
            height,
            &self.y_plane,
            y_stride,
            &self.u_plane,
            &self.v_plane,
            uv_stride,
            dst,
        );
        Ok(())
    }
}

fn precompute_filter_strengths(
    seg: &SegmentHeader,
    fhdr: &FilterHeader,
) -> [[FilterParams; 2]; NUM_MB_SEGMENTS] {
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

#[inline]
fn decode_bmode(br: &mut BoolDecoder<'_>, prob: &[u8; 9]) -> u8 {
    if !br.read_bool(prob[0]) {
        B_DC_PRED
    } else if !br.read_bool(prob[1]) {
        B_TM_PRED
    } else if !br.read_bool(prob[2]) {
        B_VE_PRED
    } else if !br.read_bool(prob[3]) {
        if !br.read_bool(prob[4]) {
            B_HE_PRED
        } else if !br.read_bool(prob[5]) {
            B_RD_PRED
        } else {
            B_VR_PRED
        }
    } else if !br.read_bool(prob[6]) {
        B_LD_PRED
    } else if !br.read_bool(prob[7]) {
        B_VL_PRED
    } else if !br.read_bool(prob[8]) {
        B_HD_PRED
    } else {
        B_HU_PRED
    }
}

#[inline]
fn decode_large_coeff(br: &mut BoolDecoder<'_>, p: &[u8; NUM_PROBAS]) -> i32 {
    if !br.read_bool(p[3]) {
        if !br.read_bool(p[4]) {
            2
        } else {
            3 + i32::from(br.read_bool(p[5]))
        }
    } else if !br.read_bool(p[6]) {
        if !br.read_bool(p[7]) {
            5 + i32::from(br.read_bool(159))
        } else {
            7 + 2 * i32::from(br.read_bool(165)) + i32::from(br.read_bool(145))
        }
    } else {
        let bit1 = usize::from(br.read_bool(p[8]));
        let bit0 = usize::from(br.read_bool(p[9 + bit1]));
        let cat = 2 * bit1 + bit0;
        let table = match cat {
            0 => CAT3_PROBS,
            1 => CAT4_PROBS,
            2 => CAT5_PROBS,
            _ => CAT6_PROBS,
        };
        let mut v = 0i32;
        for &prob in table {
            v = (v << 1) + i32::from(br.read_bool(prob));
        }
        v + 3 + (8 << cat)
    }
}

/// Decodes one 4x4 block of quantized coefficients starting at zig-zag index `start`
/// (`0` or `1`), returning the position past the last non-zero coefficient.
fn decode_coeffs(
    br: &mut BoolDecoder<'_>,
    type_probs: &[[[u8; NUM_PROBAS]; NUM_CTX]; NUM_BANDS],
    mut ctx: usize,
    dq: [i16; 2],
    start: usize,
    out: &mut [i16; 16],
) -> usize {
    let mut n = start;
    while n < 16 {
        let mut p = &type_probs[COEFF_BANDS[n]][ctx];
        if !br.read_bool(p[0]) {
            return n; // DCT_EOB
        }
        while !br.read_bool(p[1]) {
            n += 1;
            if n == 16 {
                return 16;
            }
            p = &type_probs[COEFF_BANDS[n]][0];
        }
        let mag = if !br.read_bool(p[2]) {
            ctx = 1;
            1
        } else {
            ctx = 2;
            decode_large_coeff(br, p)
        };
        let signed = br.read_signed(mag);
        let q = dq[usize::from(n > 0)] as i32;
        out[ZIGZAG[n]] = (signed * q) as i16;
        n += 1;
    }
    16
}
