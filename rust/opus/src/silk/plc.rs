//! RFC 6716 §4.2 SILK Packet Loss Concealment (`silk/PLC.c`) and Comfort Noise Generation (`silk/CNG.c`).

#![forbid(unsafe_code)]

use crate::silk::dec::{SilkChannelState, SilkDecoderControl};
use crate::silk::math::{
    bwexpander, clz32, inverse32_var_q, lpc_analysis_filter, rshift_round, sat16, silk_rand, smlawb, smulbb, smulwb,
    smulww, sqrt_approx, sum_sqr_shift,
};
use crate::silk::nlsf::{lpc_inverse_pred_gain, nlsf2a};
use crate::silk::tables::{
    CNG_BUF_MASK_MAX, CNG_GAIN_SMTH_Q16, CNG_NLSF_SMTH_Q16, LTP_ORDER, MAX_FRAME_LENGTH, MAX_LPC_ORDER, MAX_NB_SUBFR,
    MAX_SUB_FRAME_LENGTH, TYPE_NO_VOICE_ACTIVITY, TYPE_VOICED,
};

const HARM_ATT_Q15: [i16; 2] = [32440, 31130]; // 0.99, 0.95
const PLC_RAND_ATTENUATE_V_Q15: [i16; 2] = [31130, 26214]; // 0.95, 0.80
const PLC_RAND_ATTENUATE_UV_Q15: [i16; 2] = [32440, 29491]; // 0.99, 0.90

const BWE_COEF_Q16: i32 = 64881; // SILK_FIX_CONST(0.99, 16)
const V_PITCH_GAIN_START_MIN_Q14: i32 = 11469; // 0.70
const V_PITCH_GAIN_START_MAX_Q14: i32 = 15565; // 0.95
const MAX_PITCH_LAG_MS: usize = 18;
const RAND_BUF_SIZE: usize = 128;
const RAND_BUF_MASK: usize = RAND_BUF_SIZE - 1;
const LOG2_INV_LPC_GAIN_HIGH_THRES: u32 = 3;
const LOG2_INV_LPC_GAIN_LOW_THRES: u32 = 8;
const PITCH_DRIFT_FAC_Q16: i32 = 655; // 0.01

#[derive(Clone)]
pub struct SilkPlcState {
    pub pitch_l_q8: i32,
    pub ltp_coef_q14: [i16; LTP_ORDER],
    pub prev_lpc_q12: [i16; MAX_LPC_ORDER],
    pub last_frame_lost: bool,
    pub rand_seed: i32,
    pub rand_scale_q14: i16,
    pub conc_energy: i32,
    pub conc_energy_shift: i32,
    pub prev_ltp_scale_q14: i16,
    pub prev_gain_q16: [i32; 2],
    pub fs_khz: usize,
    pub nb_subfr: usize,
    pub subfr_length: usize,
}

impl Default for SilkPlcState {
    fn default() -> Self {
        Self {
            pitch_l_q8: 0,
            ltp_coef_q14: [0; LTP_ORDER],
            prev_lpc_q12: [0; MAX_LPC_ORDER],
            last_frame_lost: false,
            rand_seed: 0,
            rand_scale_q14: 0,
            conc_energy: 0,
            conc_energy_shift: 0,
            prev_ltp_scale_q14: 0,
            prev_gain_q16: [65536, 65536],
            fs_khz: 0,
            nb_subfr: 2,
            subfr_length: 20,
        }
    }
}

#[derive(Clone)]
pub struct SilkCngState {
    pub cng_exc_buf_q14: [i32; MAX_FRAME_LENGTH],
    pub cng_smth_nlsf_q15: [i16; MAX_LPC_ORDER],
    pub cng_synth_state: [i32; MAX_LPC_ORDER],
    pub cng_smth_gain_q16: i32,
    pub rand_seed: i32,
    pub fs_khz: usize,
}

impl Default for SilkCngState {
    fn default() -> Self {
        Self {
            cng_exc_buf_q14: [0; MAX_FRAME_LENGTH],
            cng_smth_nlsf_q15: [0; MAX_LPC_ORDER],
            cng_synth_state: [0; MAX_LPC_ORDER],
            cng_smth_gain_q16: 0,
            rand_seed: 3_176_576,
            fs_khz: 0,
        }
    }
}

pub fn plc_reset(dec: &mut SilkChannelState) {
    dec.plc.pitch_l_q8 = (dec.frame_length as i32) << 7;
    dec.plc.prev_gain_q16 = [65536, 65536];
    dec.plc.subfr_length = 20;
    dec.plc.nb_subfr = 2;
}

pub fn silk_plc(dec: &mut SilkChannelState, ctrl: &mut SilkDecoderControl, frame: &mut [i16], lost: bool) {
    if dec.fs_khz != dec.plc.fs_khz {
        plc_reset(dec);
        dec.plc.fs_khz = dec.fs_khz;
    }

    if lost {
        plc_conceal(dec, ctrl, frame);
        dec.loss_cnt += 1;
    } else {
        plc_update(dec, ctrl);
    }
}

fn plc_update(dec: &mut SilkChannelState, ctrl: &SilkDecoderControl) {
    dec.prev_signal_type = dec.indices.signal_type;
    let mut ltp_gain_q14 = 0i32;

    if dec.indices.signal_type == TYPE_VOICED {
        let last_pitch = ctrl.pitch_l[dec.nb_subfr - 1];
        let mut j = 0usize;
        while ((j * dec.subfr_length) as i32) < last_pitch && j < dec.nb_subfr {
            let sub = dec.nb_subfr - 1 - j;
            let mut temp_ltp_gain_q14 = 0i32;
            for i in 0..LTP_ORDER {
                temp_ltp_gain_q14 += ctrl.ltp_coef_q14[sub * LTP_ORDER + i] as i32;
            }
            if temp_ltp_gain_q14 > ltp_gain_q14 {
                ltp_gain_q14 = temp_ltp_gain_q14;
                dec.plc
                    .ltp_coef_q14
                    .copy_from_slice(&ctrl.ltp_coef_q14[sub * LTP_ORDER..(sub + 1) * LTP_ORDER]);
                dec.plc.pitch_l_q8 = ctrl.pitch_l[sub] << 8;
            }
            j += 1;
        }

        dec.plc.ltp_coef_q14 = [0; LTP_ORDER];
        dec.plc.ltp_coef_q14[LTP_ORDER / 2] = ltp_gain_q14 as i16;

        if ltp_gain_q14 < V_PITCH_GAIN_START_MIN_Q14 {
            let tmp = V_PITCH_GAIN_START_MIN_Q14 << 10;
            let scale_q10 = tmp / ltp_gain_q14.max(1);
            for c in &mut dec.plc.ltp_coef_q14 {
                *c = (smulbb(*c as i32, scale_q10) >> 10) as i16;
            }
        } else if ltp_gain_q14 > V_PITCH_GAIN_START_MAX_Q14 {
            let tmp = V_PITCH_GAIN_START_MAX_Q14 << 14;
            let scale_q14 = tmp / ltp_gain_q14.max(1);
            for c in &mut dec.plc.ltp_coef_q14 {
                *c = (smulbb(*c as i32, scale_q14) >> 14) as i16;
            }
        }
    } else {
        dec.plc.pitch_l_q8 = ((dec.fs_khz * 18) as i32) << 8;
        dec.plc.ltp_coef_q14 = [0; LTP_ORDER];
    }

    dec.plc.prev_lpc_q12[..dec.lpc_order].copy_from_slice(&ctrl.pred_coef_q12[1][..dec.lpc_order]);
    dec.plc.prev_ltp_scale_q14 = ctrl.ltp_scale_q14 as i16;
    dec.plc.prev_gain_q16 = [ctrl.gains_q16[dec.nb_subfr - 2], ctrl.gains_q16[dec.nb_subfr - 1]];
    dec.plc.subfr_length = dec.subfr_length;
    dec.plc.nb_subfr = dec.nb_subfr;
}

fn plc_conceal(dec: &mut SilkChannelState, ctrl: &mut SilkDecoderControl, frame: &mut [i16]) {
    let prev_gain_q10 = [dec.plc.prev_gain_q16[0] >> 6, dec.plc.prev_gain_q16[1] >> 6];

    if dec.first_frame_after_reset {
        dec.plc.prev_lpc_q12 = [0; MAX_LPC_ORDER];
    }

    let subfr_len_plc = dec.plc.subfr_length;
    let nb_subfr_plc = dec.plc.nb_subfr;
    let mut exc_buf = [0i16; 2 * MAX_SUB_FRAME_LENGTH];
    for (k, &pg) in prev_gain_q10.iter().enumerate() {
        let exc_base = (k + nb_subfr_plc - 2) * subfr_len_plc;
        let out_base = k * subfr_len_plc;
        for i in 0..subfr_len_plc {
            exc_buf[out_base + i] = sat16(smulww(dec.exc_q14[exc_base + i], pg) >> 8);
        }
    }

    let (energy1, shift1) = sum_sqr_shift(&exc_buf[..subfr_len_plc]);
    let (energy2, shift2) = sum_sqr_shift(&exc_buf[subfr_len_plc..2 * subfr_len_plc]);

    let rand_start = if (energy1 >> (shift2 as u32)) < (energy2 >> (shift1 as u32)) {
        ((nb_subfr_plc - 1) * subfr_len_plc).saturating_sub(RAND_BUF_SIZE)
    } else {
        (nb_subfr_plc * subfr_len_plc).saturating_sub(RAND_BUF_SIZE)
    };

    let mut b_q14 = dec.plc.ltp_coef_q14;
    let mut rand_scale_q14 = dec.plc.rand_scale_q14;

    let att_idx = dec.loss_cnt.min(1);
    let harm_gain_q15 = HARM_ATT_Q15[att_idx] as i32;
    let mut rand_gain_q15 = if dec.prev_signal_type == TYPE_VOICED {
        PLC_RAND_ATTENUATE_V_Q15[att_idx] as i32
    } else {
        PLC_RAND_ATTENUATE_UV_Q15[att_idx] as i32
    };

    bwexpander(&mut dec.plc.prev_lpc_q12[..dec.lpc_order], BWE_COEF_Q16);
    let mut a_q12 = [0i16; MAX_LPC_ORDER];
    a_q12[..dec.lpc_order].copy_from_slice(&dec.plc.prev_lpc_q12[..dec.lpc_order]);

    if dec.loss_cnt == 0 {
        rand_scale_q14 = 1i16 << 14;
        if dec.prev_signal_type == TYPE_VOICED {
            for &b in &b_q14 {
                rand_scale_q14 = rand_scale_q14.saturating_sub(b);
            }
            rand_scale_q14 = rand_scale_q14.max(3277);
            rand_scale_q14 = (smulbb(rand_scale_q14 as i32, dec.plc.prev_ltp_scale_q14 as i32) >> 14) as i16;
        } else {
            let inv_gain_q30 = lpc_inverse_pred_gain(&dec.plc.prev_lpc_q12[..dec.lpc_order], dec.lpc_order);
            let mut down_scale_q30 = ((1i32 << 30) >> LOG2_INV_LPC_GAIN_HIGH_THRES).min(inv_gain_q30);
            down_scale_q30 = ((1i32 << 30) >> LOG2_INV_LPC_GAIN_LOW_THRES).max(down_scale_q30);
            down_scale_q30 <<= LOG2_INV_LPC_GAIN_HIGH_THRES;
            rand_gain_q15 = smulwb(down_scale_q30, rand_gain_q15) >> 14;
        }
    }

    let mut rand_seed = dec.plc.rand_seed;
    let max_lag = (MAX_PITCH_LAG_MS * dec.fs_khz) as i32;
    let max_safe_lag = (dec.ltp_mem_length.saturating_sub(dec.lpc_order + LTP_ORDER / 2 + 1)) as i32;
    let mut lag = rshift_round(dec.plc.pitch_l_q8, 8).clamp(1, max_safe_lag.min(max_lag));
    let mut s_ltp_buf_idx = dec.ltp_mem_length;

    let mut s_ltp = [0i16; MAX_FRAME_LENGTH];
    let mut s_ltp_q14 = [0i32; 2 * MAX_FRAME_LENGTH];

    let idx = dec.ltp_mem_length - (lag as usize) - dec.lpc_order - LTP_ORDER / 2;
    lpc_analysis_filter(
        &mut s_ltp[idx..dec.ltp_mem_length],
        &dec.out_buf[idx..dec.ltp_mem_length],
        &a_q12,
        dec.ltp_mem_length - idx,
        dec.lpc_order,
    );

    let inv_gain_q30 = inverse32_var_q(dec.plc.prev_gain_q16[1], 46).min(i32::MAX >> 1);
    for i in (idx + dec.lpc_order)..dec.ltp_mem_length {
        s_ltp_q14[i] = smulwb(inv_gain_q30, s_ltp[i] as i32);
    }

    // LTP synthesis filtering.
    for _ in 0..dec.nb_subfr {
        let pred_base = s_ltp_buf_idx - (lag as usize) + LTP_ORDER / 2;
        for pred_lag_idx in pred_base..pred_base + dec.subfr_length {
            let mut ltp_pred_q12 = 2i32;
            ltp_pred_q12 = smlawb(ltp_pred_q12, s_ltp_q14[pred_lag_idx], b_q14[0] as i32);
            ltp_pred_q12 = smlawb(ltp_pred_q12, s_ltp_q14[pred_lag_idx - 1], b_q14[1] as i32);
            ltp_pred_q12 = smlawb(ltp_pred_q12, s_ltp_q14[pred_lag_idx - 2], b_q14[2] as i32);
            ltp_pred_q12 = smlawb(ltp_pred_q12, s_ltp_q14[pred_lag_idx - 3], b_q14[3] as i32);
            ltp_pred_q12 = smlawb(ltp_pred_q12, s_ltp_q14[pred_lag_idx - 4], b_q14[4] as i32);

            rand_seed = silk_rand(rand_seed);
            let r_idx = ((rand_seed >> 25) as usize) & RAND_BUF_MASK;
            let exc_val = smlawb(ltp_pred_q12, dec.exc_q14[rand_start + r_idx], rand_scale_q14 as i32);
            s_ltp_q14[s_ltp_buf_idx] = ((exc_val as u32) << 2) as i32;
            s_ltp_buf_idx += 1;
        }

        for b in &mut b_q14 {
            *b = (smulbb(harm_gain_q15, *b as i32) >> 15) as i16;
        }
        rand_scale_q14 = (smulbb(rand_scale_q14 as i32, rand_gain_q15) >> 15) as i16;

        dec.plc.pitch_l_q8 = smlawb(dec.plc.pitch_l_q8, dec.plc.pitch_l_q8, PITCH_DRIFT_FAC_Q16);
        dec.plc.pitch_l_q8 = dec.plc.pitch_l_q8.min(max_lag << 8);
        lag = rshift_round(dec.plc.pitch_l_q8, 8).clamp(1, max_lag);
    }

    // LPC synthesis filtering.
    let s_lpc_base = dec.ltp_mem_length - MAX_LPC_ORDER;
    s_ltp_q14[s_lpc_base..s_lpc_base + MAX_LPC_ORDER].copy_from_slice(&dec.s_lpc_q14_buf);

    for (i, frame_slot) in frame.iter_mut().enumerate().take(dec.frame_length) {
        let p = s_lpc_base + MAX_LPC_ORDER + i;
        let mut lpc_pred_q10 = (dec.lpc_order >> 1) as i32;
        lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - 1], a_q12[0] as i32);
        lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - 2], a_q12[1] as i32);
        lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - 3], a_q12[2] as i32);
        lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - 4], a_q12[3] as i32);
        lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - 5], a_q12[4] as i32);
        lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - 6], a_q12[5] as i32);
        lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - 7], a_q12[6] as i32);
        lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - 8], a_q12[7] as i32);
        lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - 9], a_q12[8] as i32);
        lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - 10], a_q12[9] as i32);
        for j in 10..dec.lpc_order {
            lpc_pred_q10 = smlawb(lpc_pred_q10, s_ltp_q14[p - j - 1], a_q12[j] as i32);
        }

        s_ltp_q14[p] = s_ltp_q14[p].wrapping_add(((lpc_pred_q10 as u32) << 4) as i32);
        *frame_slot = sat16(rshift_round(smulww(s_ltp_q14[p], prev_gain_q10[1]), 8));
    }

    dec.s_lpc_q14_buf
        .copy_from_slice(&s_ltp_q14[s_lpc_base + dec.frame_length..s_lpc_base + dec.frame_length + MAX_LPC_ORDER]);

    dec.plc.ltp_coef_q14 = b_q14;
    dec.plc.rand_seed = rand_seed;
    dec.plc.rand_scale_q14 = rand_scale_q14;
    ctrl.pitch_l = [lag; MAX_NB_SUBFR];
}

/// Smoothly connects concealed frames with the next good received frame (`silk_PLC_glue_frames`).
pub fn silk_plc_glue_frames(dec: &mut SilkChannelState, frame: &mut [i16], length: usize) {
    if dec.loss_cnt != 0 {
        let (e, s) = sum_sqr_shift(&frame[..length]);
        dec.plc.conc_energy = e;
        dec.plc.conc_energy_shift = s;
        dec.plc.last_frame_lost = true;
    } else {
        if dec.plc.last_frame_lost {
            let (mut energy, energy_shift) = sum_sqr_shift(&frame[..length]);
            if energy_shift > dec.plc.conc_energy_shift {
                dec.plc.conc_energy >>= (energy_shift - dec.plc.conc_energy_shift) as u32;
            } else if energy_shift < dec.plc.conc_energy_shift {
                energy >>= (dec.plc.conc_energy_shift - energy_shift) as u32;
            }

            if energy > dec.plc.conc_energy {
                let lz = (clz32(dec.plc.conc_energy) - 1).clamp(0, 31);
                dec.plc.conc_energy = ((dec.plc.conc_energy as u32) << (lz as u32)) as i32;
                energy >>= (24 - lz).max(0) as u32;

                let frac_q24 = dec.plc.conc_energy / energy.max(1);
                let mut gain_q16 = ((sqrt_approx(frac_q24) as u32) << 4) as i32;
                let mut slope_q16 = ((1i32 << 16) - gain_q16) / (length as i32);
                slope_q16 = ((slope_q16 as u32) << 2) as i32;

                for sample in &mut frame[..length] {
                    *sample = smulwb(gain_q16, *sample as i32) as i16;
                    gain_q16 = gain_q16.wrapping_add(slope_q16);
                    if gain_q16 > (1i32 << 16) {
                        break;
                    }
                }
            }
        }
        dec.plc.last_frame_lost = false;
    }
}

pub fn cng_reset(dec: &mut SilkChannelState) {
    let lpc_order = dec.lpc_order;
    if lpc_order > 0 {
        let nlsf_step_q15 = (i16::MAX as i32) / ((lpc_order + 1) as i32);
        let mut nlsf_acc_q15 = 0i32;
        for slot in dec.cng.cng_smth_nlsf_q15.iter_mut().take(lpc_order) {
            nlsf_acc_q15 += nlsf_step_q15;
            *slot = nlsf_acc_q15 as i16;
        }
    }
    dec.cng.cng_smth_gain_q16 = 0;
    dec.cng.rand_seed = 3_176_576;
}

fn cng_exc(residual_q10: &mut [i32], exc_buf_q14: &[i32; MAX_FRAME_LENGTH], gain_q16: i32, rand_seed: &mut i32) {
    let length = residual_q10.len();
    let mut exc_mask = CNG_BUF_MASK_MAX;
    while exc_mask > length {
        exc_mask >>= 1;
    }
    let mut seed = *rand_seed;
    let gain_q12 = gain_q16 >> 4;
    for slot in residual_q10.iter_mut() {
        seed = silk_rand(seed);
        let idx = ((seed >> 24) as usize) & exc_mask;
        *slot = sat16(smulww(exc_buf_q14[idx], gain_q12)) as i32;
    }
    *rand_seed = seed;
}

/// Updates CNG estimates and adds comfort noise during loss/DTX (`silk_CNG`).
pub fn silk_cng(dec: &mut SilkChannelState, ctrl: &SilkDecoderControl, frame: &mut [i16], length: usize) {
    if dec.fs_khz != dec.cng.fs_khz {
        cng_reset(dec);
        dec.cng.fs_khz = dec.fs_khz;
    }

    if dec.loss_cnt == 0 && dec.prev_signal_type == TYPE_NO_VOICE_ACTIVITY {
        for i in 0..dec.lpc_order {
            let diff = (dec.prev_nlsf_q15[i] as i32) - (dec.cng.cng_smth_nlsf_q15[i] as i32);
            dec.cng.cng_smth_nlsf_q15[i] =
                (dec.cng.cng_smth_nlsf_q15[i] as i32 + smulwb(diff, CNG_NLSF_SMTH_Q16)) as i16;
        }

        let mut max_gain_q16 = 0i32;
        let mut subfr = 0usize;
        for (i, &g) in ctrl.gains_q16.iter().enumerate().take(dec.nb_subfr) {
            if g > max_gain_q16 {
                max_gain_q16 = g;
                subfr = i;
            }
        }

        let move_count = (dec.nb_subfr - 1) * dec.subfr_length;
        dec.cng.cng_exc_buf_q14.copy_within(0..move_count, dec.subfr_length);
        dec.cng.cng_exc_buf_q14[..dec.subfr_length]
            .copy_from_slice(&dec.exc_q14[subfr * dec.subfr_length..(subfr + 1) * dec.subfr_length]);

        for &g in ctrl.gains_q16.iter().take(dec.nb_subfr) {
            let diff = g - dec.cng.cng_smth_gain_q16;
            dec.cng.cng_smth_gain_q16 = dec.cng.cng_smth_gain_q16.wrapping_add(smulwb(diff, CNG_GAIN_SMTH_Q16));
        }
    }

    if dec.loss_cnt != 0 {
        let mut cng_sig_q10 = [0i32; MAX_FRAME_LENGTH + MAX_LPC_ORDER];
        cng_exc(
            &mut cng_sig_q10[MAX_LPC_ORDER..MAX_LPC_ORDER + length],
            &dec.cng.cng_exc_buf_q14,
            dec.cng.cng_smth_gain_q16,
            &mut dec.cng.rand_seed,
        );

        let mut a_q12 = [0i16; MAX_LPC_ORDER];
        nlsf2a(&mut a_q12, &dec.cng.cng_smth_nlsf_q15, dec.lpc_order);

        cng_sig_q10[..MAX_LPC_ORDER].copy_from_slice(&dec.cng.cng_synth_state);
        for (i, frame_slot) in frame.iter_mut().enumerate().take(length) {
            let p = MAX_LPC_ORDER + i;
            let mut sum_q6 = (dec.lpc_order >> 1) as i32;
            sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 1], a_q12[0] as i32);
            sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 2], a_q12[1] as i32);
            sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 3], a_q12[2] as i32);
            sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 4], a_q12[3] as i32);
            sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 5], a_q12[4] as i32);
            sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 6], a_q12[5] as i32);
            sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 7], a_q12[6] as i32);
            sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 8], a_q12[7] as i32);
            sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 9], a_q12[8] as i32);
            sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 10], a_q12[9] as i32);
            if dec.lpc_order == 16 {
                sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 11], a_q12[10] as i32);
                sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 12], a_q12[11] as i32);
                sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 13], a_q12[12] as i32);
                sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 14], a_q12[13] as i32);
                sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 15], a_q12[14] as i32);
                sum_q6 = smlawb(sum_q6, cng_sig_q10[p - 16], a_q12[15] as i32);
            }
            cng_sig_q10[p] = cng_sig_q10[p].wrapping_add(((sum_q6 as u32) << 4) as i32);
            *frame_slot = sat16((*frame_slot as i32).wrapping_add(rshift_round(cng_sig_q10[p], 10)));
        }
        dec.cng
            .cng_synth_state
            .copy_from_slice(&cng_sig_q10[length..length + MAX_LPC_ORDER]);
    } else {
        dec.cng.cng_synth_state[..dec.lpc_order].fill(0);
    }
}
