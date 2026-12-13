//! RFC 6716 §4.2.7.5 + RFC 8251 §6/§7 NLSF decoding, Laroia weighting,
//! stabilization, NLSF->LPC conversion, and LPC stability / inverse prediction gain.

#![forbid(unsafe_code)]

use crate::silk::math::{
    bwexpander_32, clz32, inverse32_var_q, rshift_round, rshift_round64, sat16, smlawb, smmul, smulbb, sqrt_approx,
};
use crate::silk::tables::{
    LSF_COS_TAB_FIX_Q12, MAX_LPC_ORDER, MAX_LPC_STABILIZE_ITERATIONS, NLSF_QUANT_LEVEL_ADJ_Q10,
    NLSF_QUANT_MAX_AMPLITUDE, NLSF_W_Q, NlsfCodebook,
};

/// Unpacks predictor values and entropy table offsets for a CB1 vector (`silk_NLSF_unpack`).
pub fn nlsf_unpack(
    ec_ix: &mut [i16; MAX_LPC_ORDER],
    pred_q8: &mut [u8; MAX_LPC_ORDER],
    cb: &NlsfCodebook,
    cb1_index: usize,
) {
    let order = cb.order;
    let stride = (2 * NLSF_QUANT_MAX_AMPLITUDE + 1) as i16;
    let ec_sel = &cb.ec_sel[cb1_index * (order / 2)..];
    let mut i = 0usize;
    while i < order {
        let entry = ec_sel[i / 2];
        ec_ix[i] = (((entry >> 1) & 7) as i16) * stride;
        let idx0 = i + ((entry & 1) as usize) * (order - 1);
        pred_q8[i] = cb.pred_q8.get(idx0).copied().unwrap_or(0);
        ec_ix[i + 1] = (((entry >> 5) & 7) as i16) * stride;
        let idx1 = i + (((entry >> 4) & 1) as usize) * (order - 1) + 1;
        pred_q8[i + 1] = cb.pred_q8.get(idx1).copied().unwrap_or(0);
        i += 2;
    }
}

/// Predictive dequantizer for NLSF residuals (`silk_NLSF_residual_dequant`).
fn nlsf_residual_dequant(
    x_q10: &mut [i16; MAX_LPC_ORDER],
    indices: &[i8],
    pred_coef_q8: &[u8; MAX_LPC_ORDER],
    quant_step_size_q16: i32,
    order: usize,
) {
    let mut out_q10 = 0i32;
    for i in (0..order).rev() {
        let pred_q10 = smulbb(out_q10, pred_coef_q8[i] as i32) >> 8;
        out_q10 = (((indices[i] as i32) as u32) << 10) as i32;
        if out_q10 > 0 {
            out_q10 -= NLSF_QUANT_LEVEL_ADJ_Q10 as i32;
        } else if out_q10 < 0 {
            out_q10 += NLSF_QUANT_LEVEL_ADJ_Q10 as i32;
        }
        out_q10 = smlawb(pred_q10, out_q10, quant_step_size_q16);
        x_q10[i] = out_q10 as i16;
    }
}

/// Laroia low-complexity NLSF weights (`silk_NLSF_VQ_weights_laroia`).
fn nlsf_vq_weights_laroia(p_nlsf_w: &mut [i16; MAX_LPC_ORDER], p_nlsf_q15: &[i16; MAX_LPC_ORDER], d: usize) {
    let num = 1i32 << (15 + NLSF_W_Q);

    let mut tmp1 = (p_nlsf_q15[0] as i32).max(1);
    tmp1 = num / tmp1;
    let mut tmp2 = ((p_nlsf_q15[1] as i32) - (p_nlsf_q15[0] as i32)).max(1);
    tmp2 = num / tmp2;
    p_nlsf_w[0] = (tmp1 + tmp2).min(i16::MAX as i32) as i16;

    let mut k = 1usize;
    while k < d - 1 {
        tmp1 = ((p_nlsf_q15[k + 1] as i32) - (p_nlsf_q15[k] as i32)).max(1);
        tmp1 = num / tmp1;
        p_nlsf_w[k] = (tmp1 + tmp2).min(i16::MAX as i32) as i16;

        tmp2 = ((p_nlsf_q15[k + 2] as i32) - (p_nlsf_q15[k + 1] as i32)).max(1);
        tmp2 = num / tmp2;
        p_nlsf_w[k + 1] = (tmp1 + tmp2).min(i16::MAX as i32) as i16;
        k += 2;
    }

    tmp1 = ((1i32 << 15) - (p_nlsf_q15[d - 1] as i32)).max(1);
    tmp1 = num / tmp1;
    p_nlsf_w[d - 1] = (tmp1 + tmp2).min(i16::MAX as i32) as i16;
}

/// Insertion sort for `i16` (`silk_insertion_sort_increasing_all_values_int16`).
fn insertion_sort_i16(a: &mut [i16]) {
    for i in 1..a.len() {
        let value = a[i];
        let mut j = i;
        while j > 0 && value < a[j - 1] {
            a[j] = a[j - 1];
            j -= 1;
        }
        a[j] = value;
    }
}

/// Stabilizes an NLSF vector (`silk_NLSF_stabilize`, including RFC 8251 §7 saturating add).
pub fn nlsf_stabilize(nlsf_q15: &mut [i16], delta_min_q15: &[i16], l: usize) {
    const MAX_LOOPS: usize = 20;

    for _ in 0..MAX_LOOPS {
        let mut min_diff_q15 = (nlsf_q15[0] as i32) - (delta_min_q15[0] as i32);
        let mut idx = 0usize;

        for i in 1..l {
            let diff_q15 = (nlsf_q15[i] as i32) - ((nlsf_q15[i - 1] as i32) + (delta_min_q15[i] as i32));
            if diff_q15 < min_diff_q15 {
                min_diff_q15 = diff_q15;
                idx = i;
            }
        }
        let diff_last = (1i32 << 15) - ((nlsf_q15[l - 1] as i32) + (delta_min_q15[l] as i32));
        if diff_last < min_diff_q15 {
            min_diff_q15 = diff_last;
            idx = l;
        }

        if min_diff_q15 >= 0 {
            return;
        }

        if idx == 0 {
            nlsf_q15[0] = delta_min_q15[0];
        } else if idx == l {
            nlsf_q15[l - 1] = ((1i32 << 15) - (delta_min_q15[l] as i32)) as i16;
        } else {
            let mut min_center_q15 = 0i32;
            for &dm in &delta_min_q15[..idx] {
                min_center_q15 += dm as i32;
            }
            min_center_q15 += (delta_min_q15[idx] as i32) >> 1;

            let mut max_center_q15 = 1i32 << 15;
            for k in (idx + 1..=l).rev() {
                max_center_q15 -= delta_min_q15[k] as i32;
            }
            max_center_q15 -= (delta_min_q15[idx] as i32) >> 1;

            let avg = rshift_round((nlsf_q15[idx - 1] as i32) + (nlsf_q15[idx] as i32), 1);
            let center_freq_q15 = avg.clamp(min_center_q15, max_center_q15) as i16;
            nlsf_q15[idx - 1] = center_freq_q15 - (delta_min_q15[idx] >> 1);
            nlsf_q15[idx] = nlsf_q15[idx - 1] + delta_min_q15[idx];
        }
    }

    // Fallback sort + clamp (RFC 8251 §7 saturating addition prevents i16 wrap-around).
    insertion_sort_i16(&mut nlsf_q15[..l]);
    nlsf_q15[0] = nlsf_q15[0].max(delta_min_q15[0]);
    for i in 1..l {
        nlsf_q15[i] = nlsf_q15[i].max(nlsf_q15[i - 1].saturating_add(delta_min_q15[i]));
    }
    nlsf_q15[l - 1] = nlsf_q15[l - 1].min(((1i32 << 15) - (delta_min_q15[l] as i32)) as i16);
    for i in (0..l - 1).rev() {
        nlsf_q15[i] = nlsf_q15[i].min(nlsf_q15[i + 1].saturating_sub(delta_min_q15[i + 1]));
    }
}

/// Decodes an NLSF vector from CB1 + residual indices (`silk_NLSF_decode`).
pub fn nlsf_decode(p_nlsf_q15: &mut [i16; MAX_LPC_ORDER], nlsf_indices: &[i8; MAX_LPC_ORDER + 1], cb: &NlsfCodebook) {
    let order = cb.order;
    let cb1_idx = nlsf_indices[0] as usize;
    let p_cb_element = &cb.cb1_nlsf_q8[cb1_idx * order..];
    for i in 0..order {
        p_nlsf_q15[i] = (p_cb_element[i] as i16) << 7;
    }

    let mut ec_ix = [0i16; MAX_LPC_ORDER];
    let mut pred_q8 = [0u8; MAX_LPC_ORDER];
    nlsf_unpack(&mut ec_ix, &mut pred_q8, cb, cb1_idx);

    let mut res_q10 = [0i16; MAX_LPC_ORDER];
    nlsf_residual_dequant(
        &mut res_q10,
        &nlsf_indices[1..],
        &pred_q8,
        cb.quant_step_size_q16,
        order,
    );

    let mut w_tmp_qw = [0i16; MAX_LPC_ORDER];
    nlsf_vq_weights_laroia(&mut w_tmp_qw, p_nlsf_q15, order);

    for i in 0..order {
        let w_tmp_q9 = sqrt_approx((w_tmp_qw[i] as i32) << (18 - NLSF_W_Q));
        let delta = if w_tmp_q9 != 0 {
            ((res_q10[i] as i32) << 14) / w_tmp_q9
        } else {
            0
        };
        let nlsf_tmp = (p_nlsf_q15[i] as i32) + delta;
        p_nlsf_q15[i] = nlsf_tmp.clamp(0, 32767) as i16;
    }

    nlsf_stabilize(p_nlsf_q15, cb.delta_min_q15, order);
}

#[inline]
const fn mul32_frac_q(a32: i32, b32: i32, q: u32) -> i32 {
    rshift_round64((a32 as i64) * (b32 as i64), q) as i32
}

/// Computes inverse LPC prediction gain in Q30 and verifies filter stability
/// (`silk_LPC_inverse_pred_gain`, including RFC 8251 §6 overflow guard).
pub fn lpc_inverse_pred_gain(a_q12: &[i16], order: usize) -> i32 {
    const QA: u32 = 24;
    const A_LIMIT: i32 = 16_773_022; // SILK_FIX_CONST(0.99975, 24) = (int)(0.99975 * 16777216 + 0.5)

    let mut a_qa = [[0i32; MAX_LPC_ORDER]; 2];
    let mut dc_resp = 0i32;
    let init_row = order & 1;
    for k in 0..order {
        dc_resp += a_q12[k] as i32;
        a_qa[init_row][k] = (((a_q12[k] as i32) as u32) << (QA - 12)) as i32;
    }
    if dc_resp >= 4096 {
        return 0;
    }

    let mut inv_gain_q30 = 1i32 << 30;
    let mut new_row = init_row;
    for k in (1..order).rev() {
        let ak = a_qa[new_row][k];
        if !(-A_LIMIT..=A_LIMIT).contains(&ak) {
            return 0;
        }
        let rc_q31 = -(((ak as u32) << (31 - QA)) as i32);
        let rc_mult1_q30 = (1i32 << 30) - smmul(rc_q31, rc_q31);
        if rc_mult1_q30 <= 0 {
            return 0;
        }
        let mult2_q = 32 - clz32(rc_mult1_q30.wrapping_abs());
        let rc_mult2 = inverse32_var_q(rc_mult1_q30, mult2_q + 30);
        inv_gain_q30 = ((smmul(inv_gain_q30, rc_mult1_q30) as u32) << 2) as i32;

        let old_row = new_row;
        new_row = k & 1;
        let rc64 = rc_q31 as i64;
        let mult64 = rc_mult2 as i64;
        // `rc_mult1_q30 > 0` guarantees `mult2_q in 1..=31`; hoist `mult2_q == 1` and pair mirror indices `(n, k-1-n)`.
        if mult2_q > 1 {
            let sh_m1 = (mult2_q - 1) as u32;
            let half = k >> 1;
            for n in 0..half {
                let m = k - 1 - n;
                let a = a_qa[old_row][n];
                let b = a_qa[old_row][m];
                let t0 = a.saturating_sub(((((b as i64) * rc64) >> 30).wrapping_add(1) >> 1) as i32);
                let t1 = b.saturating_sub(((((a as i64) * rc64) >> 30).wrapping_add(1) >> 1) as i32);
                let o0 = (((t0 as i64) * mult64) >> sh_m1).wrapping_add(1) >> 1;
                let o1 = (((t1 as i64) * mult64) >> sh_m1).wrapping_add(1) >> 1;
                if (o0 as i32 as i64 != o0) | (o1 as i32 as i64 != o1) {
                    return 0;
                }
                a_qa[new_row][n] = o0 as i32;
                a_qa[new_row][m] = o1 as i32;
            }
            if (k & 1) != 0 {
                let a = a_qa[old_row][half];
                let t0 = a.saturating_sub(((((a as i64) * rc64) >> 30).wrapping_add(1) >> 1) as i32);
                let o0 = (((t0 as i64) * mult64) >> sh_m1).wrapping_add(1) >> 1;
                if o0 as i32 as i64 != o0 {
                    return 0;
                }
                a_qa[new_row][half] = o0 as i32;
            }
        } else {
            for n in 0..k {
                let tmp_qa = a_qa[old_row][n].saturating_sub(mul32_frac_q(a_qa[old_row][k - n - 1], rc_q31, 31));
                let prod = (tmp_qa as i64) * mult64;
                let tmp64 = (prod >> 1).wrapping_add(prod & 1);
                if tmp64 as i32 as i64 != tmp64 {
                    return 0;
                }
                a_qa[new_row][n] = tmp64 as i32;
            }
        }
    }

    let a0 = a_qa[new_row][0];
    if !(-A_LIMIT..=A_LIMIT).contains(&a0) {
        return 0;
    }
    let rc_q31 = -(((a0 as u32) << (31 - QA)) as i32);
    let rc_mult1_q30 = (1i32 << 30) - smmul(rc_q31, rc_q31);
    ((smmul(inv_gain_q30, rc_mult1_q30) as u32) << 2) as i32
}

fn nlsf2a_find_poly(out: &mut [i32; MAX_LPC_ORDER / 2 + 1], c_lsf: &[i32], dd: usize) {
    const QA: u32 = 16;
    out[0] = 1i32 << QA;
    out[1] = -c_lsf[0];
    for k in 1..dd {
        let ftmp = c_lsf[2 * k];
        out[k + 1] = ((out[k - 1] as u32) << 1) as i32 - (rshift_round64((ftmp as i64) * (out[k] as i64), QA) as i32);
        for n in (2..=k).rev() {
            out[n] = out[n]
                .wrapping_add(out[n - 2])
                .wrapping_sub(rshift_round64((ftmp as i64) * (out[n - 1] as i64), QA) as i32);
        }
        out[1] = out[1].wrapping_sub(ftmp);
    }
}

/// Converts normalized LSF vector (Q15) to stabilized Q12 LPC coefficients (`silk_NLSF2A`).
pub fn nlsf2a(a_q12: &mut [i16; MAX_LPC_ORDER], nlsf: &[i16; MAX_LPC_ORDER], d: usize) {
    const QA: u32 = 16;
    const ORDERING16: [usize; 16] = [0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1];
    const ORDERING10: [usize; 10] = [0, 9, 6, 3, 4, 5, 8, 1, 2, 7];
    // SILK_FIX_CONST(1.0 / 1e4, 30) = (int)(107374.1824 + 0.5) = 107374
    const MIN_INV_PRED_GAIN_Q30: i32 = 107_374;
    // SILK_FIX_CONST(0.999, 16) = (int)(0.999 * 65536 + 0.5) = 65470
    const SC_BASE_Q16: i32 = 65_470;

    debug_assert!(d == 10 || d == 16);
    let ordering: &[usize] = if d == 16 { &ORDERING16 } else { &ORDERING10 };
    let mut cos_lsf_qa = [0i32; MAX_LPC_ORDER];
    for k in 0..d {
        let val = (nlsf[k] as i32).clamp(0, 32767);
        let f_int = (val >> 8) as usize;
        let f_frac = val - ((f_int as i32) << 8);
        let cos_val = LSF_COS_TAB_FIX_Q12[f_int] as i32;
        let delta = (LSF_COS_TAB_FIX_Q12[f_int + 1] as i32) - cos_val;
        cos_lsf_qa[ordering[k]] = rshift_round((cos_val << 8) + delta * f_frac, 20 - QA);
    }

    let dd = d >> 1;
    let mut p = [0i32; MAX_LPC_ORDER / 2 + 1];
    let mut q = [0i32; MAX_LPC_ORDER / 2 + 1];
    nlsf2a_find_poly(&mut p, &cos_lsf_qa[0..], dd);
    nlsf2a_find_poly(&mut q, &cos_lsf_qa[1..], dd);

    let mut a32_qa1 = [0i32; MAX_LPC_ORDER];
    for k in 0..dd {
        let ptmp = p[k + 1].wrapping_add(p[k]);
        let qtmp = q[k + 1].wrapping_sub(q[k]);
        a32_qa1[k] = (-qtmp).wrapping_sub(ptmp);
        a32_qa1[d - k - 1] = qtmp.wrapping_sub(ptmp);
    }

    let mut hit_max_iter = true;
    for _ in 0..10 {
        let mut maxabs = 0i32;
        let mut idx = 0usize;
        for (k, &v) in a32_qa1.iter().take(d).enumerate() {
            let absval = v.wrapping_abs();
            if absval > maxabs {
                maxabs = absval;
                idx = k;
            }
        }
        maxabs = rshift_round(maxabs, QA + 1 - 12);
        if maxabs > i16::MAX as i32 {
            maxabs = maxabs.min(163_838);
            let denom = (maxabs * ((idx + 1) as i32)) >> 2;
            let sc_q16 = SC_BASE_Q16 - (((maxabs - i16::MAX as i32) << 14) / denom.max(1));
            bwexpander_32(&mut a32_qa1[..d], sc_q16);
        } else {
            hit_max_iter = false;
            break;
        }
    }

    if hit_max_iter {
        for k in 0..d {
            a_q12[k] = sat16(rshift_round(a32_qa1[k], QA + 1 - 12));
            a32_qa1[k] = (((a_q12[k] as i32) as u32) << (QA + 1 - 12)) as i32;
        }
    } else {
        for k in 0..d {
            a_q12[k] = rshift_round(a32_qa1[k], QA + 1 - 12) as i16;
        }
    }

    for i in 0..MAX_LPC_STABILIZE_ITERATIONS {
        if lpc_inverse_pred_gain(&a_q12[..d], d) < MIN_INV_PRED_GAIN_Q30 {
            bwexpander_32(&mut a32_qa1[..d], 65536 - (2i32 << i));
            for k in 0..d {
                a_q12[k] = rshift_round(a32_qa1[k], QA + 1 - 12) as i16;
            }
        } else {
            break;
        }
    }
}
