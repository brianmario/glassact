//! RFC 6716 §4.2 fixed-point arithmetic primitives matching `silk/SigProc_FIX.h`,
//! `silk/macros.h`, `silk/Inlines.h`, `silk/log2lin.c`, `silk/sum_sqr_shift.c`,
//! `silk/bwexpander.c`, and `silk/bwexpander_32.c`.

#![forbid(unsafe_code)]

#[inline]
pub const fn sat16(a: i32) -> i16 {
    if a > i16::MAX as i32 {
        i16::MAX
    } else if a < i16::MIN as i32 {
        i16::MIN
    } else {
        a as i16
    }
}

#[inline]
pub const fn smulwb(a32: i32, b32: i32) -> i32 {
    (((a32 as i64) * ((b32 as i16) as i64)) >> 16) as i32
}

#[inline]
pub const fn smlawb(a32: i32, b32: i32, c32: i32) -> i32 {
    a32.wrapping_add(smulwb(b32, c32))
}

#[inline]
pub const fn smulbb(a: i32, b: i32) -> i32 {
    ((a as i16) as i32).wrapping_mul((b as i16) as i32)
}

#[inline]
pub const fn smlabb(a32: i32, b: i32, c: i32) -> i32 {
    a32.wrapping_add(smulbb(b, c))
}

#[inline]
pub const fn smulww(a32: i32, b32: i32) -> i32 {
    (((a32 as i64) * (b32 as i64)) >> 16) as i32
}

#[inline]
pub const fn smlaww(a32: i32, b32: i32, c32: i32) -> i32 {
    a32.wrapping_add(smulww(b32, c32))
}

#[inline]
pub const fn smmul(a32: i32, b32: i32) -> i32 {
    (((a32 as i64) * (b32 as i64)) >> 32) as i32
}

#[inline]
pub const fn rshift_round(a: i32, shift: u32) -> i32 {
    if shift == 1 {
        (a >> 1).wrapping_add(a & 1)
    } else {
        ((a >> (shift - 1)).wrapping_add(1)) >> 1
    }
}

#[inline]
pub const fn rshift_round64(a: i64, shift: u32) -> i64 {
    if shift == 1 {
        (a >> 1).wrapping_add(a & 1)
    } else {
        ((a >> (shift - 1)).wrapping_add(1)) >> 1
    }
}

#[inline]
pub const fn lshift_sat32(a: i32, shift: u32) -> i32 {
    if shift >= 32 {
        return if a > 0 {
            i32::MAX
        } else if a < 0 {
            i32::MIN
        } else {
            0
        };
    }
    let min_v = i32::MIN >> shift;
    let max_v = i32::MAX >> shift;
    let clamped = if a < min_v {
        min_v
    } else if a > max_v {
        max_v
    } else {
        a
    };
    ((clamped as u32) << shift) as i32
}

#[inline]
pub const fn clz32(in32: i32) -> i32 {
    (in32 as u32).leading_zeros() as i32
}

#[inline]
pub const fn ror32(a32: i32, rot: i32) -> i32 {
    let x = a32 as u32;
    if rot == 0 {
        a32
    } else if rot < 0 {
        x.rotate_left((-rot) as u32) as i32
    } else {
        x.rotate_right(rot as u32) as i32
    }
}

#[inline]
pub const fn silk_rand(seed: i32) -> i32 {
    907_633_515i32.wrapping_add(seed.wrapping_mul(196_314_165i32))
}

#[inline]
pub const fn clz_frac(input: i32) -> (i32, i32) {
    let lz = clz32(input);
    let frac_q7 = ror32(input, 24 - lz) & 0x7F;
    (lz, frac_q7)
}

/// Fixed-point square root approximation (`silk_SQRT_APPROX`).
#[inline]
pub const fn sqrt_approx(x: i32) -> i32 {
    if x <= 0 {
        return 0;
    }
    let (lz, frac_q7) = clz_frac(x);
    let mut y = if (lz & 1) != 0 { 32768i32 } else { 46214i32 };
    y >>= (lz >> 1) as u32;
    smlawb(y, y, smulbb(213, frac_q7))
}

/// Fixed-point `(a32 << qres) / b32` (`silk_DIV32_varQ`).
#[inline]
pub fn div32_var_q(a32: i32, b32: i32, qres: i32) -> i32 {
    if b32 == 0 {
        return 0;
    }
    let a_headrm = clz32(a32.wrapping_abs()) - 1;
    let a32_nrm = if a_headrm >= 0 {
        ((a32 as u32) << (a_headrm as u32)) as i32
    } else {
        a32 >> ((-a_headrm) as u32)
    };
    let b_headrm = clz32(b32.wrapping_abs()) - 1;
    let b32_nrm = if b_headrm >= 0 {
        ((b32 as u32) << (b_headrm as u32)) as i32
    } else {
        b32 >> ((-b_headrm) as u32)
    };

    let denom = b32_nrm >> 16;
    if denom == 0 {
        return 0;
    }
    let b32_inv = (i32::MAX >> 2) / denom;
    let mut result = smulwb(a32_nrm, b32_inv);
    let a32_res = a32_nrm.wrapping_sub(((smmul(b32_nrm, result) as u32) << 3) as i32);
    result = smlawb(result, a32_res, b32_inv);

    let lshift = 29 + a_headrm - b_headrm - qres;
    if lshift < 0 {
        lshift_sat32(result, (-lshift) as u32)
    } else if lshift < 32 {
        result >> (lshift as u32)
    } else {
        0
    }
}

/// Fixed-point `(1 << qres) / b32` (`silk_INVERSE32_varQ`).
#[inline]
pub fn inverse32_var_q(b32: i32, qres: i32) -> i32 {
    if b32 == 0 {
        return 0;
    }
    let b_headrm = clz32(b32.wrapping_abs()) - 1;
    let b32_nrm = if b_headrm >= 0 {
        ((b32 as u32) << (b_headrm as u32)) as i32
    } else {
        b32 >> ((-b_headrm) as u32)
    };

    let denom = b32_nrm >> 16;
    if denom == 0 {
        return 0;
    }
    let b32_inv = (i32::MAX >> 2) / denom;
    let mut result = ((b32_inv as u32) << 16) as i32;
    let err_q32 = ((((1i32 << 29).wrapping_sub(smulwb(b32_nrm, b32_inv))) as u32) << 3) as i32;
    result = smlaww(result, err_q32, b32_inv);

    let lshift = 61 - b_headrm - qres;
    if lshift <= 0 {
        lshift_sat32(result, (-lshift) as u32)
    } else if lshift < 32 {
        result >> (lshift as u32)
    } else {
        0
    }
}

/// Approximate `2^(in_log_q7 / 128)` (`silk_log2lin`).
#[inline]
pub const fn log2lin(in_log_q7: i32) -> i32 {
    if in_log_q7 < 0 {
        return 0;
    }
    let shift = (in_log_q7 >> 7) as u32;
    let out = if shift < 31 { 1i32 << shift } else { 1i32 << 30 };
    let frac_q7 = in_log_q7 & 0x7F;
    let poly = smlawb(frac_q7, smulbb(frac_q7, 128 - frac_q7), -174);
    if in_log_q7 < 2048 {
        out.wrapping_add(out.wrapping_mul(poly) >> 7)
    } else {
        out.wrapping_add((out >> 7).wrapping_mul(poly))
    }
}

/// Computes normalized sum of squares `(energy, shift)` (`silk_sum_sqr_shift`).
pub fn sum_sqr_shift(x: &[i16]) -> (i32, i32) {
    let mut nrg = 0i32;
    let mut shft = 0u32;
    let len_m1 = x.len().saturating_sub(1);
    let mut i = 0usize;

    while i < len_m1 {
        nrg = smlabb(nrg, x[i] as i32, x[i] as i32);
        nrg = smlabb(nrg, x[i + 1] as i32, x[i + 1] as i32);
        if nrg < 0 {
            nrg = ((nrg as u32) >> 2) as i32;
            shft = 2;
            i += 2;
            break;
        }
        i += 2;
    }
    while i < len_m1 {
        let mut nrg_tmp = smulbb(x[i] as i32, x[i] as i32);
        nrg_tmp = smlabb(nrg_tmp, x[i + 1] as i32, x[i + 1] as i32);
        nrg = ((nrg as u32).wrapping_add((nrg_tmp as u32) >> shft)) as i32;
        if nrg < 0 {
            nrg = ((nrg as u32) >> 2) as i32;
            shft += 2;
        }
        i += 2;
    }
    if i == len_m1 && !x.is_empty() {
        let nrg_tmp = smulbb(x[i] as i32, x[i] as i32);
        nrg = ((nrg as u32).wrapping_add((nrg_tmp as u32) >> shft)) as i32;
    }
    if (nrg as u32 & 0xC000_0000) != 0 {
        nrg = ((nrg as u32) >> 2) as i32;
        shft += 2;
    }
    (nrg, shft as i32)
}

/// Bandwidth-expands Q12 AR filter coefficients (`silk_bwexpander`).
pub fn bwexpander(ar: &mut [i16], mut chirp_q16: i32) {
    let d = ar.len();
    if d == 0 {
        return;
    }
    let chirp_minus_one_q16 = chirp_q16 - 65536;
    for slot in &mut ar[..d - 1] {
        *slot = rshift_round(chirp_q16.wrapping_mul(*slot as i32), 16) as i16;
        chirp_q16 = chirp_q16.wrapping_add(rshift_round(chirp_q16.wrapping_mul(chirp_minus_one_q16), 16));
    }
    ar[d - 1] = rshift_round(chirp_q16.wrapping_mul(ar[d - 1] as i32), 16) as i16;
}

/// Bandwidth-expands Q24/Q17 AR filter coefficients (`silk_bwexpander_32`).
pub fn bwexpander_32(ar: &mut [i32], mut chirp_q16: i32) {
    let d = ar.len();
    if d == 0 {
        return;
    }
    let chirp_minus_one_q16 = chirp_q16 - 65536;
    for slot in &mut ar[..d - 1] {
        *slot = smulww(chirp_q16, *slot);
        chirp_q16 = chirp_q16.wrapping_add(rshift_round(chirp_q16.wrapping_mul(chirp_minus_one_q16), 16));
    }
    ar[d - 1] = smulww(chirp_q16, ar[d - 1]);
}

/// LPC whitening (MA) analysis filter (`silk_LPC_analysis_filter`).
/// First `d` output samples are zeroed.
pub fn lpc_analysis_filter(out: &mut [i16], input: &[i16], b_q12: &[i16], len: usize, d: usize) {
    debug_assert!(d >= 6 && (d & 1) == 0 && d <= len);
    for ix in d..len {
        let mut out32_q12 = smulbb(input[ix - 1] as i32, b_q12[0] as i32);
        out32_q12 = smlabb(out32_q12, input[ix - 2] as i32, b_q12[1] as i32);
        out32_q12 = smlabb(out32_q12, input[ix - 3] as i32, b_q12[2] as i32);
        out32_q12 = smlabb(out32_q12, input[ix - 4] as i32, b_q12[3] as i32);
        out32_q12 = smlabb(out32_q12, input[ix - 5] as i32, b_q12[4] as i32);
        out32_q12 = smlabb(out32_q12, input[ix - 6] as i32, b_q12[5] as i32);
        let mut j = 6usize;
        while j < d {
            out32_q12 = smlabb(out32_q12, input[ix - 1 - j] as i32, b_q12[j] as i32);
            out32_q12 = smlabb(out32_q12, input[ix - 2 - j] as i32, b_q12[j + 1] as i32);
            j += 2;
        }
        out32_q12 = ((((input[ix] as i32) as u32) << 12) as i32).wrapping_sub(out32_q12);
        let out32 = rshift_round(out32_q12, 12);
        out[ix] = sat16(out32);
    }
    out[..d].fill(0);
}
