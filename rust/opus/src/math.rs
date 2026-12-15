//! Bit-exact integer helpers and float math utilities for RFC 6716 CELT.

#![forbid(unsafe_code)]

/// Number of bits needed to represent `v` (`0` -> `0`, `1` -> `1`, `2..=3` -> `2`, etc.).
/// Matches RFC 6716 `EC_ILOG`.
#[inline]
pub const fn ec_ilog(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// Exact `floor(sqrt(val))` for all `u32` (RFC 6716 `isqrt32`).
#[inline]
pub const fn isqrt32(mut val: u32) -> u32 {
    if val == 0 {
        return 0;
    }
    let mut g = 0u32;
    let mut bshift = ((ec_ilog(val) - 1) >> 1) as i32;
    let mut b = 1u32 << (bshift as u32);
    while bshift >= 0 {
        let t = ((g << 1) + b) << (bshift as u32);
        if t <= val {
            g += b;
            val -= t;
        }
        b >>= 1;
        bshift -= 1;
    }
    g
}

/// Bit-exact 16-bit fractional multiply (`FRAC_MUL16` in RFC 6716 `mathops.h`).
#[inline]
pub const fn frac_mul16(a: i32, b: i32) -> i32 {
    (16384 + (a as i16 as i32) * (b as i16 as i32)) >> 15
}

/// Bit-exact cosine approximation in Q15 for `x` in `0..=16384` (RFC 6716 `bitexact_cos`).
/// Bit-exactness is mandatory because it affects split bit allocation (`delta`).
#[inline]
pub const fn bitexact_cos(x: i32) -> i32 {
    let tmp = (4096 + x * x) >> 13;
    let mut x2 = tmp;
    x2 = (32767 - x2) + frac_mul16(x2, -7651 + frac_mul16(x2, 8277 + frac_mul16(-626, x2)));
    1 + x2
}

/// Bit-exact `log2(isin / icos)` in Q11 (RFC 6716 `bitexact_log2tan`).
#[inline]
pub const fn bitexact_log2tan(mut isin: i32, mut icos: i32) -> i32 {
    let lc = ec_ilog(icos as u32) as i32;
    let ls = ec_ilog(isin as u32) as i32;
    icos <<= 15 - lc;
    isin <<= 15 - ls;
    ((ls - lc) << 11) + frac_mul16(isin, frac_mul16(isin, -2597) + 7932)
        - frac_mul16(icos, frac_mul16(icos, -2597) + 7932)
}

/// RFC 6716 CELT LCG PRNG (`celt_lcg_rand`).
#[inline]
pub const fn celt_lcg_rand(seed: u32) -> u32 {
    seed.wrapping_mul(1664525).wrapping_add(1013904223)
}

/// Fast full-precision `log2(x)` for positive `x` matching RFC 6716 float `celt_log2`
/// (max error `< 2e-7` across positive normal floats; zero libm call).
#[inline]
pub fn celt_log2(x: f32) -> f32 {
    if !x.is_finite() || x <= 0.0 {
        return (std::f64::consts::LOG2_E * (x as f64).ln()) as f32;
    }
    let bits = x.to_bits();
    let exp_bits = (bits >> 23) & 0xFF;
    if exp_bits == 0 {
        // Subnormal fallback.
        return (std::f64::consts::LOG2_E * (x as f64).ln()) as f32;
    }
    let mut e = (exp_bits as i32) - 127;
    let mut m = f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000); // in [1.0, 2.0)
    if m >= std::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // `m in [sqrt(0.5), sqrt(2))` => `|y| = |(m - 1) / (m + 1)| <= 0.1716`, `y^9 < 1.3e-7`.
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let frac = y * (2.885_39 + y2 * (0.961_796_7 + y2 * (0.577_078_02 + y2 * 0.412_198_6)));
    (e as f32) + frac
}

/// Fast full-precision `2^x` matching RFC 6716 float `celt_exp2`
/// (max relative error `<= 2.5e-7` across `[-126, 126]`; zero libm call).
#[inline]
pub fn celt_exp2(x: f32) -> f32 {
    if x < -126.0 {
        return 0.0;
    }
    if x.is_nan() || x > 126.0 {
        return (std::f64::consts::LN_2 * (x as f64)).exp() as f32;
    }
    let int_f = x.round();
    let frac = x - int_f; // in [-0.5, 0.5]
    let int_i = int_f as i32;
    let pow2_int = f32::from_bits(((int_i + 127) as u32) << 23);
    // Degree-6 polynomial for `2^frac` on `[-0.5, 0.5]` (omitted term <= 1.2e-7 = 1 ULP).
    let poly = 1.0
        + frac
            * (std::f32::consts::LN_2
                + frac
                    * (0.240_226_5
                        + frac * (0.055_504_11 + frac * (0.009_618_13 + frac * (0.001_333_36 + frac * 0.000_154_04)))));
    pow2_int * poly
}

/// Fast full-precision `cos(pi/2 * x)` for `x in [0, 1]` matching RFC 6716 `celt_cos_norm`
/// (max error `< 2e-7`; zero libm call).
#[inline]
pub fn celt_cos_norm(x: f32) -> f32 {
    if !(0.0..=1.0).contains(&x) {
        return (std::f32::consts::FRAC_PI_2 * x).cos();
    }
    let u = x * x;
    1.0 + u
        * (-1.233_700_5
            + u * (0.253_669_5 + u * (-0.020_863_48 + u * (0.000_919_26 + u * (-0.000_025_202 + u * 0.000_000_471)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isqrt32_matches_exact_boundaries() {
        for v in [0u32, 1, 2, 3, 4, 8, 9, 15, 16, 65535, 65536, u32::MAX - 1, u32::MAX] {
            let r = isqrt32(v) as u64;
            assert!(r * r <= v as u64);
            assert!((r + 1) * (r + 1) > v as u64);
        }
    }

    #[test]
    fn bitexact_cos_and_log2tan_known_values() {
        assert_eq!(bitexact_cos(0), 32768);
        assert!(bitexact_cos(16383) < 10);
        let mid = bitexact_cos(8192);
        assert!((mid - 23170).abs() <= 2);
        assert_eq!(bitexact_log2tan(mid, mid), 0);
    }

    #[test]
    fn fast_celt_transcendentals_match_f64_libm() {
        for i in 0..=1000 {
            let t = (i as f32) / 1000.0;
            let cos_got = celt_cos_norm(t);
            let cos_ref = (std::f64::consts::FRAC_PI_2 * (t as f64)).cos() as f32;
            assert!(
                (cos_got - cos_ref).abs() <= 3e-7,
                "cos t={t}: got={cos_got} ref={cos_ref}"
            );

            let x = -30.0 + 62.0 * t;
            let exp_got = celt_exp2(x);
            let exp_ref = (std::f64::consts::LN_2 * (x as f64)).exp() as f32;
            let rel = (exp_got - exp_ref).abs() / exp_ref.abs().max(1e-30);
            assert!(rel <= 3e-7, "exp2 x={x}: got={exp_got} ref={exp_ref} rel={rel}");

            let v = 1e-6_f32 * (2.0_f32).powf(40.0 * t);
            let log_got = celt_log2(v);
            let log_ref = (std::f64::consts::LOG2_E * (v as f64).ln()) as f32;
            assert!((log_got - log_ref).abs() <= 3e-7 * log_ref.abs().max(1.0), "log2 v={v}");
        }
    }
}
