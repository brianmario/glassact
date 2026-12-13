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

/// `log2(x)` matching RFC 6716 float `celt_log2`.
#[inline]
pub fn celt_log2(x: f32) -> f32 {
    (std::f64::consts::LOG2_E * (x as f64).ln()) as f32
}

/// `2^x` matching RFC 6716 float `celt_exp2`.
#[inline]
pub fn celt_exp2(x: f32) -> f32 {
    (std::f64::consts::LN_2 * (x as f64)).exp() as f32
}

/// `cos(pi/2 * x)` matching RFC 6716 float `celt_cos_norm`.
#[inline]
pub fn celt_cos_norm(x: f32) -> f32 {
    (std::f32::consts::FRAC_PI_2 * x).cos()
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
}
