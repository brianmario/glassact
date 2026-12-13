//! RFC 6716 §4.3.4.2 and §5.3.8.2 CWRS (Combinatorial With Replacement & Signs)
//! pyramid vector quantizer pulse indexing.

#![forbid(unsafe_code)]

use crate::entcode::{RangeDecoder, RangeEncoder};
use crate::math::{ec_ilog, isqrt32};

/// Multiplicative inverses of `(2*i + 1) mod 2^32` for `i = 0..=52`.
#[rustfmt::skip]
const INV_TABLE: [u32; 53] = [
    0x0000_0001, 0xAAAA_AAAB, 0xCCCC_CCCD, 0xB6DB_6DB7,
    0x38E3_8E39, 0xBA2E_8BA3, 0xC4EC_4EC5, 0xEEEE_EEEF,
    0xF0F0_F0F1, 0x286B_CA1B, 0x3CF3_CF3D, 0xE9BD_37A7,
    0xC28F_5C29, 0x684B_DA13, 0x4F72_C235, 0xBDEF_7BDF,
    0x3E0F_83E1, 0x8AF8_AF8B, 0x914C_1BAD, 0x96F9_6F97,
    0xC18F_9C19, 0x2FA0_BE83, 0xA4FA_4FA5, 0x677D_46CF,
    0x1A1F_58D1, 0xFAFA_FAFB, 0x8C13_521D, 0x586F_B587,
    0xB823_EE09, 0xA08A_D8F3, 0xC10C_9715, 0xBEFB_EFBF,
    0xC0FC_0FC1, 0x07A4_4C6B, 0xA33F_128D, 0xE327_A977,
    0xC7E3_F1F9, 0x962F_C963, 0x3F2B_3885, 0x6137_16AF,
    0x7819_48B1, 0x2B2E_43DB, 0xFCFC_FCFD, 0x6FD0_EB67,
    0xFA3F_47E9, 0xD2FD_2FD3, 0x3F4F_D3F5, 0xD4E2_5B9F,
    0x5F02_A3A1, 0xBF5A_814B, 0x7C32_B16D, 0xD343_1B57,
    0xD8FD_8FD9,
];

#[inline]
const fn imusdiv32odd(a: u32, b: u32, c: u32, d: usize) -> u32 {
    a.wrapping_mul(b).wrapping_sub(c).wrapping_mul(INV_TABLE[d])
}

#[inline]
const fn imusdiv32even(a: u32, b: u32, c: u32, d: u32) -> u32 {
    let shift = ec_ilog(d ^ (d - 1));
    let inv = INV_TABLE[((d - 1) >> shift) as usize];
    let s = shift - 1;
    let one = 1u32 << s;
    let mask = one - 1;
    let q = a
        .wrapping_mul(b >> s)
        .wrapping_sub(c >> s)
        .wrapping_add(a.wrapping_mul(b & mask).wrapping_add(one).wrapping_sub(c & mask) >> s)
        .wrapping_sub(1);
    q.wrapping_mul(inv)
}

#[inline]
const fn ucwrs2(k: u32) -> u32 {
    k + (k - 1)
}

#[inline]
const fn ncwrs2(k: u32) -> u32 {
    4 * k
}

#[inline]
const fn ucwrs3(k: u32) -> u32 {
    (2 * k - 2).wrapping_mul(k).wrapping_add(1)
}

#[inline]
const fn ncwrs3(k: u32) -> u32 {
    2 * (2 * k * k + 1)
}

#[inline]
const fn ucwrs4(k: u32) -> u32 {
    imusdiv32odd(2 * k, (2 * k - 3).wrapping_mul(k).wrapping_add(4), 3, 1)
}

#[inline]
const fn ncwrs4(k: u32) -> u32 {
    ((k * k + 2) * k / 3) << 3
}

#[inline]
fn unext(ui: &mut [u32], len: usize, mut ui0: u32) {
    let mut j = 1usize;
    while j < len {
        let ui1 = ui[j].wrapping_add(ui[j - 1]).wrapping_add(ui0);
        ui[j - 1] = ui0;
        ui0 = ui1;
        j += 1;
    }
    ui[j - 1] = ui0;
}

#[inline]
fn uprev(ui: &mut [u32], n: usize, mut ui0: u32) {
    let mut j = 1usize;
    while j < n {
        let ui1 = ui[j].wrapping_sub(ui[j - 1]).wrapping_sub(ui0);
        ui[j - 1] = ui0;
        ui0 = ui1;
        j += 1;
    }
    ui[j - 1] = ui0;
}

/// Computes `V(n, k)` and populates `u[0..=k+1]` with row `n` of `U(n, i)`.
fn ncwrs_urow(n: usize, k: usize, u: &mut [u32]) -> u32 {
    let len = k + 2;
    debug_assert!(len >= 3 && n >= 2 && k > 0);
    u[0] = 0;
    u[1] = 1;
    if n <= 6 {
        for (idx, slot) in u.iter_mut().enumerate().take(len).skip(2) {
            *slot = ((idx << 1) - 1) as u32;
        }
        for _ in 2..n {
            unext(&mut u[1..], k + 1, 1);
        }
    } else {
        let mut um2 = 1u32;
        let n2m1 = ((n << 1) - 1) as u32;
        let mut um1 = n2m1;
        u[2] = um1;
        let mut idx = 3usize;
        while idx < len {
            um2 = imusdiv32even(n2m1, um1, um2, (idx - 1) as u32).wrapping_add(um2);
            u[idx] = um2;
            idx += 1;
            if idx >= len {
                break;
            }
            um1 = imusdiv32odd(n2m1, um2, um1, (idx - 1) >> 1).wrapping_add(um1);
            u[idx] = um1;
            idx += 1;
        }
    }
    u[k].wrapping_add(u[k + 1])
}

#[inline]
fn cwrsi1(k: i32, i: u32, y: &mut [i32]) {
    let s = -(i as i32);
    y[0] = (k + s) ^ s;
}

#[inline]
fn cwrsi2(mut k: i32, mut i: u32, y: &mut [i32]) {
    let mut p = ucwrs2((k as u32) + 1);
    let s = -i32::from(i >= p);
    i -= p & (s as u32);
    let yj = k;
    k = ((i + 1) >> 1) as i32;
    p = if k != 0 { ucwrs2(k as u32) } else { 0 };
    i -= p;
    y[0] = ((yj - k) + s) ^ s;
    cwrsi1(k, i, &mut y[1..]);
}

fn cwrsi3(mut k: i32, mut i: u32, y: &mut [i32]) {
    let mut p = ucwrs3((k as u32) + 1);
    let s = -i32::from(i >= p);
    i -= p & (s as u32);
    let yj = k;
    k = if i > 0 {
        ((isqrt32(2 * i - 1) + 1) >> 1) as i32
    } else {
        0
    };
    p = if k != 0 { ucwrs3(k as u32) } else { 0 };
    i -= p;
    y[0] = ((yj - k) + s) ^ s;
    cwrsi2(k, i, &mut y[1..]);
}

fn cwrsi4(mut k: i32, mut i: u32, y: &mut [i32]) {
    let mut p = ucwrs4((k as u32) + 1);
    let s = -i32::from(i >= p);
    i -= p & (s as u32);
    let yj = k;
    let mut kl = 0i32;
    let mut kr = k;
    loop {
        k = (kl + kr) >> 1;
        p = if k != 0 { ucwrs4(k as u32) } else { 0 };
        if p < i {
            if k >= kr {
                break;
            }
            kl = k + 1;
        } else if p > i {
            kr = k - 1;
        } else {
            break;
        }
    }
    i -= p;
    y[0] = ((yj - k) + s) ^ s;
    cwrsi3(k, i, &mut y[1..]);
}

fn cwrsi(n: usize, mut k: usize, mut i: u32, y: &mut [i32], u: &mut [u32]) {
    for y_slot in y.iter_mut().take(n) {
        let p_hi = u[k + 1];
        let s = -i32::from(i >= p_hi);
        i -= p_hi & (s as u32);
        let yj = k as i32;
        let mut p = u[k];
        while p > i {
            k -= 1;
            p = u[k];
        }
        i -= p;
        *y_slot = ((yj - k as i32) + s) ^ s;
        uprev(u, k + 2, 0);
    }
}

#[inline]
fn icwrs1(y: &[i32]) -> (u32, u32) {
    (u32::from(y[0] < 0), y[0].unsigned_abs())
}

#[inline]
fn icwrs2(y: &[i32]) -> (u32, u32) {
    let (mut i, mut k) = icwrs1(&y[1..]);
    if k != 0 {
        i += ucwrs2(k);
    }
    k += y[0].unsigned_abs();
    if y[0] < 0 {
        i += ucwrs2(k + 1);
    }
    (i, k)
}

#[inline]
fn icwrs3(y: &[i32]) -> (u32, u32) {
    let (mut i, mut k) = icwrs2(&y[1..]);
    if k != 0 {
        i += ucwrs3(k);
    }
    k += y[0].unsigned_abs();
    if y[0] < 0 {
        i += ucwrs3(k + 1);
    }
    (i, k)
}

#[inline]
fn icwrs4(y: &[i32]) -> (u32, u32) {
    let (mut i, mut k) = icwrs3(&y[1..]);
    if k != 0 {
        i += ucwrs4(k);
    }
    k += y[0].unsigned_abs();
    if y[0] < 0 {
        i += ucwrs4(k + 1);
    }
    (i, k)
}

fn icwrs(n: usize, k_max: usize, y: &[i32], u: &mut [u32]) -> (u32, u32) {
    debug_assert!(n >= 2);
    u[0] = 0;
    for (idx, slot) in u.iter_mut().enumerate().skip(1).take(k_max + 1) {
        *slot = ((idx << 1) - 1) as u32;
    }
    let (mut i, mut k) = icwrs1(&y[n - 1..]);
    let mut j = n - 2;
    i = i.wrapping_add(u[k as usize]);
    k += y[j].unsigned_abs();
    if y[j] < 0 {
        i = i.wrapping_add(u[(k + 1) as usize]);
    }
    while j > 0 {
        j -= 1;
        unext(u, k_max + 2, 0);
        i = i.wrapping_add(u[k as usize]);
        k += y[j].unsigned_abs();
        if y[j] < 0 {
            i = i.wrapping_add(u[(k + 1) as usize]);
        }
    }
    let nc = u[k as usize].wrapping_add(u[(k + 1) as usize]);
    (i, nc)
}

/// Encodes a pulse vector `y[0..n]` with L1 norm `k` into the range encoder (`encode_pulses`).
pub fn encode_pulses(y: &[i32], n: usize, k: usize, enc: &mut RangeEncoder<'_>) {
    debug_assert!(k > 0 && n >= 2);
    match n {
        2 => {
            let (i, kk) = icwrs2(y);
            enc.enc_uint(i, ncwrs2(kk));
        }
        3 => {
            let (i, kk) = icwrs3(y);
            enc.enc_uint(i, ncwrs3(kk));
        }
        4 => {
            let (i, kk) = icwrs4(y);
            enc.enc_uint(i, ncwrs4(kk));
        }
        _ => {
            // Maximum K for n >= 5 in CELT is 128 (`MAX_PULSES`), so k + 2 <= 130.
            let mut u = [0u32; 130];
            let (i, nc) = icwrs(n, k, y, &mut u[..k + 2]);
            enc.enc_uint(i, nc);
        }
    }
}

/// Decodes a pulse vector `y[0..n]` with L1 norm `k` from the range decoder (`decode_pulses`).
pub fn decode_pulses(y: &mut [i32], n: usize, k: usize, dec: &mut RangeDecoder<'_>) {
    debug_assert!(k > 0 && n >= 2);
    match n {
        2 => {
            let idx = dec.dec_uint(ncwrs2(k as u32));
            cwrsi2(k as i32, idx, y);
        }
        3 => {
            let idx = dec.dec_uint(ncwrs3(k as u32));
            cwrsi3(k as i32, idx, y);
        }
        4 => {
            let idx = dec.dec_uint(ncwrs4(k as u32));
            cwrsi4(k as i32, idx, y);
        }
        _ => {
            let mut u = [0u32; 130];
            let nc = ncwrs_urow(n, k, &mut u[..k + 2]);
            let idx = dec.dec_uint(nc);
            cwrsi(n, k, idx, y, &mut u[..k + 2]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cwrs_roundtrip_across_dimensions() {
        let cases: &[(&[i32], usize)] = &[
            (&[3, -2], 5),
            (&[-1, 0, 4], 5),
            (&[0, -2, 1, -3], 6),
            (&[1, -1, 0, 2, -1, 0], 5),
            (&[0, 0, -1, 0, 2, 0, -1, 1, 0, 0, 0, 1], 6),
            (&[1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 2], 4),
        ];
        let mut buf = [0u8; 256];
        let enc_rng;
        {
            let mut enc = RangeEncoder::new(&mut buf, 256);
            for &(vec, k) in cases {
                encode_pulses(vec, vec.len(), k, &mut enc);
            }
            enc_rng = enc.rng();
            enc.done();
        }
        let mut dec = RangeDecoder::new(&buf);
        let mut out = [0i32; 32];
        for &(vec, k) in cases {
            decode_pulses(&mut out[..vec.len()], vec.len(), k, &mut dec);
            assert_eq!(&out[..vec.len()], vec);
        }
        assert_eq!(dec.rng(), enc_rng);
    }
}
