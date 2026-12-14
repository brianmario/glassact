//! SSE4.1 deblocking: the same 8-line scheme as lf_neon.rs (two 4-line edge segments, each with
//! its own filter size), for both 8-bit (`u8`) and 10-bit (`u16`) planes. Runtime-gated on
//! `is_x86_feature_detected!("sse4.1")`.
use super::*;
use core::arch::x86_64::*;

pub(super) fn available() -> bool {
    std::arch::is_x86_feature_detected!("sse4.1")
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn ld8_widen(s: &[u8]) -> __m128i {
    let s = &s[..8];
    // SAFETY: 8 bytes readable; SSE4.1 enabled by caller.
    unsafe { _mm_cvtepu8_epi16(_mm_loadl_epi64(s.as_ptr() as *const __m128i)) }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn st8_narrow(d: &mut [u8], v: __m128i) {
    let d = &mut d[..8];
    // SAFETY: 8 bytes writable; SSE4.1 enabled by caller.
    unsafe {
        let p = _mm_packus_epi16(v, v);
        _mm_storel_epi64(d.as_mut_ptr() as *mut __m128i, p);
    }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn ld8_16(s: &[u16]) -> __m128i {
    let s = &s[..8];
    // SAFETY: 8 u16s = 16 bytes; 10-bit samples 0..=1023 fit non-negatively in i16.
    unsafe { _mm_loadu_si128(s.as_ptr() as *const __m128i) }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn st8_16(d: &mut [u16], v: __m128i) {
    let d = &mut d[..8];
    // SAFETY: 8 u16s = 16 bytes.
    unsafe { _mm_storeu_si128(d.as_mut_ptr() as *mut __m128i, v) }
}

/// 8x8 i16 transpose: out[c][r] = r[r][c].
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn transpose8_s16(r: [__m128i; 8]) -> [__m128i; 8] {
    let a0 = _mm_unpacklo_epi16(r[0], r[1]);
    let a1 = _mm_unpackhi_epi16(r[0], r[1]);
    let a2 = _mm_unpacklo_epi16(r[2], r[3]);
    let a3 = _mm_unpackhi_epi16(r[2], r[3]);
    let a4 = _mm_unpacklo_epi16(r[4], r[5]);
    let a5 = _mm_unpackhi_epi16(r[4], r[5]);
    let a6 = _mm_unpacklo_epi16(r[6], r[7]);
    let a7 = _mm_unpackhi_epi16(r[6], r[7]);

    let b0 = _mm_unpacklo_epi32(a0, a2);
    let b1 = _mm_unpackhi_epi32(a0, a2);
    let b2 = _mm_unpacklo_epi32(a1, a3);
    let b3 = _mm_unpackhi_epi32(a1, a3);
    let b4 = _mm_unpacklo_epi32(a4, a6);
    let b5 = _mm_unpackhi_epi32(a4, a6);
    let b6 = _mm_unpacklo_epi32(a5, a7);
    let b7 = _mm_unpackhi_epi32(a5, a7);

    [
        _mm_unpacklo_epi64(b0, b4),
        _mm_unpackhi_epi64(b0, b4),
        _mm_unpacklo_epi64(b1, b5),
        _mm_unpackhi_epi64(b1, b5),
        _mm_unpacklo_epi64(b2, b6),
        _mm_unpackhi_epi64(b2, b6),
        _mm_unpacklo_epi64(b3, b7),
        _mm_unpackhi_epi64(b3, b7),
    ]
}

struct Lim {
    limit: __m128i,
    blimit: __m128i,
    thresh: __m128i,
}

/// Bitwise select: `mask ? if_true : if_false` (byte-wise, matching NEON `vbslq`).
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn select(mask: __m128i, if_true: __m128i, if_false: __m128i) -> __m128i {
    _mm_blendv_epi8(if_false, if_true, mask)
}

/// The wide filter of 7.14.6.4 with n taps each side (n2: the doubled ones, log2: the rounding):
/// F[i + n] for i = -n .. n-1. `s[8 + k]` is sample k (q0 = s[8], p0 = s[7]).
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn wide<const N: isize, const N2: isize, const LOG2: i32>(s: &[__m128i; 16]) -> [__m128i; 12] {
    let mut out = [_mm_setzero_si128(); 12];
    let rnd = _mm_set1_epi16(1 << (LOG2 - 1));
    for i in -N..N {
        let mut t = rnd;
        for j in -N..=N {
            let k = (i + j).clamp(-(N + 1), N);
            let v = s[(8 + k) as usize];
            t = _mm_add_epi16(t, v);
            if j.abs() <= N2 {
                t = _mm_add_epi16(t, v);
            }
        }
        out[(i + N) as usize] = _mm_srai_epi16::<LOG2>(t);
    }
    out
}

/// lf_line on 8 lines at once: `s` holds p7..p0 (s[0..8]) and q0..q7 (s[8..16]) per lane; `fs` the
/// lane's filter size (0 = none). Only s[4..12] are read unless `any16` (then s[1..15]).
/// `BD` is 8 or 10; `l` already holds `(BitDepth - 8)`-scaled limits.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn filter8<const BD: i32>(s: &mut [__m128i; 16], fs: __m128i, chroma: bool, any16: bool, l: &Lim) {
    // SAFETY: SSE4.1 enabled by caller; register ops only.
    unsafe {
        let (p3, p2, p1, p0, q0, q1, q2, q3) = (s[4], s[5], s[6], s[7], s[8], s[9], s[10], s[11]);
        let zero = _mm_setzero_si128();
        let ones = _mm_cmpeq_epi16(zero, zero);
        let ad = |a: __m128i, b: __m128i| _mm_abs_epi16(_mm_sub_epi16(a, b));
        let gt = |a: __m128i, b: __m128i| _mm_cmpgt_epi16(a, b);
        let flat_t = _mm_set1_epi16(1 << (BD - 8));
        let ge8 = _mm_cmpgt_epi16(fs, _mm_set1_epi16(7)); // filterLen >= 6
        let len8 = if chroma { zero } else { ge8 }; // filterLen >= 8

        let mut bad = _mm_or_si128(gt(ad(p1, p0), l.limit), gt(ad(q1, q0), l.limit));
        let e = _mm_add_epi16(_mm_slli_epi16::<1>(ad(p0, q0)), _mm_srli_epi16::<1>(ad(p1, q1)));
        bad = _mm_or_si128(bad, gt(e, l.blimit));
        bad = _mm_or_si128(
            bad,
            _mm_and_si128(ge8, _mm_or_si128(gt(ad(p2, p1), l.limit), gt(ad(q2, q1), l.limit))),
        );
        bad = _mm_or_si128(
            bad,
            _mm_and_si128(len8, _mm_or_si128(gt(ad(p3, p2), l.limit), gt(ad(q3, q2), l.limit))),
        );
        bad = _mm_or_si128(bad, _mm_cmpeq_epi16(fs, zero));
        let apply = _mm_andnot_si128(bad, ones);
        if _mm_testz_si128(apply, apply) != 0 {
            return;
        }

        let hev = _mm_or_si128(gt(ad(p1, p0), l.thresh), gt(ad(q1, q0), l.thresh));
        let mut nf = _mm_or_si128(
            _mm_or_si128(gt(ad(p1, p0), flat_t), gt(ad(q1, q0), flat_t)),
            _mm_or_si128(gt(ad(p2, p0), flat_t), gt(ad(q2, q0), flat_t)),
        );
        nf = _mm_or_si128(
            nf,
            _mm_and_si128(len8, _mm_or_si128(gt(ad(p3, p0), flat_t), gt(ad(q3, q0), flat_t))),
        );
        let flat = _mm_andnot_si128(nf, ge8); // ge8 & !nf
        let mut flat2 = zero;
        if any16 {
            let mut nf2 = zero;
            for k in 1..4 {
                nf2 = _mm_or_si128(
                    nf2,
                    _mm_or_si128(gt(ad(s[k], p0), flat_t), gt(ad(s[15 - k], q0), flat_t)),
                );
            }
            flat2 = _mm_andnot_si128(nf2, _mm_and_si128(flat, _mm_cmpeq_epi16(fs, _mm_set1_epi16(16))));
        }
        let narrow = _mm_andnot_si128(flat, apply); // apply & !flat
        let w16 = _mm_and_si128(apply, flat2);
        let wsmall = _mm_andnot_si128(flat2, _mm_and_si128(apply, flat)); // (apply & flat) & !flat2

        let mut r = *s;
        if _mm_testz_si128(narrow, narrow) == 0 {
            let mid = 1i16 << (BD - 1);
            let kmax = _mm_set1_epi16(mid - 1);
            let kmin = _mm_set1_epi16(-mid);
            let kmid = _mm_set1_epi16(mid);
            let c8 = |v: __m128i| _mm_max_epi16(_mm_min_epi16(v, kmax), kmin);
            let (ps1, ps0, qs0, qs1) = (
                _mm_sub_epi16(p1, kmid),
                _mm_sub_epi16(p0, kmid),
                _mm_sub_epi16(q0, kmid),
                _mm_sub_epi16(q1, kmid),
            );
            let mut filt = _mm_and_si128(c8(_mm_sub_epi16(ps1, qs1)), hev);
            let d0 = _mm_sub_epi16(qs0, ps0);
            let d0x3 = _mm_add_epi16(d0, _mm_slli_epi16::<1>(d0));
            filt = c8(_mm_add_epi16(filt, d0x3));
            let f1 = _mm_srai_epi16::<3>(c8(_mm_add_epi16(filt, _mm_set1_epi16(4))));
            let f2 = _mm_srai_epi16::<3>(c8(_mm_add_epi16(filt, _mm_set1_epi16(3))));
            r[8] = select(narrow, _mm_add_epi16(c8(_mm_sub_epi16(qs0, f1)), kmid), r[8]);
            r[7] = select(narrow, _mm_add_epi16(c8(_mm_add_epi16(ps0, f2)), kmid), r[7]);
            let fr = _mm_srai_epi16::<1>(_mm_add_epi16(f1, _mm_set1_epi16(1)));
            let nh = _mm_andnot_si128(hev, narrow); // narrow & !hev
            r[9] = select(nh, _mm_add_epi16(c8(_mm_sub_epi16(qs1, fr)), kmid), r[9]);
            r[6] = select(nh, _mm_add_epi16(c8(_mm_add_epi16(ps1, fr)), kmid), r[6]);
        }
        if _mm_testz_si128(wsmall, wsmall) == 0 {
            if chroma {
                let o = wide::<2, 1, 3>(s);
                for i in 0..4 {
                    r[6 + i] = select(wsmall, o[i], r[6 + i]);
                }
            } else {
                let o = wide::<3, 0, 3>(s);
                for i in 0..6 {
                    r[5 + i] = select(wsmall, o[i], r[5 + i]);
                }
            }
        }
        if any16 && _mm_testz_si128(w16, w16) == 0 {
            let o = wide::<6, 1, 4>(s);
            for i in 0..12 {
                r[2 + i] = select(w16, o[i], r[2 + i]);
            }
        }
        *s = r;
    }
}

#[inline(always)]
fn seg_fs(f: &PfFrame, m: &PfMaps, plane: usize, sub: i32, pass: usize, row: i32, col: i32) -> i32 {
    let (x, y) = (col * 4, row * 4);
    if row >= f.mi_rows || col >= f.mi_cols || x >= f.w || y >= f.h || (pass == 0 && x == 0) || (pass == 1 && y == 0) {
        return 0;
    }
    lf_filter_size_sub(f, m, plane, sub, pass, row, col).unwrap_or(0)
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn lanes(fs0: i32, fs1: i32) -> __m128i {
    let (a, b) = (fs0 as i16, fs1 as i16);
    _mm_set_epi16(b, b, b, b, a, a, a, a)
}

/// One pass of an 8-bit plane's deblocking in SSE4.1.
#[allow(clippy::too_many_arguments)]
pub(super) fn deblock_rect(
    f: &PfFrame,
    m: &PfMaps,
    plane: usize,
    pass: usize,
    pl: &mut [u8],
    y0: usize,
    stride: usize,
    rows: (i32, i32),
    cols: (i32, i32),
) {
    debug_assert!(available());
    // SAFETY: caller checked `available()`.
    unsafe {
        if f.sub(plane) != 0 {
            deblock_rect_sub::<1>(f, m, plane, pass, pl, y0, stride, rows, cols);
        } else {
            deblock_rect_sub::<0>(f, m, plane, pass, pl, y0, stride, rows, cols);
        }
    }
}

#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn deblock_rect_sub<const SUB: i32>(
    f: &PfFrame,
    m: &PfMaps,
    plane: usize,
    pass: usize,
    pl: &mut [u8],
    y0: usize,
    stride: usize,
    (r0, r1): (i32, i32),
    (c0, c1): (i32, i32),
) {
    let sub = SUB;
    let chroma = plane != 0;
    let step = 1 << sub;
    let (pw, ph) = (((f.mi_cols * 4) >> sub) as usize, ((f.mi_rows * 4) >> sub) as usize);
    let (r1, c1) = (r1.min(f.mi_rows), c1.min(f.mi_cols));
    let Some((limit, blimit, thresh)) = lf_limits(f, plane, pass) else {
        return;
    };
    // SAFETY: SSE4.1 enabled by `#[target_feature]`.
    unsafe {
        let l = Lim {
            limit: _mm_set1_epi16(limit as i16),
            blimit: _mm_set1_epi16(blimit as i16),
            thresh: _mm_set1_epi16(thresh as i16),
        };
        if pass == 0 {
            for row in (r0..r1).step_by(2 * step) {
                let y = ((row * 4) >> sub) as usize;
                if y + 8 > ph {
                    for col in (c0..c1).step_by(step) {
                        lf_edge_at(f, m, plane, 0, row, col, pl, y0, stride);
                    }
                    continue;
                }
                let y = y - y0;
                for col in (c0.max(step as i32)..c1).step_by(step) {
                    let (fs0, fs1) = (
                        seg_fs(f, m, plane, sub, 0, row, col),
                        seg_fs(f, m, plane, sub, 0, row + step as i32, col),
                    );
                    if fs0 == 0 && fs1 == 0 {
                        continue;
                    }
                    let x = ((col * 4) >> sub) as usize;
                    let any16 = fs0 == 16 || fs1 == 16;
                    let mut s = [_mm_setzero_si128(); 16];
                    if any16 {
                        let lt = transpose8_s16(core::array::from_fn(|i| ld8_widen(&pl[(y + i) * stride + x - 8..])));
                        let rt = transpose8_s16(core::array::from_fn(|i| ld8_widen(&pl[(y + i) * stride + x..])));
                        s[..8].copy_from_slice(&lt);
                        s[8..16].copy_from_slice(&rt);
                    } else {
                        let t = transpose8_s16(core::array::from_fn(|i| ld8_widen(&pl[(y + i) * stride + x - 4..])));
                        s[4..12].copy_from_slice(&t);
                    }
                    filter8::<8>(&mut s, lanes(fs0, fs1), chroma, any16, &l);
                    if any16 {
                        let lt = transpose8_s16(core::array::from_fn(|k| s[k]));
                        let rt = transpose8_s16(core::array::from_fn(|k| s[8 + k]));
                        for i in 0..8 {
                            st8_narrow(&mut pl[(y + i) * stride + x - 8..], lt[i]);
                            st8_narrow(&mut pl[(y + i) * stride + x..], rt[i]);
                        }
                    } else {
                        let t = transpose8_s16(core::array::from_fn(|k| s[4 + k]));
                        for i in 0..8 {
                            st8_narrow(&mut pl[(y + i) * stride + x - 4..], t[i]);
                        }
                    }
                }
            }
        } else {
            for row in (r0.max(step as i32)..r1).step_by(step) {
                let y = ((row * 4) >> sub) as usize - y0;
                for col in (c0..c1).step_by(2 * step) {
                    let x = ((col * 4) >> sub) as usize;
                    if x + 8 > pw {
                        for c in (col..c1).step_by(step) {
                            lf_edge_at(f, m, plane, 1, row, c, pl, y0, stride);
                        }
                        continue;
                    }
                    let (fs0, fs1) = (
                        seg_fs(f, m, plane, sub, 1, row, col),
                        seg_fs(f, m, plane, sub, 1, row, col + step as i32),
                    );
                    if fs0 == 0 && fs1 == 0 {
                        continue;
                    }
                    let any16 = fs0 == 16 || fs1 == 16;
                    let mut s = [_mm_setzero_si128(); 16];
                    let (k0, k1) = if any16 { (0, 16) } else { (4, 12) };
                    for k in k0..k1 {
                        s[k] = ld8_widen(&pl[(y + k - 8) * stride + x..]);
                    }
                    filter8::<8>(&mut s, lanes(fs0, fs1), chroma, any16, &l);
                    for k in k0..k1 {
                        st8_narrow(&mut pl[(y + k - 8) * stride + x..], s[k]);
                    }
                }
            }
        }
    }
}

/// [`deblock_frame`] in SSE4.1.
pub(super) fn deblock_frame(f: &PfFrame, m: &PfMaps, planes: &mut [&mut [u8]; 3], stride: &[usize; 3]) {
    if f.lf_level[0] == 0 && f.lf_level[1] == 0 {
        return;
    }
    for p in 0..f.planes() {
        if p > 0 && f.lf_level[1 + p] == 0 {
            continue;
        }
        for pass in 0..2 {
            deblock_rect(f, m, p, pass, planes[p], 0, stride[p], (0, f.mi_rows), (0, f.mi_cols));
        }
    }
}

/// 10-bit [`deblock_rect`] in SSE4.1.
#[allow(clippy::too_many_arguments)]
pub(super) fn deblock_rect_16(
    f: &PfFrame,
    m: &PfMaps,
    plane: usize,
    pass: usize,
    pl: &mut [u16],
    y0: usize,
    stride: usize,
    rows: (i32, i32),
    cols: (i32, i32),
) {
    debug_assert!(available());
    // SAFETY: caller checked `available()`.
    unsafe {
        if f.sub(plane) != 0 {
            deblock_rect_sub_16::<1>(f, m, plane, pass, pl, y0, stride, rows, cols);
        } else {
            deblock_rect_sub_16::<0>(f, m, plane, pass, pl, y0, stride, rows, cols);
        }
    }
}

#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn deblock_rect_sub_16<const SUB: i32>(
    f: &PfFrame,
    m: &PfMaps,
    plane: usize,
    pass: usize,
    pl: &mut [u16],
    y0: usize,
    stride: usize,
    (r0, r1): (i32, i32),
    (c0, c1): (i32, i32),
) {
    debug_assert_eq!(f.bd(), 10);
    let sub = SUB;
    let chroma = plane != 0;
    let step = 1 << sub;
    let (pw, ph) = (((f.mi_cols * 4) >> sub) as usize, ((f.mi_rows * 4) >> sub) as usize);
    let (r1, c1) = (r1.min(f.mi_rows), c1.min(f.mi_cols));
    let Some((limit, blimit, thresh)) = lf_limits(f, plane, pass) else {
        return;
    };
    // SAFETY: SSE4.1 enabled by `#[target_feature]`.
    unsafe {
        let l = Lim {
            limit: _mm_set1_epi16(limit as i16),
            blimit: _mm_set1_epi16(blimit as i16),
            thresh: _mm_set1_epi16(thresh as i16),
        };
        if pass == 0 {
            for row in (r0..r1).step_by(2 * step) {
                let y = ((row * 4) >> sub) as usize;
                if y + 8 > ph {
                    for col in (c0..c1).step_by(step) {
                        lf_edge_at_sample(f, m, plane, 0, row, col, pl, y0, stride);
                    }
                    continue;
                }
                let y = y - y0;
                for col in (c0.max(step as i32)..c1).step_by(step) {
                    let (fs0, fs1) = (
                        seg_fs(f, m, plane, sub, 0, row, col),
                        seg_fs(f, m, plane, sub, 0, row + step as i32, col),
                    );
                    if fs0 == 0 && fs1 == 0 {
                        continue;
                    }
                    let x = ((col * 4) >> sub) as usize;
                    let any16 = fs0 == 16 || fs1 == 16;
                    let mut s = [_mm_setzero_si128(); 16];
                    if any16 {
                        let lt = transpose8_s16(core::array::from_fn(|i| ld8_16(&pl[(y + i) * stride + x - 8..])));
                        let rt = transpose8_s16(core::array::from_fn(|i| ld8_16(&pl[(y + i) * stride + x..])));
                        s[..8].copy_from_slice(&lt);
                        s[8..16].copy_from_slice(&rt);
                    } else {
                        let t = transpose8_s16(core::array::from_fn(|i| ld8_16(&pl[(y + i) * stride + x - 4..])));
                        s[4..12].copy_from_slice(&t);
                    }
                    filter8::<10>(&mut s, lanes(fs0, fs1), chroma, any16, &l);
                    if any16 {
                        let lt = transpose8_s16(core::array::from_fn(|k| s[k]));
                        let rt = transpose8_s16(core::array::from_fn(|k| s[8 + k]));
                        for i in 0..8 {
                            st8_16(&mut pl[(y + i) * stride + x - 8..], lt[i]);
                            st8_16(&mut pl[(y + i) * stride + x..], rt[i]);
                        }
                    } else {
                        let t = transpose8_s16(core::array::from_fn(|k| s[4 + k]));
                        for i in 0..8 {
                            st8_16(&mut pl[(y + i) * stride + x - 4..], t[i]);
                        }
                    }
                }
            }
        } else {
            for row in (r0.max(step as i32)..r1).step_by(step) {
                let y = ((row * 4) >> sub) as usize - y0;
                for col in (c0..c1).step_by(2 * step) {
                    let x = ((col * 4) >> sub) as usize;
                    if x + 8 > pw {
                        for c in (col..c1).step_by(step) {
                            lf_edge_at_sample(f, m, plane, 1, row, c, pl, y0, stride);
                        }
                        continue;
                    }
                    let (fs0, fs1) = (
                        seg_fs(f, m, plane, sub, 1, row, col),
                        seg_fs(f, m, plane, sub, 1, row, col + step as i32),
                    );
                    if fs0 == 0 && fs1 == 0 {
                        continue;
                    }
                    let any16 = fs0 == 16 || fs1 == 16;
                    let mut s = [_mm_setzero_si128(); 16];
                    let (k0, k1) = if any16 { (0, 16) } else { (4, 12) };
                    for k in k0..k1 {
                        s[k] = ld8_16(&pl[(y + k - 8) * stride + x..]);
                    }
                    filter8::<10>(&mut s, lanes(fs0, fs1), chroma, any16, &l);
                    for k in k0..k1 {
                        st8_16(&mut pl[(y + k - 8) * stride + x..], s[k]);
                    }
                }
            }
        }
    }
}

/// 10-bit [`deblock_frame`] in SSE4.1.
pub(super) fn deblock_frame_16(f: &PfFrame, m: &PfMaps, planes: &mut [&mut [u16]; 3], stride: &[usize; 3]) {
    if f.lf_level[0] == 0 && f.lf_level[1] == 0 {
        return;
    }
    for p in 0..f.planes() {
        if p > 0 && f.lf_level[1 + p] == 0 {
            continue;
        }
        for pass in 0..2 {
            deblock_rect_16(f, m, p, pass, planes[p], 0, stride[p], (0, f.mi_rows), (0, f.mi_cols));
        }
    }
}
