//! SSE4.1 CDEF: direction search and 8x8 / 4x4 block filter (8-bit and 10-bit), matching
//! `postfilter/neon.rs` and the scalar reference bit-for-bit. Runtime-gated on
//! `is_x86_feature_detected!("sse4.1")`.
use super::*;
use core::arch::x86_64::*;

pub(super) fn available() -> bool {
    std::arch::is_x86_feature_detected!("sse4.1")
}

// ---------------- CDEF direction ----------------

/// The 8-bit CDEF direction process (7.15.2), as [`cdef_direction`].
#[cfg(test)]
pub(super) fn cdef_direction_sse(src: &[u8], stride: usize) -> (i32, i32) {
    debug_assert!(available());
    assert!(src.len() >= 7 * stride + 8);
    // SAFETY: caller checked `available()`, bounds asserted above.
    unsafe { cdef_direction_sse_inner(src, stride) }
}

/// The 10-bit CDEF direction process (7.15.2): `(sample >> 2) - 128`.
#[cfg(test)]
pub(super) fn cdef_direction_sse_16(src: &[u16], stride: usize) -> (i32, i32) {
    debug_assert!(available());
    assert!(src.len() >= 7 * stride + 8);
    // SAFETY: caller checked `available()`, bounds asserted above.
    unsafe { cdef_direction_sse_16_inner(src, stride) }
}

#[target_feature(enable = "sse4.1")]
unsafe fn cdef_direction_sse_inner(src: &[u8], stride: usize) -> (i32, i32) {
    // SAFETY: SSE4.1 enabled; 8 bytes per row readable (checked in caller).
    unsafe {
        let k128 = _mm_set1_epi16(128);
        let x: [__m128i; 8] = core::array::from_fn(|i| {
            let row = _mm_loadl_epi64(src.as_ptr().add(i * stride) as *const __m128i);
            _mm_sub_epi16(_mm_cvtepu8_epi16(row), k128)
        });
        cdef_direction_rows(x)
    }
}

#[target_feature(enable = "sse4.1")]
unsafe fn cdef_direction_sse_16_inner(src: &[u16], stride: usize) -> (i32, i32) {
    // SAFETY: SSE4.1 enabled; 8 u16s per row readable (checked in caller).
    unsafe {
        let k128 = _mm_set1_epi16(128);
        let x: [__m128i; 8] = core::array::from_fn(|i| {
            let row = _mm_loadu_si128(src.as_ptr().add(i * stride) as *const __m128i);
            _mm_sub_epi16(_mm_srli_epi16::<2>(row), k128)
        });
        cdef_direction_rows(x)
    }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn cdef_direction_rows(x: [__m128i; 8]) -> (i32, i32) {
    // SAFETY: SSE4.1 enabled; register ops only.
    unsafe {
        let z = _mm_setzero_si128();
        let rev_mask = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
        macro_rules! acc {
            ($lo:ident, $hi:ident, $v:expr, 0) => {{
                $lo = _mm_add_epi16($lo, $v);
            }};
            ($lo:ident, $hi:ident, $v:expr, $s:literal) => {{
                let v = $v;
                $lo = _mm_add_epi16($lo, _mm_slli_si128::<{ 2 * $s }>(v));
                $hi = _mm_add_epi16($hi, _mm_srli_si128::<{ 16 - 2 * $s }>(v));
            }};
        }
        let rev = |v: __m128i| _mm_shuffle_epi8(v, rev_mask);
        let pairs = |v: __m128i| _mm_hadd_epi16(v, z);
        let (mut p0l, mut p0h, mut p4l, mut p4h) = (z, z, z, z);
        let (mut p1l, mut p1h, mut p3l, mut p3h) = (z, z, z, z);
        let (mut p5l, mut p5h, mut p7l, mut p7h) = (z, z, z, z);
        macro_rules! row {
            ($i:literal) => {{
                acc!(p0l, p0h, x[$i], $i);
                acc!(p4l, p4h, rev(x[$i]), $i);
                let pr = pairs(x[$i]);
                acc!(p1l, p1h, pr, $i);
                acc!(p3l, p3h, _mm_shufflelo_epi16::<0x1B>(pr), $i);
            }};
        }
        row!(0);
        row!(1);
        row!(2);
        row!(3);
        row!(4);
        row!(5);
        row!(6);
        row!(7);
        let y: [__m128i; 4] = core::array::from_fn(|a| _mm_add_epi16(x[2 * a], x[2 * a + 1]));
        acc!(p5l, p5h, y[0], 3);
        acc!(p5l, p5h, y[1], 2);
        acc!(p5l, p5h, y[2], 1);
        acc!(p5l, p5h, y[3], 0);
        acc!(p7l, p7h, y[0], 0);
        acc!(p7l, p7h, y[1], 1);
        acc!(p7l, p7h, y[2], 2);
        acc!(p7l, p7h, y[3], 3);
        let p6 = x.iter().fold(z, |a, &v| _mm_add_epi16(a, v));
        let p2: [i32; 8] = core::array::from_fn(|i| {
            let h1 = _mm_hadd_epi16(x[i], z);
            let h2 = _mm_hadd_epi16(h1, z);
            let h3 = _mm_hadd_epi16(h2, z);
            _mm_extract_epi16::<0>(h3) as i16 as i32
        });
        let sq = |v: __m128i, wl: &[i32; 4], wh: &[i32; 4]| -> i32 {
            let lo = _mm_cvtepi16_epi32(v);
            let hi = _mm_cvtepi16_epi32(_mm_srli_si128::<8>(v));
            let s_lo = _mm_mullo_epi32(_mm_mullo_epi32(lo, lo), _mm_loadu_si128(wl.as_ptr() as *const __m128i));
            let s_hi = _mm_mullo_epi32(_mm_mullo_epi32(hi, hi), _mm_loadu_si128(wh.as_ptr() as *const __m128i));
            let sum = _mm_add_epi32(s_lo, s_hi);
            let sum = _mm_add_epi32(sum, _mm_srli_si128::<8>(sum));
            let sum = _mm_add_epi32(sum, _mm_srli_si128::<4>(sum));
            _mm_cvtsi128_si32(sum)
        };
        let d = &CDEF_DIV;
        let wa = ([d[1], d[2], d[3], d[4]], [d[5], d[6], d[7], d[8]]);
        let wb = ([d[7], d[6], d[5], d[4]], [d[3], d[2], d[1], 0]);
        let wc = ([d[2], d[4], d[6], d[8]], [d[8], d[8], d[8], d[8]]);
        let wd = ([d[6], d[4], d[2], 0], [0, 0, 0, 0]);
        let w8 = [d[8]; 4];
        let mut cost = [0i32; 8];
        cost[0] = sq(p0l, &wa.0, &wa.1) + sq(p0h, &wb.0, &wb.1);
        cost[4] = sq(p4l, &wa.0, &wa.1) + sq(p4h, &wb.0, &wb.1);
        cost[1] = sq(p1l, &wc.0, &wc.1) + sq(p1h, &wd.0, &wd.1);
        cost[3] = sq(p3l, &wc.0, &wc.1) + sq(p3h, &wd.0, &wd.1);
        cost[5] = sq(p5l, &wc.0, &wc.1) + sq(p5h, &wd.0, &wd.1);
        cost[7] = sq(p7l, &wc.0, &wc.1) + sq(p7h, &wd.0, &wd.1);
        cost[6] = sq(p6, &w8, &w8);
        cost[2] = p2.iter().map(|&v| v * v).sum::<i32>() * d[8];
        let (mut best_cost, mut dir) = (0, 0);
        for (i, &c) in cost.iter().enumerate() {
            if c > best_cost {
                best_cost = c;
                dir = i;
            }
        }
        (dir as i32, (best_cost - cost[(dir + 4) & 7]) >> 10)
    }
}

// ---------------- 8-bit CDEF ----------------

/// 8-bit `constrain()` on 16 unsigned byte lanes, returned as signed `i8` (`-15..=15`).
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn constrain16(p: __m128i, x: __m128i, thr: __m128i, sh: __m128i, sh_mask: __m128i, ones: __m128i) -> __m128i {
    let a = _mm_or_si128(_mm_subs_epu8(p, x), _mm_subs_epu8(x, p));
    let a_shr = _mm_and_si128(_mm_srl_epi16(a, sh), sh_mask);
    let v = _mm_min_epu8(a, _mm_subs_epu8(thr, a_shr));
    // neg = 0xFF where p < x, 0x00 where p >= x (when p == x, v == 0 so sign doesn't matter).
    let ge = _mm_cmpeq_epi8(_mm_max_epu8(p, x), p);
    let neg = _mm_andnot_si128(ge, ones);
    _mm_sub_epi8(_mm_xor_si128(v, neg), neg)
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn acc_weighted_i8(lo: &mut __m128i, hi: &mut __m128i, v: __m128i, w: __m128i) {
    let vlo = _mm_cvtepi8_epi16(v);
    let vhi = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(v));
    *lo = _mm_add_epi16(*lo, _mm_mullo_epi16(vlo, w));
    *hi = _mm_add_epi16(*hi, _mm_mullo_epi16(vhi, w));
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn cdef_filter_raw<const W: usize, const MASKED: bool, const PRI: bool, const SEC: bool>(
    c: *const u8,
    ss: usize,
    mask: *const u8,
    dst: *mut u8,
    ds: usize,
    pri: i32,
    sec: i32,
    damping: i32,
    dir: i32,
) {
    // SAFETY: SSE4.1 enabled; caller guarantees taps in [-2..=W+1] around c (and mask) are readable
    // and W x W at dst is writable.
    unsafe {
        let dirs = |d: i32, k: usize| {
            let v = CDEF_DIRS[(d & 7) as usize][k];
            v[0] as isize * ss as isize + v[1] as isize
        };
        let po = [dirs(dir, 0), dirs(dir, 1)];
        let so = [
            [dirs(dir - 2, 0), dirs(dir + 2, 0)],
            [dirs(dir - 2, 1), dirs(dir + 2, 1)],
        ];
        let pri_taps: [i16; 2] = if pri & 1 != 0 { [3, 3] } else { [4, 2] };
        let sec_taps: [i16; 2] = [2, 1];
        let (pt, st) = (_mm_set1_epi8(pri as i8), _mm_set1_epi8(sec as i8));
        let p_adj = cdef_damping_adj(pri, damping);
        let s_adj = cdef_damping_adj(sec, damping);
        let (psh, pm) = if p_adj >= 8 {
            (_mm_setzero_si128(), _mm_setzero_si128())
        } else {
            (_mm_cvtsi32_si128(p_adj), _mm_set1_epi8((0xFFu8 >> p_adj) as i8))
        };
        let (ssh, sm) = if s_adj >= 8 {
            (_mm_setzero_si128(), _mm_setzero_si128())
        } else {
            (_mm_cvtsi32_si128(s_adj), _mm_set1_epi8((0xFFu8 >> s_adj) as i8))
        };
        let zero = _mm_setzero_si128();
        let ones = _mm_cmpeq_epi8(zero, zero);
        let k8 = _mm_set1_epi16(8);

        let ld16 = |a: *const u8| -> __m128i {
            if W == 8 {
                let r0 = _mm_loadl_epi64(a as *const __m128i);
                let r1 = _mm_loadl_epi64(a.add(ss) as *const __m128i);
                _mm_unpacklo_epi64(r0, r1)
            } else {
                let r = |k: usize| u32::from_le((a.add(k * ss) as *const u32).read_unaligned()) as i32;
                _mm_set_epi32(r(3), r(2), r(1), r(0))
            }
        };

        for i in 0..(if W == 8 { 4 } else { 1 }) {
            let row = c.add(2 * i * ss);
            let x = ld16(row);
            let load = |off: isize| -> __m128i {
                let p = ld16(row.offset(off));
                if MASKED {
                    _mm_blendv_epi8(x, p, ld16(mask.add(2 * i * ss).offset(off)))
                } else {
                    p
                }
            };
            let (mut mx, mut mn) = (x, x);
            let (mut lo, mut hi) = (zero, zero);
            for k in 0..2 {
                let pw = _mm_set1_epi16(pri_taps[k]);
                let sw = _mm_set1_epi16(sec_taps[k]);
                for sign in [1isize, -1] {
                    if PRI {
                        let p = load(sign * po[k]);
                        let v = constrain16(p, x, pt, psh, pm, ones);
                        acc_weighted_i8(&mut lo, &mut hi, v, pw);
                        if SEC {
                            mx = _mm_max_epu8(mx, p);
                            mn = _mm_min_epu8(mn, p);
                        }
                    }
                    if SEC {
                        for &o in &so[k] {
                            let p = load(sign * o);
                            let v = constrain16(p, x, st, ssh, sm, ones);
                            acc_weighted_i8(&mut lo, &mut hi, v, sw);
                            if PRI {
                                mx = _mm_max_epu8(mx, p);
                                mn = _mm_min_epu8(mn, p);
                            }
                        }
                    }
                }
            }
            let d_lo = _mm_srai_epi16::<4>(_mm_add_epi16(_mm_add_epi16(lo, k8), _mm_srai_epi16::<15>(lo)));
            let d_hi = _mm_srai_epi16::<4>(_mm_add_epi16(_mm_add_epi16(hi, k8), _mm_srai_epi16::<15>(hi)));
            let r_lo = _mm_add_epi16(_mm_cvtepu8_epi16(x), d_lo);
            let r_hi = _mm_add_epi16(_mm_cvtepu8_epi16(_mm_srli_si128::<8>(x)), d_hi);
            let mut v = _mm_packus_epi16(r_lo, r_hi);
            if PRI && SEC {
                v = _mm_min_epu8(_mm_max_epu8(v, mn), mx);
            }
            let o = dst.add(2 * i * ds);
            if W == 8 {
                _mm_storel_epi64(o as *mut __m128i, v);
                _mm_storel_epi64(o.add(ds) as *mut __m128i, _mm_srli_si128::<8>(v));
            } else {
                (o as *mut u32).write_unaligned((_mm_cvtsi128_si32(v) as u32).to_le());
                (o.add(ds) as *mut u32).write_unaligned((_mm_extract_epi32::<1>(v) as u32).to_le());
                (o.add(2 * ds) as *mut u32).write_unaligned((_mm_extract_epi32::<2>(v) as u32).to_le());
                (o.add(3 * ds) as *mut u32).write_unaligned((_mm_extract_epi32::<3>(v) as u32).to_le());
            }
        }
    }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn cdef_filter<const W: usize>(
    src: &[u8],
    ss: usize,
    dst: &mut [u8],
    ds: usize,
    dy: usize,
    x0: usize,
    y0: usize,
    pri: i32,
    sec: i32,
    damping: i32,
    dir: i32,
) {
    assert!(x0 >= 2 && y0 >= 2 && y0 >= dy);
    assert!((y0 + W + 1) * ss + x0 + W + 2 <= src.len());
    assert!((y0 - dy + W - 1) * ds + x0 + W <= dst.len());
    // SAFETY: bounds asserted above; SSE4.1 enabled.
    unsafe {
        let (c, d) = (
            src.as_ptr().add(y0 * ss + x0),
            dst.as_mut_ptr().add((y0 - dy) * ds + x0),
        );
        let n = core::ptr::null();
        match (pri != 0, sec != 0) {
            (true, true) => cdef_filter_raw::<W, false, true, true>(c, ss, n, d, ds, pri, sec, damping, dir),
            (true, false) => cdef_filter_raw::<W, false, true, false>(c, ss, n, d, ds, pri, sec, damping, dir),
            (false, true) => cdef_filter_raw::<W, false, false, true>(c, ss, n, d, ds, pri, sec, damping, dir),
            (false, false) => cdef_filter_raw::<W, false, false, false>(c, ss, n, d, ds, pri, sec, damping, dir),
        }
    }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn cdef_filter_border<const W: usize>(
    src: &[u8],
    ss: usize,
    dst: &mut [u8],
    ds: usize,
    dy: usize,
    (x0, y0): (i32, i32),
    (pw, ph): (i32, i32),
    pri: i32,
    sec: i32,
    damping: i32,
    dir: i32,
) {
    let (mut buf, mut ok) = ([0u8; 256], [0u8; 256]);
    for r in 0..W as i32 + 4 {
        for c in 0..W as i32 + 4 {
            let (y, x) = (y0 - 2 + r, x0 - 2 + c);
            let inside = y >= 0 && x >= 0 && y < ph && x < pw;
            let own = (2..W as i32 + 2).contains(&r) && (2..W as i32 + 2).contains(&c);
            if inside || own {
                buf[(r * 16 + c) as usize] = src[y as usize * ss + x as usize];
            }
            ok[(r * 16 + c) as usize] = if inside { 0xFF } else { 0 };
        }
    }
    let mut out = [0u8; 64];
    // SAFETY: buf and ok hold the block at (2, 2) with 2 samples all round (stride 16); out holds W x W.
    unsafe {
        cdef_filter_raw::<W, true, true, true>(
            buf.as_ptr().add(34),
            16,
            ok.as_ptr().add(34),
            out.as_mut_ptr(),
            W,
            pri,
            sec,
            damping,
            dir,
        )
    }
    for i in 0..W {
        let o = (y0 as usize + i - dy) * ds + x0 as usize;
        dst[o..o + W].copy_from_slice(&out[i * W..i * W + W]);
    }
}

/// [`super::cdef_frame`] in SSE4.1.
pub(super) fn cdef_frame(
    f: &PfFrame,
    m: &PfMaps,
    src: &[&[u8]; 3],
    sstride: &[usize; 3],
    dst: &mut [&mut [u8]; 3],
    dstride: &[usize; 3],
) {
    cdef_rect(f, m, src, sstride, dst, dstride, 0, (0, f.mi_rows), (0, f.mi_cols));
}

/// [`super::cdef_rect`] in SSE4.1.
#[allow(clippy::too_many_arguments)]
pub(super) fn cdef_rect(
    f: &PfFrame,
    m: &PfMaps,
    src: &[&[u8]; 3],
    sstride: &[usize; 3],
    dst: &mut [&mut [u8]; 3],
    dstride: &[usize; 3],
    dst_row: i32,
    rows: (i32, i32),
    cols: (i32, i32),
) {
    debug_assert!(available());
    if cdef_rect_copy(f, m, src, sstride, dst, dstride, dst_row, rows, cols) {
        return;
    }
    // SAFETY: caller checked `available()`.
    unsafe { cdef_rect_inner(f, m, src, sstride, dst, dstride, dst_row, rows, cols) }
}

#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn cdef_rect_inner(
    f: &PfFrame,
    m: &PfMaps,
    src: &[&[u8]; 3],
    sstride: &[usize; 3],
    dst: &mut [&mut [u8]; 3],
    dstride: &[usize; 3],
    dst_row: i32,
    (r0, r1): (i32, i32),
    (c0, c1): (i32, i32),
) {
    let (re, ce) = (r1.min(f.mi_rows), c1.min(f.mi_cols));
    for r in (r0..re).step_by(2) {
        for c in (c0..ce).step_by(2) {
            let idx = cdef_active_idx(f, m, r, c);
            let o = if cdef_quiet(f, idx) {
                CdefBlk::default()
            } else {
                let (s0, ss0) = (src[0], sstride[0]);
                let slice = &s0[(r * 4) as usize * ss0 + (c * 4) as usize..];
                assert!(slice.len() >= 7 * ss0 + 8);
                // SAFETY: SSE4.1 enabled; slice bounds checked above.
                let (y_dir, var) = unsafe { cdef_direction_sse_inner(slice, ss0) };
                cdef_params(f, idx, y_dir, var)
            };
            #[cfg(test)]
            if o.filtered {
                stat(6);
            }
            for p in 0..f.planes() {
                let sub = f.sub(p);
                let (x0, y0, w) = ((c * 4) >> sub, (r * 4) >> sub, 8 >> sub);
                let dy = ((dst_row * 4) >> sub) as usize;
                let (s, ss, ds) = (src[p], sstride[p], dstride[p]);
                let d = &mut *dst[p];
                if !o.filtered {
                    for i in 0..w as usize {
                        let (a, b) = (
                            (y0 as usize + i) * ss + x0 as usize,
                            (y0 as usize - dy + i) * ds + x0 as usize,
                        );
                        d[b..b + w as usize].copy_from_slice(&s[a..a + w as usize]);
                    }
                    continue;
                }
                let (pri, sec, damp, dir) = if p == 0 {
                    (o.y_pri, o.y_sec, f.cdef_damping, o.y_dir)
                } else {
                    (o.uv_pri, o.uv_sec, f.cdef_damping - 1, o.uv_dir)
                };
                let (pw, ph) = ((f.mi_cols * 4) >> sub, (f.mi_rows * 4) >> sub);
                // SAFETY: SSE4.1 enabled; interior/border helpers check bounds.
                unsafe {
                    if x0 >= 2 && y0 >= 2 && x0 + w + 2 <= pw && y0 + w + 2 <= ph {
                        let (x0, y0) = (x0 as usize, y0 as usize);
                        if w == 8 {
                            cdef_filter::<8>(s, ss, d, ds, dy, x0, y0, pri, sec, damp, dir);
                        } else {
                            cdef_filter::<4>(s, ss, d, ds, dy, x0, y0, pri, sec, damp, dir);
                        }
                    } else if w == 8 {
                        cdef_filter_border::<8>(s, ss, d, ds, dy, (x0, y0), (pw, ph), pri, sec, damp, dir);
                    } else {
                        cdef_filter_border::<4>(s, ss, d, ds, dy, (x0, y0), (pw, ph), pri, sec, damp, dir);
                    }
                }
            }
        }
    }
}

// ---------------- 10-bit CDEF ----------------

/// 10-bit `constrain()` on 8 lanes of `u16` (`0..=1023`), returned as signed `i16`.
#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn constrain8_16(p: __m128i, x: __m128i, thr: __m128i, adj: __m128i) -> __m128i {
    let a = _mm_abs_epi16(_mm_sub_epi16(p, x));
    let v = _mm_min_epi16(a, _mm_subs_epu16(thr, _mm_srl_epi16(a, adj)));
    let neg = _mm_cmpgt_epi16(x, p); // -1 where p < x
    _mm_sub_epi16(_mm_xor_si128(v, neg), neg)
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn cdef_filter_raw_16<const W: usize, const MASKED: bool, const PRI: bool, const SEC: bool>(
    c: *const u16,
    ss: usize,
    mask: *const u16,
    dst: *mut u16,
    ds: usize,
    pri: i32,
    sec: i32,
    damping: i32,
    dir: i32,
) {
    // SAFETY: SSE4.1 enabled; caller guarantees taps in [-2..=W+1] around c (and mask) are readable
    // and W x W at dst is writable.
    unsafe {
        let dirs = |d: i32, k: usize| {
            let v = CDEF_DIRS[(d & 7) as usize][k];
            v[0] as isize * ss as isize + v[1] as isize
        };
        let po = [dirs(dir, 0), dirs(dir, 1)];
        let so = [
            [dirs(dir - 2, 0), dirs(dir + 2, 0)],
            [dirs(dir - 2, 1), dirs(dir + 2, 1)],
        ];
        // Spec 7.15.3: tap parity uses (pri_str >> (BitDepth - 8)) & 1.
        let pri_taps: [i16; 2] = if (pri >> 2) & 1 != 0 { [3, 3] } else { [4, 2] };
        let sec_taps: [i16; 2] = [2, 1];
        let (pt, st) = (_mm_set1_epi16(pri as i16), _mm_set1_epi16(sec as i16));
        let pa = _mm_cvtsi32_si128(cdef_damping_adj(pri, damping));
        let sa = _mm_cvtsi32_si128(cdef_damping_adj(sec, damping));
        let zero = _mm_setzero_si128();
        let k8 = _mm_set1_epi16(8);

        let ld8 = |a: *const u16| -> __m128i {
            if W == 8 {
                _mm_loadu_si128(a as *const __m128i)
            } else {
                let r0 = _mm_loadl_epi64(a as *const __m128i);
                let r1 = _mm_loadl_epi64(a.add(ss) as *const __m128i);
                _mm_unpacklo_epi64(r0, r1)
            }
        };
        let rows_per_iter = if W == 8 { 1 } else { 2 };
        let iters = if W == 8 { 8 } else { 2 };
        for i in 0..iters {
            let row_off = i * rows_per_iter * ss;
            let row = c.add(row_off);
            let x = ld8(row);
            let load = |off: isize| -> __m128i {
                let p = ld8(row.offset(off));
                if MASKED {
                    _mm_blendv_epi8(x, p, ld8(mask.add(row_off).offset(off)))
                } else {
                    p
                }
            };
            let (mut mx, mut mn) = (x, x);
            let mut sum = zero;
            for k in 0..2 {
                let pw = _mm_set1_epi16(pri_taps[k]);
                let sw = _mm_set1_epi16(sec_taps[k]);
                for sign in [1isize, -1] {
                    if PRI {
                        let p = load(sign * po[k]);
                        let v = constrain8_16(p, x, pt, pa);
                        sum = _mm_add_epi16(sum, _mm_mullo_epi16(v, pw));
                        if SEC {
                            mx = _mm_max_epi16(mx, p);
                            mn = _mm_min_epi16(mn, p);
                        }
                    }
                    if SEC {
                        for &o in &so[k] {
                            let p = load(sign * o);
                            let v = constrain8_16(p, x, st, sa);
                            sum = _mm_add_epi16(sum, _mm_mullo_epi16(v, sw));
                            if PRI {
                                mx = _mm_max_epi16(mx, p);
                                mn = _mm_min_epi16(mn, p);
                            }
                        }
                    }
                }
            }
            let d = _mm_srai_epi16::<4>(_mm_add_epi16(_mm_add_epi16(sum, k8), _mm_srai_epi16::<15>(sum)));
            let mut res = _mm_add_epi16(x, d);
            if PRI && SEC {
                res = _mm_min_epi16(_mm_max_epi16(res, mn), mx);
            }
            let o = dst.add(i * rows_per_iter * ds);
            if W == 8 {
                _mm_storeu_si128(o as *mut __m128i, res);
            } else {
                _mm_storel_epi64(o as *mut __m128i, res);
                _mm_storel_epi64(o.add(ds) as *mut __m128i, _mm_srli_si128::<8>(res));
            }
        }
    }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn cdef_filter_16<const W: usize>(
    src: &[u16],
    ss: usize,
    dst: &mut [u16],
    ds: usize,
    dy: usize,
    x0: usize,
    y0: usize,
    pri: i32,
    sec: i32,
    damping: i32,
    dir: i32,
) {
    assert!(x0 >= 2 && y0 >= 2 && y0 >= dy);
    assert!((y0 + W + 1) * ss + x0 + W + 2 <= src.len());
    assert!((y0 - dy + W - 1) * ds + x0 + W <= dst.len());
    // SAFETY: bounds asserted above; SSE4.1 enabled.
    unsafe {
        let (c, d) = (
            src.as_ptr().add(y0 * ss + x0),
            dst.as_mut_ptr().add((y0 - dy) * ds + x0),
        );
        let n = core::ptr::null();
        match (pri != 0, sec != 0) {
            (true, true) => cdef_filter_raw_16::<W, false, true, true>(c, ss, n, d, ds, pri, sec, damping, dir),
            (true, false) => cdef_filter_raw_16::<W, false, true, false>(c, ss, n, d, ds, pri, sec, damping, dir),
            (false, true) => cdef_filter_raw_16::<W, false, false, true>(c, ss, n, d, ds, pri, sec, damping, dir),
            (false, false) => cdef_filter_raw_16::<W, false, false, false>(c, ss, n, d, ds, pri, sec, damping, dir),
        }
    }
}

#[target_feature(enable = "sse4.1")]
#[inline]
unsafe fn cdef_filter_border_16<const W: usize>(
    src: &[u16],
    ss: usize,
    dst: &mut [u16],
    ds: usize,
    dy: usize,
    (x0, y0): (i32, i32),
    (pw, ph): (i32, i32),
    pri: i32,
    sec: i32,
    damping: i32,
    dir: i32,
) {
    let (mut buf, mut ok) = ([0u16; 256], [0u16; 256]);
    for r in 0..W as i32 + 4 {
        for c in 0..W as i32 + 4 {
            let (y, x) = (y0 - 2 + r, x0 - 2 + c);
            let inside = y >= 0 && x >= 0 && y < ph && x < pw;
            let own = (2..W as i32 + 2).contains(&r) && (2..W as i32 + 2).contains(&c);
            if inside || own {
                buf[(r * 16 + c) as usize] = src[y as usize * ss + x as usize];
            }
            ok[(r * 16 + c) as usize] = if inside { 0xFFFF } else { 0 };
        }
    }
    let mut out = [0u16; 64];
    // SAFETY: buf and ok hold the block at (2, 2) with 2 samples all round (stride 16); out holds W x W.
    unsafe {
        cdef_filter_raw_16::<W, true, true, true>(
            buf.as_ptr().add(34),
            16,
            ok.as_ptr().add(34),
            out.as_mut_ptr(),
            W,
            pri,
            sec,
            damping,
            dir,
        )
    }
    for i in 0..W {
        let o = (y0 as usize + i - dy) * ds + x0 as usize;
        dst[o..o + W].copy_from_slice(&out[i * W..i * W + W]);
    }
}

/// 10-bit [`super::cdef_frame`] in SSE4.1.
pub(super) fn cdef_frame_16(
    f: &PfFrame,
    m: &PfMaps,
    src: &[&[u16]; 3],
    sstride: &[usize; 3],
    dst: &mut [&mut [u16]; 3],
    dstride: &[usize; 3],
) {
    cdef_rect_16(f, m, src, sstride, dst, dstride, 0, (0, f.mi_rows), (0, f.mi_cols));
}

/// 10-bit [`super::cdef_rect`] in SSE4.1.
#[allow(clippy::too_many_arguments)]
pub(super) fn cdef_rect_16(
    f: &PfFrame,
    m: &PfMaps,
    src: &[&[u16]; 3],
    sstride: &[usize; 3],
    dst: &mut [&mut [u16]; 3],
    dstride: &[usize; 3],
    dst_row: i32,
    rows: (i32, i32),
    cols: (i32, i32),
) {
    debug_assert!(available());
    debug_assert_eq!(f.bd(), 10);
    if cdef_rect_copy(f, m, src, sstride, dst, dstride, dst_row, rows, cols) {
        return;
    }
    // SAFETY: caller checked `available()`.
    unsafe { cdef_rect_16_inner(f, m, src, sstride, dst, dstride, dst_row, rows, cols) }
}

#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn cdef_rect_16_inner(
    f: &PfFrame,
    m: &PfMaps,
    src: &[&[u16]; 3],
    sstride: &[usize; 3],
    dst: &mut [&mut [u16]; 3],
    dstride: &[usize; 3],
    dst_row: i32,
    (r0, r1): (i32, i32),
    (c0, c1): (i32, i32),
) {
    let y_damp = f.cdef_damping + 2;
    let uv_damp = y_damp - 1;
    let (re, ce) = (r1.min(f.mi_rows), c1.min(f.mi_cols));
    for r in (r0..re).step_by(2) {
        for c in (c0..ce).step_by(2) {
            let idx = cdef_active_idx(f, m, r, c);
            let o = if cdef_quiet(f, idx) {
                CdefBlk::default()
            } else {
                let (s0, ss0) = (src[0], sstride[0]);
                let slice = &s0[(r * 4) as usize * ss0 + (c * 4) as usize..];
                assert!(slice.len() >= 7 * ss0 + 8);
                // SAFETY: SSE4.1 enabled; slice bounds checked above.
                let (y_dir, var) = unsafe { cdef_direction_sse_16_inner(slice, ss0) };
                cdef_params(f, idx, y_dir, var)
            };
            #[cfg(test)]
            if o.filtered {
                stat(6);
            }
            for p in 0..f.planes() {
                let sub = f.sub(p);
                let (x0, y0, w) = ((c * 4) >> sub, (r * 4) >> sub, 8 >> sub);
                let dy = ((dst_row * 4) >> sub) as usize;
                let (s, ss, ds) = (src[p], sstride[p], dstride[p]);
                let d = &mut *dst[p];
                if !o.filtered {
                    for i in 0..w as usize {
                        let (a, b) = (
                            (y0 as usize + i) * ss + x0 as usize,
                            (y0 as usize - dy + i) * ds + x0 as usize,
                        );
                        d[b..b + w as usize].copy_from_slice(&s[a..a + w as usize]);
                    }
                    continue;
                }
                let (pri, sec, damp, dir) = if p == 0 {
                    (o.y_pri, o.y_sec, y_damp, o.y_dir)
                } else {
                    (o.uv_pri, o.uv_sec, uv_damp, o.uv_dir)
                };
                let (pw, ph) = ((f.mi_cols * 4) >> sub, (f.mi_rows * 4) >> sub);
                // SAFETY: SSE4.1 enabled; interior/border helpers check bounds.
                unsafe {
                    if x0 >= 2 && y0 >= 2 && x0 + w + 2 <= pw && y0 + w + 2 <= ph {
                        let (x0, y0) = (x0 as usize, y0 as usize);
                        if w == 8 {
                            cdef_filter_16::<8>(s, ss, d, ds, dy, x0, y0, pri, sec, damp, dir);
                        } else {
                            cdef_filter_16::<4>(s, ss, d, ds, dy, x0, y0, pri, sec, damp, dir);
                        }
                    } else if w == 8 {
                        cdef_filter_border_16::<8>(s, ss, d, ds, dy, (x0, y0), (pw, ph), pri, sec, damp, dir);
                    } else {
                        cdef_filter_border_16::<4>(s, ss, d, ds, dy, (x0, y0), (pw, ph), pri, sec, damp, dir);
                    }
                }
            }
        }
    }
}
