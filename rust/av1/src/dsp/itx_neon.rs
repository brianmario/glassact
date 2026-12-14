//! NEON inverse transforms: the generic 1-D transforms of itx.rs on 4 lanes of i32 (4 rows, then
//! 4 columns, at once), and DCT_DCT blocks of 8x8 and more on 8 lanes of i16 ([`W`]). Exact while
//! the block is conformant (see itx.rs); `inv_txfm2d` returns false when the scalar reference must
//! redo the block.
use super::itx::*;
use super::{tx_h, tx_w};
use crate::tables::*;
use core::arch::aarch64::*;

#[derive(Clone, Copy)]
pub(crate) struct V(int32x4_t);

/// Out-of-range accumulators: `a16` ORs (v + 2^15) of the 16-bit-checked values (any bit above 15
/// set = outside), `any` ORs (v + 2^(bits-1)) >> bits of the others (non-zero = outside).
pub(crate) struct E {
    a16: int32x4_t,
    any: int32x4_t,
}
impl E {
    #[inline(always)]
    fn new() -> E {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            E {
                a16: vdupq_n_s32(0),
                any: vdupq_n_s32(0),
            }
        }
    }
    #[inline(always)]
    fn bad(&self) -> bool {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            let v = vorrq_s32(vshrq_n_s32::<16>(self.a16), self.any);
            vmaxvq_u32(vreinterpretq_u32_s32(v)) != 0
        }
    }
}

impl Lane for V {
    type Wide = V;
    type Err = E;
    #[inline(always)]
    fn zero() -> V {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe { V(vdupq_n_s32(0)) }
    }
    #[inline(always)]
    fn bfly(a: V, b: V, c: i32, s: i32, r: i32, e: &mut E) -> (V, V) {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            debug_assert!(r == 16 || r == 18);
            let x = vmlsq_n_s32(vmulq_n_s32(a.0, c), b.0, s);
            let y = vmlaq_n_s32(vmulq_n_s32(a.0, s), b.0, c);
            let (xa, yb) = (vrshrq_n_s32::<12>(x), vrshrq_n_s32::<12>(y));
            if r == 16 {
                let k = vdupq_n_s32(1 << 15);
                e.a16 = vorrq_s32(e.a16, vorrq_s32(vaddq_s32(xa, k), vaddq_s32(yb, k)));
            } else {
                let k = vdupq_n_s32(1 << 17);
                e.any = vorrq_s32(
                    e.any,
                    vorrq_s32(vshrq_n_s32::<18>(vaddq_s32(xa, k)), vshrq_n_s32::<18>(vaddq_s32(yb, k))),
                );
            }
            (V(xa), V(yb))
        }
    }
    #[inline(always)]
    fn hadd(x: V, y: V, r: i32, _e: &mut E) -> (V, V) {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            let (lo, hi) = (vdupq_n_s32(-(1 << (r - 1))), vdupq_n_s32((1 << (r - 1)) - 1));
            let s = vminq_s32(vmaxq_s32(vaddq_s32(x.0, y.0), lo), hi);
            let d = vminq_s32(vmaxq_s32(vsubq_s32(x.0, y.0), lo), hi);
            (V(s), V(d))
        }
    }
    #[inline(always)]
    fn neg(x: V) -> V {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe { V(vnegq_s32(x.0)) }
    }
    #[inline(always)]
    fn identity<const N: u32>(x: V) -> V {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            V(match N {
                2 => vrshrq_n_s32::<12>(vmulq_n_s32(x.0, 5793)),
                3 => vshlq_n_s32::<1>(x.0),
                4 => vrshrq_n_s32::<12>(vmulq_n_s32(x.0, 11586)),
                _ => vshlq_n_s32::<2>(x.0),
            })
        }
    }
    #[inline(always)]
    fn wide(x: V) -> V {
        x
    }
    #[inline(always)]
    fn wmul(x: V, c: i32) -> V {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe { V(vmulq_n_s32(x.0, c)) }
    }
    #[inline(always)]
    fn wadd(x: V, y: V) -> V {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe { V(vaddq_s32(x.0, y.0)) }
    }
    #[inline(always)]
    fn wsub(x: V, y: V) -> V {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe { V(vsubq_s32(x.0, y.0)) }
    }
    #[inline(always)]
    fn wchk(x: V, bits: i32, _flag: u32, e: &mut E) {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            let v = vshlq_s32(vaddq_s32(x.0, vdupq_n_s32(1 << (bits - 1))), vdupq_n_s32(-bits));
            e.any = vorrq_s32(e.any, v);
        }
    }
    #[inline(always)]
    fn wround12(x: V) -> V {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe { V(vrshrq_n_s32::<12>(x.0)) }
    }
}

#[inline(always)]
fn transpose4(a: int32x4_t, b: int32x4_t, c: int32x4_t, d: int32x4_t) -> [int32x4_t; 4] {
    // SAFETY: NEON is part of the aarch64 baseline; no memory access.
    unsafe {
        let t0 = vtrn1q_s32(a, b);
        let t1 = vtrn2q_s32(a, b);
        let t2 = vtrn1q_s32(c, d);
        let t3 = vtrn2q_s32(c, d);
        let (t0, t1, t2, t3) = (
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t2),
            vreinterpretq_s64_s32(t3),
        );
        [
            vreinterpretq_s32_s64(vtrn1q_s64(t0, t2)),
            vreinterpretq_s32_s64(vtrn1q_s64(t1, t3)),
            vreinterpretq_s32_s64(vtrn2q_s64(t0, t2)),
            vreinterpretq_s32_s64(vtrn2q_s64(t1, t3)),
        ]
    }
}

#[inline(always)]
fn ld(s: &[i32]) -> int32x4_t {
    let s = &s[..4];
    // SAFETY: s has 4 elements.
    unsafe { vld1q_s32(s.as_ptr()) }
}
#[inline(always)]
fn st(d: &mut [i32], v: int32x4_t) {
    let d = &mut d[..4];
    // SAFETY: d has 4 elements.
    unsafe { vst1q_s32(d.as_mut_ptr(), v) }
}

/// The row pass, 4 rows at a time: `res` (h x w) from `dq` (th x tw), rounded by the row shift and
/// clamped to 16 bits.
#[inline(always)]
fn rows<const N: u32, const M: usize, const R: i32>(
    dq: &[i32],
    tw: usize,
    th: usize,
    h: usize,
    kind: i32,
    rect: bool,
    shift: i32,
    res: &mut [i32],
    e: &mut E,
) {
    // SAFETY: NEON is part of the aarch64 baseline; no memory access.
    unsafe {
        let w = 1usize << N;
        let mut t = [V::zero(); M];
        let sh = vdupq_n_s32(-shift);
        for i0 in (0..h).step_by(4) {
            let out = &mut res[i0 * w..(i0 + 4) * w];
            if i0 >= th {
                out.fill(0);
                continue;
            }
            let inp = &dq[i0 * tw..(i0 + 4) * tw];
            let mut nz = vdupq_n_s32(0);
            for k in (0..tw).step_by(4) {
                let r = [
                    ld(&inp[k..]),
                    ld(&inp[tw + k..]),
                    ld(&inp[2 * tw + k..]),
                    ld(&inp[3 * tw + k..]),
                ];
                nz = vorrq_s32(nz, vorrq_s32(vorrq_s32(r[0], r[1]), vorrq_s32(r[2], r[3])));
                let c = transpose4(r[0], r[1], r[2], r[3]);
                for m in 0..4 {
                    t[k + m] = V(if rect {
                        vrshrq_n_s32::<12>(vmulq_n_s32(c[m], 2896))
                    } else {
                        c[m]
                    });
                }
            }
            if vmaxvq_u32(vreinterpretq_u32_s32(nz)) == 0 {
                out.fill(0);
                continue;
            }
            for v in &mut t[tw..w] {
                *v = V::zero();
            }
            inv_1d_n::<V, N, M>(&mut t, kind, R, e);
            for k in (0..w).step_by(4) {
                let f = |v: V| vmovl_s16(vqmovn_s32(vrshlq_s32(v.0, sh)));
                let c = transpose4(f(t[k]), f(t[k + 1]), f(t[k + 2]), f(t[k + 3]));
                for (m, &v) in c.iter().enumerate() {
                    st(&mut out[m * w + k..], v);
                }
            }
        }
    }
}

/// The column pass, 4 columns at a time, in place.
#[inline(always)]
fn cols<const N: u32, const M: usize>(w: usize, kind: i32, res: &mut [i32], e: &mut E) {
    // SAFETY: NEON is part of the aarch64 baseline; no memory access.
    unsafe {
        let h = 1usize << N;
        let mut t = [V::zero(); M];
        for j0 in (0..w).step_by(4) {
            for i in 0..h {
                t[i] = V(ld(&res[i * w + j0..]));
            }
            inv_1d_n::<V, N, M>(&mut t, kind, 16, e);
            for i in 0..h {
                st(&mut res[i * w + j0..], vrshrq_n_s32::<4>(t[i].0));
            }
        }
    }
}

#[inline(never)]
fn rows_n<const N: u32, const M: usize, const R: i32>(
    dq: &[i32],
    tw: usize,
    th: usize,
    h: usize,
    kind: i32,
    rect: bool,
    shift: i32,
    res: &mut [i32],
    e: &mut E,
) {
    match kind {
        K_DCT => rows::<N, M, R>(dq, tw, th, h, K_DCT, rect, shift, res, e),
        K_ADST => rows::<N, M, R>(dq, tw, th, h, K_ADST, rect, shift, res, e),
        _ => rows::<N, M, R>(dq, tw, th, h, K_IDT, rect, shift, res, e),
    }
}
#[inline(never)]
fn cols_n<const N: u32, const M: usize>(w: usize, kind: i32, res: &mut [i32], e: &mut E) {
    match kind {
        K_DCT => cols::<N, M>(w, K_DCT, res, e),
        K_ADST => cols::<N, M>(w, K_ADST, res, e),
        _ => cols::<N, M>(w, K_IDT, res, e),
    }
}

/// 8 lanes of i16, for the DCTs of 8 points and more: every DCT value fits 16 bits until the first
/// range violation (the butterflies' results are checked to 16 bits, the H steps clamp to them, and
/// the inputs are within them), so 16-bit lanes are exact. H's clamped sum and difference are the
/// saturating ones; B's products are widened, and its results narrowed with saturation: a result
/// on a 16-bit limit may have been clamped, so [`E16`] records any (rarely a real one), and the
/// scalar reference redoes the block.
#[derive(Clone, Copy)]
pub(crate) struct W(int16x8_t);

/// The largest and smallest results of the butterflies.
pub(crate) struct E16 {
    max: int16x8_t,
    min: int16x8_t,
}
impl E16 {
    #[inline(always)]
    fn new() -> E16 {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            E16 {
                max: vdupq_n_s16(0),
                min: vdupq_n_s16(0),
            }
        }
    }
    #[inline(always)]
    fn bad(&self) -> bool {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe { vmaxvq_s16(self.max) == i16::MAX || vminvq_s16(self.min) == i16::MIN }
    }
}

impl Lane for W {
    type Wide = W;
    type Err = E16;
    #[inline(always)]
    fn zero() -> W {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe { W(vdupq_n_s16(0)) }
    }
    #[inline(always)]
    fn bfly(a: W, b: W, c: i32, s: i32, r: i32, e: &mut E16) -> (W, W) {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            debug_assert!(r == 16);
            // (|c|, |s| <= 4096)
            let (c, s) = (c as i16, s as i16);
            let (al, bl) = (vget_low_s16(a.0), vget_low_s16(b.0));
            let xl = vmlsl_n_s16(vmull_n_s16(al, c), bl, s);
            let xh = vmlsl_high_n_s16(vmull_high_n_s16(a.0, c), b.0, s);
            let yl = vmlal_n_s16(vmull_n_s16(al, s), bl, c);
            let yh = vmlal_high_n_s16(vmull_high_n_s16(a.0, s), b.0, c);
            let x = vqrshrn_high_n_s32::<12>(vqrshrn_n_s32::<12>(xl), xh);
            let y = vqrshrn_high_n_s32::<12>(vqrshrn_n_s32::<12>(yl), yh);
            e.max = vmaxq_s16(e.max, vmaxq_s16(x, y));
            e.min = vminq_s16(e.min, vminq_s16(x, y));
            (W(x), W(y))
        }
    }
    #[inline(always)]
    fn hadd(x: W, y: W, r: i32, _e: &mut E16) -> (W, W) {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            debug_assert!(r == 16);
            (W(vqaddq_s16(x.0, y.0)), W(vqsubq_s16(x.0, y.0)))
        }
    }
    // (the DCT uses only B and H)
    fn neg(_: W) -> W {
        unreachable!()
    }
    fn identity<const N: u32>(_: W) -> W {
        unreachable!()
    }
    fn wide(_: W) -> W {
        unreachable!()
    }
    fn wmul(_: W, _: i32) -> W {
        unreachable!()
    }
    fn wadd(_: W, _: W) -> W {
        unreachable!()
    }
    fn wsub(_: W, _: W) -> W {
        unreachable!()
    }
    fn wchk(_: W, _: i32, _: u32, _: &mut E16) {
        unreachable!()
    }
    fn wround12(_: W) -> W {
        unreachable!()
    }
}

/// 8 lanes of `i16` for the 10-bit DCT row pass (`row_r = 18`): exact while every butterfly and
/// every `hadd` sum/difference stays strictly inside `(-32768, 32767)`. Unlike 8-bit `W`, `hadd`
/// saturation at 16 bits would differ from 18-bit clamping, so `W10::hadd` also records `min`/`max`
/// into `E16`; any hit on `i16::MIN` / `i16::MAX` falls back to the 32-bit NEON 18-bit path.
#[derive(Clone, Copy)]
pub(crate) struct W10(int16x8_t);

impl Lane for W10 {
    type Wide = W10;
    type Err = E16;
    #[inline(always)]
    fn zero() -> W10 {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe { W10(vdupq_n_s16(0)) }
    }
    #[inline(always)]
    fn bfly(a: W10, b: W10, c: i32, s: i32, r: i32, e: &mut E16) -> (W10, W10) {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            debug_assert!(r == 18);
            let (c, s) = (c as i16, s as i16);
            let (al, bl) = (vget_low_s16(a.0), vget_low_s16(b.0));
            let xl = vmlsl_n_s16(vmull_n_s16(al, c), bl, s);
            let xh = vmlsl_high_n_s16(vmull_high_n_s16(a.0, c), b.0, s);
            let yl = vmlal_n_s16(vmull_n_s16(al, s), bl, c);
            let yh = vmlal_high_n_s16(vmull_high_n_s16(a.0, s), b.0, c);
            let x = vqrshrn_high_n_s32::<12>(vqrshrn_n_s32::<12>(xl), xh);
            let y = vqrshrn_high_n_s32::<12>(vqrshrn_n_s32::<12>(yl), yh);
            e.max = vmaxq_s16(e.max, vmaxq_s16(x, y));
            e.min = vminq_s16(e.min, vminq_s16(x, y));
            (W10(x), W10(y))
        }
    }
    #[inline(always)]
    fn hadd(x: W10, y: W10, r: i32, e: &mut E16) -> (W10, W10) {
        // SAFETY: NEON is part of the aarch64 baseline; no memory access.
        unsafe {
            debug_assert!(r == 18);
            let s = vqaddq_s16(x.0, y.0);
            let d = vqsubq_s16(x.0, y.0);
            e.max = vmaxq_s16(e.max, vmaxq_s16(s, d));
            e.min = vminq_s16(e.min, vminq_s16(s, d));
            (W10(s), W10(d))
        }
    }
    fn neg(_: W10) -> W10 {
        unreachable!()
    }
    fn identity<const N: u32>(_: W10) -> W10 {
        unreachable!()
    }
    fn wide(_: W10) -> W10 {
        unreachable!()
    }
    fn wmul(_: W10, _: i32) -> W10 {
        unreachable!()
    }
    fn wadd(_: W10, _: W10) -> W10 {
        unreachable!()
    }
    fn wsub(_: W10, _: W10) -> W10 {
        unreachable!()
    }
    fn wchk(_: W10, _: i32, _: u32, _: &mut E16) {
        unreachable!()
    }
    fn wround12(_: W10) -> W10 {
        unreachable!()
    }
}

trait Lane16: Lane<Err = E16> {
    fn from_s16(v: int16x8_t) -> Self;
    fn into_s16(self) -> int16x8_t;
}
impl Lane16 for W {
    #[inline(always)]
    fn from_s16(v: int16x8_t) -> Self {
        W(v)
    }
    #[inline(always)]
    fn into_s16(self) -> int16x8_t {
        self.0
    }
}
impl Lane16 for W10 {
    #[inline(always)]
    fn from_s16(v: int16x8_t) -> Self {
        W10(v)
    }
    #[inline(always)]
    fn into_s16(self) -> int16x8_t {
        self.0
    }
}

#[inline(always)]
fn transpose8(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
    // SAFETY: NEON is part of the aarch64 baseline; no memory access.
    unsafe {
        let a: [int16x8_t; 8] = core::array::from_fn(|i| {
            let (x, y) = (r[i & !1], r[i | 1]);
            if i & 1 == 0 { vtrn1q_s16(x, y) } else { vtrn2q_s16(x, y) }
        });
        let b: [int32x4_t; 8] = core::array::from_fn(|i| {
            let (x, y) = (
                vreinterpretq_s32_s16(a[(i & !3) + (i & 1)]),
                vreinterpretq_s32_s16(a[(i & !3) + (i & 1) + 2]),
            );
            if i & 2 == 0 { vtrn1q_s32(x, y) } else { vtrn2q_s32(x, y) }
        });
        core::array::from_fn(|i| {
            let (x, y) = (vreinterpretq_s64_s32(b[i & 3]), vreinterpretq_s64_s32(b[(i & 3) + 4]));
            vreinterpretq_s16_s64(if i & 4 == 0 { vtrn1q_s64(x, y) } else { vtrn2q_s64(x, y) })
        })
    }
}

/// The DCT row pass on 8 rows at a time, into `buf` (h x w, i16).
#[inline(always)]
fn rows16<L: Lane16, const N: u32, const M: usize, const R: i32>(
    dq: &[i32],
    tw: usize,
    th: usize,
    h: usize,
    rect: bool,
    shift: i32,
    buf: &mut [i16],
    e: &mut E16,
) {
    // SAFETY: NEON is part of the aarch64 baseline; the loads and stores go through bounds-checked
    // slices of 8 elements.
    unsafe {
        let w = 1usize << N;
        let mut t = [L::zero(); M];
        let sh = vdupq_n_s16(-shift as i16);
        for i0 in (0..h).step_by(8) {
            let out = &mut buf[i0 * w..(i0 + 8) * w];
            if i0 >= th {
                out.fill(0);
                continue;
            }
            let inp = &dq[i0 * tw..(i0 + 8) * tw];
            let mut nz = vdupq_n_s16(0);
            for k in (0..tw).step_by(8) {
                // (the inputs are within 16 bits)
                let r: [int16x8_t; 8] = core::array::from_fn(|m| {
                    let s = &inp[m * tw + k..m * tw + k + 8];
                    vcombine_s16(
                        vmovn_s32(vld1q_s32(s.as_ptr())),
                        vmovn_s32(vld1q_s32(s.as_ptr().add(4))),
                    )
                });
                for v in r {
                    nz = vorrq_s16(nz, v);
                }
                let c = transpose8(r);
                for m in 0..8 {
                    // Round2(v * 2896, 12) is vqrdmulh's (2 * v * 23168 + 2^15) >> 16
                    t[k + m] = L::from_s16(if rect { vqrdmulhq_n_s16(c[m], 2896 * 8) } else { c[m] });
                }
            }
            if vmaxvq_u16(vreinterpretq_u16_s16(nz)) == 0 {
                out.fill(0);
                continue;
            }
            for v in &mut t[tw..w] {
                *v = L::zero();
            }
            idct::<L, N, M>(&mut t, R, e);
            for k in (0..w).step_by(8) {
                // (for 8-bit W, outputs are clamped to 16 bits; for 10-bit W10, if !e.bad() every
                // output is strictly within (-32768, 32767) and shift >= 1 for log2w,log2h >= 3)
                let c = transpose8(core::array::from_fn(|m| vrshlq_s16(t[k + m].into_s16(), sh)));
                for (m, &v) in c.iter().enumerate() {
                    let d = &mut out[m * w + k..m * w + k + 8];
                    vst1q_s16(d.as_mut_ptr(), v);
                }
            }
        }
    }
}

/// The DCT column pass on 8 columns at a time: `res` (h x w, i32) from `buf`.
#[inline(always)]
fn cols16<const N: u32, const M: usize>(w: usize, buf: &[i16], res: &mut [i32], e: &mut E16) {
    // SAFETY: NEON is part of the aarch64 baseline; the loads and stores go through bounds-checked
    // slices of 8 elements.
    unsafe {
        let h = 1usize << N;
        let mut t = [W::zero(); M];
        for j0 in (0..w).step_by(8) {
            for i in 0..h {
                let s = &buf[i * w + j0..i * w + j0 + 8];
                t[i] = W(vld1q_s16(s.as_ptr()));
            }
            idct::<W, N, M>(&mut t, 16, e);
            for i in 0..h {
                let v = vrshrq_n_s16::<4>(t[i].0);
                let d = &mut res[i * w + j0..i * w + j0 + 8];
                vst1q_s32(d.as_mut_ptr(), vmovl_s16(vget_low_s16(v)));
                vst1q_s32(d.as_mut_ptr().add(4), vmovl_high_s16(v));
            }
        }
    }
}

#[inline(never)]
fn rows16_n<const N: u32, const M: usize>(
    dq: &[i32],
    tw: usize,
    th: usize,
    h: usize,
    rect: bool,
    shift: i32,
    buf: &mut [i16],
    e: &mut E16,
) {
    rows16::<W, N, M, 16>(dq, tw, th, h, rect, shift, buf, e)
}
#[inline(never)]
fn rows16_10_n<const N: u32, const M: usize>(
    dq: &[i32],
    tw: usize,
    th: usize,
    h: usize,
    rect: bool,
    shift: i32,
    buf: &mut [i16],
    e: &mut E16,
) {
    rows16::<W10, N, M, 18>(dq, tw, th, h, rect, shift, buf, e)
}
#[inline(never)]
fn cols16_n<const N: u32, const M: usize>(w: usize, buf: &[i16], res: &mut [i32], e: &mut E16) {
    cols16::<N, M>(w, buf, res, e)
}

/// The DCT_DCT blocks of 8x8 and more on 16-bit lanes ([`W`]). False as [`inv_txfm2d`].
fn inv_txfm2d_dct16(dq: &[i32], log2w: u32, log2h: u32, shift: i32, res: &mut [i32]) -> bool {
    // (the intermediate on the stack, as large as the block needs: zeroing 8 KB for an 8x8 costs
    // more than its transform)
    match log2w + log2h {
        ..=8 => dct16_in::<256, false>(dq, log2w, log2h, shift, res),
        9 | 10 => dct16_in::<1024, false>(dq, log2w, log2h, shift, res),
        _ => dct16_in::<4096, false>(dq, log2w, log2h, shift, res),
    }
}

/// 10-bit DCT_DCT blocks of 8x8 and more on 16-bit lanes (`W10` rows with `hadd` saturation check,
/// then `W` cols since `col_r = 16`). Returns `false` if any 16-bit bound is touched so the caller
/// falls back to the 32-bit NEON 18-bit path.
fn inv_txfm2d_dct16_10(dq: &[i32], log2w: u32, log2h: u32, shift: i32, res: &mut [i32]) -> bool {
    match log2w + log2h {
        ..=8 => dct16_in::<256, true>(dq, log2w, log2h, shift, res),
        9 | 10 => dct16_in::<1024, true>(dq, log2w, log2h, shift, res),
        _ => dct16_in::<4096, true>(dq, log2w, log2h, shift, res),
    }
}

#[inline(always)]
fn dct16_in<const B: usize, const TEN_BIT: bool>(
    dq: &[i32],
    log2w: u32,
    log2h: u32,
    shift: i32,
    res: &mut [i32],
) -> bool {
    let (w, h) = (1usize << log2w, 1usize << log2h);
    let (tw, th) = (w.min(32), h.min(32));
    let rect = log2w.abs_diff(log2h) == 1;
    let mut buf = [0i16; B];
    let buf = &mut buf[..w * h];
    let mut e = E16::new();
    if TEN_BIT {
        match log2w {
            3 => rows16_10_n::<3, 8>(dq, tw, th, h, rect, shift, buf, &mut e),
            4 => rows16_10_n::<4, 16>(dq, tw, th, h, rect, shift, buf, &mut e),
            5 => rows16_10_n::<5, 32>(dq, tw, th, h, rect, shift, buf, &mut e),
            _ => rows16_10_n::<6, 64>(dq, tw, th, h, rect, shift, buf, &mut e),
        }
        if e.bad() {
            return false;
        }
        e = E16::new();
    } else {
        match log2w {
            3 => rows16_n::<3, 8>(dq, tw, th, h, rect, shift, buf, &mut e),
            4 => rows16_n::<4, 16>(dq, tw, th, h, rect, shift, buf, &mut e),
            5 => rows16_n::<5, 32>(dq, tw, th, h, rect, shift, buf, &mut e),
            _ => rows16_n::<6, 64>(dq, tw, th, h, rect, shift, buf, &mut e),
        }
    }
    match log2h {
        3 => cols16_n::<3, 8>(w, buf, res, &mut e),
        4 => cols16_n::<4, 16>(w, buf, res, &mut e),
        5 => cols16_n::<5, 32>(w, buf, res, &mut e),
        _ => cols16_n::<6, 64>(w, buf, res, &mut e),
    }
    !e.bad()
}

/// [`super::inv_txfm2d`] in NEON. False when the block is not conformant (or its input is outside
/// 16 bits): `res` is then garbage and the scalar reference must redo it.
pub(super) fn inv_txfm2d(dq: &[i32], tx_sz: i32, tx_type: i32, res: &mut [i32]) -> bool {
    // SAFETY: NEON is part of the aarch64 baseline; no memory access.
    unsafe {
        let log2w = Tx_Width_Log2[tx_sz as usize] as u32;
        let log2h = Tx_Height_Log2[tx_sz as usize] as u32;
        let (w, h) = (1usize << log2w, 1usize << log2h);
        let (tw, th) = (w.min(32), h.min(32));
        let dq = &dq[..tw * th];
        let res = &mut res[..w * h];
        // inputs within 16 bits (every dequantized coefficient is)
        let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
        for c in dq.as_chunks::<4>().0 {
            let v = ld(c);
            lo = vminq_s32(lo, v);
            hi = vmaxq_s32(hi, v);
        }
        if vminvq_s32(lo) < -(1 << 15) || vmaxvq_s32(hi) > (1 << 15) - 1 {
            return false;
        }
        let rect = log2w.abs_diff(log2h) == 1;
        let shift = Transform_Row_Shift[tx_sz as usize] as i32;
        let (rk, ck) = (row_kind(tx_type), col_kind(tx_type));
        if rk == K_DCT && ck == K_DCT && log2w >= 3 && log2h >= 3 {
            return inv_txfm2d_dct16(dq, log2w, log2h, shift, res);
        }
        let mut e = E::new();
        match log2w {
            2 => rows_n::<2, 4, 16>(dq, tw, th, h, rk, rect, shift, res, &mut e),
            3 => rows_n::<3, 8, 16>(dq, tw, th, h, rk, rect, shift, res, &mut e),
            4 => rows_n::<4, 16, 16>(dq, tw, th, h, rk, rect, shift, res, &mut e),
            5 => rows_n::<5, 32, 16>(dq, tw, th, h, rk, rect, shift, res, &mut e),
            _ => rows_n::<6, 64, 16>(dq, tw, th, h, rk, rect, shift, res, &mut e),
        }
        match log2h {
            2 => cols_n::<2, 4>(w, ck, res, &mut e),
            3 => cols_n::<3, 8>(w, ck, res, &mut e),
            4 => cols_n::<4, 16>(w, ck, res, &mut e),
            5 => cols_n::<5, 32>(w, ck, res, &mut e),
            _ => cols_n::<6, 64>(w, ck, res, &mut e),
        }
        !e.bad()
    }
}

/// 10-bit [`super::inv_txfm2d_bd`] in NEON (`row_r = 18`, `col_r = 16`). Falls back to scalar on
/// 4-point ADST row passes (where 18-bit inputs can exceed `i32` before `wchk`) or range violations.
pub(super) fn inv_txfm2d_10(dq: &[i32], tx_sz: i32, tx_type: i32, res: &mut [i32]) -> bool {
    // SAFETY: NEON is part of the aarch64 baseline; no memory access.
    unsafe {
        let log2w = Tx_Width_Log2[tx_sz as usize] as u32;
        let log2h = Tx_Height_Log2[tx_sz as usize] as u32;
        let (rk, ck) = (row_kind(tx_type), col_kind(tx_type));
        if rk == K_ADST && log2w == 2 {
            return false;
        }
        let (w, h) = (1usize << log2w, 1usize << log2h);
        let (tw, th) = (w.min(32), h.min(32));
        let dq = &dq[..tw * th];
        let res = &mut res[..w * h];
        let (mut lo, mut hi) = (vdupq_n_s32(0), vdupq_n_s32(0));
        for c in dq.as_chunks::<4>().0 {
            let v = ld(c);
            lo = vminq_s32(lo, v);
            hi = vmaxq_s32(hi, v);
        }
        let (vlo, vhi) = (vminvq_s32(lo), vmaxvq_s32(hi));
        if vlo < -(1 << 17) || vhi > (1 << 17) - 1 {
            return false;
        }
        let rect = log2w.abs_diff(log2h) == 1;
        let shift = Transform_Row_Shift[tx_sz as usize] as i32;
        if rk == K_DCT
            && ck == K_DCT
            && log2w >= 3
            && log2h >= 3
            && vlo >= -(1 << 15)
            && vhi < (1 << 15)
            && inv_txfm2d_dct16_10(dq, log2w, log2h, shift, res)
        {
            return true;
        }
        let mut e = E::new();
        match log2w {
            2 => rows_n::<2, 4, 18>(dq, tw, th, h, rk, rect, shift, res, &mut e),
            3 => rows_n::<3, 8, 18>(dq, tw, th, h, rk, rect, shift, res, &mut e),
            4 => rows_n::<4, 16, 18>(dq, tw, th, h, rk, rect, shift, res, &mut e),
            5 => rows_n::<5, 32, 18>(dq, tw, th, h, rk, rect, shift, res, &mut e),
            _ => rows_n::<6, 64, 18>(dq, tw, th, h, rk, rect, shift, res, &mut e),
        }
        match log2h {
            2 => cols_n::<2, 4>(w, ck, res, &mut e),
            3 => cols_n::<3, 8>(w, ck, res, &mut e),
            4 => cols_n::<4, 16>(w, ck, res, &mut e),
            5 => cols_n::<5, 32>(w, ck, res, &mut e),
            _ => cols_n::<6, 64>(w, ck, res, &mut e),
        }
        !e.bad()
    }
}

#[inline(always)]
unsafe fn rev4_s32(v: int32x4_t) -> int32x4_t {
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        let t = vrev64q_s32(v);
        vextq_s32::<2>(t, t)
    }
}

/// NEON 8-bit reconstruction add (`add_residual_sample::<u8>`).
pub(super) fn add_residual_u8(dst: &mut [u8], stride: usize, res: &[i32], tx_sz: i32, tx_type: i32) {
    let (w, h) = (tx_w(tx_sz) as usize, tx_h(tx_sz) as usize);
    let (fud, flr) = (flip_ud(tx_type), flip_lr(tx_type));
    assert!(h > 0 && w >= 4 && dst.len() >= (h - 1) * stride + w && res.len() >= h * w);
    // SAFETY: NEON is baseline on aarch64; bounds checked once above.
    unsafe {
        let dbase = dst.as_mut_ptr();
        let rbase = res.as_ptr();
        if w == 4 {
            for i in 0..h {
                let yy = if fud { h - i - 1 } else { i };
                let dp = dbase.add(yy * stride);
                let rp = rbase.add(i * 4);
                let p4 = u32::from_le((dp as *const u32).read_unaligned()) as u64;
                let p = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(vcreate_u8(p4)))));
                let mut r = vld1q_s32(rp);
                if flr {
                    r = rev4_s32(r);
                }
                let s = vaddq_s32(p, r);
                let u = vqmovn_u16(vcombine_u16(vqmovun_s32(s), vdup_n_u16(0)));
                (dp as *mut u32).write_unaligned(vget_lane_u32::<0>(vreinterpret_u32_u8(u)).to_le());
            }
            return;
        }
        if !flr {
            for i in 0..h {
                let yy = if fud { h - i - 1 } else { i };
                let dp = dbase.add(yy * stride);
                let rp = rbase.add(i * w);
                for j in (0..w).step_by(8) {
                    let p16 = vmovl_u8(vld1_u8(dp.add(j)));
                    let plo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(p16)));
                    let phi = vreinterpretq_s32_u32(vmovl_high_u16(p16));
                    let slo = vaddq_s32(plo, vld1q_s32(rp.add(j)));
                    let shi = vaddq_s32(phi, vld1q_s32(rp.add(j + 4)));
                    let u = vqmovn_u16(vcombine_u16(vqmovun_s32(slo), vqmovun_s32(shi)));
                    vst1_u8(dp.add(j), u);
                }
            }
        } else {
            for i in 0..h {
                let yy = if fud { h - i - 1 } else { i };
                let dp = dbase.add(yy * stride);
                let rp = rbase.add(i * w);
                for j in (0..w).step_by(8) {
                    let p16 = vmovl_u8(vld1_u8(dp.add(j)));
                    let plo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(p16)));
                    let phi = vreinterpretq_s32_u32(vmovl_high_u16(p16));
                    let rlo = rev4_s32(vld1q_s32(rp.add(w - j - 4)));
                    let rhi = rev4_s32(vld1q_s32(rp.add(w - j - 8)));
                    let slo = vaddq_s32(plo, rlo);
                    let shi = vaddq_s32(phi, rhi);
                    let u = vqmovn_u16(vcombine_u16(vqmovun_s32(slo), vqmovun_s32(shi)));
                    vst1_u8(dp.add(j), u);
                }
            }
        }
    }
}

/// NEON 10-bit reconstruction add (`add_residual_sample::<u16>`, clamped to `0..=1023`).
pub(super) fn add_residual_u16(dst: &mut [u16], stride: usize, res: &[i32], tx_sz: i32, tx_type: i32) {
    let (w, h) = (tx_w(tx_sz) as usize, tx_h(tx_sz) as usize);
    let (fud, flr) = (flip_ud(tx_type), flip_lr(tx_type));
    assert!(h > 0 && w >= 4 && dst.len() >= (h - 1) * stride + w && res.len() >= h * w);
    // SAFETY: NEON is baseline on aarch64; bounds checked once above.
    unsafe {
        let dbase = dst.as_mut_ptr();
        let rbase = res.as_ptr();
        if w == 4 {
            let max10 = vdup_n_u16(1023);
            for i in 0..h {
                let yy = if fud { h - i - 1 } else { i };
                let dp = dbase.add(yy * stride);
                let rp = rbase.add(i * 4);
                let p = vreinterpretq_s32_u32(vmovl_u16(vld1_u16(dp)));
                let mut r = vld1q_s32(rp);
                if flr {
                    r = rev4_s32(r);
                }
                let s = vaddq_s32(p, r);
                vst1_u16(dp, vmin_u16(vqmovun_s32(s), max10));
            }
            return;
        }
        let max10 = vdupq_n_u16(1023);
        if !flr {
            for i in 0..h {
                let yy = if fud { h - i - 1 } else { i };
                let dp = dbase.add(yy * stride);
                let rp = rbase.add(i * w);
                for j in (0..w).step_by(8) {
                    let p = vld1q_u16(dp.add(j));
                    let plo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(p)));
                    let phi = vreinterpretq_s32_u32(vmovl_high_u16(p));
                    let slo = vaddq_s32(plo, vld1q_s32(rp.add(j)));
                    let shi = vaddq_s32(phi, vld1q_s32(rp.add(j + 4)));
                    let u = vminq_u16(vcombine_u16(vqmovun_s32(slo), vqmovun_s32(shi)), max10);
                    vst1q_u16(dp.add(j), u);
                }
            }
        } else {
            for i in 0..h {
                let yy = if fud { h - i - 1 } else { i };
                let dp = dbase.add(yy * stride);
                let rp = rbase.add(i * w);
                for j in (0..w).step_by(8) {
                    let p = vld1q_u16(dp.add(j));
                    let plo = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(p)));
                    let phi = vreinterpretq_s32_u32(vmovl_high_u16(p));
                    let rlo = rev4_s32(vld1q_s32(rp.add(w - j - 4)));
                    let rhi = rev4_s32(vld1q_s32(rp.add(w - j - 8)));
                    let slo = vaddq_s32(plo, rlo);
                    let shi = vaddq_s32(phi, rhi);
                    let u = vminq_u16(vcombine_u16(vqmovun_s32(slo), vqmovun_s32(shi)), max10);
                    vst1q_u16(dp.add(j), u);
                }
            }
        }
    }
}
