//! Mixed-radix complex FFT / IFFT (radices 2, 3, 4, 5) for 48 kHz CELT MDCT
//! sizes `N/4 = 480, 240, 120, 60`, matching RFC 6716 `kiss_fft.c`.

#![forbid(unsafe_code)]

use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, Default)]
pub struct Cpx {
    pub r: f32,
    pub i: f32,
}

impl Cpx {
    #[inline]
    pub const fn new(r: f32, i: f32) -> Self {
        Self { r, i }
    }
}

#[inline]
fn c_mul(a: Cpx, b: Cpx) -> Cpx {
    Cpx::new(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r)
}

#[inline]
fn c_mulc(a: Cpx, b: Cpx) -> Cpx {
    Cpx::new(a.r * b.r + a.i * b.i, a.i * b.r - a.r * b.i)
}

#[inline]
fn c_add(a: Cpx, b: Cpx) -> Cpx {
    Cpx::new(a.r + b.r, a.i + b.i)
}

#[inline]
fn c_sub(a: Cpx, b: Cpx) -> Cpx {
    Cpx::new(a.r - b.r, a.i - b.i)
}

pub struct FftPlan {
    pub nfft: usize,
    pub scale: f32,
    pub shift: usize,
    pub factors: Vec<(usize, usize)>,
    pub bitrev: Vec<usize>,
}

pub struct CeltFftTables {
    pub twiddles: [Cpx; 480],
    /// Indexed by `shift = 0..=3` (`nfft = 480, 240, 120, 60`).
    pub plans: [FftPlan; 4],
}

fn compute_bitrev(mut fout: usize, f_offset: usize, fstride: usize, factors: &[(usize, usize)], bitrev: &mut [usize]) {
    let (p, m) = factors[0];
    if m == 1 {
        for j in 0..p {
            bitrev[f_offset + j * fstride] = fout + j;
        }
    } else {
        for j in 0..p {
            compute_bitrev(fout, f_offset + j * fstride, fstride * p, &factors[1..], bitrev);
            fout += m;
        }
    }
}

fn make_plan(nfft: usize, shift: usize, factors: &[(usize, usize)]) -> FftPlan {
    let mut bitrev = vec![0usize; nfft];
    compute_bitrev(0, 0, 1, factors, &mut bitrev);
    FftPlan {
        nfft,
        scale: 1.0 / (nfft as f32),
        shift,
        factors: factors.to_vec(),
        bitrev,
    }
}

static FFT_TABLES: OnceLock<CeltFftTables> = OnceLock::new();

pub fn fft_tables() -> &'static CeltFftTables {
    FFT_TABLES.get_or_init(|| {
        let mut twiddles = [Cpx::new(0.0, 0.0); 480];
        let pi = std::f64::consts::PI;
        for (i, slot) in twiddles.iter_mut().enumerate() {
            let phase = (-2.0 * pi / 480.0) * (i as f64);
            *slot = Cpx::new(phase.cos() as f32, phase.sin() as f32);
        }
        let plans = [
            make_plan(480, 0, &[(4, 120), (4, 30), (2, 15), (3, 5), (5, 1)]),
            make_plan(240, 1, &[(4, 60), (4, 15), (3, 5), (5, 1)]),
            make_plan(120, 2, &[(4, 30), (2, 15), (3, 5), (5, 1)]),
            make_plan(60, 3, &[(4, 15), (3, 5), (5, 1)]),
        ];
        CeltFftTables { twiddles, plans }
    })
}

fn kf_bfly2(fout: &mut [Cpx], fstride: usize, tw: &[Cpx], m: usize, n: usize, mm: usize) {
    for i in 0..n {
        let base = i * mm;
        let mut tw_idx = 0usize;
        for j in 0..m {
            let a = fout[base + j];
            let b = fout[base + m + j];
            let t = c_mul(b, tw[tw_idx]);
            tw_idx += fstride;
            fout[base + m + j] = c_sub(a, t);
            fout[base + j] = c_add(a, t);
        }
    }
}

fn ki_bfly2(fout: &mut [Cpx], fstride: usize, tw: &[Cpx], m: usize, n: usize, mm: usize) {
    for i in 0..n {
        let base = i * mm;
        let mut tw_idx = 0usize;
        for j in 0..m {
            let a = fout[base + j];
            let b = fout[base + m + j];
            let t = c_mulc(b, tw[tw_idx]);
            tw_idx += fstride;
            fout[base + m + j] = c_sub(a, t);
            fout[base + j] = c_add(a, t);
        }
    }
}

fn kf_bfly4(fout: &mut [Cpx], fstride: usize, tw: &[Cpx], m: usize, n: usize, mm: usize) {
    let m2 = 2 * m;
    let m3 = 3 * m;
    for i in 0..n {
        let base = i * mm;
        let mut t1 = 0usize;
        let mut t2 = 0usize;
        let mut t3 = 0usize;
        for j in 0..m {
            let s0 = c_mul(fout[base + m + j], tw[t1]);
            let s1 = c_mul(fout[base + m2 + j], tw[t2]);
            let s2 = c_mul(fout[base + m3 + j], tw[t3]);
            t1 += fstride;
            t2 += 2 * fstride;
            t3 += 3 * fstride;

            let f0 = fout[base + j];
            let s5 = c_sub(f0, s1);
            let f0_plus = c_add(f0, s1);
            let s3 = c_add(s0, s2);
            let s4 = c_sub(s0, s2);

            fout[base + m2 + j] = c_sub(f0_plus, s3);
            fout[base + j] = c_add(f0_plus, s3);
            fout[base + m + j] = Cpx::new(s5.r + s4.i, s5.i - s4.r);
            fout[base + m3 + j] = Cpx::new(s5.r - s4.i, s5.i + s4.r);
        }
    }
}

fn ki_bfly4(fout: &mut [Cpx], fstride: usize, tw: &[Cpx], m: usize, n: usize, mm: usize) {
    let m2 = 2 * m;
    let m3 = 3 * m;
    for i in 0..n {
        let base = i * mm;
        let mut t1 = 0usize;
        let mut t2 = 0usize;
        let mut t3 = 0usize;
        for j in 0..m {
            let s0 = c_mulc(fout[base + m + j], tw[t1]);
            let s1 = c_mulc(fout[base + m2 + j], tw[t2]);
            let s2 = c_mulc(fout[base + m3 + j], tw[t3]);
            t1 += fstride;
            t2 += 2 * fstride;
            t3 += 3 * fstride;

            let f0 = fout[base + j];
            let s5 = c_sub(f0, s1);
            let f0_plus = c_add(f0, s1);
            let s3 = c_add(s0, s2);
            let s4 = c_sub(s0, s2);

            fout[base + m2 + j] = c_sub(f0_plus, s3);
            fout[base + j] = c_add(f0_plus, s3);
            fout[base + m + j] = Cpx::new(s5.r - s4.i, s5.i + s4.r);
            fout[base + m3 + j] = Cpx::new(s5.r + s4.i, s5.i - s4.r);
        }
    }
}

fn kf_bfly3(fout: &mut [Cpx], fstride: usize, tw: &[Cpx], m: usize, n: usize, mm: usize) {
    let m2 = 2 * m;
    let epi3_i = tw[fstride * m].i;
    for i in 0..n {
        let base = i * mm;
        let mut t1 = 0usize;
        let mut t2 = 0usize;
        for j in 0..m {
            let s1 = c_mul(fout[base + m + j], tw[t1]);
            let s2 = c_mul(fout[base + m2 + j], tw[t2]);
            t1 += fstride;
            t2 += 2 * fstride;

            let s3 = c_add(s1, s2);
            let mut s0 = c_sub(s1, s2);
            let f0 = fout[base + j];
            let fm_r = f0.r - 0.5 * s3.r;
            let fm_i = f0.i - 0.5 * s3.i;
            s0.r *= epi3_i;
            s0.i *= epi3_i;

            fout[base + j] = c_add(f0, s3);
            fout[base + m2 + j] = Cpx::new(fm_r + s0.i, fm_i - s0.r);
            fout[base + m + j] = Cpx::new(fm_r - s0.i, fm_i + s0.r);
        }
    }
}

fn ki_bfly3(fout: &mut [Cpx], fstride: usize, tw: &[Cpx], m: usize, n: usize, mm: usize) {
    let m2 = 2 * m;
    let neg_epi3_i = -tw[fstride * m].i;
    for i in 0..n {
        let base = i * mm;
        let mut t1 = 0usize;
        let mut t2 = 0usize;
        for j in 0..m {
            let s1 = c_mulc(fout[base + m + j], tw[t1]);
            let s2 = c_mulc(fout[base + m2 + j], tw[t2]);
            t1 += fstride;
            t2 += 2 * fstride;

            let s3 = c_add(s1, s2);
            let mut s0 = c_sub(s1, s2);
            let f0 = fout[base + j];
            let fm_r = f0.r - 0.5 * s3.r;
            let fm_i = f0.i - 0.5 * s3.i;
            s0.r *= neg_epi3_i;
            s0.i *= neg_epi3_i;

            fout[base + j] = c_add(f0, s3);
            fout[base + m2 + j] = Cpx::new(fm_r + s0.i, fm_i - s0.r);
            fout[base + m + j] = Cpx::new(fm_r - s0.i, fm_i + s0.r);
        }
    }
}

fn kf_bfly5(fout: &mut [Cpx], fstride: usize, tw: &[Cpx], m: usize, n: usize, mm: usize) {
    let ya = tw[fstride * m];
    let yb = tw[fstride * 2 * m];
    for i in 0..n {
        let base = i * mm;
        for u in 0..m {
            let s0 = fout[base + u];
            let s1 = c_mul(fout[base + m + u], tw[u * fstride]);
            let s2 = c_mul(fout[base + 2 * m + u], tw[2 * u * fstride]);
            let s3 = c_mul(fout[base + 3 * m + u], tw[3 * u * fstride]);
            let s4 = c_mul(fout[base + 4 * m + u], tw[4 * u * fstride]);

            let s7 = c_add(s1, s4);
            let s10 = c_sub(s1, s4);
            let s8 = c_add(s2, s3);
            let s9 = c_sub(s2, s3);

            fout[base + u] = Cpx::new(s0.r + s7.r + s8.r, s0.i + s7.i + s8.i);

            let s5 = Cpx::new(s0.r + s7.r * ya.r + s8.r * yb.r, s0.i + s7.i * ya.r + s8.i * yb.r);
            let s6 = Cpx::new(s10.i * ya.i + s9.i * yb.i, -s10.r * ya.i - s9.r * yb.i);
            fout[base + m + u] = c_sub(s5, s6);
            fout[base + 4 * m + u] = c_add(s5, s6);

            let s11 = Cpx::new(s0.r + s7.r * yb.r + s8.r * ya.r, s0.i + s7.i * yb.r + s8.i * ya.r);
            let s12 = Cpx::new(-s10.i * yb.i + s9.i * ya.i, s10.r * yb.i - s9.r * ya.i);
            fout[base + 2 * m + u] = c_add(s11, s12);
            fout[base + 3 * m + u] = c_sub(s11, s12);
        }
    }
}

fn ki_bfly5(fout: &mut [Cpx], fstride: usize, tw: &[Cpx], m: usize, n: usize, mm: usize) {
    let ya = tw[fstride * m];
    let yb = tw[fstride * 2 * m];
    for i in 0..n {
        let base = i * mm;
        for u in 0..m {
            let s0 = fout[base + u];
            let s1 = c_mulc(fout[base + m + u], tw[u * fstride]);
            let s2 = c_mulc(fout[base + 2 * m + u], tw[2 * u * fstride]);
            let s3 = c_mulc(fout[base + 3 * m + u], tw[3 * u * fstride]);
            let s4 = c_mulc(fout[base + 4 * m + u], tw[4 * u * fstride]);

            let s7 = c_add(s1, s4);
            let s10 = c_sub(s1, s4);
            let s8 = c_add(s2, s3);
            let s9 = c_sub(s2, s3);

            fout[base + u] = Cpx::new(s0.r + s7.r + s8.r, s0.i + s7.i + s8.i);

            let s5 = Cpx::new(s0.r + s7.r * ya.r + s8.r * yb.r, s0.i + s7.i * ya.r + s8.i * yb.r);
            let s6 = Cpx::new(-s10.i * ya.i - s9.i * yb.i, s10.r * ya.i + s9.r * yb.i);
            fout[base + m + u] = c_sub(s5, s6);
            fout[base + 4 * m + u] = c_add(s5, s6);

            let s11 = Cpx::new(s0.r + s7.r * yb.r + s8.r * ya.r, s0.i + s7.i * yb.r + s8.i * ya.r);
            let s12 = Cpx::new(s10.i * yb.i - s9.i * ya.i, -s10.r * yb.i + s9.r * ya.i);
            fout[base + 2 * m + u] = c_add(s11, s12);
            fout[base + 3 * m + u] = c_sub(s11, s12);
        }
    }
}

/// Forward complex FFT with `1/N` downscaling (RFC 6716 `opus_fft`).
pub fn opus_fft(shift: usize, fin: &[Cpx], fout: &mut [Cpx]) {
    let tables = fft_tables();
    let plan = &tables.plans[shift];
    let scale = plan.scale;
    for i in 0..plan.nfft {
        let v = fin[i];
        fout[plan.bitrev[i]] = Cpx::new(v.r * scale, v.i * scale);
    }

    let mut fstride = [1usize; 8];
    let l = plan.factors.len();
    for idx in 0..l {
        fstride[idx + 1] = fstride[idx] * plan.factors[idx].0;
    }
    let mut m = plan.factors[l - 1].1;
    for i in (0..l).rev() {
        let m2 = if i != 0 { plan.factors[i - 1].1 } else { 1 };
        let stride = fstride[i] << plan.shift;
        match plan.factors[i].0 {
            2 => kf_bfly2(fout, stride, &tables.twiddles, m, fstride[i], m2),
            4 => kf_bfly4(fout, stride, &tables.twiddles, m, fstride[i], m2),
            3 => kf_bfly3(fout, stride, &tables.twiddles, m, fstride[i], m2),
            5 => kf_bfly5(fout, stride, &tables.twiddles, m, fstride[i], m2),
            _ => unreachable!(),
        }
        m = m2;
    }
}

/// Inverse complex FFT without scaling (RFC 6716 `opus_ifft`).
pub fn opus_ifft(shift: usize, fin: &[Cpx], fout: &mut [Cpx]) {
    let tables = fft_tables();
    let plan = &tables.plans[shift];
    for i in 0..plan.nfft {
        fout[plan.bitrev[i]] = fin[i];
    }

    let mut fstride = [1usize; 8];
    let l = plan.factors.len();
    for idx in 0..l {
        fstride[idx + 1] = fstride[idx] * plan.factors[idx].0;
    }
    let mut m = plan.factors[l - 1].1;
    for i in (0..l).rev() {
        let m2 = if i != 0 { plan.factors[i - 1].1 } else { 1 };
        let stride = fstride[i] << plan.shift;
        match plan.factors[i].0 {
            2 => ki_bfly2(fout, stride, &tables.twiddles, m, fstride[i], m2),
            4 => ki_bfly4(fout, stride, &tables.twiddles, m, fstride[i], m2),
            3 => ki_bfly3(fout, stride, &tables.twiddles, m, fstride[i], m2),
            5 => ki_bfly5(fout, stride, &tables.twiddles, m, fstride[i], m2),
            _ => unreachable!(),
        }
        m = m2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_ifft_roundtrips_all_celt_sizes() {
        for shift in 0..4 {
            let n = 480 >> shift;
            let mut input = vec![Cpx::default(); n];
            let mut freq = vec![Cpx::default(); n];
            let mut back = vec![Cpx::default(); n];
            for (k, slot) in input.iter_mut().enumerate() {
                let x = k as f32;
                *slot = Cpx::new((0.13 * x).sin(), (0.29 * x).cos());
            }
            opus_fft(shift, &input, &mut freq);
            opus_ifft(shift, &freq, &mut back);
            for k in 0..n {
                assert!((back[k].r - input[k].r).abs() < 1e-5, "shift={shift} k={k} r");
                assert!((back[k].i - input[k].i).abs() < 1e-5, "shift={shift} k={k} i");
            }
        }
    }
}
