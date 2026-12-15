//! Mixed-radix complex FFT / IFFT (radices 2, 3, 4, 5) for 48 kHz CELT MDCT
//! sizes `N/4 = 480, 240, 120, 60`, matching RFC 6716 `kiss_fft.c`.

#![forbid(unsafe_code)]

use std::sync::OnceLock;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Cpx {
    pub r: f32,
    pub i: f32,
}

impl Cpx {
    #[inline(always)]
    pub const fn new(r: f32, i: f32) -> Self {
        Self { r, i }
    }
}

pub struct Bfly4Twiddles<const M: usize> {
    pub t1: [Cpx; M],
    pub t2: [Cpx; M],
    pub t3: [Cpx; M],
}

fn make_bfly4_twiddles<const M: usize>(tw: &[Cpx; 480], fstride: usize) -> Bfly4Twiddles<M> {
    let mut t1 = [Cpx::new(0.0, 0.0); M];
    let mut t2 = [Cpx::new(0.0, 0.0); M];
    let mut t3 = [Cpx::new(0.0, 0.0); M];
    for j in 0..M {
        t1[j] = tw[j * fstride];
        t2[j] = tw[j * 2 * fstride];
        t3[j] = tw[j * 3 * fstride];
    }
    Bfly4Twiddles { t1, t2, t3 }
}

pub struct FftPlan {
    pub nfft: usize,
    pub scale: f32,
    pub shift: usize,
    pub bitrev: [u16; 480],
}

pub struct CeltFftTables {
    pub twiddles: [Cpx; 480],
    pub bfly3_tw1: [Cpx; 5],
    pub bfly3_tw2: [Cpx; 5],
    pub bfly4_15: Bfly4Twiddles<15>,
    pub bfly4_30: Bfly4Twiddles<30>,
    pub bfly4_60: Bfly4Twiddles<60>,
    pub bfly4_120: Bfly4Twiddles<120>,
    /// Indexed by `shift = 0..=3` (`nfft = 480, 240, 120, 60`).
    pub plans: [FftPlan; 4],
}

fn compute_bitrev(mut fout: usize, f_offset: usize, fstride: usize, factors: &[(usize, usize)], bitrev: &mut [u16]) {
    let (p, m) = factors[0];
    if m == 1 {
        for j in 0..p {
            bitrev[f_offset + j * fstride] = (fout + j) as u16;
        }
    } else {
        for j in 0..p {
            compute_bitrev(fout, f_offset + j * fstride, fstride * p, &factors[1..], bitrev);
            fout += m;
        }
    }
}

fn make_plan(nfft: usize, shift: usize, factors: &[(usize, usize)]) -> FftPlan {
    let mut bitrev = [0u16; 480];
    compute_bitrev(0, 0, 1, factors, &mut bitrev[..nfft]);
    FftPlan {
        nfft,
        scale: 1.0 / (nfft as f32),
        shift,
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
        let bfly3_tw1 = [twiddles[0], twiddles[32], twiddles[64], twiddles[96], twiddles[128]];
        let bfly3_tw2 = [twiddles[0], twiddles[64], twiddles[128], twiddles[192], twiddles[256]];
        let bfly4_15 = make_bfly4_twiddles::<15>(&twiddles, 8);
        let bfly4_30 = make_bfly4_twiddles::<30>(&twiddles, 4);
        let bfly4_60 = make_bfly4_twiddles::<60>(&twiddles, 2);
        let bfly4_120 = make_bfly4_twiddles::<120>(&twiddles, 1);
        let plans = [
            make_plan(480, 0, &[(4, 120), (4, 30), (2, 15), (3, 5), (5, 1)]),
            make_plan(240, 1, &[(4, 60), (4, 15), (3, 5), (5, 1)]),
            make_plan(120, 2, &[(4, 30), (2, 15), (3, 5), (5, 1)]),
            make_plan(60, 3, &[(4, 15), (3, 5), (5, 1)]),
        ];
        CeltFftTables {
            twiddles,
            bfly3_tw1,
            bfly3_tw2,
            bfly4_15,
            bfly4_30,
            bfly4_60,
            bfly4_120,
            plans,
        }
    })
}

/// Runs forward butterfly stages in place on already bit-reversed (and `1/N`-scaled) `fout`.
#[inline]
pub fn opus_fft_in_place(shift: usize, fout: &mut [Cpx], tables: &CeltFftTables) {
    let ya = tables.twiddles[96];
    let yb = tables.twiddles[192];
    let epi3_i = tables.twiddles[160].i;
    match shift {
        0 => {
            // N = 480: 5 -> 3 -> 2 -> 4 -> 4
            crate::simd::fft_bfly5_m1::<false>(fout, ya, yb, 96);
            crate::simd::fft_bfly3_m5::<false>(fout, &tables.bfly3_tw1, &tables.bfly3_tw2, epi3_i, 32);
            crate::simd::fft_bfly2::<false>(fout, &tables.bfly4_15.t2, 15, 16);
            crate::simd::fft_bfly4::<false>(
                fout,
                &tables.bfly4_30.t1,
                &tables.bfly4_30.t2,
                &tables.bfly4_30.t3,
                30,
                4,
            );
            crate::simd::fft_bfly4::<false>(
                fout,
                &tables.bfly4_120.t1,
                &tables.bfly4_120.t2,
                &tables.bfly4_120.t3,
                120,
                1,
            );
        }
        1 => {
            // N = 240: 5 -> 3 -> 4 -> 4
            crate::simd::fft_bfly5_m1::<false>(fout, ya, yb, 48);
            crate::simd::fft_bfly3_m5::<false>(fout, &tables.bfly3_tw1, &tables.bfly3_tw2, epi3_i, 16);
            crate::simd::fft_bfly4::<false>(
                fout,
                &tables.bfly4_15.t1,
                &tables.bfly4_15.t2,
                &tables.bfly4_15.t3,
                15,
                4,
            );
            crate::simd::fft_bfly4::<false>(
                fout,
                &tables.bfly4_60.t1,
                &tables.bfly4_60.t2,
                &tables.bfly4_60.t3,
                60,
                1,
            );
        }
        2 => {
            // N = 120: 5 -> 3 -> 2 -> 4
            crate::simd::fft_bfly5_m1::<false>(fout, ya, yb, 24);
            crate::simd::fft_bfly3_m5::<false>(fout, &tables.bfly3_tw1, &tables.bfly3_tw2, epi3_i, 8);
            crate::simd::fft_bfly2::<false>(fout, &tables.bfly4_15.t2, 15, 4);
            crate::simd::fft_bfly4::<false>(
                fout,
                &tables.bfly4_30.t1,
                &tables.bfly4_30.t2,
                &tables.bfly4_30.t3,
                30,
                1,
            );
        }
        _ => {
            // N = 60: 5 -> 3 -> 4
            crate::simd::fft_bfly5_m1::<false>(fout, ya, yb, 12);
            crate::simd::fft_bfly3_m5::<false>(fout, &tables.bfly3_tw1, &tables.bfly3_tw2, epi3_i, 4);
            crate::simd::fft_bfly4::<false>(
                fout,
                &tables.bfly4_15.t1,
                &tables.bfly4_15.t2,
                &tables.bfly4_15.t3,
                15,
                1,
            );
        }
    }
}

/// Runs inverse butterfly stages in place on already bit-reversed `fout`.
#[inline]
pub fn opus_ifft_in_place(shift: usize, fout: &mut [Cpx], tables: &CeltFftTables) {
    let ya = tables.twiddles[96];
    let yb = tables.twiddles[192];
    let epi3_i = tables.twiddles[160].i;
    match shift {
        0 => {
            crate::simd::fft_bfly5_m1::<true>(fout, ya, yb, 96);
            crate::simd::fft_bfly3_m5::<true>(fout, &tables.bfly3_tw1, &tables.bfly3_tw2, epi3_i, 32);
            crate::simd::fft_bfly2::<true>(fout, &tables.bfly4_15.t2, 15, 16);
            crate::simd::fft_bfly4::<true>(
                fout,
                &tables.bfly4_30.t1,
                &tables.bfly4_30.t2,
                &tables.bfly4_30.t3,
                30,
                4,
            );
            crate::simd::fft_bfly4::<true>(
                fout,
                &tables.bfly4_120.t1,
                &tables.bfly4_120.t2,
                &tables.bfly4_120.t3,
                120,
                1,
            );
        }
        1 => {
            crate::simd::fft_bfly5_m1::<true>(fout, ya, yb, 48);
            crate::simd::fft_bfly3_m5::<true>(fout, &tables.bfly3_tw1, &tables.bfly3_tw2, epi3_i, 16);
            crate::simd::fft_bfly4::<true>(
                fout,
                &tables.bfly4_15.t1,
                &tables.bfly4_15.t2,
                &tables.bfly4_15.t3,
                15,
                4,
            );
            crate::simd::fft_bfly4::<true>(
                fout,
                &tables.bfly4_60.t1,
                &tables.bfly4_60.t2,
                &tables.bfly4_60.t3,
                60,
                1,
            );
        }
        2 => {
            crate::simd::fft_bfly5_m1::<true>(fout, ya, yb, 24);
            crate::simd::fft_bfly3_m5::<true>(fout, &tables.bfly3_tw1, &tables.bfly3_tw2, epi3_i, 8);
            crate::simd::fft_bfly2::<true>(fout, &tables.bfly4_15.t2, 15, 4);
            crate::simd::fft_bfly4::<true>(
                fout,
                &tables.bfly4_30.t1,
                &tables.bfly4_30.t2,
                &tables.bfly4_30.t3,
                30,
                1,
            );
        }
        _ => {
            crate::simd::fft_bfly5_m1::<true>(fout, ya, yb, 12);
            crate::simd::fft_bfly3_m5::<true>(fout, &tables.bfly3_tw1, &tables.bfly3_tw2, epi3_i, 4);
            crate::simd::fft_bfly4::<true>(
                fout,
                &tables.bfly4_15.t1,
                &tables.bfly4_15.t2,
                &tables.bfly4_15.t3,
                15,
                1,
            );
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
        fout[plan.bitrev[i] as usize] = Cpx::new(v.r * scale, v.i * scale);
    }
    opus_fft_in_place(shift, &mut fout[..plan.nfft], tables);
}

/// Inverse complex FFT without scaling (RFC 6716 `opus_ifft`).
pub fn opus_ifft(shift: usize, fin: &[Cpx], fout: &mut [Cpx]) {
    let tables = fft_tables();
    let plan = &tables.plans[shift];
    for i in 0..plan.nfft {
        fout[plan.bitrev[i] as usize] = fin[i];
    }
    opus_ifft_in_place(shift, &mut fout[..plan.nfft], tables);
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
