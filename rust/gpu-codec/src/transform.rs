//! Orthogonal integer transforms (4x4, 8x8, 16x16 DCT-II, H_DCT, V_DCT, IDTX + in-block DPCM)
//! and dead-zone quantization / dequantization.
//!
//! All transforms use exact fixed-point integer arithmetic so a future Metal GPU implementation
//! matches the CPU prototype bit-for-bit.

/// Transform type per block (chosen by exact R-D cost).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TxType {
    /// 2D orthonormal integer DCT-II.
    DctDct = 0,
    /// Horizontal DCT-II, vertical identity (good for sharp horizontal lines/text).
    HDct = 1,
    /// Vertical DCT-II, horizontal identity (good for sharp vertical strokes/borders).
    VDct = 2,
    /// 2D Identity (Transform Skip) — raw spatial residual.
    Idtx = 3,
    /// Transform Skip + horizontal 1D DPCM inside the block (left residual difference).
    DpcmH = 4,
    /// Transform Skip + vertical 1D DPCM inside the block (top residual difference).
    DpcmV = 5,
}

impl TxType {
    pub const COUNT: usize = 6;
    pub const ALL: [TxType; 6] = [
        TxType::DctDct,
        TxType::HDct,
        TxType::VDct,
        TxType::Idtx,
        TxType::DpcmH,
        TxType::DpcmV,
    ];

    pub fn from_u8(v: u8) -> Result<Self, &'static str> {
        match v {
            0 => Ok(Self::DctDct),
            1 => Ok(Self::HDct),
            2 => Ok(Self::VDct),
            3 => Ok(Self::Idtx),
            4 => Ok(Self::DpcmH),
            5 => Ok(Self::DpcmV),
            _ => Err("invalid tx type"),
        }
    }
}

// Orthonormal scaled integer DCT-II matrices (`Q = 13`, scale = 8192).
// Row k, col n: round(8192 * alpha(k) * cos(pi * (2n + 1) * k / (2N))).
// Exact fixed-point tables guarantee bit-exactness across CPU/SIMD/GPU.

const FIX_BITS: i32 = 13;

fn build_dct_matrix<const N: usize>() -> [[i32; N]; N] {
    let mut m = [[0i32; N]; N];
    let scale = (1 << FIX_BITS) as f64;
    let inv_sqrt_n = 1.0 / (N as f64).sqrt();
    let sqrt_2_over_n = (2.0 / N as f64).sqrt();
    for (k, row) in m.iter_mut().enumerate() {
        let alpha = if k == 0 { inv_sqrt_n } else { sqrt_2_over_n };
        for (n, cell) in row.iter_mut().enumerate() {
            let angle = std::f64::consts::PI * (2 * n + 1) as f64 * k as f64 / (2 * N) as f64;
            *cell = (scale * alpha * angle.cos()).round() as i32;
        }
    }
    m
}

use std::sync::OnceLock;

fn dct4() -> &'static [[i32; 4]; 4] {
    static M: OnceLock<[[i32; 4]; 4]> = OnceLock::new();
    M.get_or_init(build_dct_matrix::<4>)
}

fn dct8() -> &'static [[i32; 8]; 8] {
    static M: OnceLock<[[i32; 8]; 8]> = OnceLock::new();
    M.get_or_init(build_dct_matrix::<8>)
}

fn dct16() -> &'static [[i32; 16]; 16] {
    static M: OnceLock<[[i32; 16]; 16]> = OnceLock::new();
    M.get_or_init(build_dct_matrix::<16>)
}

fn dct32() -> &'static [[i32; 32]; 32] {
    static M: OnceLock<[[i32; 32]; 32]> = OnceLock::new();
    M.get_or_init(build_dct_matrix::<32>)
}

/// Emit exact fixed-point `Q=13` DCT-II constant matrices as MSL source so Metal kernels
/// share bit-identical tables with the Rust CPU reference.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) fn msl_dct_tables() -> String {
    use std::fmt::Write;
    fn emit<const N: usize>(out: &mut String, name: &str, m: &[[i32; N]; N]) {
        let _ = writeln!(out, "constant short {name}[{N}][{N}] = {{");
        for row in m {
            out.push_str("    {");
            for (i, &v) in row.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{v}");
            }
            out.push_str("},\n");
        }
        out.push_str("};\n");
    }
    let mut s = String::with_capacity(10_000);
    emit(&mut s, "DCT4", dct4());
    emit(&mut s, "DCT8", dct8());
    emit(&mut s, "DCT16", dct16());
    emit(&mut s, "DCT32", dct32());
    s
}

#[inline]
fn round_shift(v: i64, bits: i32) -> i32 {
    if v >= 0 {
        ((v + (1i64 << (bits - 1))) >> bits) as i32
    } else {
        -((-v + (1i64 << (bits - 1))) >> bits) as i32
    }
}

/// Forward 1D orthonormal DCT (`N` in `{4, 8, 16}`), scaled by 4 (`<< 2`) for extra coefficient
/// precision before quantization (matching orthonormal energy so `qstep` has uniform meaning across
/// 4x4, 8x8, 16x16!).
/// Wait: with orthonormal rows (`sum(m[k][n]^2) ≈ 8192^2`), `sum_n m[k][n] * x[n] >> 13` preserves
/// exact L2 norm (`||X||_2 == ||x||_2`)! We keep an extra `<< 2` (`4x`) fractional scale in the
/// transform domain (`TX_SCALE = 4`) so quantization has sub-integer precision even at fine Q.
pub const TX_SCALE_SHIFT: i32 = 2;
pub const TX_SCALE: i32 = 1 << TX_SCALE_SHIFT; // 4

fn fwd_1d<const N: usize>(m: &[[i32; N]; N], src: &[i32], dst: &mut [i32], shift: i32) {
    let half = N / 2;
    let mut sum = [0i64; 16];
    let mut diff = [0i64; 16];
    for n in 0..half {
        let a = src[n] as i64;
        let b = src[N - 1 - n] as i64;
        sum[n] = a + b;
        diff[n] = a - b;
    }
    for k in 0..N {
        let mut acc = 0i64;
        if (k & 1) == 0 {
            for n in 0..half {
                acc += m[k][n] as i64 * sum[n];
            }
        } else {
            for n in 0..half {
                acc += m[k][n] as i64 * diff[n];
            }
        }
        dst[k] = round_shift(acc, shift);
    }
}

fn inv_1d<const N: usize>(m: &[[i32; N]; N], src: &[i32], dst: &mut [i32], shift: i32) {
    let half = N / 2;
    for n in 0..half {
        let mut even = 0i64;
        let mut odd = 0i64;
        let mut k = 0;
        while k < N {
            even += m[k][n] as i64 * src[k] as i64;
            odd += m[k + 1][n] as i64 * src[k + 1] as i64;
            k += 2;
        }
        dst[n] = round_shift(even + odd, shift);
        dst[N - 1 - n] = round_shift(even - odd, shift);
    }
}

/// Forward 2D transform of an `n x n` residual (`n` in `{4, 8, 16}`).
/// Output coefficients are scaled by `TX_SCALE = 4` (orthonormal energy * 16).
pub fn forward_tx(residual: &[i16], n: usize, tx: TxType, coeffs: &mut [i32]) {
    debug_assert_eq!(residual.len(), n * n);
    debug_assert_eq!(coeffs.len(), n * n);
    match tx {
        TxType::Idtx => {
            for i in 0..(n * n) {
                coeffs[i] = (residual[i] as i32) << TX_SCALE_SHIFT;
            }
        }
        TxType::DpcmH => {
            // In-block horizontal DPCM (for transform skip; decoder runs scan inside block only).
            for y in 0..n {
                let row = y * n;
                coeffs[row] = (residual[row] as i32) << TX_SCALE_SHIFT;
                for x in 1..n {
                    coeffs[row + x] =
                        ((residual[row + x] - residual[row + x - 1]) as i32) << TX_SCALE_SHIFT;
                }
            }
        }
        TxType::DpcmV => {
            for x in 0..n {
                coeffs[x] = (residual[x] as i32) << TX_SCALE_SHIFT;
            }
            for y in 1..n {
                let row = y * n;
                let prev = (y - 1) * n;
                for x in 0..n {
                    coeffs[row + x] =
                        ((residual[row + x] - residual[prev + x]) as i32) << TX_SCALE_SHIFT;
                }
            }
        }
        TxType::DctDct => match n {
            4 => fwd_2d_dct::<4>(dct4(), residual, coeffs),
            8 => fwd_2d_dct::<8>(dct8(), residual, coeffs),
            16 => fwd_2d_dct::<16>(dct16(), residual, coeffs),
            32 => fwd_2d_dct::<32>(dct32(), residual, coeffs),
            _ => unreachable!("unsupported tx size"),
        },
        TxType::HDct => match n {
            4 => fwd_h_dct::<4>(dct4(), residual, coeffs),
            8 => fwd_h_dct::<8>(dct8(), residual, coeffs),
            16 => fwd_h_dct::<16>(dct16(), residual, coeffs),
            32 => fwd_h_dct::<32>(dct32(), residual, coeffs),
            _ => unreachable!("unsupported tx size"),
        },
        TxType::VDct => match n {
            4 => fwd_v_dct::<4>(dct4(), residual, coeffs),
            8 => fwd_v_dct::<8>(dct8(), residual, coeffs),
            16 => fwd_v_dct::<16>(dct16(), residual, coeffs),
            32 => fwd_v_dct::<32>(dct32(), residual, coeffs),
            _ => unreachable!("unsupported tx size"),
        },
    }
}

fn fwd_2d_dct<const N: usize>(m: &[[i32; N]; N], residual: &[i16], coeffs: &mut [i32]) {
    let mut tmp = [0i32; 1024];
    let mut row_in = [0i32; 32];
    let mut row_out = [0i32; 32];
    // Horizontal pass: keep extra TX_SCALE_SHIFT bits (`shift = FIX_BITS - TX_SCALE_SHIFT`)
    for y in 0..N {
        for x in 0..N {
            row_in[x] = residual[y * N + x] as i32;
        }
        fwd_1d::<N>(
            m,
            &row_in[..N],
            &mut row_out[..N],
            FIX_BITS - TX_SCALE_SHIFT,
        );
        for x in 0..N {
            tmp[y * N + x] = row_out[x];
        }
    }
    // Vertical pass: `shift = FIX_BITS` -> total scale = TX_SCALE (4x).
    for x in 0..N {
        for y in 0..N {
            row_in[y] = tmp[y * N + x];
        }
        fwd_1d::<N>(m, &row_in[..N], &mut row_out[..N], FIX_BITS);
        for y in 0..N {
            coeffs[y * N + x] = row_out[y];
        }
    }
}

fn fwd_h_dct<const N: usize>(m: &[[i32; N]; N], residual: &[i16], coeffs: &mut [i32]) {
    let mut row_in = [0i32; 32];
    let mut row_out = [0i32; 32];
    for y in 0..N {
        for x in 0..N {
            row_in[x] = residual[y * N + x] as i32;
        }
        fwd_1d::<N>(
            m,
            &row_in[..N],
            &mut row_out[..N],
            FIX_BITS - TX_SCALE_SHIFT,
        );
        for x in 0..N {
            coeffs[y * N + x] = row_out[x];
        }
    }
}

fn fwd_v_dct<const N: usize>(m: &[[i32; N]; N], residual: &[i16], coeffs: &mut [i32]) {
    let mut col_in = [0i32; 32];
    let mut col_out = [0i32; 32];
    for x in 0..N {
        for y in 0..N {
            col_in[y] = residual[y * N + x] as i32;
        }
        fwd_1d::<N>(
            m,
            &col_in[..N],
            &mut col_out[..N],
            FIX_BITS - TX_SCALE_SHIFT,
        );
        for y in 0..N {
            coeffs[y * N + x] = col_out[y];
        }
    }
}

/// Inverse 2D transform from dequantized `coeffs` (scaled by `TX_SCALE = 4`) to `residual`.
pub fn inverse_tx(coeffs: &[i32], n: usize, tx: TxType, residual: &mut [i16]) {
    debug_assert_eq!(coeffs.len(), n * n);
    debug_assert_eq!(residual.len(), n * n);
    match tx {
        TxType::Idtx => {
            for i in 0..(n * n) {
                residual[i] = round_shift(coeffs[i] as i64, TX_SCALE_SHIFT).clamp(-512, 512) as i16;
            }
        }
        TxType::DpcmH => {
            for y in 0..n {
                let row = y * n;
                let mut acc = round_shift(coeffs[row] as i64, TX_SCALE_SHIFT);
                residual[row] = acc.clamp(-512, 512) as i16;
                for x in 1..n {
                    acc += round_shift(coeffs[row + x] as i64, TX_SCALE_SHIFT);
                    residual[row + x] = acc.clamp(-512, 512) as i16;
                }
            }
        }
        TxType::DpcmV => {
            for x in 0..n {
                let v = round_shift(coeffs[x] as i64, TX_SCALE_SHIFT);
                residual[x] = v.clamp(-512, 512) as i16;
            }
            for y in 1..n {
                let row = y * n;
                let prev = (y - 1) * n;
                for x in 0..n {
                    let v = residual[prev + x] as i32
                        + round_shift(coeffs[row + x] as i64, TX_SCALE_SHIFT);
                    residual[row + x] = v.clamp(-512, 512) as i16;
                }
            }
        }
        TxType::DctDct => match n {
            4 => inv_2d_dct::<4>(dct4(), coeffs, residual),
            8 => inv_2d_dct::<8>(dct8(), coeffs, residual),
            16 => inv_2d_dct::<16>(dct16(), coeffs, residual),
            32 => inv_2d_dct::<32>(dct32(), coeffs, residual),
            _ => unreachable!("unsupported tx size"),
        },
        TxType::HDct => match n {
            4 => inv_h_dct::<4>(dct4(), coeffs, residual),
            8 => inv_h_dct::<8>(dct8(), coeffs, residual),
            16 => inv_h_dct::<16>(dct16(), coeffs, residual),
            32 => inv_h_dct::<32>(dct32(), coeffs, residual),
            _ => unreachable!("unsupported tx size"),
        },
        TxType::VDct => match n {
            4 => inv_v_dct::<4>(dct4(), coeffs, residual),
            8 => inv_v_dct::<8>(dct8(), coeffs, residual),
            16 => inv_v_dct::<16>(dct16(), coeffs, residual),
            32 => inv_v_dct::<32>(dct32(), coeffs, residual),
            _ => unreachable!("unsupported tx size"),
        },
    }
}

fn inv_2d_dct<const N: usize>(m: &[[i32; N]; N], coeffs: &[i32], residual: &mut [i16]) {
    let mut tmp = [0i32; 1024];
    let mut col_in = [0i32; 32];
    let mut col_out = [0i32; 32];
    for x in 0..N {
        for y in 0..N {
            col_in[y] = coeffs[y * N + x];
        }
        inv_1d::<N>(m, &col_in[..N], &mut col_out[..N], FIX_BITS);
        for y in 0..N {
            tmp[y * N + x] = col_out[y];
        }
    }
    for y in 0..N {
        for x in 0..N {
            col_in[x] = tmp[y * N + x];
        }
        inv_1d::<N>(
            m,
            &col_in[..N],
            &mut col_out[..N],
            FIX_BITS + TX_SCALE_SHIFT,
        );
        for x in 0..N {
            residual[y * N + x] = col_out[x].clamp(-512, 512) as i16;
        }
    }
}

fn inv_h_dct<const N: usize>(m: &[[i32; N]; N], coeffs: &[i32], residual: &mut [i16]) {
    let mut row_in = [0i32; 32];
    let mut row_out = [0i32; 32];
    for y in 0..N {
        for x in 0..N {
            row_in[x] = coeffs[y * N + x];
        }
        inv_1d::<N>(
            m,
            &row_in[..N],
            &mut row_out[..N],
            FIX_BITS + TX_SCALE_SHIFT,
        );
        for x in 0..N {
            residual[y * N + x] = row_out[x].clamp(-512, 512) as i16;
        }
    }
}

fn inv_v_dct<const N: usize>(m: &[[i32; N]; N], coeffs: &[i32], residual: &mut [i16]) {
    let mut col_in = [0i32; 32];
    let mut col_out = [0i32; 32];
    for x in 0..N {
        for y in 0..N {
            col_in[y] = coeffs[y * N + x];
        }
        inv_1d::<N>(
            m,
            &col_in[..N],
            &mut col_out[..N],
            FIX_BITS + TX_SCALE_SHIFT,
        );
        for y in 0..N {
            residual[y * N + x] = col_out[y].clamp(-512, 512) as i16;
        }
    }
}

/// Quantize `coeffs` with dead-zone (`rnd = 0.40`, `zbin = 0.65`) and optional perceptual
/// frequency scaling (mild boost for high frequencies on DCT to match SSIMULACRA2), returning
/// the index of the last nonzero coefficient in zigzag scan order (`-1` if all zero).
///
/// Notice for `DpcmH` / `DpcmV` we must perform closed-loop in-block DPCM quantization so
/// quantization errors do NOT accumulate across the row/column!
pub fn quantize_block(
    residual: &[i16],
    n: usize,
    tx: TxType,
    qstep: i32, // in TX_SCALE=4 units (e.g. qstep = 4 means step 1.0 in pixel space, lossless for IDTX!)
    qlevels: &mut [i16],
    dequant: &mut [i32],
    recon_res: &mut [i16],
) -> i32 {
    let count = n * n;
    debug_assert!(qstep >= 1);
    match tx {
        TxType::DpcmH => {
            // Closed-loop horizontal in-block DPCM: each sample predicts from its OWN quantized
            // left neighbor inside this block (zero cross-block dependency, zero drift!).
            let step_px = (qstep / TX_SCALE).max(1);
            let mut last_nz = -1i32;
            let scan = scan_order(n);
            let mut q2d = [0i16; 256];
            for y in 0..n {
                let row = y * n;
                let mut pred = 0i32;
                for x in 0..n {
                    let diff = residual[row + x] as i32 - pred;
                    let q = quant_scalar(diff * TX_SCALE, step_px * TX_SCALE);
                    let dq = q as i32 * step_px;
                    pred = (pred + dq).clamp(-512, 512);
                    recon_res[row + x] = pred as i16;
                    q2d[row + x] = q;
                    dequant[row + x] = dq * TX_SCALE;
                }
            }
            for (k, &pos) in scan.iter().enumerate() {
                qlevels[k] = q2d[pos];
                if q2d[pos] != 0 {
                    last_nz = k as i32;
                }
            }
            last_nz
        }
        TxType::DpcmV => {
            let step_px = (qstep / TX_SCALE).max(1);
            let mut last_nz = -1i32;
            let scan = scan_order(n);
            let mut q2d = [0i16; 256];
            let mut pred = [0i32; 16];
            for y in 0..n {
                let row = y * n;
                for x in 0..n {
                    let diff = residual[row + x] as i32 - pred[x];
                    let q = quant_scalar(diff * TX_SCALE, step_px * TX_SCALE);
                    let dq = q as i32 * step_px;
                    pred[x] = (pred[x] + dq).clamp(-512, 512);
                    recon_res[row + x] = pred[x] as i16;
                    q2d[row + x] = q;
                    dequant[row + x] = dq * TX_SCALE;
                }
            }
            for (k, &pos) in scan.iter().enumerate() {
                qlevels[k] = q2d[pos];
                if q2d[pos] != 0 {
                    last_nz = k as i32;
                }
            }
            last_nz
        }
        _ => {
            let mut raw = [0i32; 1024];
            forward_tx(residual, n, tx, &mut raw[..count]);
            let scan = scan_order(n);
            let mut last_nz = -1i32;
            for (k, &pos) in scan.iter().enumerate() {
                let step = coeff_qstep(qstep, n, pos, tx);
                let q = quant_scalar(raw[pos], step);
                qlevels[k] = q;
                dequant[pos] = q as i32 * step;
                if q != 0 {
                    last_nz = k as i32;
                }
            }
            if last_nz < 0 {
                recon_res[..count].fill(0);
            } else {
                inverse_tx(&dequant[..count], n, tx, recon_res);
            }
            last_nz
        }
    }
}

/// Compute reverse-scan 2D in-block neighbor magnitude sum (`0..=4`) from `(gx+1, gy)`,
/// `(gx, gy+1)`, and `(gx+1, gy+1)`. Strictly causal in reverse diagonal CG + reverse diagonal
/// 4x4 sub-block scan order!
#[inline]
pub fn nb_mag_rev(mag_grid: &[u8], n: usize, gx: usize, gy: usize) -> u8 {
    let mut s = 0u8;
    if gx + 1 < n {
        s += mag_grid[gy * n + gx + 1];
    }
    if gy + 1 < n {
        s += mag_grid[(gy + 1) * n + gx];
    }
    if gx + 1 < n && gy + 1 < n {
        s += mag_grid[(gy + 1) * n + gx + 1];
    }
    s.min(4)
}

/// 4x4 Coefficient Group (CG) reverse-scan Parseval RDOQ (for `n` in `{4, 8, 16, 32}`).
///
/// Outputs quantized coefficients directly in **2D row-major order** (`q2d[gy * n + gx]`).
/// Optimizes every coefficient level (`|q|` vs `|q| - 1`) against exact reverse-scan neighbor
/// magnitude-sum contexts, drops whole 4x4 CGs when zeroing beats `cg_coded = 1`, trims the
/// last CG's `sub_eob`, and gates all-zero `CBP = 0` vs `CBP = 1` globally.
/// Returns `true` if at least one coefficient is nonzero.
#[allow(clippy::too_many_arguments)]
pub fn quantize_block_rdoq_cg<F, G, L, S>(
    residual: &[i16],
    n: usize,
    tx: TxType,
    qstep: i32,
    lambda_eff: f64,
    level_bits: F,   // `(gx, gy, abs_q, nb_sum, is_implicit_nz) -> bits`
    cg_flag_bits: G, // `(cg_nb, coded) -> bits`
    last_cg_bits: L, // `(last_cg: -1 for CBP=0, >=0 for CBP=1 + last_cg) -> bits`
    sub_eob_bits: S, // `(sub_pos: 0..15) -> bits`
    q2d: &mut [i16],
    dequant: &mut [i32],
    recon_res: &mut [i16],
) -> bool
where
    F: FnMut(usize, usize, u16, u8, bool) -> f64,
    G: FnMut(u8, bool) -> f64,
    L: FnMut(i32) -> f64,
    S: FnMut(usize) -> f64,
{
    quantize_block_rdoq_cg_ext(
        residual,
        n,
        tx,
        qstep,
        lambda_eff,
        false,
        level_bits,
        cg_flag_bits,
        last_cg_bits,
        sub_eob_bits,
        q2d,
        dequant,
        recon_res,
    )
}

/// Like [`quantize_block_rdoq_cg`], with optional `lf_only` low-frequency clamp (`gx < 4 && gy < 4`
/// and `gx + gy <= (n >> 2)`) for `< 1.5 Mbit/s` (`4:1:0`-equivalent) `Sub420` / `Coarse` chroma while
/// preserving exact Parseval full-block distortion (`total_zero_d`).
#[allow(clippy::too_many_arguments)]
pub fn quantize_block_rdoq_cg_ext<F, G, L, S>(
    residual: &[i16],
    n: usize,
    tx: TxType,
    qstep: i32,
    lambda_eff: f64,
    lf_only: bool,
    mut level_bits: F,   // `(gx, gy, abs_q, nb_sum, is_implicit_nz) -> bits`
    mut cg_flag_bits: G, // `(cg_nb, coded) -> bits`
    mut last_cg_bits: L, // `(last_cg: -1 for CBP=0, >=0 for CBP=1 + last_cg) -> bits`
    mut sub_eob_bits: S, // `(sub_pos: 0..15) -> bits`
    q2d: &mut [i16],
    dequant: &mut [i32],
    recon_res: &mut [i16],
) -> bool
where
    F: FnMut(usize, usize, u16, u8, bool) -> f64,
    G: FnMut(u8, bool) -> f64,
    L: FnMut(i32) -> f64,
    S: FnMut(usize) -> f64,
{
    let count = n * n;
    if tx == TxType::DpcmH || tx == TxType::DpcmV {
        let mut scan_q = [0i16; 256];
        let lnz = quantize_block(
            residual,
            n,
            tx,
            qstep,
            &mut scan_q[..count],
            dequant,
            recon_res,
        );
        q2d[..count].fill(0);
        if lnz < 0 {
            return false;
        }
        let scan = scan_order(n);
        for (k, &pos) in scan.iter().enumerate().take((lnz as usize) + 1) {
            q2d[pos] = scan_q[k];
        }
        return true;
    }

    let mut raw = [0i32; 1024];
    forward_tx(residual, n, tx, &mut raw[..count]);
    let mut steps = [1i32; 1024];
    let mut any_init = false;
    let lf_diag_cap = n >> 2;
    for pos in 0..count {
        let step = coeff_qstep(qstep, n, pos, tx);
        steps[pos] = step;
        let gx = pos % n;
        let gy = pos / n;
        let drop_ac = lf_only && (gx >= 4 || gy >= 4 || (gx + gy) > lf_diag_cap);
        let v = raw[pos];
        let abs = v.abs();
        let q = if drop_ac || abs < (step >> 1) {
            0i16
        } else {
            let rnd = (step * 15 + 16) >> 5;
            let qm = ((abs + rnd) / step).min(4095) as i16;
            if v < 0 { -qm } else { qm }
        };
        q2d[pos] = q;
        if q != 0 {
            any_init = true;
        }
    }
    if !any_init {
        dequant[..count].fill(0);
        recon_res[..count].fill(0);
        return false;
    }

    let inv_scale2 = 1.0 / (TX_SCALE * TX_SCALE) as f64;
    let m = n / 4;
    let num_cgs = m * m;
    let cg_scan: &[usize] = if m == 1 { &[0] } else { scan_order(m) };
    let sub_scan = scan_order(4);

    // Find highest initially nonzero CG
    let mut max_cg = 0usize;
    let mut cg_has_nz = [false; 64];
    for cg_idx in 0..num_cgs {
        let cg_pos = cg_scan[cg_idx];
        let cgx = cg_pos % m;
        let cgy = cg_pos / m;
        let mut nz = false;
        for &spos in sub_scan {
            let gx = cgx * 4 + (spos % 4);
            let gy = cgy * 4 + (spos / 4);
            if q2d[gy * n + gx] != 0 {
                nz = true;
                break;
            }
        }
        cg_has_nz[cg_idx] = nz;
        if nz {
            max_cg = cg_idx;
        }
    }

    let mut mag_grid = [0u8; 1024];
    let mut cg_coded = [0u8; 64]; // indexed by 2D cg_pos = cgy * m + cgx
    let mut cur_last_cg: i32 = -1;
    let mut cur_last_sub_eob = 0usize;

    // Reverse sweep over 4x4 CGs from max_cg down to 0!
    for cg_idx in (0..=max_cg).rev() {
        let cg_pos = cg_scan[cg_idx];
        let cgx = cg_pos % m;
        let cgy = cg_pos / m;
        if !cg_has_nz[cg_idx] {
            cg_coded[cg_pos] = 0;
            continue;
        }

        let is_top_candidate = cur_last_cg < 0;
        let cg_nb = u8::from(cgx + 1 < m && cg_coded[cgy * m + (cgx + 1)] != 0)
            + u8::from(cgy + 1 < m && cg_coded[(cgy + 1) * m + cgx] != 0);

        // 1. Per-coefficient level optimization in reverse diagonal scan inside this 4x4 CG
        let mut cg_last_sk: i32 = -1;
        let mut cg_zero_d = 0.0_f64;
        for sk in (0..16).rev() {
            let spos = sub_scan[sk];
            let gx = cgx * 4 + (spos % 4);
            let gy = cgy * 4 + (spos / 4);
            let pos = gy * n + gx;
            let v = raw[pos] as f64;
            cg_zero_d += (v * v) * inv_scale2;
            let mut q = q2d[pos];
            if q != 0 {
                let nb = nb_mag_rev(&mag_grid, n, gx, gy);
                let step = steps[pos] as f64;
                let abs_q = q.unsigned_abs();
                let q_lo = if q > 0 { q - 1 } else { q + 1 };
                let abs_lo = abs_q - 1;
                let d_hi = (v - (q as f64) * step).powi(2) * inv_scale2;
                let d_lo = (v - (q_lo as f64) * step).powi(2) * inv_scale2;
                let is_imp = is_top_candidate && cg_last_sk < 0;
                let b_hi = level_bits(gx, gy, abs_q, nb, is_imp);
                let b_lo = if is_imp && abs_lo == 0 {
                    level_bits(gx, gy, 0, nb, false)
                } else {
                    level_bits(gx, gy, abs_lo, nb, is_imp && abs_lo > 0)
                };
                if d_lo + lambda_eff * b_lo < d_hi + lambda_eff * b_hi {
                    q = q_lo;
                }
            }
            q2d[pos] = q;
            mag_grid[pos] = q.unsigned_abs().min(4) as u8;
            if q != 0 && cg_last_sk < 0 {
                cg_last_sk = sk as i32;
            }
        }

        if cg_last_sk < 0 {
            cg_coded[cg_pos] = 0;
            continue;
        }

        // 2. If this CG is the highest surviving CG (`is_top_candidate`), also trim trailing
        //    high-frequency coeffs inside this CG (picking optimal `sub_eob` vs dropping the CG)!
        if is_top_candidate {
            // Find highest lower CG that initially has nonzero coeffs so we account for the
            // extra `last_cg` + intermediate zero `cg_flag` overhead of keeping this CG as `last_cg`.
            let prev_nz_cg = (0..cg_idx).rev().find(|&j| cg_has_nz[j]);
            let top_cg_overhead = match prev_nz_cg {
                Some(p) => {
                    let dlcg = (last_cg_bits(cg_idx as i32) - last_cg_bits(p as i32)).max(0.0);
                    let skip_cgs = (cg_idx - 1 - p) as f64 * cg_flag_bits(0, false);
                    dlcg + skip_cgs
                }
                None => (last_cg_bits(cg_idx as i32) - last_cg_bits(-1)).max(0.0),
            };

            let mut best_sk = -1i32;
            let mut best_cg_rd = cg_zero_d;

            // Evaluate keeping up to `cand_eob` in 0..=cg_last_sk
            for cand_eob in (0..=(cg_last_sk as usize)).rev() {
                let spos_e = sub_scan[cand_eob];
                let gx_e = cgx * 4 + (spos_e % 4);
                let gy_e = cgy * 4 + (spos_e / 4);
                if q2d[gy_e * n + gx_e] == 0 {
                    continue;
                }
                let mut rd = lambda_eff * (sub_eob_bits(cand_eob) + top_cg_overhead);
                // Re-accumulate distortion + exact reverse-scan bits assuming coeffs > cand_eob are zeroed
                for sk in (0..16).rev() {
                    let spos = sub_scan[sk];
                    let gx = cgx * 4 + (spos % 4);
                    let gy = cgy * 4 + (spos / 4);
                    let pos = gy * n + gx;
                    let v = raw[pos] as f64;
                    if sk > cand_eob {
                        rd += (v * v) * inv_scale2;
                    } else {
                        let q = q2d[pos];
                        let d = (v - (q as f64) * (steps[pos] as f64)).powi(2) * inv_scale2;
                        // Temporarily mask out mag_grid for > cand_eob via direct check:
                        // for positions inside this CG with sk > cand_eob we haven't zeroed them yet,
                        // so check accurately using a tiny local grid if cand_eob < cg_last_sk.
                        let nb = if cand_eob == cg_last_sk as usize {
                            nb_mag_rev(&mag_grid, n, gx, gy)
                        } else {
                            let mut s = 0u8;
                            if gx + 1 < n {
                                let p1 = gy * n + gx + 1;
                                let in_trimmed = (gx + 1) / 4 == cgx
                                    && gy / 4 == cgy
                                    && q2d[p1] != 0
                                    && sub_scan_inv(gx + 1 - cgx * 4, gy - cgy * 4) > cand_eob;
                                if !in_trimmed {
                                    s += mag_grid[p1];
                                }
                            }
                            if gy + 1 < n {
                                let p2 = (gy + 1) * n + gx;
                                let in_trimmed = gx / 4 == cgx
                                    && (gy + 1) / 4 == cgy
                                    && q2d[p2] != 0
                                    && sub_scan_inv(gx - cgx * 4, gy + 1 - cgy * 4) > cand_eob;
                                if !in_trimmed {
                                    s += mag_grid[p2];
                                }
                            }
                            if gx + 1 < n && gy + 1 < n {
                                let p3 = (gy + 1) * n + gx + 1;
                                let in_trimmed = (gx + 1) / 4 == cgx
                                    && (gy + 1) / 4 == cgy
                                    && q2d[p3] != 0
                                    && sub_scan_inv(gx + 1 - cgx * 4, gy + 1 - cgy * 4) > cand_eob;
                                if !in_trimmed {
                                    s += mag_grid[p3];
                                }
                            }
                            s.min(4)
                        };
                        let b = level_bits(gx, gy, q.unsigned_abs(), nb, sk == cand_eob);
                        rd += d + lambda_eff * b;
                    }
                }
                if rd < best_cg_rd {
                    best_cg_rd = rd;
                    best_sk = cand_eob as i32;
                }
            }

            if best_sk < 0 {
                // Zero entire CG!
                for &spos in sub_scan {
                    let pos = (cgy * 4 + spos / 4) * n + (cgx * 4 + spos % 4);
                    q2d[pos] = 0;
                    mag_grid[pos] = 0;
                }
                cg_coded[cg_pos] = 0;
            } else {
                let bsk = best_sk as usize;
                for &spos in &sub_scan[bsk + 1..] {
                    let pos = (cgy * 4 + spos / 4) * n + (cgx * 4 + spos % 4);
                    q2d[pos] = 0;
                    mag_grid[pos] = 0;
                }
                cg_coded[cg_pos] = 1;
                cur_last_cg = cg_idx as i32;
                cur_last_sub_eob = bsk;
            }
        } else {
            // Interior CG (strictly below `cur_last_cg`): compare coding CG vs zeroing entire CG!
            let mut d_coded = 0.0_f64;
            let mut b_coded = cg_flag_bits(cg_nb, true);
            let mut any_nz_seen = false;
            for sk in (0..16).rev() {
                let spos = sub_scan[sk];
                let gx = cgx * 4 + (spos % 4);
                let gy = cgy * 4 + (spos / 4);
                let pos = gy * n + gx;
                let q = q2d[pos];
                let v = raw[pos] as f64;
                d_coded += (v - (q as f64) * (steps[pos] as f64)).powi(2) * inv_scale2;
                let nb = nb_mag_rev(&mag_grid, n, gx, gy);
                let is_imp = sk == 0 && !any_nz_seen;
                b_coded += level_bits(gx, gy, q.unsigned_abs(), nb, is_imp);
                if q != 0 {
                    any_nz_seen = true;
                }
            }
            let rd_coded = d_coded + lambda_eff * b_coded;
            let rd_zero = cg_zero_d + lambda_eff * cg_flag_bits(cg_nb, false);
            if rd_zero <= rd_coded {
                for &spos in sub_scan {
                    let pos = (cgy * 4 + spos / 4) * n + (cgx * 4 + spos % 4);
                    q2d[pos] = 0;
                    mag_grid[pos] = 0;
                }
                cg_coded[cg_pos] = 0;
            } else {
                cg_coded[cg_pos] = 1;
            }
        }
    }

    if cur_last_cg < 0 {
        q2d[..count].fill(0);
        dequant[..count].fill(0);
        recon_res[..count].fill(0);
        return false;
    }

    // 3. Global CBP=0 vs CBP=1 check (prevents paying CBP+last_cg+sub_eob for a single weak coeff!)
    let mut total_zero_d = 0.0_f64;
    let mut total_coded_d = 0.0_f64;
    for pos in 0..count {
        let v = raw[pos] as f64;
        total_zero_d += (v * v) * inv_scale2;
        let q = q2d[pos];
        total_coded_d += (v - (q as f64) * (steps[pos] as f64)).powi(2) * inv_scale2;
    }
    let lcg = cur_last_cg as usize;
    let mut total_coded_b = last_cg_bits(cur_last_cg) + sub_eob_bits(cur_last_sub_eob);
    let mut sim_mag = [0u8; 1024];
    let mut sim_cg = [0u8; 64];
    for cg_idx in (0..=lcg).rev() {
        let cg_pos = cg_scan[cg_idx];
        let cgx = cg_pos % m;
        let cgy = cg_pos / m;
        let is_coded = cg_coded[cg_pos] != 0;
        if cg_idx < lcg {
            let cg_nb = u8::from(cgx + 1 < m && sim_cg[cgy * m + (cgx + 1)] != 0)
                + u8::from(cgy + 1 < m && sim_cg[(cgy + 1) * m + cgx] != 0);
            total_coded_b += cg_flag_bits(cg_nb, is_coded);
        }
        if !is_coded {
            continue;
        }
        sim_cg[cg_pos] = 1;
        let start_sk = if cg_idx == lcg { cur_last_sub_eob } else { 15 };
        let mut any_nz_seen = false;
        for sk in (0..=start_sk).rev() {
            let spos = sub_scan[sk];
            let gx = cgx * 4 + (spos % 4);
            let gy = cgy * 4 + (spos / 4);
            let pos = gy * n + gx;
            let q = q2d[pos];
            let nb = nb_mag_rev(&sim_mag, n, gx, gy);
            let is_imp = (cg_idx == lcg && sk == cur_last_sub_eob)
                || (cg_idx < lcg && sk == 0 && !any_nz_seen);
            total_coded_b += level_bits(gx, gy, q.unsigned_abs(), nb, is_imp);
            if q != 0 {
                any_nz_seen = true;
                sim_mag[pos] = q.unsigned_abs().min(4) as u8;
            }
        }
    }

    let rd_zero_all = total_zero_d + lambda_eff * last_cg_bits(-1);
    let rd_coded_all = total_coded_d + lambda_eff * total_coded_b;
    if rd_zero_all <= rd_coded_all {
        q2d[..count].fill(0);
        dequant[..count].fill(0);
        recon_res[..count].fill(0);
        return false;
    }

    dequant[..count].fill(0);
    for pos in 0..count {
        let q = q2d[pos];
        if q != 0 {
            dequant[pos] = q as i32 * steps[pos];
        }
    }
    inverse_tx(&dequant[..count], n, tx, recon_res);
    true
}

/// Inverse lookup in 4x4 diagonal scan (`(sx, sy) -> scan_idx`).
#[inline]
fn sub_scan_inv(sx: usize, sy: usize) -> usize {
    const INV: [usize; 16] = [0, 1, 5, 6, 2, 4, 7, 12, 3, 8, 11, 13, 9, 10, 14, 15];
    INV[sy * 4 + sx]
}

/// Dequantize 2D row-major `q2d` and run inverse transform into `recon_res`.
pub fn dequantize_and_inv_tx_2d(
    q2d: &[i16],
    n: usize,
    tx: TxType,
    qstep: i32,
    recon_res: &mut [i16],
) {
    let count = n * n;
    match tx {
        TxType::DpcmH => {
            let step_px = (qstep / TX_SCALE).max(1);
            for y in 0..n {
                let row = y * n;
                let mut pred = 0i32;
                for x in 0..n {
                    pred = (pred + q2d[row + x] as i32 * step_px).clamp(-512, 512);
                    recon_res[row + x] = pred as i16;
                }
            }
        }
        TxType::DpcmV => {
            let step_px = (qstep / TX_SCALE).max(1);
            let mut pred = [0i32; 16];
            for y in 0..n {
                let row = y * n;
                for x in 0..n {
                    pred[x] = (pred[x] + q2d[row + x] as i32 * step_px).clamp(-512, 512);
                    recon_res[row + x] = pred[x] as i16;
                }
            }
        }
        _ => {
            let mut dequant = [0i32; 1024];
            let mut any_nz = false;
            for pos in 0..count {
                let q = q2d[pos];
                if q != 0 {
                    any_nz = true;
                    dequant[pos] = q as i32 * coeff_qstep(qstep, n, pos, tx);
                }
            }
            if !any_nz {
                recon_res[..count].fill(0);
            } else {
                inverse_tx(&dequant[..count], n, tx, recon_res);
            }
        }
    }
}

/// Compute 2D in-block neighbor significance count (`0..=3`) from `(x-1, y)`, `(x, y-1)`,
/// and `(x-1, y-1)`. Because `scan_order(n)` visits diagonals `x + y` in strictly increasing
/// order, all three neighbors are guaranteed to be decoded strictly before `pos`!
#[inline]
pub fn nb_nz_2d(nz_grid: &[u8], n: usize, pos: usize) -> u8 {
    let x = pos % n;
    let y = pos / n;
    let mut cnt = 0u8;
    if x > 0 {
        cnt += nz_grid[pos - 1];
    }
    if y > 0 {
        cnt += nz_grid[pos - n];
    }
    if x > 0 && y > 0 {
        cnt += nz_grid[pos - n - 1];
    }
    cnt.min(3)
}

/// Orthonormal Parseval RDOQ (for `DctDct`, `HDct`, `VDct`, `Idtx`): optimizes per-coefficient
/// level (`|q|` vs `|q| - 1`) and globally optimal EOB truncation (including all-zero `CBP = 0`)
/// using exact transform-domain distortion (`ΔSSE_px = ΔSSE_coeff / 16`) and exact caller-supplied
/// 2D-neighbor symbol bit costs! Falls back to `quantize_block` for `DpcmH` / `DpcmV`.
#[allow(clippy::too_many_arguments)]
pub fn quantize_block_rdoq<F, E>(
    residual: &[i16],
    n: usize,
    tx: TxType,
    qstep: i32,
    lambda_eff: f64, // `lambda / plane_weight` so distortion is in raw plane SSE units!
    mut level_bits: F, // `(k, abs_q, nb_nz, is_eob) -> bits`
    mut eob_bits: E, // `(eob: i32) -> bits` (including CBP=0 when eob < 0, CBP=1 + EOB when eob >= 0)
    qlevels: &mut [i16],
    dequant: &mut [i32],
    recon_res: &mut [i16],
) -> i32
where
    F: FnMut(usize, u16, u8, bool) -> f64,
    E: FnMut(i32) -> f64,
{
    if tx == TxType::DpcmH || tx == TxType::DpcmV {
        return quantize_block(residual, n, tx, qstep, qlevels, dequant, recon_res);
    }
    let count = n * n;
    let mut raw = [0i32; 1024];
    forward_tx(residual, n, tx, &mut raw[..count]);
    let scan = scan_order(n);
    let mut steps = [1i32; 1024];
    let mut last_nz = -1i32;

    // 1. Initial rounding (slightly generous 0.45 offset so RDOQ can trim optimally!)
    for (k, &pos) in scan.iter().enumerate() {
        let step = coeff_qstep(qstep, n, pos, tx);
        steps[k] = step;
        let v = raw[pos];
        let abs = v.abs();
        let q = if abs < (step >> 1) {
            0i16
        } else {
            let rnd = (step * 15 + 16) >> 5; // 0.469
            let qm = ((abs + rnd) / step).min(4095) as i16;
            if v < 0 { -qm } else { qm }
        };
        qlevels[k] = q;
        if q != 0 {
            last_nz = k as i32;
        }
    }
    if last_nz < 0 {
        dequant[..count].fill(0);
        recon_res[..count].fill(0);
        return -1;
    }

    let lnz = last_nz as usize;
    let inv_scale2 = 1.0 / (TX_SCALE * TX_SCALE) as f64; // 1/16

    // 2. Per-coefficient level optimization with 2D causal neighbor activity inside block
    let mut nz_grid = [0u8; 1024];
    for k in 0..=lnz {
        let pos = scan[k];
        let q = qlevels[k];
        if q != 0 {
            let nb = nb_nz_2d(&nz_grid, n, pos);
            let step = steps[k];
            let v = raw[pos] as f64;
            let abs_q = q.unsigned_abs();
            let q_lo = if q > 0 { q - 1 } else { q + 1 };
            let abs_lo = abs_q - 1;
            let d_hi = (v - (q as f64) * (step as f64)).powi(2) * inv_scale2;
            let d_lo = (v - (q_lo as f64) * (step as f64)).powi(2) * inv_scale2;
            let is_eob = k == lnz;
            let b_hi = level_bits(k, abs_q, nb, is_eob);
            let b_lo = if is_eob && abs_lo == 0 {
                level_bits(k, 0, nb, false)
            } else {
                level_bits(k, abs_lo, nb, is_eob && abs_lo > 0)
            };
            if d_lo + lambda_eff * b_lo < d_hi + lambda_eff * b_hi {
                qlevels[k] = q_lo;
            }
        }
        nz_grid[pos] = u8::from(qlevels[k] != 0);
    }

    // 3. Globally optimal EOB truncation sweep (0..=lnz plus all-zero -1!)
    let mut pref_rd = [0.0_f64; 1025];
    nz_grid[..count].fill(0);
    let mut nb_cache = [0u8; 1024];
    for k in 0..=lnz {
        let pos = scan[k];
        let nb = nb_nz_2d(&nz_grid, n, pos);
        nb_cache[k] = nb;
        let v = raw[pos] as f64;
        let q = qlevels[k];
        let d = (v - (q as f64) * (steps[k] as f64)).powi(2) * inv_scale2;
        let b = level_bits(k, q.unsigned_abs(), nb, false);
        pref_rd[k + 1] = pref_rd[k] + d + lambda_eff * b;
        nz_grid[pos] = u8::from(q != 0);
    }
    let mut suf_zero_d = [0.0_f64; 1025];
    for k in (0..=lnz).rev() {
        let v = raw[scan[k]] as f64;
        suf_zero_d[k] = suf_zero_d[k + 1] + (v * v) * inv_scale2;
    }

    // Candidate EOB = -1 (all zero, CBP = 0)
    let mut best_eob = -1i32;
    let mut best_rd = suf_zero_d[0] + lambda_eff * eob_bits(-1);

    // Candidates EOB = k where qlevels[k] != 0
    for k in 0..=lnz {
        let q = qlevels[k];
        if q == 0 {
            continue;
        }
        let pos = scan[k];
        let v = raw[pos] as f64;
        let d_k = (v - (q as f64) * (steps[k] as f64)).powi(2) * inv_scale2;
        let b_k = level_bits(k, q.unsigned_abs(), nb_cache[k], true);
        let rd = pref_rd[k] + d_k + lambda_eff * (b_k + eob_bits(k as i32)) + suf_zero_d[k + 1];
        if rd < best_rd {
            best_rd = rd;
            best_eob = k as i32;
        }
    }

    if best_eob < 0 {
        qlevels[..count].fill(0);
        dequant[..count].fill(0);
        recon_res[..count].fill(0);
        return -1;
    }
    let be = best_eob as usize;
    qlevels[be + 1..count].fill(0);
    dequant[..count].fill(0);
    for k in 0..=be {
        let q = qlevels[k];
        if q != 0 {
            dequant[scan[k]] = q as i32 * steps[k];
        }
    }
    inverse_tx(&dequant[..count], n, tx, recon_res);
    best_eob
}

/// Dequantize scan-ordered `qlevels` and run inverse transform into `recon_res`.
pub fn dequantize_and_inv_tx(
    qlevels: &[i16],
    n: usize,
    tx: TxType,
    qstep: i32,
    recon_res: &mut [i16],
) {
    let count = n * n;
    let scan = scan_order(n);
    match tx {
        TxType::DpcmH => {
            let step_px = (qstep / TX_SCALE).max(1);
            let mut q2d = [0i16; 256];
            for (k, &pos) in scan.iter().enumerate() {
                q2d[pos] = qlevels[k];
            }
            for y in 0..n {
                let row = y * n;
                let mut pred = 0i32;
                for x in 0..n {
                    pred = (pred + q2d[row + x] as i32 * step_px).clamp(-512, 512);
                    recon_res[row + x] = pred as i16;
                }
            }
        }
        TxType::DpcmV => {
            let step_px = (qstep / TX_SCALE).max(1);
            let mut q2d = [0i16; 256];
            for (k, &pos) in scan.iter().enumerate() {
                q2d[pos] = qlevels[k];
            }
            let mut pred = [0i32; 16];
            for y in 0..n {
                let row = y * n;
                for x in 0..n {
                    pred[x] = (pred[x] + q2d[row + x] as i32 * step_px).clamp(-512, 512);
                    recon_res[row + x] = pred[x] as i16;
                }
            }
        }
        _ => {
            let mut dequant = [0i32; 1024];
            let mut any_nz = false;
            for (k, &pos) in scan.iter().enumerate() {
                let q = qlevels[k];
                if q != 0 {
                    any_nz = true;
                    dequant[pos] = q as i32 * coeff_qstep(qstep, n, pos, tx);
                }
            }
            if !any_nz {
                recon_res[..count].fill(0);
            } else {
                inverse_tx(&dequant[..count], n, tx, recon_res);
            }
        }
    }
}

#[inline]
pub fn coeff_qstep(base_qstep: i32, n: usize, pos: usize, tx: TxType) -> i32 {
    match tx {
        TxType::Idtx | TxType::DpcmH | TxType::DpcmV => {
            // Spatial skip quantizes in pixel steps.
            ((base_qstep / TX_SCALE).max(1)) * TX_SCALE
        }
        TxType::DctDct => {
            // Mildly finer DC (`0.85x`) and gentle perceptual frequency ramp on 8x8/16x16.
            let x = pos % n;
            let y = pos / n;
            if x == 0 && y == 0 {
                ((base_qstep * 14 + 8) >> 4).max(1)
            } else {
                // Linear ramp 1.0 .. 1.35 across diagonal frequency.
                let freq = x + y;
                let max_f = (n - 1) * 2;
                let num = 16 + (freq * 6) / max_f.max(1);
                ((base_qstep * num as i32 + 8) >> 4).max(1)
            }
        }
        TxType::HDct | TxType::VDct => base_qstep.max(1),
    }
}

#[inline]
fn quant_scalar(v: i32, step: i32) -> i16 {
    let abs = v.abs();
    // Dead-zone zbin = 0.625 * step, rounding = 0.42 * step (measured optimal in BENCHMARKS.md).
    let zbin = (step * 5 + 4) >> 3;
    if abs < zbin {
        return 0;
    }
    let rnd = (step * 13 + 16) >> 5; // 13/32 = 0.40625
    let q = ((abs + rnd) / step).min(4095);
    if v < 0 { -(q as i16) } else { q as i16 }
}

/// Diagonal scan orders for 1x1, 2x2, 4x4, 8x8, 16x16, and 32x32.
pub fn scan_order(n: usize) -> &'static [usize] {
    match n {
        1 => &[0],
        2 => &[0, 1, 2, 3],
        4 => {
            static S4: OnceLock<Vec<usize>> = OnceLock::new();
            S4.get_or_init(|| make_diag_scan(4))
        }
        8 => {
            static S8: OnceLock<Vec<usize>> = OnceLock::new();
            S8.get_or_init(|| make_diag_scan(8))
        }
        16 => {
            static S16: OnceLock<Vec<usize>> = OnceLock::new();
            S16.get_or_init(|| make_diag_scan(16))
        }
        32 => {
            static S32: OnceLock<Vec<usize>> = OnceLock::new();
            S32.get_or_init(|| make_diag_scan(32))
        }
        _ => unreachable!(),
    }
}

fn make_diag_scan(n: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(n * n);
    for s in 0..(2 * n - 1) {
        let y_start = s.saturating_sub(n - 1);
        let y_end = s.min(n - 1);
        if s % 2 == 0 {
            for y in (y_start..=y_end).rev() {
                let x = s - y;
                out.push(y * n + x);
            }
        } else {
            for y in y_start..=y_end {
                let x = s - y;
                out.push(y * n + x);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_inverse_dct_is_near_exact() {
        for &n in &[4usize, 8, 16, 32] {
            let mut src = vec![0i16; n * n];
            for y in 0..n {
                for x in 0..n {
                    src[y * n + x] = ((x as i16 * 13 - y as i16 * 9) % 120) - 40;
                }
            }
            let txs: &[TxType] = if n == 32 {
                &[TxType::DctDct, TxType::HDct, TxType::VDct, TxType::Idtx]
            } else {
                &[
                    TxType::DctDct,
                    TxType::HDct,
                    TxType::VDct,
                    TxType::Idtx,
                    TxType::DpcmH,
                    TxType::DpcmV,
                ]
            };
            for &tx in txs {
                let mut coeffs = vec![0i32; n * n];
                let mut rec = vec![0i16; n * n];
                forward_tx(&src, n, tx, &mut coeffs);
                inverse_tx(&coeffs, n, tx, &mut rec);
                let max_err = src
                    .iter()
                    .zip(rec.iter())
                    .map(|(&a, &b)| (a - b).abs())
                    .max()
                    .unwrap();
                assert!(max_err <= 1, "n={n} tx={tx:?} max_err={max_err}");
            }
        }
    }

    #[test]
    fn dpcm_quantize_and_dequantize_match_bit_exact() {
        let n = 8;
        let mut src = vec![0i16; 64];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = ((i as i16 * 37) % 200) - 100;
        }
        for tx in TxType::ALL {
            let mut q = vec![0i16; 64];
            let mut dq = vec![0i32; 64];
            let mut r1 = vec![0i16; 64];
            let mut r2 = vec![0i16; 64];
            quantize_block(&src, n, tx, 24, &mut q, &mut dq, &mut r1);
            dequantize_and_inv_tx(&q, n, tx, 24, &mut r2);
            assert_eq!(r1, r2, "encoder vs decoder mismatch for {tx:?}");
        }
    }

    #[test]
    fn rdoq_cg_and_dequant_2d_match_bit_exact() {
        for &n in &[4usize, 8, 16, 32] {
            let count = n * n;
            let mut src = vec![0i16; count];
            for y in 0..n {
                for x in 0..n {
                    src[y * n + x] =
                        (((x as i32 * 29 - y as i32 * 17 + (x * y) as i32 * 3) % 180) - 90) as i16;
                }
            }
            let txs: &[TxType] = if n == 32 {
                &[TxType::DctDct, TxType::Idtx]
            } else {
                &TxType::ALL
            };
            for &tx in txs {
                let mut q2d = vec![0i16; count];
                let mut dq = vec![0i32; count];
                let mut r1 = vec![0i16; count];
                let mut r2 = vec![0i16; count];
                let has_nz = quantize_block_rdoq_cg(
                    &src,
                    n,
                    tx,
                    24,
                    4.5,
                    |_gx, _gy, abs_q, _nb, imp| {
                        let sig = if imp { 0.0 } else { 1.0 };
                        if abs_q == 0 {
                            sig
                        } else {
                            sig + 2.0 + (abs_q as f64).log2()
                        }
                    },
                    |_nb, _c| 1.0,
                    |lcg| if lcg < 0 { 1.0 } else { 3.0 },
                    |_se| 4.0,
                    &mut q2d,
                    &mut dq,
                    &mut r1,
                );
                assert_eq!(has_nz, q2d.iter().any(|&v| v != 0));
                dequantize_and_inv_tx_2d(&q2d, n, tx, 24, &mut r2);
                assert_eq!(r1, r2, "rdoq_cg vs dequant_2d mismatch for n={n} tx={tx:?}");
            }
        }
    }
}
