// Shared bit-exact fixed-point DSP primitives for Glass Act's GPU-native screen codec (GSC4).
// MSL 3.1 (macOS 14.4+, iPadOS 27+), compiled with safe math (no FP reassociation).
//
// Prepending `transform::msl_dct_tables()` defines `constant int DCT4/8/16/32[N][N]`.
// Every integer arithmetic rule matches `rust/gpu-codec/src/{color,transform,predict,filter}.rs`
// bit-for-bit.

constant int GSC_FIX_BITS = 13;
constant int GSC_TX_SCALE_SHIFT = 2;
constant int GSC_TX_SCALE = 4;

// TxType enum matching `transform::TxType`
constant uint TX_DCT_DCT = 0u;
constant uint TX_H_DCT   = 1u;
constant uint TX_V_DCT   = 2u;
constant uint TX_IDTX    = 3u;
constant uint TX_DPCM_H  = 4u;
constant uint TX_DPCM_V  = 5u;

// ChromaMode enum matching `codec::ChromaMode`
constant uint CHROMA_ZERO    = 0u;
constant uint CHROMA_SUB420  = 1u;
constant uint CHROMA_FULL444 = 2u;

// IntraPred enum matching `predict::IntraPred`
constant uint INTRA_COARSE_FLAT    = 0u;
constant uint INTRA_COARSE_SMOOTH  = 1u;
constant uint INTRA_COARSE_HORIZ   = 2u;
constant uint INTRA_COARSE_VERT    = 3u;
constant uint INTRA_COARSE_DIAG_DR = 4u;
constant uint INTRA_COARSE_DIAG_DL = 5u;
constant uint INTRA_CHECKER_PLANAR = 6u;
constant uint INTRA_CHECKER_HORIZ  = 7u;
constant uint INTRA_CHECKER_VERT   = 8u;
constant uint INTRA_CHECKER_LEFT   = 9u;
constant uint INTRA_CHECKER_TOP    = 10u;
constant uint INTRA_CHECKER_DC     = 11u;

// 8-tap sharp quarter-pel interpolation filter (exact integer sum = 64)
constant int QPEL_TAPS[4][8] = {
    { 0, 0,   0, 64,  0,   0, 0,  0},
    {-1, 4, -10, 57, 18,  -5, 1,  0},
    {-1, 4, -11, 40, 40, -11, 4, -1},
    { 0, 1,  -5, 18, 57, -10, 4, -1},
};

inline int round_shift_i64(long v, int bits) {
    long half_v = 1L << (bits - 1);
    return (v >= 0L) ? int((v + half_v) >> bits) : -int((-v + half_v) >> bits);
}

inline int round_shift_i32(int v, int bits) {
    int half_v = 1 << (bits - 1);
    return (v >= 0) ? ((v + half_v) >> bits) : -((-v + half_v) >> bits);
}

inline int div_round_i32(int num, int den) {
    int half_v = den / 2;
    return (num >= 0) ? ((num + half_v) / den) : -((-num + half_v) / den);
}

inline int clamp_plane_val(int v, uint plane) {
    int lo = (plane == 0u) ? 0 : -255;
    return clamp(v, lo, 255);
}

// --- Reversible YCoCg-R (color.rs) ---

inline short3 rgb_to_ycocg(uchar r, uchar g, uchar b) {
    int ri = int(r);
    int gi = int(g);
    int bi = int(b);
    int co = ri - bi;
    int t  = bi + (co >> 1);
    int cg = gi - t;
    int y  = t + (cg >> 1);
    return short3(short(y), short(co), short(cg));
}

inline uchar3 ycocg_to_rgb(short y, short co, short cg) {
    int yi  = int(y);
    int coi = int(co);
    int cgi = int(cg);
    int t = yi - (cgi >> 1);
    int g = clamp(cgi + t, 0, 255);
    int b = clamp(t - (coi >> 1), 0, 255);
    int r = clamp(t - (coi >> 1) + coi, 0, 255);
    return uchar3(uchar(r), uchar(g), uchar(b));
}

// --- Quantization step schedule (transform.rs) ---

inline int coeff_qstep(int base_qstep, uint n, uint pos, uint tx) {
    if (tx == TX_IDTX || tx == TX_DPCM_H || tx == TX_DPCM_V) {
        return max(base_qstep / GSC_TX_SCALE, 1) * GSC_TX_SCALE;
    }
    if (tx == TX_DCT_DCT) {
        uint x = pos % n;
        uint y = pos / n;
        if (x == 0u && y == 0u) {
            return max((base_qstep * 14 + 8) >> 4, 1);
        }
        uint freq = x + y;
        uint max_f = max((n - 1u) * 2u, 1u);
        int num = 16 + int((freq * 6u) / max_f);
        return max((base_qstep * num + 8) >> 4, 1);
    }
    return max(base_qstep, 1);
}

inline int chroma_qstep_420_for(int chroma_qstep) {
    return max((chroma_qstep + 1) / 2, 4);
}

// --- Exact 1D orthonormal integer DCT-II (N in {4, 8, 16, 32}) ---

inline int dct_coeff(uint n, uint k, uint idx) {
    if (n == 4u)  return DCT4[k][idx];
    if (n == 8u)  return DCT8[k][idx];
    if (n == 16u) return DCT16[k][idx];
    return DCT32[k][idx];
}

// Zero-spill threadgroup-direct 1D DCT helpers (no thread-private [32] stack arrays!).
// Every accumulation uses exact `long` (int64_t) matching `transform.rs` bit-for-bit.

inline void tg_forward_tx(
    const threadgroup short* residual,
    uint n,
    uint tx,
    threadgroup int* coeffs,
    threadgroup int* tmp,
    uint tid
) {
    uint cnt = n * n;
    if (tx == TX_IDTX) {
        for (uint i = tid; i < cnt; i += 32u) {
            coeffs[i] = int(residual[i]) << GSC_TX_SCALE_SHIFT;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DPCM_H) {
        if (tid < n) {
            uint row = tid * n;
            coeffs[row] = int(residual[row]) << GSC_TX_SCALE_SHIFT;
            for (uint x = 1u; x < n; ++x) {
                coeffs[row + x] = (int(residual[row + x]) - int(residual[row + x - 1u])) << GSC_TX_SCALE_SHIFT;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DPCM_V) {
        if (tid < n) {
            coeffs[tid] = int(residual[tid]) << GSC_TX_SCALE_SHIFT;
            for (uint y = 1u; y < n; ++y) {
                coeffs[y * n + tid] = (int(residual[y * n + tid]) - int(residual[(y - 1u) * n + tid])) << GSC_TX_SCALE_SHIFT;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    uint half_n = n >> 1;
    if (tx == TX_DCT_DCT) {
        if (tid < n) {
            uint row = tid * n;
            for (uint k = 0u; k < n; ++k) {
                // Row pass: |s| <= 1024, |dct| <= 8192, half_n <= 16 => |acc| <= 1.34e8 (always fits int32!)
                int acc = 0;
                if ((k & 1u) == 0u) {
                    for (uint i = 0u; i < half_n; ++i) {
                        int s = int(residual[row + i]) + int(residual[row + (n - 1u - i)]);
                        acc += dct_coeff(n, k, i) * s;
                    }
                } else {
                    for (uint i = 0u; i < half_n; ++i) {
                        int d = int(residual[row + i]) - int(residual[row + (n - 1u - i)]);
                        acc += dct_coeff(n, k, i) * d;
                    }
                }
                tmp[row + k] = round_shift_i32(acc, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < n) {
            int col_lim = (n == 32u) ? 8000 : ((n == 16u) ? 16000 : 32000);
            bool cfit32 = true;
            for (uint i = 0u; i < n; ++i) {
                int v = tmp[i * n + tid];
                if (v <= -col_lim || v >= col_lim) cfit32 = false;
            }
            if (cfit32) {
                for (uint k = 0u; k < n; ++k) {
                    int acc = 0;
                    if ((k & 1u) == 0u) {
                        for (uint i = 0u; i < half_n; ++i) {
                            int s = tmp[i * n + tid] + tmp[(n - 1u - i) * n + tid];
                            acc += dct_coeff(n, k, i) * s;
                        }
                    } else {
                        for (uint i = 0u; i < half_n; ++i) {
                            int d = tmp[i * n + tid] - tmp[(n - 1u - i) * n + tid];
                            acc += dct_coeff(n, k, i) * d;
                        }
                    }
                    coeffs[k * n + tid] = round_shift_i32(acc, GSC_FIX_BITS);
                }
            } else {
                for (uint k = 0u; k < n; ++k) {
                    long acc = 0L;
                    if ((k & 1u) == 0u) {
                        for (uint i = 0u; i < half_n; ++i) {
                            long s = long(tmp[i * n + tid]) + long(tmp[(n - 1u - i) * n + tid]);
                            acc += long(dct_coeff(n, k, i)) * s;
                        }
                    } else {
                        for (uint i = 0u; i < half_n; ++i) {
                            long d = long(tmp[i * n + tid]) - long(tmp[(n - 1u - i) * n + tid]);
                            acc += long(dct_coeff(n, k, i)) * d;
                        }
                    }
                    coeffs[k * n + tid] = round_shift_i64(acc, GSC_FIX_BITS);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_H_DCT) {
        if (tid < n) {
            uint row = tid * n;
            for (uint k = 0u; k < n; ++k) {
                int acc = 0;
                if ((k & 1u) == 0u) {
                    for (uint i = 0u; i < half_n; ++i) {
                        int s = int(residual[row + i]) + int(residual[row + (n - 1u - i)]);
                        acc += dct_coeff(n, k, i) * s;
                    }
                } else {
                    for (uint i = 0u; i < half_n; ++i) {
                        int d = int(residual[row + i]) - int(residual[row + (n - 1u - i)]);
                        acc += dct_coeff(n, k, i) * d;
                    }
                }
                coeffs[row + k] = round_shift_i32(acc, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    // TX_V_DCT
    if (tid < n) {
        for (uint k = 0u; k < n; ++k) {
            int acc = 0;
            if ((k & 1u) == 0u) {
                for (uint i = 0u; i < half_n; ++i) {
                    int s = int(residual[i * n + tid]) + int(residual[(n - 1u - i) * n + tid]);
                    acc += dct_coeff(n, k, i) * s;
                }
            } else {
                for (uint i = 0u; i < half_n; ++i) {
                    int d = int(residual[i * n + tid]) - int(residual[(n - 1u - i) * n + tid]);
                    acc += dct_coeff(n, k, i) * d;
                }
            }
            coeffs[k * n + tid] = round_shift_i32(acc, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tg_inverse_tx(
    const threadgroup int* coeffs,
    uint n,
    uint tx,
    threadgroup short* residual,
    threadgroup int* tmp,
    uint tid
) {
    uint cnt = n * n;
    if (tx == TX_IDTX) {
        for (uint i = tid; i < cnt; i += 32u) {
            residual[i] = short(clamp(round_shift_i64(long(coeffs[i]), GSC_TX_SCALE_SHIFT), -512, 512));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DPCM_H) {
        if (tid < n) {
            uint row = tid * n;
            int acc = round_shift_i64(long(coeffs[row]), GSC_TX_SCALE_SHIFT);
            residual[row] = short(clamp(acc, -512, 512));
            for (uint x = 1u; x < n; ++x) {
                acc += round_shift_i64(long(coeffs[row + x]), GSC_TX_SCALE_SHIFT);
                residual[row + x] = short(clamp(acc, -512, 512));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DPCM_V) {
        if (tid < n) {
            int prev = clamp(round_shift_i64(long(coeffs[tid]), GSC_TX_SCALE_SHIFT), -512, 512);
            residual[tid] = short(prev);
            for (uint y = 1u; y < n; ++y) {
                int v = clamp(prev + round_shift_i64(long(coeffs[y * n + tid]), GSC_TX_SCALE_SHIFT), -512, 512);
                residual[y * n + tid] = short(v);
                prev = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    uint half_n = n >> 1;
    if (tx == TX_DCT_DCT) {
        int max_k = -1;
        bool fit32 = true;
        if (tid < n) {
            for (uint k = 0u; k < n; ++k) {
                int v = coeffs[k * n + tid];
                if (v != 0) {
                    max_k = int(k);
                    if (v <= -30000 || v >= 30000) fit32 = false;
                }
            }
            if (max_k < 0) {
                for (uint i = 0u; i < n; ++i) {
                    tmp[i * n + tid] = 0;
                }
            } else {
                uint k_lim = (uint(max_k) + 2u) & ~1u;
                if (fit32) {
                    for (uint i = 0u; i < half_n; ++i) {
                        int even = 0;
                        int odd  = 0;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += dct_coeff(n, k, i)      * coeffs[k * n + tid];
                            odd  += dct_coeff(n, k + 1u, i) * coeffs[(k + 1u) * n + tid];
                        }
                        tmp[i * n + tid]            = round_shift_i32(even + odd, GSC_FIX_BITS);
                        tmp[(n - 1u - i) * n + tid] = round_shift_i32(even - odd, GSC_FIX_BITS);
                    }
                } else {
                    for (uint i = 0u; i < half_n; ++i) {
                        long even = 0L;
                        long odd  = 0L;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += long(dct_coeff(n, k, i))      * long(coeffs[k * n + tid]);
                            odd  += long(dct_coeff(n, k + 1u, i)) * long(coeffs[(k + 1u) * n + tid]);
                        }
                        tmp[i * n + tid]            = round_shift_i64(even + odd, GSC_FIX_BITS);
                        tmp[(n - 1u - i) * n + tid] = round_shift_i64(even - odd, GSC_FIX_BITS);
                    }
                }
            }
        }
        uint max_col = simd_max((tid < n && max_k >= 0) ? tid : 0u);
        uint col_lim = (max_col + 2u) & ~1u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < n) {
            uint row = tid * n;
            bool rfit32 = true;
            for (uint k = 0u; k < col_lim; ++k) {
                int v = tmp[row + k];
                if (v <= -30000 || v >= 30000) rfit32 = false;
            }
            if (rfit32) {
                for (uint i = 0u; i < half_n; ++i) {
                    int even = 0;
                    int odd  = 0;
                    for (uint k = 0u; k < col_lim; k += 2u) {
                        even += dct_coeff(n, k, i)      * tmp[row + k];
                        odd  += dct_coeff(n, k + 1u, i) * tmp[row + k + 1u];
                    }
                    residual[row + i]            = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (n - 1u - i)] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            } else {
                for (uint i = 0u; i < half_n; ++i) {
                    long even = 0L;
                    long odd  = 0L;
                    for (uint k = 0u; k < col_lim; k += 2u) {
                        even += long(dct_coeff(n, k, i))      * long(tmp[row + k]);
                        odd  += long(dct_coeff(n, k + 1u, i)) * long(tmp[row + k + 1u]);
                    }
                    residual[row + i]            = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (n - 1u - i)] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_H_DCT) {
        if (tid < n) {
            uint row = tid * n;
            int max_k = -1;
            bool fit32 = true;
            for (uint k = 0u; k < n; ++k) {
                int v = coeffs[row + k];
                if (v != 0) {
                    max_k = int(k);
                    if (v <= -30000 || v >= 30000) fit32 = false;
                }
            }
            if (max_k < 0) {
                for (uint i = 0u; i < n; ++i) residual[row + i] = 0;
            } else {
                uint k_lim = (uint(max_k) + 2u) & ~1u;
                if (fit32) {
                    for (uint i = 0u; i < half_n; ++i) {
                        int even = 0;
                        int odd  = 0;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += dct_coeff(n, k, i)      * coeffs[row + k];
                            odd  += dct_coeff(n, k + 1u, i) * coeffs[row + k + 1u];
                        }
                        residual[row + i]            = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                        residual[row + (n - 1u - i)] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    }
                } else {
                    for (uint i = 0u; i < half_n; ++i) {
                        long even = 0L;
                        long odd  = 0L;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += long(dct_coeff(n, k, i))      * long(coeffs[row + k]);
                            odd  += long(dct_coeff(n, k + 1u, i)) * long(coeffs[row + k + 1u]);
                        }
                        residual[row + i]            = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                        residual[row + (n - 1u - i)] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    // TX_V_DCT
    if (tid < n) {
        int max_k = -1;
        bool fit32 = true;
        for (uint k = 0u; k < n; ++k) {
            int v = coeffs[k * n + tid];
            if (v != 0) {
                max_k = int(k);
                if (v <= -30000 || v >= 30000) fit32 = false;
            }
        }
        if (max_k < 0) {
            for (uint i = 0u; i < n; ++i) residual[i * n + tid] = 0;
        } else {
            uint k_lim = (uint(max_k) + 2u) & ~1u;
            if (fit32) {
                for (uint i = 0u; i < half_n; ++i) {
                    int even = 0;
                    int odd  = 0;
                    for (uint k = 0u; k < k_lim; k += 2u) {
                        even += dct_coeff(n, k, i)      * coeffs[k * n + tid];
                        odd  += dct_coeff(n, k + 1u, i) * coeffs[(k + 1u) * n + tid];
                    }
                    residual[i * n + tid]            = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[(n - 1u - i) * n + tid] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            } else {
                for (uint i = 0u; i < half_n; ++i) {
                    long even = 0L;
                    long odd  = 0L;
                    for (uint k = 0u; k < k_lim; k += 2u) {
                        even += long(dct_coeff(n, k, i))      * long(coeffs[k * n + tid]);
                        odd  += long(dct_coeff(n, k + 1u, i)) * long(coeffs[(k + 1u) * n + tid]);
                    }
                    residual[i * n + tid]            = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[(n - 1u - i) * n + tid] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tg_dequant_and_inv_tx_2d(
    device const short* q2d,
    uint n,
    uint tx,
    int qstep,
    threadgroup short* recon_res,
    threadgroup int* dequant,
    threadgroup int* tmp,
    uint tid
) {
    uint cnt = n * n;
    if (tx == TX_DPCM_H) {
        int step_px = max(qstep / GSC_TX_SCALE, 1);
        if (tid < n) {
            uint row = tid * n;
            int pred = 0;
            for (uint x = 0u; x < n; ++x) {
                pred = clamp(pred + int(q2d[row + x]) * step_px, -512, 512);
                recon_res[row + x] = short(pred);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DPCM_V) {
        int step_px = max(qstep / GSC_TX_SCALE, 1);
        if (tid < n) {
            int pred = 0;
            for (uint y = 0u; y < n; ++y) {
                pred = clamp(pred + int(q2d[y * n + tid]) * step_px, -512, 512);
                recon_res[y * n + tid] = short(pred);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    uint local_nz = 0u;
    for (uint pos = tid; pos < cnt; pos += 32u) {
        short q = q2d[pos];
        if (q != 0) {
            local_nz = 1u;
            dequant[pos] = int(q) * coeff_qstep(qstep, n, pos, tx);
        } else {
            dequant[pos] = 0;
        }
    }
    bool any_nz = simd_any(local_nz != 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!any_nz) {
        for (uint pos = tid; pos < cnt; pos += 32u) {
            recon_res[pos] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        tg_inverse_tx(dequant, n, tx, recon_res, tmp, tid);
    }
}

// --- Separable bilinear 2x upsample (codec.rs::upsample_2x_bilinear) ---
// `small` has `sn x sn`, `dst` has `(2*sn) x (2*sn)`, `tmp` has at least `sn * (2*sn)` ints (`<= 512`).

inline void tg_upsample_2x_bilinear(
    const threadgroup short* small_blk,
    uint sn,
    threadgroup short* dst,
    threadgroup int* tmp,
    uint tid
) {
    uint n = sn * 2u;
    uint scnt = sn * sn;
    for (uint i = tid; i < scnt; i += 32u) {
        uint sy = i / sn;
        uint sx = i % sn;
        uint srow = sy * sn;
        uint trow = sy * n;
        int c = int(small_blk[srow + sx]);
        int l = int(small_blk[srow + ((sx > 0u) ? (sx - 1u) : 0u)]);
        int r = int(small_blk[srow + min(sx + 1u, sn - 1u)]);
        tmp[trow + sx * 2u]      = 3 * c + l;
        tmp[trow + sx * 2u + 1u] = 3 * c + r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_out = sn * n;
    for (uint i = tid; i < half_out; i += 32u) {
        uint sy = i / n;
        uint x  = i % n;
        uint r0 = ((sy > 0u) ? (sy - 1u) : 0u) * n;
        uint rc = sy * n;
        uint r1 = min(sy + 1u, sn - 1u) * n;
        int c = tmp[rc + x];
        int v0 = 3 * c + tmp[r0 + x];
        int v1 = 3 * c + tmp[r1 + x];
        dst[(sy * 2u) * n + x]      = short(div_round_i32(v0, 16));
        dst[(sy * 2u + 1u) * n + x] = short(div_round_i32(v1, 16));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// --- 8-tap sharp quarter-pel motion compensation (predict.rs::mc_block_qpel) ---
// `tg_h` needs at least `(n + 7) * n` ints (max 39 * 32 = 1248).

inline int sample_clamped(device const short* plane, int w, int h, int sx, int sy) {
    int cx = clamp(sx, 0, w - 1);
    int cy = clamp(sy, 0, h - 1);
    return int(plane[uint(cy) * uint(w) + uint(cx)]);
}

inline void tg_mc_block_qpel(
    device const short* ref_plane,
    uint width,
    uint height,
    uint x0,
    uint y0,
    uint n,
    int mvx_q,
    int mvy_q,
    uint plane,
    threadgroup short* out_blk,
    threadgroup int* tg_h,
    uint tid
) {
    int w = int(width);
    int h = int(height);
    int ix = int(x0) + (mvx_q >> 2);
    int iy = int(y0) + (mvy_q >> 2);
    uint fx = uint(mvx_q) & 3u;
    uint fy = uint(mvy_q) & 3u;
    uint cnt = n * n;

    if (fx == 0u && fy == 0u) {
        for (uint i = tid; i < cnt; i += 32u) {
            int r = int(i / n);
            int c = int(i % n);
            out_blk[i] = short(sample_clamped(ref_plane, w, h, ix + c, iy + r));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (fy == 0u) {
        for (uint i = tid; i < cnt; i += 32u) {
            int r = int(i / n);
            int c = int(i % n);
            int sx = ix + c;
            int sy = iy + r;
            int acc = 0;
            for (int t = 0; t < 8; ++t) {
                acc += QPEL_TAPS[fx][t] * sample_clamped(ref_plane, w, h, sx + t - 3, sy);
            }
            out_blk[i] = short(clamp_plane_val((acc + 32) >> 6, plane));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (fx == 0u) {
        for (uint i = tid; i < cnt; i += 32u) {
            int r = int(i / n);
            int c = int(i % n);
            int sx = ix + c;
            int sy = iy + r;
            int acc = 0;
            for (int t = 0; t < 8; ++t) {
                acc += QPEL_TAPS[fy][t] * sample_clamped(ref_plane, w, h, sx, sy + t - 3);
            }
            out_blk[i] = short(clamp_plane_val((acc + 32) >> 6, plane));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    // Separable 2D 8-tap: horizontal into `tg_h[(n + 7) * n]`, then vertical.
    uint tmp_cnt = (n + 7u) * n;
    for (uint i = tid; i < tmp_cnt; i += 32u) {
        int r = int(i / n);
        int c = int(i % n);
        int sy = iy + r - 3;
        int sx = ix + c;
        int acc = 0;
        for (int t = 0; t < 8; ++t) {
            acc += QPEL_TAPS[fx][t] * sample_clamped(ref_plane, w, h, sx + t - 3, sy);
        }
        tg_h[i] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < cnt; i += 32u) {
        uint r = i / n;
        uint c = i % n;
        int acc = 0;
        for (uint t = 0u; t < 8u; ++t) {
            acc += QPEL_TAPS[fy][t] * tg_h[(r + t) * n + c];
        }
        out_blk[i] = short(clamp_plane_val((acc + 2048) >> 12, plane));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// --- Coarse-to-fine intra prediction (predict.rs::predict_coarse_block) ---

inline int sample_coarse(device const short* coarse_plane, uint cw, uint ch, int bx, int by) {
    int cx = clamp(bx, 0, int(cw) - 1);
    int cy = clamp(by, 0, int(ch) - 1);
    return int(coarse_plane[uint(cy) * cw + uint(cx)]);
}

inline void tg_predict_coarse_block(
    device const short* coarse_plane,
    uint cw,
    uint ch,
    uint plane,
    uint x0,
    uint y0,
    uint n,
    uint mode,
    threadgroup short* pred,
    uint tid
) {
    uint cnt = n * n;
    for (uint i = tid; i < cnt; i += 32u) {
        uint ly = i / n;
        uint lx = i % n;
        int bx = int((x0 + lx) / 8u);
        int by = int((y0 + ly) / 8u);
        uint px = lx & 7u;
        uint py = ly & 7u;
        int cc = sample_coarse(coarse_plane, cw, ch, bx, by);
        int v = cc;
        if (mode == INTRA_COARSE_SMOOTH) {
            int iy0 = (py < 4u) ? -1 : 0;
            int iy1 = (py < 4u) ?  0 : 1;
            int wy1 = (py < 4u) ? (9 + 2 * int(py)) : (2 * int(py) - 7);
            int wy0 = 16 - wy1;
            int ix0 = (px < 4u) ? -1 : 0;
            int ix1 = (px < 4u) ?  0 : 1;
            int wx1 = (px < 4u) ? (9 + 2 * int(px)) : (2 * int(px) - 7);
            int wx0 = 16 - wx1;
            int g00 = sample_coarse(coarse_plane, cw, ch, bx + ix0, by + iy0);
            int g01 = sample_coarse(coarse_plane, cw, ch, bx + ix1, by + iy0);
            int g10 = sample_coarse(coarse_plane, cw, ch, bx + ix0, by + iy1);
            int g11 = sample_coarse(coarse_plane, cw, ch, bx + ix1, by + iy1);
            int top = g00 * wx0 + g01 * wx1;
            int bot = g10 * wx0 + g11 * wx1;
            v = (top * wy0 + bot * wy1 + 128) >> 8;
        } else if (mode == INTRA_COARSE_HORIZ) {
            if (px < 4u) {
                int cl = sample_coarse(coarse_plane, cw, ch, bx - 1, by);
                int w = 9 + 2 * int(px);
                v = (cl * (16 - w) + cc * w + 8) >> 4;
            } else {
                int cr = sample_coarse(coarse_plane, cw, ch, bx + 1, by);
                int w = 2 * int(px) - 7;
                v = (cc * (16 - w) + cr * w + 8) >> 4;
            }
        } else if (mode == INTRA_COARSE_VERT) {
            if (py < 4u) {
                int ct = sample_coarse(coarse_plane, cw, ch, bx, by - 1);
                int w = 9 + 2 * int(py);
                v = (ct * (16 - w) + cc * w + 8) >> 4;
            } else {
                int cb = sample_coarse(coarse_plane, cw, ch, bx, by + 1);
                int w = 2 * int(py) - 7;
                v = (cc * (16 - w) + cb * w + 8) >> 4;
            }
        } else if (mode == INTRA_COARSE_DIAG_DR) {
            int d = int(px + py) - 7;
            if (d < 0) {
                int ctl = sample_coarse(coarse_plane, cw, ch, bx - 1, by - 1);
                int w = -d;
                v = (cc * (16 - w) + ctl * w + 8) >> 4;
            } else {
                int cbr = sample_coarse(coarse_plane, cw, ch, bx + 1, by + 1);
                int w = d;
                v = (cc * (16 - w) + cbr * w + 8) >> 4;
            }
        } else if (mode == INTRA_COARSE_DIAG_DL) {
            int d = int(px) - int(py);
            if (d > 0) {
                int ctr = sample_coarse(coarse_plane, cw, ch, bx + 1, by - 1);
                int w = d;
                v = (cc * (16 - w) + ctr * w + 8) >> 4;
            } else {
                int cbl = sample_coarse(coarse_plane, cw, ch, bx - 1, by + 1);
                int w = -d;
                v = (cc * (16 - w) + cbl * w + 8) >> 4;
            }
        }
        pred[i] = short(clamp_plane_val(v, plane));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// --- 4-sided Checkerboard Intra Prediction (predict.rs::CheckerBorders & predict_checker_nxn) ---

struct CheckerBordersTG {
    uint n;
    uint has_top;
    uint has_bot;
    uint has_left;
    uint has_right;
    short top[32];
    short bot[32];
    short left[32];
    short right[32];
    short coarse_dc;
    short dc_val;
};

inline void tg_gather_checker_borders(
    device const short* recon,
    uint width,
    uint height,
    device const uchar* ready,
    uint bw,
    uint bh,
    uint bx,
    uint by,
    uint n,
    short coarse_dc,
    threadgroup CheckerBordersTG& cb,
    uint tid
) {
    if (tid == 0u) {
        uint nb = n / 8u;
        uint x0 = bx * 8u;
        uint y0 = by * 8u;
        bool ht = (by > 0u);
        if (ht) {
            for (uint d = 0u; d < nb; ++d) {
                if (bx + d >= bw || ready[(by - 1u) * bw + (bx + d)] == 0u) { ht = false; break; }
            }
        }
        bool hb = (by + nb < bh) && (y0 + n < height);
        if (hb) {
            for (uint d = 0u; d < nb; ++d) {
                if (bx + d >= bw || ready[(by + nb) * bw + (bx + d)] == 0u) { hb = false; break; }
            }
        }
        bool hl = (bx > 0u);
        if (hl) {
            for (uint d = 0u; d < nb; ++d) {
                if (by + d >= bh || ready[(by + d) * bw + (bx - 1u)] == 0u) { hl = false; break; }
            }
        }
        bool hr = (bx + nb < bw) && (x0 + n < width);
        if (hr) {
            for (uint d = 0u; d < nb; ++d) {
                if (by + d >= bh || ready[(by + d) * bw + (bx + nb)] == 0u) { hr = false; break; }
            }
        }
        cb.n = n;
        cb.has_top = ht ? 1u : 0u;
        cb.has_bot = hb ? 1u : 0u;
        cb.has_left = hl ? 1u : 0u;
        cb.has_right = hr ? 1u : 0u;
        cb.coarse_dc = coarse_dc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32u) {
        uint x0 = bx * 8u;
        uint y0 = by * 8u;
        short tv = cb.coarse_dc;
        short bv = cb.coarse_dc;
        short lv = cb.coarse_dc;
        short rv = cb.coarse_dc;
        if (tid < n) {
            if (cb.has_top != 0u) {
                uint xx = min(x0 + tid, width - 1u);
                tv = recon[(y0 - 1u) * width + xx];
            }
            if (cb.has_bot != 0u) {
                uint yy = min(y0 + n, height - 1u);
                uint xx = min(x0 + tid, width - 1u);
                bv = recon[yy * width + xx];
            }
            if (cb.has_left != 0u) {
                uint yy = min(y0 + tid, height - 1u);
                lv = recon[yy * width + (x0 - 1u)];
            }
            if (cb.has_right != 0u) {
                uint xx = min(x0 + n, width - 1u);
                uint yy = min(y0 + tid, height - 1u);
                rv = recon[yy * width + xx];
            }
        }
        if (cb.has_top == 0u && cb.has_bot != 0u) tv = bv;
        else if (cb.has_bot == 0u && cb.has_top != 0u) bv = tv;
        if (cb.has_left == 0u && cb.has_right != 0u) lv = rv;
        else if (cb.has_right == 0u && cb.has_left != 0u) rv = lv;

        cb.top[tid]   = tv;
        cb.bot[tid]   = bv;
        cb.left[tid]  = lv;
        cb.right[tid] = rv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tg_predict_checker_nxn(
    threadgroup CheckerBordersTG& cb,
    uint plane,
    uint mode,
    threadgroup short* pred,
    uint tid
) {
    uint n = cb.n;
    uint cnt = n * n;
    int den = int(n + 1u);

    if (mode == INTRA_CHECKER_DC) {
        int local_sum = 0;
        if (tid < n) {
            if (cb.has_top != 0u)   local_sum += int(cb.top[tid]);
            if (cb.has_bot != 0u)   local_sum += int(cb.bot[tid]);
            if (cb.has_left != 0u)  local_sum += int(cb.left[tid]);
            if (cb.has_right != 0u) local_sum += int(cb.right[tid]);
        }
        int total_sum = simd_sum(local_sum);
        int total_cnt = int(cb.has_top + cb.has_bot + cb.has_left + cb.has_right) * int(n);
        short dc = (total_cnt > 0)
            ? short(clamp_plane_val(div_round_i32(total_sum, total_cnt), plane))
            : cb.coarse_dc;
        for (uint i = tid; i < cnt; i += 32u) {
            pred[i] = dc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }

    bool has_h = (cb.has_left != 0u) || (cb.has_right != 0u);
    bool has_v = (cb.has_top != 0u) || (cb.has_bot != 0u);

    for (uint i = tid; i < cnt; i += 32u) {
        uint y = i / n;
        uint x = i % n;
        int v = int(cb.coarse_dc);
        if (mode == INTRA_CHECKER_PLANAR) {
            int wt = int(n - y);
            int wb = int(y + 1u);
            int wl = int(n - x);
            int wr = int(x + 1u);
            int lv = int(cb.left[y]);
            int rv = int(cb.right[y]);
            int tv = int(cb.top[x]);
            int bv = int(cb.bot[x]);
            if (has_h && has_v) {
                v = div_round_i32((lv * wl + rv * wr) + (tv * wt + bv * wb), den * 2);
            } else if (has_h) {
                v = div_round_i32(lv * wl + rv * wr, den);
            } else if (has_v) {
                v = div_round_i32(tv * wt + bv * wb, den);
            }
        } else if (mode == INTRA_CHECKER_HORIZ) {
            int wl = int(n - x);
            int wr = int(x + 1u);
            v = div_round_i32(int(cb.left[y]) * wl + int(cb.right[y]) * wr, den);
        } else if (mode == INTRA_CHECKER_VERT) {
            int wt = int(n - y);
            int wb = int(y + 1u);
            v = div_round_i32(int(cb.top[x]) * wt + int(cb.bot[x]) * wb, den);
        } else if (mode == INTRA_CHECKER_LEFT) {
            pred[i] = cb.left[y];
            continue;
        } else if (mode == INTRA_CHECKER_TOP) {
            pred[i] = cb.top[x];
            continue;
        }
        pred[i] = short(clamp_plane_val(v, plane));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
