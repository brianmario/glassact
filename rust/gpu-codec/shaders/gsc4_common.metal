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

// Exact frequency-weighting numerator index into {14, 16, 17, 18, 19, 20, 21, 22}
// Matches `16 + (freq * 6) / ((N - 1) * 2)` for AC and `14` for DC (`freq == 0`).
constant uchar FREQ_NUM_VAL[8] = { 14, 16, 17, 18, 19, 20, 21, 22 };
constant uchar FREQ_IDX_4[7]   = { 0, 2, 3, 4, 5, 6, 7 };
constant uchar FREQ_IDX_8[15]  = { 0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7 };
constant uchar FREQ_IDX_16[31] = {
    0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 7
};
constant uchar FREQ_IDX_32[63] = {
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
    6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7
};

template <uint N>
inline uint freq_idx_t(uint gx, uint gy) {
    uint f = gx + gy;
    if (N == 4u)  return uint(FREQ_IDX_4[f]);
    if (N == 8u)  return uint(FREQ_IDX_8[f]);
    if (N == 16u) return uint(FREQ_IDX_16[f]);
    return uint(FREQ_IDX_32[f]);
}

inline int coeff_qstep_from_idx(int base_qstep, uint fidx) {
    return max((base_qstep * int(FREQ_NUM_VAL[fidx]) + 8) >> 4, 1);
}

inline int coeff_qstep(int base_qstep, uint n, uint pos, uint tx) {
    if (tx == TX_IDTX || tx == TX_DPCM_H || tx == TX_DPCM_V) {
        return max(base_qstep / GSC_TX_SCALE, 1) * GSC_TX_SCALE;
    }
    if (tx == TX_DCT_DCT) {
        uint fidx;
        if (n == 4u)       fidx = freq_idx_t<4u>(pos & 3u, pos >> 2);
        else if (n == 8u)  fidx = freq_idx_t<8u>(pos & 7u, pos >> 3);
        else if (n == 16u) fidx = freq_idx_t<16u>(pos & 15u, pos >> 4);
        else               fidx = freq_idx_t<32u>(pos & 31u, pos >> 5);
        return coeff_qstep_from_idx(base_qstep, fidx);
    }
    return max(base_qstep, 1);
}

inline int chroma_qstep_420_for(int chroma_qstep) {
    return max((chroma_qstep + 1) / 2, 4);
}

// --- Multi-SIMD Threadgroup Reduction Helpers (TG in {32, 64, 128}; 0 overhead when TG == 32) ---
// Every helper with TG > 32 uses `red[0..23]` (96 B) and ends with a trailing barrier so
// consecutive calls are 100% free of WAR hazards on `red`.

template <uint TG>
inline bool tg_reduce_any(bool v, threadgroup uint* red, uint tid) {
    bool s = simd_any(v);
    if (TG == 32u) return s;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) red[sg] = s ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint r = red[0] | red[1];
    if (TG >= 128u) r |= red[2] | red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r != 0u;
}

template <uint TG>
inline uint tg_reduce_max_u32(uint v, threadgroup uint* red, uint tid) {
    uint s = simd_max(v);
    if (TG == 32u) return s;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint m = max(red[0], red[1]);
    if (TG >= 128u) m = max(m, max(red[2], red[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return m;
}

template <uint TG>
inline uint tg_reduce_sum_u32(uint v, threadgroup uint* red, uint tid) {
    uint s = simd_sum(v);
    if (TG == 32u) return s;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) red[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = red[0] + red[1];
    if (TG >= 128u) t += red[2] + red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

template <uint TG>
inline float tg_reduce_sum_f32(float v, threadgroup uint* red, uint tid) {
    float s = simd_sum(v);
    if (TG == 32u) return s;
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) red[sg] = as_type<uint>(s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = as_type<float>(red[0]) + as_type<float>(red[1]);
    if (TG >= 128u) t += as_type<float>(red[2]) + as_type<float>(red[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

template <uint TG>
inline void tg_reduce_sum2_f32(
    float v0, float v1,
    thread float& o0, thread float& o1,
    threadgroup uint* red, uint tid
) {
    float s0 = simd_sum(v0), s1 = simd_sum(v1);
    if (TG == 32u) { o0 = s0; o1 = s1; return; }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        red[sg] = as_type<uint>(s0);
        red[4u + sg] = as_type<uint>(s1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t0 = as_type<float>(red[0]) + as_type<float>(red[1]);
    float t1 = as_type<float>(red[4]) + as_type<float>(red[5]);
    if (TG >= 128u) {
        t0 += as_type<float>(red[2]) + as_type<float>(red[3]);
        t1 += as_type<float>(red[6]) + as_type<float>(red[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o0 = t0; o1 = t1;
}

template <uint TG>
inline void tg_reduce_sum3_u32(
    uint v0, uint v1, uint v2,
    thread uint& o0, thread uint& o1, thread uint& o2,
    threadgroup uint* red, uint tid
) {
    uint s0 = simd_sum(v0), s1 = simd_sum(v1), s2 = simd_sum(v2);
    if (TG == 32u) { o0 = s0; o1 = s1; o2 = s2; return; }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        red[sg] = s0;
        red[4u + sg] = s1;
        red[8u + sg] = s2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t0 = red[0] + red[1], t1 = red[4] + red[5], t2 = red[8] + red[9];
    if (TG >= 128u) {
        t0 += red[2] + red[3];
        t1 += red[6] + red[7];
        t2 += red[10] + red[11];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o0 = t0; o1 = t1; o2 = t2;
}

template <uint TG>
inline void tg_reduce_sum4_f32(
    float v0, float v1, float v2, float v3,
    thread float& o0, thread float& o1, thread float& o2, thread float& o3,
    threadgroup uint* red, uint tid
) {
    float s0 = simd_sum(v0), s1 = simd_sum(v1), s2 = simd_sum(v2), s3 = simd_sum(v3);
    if (TG == 32u) { o0 = s0; o1 = s1; o2 = s2; o3 = s3; return; }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        red[sg]       = as_type<uint>(s0);
        red[4u + sg]  = as_type<uint>(s1);
        red[8u + sg]  = as_type<uint>(s2);
        red[12u + sg] = as_type<uint>(s3);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t0 = as_type<float>(red[0])  + as_type<float>(red[1]);
    float t1 = as_type<float>(red[4])  + as_type<float>(red[5]);
    float t2 = as_type<float>(red[8])  + as_type<float>(red[9]);
    float t3 = as_type<float>(red[12]) + as_type<float>(red[13]);
    if (TG >= 128u) {
        t0 += as_type<float>(red[2])  + as_type<float>(red[3]);
        t1 += as_type<float>(red[6])  + as_type<float>(red[7]);
        t2 += as_type<float>(red[10]) + as_type<float>(red[11]);
        t3 += as_type<float>(red[14]) + as_type<float>(red[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o0 = t0; o1 = t1; o2 = t2; o3 = t3;
}

template <uint TG>
inline void tg_reduce_sum6_u32(
    uint v0, uint v1, uint v2, uint v3, uint v4, uint v5,
    thread uint out[6],
    threadgroup uint* red, uint tid
) {
    uint s0 = simd_sum(v0), s1 = simd_sum(v1), s2 = simd_sum(v2);
    uint s3 = simd_sum(v3), s4 = simd_sum(v4), s5 = simd_sum(v5);
    if (TG == 32u) {
        out[0] = s0; out[1] = s1; out[2] = s2;
        out[3] = s3; out[4] = s4; out[5] = s5;
        return;
    }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        red[sg]       = s0; red[4u + sg]  = s1; red[8u + sg]  = s2;
        red[12u + sg] = s3; red[16u + sg] = s4; red[20u + sg] = s5;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t0 = red[0]  + red[1],  t1 = red[4]  + red[5],  t2 = red[8]  + red[9];
    uint t3 = red[12] + red[13], t4 = red[16] + red[17], t5 = red[20] + red[21];
    if (TG >= 128u) {
        t0 += red[2]  + red[3];  t1 += red[6]  + red[7];  t2 += red[10] + red[11];
        t3 += red[14] + red[15]; t4 += red[18] + red[19]; t5 += red[22] + red[23];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[0] = t0; out[1] = t1; out[2] = t2;
    out[3] = t3; out[4] = t4; out[5] = t5;
}

template <uint TG>
inline void tg_reduce_sum6_i32(
    int v0, int v1, int v2, int v3, int v4, int v5,
    thread int& o0, thread int& o1, thread int& o2,
    thread int& o3, thread int& o4, thread int& o5,
    threadgroup uint* red, uint tid
) {
    int s0 = simd_sum(v0), s1 = simd_sum(v1), s2 = simd_sum(v2);
    int s3 = simd_sum(v3), s4 = simd_sum(v4), s5 = simd_sum(v5);
    if (TG == 32u) {
        o0 = s0; o1 = s1; o2 = s2; o3 = s3; o4 = s4; o5 = s5;
        return;
    }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        red[sg]       = as_type<uint>(s0); red[4u + sg]  = as_type<uint>(s1); red[8u + sg]  = as_type<uint>(s2);
        red[12u + sg] = as_type<uint>(s3); red[16u + sg] = as_type<uint>(s4); red[20u + sg] = as_type<uint>(s5);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int t0 = as_type<int>(red[0])  + as_type<int>(red[1]);
    int t1 = as_type<int>(red[4])  + as_type<int>(red[5]);
    int t2 = as_type<int>(red[8])  + as_type<int>(red[9]);
    int t3 = as_type<int>(red[12]) + as_type<int>(red[13]);
    int t4 = as_type<int>(red[16]) + as_type<int>(red[17]);
    int t5 = as_type<int>(red[20]) + as_type<int>(red[21]);
    if (TG >= 128u) {
        t0 += as_type<int>(red[2])  + as_type<int>(red[3]);
        t1 += as_type<int>(red[6])  + as_type<int>(red[7]);
        t2 += as_type<int>(red[10]) + as_type<int>(red[11]);
        t3 += as_type<int>(red[14]) + as_type<int>(red[15]);
        t4 += as_type<int>(red[18]) + as_type<int>(red[19]);
        t5 += as_type<int>(red[22]) + as_type<int>(red[23]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o0 = t0; o1 = t1; o2 = t2; o3 = t3; o4 = t4; o5 = t5;
}

template <uint TG>
inline int tg_broadcast_i32(int v_l0, threadgroup uint* red, uint tid) {
    if (TG == 32u) return simd_broadcast_first(v_l0);
    if (tid == 0u) red[0] = as_type<uint>(v_l0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int out = as_type<int>(red[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

// --- Exact 1D orthonormal integer DCT-II (N in {4, 8, 16, 32}) ---

template <uint N>
inline int dct_coeff_t(uint k, uint idx) {
    if (N == 4u)  return DCT4[k][idx];
    if (N == 8u)  return DCT8[k][idx];
    if (N == 16u) return DCT16[k][idx];
    return DCT32[k][idx];
}

// Compile-time size-specialized, multi-SIMD parallel (TG in {32, 64, 128}), bit-exact 2D forward transform.
template <uint N, uint TG = 32u>
inline void tg_forward_tx_t(
    const threadgroup short* residual,
    uint tx,
    threadgroup int* coeffs,
    threadgroup int* tmp,
    uint tid
) {
    constexpr uint CNT = N * N;
    constexpr uint HALF_N = N >> 1;
    if (tx == TX_IDTX) {
        for (uint i = tid; i < CNT; i += TG) {
            coeffs[i] = int(residual[i]) << GSC_TX_SCALE_SHIFT;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DPCM_H) {
        if (tid < N) {
            uint row = tid * N;
            coeffs[row] = int(residual[row]) << GSC_TX_SCALE_SHIFT;
            for (uint x = 1u; x < N; ++x) {
                coeffs[row + x] = (int(residual[row + x]) - int(residual[row + x - 1u])) << GSC_TX_SCALE_SHIFT;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DPCM_V) {
        if (tid < N) {
            coeffs[tid] = int(residual[tid]) << GSC_TX_SCALE_SHIFT;
            for (uint y = 1u; y < N; ++y) {
                coeffs[y * N + tid] = (int(residual[y * N + tid]) - int(residual[(y - 1u) * N + tid])) << GSC_TX_SCALE_SHIFT;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DCT_DCT) {
        if (N == 4u) {
            if (tid < 16u) {
                uint r = tid >> 2;
                uint k = tid & 3u;
                uint row = r * 4u;
                int a0 = int(residual[row]);
                int a1 = int(residual[row + 1u]);
                int a2 = int(residual[row + 2u]);
                int a3 = int(residual[row + 3u]);
                int acc = ((k & 1u) == 0u)
                    ? (DCT4[k][0] * (a0 + a3) + DCT4[k][1] * (a1 + a2))
                    : (DCT4[k][0] * (a0 - a3) + DCT4[k][1] * (a1 - a2));
                tmp[row + k] = round_shift_i32(acc, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int res_v = 0;
            uint c = tid >> 2;
            uint k = tid & 3u;
            if (tid < 16u) {
                int b0 = tmp[c];
                int b1 = tmp[4u + c];
                int b2 = tmp[8u + c];
                int b3 = tmp[12u + c];
                int lim = 32000;
                if (abs(b0) < lim && abs(b1) < lim && abs(b2) < lim && abs(b3) < lim) {
                    int acc = ((k & 1u) == 0u)
                        ? (DCT4[k][0] * (b0 + b3) + DCT4[k][1] * (b1 + b2))
                        : (DCT4[k][0] * (b0 - b3) + DCT4[k][1] * (b1 - b2));
                    res_v = round_shift_i32(acc, GSC_FIX_BITS);
                } else {
                    long acc = ((k & 1u) == 0u)
                        ? (long(DCT4[k][0]) * (long(b0) + long(b3)) + long(DCT4[k][1]) * (long(b1) + long(b2)))
                        : (long(DCT4[k][0]) * (long(b0) - long(b3)) + long(DCT4[k][1]) * (long(b1) - long(b2)));
                    res_v = round_shift_i64(acc, GSC_FIX_BITS);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16u) {
                coeffs[k * 4u + c] = res_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
        if (N == 8u) {
            if (TG >= 64u) {
                if (tid < 64u) {
                    uint r = tid >> 3;
                    uint k = tid & 7u;
                    uint row = r * 8u;
                    int a0 = int(residual[row]),      a7 = int(residual[row + 7u]);
                    int a1 = int(residual[row + 1u]), a6 = int(residual[row + 6u]);
                    int a2 = int(residual[row + 2u]), a5 = int(residual[row + 5u]);
                    int a3 = int(residual[row + 3u]), a4 = int(residual[row + 4u]);
                    int acc = ((k & 1u) == 0u)
                        ? (DCT8[k][0] * (a0 + a7) + DCT8[k][1] * (a1 + a6) + DCT8[k][2] * (a2 + a5) + DCT8[k][3] * (a3 + a4))
                        : (DCT8[k][0] * (a0 - a7) + DCT8[k][1] * (a1 - a6) + DCT8[k][2] * (a2 - a5) + DCT8[k][3] * (a3 - a4));
                    tmp[row + k] = round_shift_i32(acc, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0;
                uint c = tid >> 3;
                uint k = tid & 7u;
                if (tid < 64u) {
                    b0 = tmp[c];       b7 = tmp[56u + c];
                    b1 = tmp[8u + c];  b6 = tmp[48u + c];
                    b2 = tmp[16u + c]; b5 = tmp[40u + c];
                    b3 = tmp[24u + c]; b4 = tmp[32u + c];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < 64u) {
                    int mx = max(max(max(abs(b0), abs(b7)), max(abs(b1), abs(b6))),
                                 max(max(abs(b2), abs(b5)), max(abs(b3), abs(b4))));
                    if (mx < 32000) {
                        int acc = ((k & 1u) == 0u)
                            ? (DCT8[k][0] * (b0 + b7) + DCT8[k][1] * (b1 + b6) + DCT8[k][2] * (b2 + b5) + DCT8[k][3] * (b3 + b4))
                            : (DCT8[k][0] * (b0 - b7) + DCT8[k][1] * (b1 - b6) + DCT8[k][2] * (b2 - b5) + DCT8[k][3] * (b3 - b4));
                        coeffs[k * 8u + c] = round_shift_i32(acc, GSC_FIX_BITS);
                    } else {
                        long acc = ((k & 1u) == 0u)
                            ? (long(DCT8[k][0]) * (long(b0) + long(b7)) + long(DCT8[k][1]) * (long(b1) + long(b6))
                             + long(DCT8[k][2]) * (long(b2) + long(b5)) + long(DCT8[k][3]) * (long(b3) + long(b4)))
                            : (long(DCT8[k][0]) * (long(b0) - long(b7)) + long(DCT8[k][1]) * (long(b1) - long(b6))
                             + long(DCT8[k][2]) * (long(b2) - long(b5)) + long(DCT8[k][3]) * (long(b3) - long(b4)));
                        coeffs[k * 8u + c] = round_shift_i64(acc, GSC_FIX_BITS);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                return;
            }
            uint r = tid >> 2;
            uint k0 = (tid & 3u) << 1;
            uint row = r * 8u;
            int a0 = int(residual[row]),      a7 = int(residual[row + 7u]);
            int a1 = int(residual[row + 1u]), a6 = int(residual[row + 6u]);
            int a2 = int(residual[row + 2u]), a5 = int(residual[row + 5u]);
            int a3 = int(residual[row + 3u]), a4 = int(residual[row + 4u]);
            int acc_e = DCT8[k0][0] * (a0 + a7) + DCT8[k0][1] * (a1 + a6)
                      + DCT8[k0][2] * (a2 + a5) + DCT8[k0][3] * (a3 + a4);
            int acc_o = DCT8[k0 + 1u][0] * (a0 - a7) + DCT8[k0 + 1u][1] * (a1 - a6)
                      + DCT8[k0 + 1u][2] * (a2 - a5) + DCT8[k0 + 1u][3] * (a3 - a4);
            tmp[row + k0]      = round_shift_i32(acc_e, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            tmp[row + k0 + 1u] = round_shift_i32(acc_o, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint c = r;
            int b0 = tmp[c],        b7 = tmp[56u + c];
            int b1 = tmp[8u + c],   b6 = tmp[48u + c];
            int b2 = tmp[16u + c],  b5 = tmp[40u + c];
            int b3 = tmp[24u + c],  b4 = tmp[32u + c];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int mx = max(max(max(abs(b0), abs(b7)), max(abs(b1), abs(b6))),
                         max(max(abs(b2), abs(b5)), max(abs(b3), abs(b4))));
            if (mx < 32000) {
                int ce = DCT8[k0][0] * (b0 + b7) + DCT8[k0][1] * (b1 + b6)
                       + DCT8[k0][2] * (b2 + b5) + DCT8[k0][3] * (b3 + b4);
                int co = DCT8[k0 + 1u][0] * (b0 - b7) + DCT8[k0 + 1u][1] * (b1 - b6)
                       + DCT8[k0 + 1u][2] * (b2 - b5) + DCT8[k0 + 1u][3] * (b3 - b4);
                coeffs[k0 * 8u + c]        = round_shift_i32(ce, GSC_FIX_BITS);
                coeffs[(k0 + 1u) * 8u + c] = round_shift_i32(co, GSC_FIX_BITS);
            } else {
                long ce = long(DCT8[k0][0]) * (long(b0) + long(b7)) + long(DCT8[k0][1]) * (long(b1) + long(b6))
                        + long(DCT8[k0][2]) * (long(b2) + long(b5)) + long(DCT8[k0][3]) * (long(b3) + long(b4));
                long co = long(DCT8[k0 + 1u][0]) * (long(b0) - long(b7)) + long(DCT8[k0 + 1u][1]) * (long(b1) - long(b6))
                        + long(DCT8[k0 + 1u][2]) * (long(b2) - long(b5)) + long(DCT8[k0 + 1u][3]) * (long(b3) - long(b4));
                coeffs[k0 * 8u + c]        = round_shift_i64(ce, GSC_FIX_BITS);
                coeffs[(k0 + 1u) * 8u + c] = round_shift_i64(co, GSC_FIX_BITS);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
        if (N == 16u) {
            constexpr uint R_SHIFT = (TG == 32u) ? 1u : ((TG == 64u) ? 2u : 3u);
            constexpr uint K_MASK = (1u << R_SHIFT) - 1u;
            constexpr uint K_CHUNK = 16u >> R_SHIFT;
            uint r = tid >> R_SHIFT;
            uint kh = (tid & K_MASK) * K_CHUNK;
            uint row = r * 16u;
            int s[8], d[8];
            for (uint i = 0u; i < 8u; ++i) {
                int lo = int(residual[row + i]);
                int hi = int(residual[row + (15u - i)]);
                s[i] = lo + hi;
                d[i] = lo - hi;
            }
            #pragma clang loop unroll(disable)
            for (uint k = kh; k < kh + K_CHUNK; k += 2u) {
                int ae = 0, ao = 0;
                for (uint i = 0u; i < 8u; ++i) {
                    ae += DCT16[k][i] * s[i];
                    ao += DCT16[k + 1u][i] * d[i];
                }
                tmp[row + k]      = round_shift_i32(ae, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
                tmp[row + k + 1u] = round_shift_i32(ao, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint c = r;
            int mx = 0;
            for (uint i = 0u; i < 8u; ++i) {
                int lo = tmp[i * 16u + c];
                int hi = tmp[(15u - i) * 16u + c];
                mx = max(mx, max(abs(lo), abs(hi)));
                s[i] = lo + hi;
                d[i] = lo - hi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (mx < 16000) {
                #pragma clang loop unroll(disable)
                for (uint k = kh; k < kh + K_CHUNK; k += 2u) {
                    int ae = 0, ao = 0;
                    for (uint i = 0u; i < 8u; ++i) {
                        ae += DCT16[k][i] * s[i];
                        ao += DCT16[k + 1u][i] * d[i];
                    }
                    coeffs[k * 16u + c]        = round_shift_i32(ae, GSC_FIX_BITS);
                    coeffs[(k + 1u) * 16u + c] = round_shift_i32(ao, GSC_FIX_BITS);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint k = kh; k < kh + K_CHUNK; k += 2u) {
                    long ae = 0L, ao = 0L;
                    for (uint i = 0u; i < 8u; ++i) {
                        ae += long(DCT16[k][i]) * long(s[i]);
                        ao += long(DCT16[k + 1u][i]) * long(d[i]);
                    }
                    coeffs[k * 16u + c]        = round_shift_i64(ae, GSC_FIX_BITS);
                    coeffs[(k + 1u) * 16u + c] = round_shift_i64(ao, GSC_FIX_BITS);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
        // N == 32
        {
            constexpr uint R_SHIFT = (TG == 32u) ? 0u : ((TG == 64u) ? 1u : 2u);
            constexpr uint K_MASK = (1u << R_SHIFT) - 1u;
            constexpr uint K_CHUNK = 32u >> R_SHIFT;
            uint r = tid >> R_SHIFT;
            uint kh = (tid & K_MASK) * K_CHUNK;
            uint row = r * 32u;
            int s[16], d[16];
            for (uint i = 0u; i < 16u; ++i) {
                int lo = int(residual[row + i]);
                int hi = int(residual[row + (31u - i)]);
                s[i] = lo + hi;
                d[i] = lo - hi;
            }
            #pragma clang loop unroll(disable)
            for (uint k = kh; k < kh + K_CHUNK; k += 2u) {
                int ae = 0, ao = 0;
                for (uint i = 0u; i < 16u; ++i) {
                    ae += DCT32[k][i] * s[i];
                    ao += DCT32[k + 1u][i] * d[i];
                }
                tmp[row + k]      = round_shift_i32(ae, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
                tmp[row + k + 1u] = round_shift_i32(ao, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint c = r;
            int mx = 0;
            for (uint i = 0u; i < 16u; ++i) {
                int lo = tmp[i * 32u + c];
                int hi = tmp[(31u - i) * 32u + c];
                mx = max(mx, max(abs(lo), abs(hi)));
                s[i] = lo + hi;
                d[i] = lo - hi;
            }
            if (TG > 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (mx < 15500) {
                #pragma clang loop unroll(disable)
                for (uint k = kh; k < kh + K_CHUNK; k += 2u) {
                    int ae = 0, ao = 0;
                    for (uint i = 0u; i < 16u; ++i) {
                        ae += DCT32[k][i] * s[i];
                        ao += DCT32[k + 1u][i] * d[i];
                    }
                    coeffs[k * 32u + c]        = round_shift_i32(ae, GSC_FIX_BITS);
                    coeffs[(k + 1u) * 32u + c] = round_shift_i32(ao, GSC_FIX_BITS);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint k = kh; k < kh + K_CHUNK; k += 2u) {
                    long ae = 0L, ao = 0L;
                    for (uint i = 0u; i < 16u; ++i) {
                        ae += long(DCT32[k][i]) * long(s[i]);
                        ao += long(DCT32[k + 1u][i]) * long(d[i]);
                    }
                    coeffs[k * 32u + c]        = round_shift_i64(ae, GSC_FIX_BITS);
                    coeffs[(k + 1u) * 32u + c] = round_shift_i64(ao, GSC_FIX_BITS);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
    }
    if (tx == TX_H_DCT) {
        if (N == 8u) {
            if (TG >= 64u) {
                if (tid < 64u) {
                    uint r = tid >> 3;
                    uint k = tid & 7u;
                    uint row = r * 8u;
                    int a0 = int(residual[row]),      a7 = int(residual[row + 7u]);
                    int a1 = int(residual[row + 1u]), a6 = int(residual[row + 6u]);
                    int a2 = int(residual[row + 2u]), a5 = int(residual[row + 5u]);
                    int a3 = int(residual[row + 3u]), a4 = int(residual[row + 4u]);
                    int acc = ((k & 1u) == 0u)
                        ? (DCT8[k][0] * (a0 + a7) + DCT8[k][1] * (a1 + a6) + DCT8[k][2] * (a2 + a5) + DCT8[k][3] * (a3 + a4))
                        : (DCT8[k][0] * (a0 - a7) + DCT8[k][1] * (a1 - a6) + DCT8[k][2] * (a2 - a5) + DCT8[k][3] * (a3 - a4));
                    coeffs[row + k] = round_shift_i32(acc, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
                }
            } else {
                uint r = tid >> 2;
                uint k0 = (tid & 3u) << 1;
                uint row = r * 8u;
                int a0 = int(residual[row]),      a7 = int(residual[row + 7u]);
                int a1 = int(residual[row + 1u]), a6 = int(residual[row + 6u]);
                int a2 = int(residual[row + 2u]), a5 = int(residual[row + 5u]);
                int a3 = int(residual[row + 3u]), a4 = int(residual[row + 4u]);
                int ae = DCT8[k0][0] * (a0 + a7) + DCT8[k0][1] * (a1 + a6)
                       + DCT8[k0][2] * (a2 + a5) + DCT8[k0][3] * (a3 + a4);
                int ao = DCT8[k0 + 1u][0] * (a0 - a7) + DCT8[k0 + 1u][1] * (a1 - a6)
                       + DCT8[k0 + 1u][2] * (a2 - a5) + DCT8[k0 + 1u][3] * (a3 - a4);
                coeffs[row + k0]      = round_shift_i32(ae, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
                coeffs[row + k0 + 1u] = round_shift_i32(ao, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            }
        } else if (N == 16u) {
            constexpr uint R_SHIFT = (TG == 32u) ? 1u : ((TG == 64u) ? 2u : 3u);
            constexpr uint K_MASK = (1u << R_SHIFT) - 1u;
            constexpr uint K_CHUNK = 16u >> R_SHIFT;
            uint r = tid >> R_SHIFT;
            uint kh = (tid & K_MASK) * K_CHUNK;
            uint row = r * 16u;
            int s[8], d[8];
            for (uint i = 0u; i < 8u; ++i) {
                int lo = int(residual[row + i]);
                int hi = int(residual[row + (15u - i)]);
                s[i] = lo + hi;
                d[i] = lo - hi;
            }
            #pragma clang loop unroll(disable)
            for (uint k = kh; k < kh + K_CHUNK; k += 2u) {
                int ae = 0, ao = 0;
                for (uint i = 0u; i < 8u; ++i) {
                    ae += DCT16[k][i] * s[i];
                    ao += DCT16[k + 1u][i] * d[i];
                }
                coeffs[row + k]      = round_shift_i32(ae, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
                coeffs[row + k + 1u] = round_shift_i32(ao, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            }
        } else if (N == 32u && TG > 32u) {
            constexpr uint R_SHIFT = (TG == 64u) ? 1u : 2u;
            constexpr uint K_MASK = (1u << R_SHIFT) - 1u;
            constexpr uint K_CHUNK = 32u >> R_SHIFT;
            uint r = tid >> R_SHIFT;
            uint kh = (tid & K_MASK) * K_CHUNK;
            uint row = r * 32u;
            int s[16], d[16];
            for (uint i = 0u; i < 16u; ++i) {
                int lo = int(residual[row + i]);
                int hi = int(residual[row + (31u - i)]);
                s[i] = lo + hi;
                d[i] = lo - hi;
            }
            #pragma clang loop unroll(disable)
            for (uint k = kh; k < kh + K_CHUNK; k += 2u) {
                int ae = 0, ao = 0;
                for (uint i = 0u; i < 16u; ++i) {
                    ae += DCT32[k][i] * s[i];
                    ao += DCT32[k + 1u][i] * d[i];
                }
                coeffs[row + k]      = round_shift_i32(ae, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
                coeffs[row + k + 1u] = round_shift_i32(ao, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            }
        } else if (tid < N) {
            uint row = tid * N;
            int s[HALF_N], d[HALF_N];
            for (uint i = 0u; i < HALF_N; ++i) {
                int lo = int(residual[row + i]);
                int hi = int(residual[row + (N - 1u - i)]);
                s[i] = lo + hi;
                d[i] = lo - hi;
            }
            #pragma clang loop unroll(disable)
            for (uint k = 0u; k < N; k += 2u) {
                int ae = 0, ao = 0;
                for (uint i = 0u; i < HALF_N; ++i) {
                    ae += dct_coeff_t<N>(k, i) * s[i];
                    ao += dct_coeff_t<N>(k + 1u, i) * d[i];
                }
                coeffs[row + k]      = round_shift_i32(ae, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
                coeffs[row + k + 1u] = round_shift_i32(ao, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    // TX_V_DCT
    if (N == 8u) {
        if (TG >= 64u) {
            if (tid < 64u) {
                uint c = tid >> 3;
                uint k = tid & 7u;
                int a0 = int(residual[c]),        a7 = int(residual[56u + c]);
                int a1 = int(residual[8u + c]),   a6 = int(residual[48u + c]);
                int a2 = int(residual[16u + c]),  a5 = int(residual[40u + c]);
                int a3 = int(residual[24u + c]),  a4 = int(residual[32u + c]);
                int acc = ((k & 1u) == 0u)
                    ? (DCT8[k][0] * (a0 + a7) + DCT8[k][1] * (a1 + a6) + DCT8[k][2] * (a2 + a5) + DCT8[k][3] * (a3 + a4))
                    : (DCT8[k][0] * (a0 - a7) + DCT8[k][1] * (a1 - a6) + DCT8[k][2] * (a2 - a5) + DCT8[k][3] * (a3 - a4));
                coeffs[k * 8u + c] = round_shift_i32(acc, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            }
        } else {
            uint c = tid >> 2;
            uint k0 = (tid & 3u) << 1;
            int a0 = int(residual[c]),        a7 = int(residual[56u + c]);
            int a1 = int(residual[8u + c]),   a6 = int(residual[48u + c]);
            int a2 = int(residual[16u + c]),  a5 = int(residual[40u + c]);
            int a3 = int(residual[24u + c]),  a4 = int(residual[32u + c]);
            int ae = DCT8[k0][0] * (a0 + a7) + DCT8[k0][1] * (a1 + a6)
                   + DCT8[k0][2] * (a2 + a5) + DCT8[k0][3] * (a3 + a4);
            int ao = DCT8[k0 + 1u][0] * (a0 - a7) + DCT8[k0 + 1u][1] * (a1 - a6)
                   + DCT8[k0 + 1u][2] * (a2 - a5) + DCT8[k0 + 1u][3] * (a3 - a4);
            coeffs[k0 * 8u + c]        = round_shift_i32(ae, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            coeffs[(k0 + 1u) * 8u + c] = round_shift_i32(ao, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
        }
    } else if (N == 16u) {
        constexpr uint R_SHIFT = (TG == 32u) ? 1u : ((TG == 64u) ? 2u : 3u);
        constexpr uint K_MASK = (1u << R_SHIFT) - 1u;
        constexpr uint K_CHUNK = 16u >> R_SHIFT;
        uint c = tid >> R_SHIFT;
        uint kh = (tid & K_MASK) * K_CHUNK;
        int s[8], d[8];
        for (uint i = 0u; i < 8u; ++i) {
            int lo = int(residual[i * 16u + c]);
            int hi = int(residual[(15u - i) * 16u + c]);
            s[i] = lo + hi;
            d[i] = lo - hi;
        }
        #pragma clang loop unroll(disable)
        for (uint k = kh; k < kh + K_CHUNK; k += 2u) {
            int ae = 0, ao = 0;
            for (uint i = 0u; i < 8u; ++i) {
                ae += DCT16[k][i] * s[i];
                ao += DCT16[k + 1u][i] * d[i];
            }
            coeffs[k * 16u + c]        = round_shift_i32(ae, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            coeffs[(k + 1u) * 16u + c] = round_shift_i32(ao, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
        }
    } else if (N == 32u && TG > 32u) {
        constexpr uint R_SHIFT = (TG == 64u) ? 1u : 2u;
        constexpr uint K_MASK = (1u << R_SHIFT) - 1u;
        constexpr uint K_CHUNK = 32u >> R_SHIFT;
        uint c = tid >> R_SHIFT;
        uint kh = (tid & K_MASK) * K_CHUNK;
        int s[16], d[16];
        for (uint i = 0u; i < 16u; ++i) {
            int lo = int(residual[i * 32u + c]);
            int hi = int(residual[(31u - i) * 32u + c]);
            s[i] = lo + hi;
            d[i] = lo - hi;
        }
        #pragma clang loop unroll(disable)
        for (uint k = kh; k < kh + K_CHUNK; k += 2u) {
            int ae = 0, ao = 0;
            for (uint i = 0u; i < 16u; ++i) {
                ae += DCT32[k][i] * s[i];
                ao += DCT32[k + 1u][i] * d[i];
            }
            coeffs[k * 32u + c]        = round_shift_i32(ae, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            coeffs[(k + 1u) * 32u + c] = round_shift_i32(ao, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
        }
    } else if (tid < N) {
        int s[HALF_N], d[HALF_N];
        for (uint i = 0u; i < HALF_N; ++i) {
            int lo = int(residual[i * N + tid]);
            int hi = int(residual[(N - 1u - i) * N + tid]);
            s[i] = lo + hi;
            d[i] = lo - hi;
        }
        #pragma clang loop unroll(disable)
        for (uint k = 0u; k < N; k += 2u) {
            int ae = 0, ao = 0;
            for (uint i = 0u; i < HALF_N; ++i) {
                ae += dct_coeff_t<N>(k, i) * s[i];
                ao += dct_coeff_t<N>(k + 1u, i) * d[i];
            }
            coeffs[k * N + tid]        = round_shift_i32(ae, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
            coeffs[(k + 1u) * N + tid] = round_shift_i32(ao, GSC_FIX_BITS - GSC_TX_SCALE_SHIFT);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tg_forward_tx(
    const threadgroup short* residual,
    uint n,
    uint tx,
    threadgroup int* coeffs,
    threadgroup int* tmp,
    uint tid
) {
    if (n == 4u)       tg_forward_tx_t<4u>(residual, tx, coeffs, tmp, tid);
    else if (n == 8u)  tg_forward_tx_t<8u>(residual, tx, coeffs, tmp, tid);
    else if (n == 16u) tg_forward_tx_t<16u>(residual, tx, coeffs, tmp, tid);
    else               tg_forward_tx_t<32u>(residual, tx, coeffs, tmp, tid);
}

// Compile-time size-specialized, multi-SIMD parallel (TG in {32, 64, 128}), bit-exact 2D inverse transform.
template <uint N, uint TG>
inline void tg_inverse_tx_mt(
    const threadgroup int* coeffs,
    uint tx,
    threadgroup short* residual,
    threadgroup int* tmp,
    threadgroup uint* tg_red,
    uint tid
) {
    constexpr uint CNT = N * N;
    constexpr uint HALF_N = N >> 1;
    if (tx == TX_IDTX) {
        for (uint i = tid; i < CNT; i += TG) {
            residual[i] = short(clamp(round_shift_i64(long(coeffs[i]), GSC_TX_SCALE_SHIFT), -512, 512));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DPCM_H) {
        if (tid < N) {
            uint row = tid * N;
            int acc = round_shift_i64(long(coeffs[row]), GSC_TX_SCALE_SHIFT);
            residual[row] = short(clamp(acc, -512, 512));
            for (uint x = 1u; x < N; ++x) {
                acc += round_shift_i64(long(coeffs[row + x]), GSC_TX_SCALE_SHIFT);
                residual[row + x] = short(clamp(acc, -512, 512));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DPCM_V) {
        if (tid < N) {
            int prev = clamp(round_shift_i64(long(coeffs[tid]), GSC_TX_SCALE_SHIFT), -512, 512);
            residual[tid] = short(prev);
            for (uint y = 1u; y < N; ++y) {
                int v = clamp(prev + round_shift_i64(long(coeffs[y * N + tid]), GSC_TX_SCALE_SHIFT), -512, 512);
                residual[y * N + tid] = short(v);
                prev = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DCT_DCT) {
        if (N == 4u) {
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            uint c = tid >> 1;
            uint i = tid & 1u;
            if (tid < 8u) {
                c0 = coeffs[c]; c1 = coeffs[4u + c]; c2 = coeffs[8u + c]; c3 = coeffs[12u + c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 8u) {
                int mx = max(max(abs(c0), abs(c1)), max(abs(c2), abs(c3)));
                if (mx < 30000) {
                    int even = DCT4[0][i] * c0 + DCT4[2][i] * c2;
                    int odd  = DCT4[1][i] * c1 + DCT4[3][i] * c3;
                    tmp[i * 4u + c]        = round_shift_i32(even + odd, GSC_FIX_BITS);
                    tmp[(3u - i) * 4u + c] = round_shift_i32(even - odd, GSC_FIX_BITS);
                } else {
                    long even = long(DCT4[0][i]) * long(c0) + long(DCT4[2][i]) * long(c2);
                    long odd  = long(DCT4[1][i]) * long(c1) + long(DCT4[3][i]) * long(c3);
                    tmp[i * 4u + c]        = round_shift_i64(even + odd, GSC_FIX_BITS);
                    tmp[(3u - i) * 4u + c] = round_shift_i64(even - odd, GSC_FIX_BITS);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 8u) {
                uint r = tid >> 1;
                uint ii = tid & 1u;
                uint row = r * 4u;
                int t0 = tmp[row], t1 = tmp[row + 1u], t2 = tmp[row + 2u], t3 = tmp[row + 3u];
                int mx = max(max(abs(t0), abs(t1)), max(abs(t2), abs(t3)));
                if (mx < 30000) {
                    int even = DCT4[0][ii] * t0 + DCT4[2][ii] * t2;
                    int odd  = DCT4[1][ii] * t1 + DCT4[3][ii] * t3;
                    residual[row + ii]        = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (3u - ii)] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                } else {
                    long even = long(DCT4[0][ii]) * long(t0) + long(DCT4[2][ii]) * long(t2);
                    long odd  = long(DCT4[1][ii]) * long(t1) + long(DCT4[3][ii]) * long(t3);
                    residual[row + ii]        = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (3u - ii)] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
        if (N == 8u) {
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0, c5 = 0, c6 = 0, c7 = 0;
            uint c = tid >> 2;
            uint i = tid & 3u;
            if (tid < 32u) {
                c0 = coeffs[c];        c1 = coeffs[8u + c];  c2 = coeffs[16u + c]; c3 = coeffs[24u + c];
                c4 = coeffs[32u + c];  c5 = coeffs[40u + c]; c6 = coeffs[48u + c]; c7 = coeffs[56u + c];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 32u) {
                int mx = max(max(max(abs(c0), abs(c1)), max(abs(c2), abs(c3))),
                             max(max(abs(c4), abs(c5)), max(abs(c6), abs(c7))));
                if (mx < 30000) {
                    int even = DCT8[0][i] * c0 + DCT8[2][i] * c2 + DCT8[4][i] * c4 + DCT8[6][i] * c6;
                    int odd  = DCT8[1][i] * c1 + DCT8[3][i] * c3 + DCT8[5][i] * c5 + DCT8[7][i] * c7;
                    tmp[i * 8u + c]        = round_shift_i32(even + odd, GSC_FIX_BITS);
                    tmp[(7u - i) * 8u + c] = round_shift_i32(even - odd, GSC_FIX_BITS);
                } else {
                    long even = long(DCT8[0][i]) * long(c0) + long(DCT8[2][i]) * long(c2)
                              + long(DCT8[4][i]) * long(c4) + long(DCT8[6][i]) * long(c6);
                    long odd  = long(DCT8[1][i]) * long(c1) + long(DCT8[3][i]) * long(c3)
                              + long(DCT8[5][i]) * long(c5) + long(DCT8[7][i]) * long(c7);
                    tmp[i * 8u + c]        = round_shift_i64(even + odd, GSC_FIX_BITS);
                    tmp[(7u - i) * 8u + c] = round_shift_i64(even - odd, GSC_FIX_BITS);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < 32u) {
                uint row = c * 8u;
                int t0 = tmp[row],      t1 = tmp[row + 1u], t2 = tmp[row + 2u], t3 = tmp[row + 3u];
                int t4 = tmp[row + 4u], t5 = tmp[row + 5u], t6 = tmp[row + 6u], t7 = tmp[row + 7u];
                int rmx = max(max(max(abs(t0), abs(t1)), max(abs(t2), abs(t3))),
                              max(max(abs(t4), abs(t5)), max(abs(t6), abs(t7))));
                if (rmx < 30000) {
                    int even = DCT8[0][i] * t0 + DCT8[2][i] * t2 + DCT8[4][i] * t4 + DCT8[6][i] * t6;
                    int odd  = DCT8[1][i] * t1 + DCT8[3][i] * t3 + DCT8[5][i] * t5 + DCT8[7][i] * t7;
                    residual[row + i]        = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (7u - i)] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                } else {
                    long even = long(DCT8[0][i]) * long(t0) + long(DCT8[2][i]) * long(t2)
                              + long(DCT8[4][i]) * long(t4) + long(DCT8[6][i]) * long(t6);
                    long odd  = long(DCT8[1][i]) * long(t1) + long(DCT8[3][i]) * long(t3)
                              + long(DCT8[5][i]) * long(t5) + long(DCT8[7][i]) * long(t7);
                    residual[row + i]        = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (7u - i)] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
        if (N == 16u) {
            constexpr uint C_SHIFT = (TG == 32u) ? 1u : ((TG == 64u) ? 2u : 3u);
            constexpr uint I_MASK = (1u << C_SHIFT) - 1u;
            constexpr uint I_CHUNK = 8u >> C_SHIFT;
            uint c = tid >> C_SHIFT;
            uint ih = (tid & I_MASK) * I_CHUNK;
            int cv[16];
            int max_k = -1;
            bool fit32 = true;
            for (uint k = 0u; k < 16u; ++k) {
                int v = coeffs[k * 16u + c];
                cv[k] = v;
                if (v != 0) {
                    max_k = int(k);
                    if (v <= -30000 || v >= 30000) fit32 = false;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (max_k < 0) {
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    tmp[i * 16u + c] = 0;
                    tmp[(15u - i) * 16u + c] = 0;
                }
            } else {
                uint k_lim = (uint(max_k) + 2u) & ~1u;
                if (fit32) {
                    #pragma clang loop unroll(disable)
                    for (uint i = ih; i < ih + I_CHUNK; ++i) {
                        int even = 0, odd = 0;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += DCT16[k][i]      * cv[k];
                            odd  += DCT16[k + 1u][i] * cv[k + 1u];
                        }
                        tmp[i * 16u + c]         = round_shift_i32(even + odd, GSC_FIX_BITS);
                        tmp[(15u - i) * 16u + c] = round_shift_i32(even - odd, GSC_FIX_BITS);
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (uint i = ih; i < ih + I_CHUNK; ++i) {
                        long even = 0L, odd = 0L;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += long(DCT16[k][i])      * long(cv[k]);
                            odd  += long(DCT16[k + 1u][i]) * long(cv[k + 1u]);
                        }
                        tmp[i * 16u + c]         = round_shift_i64(even + odd, GSC_FIX_BITS);
                        tmp[(15u - i) * 16u + c] = round_shift_i64(even - odd, GSC_FIX_BITS);
                    }
                }
            }
            uint max_col = tg_reduce_max_u32<TG>((max_k >= 0) ? c : 0u, tg_red, tid);
            uint col_lim = (max_col + 2u) & ~1u;
            if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);

            uint row = c * 16u;
            bool rfit32 = true;
            for (uint k = 0u; k < col_lim; ++k) {
                int v = tmp[row + k];
                cv[k] = v;
                if (v <= -30000 || v >= 30000) rfit32 = false;
            }
            if (rfit32) {
                #pragma clang loop unroll(disable)
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    int even = 0, odd = 0;
                    for (uint k = 0u; k < col_lim; k += 2u) {
                        even += DCT16[k][i]      * cv[k];
                        odd  += DCT16[k + 1u][i] * cv[k + 1u];
                    }
                    residual[row + i]         = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (15u - i)] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    long even = 0L, odd = 0L;
                    for (uint k = 0u; k < col_lim; k += 2u) {
                        even += long(DCT16[k][i])      * long(cv[k]);
                        odd  += long(DCT16[k + 1u][i]) * long(cv[k + 1u]);
                    }
                    residual[row + i]         = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (15u - i)] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
        // N == 32 (4-SIMD 4x parallel when TG == 128!)
        {
            constexpr uint C_SHIFT = (TG == 32u) ? 0u : ((TG == 64u) ? 1u : 2u);
            constexpr uint I_MASK = (1u << C_SHIFT) - 1u;
            constexpr uint I_CHUNK = 16u >> C_SHIFT;
            uint c = tid >> C_SHIFT;
            uint ih = (tid & I_MASK) * I_CHUNK;
            int cv[32];
            int max_k = -1;
            bool fit32 = true;
            for (uint k = 0u; k < 32u; ++k) {
                int v = coeffs[k * 32u + c];
                cv[k] = v;
                if (v != 0) {
                    max_k = int(k);
                    if (v <= -30000 || v >= 30000) fit32 = false;
                }
            }
            if (TG > 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
            if (max_k < 0) {
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    tmp[i * 32u + c] = 0;
                    tmp[(31u - i) * 32u + c] = 0;
                }
            } else {
                uint k_lim = (uint(max_k) + 2u) & ~1u;
                if (fit32) {
                    #pragma clang loop unroll(disable)
                    for (uint i = ih; i < ih + I_CHUNK; ++i) {
                        int even = 0, odd = 0;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += DCT32[k][i]      * cv[k];
                            odd  += DCT32[k + 1u][i] * cv[k + 1u];
                        }
                        tmp[i * 32u + c]         = round_shift_i32(even + odd, GSC_FIX_BITS);
                        tmp[(31u - i) * 32u + c] = round_shift_i32(even - odd, GSC_FIX_BITS);
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (uint i = ih; i < ih + I_CHUNK; ++i) {
                        long even = 0L, odd = 0L;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += long(DCT32[k][i])      * long(cv[k]);
                            odd  += long(DCT32[k + 1u][i]) * long(cv[k + 1u]);
                        }
                        tmp[i * 32u + c]         = round_shift_i64(even + odd, GSC_FIX_BITS);
                        tmp[(31u - i) * 32u + c] = round_shift_i64(even - odd, GSC_FIX_BITS);
                    }
                }
            }
            uint max_col = tg_reduce_max_u32<TG>((max_k >= 0) ? c : 0u, tg_red, tid);
            uint col_lim = (max_col + 2u) & ~1u;
            if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
            uint row = c * 32u;
            bool rfit32 = true;
            for (uint k = 0u; k < col_lim; ++k) {
                int v = tmp[row + k];
                cv[k] = v;
                if (v <= -30000 || v >= 30000) rfit32 = false;
            }
            if (rfit32) {
                #pragma clang loop unroll(disable)
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    int even = 0, odd = 0;
                    for (uint k = 0u; k < col_lim; k += 2u) {
                        even += DCT32[k][i]      * cv[k];
                        odd  += DCT32[k + 1u][i] * cv[k + 1u];
                    }
                    residual[row + i]         = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (31u - i)] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    long even = 0L, odd = 0L;
                    for (uint k = 0u; k < col_lim; k += 2u) {
                        even += long(DCT32[k][i])      * long(cv[k]);
                        odd  += long(DCT32[k + 1u][i]) * long(cv[k + 1u]);
                    }
                    residual[row + i]         = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (31u - i)] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            return;
        }
    }
    if (tx == TX_H_DCT) {
        if (N == 8u) {
            if (tid < 32u) {
                uint r = tid >> 2;
                uint i = tid & 3u;
                uint row = r * 8u;
                int c0 = coeffs[row],      c1 = coeffs[row + 1u], c2 = coeffs[row + 2u], c3 = coeffs[row + 3u];
                int c4 = coeffs[row + 4u], c5 = coeffs[row + 5u], c6 = coeffs[row + 6u], c7 = coeffs[row + 7u];
                int mx = max(max(max(abs(c0), abs(c1)), max(abs(c2), abs(c3))),
                             max(max(abs(c4), abs(c5)), max(abs(c6), abs(c7))));
                if (mx < 30000) {
                    int even = DCT8[0][i] * c0 + DCT8[2][i] * c2 + DCT8[4][i] * c4 + DCT8[6][i] * c6;
                    int odd  = DCT8[1][i] * c1 + DCT8[3][i] * c3 + DCT8[5][i] * c5 + DCT8[7][i] * c7;
                    residual[row + i]        = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (7u - i)] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                } else {
                    long even = long(DCT8[0][i]) * long(c0) + long(DCT8[2][i]) * long(c2)
                              + long(DCT8[4][i]) * long(c4) + long(DCT8[6][i]) * long(c6);
                    long odd  = long(DCT8[1][i]) * long(c1) + long(DCT8[3][i]) * long(c3)
                              + long(DCT8[5][i]) * long(c5) + long(DCT8[7][i]) * long(c7);
                    residual[row + i]        = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[row + (7u - i)] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            }
        } else if (N == 16u) {
            constexpr uint C_SHIFT = (TG == 32u) ? 1u : ((TG == 64u) ? 2u : 3u);
            constexpr uint I_MASK = (1u << C_SHIFT) - 1u;
            constexpr uint I_CHUNK = 8u >> C_SHIFT;
            uint r = tid >> C_SHIFT;
            uint ih = (tid & I_MASK) * I_CHUNK;
            uint row = r * 16u;
            int cv[16];
            int max_k = -1;
            bool fit32 = true;
            for (uint k = 0u; k < 16u; ++k) {
                int v = coeffs[row + k];
                cv[k] = v;
                if (v != 0) {
                    max_k = int(k);
                    if (v <= -30000 || v >= 30000) fit32 = false;
                }
            }
            if (max_k < 0) {
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    residual[row + i] = 0;
                    residual[row + (15u - i)] = 0;
                }
            } else {
                uint k_lim = (uint(max_k) + 2u) & ~1u;
                if (fit32) {
                    #pragma clang loop unroll(disable)
                    for (uint i = ih; i < ih + I_CHUNK; ++i) {
                        int even = 0, odd = 0;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += DCT16[k][i]      * cv[k];
                            odd  += DCT16[k + 1u][i] * cv[k + 1u];
                        }
                        residual[row + i]         = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                        residual[row + (15u - i)] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (uint i = ih; i < ih + I_CHUNK; ++i) {
                        long even = 0L, odd = 0L;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += long(DCT16[k][i])      * long(cv[k]);
                            odd  += long(DCT16[k + 1u][i]) * long(cv[k + 1u]);
                        }
                        residual[row + i]         = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                        residual[row + (15u - i)] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    }
                }
            }
        } else if (N == 32u && TG > 32u) {
            constexpr uint C_SHIFT = (TG == 64u) ? 1u : 2u;
            constexpr uint I_MASK = (1u << C_SHIFT) - 1u;
            constexpr uint I_CHUNK = 16u >> C_SHIFT;
            uint r = tid >> C_SHIFT;
            uint ih = (tid & I_MASK) * I_CHUNK;
            uint row = r * 32u;
            int cv[32];
            int max_k = -1;
            bool fit32 = true;
            for (uint k = 0u; k < 32u; ++k) {
                int v = coeffs[row + k];
                cv[k] = v;
                if (v != 0) {
                    max_k = int(k);
                    if (v <= -30000 || v >= 30000) fit32 = false;
                }
            }
            if (max_k < 0) {
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    residual[row + i] = 0;
                    residual[row + (31u - i)] = 0;
                }
            } else {
                uint k_lim = (uint(max_k) + 2u) & ~1u;
                if (fit32) {
                    #pragma clang loop unroll(disable)
                    for (uint i = ih; i < ih + I_CHUNK; ++i) {
                        int even = 0, odd = 0;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += DCT32[k][i]      * cv[k];
                            odd  += DCT32[k + 1u][i] * cv[k + 1u];
                        }
                        residual[row + i]         = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                        residual[row + (31u - i)] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (uint i = ih; i < ih + I_CHUNK; ++i) {
                        long even = 0L, odd = 0L;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += long(DCT32[k][i])      * long(cv[k]);
                            odd  += long(DCT32[k + 1u][i]) * long(cv[k + 1u]);
                        }
                        residual[row + i]         = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                        residual[row + (31u - i)] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    }
                }
            }
        } else if (tid < N) {
            uint row = tid * N;
            int cv[N];
            int max_k = -1;
            bool fit32 = true;
            for (uint k = 0u; k < N; ++k) {
                int v = coeffs[row + k];
                cv[k] = v;
                if (v != 0) {
                    max_k = int(k);
                    if (v <= -30000 || v >= 30000) fit32 = false;
                }
            }
            if (max_k < 0) {
                for (uint i = 0u; i < N; ++i) residual[row + i] = 0;
            } else {
                uint k_lim = (uint(max_k) + 2u) & ~1u;
                if (fit32) {
                    #pragma clang loop unroll(disable)
                    for (uint i = 0u; i < HALF_N; ++i) {
                        int even = 0, odd = 0;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += dct_coeff_t<N>(k, i)      * cv[k];
                            odd  += dct_coeff_t<N>(k + 1u, i) * cv[k + 1u];
                        }
                        residual[row + i]            = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                        residual[row + (N - 1u - i)] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    }
                } else {
                    #pragma clang loop unroll(disable)
                    for (uint i = 0u; i < HALF_N; ++i) {
                        long even = 0L, odd = 0L;
                        for (uint k = 0u; k < k_lim; k += 2u) {
                            even += long(dct_coeff_t<N>(k, i))      * long(cv[k]);
                            odd  += long(dct_coeff_t<N>(k + 1u, i)) * long(cv[k + 1u]);
                        }
                        residual[row + i]            = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                        residual[row + (N - 1u - i)] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    // TX_V_DCT
    if (N == 8u) {
        if (tid < 32u) {
            uint c = tid >> 2;
            uint i = tid & 3u;
            int c0 = coeffs[c],        c1 = coeffs[8u + c],  c2 = coeffs[16u + c], c3 = coeffs[24u + c];
            int c4 = coeffs[32u + c],  c5 = coeffs[40u + c], c6 = coeffs[48u + c], c7 = coeffs[56u + c];
            int mx = max(max(max(abs(c0), abs(c1)), max(abs(c2), abs(c3))),
                         max(max(abs(c4), abs(c5)), max(abs(c6), abs(c7))));
            if (mx < 30000) {
                int even = DCT8[0][i] * c0 + DCT8[2][i] * c2 + DCT8[4][i] * c4 + DCT8[6][i] * c6;
                int odd  = DCT8[1][i] * c1 + DCT8[3][i] * c3 + DCT8[5][i] * c5 + DCT8[7][i] * c7;
                residual[i * 8u + c]        = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                residual[(7u - i) * 8u + c] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
            } else {
                long even = long(DCT8[0][i]) * long(c0) + long(DCT8[2][i]) * long(c2)
                          + long(DCT8[4][i]) * long(c4) + long(DCT8[6][i]) * long(c6);
                long odd  = long(DCT8[1][i]) * long(c1) + long(DCT8[3][i]) * long(c3)
                          + long(DCT8[5][i]) * long(c5) + long(DCT8[7][i]) * long(c7);
                residual[i * 8u + c]        = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                residual[(7u - i) * 8u + c] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
            }
        }
    } else if (N == 16u) {
        constexpr uint C_SHIFT = (TG == 32u) ? 1u : ((TG == 64u) ? 2u : 3u);
        constexpr uint I_MASK = (1u << C_SHIFT) - 1u;
        constexpr uint I_CHUNK = 8u >> C_SHIFT;
        uint c = tid >> C_SHIFT;
        uint ih = (tid & I_MASK) * I_CHUNK;
        int cv[16];
        int max_k = -1;
        bool fit32 = true;
        for (uint k = 0u; k < 16u; ++k) {
            int v = coeffs[k * 16u + c];
            cv[k] = v;
            if (v != 0) {
                max_k = int(k);
                if (v <= -30000 || v >= 30000) fit32 = false;
            }
        }
        if (max_k < 0) {
            for (uint i = ih; i < ih + I_CHUNK; ++i) {
                residual[i * 16u + c] = 0;
                residual[(15u - i) * 16u + c] = 0;
            }
        } else {
            uint k_lim = (uint(max_k) + 2u) & ~1u;
            if (fit32) {
                #pragma clang loop unroll(disable)
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    int even = 0, odd = 0;
                    for (uint k = 0u; k < k_lim; k += 2u) {
                        even += DCT16[k][i]      * cv[k];
                        odd  += DCT16[k + 1u][i] * cv[k + 1u];
                    }
                    residual[i * 16u + c]         = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[(15u - i) * 16u + c] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    long even = 0L, odd = 0L;
                    for (uint k = 0u; k < k_lim; k += 2u) {
                        even += long(DCT16[k][i])      * long(cv[k]);
                        odd  += long(DCT16[k + 1u][i]) * long(cv[k + 1u]);
                    }
                    residual[i * 16u + c]         = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[(15u - i) * 16u + c] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            }
        }
    } else if (N == 32u && TG > 32u) {
        constexpr uint C_SHIFT = (TG == 64u) ? 1u : 2u;
        constexpr uint I_MASK = (1u << C_SHIFT) - 1u;
        constexpr uint I_CHUNK = 16u >> C_SHIFT;
        uint c = tid >> C_SHIFT;
        uint ih = (tid & I_MASK) * I_CHUNK;
        int cv[32];
        int max_k = -1;
        bool fit32 = true;
        for (uint k = 0u; k < 32u; ++k) {
            int v = coeffs[k * 32u + c];
            cv[k] = v;
            if (v != 0) {
                max_k = int(k);
                if (v <= -30000 || v >= 30000) fit32 = false;
            }
        }
        if (max_k < 0) {
            for (uint i = ih; i < ih + I_CHUNK; ++i) {
                residual[i * 32u + c] = 0;
                residual[(31u - i) * 32u + c] = 0;
            }
        } else {
            uint k_lim = (uint(max_k) + 2u) & ~1u;
            if (fit32) {
                #pragma clang loop unroll(disable)
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    int even = 0, odd = 0;
                    for (uint k = 0u; k < k_lim; k += 2u) {
                        even += DCT32[k][i]      * cv[k];
                        odd  += DCT32[k + 1u][i] * cv[k + 1u];
                    }
                    residual[i * 32u + c]         = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[(31u - i) * 32u + c] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint i = ih; i < ih + I_CHUNK; ++i) {
                    long even = 0L, odd = 0L;
                    for (uint k = 0u; k < k_lim; k += 2u) {
                        even += long(DCT32[k][i])      * long(cv[k]);
                        odd  += long(DCT32[k + 1u][i]) * long(cv[k + 1u]);
                    }
                    residual[i * 32u + c]         = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[(31u - i) * 32u + c] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            }
        }
    } else if (tid < N) {
        int cv[N];
        int max_k = -1;
        bool fit32 = true;
        for (uint k = 0u; k < N; ++k) {
            int v = coeffs[k * N + tid];
            cv[k] = v;
            if (v != 0) {
                max_k = int(k);
                if (v <= -30000 || v >= 30000) fit32 = false;
            }
        }
        if (max_k < 0) {
            for (uint i = 0u; i < N; ++i) residual[i * N + tid] = 0;
        } else {
            uint k_lim = (uint(max_k) + 2u) & ~1u;
            if (fit32) {
                #pragma clang loop unroll(disable)
                for (uint i = 0u; i < HALF_N; ++i) {
                    int even = 0, odd = 0;
                    for (uint k = 0u; k < k_lim; k += 2u) {
                        even += dct_coeff_t<N>(k, i)      * cv[k];
                        odd  += dct_coeff_t<N>(k + 1u, i) * cv[k + 1u];
                    }
                    residual[i * N + tid]            = short(clamp(round_shift_i32(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[(N - 1u - i) * N + tid] = short(clamp(round_shift_i32(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint i = 0u; i < HALF_N; ++i) {
                    long even = 0L, odd = 0L;
                    for (uint k = 0u; k < k_lim; k += 2u) {
                        even += long(dct_coeff_t<N>(k, i))      * long(cv[k]);
                        odd  += long(dct_coeff_t<N>(k + 1u, i)) * long(cv[k + 1u]);
                    }
                    residual[i * N + tid]            = short(clamp(round_shift_i64(even + odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                    residual[(N - 1u - i) * N + tid] = short(clamp(round_shift_i64(even - odd, GSC_FIX_BITS + GSC_TX_SCALE_SHIFT), -512, 512));
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint N>
inline void tg_inverse_tx_t(
    const threadgroup int* coeffs,
    uint tx,
    threadgroup short* residual,
    threadgroup int* tmp,
    uint tid
) {
    tg_inverse_tx_mt<N, 32u>(coeffs, tx, residual, tmp, (threadgroup uint*)tmp, tid);
}

inline void tg_inverse_tx(
    const threadgroup int* coeffs,
    uint n,
    uint tx,
    threadgroup short* residual,
    threadgroup int* tmp,
    uint tid
) {
    if (n == 4u)       tg_inverse_tx_t<4u>(coeffs, tx, residual, tmp, tid);
    else if (n == 8u)  tg_inverse_tx_t<8u>(coeffs, tx, residual, tmp, tid);
    else if (n == 16u) tg_inverse_tx_t<16u>(coeffs, tx, residual, tmp, tid);
    else               tg_inverse_tx_t<32u>(coeffs, tx, residual, tmp, tid);
}

template <uint N, uint TG>
inline void tg_dequant_and_inv_tx_2d_mt(
    device const short* q2d,
    uint tx,
    int qstep,
    threadgroup short* recon_res,
    threadgroup int* dequant,
    threadgroup int* tmp,
    threadgroup uint* tg_red,
    uint tid
) {
    constexpr uint CNT = N * N;
    constexpr uint LOG2_N = (N == 4u) ? 2u : ((N == 8u) ? 3u : ((N == 16u) ? 4u : 5u));
    constexpr uint N_MASK = N - 1u;
    if (tx == TX_DPCM_H) {
        int step_px = max(qstep / GSC_TX_SCALE, 1);
        if (tid < N) {
            uint row = tid * N;
            int pred = 0;
            for (uint x = 0u; x < N; ++x) {
                pred = clamp(pred + int(q2d[row + x]) * step_px, -512, 512);
                recon_res[row + x] = short(pred);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (tx == TX_DPCM_V) {
        int step_px = max(qstep / GSC_TX_SCALE, 1);
        if (tid < N) {
            int pred = 0;
            for (uint y = 0u; y < N; ++y) {
                pred = clamp(pred + int(q2d[y * N + tid]) * step_px, -512, 512);
                recon_res[y * N + tid] = short(pred);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    bool is_dct = (tx == TX_DCT_DCT);
    int const_step = (tx == TX_IDTX) ? (max(qstep / GSC_TX_SCALE, 1) * GSC_TX_SCALE) : max(qstep, 1);
    uint local_nz = 0u;
    for (uint pos = tid; pos < CNT; pos += TG) {
        short q = q2d[pos];
        if (q != 0) {
            local_nz = 1u;
            int step = is_dct ? coeff_qstep_from_idx(qstep, freq_idx_t<N>(pos & N_MASK, pos >> LOG2_N)) : const_step;
            dequant[pos] = int(q) * step;
        } else {
            dequant[pos] = 0;
        }
    }
    bool any_nz = tg_reduce_any<TG>(local_nz != 0u, tg_red, tid);
    if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!any_nz) {
        for (uint pos = tid; pos < CNT; pos += TG) {
            recon_res[pos] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        tg_inverse_tx_mt<N, TG>(dequant, tx, recon_res, tmp, tg_red, tid);
    }
}

template <uint N>
inline void tg_dequant_and_inv_tx_2d_t(
    device const short* q2d,
    uint tx,
    int qstep,
    threadgroup short* recon_res,
    threadgroup int* dequant,
    threadgroup int* tmp,
    uint tid
) {
    tg_dequant_and_inv_tx_2d_mt<N, 32u>(q2d, tx, qstep, recon_res, dequant, tmp, (threadgroup uint*)tmp, tid);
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
    if (n == 4u)       tg_dequant_and_inv_tx_2d_t<4u>(q2d, tx, qstep, recon_res, dequant, tmp, tid);
    else if (n == 8u)  tg_dequant_and_inv_tx_2d_t<8u>(q2d, tx, qstep, recon_res, dequant, tmp, tid);
    else if (n == 16u) tg_dequant_and_inv_tx_2d_t<16u>(q2d, tx, qstep, recon_res, dequant, tmp, tid);
    else               tg_dequant_and_inv_tx_2d_t<32u>(q2d, tx, qstep, recon_res, dequant, tmp, tid);
}

// --- Separable bilinear 2x upsample (codec.rs::upsample_2x_bilinear) ---
// `small` has `sn x sn`, `dst` has `(2*sn) x (2*sn)`, `tmp` has at least `sn * (2*sn)` ints (`<= 512`).

template <uint TG = 32u>
inline void tg_upsample_2x_bilinear(
    const threadgroup short* small_blk,
    uint sn,
    threadgroup short* dst,
    threadgroup int* tmp,
    uint tid
) {
    uint n = sn * 2u;
    uint scnt = sn * sn;
    for (uint i = tid; i < scnt; i += TG) {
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
    for (uint i = tid; i < half_out; i += TG) {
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

inline int simd_qpel_horiz8_32(device const short* rowp, uint fx, uint tid) {
    int x0 = int(rowp[tid]);
    int x1 = (tid < 7u) ? int(rowp[tid + 32u]) : 0;
    int acc = QPEL_TAPS[fx][0] * x0;
    for (uint t = 1u; t < 8u; ++t) {
        int a = simd_shuffle_down(x0, ushort(t));
        int b = simd_shuffle(x1, ushort((tid + t) & 31u));
        acc += QPEL_TAPS[fx][t] * ((tid + t < 32u) ? a : b);
    }
    return acc;
}

inline int simd_qpel_horiz8_16(device const short* rowp, uint fx, uint lane_r, uint lane_c) {
    int x0 = int(rowp[lane_c]);
    int x1 = (lane_c < 7u) ? int(rowp[lane_c + 16u]) : 0;
    int acc = QPEL_TAPS[fx][0] * x0;
    uint r_off = lane_r << 4;
    for (uint t = 1u; t < 8u; ++t) {
        ushort sl = ushort(r_off | ((lane_c + t) & 15u));
        int a = simd_shuffle(x0, sl);
        int b = simd_shuffle(x1, sl);
        acc += QPEL_TAPS[fx][t] * ((lane_c + t < 16u) ? a : b);
    }
    return acc;
}

template <uint TG = 32u>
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
    uint log2_n = (n == 8u) ? 3u : ((n == 16u) ? 4u : ((n == 32u) ? 5u : 2u));
    uint n_mask = n - 1u;

    if (fx == 0u && fy == 0u) {
        if (ix >= 0 && iy >= 0 && ix + int(n) <= w && iy + int(n) <= h) {
            uint uix = uint(ix), uiy = uint(iy);
            for (uint i = tid; i < cnt; i += TG) {
                uint r = i >> log2_n;
                uint c = i & n_mask;
                out_blk[i] = ref_plane[(uiy + r) * width + (uix + c)];
            }
        } else {
            for (uint i = tid; i < cnt; i += TG) {
                int r = int(i >> log2_n);
                int c = int(i & n_mask);
                out_blk[i] = short(sample_clamped(ref_plane, w, h, ix + c, iy + r));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (fy == 0u) {
        if (ix >= 3 && iy >= 0 && ix + int(n) + 4 <= w && iy + int(n) <= h) {
            uint uix = uint(ix - 3), uiy = uint(iy);
            if (TG == 32u && n == 32u) {
                for (uint r = 0u; r < 32u; ++r) {
                    int acc = simd_qpel_horiz8_32(ref_plane + (uiy + r) * width + uix, fx, tid);
                    out_blk[(r << 5) | tid] = short(clamp_plane_val((acc + 32) >> 6, plane));
                }
            } else if (TG == 32u && n == 16u) {
                uint lane_r = tid >> 4, lane_c = tid & 15u;
                for (uint rb = 0u; rb < 16u; rb += 2u) {
                    uint r = rb + lane_r;
                    int acc = simd_qpel_horiz8_16(ref_plane + (uiy + r) * width + uix, fx, lane_r, lane_c);
                    out_blk[(r << 4) | lane_c] = short(clamp_plane_val((acc + 32) >> 6, plane));
                }
            } else {
                for (uint i = tid; i < cnt; i += TG) {
                    uint r = i >> log2_n;
                    uint c = i & n_mask;
                    device const short* rp = ref_plane + (uiy + r) * width + (uix + c);
                    int acc = QPEL_TAPS[fx][0] * int(rp[0]) + QPEL_TAPS[fx][1] * int(rp[1])
                            + QPEL_TAPS[fx][2] * int(rp[2]) + QPEL_TAPS[fx][3] * int(rp[3])
                            + QPEL_TAPS[fx][4] * int(rp[4]) + QPEL_TAPS[fx][5] * int(rp[5])
                            + QPEL_TAPS[fx][6] * int(rp[6]) + QPEL_TAPS[fx][7] * int(rp[7]);
                    out_blk[i] = short(clamp_plane_val((acc + 32) >> 6, plane));
                }
            }
        } else {
            for (uint i = tid; i < cnt; i += TG) {
                int r = int(i >> log2_n);
                int c = int(i & n_mask);
                int sx = ix + c;
                int sy = iy + r;
                int acc = 0;
                for (int t = 0; t < 8; ++t) {
                    acc += QPEL_TAPS[fx][t] * sample_clamped(ref_plane, w, h, sx + t - 3, sy);
                }
                out_blk[i] = short(clamp_plane_val((acc + 32) >> 6, plane));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    if (fx == 0u) {
        if (ix >= 0 && iy >= 3 && ix + int(n) <= w && iy + int(n) + 4 <= h) {
            uint uix = uint(ix), uiy = uint(iy - 3);
            for (uint i = tid; i < cnt; i += TG) {
                uint r = i >> log2_n;
                uint c = i & n_mask;
                device const short* rp = ref_plane + (uiy + r) * width + (uix + c);
                int acc = QPEL_TAPS[fy][0] * int(rp[0])          + QPEL_TAPS[fy][1] * int(rp[width])
                        + QPEL_TAPS[fy][2] * int(rp[2u * width]) + QPEL_TAPS[fy][3] * int(rp[3u * width])
                        + QPEL_TAPS[fy][4] * int(rp[4u * width]) + QPEL_TAPS[fy][5] * int(rp[5u * width])
                        + QPEL_TAPS[fy][6] * int(rp[6u * width]) + QPEL_TAPS[fy][7] * int(rp[7u * width]);
                out_blk[i] = short(clamp_plane_val((acc + 32) >> 6, plane));
            }
        } else {
            for (uint i = tid; i < cnt; i += TG) {
                int r = int(i >> log2_n);
                int c = int(i & n_mask);
                int sx = ix + c;
                int sy = iy + r;
                int acc = 0;
                for (int t = 0; t < 8; ++t) {
                    acc += QPEL_TAPS[fy][t] * sample_clamped(ref_plane, w, h, sx, sy + t - 3);
                }
                out_blk[i] = short(clamp_plane_val((acc + 32) >> 6, plane));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    // Separable 2D 8-tap: horizontal into `short tg_h[(n + 7) * n]` (max |acc| <= 112*255 = 28560 < 32767!), then vertical.
    threadgroup short* tg_h16 = (threadgroup short*)tg_h;
    uint tmp_cnt = (n + 7u) * n;
    if (ix >= 3 && iy >= 3 && ix + int(n) + 4 <= w && iy + int(n) + 4 <= h) {
        uint uix = uint(ix - 3), uiy = uint(iy - 3);
        if (TG == 32u && n == 32u) {
            for (uint r = 0u; r < 39u; ++r) {
                int acc = simd_qpel_horiz8_32(ref_plane + (uiy + r) * width + uix, fx, tid);
                tg_h16[(r << 5) | tid] = short(acc);
            }
        } else if (TG == 32u && n == 16u) {
            uint lane_r = tid >> 4, lane_c = tid & 15u;
            for (uint rb = 0u; rb < 23u; rb += 2u) {
                uint r = min(rb + lane_r, 22u);
                int acc = simd_qpel_horiz8_16(ref_plane + (uiy + r) * width + uix, fx, lane_r, lane_c);
                if (rb + lane_r < 23u) tg_h16[(r << 4) | lane_c] = short(acc);
            }
        } else {
            for (uint i = tid; i < tmp_cnt; i += TG) {
                uint r = i >> log2_n;
                uint c = i & n_mask;
                device const short* rp = ref_plane + (uiy + r) * width + (uix + c);
                int acc = QPEL_TAPS[fx][0] * int(rp[0]) + QPEL_TAPS[fx][1] * int(rp[1])
                        + QPEL_TAPS[fx][2] * int(rp[2]) + QPEL_TAPS[fx][3] * int(rp[3])
                        + QPEL_TAPS[fx][4] * int(rp[4]) + QPEL_TAPS[fx][5] * int(rp[5])
                        + QPEL_TAPS[fx][6] * int(rp[6]) + QPEL_TAPS[fx][7] * int(rp[7]);
                tg_h16[i] = short(acc);
            }
        }
    } else {
        for (uint i = tid; i < tmp_cnt; i += TG) {
            int r = int(i >> log2_n);
            int c = int(i & n_mask);
            int sy = iy + r - 3;
            int sx = ix + c;
            int acc = 0;
            for (int t = 0; t < 8; ++t) {
                acc += QPEL_TAPS[fx][t] * sample_clamped(ref_plane, w, h, sx + t - 3, sy);
            }
            tg_h16[i] = short(acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < cnt; i += TG) {
        uint r = i >> log2_n;
        uint c = i & n_mask;
        int acc = QPEL_TAPS[fy][0] * int(tg_h16[r * n + c])        + QPEL_TAPS[fy][1] * int(tg_h16[(r + 1u) * n + c])
                + QPEL_TAPS[fy][2] * int(tg_h16[(r + 2u) * n + c]) + QPEL_TAPS[fy][3] * int(tg_h16[(r + 3u) * n + c])
                + QPEL_TAPS[fy][4] * int(tg_h16[(r + 4u) * n + c]) + QPEL_TAPS[fy][5] * int(tg_h16[(r + 5u) * n + c])
                + QPEL_TAPS[fy][6] * int(tg_h16[(r + 6u) * n + c]) + QPEL_TAPS[fy][7] * int(tg_h16[(r + 7u) * n + c]);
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

inline int coarse_nb_fetch(int c_lo, int c_hi, uint nb_cnt, uint idx) {
    int v_lo = simd_shuffle(c_lo, ushort(idx & 31u));
    if (nb_cnt <= 32u) return v_lo;
    int v_hi = simd_shuffle(c_hi, ushort(idx & 31u));
    return (idx < 32u) ? v_lo : v_hi;
}

template <uint TG = 32u>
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
    // Load the 3x3 (n=8), 4x4 (n=16), or 6x6 (n=32) coarse neighborhood ONCE into each SIMD's registers
    // (using `lane = tid & 31u` so every SIMD broadcasts locally via `simd_shuffle` with 0 barriers!).
    int bx0 = int(x0 >> 3);
    int by0 = int(y0 >> 3);
    uint nb = n >> 3;
    uint nb_w = nb + 2u;
    uint nb_cnt = nb_w * nb_w;
    uint lane = tid & 31u;
    int c_lo = (lane < nb_cnt)
        ? sample_coarse(coarse_plane, cw, ch, bx0 - 1 + int(lane % nb_w), by0 - 1 + int(lane / nb_w))
        : 0;
    int c_hi = (lane + 32u < nb_cnt)
        ? sample_coarse(coarse_plane, cw, ch, bx0 - 1 + int((lane + 32u) % nb_w), by0 - 1 + int((lane + 32u) / nb_w))
        : 0;

    uint cnt = n * n;
    uint log2_n = (n == 8u) ? 3u : ((n == 16u) ? 4u : 5u);
    uint n_mask = n - 1u;

    if (mode == INTRA_COARSE_FLAT) {
        for (uint i = tid; i < cnt; i += TG) {
            uint ly = i >> log2_n;
            uint lx = i & n_mask;
            uint c_idx = ((ly >> 3) + 1u) * nb_w + ((lx >> 3) + 1u);
            int cc = coarse_nb_fetch(c_lo, c_hi, nb_cnt, c_idx);
            pred[i] = short(clamp_plane_val(cc, plane));
        }
    } else if (mode == INTRA_COARSE_SMOOTH) {
        for (uint i = tid; i < cnt; i += TG) {
            uint ly = i >> log2_n;
            uint lx = i & n_mask;
            uint px = lx & 7u;
            uint py = ly & 7u;
            uint c_idx = ((ly >> 3) + 1u) * nb_w + ((lx >> 3) + 1u);
            int dx_h = (px < 4u) ? -1 : 1;
            int dy_v = (py < 4u) ? -1 : 1;
            int wx_nb = (px < 4u) ? (7 - 2 * int(px)) : (2 * int(px) - 7);
            int wy_nb = (py < 4u) ? (7 - 2 * int(py)) : (2 * int(py) - 7);
            int wx_c = 16 - wx_nb;
            int wy_c = 16 - wy_nb;
            int cc   = coarse_nb_fetch(c_lo, c_hi, nb_cnt, c_idx);
            int c_h  = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + dx_h));
            int c_v  = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + dy_v * int(nb_w)));
            int c_hv = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + dy_v * int(nb_w) + dx_h));
            int row0 = cc * wx_c + c_h * wx_nb;
            int row1 = c_v * wx_c + c_hv * wx_nb;
            int v = (row0 * wy_c + row1 * wy_nb + 128) >> 8;
            pred[i] = short(clamp_plane_val(v, plane));
        }
    } else if (mode == INTRA_COARSE_HORIZ) {
        for (uint i = tid; i < cnt; i += TG) {
            uint ly = i >> log2_n;
            uint lx = i & n_mask;
            uint px = lx & 7u;
            uint c_idx = ((ly >> 3) + 1u) * nb_w + ((lx >> 3) + 1u);
            int dx_h = (px < 4u) ? -1 : 1;
            int wx_nb = (px < 4u) ? (7 - 2 * int(px)) : (2 * int(px) - 7);
            int cc  = coarse_nb_fetch(c_lo, c_hi, nb_cnt, c_idx);
            int c_h = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + dx_h));
            int v = (cc * (16 - wx_nb) + c_h * wx_nb + 8) >> 4;
            pred[i] = short(clamp_plane_val(v, plane));
        }
    } else if (mode == INTRA_COARSE_VERT) {
        for (uint i = tid; i < cnt; i += TG) {
            uint ly = i >> log2_n;
            uint lx = i & n_mask;
            uint py = ly & 7u;
            uint c_idx = ((ly >> 3) + 1u) * nb_w + ((lx >> 3) + 1u);
            int dy_v = (py < 4u) ? -1 : 1;
            int wy_nb = (py < 4u) ? (7 - 2 * int(py)) : (2 * int(py) - 7);
            int cc  = coarse_nb_fetch(c_lo, c_hi, nb_cnt, c_idx);
            int c_v = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + dy_v * int(nb_w)));
            int v = (cc * (16 - wy_nb) + c_v * wy_nb + 8) >> 4;
            pred[i] = short(clamp_plane_val(v, plane));
        }
    } else if (mode == INTRA_COARSE_DIAG_DR) {
        for (uint i = tid; i < cnt; i += TG) {
            uint ly = i >> log2_n;
            uint lx = i & n_mask;
            uint px = lx & 7u;
            uint py = ly & 7u;
            uint c_idx = ((ly >> 3) + 1u) * nb_w + ((lx >> 3) + 1u);
            int d = int(px + py) - 7;
            int off = (d < 0) ? (-int(nb_w) - 1) : (int(nb_w) + 1);
            int w = abs(d);
            int cc   = coarse_nb_fetch(c_lo, c_hi, nb_cnt, c_idx);
            int c_nb = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + off));
            int v = (cc * (16 - w) + c_nb * w + 8) >> 4;
            pred[i] = short(clamp_plane_val(v, plane));
        }
    } else {
        // INTRA_COARSE_DIAG_DL
        for (uint i = tid; i < cnt; i += TG) {
            uint ly = i >> log2_n;
            uint lx = i & n_mask;
            uint px = lx & 7u;
            uint py = ly & 7u;
            uint c_idx = ((ly >> 3) + 1u) * nb_w + ((lx >> 3) + 1u);
            int d = int(px) - int(py);
            int off = (d > 0) ? (-int(nb_w) + 1) : (int(nb_w) - 1);
            int w = abs(d);
            int cc   = coarse_nb_fetch(c_lo, c_hi, nb_cnt, c_idx);
            int c_nb = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + off));
            int v = (cc * (16 - w) + c_nb * w + 8) >> 4;
            pred[i] = short(clamp_plane_val(v, plane));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Single-pass register-only 6-mode coarse luma SAD scan (zero TG writes, 1 fused reduction!).
template <uint TG>
inline void tg_coarse_6mode_sad_mt(
    const threadgroup short* src_y,
    device const short* coarse_y,
    uint cw,
    uint ch,
    uint x0,
    uint y0,
    uint n,
    thread uint out_sads[6],
    threadgroup uint* tg_red,
    uint tid
) {
    int bx0 = int(x0 >> 3);
    int by0 = int(y0 >> 3);
    uint nb = n >> 3;
    uint nb_w = nb + 2u;
    uint nb_cnt = nb_w * nb_w;
    uint lane = tid & 31u;
    int c_lo = (lane < nb_cnt)
        ? sample_coarse(coarse_y, cw, ch, bx0 - 1 + int(lane % nb_w), by0 - 1 + int(lane / nb_w))
        : 0;
    int c_hi = (lane + 32u < nb_cnt)
        ? sample_coarse(coarse_y, cw, ch, bx0 - 1 + int((lane + 32u) % nb_w), by0 - 1 + int((lane + 32u) / nb_w))
        : 0;

    uint cnt = n * n;
    uint log2_n = (n == 8u) ? 3u : ((n == 16u) ? 4u : 5u);
    uint n_mask = n - 1u;
    uint s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u, s4 = 0u, s5 = 0u;
    for (uint i = tid; i < cnt; i += TG) {
        uint ly = i >> log2_n;
        uint lx = i & n_mask;
        uint px = lx & 7u;
        uint py = ly & 7u;
        uint c_idx = ((ly >> 3) + 1u) * nb_w + ((lx >> 3) + 1u);
        int dx_h = (px < 4u) ? -1 : 1;
        int dy_v = (py < 4u) ? -1 : 1;
        int wx_nb = (px < 4u) ? (7 - 2 * int(px)) : (2 * int(px) - 7);
        int wy_nb = (py < 4u) ? (7 - 2 * int(py)) : (2 * int(py) - 7);
        int wx_c = 16 - wx_nb;
        int wy_c = 16 - wy_nb;
        int d_dr = int(px + py) - 7;
        int off_dr = (d_dr < 0) ? (-int(nb_w) - 1) : (int(nb_w) + 1);
        int w_dr = abs(d_dr);
        int d_dl = int(px) - int(py);
        int off_dl = (d_dl > 0) ? (-int(nb_w) + 1) : (int(nb_w) - 1);
        int w_dl = abs(d_dl);

        int cc   = coarse_nb_fetch(c_lo, c_hi, nb_cnt, c_idx);
        int c_h  = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + dx_h));
        int c_v  = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + dy_v * int(nb_w)));
        int c_hv = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + dy_v * int(nb_w) + dx_h));
        int c_dr = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + off_dr));
        int c_dl = coarse_nb_fetch(c_lo, c_hi, nb_cnt, uint(int(c_idx) + off_dl));

        int sv = int(src_y[i]);
        int row0 = cc * wx_c + c_h * wx_nb;
        int row1 = c_v * wx_c + c_hv * wx_nb;
        int p0 = clamp(cc, 0, 255);
        int p1 = clamp((row0 * wy_c + row1 * wy_nb + 128) >> 8, 0, 255);
        int p2 = clamp((row0 + 8) >> 4, 0, 255);
        int p3 = clamp((cc * wy_c + c_v * wy_nb + 8) >> 4, 0, 255);
        int p4 = clamp((cc * (16 - w_dr) + c_dr * w_dr + 8) >> 4, 0, 255);
        int p5 = clamp((cc * (16 - w_dl) + c_dl * w_dl + 8) >> 4, 0, 255);
        s0 += uint(abs(sv - p0));
        s1 += uint(abs(sv - p1));
        s2 += uint(abs(sv - p2));
        s3 += uint(abs(sv - p3));
        s4 += uint(abs(sv - p4));
        s5 += uint(abs(sv - p5));
    }
    tg_reduce_sum6_u32<TG>(s0, s1, s2, s3, s4, s5, out_sads, tg_red, tid);
}

inline void tg_coarse_6mode_sad(
    const threadgroup short* src_y,
    device const short* coarse_y,
    uint cw,
    uint ch,
    uint x0,
    uint y0,
    uint n,
    thread uint out_sads[6],
    uint tid
) {
    tg_coarse_6mode_sad_mt<32u>(src_y, coarse_y, cw, ch, x0, y0, n, out_sads, (threadgroup uint*)src_y, tid);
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

        int local_sum = 0;
        if (tid < n) {
            if (cb.has_top != 0u)   local_sum += int(tv);
            if (cb.has_bot != 0u)   local_sum += int(bv);
            if (cb.has_left != 0u)  local_sum += int(lv);
            if (cb.has_right != 0u) local_sum += int(rv);
        }
        int total_sum = simd_sum(local_sum);
        if (tid == 0u) {
            int total_cnt = int(cb.has_top + cb.has_bot + cb.has_left + cb.has_right) * int(n);
            cb.dc_val = (total_cnt > 0) ? short(div_round_i32(total_sum, total_cnt)) : cb.coarse_dc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TG = 32u>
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
        short dc = short(clamp_plane_val(int(cb.dc_val), plane));
        for (uint i = tid; i < cnt; i += TG) {
            pred[i] = dc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }

    bool has_h = (cb.has_left != 0u) || (cb.has_right != 0u);
    bool has_v = (cb.has_top != 0u) || (cb.has_bot != 0u);
    uint log2_n = (n == 8u) ? 3u : ((n == 16u) ? 4u : 5u);
    uint n_mask = n - 1u;

    for (uint i = tid; i < cnt; i += TG) {
        uint y = i >> log2_n;
        uint x = i & n_mask;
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

// Single-pass register-only 6-mode checker luma SAD scan (modes 6..11; zero TG writes, 0 intermediate barriers!).
template <uint TG>
inline void tg_checker_6mode_sad_mt(
    const threadgroup short* src_y,
    threadgroup CheckerBordersTG& cb,
    thread uint out_sads[6],
    threadgroup uint* tg_red,
    uint tid
) {
    uint n = cb.n;
    uint cnt = n * n;
    int den = int(n + 1u);
    bool has_h = (cb.has_left != 0u) || (cb.has_right != 0u);
    bool has_v = (cb.has_top != 0u) || (cb.has_bot != 0u);
    int dc = clamp(int(cb.dc_val), 0, 255);
    int cdc = int(cb.coarse_dc);
    uint log2_n = (n == 8u) ? 3u : ((n == 16u) ? 4u : 5u);
    uint n_mask = n - 1u;

    uint s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u, s4 = 0u, s5 = 0u;
    for (uint i = tid; i < cnt; i += TG) {
        uint y = i >> log2_n;
        uint x = i & n_mask;
        int sv = int(src_y[i]);
        int lv = int(cb.left[y]);
        int rv = int(cb.right[y]);
        int tv = int(cb.top[x]);
        int bv = int(cb.bot[x]);
        int wt = int(n - y);
        int wb = int(y + 1u);
        int wl = int(n - x);
        int wr = int(x + 1u);
        int hv = lv * wl + rv * wr;
        int vv = tv * wt + bv * wb;
        int p_pl = cdc;
        if (has_h && has_v)      p_pl = div_round_i32(hv + vv, den * 2);
        else if (has_h)          p_pl = div_round_i32(hv, den);
        else if (has_v)          p_pl = div_round_i32(vv, den);
        int p_h = div_round_i32(hv, den);
        int p_v = div_round_i32(vv, den);
        s0 += uint(abs(sv - clamp(p_pl, 0, 255)));
        s1 += uint(abs(sv - clamp(p_h, 0, 255)));
        s2 += uint(abs(sv - clamp(p_v, 0, 255)));
        s3 += uint(abs(sv - lv));
        s4 += uint(abs(sv - tv));
        s5 += uint(abs(sv - dc));
    }
    tg_reduce_sum6_u32<TG>(s0, s1, s2, s3, s4, s5, out_sads, tg_red, tid);
}
