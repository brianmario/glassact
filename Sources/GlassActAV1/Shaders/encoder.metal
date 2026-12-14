// The Metal port of av1gpu's encoder (Glass Act): its kernels, instantiated.
//
// Analysis: one kernel per block shape, k_analysis_<W>x<H>_w<NW>. NW warps share a
// threadgroup: av1gpu's 4 (2 for 64-point shapes), fewer where their scratch would pass
// Metal's 32 KB of threadgroup memory (CUDA allows 48). The big shapes take a block a threadgroup
// on more threads (GA_ANALYSIS_T: k_analysis_<W>x<H>_w1t<NT>, 64 for 16x32 and 32x16, 128 for
// 32x32 and 64x64; BENCHMARKS "a block on several SIMD-groups"). The host reads NW (and NT) from
// the name.
#include "k_analysis.h"

#define GA_AN_NW(W, H) (32768 / sizeof(ASmem<W, H>) >= 4 ? 4 : 32768 / sizeof(ASmem<W, H>))
#define GA_ANALYSIS(W, H, BS, NWS)                                                                          \
    template [[host_name("k_analysis_" #W "x" #H "_w" #NWS)]] kernel void k_analysis<W, H, BS, NWS>(       \
        constant GpBatch &B [[buffer(0)]], constant GpParams &P [[buffer(1)]],                              \
        constant uint32_t &nTotal [[buffer(2)]], device const float *fwdM [[buffer(3)]],                    \
        uint blockIdx_x [[threadgroup_position_in_grid]],                                                   \
        uint gridDim_x [[threadgroups_per_grid]], uint threadIdx_x [[thread_position_in_threadgroup]]);    \
    static_assert(NWS <= GA_AN_NW(W, H), "k_analysis_" #W "x" #H ": its NW warps' scratch must fit");

// A block on NT threads (one block a threadgroup): k_analysis_<W>x<H>_w1t<NT>; with GA_ANALYSIS_TS,
// its screening on NTS threads, the threadgroup's (k_analysis_<W>x<H>_w1t<NTS>), the rest on NT
#define GA_ANALYSIS_T(W, H, BS, NT)                                                                         \
    template [[host_name("k_analysis_" #W "x" #H "_w1t" #NT)]] kernel void k_analysis<W, H, BS, 1, NT>(     \
        constant GpBatch &B [[buffer(0)]], constant GpParams &P [[buffer(1)]],                              \
        constant uint32_t &nTotal [[buffer(2)]], device const float *fwdM [[buffer(3)]],                    \
        uint blockIdx_x [[threadgroup_position_in_grid]],                                                   \
        uint gridDim_x [[threadgroups_per_grid]], uint threadIdx_x [[thread_position_in_threadgroup]]);    \
    static_assert(sizeof(ASmem<W, H>) <= 32768, "k_analysis_" #W "x" #H ": its scratch must fit");

#define GA_ANALYSIS_TS(W, H, BS, NT, NTS)                                                                   \
    template [[host_name("k_analysis_" #W "x" #H "_w1t" #NTS)]] kernel void k_analysis<W, H, BS, 1, NT, NTS>( \
        constant GpBatch &B [[buffer(0)]], constant GpParams &P [[buffer(1)]],                              \
        constant uint32_t &nTotal [[buffer(2)]], device const float *fwdM [[buffer(3)]],                    \
        uint blockIdx_x [[threadgroup_position_in_grid]],                                                   \
        uint gridDim_x [[threadgroups_per_grid]], uint threadIdx_x [[thread_position_in_threadgroup]]);    \
    static_assert(sizeof(ASmem<W, H>) <= 32768, "k_analysis_" #W "x" #H ": its scratch must fit");

// Glass Act: the start-up check of warp_fwd_mma (AV1MetalEncoder.forwardMMAIsExact): a WxW residual
// a threadgroup of NTM (as k_analysis runs the shape: 16x16 a SIMD-group, 32x32 on 128, 64x64 on 256;
// and as k_inter runs it: 16x16 and 32x32 the same, 64x64 on 128),
// through the matrix units and through the passes k_analysis otherwise runs on NT (warp_eval's:
// warp_fwd_rt below 64 points, whose row pass takes the column pass's non-integer outputs, and
// warp_fwd_ct at 64, on 128 with the rest idle as in k_analysis), both results out as they leave
// tmp (scaled). have[0] = 1 where the matrix path is compiled.
template <int W, int NT, int NTM = NT>
kernel void k_fwd_mma_check(device const int16_t *res [[buffer(0)]], device float *outMMA [[buffer(1)]],
                            device float *outRef [[buffer(2)]], device uint *have [[buffer(3)]],
                            device const float *fwdM [[buffer(4)]],
                            uint g [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
    constexpr int th = W > 32 ? 32 : W, TS = W + 1, N = W * W, NO = th * th, lw = W == 16 ? 4 : W == 32 ? 5 : 6;
    constexpr int txSz = W == 16 ? AV1G_TX_16X16 : W == 32 ? AV1G_TX_32X32 : AV1G_TX_64X64;
    threadgroup int16_t r[N];
    threadgroup float tmp[th * TS];
    const int tm = (int)t, lane = ga_idle_lane<NT>(tm);
    for (int p = tm; p < N; p += NTM) r[p] = res[g * N + p];
#ifdef GA_FWD_MMA
    ga_sync<NTM>();
    warp_fwd_mma<W, NTM>(r, tmp, fwdM + ga_fwd_matrix_offset(lw), g_txScale[txSz], tm);
    for (int p = tm; p < NO; p += NTM) outMMA[g * NO + p] = tmp[(p / th) * TS + p % th];
    if (g == 0 && tm == 0) have[0] = 1;
#endif
    ga_sync<NTM>();
    if (W == 64) warp_fwd_ct<W, W, NT>(r, tmp, txSz, AV1G_DCT_DCT, lane);
    else warp_fwd_rt<NT>(r, tmp, W, W, txSz, AV1G_DCT_DCT, lane);
    for (int p = lane; p < NO; p += NT) outRef[g * NO + p] = tmp[(p / th) * TS + p % th];
}
#define GA_MMA_CHECK(NAME, W, NT, NTM)                                                                           \
    template [[host_name(NAME)]] kernel void k_fwd_mma_check<W, NT, NTM>(                      \
        device const int16_t *res [[buffer(0)]], device float *outMMA [[buffer(1)]], device float *outRef [[buffer(2)]], \
        device uint *have [[buffer(3)]], device const float *fwdM [[buffer(4)]], uint g [[threadgroup_position_in_grid]], \
        uint t [[thread_position_in_threadgroup]]);
GA_MMA_CHECK("k_fwd_mma_check_16", 16, 32, 32)
GA_MMA_CHECK("k_fwd_mma_check_32", 32, 128, 128)
GA_MMA_CHECK("k_fwd_mma_check_64", 64, 128, 256)
GA_MMA_CHECK("k_fwd_mma_check_64t128", 64, 128, 128)  // (k_inter's 64x64: a block's RD on 128)

// Glass Act: the DCT matrices warp_fwd_mma reads, into a device buffer (dev_tx.h), then the scans'
// inverses (ga_iscan), two entries a thread
kernel void k_fwd_matrices(device float *out [[buffer(0)]], uint t [[thread_position_in_grid]]) {
    if (t >= GA_FWD_TABLE_FLOATS) return;
    if (t >= GA_FWD_MATRIX_FLOATS) {
        const int u = (int)t - GA_FWD_MATRIX_FLOATS, slot = u / 512, txSz = slot / 3, cls = slot % 3;
        const int txType = cls == AV1G_TX_CLASS_2D ? AV1G_DCT_DCT : cls == AV1G_TX_CLASS_VERT ? AV1G_V_DCT : AV1G_H_DCT;
        const int w = AV1G_T(Tx_Width)[txSz], h = AV1G_T(Tx_Height)[txSz];
        const int n = (w > 32 ? 32 : w) * (h > 32 ? 32 : h);
        AV1G_CONST const uint16_t *scan = av1g_get_scan(txSz, txType);
        device uint16_t *is = (device uint16_t *)(out + GA_FWD_MATRIX_FLOATS) + slot * 1024;
        for (int c = 2 * (u % 512); c < 2 * (u % 512) + 2; c++)
            if (c < n) is[scan[c]] = (uint16_t)c;
        return;
    }
    const int lw = t < 256 ? 4 : t < 1280 ? 5 : 6;
    out[t] = g_fwd[g_fwdOff[AV1G_K_DCT][lw] + ((int)t - ga_fwd_matrix_offset(lw))];
}

GA_ANALYSIS(4, 4, AV1G_BLOCK_4X4, 4)
GA_ANALYSIS(4, 8, AV1G_BLOCK_4X8, 4)
GA_ANALYSIS(8, 4, AV1G_BLOCK_8X4, 4)
GA_ANALYSIS(8, 8, AV1G_BLOCK_8X8, 4)
GA_ANALYSIS(4, 16, AV1G_BLOCK_4X16, 4)
GA_ANALYSIS(16, 4, AV1G_BLOCK_16X4, 4)
GA_ANALYSIS(8, 16, AV1G_BLOCK_8X16, 4)
GA_ANALYSIS(16, 8, AV1G_BLOCK_16X8, 4)
GA_ANALYSIS(16, 16, AV1G_BLOCK_16X16, 2)  // Glass Act: 2 (5K new picture 1.87 -> 1.79 ms; 1: 1.82)
GA_ANALYSIS(8, 32, AV1G_BLOCK_8X32, 4)
GA_ANALYSIS(32, 8, AV1G_BLOCK_32X8, 4)
GA_ANALYSIS_T(16, 32, AV1G_BLOCK_16X32, 64)
GA_ANALYSIS_T(32, 16, AV1G_BLOCK_32X16, 64)
GA_ANALYSIS_T(32, 32, AV1G_BLOCK_32X32, 128)
GA_ANALYSIS(32, 64, AV1G_BLOCK_32X64, 2)
GA_ANALYSIS(64, 32, AV1G_BLOCK_64X32, 2)
GA_ANALYSIS_TS(64, 64, AV1G_BLOCK_64X64, 128, 256)  // (screening on 256: 5K new picture, see BENCHMARKS)
GA_ANALYSIS(16, 64, AV1G_BLOCK_16X64, 3)
GA_ANALYSIS(64, 16, AV1G_BLOCK_64X16, 3)

// Inter frames' motion search (k_me, then k_inter per shape of 8x8 and up, after the analysis):
// k_inter_<W>x<H>_w<NW>, NW as the analysis's, for the shapes inside one 16x16 Q blocks a
// SIMD-group (_p<Q>, k_inter_q), and for those whose RD takes several SIMD-groups a block a
// SIMD-group before it (_p1, k_inter_s).
#include "k_inter.h"
#define GA_INTER(W, H, BS, NWS)                                                                            \
    template [[host_name("k_inter_" #W "x" #H "_w" #NWS)]] kernel void k_inter<W, H, BS, NWS>(            \
        constant GpBatch &B [[buffer(0)]], constant GpParams &P [[buffer(1)]],                              \
        constant uint32_t &nTotal [[buffer(2)]], device const float *fwdM [[buffer(3)]],                    \
        uint blockIdx_x [[threadgroup_position_in_grid]],                                                   \
        uint gridDim_x [[threadgroups_per_grid]], uint threadIdx_x [[thread_position_in_threadgroup]]);    \
    static_assert(NWS <= GA_AN_NW(W, H), "k_inter_" #W "x" #H ": its NW warps' scratch must fit");

// k_inter_<W>x<H>_w<NW>p<Q>: Q blocks a SIMD-group before the RD (k_inter_q)
#define GA_INTER_Q(W, H, BS, NWS, Q)                                                                       \
    template [[host_name("k_inter_" #W "x" #H "_w" #NWS "p" #Q)]] kernel void k_inter_q<W, H, BS, NWS, Q>( \
        constant GpBatch &B [[buffer(0)]], constant GpParams &P [[buffer(1)]],                              \
        constant uint32_t &nTotal [[buffer(2)]], device const float *fwdM [[buffer(3)]],                    \
        uint blockIdx_x [[threadgroup_position_in_grid]],                                                   \
        uint gridDim_x [[threadgroups_per_grid]], uint threadIdx_x [[thread_position_in_threadgroup]]);

// k_inter_<W>x<H>_w<NW>p1: a block a SIMD-group before an RD on all NW SIMD-groups (k_inter_s)
#define GA_INTER_S(W, H, BS, NWS)                                                                          \
    template [[host_name("k_inter_" #W "x" #H "_w" #NWS "p1")]] kernel void k_inter_s<W, H, BS, NWS * 32>( \
        constant GpBatch &B [[buffer(0)]], constant GpParams &P [[buffer(1)]],                              \
        constant uint32_t &nTotal [[buffer(2)]], device const float *fwdM [[buffer(3)]],                    \
        uint blockIdx_x [[threadgroup_position_in_grid]],                                                   \
        uint gridDim_x [[threadgroups_per_grid]], uint threadIdx_x [[thread_position_in_threadgroup]]);

GA_INTER_Q(8, 8, AV1G_BLOCK_8X8, 2, 8)
GA_INTER_Q(8, 16, AV1G_BLOCK_8X16, 2, 4)
GA_INTER_Q(16, 8, AV1G_BLOCK_16X8, 2, 4)
GA_INTER_Q(16, 16, AV1G_BLOCK_16X16, 2, 4)
GA_INTER(8, 32, AV1G_BLOCK_8X32, 4)
GA_INTER(32, 8, AV1G_BLOCK_32X8, 4)
GA_INTER_S(16, 32, AV1G_BLOCK_16X32, 2)
GA_INTER_S(32, 16, AV1G_BLOCK_32X16, 2)
GA_INTER_S(32, 32, AV1G_BLOCK_32X32, 4)
GA_INTER(32, 64, AV1G_BLOCK_32X64, 2)
GA_INTER(64, 32, AV1G_BLOCK_64X32, 2)
GA_INTER_S(64, 64, AV1G_BLOCK_64X64, 4)
GA_INTER(16, 64, AV1G_BLOCK_16X64, 3)
GA_INTER(64, 16, AV1G_BLOCK_64X16, 3)

// Partition DP: one thread per 64x64.
#include "k_dp.h"

// The layouts the host fills (Swift's import of gp.h) and the kernels read: EncoderLayoutTests
// compares them field by field.
kernel void ga_layout(device uint *out [[buffer(0)]]) {
    uint i = 0;
#define GA_OFF(T, f) out[i++] = (uint)__builtin_offsetof(T, f)
    out[i++] = sizeof(GpParams); GA_OFF(GpParams, satdLambda); GA_OFF(GpParams, K); GA_OFF(GpParams, shapeMask);
    GA_OFF(GpParams, uvOverheadBits); GA_OFF(GpParams, pruneFlat);
    out[i++] = sizeof(GpImage); GA_OFF(GpImage, sbQ); GA_OFF(GpImage, usingQm); GA_OFF(GpImage, ssimLog); GA_OFF(GpImage, src);
    GA_OFF(GpImage, spitch); GA_OFF(GpImage, rec); GA_OFF(GpImage, aw); GA_OFF(GpImage, tileColStart);
    GA_OFF(GpImage, shOff); GA_OFF(GpImage, sbBase); GA_OFF(GpImage, mYMode); GA_OFF(GpImage, cDc);
    out[i++] = sizeof(GpBlockRes); GA_OFF(GpBlockRes, cand); GA_OFF(GpBlockRes, tx);
    out[i++] = sizeof(GpLeaf); out[i++] = sizeof(GpSbOut);
    out[i++] = sizeof(GpBatch); GA_OFF(GpBatch, img); GA_OFF(GpBatch, nSb); GA_OFF(GpBatch, leaves); GA_OFF(GpBatch, oCoeffs);
    GA_OFF(GpBatch, extCand); GA_OFF(GpBatch, extTopK); GA_OFF(GpBatch, bigScratch);
    out[i++] = sizeof(av1g_block); out[i++] = sizeof(av1g_txb);
#undef GA_OFF
    out[i++] = 0xFFFFFFFFu;
}

// Analysis of the shapes up to 64 pixels, one thread per block (GpParams.smallKernel):
// k_analysis_small_<W>x<H>, dispatched in threadgroups of 128.
#include "k_analysis_small.h"
#define GA_SMALL(W, H, BS)                                                                                    \
    template [[host_name("k_analysis_small_" #W "x" #H)]] kernel void k_analysis_small<W, H, BS>(            \
        constant GpBatch &B [[buffer(0)]], constant GpParams &P [[buffer(1)]],                               \
        constant uint32_t &nTotal [[buffer(2)]], uint gb [[thread_position_in_grid]]);
GA_SMALL(4, 4, AV1G_BLOCK_4X4)
GA_SMALL(4, 8, AV1G_BLOCK_4X8)
GA_SMALL(8, 4, AV1G_BLOCK_8X4)
GA_SMALL(8, 8, AV1G_BLOCK_8X8)
GA_SMALL(4, 16, AV1G_BLOCK_4X16)
GA_SMALL(16, 4, AV1G_BLOCK_16X4)
GA_SMALL(8, 16, AV1G_BLOCK_8X16)  // Glass Act: upstream stops at 64 pixels; these measured faster too
GA_SMALL(16, 8, AV1G_BLOCK_16X8)

// Learned pruning of the analysis (before k_leaf, whose chroma model it defines).
#include "k_ml.h"

// The leaves' open-loop decisions after the DP (AV1HybridEncoder): one thread per leaf.
#include "k_leaf.h"

// Closed loop: one threadgroup of RC_NT (128) threads per 64x64, in wavefront steps.
#include "k_recon.h"

// Glass Act: a 4:4:4 picture's chroma as the analysis reads it (AV1MetalEncoder.beginPartition's
// chroma444): each 2x2's mean, rounded, of the full-size plane (fullU / fullV, padded by edge
// replication to dims.x x dims.y, rows dims.x apart) into the 4:2:0 one (halfU / halfV, dims.x / 2 x
// dims.y / 2, tight), past the picture's 4:2:0 chroma (the picture is dims.z x dims.w; its chroma
// half that, rounded up) its last column and row repeated. z: U, V.
kernel void k_chroma420(device const uint8_t *fullU [[buffer(2)]], device const uint8_t *fullV [[buffer(3)]],
                        device uint8_t *halfU [[buffer(4)]], device uint8_t *halfV [[buffer(5)]],
                        constant uint4 &dims [[buffer(6)]], uint3 g [[thread_position_in_grid]]) {
    const uint fw = dims.x, hw = fw / 2;
    if (g.x >= hw || g.y >= dims.y / 2) return;
    // the 2x2 at (c, r), inside the picture's chroma; its right column and lower row are the
    // padding's (the picture's last) past an odd width or height
    const uint c = min(g.x, (dims.z + 1) / 2 - 1), r = min(g.y, (dims.w + 1) / 2 - 1);
    device const uint8_t *s = (g.z ? fullV : fullU) + 2 * r * fw + 2 * c;
    const uint sum = (uint)s[0] + s[1] + s[fw] + s[fw + 1];
    (g.z ? halfV : halfU)[g.y * hw + g.x] = (uint8_t)((sum + 2) >> 2);
}

// Glass Act: 10-bit (uint16_t 0..1023) padded 4:2:0 planes -> 8-bit (uint8_t, sample >> 2)
// GPU analysis proxy (AV1MetalEncoder.beginPartition16): counts = (aw*ah/4, (aw/2)*(ah/2)/4).
// Uses buffers 2..8 (leaving 0/1 = GpBatch/GpParams intact in the analysis command encoder).
// Each thread converts 4 horizontal samples (ushort4 -> uchar4) across Y, U, then V.
kernel void k_proxy8(device const ushort4 *srcY [[buffer(2)]], device const ushort4 *srcU [[buffer(3)]],
                     device const ushort4 *srcV [[buffer(4)]], device uchar4 *dstY [[buffer(5)]],
                     device uchar4 *dstU [[buffer(6)]], device uchar4 *dstV [[buffer(7)]],
                     constant uint2 &counts [[buffer(8)]], uint tid [[thread_position_in_grid]]) {
    const uint nY = counts.x, nUV = counts.y;
    if (tid < nY) {
        dstY[tid] = uchar4(min(srcY[tid] >> 2, ushort4(255)));
    } else if (tid < nY + nUV) {
        const uint i = tid - nY;
        dstU[i] = uchar4(min(srcU[i] >> 2, ushort4(255)));
    } else if (tid < nY + 2 * nUV) {
        const uint i = tid - nY - nUV;
        dstV[i] = uchar4(min(srcV[i] >> 2, ushort4(255)));
    }
}
