// The decoder's post-filters on the GPU (Glass Act): av1gpu's av1core/src/gpu_postfilter.cu
// (BSD-2, Sources/AV1Core/LICENSE), whose kernels are thin wrappers around av1g/postfilter.h,
// the implementation the CPU writer shares. Bit-exact with the decoder.
//
// Order (spec 7.14 / 7.15): p_mark fills the maps; p_deblock pass 0 (vertical edges), then
// pass 1 (horizontal), every plane at once; then CDEF reads the deblocked planes and writes
// separate output planes.
//
// 4:2:0 or 4:4:4 (the frame's chroma444): a 4:4:4 chroma plane is luma's size, filtered on luma's
// grid, and its threads are laid out as luma's (a layer a plane where 4:2:0 puts U beside V).
#include "av1g/hd.h"
#include "av1g/enums_gen.h"
#include "av1g/spec_tables.h"
#include "av1g/dsp.h"
#include "av1g/blockinfo.h"
#include "av1g/postfilter.h"

static_assert(sizeof(av1g_pf_frame) == 280, "av1g_pf_frame must match Rust GpuPfFrame (280 bytes)");
static_assert(__builtin_offsetof(av1g_pf_frame, bitDepth) == 276, "av1g_pf_frame.bitDepth offset mismatch");

// lfZero: per block, av1g_pf_mark_block_flags' flags: AV1G_PF_BLK_LF_ZERO (1) where its loop filter
// level is 0 (an inter block with fp.lf_inter_off), AV1G_PF_BLK_INTER (2) for an inter block (with
// 128x128 superblocks a skipped one larger than 64x64 has unfiltered tx edges inside)
kernel void p_mark(constant av1g_pf_frame &f [[buffer(0)]], device const av1g_block *blocks [[buffer(1)]],
                   constant uint32_t &n [[buffer(2)]], device const uint8_t *lfZero [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const av1g_block b = blocks[i];
    av1g_pf_mark_block_flags(&f, &b, lfZero[i]);
}

// one thread per (plane, 4x4 edge position); chroma positions in chroma 4x4 units
kernel void p_deblock(constant av1g_pf_frame &f [[buffer(0)]], constant int32_t &pass [[buffer(2)]],
                      uint3 g [[thread_position_in_grid]]) {
    const int plane = (int)g.z, sub = av1g_pf_sub(&f, plane);
    const int col = (int)g.x, row = (int)g.y;
    if (col >= (f.MiCols >> sub) || row >= (f.MiRows >> sub)) return;
    av1g_lf_edge(&f, plane, pass, row << sub, col << sub);
}

kernel void p_deblock_16(constant av1g_pf_frame &f [[buffer(0)]], constant int32_t &pass [[buffer(2)]],
                         uint3 g [[thread_position_in_grid]]) {
    const int plane = (int)g.z, sub = av1g_pf_sub(&f, plane);
    const int col = (int)g.x, row = (int)g.y;
    if (col >= (f.MiCols >> sub) || row >= (f.MiRows >> sub)) return;
    av1g_lf_edge_t<uint16_t, 10>(&f, plane, pass, row << sub, col << sub);
}

kernel void p_cdef_dir(constant av1g_pf_frame &f [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    const int bx = (int)g.x, by = (int)g.y;
    const int n8c = f.MiCols >> 1;
    if (bx >= n8c || by >= (f.MiRows >> 1)) return;
    int yDir = 0, var = 0;
    if (av1g_cdef_active_idx(&f, by * 2, bx * 2) >= 0)
        av1g_cdef_direction(f.plane[0] + (by * 8) * f.stride[0] + bx * 8, f.stride[0], &yDir, &var);
    f.cdefDirVar[by * n8c + bx] = (var << 3) | yDir;
}

kernel void p_cdef_dir_16(constant av1g_pf_frame &f [[buffer(0)]], uint2 g [[thread_position_in_grid]]) {
    const int bx = (int)g.x, by = (int)g.y;
    const int n8c = f.MiCols >> 1;
    if (bx >= n8c || by >= (f.MiRows >> 1)) return;
    int yDir = 0, var = 0;
    if (av1g_cdef_active_idx(&f, by * 2, bx * 2) >= 0)
        av1g_cdef_direction_t<10>(((device const uint16_t *)f.plane[0]) + (by * 8) * f.stride[0] + bx * 8, f.stride[0], &yDir, &var);
    f.cdefDirVar[by * n8c + bx] = (var << 3) | yDir;
}

// CDEF over the n samples of the 4-wide block at (bx, by) of a plane, all in one 8x8, whose
// parameters are read once (a block CDEF leaves alone has strengths of 0: its samples as they are)
template <typename Sample, int BD>
static inline void pf_cdef_block_t(constant av1g_pf_frame &f, device Sample *out, int plane, int bx, int by, int n) {
    const int sub = av1g_pf_sub(&f, plane);
    const int r = ((by << sub) >> 3) * 2, c = ((bx << sub) >> 3) * 2;
    const int idx = av1g_cdef_active_idx(&f, r, c);
    device const Sample *src = (device const Sample *)f.plane[plane];
    const int ss = f.stride[plane];
    int pri = 0, sec = 0, dir = 0;
    if (idx >= 0) {
        const int dv = f.cdefDirVar[(r >> 1) * (f.MiCols >> 1) + (c >> 1)];
        const av1g_cdef_blk b = av1g_cdef_params_t<BD>(&f, idx, dv & 7, dv >> 3);
        pri = plane ? b.uvPri : b.yPri;
        sec = plane ? b.uvSec : b.ySec;
        dir = plane ? b.uvDir : b.yDir;
    }
    const int damping = f.cdefDamping + (BD - 8) - (plane ? 1 : 0);
    for (int i = 0; i < n; i++) {
        const int x = bx + (i & 3), y = by + (i >> 2);
        out[y * ss + x] = (Sample)av1g_cdef_pixel_t<BD>(&f, src, ss, plane, x, y, pri, sec, damping, dir);
    }
}

// A thread takes a 4x4 of luma (z = 0) or a 4x2 of one chroma plane (z = 1: U in the left half of
// the grid, V in the right), so a layer of MiCols x MiRows threads covers its samples exactly;
// outputs have the sources' strides. (MiCols and MiRows are even.) 4:4:4: a 4x4 of luma (z = 0),
// U (z = 1) or V (z = 2).
kernel void p_cdef(constant av1g_pf_frame &f [[buffer(0)]], device uint8_t *outY [[buffer(3)]],
                   device uint8_t *outU [[buffer(4)]], device uint8_t *outV [[buffer(5)]],
                   uint3 g [[thread_position_in_grid]]) {
    const int nu = f.MiCols >> 1;  // U's threads of a chroma row
    int gx = (int)g.x;
    if (gx >= f.MiCols || (int)g.y >= f.MiRows) return;
    if (g.z == 0 || f.chroma444) {
        pf_cdef_block_t<uint8_t, 8>(f, g.z == 0 ? outY : g.z == 1 ? outU : outV, (int)g.z, gx * 4, (int)g.y * 4, 16);
    } else {
        const int plane = gx < nu ? 1 : 2;
        if (plane == 2) gx -= nu;
        pf_cdef_block_t<uint8_t, 8>(f, plane == 1 ? outU : outV, plane, gx * 4, (int)g.y * 2, 8);
    }
}

kernel void p_cdef_16(constant av1g_pf_frame &f [[buffer(0)]], device uint16_t *outY [[buffer(3)]],
                      device uint16_t *outU [[buffer(4)]], device uint16_t *outV [[buffer(5)]],
                      uint3 g [[thread_position_in_grid]]) {
    const int nu = f.MiCols >> 1;
    int gx = (int)g.x;
    if (gx >= f.MiCols || (int)g.y >= f.MiRows) return;
    if (g.z == 0 || f.chroma444) {
        pf_cdef_block_t<uint16_t, 10>(f, g.z == 0 ? outY : g.z == 1 ? outU : outV, (int)g.z, gx * 4, (int)g.y * 4, 16);
    } else {
        const int plane = gx < nu ? 1 : 2;
        if (plane == 2) gx -= nu;
        pf_cdef_block_t<uint16_t, 10>(f, plane == 1 ? outU : outV, plane, gx * 4, (int)g.y * 2, 8);
    }
}

// ---------------------------------------------------------------------------
// The strength search (av1gpu's av1f/src/lfsearch.cu, the AV1F_CDEF_AOM path with SSE): per-SB SSE
// of every candidate CDEF strength, then libaom's joint greedy preset search.
//
// Deviations from the CUDA: the direction table is flat (hd.h on Metal's multi-dimensional constant
// arrays); sums are SIMD-group reductions, and the search's per-pair totals are per-thread partials
// summed in a fixed order instead of 64-bit threadgroup atomics, which Metal doesn't have.

// GaCdefCand (av1enc.h)
struct LfCand {
    int pri[16], sec[4];
    int npri, nsec;
};

kernel void l_cdef_idx_norm(constant av1g_pf_frame &f [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if ((int)i < f.sbCols * f.sbRows) f.cdefIdx[i] = f.cdefIdx[i] >= 0 ? 0 : -1;
}

// [dir][k][dy, dx]
constant int8_t lf_dirs[32] = {-1, 1, -2, 2, 0, 1, -1, 2, 0, 1, 0, 2, 0, 1, 1, 2,
                               1, 1, 2, 2,   1, 0, 2, 1,  1, 0, 2, 0, 1, 0, 2, -1};

// Taps of one direction set: primary at dir, secondary at dir -/+ 2; availability = frame bounds.
struct LfTaps {
    int p[4];  // primary samples (k = 0, 1) x (sign -1, +1); -1 = unavailable
    int s[8];  // secondary samples (k) x (sign) x (dir - 2, dir + 2)
    int mn, mx;
};

// inside: the sample is two or more from every edge of the frame, so every tap is in it
template <typename Sample>
static inline int lf_tap(device const Sample *src, int stride, int x, int y, int dy, int dx, int sub, int MiRows, int MiCols,
                         bool inside) {
    const int yy = y + dy, xx = x + dx;
    if (inside) return (int)src[yy * stride + xx];
    if (yy < 0 || xx < 0 || ((yy << sub) >> 2) >= MiRows || ((xx << sub) >> 2) >= MiCols) return -1;
    return (int)src[yy * stride + xx];
}

template <typename Sample>
static inline void lf_gather(thread LfTaps &t, device const Sample *src, int stride, int x, int y, int dir, int sub,
                             int MiRows, int MiCols, bool inside, int x0) {
    t.mn = t.mx = x0;
    for (int k = 0; k < 2; k++)
        for (int sg = 0; sg < 2; sg++) {
            const int sign = sg ? 1 : -1;
            int v = lf_tap(src, stride, x, y, sign * lf_dirs[dir * 4 + k * 2], sign * lf_dirs[dir * 4 + k * 2 + 1], sub, MiRows, MiCols, inside);
            t.p[k * 2 + sg] = v;
            if (v >= 0) { t.mn = min(t.mn, v); t.mx = max(t.mx, v); }
            for (int o = 0; o < 2; o++) {
                const int dd = (dir + (o ? 2 : -2)) & 7;
                v = lf_tap(src, stride, x, y, sign * lf_dirs[dd * 4 + k * 2], sign * lf_dirs[dd * 4 + k * 2 + 1], sub, MiRows, MiCols, inside);
                t.s[(k * 2 + sg) * 2 + o] = v;
                if (v >= 0) { t.mn = min(t.mn, v); t.mx = max(t.mx, v); }
            }
        }
}

// A direction set's secondary taps alone: all that a candidate without a primary strength reads. It
// needs no range either, since the clamp can't bind with one set of taps (av1g_cdef_pixel).
template <typename Sample>
static inline void lf_gather_sec(thread LfTaps &t, device const Sample *src, int stride, int x, int y, int dir, int sub,
                                 int MiRows, int MiCols, bool inside) {
    for (int k = 0; k < 2; k++)
        for (int sg = 0; sg < 2; sg++) {
            const int sign = sg ? 1 : -1;
            for (int o = 0; o < 2; o++) {
                const int dd = (dir + (o ? 2 : -2)) & 7;
                t.s[(k * 2 + sg) * 2 + o] =
                    lf_tap(src, stride, x, y, sign * lf_dirs[dd * 4 + k * 2], sign * lf_dirs[dd * 4 + k * 2 + 1], sub, MiRows, MiCols, inside);
            }
        }
}

// (dAdj: av1g_cdef_damping_adj of the strength, which a block's samples share)
static inline int lf_sec_sum(thread const LfTaps &t, int x0, int sec, int dAdj) {
    if (!sec) return 0;
    int s = 0;
    for (int i = 0; i < 8; i++)
        if (t.s[i] >= 0) s += (i < 4 ? 2 : 1) * av1g_cdef_constrain_adj(t.s[i] - x0, sec, dAdj);  // Cdef_Sec_Taps[k]
    return s;
}

template <int BD>
static inline int lf_pri_sum(thread const LfTaps &t, int x0, int adj, int dAdj) {
    if (!adj) return 0;
    const int odd = (adj >> (BD - 8)) & 1;
    const int w0 = odd ? 3 : 4, w1 = odd ? 3 : 2;  // Cdef_Pri_Taps[(adj >> (BD - 8)) & 1]
    int s = 0;
    for (int i = 0; i < 4; i++)
        if (t.p[i] >= 0) s += (i < 2 ? w0 : w1) * av1g_cdef_constrain_adj(t.p[i] - x0, adj, dAdj);
    return s;
}

#define LF_NPRI 2
#define LF_NSEC 2
#define LF_NC (LF_NPRI * LF_NSEC)

// Adds a block's samples' squared errors for every candidate to acc: the n samples of the 4-wide
// block at (bx, by) of a plane, all of one 8x8 (whose parameters are read once). (The sums are
// whole numbers: any order.)
template <typename Sample, int BD>
static inline void lf_cdef_sse_block_t(constant av1g_pf_frame &f, constant LfCand &cd, device const Sample *tg,
                                       int plane, int bx, int by, int n, thread uint32_t (&acc)[LF_NC]) {
    constexpr int coeffShift = BD - 8;
    const int sub = av1g_pf_sub(&f, plane);
    const int ly = by << sub, lx = bx << sub;  // luma position of the samples' 8x8
    const int n8c = f.MiCols >> 1;
    // (MiCols and MiRows are even: a block is inside the frame or outside it, whole)
    if ((lx >> 2) >= f.MiCols || (ly >> 2) >= f.MiRows || av1g_cdef_active_idx(&f, (ly >> 3) * 2, (lx >> 3) * 2) < 0) return;
    const int dv = f.cdefDirVar[(ly >> 3) * n8c + (lx >> 3)];
    const int yDir = dv & 7, var = dv >> 3;
    int varStr = 0;
    if (var >> 6) { varStr = av1g_floor_log2((uint32_t)(var >> 6)); if (varStr > 12) varStr = 12; }
    device const Sample *src = (device const Sample *)f.plane[plane];
    const int st = f.stride[plane];
    const int damping = f.cdefDamping + coeffShift - (plane ? 1 : 0);
    const int MiRows = f.MiRows, MiCols = f.MiCols;
    const bool inside = bx >= 2 && by >= 2 && ((lx >> 2) + 1 + sub) < MiCols && ((ly >> 2) + 1 + sub) < MiRows;
    // the candidates' strengths, and their damping, are the block's: worked out once (chroma's
    // primary strengths aren't luma's variance-adjusted ones; 10-bit shifts left before var_str)
    int secStr[LF_NSEC], secAdj[LF_NSEC], priStr[LF_NPRI], priAdj[LF_NPRI];
    for (int si = 0; si < LF_NSEC; si++) {
        secStr[si] = cd.sec[si] << coeffShift;
        secAdj[si] = av1g_cdef_damping_adj(secStr[si], damping);
    }
    for (int pi = 0; pi < LF_NPRI; pi++) {
        const int pri = cd.pri[pi] << coeffShift;
        priStr[pi] = plane ? pri : (var ? (pri * (4 + varStr) + 8) >> 4 : 0);
        priAdj[pi] = av1g_cdef_damping_adj(priStr[pi], damping);
    }
    for (int i = 0; i < n; i++) {
        const int x = bx + (i & 3), y = by + (i >> 2);
        const int target = (int)tg[y * st + x];
        const int x0 = (int)src[y * st + x];
        LfTaps tA, t0;
        lf_gather(tA, src, st, x, y, yDir, sub, MiRows, MiCols, inside, x0);
        lf_gather_sec(t0, src, st, x, y, 0, sub, MiRows, MiCols, inside);
        int SA[LF_NSEC], S0[LF_NSEC];
        for (int si = 0; si < LF_NSEC; si++) {
            SA[si] = lf_sec_sum(tA, x0, secStr[si], secAdj[si]);
            S0[si] = lf_sec_sum(t0, x0, secStr[si], secAdj[si]);
        }
        for (int pi = 0; pi < LF_NPRI; pi++) {
            const int pri = cd.pri[pi], adj = priStr[pi];
            const int P = pri ? lf_pri_sum<BD>(tA, x0, adj, priAdj[pi]) : 0;
            for (int si = 0; si < LF_NSEC; si++) {
                const int sum = P + (pri ? SA[si] : S0[si]);
                int v = x0 + ((8 + sum - (sum < 0)) >> 4);
                // the clamp binds only where both sets of taps are read (av1g_cdef_pixel)
                if (adj && secStr[si]) v = v < tA.mn ? tA.mn : v > tA.mx ? tA.mx : v;
                const int e = v - target;
                acc[pi * LF_NSEC + si] += (uint32_t)(e * e);
            }
        }
    }
}

// one threadgroup (256 threads) per 64x64: luma, then both chroma planes; targets are the source
// planes, padded like the reconstruction, with its strides. In 10-bit each SIMD-group sum fits
// uint32_t (<= 32 * 32 * 1023^2 < 2^31) and the 8 warps reduce in uint64_t then scale by
// (t + 8) >> 4 to match 8-bit RD units (`rdmult`) and `pf444.rs`.
template <typename Sample, int BD>
static void lf_cdef_sse_sb_t(constant av1g_pf_frame &f, constant LfCand &cd, device const Sample *s0,
                             device const Sample *s1, device const Sample *s2, device uint32_t *mse_y,
                             device uint32_t *mse_uv, uint sb, uint tid, uint lane, uint warp,
                             threadgroup uint32_t (&red)[8][LF_NC]) {
    const int sbr = (int)sb / f.sbCols, sbc = (int)sb % f.sbCols;
    const bool active = f.cdefIdx[sb] >= 0;
    // a thread's 4x4 of a 64x64 of luma (a SIMD-group's 32 threads take a 32x16 of it), and of a
    // 4:4:4 chroma plane
    const int q = (int)(tid >> 5), i = (int)(tid & 31);
    const int bx4 = sbc * 64 + ((q & 1) * 8 + (i & 7)) * 4, by4 = sbr * 64 + ((q >> 1) * 4 + (i >> 3)) * 4;
    for (int pass = 0; pass < (f.mono ? 1 : 2); pass++) {
        uint32_t acc[LF_NC];
        for (int j = 0; j < LF_NC; j++) acc[j] = 0;
        if (active) {
            // A thread takes a 4x4 of luma (16 samples), then of both 4:4:4 chroma planes, or a 4x2
            // of one 4:2:0 chroma plane (8): samples of one 8x8, whose parameters it reads once.
            if (pass == 0) {
                lf_cdef_sse_block_t<Sample, BD>(f, cd, s0, 0, bx4, by4, 16, acc);
            } else if (f.chroma444) {
                lf_cdef_sse_block_t<Sample, BD>(f, cd, s1, 1, bx4, by4, 16, acc);
                lf_cdef_sse_block_t<Sample, BD>(f, cd, s2, 2, bx4, by4, 16, acc);
            } else {
                const int plane = 1 + (int)(tid >> 7);
                lf_cdef_sse_block_t<Sample, BD>(f, cd, plane == 1 ? s1 : s2, plane, sbc * 32 + (int)(tid & 7) * 4,
                                                sbr * 32 + (int)((tid >> 3) & 15) * 2, 8, acc);
            }
        }
        for (int j = 0; j < LF_NC; j++) {
            const uint32_t v = simd_sum(acc[j]);
            if (lane == 0) red[warp][j] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < LF_NC) {
            if (BD == 10) {
                uint64_t t = 0;
                for (int w = 0; w < 8; w++) t += (uint64_t)red[w][tid];
                (pass == 0 ? mse_y : mse_uv)[sb * LF_NC + tid] = (uint32_t)((t + 8) >> 4);
            } else {
                uint32_t t = 0;
                for (int w = 0; w < 8; w++) t += red[w][tid];
                (pass == 0 ? mse_y : mse_uv)[sb * LF_NC + tid] = t;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void l_cdef_sse(constant av1g_pf_frame &f [[buffer(0)]], constant LfCand &cd [[buffer(1)]],
                       device const uint8_t *s0 [[buffer(3)]], device const uint8_t *s1 [[buffer(4)]],
                       device const uint8_t *s2 [[buffer(5)]], device uint32_t *mse_y [[buffer(6)]],
                       device uint32_t *mse_uv [[buffer(7)]], uint sb [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint32_t red[8][LF_NC];
    lf_cdef_sse_sb_t<uint8_t, 8>(f, cd, s0, s1, s2, mse_y, mse_uv, sb, tid, lane, warp, red);
}

kernel void l_cdef_sse_16(constant av1g_pf_frame &f [[buffer(0)]], constant LfCand &cd [[buffer(1)]],
                          device const uint16_t *s0 [[buffer(3)]], device const uint16_t *s1 [[buffer(4)]],
                          device const uint16_t *s2 [[buffer(5)]], device uint32_t *mse_y [[buffer(6)]],
                          device uint32_t *mse_uv [[buffer(7)]], uint sb [[threadgroup_position_in_grid]],
                          uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint32_t red[8][LF_NC];
    lf_cdef_sse_sb_t<uint16_t, 10>(f, cd, s0, s1, s2, mse_y, mse_uv, sb, tid, lane, warp, red);
}

// every active 64x64's preset: the cheapest of the chosen ones (first on ties)
static int lf_assign(device const uint32_t *my, device const uint32_t *muv, device const int32_t *lev, int nc, int mono,
                     int nb, uint sb) {
    uint64_t b = ~(uint64_t)0;
    int bg = 0;
    for (int g = 0; g < nb; g++) {
        uint64_t c = my[sb * nc + lev[g]];
        if (!mono) c += muv[sb * nc + lev[8 + g]];
        if (c < b) { b = c; bg = g; }
    }
    return bg;
}

// ---------------------------------------------------------------------------
// Glass Act: the preset search and what follows it on the GPU, so that a picture's filters are
// one command buffer. l_select is av1enc_cdef_select_cpu (its select_rows), av1enc_cdef_bits and
// av1enc_cdef_presets, into the frame; l_assign gives every 64x64 its preset; a changed search's
// l_assign_c also lists the 64x64s CDEF redoes, and l_finish sizes their dispatch.

struct PfSelArgs {
    int32_t nsb, mono, maxBits, refine, cdefMode, rdmult, nPlanes;
};

// the search's choice; tg and the region are p_cdef_r's over the redo list (an indirect dispatch's
// threadgroups, and PfRegion)
struct PfSel {
    uint32_t tg[3];
    uint32_t n, sbCols;
    int32_t bits, same, active;
};

// the presets a picture applied, for the next picture's l_assign_c
struct PfCdef {
    int32_t bits;
    int32_t yPri[8], ySec[8], uvPri[8], uvSec[8];
};

static uint64_t lf_shuffle_xor(uint64_t v, ushort m) {
    return as_type<uint64_t>(simd_shuffle_xor(as_type<uint2>(v), m));
}

// lanes with `bit` clear keep their first M values and take their partner's, the others their last M
template <int M>
static void lf_halve(thread uint64_t (&v)[16], uint lane, ushort bit) {
    const bool hi = (lane & bit) != 0;
#pragma clang loop unroll(full)
    for (int j = 0; j < M; j++) {
        const uint64_t keep = hi ? v[j + M] : v[j], give = hi ? v[j] : v[j + M];
        v[j] = keep + lf_shuffle_xor(give, bit);
    }
}

#define LF_RESIDENT 4

// adds every pair's cost of a 64x64 (luma y, chroma uv), bounded by the kept presets' least (mask:
// the pairs kept), to u
static void lf_cost_sum(thread uint (&u)[16], uint4 y, uint4 uv, uint mask) {
    uint c[16];
    for (int p = 0; p < 16; p++) c[p] = y[p >> 2] + uv[p & 3];
    uint cur = 0xFFFFFFFFu;
    for (int p = 0; p < 16; p++) cur = (mask >> p) & 1 ? min(cur, c[p]) : cur;
    for (int p = 0; p < 16; p++) u[p] += min(c[p], cur);
}

// One threadgroup per cdef_bits (128 or 256 threads, each with a share of the 64x64s): the levels'
// searches are independent (each sets its presets anew before reading them). Every step reduces the
// 16 (luma, chroma) pairs' totals: within a SIMD-group by halving (each lane ends with one pair's
// sum), across them through threadgroup memory that every SIMD-group sums for itself, so a step
// has one barrier (the partial sums alternate between two arrays). Costs are 32-bit, as
// select_rows's (a 64x64's luma and chroma SSE stay under 2^29); totals 64-bit. A monochrome
// picture's chroma rows are zero, which makes its pairs' search luma's (ties go to chroma 0).
kernel void l_select(constant av1g_pf_frame &f [[buffer(0)]], device const uint4 *my [[buffer(2)]],
                     device const uint4 *muv [[buffer(3)]], device int32_t *levOut [[buffer(4)]],
                     device uint64_t *totOut [[buffer(5)]], constant PfSelArgs &a [[buffer(6)]],
                     device PfSel &sel [[buffer(7)]], uint level [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint warp [[simdgroup_index_in_threadgroup]], uint nthreads [[threads_per_threadgroup]],
                     uint nwarps [[simdgroups_per_threadgroup]]) {
    threadgroup uint64_t part[2][32][16];
    const int nsb = a.nsb, mono = a.mono;
    const int i = a.maxBits - (int)level;  // the longest search first
    if (i == 0) {
        // the 64x64s that code a cdef_idx (for l_choose)
        threadgroup uint32_t act[32];
        uint n = 0;
        for (int sb = (int)tid; sb < nsb; sb += (int)nthreads) n += f.cdefIdx[sb] >= 0;
        n = simd_sum(n);
        if (lane == 0) act[warp] = n;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint t = 0;
            for (uint s = 0; s < nwarps; s++) t += act[s];
            sel.active = (int32_t)t;
        }
    }
    // up to LF_RESIDENT 64x64s a thread are kept in registers (zero past the picture: they add 0)
    const bool resident = nsb <= LF_RESIDENT * (int)nthreads;
    uint4 ry[LF_RESIDENT], ruv[LF_RESIDENT];
    for (int m = 0; m < LF_RESIDENT; m++) {
        const int sb = (int)tid + m * (int)nthreads;
        const bool in = resident && sb < nsb;
        ry[m] = in ? my[sb] : uint4(0);
        ruv[m] = in && !mono ? muv[sb] : uint4(0);
    }
    uint levp = 0;  // preset g's pair (luma * 4 + chroma) in bits 4g..4g+3
    uint64_t best = 0;
    const int nb = 1 << i, steps = nb + (mono ? 0 : a.refine * nb);
    for (int st = 0; st < steps; st++) {
        const int k = st < nb ? st : nb - 1;
        if (st >= nb) levp >>= 4;  // drop the first preset (the ones past nb are 0)
        uint mask = 0;
        for (int g = 0; g < k; g++) mask |= 1u << ((levp >> (4 * g)) & 15);
        uint64_t v[16];
        if (resident) {
            // a few 64x64s a thread, from registers: their sums fit 32 bits (under 2^31), and so
            // does the first halving's
            uint u[16];
            for (int p = 0; p < 16; p++) u[p] = 0;
            for (int m = 0; m < LF_RESIDENT; m++) lf_cost_sum(u, ry[m], ruv[m], mask);
            const bool hi = (lane & 16) != 0;
            for (int j = 0; j < 8; j++) {
                const uint keep = hi ? u[j + 8] : u[j], give = hi ? u[j] : u[j + 8];
                v[j] = (uint64_t)keep + simd_shuffle_xor(give, (ushort)16);
            }
        } else {
            for (int p = 0; p < 16; p++) v[p] = 0;
            for (int sb = (int)tid; sb < nsb; sb += (int)nthreads) {
                uint u[16];
                for (int p = 0; p < 16; p++) u[p] = 0;
                lf_cost_sum(u, my[sb], mono ? uint4(0) : muv[sb], mask);
                for (int p = 0; p < 16; p++) v[p] += u[p];
            }
            lf_halve<8>(v, lane, 16);
        }
        // 16 values a lane -> 8 -> 4 -> 2 -> 1: lane l holds pair l >> 1's sum over the SIMD-group
        // (unrolled, so that v stays in registers)
        lf_halve<4>(v, lane, 8);
        lf_halve<2>(v, lane, 4);
        lf_halve<1>(v, lane, 2);
        v[0] += lf_shuffle_xor(v[0], 1);
        threadgroup uint64_t (&w)[32][16] = part[st & 1];
        if ((lane & 1) == 0) w[warp][lane >> 1] = v[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int p = (int)(lane & 15);
        uint64_t t = 0;
        for (uint s = lane >> 4; s < nwarps; s += 2) t += w[s][p];
        t += lf_shuffle_xor(t, 16);
        uint64_t key = (t << 4) | (uint64_t)p;  // the least total, the first pair on ties
        for (ushort o = 8; o >= 1; o >>= 1) key = min(key, lf_shuffle_xor(key, o));
        const uint bi = (uint)(key & 15);
        levp = (levp & ~(15u << (4 * k))) | (bi << (4 * k));
        best = key >> 4;
    }
    if (tid == 0) {
        for (int j = 0; j < 8; j++) {
            const uint q = (levp >> (4 * j)) & 15;
            levOut[i * 16 + j] = (int32_t)(q >> 2);
            levOut[i * 16 + 8 + j] = mono ? 0 : (int32_t)(q & 3);
        }
        totOut[i] = best;
    }
}

// l_select's choice: av1enc_cdef_bits and av1enc_cdef_presets, into the frame, and whether the
// presets are the previous picture's
kernel void l_choose(device av1g_pf_frame &f [[buffer(0)]], constant LfCand &cd [[buffer(1)]],
                     device const int32_t *levOut [[buffer(4)]], device const uint64_t *totOut [[buffer(5)]],
                     constant PfSelArgs &a [[buffer(6)]], device PfSel &sel [[buffer(7)]],
                     device const PfCdef &prev [[buffer(10)]]) {
    const int mono = a.mono, active = sel.active;
    // av1enc_cdef_bits, in integers: its doubles are exact for these (totals far below 2^42)
    int bits = 0;
    int64_t bestRd = 0;
    for (int i = 0; i <= a.maxBits; i++) {
        const int64_t nb = 1 << i, b = (int64_t)active * i + nb * 6 * (mono ? 1 : 2);
        const int64_t rd = ((b * 512 * a.rdmult + 256) >> 9) + (int64_t)totOut[i] * 2048;
        if (i == 0 || rd < bestRd) { bestRd = rd; bits = i; }
    }
    // av1enc_cdef_presets
    bool same = prev.bits == bits;
    for (int j = 0; j < 8; j++) {
        int yp = 0, ys = 0, up = 0, us = 0;
        if (j < (1 << bits)) {
            const int jy = levOut[bits * 16 + j], juv = levOut[bits * 16 + 8 + j];
            yp = cd.pri[jy / cd.nsec];
            ys = cd.sec[jy % cd.nsec];
            up = mono ? 0 : cd.pri[juv / cd.nsec];
            us = mono ? 0 : cd.sec[juv % cd.nsec];
            if (a.cdefMode == 1) {  // CDEF_ADAPTIVE: halve the signalled values
                yp >>= 1;
                up >>= 1;
                ys = ys == 4 ? 3 : ys;
                ys >>= 1;
                ys = ys == 3 ? 4 : ys;
                us = us == 4 ? 3 : us;
                us >>= 1;
                us = us == 3 ? 4 : us;
            }
        }
        same = same && prev.yPri[j] == yp && prev.ySec[j] == ys && prev.uvPri[j] == up && prev.uvSec[j] == us;
        f.cdefYPri[j] = yp;
        f.cdefYSec[j] = ys;
        f.cdefUVPri[j] = up;
        f.cdefUVSec[j] = us;
    }
    sel.bits = bits;
    sel.same = same;
    sel.n = 0;
}

kernel void l_assign(constant av1g_pf_frame &f [[buffer(0)]], device const uint32_t *my [[buffer(1)]],
                     device const uint32_t *muv [[buffer(2)]], device const int32_t *lev [[buffer(3)]],
                     constant int32_t *args [[buffer(4)]], device const PfSel &sel [[buffer(7)]],
                     uint sb [[thread_position_in_grid]]) {
    const int nc = args[0], nsb = args[1], mono = args[2];
    if ((int)sb >= nsb) return;
    if (f.cdefIdx[sb] < 0) return;
    f.cdefIdx[sb] = (int8_t)lf_assign(my, muv, lev + 16 * sel.bits, nc, mono, 1 << sel.bits, sb);
}

// A changed search's assignment: with the presets unchanged, the 64x64s outside the region take
// the preset they had (their SSE rows, and so the assignment, are unchanged); with new ones every
// 64x64 is assigned anew. CDEF redoes the region and every 64x64 whose strengths changed from what
// the previous picture applied (prev: its cdef_idx; old: its presets).
kernel void l_assign_c(constant av1g_pf_frame &f [[buffer(0)]], device const uint32_t *my [[buffer(1)]],
                       device const uint32_t *muv [[buffer(2)]], device const int32_t *lev [[buffer(3)]],
                       constant int32_t *args [[buffer(4)]], device PfSel &sel [[buffer(7)]],
                       device uint32_t *redo [[buffer(9)]], device const PfCdef &old [[buffer(10)]],
                       device const int8_t *prev [[buffer(11)]], device const uint8_t *inRegion [[buffer(12)]],
                       uint sb [[thread_position_in_grid]]) {
    const int nc = args[0], nsb = args[1], mono = args[2];
    if ((int)sb >= nsb) return;
    int now = f.cdefIdx[sb];
    const int before = prev[sb];
    if (now >= 0) {
        now = sel.same && !inRegion[sb] ? before : lf_assign(my, muv, lev + 16 * sel.bits, nc, mono, 1 << sel.bits, sb);
        f.cdefIdx[sb] = (int8_t)now;
    }
    const bool changed = now >= 0 && (before < 0 || f.cdefYPri[now] != old.yPri[before] || f.cdefYSec[now] != old.ySec[before]
                                      || f.cdefUVPri[now] != old.uvPri[before] || f.cdefUVSec[now] != old.uvSec[before]);
    if (inRegion[sb] || changed)
        redo[atomic_fetch_add_explicit((device atomic_uint *)&sel.n, 1u, memory_order_relaxed)] = sb;
}

// p_cdef_r's dispatch over the redo list (64-thread threadgroups, 256 threads a 64x64 and
// layer: luma, then both chroma planes, or 4:4:4's U, then V), and the presets kept for the next
// picture
kernel void l_finish(constant av1g_pf_frame &f [[buffer(0)]], constant PfSelArgs &a [[buffer(6)]],
                     device PfSel &sel [[buffer(7)]], device PfCdef &keep [[buffer(10)]]) {
    sel.tg[0] = sel.n * 4;
    sel.tg[1] = 1;
    sel.tg[2] = a.nPlanes == 1 ? 1 : f.chroma444 ? 3 : 2;
    sel.sbCols = (uint32_t)f.sbCols;
    keep.bits = sel.bits;
    for (int j = 0; j < 8; j++) {
        keep.yPri[j] = f.cdefYPri[j];
        keep.ySec[j] = f.cdefYSec[j];
        keep.uvPri[j] = f.cdefUVPri[j];
        keep.uvSec[j] = f.cdefUVSec[j];
    }
}

// ---------------------------------------------------------------------------
// Glass Act: the same filters over a list of 64x64s only (AV1MetalPostfilter.search with changed
// SBs): everything else keeps the previous picture's output. One thread per position of a listed
// SB; z = plane.

struct PfRegion {
    uint32_t n, sbCols;  // listed SBs, SBs per row
};

kernel void p_deblock_r(constant av1g_pf_frame &f [[buffer(0)]], constant int32_t &pass [[buffer(2)]],
                        constant PfRegion &R [[buffer(8)]], device const uint32_t *list [[buffer(9)]],
                        uint3 g [[thread_position_in_grid]]) {
    const int plane = (int)g.z, sub = av1g_pf_sub(&f, plane);
    const uint32_t j = g.x / 256, k = g.x % 256;  // 16 x 16 luma 4x4 positions per SB, 8 x 8 of 4:2:0 chroma
    if (j >= R.n) return;
    const int side = 16 >> sub;
    if ((int)k >= side * side) return;
    const uint32_t sb = list[j];
    // a 64-thread threadgroup takes an 8 x 8 of positions (a quarter of a luma 64x64, a chroma one),
    // as p_deblock's 8 x 8 threadgroups do, not a 16 x 4 strip
    const int q = (int)k >> 6, i = (int)k & 63;
    const int col = (int)(sb % R.sbCols) * side + (q & 1) * 8 + (i & 7), row = (int)(sb / R.sbCols) * side + (q >> 1) * 8 + (i >> 3);
    if (col >= (f.MiCols >> sub) || row >= (f.MiRows >> sub)) return;
    av1g_lf_edge(&f, plane, pass, row << sub, col << sub);
}

kernel void p_deblock_r_16(constant av1g_pf_frame &f [[buffer(0)]], constant int32_t &pass [[buffer(2)]],
                           constant PfRegion &R [[buffer(8)]], device const uint32_t *list [[buffer(9)]],
                           uint3 g [[thread_position_in_grid]]) {
    const int plane = (int)g.z, sub = av1g_pf_sub(&f, plane);
    const uint32_t j = g.x / 256, k = g.x % 256;
    if (j >= R.n) return;
    const int side = 16 >> sub;
    if ((int)k >= side * side) return;
    const uint32_t sb = list[j];
    const int q = (int)k >> 6, i = (int)k & 63;
    const int col = (int)(sb % R.sbCols) * side + (q & 1) * 8 + (i & 7), row = (int)(sb / R.sbCols) * side + (q >> 1) * 8 + (i >> 3);
    if (col >= (f.MiCols >> sub) || row >= (f.MiRows >> sub)) return;
    av1g_lf_edge_t<uint16_t, 10>(&f, plane, pass, row << sub, col << sub);
}

kernel void p_cdef_dir_r(constant av1g_pf_frame &f [[buffer(0)]], constant PfRegion &R [[buffer(8)]],
                         device const uint32_t *list [[buffer(9)]], uint gid [[thread_position_in_grid]]) {
    const uint32_t j = gid / 64, k = gid % 64;  // 8 x 8 blocks of 8x8 per SB
    if (j >= R.n) return;
    const uint32_t sb = list[j];
    const int bx = (int)(sb % R.sbCols) * 8 + (int)k % 8, by = (int)(sb / R.sbCols) * 8 + (int)k / 8;
    const int n8c = f.MiCols >> 1;
    if (bx >= n8c || by >= (f.MiRows >> 1)) return;
    int yDir = 0, var = 0;
    if (av1g_cdef_active_idx(&f, by * 2, bx * 2) >= 0)
        av1g_cdef_direction(f.plane[0] + (by * 8) * f.stride[0] + bx * 8, f.stride[0], &yDir, &var);
    f.cdefDirVar[by * n8c + bx] = (var << 3) | yDir;
}

kernel void p_cdef_dir_r_16(constant av1g_pf_frame &f [[buffer(0)]], constant PfRegion &R [[buffer(8)]],
                            device const uint32_t *list [[buffer(9)]], uint gid [[thread_position_in_grid]]) {
    const uint32_t j = gid / 64, k = gid % 64;
    if (j >= R.n) return;
    const uint32_t sb = list[j];
    const int bx = (int)(sb % R.sbCols) * 8 + (int)k % 8, by = (int)(sb / R.sbCols) * 8 + (int)k / 8;
    const int n8c = f.MiCols >> 1;
    if (bx >= n8c || by >= (f.MiRows >> 1)) return;
    int yDir = 0, var = 0;
    if (av1g_cdef_active_idx(&f, by * 2, bx * 2) >= 0)
        av1g_cdef_direction_t<10>(((device const uint16_t *)f.plane[0]) + (by * 8) * f.stride[0] + bx * 8, f.stride[0], &yDir, &var);
    f.cdefDirVar[by * n8c + bx] = (var << 3) | yDir;
}

// p_cdef over the listed 64x64s: 256 threads a 64x64 and layer (z = 0: luma, a 4x4 a thread, a
// threadgroup of 64 a 32x32; z = 1: chroma, a 4x2 a thread, U then V, a threadgroup a 32x16; 4:4:4:
// z = 1 U and z = 2 V as luma)
kernel void p_cdef_r(constant av1g_pf_frame &f [[buffer(0)]], device uint8_t *outY [[buffer(3)]],
                     device uint8_t *outU [[buffer(4)]], device uint8_t *outV [[buffer(5)]],
                     constant PfRegion &R [[buffer(8)]], device const uint32_t *list [[buffer(9)]],
                     uint3 g [[thread_position_in_grid]]) {
    const uint32_t j = g.x >> 8;
    const int k = (int)(g.x & 255);
    if (j >= R.n) return;
    const uint32_t sb = list[j];
    const int sbc = (int)(sb % R.sbCols), sbr = (int)(sb / R.sbCols);
    if (g.z == 0 || f.chroma444) {
        const int q = k >> 6, i = k & 63;
        const int c = sbc * 16 + (q & 1) * 8 + (i & 7), r = sbr * 16 + (q >> 1) * 8 + (i >> 3);
        if (c < f.MiCols && r < f.MiRows) pf_cdef_block_t<uint8_t, 8>(f, g.z == 0 ? outY : g.z == 1 ? outU : outV, (int)g.z, c * 4, r * 4, 16);
    } else {
        const int plane = 1 + (k >> 7), i = k & 127;
        const int c = sbc * 8 + (i & 7), r = sbr * 16 + (i >> 3);
        if (c < (f.MiCols >> 1) && r < f.MiRows) pf_cdef_block_t<uint8_t, 8>(f, plane == 1 ? outU : outV, plane, c * 4, r * 2, 8);
    }
}

kernel void p_cdef_r_16(constant av1g_pf_frame &f [[buffer(0)]], device uint16_t *outY [[buffer(3)]],
                        device uint16_t *outU [[buffer(4)]], device uint16_t *outV [[buffer(5)]],
                        constant PfRegion &R [[buffer(8)]], device const uint32_t *list [[buffer(9)]],
                        uint3 g [[thread_position_in_grid]]) {
    const uint32_t j = g.x >> 8;
    const int k = (int)(g.x & 255);
    if (j >= R.n) return;
    const uint32_t sb = list[j];
    const int sbc = (int)(sb % R.sbCols), sbr = (int)(sb / R.sbCols);
    if (g.z == 0 || f.chroma444) {
        const int q = k >> 6, i = k & 63;
        const int c = sbc * 16 + (q & 1) * 8 + (i & 7), r = sbr * 16 + (q >> 1) * 8 + (i >> 3);
        if (c < f.MiCols && r < f.MiRows) pf_cdef_block_t<uint16_t, 10>(f, g.z == 0 ? outY : g.z == 1 ? outU : outV, (int)g.z, c * 4, r * 4, 16);
    } else {
        const int plane = 1 + (k >> 7), i = k & 127;
        const int c = sbc * 8 + (i & 7), r = sbr * 16 + (i >> 3);
        if (c < (f.MiCols >> 1) && r < f.MiRows) pf_cdef_block_t<uint16_t, 10>(f, plane == 1 ? outU : outV, plane, c * 4, r * 2, 8);
    }
}

// the listed 64x64s of the planes from rows of the same strides (the ring the region's deblocking
// went wrong in, put back)
kernel void p_copy_r(constant av1g_pf_frame &f [[buffer(0)]], device const uint8_t *fromY [[buffer(3)]],
                     device const uint8_t *fromU [[buffer(4)]], device const uint8_t *fromV [[buffer(5)]],
                     constant PfRegion &R [[buffer(8)]], device const uint32_t *list [[buffer(9)]],
                     uint3 g [[thread_position_in_grid]]) {
    const int plane = (int)g.z, sub = av1g_pf_sub(&f, plane);
    const uint32_t j = g.x / 4096, k = g.x % 4096;
    if (j >= R.n) return;
    const int side = 64 >> sub;
    if ((int)k >= side * side) return;
    const uint32_t sb = list[j];
    const int x = (int)(sb % R.sbCols) * side + (int)k % side, y = (int)(sb / R.sbCols) * side + (int)k / side;
    if (x >= (f.MiCols * 4) >> sub || y >= (f.MiRows * 4) >> sub) return;
    const int ss = f.stride[plane];
    device const uint8_t *from = plane == 0 ? fromY : plane == 1 ? fromU : fromV;
    f.plane[plane][y * ss + x] = from[y * ss + x];
}

kernel void p_copy_r_16(constant av1g_pf_frame &f [[buffer(0)]], device const uint16_t *fromY [[buffer(3)]],
                        device const uint16_t *fromU [[buffer(4)]], device const uint16_t *fromV [[buffer(5)]],
                        constant PfRegion &R [[buffer(8)]], device const uint32_t *list [[buffer(9)]],
                        uint3 g [[thread_position_in_grid]]) {
    const int plane = (int)g.z, sub = av1g_pf_sub(&f, plane);
    const uint32_t j = g.x / 4096, k = g.x % 4096;
    if (j >= R.n) return;
    const int side = 64 >> sub;
    if ((int)k >= side * side) return;
    const uint32_t sb = list[j];
    const int x = (int)(sb % R.sbCols) * side + (int)k % side, y = (int)(sb / R.sbCols) * side + (int)k / side;
    if (x >= (f.MiCols * 4) >> sub || y >= (f.MiRows * 4) >> sub) return;
    const int ss = f.stride[plane];
    device const uint16_t *from = plane == 0 ? fromY : plane == 1 ? fromU : fromV;
    ((device uint16_t *)f.plane[plane])[y * ss + x] = from[y * ss + x];
}

kernel void l_cdef_sse_r(constant av1g_pf_frame &f [[buffer(0)]], constant LfCand &cd [[buffer(1)]],
                         device const uint8_t *s0 [[buffer(3)]], device const uint8_t *s1 [[buffer(4)]],
                         device const uint8_t *s2 [[buffer(5)]], device uint32_t *mse_y [[buffer(6)]],
                         device uint32_t *mse_uv [[buffer(7)]], constant PfRegion &R [[buffer(8)]],
                         device const uint32_t *list [[buffer(9)]], uint tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint32_t red[8][LF_NC];
    if (tg >= R.n) return;
    lf_cdef_sse_sb_t<uint8_t, 8>(f, cd, s0, s1, s2, mse_y, mse_uv, list[tg], tid, lane, warp, red);
}

kernel void l_cdef_sse_r_16(constant av1g_pf_frame &f [[buffer(0)]], constant LfCand &cd [[buffer(1)]],
                            device const uint16_t *s0 [[buffer(3)]], device const uint16_t *s1 [[buffer(4)]],
                            device const uint16_t *s2 [[buffer(5)]], device uint32_t *mse_y [[buffer(6)]],
                            device uint32_t *mse_uv [[buffer(7)]], constant PfRegion &R [[buffer(8)]],
                            device const uint32_t *list [[buffer(9)]], uint tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint warp [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint32_t red[8][LF_NC];
    if (tg >= R.n) return;
    lf_cdef_sse_sb_t<uint16_t, 10>(f, cd, s0, s1, s2, mse_y, mse_uv, list[tg], tid, lane, warp, red);
}
