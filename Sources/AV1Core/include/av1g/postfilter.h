/* av1g/postfilter.h - the decoder's post-filters for intra frames, header-only and
 * host + device (one implementation shared by the CPU backend, the GPU kernels and engines):
 *   deblocking loop filter  (spec 7.14)   av1g_lf_edge()   one 4-sample edge segment
 *   CDEF                    (spec 7.15)   av1g_cdef_setup() + av1g_cdef_pixel(), or av1g_cdef_block()
 *
 * The frame is described by av1g_pf_frame: plane pointers plus the 4x4-granular maps the
 * filters read (Skips, LoopfilterTxSizes per plane, cdef_idx per 64x64).  Build the maps
 * with av1g_pf_frame_init(), cdefIdx[] = -1, then av1g_pf_mark_block() for every block of
 * the record (blocks never overlap, so one thread per block is fine).
 *
 * Order (spec 7.14 / 7.15): deblock every plane - pass 0 (vertical edges) of a plane
 * completes before its pass 1 (horizontal edges); within a pass all edges are independent
 * - then CDEF reads the deblocked frame and writes a separate output frame; all 8x8 blocks
 * are independent.  8-bit, 4:2:0, 4:4:4 or monochrome, no segmentation / delta-lf / lossless;
 * lfLevel[] are the effective levels (Y vertical, Y horizontal, U, V).  In 4:4:4 (chroma444) the
 * chroma planes are filtered on luma's grid: every 4x4 edge, and 8x8 CDEF blocks whose direction is
 * luma's, with chroma's filter lengths and damping as in 4:2:0 (rust/av1/src/postfilter.rs).
 *
 * Define AV1G_PF_STAT(kind) before including to count filter paths (tests only).
 *
 * Glass Act: for Metal, the frame's pointers are device addresses (AV1G_DEV) and the filters
 * read the frame from the `constant` address space (AV1G_CONST). */
#ifndef AV1G_POSTFILTER_H
#define AV1G_POSTFILTER_H

#include <stddef.h>
#include <stdint.h>
#include "av1g/hd.h"
#include "av1g/dsp.h"
#include "av1g/blockinfo.h"
#include "av1g/decisions.h"

#ifndef AV1G_PF_STAT
#define AV1G_PF_STAT(kind) ((void)0)
#endif
enum { AV1G_PF_LF_MASKED = 0, AV1G_PF_LF_NARROW_HEV, AV1G_PF_LF_NARROW, AV1G_PF_LF_WIDE6, AV1G_PF_LF_WIDE8, AV1G_PF_LF_WIDE16,
       AV1G_PF_CDEF_SKIP8X8, AV1G_PF_CDEF_FILTERED, AV1G_PF_CDEF_CLAMPED, AV1G_PF_STAT_COUNT };

typedef struct av1g_pf_frame {
    int W, H, MiRows, MiCols, mono;
    int chroma444;                       /* Glass Act: 1: 4:4:4 (chroma planes luma's size), 0: 4:2:0 (half each way) */
    AV1G_DEV uint8_t *plane[3];          /* frame being deblocked in place / CDEF source */
    int stride[3];
    AV1G_DEV uint8_t *skip;              /* Skips (bit 0), MiRows x MiCols, stride MiCols; bit 1 (AV1G_PF_LF_ZERO): the block's loop filter level is 0;
                                            AV1G_PF_SKIP_W128 / H128: a skipped inter block 128 wide / high;
                                            AV1G_PF_SKIP_W64 / H64 (4:4:4): one 64 wide / high */
    AV1G_DEV uint8_t *lfTx[3];           /* LoopfilterTxSizes: luma like skip; chroma (MiRows >> ss) x (MiCols >> ss), stride MiCols >> ss */
    AV1G_DEV int8_t *cdefIdx;            /* per 64x64, raster, stride sbCols; -1 = no CDEF (no non-skip block in it) */
    AV1G_DEV int32_t *cdefDirVar;        /* optional (GPU path): per luma 8x8, (var << 3) | yDir, stride MiCols/2 */
    int sbCols, sbRows;
    int lfLevel[4];             /* effective loop filter levels Y vert, Y horz, U, V (0..63); 0 = off */
    int sharpness;              /* 0..7 */
    int enableCdef;
    int cdefDamping;            /* CdefDamping = cdef_damping_minus_3 + 3 */
    int cdefYPri[8], cdefYSec[8], cdefUVPri[8], cdefUVSec[8];  /* sec strengths are 0, 1, 2, 4 */
    int bitDepth;               /* Glass Act: 0 or 8 = 8-bit uint8_t samples, 10 = 10-bit uint16_t samples (stride in samples) */
} av1g_pf_frame;

/* Copies the frame-level parameters; pointers are left for the caller. */
template <typename FpPtr, typename FPtr>
AV1G_HD void av1g_pf_frame_init(FpPtr fp, FPtr f) {
    f->W = (int)fp->width;
    f->H = (int)fp->height;
    f->MiRows = av1g_mi_rows((int)fp->height);
    f->MiCols = av1g_mi_cols((int)fp->width);
    f->mono = fp->monochrome;
    f->chroma444 = fp->version >= 2 && fp->chroma_format == AV1G_CHROMA_444;
    f->sbCols = (f->MiCols + 15) >> 4;
    f->sbRows = (f->MiRows + 15) >> 4;
    for (int i = 0; i < 4; i++) f->lfLevel[i] = fp->loop_filter_level[i];
    if (!fp->loop_filter_level[0] && !fp->loop_filter_level[1]) f->lfLevel[2] = f->lfLevel[3] = 0;
    f->sharpness = fp->loop_filter_sharpness;
    f->enableCdef = fp->enable_cdef;
    f->cdefDamping = fp->cdef_damping_minus_3 + 3;
    for (int i = 0; i < 8; i++) {
        f->cdefYPri[i] = fp->cdef_y_pri[i];
        f->cdefYSec[i] = fp->cdef_y_sec[i];
        f->cdefUVPri[i] = fp->cdef_uv_pri[i];
        f->cdefUVSec[i] = fp->cdef_uv_sec[i];
    }
    f->bitDepth = (fp->version >= 2 && fp->bit_depth == 10) ? 10 : 0;
}

/* The chroma planes' subsampling, both ways (1: 4:2:0, 0: 4:4:4), and plane p's (0 for luma). */
AV1G_HD int av1g_pf_ss(AV1G_CONST const av1g_pf_frame *f) { return f->chroma444 ? 0 : 1; }
AV1G_HD int av1g_pf_sub(AV1G_CONST const av1g_pf_frame *f, int plane) { return plane ? av1g_pf_ss(f) : 0; }
AV1G_HD int av1g_pf_bd(AV1G_CONST const av1g_pf_frame *f) { return f->bitDepth == 10 ? 10 : 8; }

/* The skip map's bit for a block whose loop filter level is 0: an inter block of an inter frame
 * with fp.lf_inter_off (Glass Act). */
#define AV1G_PF_LF_ZERO 2
/* The skip map's bits for a skipped inter block 128 wide (W128) or 128 high (H128), with 128x128
 * superblocks: its tx edges inside it (its 64x64 tx blocks' at 64 samples) aren't block edges and
 * aren't filtered.  Deblocking's applyFilter is isTxEdge && (isBlockEdge || !skip || isIntra) (spec
 * 7.14.2): every tx edge of an intra block or a coded one is filtered, and a skipped inter block's
 * tx edges are its block edges (its tx size is Max_Tx_Size_Rect, the block's size) except inside
 * one larger than 64 that way. */
#define AV1G_PF_SKIP_W128 4
#define AV1G_PF_SKIP_H128 8
/* The skip map's bits for a skipped inter block 64 wide (W64) or 64 high (H64) of a 4:4:4 frame: its
 * chroma tx blocks are 32 that way (av1g_uv_tx_size_ss), and their edge at 32 inside it isn't a block
 * edge, so it isn't filtered (libaom av1_loopfilter.c set_lpf_parameters: between two skipped inter
 * blocks only a prediction block's edge is).  Only 4:4:4 frames' maps have them, and only chroma
 * reads them (a skipped inter block's luma tx is the block's size, up to 64). */
#define AV1G_PF_SKIP_W64 16
#define AV1G_PF_SKIP_H64 32
/* av1g_pf_mark_block_flags' per-block flags (p_mark's lfZero bytes): the block's loop filter level
 * is 0 (an inter block with fp.lf_inter_off; implies AV1G_PF_BLK_INTER), the block is inter. */
#define AV1G_PF_BLK_LF_ZERO 1
#define AV1G_PF_BLK_INTER 2

/* Writes one block's entries into the maps (Skips / LoopfilterTxSizes / cdef_idx); flags:
 * AV1G_PF_BLK_LF_ZERO, AV1G_PF_BLK_INTER.  A non-skip block larger than 64x64 sets the cdef_idx of
 * every 64x64 it covers (spec read_cdef). */
template <typename BlkPtr>
AV1G_HD void av1g_pf_mark_block_flags(AV1G_CONST const av1g_pf_frame *f, BlkPtr b, int flags) {
    const int r0 = b->mi_row, c0 = b->mi_col, bs = b->bsize;
    const int bw4 = av1g_bw4(bs), bh4 = av1g_bh4(bs);
    const int txY = av1g_luma_tx_size(bs, b->tx_depth);
    const int inter = (flags & (AV1G_PF_BLK_LF_ZERO | AV1G_PF_BLK_INTER)) != 0;
    const int ss = av1g_pf_ss(f);
    int sk = b->skip ? 1 : 0;
    if (flags & AV1G_PF_BLK_LF_ZERO) sk |= AV1G_PF_LF_ZERO;
    if (b->skip && inter) {
        if (bw4 > 16) sk |= AV1G_PF_SKIP_W128;
        else if (bw4 == 16 && !ss) sk |= AV1G_PF_SKIP_W64;
        if (bh4 > 16) sk |= AV1G_PF_SKIP_H128;
        else if (bh4 == 16 && !ss) sk |= AV1G_PF_SKIP_H64;
    }
    for (int y = r0; y < r0 + bh4 && y < f->MiRows; y++)
        for (int x = c0; x < c0 + bw4 && x < f->MiCols; x++) {
            const size_t k = (size_t)y * f->MiCols + x;
            f->skip[k] = (uint8_t)sk;
            f->lfTx[0][k] = (uint8_t)txY;
        }
    if (av1g_has_chroma_ss(bs, r0, c0, f->mono, ss)) {
        const int uvSz = av1g_uv_bsize_ss(bs, ss), txUV = av1g_uv_tx_size_ss(bs, ss);
        const int cr = f->MiRows >> ss, cc = f->MiCols >> ss, y0 = r0 >> ss, x0 = c0 >> ss;
        const int w = av1g_bw4(uvSz), h = av1g_bh4(uvSz);
        for (int y = y0; y < y0 + h && y < cr; y++)
            for (int x = x0; x < x0 + w && x < cc; x++) {
                f->lfTx[1][(size_t)y * cc + x] = (uint8_t)txUV;
                f->lfTx[2][(size_t)y * cc + x] = (uint8_t)txUV;
            }
    }
    if (f->enableCdef && !b->skip)
        for (int y = r0; y < r0 + bh4 && y < f->MiRows; y += 16)
            for (int x = c0; x < c0 + bw4 && x < f->MiCols; x += 16)
                f->cdefIdx[(size_t)(y >> 4) * f->sbCols + (x >> 4)] = b->cdef_idx;
}

/* av1g_pf_mark_block_flags; lfZero: the block's loop filter level is 0 (AV1G_PF_LF_ZERO: an inter
 * block). */
template <typename BlkPtr>
AV1G_HD void av1g_pf_mark_block_ex(AV1G_CONST const av1g_pf_frame *f, BlkPtr b, int lfZero) {
    av1g_pf_mark_block_flags(f, b, lfZero ? AV1G_PF_BLK_LF_ZERO : 0);
}

template <typename BlkPtr>
AV1G_HD void av1g_pf_mark_block(AV1G_CONST const av1g_pf_frame *f, BlkPtr b) { av1g_pf_mark_block_ex(f, b, 0); }

/* ---------------- deblocking ---------------- */
AV1G_HD int av1g_iabs(int x) { return x < 0 ? -x : x; }

/* The wide filter (7.14.6.4) of one line: 2n outputs around the edge, each the rounded sum of its
 * 2n + 1 taps, clamped to the samples -(n + 1) .. n, with the taps within n2 of it counted twice.
 * Glass Act: the samples are read once (a[k + n + 1]), and an output's sum slides to the next
 * one's: one sample leaves and one enters.  (The same whole-number sums as the spec's loop over
 * every tap of every output.)  Called with constants, so the loops unroll. */
template <typename Sample>
AV1G_HD void av1g_lf_wide_t(AV1G_DEV Sample *q0p, ptrdiff_t step, int n, int n2, int log2Size) {
    int a[14];
    AV1G_UNROLL
    for (int k = 0; k < 2 * n + 2; k++) a[k] = (int)q0p[(k - n - 1) * step];
    int box = n * a[0];
    AV1G_UNROLL
    for (int k = 1; k <= n + 1; k++) box += a[k];
    AV1G_UNROLL
    for (int i = 0; i < 2 * n; i++) {  /* the output at i - n: a[i + 1] */
        const int t = box + a[i + 1] + (n2 ? a[i] + a[i + 2] : 0);
        q0p[(i - n) * step] = (Sample)av1g_round2(t, log2Size);
        box += a[i + n + 2 < 2 * n + 1 ? i + n + 2 : 2 * n + 1] - a[i + 1 > n ? i + 1 - n : 0];
    }
}

AV1G_HD void av1g_lf_wide(AV1G_DEV uint8_t *q0p, ptrdiff_t step, int n, int n2, int log2Size) {
    av1g_lf_wide_t<uint8_t>(q0p, step, n, n2, log2Size);
}

/* Sample filtering process (7.14.6) for one line across an edge.  q0p points at q0 and
 * step is the distance between successive samples across the edge (1 or the stride).
 * limit/blimit/thresh are already shifted left by (BD - 8). */
template <typename Sample, int BD>
AV1G_HD void av1g_lf_line_t(AV1G_DEV Sample *q0p, ptrdiff_t step, int plane, int filterSize, int limit, int blimit, int thresh) {
#define S_(k) ((int)q0p[(k) * step])
    constexpr int bdShift = BD - 8;
    constexpr int flatThresh = 1 << bdShift;
    constexpr int mid = 1 << (BD - 1);
    const int q0 = S_(0), q1 = S_(1), p0 = S_(-1), p1 = S_(-2);
    const int filterLen = filterSize == 4 ? 4 : plane ? 6 : filterSize == 8 ? 8 : 16;
    int mask = (av1g_iabs(p1 - p0) > limit) | (av1g_iabs(q1 - q0) > limit) |
               (av1g_iabs(p0 - q0) * 2 + av1g_iabs(p1 - q1) / 2 > blimit);
    int q2 = 0, p2 = 0, q3 = 0, p3 = 0;
    if (filterLen >= 6) { q2 = S_(2); p2 = S_(-3); mask |= (av1g_iabs(p2 - p1) > limit) | (av1g_iabs(q2 - q1) > limit); }
    if (filterLen >= 8) { q3 = S_(3); p3 = S_(-4); mask |= (av1g_iabs(p3 - p2) > limit) | (av1g_iabs(q3 - q2) > limit); }
    if (mask) { AV1G_PF_STAT(AV1G_PF_LF_MASKED); return; }  /* filterMask == 0 */
    const int hevMask = (av1g_iabs(p1 - p0) > thresh) | (av1g_iabs(q1 - q0) > thresh);
    int flatMask = 0, flatMask2 = 0;
    if (filterSize >= 8) {
        int m = (av1g_iabs(p1 - p0) > flatThresh) | (av1g_iabs(q1 - q0) > flatThresh) |
                (av1g_iabs(p2 - p0) > flatThresh) | (av1g_iabs(q2 - q0) > flatThresh);
        if (filterLen >= 8) m |= (av1g_iabs(p3 - p0) > flatThresh) | (av1g_iabs(q3 - q0) > flatThresh);
        flatMask = !m;
    }
    if (filterSize >= 16 && flatMask) {
        const int q4 = S_(4), q5 = S_(5), q6 = S_(6), p4 = S_(-5), p5 = S_(-6), p6 = S_(-7);
        const int m = (av1g_iabs(p6 - p0) > flatThresh) | (av1g_iabs(q6 - q0) > flatThresh) |
                      (av1g_iabs(p5 - p0) > flatThresh) | (av1g_iabs(q5 - q0) > flatThresh) |
                      (av1g_iabs(p4 - p0) > flatThresh) | (av1g_iabs(q4 - q0) > flatThresh);
        flatMask2 = !m;
    }
    if (filterSize == 4 || !flatMask) {  /* narrow filter (7.14.6.3): +4/+3 do not shift with BitDepth */
        AV1G_PF_STAT(hevMask ? AV1G_PF_LF_NARROW_HEV : AV1G_PF_LF_NARROW);
#define C4(v) av1g_clip3(-mid, mid - 1, (v))
        const int ps1 = p1 - mid, ps0 = p0 - mid, qs0 = q0 - mid, qs1 = q1 - mid;
        int filter = hevMask ? C4(ps1 - qs1) : 0;
        filter = C4(filter + 3 * (qs0 - ps0));
        const int filter1 = C4(filter + 4) >> 3, filter2 = C4(filter + 3) >> 3;
        q0p[0] = (Sample)(C4(qs0 - filter1) + mid);
        q0p[-step] = (Sample)(C4(ps0 + filter2) + mid);
        if (!hevMask) {
            const int fr = av1g_round2(filter1, 1);
            q0p[step] = (Sample)(C4(qs1 - fr) + mid);
            q0p[-2 * step] = (Sample)(C4(ps1 + fr) + mid);
        }
#undef C4
        return;
    }
    /* wide filter (7.14.6.4) */
    const int log2Size = (filterSize == 8 || !flatMask2) ? 3 : 4;
    const int n = log2Size == 4 ? 6 : plane == 0 ? 3 : 2;
    AV1G_PF_STAT(n == 6 ? AV1G_PF_LF_WIDE16 : n == 3 ? AV1G_PF_LF_WIDE8 : AV1G_PF_LF_WIDE6);
    if (n == 6) av1g_lf_wide_t<Sample>(q0p, step, 6, 1, 4);
    else if (n == 3) av1g_lf_wide_t<Sample>(q0p, step, 3, 0, 3);
    else av1g_lf_wide_t<Sample>(q0p, step, 2, 1, 3);
#undef S_
}

AV1G_HD void av1g_lf_line(AV1G_DEV uint8_t *q0p, ptrdiff_t step, int plane, int filterSize, int limit, int blimit, int thresh) {
    av1g_lf_line_t<uint8_t, 8>(q0p, step, plane, filterSize, limit, blimit, thresh);
}

/* Edge loop filter process (7.14.2): plane, pass, luma 4x4 position (row, col) - the 4
 * lines of one edge segment.  Callers visit row/col in steps of 2 for 4:2:0 chroma (1 << ss). */
template <typename Sample, int BD>
AV1G_HD void av1g_lf_edge_t(AV1G_CONST const av1g_pf_frame *f, int plane, int pass, int row, int col) {
    const int sub = av1g_pf_sub(f, plane);
    const int x = col * 4, y = row * 4;
    if (x >= f->W || y >= f->H) return;
    if (pass == 0 && x == 0) return;
    if (pass == 1 && y == 0) return;
    row |= sub;
    col |= sub;
    const int xP = x >> sub, yP = y >> sub;
    const int prevRow = row - ((pass == 1) << sub), prevCol = col - ((pass == 0) << sub);
    const int s = f->MiCols >> sub;
    const int txSz = f->lfTx[plane][(size_t)(row >> sub) * s + (col >> sub)];
    const int prevTxSz = f->lfTx[plane][(size_t)(prevRow >> sub) * s + (prevCol >> sub)];
    /* level 0 on both sides (lf_inter_off's inter blocks): not filtered */
    if (f->skip[(size_t)row * f->MiCols + col] & f->skip[(size_t)prevRow * f->MiCols + prevCol] & AV1G_PF_LF_ZERO) return;
    /* applyFilter = isTxEdge && (isBlockEdge || !skip || isIntra): an intra block's edges are its
     * tx edges, and a coded one's; a skipped inter block's tx edges are its block edges but inside
     * one 128 wide / high (AV1G_PF_SKIP_W128 / H128: at 64 samples, off the 128 grid), and in 4:4:4
     * chroma inside one 64 wide / high (AV1G_PF_SKIP_W64 / H64: at 32, off the 64 grid) */
    const int sk = f->skip[(size_t)row * f->MiCols + col];
    int cur, prev;
    if (pass == 0) {
        cur = AV1G_T(Tx_Width)[txSz];
        prev = AV1G_T(Tx_Width)[prevTxSz];
        if (xP & (cur - 1)) return;
        if ((sk & AV1G_PF_SKIP_W128) && ((xP << sub) & 127)) return;
        if (plane && (sk & AV1G_PF_SKIP_W64) && (xP & 63)) return;
    } else {
        cur = AV1G_T(Tx_Height)[txSz];
        prev = AV1G_T(Tx_Height)[prevTxSz];
        if (yP & (cur - 1)) return;
        if ((sk & AV1G_PF_SKIP_H128) && ((yP << sub) & 127)) return;
        if (plane && (sk & AV1G_PF_SKIP_H64) && (yP & 63)) return;
    }
    const int baseSize = prev < cur ? prev : cur;
    const int cap = plane ? 8 : 16;
    const int filterSize = baseSize < cap ? baseSize : cap;
    /* frame-level levels: the re-evaluation at (prevRow, prevCol) when lvl == 0 gives the same value */
    const int lvl = f->lfLevel[plane == 0 ? pass : plane + 1];
    if (lvl == 0) return;
    const int shift = f->sharpness > 4 ? 2 : f->sharpness > 0 ? 1 : 0;
    const int rawLimit = f->sharpness > 0 ? av1g_clip3(1, 9 - f->sharpness, lvl >> shift) : ((lvl >> shift) > 1 ? lvl >> shift : 1);
    constexpr int bdShift = BD - 8;
    const int limit = rawLimit << bdShift;
    const int blimit = (2 * (lvl + 2) + rawLimit) << bdShift;
    const int thresh = (lvl >> 4) << bdShift;
    AV1G_DEV Sample *pl = (AV1G_DEV Sample *)f->plane[plane];
    const int st = f->stride[plane];
    const ptrdiff_t step = pass == 0 ? 1 : st;
    for (int i = 0; i < 4; i++) {
        AV1G_DEV Sample *q0 = pl + (size_t)(yP + (pass == 0) * i) * st + xP + (pass == 1) * i;
        av1g_lf_line_t<Sample, BD>(q0, step, plane, filterSize, limit, blimit, thresh);
    }
}

AV1G_HD void av1g_lf_edge(AV1G_CONST const av1g_pf_frame *f, int plane, int pass, int row, int col) {
    av1g_lf_edge_t<uint8_t, 8>(f, plane, pass, row, col);
}

/* Whole-frame deblocking in the spec's order (host reference). */
AV1G_HD void av1g_deblock_frame(AV1G_CONST const av1g_pf_frame *f) {
    if (!f->lfLevel[0] && !f->lfLevel[1]) return;
    for (int p = 0; p < (f->mono ? 1 : 3); p++) {
        if (p > 0 && !f->lfLevel[1 + p]) continue;
        const int step = 1 << av1g_pf_sub(f, p);
        for (int pass = 0; pass < 2; pass++)
            for (int row = 0; row < f->MiRows; row += step)
                for (int col = 0; col < f->MiCols; col += step) av1g_lf_edge(f, p, pass, row, col);
    }
}

/* ---------------- CDEF ---------------- */
AV1G_HD int av1g_floor_log2(uint32_t x) {  /* FloorLog2; -1 for 0 */
#ifdef __CUDA_ARCH__
    return 31 - __clz((int)x);
#elif defined(__METAL_VERSION__)
    return 31 - (int)clz(x);  /* clz(0) == 32 */
#else
    return x ? 31 - __builtin_clz(x) : -1;
#endif
}

/* CDEF direction process (7.15.2) for the 8x8 luma block at src */
template <int BD, typename SrcPtr>
AV1G_HD void av1g_cdef_direction_t(SrcPtr src, int stride, AV1G_THR int *yDir, AV1G_THR int *var) {
    constexpr int bdShift = BD - 8;
    int cost[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int partial[8][15];
    AV1G_UNROLL
    for (int i = 0; i < 8; i++)
        AV1G_UNROLL
        for (int j = 0; j < 15; j++) partial[i][j] = 0;
    AV1G_UNROLL
    for (int i = 0; i < 8; i++)
        AV1G_UNROLL
        for (int j = 0; j < 8; j++) {
            const int x = ((int)src[i * stride + j] >> bdShift) - 128;
            partial[0][i + j] += x;
            partial[1][i + j / 2] += x;
            partial[2][i] += x;
            partial[3][3 + i - j / 2] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - i / 2 + j] += x;
            partial[6][j] += x;
            partial[7][i / 2 + j] += x;
        }
    const int Div[9] = {0, 840, 420, 280, 210, 168, 140, 120, 105};  /* Div_Table (7.15.2) */
    AV1G_UNROLL
    for (int i = 0; i < 8; i++) {
        cost[2] += partial[2][i] * partial[2][i];
        cost[6] += partial[6][i] * partial[6][i];
    }
    cost[2] *= Div[8];
    cost[6] *= Div[8];
    AV1G_UNROLL
    for (int i = 0; i < 7; i++) {
        cost[0] += (partial[0][i] * partial[0][i] + partial[0][14 - i] * partial[0][14 - i]) * Div[i + 1];
        cost[4] += (partial[4][i] * partial[4][i] + partial[4][14 - i] * partial[4][14 - i]) * Div[i + 1];
    }
    cost[0] += partial[0][7] * partial[0][7] * Div[8];
    cost[4] += partial[4][7] * partial[4][7] * Div[8];
    AV1G_UNROLL
    for (int i = 1; i < 8; i += 2) {
        AV1G_UNROLL
        for (int j = 0; j < 4 + 1; j++) cost[i] += partial[i][3 + j] * partial[i][3 + j];
        cost[i] *= Div[8];
        AV1G_UNROLL
        for (int j = 0; j < 4 - 1; j++)
            cost[i] += (partial[i][j] * partial[i][j] + partial[i][10 - j] * partial[i][10 - j]) * Div[2 * j + 2];
    }
    int bestCost = 0, d = 0;
    AV1G_UNROLL
    for (int i = 0; i < 8; i++)
        if (cost[i] > bestCost) { bestCost = cost[i]; d = i; }
    *yDir = d;
    *var = (bestCost - cost[(d + 4) & 7]) >> 10;
}

template <typename SrcPtr>
AV1G_HD void av1g_cdef_direction(SrcPtr src, int stride, AV1G_THR int *yDir, AV1G_THR int *var) {
    av1g_cdef_direction_t<8>(src, stride, yDir, var);
}

/* constrain() of 7.15.3 with dampingAdj = Max(0, damping - FloorLog2(threshold)) precomputed */
AV1G_HD int av1g_cdef_constrain_adj(int diff, int threshold, int dampingAdj) {
    if (!threshold) return 0;
    const int a = av1g_iabs(diff);
    const int v = av1g_clip3(0, a, threshold - (a >> dampingAdj));
    return diff < 0 ? -v : v;
}
AV1G_HD int av1g_cdef_damping_adj(int threshold, int damping) {
    const int d = threshold ? damping - av1g_floor_log2((uint32_t)threshold) : 0;
    return d > 0 ? d : 0;
}
AV1G_HD int av1g_cdef_constrain(int diff, int threshold, int damping) {
    return av1g_cdef_constrain_adj(diff, threshold, av1g_cdef_damping_adj(threshold, damping));
}

/* Per-8x8 CDEF parameters (7.15.1).  filtered == 0: the block is copied unchanged. */
typedef struct av1g_cdef_blk {
    int filtered;
    int yPri, ySec, yDir, uvPri, uvSec, uvDir;
} av1g_cdef_blk;

/* cdef_idx of the 8x8 block at luma 4x4 position (r, c) (even), or -1 when CDEF leaves it
 * unchanged (no CDEF in its 64x64, or all four 4x4s skipped). */
AV1G_HD int av1g_cdef_active_idx(AV1G_CONST const av1g_pf_frame *f, int r, int c) {
    const int idx = f->cdefIdx[(size_t)(r >> 4) * f->sbCols + (c >> 4)];
    if (idx < 0) return -1;
    AV1G_DEV const uint8_t *sk = f->skip;
    const size_t mc = (size_t)f->MiCols;
    if (sk[r * mc + c] & sk[(r + 1) * mc + c] & sk[r * mc + c + 1] & sk[(r + 1) * mc + c + 1] & 1) return -1;
    return idx;
}

/* Strengths / directions of an active block from its direction-process outputs (7.15.1). */
template <int BD>
AV1G_HD av1g_cdef_blk av1g_cdef_params_t(AV1G_CONST const av1g_pf_frame *f, int idx, int yDir, int var) {
    constexpr int coeffShift = BD - 8;
    av1g_cdef_blk o;
    o.filtered = 1;
    const int pri = f->cdefYPri[idx];
    o.yDir = pri == 0 ? 0 : yDir;
    int varStr = 0;
    if (var >> 6) { varStr = av1g_floor_log2((uint32_t)(var >> 6)); if (varStr > 12) varStr = 12; }
    /* Spec 7.15.1: shift primary strength left by (BitDepth - 8) BEFORE var_str modulation. */
    o.yPri = var ? (((pri << coeffShift) * (4 + varStr)) + 8) >> 4 : 0;
    o.ySec = f->cdefYSec[idx] << coeffShift;
    o.uvPri = f->cdefUVPri[idx] << coeffShift;
    o.uvSec = f->cdefUVSec[idx] << coeffShift;
    o.uvDir = o.uvPri == 0 ? 0 : yDir;  /* Cdef_Uv_Dir[1][1] (4:2:0) and [0][0] (4:4:4) are the identity */
    return o;
}

AV1G_HD av1g_cdef_blk av1g_cdef_params(AV1G_CONST const av1g_pf_frame *f, int idx, int yDir, int var) {
    return av1g_cdef_params_t<8>(f, idx, yDir, var);
}

/* r, c: 8x8 block position in luma 4x4 units (even).  src0: deblocked luma plane. */
template <typename SrcPtr>
AV1G_HD av1g_cdef_blk av1g_cdef_setup(AV1G_CONST const av1g_pf_frame *f, SrcPtr src0, int stride0, int r, int c) {
    av1g_cdef_blk o = {0, 0, 0, 0, 0, 0, 0};
    const int idx = av1g_cdef_active_idx(f, r, c);
    if (idx < 0) {
        if (f->cdefIdx[(size_t)(r >> 4) * f->sbCols + (c >> 4)] >= 0) AV1G_PF_STAT(AV1G_PF_CDEF_SKIP8X8);
        return o;
    }
    int yDir, var;
    av1g_cdef_direction(src0 + (size_t)(r * 4) * stride0 + c * 4, stride0, &yDir, &var);
    return av1g_cdef_params(f, idx, yDir, var);
}

/* Cdef_Directions (7.15.3): a direction's two taps' (dy, dx).  (A table of the file, not of the
 * function: a GPU thread doesn't build it for every sample.) */
AV1G_TABLE(int8_t, Cdef_Directions, [8][2][2], {-1, 1, -2, 2, 0, 1, -1, 2, 0, 1, 0, 2, 0, 1, 1, 2,
                                               1,  1, 2,  2, 1, 0, 2,  1, 1, 0, 2, 0, 1, 0, 2, -1})

/* CDEF filter process (7.15.3) for the sample at plane coordinates (x, y) of the deblocked
 * plane src.  damping: CdefDamping + (BD - 8) for luma, minus 1 for chroma. */
template <int BD, typename SrcPtr>
AV1G_HD int av1g_cdef_pixel_t(AV1G_CONST const av1g_pf_frame *f, SrcPtr src, int sstride, int plane, int x, int y, int priStr,
                              int secStr, int damping, int dir) {
    constexpr int coeffShift = BD - 8;
    const int sub = av1g_pf_sub(f, plane);
    const int x0v = (int)src[(size_t)y * sstride + x];
    /* Glass Act: a strength of 0 leaves its taps unread.  They add nothing to the sum, and the
     * clamp to every tap's range, theirs included, can't bind without them: a set's weights total
     * 12 (2 * (4 + 2) or 2 * (3 + 3) primary, 4 * (2 + 1) secondary) and a constrained difference
     * is no larger than the difference and has its sign, so with one set the sum is within
     * [-12 D-, 12 D+] of that set's largest differences below and above the sample, and
     * (8 + sum - (sum < 0)) >> 4 within [-D-, D+].  The same samples, fewer loads. */
    if (!priStr && !secStr) return x0v;
    const int priAdj = av1g_cdef_damping_adj(priStr, damping), secAdj = av1g_cdef_damping_adj(secStr, damping);
    const int priOdd = (priStr >> coeffShift) & 1;
    int sum = 0, mx = x0v, mn = x0v;
    /* two samples or more from every edge of the frame: every tap is inside it */
    const int inside = x >= 2 && y >= 2 && (((y + 2) << sub) >> 2) < f->MiRows && (((x + 2) << sub) >> 2) < f->MiCols;
    AV1G_UNROLL
    for (int k = 0; k < 2; k++)
        AV1G_UNROLL
        for (int sign = -1; sign <= 1; sign += 2)
            AV1G_UNROLL
            for (int t = 0; t < 3; t++) {  /* t = 0: primary tap (dir), 1/2: secondary (dir - 2, dir + 2) */
                if (!(t == 0 ? priStr : secStr)) continue;
                const int dd = t == 0 ? dir : (dir + (t == 1 ? -2 : 2)) & 7;
                const int yy = y + sign * AV1G_T(Cdef_Directions)[dd][k][0], xx = x + sign * AV1G_T(Cdef_Directions)[dd][k][1];
                /* is_inside_filter_region: the frame (MiRows x MiCols in luma 4x4 units) */
                if (!inside && (yy < 0 || xx < 0 || ((yy << sub) >> 2) >= f->MiRows || ((xx << sub) >> 2) >= f->MiCols)) continue;
                const int p = (int)src[(size_t)yy * sstride + xx];
                /* Cdef_Pri_Taps[(priStr >> (BD - 8)) & 1][k] ({4, 2}, {3, 3}) and Cdef_Sec_Taps[k] ({2, 1}) */
                if (t == 0) sum += (priOdd ? 3 : 4 - 2 * k) * av1g_cdef_constrain_adj(p - x0v, priStr, priAdj);
                else sum += (2 - k) * av1g_cdef_constrain_adj(p - x0v, secStr, secAdj);
                mx = p > mx ? p : mx;
                mn = p < mn ? p : mn;
            }
    const int v = x0v + ((8 + sum - (sum < 0)) >> 4);
    if (v < mn || v > mx) AV1G_PF_STAT(AV1G_PF_CDEF_CLAMPED);
    return av1g_clip3(mn, mx, v);
}

template <typename SrcPtr>
AV1G_HD int av1g_cdef_pixel(AV1G_CONST const av1g_pf_frame *f, SrcPtr src, int sstride, int plane, int x, int y, int priStr,
                            int secStr, int damping, int dir) {
    return av1g_cdef_pixel_t<8>(f, src, sstride, plane, x, y, priStr, secStr, damping, dir);
}

/* CDEF block process (7.15.1) for the 8x8 luma block at 4x4 position (r, c), all planes:
 * source = deblocked frame (f->plane / f->stride), dst = CdefFrame. */
AV1G_HD void av1g_cdef_block(AV1G_CONST const av1g_pf_frame *f, AV1G_DEV uint8_t *const AV1G_THR *dst, AV1G_THR const int *dstride, int r, int c) {
    const av1g_cdef_blk o = av1g_cdef_setup(f, f->plane[0], f->stride[0], r, c);
    if (o.filtered) AV1G_PF_STAT(AV1G_PF_CDEF_FILTERED);
    for (int p = 0; p < (f->mono ? 1 : 3); p++) {
        const int sub = av1g_pf_sub(f, p), x0 = (c * 4) >> sub, y0 = (r * 4) >> sub, w = 8 >> sub;
        AV1G_DEV const uint8_t *src = f->plane[p];
        const int ss = f->stride[p];
        for (int i = 0; i < w; i++)
            for (int j = 0; j < w; j++) {
                int v = src[(size_t)(y0 + i) * ss + x0 + j];
                if (o.filtered)
                    v = p == 0 ? av1g_cdef_pixel(f, src, ss, 0, x0 + j, y0 + i, o.yPri, o.ySec, f->cdefDamping, o.yDir)
                               : av1g_cdef_pixel(f, src, ss, p, x0 + j, y0 + i, o.uvPri, o.uvSec, f->cdefDamping - 1, o.uvDir);
                dst[p][(size_t)(y0 + i) * dstride[p] + x0 + j] = (uint8_t)v;
            }
    }
}

/* Whole-frame CDEF (host reference): f->plane = deblocked frame, dst = output frame. */
AV1G_HD void av1g_cdef_frame(AV1G_CONST const av1g_pf_frame *f, AV1G_DEV uint8_t *const AV1G_THR *dst, AV1G_THR const int *dstride) {
    for (int r = 0; r < f->MiRows; r += 2)
        for (int c = 0; c < f->MiCols; c += 2) av1g_cdef_block(f, dst, dstride, r, c);
}

#endif
