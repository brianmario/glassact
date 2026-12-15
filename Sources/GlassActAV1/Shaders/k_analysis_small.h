// Glass Act: av1gpu's encoder/src/k_analysis_small.cuh (BSD-2, Sources/AV1Core/LICENSE), for Metal,
// with k_analysis.h's conventions: arguments by reference from buffers, the thread index a parameter,
// pointers into tables AV1G_CONST, into images `device`. Instantiated per shape in encoder.metal.
// open-loop analysis for small block shapes (W*H <= 64: 4x4, 4x8, 8x4, 8x8, 4x16, 16x4),
// ONE THREAD PER BLOCK: the same algorithm as k_analysis (SATD screening of 13 modes + angle deltas,
// top-K, exact-rate RD with DCT_DCT, tx-type search for the winner) in scalar code - no shuffles, no
// syncs, 32 blocks per warp instead of one.
#pragma once
#include "dev_tx.h"
#include "k_analysis.h"

template <int W, int H>
struct SmallTx {
    static constexpr constant int lw = TxD<W, H>::lw, lh = TxD<W, H>::lh;
    static constexpr constant int n = W * H;
};

// scalar forward transform: emit(i * W + j, out[i][j]) in raster order (H x W, row-major, no 32-clipping
// needed for these sizes). Glass Act: each coefficient goes to `emit` as it's made, so no thread holds
// the whole output block (its registers spilled).
template <int W, int H, typename Emit>
__attribute__((always_inline)) void fwd_scalar(thread const int16_t *res, int txSz, int txType, thread Emit &emit) {
    const int rk = av1g_row_kind(txType), ck = av1g_col_kind(txType);
    const int fud = av1g_flip_ud(txType), flr = av1g_flip_lr(txType);
    AV1G_CONST const float *Fc = g_fwd + g_fwdOff[ck][SmallTx<W, H>::lh];
    AV1G_CONST const float *Fr = g_fwd + g_fwdOff[rk][SmallTx<W, H>::lw];
    float tmp[H * W];
    // columns
#pragma unroll
    for (int j = 0; j < W; j++) {
        const int jj = flr ? W - 1 - j : j;
#pragma unroll
        for (int i = 0; i < H; i++) {
            float s = 0.f;
            if (ck == AV1G_K_IDT) s = Fc[i * H + i] * (float)res[(fud ? H - 1 - i : i) * W + jj];
            else {
#pragma unroll
                for (int k = 0; k < H; k++) s = fma(Fc[i * H + k], (float)res[(fud ? H - 1 - k : k) * W + jj], s);
            }
            tmp[i * W + j] = s;
        }
    }
    const float scale = g_txScale[txSz];
#pragma unroll
    for (int i = 0; i < H; i++)
#pragma unroll
        for (int j = 0; j < W; j++) {
            float s = 0.f;
            if (rk == AV1G_K_IDT) s = Fr[j * W + j] * tmp[i * W + j];
            else {
#pragma unroll
                for (int k = 0; k < W; k++) s = fma(Fr[j * W + k], tmp[i * W + k], s);
            }
            emit(i * W + j, s * scale);
        }
}

// Glass Act: coeff_bits for a 2D-class transform of a thread kernel's size, the rate of scan positions
// 0..eob-1 added to `bits` one coefficient at a time in scan order, as eval_scalar's loop over
// coeff_bits adds them. The neighbours' magnitudes come from a copy of the levels as min(|q|, 15)
// with two zero columns right and two zero rows below: the 2D class's neighbours (Sig_Ref_Diff_Offset
// and Mag_Ref_Offset_With_Tx_Class) are all right and below, so a neighbour outside the block reads
// 0, as coeff_bits skips it. The same whole-number contexts, so the same table entries in the same
// order of adds.
template <int W, int H>
__attribute__((always_inline)) void rate_2d_small(thread float &bits, int eob, const thread int16_t *q, AV1G_CONST const uint16_t *scan,
                                              int txSz, int dcCtx, AV1G_CONST const float *C) {
    constexpr int PW = W + 2, lw = TxD<W, H>::lw;
    uint8_t lv[PW * (H + 2)];
#pragma unroll
    for (int i = 0; i < H + 2; i++)
#pragma unroll
        for (int j = 0; j < PW; j++) {
            int a = 0;
            if (i < H && j < W) {
                a = q[i * W + j];
                a = a < 0 ? -a : a;
                a = min(a, 15);
            }
            lv[i * PW + j] = (uint8_t)a;
        }
    const int txSzCtx = (AV1G_T(Tx_Size_Sqr)[txSz] + AV1G_T(Tx_Size_Sqr_Up)[txSz] + 1) >> 1;
    const int brsz = min(txSzCtx, (int)AV1G_TX_32X32);
    for (int c = 0; c < eob; c++) {
        const int pos = scan[c];
        const int qv = q[pos];
        const int v = qv < 0 ? -qv : qv;
        const int level = v < 15 ? v : 15;
        const int row = pos >> lw, col = pos - (row << lw);
        const int p = row * PW + col;
        float b;
        if (c == eob - 1) {
            const int bctx = c == 0 ? 0 : c <= (H << lw) / 8 ? 1 : c <= (H << lw) / 4 ? 2 : 3;
            b = C[CID(coeff_base_eob[txSzCtx][0][bctx]) + min(level, 3) - 1];
        } else {
            const int mag = min((int)lv[p + 1], 3) + min((int)lv[p + PW], 3) + min((int)lv[p + PW + 1], 3) + min((int)lv[p + 2], 3) +
                            min((int)lv[p + 2 * PW], 3);
            int bctx = min((mag + 1) >> 1, 4);
            if (row == 0 && col == 0) bctx = 0;
            else bctx += AV1G_T(Coeff_Base_Ctx_Offset)[txSz][min(row, 4)][min(col, 4)];
            b = C[CID(coeff_base[txSzCtx][0][bctx]) + min(level, 3)];
        }
        if (level > 2) {
            int mag = (int)lv[p + 1] + (int)lv[p + PW] + (int)lv[p + PW + 1];
            mag = min((mag + 1) >> 1, 6);
            const int brctx = pos == 0 ? mag : (row < 2 && col < 2) ? mag + 7 : mag + 14;
            const uint32_t cid = CID(coeff_br[brsz][0][brctx]);
            int rem = level - 3;
            for (int i = 0; i < 4; i++) {
                const int k = min(rem, 3);
                b += C[cid + k];
                rem -= k;
                if (k < 3) break;
            }
        }
        if (v) {
            if (c == 0) b += C[CID(dc_sign[0][dcCtx]) + (qv < 0)];
            else b += 1.0f;
            if (v > 14) {
                const int xg = v - 14;
                const int len = 31 - (int)clz((uint)(xg));
                b += (float)(2 * len + 1);
            }
        }
        bits += b;
    }
}

struct SmallQuantEmit {
    thread int16_t *q;
    thread const EvalIn *e;
    int den;
    thread float *dist;
    __attribute__((always_inline)) void operator()(int idx, float v) {
        const int step = av1g_qm_step(idx == 0 ? e->dcQ : e->acQ, e->qm, idx);
        const float a = fabs(v) * (float)den / (float)step;
        const float wr = e->qm ? 32.f / (float)e->qm[idx] : 1.f;
        int l = a < e->zbin ? 0 : (int)(a + (e->qmRnd ? e->rnd * wr : e->rnd));
        l = min(l, 16383);
        const int qv = v < 0 ? -l : l;
        q[idx] = (int16_t)qv;
        const float dq = l ? (float)av1g_dequant_coef(qv, step, den) : 0.f;
        const float d = v - dq;
        *dist = fma(d * d, e->qmDist ? wr * wr : 1.f, *dist);
    }
};

template <int W, int H>
__attribute__((always_inline)) EvalOut eval_scalar(thread const int16_t *res, thread const EvalIn &e) {
    constexpr int n = W * H;
    int16_t q[n];
    const int den = av1g_dq_denom(e.txSz);
    float dist = 0.f;
    SmallQuantEmit emit{q, &e, den, &dist};
    fwd_scalar<W, H>(res, e.txSz, e.txType, emit);
    AV1G_CONST const uint16_t *scan = av1g_get_scan(e.txSz, e.txType);
    int eob = 0;
    for (int k = n - 1; k >= 0; k--)
        if (q[scan[k]]) { eob = k + 1; break; }
    float bits = base_bits(e, eob);
    if (eob > 0) {
        const int txClass = av1g_tx_class(e.txType);
        if (txClass == AV1G_TX_CLASS_2D) rate_2d_small<W, H>(bits, eob, q, scan, e.txSz, e.dcCtx, e.C);
        else
            for (int k = 0; k < eob; k++) bits += coeff_bits(k, eob, q, scan, e.txSz, txClass, 0, e.dcCtx, e.C);
    }
    EvalOut o;
    o.D = g_txg[e.txSz][e.txType] * dist;
    o.R = bits;
    o.eob = eob;
    return o;
}

template <int W, int H>
__attribute__((always_inline)) float ga_small_satd(bool flat, thread const uint8_t *s, thread const uint8_t *A,
                                                   thread const uint8_t *L, int dcv, thread const PredCand &pc) {
    if (flat) return 0.f;
    float t = 0.f;
    for (int sy = 0; sy < H; sy += 4)
        for (int sx = 0; sx < W; sx += 4) {
            int d[16];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int j = 0; j < 4; j++)
                    d[i * 4 + j] = (int)s[(sy + i) * W + sx + j] - pred_fast(pc, sy + i, sx + j, A, L, dcv);
            t += hadamard4_abs(d);
        }
    return t;
}

__attribute__((always_inline)) void ga_small_insert(thread int *cands, thread float *topJ, int K, int c, float j) {
    if (j < topJ[K - 1]) {
        int k = K - 1;
        while (k > 0 && topJ[k - 1] > j) { topJ[k] = topJ[k - 1]; cands[k] = cands[k - 1]; k--; }
        topJ[k] = j; cands[k] = c;
    }
}

template <int W, int H, int EL>
__attribute__((always_inline)) void ga_small_residual(int c, bool edgeFilter, int haveLeft, int haveAbove, int x, int y,
                                                      int maxX, int maxY, thread const uint8_t *ea, thread const uint8_t *el,
                                                      thread const uint8_t *A, thread const uint8_t *L, int dcv,
                                                      thread const uint8_t *s, thread uint8_t *pa, thread uint8_t *pl,
                                                      thread int16_t *res) {
    typedef SmallTx<W, H> T;
    const int m = cand_mode(c);
    const bool ef = edgeFilter && av1g_is_directional(m);
    int upA = 0, upL = 0;
    if (ef) {
        for (int k = 0; k < EL; k++) { pa[k] = ea[k]; pl[k] = el[k]; }
        av1g_edge_prepare(pangle_of(m, cand_delta(c)), T::lw, T::lh, 0, haveLeft, haveAbove, x, y, maxX, maxY,
                          pa + AV1G_EDGE_OFF, pl + AV1G_EDGE_OFF, &upA, &upL);
    }
    const PredCand pc = pred_cand(c, T::lw, T::lh);
#pragma unroll
    for (int i = 0; i < H; i++)
#pragma unroll
        for (int j = 0; j < W; j++) {
            const int pr = ef ? av1g_pred_pixel_up(m, pangle_of(m, cand_delta(c)), i, j, T::lw, T::lh, pa + AV1G_EDGE_OFF,
                                                   pl + AV1G_EDGE_OFF, upA, upL)
                              : pred_fast(pc, i, j, A, L, dcv);
            res[i * W + j] = (int16_t)((int)s[i * W + j] - pr);
        }
}

template <int W, int H, int BS>
kernel void k_analysis_small(constant GpBatch &B [[buffer(0)]], constant GpParams &P [[buffer(1)]],
                             constant uint32_t &nTotal [[buffer(2)]], uint gb [[thread_position_in_grid]]) {
    typedef SmallTx<W, H> T;
    if (gb >= nTotal) return;
    device const uint32_t *starts = B.shImgStart + (size_t)BS * (B.nimg + 1);
    int lo = 0, hi = B.nimg - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (starts[mid] <= gb) lo = mid; else hi = mid - 1;
    }
    device const GpImage &I = B.img[lo];
    const int nbx = I.shNbx[BS];
    uint32_t li = gb - starts[lo];
    if (B.mlList) {  // Glass Act: learned pruning's list of the blocks still analyzed (k_ml_list)
        if (gb >= B.mlCount[BS]) return;
        li = B.mlList[I.shOff[BS] + gb];
    } else if (B.sbList) {  // Glass Act: only the listed SBs (one image)
        const uint32_t per = (64 / W) * (64 / H), sb = B.sbList[gb / per], k = gb % per;
        const int bx = (int)ga_umod(sb, (uint)I.sbCols) * (64 / W) + (int)(k % (64 / W));
        const int by = (int)ga_udiv(sb, (uint)I.sbCols) * (64 / H) + (int)(k / (64 / W));
        if (bx >= nbx || by >= I.shNby[BS]) return;
        li = (uint32_t)(by * nbx + bx);
    }
    const int x = (int)ga_umod(li, (uint)nbx) * W, y = (int)ga_udiv(li, (uint)nbx) * H;
    device GpBlockRes &out = B.blk[I.shOff[BS] + li];
    if (x >= I.MiCols * 4 || y >= I.MiRows * 4) { out.J = GP_INF; out.ncand = 0; return; }
    if (B.sbKeep && B.sbKeep[I.sbBase + (y >> 6) * I.sbCols + (x >> 6)]) return;  // unchanged source
    device GpInterRes *ir = ga_inter_of<W, H>(B, I, BS, li);
    if (ir && P.interSkipsIntra && ir->zero && ir->J < GP_INF) { out.J = ir->J; out.ncand = 0; ir->isInter = 1; return; }  // no intra search
    if (W * H < 64 && B.inter && P.interSkipsIntra && I.shNbx[AV1G_BLOCK_8X8] > 0) {
        // Glass Act: below 8x8 (no inter of its own), none where the 8x8 around it predicts from the
        // previous picture with nothing to code: the partition keeps that 8x8
        device const GpInterRes &i8 = B.inter[I.shOff[AV1G_BLOCK_8X8] + (uint32_t)(y >> 3) * I.shNbx[AV1G_BLOCK_8X8] + (x >> 3)];
        if (i8.zero && i8.J < GP_INF) { out.J = GP_INF; out.ncand = 0; return; }
    }
    constexpr int txSz = (W == 4 && H == 4) ? AV1G_TX_4X4 : (W == 8 && H == 8) ? AV1G_TX_8X8 : (W == 4 && H == 8) ? AV1G_TX_4X8
                       : (W == 8 && H == 4) ? AV1G_TX_8X4 : (W == 4 && H == 16) ? AV1G_TX_4X16 : (W == 16 && H == 4) ? AV1G_TX_16X4
                       : (W == 8 && H == 16) ? AV1G_TX_8X16 : AV1G_TX_16X8;
    const int set = av1g_get_tx_set_intra(txSz, 0);
    const TileBox tb = tile_of(I, x, y);
    const int haveLeft = x > tb.x0, haveAbove = y > tb.y0;
    const int haveAR = ol_decoded(x + W, y - 1, x, y, 0, tb);
    const int haveBL = ol_decoded(x - 1, y + H, x, y, 0, tb);
    const int maxX = I.MiCols * 4 - 1, maxY = I.MiRows * 4 - 1;
    device const uint8_t *src = I.src[0] + (size_t)y * I.spitch[0] + x;
    const int sp = I.spitch[0];
    const int qidx = sb_qindex(I, x, y);
    const float lambda = gp_lambda(qidx, P.lambdaMul) * ssim_scale(I, x, y, W, H);
    const float lamS = P.satdLambda * sqrt(lambda);
    AV1G_CONST const float *C = g_cost[I.qctx];
    if (prune_flat(I, P, x, y, W, H, qidx)) { ga_merge_inter(out, ir, GP_INF); out.ncand = 0; return; }
    constexpr int EL = AV1G_EDGE_OFF + 2 * (W + H) + 8;
    uint8_t ea[EL], el[EL];
    thread uint8_t *A = ea + AV1G_EDGE_OFF, *L = el + AV1G_EDGE_OFF;
    build_edges_par(I.src[0], sp, x, y, T::lw, T::lh, haveLeft, haveAbove, haveAR, haveBL, maxX, maxY, A, L, 0, 1);
    const int dcv = av1g_dc_value(A, L, haveLeft, haveAbove, T::lw, T::lh);
    uint8_t s[W * H];
#pragma unroll
    for (int i = 0; i < H; i++)
#pragma unroll
        for (int j = 0; j < W; j++) s[i * W + j] = src[i * sp + j];
    // Glass Act: a flat block whose prediction edges are flat too is predicted exactly by every
    // mode: every candidate screens at 0 and its RD is an all-zero block's (k_analysis.h)
    bool flat = true;
    for (int i = 0; i < W * H; i++) flat = flat && s[i] == s[0];
    for (int i = -1; i < W + H; i++) flat = flat && A[i] == s[0];
    for (int i = 0; i < W + H; i++) flat = flat && L[i] == s[0];
    device const GpExtCand *ext = ga_fixed ? nullptr : (device const GpExtCand *)B.extCand[BS];
    int K = ga_fixed ? 1 : min(P.K, GP_MAXK);
    int cands[GP_MAXK];
    int nc = 0;
    if (ext) {
        device const GpExtCand *ec = ext + (size_t)(B.extOff[BS * B.nimg + lo] + li) * B.extTopK;
        for (int k = 0; k < B.extTopK && nc < GP_MAXK; k++) {
            const int m = ec[k].mode;
            if (m >= 13) continue;
            cands[nc++] = cand_pack(m, (BS >= AV1G_BLOCK_8X8 && av1g_is_directional(m)) ? ec[k].delta : 0);
        }
        K = min(K, nc);
    } else {
        float topJ[GP_MAXK];
        for (int k = 0; k < K; k++) { cands[k] = -1; topJ[k] = GP_INF; }
        float dirJ[8];
        const uint mm = ml_mode_mask(I, x, y, W, H);  // Glass Act: learned mode pruning's modes
        // Glass Act: DC, V and H in the transform domain, from each 4x4's source transform once
        // (warp_screen_modes: H(src - pred) = H(src) - H(pred) in integers, and those predictors'
        // transforms are 16 dcv at (0, 0), 4 wh4(A) in row 0, 4 wh4(L) in column 0): the same
        // whole-number SATDs, a quarter of each the same float as satd_pc's sum of quarters
        int aDVH[3] = {0, 0, 0};
        if (!flat && (mm & 7u)) {
            for (int sy = 0; sy < H; sy += 4)
                for (int sx = 0; sx < W; sx += 4) {
                    int4 rr[4];
#pragma unroll
                    for (int r = 0; r < 4; r++) {
                        const int o = (sy + r) * W + sx;
                        rr[r] = ga_wh4(s[o], s[o + 1], s[o + 2], s[o + 3]);
                    }
                    int4 c[4];  // c[i][j]: row i, column j
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        const int4 o = ga_wh4(rr[0][j], rr[1][j], rr[2][j], rr[3][j]);
                        c[0][j] = o.x; c[1][j] = o.y; c[2][j] = o.z; c[3][j] = o.w;
                    }
                    const int4 ra = ga_wh4(A[sx], A[sx + 1], A[sx + 2], A[sx + 3]) * 4;
                    const int4 rl = ga_wh4(L[sy], L[sy + 1], L[sy + 2], L[sy + 3]) * 4;
                    const int t0 = ga_abs4(c[0]), tot = t0 + ga_abs4(c[1]) + ga_abs4(c[2]) + ga_abs4(c[3]);
                    aDVH[0] += tot - abs(c[0].x) + abs(c[0].x - 16 * dcv);
                    aDVH[1] += tot - t0 + ga_abs4(c[0] - ra);
                    aDVH[2] += tot - abs(c[0].x) - abs(c[1].x) - abs(c[2].x) - abs(c[3].x) + abs(c[0].x - rl.x) +
                               abs(c[1].x - rl.y) + abs(c[2].x - rl.z) + abs(c[3].x - rl.w);
                }
        }
#pragma unroll
        for (int m = 0; m < 13; m++) {
            if (!(mm >> m & 1)) continue;
            const int c = cand_pack(m, 0);
            const PredCand pc0 = pred_cand0(m, T::lw, T::lh);
            const float j = (m < 3 ? (float)aDVH[m] * 0.25f : ga_small_satd<W, H>(flat, s, A, L, dcv, pc0)) + lamS * ga_mode_bits(BS, C, c);
            if (m >= AV1G_V_PRED && m <= AV1G_D67_PRED) dirJ[m - AV1G_V_PRED] = j;
            ga_small_insert(cands, topJ, K, c, j);
        }
        if (P.deltas && mm == 0x1FFFu && BS >= AV1G_BLOCK_8X8) {
            int b0 = 0, b1 = 1;
            if (dirJ[b1] < dirJ[b0]) { b0 = 1; b1 = 0; }
            for (int k = 2; k < 8; k++) {
                if (dirJ[k] < dirJ[b0]) { b1 = b0; b0 = k; }
                else if (dirJ[k] < dirJ[b1]) b1 = k;
            }
            for (int t = 0; t < 2; t++)
                for (int d = -3; d <= 3; d++) {
                    if (!d) continue;
                    const int c = cand_pack(AV1G_V_PRED + (t ? b1 : b0), d);
                    const PredCand pcd = pred_cand(c, T::lw, T::lh);
                    ga_small_insert(cands, topJ, K, c, ga_small_satd<W, H>(flat, s, A, L, dcv, pcd) + lamS * ga_mode_bits(BS, C, c));
                }
        }
        nc = 0;
        while (nc < K && cands[nc] >= 0) nc++;
    }
    // ---- RD ----
    const int hasC = av1g_has_chroma(BS, y >> 2, x >> 2, I.mono);
    const float overhead = (hasC ? P.uvOverheadBits : 0.f) + g_avgSkip0;
    EvalIn e;
    e.txSz = txSz; e.plane = 0;
    e.dcQ = av1g_dc_q(qidx); e.acQ = av1g_ac_q(qidx);
    e.rnd = P.rnd; e.zbin = P.zbin;
    e.skipCtx = 0; e.dcCtx = 0; e.reduced = 0; e.C = C;
    e.qmDist = ga_fixed ? 0 : P.qmDist; e.qmRnd = ga_fixed ? 0 : P.qmRnd;  // (without a matrix they weigh by 1) e.resEnergy = 0;
    int16_t res[W * H];
    uint8_t pa[EL], pl[EL];
    const bool useEF = !ga_fixed && I.edgeFilter;
    float bestJ = GP_INF;
    int bestK = 0, bestTx = AV1G_DCT_DCT;
    const float flatR = flat ? base_bits(e, 0) : 0.f;  // (e's type and direction don't enter it)
    for (int k = 0; k < nc && k < K; k++) {
        const int c = cands[k];
        if (flat) {
            const float J = 0.f + lambda * (flatR + ga_mode_bits(BS, C, c) + overhead);
            if (J < bestJ) { bestJ = J; bestK = k; }
            continue;
        }
        ga_small_residual<W, H, EL>(c, useEF, haveLeft, haveAbove, x, y, maxX, maxY, ea, el, A, L, dcv, s, pa, pl, res);
        e.txType = AV1G_DCT_DCT;
        e.intraDir = cand_mode(c);
        e.qm = ga_fixed ? nullptr : av1g_qm(I.usingQm, I.qm[0], 0, txSz, AV1G_DCT_DCT);
        const EvalOut o = eval_scalar<W, H>(res, e);
        const float J = o.D + lambda * (o.R + ga_mode_bits(BS, C, c) + overhead);
        if (J < bestJ) { bestJ = J; bestK = k; }
    }
    if (nc > 0 && !ga_fixed && P.txSearch && set != AV1G_TX_SET_DCTONLY && !flat) {
        const int c = cands[bestK];
        ga_small_residual<W, H, EL>(c, useEF, haveLeft, haveAbove, x, y, maxX, maxY, ea, el, A, L, dcv, s, pa, pl, res);
        e.intraDir = cand_mode(c);
        for (int t = 1; t < 16; t++) {
            if (!av1g_tx_type_in_set_intra(set, t)) continue;
            e.txType = t;
            e.qm = av1g_qm(I.usingQm, I.qm[0], 0, txSz, t);
            const EvalOut o = eval_scalar<W, H>(res, e);
            const float J = o.D + lambda * (o.R + ga_mode_bits(BS, C, c) + overhead);
            if (J < bestJ) { bestJ = J; bestTx = t; }
        }
    }
    ga_merge_inter(out, ir, nc ? bestJ : GP_INF);
    out.tx = (uint8_t)bestTx;
    int m = 0;
    if (nc) out.cand[m++] = (uint8_t)cands[bestK];
    for (int k = 0; k < nc && k < K; k++)
        if (k != bestK) out.cand[m++] = (uint8_t)cands[k];
    out.ncand = (uint8_t)m;
}
