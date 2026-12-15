// Metal GPU encoder kernels for Glass Act's GSC4 screen codec (MSL 3.1).
//
// Produces 100% legal GSC4 bitstreams whose GPU reconstruction is bit-exact with both
// CPU `DecoderSession` and `MetalDecoderSession` (zero pixel diffs across Y/Co/Cg/BGRA8).
//
// Zero intra-frame serial prediction chain:
//   CB 1 (Inter): Ingest BGRA->YCoCg-R+BGR0 & SB32 diff -> Ref hash (dirty slots only)
//                 -> Multi-ref integer GMV voting + 80-sample 16x16 qpel GMV voting
//   CB 2 (Inter): SB32 GlobalSkip/Solid -> Inter32 -> Dynamic Coarse Layer + Intra32
//                 -> MB16 Pass 2B -> B8 Pass 2B -> Pass 3A (MB16 + Even B8)
//                 -> Pass 3B (Odd B8 Checkerboard) -> Pass 4 (O(1) Pin-Drop Inter IBC)
//   CB 1 (Key):   Entire Key Frame in ONE command buffer (Ingest+Solid -> O(1) Pin-Drop Key IBC
//                 -> Coarse -> Intra32 -> MB16 -> B8 -> Pass 3B Odd -> Pass 4 Key IBC commit)

// --- Context IDs matching `codec.rs` ---
constant uint CTX_SB32_MODE     = 0u;
constant uint CTX_MB16_MODE     = 1u;
constant uint CTX_B8_MODE       = 2u;
constant uint CTX_GLOBAL_MV_IDX = 3u;
constant uint CTX_MV_HAS_DELTA  = 4u;
constant uint CTX_MV_SIGN       = 5u;
constant uint CTX_MV_CLASS      = 6u;
constant uint CTX_MV_BIT        = 7u;
constant uint CTX_IBC_PAL_IDX   = 8u;
constant uint CTX_CACHE_HI      = 9u;
constant uint CTX_CACHE_LO      = 10u;
constant uint CTX_INTRA_EVEN    = 11u;
constant uint CTX_INTRA_ODD     = 12u;
constant uint CTX_CHROMA_MODE   = 13u;
constant uint CTX_TX_INTRA      = 14u;
constant uint CTX_TX_INTER      = 15u;
constant uint CTX_SPLIT_4X4     = 16u;
constant uint CTX_HAS_RESID     = 17u;
constant uint CTX_PAL_COUNT     = 18u;
constant uint CTX_PAL_MATCH_L   = 19u;
constant uint CTX_PAL_MATCH_U   = 20u;
constant uint CTX_PAL_LIT       = 21u;
constant uint CTX_COARSE_ACTIVE = 22u;
constant uint CTX_CBP_Y         = 23u;
constant uint CTX_CBP_C         = 24u;
constant uint CTX_LAST_CG_8     = 25u;
constant uint CTX_LAST_CG_16    = 26u;
constant uint CTX_LAST_CG_32    = 27u;
constant uint CTX_SUB_EOB       = 28u;
constant uint CTX_EOB_BIT       = 29u;
constant uint CTX_COEFF_SIGN    = 30u;
constant uint CTX_COEFF_TAIL    = 31u;
constant uint CTX_SOLID_VAL     = 32u;
constant uint CTX_CG_CODED_BASE = 33u;
constant uint CTX_SIG_BASE      = 39u;
constant uint CTX_LVL_BASE      = 64u;

constant uint IBC_CUSTOM_IDX    = 32u;
constant uint GOLDEN_REF_IDX    = 5u;

// Perceptual chroma R-D weights matching `color::ycocg_rd_weight_chroma()`
constant float W_CO = 0.55f / 6.0f;
constant float W_CG = 0.55f * 0.25f;
// Exact RGB-proportional patch SSE chroma weights matching `screen::patch_sse_8x8()`
constant float W_PATCH_CO = 1.0f / 6.0f;
constant float W_PATCH_CG = 0.25f;

// Decision kinds
constant uchar SB32_SKIP_ZERO   = 0u;
constant uchar SB32_GLOBAL_SKIP = 1u;
constant uchar SB32_SOLID       = 2u;
constant uchar SB32_SPLIT16     = 3u;
constant uchar SB32_SKIP_GOLDEN = 4u;
constant uchar SB32_INTER       = 5u;
constant uchar SB32_INTRA       = 6u;
constant uchar SB32_UNDECIDED   = 255u;

constant uchar MB16_SKIP_ZERO   = 0u;
constant uchar MB16_INTER       = 1u;
constant uchar MB16_INTRA       = 2u;
constant uchar MB16_SOLID       = 3u;
constant uchar MB16_SPLIT8      = 4u;
constant uchar MB16_SKIP_GOLDEN = 5u;
constant uchar MB16_UNDECIDED   = 255u;

constant uchar B8_SKIP_ZERO     = 0u;
constant uchar B8_INTER         = 1u;
constant uchar B8_INTRA         = 2u;
constant uchar B8_IBC           = 3u;
constant uchar B8_CACHE         = 4u;
constant uchar B8_PALETTE       = 5u;
constant uchar B8_SKIP_GOLDEN   = 6u;
constant uchar B8_DEFERRED      = 253u;
constant uchar B8_PENDING_IBC   = 254u;
constant uchar B8_UNDECIDED     = 255u;

// Enable flag bits in `EncodeUniforms::enable_flags`
constant uint EF_IBC             = 1u << 0;
constant uint EF_PATCH_CACHE     = 1u << 1;
constant uint EF_PALETTE         = 1u << 2;
constant uint EF_CHECKERBOARD    = 1u << 3;
constant uint EF_TX_SKIP         = 1u << 4;
constant uint EF_ADAPTIVE_CHROMA = 1u << 5;
constant uint EF_QPEL            = 1u << 6;
constant uint EF_GOLDEN          = 1u << 7;

// Hash table sizes (powers of 2)
constant uint REF_HT_SIZE   = 1u << 20;
constant uint REF_HT_MASK   = REF_HT_SIZE - 1u;
constant uint GMV_VOTE_SIZE = 4096u;
constant uint GMV_VOTE_MASK = GMV_VOTE_SIZE - 1u;
constant uint IBC_HT_SIZE   = 1u << 21;
constant uint IBC_HT_MASK   = IBC_HT_SIZE - 1u;
constant uint IBC_FREQ_SIZE = 4096u;
constant uint IBC_FREQ_MASK = IBC_FREQ_SIZE - 1u;
constant uint CACHE_HT_SIZE = 4096u;
constant uint CACHE_HT_MASK = CACHE_HT_SIZE - 1u;

// Counter indices in `counters: device atomic_uint[24]`
constant uint CNT_SB_CHANGED        = 0u;
constant uint CNT_WL_SB32_INTER     = 1u;
constant uint CNT_WL_SB32_SPLIT     = 2u;
constant uint CNT_INTER32_POOR      = 3u;
constant uint CNT_HAS_COARSE        = 4u;
constant uint CNT_WL_MB16_ACTIVE    = 5u;
constant uint CNT_WL_MB16_INTRA     = 6u;
constant uint CNT_WL_B8_PASS2B      = 7u;
constant uint CNT_WL_B8_EVEN_INTRA  = 8u;
constant uint CNT_WL_B8_ODD         = 9u;
constant uint CNT_WL_B8_IBC         = 10u;
constant uint CNT_WL_B8_IBC_ELIG    = 11u;
constant uint CNT_COEFF_CURSOR      = 12u;
constant uint CNT_PAL_CURSOR        = 13u;
constant uint CNT_PASS3A_MB16_ACC   = 14u;
constant uint CNT_EXACT_REF_BASE    = 16u; // 16..21

// Indirect dispatch slot indices (each slot is 4 uints = 16 bytes; first 3 uints = MTLDispatchThreadgroupsIndirectArguments)
constant uint IND_GMV_INT           = 0u;
constant uint IND_GMV_QPEL          = 1u;
constant uint IND_SB32_INTER        = 2u;
constant uint IND_MARK_COARSE       = 3u;
constant uint IND_ENCODE_COARSE     = 4u;
constant uint IND_SB32_INTRA        = 5u;
constant uint IND_EXPAND_MB16       = 6u;
constant uint IND_MB16_PASS2B       = 7u;
constant uint IND_B8_PASS2B         = 8u;
constant uint IND_ROUTE_DEFERRED    = 9u;
constant uint IND_PASS3A_MB16       = 10u;
constant uint IND_PASS3A_EVEN8      = 11u;
constant uint IND_PASS3A_MARK_READY = 12u;
constant uint IND_PASS3B_ODD8       = 13u;
constant uint IND_PASS4_IBC         = 14u;
constant uint IND_INTER_IBC_HASH    = 15u;
constant uint IND_INTER_IBC_QUERY   = 16u;
constant uint IND_INTER_IBC_COMMIT  = 17u;

// Diagonal scan tables matching `transform::scan_order`
constant uchar SCAN2[4] = { 0, 1, 2, 3 };
constant uchar SCAN4[16] = { 0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15 };
constant uchar SCAN4_INV[16] = { 0, 1, 5, 6, 2, 4, 7, 12, 3, 8, 11, 13, 9, 10, 14, 15 };
constant uchar SCAN8[64] = {
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
};

// --- Shared Host/GPU Structs (verified with static_assert on both sides) ---

struct GpuGlobalMv {
    uchar  ridx;
    uchar  _p0;
    short  gx_q;
    short  gy_q;
    ushort _p1;
};

struct EncodeUniforms {
    uint  width;
    uint  height;
    uint  bw;
    uint  bh;
    uint  mb_cols;
    uint  mb_rows;
    uint  sb_cols;
    uint  sb_rows;
    uint  c_cols;
    uint  c_rows;
    uint  plane_stride;
    uint  frame_stride;
    int   qstep;
    int   chroma_qstep;
    float lambda;
    float q_px;
    uint  is_key;
    uint  cur_recon_idx;
    uint  cur_src_idx;
    uint  prev0_recon_idx;
    uint  prev0_src_idx;
    uint  golden_recon_idx;
    uint  golden_src_idx;
    uint  has_golden;
    uint  slot_recon_idx[6];
    uint  slot_src_idx[6];
    uint  active_ref_mask;
    uint  gmv_hash_step;
    uint  b8_vote_step;
    uint  num_gmvs;
    uint  enable_flags;
    uint  poor_thresh;
    uint  coeff_pool_cap;
    uint  pal_pool_cap;
    uint  cache_count;
    uint  blit_copied_prev0;
    uint  ibc_y_stride;
    uint  hash_build_slot;
    GpuGlobalMv gmvs[16];
};

struct CostLut {
    ushort ctx_off[72];
    float  sym_bits[448];
};

struct GpuSb32Dec {
    uchar kind;
    uchar param;
    uchar has_resid;
    uchar tx_y;
    uchar chroma_mode;
    uchar flags;
    short mv_dx_q;
    short mv_dy_q;
    short solid_y;
    short solid_co;
    short solid_cg;
    float solid_sse;
    int   off_y;
    int   off_co;
    int   off_cg;
};

struct GpuMb16Dec {
    uchar kind;
    uchar param;
    uchar has_resid;
    uchar tx_y;
    uchar chroma_mode;
    uchar _pad0;
    short mv_dx_q;
    short mv_dy_q;
    short solid_y;
    short solid_co;
    short solid_cg;
    int   off_y;
    int   off_co;
    int   off_cg;
    uint  _pad1;
};

struct GpuB8Dec {
    uchar  kind;
    uchar  param;
    uchar  has_resid;
    uchar  tx_y;
    uchar  split_4x4;
    uchar  chroma_mode;
    short  mv_dx;
    short  mv_dy;
    ushort _pad;
    int    off_y[4];
    int    off_co;
    int    off_cg;
    float  rd_cost;
};

struct GpuCoarseDec {
    uint active;
    int  off_y;
    int  off_co;
    int  off_cg;
};

struct GpuPalettePayload {
    ushort num_colors;
    ushort _pad0;
    short  colors_y[8];
    short  colors_co[8];
    short  colors_cg[8];
    uchar  indices[64];
    uint   _pad1;
};

struct GpuQpelVote {
    short qx;
    short qy;
    uint  valid;
};

static_assert(sizeof(GpuGlobalMv) == 8, "GpuGlobalMv size");
static_assert(sizeof(EncodeUniforms) == 320, "EncodeUniforms size");
static_assert(sizeof(CostLut) == 1936, "CostLut size");
static_assert(sizeof(GpuSb32Dec) == 32, "GpuSb32Dec size");
static_assert(sizeof(GpuMb16Dec) == 32, "GpuMb16Dec size");
static_assert(sizeof(GpuB8Dec) == 40, "GpuB8Dec size");
static_assert(sizeof(GpuCoarseDec) == 16, "GpuCoarseDec size");
static_assert(sizeof(GpuPalettePayload) == 120, "GpuPalettePayload size");
static_assert(sizeof(GpuQpelVote) == 8, "GpuQpelVote size");

// --- Addressing & Basic Helpers ---

inline device short* recon_plane_mut(device short* recon_dpb, uint buf_idx, uint plane, constant EncodeUniforms& u) {
    ulong off = ulong(buf_idx) * ulong(u.frame_stride) + ulong(plane) * ulong(u.plane_stride);
    return recon_dpb + off;
}

inline device const short* recon_plane_ro(device const short* recon_dpb, uint buf_idx, uint plane, constant EncodeUniforms& u) {
    ulong off = ulong(buf_idx) * ulong(u.frame_stride) + ulong(plane) * ulong(u.plane_stride);
    return recon_dpb + off;
}

inline device const short* ycc_plane_ro(device const short* cur_ycc, uint plane, constant EncodeUniforms& u) {
    return cur_ycc + ulong(plane) * ulong(u.plane_stride);
}

inline device short* ycc_plane_mut(device short* cur_ycc, uint plane, constant EncodeUniforms& u) {
    return cur_ycc + ulong(plane) * ulong(u.plane_stride);
}

inline device const uint* src_bgr_ro(device const uint* src_bgr_dpb, uint buf_idx, constant EncodeUniforms& u) {
    return src_bgr_dpb + ulong(buf_idx) * ulong(u.plane_stride);
}

inline device uint* src_bgr_mut(device uint* src_bgr_dpb, uint buf_idx, constant EncodeUniforms& u) {
    return src_bgr_dpb + ulong(buf_idx) * ulong(u.plane_stride);
}

inline uint cg_scan_lookup(uint m, uint idx) {
    if (m == 1u) return 0u;
    if (m == 2u) return uint(SCAN2[idx]);
    if (m == 4u) return uint(SCAN4[idx]);
    return uint(SCAN8[idx]);
}

inline int highest_bit_u64(ulong mask) {
    uint hi = uint(mask >> 32);
    if (hi != 0u) return 63 - int(clz(hi));
    uint lo = uint(mask);
    if (lo != 0u) return 31 - int(clz(lo));
    return -1;
}

inline void set_indirect(device uint* indirect, uint slot, uint gx) {
    uint base = slot * 4u;
    indirect[base] = gx;
    indirect[base + 1u] = (gx > 0u) ? 1u : 0u;
    indirect[base + 2u] = (gx > 0u) ? 1u : 0u;
    indirect[base + 3u] = 0u;
}

inline int bump_alloc_coeffs(device atomic_uint* counters, uint count, constant EncodeUniforms& u) {
    uint off = atomic_fetch_add_explicit(&counters[CNT_COEFF_CURSOR], count, memory_order_relaxed);
    if (off + count > u.coeff_pool_cap) {
        return -1;
    }
    return int(off);
}

// --- Exact Shannon Symbol Bit-Cost Helpers (matching `codec.rs`) ---

inline float sym_cost(constant CostLut& lut, uint ctx, uint sym) {
    return lut.sym_bits[uint(lut.ctx_off[ctx]) + sym];
}

inline uint cg_coded_ctx_id(bool is_chroma, uint cg_nb) {
    return CTX_CG_CODED_BASE + (is_chroma ? 3u : 0u) + min(cg_nb, 2u);
}

inline uint sig_ctx_cg_id(bool is_chroma, uint n, uint gx, uint gy, uint nb) {
    uint nb_i = min(nb, 4u);
    if (is_chroma) {
        uint band = (gx != 0u || gy != 0u) ? 1u : 0u;
        return CTX_SIG_BASE + 15u + band * 5u + nb_i;
    } else {
        uint band = 2u;
        if (gx == 0u && gy == 0u) band = 0u;
        else if (gx + gy <= max(n >> 1, 2u)) band = 1u;
        return CTX_SIG_BASE + band * 5u + nb_i;
    }
}

inline uint lvl_ctx_cg_id(bool is_chroma, uint gx, uint gy, uint nb) {
    uint sub = 2u;
    if (gx == 0u && gy == 0u) sub = 0u;
    else if (nb <= 1u) sub = 1u;
    return CTX_LVL_BASE + (is_chroma ? 3u : 0u) + sub;
}

inline float cost_last_cg_val(constant CostLut& lut, uint n, uint last_cg) {
    if (n == 4u) return 0.0f;
    if (n == 8u) return sym_cost(lut, CTX_LAST_CG_8, last_cg);
    if (n == 16u) return sym_cost(lut, CTX_LAST_CG_16, last_cg);
    // n == 32
    if (last_cg < 4u) {
        return sym_cost(lut, CTX_LAST_CG_32, last_cg);
    }
    uint b = 31u - clz(last_cg);
    uint ebits = b - 1u;
    uint half_b = (last_cg >> ebits) & 1u;
    uint cls = b * 2u + half_b;
    return sym_cost(lut, CTX_LAST_CG_32, cls) + float(ebits);
}

inline float cost_coeff_cg_val(
    constant CostLut& lut,
    bool is_chroma,
    uint n,
    uint gx,
    uint gy,
    uint abs_q,
    uint nb,
    bool is_imp
) {
    float bits = is_imp ? 0.0f : sym_cost(lut, sig_ctx_cg_id(is_chroma, n, gx, gy, nb), (abs_q > 0u) ? 1u : 0u);
    if (abs_q > 0u) {
        uint am1 = abs_q - 1u;
        uint cls;
        uint nbits;
        if (am1 < 7u)        { cls = am1; nbits = 0u; }
        else if (am1 < 11u)  { cls = 7u;  nbits = 2u; }
        else if (am1 < 19u)  { cls = 8u;  nbits = 3u; }
        else if (am1 < 35u)  { cls = 9u;  nbits = 4u; }
        else if (am1 < 67u)  { cls = 10u; nbits = 5u; }
        else if (am1 < 131u) { cls = 11u; nbits = 6u; }
        else if (am1 < 259u) { cls = 12u; nbits = 7u; }
        else if (am1 < 515u) { cls = 13u; nbits = 8u; }
        else                 { cls = 14u; nbits = 12u; }
        bits += sym_cost(lut, lvl_ctx_cg_id(is_chroma, gx, gy, nb), cls) + float(nbits) + 1.0f;
    }
    return bits;
}

inline float cost_solid_val_lut(constant CostLut& lut, int v) {
    uint a = uint(abs(v));
    uint cls;
    uint nbits;
    if (a < 8u)        { cls = a;   nbits = 0u; }
    else if (a < 12u)  { cls = 8u;  nbits = 2u; }
    else if (a < 20u)  { cls = 9u;  nbits = 3u; }
    else if (a < 36u)  { cls = 10u; nbits = 4u; }
    else if (a < 68u)  { cls = 11u; nbits = 5u; }
    else if (a < 132u) { cls = 12u; nbits = 6u; }
    else if (a < 260u) { cls = 13u; nbits = 7u; }
    else if (a < 516u) { cls = 14u; nbits = 8u; }
    else               { cls = 15u; nbits = 12u; }
    return sym_cost(lut, CTX_SOLID_VAL, cls) + float(nbits) + ((a > 0u) ? 1.0f : 0.0f);
}

inline float cost_solid_color_lut(constant CostLut& lut, short y, short co, short cg) {
    return cost_solid_val_lut(lut, int(y) - 128)
         + cost_solid_val_lut(lut, int(co))
         + cost_solid_val_lut(lut, int(cg));
}

inline float cost_mv_comp_lut(constant CostLut& lut, int v) {
    uint a = uint(abs(v));
    if (a == 0u) return sym_cost(lut, CTX_MV_CLASS, 0u);
    uint cls = min(32u - clz(a), 14u);
    return sym_cost(lut, CTX_MV_CLASS, cls) + float(cls - 1u) + 1.0f;
}

inline float cost_mv_spec_lut(constant CostLut& lut, uint base_idx, int dx_q, int dy_q, bool has_globals) {
    float bits = has_globals ? sym_cost(lut, CTX_GLOBAL_MV_IDX, base_idx) : 0.0f;
    bool has_delta = (dx_q != 0 || dy_q != 0);
    bits += sym_cost(lut, CTX_MV_HAS_DELTA, has_delta ? 1u : 0u);
    if (has_delta) {
        bits += cost_mv_comp_lut(lut, dx_q) + cost_mv_comp_lut(lut, dy_q);
    }
    return bits;
}

inline void resolve_mv(
    uint base_idx,
    int dx_q,
    int dy_q,
    constant EncodeUniforms& u,
    thread uint& out_ridx,
    thread int& out_vx,
    thread int& out_vy
) {
    if (base_idx == 15u) {
        out_ridx = 0u;
        out_vx = dx_q;
        out_vy = dy_q;
    } else {
        GpuGlobalMv g = u.gmvs[base_idx];
        out_ridx = uint(g.ridx);
        out_vx = int(g.gx_q) + dx_q;
        out_vy = int(g.gy_q) + dy_q;
    }
}

// --- Block Read / Write / Mean / Downsample Helpers ---

inline void tg_read_block_plane(
    device const short* plane,
    uint width,
    uint height,
    uint x0,
    uint y0,
    uint n,
    threadgroup short* dst,
    uint tid
) {
    uint cnt = n * n;
    if (x0 + n <= width && y0 + n <= height) {
        for (uint i = tid; i < cnt; i += 32u) {
            uint r = i / n;
            uint c = i % n;
            dst[i] = plane[(y0 + r) * width + (x0 + c)];
        }
    } else {
        for (uint i = tid; i < cnt; i += 32u) {
            uint r = i / n;
            uint c = i % n;
            uint yy = min(y0 + r, height - 1u);
            uint xx = min(x0 + c, width - 1u);
            dst[i] = plane[yy * width + xx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void tg_write_block_plane(
    device short* dst_plane,
    uint width,
    uint height,
    uint x0,
    uint y0,
    uint n,
    const threadgroup short* blk,
    uint tid
) {
    uint max_r = (y0 < height) ? min(n, height - y0) : 0u;
    uint max_c = (x0 < width)  ? min(n, width - x0)  : 0u;
    uint total = max_r * max_c;
    for (uint i = tid; i < total; i += 32u) {
        uint r = i / max_c;
        uint c = i % max_c;
        dst_plane[(y0 + r) * width + (x0 + c)] = blk[r * n + c];
    }
}

inline void tg_copy_rect_recon(
    device const short* recon_dpb,
    uint src_buf,
    device short* dst_dpb,
    uint dst_buf,
    uint x0,
    uint y0,
    uint sz,
    constant EncodeUniforms& u,
    uint tid
) {
    uint max_r = (y0 < u.height) ? min(sz, u.height - y0) : 0u;
    uint max_c = (x0 < u.width)  ? min(sz, u.width - x0)  : 0u;
    bool aligned4 = ((u.width & 3u) == 0u) && ((x0 & 3u) == 0u) && ((max_c & 3u) == 0u);
    if (aligned4) {
        uint n4 = max_c >> 2;
        uint total4 = max_r * n4;
        uint w4 = u.width >> 2;
        uint x4 = x0 >> 2;
        for (uint pl = 0u; pl < 3u; ++pl) {
            device const short4* s4 = (device const short4*)recon_plane_ro(recon_dpb, src_buf, pl, u);
            device short4* d4 = (device short4*)recon_plane_mut(dst_dpb, dst_buf, pl, u);
            for (uint i = tid; i < total4; i += 32u) {
                uint r = i / n4;
                uint c4 = i % n4;
                uint idx4 = (y0 + r) * w4 + (x4 + c4);
                d4[idx4] = s4[idx4];
            }
        }
    } else {
        uint total = max_r * max_c;
        for (uint pl = 0u; pl < 3u; ++pl) {
            device const short* sp = recon_plane_ro(recon_dpb, src_buf, pl, u);
            device short* dp = recon_plane_mut(dst_dpb, dst_buf, pl, u);
            for (uint i = tid; i < total; i += 32u) {
                uint r = i / max_c;
                uint c = i % max_c;
                uint idx = (y0 + r) * u.width + (x0 + c);
                dp[idx] = sp[idx];
            }
        }
    }
}

inline void tg_fill_solid_recon(
    device short* dst_dpb,
    uint dst_buf,
    uint x0,
    uint y0,
    uint sz,
    short sy,
    short sco,
    short scg,
    constant EncodeUniforms& u,
    uint tid
) {
    uint max_r = (y0 < u.height) ? min(sz, u.height - y0) : 0u;
    uint max_c = (x0 < u.width)  ? min(sz, u.width - x0)  : 0u;
    short vals[3] = { sy, sco, scg };
    uint total = max_r * max_c;
    for (uint pl = 0u; pl < 3u; ++pl) {
        device short* dp = recon_plane_mut(dst_dpb, dst_buf, pl, u);
        short v = vals[pl];
        for (uint i = tid; i < total; i += 32u) {
            uint r = i / max_c;
            uint c = i % max_c;
            dp[(y0 + r) * u.width + (x0 + c)] = v;
        }
    }
}

inline void tg_mark_ready_rect(
    device uchar* ready,
    uint bx0,
    uint by0,
    uint nb,
    uint bw,
    uint bh,
    uchar val,
    uint tid
) {
    uint cnt = nb * nb;
    if (tid < cnt) {
        uint dy = tid / nb;
        uint dx = tid % nb;
        if (by0 + dy < bh && bx0 + dx < bw) {
            ready[(by0 + dy) * bw + (bx0 + dx)] = val;
        }
    }
}

inline bool tg_rect_exact_match_bgr(
    device const uint* a,
    device const uint* b,
    uint w,
    uint h,
    uint x0,
    uint y0,
    uint rw,
    uint rh,
    int gx,
    int gy,
    uint tid
) {
    uint x1 = min(x0 + rw, w);
    uint y1 = min(y0 + rh, h);
    int sx0 = int(x0) + gx;
    int sy0 = int(y0) + gy;
    uint len_x = x1 - x0;
    uint len_y = y1 - y0;
    if (sx0 < 0 || sy0 < 0 || uint(sx0) + len_x > w || uint(sy0) + len_y > h) {
        return false;
    }
    uint total = len_x * len_y;
    uint diff = 0u;
    for (uint i = tid; i < total; i += 32u) {
        uint r = i / len_x;
        uint c = i % len_x;
        uint va = a[(y0 + r) * w + (x0 + c)];
        uint vb = b[(uint(sy0) + r) * w + (uint(sx0) + c)];
        if (va != vb) { diff = 1u; break; }
    }
    return !simd_any(diff != 0u);
}

inline void tg_mean_color_rect(
    device const short* cur_ycc,
    uint x0,
    uint y0,
    uint rw,
    uint rh,
    constant EncodeUniforms& u,
    thread short3& out_col,
    thread float& out_sse,
    uint tid
) {
    uint x1 = min(x0 + rw, u.width);
    uint y1 = min(y0 + rh, u.height);
    uint len_x = x1 - x0;
    uint len_y = y1 - y0;
    uint total = len_x * len_y;
    device const short* py = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* pco = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* pcg = ycc_plane_ro(cur_ycc, 2u, u);

    int sy = 0, sco = 0, scg = 0;
    for (uint i = tid; i < total; i += 32u) {
        uint r = i / len_x;
        uint c = i % len_x;
        uint idx = (y0 + r) * u.width + (x0 + c);
        sy += int(py[idx]);
        sco += int(pco[idx]);
        scg += int(pcg[idx]);
    }
    int tsy = simd_sum(sy);
    int tsco = simd_sum(sco);
    int tscg = simd_sum(scg);
    int cnt = max(int(total), 1);
    short my  = short(clamp((tsy + cnt / 2) / cnt, 0, 255));
    short mco = short(clamp(div_round_i32(tsco, cnt), -255, 255));
    short mcg = short(clamp(div_round_i32(tscg, cnt), -255, 255));
    out_col = short3(my, mco, mcg);

    float ey = 0.0f, eco = 0.0f, ecg = 0.0f;
    for (uint i = tid; i < total; i += 32u) {
        uint r = i / len_x;
        uint c = i % len_x;
        uint idx = (y0 + r) * u.width + (x0 + c);
        float dy = float(int(py[idx]) - int(my));
        float dco = float(int(pco[idx]) - int(mco));
        float dcg = float(int(pcg[idx]) - int(mcg));
        ey += dy * dy;
        eco += dco * dco;
        ecg += dcg * dcg;
    }
    out_sse = simd_sum(ey) + simd_sum(eco) * W_CO + simd_sum(ecg) * W_CG;
}

inline float tg_plane_sse(const threadgroup short* a, const threadgroup short* b, uint cnt, uint tid) {
    float acc = 0.0f;
    for (uint i = tid; i < cnt; i += 32u) {
        float d = float(int(a[i]) - int(b[i]));
        acc += d * d;
    }
    return simd_sum(acc);
}

inline uint tg_plane_sad(const threadgroup short* a, const threadgroup short* b, uint cnt, uint tid) {
    uint acc = 0u;
    for (uint i = tid; i < cnt; i += 32u) {
        acc += uint(abs(int(a[i]) - int(b[i])));
    }
    return simd_sum(acc);
}

inline void tg_downsample_2x(
    const threadgroup short* src,
    uint n,
    threadgroup short* dst,
    uint tid
) {
    uint sn = n >> 1;
    uint scnt = sn * sn;
    for (uint i = tid; i < scnt; i += 32u) {
        uint sy = i / sn;
        uint sx = i % sn;
        int a = int(src[(sy * 2u) * n + sx * 2u]);
        int b = int(src[(sy * 2u) * n + sx * 2u + 1u]);
        int c = int(src[(sy * 2u + 1u) * n + sx * 2u]);
        int d = int(src[(sy * 2u + 1u) * n + sx * 2u + 1u]);
        dst[i] = short(div_round_i32(a + b + c + d, 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// --- Quantization & 4x4 CG Reverse-Scan Parseval RDOQ (matching `transform.rs`) ---

inline short quant_scalar_i32(int v, int step) {
    int a = abs(v);
    int zbin = (step * 5 + 4) >> 3;
    if (a < zbin) return 0;
    int rnd = (step * 13 + 16) >> 5;
    int q = min((a + rnd) / step, 4095);
    return (v < 0) ? short(-q) : short(q);
}

inline uint tg_nb_mag_rev(const threadgroup uchar* mag_grid, uint n, uint gx, uint gy) {
    uint s = 0u;
    if (gx + 1u < n) s += uint(mag_grid[gy * n + gx + 1u]);
    if (gy + 1u < n) s += uint(mag_grid[(gy + 1u) * n + gx]);
    if (gx + 1u < n && gy + 1u < n) s += uint(mag_grid[(gy + 1u) * n + gx + 1u]);
    return min(s, 4u);
}

// Compute exact `cost_coeff_block` in TG memory (used for DPCM where RDOQ sweep doesn't run).
inline float tg_cost_coeff_block(
    constant CostLut& lut,
    const threadgroup short* q2d,
    uint n,
    bool has_nz,
    bool is_chroma,
    threadgroup uchar* tg_mag,
    uint tid
) {
    uint cbp_ctx = is_chroma ? CTX_CBP_C : CTX_CBP_Y;
    if (!has_nz) {
        return sym_cost(lut, cbp_ctx, 0u);
    }
    uint m = n >> 2;
    uint num_cgs = m * m;
    uint cnt = n * n;
    for (uint i = tid; i < cnt; i += 32u) tg_mag[i] = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel CG mask via 32 threads
    ulong local_mask = 0UL;
    for (uint cg_idx = tid; cg_idx < num_cgs; cg_idx += 32u) {
        uint cg_pos = cg_scan_lookup(m, cg_idx);
        uint cgx = cg_pos % m;
        uint cgy = cg_pos / m;
        bool nz = false;
        for (uint sk = 0u; sk < 16u; ++sk) {
            uint spos = uint(SCAN4[sk]);
            if (q2d[(cgy * 4u + (spos >> 2)) * n + (cgx * 4u + (spos & 3u))] != 0) {
                nz = true;
                break;
            }
        }
        if (nz) local_mask |= (1UL << cg_idx);
    }
    uint lo = simd_or(uint(local_mask));
    uint hi = simd_or(uint(local_mask >> 32));
    ulong cg_mask = (ulong(hi) << 32) | ulong(lo);
    int lcg_i = highest_bit_u64(cg_mask);
    if (lcg_i < 0) return sym_cost(lut, cbp_ctx, 0u);
    uint last_cg = uint(lcg_i);

    uint lpos = cg_scan_lookup(m, last_cg);
    uint lcgx = lpos % m;
    uint lcgy = lpos / m;
    int local_eob = -1;
    if (tid < 16u) {
        uint spos = uint(SCAN4[tid]);
        if (q2d[(lcgy * 4u + (spos >> 2)) * n + (lcgx * 4u + (spos & 3u))] != 0) {
            local_eob = int(tid);
        }
    }
    uint sub_eob = uint(max(simd_max(local_eob), 0));

    float bits = sym_cost(lut, cbp_ctx, 1u)
               + cost_last_cg_val(lut, n, last_cg)
               + sym_cost(lut, CTX_SUB_EOB, sub_eob);

    ulong cg_coded_pos_mask = 0UL;
    for (int cg_idx_i = int(last_cg); cg_idx_i >= 0; --cg_idx_i) {
        uint cg_idx = uint(cg_idx_i);
        uint cg_pos = cg_scan_lookup(m, cg_idx);
        uint cgx = cg_pos % m;
        uint cgy = cg_pos / m;
        bool is_coded = ((cg_mask >> cg_idx) & 1UL) != 0UL;
        if (cg_idx < last_cg) {
            uint cg_nb = ((cgx + 1u < m && ((cg_coded_pos_mask >> (cgy * m + cgx + 1u)) & 1UL) != 0UL) ? 1u : 0u)
                       + ((cgy + 1u < m && ((cg_coded_pos_mask >> ((cgy + 1u) * m + cgx)) & 1UL) != 0UL) ? 1u : 0u);
            bits += sym_cost(lut, cg_coded_ctx_id(is_chroma, cg_nb), is_coded ? 1u : 0u);
        }
        if (!is_coded) continue;
        cg_coded_pos_mask |= (1UL << cg_pos);

        uint start_sk = (cg_idx == last_cg) ? sub_eob : 15u;
        // Write magnitudes for this CG after computing sequential within-CG bits on lane 0 (only active CGs!)
        float cg_bits = 0.0f;
        if (tid == 0u) {
            bool any_nz = false;
            for (int sk_i = int(start_sk); sk_i >= 0; --sk_i) {
                uint sk = uint(sk_i);
                uint spos = uint(SCAN4[sk]);
                uint gx = cgx * 4u + (spos & 3u);
                uint gy = cgy * 4u + (spos >> 2);
                uint pos = gy * n + gx;
                short v = q2d[pos];
                uint nb = tg_nb_mag_rev(tg_mag, n, gx, gy);
                bool is_imp = (cg_idx == last_cg && sk == sub_eob) || (cg_idx < last_cg && sk == 0u && !any_nz);
                cg_bits += cost_coeff_cg_val(lut, is_chroma, n, gx, gy, uint(abs(int(v))), nb, is_imp);
                if (v != 0) {
                    tg_mag[pos] = uchar(min(abs(int(v)), 4));
                    any_nz = true;
                }
            }
        }
        bits += simd_broadcast_first(cg_bits);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return bits;
}

// 4x4 CG Reverse-Scan Parseval RDOQ (for n in {4, 8, 16, 32}) + exact inverse transform!
// Returns `true` if any coefficient survived nonzero, sets `out_bits` to exact `cost_coeff_block`.
// Bit-exact reconstruction with `tg_dequant_and_inv_tx_2d`!
inline bool tg_quantize_rdoq_cg(
    const threadgroup short* residual,
    uint n,
    uint tx,
    int qstep,
    bool is_chroma,
    float lambda_eff,
    constant CostLut& lut,
    threadgroup short* q2d,
    threadgroup int* raw_or_dq,
    threadgroup int* tmp,
    threadgroup short* recon_res,
    threadgroup uchar* tg_mag,
    thread float& out_bits,
    uint tid
) {
    uint cnt = n * n;
    uint cbp_ctx = is_chroma ? CTX_CBP_C : CTX_CBP_Y;

    // Closed-loop DPCM-H / DPCM-V (exact mirror of `transform::quantize_block`)
    if (tx == TX_DPCM_H || tx == TX_DPCM_V) {
        int step_px = max(qstep / GSC_TX_SCALE, 1);
        uint local_nz = 0u;
        if (tx == TX_DPCM_H) {
            if (tid < n) {
                uint row = tid * n;
                int pred = 0;
                for (uint x = 0u; x < n; ++x) {
                    int diff = int(residual[row + x]) - pred;
                    short q = quant_scalar_i32(diff * GSC_TX_SCALE, step_px * GSC_TX_SCALE);
                    int dq = int(q) * step_px;
                    pred = clamp(pred + dq, -512, 512);
                    recon_res[row + x] = short(pred);
                    q2d[row + x] = q;
                    if (q != 0) local_nz = 1u;
                }
            }
        } else {
            if (tid < n) {
                int pred = 0;
                for (uint y = 0u; y < n; ++y) {
                    int diff = int(residual[y * n + tid]) - pred;
                    short q = quant_scalar_i32(diff * GSC_TX_SCALE, step_px * GSC_TX_SCALE);
                    int dq = int(q) * step_px;
                    pred = clamp(pred + dq, -512, 512);
                    recon_res[y * n + tid] = short(pred);
                    q2d[y * n + tid] = q;
                    if (q != 0) local_nz = 1u;
                }
            }
        }
        bool has_nz = simd_any(local_nz != 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out_bits = tg_cost_coeff_block(lut, q2d, n, has_nz, is_chroma, tg_mag, tid);
        return has_nz;
    }

    // 1. Forward transform (bit-exact with `transform::forward_tx`)
    tg_forward_tx(residual, n, tx, raw_or_dq, tmp, tid);

    // 2. Parallel initial rounding + clear mag_grid
    uint local_nz = 0u;
    for (uint pos = tid; pos < cnt; pos += 32u) {
        int step = coeff_qstep(qstep, n, pos, tx);
        int v = raw_or_dq[pos];
        int a = abs(v);
        short q = 0;
        if (a >= (step >> 1)) {
            int rnd = (step * 15 + 16) >> 5;
            int qm = min((a + rnd) / step, 4095);
            q = (v < 0) ? short(-qm) : short(qm);
            if (q != 0) local_nz = 1u;
        }
        q2d[pos] = q;
        tg_mag[pos] = 0u;
    }
    bool any_init = simd_any(local_nz != 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!any_init) {
        for (uint pos = tid; pos < cnt; pos += 32u) recon_res[pos] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out_bits = sym_cost(lut, cbp_ctx, 0u);
        return false;
    }

    const float inv_scale2 = 1.0f / 16.0f;
    uint m = n >> 2;
    uint num_cgs = m * m;

    // Find initial nonzero CG bitmask in parallel
    ulong local_cg_mask = 0UL;
    for (uint cg_idx = tid; cg_idx < num_cgs; cg_idx += 32u) {
        uint cg_pos = cg_scan_lookup(m, cg_idx);
        uint cgx = cg_pos % m;
        uint cgy = cg_pos / m;
        bool nz = false;
        for (uint sk = 0u; sk < 16u; ++sk) {
            uint spos = uint(SCAN4[sk]);
            if (q2d[(cgy * 4u + (spos >> 2)) * n + (cgx * 4u + (spos & 3u))] != 0) {
                nz = true;
                break;
            }
        }
        if (nz) local_cg_mask |= (1UL << cg_idx);
    }
    uint mask_lo = simd_or(uint(local_cg_mask));
    uint mask_hi = simd_or(uint(local_cg_mask >> 32));
    ulong init_cg_mask = (ulong(mask_hi) << 32) | ulong(mask_lo);
    int max_cg_i = highest_bit_u64(init_cg_mask);
    if (max_cg_i < 0) {
        for (uint pos = tid; pos < cnt; pos += 32u) recon_res[pos] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out_bits = sym_cost(lut, cbp_ctx, 0u);
        return false;
    }

    ulong cg_coded_pos_mask = 0UL; // indexed by cg_pos = cgy*m + cgx
    int cur_last_cg = -1;
    uint cur_last_sub_eob = 0u;
    float cbp0_bits = sym_cost(lut, cbp_ctx, 0u);
    float cbp1_bits = sym_cost(lut, cbp_ctx, 1u);

    // 3. Reverse sweep over 4x4 CGs from max_cg down to 0
    for (int cg_idx_i = max_cg_i; cg_idx_i >= 0; --cg_idx_i) {
        uint cg_idx = uint(cg_idx_i);
        if (((init_cg_mask >> cg_idx) & 1UL) == 0UL) continue;

        uint cg_pos = cg_scan_lookup(m, cg_idx);
        uint cgx = cg_pos % m;
        uint cgy = cg_pos / m;
        bool is_top = (cur_last_cg < 0);
        uint cg_nb = ((cgx + 1u < m && ((cg_coded_pos_mask >> (cgy * m + cgx + 1u)) & 1UL) != 0UL) ? 1u : 0u)
                   + ((cgy + 1u < m && ((cg_coded_pos_mask >> ((cgy + 1u) * m + cgx)) & 1UL) != 0UL) ? 1u : 0u);

        // Compute cg_zero_d in parallel across tid < 16
        float lane_zero_d = 0.0f;
        if (tid < 16u) {
            uint spos = uint(SCAN4[tid]);
            uint pos = (cgy * 4u + (spos >> 2)) * n + (cgx * 4u + (spos & 3u));
            float v = float(raw_or_dq[pos]);
            lane_zero_d = (v * v) * inv_scale2;
        }
        float cg_zero_d = simd_sum(lane_zero_d);

        // Per-coeff level trim (`|q|` vs `|q|-1`) in reverse scan on lane 0 (zero barriers; skips q==0!)
        int cg_last_sk_l0 = -1;
        if (tid == 0u) {
            for (int sk_i = 15; sk_i >= 0; --sk_i) {
                uint spos = uint(SCAN4[uint(sk_i)]);
                uint gx = cgx * 4u + (spos & 3u);
                uint gy = cgy * 4u + (spos >> 2);
                uint pos = gy * n + gx;
                short q = q2d[pos];
                if (q != 0) {
                    uint nb = tg_nb_mag_rev(tg_mag, n, gx, gy);
                    float step = float(coeff_qstep(qstep, n, pos, tx));
                    float v = float(raw_or_dq[pos]);
                    uint abs_q = uint(abs(int(q)));
                    short q_lo = (q > 0) ? short(q - 1) : short(q + 1);
                    uint abs_lo = abs_q - 1u;
                    float e_hi = v - float(q) * step;
                    float e_lo = v - float(q_lo) * step;
                    float d_hi = (e_hi * e_hi) * inv_scale2;
                    float d_lo = (e_lo * e_lo) * inv_scale2;
                    bool is_imp = is_top && (cg_last_sk_l0 < 0);
                    float b_hi = cost_coeff_cg_val(lut, is_chroma, n, gx, gy, abs_q, nb, is_imp);
                    float b_lo = (is_imp && abs_lo == 0u)
                        ? cost_coeff_cg_val(lut, is_chroma, n, gx, gy, 0u, nb, false)
                        : cost_coeff_cg_val(lut, is_chroma, n, gx, gy, abs_lo, nb, is_imp && abs_lo > 0u);
                    if (d_lo + lambda_eff * b_lo < d_hi + lambda_eff * b_hi) {
                        q = q_lo;
                        q2d[pos] = q;
                    }
                    if (q != 0) {
                        tg_mag[pos] = uchar(min(abs(int(q)), 4));
                        if (cg_last_sk_l0 < 0) cg_last_sk_l0 = sk_i;
                    }
                }
            }
        }
        int cg_last_sk = simd_broadcast_first(cg_last_sk_l0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cg_last_sk < 0) continue;

        if (is_top) {
            // Parallel `cand_eob` trim across tid < 16!
            ulong lower_mask = (cg_idx > 0u) ? (init_cg_mask & ((1UL << cg_idx) - 1UL)) : 0UL;
            int prev_nz = highest_bit_u64(lower_mask);
            float top_oh;
            if (prev_nz >= 0) {
                float dlcg = max(cost_last_cg_val(lut, n, cg_idx) - cost_last_cg_val(lut, n, uint(prev_nz)), 0.0f);
                float skip_cgs = float(cg_idx - 1u - uint(prev_nz)) * sym_cost(lut, cg_coded_ctx_id(is_chroma, 0u), 0u);
                top_oh = dlcg + skip_cgs;
            } else {
                top_oh = max((cbp1_bits + cost_last_cg_val(lut, n, cg_idx)) - cbp0_bits, 0.0f);
            }

            float my_rd = 1e30f;
            if (tid <= uint(cg_last_sk)) {
                uint cand_eob = tid;
                uint spos_e = uint(SCAN4[cand_eob]);
                uint pos_e = (cgy * 4u + (spos_e >> 2)) * n + (cgx * 4u + (spos_e & 3u));
                if (q2d[pos_e] != 0) {
                    float rd = lambda_eff * (sym_cost(lut, CTX_SUB_EOB, cand_eob) + top_oh);
                    for (uint sk = 0u; sk < 16u; ++sk) {
                        uint spos = uint(SCAN4[sk]);
                        uint gx = cgx * 4u + (spos & 3u);
                        uint gy = cgy * 4u + (spos >> 2);
                        uint pos = gy * n + gx;
                        float v = float(raw_or_dq[pos]);
                        if (sk > cand_eob) {
                            rd += (v * v) * inv_scale2;
                        } else {
                            short q = q2d[pos];
                            float step = float(coeff_qstep(qstep, n, pos, tx));
                            float e = v - float(q) * step;
                            float d = (e * e) * inv_scale2;
                            uint nb;
                            if (cand_eob == uint(cg_last_sk)) {
                                nb = tg_nb_mag_rev(tg_mag, n, gx, gy);
                            } else {
                                uint s = 0u;
                                if (gx + 1u < n) {
                                    uint p1 = gy * n + gx + 1u;
                                    bool trimmed = ((gx + 1u) >> 2 == cgx) && ((gy >> 2) == cgy)
                                        && (q2d[p1] != 0)
                                        && (uint(SCAN4_INV[(gy - cgy * 4u) * 4u + (gx + 1u - cgx * 4u)]) > cand_eob);
                                    if (!trimmed) s += uint(tg_mag[p1]);
                                }
                                if (gy + 1u < n) {
                                    uint p2 = (gy + 1u) * n + gx;
                                    bool trimmed = ((gx >> 2) == cgx) && (((gy + 1u) >> 2) == cgy)
                                        && (q2d[p2] != 0)
                                        && (uint(SCAN4_INV[(gy + 1u - cgy * 4u) * 4u + (gx - cgx * 4u)]) > cand_eob);
                                    if (!trimmed) s += uint(tg_mag[p2]);
                                }
                                if (gx + 1u < n && gy + 1u < n) {
                                    uint p3 = (gy + 1u) * n + gx + 1u;
                                    bool trimmed = (((gx + 1u) >> 2) == cgx) && (((gy + 1u) >> 2) == cgy)
                                        && (q2d[p3] != 0)
                                        && (uint(SCAN4_INV[(gy + 1u - cgy * 4u) * 4u + (gx + 1u - cgx * 4u)]) > cand_eob);
                                    if (!trimmed) s += uint(tg_mag[p3]);
                                }
                                nb = min(s, 4u);
                            }
                            float b = cost_coeff_cg_val(lut, is_chroma, n, gx, gy, uint(abs(int(q))), nb, sk == cand_eob);
                            rd += d + lambda_eff * b;
                        }
                    }
                    my_rd = rd;
                }
            }
            float best_rd = simd_min(my_rd);
            // Pick highest sk achieving best_rd (deterministic tie-break matching reverse loop)
            int win_sk = simd_max((my_rd == best_rd && best_rd < cg_zero_d) ? int(tid) : -1);
            if (win_sk < 0) {
                if (tid < 16u) {
                    uint spos = uint(SCAN4[tid]);
                    uint pos = (cgy * 4u + (spos >> 2)) * n + (cgx * 4u + (spos & 3u));
                    q2d[pos] = 0;
                    tg_mag[pos] = 0u;
                }
            } else {
                uint bsk = uint(win_sk);
                if (tid < 16u && tid > bsk) {
                    uint spos = uint(SCAN4[tid]);
                    uint pos = (cgy * 4u + (spos >> 2)) * n + (cgx * 4u + (spos & 3u));
                    q2d[pos] = 0;
                    tg_mag[pos] = 0u;
                }
                cg_coded_pos_mask |= (1UL << cg_pos);
                cur_last_cg = int(cg_idx);
                cur_last_sub_eob = bsk;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // Interior CG: parallel evaluate coding vs zeroing entire CG across tid < 16!
            short q_lane = 0;
            uint gx = 0u, gy = 0u, pos = 0u;
            if (tid < 16u) {
                uint spos = uint(SCAN4[tid]);
                gx = cgx * 4u + (spos & 3u);
                gy = cgy * 4u + (spos >> 2);
                pos = gy * n + gx;
                q_lane = q2d[pos];
            }
            uint cg_nz_mask = simd_or((tid < 16u && q_lane != 0) ? (1u << tid) : 0u);
            float d_lane = 0.0f;
            float b_lane = 0.0f;
            if (tid < 16u) {
                float v = float(raw_or_dq[pos]);
                float step = float(coeff_qstep(qstep, n, pos, tx));
                float e = v - float(q_lane) * step;
                d_lane = (e * e) * inv_scale2;
                uint nb = tg_nb_mag_rev(tg_mag, n, gx, gy);
                bool is_imp = (tid == 0u) && ((cg_nz_mask & 0xFFFEu) == 0u);
                b_lane = cost_coeff_cg_val(lut, is_chroma, n, gx, gy, uint(abs(int(q_lane))), nb, is_imp);
            }
            float d_coded = simd_sum(d_lane);
            float b_coded = sym_cost(lut, cg_coded_ctx_id(is_chroma, cg_nb), 1u) + simd_sum(b_lane);
            float rd_coded = d_coded + lambda_eff * b_coded;
            float rd_zero = cg_zero_d + lambda_eff * sym_cost(lut, cg_coded_ctx_id(is_chroma, cg_nb), 0u);
            if (rd_zero <= rd_coded) {
                if (tid < 16u) {
                    q2d[pos] = 0;
                    tg_mag[pos] = 0u;
                }
            } else {
                cg_coded_pos_mask |= (1UL << cg_pos);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (cur_last_cg < 0) {
        for (uint pos = tid; pos < cnt; pos += 32u) { q2d[pos] = 0; recon_res[pos] = 0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out_bits = cbp0_bits;
        return false;
    }

    // 4. Global CBP=0 vs CBP=1 check AND exact `total_coded_b` calculation!
    //    Notice `tg_mag` ALREADY holds the exact final `min(|q|, 4)` for every surviving coeff!
    float lane_zd = 0.0f;
    float lane_cd = 0.0f;
    for (uint pos = tid; pos < cnt; pos += 32u) {
        float v = float(raw_or_dq[pos]);
        lane_zd += (v * v) * inv_scale2;
        short q = q2d[pos];
        float e = v - float(q) * float(coeff_qstep(qstep, n, pos, tx));
        lane_cd += (e * e) * inv_scale2;
    }
    float total_zero_d = simd_sum(lane_zd);
    float total_coded_d = simd_sum(lane_cd);

    uint lcg = uint(cur_last_cg);
    float total_coded_b = cbp1_bits
                        + cost_last_cg_val(lut, n, lcg)
                        + sym_cost(lut, CTX_SUB_EOB, cur_last_sub_eob);

    ulong sim_cg_mask = 0UL;
    for (int cg_idx_i = int(lcg); cg_idx_i >= 0; --cg_idx_i) {
        uint cg_idx = uint(cg_idx_i);
        uint cg_pos = cg_scan_lookup(m, cg_idx);
        uint cgx = cg_pos % m;
        uint cgy = cg_pos / m;
        bool is_coded = ((cg_coded_pos_mask >> cg_pos) & 1UL) != 0UL;
        if (cg_idx < lcg) {
            uint cg_nb = ((cgx + 1u < m && ((sim_cg_mask >> (cgy * m + cgx + 1u)) & 1UL) != 0UL) ? 1u : 0u)
                       + ((cgy + 1u < m && ((sim_cg_mask >> ((cgy + 1u) * m + cgx)) & 1UL) != 0UL) ? 1u : 0u);
            total_coded_b += sym_cost(lut, cg_coded_ctx_id(is_chroma, cg_nb), is_coded ? 1u : 0u);
        }
        if (!is_coded) continue;
        sim_cg_mask |= (1UL << cg_pos);

        uint start_sk = (cg_idx == lcg) ? cur_last_sub_eob : 15u;
        short q_lane = 0;
        uint gx = 0u, gy = 0u, pos = 0u;
        if (tid <= start_sk) {
            uint spos = uint(SCAN4[tid]);
            gx = cgx * 4u + (spos & 3u);
            gy = cgy * 4u + (spos >> 2);
            pos = gy * n + gx;
            q_lane = q2d[pos];
        }
        uint cg_nz_mask = simd_or((tid <= start_sk && q_lane != 0) ? (1u << tid) : 0u);
        float b_lane = 0.0f;
        if (tid <= start_sk) {
            uint nb = tg_nb_mag_rev(tg_mag, n, gx, gy);
            bool is_imp = (cg_idx == lcg && tid == cur_last_sub_eob)
                       || (cg_idx < lcg && tid == 0u && ((cg_nz_mask & 0xFFFEu) == 0u));
            b_lane = cost_coeff_cg_val(lut, is_chroma, n, gx, gy, uint(abs(int(q_lane))), nb, is_imp);
        }
        total_coded_b += simd_sum(b_lane);
    }

    if (total_zero_d + lambda_eff * cbp0_bits <= total_coded_d + lambda_eff * total_coded_b) {
        for (uint pos = tid; pos < cnt; pos += 32u) { q2d[pos] = 0; recon_res[pos] = 0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out_bits = cbp0_bits;
        return false;
    }

    // 5. Dequantize & bit-exact inverse transform
    for (uint pos = tid; pos < cnt; pos += 32u) {
        short q = q2d[pos];
        raw_or_dq[pos] = (q != 0) ? (int(q) * coeff_qstep(qstep, n, pos, tx)) : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_inverse_tx(raw_or_dq, n, tx, recon_res, tmp, tid);
    out_bits = total_coded_b;
    return true;
}

// --- Fast GPU Motion Search (mirror of `codec.rs::search_motion`) ---

inline float tg_eval_mv_luma_sse(
    const threadgroup short* src_y,
    device const short* ref_y,
    uint width,
    uint height,
    uint x0,
    uint y0,
    uint n,
    int mvx_q,
    int mvy_q,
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
        float acc = 0.0f;
        if (ix >= 0 && iy >= 0 && ix + int(n) <= w && iy + int(n) <= h) {
            for (uint i = tid; i < cnt; i += 32u) {
                uint r = i / n;
                uint c = i % n;
                int p = int(ref_y[(uint(iy) + r) * width + (uint(ix) + c)]);
                float d = float(int(src_y[i]) - p);
                acc += d * d;
            }
        } else {
            for (uint i = tid; i < cnt; i += 32u) {
                int r = int(i / n);
                int c = int(i % n);
                int p = sample_clamped(ref_y, w, h, ix + c, iy + r);
                float d = float(int(src_y[i]) - p);
                acc += d * d;
            }
        }
        return simd_sum(acc);
    }
    if (fy == 0u) {
        float acc = 0.0f;
        for (uint i = tid; i < cnt; i += 32u) {
            int r = int(i / n);
            int c = int(i % n);
            int sx = ix + c;
            int sy = iy + r;
            int s = 0;
            for (int t = 0; t < 8; ++t) {
                s += QPEL_TAPS[fx][t] * sample_clamped(ref_y, w, h, sx + t - 3, sy);
            }
            int p = clamp((s + 32) >> 6, 0, 255);
            float d = float(int(src_y[i]) - p);
            acc += d * d;
        }
        return simd_sum(acc);
    }
    if (fx == 0u) {
        float acc = 0.0f;
        for (uint i = tid; i < cnt; i += 32u) {
            int r = int(i / n);
            int c = int(i % n);
            int sx = ix + c;
            int sy = iy + r;
            int s = 0;
            for (int t = 0; t < 8; ++t) {
                s += QPEL_TAPS[fy][t] * sample_clamped(ref_y, w, h, sx, sy + t - 3);
            }
            int p = clamp((s + 32) >> 6, 0, 255);
            float d = float(int(src_y[i]) - p);
            acc += d * d;
        }
        return simd_sum(acc);
    }
    // Separable 2D 8-tap
    uint tmp_cnt = (n + 7u) * n;
    for (uint i = tid; i < tmp_cnt; i += 32u) {
        int r = int(i / n);
        int c = int(i % n);
        int sy = iy + r - 3;
        int sx = ix + c;
        int s = 0;
        for (int t = 0; t < 8; ++t) {
            s += QPEL_TAPS[fx][t] * sample_clamped(ref_y, w, h, sx + t - 3, sy);
        }
        tg_h[i] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (uint i = tid; i < cnt; i += 32u) {
        uint r = i / n;
        uint c = i % n;
        int s = 0;
        for (uint t = 0u; t < 8u; ++t) {
            s += QPEL_TAPS[fy][t] * tg_h[(r + t) * n + c];
        }
        int p = clamp((s + 2048) >> 12, 0, 255);
        float d = float(int(src_y[i]) - p);
        acc += d * d;
    }
    return simd_sum(acc);
}

inline void tg_search_motion(
    const threadgroup short* src_y,
    device const short* recon_dpb,
    uint x0,
    uint y0,
    uint n,
    constant EncodeUniforms& u,
    constant CostLut& lut,
    threadgroup int* tg_h,
    thread uint& out_base_idx,
    thread int& out_dx_q,
    thread int& out_dy_q,
    thread uint& out_ridx,
    thread int& out_vx,
    thread int& out_vy,
    uint tid
) {
    bool has_globals = (u.num_gmvs > 0u);
    float cnt_f = float(n * n);
    float lam_half = u.lambda * 0.5f;

    uint best_base = 15u;
    int best_dx = 0;
    int best_dy = 0;
    uint best_ridx = 0u;
    int best_vx = 0;
    int best_vy = 0;

    device const short* prev0_y = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u);
    float best_sse = tg_eval_mv_luma_sse(src_y, prev0_y, u.width, u.height, x0, y0, n, 0, 0, tg_h, tid);
    float best_cost = best_sse + lam_half * cost_mv_spec_lut(lut, 15u, 0, 0, has_globals);
    if (best_sse <= cnt_f * 1.5f) {
        out_base_idx = 15u; out_dx_q = 0; out_dy_q = 0;
        out_ridx = 0u; out_vx = 0; out_vy = 0;
        return;
    }

    for (uint gi = 0u; gi < u.num_gmvs; ++gi) {
        GpuGlobalMv g = u.gmvs[gi];
        device const short* ry = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], 0u, u);
        float sse = tg_eval_mv_luma_sse(src_y, ry, u.width, u.height, x0, y0, n, int(g.gx_q), int(g.gy_q), tg_h, tid);
        float c = sse + lam_half * cost_mv_spec_lut(lut, gi, 0, 0, has_globals);
        if (c < best_cost) {
            best_cost = c;
            best_sse = sse;
            best_base = gi;
            best_dx = 0;
            best_dy = 0;
            best_ridx = uint(g.ridx);
            best_vx = int(g.gx_q);
            best_vy = int(g.gy_q);
            if (best_sse <= cnt_f * 2.0f) {
                out_base_idx = best_base; out_dx_q = 0; out_dy_q = 0;
                out_ridx = best_ridx; out_vx = best_vx; out_vy = best_vy;
                return;
            }
        }
    }

    uint base_ridx = best_ridx;
    int base_gx = (best_base == 15u) ? 0 : int(u.gmvs[best_base].gx_q);
    int base_gy = (best_base == 15u) ? 0 : int(u.gmvs[best_base].gy_q);
    device const short* base_ry = recon_plane_ro(recon_dpb, u.slot_recon_idx[base_ridx], 0u, u);

    int cx = best_dx;
    int cy = best_dy;
    const int steps[5] = { 64, 32, 16, 8, 4 };
    const int dxs[4] = { 1, -1, 0, 0 };
    const int dys[4] = { 0, 0, 1, -1 };
    for (uint si = 0u; si < 5u; ++si) {
        int step = steps[si];
        for (uint iter = 0u; iter < 6u; ++iter) {
            bool improved = false;
            for (uint d = 0u; d < 4u; ++d) {
                int nx = cx + dxs[d] * step;
                int ny = cy + dys[d] * step;
                if (abs(nx) > 256 || abs(ny) > 256) continue;
                int vx = base_gx + nx;
                int vy = base_gy + ny;
                if (abs(vx) > 16384 || abs(vy) > 16384) continue;
                float sse = tg_eval_mv_luma_sse(src_y, base_ry, u.width, u.height, x0, y0, n, vx, vy, tg_h, tid);
                float c = sse + lam_half * cost_mv_spec_lut(lut, best_base, nx, ny, has_globals);
                if (c + 0.5f < best_cost) {
                    best_cost = c;
                    best_sse = sse;
                    best_dx = nx;
                    best_dy = ny;
                    best_vx = vx;
                    best_vy = vy;
                    cx = nx;
                    cy = ny;
                    improved = true;
                }
            }
            if (!improved) break;
        }
    }

    if ((u.enable_flags & EF_QPEL) != 0u && best_sse > cnt_f * 2.0f) {
        const int qsteps[2] = { 2, 1 };
        for (uint qi = 0u; qi < 2u; ++qi) {
            int step = qsteps[qi];
            int bcx = best_dx;
            int bcy = best_dy;
            for (int oy = -step; oy <= step; oy += step) {
                for (int ox = -step; ox <= step; ox += step) {
                    if (ox == 0 && oy == 0) continue;
                    int nx = bcx + ox;
                    int ny = bcy + oy;
                    int vx = base_gx + nx;
                    int vy = base_gy + ny;
                    if (abs(vx) > 16384 || abs(vy) > 16384) continue;
                    float sse = tg_eval_mv_luma_sse(src_y, base_ry, u.width, u.height, x0, y0, n, vx, vy, tg_h, tid);
                    float c = sse + lam_half * cost_mv_spec_lut(lut, best_base, nx, ny, has_globals);
                    if (c + 0.5f < best_cost) {
                        best_cost = c;
                        best_dx = nx;
                        best_dy = ny;
                        best_vx = vx;
                        best_vy = vy;
                    }
                }
            }
        }
    }

    out_base_idx = best_base;
    out_dx_q = best_dx;
    out_dy_q = best_dy;
    out_ridx = base_ridx;
    out_vx = best_vx;
    out_vy = best_vy;
}

// --- Parallel In-Block Palette Fitting (8x8, mirror of `screen::fit_palette_8x8`) ---

inline float pal_color_dist2(short3 a, short3 b) {
    float dy = float(int(a.x) - int(b.x));
    float dco = float(int(a.y) - int(b.y));
    float dcg = float(int(a.z) - int(b.z));
    return dy * dy + dco * dco * W_CO + dcg * dcg * W_CG;
}

inline float tg_cost_palette(
    constant CostLut& lut,
    uint k,
    const threadgroup short3* colors,
    const threadgroup uchar* indices,
    uint tid
) {
    float hdr = 0.0f;
    if (tid == 0u) {
        hdr = sym_cost(lut, CTX_PAL_COUNT, k - 2u);
        short3 prev = short3(128, 0, 0);
        for (uint i = 0u; i < k; ++i) {
            short3 c = colors[i];
            hdr += cost_solid_val_lut(lut, int(c.x) - int(prev.x));
            hdr += cost_solid_val_lut(lut, int(c.y) - int(prev.y));
            hdr += cost_solid_val_lut(lut, int(c.z) - int(prev.z));
            prev = c;
        }
    }
    hdr = simd_broadcast_first(hdr);
    float lane_b = 0.0f;
    for (uint i = tid; i < 64u; i += 32u) {
        uint r = i >> 3;
        uint c = i & 7u;
        uint idx = uint(indices[i]);
        if (r == 0u && c == 0u) {
            lane_b += sym_cost(lut, CTX_PAL_LIT, idx);
        } else if (c > 0u && r > 0u) {
            uint left = uint(indices[i - 1u]);
            uint up = uint(indices[i - 8u]);
            if (idx == left) {
                lane_b += sym_cost(lut, CTX_PAL_MATCH_L, 1u);
            } else {
                lane_b += sym_cost(lut, CTX_PAL_MATCH_L, 0u);
                if (left != up) {
                    if (idx == up) {
                        lane_b += sym_cost(lut, CTX_PAL_MATCH_U, 1u);
                    } else {
                        lane_b += sym_cost(lut, CTX_PAL_MATCH_U, 0u) + sym_cost(lut, CTX_PAL_LIT, idx);
                    }
                } else {
                    lane_b += sym_cost(lut, CTX_PAL_LIT, idx);
                }
            }
        } else if (c > 0u) {
            uint left = uint(indices[i - 1u]);
            if (idx == left) {
                lane_b += sym_cost(lut, CTX_PAL_MATCH_L, 1u);
            } else {
                lane_b += sym_cost(lut, CTX_PAL_MATCH_L, 0u) + sym_cost(lut, CTX_PAL_LIT, idx);
            }
        } else {
            uint up = uint(indices[i - 8u]);
            if (idx == up) {
                lane_b += sym_cost(lut, CTX_PAL_MATCH_U, 1u);
            } else {
                lane_b += sym_cost(lut, CTX_PAL_MATCH_U, 0u) + sym_cost(lut, CTX_PAL_LIT, idx);
            }
        }
    }
    return hdr + simd_sum(lane_b);
}

inline bool tg_fit_palette_8x8(
    const threadgroup short* sy,
    const threadgroup short* sco,
    const threadgroup short* scg,
    int qstep,
    constant CostLut& lut,
    threadgroup short3* out_colors,   // [8]
    threadgroup uchar* out_indices,   // [64]
    threadgroup short3* tmp_colors,   // [8]
    threadgroup uchar* tmp_indices,   // [64]
    threadgroup uint* tmp_counts,     // [9]
    thread uint& out_k,
    thread float& out_sse,
    thread float& out_bits,
    uint tid
) {
    // 1. Check unique colors <= 8 on lane 0 (64 pixels, fast exit at 9th unique!)
    uint uniq_k_l0 = 0u;
    if (tid == 0u) {
        for (uint i = 0u; i < 64u; ++i) {
            short3 p = short3(sy[i], sco[i], scg[i]);
            bool found = false;
            for (uint j = 0u; j < uniq_k_l0; ++j) {
                if (all(tmp_colors[j] == p)) {
                    tmp_counts[j] += 1u;
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (uniq_k_l0 < 8u) {
                    tmp_colors[uniq_k_l0] = p;
                    tmp_counts[uniq_k_l0] = 1u;
                    uniq_k_l0 += 1u;
                } else {
                    uniq_k_l0 = 9u;
                    break;
                }
            }
        }
        if (uniq_k_l0 >= 2u && uniq_k_l0 <= 8u) {
            // Selection sort descending by frequency (at most 8 elements)
            for (uint i = 0u; i < uniq_k_l0; ++i) {
                uint best = i;
                for (uint j = i + 1u; j < uniq_k_l0; ++j) {
                    if (tmp_counts[j] > tmp_counts[best]) best = j;
                }
                if (best != i) {
                    short3 tc = tmp_colors[i]; tmp_colors[i] = tmp_colors[best]; tmp_colors[best] = tc;
                    uint tn = tmp_counts[i]; tmp_counts[i] = tmp_counts[best]; tmp_counts[best] = tn;
                }
                out_colors[i] = tmp_colors[i];
            }
        }
    }
    uint uniq_k = simd_broadcast_first(uniq_k_l0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (uniq_k <= 1u) return false;
    if (uniq_k <= 8u) {
        for (uint i = tid; i < 64u; i += 32u) {
            short3 p = short3(sy[i], sco[i], scg[i]);
            uchar idx = 0u;
            for (uint j = 0u; j < uniq_k; ++j) {
                if (all(out_colors[j] == p)) { idx = uchar(j); break; }
            }
            out_indices[i] = idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out_k = uniq_k;
        out_sse = 0.0f;
        out_bits = tg_cost_palette(lut, uniq_k, out_colors, out_indices, tid);
        return true;
    }

    // 2. Lossy palette: K = 2, 3, 4 farthest-point + 4 k-means iterations
    float q4 = float(qstep) * 0.25f;
    float pal_lam = q4 * q4 * 0.25f;
    bool have_best = false;
    float best_cost = 1e30f;
    uint best_k = 0u;
    float best_sse = 0.0f;

    for (uint k = 2u; k <= 4u; ++k) {
        // Seed centers by farthest-point sampling (parallel max-dist across 32 threads!)
        if (tid == 0u) tmp_colors[0] = short3(sy[0], sco[0], scg[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_centers = 1u;
        while (n_centers < k) {
            float far_d = -1.0f;
            uint far_idx = 0u;
            for (uint i = tid; i < 64u; i += 32u) {
                short3 p = short3(sy[i], sco[i], scg[i]);
                float dmin = 1e30f;
                for (uint c = 0u; c < n_centers; ++c) {
                    dmin = min(dmin, pal_color_dist2(p, tmp_colors[c]));
                }
                if (dmin > far_d) {
                    far_d = dmin;
                    far_idx = i;
                }
            }
            float max_d = simd_max(far_d);
            if (max_d <= 0.0f) break;
            uint win_i = simd_min((far_d == max_d) ? far_idx : 99u);
            if (tid == 0u) tmp_colors[n_centers] = short3(sy[win_i], sco[win_i], scg[win_i]);
            n_centers += 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (n_centers < 2u) continue;

        for (uint iter = 0u; iter < 4u; ++iter) {
            for (uint i = tid; i < 64u; i += 32u) {
                short3 p = short3(sy[i], sco[i], scg[i]);
                uint bi = 0u;
                float bd = 1e30f;
                for (uint c = 0u; c < n_centers; ++c) {
                    float d = pal_color_dist2(p, tmp_colors[c]);
                    if (d < bd) { bd = d; bi = c; }
                }
                tmp_indices[i] = uchar(bi);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // Update each center in parallel via simd_sum!
            for (uint c = 0u; c < n_centers; ++c) {
                int s_y = 0, s_co = 0, s_cg = 0, s_n = 0;
                for (uint i = tid; i < 64u; i += 32u) {
                    if (uint(tmp_indices[i]) == c) {
                        s_y += int(sy[i]);
                        s_co += int(sco[i]);
                        s_cg += int(scg[i]);
                        s_n += 1;
                    }
                }
                int ty = simd_sum(s_y);
                int tco = simd_sum(s_co);
                int tcg = simd_sum(s_cg);
                int tn = simd_sum(s_n);
                if (tid == 0u && tn > 0) {
                    tmp_colors[c] = short3(
                        short(clamp((ty + tn / 2) / tn, 0, 255)),
                        short(clamp(div_round_i32(tco, tn), -255, 255)),
                        short(clamp(div_round_i32(tcg, tn), -255, 255))
                    );
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Count frequencies, sort descending, compact non-empty colors on lane 0
        uint valid_k_l0 = 0u;
        if (tid == 0u) {
            for (uint c = 0u; c < 4u; ++c) tmp_counts[c] = 0u;
            for (uint i = 0u; i < 64u; ++i) tmp_counts[tmp_indices[i]] += 1u;
            uchar order[4];
            uint ord_n = 0u;
            for (uint c = 0u; c < n_centers; ++c) {
                if (tmp_counts[c] > 0u) order[ord_n++] = uchar(c);
            }
            valid_k_l0 = ord_n;
            if (ord_n >= 2u) {
                for (uint i = 0u; i < ord_n; ++i) {
                    uint best = i;
                    for (uint j = i + 1u; j < ord_n; ++j) {
                        if (tmp_counts[order[j]] > tmp_counts[order[best]]) best = j;
                    }
                    if (best != i) { uchar t = order[i]; order[i] = order[best]; order[best] = t; }
                }
                uchar remap[4] = { 0, 0, 0, 0 };
                short3 sorted_c[4];
                for (uint i = 0u; i < ord_n; ++i) {
                    remap[order[i]] = uchar(i);
                    sorted_c[i] = tmp_colors[order[i]];
                }
                for (uint i = 0u; i < ord_n; ++i) tmp_colors[i] = sorted_c[i];
                for (uint i = 0u; i < 64u; ++i) tmp_indices[i] = remap[tmp_indices[i]];
            }
        }
        uint valid_k = simd_broadcast_first(valid_k_l0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (valid_k < 2u) continue;

        float lane_sse = 0.0f;
        for (uint i = tid; i < 64u; i += 32u) {
            short3 p = short3(sy[i], sco[i], scg[i]);
            lane_sse += pal_color_dist2(p, tmp_colors[tmp_indices[i]]);
        }
        float sse = simd_sum(lane_sse);
        float approx_bits = float(valid_k) * 22.0f + 64.0f * log2(float(valid_k)) * 0.55f;
        float cost = sse + pal_lam * approx_bits;
        if (!have_best || cost < best_cost) {
            have_best = true;
            best_cost = cost;
            best_k = valid_k;
            best_sse = sse;
            if (tid < valid_k) out_colors[tid] = tmp_colors[tid];
            for (uint i = tid; i < 64u; i += 32u) out_indices[i] = tmp_indices[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (!have_best) return false;
    out_k = best_k;
    out_sse = best_sse;
    out_bits = tg_cost_palette(lut, best_k, out_colors, out_indices, tid);
    return true;
}

// --- Patch Hashing (for GMV, IBC, PatchCache) ---

inline ulong hash_patch_bgr_8x8(device const uint* bgr, uint w, uint x0, uint y0) {
    ulong h = 0xcbf29ce484222325UL;
    for (uint r = 0u; r < 8u; ++r) {
        uint row = (y0 + r) * w + x0;
        for (uint c = 0u; c < 8u; ++c) {
            h = (h ^ ulong(bgr[row + c])) * 0x100000001b3UL;
        }
    }
    return h;
}

inline bool is_flat_bgr_8x8(device const uint* bgr, uint w, uint h, uint x0, uint y0) {
    uint x1 = min(x0 + 8u, w);
    uint y1 = min(y0 + 8u, h);
    uint ref = bgr[y0 * w + x0];
    for (uint yy = y0; yy < y1; ++yy) {
        uint row = yy * w;
        for (uint xx = x0; xx < x1; ++xx) {
            if (bgr[row + xx] != ref) return false;
        }
    }
    return true;
}

// Exact mirror of `screen::hash_patch_8x8` (matches CPU `PatchCache` hashes!)
inline ulong hash_patch_ycc_exact(
    device const short* py,
    device const short* pco,
    device const short* pcg,
    uint w,
    uint x0,
    uint y0
) {
    ulong h = 0xcbf29ce484222325UL;
    for (uint r = 0u; r < 8u; ++r) {
        uint row = (y0 + r) * w + x0;
        for (uint c = 0u; c < 8u; ++c) {
            uint i = row + c;
            ulong v = ulong(ushort(py[i]))
                    | (ulong(ushort(pco[i] + 256)) << 10)
                    | (ulong(ushort(pcg[i] + 256)) << 20);
            h = (h ^ v) * 0x100000001b3UL;
        }
    }
    return h;
}

// Exact mirror of `screen::hash_patch_8x8_coarse` (matches CPU `PatchCache` coarse hashes!)
inline ulong hash_patch_ycc_coarse(
    device const short* py,
    device const short* pco,
    device const short* pcg,
    uint w,
    uint x0,
    uint y0
) {
    ulong h = 0xcbf29ce484222325UL;
    for (uint r = 0u; r < 8u; r += 2u) {
        uint row = (y0 + r) * w + x0;
        for (uint c = 0u; c < 8u; c += 2u) {
            uint i = row + c;
            ulong yq  = ulong((ushort(py[i]) + 8u) >> 4);
            ulong coq = ulong((ushort(pco[i] + 256) + 16u) >> 5);
            ulong cgq = ulong((ushort(pcg[i] + 256) + 16u) >> 5);
            ulong v = yq | (coq << 5) | (cgq << 10);
            h = (h ^ v) * 0x100000001b3UL;
        }
    }
    return h;
}

inline bool has_contrast_ycc_8x8(
    device const short* py,
    device const short* pco,
    device const short* pcg,
    uint w,
    uint x0,
    uint y0,
    int min_range
) {
    uint i0 = y0 * w + x0;
    short min_y = py[i0], max_y = py[i0];
    short min_co = pco[i0], max_co = pco[i0];
    short min_cg = pcg[i0], max_cg = pcg[i0];
    for (uint r = 0u; r < 8u; ++r) {
        uint row = (y0 + r) * w + x0;
        for (uint c = 0u; c < 8u; ++c) {
            uint i = row + c;
            short yv = py[i], cov = pco[i], cgv = pcg[i];
            min_y = min(min_y, yv); max_y = max(max_y, yv);
            min_co = min(min_co, cov); max_co = max(max_co, cov);
            min_cg = min(min_cg, cgv); max_cg = max(max_cg, cgv);
        }
    }
    return (int(max_y - min_y) >= min_range)
        || (int(max_co - min_co) >= min_range * 2)
        || (int(max_cg - min_cg) >= min_range * 2);
}

inline float patch_sse_ycc_8x8(
    device const short* ay, device const short* aco, device const short* acg, uint aw, uint ax, uint ay0,
    device const short* by, device const short* bco, device const short* bcg, uint bw_px, uint bx, uint by0
) {
    float sy = 0.0f, sco = 0.0f, scg = 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
        uint ra = (ay0 + r) * aw + ax;
        uint rb = (by0 + r) * bw_px + bx;
        for (uint c = 0u; c < 8u; ++c) {
            float dy = float(int(ay[ra + c]) - int(by[rb + c]));
            float dco = float(int(aco[ra + c]) - int(bco[rb + c]));
            float dcg = float(int(acg[ra + c]) - int(bcg[rb + c]));
            sy += dy * dy;
            sco += dco * dco;
            scg += dcg * dcg;
        }
    }
    return sy + sco * W_PATCH_CO + scg * W_PATCH_CG;
}

// --- Residual R-D Result Struct ---

struct ResidResult {
    uchar tx_y;
    uchar split_4x4;
    uchar chroma_mode;
    uchar _pad;
    int   off_y[4];
    int   off_co;
    int   off_cg;
    float sse;
    float bits;
};

// --- Size-Specialized Residual R-D: 8x8 (matches `codec.rs::encode_residual_rd(n=8)`) ---
// TG scratch needed: tg_res[64], tg_q[64], tg_rec[64], tg_best_q[64], tg_best_c[64],
//                    tg_raw[64], tg_tmp[64], tg_mag[64], tg_small[16], tg_sub_q[64], tg_cand_y[64]

inline ResidResult tg_encode_resid_8(
    const threadgroup short* src_y,
    const threadgroup short* src_co,
    const threadgroup short* src_cg,
    const threadgroup short* pred_y,
    const threadgroup short* pred_co,
    const threadgroup short* pred_cg,
    bool is_intra,
    bool commit_to_pool,
    constant EncodeUniforms& u,
    constant CostLut& lut,
    device atomic_uint* counters,
    device short* coeff_pool,
    threadgroup short* out_y,      // [64]
    threadgroup short* out_co,     // [64]
    threadgroup short* out_cg,     // [64]
    threadgroup short* tg_res,     // [64]
    threadgroup short* tg_q,       // [64]
    threadgroup short* tg_rec,     // [64]
    threadgroup short* tg_best_qy, // [64]
    threadgroup short* tg_cand,    // [64]
    threadgroup short* tg_small,   // [16]
    threadgroup int*   tg_raw,     // [64]
    threadgroup int*   tg_tmp,     // [64]
    threadgroup uchar* tg_mag,     // [64]
    uint tid
) {
    ResidResult rr;
    rr.tx_y = uchar(TX_DCT_DCT);
    rr.split_4x4 = 0u;
    rr.chroma_mode = uchar(CHROMA_ZERO);
    rr._pad = 0u;
    rr.off_y[0] = -1; rr.off_y[1] = -1; rr.off_y[2] = -1; rr.off_y[3] = -1;
    rr.off_co = -1;
    rr.off_cg = -1;

    uint tx_ctx = is_intra ? CTX_TX_INTRA : CTX_TX_INTER;
    float split0_bits = sym_cost(lut, CTX_SPLIT_4X4, 0u);
    bool en_tx_skip = (u.enable_flags & EF_TX_SKIP) != 0u;
    bool en_adapt_c = (u.enable_flags & EF_ADAPTIVE_CHROMA) != 0u;

    // 1. Luma residual
    for (uint i = tid; i < 64u; i += 32u) {
        tg_res[i] = short(int(src_y[i]) - int(pred_y[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dct_bits = 0.0f;
    bool nz_dct = tg_quantize_rdoq_cg(
        tg_res, 8u, TX_DCT_DCT, u.qstep, false, u.lambda, lut,
        tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, dct_bits, tid
    );
    for (uint i = tid; i < 64u; i += 32u) {
        out_y[i] = short(clamp(int(pred_y[i]) + int(tg_rec[i]), 0, 255));
        if (commit_to_pool) tg_best_qy[i] = tg_q[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint best_tx = TX_DCT_DCT;
    bool best_split = false;
    uint best_y_nz_mask = nz_dct ? 1u : 0u;
    float best_y_sse = tg_plane_sse(src_y, out_y, 64u, tid);
    float best_y_bits = split0_bits + sym_cost(lut, tx_ctx, TX_DCT_DCT) + dct_bits;
    float best_y_cost = best_y_sse + u.lambda * best_y_bits;

    if (nz_dct && best_y_bits > 8.0f) {
        uint alt_txs[5] = { TX_H_DCT, TX_V_DCT, TX_IDTX, TX_DPCM_H, TX_DPCM_V };
        uint num_alts = !en_tx_skip ? 2u : (is_intra ? 5u : 3u);
        for (uint ai = 0u; ai < num_alts; ++ai) {
            uint tx = alt_txs[ai];
            float c_bits = 0.0f;
            bool has_nz = tg_quantize_rdoq_cg(
                tg_res, 8u, tx, u.qstep, false, u.lambda, lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, c_bits, tid
            );
            for (uint i = tid; i < 64u; i += 32u) {
                tg_cand[i] = short(clamp(int(pred_y[i]) + int(tg_rec[i]), 0, 255));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sse = tg_plane_sse(src_y, tg_cand, 64u, tid);
            float bits = split0_bits + sym_cost(lut, tx_ctx, tx) + c_bits;
            float cost = sse + u.lambda * bits;
            if (cost < best_y_cost) {
                best_y_cost = cost;
                best_y_sse = sse;
                best_y_bits = bits;
                best_tx = tx;
                best_split = false;
                best_y_nz_mask = has_nz ? 1u : 0u;
                for (uint i = tid; i < 64u; i += 32u) {
                    out_y[i] = tg_cand[i];
                    if (commit_to_pool) tg_best_qy[i] = tg_q[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 4x4 sub-transforms for sharp 8x8 residuals
        if (best_y_bits > 16.0f) {
            float split1_bits = sym_cost(lut, CTX_SPLIT_4X4, 1u);
            uint sub_txs[2] = { TX_DCT_DCT, TX_IDTX };
            uint num_sub = en_tx_skip ? 2u : 1u;
            for (uint si = 0u; si < num_sub; ++si) {
                uint tx = sub_txs[si];
                float total_bits = split1_bits + sym_cost(lut, tx_ctx, tx);
                uint sub_nz_mask = 0u;
                for (uint sb = 0u; sb < 4u; ++sb) {
                    uint sy = sb >> 1;
                    uint sx = sb & 1u;
                    if (tid < 16u) {
                        uint r = tid >> 2;
                        uint c = tid & 3u;
                        tg_small[tid] = tg_res[(sy * 4u + r) * 8u + (sx * 4u + c)];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sb_bits = 0.0f;
                    // Store sub-block q into tg_q[sb*16 .. sb*16+16]
                    bool hnz = tg_quantize_rdoq_cg(
                        tg_small, 4u, tx, u.qstep, false, u.lambda, lut,
                        tg_q + sb * 16u, tg_raw, tg_tmp, tg_rec, tg_mag, sb_bits, tid
                    );
                    total_bits += sb_bits;
                    if (hnz) sub_nz_mask |= (1u << sb);
                    if (tid < 16u) {
                        uint r = tid >> 2;
                        uint c = tid & 3u;
                        uint idx = (sy * 4u + r) * 8u + (sx * 4u + c);
                        tg_cand[idx] = short(clamp(int(pred_y[idx]) + int(tg_rec[tid]), 0, 255));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                float sse = tg_plane_sse(src_y, tg_cand, 64u, tid);
                float cost = sse + u.lambda * total_bits;
                if (cost < best_y_cost) {
                    best_y_cost = cost;
                    best_y_sse = sse;
                    best_y_bits = total_bits;
                    best_tx = tx;
                    best_split = true;
                    best_y_nz_mask = sub_nz_mask;
                    for (uint i = tid; i < 64u; i += 32u) {
                        out_y[i] = tg_cand[i];
                        if (commit_to_pool) tg_best_qy[i] = tg_q[i];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    // Commit winning luma coeffs to pool ONCE (before reusing tg_best_qy for chroma!)
    if (commit_to_pool) {
        if (best_split) {
            for (uint sb = 0u; sb < 4u; ++sb) {
                if ((best_y_nz_mask & (1u << sb)) != 0u) {
                    int off = 0;
                    if (tid == 0u) off = bump_alloc_coeffs(counters, 16u, u);
                    off = simd_broadcast_first(off);
                    rr.off_y[sb] = off;
                    if (off >= 0 && tid < 16u) {
                        coeff_pool[uint(off) + tid] = tg_best_qy[sb * 16u + tid];
                    }
                }
            }
        } else if (best_y_nz_mask != 0u) {
            int off = 0;
            if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
            off = simd_broadcast_first(off);
            rr.off_y[0] = off;
            if (off >= 0) {
                for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off) + i] = tg_best_qy[i];
            }
        }
    }

    // 2. Adaptive Chroma R-D: Zero vs Sub420 vs Full444
    float sse_c_zero = tg_plane_sse(src_co, pred_co, 64u, tid) * W_CO
                     + tg_plane_sse(src_cg, pred_cg, 64u, tid) * W_CG;
    float bits_c_zero = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_ZERO);
    uint best_cm = CHROMA_ZERO;
    for (uint i = tid; i < 64u; i += 32u) {
        out_co[i] = pred_co[i];
        out_cg[i] = pred_cg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best_c_sse = sse_c_zero;
    float best_c_bits = bits_c_zero;
    float best_c_cost = sse_c_zero + u.lambda * bits_c_zero;
    bool best_nz_co = false;
    bool best_nz_cg = false;
    // Reuse tg_best_qy[0..64] for winning Co q2d, and tg_cand[0..64] for winning Cg q2d!
    // (For Sub420 only [0..16] are used.)

    if (sse_c_zero > u.lambda * 2.5f) {
        if (en_adapt_c) {
            int q420 = chroma_qstep_420_for(u.chroma_qstep);
            // Co 4x4
            for (uint i = tid; i < 64u; i += 32u) tg_res[i] = short(int(src_co[i]) - int(pred_co[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_downsample_2x(tg_res, 8u, tg_small, tid);
            float b_co = 0.0f;
            bool nz_co = tg_quantize_rdoq_cg(
                tg_small, 4u, TX_DCT_DCT, q420, true, u.lambda / (W_CO * 4.0f), lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, b_co, tid
            );
            // Upsample Co into tg_res (safe since we're done with Co residual!)
            if (nz_co) {
                tg_upsample_2x_bilinear(tg_rec, 4u, tg_res, tg_tmp, tid);
            } else {
                for (uint i = tid; i < 64u; i += 32u) tg_res[i] = 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint i = tid; i < 64u; i += 32u) {
                tg_res[i] = short(clamp(int(pred_co[i]) + int(tg_res[i]), -255, 255));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sse_co_420 = tg_plane_sse(src_co, tg_res, 64u, tid) * W_CO;
            if (commit_to_pool && tid < 16u) tg_best_qy[tid] = tg_q[tid];

            // Cg 4x4 (put Cg residual into tg_q[0..64]? No, use tg_cand[0..64]!)
            for (uint i = tid; i < 64u; i += 32u) tg_cand[i] = short(int(src_cg[i]) - int(pred_cg[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_downsample_2x(tg_cand, 8u, tg_small, tid);
            float b_cg = 0.0f;
            bool nz_cg = tg_quantize_rdoq_cg(
                tg_small, 4u, TX_DCT_DCT, q420, true, u.lambda / (W_CG * 4.0f), lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, b_cg, tid
            );
            if (nz_co || nz_cg) {
                if (nz_cg) {
                    tg_upsample_2x_bilinear(tg_rec, 4u, tg_cand, tg_tmp, tid);
                } else {
                    for (uint i = tid; i < 64u; i += 32u) tg_cand[i] = 0;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (uint i = tid; i < 64u; i += 32u) {
                    tg_cand[i] = short(clamp(int(pred_cg[i]) + int(tg_cand[i]), -255, 255));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sse = sse_co_420 + tg_plane_sse(src_cg, tg_cand, 64u, tid) * W_CG;
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_SUB420) + b_co + b_cg;
                float cost = sse + u.lambda * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_SUB420;
                    best_nz_co = nz_co;
                    best_nz_cg = nz_cg;
                    for (uint i = tid; i < 64u; i += 32u) {
                        out_co[i] = tg_res[i];
                        out_cg[i] = tg_cand[i];
                    }
                    // Save Cg 4x4 q into tg_best_qy[16..32] so both Co[0..16] and Cg[16..32] fit!
                    if (commit_to_pool && tid < 16u) tg_best_qy[16u + tid] = tg_q[tid];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Full 4:4:4 chroma check (colored text!)
        bool allow_444 = !en_adapt_c || (best_c_sse > u.lambda * 4.5714286f);
        if (allow_444) {
            uint ctx_c = (best_tx == TX_IDTX) ? TX_IDTX : TX_DCT_DCT;
            // Co 8x8
            for (uint i = tid; i < 64u; i += 32u) tg_res[i] = short(int(src_co[i]) - int(pred_co[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_co = 0.0f;
            bool nz_co = tg_quantize_rdoq_cg(
                tg_res, 8u, ctx_c, u.chroma_qstep, true, u.lambda / W_CO, lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, b_co, tid
            );
            for (uint i = tid; i < 64u; i += 32u) {
                tg_res[i] = short(clamp(int(pred_co[i]) + int(tg_rec[i]), -255, 255));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sse_co_444 = tg_plane_sse(src_co, tg_res, 64u, tid) * W_CO;
            // Save 444 Co q into tg_raw[0..64] temporarily? Wait: tg_quantize_rdoq_cg overwrites tg_raw!
            // Save 444 Co q in `tg_cand[0..64]` ONLY if we evaluate Cg first? Let's save Co reconstructed in `tg_cand`!
            // Better: compute Cg residual in `tg_rec` (not used after tg_res written!), save Co q in `tg_cand`,
            // Wait: we have 2 chroma planes -> bump-allocate temp or save Co q in `tg_cand`!
            // Let's keep Co recon in `tg_res`, copy Co q into `tg_cand`!
            for (uint i = tid; i < 64u; i += 32u) tg_cand[i] = tg_q[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Wait: we need a 64-short buffer for Cg residual -> we can't overwrite tg_res (Co recon) or tg_cand (Co q)!
            // Actually we can compute Cg residual in `tg_rec` (64 shorts) and pass `tg_rec` as residual?
            // Note `tg_quantize_rdoq_cg` reads `residual` only in forward_tx (or DPCM, never used for chroma),
            // and writes `recon_res` AFTER forward_tx finishes! So `residual` and `recon_res` CAN alias `tg_rec` safely!!
            for (uint i = tid; i < 64u; i += 32u) tg_rec[i] = short(int(src_cg[i]) - int(pred_cg[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_cg = 0.0f;
            bool nz_cg = tg_quantize_rdoq_cg(
                tg_rec, 8u, ctx_c, u.chroma_qstep, true, u.lambda / W_CG, lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, b_cg, tid
            );
            if (nz_co || nz_cg) {
                for (uint i = tid; i < 64u; i += 32u) {
                    tg_rec[i] = short(clamp(int(pred_cg[i]) + int(tg_rec[i]), -255, 255));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sse = sse_co_444 + tg_plane_sse(src_cg, tg_rec, 64u, tid) * W_CG;
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + b_co + b_cg;
                float cost = sse + u.lambda * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_FULL444;
                    best_nz_co = nz_co;
                    best_nz_cg = nz_cg;
                    for (uint i = tid; i < 64u; i += 32u) {
                        out_co[i] = tg_res[i];
                        out_cg[i] = tg_rec[i];
                    }
                    // Commit 444 Co (in tg_cand) and Cg (in tg_q) immediately!
                    if (commit_to_pool) {
                        if (nz_co) {
                            int off = 0;
                            if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
                            off = simd_broadcast_first(off);
                            rr.off_co = off;
                            if (off >= 0) {
                                for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off) + i] = tg_cand[i];
                            }
                        }
                        if (nz_cg) {
                            int off = 0;
                            if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
                            off = simd_broadcast_first(off);
                            rr.off_cg = off;
                            if (off >= 0) {
                                for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off) + i] = tg_q[i];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // If Sub420 won, commit its saved q blocks from tg_best_qy[0..16] / [16..32]!
        if (commit_to_pool && best_cm == CHROMA_SUB420) {
            if (best_nz_co) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 16u, u);
                off = simd_broadcast_first(off);
                rr.off_co = off;
                if (off >= 0 && tid < 16u) coeff_pool[uint(off) + tid] = tg_best_qy[tid];
            }
            if (best_nz_cg) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 16u, u);
                off = simd_broadcast_first(off);
                rr.off_cg = off;
                if (off >= 0 && tid < 16u) coeff_pool[uint(off) + tid] = tg_best_qy[16u + tid];
            }
        }
    }

    rr.tx_y = uchar(best_tx);
    rr.split_4x4 = best_split ? 1u : 0u;
    rr.chroma_mode = uchar(best_cm);
    rr.sse = best_y_sse + best_c_sse;
    rr.bits = best_y_bits + best_c_bits;
    return rr;
}

// --- Size-Specialized Residual R-D: 16x16 (matches `codec.rs::encode_residual_rd(n=16)`) ---
// Note: `residual` and `recon_res` safely alias inside `tg_quantize_rdoq_cg` for non-DPCM tx!

inline ResidResult tg_encode_resid_16(
    const threadgroup short* src_y,
    const threadgroup short* src_co,
    const threadgroup short* src_cg,
    const threadgroup short* pred_y,
    const threadgroup short* pred_co,
    const threadgroup short* pred_cg,
    bool is_intra,
    bool commit_to_pool,
    constant EncodeUniforms& u,
    constant CostLut& lut,
    device atomic_uint* counters,
    device short* coeff_pool,
    threadgroup short* out_y,      // [256]
    threadgroup short* out_co,     // [256]
    threadgroup short* out_cg,     // [256]
    threadgroup short* tg_res,     // [256]
    threadgroup short* tg_q,       // [256]
    threadgroup short* tg_rec,     // [256]
    threadgroup short* tg_best_q,  // [256]
    threadgroup short* tg_small,   // [64]
    threadgroup int*   tg_raw,     // [256]
    threadgroup int*   tg_tmp,     // [256]
    threadgroup uchar* tg_mag,     // [256]
    uint tid
) {
    ResidResult rr;
    rr.tx_y = uchar(TX_DCT_DCT);
    rr.split_4x4 = 0u;
    rr.chroma_mode = uchar(CHROMA_ZERO);
    rr._pad = 0u;
    rr.off_y[0] = -1; rr.off_y[1] = -1; rr.off_y[2] = -1; rr.off_y[3] = -1;
    rr.off_co = -1;
    rr.off_cg = -1;

    uint tx_ctx = is_intra ? CTX_TX_INTRA : CTX_TX_INTER;
    bool en_tx_skip = (u.enable_flags & EF_TX_SKIP) != 0u;
    bool en_adapt_c = (u.enable_flags & EF_ADAPTIVE_CHROMA) != 0u;

    // 1. Luma
    for (uint i = tid; i < 256u; i += 32u) tg_res[i] = short(int(src_y[i]) - int(pred_y[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dct_bits = 0.0f;
    bool nz_dct = tg_quantize_rdoq_cg(
        tg_res, 16u, TX_DCT_DCT, u.qstep, false, u.lambda, lut,
        tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, dct_bits, tid
    );
    for (uint i = tid; i < 256u; i += 32u) {
        out_y[i] = short(clamp(int(pred_y[i]) + int(tg_rec[i]), 0, 255));
        if (commit_to_pool) tg_best_q[i] = tg_q[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint best_tx = TX_DCT_DCT;
    bool best_y_nz = nz_dct;
    float best_y_sse = tg_plane_sse(src_y, out_y, 256u, tid);
    float best_y_bits = sym_cost(lut, tx_ctx, TX_DCT_DCT) + dct_bits;
    float best_y_cost = best_y_sse + u.lambda * best_y_bits;

    if (nz_dct && best_y_bits > 8.0f) {
        uint alt_txs[3] = { TX_H_DCT, TX_V_DCT, TX_IDTX };
        uint num_alts = en_tx_skip ? 3u : 2u;
        for (uint ai = 0u; ai < num_alts; ++ai) {
            uint tx = alt_txs[ai];
            float c_bits = 0.0f;
            bool has_nz = tg_quantize_rdoq_cg(
                tg_res, 16u, tx, u.qstep, false, u.lambda, lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, c_bits, tid
            );
            for (uint i = tid; i < 256u; i += 32u) {
                tg_rec[i] = short(clamp(int(pred_y[i]) + int(tg_rec[i]), 0, 255));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sse = tg_plane_sse(src_y, tg_rec, 256u, tid);
            float bits = sym_cost(lut, tx_ctx, tx) + c_bits;
            float cost = sse + u.lambda * bits;
            if (cost < best_y_cost) {
                best_y_cost = cost;
                best_y_sse = sse;
                best_y_bits = bits;
                best_tx = tx;
                best_y_nz = has_nz;
                for (uint i = tid; i < 256u; i += 32u) {
                    out_y[i] = tg_rec[i];
                    if (commit_to_pool) tg_best_q[i] = tg_q[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (commit_to_pool && best_y_nz) {
        int off = 0;
        if (tid == 0u) off = bump_alloc_coeffs(counters, 256u, u);
        off = simd_broadcast_first(off);
        rr.off_y[0] = off;
        if (off >= 0) {
            for (uint i = tid; i < 256u; i += 32u) coeff_pool[uint(off) + i] = tg_best_q[i];
        }
    }

    // 2. Adaptive Chroma
    float sse_c_zero = tg_plane_sse(src_co, pred_co, 256u, tid) * W_CO
                     + tg_plane_sse(src_cg, pred_cg, 256u, tid) * W_CG;
    float bits_c_zero = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_ZERO);
    uint best_cm = CHROMA_ZERO;
    for (uint i = tid; i < 256u; i += 32u) {
        out_co[i] = pred_co[i];
        out_cg[i] = pred_cg[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best_c_sse = sse_c_zero;
    float best_c_bits = bits_c_zero;
    float best_c_cost = sse_c_zero + u.lambda * bits_c_zero;
    bool best_nz_co = false;
    bool best_nz_cg = false;

    if (sse_c_zero > u.lambda * 2.5f) {
        if (en_adapt_c) {
            int q420 = chroma_qstep_420_for(u.chroma_qstep);
            // Co 8x8
            for (uint i = tid; i < 256u; i += 32u) tg_res[i] = short(int(src_co[i]) - int(pred_co[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_downsample_2x(tg_res, 16u, tg_small, tid);
            float b_co = 0.0f;
            bool nz_co = tg_quantize_rdoq_cg(
                tg_small, 8u, TX_DCT_DCT, q420, true, u.lambda / (W_CO * 4.0f), lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, b_co, tid
            );
            if (nz_co) {
                tg_upsample_2x_bilinear(tg_rec, 8u, tg_res, tg_tmp, tid);
            } else {
                for (uint i = tid; i < 256u; i += 32u) tg_res[i] = 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint i = tid; i < 256u; i += 32u) {
                tg_res[i] = short(clamp(int(pred_co[i]) + int(tg_res[i]), -255, 255));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sse_co_420 = tg_plane_sse(src_co, tg_res, 256u, tid) * W_CO;
            // Save Co 8x8 q into tg_best_q[0..64]
            if (commit_to_pool) {
                for (uint i = tid; i < 64u; i += 32u) tg_best_q[i] = tg_q[i];
            }

            // Cg 8x8
            for (uint i = tid; i < 256u; i += 32u) tg_rec[i] = short(int(src_cg[i]) - int(pred_cg[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_downsample_2x(tg_rec, 16u, tg_small, tid);
            float b_cg = 0.0f;
            bool nz_cg = tg_quantize_rdoq_cg(
                tg_small, 8u, TX_DCT_DCT, q420, true, u.lambda / (W_CG * 4.0f), lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, b_cg, tid
            );
            if (nz_co || nz_cg) {
                // Upsample Cg into tg_q[64..256]? No, need 256 shorts -> put Cg recon in tg_best_q? No, save Cg q in tg_best_q[64..128], then upsample into tg_q!
                if (commit_to_pool) {
                    for (uint i = tid; i < 64u; i += 32u) tg_best_q[64u + i] = tg_q[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (nz_cg) {
                    tg_upsample_2x_bilinear(tg_rec, 8u, tg_q, tg_tmp, tid);
                } else {
                    for (uint i = tid; i < 256u; i += 32u) tg_q[i] = 0;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (uint i = tid; i < 256u; i += 32u) {
                    tg_q[i] = short(clamp(int(pred_cg[i]) + int(tg_q[i]), -255, 255));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sse = sse_co_420 + tg_plane_sse(src_cg, tg_q, 256u, tid) * W_CG;
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_SUB420) + b_co + b_cg;
                float cost = sse + u.lambda * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_SUB420;
                    best_nz_co = nz_co;
                    best_nz_cg = nz_cg;
                    for (uint i = tid; i < 256u; i += 32u) {
                        out_co[i] = tg_res[i];
                        out_cg[i] = tg_q[i];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // Full 4:4:4 check on 16x16 (`256 / 14.0 = 18.2857`)
        bool allow_444 = !en_adapt_c || (best_c_sse > u.lambda * (256.0f / 14.0f));
        if (allow_444) {
            uint ctx_c = (best_tx == TX_IDTX) ? TX_IDTX : TX_DCT_DCT;
            // Co 16x16
            for (uint i = tid; i < 256u; i += 32u) tg_res[i] = short(int(src_co[i]) - int(pred_co[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_co = 0.0f;
            bool nz_co = tg_quantize_rdoq_cg(
                tg_res, 16u, ctx_c, u.chroma_qstep, true, u.lambda / W_CO, lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, b_co, tid
            );
            for (uint i = tid; i < 256u; i += 32u) {
                tg_res[i] = short(clamp(int(pred_co[i]) + int(tg_rec[i]), -255, 255));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sse_co_444 = tg_plane_sse(src_co, tg_res, 256u, tid) * W_CO;
            // Temporarily commit Co 444 into pool if needed (only happens on sharp 16x16 color blocks!)
            int tmp_off_co = -1;
            if (commit_to_pool && nz_co) {
                if (tid == 0u) tmp_off_co = bump_alloc_coeffs(counters, 256u, u);
                tmp_off_co = simd_broadcast_first(tmp_off_co);
                if (tmp_off_co >= 0) {
                    for (uint i = tid; i < 256u; i += 32u) coeff_pool[uint(tmp_off_co) + i] = tg_q[i];
                }
            }

            // Cg 16x16
            for (uint i = tid; i < 256u; i += 32u) tg_rec[i] = short(int(src_cg[i]) - int(pred_cg[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_cg = 0.0f;
            bool nz_cg = tg_quantize_rdoq_cg(
                tg_rec, 16u, ctx_c, u.chroma_qstep, true, u.lambda / W_CG, lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, b_cg, tid
            );
            if (nz_co || nz_cg) {
                for (uint i = tid; i < 256u; i += 32u) {
                    tg_rec[i] = short(clamp(int(pred_cg[i]) + int(tg_rec[i]), -255, 255));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sse = sse_co_444 + tg_plane_sse(src_cg, tg_rec, 256u, tid) * W_CG;
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + b_co + b_cg;
                float cost = sse + u.lambda * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_FULL444;
                    best_nz_co = nz_co;
                    best_nz_cg = nz_cg;
                    rr.off_co = tmp_off_co;
                    for (uint i = tid; i < 256u; i += 32u) {
                        out_co[i] = tg_res[i];
                        out_cg[i] = tg_rec[i];
                    }
                    if (commit_to_pool && nz_cg) {
                        int off = 0;
                        if (tid == 0u) off = bump_alloc_coeffs(counters, 256u, u);
                        off = simd_broadcast_first(off);
                        rr.off_cg = off;
                        if (off >= 0) {
                            for (uint i = tid; i < 256u; i += 32u) coeff_pool[uint(off) + i] = tg_q[i];
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        if (commit_to_pool && best_cm == CHROMA_SUB420) {
            if (best_nz_co) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
                off = simd_broadcast_first(off);
                rr.off_co = off;
                if (off >= 0) {
                    for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off) + i] = tg_best_q[i];
                }
            }
            if (best_nz_cg) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
                off = simd_broadcast_first(off);
                rr.off_cg = off;
                if (off >= 0) {
                    for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off) + i] = tg_best_q[64u + i];
                }
            }
        }
    }

    rr.tx_y = uchar(best_tx);
    rr.split_4x4 = 0u;
    rr.chroma_mode = uchar(best_cm);
    rr.sse = best_y_sse + best_c_sse;
    rr.bits = best_y_bits + best_c_bits;
    return rr;
}

// --- Size-Specialized Residual R-D: 32x32 (one plane at a time to stay < 19 KB TG mem!) ---
// Evaluates Y, Co, Cg from `cur_ycc` + caller-filled `tg_pred` (one plane at a time).
// Caller supplies prediction generator parameters:
//   `is_intra == false`: qpel MC from `recon_dpb[slot_recon_idx[ridx]]` at `(vx, vy)`
//   `is_intra == true`:  coarse prediction from `coarse_{y,co,cg}` with `mode`

inline ResidResult tg_encode_resid_32_plane_by_plane(
    device const short* cur_ycc,
    device const short* recon_dpb,
    device const short* coarse_y,
    device const short* coarse_co,
    device const short* coarse_cg,
    uint x0,
    uint y0,
    bool is_intra,
    uint intra_mode_or_ridx,
    int vx,
    int vy,
    bool commit_to_pool,
    constant EncodeUniforms& u,
    constant CostLut& lut,
    device atomic_uint* counters,
    device short* coeff_pool,
    threadgroup short* tg_src,    // [1024]
    threadgroup short* tg_pred,   // [1024]
    threadgroup short* tg_res,    // [1024]
    threadgroup short* tg_q,      // [1024]
    threadgroup short* tg_small,  // [256]
    threadgroup int*   tg_raw,    // [1024]
    threadgroup int*   tg_tmp,    // [1248] (also tg_h for 32x32 qpel!)
    threadgroup uchar* tg_mag,    // [1024]
    uint tid
) {
    ResidResult rr;
    rr.tx_y = uchar(TX_DCT_DCT);
    rr.split_4x4 = 0u;
    rr.chroma_mode = uchar(CHROMA_ZERO);
    rr._pad = 0u;
    rr.off_y[0] = -1; rr.off_y[1] = -1; rr.off_y[2] = -1; rr.off_y[3] = -1;
    rr.off_co = -1;
    rr.off_cg = -1;

    uint tx_ctx = is_intra ? CTX_TX_INTRA : CTX_TX_INTER;
    bool en_adapt_c = (u.enable_flags & EF_ADAPTIVE_CHROMA) != 0u;

    // 1. Luma (32x32 DCT_DCT only)
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 32u, tg_src, tid);
    if (is_intra) {
        tg_predict_coarse_block(coarse_y, u.bw, u.bh, 0u, x0, y0, 32u, intra_mode_or_ridx, tg_pred, tid);
    } else {
        device const short* ry = recon_plane_ro(recon_dpb, u.slot_recon_idx[intra_mode_or_ridx], 0u, u);
        tg_mc_block_qpel(ry, u.width, u.height, x0, y0, 32u, vx, vy, 0u, tg_pred, tg_tmp, tid);
    }
    for (uint i = tid; i < 1024u; i += 32u) tg_res[i] = short(int(tg_src[i]) - int(tg_pred[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_cbits = 0.0f;
    bool nz_y = tg_quantize_rdoq_cg(
        tg_res, 32u, TX_DCT_DCT, u.qstep, false, u.lambda, lut,
        tg_q, tg_raw, tg_tmp, tg_res, tg_mag, y_cbits, tid
    );
    for (uint i = tid; i < 1024u; i += 32u) {
        tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), 0, 255));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float y_sse = tg_plane_sse(tg_src, tg_res, 1024u, tid);
    float y_bits = sym_cost(lut, tx_ctx, TX_DCT_DCT) + y_cbits;

    if (commit_to_pool && nz_y) {
        int off = 0;
        if (tid == 0u) off = bump_alloc_coeffs(counters, 1024u, u);
        off = simd_broadcast_first(off);
        rr.off_y[0] = off;
        if (off >= 0) {
            for (uint i = tid; i < 1024u; i += 32u) coeff_pool[uint(off) + i] = tg_q[i];
        }
    }

    // 2. Chroma Co & Cg (evaluate Zero SSE first!)
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 32u, tg_src, tid);
    if (is_intra) {
        tg_predict_coarse_block(coarse_co, u.bw, u.bh, 1u, x0, y0, 32u, intra_mode_or_ridx, tg_pred, tid);
    } else {
        device const short* rco = recon_plane_ro(recon_dpb, u.slot_recon_idx[intra_mode_or_ridx], 1u, u);
        tg_mc_block_qpel(rco, u.width, u.height, x0, y0, 32u, vx, vy, 1u, tg_pred, tg_tmp, tid);
    }
    float sse_co_zero = tg_plane_sse(tg_src, tg_pred, 1024u, tid) * W_CO;

    // Also compute Cg Zero SSE
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 32u, tg_res, tid);
    if (is_intra) {
        tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, x0, y0, 32u, intra_mode_or_ridx, tg_q, tid);
    } else {
        device const short* rcg = recon_plane_ro(recon_dpb, u.slot_recon_idx[intra_mode_or_ridx], 2u, u);
        tg_mc_block_qpel(rcg, u.width, u.height, x0, y0, 32u, vx, vy, 2u, tg_q, tg_tmp, tid);
    }
    float sse_cg_zero = tg_plane_sse(tg_res, tg_q, 1024u, tid) * W_CG;

    float sse_c_zero = sse_co_zero + sse_cg_zero;
    float bits_c_zero = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_ZERO);
    uint best_cm = CHROMA_ZERO;
    float best_c_sse = sse_c_zero;
    float best_c_bits = bits_c_zero;
    float best_c_cost = sse_c_zero + u.lambda * bits_c_zero;

    if (sse_c_zero > u.lambda * 2.5f) {
        // Notice: at 32x32, `en_adapt_c == true` ONLY tests Sub420 (never 444!).
        // `en_adapt_c == false` ONLY tests Full444! So only ONE chroma mode ever runs!
        if (en_adapt_c) {
            int q420 = chroma_qstep_420_for(u.chroma_qstep);
            // Co is STILL in `tg_src` / `tg_pred`!
            for (uint i = tid; i < 1024u; i += 32u) tg_res[i] = short(int(tg_src[i]) - int(tg_pred[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_downsample_2x(tg_res, 32u, tg_small, tid);
            float b_co = 0.0f;
            bool nz_co = tg_quantize_rdoq_cg(
                tg_small, 16u, TX_DCT_DCT, q420, true, u.lambda / (W_CO * 4.0f), lut,
                tg_q, tg_raw, tg_tmp, tg_small, tg_mag, b_co, tid
            );
            if (nz_co) {
                tg_upsample_2x_bilinear(tg_small, 16u, tg_res, tg_tmp, tid);
            } else {
                for (uint i = tid; i < 1024u; i += 32u) tg_res[i] = 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint i = tid; i < 1024u; i += 32u) {
                tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), -255, 255));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sse_co_420 = tg_plane_sse(tg_src, tg_res, 1024u, tid) * W_CO;
            // Save Co 16x16 q into tg_q[512..768] while we run Cg!
            if (commit_to_pool) {
                for (uint i = tid; i < 256u; i += 32u) tg_q[512u + i] = tg_q[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Now load Cg src & pred
            tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 32u, tg_src, tid);
            if (is_intra) {
                tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, x0, y0, 32u, intra_mode_or_ridx, tg_pred, tid);
            } else {
                device const short* rcg = recon_plane_ro(recon_dpb, u.slot_recon_idx[intra_mode_or_ridx], 2u, u);
                tg_mc_block_qpel(rcg, u.width, u.height, x0, y0, 32u, vx, vy, 2u, tg_pred, tg_tmp, tid);
            }
            for (uint i = tid; i < 1024u; i += 32u) tg_res[i] = short(int(tg_src[i]) - int(tg_pred[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_downsample_2x(tg_res, 32u, tg_small, tid);
            float b_cg = 0.0f;
            bool nz_cg = tg_quantize_rdoq_cg(
                tg_small, 16u, TX_DCT_DCT, q420, true, u.lambda / (W_CG * 4.0f), lut,
                tg_q, tg_raw, tg_tmp, tg_small, tg_mag, b_cg, tid
            );
            if (nz_co || nz_cg) {
                if (nz_cg) {
                    tg_upsample_2x_bilinear(tg_small, 16u, tg_res, tg_tmp, tid);
                } else {
                    for (uint i = tid; i < 1024u; i += 32u) tg_res[i] = 0;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (uint i = tid; i < 1024u; i += 32u) {
                    tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), -255, 255));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sse = sse_co_420 + tg_plane_sse(tg_src, tg_res, 1024u, tid) * W_CG;
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_SUB420) + b_co + b_cg;
                float cost = sse + u.lambda * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_SUB420;
                    if (commit_to_pool) {
                        if (nz_co) {
                            int off = 0;
                            if (tid == 0u) off = bump_alloc_coeffs(counters, 256u, u);
                            off = simd_broadcast_first(off);
                            rr.off_co = off;
                            if (off >= 0) {
                                for (uint i = tid; i < 256u; i += 32u) coeff_pool[uint(off) + i] = tg_q[512u + i];
                            }
                        }
                        if (nz_cg) {
                            int off = 0;
                            if (tid == 0u) off = bump_alloc_coeffs(counters, 256u, u);
                            off = simd_broadcast_first(off);
                            rr.off_cg = off;
                            if (off >= 0) {
                                for (uint i = tid; i < 256u; i += 32u) coeff_pool[uint(off) + i] = tg_q[i];
                            }
                        }
                    }
                }
            }
        } else {
            // !en_adapt_c: Full 4:4:4 on 32x32
            for (uint i = tid; i < 1024u; i += 32u) tg_res[i] = short(int(tg_src[i]) - int(tg_pred[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_co = 0.0f;
            bool nz_co = tg_quantize_rdoq_cg(
                tg_res, 32u, TX_DCT_DCT, u.chroma_qstep, true, u.lambda / W_CO, lut,
                tg_q, tg_raw, tg_tmp, tg_res, tg_mag, b_co, tid
            );
            for (uint i = tid; i < 1024u; i += 32u) {
                tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), -255, 255));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sse_co_444 = tg_plane_sse(tg_src, tg_res, 1024u, tid) * W_CO;
            int tmp_off_co = -1;
            if (commit_to_pool && nz_co) {
                if (tid == 0u) tmp_off_co = bump_alloc_coeffs(counters, 1024u, u);
                tmp_off_co = simd_broadcast_first(tmp_off_co);
                if (tmp_off_co >= 0) {
                    for (uint i = tid; i < 1024u; i += 32u) coeff_pool[uint(tmp_off_co) + i] = tg_q[i];
                }
            }

            tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 32u, tg_src, tid);
            if (is_intra) {
                tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, x0, y0, 32u, intra_mode_or_ridx, tg_pred, tid);
            } else {
                device const short* rcg = recon_plane_ro(recon_dpb, u.slot_recon_idx[intra_mode_or_ridx], 2u, u);
                tg_mc_block_qpel(rcg, u.width, u.height, x0, y0, 32u, vx, vy, 2u, tg_pred, tg_tmp, tid);
            }
            for (uint i = tid; i < 1024u; i += 32u) tg_res[i] = short(int(tg_src[i]) - int(tg_pred[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_cg = 0.0f;
            bool nz_cg = tg_quantize_rdoq_cg(
                tg_res, 32u, TX_DCT_DCT, u.chroma_qstep, true, u.lambda / W_CG, lut,
                tg_q, tg_raw, tg_tmp, tg_res, tg_mag, b_cg, tid
            );
            if (nz_co || nz_cg) {
                for (uint i = tid; i < 1024u; i += 32u) {
                    tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), -255, 255));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float sse = sse_co_444 + tg_plane_sse(tg_src, tg_res, 1024u, tid) * W_CG;
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + b_co + b_cg;
                float cost = sse + u.lambda * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_FULL444;
                    rr.off_co = tmp_off_co;
                    if (commit_to_pool && nz_cg) {
                        int off = 0;
                        if (tid == 0u) off = bump_alloc_coeffs(counters, 1024u, u);
                        off = simd_broadcast_first(off);
                        rr.off_cg = off;
                        if (off >= 0) {
                            for (uint i = tid; i < 1024u; i += 32u) coeff_pool[uint(off) + i] = tg_q[i];
                        }
                    }
                }
            }
        }
    }

    rr.chroma_mode = uchar(best_cm);
    rr.sse = y_sse + best_c_sse;
    rr.bits = y_bits + best_c_bits;
    return rr;
}

// Reconstruct committed 32x32 block from `coeff_pool` directly into `recon_dpb[cur_recon]` (100% bit-exact!)
inline void tg_reconstruct_32_to_recon(
    device short* recon_dpb,
    device const short* coarse_y,
    device const short* coarse_co,
    device const short* coarse_cg,
    device const short* coeff_pool,
    uint x0,
    uint y0,
    bool is_intra,
    uint intra_mode_or_ridx,
    int vx,
    int vy,
    bool has_resid,
    ResidResult rr,
    constant EncodeUniforms& u,
    threadgroup short* tg_pred,
    threadgroup short* tg_res,
    threadgroup short* tg_small,
    threadgroup int*   tg_dq,
    threadgroup int*   tg_tmp,
    uint tid
) {
    device const short* c_planes[3] = { coarse_y, coarse_co, coarse_cg };
    for (uint pl = 0u; pl < 3u; ++pl) {
        if (is_intra) {
            tg_predict_coarse_block(c_planes[pl], u.bw, u.bh, pl, x0, y0, 32u, intra_mode_or_ridx, tg_pred, tid);
        } else {
            device const short* rp = recon_plane_ro(recon_dpb, u.slot_recon_idx[intra_mode_or_ridx], pl, u);
            tg_mc_block_qpel(rp, u.width, u.height, x0, y0, 32u, vx, vy, pl, tg_pred, tg_tmp, tid);
        }
        device short* dst_p = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
        if (!has_resid) {
            tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 32u, tg_pred, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        if (pl == 0u) {
            if (rr.off_y[0] >= 0) {
                tg_dequant_and_inv_tx_2d(coeff_pool + rr.off_y[0], 32u, TX_DCT_DCT, u.qstep, tg_res, tg_dq, tg_tmp, tid);
                for (uint i = tid; i < 1024u; i += 32u) {
                    tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), 0, 255));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 32u, tg_res, tid);
            } else {
                tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 32u, tg_pred, tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (rr.chroma_mode == uchar(CHROMA_ZERO)) {
                tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 32u, tg_pred, tid);
            } else {
                int off = (pl == 1u) ? rr.off_co : rr.off_cg;
                if (rr.chroma_mode == uchar(CHROMA_SUB420)) {
                    int q420 = chroma_qstep_420_for(u.chroma_qstep);
                    if (off >= 0) {
                        tg_dequant_and_inv_tx_2d(coeff_pool + off, 16u, TX_DCT_DCT, q420, tg_small, tg_dq, tg_tmp, tid);
                    } else {
                        for (uint i = tid; i < 256u; i += 32u) tg_small[i] = 0;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    tg_upsample_2x_bilinear(tg_small, 16u, tg_res, tg_tmp, tid);
                } else {
                    if (off >= 0) {
                        tg_dequant_and_inv_tx_2d(coeff_pool + off, 32u, TX_DCT_DCT, u.chroma_qstep, tg_res, tg_dq, tg_tmp, tid);
                    } else {
                        for (uint i = tid; i < 1024u; i += 32u) tg_res[i] = 0;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                for (uint i = tid; i < 1024u; i += 32u) {
                    tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), -255, 255));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 32u, tg_res, tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================================
// PASS 0 (CB 1): Ingest BGRA8 / YCoCg-R + SB32 Exact Diff & Solid Prescreen + Global MVs
// ============================================================================================

kernel void k_enc_ingest_bgra_and_diff(
    device const uchar4* bgra_in [[buffer(0)]],
    device uint* src_bgr_dpb [[buffer(1)]],
    device short* cur_ycc [[buffer(2)]],
    device short* recon_dpb [[buffer(3)]],
    device uchar* ready [[buffer(4)]],
    device GpuSb32Dec* sb32_dec [[buffer(5)]],
    device uint* wl_out [[buffer(6)]],          // wl_sb32_changed (inter) or wl_sb32_split (key)
    device atomic_uint* counters [[buffer(7)]],
    constant EncodeUniforms& u [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint total_sbs = u.sb_cols * u.sb_rows;
    if (tgid >= total_sbs) return;
    uint sby = tgid / u.sb_cols;
    uint sbx = tgid % u.sb_cols;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;
    uint max_c = (x0 < u.width)  ? min(32u, u.width - x0)  : 0u;
    uint max_r = (y0 < u.height) ? min(32u, u.height - y0) : 0u;
    uint total = max_r * max_c;

    device uint* dst_bgr = src_bgr_mut(src_bgr_dpb, u.cur_src_idx, u);
    device short* dst_y  = ycc_plane_mut(cur_ycc, 0u, u);
    device short* dst_co = ycc_plane_mut(cur_ycc, 1u, u);
    device short* dst_cg = ycc_plane_mut(cur_ycc, 2u, u);
    device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
    device const uint* gold_bgr  = src_bgr_ro(src_bgr_dpb, u.golden_src_idx, u);

    bool check_prev0 = (u.is_key == 0u);
    bool check_gold = (u.is_key == 0u) && (u.has_golden != 0u) && ((u.enable_flags & EF_GOLDEN) != 0u);

    uint diff_prev0 = 0u;
    uint diff_gold = 0u;
    int sy = 0, sco = 0, scg = 0;

    // 128 threads = 4 simdgroups (8 pixels/thread)
    for (uint i = tid; i < total; i += 128u) {
        uint r = i / max_c;
        uint c = i % max_c;
        uint idx = (y0 + r) * u.width + (x0 + c);
        uchar4 p = bgra_in[idx];
        uint bgr = uint(p.x) | (uint(p.y) << 8) | (uint(p.z) << 16);
        dst_bgr[idx] = bgr;
        short3 ycc = rgb_to_ycocg(p.z, p.y, p.x);
        dst_y[idx]  = ycc.x;
        dst_co[idx] = ycc.y;
        dst_cg[idx] = ycc.z;
        sy += int(ycc.x);
        sco += int(ycc.y);
        scg += int(ycc.z);
        if (check_prev0 && bgr != prev0_bgr[idx]) diff_prev0 = 1u;
        if (check_gold  && bgr != gold_bgr[idx])  diff_gold  = 1u;
    }

    // Reduce across 4 simdgroups via tiny 16-word TG scratch!
    threadgroup uint tg_flags[8];
    threadgroup int tg_sums[12];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint s_d0 = simd_any(diff_prev0 != 0u) ? 1u : 0u;
    uint s_dg = simd_any(diff_gold != 0u) ? 1u : 0u;
    int s_y = simd_sum(sy);
    int s_co = simd_sum(sco);
    int s_cg = simd_sum(scg);
    if (lane == 0u) {
        tg_flags[sg] = s_d0;
        tg_flags[4u + sg] = s_dg;
        tg_sums[sg] = s_y;
        tg_sums[4u + sg] = s_co;
        tg_sums[8u + sg] = s_cg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool exact_prev0 = check_prev0 && ((tg_flags[0] | tg_flags[1] | tg_flags[2] | tg_flags[3]) == 0u);
    bool exact_gold  = check_gold  && ((tg_flags[4] | tg_flags[5] | tg_flags[6] | tg_flags[7]) == 0u);

    if (exact_prev0) {
        if (tid == 0u) {
            GpuSb32Dec d;
            d.kind = SB32_SKIP_ZERO; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
            d.chroma_mode = 0u; d.flags = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
            d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0; d.solid_sse = 0.0f;
            d.off_y = -1; d.off_co = -1; d.off_cg = -1;
            sb32_dec[tgid] = d;
        }
        return;
    }
    if (exact_gold) {
        if (tid == 0u) {
            GpuSb32Dec d;
            d.kind = SB32_SKIP_GOLDEN; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
            d.chroma_mode = 0u; d.flags = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
            d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0; d.solid_sse = 0.0f;
            d.off_y = -1; d.off_co = -1; d.off_cg = -1;
            sb32_dec[tgid] = d;
        }
        return;
    }

    int cnt = max(int(total), 1);
    int tsy  = tg_sums[0] + tg_sums[1] + tg_sums[2] + tg_sums[3];
    int tsco = tg_sums[4] + tg_sums[5] + tg_sums[6] + tg_sums[7];
    int tscg = tg_sums[8] + tg_sums[9] + tg_sums[10] + tg_sums[11];
    short my  = short(clamp((tsy + cnt / 2) / cnt, 0, 255));
    short mco = short(clamp(div_round_i32(tsco, cnt), -255, 255));
    short mcg = short(clamp(div_round_i32(tscg, cnt), -255, 255));

    float ey = 0.0f, eco = 0.0f, ecg = 0.0f;
    for (uint i = tid; i < total; i += 128u) {
        uint r = i / max_c;
        uint c = i % max_c;
        uint idx = (y0 + r) * u.width + (x0 + c);
        float dy = float(int(dst_y[idx]) - int(my));
        float dco = float(int(dst_co[idx]) - int(mco));
        float dcg = float(int(dst_cg[idx]) - int(mcg));
        ey += dy * dy;
        eco += dco * dco;
        ecg += dcg * dcg;
    }
    threadgroup float tg_errs[4];
    float sg_err = simd_sum(ey) + simd_sum(eco) * W_CO + simd_sum(ecg) * W_CG;
    if (lane == 0u) tg_errs[sg] = sg_err;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float solid_sse = tg_errs[0] + tg_errs[1] + tg_errs[2] + tg_errs[3];

    if (u.is_key != 0u && solid_sse <= u.lambda * 3.0f) {
        // Key frame Solid32: commit and fill cur_recon directly!
        short vals[3] = { my, mco, mcg };
        for (uint pl = 0u; pl < 3u; ++pl) {
            device short* dp = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
            short v = vals[pl];
            for (uint i = tid; i < total; i += 128u) {
                uint r = i / max_c;
                uint c = i % max_c;
                dp[(y0 + r) * u.width + (x0 + c)] = v;
            }
        }
        if (tid < 16u) {
            uint dy = tid >> 2;
            uint dx = tid & 3u;
            if (sby * 4u + dy < u.bh && sbx * 4u + dx < u.bw) {
                ready[(sby * 4u + dy) * u.bw + (sbx * 4u + dx)] = 1u;
            }
        }
        if (tid == 0u) {
            GpuSb32Dec d;
            d.kind = SB32_SOLID; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
            d.chroma_mode = 0u; d.flags = 1u; d.mv_dx_q = 0; d.mv_dy_q = 0;
            d.solid_y = my; d.solid_co = mco; d.solid_cg = mcg; d.solid_sse = solid_sse;
            d.off_y = -1; d.off_co = -1; d.off_cg = -1;
            sb32_dec[tgid] = d;
        }
        return;
    }

    if (u.is_key != 0u && tid < 16u) {
        uint dy = tid >> 2;
        uint dx = tid & 3u;
        if (sby * 4u + dy < u.bh && sbx * 4u + dx < u.bw) {
            ready[(sby * 4u + dy) * u.bw + (sbx * 4u + dx)] = 0u;
        }
    }

    if (tid == 0u) {
        GpuSb32Dec d;
        d.kind = (u.is_key != 0u) ? SB32_SPLIT16 : SB32_UNDECIDED;
        d.param = 0u; d.has_resid = 0u; d.tx_y = 0u; d.chroma_mode = 0u;
        d.flags = 1u; d.mv_dx_q = 0; d.mv_dy_q = 0;
        d.solid_y = my; d.solid_co = mco; d.solid_cg = mcg; d.solid_sse = solid_sse;
        d.off_y = -1; d.off_co = -1; d.off_cg = -1;
        sb32_dec[tgid] = d;
        if (u.is_key != 0u) {
            uint pos = atomic_fetch_add_explicit(&counters[CNT_WL_SB32_SPLIT], 1u, memory_order_relaxed);
            wl_out[pos] = tgid;
            atomic_fetch_add_explicit(&counters[CNT_SB_CHANGED], 1u, memory_order_relaxed);
        } else {
            uint pos = atomic_fetch_add_explicit(&counters[CNT_SB_CHANGED], 1u, memory_order_relaxed);
            wl_out[pos] = tgid;
        }
    }
}

// Same as `k_enc_ingest_bgra_and_diff`, but reads planar `YCoCg-R` already in `cur_ycc` (for `encode_frame(&YCoCgFrame)`).
kernel void k_enc_ingest_ycc_and_diff(
    device uint* src_bgr_dpb [[buffer(1)]],
    device const short* cur_ycc [[buffer(2)]],
    device short* recon_dpb [[buffer(3)]],
    device uchar* ready [[buffer(4)]],
    device GpuSb32Dec* sb32_dec [[buffer(5)]],
    device uint* wl_out [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant EncodeUniforms& u [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint total_sbs = u.sb_cols * u.sb_rows;
    if (tgid >= total_sbs) return;
    uint sby = tgid / u.sb_cols;
    uint sbx = tgid % u.sb_cols;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;
    uint max_c = (x0 < u.width)  ? min(32u, u.width - x0)  : 0u;
    uint max_r = (y0 < u.height) ? min(32u, u.height - y0) : 0u;
    uint total = max_r * max_c;

    device uint* dst_bgr = src_bgr_mut(src_bgr_dpb, u.cur_src_idx, u);
    device const short* dst_y  = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* dst_co = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* dst_cg = ycc_plane_ro(cur_ycc, 2u, u);
    device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
    device const uint* gold_bgr  = src_bgr_ro(src_bgr_dpb, u.golden_src_idx, u);

    bool check_prev0 = (u.is_key == 0u);
    bool check_gold = (u.is_key == 0u) && (u.has_golden != 0u) && ((u.enable_flags & EF_GOLDEN) != 0u);

    uint diff_prev0 = 0u;
    uint diff_gold = 0u;
    int sy = 0, sco = 0, scg = 0;

    for (uint i = tid; i < total; i += 128u) {
        uint r = i / max_c;
        uint c = i % max_c;
        uint idx = (y0 + r) * u.width + (x0 + c);
        short yv = dst_y[idx], cov = dst_co[idx], cgv = dst_cg[idx];
        // Pack lossless 30-bit (Y:9 | (Co+256):10 | (Cg+256):10) into uint so exact-match works even on non-RGB YCoCg!
        uint key = uint(ushort(yv) & 0x1FFu)
                 | (uint(ushort(cov + 256) & 0x3FFu) << 9)
                 | (uint(ushort(cgv + 256) & 0x3FFu) << 19);
        dst_bgr[idx] = key;
        sy += int(yv);
        sco += int(cov);
        scg += int(cgv);
        if (check_prev0 && key != prev0_bgr[idx]) diff_prev0 = 1u;
        if (check_gold  && key != gold_bgr[idx])  diff_gold  = 1u;
    }

    threadgroup uint tg_flags[8];
    threadgroup int tg_sums[12];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint s_d0 = simd_any(diff_prev0 != 0u) ? 1u : 0u;
    uint s_dg = simd_any(diff_gold != 0u) ? 1u : 0u;
    int s_y = simd_sum(sy);
    int s_co = simd_sum(sco);
    int s_cg = simd_sum(scg);
    if (lane == 0u) {
        tg_flags[sg] = s_d0;
        tg_flags[4u + sg] = s_dg;
        tg_sums[sg] = s_y;
        tg_sums[4u + sg] = s_co;
        tg_sums[8u + sg] = s_cg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    bool exact_prev0 = check_prev0 && ((tg_flags[0] | tg_flags[1] | tg_flags[2] | tg_flags[3]) == 0u);
    bool exact_gold  = check_gold  && ((tg_flags[4] | tg_flags[5] | tg_flags[6] | tg_flags[7]) == 0u);

    if (exact_prev0 || exact_gold) {
        if (tid == 0u) {
            GpuSb32Dec d;
            d.kind = exact_prev0 ? SB32_SKIP_ZERO : SB32_SKIP_GOLDEN;
            d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
            d.chroma_mode = 0u; d.flags = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
            d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0; d.solid_sse = 0.0f;
            d.off_y = -1; d.off_co = -1; d.off_cg = -1;
            sb32_dec[tgid] = d;
        }
        return;
    }

    int cnt = max(int(total), 1);
    int tsy  = tg_sums[0] + tg_sums[1] + tg_sums[2] + tg_sums[3];
    int tsco = tg_sums[4] + tg_sums[5] + tg_sums[6] + tg_sums[7];
    int tscg = tg_sums[8] + tg_sums[9] + tg_sums[10] + tg_sums[11];
    short my  = short(clamp((tsy + cnt / 2) / cnt, 0, 255));
    short mco = short(clamp(div_round_i32(tsco, cnt), -255, 255));
    short mcg = short(clamp(div_round_i32(tscg, cnt), -255, 255));

    float ey = 0.0f, eco = 0.0f, ecg = 0.0f;
    for (uint i = tid; i < total; i += 128u) {
        uint r = i / max_c;
        uint c = i % max_c;
        uint idx = (y0 + r) * u.width + (x0 + c);
        float dy = float(int(dst_y[idx]) - int(my));
        float dco = float(int(dst_co[idx]) - int(mco));
        float dcg = float(int(dst_cg[idx]) - int(mcg));
        ey += dy * dy;
        eco += dco * dco;
        ecg += dcg * dcg;
    }
    threadgroup float tg_errs[4];
    float sg_err = simd_sum(ey) + simd_sum(eco) * W_CO + simd_sum(ecg) * W_CG;
    if (lane == 0u) tg_errs[sg] = sg_err;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float solid_sse = tg_errs[0] + tg_errs[1] + tg_errs[2] + tg_errs[3];

    if (u.is_key != 0u && solid_sse <= u.lambda * 3.0f) {
        short vals[3] = { my, mco, mcg };
        for (uint pl = 0u; pl < 3u; ++pl) {
            device short* dp = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
            short v = vals[pl];
            for (uint i = tid; i < total; i += 128u) {
                uint r = i / max_c;
                uint c = i % max_c;
                dp[(y0 + r) * u.width + (x0 + c)] = v;
            }
        }
        if (tid < 16u) {
            uint dy = tid >> 2;
            uint dx = tid & 3u;
            if (sby * 4u + dy < u.bh && sbx * 4u + dx < u.bw) {
                ready[(sby * 4u + dy) * u.bw + (sbx * 4u + dx)] = 1u;
            }
        }
        if (tid == 0u) {
            GpuSb32Dec d;
            d.kind = SB32_SOLID; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
            d.chroma_mode = 0u; d.flags = 1u; d.mv_dx_q = 0; d.mv_dy_q = 0;
            d.solid_y = my; d.solid_co = mco; d.solid_cg = mcg; d.solid_sse = solid_sse;
            d.off_y = -1; d.off_co = -1; d.off_cg = -1;
            sb32_dec[tgid] = d;
        }
        return;
    }
    if (u.is_key != 0u && tid < 16u) {
        uint dy = tid >> 2;
        uint dx = tid & 3u;
        if (sby * 4u + dy < u.bh && sbx * 4u + dx < u.bw) {
            ready[(sby * 4u + dy) * u.bw + (sbx * 4u + dx)] = 0u;
        }
    }
    if (tid == 0u) {
        GpuSb32Dec d;
        d.kind = (u.is_key != 0u) ? SB32_SPLIT16 : SB32_UNDECIDED;
        d.param = 0u; d.has_resid = 0u; d.tx_y = 0u; d.chroma_mode = 0u;
        d.flags = 1u; d.mv_dx_q = 0; d.mv_dy_q = 0;
        d.solid_y = my; d.solid_co = mco; d.solid_cg = mcg; d.solid_sse = solid_sse;
        d.off_y = -1; d.off_co = -1; d.off_cg = -1;
        sb32_dec[tgid] = d;
        if (u.is_key != 0u) {
            uint pos = atomic_fetch_add_explicit(&counters[CNT_WL_SB32_SPLIT], 1u, memory_order_relaxed);
            wl_out[pos] = tgid;
            atomic_fetch_add_explicit(&counters[CNT_SB_CHANGED], 1u, memory_order_relaxed);
        } else {
            uint pos = atomic_fetch_add_explicit(&counters[CNT_SB_CHANGED], 1u, memory_order_relaxed);
            wl_out[pos] = tgid;
        }
    }
}

// --- Multi-Ref Global MV Discovery (CB 1 Inter) ---

kernel void k_enc_build_ref_hash(
    device const uint* src_bgr_dpb [[buffer(0)]],
    device ulong* ref_hash_tables [[buffer(1)]], // 7 * REF_HT_SIZE
    constant EncodeUniforms& u [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint step = u.gmv_hash_step;
    uint px = gid.x * step;
    uint py = gid.y * step;
    if (px + 8u > u.width || py + 8u > u.height) return;
    uint slot = u.hash_build_slot;
    device const uint* bgr = src_bgr_ro(src_bgr_dpb, slot, u);
    if (is_flat_bgr_8x8(bgr, u.width, u.height, px, py)) return;
    ulong h = hash_patch_bgr_8x8(bgr, u.width, px, py);
    uint idx = uint(h) & REF_HT_MASK;
    uint tag = uint(h >> 32) | 1u;
    ulong val = (ulong(tag) << 32) | (ulong(py) << 16) | ulong(px);
    ref_hash_tables[ulong(slot) * ulong(REF_HT_SIZE) + ulong(idx)] = val;
}

kernel void k_enc_prep_gmv_indirect(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    constant EncodeUniforms& u [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint changed = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed);
    set_indirect(indirect, IND_GMV_INT, changed);
    uint qpel_n = (changed > 0u && u.width >= 32u && u.height >= 32u) ? 80u : 0u;
    set_indirect(indirect, IND_GMV_QPEL, qpel_n);
}

inline void vote_gmv_key(
    device atomic_uint* vote_keys,
    device atomic_uint* vote_counts,
    uint key
) {
    uint slot = ((key ^ (key >> 16)) * 0x45d9f3bu) & GMV_VOTE_MASK;
    for (uint probe = 0u; probe < 16u; ++probe) {
        uint idx = (slot + probe) & GMV_VOTE_MASK;
        uint cur = atomic_load_explicit(&vote_keys[idx], memory_order_relaxed);
        if (cur == key) {
            atomic_fetch_add_explicit(&vote_counts[idx], 1u, memory_order_relaxed);
            return;
        }
        if (cur == 0u) {
            uint expected = 0u;
            if (atomic_compare_exchange_weak_explicit(
                    &vote_keys[idx], &expected, key,
                    memory_order_relaxed, memory_order_relaxed
                ) || expected == key) {
                atomic_fetch_add_explicit(&vote_counts[idx], 1u, memory_order_relaxed);
                return;
            }
        }
    }
}

kernel void k_enc_global_mv_vote_int(
    device const uint* src_bgr_dpb [[buffer(0)]],
    device const ulong* ref_hash_tables [[buffer(1)]],
    device const uint* wl_sb32_changed [[buffer(2)]],
    device atomic_uint* vote_keys [[buffer(3)]],
    device atomic_uint* vote_counts [[buffer(4)]],
    constant EncodeUniforms& u [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    // 1 TG per changed SB32, 16 threads handle up to 16 8x8 blocks inside the SB32!
    if (tid >= 16u) return;
    uint sb_idx = wl_sb32_changed[tgid];
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    uint dy = tid >> 2;
    uint dx = tid & 3u;
    uint bx = sbx * 4u + dx;
    uint by = sby * 4u + dy;
    if ((bx % u.b8_vote_step) != 0u || (by % u.b8_vote_step) != 0u) return;
    uint x = bx * 8u;
    uint y = by * 8u;
    if (x + 8u > u.width || y + 8u > u.height) return;

    device const uint* cur_bgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
    device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
    if (is_flat_bgr_8x8(cur_bgr, u.width, u.height, x, y)) return;

    // Skip unchanged 8x8 block vs prev0
    bool same0 = true;
    for (uint r = 0u; r < 8u && same0; ++r) {
        uint row = (y + r) * u.width + x;
        for (uint c = 0u; c < 8u; ++c) {
            if (cur_bgr[row + c] != prev0_bgr[row + c]) { same0 = false; break; }
        }
    }
    if (same0) return;

    uint step = u.gmv_hash_step;
    // Probe each unique active ref in `active_ref_mask`
    for (uint ridx = 0u; ridx < 6u; ++ridx) {
        if (((u.active_ref_mask >> ridx) & 1u) == 0u) continue;
        uint ref_slot = u.slot_src_idx[ridx];
        device const ulong* ht = ref_hash_tables + ulong(ref_slot) * ulong(REF_HT_SIZE);
        bool hit = false;
        for (uint oy = 0u; oy < step && !hit; ++oy) {
            if (y + oy + 8u > u.height) continue;
            for (uint ox = 0u; ox < step; ++ox) {
                if (x + ox + 8u > u.width) continue;
                ulong h = hash_patch_bgr_8x8(cur_bgr, u.width, x + ox, y + oy);
                uint idx = uint(h) & REF_HT_MASK;
                uint tag = uint(h >> 32) | 1u;
                ulong entry = ht[idx];
                if (uint(entry >> 32) == tag) {
                    int sx = int(entry & 0xFFFFu);
                    int sy = int((entry >> 16) & 0xFFFFu);
                    int mvx = sx - int(x + ox);
                    int mvy = sy - int(y + oy);
                    bool allow_zero = (ridx > 0u);
                    if ((allow_zero || mvx != 0 || mvy != 0) && abs(mvx) <= 2048 && abs(mvy) <= 2048) {
                        uint key = 0x80000000u
                                 | ((ridx & 7u) << 26)
                                 | (uint(mvx + 2048) << 13)
                                 | uint(mvy + 2048);
                        vote_gmv_key(vote_keys, vote_counts, key);
                        hit = true;
                        break;
                    }
                }
            }
        }
    }
}

// 80-sample 16x16 diamond + qpel global MV search against `prev0` (matches `screen.rs:299-439`)
kernel void k_enc_global_mv_vote_qpel(
    device const short* cur_ycc [[buffer(0)]],
    device const short* recon_dpb [[buffer(1)]],
    device const GpuSb32Dec* sb32_dec [[buffer(2)]],
    device atomic_uint* counters [[buffer(3)]],
    device GpuQpelVote* qpel_out [[buffer(4)]],
    constant EncodeUniforms& u [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= 80u) return;
    uint changed = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed);
    if (changed == 0u) {
        if (tid == 0u) qpel_out[tgid] = GpuQpelVote { 0, 0, 0u };
        return;
    }
    // Deterministically pick the `target_rank`-th undecided SB32 in raster order
    // (independent of atomic insertion order into `wl_sb32_changed`).
    uint total_sbs = u.sb_cols * u.sb_rows;
    uint target_rank = (tgid * changed) / 80u;
    uint seen = 0u;
    uint sb_idx = 0xFFFFFFFFu;
    for (uint base = 0u; base < total_sbs; base += 32u) {
        uint idx = base + tid;
        uint is_u = (idx < total_sbs && sb32_dec[idx].kind == SB32_UNDECIDED) ? 1u : 0u;
        uint sg_tot = simd_sum(is_u);
        if (seen + sg_tot > target_rank) {
            uint rank = seen + simd_prefix_exclusive_sum(is_u);
            uint match = (is_u != 0u && rank == target_rank) ? idx : 0xFFFFFFFFu;
            sb_idx = simd_min(match);
            break;
        }
        seen += sg_tot;
    }
    if (sb_idx >= total_sbs) {
        if (tid == 0u) qpel_out[tgid] = GpuQpelVote { 0, 0, 0u };
        return;
    }
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    uint x0 = sbx * 32u + ((tgid & 1u) * 16u);
    uint y0 = sby * 32u + (((tgid >> 1) & 1u) * 16u);
    if (x0 + 16u > u.width) x0 = sbx * 32u;
    if (y0 + 16u > u.height) y0 = sby * 32u;
    if (x0 + 16u > u.width || y0 + 16u > u.height) {
        if (tid == 0u) qpel_out[tgid] = GpuQpelVote { 0, 0, 0u };
        return;
    }

    device const short* cy = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* py = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u);

    threadgroup short tg_src[256];
    threadgroup int tg_h[23 * 16]; // (16+7)*16 = 368 ints
    uint diff0_lane = 0u;
    short mn_l = 255, mx_l = 0;
    for (uint i = tid; i < 256u; i += 32u) {
        uint r = i >> 4;
        uint c = i & 15u;
        uint idx = (y0 + r) * u.width + (x0 + c);
        short v = cy[idx];
        tg_src[i] = v;
        diff0_lane += uint(abs(int(v) - int(py[idx])));
        mn_l = min(mn_l, v);
        mx_l = max(mx_l, v);
    }
    uint diff0 = simd_sum(diff0_lane);
    int rng = int(simd_max(mx_l)) - int(simd_min(mn_l));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (rng < 14 || diff0 < 256u) {
        if (tid == 0u) qpel_out[tgid] = GpuQpelVote { 0, 0, 0u };
        return;
    }

    int bx = 0, by = 0;
    uint best_sad = diff0;
    const int dsteps[8] = { 128, 64, 32, 16, 8, 4, 2, 1 };
    const int dxs[4] = { 1, -1, 0, 0 };
    const int dys[4] = { 0, 0, 1, -1 };
    for (uint si = 0u; si < 8u; ++si) {
        int step = dsteps[si];
        for (uint iter = 0u; iter < 5u; ++iter) {
            bool imp = false;
            for (uint d = 0u; d < 4u; ++d) {
                int nx = bx + dxs[d] * step;
                int ny = by + dys[d] * step;
                if (abs(nx) > 320 || abs(ny) > 320) continue;
                int sx = int(x0) + nx;
                int sy = int(y0) + ny;
                if (sx < 0 || sy < 0 || uint(sx) + 16u > u.width || uint(sy) + 16u > u.height) continue;
                uint s_l = 0u;
                for (uint i = tid; i < 256u; i += 32u) {
                    uint r = i >> 4;
                    uint c = i & 15u;
                    s_l += uint(abs(int(tg_src[i]) - int(py[(uint(sy) + r) * u.width + (uint(sx) + c)])));
                }
                uint sad = simd_sum(s_l);
                if (sad < best_sad) {
                    best_sad = sad;
                    bx = nx; by = ny;
                    imp = true;
                }
            }
            if (!imp) break;
        }
    }

    int qx = bx * 4;
    int qy = by * 4;
    if ((u.enable_flags & EF_QPEL) != 0u && best_sad > 0u) {
        const int qsteps[2] = { 2, 1 };
        for (uint qi = 0u; qi < 2u; ++qi) {
            int qs = qsteps[qi];
            int cx = qx, cy_q = qy;
            for (int oy = -qs; oy <= qs; oy += qs) {
                for (int ox = -qs; ox <= qs; ox += qs) {
                    if (ox == 0 && oy == 0) continue;
                    int mvx = cx + ox;
                    int mvy = cy_q + oy;
                    int ix = int(x0) + (mvx >> 2);
                    int iy = int(y0) + (mvy >> 2);
                    uint fx = uint(mvx) & 3u;
                    uint fy = uint(mvy) & 3u;
                    uint sad_l = 0u;
                    if (fy == 0u) {
                        for (uint i = tid; i < 256u; i += 32u) {
                            int r = int(i >> 4), c = int(i & 15u);
                            int acc = 0;
                            for (int t = 0; t < 8; ++t) acc += QPEL_TAPS[fx][t] * sample_clamped(py, int(u.width), int(u.height), ix + c + t - 3, iy + r);
                            int p = clamp((acc + 32) >> 6, 0, 255);
                            sad_l += uint(abs(int(tg_src[i]) - p));
                        }
                    } else if (fx == 0u) {
                        for (uint i = tid; i < 256u; i += 32u) {
                            int r = int(i >> 4), c = int(i & 15u);
                            int acc = 0;
                            for (int t = 0; t < 8; ++t) acc += QPEL_TAPS[fy][t] * sample_clamped(py, int(u.width), int(u.height), ix + c, iy + r + t - 3);
                            int p = clamp((acc + 32) >> 6, 0, 255);
                            sad_l += uint(abs(int(tg_src[i]) - p));
                        }
                    } else {
                        for (uint i = tid; i < 368u; i += 32u) {
                            int r = int(i >> 4), c = int(i & 15u);
                            int acc = 0;
                            for (int t = 0; t < 8; ++t) acc += QPEL_TAPS[fx][t] * sample_clamped(py, int(u.width), int(u.height), ix + c + t - 3, iy + r - 3);
                            tg_h[i] = acc;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (uint i = tid; i < 256u; i += 32u) {
                            uint r = i >> 4, c = i & 15u;
                            int acc = 0;
                            for (uint t = 0u; t < 8u; ++t) acc += QPEL_TAPS[fy][t] * tg_h[(r + t) * 16u + c];
                            int p = clamp((acc + 2048) >> 12, 0, 255);
                            sad_l += uint(abs(int(tg_src[i]) - p));
                        }
                    }
                    uint sad = simd_sum(sad_l);
                    if (sad < best_sad) {
                        best_sad = sad;
                        qx = mvx; qy = mvy;
                    }
                }
            }
        }
    }

    if (tid == 0u) {
        if ((qx != 0 || qy != 0) && best_sad * 2u < diff0) {
            qpel_out[tgid] = GpuQpelVote { short(qx), short(qy), 1u };
        } else {
            qpel_out[tgid] = GpuQpelVote { 0, 0, 0u };
        }
    }
}

// ============================================================================================
// PASS 2A (CB 2 Inter): SB32 GlobalSkip/Solid/Init + Inter32
// ============================================================================================

kernel void k_enc_sb32_prescreen_and_init(
    device const uint* src_bgr_dpb [[buffer(0)]],
    device const short* cur_ycc [[buffer(1)]],
    device short* recon_dpb [[buffer(2)]],
    device uchar* ready [[buffer(3)]],
    device GpuSb32Dec* sb32_dec [[buffer(4)]],
    device uint* wl_sb32_inter [[buffer(5)]],
    device uint* wl_mb16_active [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant EncodeUniforms& u [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint total_sbs = u.sb_cols * u.sb_rows;
    if (tgid >= total_sbs) return;
    uint sby = tgid / u.sb_cols;
    uint sbx = tgid % u.sb_cols;
    uint bx0 = sbx * 4u;
    uint by0 = sby * 4u;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;

    GpuSb32Dec d = sb32_dec[tgid];
    if (d.kind == SB32_SKIP_ZERO) {
        if (u.blit_copied_prev0 == 0u) {
            tg_copy_rect_recon(recon_dpb, u.prev0_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 32u, u, tid);
        }
        tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 1u, tid);
        return;
    }
    if (d.kind == SB32_SKIP_GOLDEN) {
        tg_copy_rect_recon(recon_dpb, u.golden_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 32u, u, tid);
        tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 1u, tid);
        return;
    }

    // Check exact integer global_mvs against `src_bgr_dpb[ridx]`
    device const uint* cur_bgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
    for (uint gi = 0u; gi < u.num_gmvs; ++gi) {
        GpuGlobalMv g = u.gmvs[gi];
        if ((int(g.gx_q) & 3) == 0 && (int(g.gy_q) & 3) == 0) {
            device const uint* rbgr = src_bgr_ro(src_bgr_dpb, u.slot_src_idx[g.ridx], u);
            if (tg_rect_exact_match_bgr(cur_bgr, rbgr, u.width, u.height, x0, y0, 32u, 32u, int(g.gx_q) >> 2, int(g.gy_q) >> 2, tid)) {
                // Copy integer-shifted recon block (clamped, matches mc_block_qpel with fx=fy=0!)
                uint max_r = (y0 < u.height) ? min(32u, u.height - y0) : 0u;
                uint max_c = (x0 < u.width)  ? min(32u, u.width - x0)  : 0u;
                uint total = max_r * max_c;
                int ix = int(x0) + (int(g.gx_q) >> 2);
                int iy = int(y0) + (int(g.gy_q) >> 2);
                for (uint pl = 0u; pl < 3u; ++pl) {
                    device const short* sp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                    device short* dp = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                    for (uint i = tid; i < total; i += 32u) {
                        int r = int(i / max_c);
                        int c = int(i % max_c);
                        dp[(y0 + uint(r)) * u.width + (x0 + uint(c))] = short(sample_clamped(sp, int(u.width), int(u.height), ix + c, iy + r));
                    }
                }
                tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 1u, tid);
                if (tid == 0u) {
                    d.kind = SB32_GLOBAL_SKIP;
                    d.param = uchar(gi);
                    sb32_dec[tgid] = d;
                    atomic_fetch_add_explicit(&counters[CNT_EXACT_REF_BASE + uint(g.ridx)], 1u, memory_order_relaxed);
                }
                return;
            }
        }
    }

    // Check qpel global_mvs[0..6] on full 32x32 SBs
    bool full_32 = (x0 + 32u <= u.width) && (y0 + 32u <= u.height);
    if (u.num_gmvs > 0u && full_32) {
        threadgroup short tg_sy[1024];
        threadgroup short tg_ty[1024];
        threadgroup int   tg_h[39 * 32]; // 1248 ints -> total TG = 9,088 B
        tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 32u, tg_sy, tid);
        float thresh = u.lambda * 10.0f;
        uint max_g = min(u.num_gmvs, 6u);
        int best_gi = -1;
        float best_sse = 1e30f;

        for (uint gi = 0u; gi < max_g; ++gi) {
            GpuGlobalMv g = u.gmvs[gi];
            device const short* ry = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], 0u, u);
            float sse_y = tg_eval_mv_luma_sse(tg_sy, ry, u.width, u.height, x0, y0, 32u, int(g.gx_q), int(g.gy_q), tg_h, tid);
            if (sse_y > thresh) continue;

            // Check Co + Cg
            tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 32u, tg_ty, tid);
            device const short* rco = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], 1u, u);
            tg_mc_block_qpel(rco, u.width, u.height, x0, y0, 32u, int(g.gx_q), int(g.gy_q), 1u, tg_sy, tg_h, tid);
            float sse_co = tg_plane_sse(tg_ty, tg_sy, 1024u, tid) * W_CO;

            tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 32u, tg_ty, tid);
            device const short* rcg = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], 2u, u);
            tg_mc_block_qpel(rcg, u.width, u.height, x0, y0, 32u, int(g.gx_q), int(g.gy_q), 2u, tg_sy, tg_h, tid);
            float sse_cg = tg_plane_sse(tg_ty, tg_sy, 1024u, tid) * W_CG;

            // Restore tg_sy if another gi will run
            if (gi + 1u < max_g) {
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 32u, tg_sy, tid);
            }
            float sse = sse_y + sse_co + sse_cg;
            if (sse <= thresh && sse < best_sse) {
                best_sse = sse;
                best_gi = int(gi);
            }
        }
        if (best_gi >= 0) {
            GpuGlobalMv g = u.gmvs[uint(best_gi)];
            for (uint pl = 0u; pl < 3u; ++pl) {
                device const short* rp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                tg_mc_block_qpel(rp, u.width, u.height, x0, y0, 32u, int(g.gx_q), int(g.gy_q), pl, tg_ty, tg_h, tid);
                device short* dp = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                tg_write_block_plane(dp, u.width, u.height, x0, y0, 32u, tg_ty, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 1u, tid);
            if (tid == 0u) {
                d.kind = SB32_GLOBAL_SKIP;
                d.param = uchar(best_gi);
                sb32_dec[tgid] = d;
            }
            return;
        }
    }

    // Check Solid32 (solid_col & solid_sse cached from ingest!)
    if (d.solid_sse <= u.lambda * 3.0f) {
        tg_fill_solid_recon(recon_dpb, u.cur_recon_idx, x0, y0, 32u, d.solid_y, d.solid_co, d.solid_cg, u, tid);
        tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 1u, tid);
        if (tid == 0u) {
            d.kind = SB32_SOLID;
            sb32_dec[tgid] = d;
        }
        return;
    }

    // Undecided: clear ready[4x4], push to wl_sb32_inter (if full_32) else split directly to wl_mb16_active!
    tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 0u, tid);
    if (tid == 0u) {
        if (full_32) {
            uint pos = atomic_fetch_add_explicit(&counters[CNT_WL_SB32_INTER], 1u, memory_order_relaxed);
            wl_sb32_inter[pos] = tgid;
        } else {
            d.kind = SB32_SPLIT16;
            sb32_dec[tgid] = d;
            for (uint my = 0u; my < 2u; ++my) {
                uint by_m = sby * 4u + my * 2u;
                if (by_m >= u.bh) continue;
                for (uint mx = 0u; mx < 2u; ++mx) {
                    uint bx_m = sbx * 4u + mx * 2u;
                    if (bx_m >= u.bw) continue;
                    uint mi = (by_m >> 1) * u.mb_cols + (bx_m >> 1);
                    uint p = atomic_fetch_add_explicit(&counters[CNT_WL_MB16_ACTIVE], 1u, memory_order_relaxed);
                    wl_mb16_active[p] = mi;
                }
            }
        }
    }
}

kernel void k_enc_prep_sb32_inter(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint n = atomic_load_explicit(&counters[CNT_WL_SB32_INTER], memory_order_relaxed);
    set_indirect(indirect, IND_SB32_INTER, n);
}

// Parallel 32x32 Inter with residual & 4x16x16 split check (matches `codec.rs:4392-4595`)
kernel void k_enc_sb32_inter(
    device const short* cur_ycc [[buffer(0)]],
    device short* recon_dpb [[buffer(1)]],
    device uchar* ready [[buffer(2)]],
    device GpuSb32Dec* sb32_dec [[buffer(3)]],
    device const uint* wl_sb32_inter [[buffer(4)]],
    device uint* wl_sb32_split [[buffer(5)]],
    device short* coeff_pool [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant EncodeUniforms& u [[buffer(8)]],
    constant CostLut& lut [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint sb_idx = wl_sb32_inter[tgid];
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;
    bool has_globals = (u.num_gmvs > 0u);

    // Total TG memory: 4*2048 + 512 + 4096 + 4992 + 1024 = 18,816 B (< 32 KB!)
    threadgroup short tg_src[1024];
    threadgroup short tg_pred[1024];
    threadgroup short tg_res[1024];
    threadgroup short tg_q[1024];
    threadgroup short tg_small[256];
    threadgroup int   tg_raw[1024];
    threadgroup int   tg_tmp[1248];
    threadgroup uchar tg_mag[1024];

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 32u, tg_src, tid);
    uint mv_base, ridx;
    int mv_dx, mv_dy, vx, vy;
    tg_search_motion(tg_src, recon_dpb, x0, y0, 32u, u, lut, tg_tmp, mv_base, mv_dx, mv_dy, ridx, vx, vy, tid);

    // Compute full 3-plane no-resid SSE
    device const short* ry = recon_plane_ro(recon_dpb, u.slot_recon_idx[ridx], 0u, u);
    float sse_y_nr = tg_eval_mv_luma_sse(tg_src, ry, u.width, u.height, x0, y0, 32u, vx, vy, tg_tmp, tid);

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 32u, tg_src, tid);
    device const short* rco = recon_plane_ro(recon_dpb, u.slot_recon_idx[ridx], 1u, u);
    tg_mc_block_qpel(rco, u.width, u.height, x0, y0, 32u, vx, vy, 1u, tg_pred, tg_tmp, tid);
    float sse_co_nr = tg_plane_sse(tg_src, tg_pred, 1024u, tid) * W_CO;

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 32u, tg_src, tid);
    device const short* rcg = recon_plane_ro(recon_dpb, u.slot_recon_idx[ridx], 2u, u);
    tg_mc_block_qpel(rcg, u.width, u.height, x0, y0, 32u, vx, vy, 2u, tg_pred, tg_tmp, tid);
    float sse_cg_nr = tg_plane_sse(tg_src, tg_pred, 1024u, tid) * W_CG;

    float sse_nr = sse_y_nr + sse_co_nr + sse_cg_nr;
    float mv_bits = sym_cost(lut, CTX_SB32_MODE, 5u) + cost_mv_spec_lut(lut, mv_base, mv_dx, mv_dy, has_globals);
    float best_cost32 = sse_nr + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u));
    bool best_has_resid = false;
    ResidResult best_rr;
    best_rr.tx_y = 0u; best_rr.split_4x4 = 0u; best_rr.chroma_mode = 0u; best_rr._pad = 0u;
    best_rr.off_y[0] = -1; best_rr.off_y[1] = -1; best_rr.off_y[2] = -1; best_rr.off_y[3] = -1;
    best_rr.off_co = -1; best_rr.off_cg = -1; best_rr.sse = sse_nr; best_rr.bits = 0.0f;

    float max_resid_sse = 3.5f * u.q_px * u.q_px * 1024.0f + 40000.0f;
    if (sse_nr > u.lambda * 4.0f && sse_nr < max_resid_sse) {
        ResidResult rr = tg_encode_resid_32_plane_by_plane(
            cur_ycc, recon_dpb, cur_ycc, cur_ycc, cur_ycc,
            x0, y0, false, ridx, vx, vy, true, u, lut, counters, coeff_pool,
            tg_src, tg_pred, tg_res, tg_q, tg_small, tg_raw, tg_tmp, tg_mag, tid
        );
        float cost_r = rr.sse + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits);
        if (cost_r < best_cost32) {
            best_cost32 = cost_r;
            best_has_resid = true;
            best_rr = rr;
        }
    }

    bool accept_32 = false;
    if ((!best_has_resid && sse_nr <= u.lambda * 12.0f) || best_cost32 <= u.lambda * 16.0f) {
        accept_32 = true;
    } else if (best_cost32 < 0.65f * u.q_px * u.q_px * 1024.0f) {
        // 4x16x16 split-cost check reusing slices of the existing 1024-short TG arrays!
        threadgroup short* sy16   = tg_src;
        threadgroup short* sco16  = tg_src + 256;
        threadgroup short* scg16  = tg_src + 512;
        threadgroup short* py16   = tg_pred;
        threadgroup short* pco16  = tg_pred + 256;
        threadgroup short* pcg16  = tg_pred + 512;
        threadgroup short* oy16   = tg_res;
        threadgroup short* oco16  = tg_res + 256;
        threadgroup short* ocg16  = tg_res + 512;
        threadgroup short* res16  = tg_res + 768;
        threadgroup short* q16    = tg_q;
        threadgroup short* rec16  = tg_q + 256;
        threadgroup short* bq16   = tg_q + 512;

        float split_cost = u.lambda * sym_cost(lut, CTX_SB32_MODE, 3u);
        float mv16_b = sym_cost(lut, CTX_MB16_MODE, 1u) + cost_mv_spec_lut(lut, mv_base, mv_dx, mv_dy, has_globals);
        for (uint my = 0u; my < 2u && split_cost <= best_cost32 * 1.02f; ++my) {
            for (uint mx = 0u; mx < 2u && split_cost <= best_cost32 * 1.02f; ++mx) {
                uint qx0 = x0 + mx * 16u;
                uint qy0 = y0 + my * 16u;
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, qx0, qy0, 16u, sy16, tid);
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, qx0, qy0, 16u, sco16, tid);
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, qx0, qy0, 16u, scg16, tid);

                short3 sc; float ssse;
                tg_mean_color_rect(cur_ycc, qx0, qy0, 16u, 16u, u, sc, ssse, tid);
                float qbest = ssse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 3u) + cost_solid_color_lut(lut, sc.x, sc.y, sc.z));

                // SkipZero 16x16
                tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, qx0, qy0, 16u, py16, tid);
                tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, qx0, qy0, 16u, pco16, tid);
                tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, qx0, qy0, 16u, pcg16, tid);
                float sse0 = tg_plane_sse(sy16, py16, 256u, tid)
                           + tg_plane_sse(sco16, pco16, 256u, tid) * W_CO
                           + tg_plane_sse(scg16, pcg16, 256u, tid) * W_CG;
                qbest = min(qbest, sse0 + u.lambda * sym_cost(lut, CTX_MB16_MODE, 0u));

                // Inter 16x16 with same MV
                tg_mc_block_qpel(ry,  u.width, u.height, qx0, qy0, 16u, vx, vy, 0u, py16,  tg_tmp, tid);
                tg_mc_block_qpel(rco, u.width, u.height, qx0, qy0, 16u, vx, vy, 1u, pco16, tg_tmp, tid);
                tg_mc_block_qpel(rcg, u.width, u.height, qx0, qy0, 16u, vx, vy, 2u, pcg16, tg_tmp, tid);
                float qsse_nr = tg_plane_sse(sy16, py16, 256u, tid)
                              + tg_plane_sse(sco16, pco16, 256u, tid) * W_CO
                              + tg_plane_sse(scg16, pcg16, 256u, tid) * W_CG;
                qbest = min(qbest, qsse_nr + u.lambda * (mv16_b + sym_cost(lut, CTX_HAS_RESID, 0u)));
                if (qsse_nr > u.lambda * 2.5f) {
                    ResidResult qr = tg_encode_resid_16(
                        sy16, sco16, scg16, py16, pco16, pcg16, false, false, u, lut, counters, coeff_pool,
                        oy16, oco16, ocg16, res16, q16, rec16, bq16, tg_small, tg_raw, tg_tmp, tg_mag, tid
                    );
                    qbest = min(qbest, qr.sse + u.lambda * (mv16_b + sym_cost(lut, CTX_HAS_RESID, 1u) + qr.bits));
                }
                if (qbest > u.lambda * 28.0f) {
                    for (uint i = tid; i < 256u; i += 32u) {
                        py16[i] = sc.x; pco16[i] = sc.y; pcg16[i] = sc.z;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    ResidResult ir = tg_encode_resid_16(
                        sy16, sco16, scg16, py16, pco16, pcg16, true, false, u, lut, counters, coeff_pool,
                        oy16, oco16, ocg16, res16, q16, rec16, bq16, tg_small, tg_raw, tg_tmp, tg_mag, tid
                    );
                    qbest = min(qbest, ir.sse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 2u) + 2.5f + ir.bits));
                }
                split_cost += qbest;
            }
        }
        accept_32 = (best_cost32 <= split_cost * 1.02f);
    }

    if (accept_32) {
        tg_reconstruct_32_to_recon(
            recon_dpb, cur_ycc, cur_ycc, cur_ycc, coeff_pool,
            x0, y0, false, ridx, vx, vy, best_has_resid, best_rr, u,
            tg_pred, tg_res, tg_small, tg_raw, tg_tmp, tid
        );
        tg_mark_ready_rect(ready, sbx * 4u, sby * 4u, 4u, u.bw, u.bh, 1u, tid);
        if (tid == 0u) {
            GpuSb32Dec d = sb32_dec[sb_idx];
            d.kind = SB32_INTER;
            d.param = uchar(mv_base);
            d.has_resid = best_has_resid ? 1u : 0u;
            d.tx_y = best_rr.tx_y;
            d.chroma_mode = best_rr.chroma_mode;
            d.mv_dx_q = short(mv_dx);
            d.mv_dy_q = short(mv_dy);
            d.off_y = best_rr.off_y[0];
            d.off_co = best_rr.off_co;
            d.off_cg = best_rr.off_cg;
            sb32_dec[sb_idx] = d;
        }
    } else {
        if (tid == 0u) {
            GpuSb32Dec d = sb32_dec[sb_idx];
            d.kind = SB32_SPLIT16;
            sb32_dec[sb_idx] = d;
            uint pos = atomic_fetch_add_explicit(&counters[CNT_WL_SB32_SPLIT], 1u, memory_order_relaxed);
            wl_sb32_split[pos] = sb_idx;
            if (sse_nr > 1.5f * u.q_px * u.q_px * 1024.0f + 30000.0f) {
                atomic_fetch_add_explicit(&counters[CNT_INTER32_POOR], 1u, memory_order_relaxed);
            }
        }
    }
}

// ============================================================================================
// KEY-FRAME O(1) PIN-DROP CYCLE-FREE PARALLEL IBC (CB 1 Key)
// ============================================================================================

kernel void k_enc_key_ibc_hash(
    device const short* cur_ycc [[buffer(0)]],
    device const GpuSb32Dec* sb32_dec [[buffer(1)]],
    device atomic_uint* ibc_exact_ht [[buffer(2)]],
    device atomic_uint* ibc_coarse_ht [[buffer(3)]],
    constant EncodeUniforms& u [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint sx = gid.x;
    uint sy = gid.y * u.ibc_y_stride;
    if (sx + 8u > u.width || sy + 8u > u.height) return;
    // Skip patches starting inside Solid32 SBs (all-flat!)
    uint sb_idx = (sy >> 5) * u.sb_cols + (sx >> 5);
    if (sb32_dec[sb_idx].kind == SB32_SOLID) return;

    device const short* py = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* pco = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* pcg = ycc_plane_ro(cur_ycc, 2u, u);
    if (!has_contrast_ycc_8x8(py, pco, pcg, u.width, sx, sy, 20)) return;

    uint packed_pos = (sy << 14) | sx;
    ulong eh = hash_patch_ycc_exact(py, pco, pcg, u.width, sx, sy);
    atomic_fetch_min_explicit(&ibc_exact_ht[uint(eh) & IBC_HT_MASK], packed_pos, memory_order_relaxed);
    ulong ch = hash_patch_ycc_coarse(py, pco, pcg, u.width, sx, sy);
    atomic_fetch_min_explicit(&ibc_coarse_ht[uint(ch) & IBC_HT_MASK], packed_pos, memory_order_relaxed);
}

inline void pin_ibc_source_blocks(
    device atomic_uint* ibc_pinned,
    uint sx,
    uint sy,
    uint bw
) {
    uint bx0 = sx >> 3;
    uint by0 = sy >> 3;
    uint bx1 = (sx + 7u) >> 3;
    uint by1 = (sy + 7u) >> 3;
    uint b0 = by0 * bw + bx0;
    uint b1 = by0 * bw + bx1;
    uint b2 = by1 * bw + bx0;
    uint b3 = by1 * bw + bx1;
    atomic_fetch_or_explicit(&ibc_pinned[b0 >> 5], 1u << (b0 & 31u), memory_order_relaxed);
    atomic_fetch_or_explicit(&ibc_pinned[b1 >> 5], 1u << (b1 & 31u), memory_order_relaxed);
    atomic_fetch_or_explicit(&ibc_pinned[b2 >> 5], 1u << (b2 & 31u), memory_order_relaxed);
    atomic_fetch_or_explicit(&ibc_pinned[b3 >> 5], 1u << (b3 & 31u), memory_order_relaxed);
}

inline bool is_ibc_pinned(device const atomic_uint* ibc_pinned, uint bi) {
    return ((atomic_load_explicit(&ibc_pinned[bi >> 5], memory_order_relaxed) >> (bi & 31u)) & 1u) != 0u;
}

inline uint ibc_mv_hash(int dx, int dy) {
    uint k = (uint(ushort(dx)) << 16) | uint(ushort(dy));
    return ((k ^ (k >> 16)) * 0x45d9f3bu) & IBC_FREQ_MASK;
}

kernel void k_enc_key_ibc_query_pin(
    device const short* cur_ycc [[buffer(0)]],
    device const GpuSb32Dec* sb32_dec [[buffer(1)]],
    device const atomic_uint* ibc_exact_ht [[buffer(2)]],
    device const atomic_uint* ibc_coarse_ht [[buffer(3)]],
    device uint* ibc_cand_mv [[buffer(4)]],
    device atomic_uint* ibc_pinned [[buffer(5)]],
    constant EncodeUniforms& u [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint bx = gid.x;
    uint by = gid.y;
    if (bx >= u.bw || by >= u.bh) return;
    uint bi = by * u.bw + bx;
    ibc_cand_mv[bi] = 0u;
    uint x0 = bx * 8u;
    uint y0 = by * 8u;
    if (x0 + 8u > u.width || y0 + 8u > u.height) return;
    uint sb_idx = (by >> 2) * u.sb_cols + (bx >> 2);
    if (sb32_dec[sb_idx].kind == SB32_SOLID) return;

    device const short* py = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* pco = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* pcg = ycc_plane_ro(cur_ycc, 2u, u);
    if (!has_contrast_ycc_8x8(py, pco, pcg, u.width, x0, y0, 20)) return;

    float max_near_sse = 18.0f * u.q_px * u.q_px;
    bool found = false;
    uint best_sx = 0u, best_sy = 0u;
    float best_sse = max_near_sse + 1.0f;

    // Candidate list: exact hash, coarse hash, + 8 local repeating strides
    uint cand_sx[10];
    uint cand_sy[10];
    uint nc = 0u;

    ulong eh = hash_patch_ycc_exact(py, pco, pcg, u.width, x0, y0);
    uint ev = atomic_load_explicit(&ibc_exact_ht[uint(eh) & IBC_HT_MASK], memory_order_relaxed);
    if (ev != 0xFFFFFFFFu) {
        cand_sx[nc] = ev & 0x3FFFu;
        cand_sy[nc] = (ev >> 14) & 0x3FFFu;
        nc += 1u;
    }
    ulong ch = hash_patch_ycc_coarse(py, pco, pcg, u.width, x0, y0);
    uint cv = atomic_load_explicit(&ibc_coarse_ht[uint(ch) & IBC_HT_MASK], memory_order_relaxed);
    if (cv != 0xFFFFFFFFu) {
        cand_sx[nc] = cv & 0x3FFFu;
        cand_sy[nc] = (cv >> 14) & 0x3FFFu;
        nc += 1u;
    }
    const int ldx[8] = { -8, -16, -24, -32, 0, 0, 0, 0 };
    const int ldy[8] = { 0, 0, 0, 0, -8, -16, -24, -32 };
    for (uint li = 0u; li < 8u; ++li) {
        int sx = int(x0) + ldx[li];
        int sy = int(y0) + ldy[li];
        if (sx >= 0 && sy >= 0) {
            cand_sx[nc] = uint(sx);
            cand_sy[nc] = uint(sy);
            nc += 1u;
        }
    }

    for (uint ci = 0u; ci < nc; ++ci) {
        uint sx = cand_sx[ci];
        uint sy = cand_sy[ci];
        if (sx + 8u > u.width || sy + 8u > u.height) continue;
        // Strict earlier order + non-overlapping with [x0..x0+8, y0..y0+8]
        if (sy > y0 || (sy == y0 && sx >= x0)) continue;
        if (sx + 8u > x0 && sx < x0 + 8u && sy + 8u > y0 && sy < y0 + 8u) continue;
        int dx = int(sx) - int(x0);
        int dy = int(sy) - int(y0);
        if (abs(dx) > 16383 || abs(dy) > 16383) continue;
        float sse = patch_sse_ycc_8x8(py, pco, pcg, u.width, x0, y0, py, pco, pcg, u.width, sx, sy);
        if (sse <= max_near_sse && (!found || sse < best_sse)) {
            found = true;
            best_sse = sse;
            best_sx = sx;
            best_sy = sy;
            if (sse == 0.0f) break;
        }
    }

    if (found) {
        int dx = int(best_sx) - int(x0);
        int dy = int(best_sy) - int(y0);
        ibc_cand_mv[bi] = (uint(ushort(short(dx))) << 16) | uint(ushort(short(dy)));
        pin_ibc_source_blocks(ibc_pinned, best_sx, best_sy, u.bw);
    }
}

kernel void k_enc_key_ibc_drop(
    device uint* ibc_cand_mv [[buffer(0)]],
    device const atomic_uint* ibc_pinned [[buffer(1)]],
    device atomic_uint* ibc_mv_freq [[buffer(2)]],
    constant EncodeUniforms& u [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint nblocks = u.bw * u.bh;
    if (gid >= nblocks) return;
    uint mv = ibc_cand_mv[gid];
    if (mv == 0u) return;
    if (is_ibc_pinned(ibc_pinned, gid)) {
        ibc_cand_mv[gid] = 0u;
    } else {
        int dx = int(short(mv >> 16));
        int dy = int(short(mv & 0xFFFFu));
        atomic_fetch_add_explicit(&ibc_mv_freq[ibc_mv_hash(dx, dy)], 1u, memory_order_relaxed);
    }
}

// ============================================================================================
// PASS 1 (Dynamic Coarse Layer) + SB32 Coarse Intra
// ============================================================================================

kernel void k_enc_prep_coarse_and_intra32(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    constant EncodeUniforms& u [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint split_n = atomic_load_explicit(&counters[CNT_WL_SB32_SPLIT], memory_order_relaxed);
    uint poor = atomic_load_explicit(&counters[CNT_INTER32_POOR], memory_order_relaxed);
    uint has_c = (u.is_key != 0u || poor >= u.poor_thresh) ? 1u : 0u;
    atomic_store_explicit(&counters[CNT_HAS_COARSE], has_c, memory_order_relaxed);

    if (has_c != 0u) {
        set_indirect(indirect, IND_MARK_COARSE, (u.is_key != 0u) ? 0u : ((split_n + 63u) / 64u));
        set_indirect(indirect, IND_ENCODE_COARSE, u.c_cols * u.c_rows);
        set_indirect(indirect, IND_SB32_INTRA, split_n);
        set_indirect(indirect, IND_EXPAND_MB16, 0u);
    } else {
        set_indirect(indirect, IND_MARK_COARSE, 0u);
        set_indirect(indirect, IND_ENCODE_COARSE, 0u);
        set_indirect(indirect, IND_SB32_INTRA, 0u);
        set_indirect(indirect, IND_EXPAND_MB16, (split_n + 63u) / 64u);
    }
}

kernel void k_enc_clear_coarse(
    device short* coarse_y [[buffer(0)]],
    device short* coarse_co [[buffer(1)]],
    device short* coarse_cg [[buffer(2)]],
    device uchar* coarse_needed [[buffer(3)]],
    constant EncodeUniforms& u [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = u.bw * u.bh;
    if (gid < total) {
        coarse_y[gid] = 128;
        coarse_co[gid] = 0;
        coarse_cg[gid] = 0;
    }
    uint ct = u.c_cols * u.c_rows;
    if (gid < ct) {
        coarse_needed[gid] = (u.is_key != 0u) ? 1u : 0u;
    }
}

kernel void k_enc_mark_coarse_tiles(
    device const uint* wl_sb32_split [[buffer(0)]],
    device uchar* coarse_needed [[buffer(1)]],
    device atomic_uint* counters [[buffer(2)]],
    constant EncodeUniforms& u [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint split_n = atomic_load_explicit(&counters[CNT_WL_SB32_SPLIT], memory_order_relaxed);
    if (gid >= split_n) return;
    uint sb_idx = wl_sb32_split[gid];
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    uint tx0 = (sbx / 2u > 0u) ? (sbx / 2u - 1u) : 0u;
    uint tx1 = min(sbx / 2u + 1u, u.c_cols - 1u);
    uint ty0 = (sby / 2u > 0u) ? (sby / 2u - 1u) : 0u;
    uint ty1 = min(sby / 2u + 1u, u.c_rows - 1u);
    for (uint ty = ty0; ty <= ty1; ++ty) {
        for (uint tx = tx0; tx <= tx1; ++tx) {
            coarse_needed[ty * u.c_cols + tx] = 1u;
        }
    }
}

// Encode AND bit-exactly reconstruct each active 64x64 coarse tile (8x8 DCT) in ONE pass!
kernel void k_enc_encode_coarse(
    device const short* cur_ycc [[buffer(0)]],
    device const uchar* coarse_needed [[buffer(1)]],
    device GpuCoarseDec* coarse_dec [[buffer(2)]],
    device short* coarse_y [[buffer(3)]],
    device short* coarse_co [[buffer(4)]],
    device short* coarse_cg [[buffer(5)]],
    device short* coeff_pool [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant EncodeUniforms& u [[buffer(8)]],
    constant CostLut& lut [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint total_tiles = u.c_cols * u.c_rows;
    if (tgid >= total_tiles) return;
    if (coarse_needed[tgid] == 0u) {
        if (tid == 0u) coarse_dec[tgid] = GpuCoarseDec { 0u, -1, -1, -1 };
        return;
    }
    uint ty = tgid / u.c_cols;
    uint tx = tgid % u.c_cols;

    threadgroup short tg_by[64];
    threadgroup short tg_bco[64];
    threadgroup short tg_bcg[64];
    threadgroup short tg_q[64];
    threadgroup short tg_rec[64];
    threadgroup int   tg_raw[64];
    threadgroup int   tg_tmp[64];
    threadgroup uchar tg_mag[64];

    // Compute exact 8x8 block means for the 64 blocks in this 64x64 tile (2 blocks per thread!)
    device const short* py  = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* pco = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* pcg = ycc_plane_ro(cur_ycc, 2u, u);
    for (uint i = tid; i < 64u; i += 32u) {
        uint r = i >> 3;
        uint c = i & 7u;
        uint cy = min(ty * 8u + r, u.bh - 1u);
        uint cx = min(tx * 8u + c, u.bw - 1u);
        uint x0 = cx * 8u;
        uint y0 = cy * 8u;
        uint x1 = min(x0 + 8u, u.width);
        uint y1 = min(y0 + 8u, u.height);
        int sy = 0, sco = 0, scg = 0, cnt = 0;
        for (uint yy = y0; yy < y1; ++yy) {
            uint row = yy * u.width;
            for (uint xx = x0; xx < x1; ++xx) {
                uint idx = row + xx;
                sy += int(py[idx]);
                sco += int(pco[idx]);
                scg += int(pcg[idx]);
                cnt += 1;
            }
        }
        tg_by[i]  = short(clamp((sy + cnt / 2) / cnt, 0, 255) - 128);
        tg_bco[i] = short(clamp(div_round_i32(sco, cnt), -255, 255));
        tg_bcg[i] = short(clamp(div_round_i32(scg, cnt), -255, 255));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int q_c = max(u.qstep, 4);
    int q_cc = max(u.chroma_qstep, 4);
    int off_y = -1, off_co = -1, off_cg = -1;
    float dummy_bits = 0.0f;

    // Y
    bool nz_y = tg_quantize_rdoq_cg(
        tg_by, 8u, TX_DCT_DCT, q_c, false, u.lambda, lut,
        tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, dummy_bits, tid
    );
    if (nz_y) {
        if (tid == 0u) off_y = bump_alloc_coeffs(counters, 64u, u);
        off_y = simd_broadcast_first(off_y);
        if (off_y >= 0) {
            for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off_y) + i] = tg_q[i];
        }
    }
    for (uint i = tid; i < 64u; i += 32u) {
        uint r = i >> 3, c = i & 7u;
        if (ty * 8u + r < u.bh && tx * 8u + c < u.bw) {
            coarse_y[(ty * 8u + r) * u.bw + (tx * 8u + c)] = short(clamp(128 + int(tg_rec[i]), 0, 255));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Co
    bool nz_co = tg_quantize_rdoq_cg(
        tg_bco, 8u, TX_DCT_DCT, q_cc, true, u.lambda / W_CO, lut,
        tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, dummy_bits, tid
    );
    if (nz_co) {
        if (tid == 0u) off_co = bump_alloc_coeffs(counters, 64u, u);
        off_co = simd_broadcast_first(off_co);
        if (off_co >= 0) {
            for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off_co) + i] = tg_q[i];
        }
    }
    for (uint i = tid; i < 64u; i += 32u) {
        uint r = i >> 3, c = i & 7u;
        if (ty * 8u + r < u.bh && tx * 8u + c < u.bw) {
            coarse_co[(ty * 8u + r) * u.bw + (tx * 8u + c)] = short(clamp(int(tg_rec[i]), -255, 255));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Cg
    bool nz_cg = tg_quantize_rdoq_cg(
        tg_bcg, 8u, TX_DCT_DCT, q_cc, true, u.lambda / W_CG, lut,
        tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, dummy_bits, tid
    );
    if (nz_cg) {
        if (tid == 0u) off_cg = bump_alloc_coeffs(counters, 64u, u);
        off_cg = simd_broadcast_first(off_cg);
        if (off_cg >= 0) {
            for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off_cg) + i] = tg_q[i];
        }
    }
    for (uint i = tid; i < 64u; i += 32u) {
        uint r = i >> 3, c = i & 7u;
        if (ty * 8u + r < u.bh && tx * 8u + c < u.bw) {
            coarse_cg[(ty * 8u + r) * u.bw + (tx * 8u + c)] = short(clamp(int(tg_rec[i]), -255, 255));
        }
    }

    if (tid == 0u) {
        coarse_dec[tgid] = GpuCoarseDec { 1u, off_y, off_co, off_cg };
    }
}

// Parallel 32x32 Coarse Intra (`Sb32Decision::Intra`) when `has_coarse == 1`
kernel void k_enc_sb32_intra(
    device const short* cur_ycc [[buffer(0)]],
    device const uint* src_bgr_dpb [[buffer(1)]],
    device short* recon_dpb [[buffer(2)]],
    device const short* coarse_y [[buffer(3)]],
    device const short* coarse_co [[buffer(4)]],
    device const short* coarse_cg [[buffer(5)]],
    device uchar* ready [[buffer(6)]],
    device GpuSb32Dec* sb32_dec [[buffer(7)]],
    device const uint* wl_sb32_split [[buffer(8)]],
    device uint* wl_mb16_active [[buffer(9)]],
    device const uint* ibc_cand_mv [[buffer(10)]],
    device short* coeff_pool [[buffer(11)]],
    device atomic_uint* counters [[buffer(12)]],
    constant EncodeUniforms& u [[buffer(13)]],
    constant CostLut& lut [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint sb_idx = wl_sb32_split[tgid];
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;

    bool eligible = (x0 + 32u <= u.width) && (y0 + 32u <= u.height);
    if (eligible && u.is_key != 0u && (u.enable_flags & EF_IBC) != 0u) {
        // Keep SBs containing any surviving key IBC candidate in Split16/Split8!
        uint any_ibc = 0u;
        if (tid < 16u) {
            uint dy = tid >> 2, dx = tid & 3u;
            uint bi = (sby * 4u + dy) * u.bw + (sbx * 4u + dx);
            if (ibc_cand_mv[bi] != 0u) any_ibc = 1u;
        }
        if (simd_any(any_ibc != 0u)) eligible = false;
    }
    if (eligible && u.is_key == 0u) {
        device const uint* cur_bgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
        device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
        device const uint* gold_bgr  = src_bgr_ro(src_bgr_dpb, u.golden_src_idx, u);
        bool chk_g = (u.has_golden != 0u) && ((u.enable_flags & EF_GOLDEN) != 0u);
        for (uint q = 0u; q < 4u && eligible; ++q) {
            uint qx0 = x0 + (q & 1u) * 16u;
            uint qy0 = y0 + (q >> 1) * 16u;
            if (tg_rect_exact_match_bgr(cur_bgr, prev0_bgr, u.width, u.height, qx0, qy0, 16u, 16u, 0, 0, tid)) {
                eligible = false;
            } else if (chk_g && tg_rect_exact_match_bgr(cur_bgr, gold_bgr, u.width, u.height, qx0, qy0, 16u, 16u, 0, 0, tid)) {
                eligible = false;
            }
        }
    }

    if (!eligible) {
        if (tid == 0u) {
            for (uint my = 0u; my < 2u; ++my) {
                uint by_m = sby * 4u + my * 2u;
                if (by_m >= u.bh) continue;
                for (uint mx = 0u; mx < 2u; ++mx) {
                    uint bx_m = sbx * 4u + mx * 2u;
                    if (bx_m >= u.bw) continue;
                    uint mi = (by_m >> 1) * u.mb_cols + (bx_m >> 1);
                    uint p = atomic_fetch_add_explicit(&counters[CNT_WL_MB16_ACTIVE], 1u, memory_order_relaxed);
                    wl_mb16_active[p] = mi;
                }
            }
        }
        return;
    }

    threadgroup short tg_src[1024];
    threadgroup short tg_pred[1024];
    threadgroup short tg_res[1024];
    threadgroup short tg_q[1024];
    threadgroup short tg_small[256];
    threadgroup int   tg_raw[1024];
    threadgroup int   tg_tmp[1248];
    threadgroup uchar tg_mag[1024];

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 32u, tg_src, tid);
    uint best_m = INTRA_COARSE_SMOOTH;
    uint best_sad = 0xFFFFFFFFu;
    for (uint m = 0u; m < 6u; ++m) {
        tg_predict_coarse_block(coarse_y, u.bw, u.bh, 0u, x0, y0, 32u, m, tg_pred, tid);
        uint sad = tg_plane_sad(tg_src, tg_pred, 1024u, tid);
        if (sad < best_sad) { best_sad = sad; best_m = m; }
    }
    uint cands[2];
    if (best_m == INTRA_COARSE_FLAT || best_m == INTRA_COARSE_SMOOTH) {
        cands[0] = INTRA_COARSE_FLAT; cands[1] = INTRA_COARSE_SMOOTH;
    } else {
        cands[0] = INTRA_COARSE_SMOOTH; cands[1] = best_m;
    }

    uint win_mode = cands[0];
    float best_cost32 = 1e30f;
    ResidResult best_rr;
    best_rr.tx_y = 0u; best_rr.split_4x4 = 0u; best_rr.chroma_mode = 0u; best_rr._pad = 0u;
    best_rr.off_y[0] = -1; best_rr.off_y[1] = -1; best_rr.off_y[2] = -1; best_rr.off_y[3] = -1;
    best_rr.off_co = -1; best_rr.off_cg = -1; best_rr.sse = 0.0f; best_rr.bits = 0.0f;

    for (uint ci = 0u; ci < 2u; ++ci) {
        uint mode = cands[ci];
        ResidResult rr = tg_encode_resid_32_plane_by_plane(
            cur_ycc, recon_dpb, coarse_y, coarse_co, coarse_cg,
            x0, y0, true, mode, 0, 0, true, u, lut, counters, coeff_pool,
            tg_src, tg_pred, tg_res, tg_q, tg_small, tg_raw, tg_tmp, tg_mag, tid
        );
        float bits = sym_cost(lut, CTX_SB32_MODE, 6u) + sym_cost(lut, CTX_INTRA_EVEN, mode) + rr.bits;
        float cost = rr.sse + u.lambda * bits;
        if (cost < best_cost32) {
            best_cost32 = cost;
            win_mode = mode;
            best_rr = rr;
        }
    }

    bool accept_32 = false;
    if (best_cost32 <= u.lambda * 16.0f) {
        accept_32 = true;
    } else if (best_cost32 < 0.65f * u.q_px * u.q_px * 1024.0f) {
        threadgroup short* sy16  = tg_src;
        threadgroup short* sco16 = tg_src + 256;
        threadgroup short* scg16 = tg_src + 512;
        threadgroup short* py16  = tg_pred;
        threadgroup short* pco16 = tg_pred + 256;
        threadgroup short* pcg16 = tg_pred + 512;
        threadgroup short* oy16  = tg_res;
        threadgroup short* oco16 = tg_res + 256;
        threadgroup short* ocg16 = tg_res + 512;
        threadgroup short* res16 = tg_res + 768;
        threadgroup short* q16   = tg_q;
        threadgroup short* rec16 = tg_q + 256;
        threadgroup short* bq16  = tg_q + 512;

        float split_cost = u.lambda * sym_cost(lut, CTX_SB32_MODE, 3u);
        for (uint my = 0u; my < 2u && split_cost <= best_cost32 * 1.02f; ++my) {
            for (uint mx = 0u; mx < 2u && split_cost <= best_cost32 * 1.02f; ++mx) {
                uint qx0 = x0 + mx * 16u;
                uint qy0 = y0 + my * 16u;
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, qx0, qy0, 16u, sy16, tid);
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, qx0, qy0, 16u, sco16, tid);
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, qx0, qy0, 16u, scg16, tid);

                short3 sc; float ssse;
                tg_mean_color_rect(cur_ycc, qx0, qy0, 16u, 16u, u, sc, ssse, tid);
                float qbest = ssse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 3u) + cost_solid_color_lut(lut, sc.x, sc.y, sc.z));
                if (u.is_key == 0u) {
                    tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, qx0, qy0, 16u, py16, tid);
                    tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, qx0, qy0, 16u, pco16, tid);
                    tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, qx0, qy0, 16u, pcg16, tid);
                    float sse0 = tg_plane_sse(sy16, py16, 256u, tid)
                               + tg_plane_sse(sco16, pco16, 256u, tid) * W_CO
                               + tg_plane_sse(scg16, pcg16, 256u, tid) * W_CG;
                    qbest = min(qbest, sse0 + u.lambda * sym_cost(lut, CTX_MB16_MODE, 0u));
                }
                tg_predict_coarse_block(coarse_y,  u.bw, u.bh, 0u, qx0, qy0, 16u, INTRA_COARSE_SMOOTH, py16,  tid);
                tg_predict_coarse_block(coarse_co, u.bw, u.bh, 1u, qx0, qy0, 16u, INTRA_COARSE_SMOOTH, pco16, tid);
                tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, qx0, qy0, 16u, INTRA_COARSE_SMOOTH, pcg16, tid);
                ResidResult ir = tg_encode_resid_16(
                    sy16, sco16, scg16, py16, pco16, pcg16, true, false, u, lut, counters, coeff_pool,
                    oy16, oco16, ocg16, res16, q16, rec16, bq16, tg_small, tg_raw, tg_tmp, tg_mag, tid
                );
                qbest = min(qbest, ir.sse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 2u) + 2.0f + ir.bits));
                split_cost += qbest;
            }
        }
        accept_32 = (best_cost32 <= split_cost * 1.02f);
    }

    if (accept_32) {
        tg_reconstruct_32_to_recon(
            recon_dpb, coarse_y, coarse_co, coarse_cg, coeff_pool,
            x0, y0, true, win_mode, 0, 0, true, best_rr, u,
            tg_pred, tg_res, tg_small, tg_raw, tg_tmp, tid
        );
        tg_mark_ready_rect(ready, sbx * 4u, sby * 4u, 4u, u.bw, u.bh, 1u, tid);
        if (tid == 0u) {
            GpuSb32Dec d = sb32_dec[sb_idx];
            d.kind = SB32_INTRA;
            d.param = uchar(win_mode);
            d.has_resid = 1u;
            d.tx_y = best_rr.tx_y;
            d.chroma_mode = best_rr.chroma_mode;
            d.off_y = best_rr.off_y[0];
            d.off_co = best_rr.off_co;
            d.off_cg = best_rr.off_cg;
            sb32_dec[sb_idx] = d;
        }
    } else {
        if (tid == 0u) {
            for (uint my = 0u; my < 2u; ++my) {
                uint by_m = sby * 4u + my * 2u;
                if (by_m >= u.bh) continue;
                for (uint mx = 0u; mx < 2u; ++mx) {
                    uint bx_m = sbx * 4u + mx * 2u;
                    if (bx_m >= u.bw) continue;
                    uint mi = (by_m >> 1) * u.mb_cols + (bx_m >> 1);
                    uint p = atomic_fetch_add_explicit(&counters[CNT_WL_MB16_ACTIVE], 1u, memory_order_relaxed);
                    wl_mb16_active[p] = mi;
                }
            }
        }
    }
}

kernel void k_enc_expand_sb32_to_mb16(
    device const uint* wl_sb32_split [[buffer(0)]],
    device uint* wl_mb16_active [[buffer(1)]],
    device atomic_uint* counters [[buffer(2)]],
    constant EncodeUniforms& u [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint split_n = atomic_load_explicit(&counters[CNT_WL_SB32_SPLIT], memory_order_relaxed);
    if (gid >= split_n) return;
    uint sb_idx = wl_sb32_split[gid];
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    for (uint my = 0u; my < 2u; ++my) {
        uint by_m = sby * 4u + my * 2u;
        if (by_m >= u.bh) continue;
        for (uint mx = 0u; mx < 2u; ++mx) {
            uint bx_m = sbx * 4u + mx * 2u;
            if (bx_m >= u.bw) continue;
            uint mi = (by_m >> 1) * u.mb_cols + (bx_m >> 1);
            uint p = atomic_fetch_add_explicit(&counters[CNT_WL_MB16_ACTIVE], 1u, memory_order_relaxed);
            wl_mb16_active[p] = mi;
        }
    }
}

// ============================================================================================
// PASS 2B: MB16 & B8 Parallel Evaluation
// ============================================================================================

kernel void k_enc_prep_mb16(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint n = atomic_load_explicit(&counters[CNT_WL_MB16_ACTIVE], memory_order_relaxed);
    set_indirect(indirect, IND_MB16_PASS2B, n);
}

kernel void k_enc_mb16_pass2b(
    device const uint* src_bgr_dpb [[buffer(0)]],
    device const short* cur_ycc [[buffer(1)]],
    device short* recon_dpb [[buffer(2)]],
    device const short* coarse_y [[buffer(3)]],
    device const short* coarse_co [[buffer(4)]],
    device const short* coarse_cg [[buffer(5)]],
    device uchar* ready [[buffer(6)]],
    device GpuMb16Dec* mb16_dec [[buffer(7)]],
    device const uint* wl_mb16_active [[buffer(8)]],
    device uint* wl_b8_pass2b [[buffer(9)]],
    device const uint* ibc_cand_mv [[buffer(10)]],
    device short* coeff_pool [[buffer(11)]],
    device atomic_uint* counters [[buffer(12)]],
    constant EncodeUniforms& u [[buffer(13)]],
    constant CostLut& lut [[buffer(14)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint mi = wl_mb16_active[tgid];
    uint my_g = mi / u.mb_cols;
    uint mx_g = mi % u.mb_cols;
    uint bx0 = mx_g * 2u;
    uint by0 = my_g * 2u;
    uint x0 = bx0 * 8u;
    uint y0 = by0 * 8u;
    bool full_16 = (bx0 + 2u <= u.bw) && (by0 + 2u <= u.bh);
    bool has_globals = (u.num_gmvs > 0u);
    bool has_coarse = (atomic_load_explicit(&counters[CNT_HAS_COARSE], memory_order_relaxed) != 0u);

    // Check if any 8x8 child has a surviving key-frame IBC candidate
    bool any_ibc_cand = false;
    if (u.is_key != 0u && (u.enable_flags & EF_IBC) != 0u) {
        uint flag = 0u;
        if (tid < 4u) {
            uint dy = tid >> 1, dx = tid & 1u;
            if (by0 + dy < u.bh && bx0 + dx < u.bw) {
                if (ibc_cand_mv[(by0 + dy) * u.bw + (bx0 + dx)] != 0u) flag = 1u;
            }
        }
        any_ibc_cand = simd_any(flag != 0u);
    }

    // 1. Inter exact matches (SkipZero / SkipGolden / exact-int global_mv)
    if (u.is_key == 0u) {
        device const uint* cur_bgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
        device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
        if (tg_rect_exact_match_bgr(cur_bgr, prev0_bgr, u.width, u.height, x0, y0, 16u, 16u, 0, 0, tid)) {
            if (u.blit_copied_prev0 == 0u) {
                tg_copy_rect_recon(recon_dpb, u.prev0_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 16u, u, tid);
            }
            tg_mark_ready_rect(ready, bx0, by0, 2u, u.bw, u.bh, 1u, tid);
            if (tid == 0u) {
                GpuMb16Dec d;
                d.kind = MB16_SKIP_ZERO; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
                d.chroma_mode = 0u; d._pad0 = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
                d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0;
                d.off_y = -1; d.off_co = -1; d.off_cg = -1; d._pad1 = 0u;
                mb16_dec[mi] = d;
            }
            return;
        }
        if (u.has_golden != 0u && (u.enable_flags & EF_GOLDEN) != 0u) {
            device const uint* gold_bgr = src_bgr_ro(src_bgr_dpb, u.golden_src_idx, u);
            if (tg_rect_exact_match_bgr(cur_bgr, gold_bgr, u.width, u.height, x0, y0, 16u, 16u, 0, 0, tid)) {
                tg_copy_rect_recon(recon_dpb, u.golden_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 16u, u, tid);
                tg_mark_ready_rect(ready, bx0, by0, 2u, u.bw, u.bh, 1u, tid);
                if (tid == 0u) {
                    GpuMb16Dec d;
                    d.kind = MB16_SKIP_GOLDEN; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
                    d.chroma_mode = 0u; d._pad0 = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
                    d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0;
                    d.off_y = -1; d.off_co = -1; d.off_cg = -1; d._pad1 = 0u;
                    mb16_dec[mi] = d;
                }
                return;
            }
        }
        if (full_16) {
            for (uint gi = 0u; gi < u.num_gmvs; ++gi) {
                GpuGlobalMv g = u.gmvs[gi];
                if ((int(g.gx_q) & 3) == 0 && (int(g.gy_q) & 3) == 0) {
                    device const uint* rbgr = src_bgr_ro(src_bgr_dpb, u.slot_src_idx[g.ridx], u);
                    if (tg_rect_exact_match_bgr(cur_bgr, rbgr, u.width, u.height, x0, y0, 16u, 16u, int(g.gx_q) >> 2, int(g.gy_q) >> 2, tid)) {
                        uint max_r = (y0 < u.height) ? min(16u, u.height - y0) : 0u;
                        uint max_c = (x0 < u.width)  ? min(16u, u.width - x0)  : 0u;
                        uint total = max_r * max_c;
                        int ix = int(x0) + (int(g.gx_q) >> 2);
                        int iy = int(y0) + (int(g.gy_q) >> 2);
                        for (uint pl = 0u; pl < 3u; ++pl) {
                            device const short* sp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                            device short* dp = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                            for (uint i = tid; i < total; i += 32u) {
                                int r = int(i / max_c), c = int(i % max_c);
                                dp[(y0 + uint(r)) * u.width + (x0 + uint(c))] = short(sample_clamped(sp, int(u.width), int(u.height), ix + c, iy + r));
                            }
                        }
                        tg_mark_ready_rect(ready, bx0, by0, 2u, u.bw, u.bh, 1u, tid);
                        if (tid == 0u) {
                            GpuMb16Dec d;
                            d.kind = MB16_INTER; d.param = uchar(gi); d.has_resid = 0u; d.tx_y = 0u;
                            d.chroma_mode = 0u; d._pad0 = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
                            d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0;
                            d.off_y = -1; d.off_co = -1; d.off_cg = -1; d._pad1 = 0u;
                            mb16_dec[mi] = d;
                            atomic_fetch_add_explicit(&counters[CNT_EXACT_REF_BASE + uint(g.ridx)], 1u, memory_order_relaxed);
                        }
                        return;
                    }
                }
            }
        }
    }

    // 2. Solid16 fast-accept
    short3 solid_col;
    float solid_sse;
    tg_mean_color_rect(cur_ycc, x0, y0, 16u, 16u, u, solid_col, solid_sse, tid);
    if (solid_sse <= u.lambda * 2.5f && !any_ibc_cand) {
        tg_fill_solid_recon(recon_dpb, u.cur_recon_idx, x0, y0, 16u, solid_col.x, solid_col.y, solid_col.z, u, tid);
        tg_mark_ready_rect(ready, bx0, by0, 2u, u.bw, u.bh, 1u, tid);
        if (tid == 0u) {
            GpuMb16Dec d;
            d.kind = MB16_SOLID; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
            d.chroma_mode = 0u; d._pad0 = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
            d.solid_y = solid_col.x; d.solid_co = solid_col.y; d.solid_cg = solid_col.z;
            d.off_y = -1; d.off_co = -1; d.off_cg = -1; d._pad1 = 0u;
            mb16_dec[mi] = d;
        }
        return;
    }

    // If partial edge MB16 or has IBC candidate -> Split8 immediately!
    if (!full_16 || any_ibc_cand) {
        if (tid == 0u) {
            GpuMb16Dec d;
            d.kind = MB16_SPLIT8; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
            d.chroma_mode = 0u; d._pad0 = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
            d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0;
            d.off_y = -1; d.off_co = -1; d.off_cg = -1; d._pad1 = 0u;
            mb16_dec[mi] = d;
            for (uint dy = 0u; dy < 2u; ++dy) {
                if (by0 + dy >= u.bh) continue;
                for (uint dx = 0u; dx < 2u; ++dx) {
                    if (bx0 + dx >= u.bw) continue;
                    uint bi = (by0 + dy) * u.bw + (bx0 + dx);
                    uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_PASS2B], 1u, memory_order_relaxed);
                    wl_b8_pass2b[p] = bi;
                }
            }
        }
        return;
    }

    // 3. Full 16x16 R-D evaluation (~11 KB TG memory!)
    threadgroup short tg_sy[256], tg_sco[256], tg_scg[256];
    threadgroup short tg_py[256], tg_pco[256], tg_pcg[256];
    threadgroup short tg_oy[256], tg_oco[256], tg_ocg[256];
    threadgroup short tg_by[256], tg_bco[256], tg_bcg[256];
    threadgroup short tg_res[256], tg_q[256], tg_rec[256], tg_bq[256];
    threadgroup short tg_small[64];
    threadgroup int   tg_raw[256];
    threadgroup int   tg_tmp[368];
    threadgroup uchar tg_mag[256];

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 16u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 16u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 16u, tg_scg, tid);

    // Seed best16 with Solid16
    uchar best_kind = MB16_SOLID;
    uchar best_param = 0u;
    uchar best_has_resid = 0u;
    short best_mv_dx = 0, best_mv_dy = 0;
    uint best_ridx = 0u;
    int best_vx = 0, best_vy = 0;
    ResidResult best_rr;
    best_rr.tx_y = 0u; best_rr.split_4x4 = 0u; best_rr.chroma_mode = 0u; best_rr._pad = 0u;
    best_rr.off_y[0] = -1; best_rr.off_y[1] = -1; best_rr.off_y[2] = -1; best_rr.off_y[3] = -1;
    best_rr.off_co = -1; best_rr.off_cg = -1; best_rr.sse = solid_sse; best_rr.bits = 0.0f;

    float best_cost = solid_sse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 3u) + cost_solid_color_lut(lut, solid_col.x, solid_col.y, solid_col.z));
    for (uint i = tid; i < 256u; i += 32u) {
        tg_by[i] = solid_col.x; tg_bco[i] = solid_col.y; tg_bcg[i] = solid_col.z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (u.is_key == 0u) {
        // SkipZero
        tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, x0, y0, 16u, tg_py, tid);
        tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, x0, y0, 16u, tg_pco, tid);
        tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, x0, y0, 16u, tg_pcg, tid);
        float sse0 = tg_plane_sse(tg_sy, tg_py, 256u, tid)
                   + tg_plane_sse(tg_sco, tg_pco, 256u, tid) * W_CO
                   + tg_plane_sse(tg_scg, tg_pcg, 256u, tid) * W_CG;
        float cost0 = sse0 + u.lambda * sym_cost(lut, CTX_MB16_MODE, 0u);
        if (cost0 < best_cost) {
            best_cost = cost0; best_kind = MB16_SKIP_ZERO; best_has_resid = 0u;
            for (uint i = tid; i < 256u; i += 32u) {
                tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // SkipGolden
        if (u.has_golden != 0u && (u.enable_flags & EF_GOLDEN) != 0u) {
            tg_read_block_plane(recon_plane_ro(recon_dpb, u.golden_recon_idx, 0u, u), u.width, u.height, x0, y0, 16u, tg_py, tid);
            tg_read_block_plane(recon_plane_ro(recon_dpb, u.golden_recon_idx, 1u, u), u.width, u.height, x0, y0, 16u, tg_pco, tid);
            tg_read_block_plane(recon_plane_ro(recon_dpb, u.golden_recon_idx, 2u, u), u.width, u.height, x0, y0, 16u, tg_pcg, tid);
            float sseg = tg_plane_sse(tg_sy, tg_py, 256u, tid)
                       + tg_plane_sse(tg_sco, tg_pco, 256u, tid) * W_CO
                       + tg_plane_sse(tg_scg, tg_pcg, 256u, tid) * W_CG;
            float costg = sseg + u.lambda * sym_cost(lut, CTX_MB16_MODE, 5u);
            if (costg < best_cost) {
                best_cost = costg; best_kind = MB16_SKIP_GOLDEN; best_has_resid = 0u;
                for (uint i = tid; i < 256u; i += 32u) {
                    tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Inter16 search
        uint mv_base, ridx;
        int mv_dx, mv_dy, vx, vy;
        tg_search_motion(tg_sy, recon_dpb, x0, y0, 16u, u, lut, tg_tmp, mv_base, mv_dx, mv_dy, ridx, vx, vy, tid);
        device const short* ry  = recon_plane_ro(recon_dpb, u.slot_recon_idx[ridx], 0u, u);
        device const short* rco = recon_plane_ro(recon_dpb, u.slot_recon_idx[ridx], 1u, u);
        device const short* rcg = recon_plane_ro(recon_dpb, u.slot_recon_idx[ridx], 2u, u);
        tg_mc_block_qpel(ry,  u.width, u.height, x0, y0, 16u, vx, vy, 0u, tg_py,  tg_tmp, tid);
        tg_mc_block_qpel(rco, u.width, u.height, x0, y0, 16u, vx, vy, 1u, tg_pco, tg_tmp, tid);
        tg_mc_block_qpel(rcg, u.width, u.height, x0, y0, 16u, vx, vy, 2u, tg_pcg, tg_tmp, tid);

        float mv_bits = sym_cost(lut, CTX_MB16_MODE, 1u) + cost_mv_spec_lut(lut, mv_base, mv_dx, mv_dy, has_globals);
        float sse_nr = tg_plane_sse(tg_sy, tg_py, 256u, tid)
                     + tg_plane_sse(tg_sco, tg_pco, 256u, tid) * W_CO
                     + tg_plane_sse(tg_scg, tg_pcg, 256u, tid) * W_CG;
        float cost_nr = sse_nr + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u));
        if (cost_nr < best_cost) {
            best_cost = cost_nr; best_kind = MB16_INTER; best_param = uchar(mv_base);
            best_has_resid = 0u; best_mv_dx = short(mv_dx); best_mv_dy = short(mv_dy);
            best_ridx = ridx; best_vx = vx; best_vy = vy;
            for (uint i = tid; i < 256u; i += 32u) {
                tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sse_nr > u.lambda * 2.5f) {
            ResidResult rr = tg_encode_resid_16(
                tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, false, true, u, lut, counters, coeff_pool,
                tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_small, tg_raw, tg_tmp, tg_mag, tid
            );
            float cost_r = rr.sse + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits);
            if (cost_r < best_cost) {
                best_cost = cost_r; best_kind = MB16_INTER; best_param = uchar(mv_base);
                best_has_resid = 1u; best_mv_dx = short(mv_dx); best_mv_dy = short(mv_dy);
                best_ridx = ridx; best_vx = vx; best_vy = vy;
                best_rr = rr;
                for (uint i = tid; i < 256u; i += 32u) {
                    tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (has_coarse) {
        uint best_m = INTRA_COARSE_SMOOTH;
        uint best_sad = 0xFFFFFFFFu;
        for (uint m = 0u; m < 6u; ++m) {
            tg_predict_coarse_block(coarse_y, u.bw, u.bh, 0u, x0, y0, 16u, m, tg_py, tid);
            uint sad = tg_plane_sad(tg_sy, tg_py, 256u, tid);
            if (sad < best_sad) { best_sad = sad; best_m = m; }
        }
        uint cands[2];
        if (best_m == INTRA_COARSE_FLAT || best_m == INTRA_COARSE_SMOOTH) {
            cands[0] = INTRA_COARSE_FLAT; cands[1] = INTRA_COARSE_SMOOTH;
        } else {
            cands[0] = INTRA_COARSE_SMOOTH; cands[1] = best_m;
        }
        for (uint ci = 0u; ci < 2u; ++ci) {
            uint mode = cands[ci];
            tg_predict_coarse_block(coarse_y,  u.bw, u.bh, 0u, x0, y0, 16u, mode, tg_py,  tid);
            tg_predict_coarse_block(coarse_co, u.bw, u.bh, 1u, x0, y0, 16u, mode, tg_pco, tid);
            tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, x0, y0, 16u, mode, tg_pcg, tid);
            ResidResult rr = tg_encode_resid_16(
                tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, true, true, u, lut, counters, coeff_pool,
                tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_small, tg_raw, tg_tmp, tg_mag, tid
            );
            float bits = sym_cost(lut, CTX_MB16_MODE, 2u) + sym_cost(lut, CTX_INTRA_EVEN, mode) + rr.bits;
            float cost = rr.sse + u.lambda * bits;
            if (cost < best_cost) {
                best_cost = cost; best_kind = MB16_INTRA; best_param = uchar(mode);
                best_has_resid = 1u; best_rr = rr;
                for (uint i = tid; i < 256u; i += 32u) {
                    tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // 4. `inter_beats_intra_proxy` + 4x8x8 split check (mirror of `codec.rs:5490-5725`)
    bool is_trivial = (best_kind == MB16_SKIP_ZERO) || (best_kind == MB16_SKIP_GOLDEN)
                   || (best_kind == MB16_SOLID) || (best_kind == MB16_INTER && best_has_resid == 0u);
    bool inter_ok = true;
    if (!has_coarse && !is_trivial && best_cost > u.lambda * 14.0f) {
        for (uint i = tid; i < 256u; i += 32u) {
            tg_py[i] = solid_col.x; tg_pco[i] = solid_col.y; tg_pcg[i] = solid_col.z;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ResidResult ir = tg_encode_resid_16(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, true, false, u, lut, counters, coeff_pool,
            tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_small, tg_raw, tg_tmp, tg_mag, tid
        );
        float intra_proxy = ir.sse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 2u) + 2.5f + ir.bits);
        inter_ok = (best_cost <= intra_proxy * 1.03f);
    }

    bool accept_16 = false;
    if (!inter_ok) {
        accept_16 = false;
    } else if (is_trivial || best_cost <= u.lambda * 14.0f) {
        accept_16 = true;
    } else {
        // 4x8x8 split check reusing slices of tg_py/oy/res/q/rec/bq!
        threadgroup short* sy8   = tg_py;
        threadgroup short* sco8  = tg_py + 64;
        threadgroup short* scg8  = tg_py + 128;
        threadgroup short* py8   = tg_pco;
        threadgroup short* pco8  = tg_pco + 64;
        threadgroup short* pcg8  = tg_pco + 128;
        threadgroup short* oy8   = tg_oy;
        threadgroup short* oco8  = tg_oy + 64;
        threadgroup short* ocg8  = tg_oy + 128;
        threadgroup short* cand8 = tg_res + 64;
        threadgroup short3 pal_c[8];
        threadgroup uchar  pal_i[64];
        threadgroup short3 pal_tc[8];
        threadgroup uchar  pal_ti[64];
        threadgroup uint   pal_cnt[9];

        float split_cost = u.lambda * sym_cost(lut, CTX_MB16_MODE, 4u);
        for (uint qy = 0u; qy < 2u && split_cost <= best_cost * 1.02f; ++qy) {
            for (uint qx = 0u; qx < 2u && split_cost <= best_cost * 1.02f; ++qx) {
                uint qx0 = x0 + qx * 8u;
                uint qy0 = y0 + qy * 8u;
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, qx0, qy0, 8u, sy8, tid);
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, qx0, qy0, 8u, sco8, tid);
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, qx0, qy0, 8u, scg8, tid);
                float qbest = 1e30f;

                if (u.is_key == 0u) {
                    tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, qx0, qy0, 8u, py8, tid);
                    tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, qx0, qy0, 8u, pco8, tid);
                    tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, qx0, qy0, 8u, pcg8, tid);
                    float sse0 = tg_plane_sse(sy8, py8, 64u, tid)
                               + tg_plane_sse(sco8, pco8, 64u, tid) * W_CO
                               + tg_plane_sse(scg8, pcg8, 64u, tid) * W_CG;
                    qbest = min(qbest, sse0 + u.lambda * sym_cost(lut, CTX_B8_MODE, 0u));

                    if (best_kind == MB16_INTER) {
                        device const short* ry  = recon_plane_ro(recon_dpb, u.slot_recon_idx[best_ridx], 0u, u);
                        device const short* rco = recon_plane_ro(recon_dpb, u.slot_recon_idx[best_ridx], 1u, u);
                        device const short* rcg = recon_plane_ro(recon_dpb, u.slot_recon_idx[best_ridx], 2u, u);
                        tg_mc_block_qpel(ry,  u.width, u.height, qx0, qy0, 8u, best_vx, best_vy, 0u, py8,  tg_tmp, tid);
                        tg_mc_block_qpel(rco, u.width, u.height, qx0, qy0, 8u, best_vx, best_vy, 1u, pco8, tg_tmp, tid);
                        tg_mc_block_qpel(rcg, u.width, u.height, qx0, qy0, 8u, best_vx, best_vy, 2u, pcg8, tg_tmp, tid);
                        ResidResult rr8 = tg_encode_resid_8(
                            sy8, sco8, scg8, py8, pco8, pcg8, false, false, u, lut, counters, coeff_pool,
                            oy8, oco8, ocg8, tg_res, tg_q, tg_rec, tg_bq, cand8, tg_small, tg_raw, tg_tmp, tg_mag, tid
                        );
                        float mvb8 = sym_cost(lut, CTX_B8_MODE, 1u) + cost_mv_spec_lut(lut, uint(best_param), int(best_mv_dx), int(best_mv_dy), has_globals);
                        qbest = min(qbest, rr8.sse + u.lambda * (mvb8 + rr8.bits));
                    }
                }

                if (has_coarse) {
                    tg_predict_coarse_block(coarse_y,  u.bw, u.bh, 0u, qx0, qy0, 8u, INTRA_COARSE_SMOOTH, py8,  tid);
                    tg_predict_coarse_block(coarse_co, u.bw, u.bh, 1u, qx0, qy0, 8u, INTRA_COARSE_SMOOTH, pco8, tid);
                    tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, qx0, qy0, 8u, INTRA_COARSE_SMOOTH, pcg8, tid);
                    ResidResult ir8 = tg_encode_resid_8(
                        sy8, sco8, scg8, py8, pco8, pcg8, true, false, u, lut, counters, coeff_pool,
                        oy8, oco8, ocg8, tg_res, tg_q, tg_rec, tg_bq, cand8, tg_small, tg_raw, tg_tmp, tg_mag, tid
                    );
                    qbest = min(qbest, ir8.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + 2.5f + ir8.bits));
                } else if (qbest > u.lambda * 14.0f) {
                    short3 sc8; float dummy_s;
                    tg_mean_color_rect(cur_ycc, qx0, qy0, 8u, 8u, u, sc8, dummy_s, tid);
                    for (uint i = tid; i < 64u; i += 32u) { py8[i] = sc8.x; pco8[i] = sc8.y; pcg8[i] = sc8.z; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    ResidResult ir8 = tg_encode_resid_8(
                        sy8, sco8, scg8, py8, pco8, pcg8, true, false, u, lut, counters, coeff_pool,
                        oy8, oco8, ocg8, tg_res, tg_q, tg_rec, tg_bq, cand8, tg_small, tg_raw, tg_tmp, tg_mag, tid
                    );
                    qbest = min(qbest, ir8.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + 2.5f + ir8.bits));
                }

                if ((u.enable_flags & EF_PALETTE) != 0u && qbest > u.lambda * 18.0f) {
                    uint pk; float psse, pbits;
                    if (tg_fit_palette_8x8(sy8, sco8, scg8, u.qstep, lut, pal_c, pal_i, pal_tc, pal_ti, pal_cnt, pk, psse, pbits, tid)) {
                        qbest = min(qbest, psse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 5u) + pbits));
                    }
                }
                split_cost += qbest;
            }
        }
        accept_16 = (best_cost <= split_cost * 1.02f);
    }

    if (accept_16) {
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 16u, tg_by, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 16u, tg_bco, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 16u, tg_bcg, tid);
        tg_mark_ready_rect(ready, bx0, by0, 2u, u.bw, u.bh, 1u, tid);
        if (tid == 0u) {
            GpuMb16Dec d;
            d.kind = best_kind;
            d.param = best_param;
            d.has_resid = best_has_resid;
            d.tx_y = best_rr.tx_y;
            d.chroma_mode = best_rr.chroma_mode;
            d._pad0 = 0u;
            d.mv_dx_q = best_mv_dx;
            d.mv_dy_q = best_mv_dy;
            d.solid_y = solid_col.x;
            d.solid_co = solid_col.y;
            d.solid_cg = solid_col.z;
            d.off_y = best_rr.off_y[0];
            d.off_co = best_rr.off_co;
            d.off_cg = best_rr.off_cg;
            d._pad1 = 0u;
            mb16_dec[mi] = d;
        }
    } else {
        if (tid == 0u) {
            GpuMb16Dec d;
            d.kind = MB16_SPLIT8; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
            d.chroma_mode = 0u; d._pad0 = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
            d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0;
            d.off_y = -1; d.off_co = -1; d.off_cg = -1; d._pad1 = 0u;
            mb16_dec[mi] = d;
            for (uint dy = 0u; dy < 2u; ++dy) {
                for (uint dx = 0u; dx < 2u; ++dx) {
                    uint bi = (by0 + dy) * u.bw + (bx0 + dx);
                    uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_PASS2B], 1u, memory_order_relaxed);
                    wl_b8_pass2b[p] = bi;
                }
            }
        }
    }
}

kernel void k_enc_prep_b8(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint n = atomic_load_explicit(&counters[CNT_WL_B8_PASS2B], memory_order_relaxed);
    set_indirect(indirect, IND_B8_PASS2B, n);
}

// GPU PatchCache lookup helper (returns slot index >= 0 and `out_sse`, or -1 if miss)
inline int tg_cache_lookup(
    device const short* cur_ycc,
    device const short* cache_buf,
    device const ulong* cache_exact_ht,
    device const ulong* cache_coarse_ht,
    uint x0,
    uint y0,
    constant EncodeUniforms& u,
    const threadgroup short* sy8,
    const threadgroup short* sco8,
    const threadgroup short* scg8,
    thread float& out_sse,
    uint tid
) {
    if (u.cache_count == 0u || x0 + 8u > u.width || y0 + 8u > u.height) return -1;
    // Check flat
    short y0v = sy8[0], co0v = sco8[0], cg0v = scg8[0];
    uint nf = 0u;
    for (uint i = tid; i < 64u; i += 32u) {
        if (sy8[i] != y0v || sco8[i] != co0v || scg8[i] != cg0v) { nf = 1u; break; }
    }
    if (!simd_any(nf != 0u)) return -1;

    device const short* py  = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* pco = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* pcg = ycc_plane_ro(cur_ycc, 2u, u);

    // 1. Exact hash probe
    int ex_slot_l0 = -1;
    if (tid == 0u) {
        ulong eh = hash_patch_ycc_exact(py, pco, pcg, u.width, x0, y0);
        ulong ent = cache_exact_ht[uint(eh) & CACHE_HT_MASK];
        uint tag = uint(eh >> 32) | 1u;
        if (uint(ent >> 32) == tag) {
            uint sl = uint(ent & 0xFFFFu);
            if (sl > 0u && (sl - 1u) < u.cache_count) ex_slot_l0 = int(sl - 1u);
        }
    }
    int ex_slot = simd_broadcast_first(ex_slot_l0);
    if (ex_slot >= 0) {
        device const short* cb = cache_buf + uint(ex_slot) * 192u;
        float ey = 0.0f, eco = 0.0f, ecg = 0.0f;
        for (uint i = tid; i < 64u; i += 32u) {
            float dy = float(int(sy8[i]) - int(cb[i]));
            float dco = float(int(sco8[i]) - int(cb[64u + i]));
            float dcg = float(int(scg8[i]) - int(cb[128u + i]));
            ey += dy * dy; eco += dco * dco; ecg += dcg * dcg;
        }
        float sse = simd_sum(ey) + simd_sum(eco) * W_CO + simd_sum(ecg) * W_CG;
        if (sse == 0.0f) {
            out_sse = 0.0f;
            return ex_slot;
        }
    }

    // 2. Coarse hash probe
    int co_slot_l0 = -1;
    if (tid == 0u) {
        ulong ch = hash_patch_ycc_coarse(py, pco, pcg, u.width, x0, y0);
        ulong ent = cache_coarse_ht[uint(ch) & CACHE_HT_MASK];
        uint tag = uint(ch >> 32) | 1u;
        if (uint(ent >> 32) == tag) {
            uint sl = uint(ent & 0xFFFFu);
            if (sl > 0u && (sl - 1u) < u.cache_count) co_slot_l0 = int(sl - 1u);
        }
    }
    int co_slot = simd_broadcast_first(co_slot_l0);
    if (co_slot >= 0) {
        device const short* cb = cache_buf + uint(co_slot) * 192u;
        float ey = 0.0f, eco = 0.0f, ecg = 0.0f;
        for (uint i = tid; i < 64u; i += 32u) {
            float dy = float(int(sy8[i]) - int(cb[i]));
            float dco = float(int(sco8[i]) - int(cb[64u + i]));
            float dcg = float(int(scg8[i]) - int(cb[128u + i]));
            ey += dy * dy; eco += dco * dco; ecg += dcg * dcg;
        }
        out_sse = simd_sum(ey) + simd_sum(eco) * W_CO + simd_sum(ecg) * W_CG;
        return co_slot;
    }
    return -1;
}

// Parallel 8x8 Pass 2B (high-occupancy ~3.4 KB TG mem!)
kernel void k_enc_b8_pass2b(
    device const uint* src_bgr_dpb [[buffer(0)]],
    device const short* cur_ycc [[buffer(1)]],
    device short* recon_dpb [[buffer(2)]],
    device const short* coarse_y [[buffer(3)]],
    device const short* coarse_co [[buffer(4)]],
    device const short* coarse_cg [[buffer(5)]],
    device uchar* ready [[buffer(6)]],
    device GpuB8Dec* b8_dec [[buffer(7)]],
    device const uint* wl_b8_pass2b [[buffer(8)]],
    device uint* wl_b8_odd [[buffer(9)]],
    device uint* wl_b8_ibc [[buffer(10)]],
    device const uint* ibc_cand_mv [[buffer(11)]],
    device const atomic_uint* ibc_mv_freq [[buffer(12)]],
    device const short* cache_buf [[buffer(13)]],
    device const ulong* cache_exact_ht [[buffer(14)]],
    device const ulong* cache_coarse_ht [[buffer(15)]],
    device short* coeff_pool [[buffer(16)]],
    device GpuPalettePayload* pal_pool [[buffer(17)]],
    device atomic_uint* counters [[buffer(18)]],
    constant EncodeUniforms& u [[buffer(19)]],
    constant CostLut& lut [[buffer(20)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint bi = wl_b8_pass2b[tgid];
    uint by = bi / u.bw;
    uint bx = bi % u.bw;
    uint x0 = bx * 8u;
    uint y0 = by * 8u;
    bool is_odd = (((bx + by) & 1u) != 0u);
    bool has_globals = (u.num_gmvs > 0u);
    bool has_coarse = (atomic_load_explicit(&counters[CNT_HAS_COARSE], memory_order_relaxed) != 0u);

    // 1. Inter exact 8x8 matches
    if (u.is_key == 0u) {
        device const uint* cur_bgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
        device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
        if (tg_rect_exact_match_bgr(cur_bgr, prev0_bgr, u.width, u.height, x0, y0, 8u, 8u, 0, 0, tid)) {
            if (u.blit_copied_prev0 == 0u) {
                tg_copy_rect_recon(recon_dpb, u.prev0_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 8u, u, tid);
            }
            if (tid == 0u) {
                ready[bi] = 1u;
                GpuB8Dec d;
                d.kind = B8_SKIP_ZERO; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
                d.split_4x4 = 0u; d.chroma_mode = 0u; d.mv_dx = 0; d.mv_dy = 0; d._pad = 0u;
                d.off_y[0] = -1; d.off_y[1] = -1; d.off_y[2] = -1; d.off_y[3] = -1;
                d.off_co = -1; d.off_cg = -1; d.rd_cost = 0.0f;
                b8_dec[bi] = d;
            }
            return;
        }
        if (u.has_golden != 0u && (u.enable_flags & EF_GOLDEN) != 0u) {
            device const uint* gold_bgr = src_bgr_ro(src_bgr_dpb, u.golden_src_idx, u);
            if (tg_rect_exact_match_bgr(cur_bgr, gold_bgr, u.width, u.height, x0, y0, 8u, 8u, 0, 0, tid)) {
                tg_copy_rect_recon(recon_dpb, u.golden_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 8u, u, tid);
                if (tid == 0u) {
                    ready[bi] = 1u;
                    GpuB8Dec d;
                    d.kind = B8_SKIP_GOLDEN; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
                    d.split_4x4 = 0u; d.chroma_mode = 0u; d.mv_dx = 0; d.mv_dy = 0; d._pad = 0u;
                    d.off_y[0] = -1; d.off_y[1] = -1; d.off_y[2] = -1; d.off_y[3] = -1;
                    d.off_co = -1; d.off_cg = -1; d.rd_cost = 0.0f;
                    b8_dec[bi] = d;
                }
                return;
            }
        }
        for (uint gi = 0u; gi < u.num_gmvs; ++gi) {
            GpuGlobalMv g = u.gmvs[gi];
            if ((int(g.gx_q) & 3) == 0 && (int(g.gy_q) & 3) == 0) {
                device const uint* rbgr = src_bgr_ro(src_bgr_dpb, u.slot_src_idx[g.ridx], u);
                if (tg_rect_exact_match_bgr(cur_bgr, rbgr, u.width, u.height, x0, y0, 8u, 8u, int(g.gx_q) >> 2, int(g.gy_q) >> 2, tid)) {
                    uint max_r = (y0 < u.height) ? min(8u, u.height - y0) : 0u;
                    uint max_c = (x0 < u.width)  ? min(8u, u.width - x0)  : 0u;
                    uint total = max_r * max_c;
                    int ix = int(x0) + (int(g.gx_q) >> 2);
                    int iy = int(y0) + (int(g.gy_q) >> 2);
                    for (uint pl = 0u; pl < 3u; ++pl) {
                        device const short* sp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                        device short* dp = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                        for (uint i = tid; i < total; i += 32u) {
                            int r = int(i / max_c), c = int(i % max_c);
                            dp[(y0 + uint(r)) * u.width + (x0 + uint(c))] = short(sample_clamped(sp, int(u.width), int(u.height), ix + c, iy + r));
                        }
                    }
                    if (tid == 0u) {
                        ready[bi] = 1u;
                        GpuB8Dec d;
                        d.kind = B8_INTER; d.param = uchar(gi); d.has_resid = 0u; d.tx_y = 0u;
                        d.split_4x4 = 0u; d.chroma_mode = 0u; d.mv_dx = 0; d.mv_dy = 0; d._pad = 0u;
                        d.off_y[0] = -1; d.off_y[1] = -1; d.off_y[2] = -1; d.off_y[3] = -1;
                        d.off_co = -1; d.off_cg = -1; d.rd_cost = 0.0f;
                        b8_dec[bi] = d;
                    }
                    return;
                }
            }
        }
    }

    threadgroup short tg_sy[64], tg_sco[64], tg_scg[64];
    threadgroup short tg_py[64], tg_pco[64], tg_pcg[64];
    threadgroup short tg_oy[64], tg_oco[64], tg_ocg[64];
    threadgroup short tg_by[64], tg_bco[64], tg_bcg[64];
    threadgroup short tg_res[64], tg_q[64], tg_rec[64], tg_bq[64], tg_cand[64];
    threadgroup short tg_small[16];
    threadgroup int   tg_raw[64];
    threadgroup int   tg_tmp[120];
    threadgroup uchar tg_mag[64];
    threadgroup short3 pal_c[8], pal_tc[8];
    threadgroup uchar  pal_i[64], pal_ti[64];
    threadgroup uint   pal_cnt[9];

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 8u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 8u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 8u, tg_scg, tid);

    // 2. Key-frame IBC R-D gate (matches `codec.rs:5855-5937`)
    if (u.is_key != 0u && (u.enable_flags & EF_IBC) != 0u) {
        uint mv_p = ibc_cand_mv[bi];
        if (mv_p != 0u) {
            int dx = int(short(mv_p >> 16));
            int dy = int(short(mv_p & 0xFFFFu));
            uint sx = uint(int(x0) + dx);
            uint sy = uint(int(y0) + dy);
            uint freq = atomic_load_explicit(&ibc_mv_freq[ibc_mv_hash(dx, dy)], memory_order_relaxed);
            float ibc_bits = sym_cost(lut, CTX_B8_MODE, 3u) + sym_cost(lut, CTX_HAS_RESID, 0u);
            if (freq >= 2u) {
                ibc_bits += sym_cost(lut, CTX_IBC_PAL_IDX, 0u) + 2.0f;
            } else {
                ibc_bits += sym_cost(lut, CTX_IBC_PAL_IDX, IBC_CUSTOM_IDX)
                          + cost_mv_comp_lut(lut, dx) + cost_mv_comp_lut(lut, dy);
            }
            tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, sx, sy, 8u, tg_py, tid);
            tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, sx, sy, 8u, tg_pco, tid);
            tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, sx, sy, 8u, tg_pcg, tid);
            float ibc_sse = tg_plane_sse(tg_sy, tg_py, 64u, tid)
                          + tg_plane_sse(tg_sco, tg_pco, 64u, tid) * W_CO
                          + tg_plane_sse(tg_scg, tg_pcg, 64u, tid) * W_CG;
            float ibc_est_cost = ibc_sse + u.lambda * ibc_bits;

            tg_predict_coarse_block(coarse_y,  u.bw, u.bh, 0u, x0, y0, 8u, INTRA_COARSE_FLAT, tg_py,  tid);
            tg_predict_coarse_block(coarse_co, u.bw, u.bh, 1u, x0, y0, 8u, INTRA_COARSE_FLAT, tg_pco, tid);
            tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, x0, y0, 8u, INTRA_COARSE_FLAT, tg_pcg, tid);
            ResidResult ir = tg_encode_resid_8(
                tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, true, false, u, lut, counters, coeff_pool,
                tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, tid
            );
            float intra_est_cost = ir.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + sym_cost(lut, CTX_INTRA_EVEN, 0u) + ir.bits);
            if (ibc_est_cost < intra_est_cost) {
                if (tid == 0u) {
                    ready[bi] = 0u;
                    GpuB8Dec d;
                    d.kind = B8_PENDING_IBC; d.param = uchar(IBC_CUSTOM_IDX); d.has_resid = 0u;
                    d.tx_y = 0u; d.split_4x4 = 0u; d.chroma_mode = 0u;
                    d.mv_dx = short(dx); d.mv_dy = short(dy); d._pad = 0u;
                    d.off_y[0] = -1; d.off_y[1] = -1; d.off_y[2] = -1; d.off_y[3] = -1;
                    d.off_co = -1; d.off_cg = -1; d.rd_cost = ibc_est_cost;
                    b8_dec[bi] = d;
                    uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_IBC], 1u, memory_order_relaxed);
                    wl_b8_ibc[p] = bi;
                }
                return;
            }
        }
    }

    // 3. Evaluate Pass-2 candidates (SkipZero, SkipGolden, Inter8, Cache8, Palette8)
    bool have_best = false;
    float best_cost = 1e30f;
    GpuB8Dec best_d;
    best_d.kind = B8_UNDECIDED; best_d.param = 0u; best_d.has_resid = 0u;
    best_d.tx_y = 0u; best_d.split_4x4 = 0u; best_d.chroma_mode = 0u;
    best_d.mv_dx = 0; best_d.mv_dy = 0; best_d._pad = 0u;
    best_d.off_y[0] = -1; best_d.off_y[1] = -1; best_d.off_y[2] = -1; best_d.off_y[3] = -1;
    best_d.off_co = -1; best_d.off_cg = -1; best_d.rd_cost = 1e30f;

    if (u.is_key == 0u) {
        // SkipZero
        tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_py, tid);
        tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_pco, tid);
        tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_pcg, tid);
        float sse0 = tg_plane_sse(tg_sy, tg_py, 64u, tid)
                   + tg_plane_sse(tg_sco, tg_pco, 64u, tid) * W_CO
                   + tg_plane_sse(tg_scg, tg_pcg, 64u, tid) * W_CG;
        float cost0 = sse0 + u.lambda * sym_cost(lut, CTX_B8_MODE, 0u);
        have_best = true; best_cost = cost0;
        best_d.kind = B8_SKIP_ZERO; best_d.has_resid = 0u; best_d.rd_cost = cost0;
        for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // SkipGolden
        if (u.has_golden != 0u && (u.enable_flags & EF_GOLDEN) != 0u) {
            tg_read_block_plane(recon_plane_ro(recon_dpb, u.golden_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_py, tid);
            tg_read_block_plane(recon_plane_ro(recon_dpb, u.golden_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_pco, tid);
            tg_read_block_plane(recon_plane_ro(recon_dpb, u.golden_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_pcg, tid);
            float sseg = tg_plane_sse(tg_sy, tg_py, 64u, tid)
                       + tg_plane_sse(tg_sco, tg_pco, 64u, tid) * W_CO
                       + tg_plane_sse(tg_scg, tg_pcg, 64u, tid) * W_CG;
            float costg = sseg + u.lambda * sym_cost(lut, CTX_B8_MODE, 6u);
            if (costg < best_cost) {
                best_cost = costg; best_d.kind = B8_SKIP_GOLDEN; best_d.has_resid = 0u; best_d.rd_cost = costg;
                for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Inter8 motion search
        uint mv_base, ridx;
        int mv_dx, mv_dy, vx, vy;
        tg_search_motion(tg_sy, recon_dpb, x0, y0, 8u, u, lut, tg_tmp, mv_base, mv_dx, mv_dy, ridx, vx, vy, tid);
        device const short* ry  = recon_plane_ro(recon_dpb, u.slot_recon_idx[ridx], 0u, u);
        device const short* rco = recon_plane_ro(recon_dpb, u.slot_recon_idx[ridx], 1u, u);
        device const short* rcg = recon_plane_ro(recon_dpb, u.slot_recon_idx[ridx], 2u, u);
        tg_mc_block_qpel(ry,  u.width, u.height, x0, y0, 8u, vx, vy, 0u, tg_py,  tg_tmp, tid);
        tg_mc_block_qpel(rco, u.width, u.height, x0, y0, 8u, vx, vy, 1u, tg_pco, tg_tmp, tid);
        tg_mc_block_qpel(rcg, u.width, u.height, x0, y0, 8u, vx, vy, 2u, tg_pcg, tg_tmp, tid);
        float mv_bits = sym_cost(lut, CTX_B8_MODE, 1u) + cost_mv_spec_lut(lut, mv_base, mv_dx, mv_dy, has_globals);
        float sse_nr = tg_plane_sse(tg_sy, tg_py, 64u, tid)
                     + tg_plane_sse(tg_sco, tg_pco, 64u, tid) * W_CO
                     + tg_plane_sse(tg_scg, tg_pcg, 64u, tid) * W_CG;
        float cost_nr = sse_nr + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u));
        if (cost_nr < best_cost) {
            best_cost = cost_nr;
            best_d.kind = B8_INTER; best_d.param = uchar(mv_base); best_d.has_resid = 0u;
            best_d.mv_dx = short(mv_dx); best_d.mv_dy = short(mv_dy); best_d.rd_cost = cost_nr;
            for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sse_nr > u.lambda * 1.5f) {
            ResidResult rr = tg_encode_resid_8(
                tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, false, true, u, lut, counters, coeff_pool,
                tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, tid
            );
            float cost_r = rr.sse + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits);
            if (cost_r < best_cost) {
                best_cost = cost_r;
                best_d.kind = B8_INTER; best_d.param = uchar(mv_base); best_d.has_resid = 1u;
                best_d.tx_y = rr.tx_y; best_d.split_4x4 = rr.split_4x4; best_d.chroma_mode = rr.chroma_mode;
                best_d.mv_dx = short(mv_dx); best_d.mv_dy = short(mv_dy);
                best_d.off_y[0] = rr.off_y[0]; best_d.off_y[1] = rr.off_y[1];
                best_d.off_y[2] = rr.off_y[2]; best_d.off_y[3] = rr.off_y[3];
                best_d.off_co = rr.off_co; best_d.off_cg = rr.off_cg; best_d.rd_cost = cost_r;
                for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // PatchCache8
    if ((u.enable_flags & EF_PATCH_CACHE) != 0u && u.cache_count > 0u) {
        float sse_nr = 0.0f;
        int slot = tg_cache_lookup(cur_ycc, cache_buf, cache_exact_ht, cache_coarse_ht, x0, y0, u, tg_sy, tg_sco, tg_scg, sse_nr, tid);
        if (slot >= 0) {
            device const short* cb = cache_buf + uint(slot) * 192u;
            for (uint i = tid; i < 64u; i += 32u) {
                tg_py[i] = cb[i]; tg_pco[i] = cb[64u + i]; tg_pcg[i] = cb[128u + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float hdr_bits = sym_cost(lut, CTX_B8_MODE, 4u)
                           + sym_cost(lut, CTX_CACHE_HI, uint(slot) >> 5)
                           + sym_cost(lut, CTX_CACHE_LO, uint(slot) & 31u);
            float cost_nr = sse_nr + u.lambda * (hdr_bits + sym_cost(lut, CTX_HAS_RESID, 0u));
            if (!have_best || cost_nr < best_cost) {
                have_best = true; best_cost = cost_nr;
                best_d.kind = B8_CACHE; best_d.has_resid = 0u; best_d.mv_dx = short(slot); best_d.rd_cost = cost_nr;
                for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (sse_nr > u.lambda * 1.5f && sse_nr < u.lambda * 80.0f) {
                ResidResult rr = tg_encode_resid_8(
                    tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, false, true, u, lut, counters, coeff_pool,
                    tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, tid
                );
                float cost_r = rr.sse + u.lambda * (hdr_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits);
                if (cost_r < best_cost) {
                    have_best = true; best_cost = cost_r;
                    best_d.kind = B8_CACHE; best_d.has_resid = 1u; best_d.mv_dx = short(slot);
                    best_d.tx_y = rr.tx_y; best_d.split_4x4 = rr.split_4x4; best_d.chroma_mode = rr.chroma_mode;
                    best_d.off_y[0] = rr.off_y[0]; best_d.off_y[1] = rr.off_y[1];
                    best_d.off_y[2] = rr.off_y[2]; best_d.off_y[3] = rr.off_y[3];
                    best_d.off_co = rr.off_co; best_d.off_cg = rr.off_cg; best_d.rd_cost = cost_r;
                    for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i]; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    // Palette8
    if ((u.enable_flags & EF_PALETTE) != 0u) {
        uint pk; float psse, pbits;
        if (tg_fit_palette_8x8(tg_sy, tg_sco, tg_scg, u.qstep, lut, pal_c, pal_i, pal_tc, pal_ti, pal_cnt, pk, psse, pbits, tid)) {
            float cost = psse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 5u) + pbits);
            if (!have_best || cost < best_cost) {
                // Allocate in pal_pool
                int pidx = -1;
                if (tid == 0u) {
                    uint slot = atomic_fetch_add_explicit(&counters[CNT_PAL_CURSOR], 1u, memory_order_relaxed);
                    if (slot < u.pal_pool_cap) pidx = int(slot);
                }
                pidx = simd_broadcast_first(pidx);
                if (pidx >= 0) {
                    have_best = true; best_cost = cost;
                    best_d.kind = B8_PALETTE; best_d.has_resid = 0u;
                    best_d.off_y[0] = pidx; best_d.rd_cost = cost;
                    if (tid == 0u) {
                        pal_pool[uint(pidx)].num_colors = ushort(pk);
                        pal_pool[uint(pidx)]._pad0 = 0u;
                        pal_pool[uint(pidx)]._pad1 = 0u;
                    }
                    if (tid < 8u) {
                        short3 c = (tid < pk) ? pal_c[tid] : short3(0, 0, 0);
                        pal_pool[uint(pidx)].colors_y[tid] = c.x;
                        pal_pool[uint(pidx)].colors_co[tid] = c.y;
                        pal_pool[uint(pidx)].colors_cg[tid] = c.z;
                    }
                    for (uint i = tid; i < 64u; i += 32u) {
                        uchar idx = pal_i[i];
                        pal_pool[uint(pidx)].indices[i] = idx;
                        short3 c = pal_c[idx];
                        tg_by[i] = c.x; tg_bco[i] = c.y; tg_bcg[i] = c.z;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    // 4. Branch on `!has_coarse` vs `has_coarse` (exact mirror of `codec.rs:6138-6301`)
    if (!has_coarse) {
        bool commit_p2 = false;
        if (have_best) {
            if (best_cost <= u.lambda * 10.0f) {
                commit_p2 = true;
            } else {
                short3 sc; float dummy_s;
                tg_mean_color_rect(cur_ycc, x0, y0, 8u, 8u, u, sc, dummy_s, tid);
                for (uint i = tid; i < 64u; i += 32u) { tg_py[i] = sc.x; tg_pco[i] = sc.y; tg_pcg[i] = sc.z; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ResidResult ir = tg_encode_resid_8(
                    tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, true, false, u, lut, counters, coeff_pool,
                    tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, tid
                );
                float intra_proxy = ir.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + 2.5f + ir.bits);
                commit_p2 = (best_cost <= intra_proxy * 1.02f);
            }
        }
        if (commit_p2) {
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_by, tid);
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_bco, tid);
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_bcg, tid);
            if (tid == 0u) {
                ready[bi] = 1u;
                b8_dec[bi] = best_d;
            }
        } else {
            if (tid == 0u) {
                ready[bi] = 0u;
                best_d.kind = B8_DEFERRED;
                best_d.rd_cost = 1e30f;
                b8_dec[bi] = best_d;
            }
        }
        return;
    }

    // `has_coarse == true`!
    if (is_odd) {
        bool fast_odd = have_best && (best_cost <= u.lambda * 12.0f) && (
            best_d.kind == B8_SKIP_ZERO || best_d.kind == B8_SKIP_GOLDEN
            || (best_d.kind == B8_INTER && best_d.has_resid == 0u)
            || (best_d.kind == B8_CACHE && best_d.has_resid == 0u)
        );
        if (fast_odd) {
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_by, tid);
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_bco, tid);
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_bcg, tid);
            if (tid == 0u) {
                ready[bi] = 1u;
                b8_dec[bi] = best_d;
            }
        } else {
            // Save Pass-2 candidate (if any) in b8_dec[bi] and push to wl_b8_odd!
            if (tid == 0u) {
                ready[bi] = 0u;
                if (!have_best) {
                    best_d.kind = B8_UNDECIDED;
                    best_d.rd_cost = 1e30f;
                }
                b8_dec[bi] = best_d;
                uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_ODD], 1u, memory_order_relaxed);
                wl_b8_odd[p] = bi;
            }
        }
        return;
    }

    // Even block with `has_coarse == true`: test top-2 COARSE_MODES and commit!
    uint best_m = INTRA_COARSE_SMOOTH;
    uint best_sad = 0xFFFFFFFFu;
    for (uint m = 0u; m < 6u; ++m) {
        tg_predict_coarse_block(coarse_y, u.bw, u.bh, 0u, x0, y0, 8u, m, tg_py, tid);
        uint sad = tg_plane_sad(tg_sy, tg_py, 64u, tid);
        if (sad < best_sad) { best_sad = sad; best_m = m; }
    }
    uint cands[2];
    if (best_m == INTRA_COARSE_FLAT || best_m == INTRA_COARSE_SMOOTH) {
        cands[0] = INTRA_COARSE_FLAT; cands[1] = INTRA_COARSE_SMOOTH;
    } else {
        cands[0] = INTRA_COARSE_SMOOTH; cands[1] = best_m;
    }
    for (uint ci = 0u; ci < 2u; ++ci) {
        uint mode = cands[ci];
        tg_predict_coarse_block(coarse_y,  u.bw, u.bh, 0u, x0, y0, 8u, mode, tg_py,  tid);
        tg_predict_coarse_block(coarse_co, u.bw, u.bh, 1u, x0, y0, 8u, mode, tg_pco, tid);
        tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, x0, y0, 8u, mode, tg_pcg, tid);
        ResidResult rr = tg_encode_resid_8(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, true, true, u, lut, counters, coeff_pool,
            tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, tid
        );
        float bits = sym_cost(lut, CTX_B8_MODE, 2u) + sym_cost(lut, CTX_INTRA_EVEN, mode) + rr.bits;
        float cost = rr.sse + u.lambda * bits;
        if (!have_best || cost < best_cost) {
            have_best = true; best_cost = cost;
            best_d.kind = B8_INTRA; best_d.param = uchar(mode); best_d.has_resid = 1u;
            best_d.tx_y = rr.tx_y; best_d.split_4x4 = rr.split_4x4; best_d.chroma_mode = rr.chroma_mode;
            best_d.off_y[0] = rr.off_y[0]; best_d.off_y[1] = rr.off_y[1];
            best_d.off_y[2] = rr.off_y[2]; best_d.off_y[3] = rr.off_y[3];
            best_d.off_co = rr.off_co; best_d.off_cg = rr.off_cg; best_d.rd_cost = cost;
            for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i]; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_by, tid);
    tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_bco, tid);
    tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_bcg, tid);
    if (tid == 0u) {
        ready[bi] = 1u;
        b8_dec[bi] = best_d;
    }
}

// ============================================================================================
// PASS 3A (!has_coarse): Deferred MB16 Intra + Even B8 Checkerboard Intra
// ============================================================================================

kernel void k_enc_prep_route_deferred(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint has_c = atomic_load_explicit(&counters[CNT_HAS_COARSE], memory_order_relaxed);
    uint n_mb = atomic_load_explicit(&counters[CNT_WL_MB16_ACTIVE], memory_order_relaxed);
    set_indirect(indirect, IND_ROUTE_DEFERRED, (has_c == 0u) ? ((n_mb + 63u) / 64u) : 0u);
}

kernel void k_enc_route_deferred(
    device const uint* wl_mb16_active [[buffer(0)]],
    device const GpuMb16Dec* mb16_dec [[buffer(1)]],
    device const GpuB8Dec* b8_dec [[buffer(2)]],
    device uint* wl_mb16_intra [[buffer(3)]],
    device uint* wl_b8_even_intra [[buffer(4)]],
    device uint* wl_b8_odd [[buffer(5)]],
    device atomic_uint* counters [[buffer(6)]],
    constant EncodeUniforms& u [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n_mb = atomic_load_explicit(&counters[CNT_WL_MB16_ACTIVE], memory_order_relaxed);
    if (gid >= n_mb) return;
    uint mi = wl_mb16_active[gid];
    if (mb16_dec[mi].kind != MB16_SPLIT8) return;
    uint my_g = mi / u.mb_cols;
    uint mx_g = mi % u.mb_cols;
    uint bx0 = mx_g * 2u;
    uint by0 = my_g * 2u;
    bool full_16 = (bx0 + 2u <= u.bw) && (by0 + 2u <= u.bh);

    uint def_cnt = 0u;
    for (uint dy = 0u; dy < 2u; ++dy) {
        if (by0 + dy >= u.bh) continue;
        for (uint dx = 0u; dx < 2u; ++dx) {
            if (bx0 + dx >= u.bw) continue;
            uint bi = (by0 + dy) * u.bw + (bx0 + dx);
            if (b8_dec[bi].kind == B8_DEFERRED) def_cnt += 1u;
        }
    }
    if (def_cnt == 0u) return;
    if (full_16 && def_cnt == 4u) {
        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_MB16_INTRA], 1u, memory_order_relaxed);
        wl_mb16_intra[p] = mi;
    } else {
        for (uint dy = 0u; dy < 2u; ++dy) {
            if (by0 + dy >= u.bh) continue;
            for (uint dx = 0u; dx < 2u; ++dx) {
                if (bx0 + dx >= u.bw) continue;
                uint bx = bx0 + dx;
                uint by = by0 + dy;
                uint bi = by * u.bw + bx;
                if (b8_dec[bi].kind == B8_DEFERRED) {
                    if (((bx + by) & 1u) != 0u) {
                        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_ODD], 1u, memory_order_relaxed);
                        wl_b8_odd[p] = bi;
                    } else {
                        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_EVEN_INTRA], 1u, memory_order_relaxed);
                        wl_b8_even_intra[p] = bi;
                    }
                }
            }
        }
    }
}

kernel void k_enc_prep_pass3a_mb16(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint n = atomic_load_explicit(&counters[CNT_WL_MB16_INTRA], memory_order_relaxed);
    set_indirect(indirect, IND_PASS3A_MB16, n);
}

// Pass 3A: 16x16 4-sided border Intra (reads ONLY frozen Pass-2 recon+ready; does NOT set ready yet!)
kernel void k_enc_pass3a_mb16(
    device const short* cur_ycc [[buffer(0)]],
    device short* recon_dpb [[buffer(1)]],
    device const uchar* ready [[buffer(2)]],
    device GpuMb16Dec* mb16_dec [[buffer(3)]],
    device const uint* wl_mb16_intra [[buffer(4)]],
    device uint* wl_mb16_accepted [[buffer(5)]],
    device uint* wl_b8_even_intra [[buffer(6)]],
    device uint* wl_b8_odd [[buffer(7)]],
    device short* coeff_pool [[buffer(8)]],
    device atomic_uint* counters [[buffer(9)]],
    constant EncodeUniforms& u [[buffer(10)]],
    constant CostLut& lut [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint mi = wl_mb16_intra[tgid];
    uint my_g = mi / u.mb_cols;
    uint mx_g = mi % u.mb_cols;
    uint bx0 = mx_g * 2u;
    uint by0 = my_g * 2u;
    uint x0 = bx0 * 8u;
    uint y0 = by0 * 8u;

    threadgroup short tg_sy[256], tg_sco[256], tg_scg[256];
    threadgroup short tg_py[256], tg_pco[256], tg_pcg[256];
    threadgroup short tg_oy[256], tg_oco[256], tg_ocg[256];
    threadgroup short tg_by[256], tg_bco[256], tg_bcg[256];
    threadgroup short tg_res[256], tg_q[256], tg_rec[256], tg_bq[256];
    threadgroup short tg_small[64];
    threadgroup int   tg_raw[256], tg_tmp[256];
    threadgroup uchar tg_mag[256];
    threadgroup CheckerBordersTG cb_y, cb_co, cb_cg;

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 16u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 16u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 16u, tg_scg, tid);

    device const short* rec_y  = recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u);
    device const short* rec_co = recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u);
    device const short* rec_cg = recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u);
    tg_gather_checker_borders(rec_y,  u.width, u.height, ready, u.bw, u.bh, bx0, by0, 16u, 128, cb_y,  tid);
    tg_gather_checker_borders(rec_co, u.width, u.height, ready, u.bw, u.bh, bx0, by0, 16u, 0,   cb_co, tid);
    tg_gather_checker_borders(rec_cg, u.width, u.height, ready, u.bw, u.bh, bx0, by0, 16u, 0,   cb_cg, tid);

    // Pick top-2 CHECKER_MODES (6..11) by luma SAD
    uint m0 = INTRA_CHECKER_PLANAR, m1 = INTRA_CHECKER_DC;
    uint sad0 = 0xFFFFFFFFu, sad1 = 0xFFFFFFFFu;
    for (uint m = 6u; m < 12u; ++m) {
        tg_predict_checker_nxn(cb_y, 0u, m, tg_py, tid);
        uint s = tg_plane_sad(tg_sy, tg_py, 256u, tid);
        if (s < sad0) { sad1 = sad0; m1 = m0; sad0 = s; m0 = m; }
        else if (s < sad1) { sad1 = s; m1 = m; }
    }

    uint cands[2] = { m0, m1 };
    float best_cost = 1e30f;
    uint best_mode = m0;
    ResidResult best_rr;
    best_rr.tx_y = 0u; best_rr.split_4x4 = 0u; best_rr.chroma_mode = 0u; best_rr._pad = 0u;
    best_rr.off_y[0] = -1; best_rr.off_y[1] = -1; best_rr.off_y[2] = -1; best_rr.off_y[3] = -1;
    best_rr.off_co = -1; best_rr.off_cg = -1; best_rr.sse = 0.0f; best_rr.bits = 0.0f;

    for (uint ci = 0u; ci < 2u; ++ci) {
        uint mode = cands[ci];
        tg_predict_checker_nxn(cb_y,  0u, mode, tg_py,  tid);
        tg_predict_checker_nxn(cb_co, 1u, mode, tg_pco, tid);
        tg_predict_checker_nxn(cb_cg, 2u, mode, tg_pcg, tid);
        ResidResult rr = tg_encode_resid_16(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, true, true, u, lut, counters, coeff_pool,
            tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_small, tg_raw, tg_tmp, tg_mag, tid
        );
        float bits = sym_cost(lut, CTX_MB16_MODE, 2u) + sym_cost(lut, CTX_INTRA_EVEN, mode - 6u) + rr.bits;
        float cost = rr.sse + u.lambda * bits;
        if (cost < best_cost) {
            best_cost = cost;
            best_mode = mode;
            best_rr = rr;
            for (uint i = tid; i < 256u; i += 32u) {
                tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    bool accept_16 = (best_cost <= u.lambda * 14.0f);
    if (!accept_16) {
        // 4x8x8 CheckerPlanar split check (matches `codec.rs:6494-6585`)
        threadgroup short* sy8   = tg_py;
        threadgroup short* sco8  = tg_py + 64;
        threadgroup short* scg8  = tg_py + 128;
        threadgroup short* py8   = tg_pco;
        threadgroup short* pco8  = tg_pco + 64;
        threadgroup short* pcg8  = tg_pco + 128;
        threadgroup short* oy8   = tg_oy;
        threadgroup short* oco8  = tg_oy + 64;
        threadgroup short* ocg8  = tg_oy + 128;
        threadgroup short* cand8 = tg_res + 64;

        float split_c = u.lambda * sym_cost(lut, CTX_MB16_MODE, 4u);
        for (uint qy = 0u; qy < 2u && split_c <= best_cost * 1.02f; ++qy) {
            for (uint qx = 0u; qx < 2u && split_c <= best_cost * 1.02f; ++qx) {
                uint qbx = bx0 + qx;
                uint qby = by0 + qy;
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, qbx * 8u, qby * 8u, 8u, sy8, tid);
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, qbx * 8u, qby * 8u, 8u, sco8, tid);
                tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, qbx * 8u, qby * 8u, 8u, scg8, tid);
                tg_gather_checker_borders(rec_y,  u.width, u.height, ready, u.bw, u.bh, qbx, qby, 8u, 128, cb_y,  tid);
                tg_gather_checker_borders(rec_co, u.width, u.height, ready, u.bw, u.bh, qbx, qby, 8u, 0,   cb_co, tid);
                tg_gather_checker_borders(rec_cg, u.width, u.height, ready, u.bw, u.bh, qbx, qby, 8u, 0,   cb_cg, tid);
                tg_predict_checker_nxn(cb_y,  0u, INTRA_CHECKER_PLANAR, py8,  tid);
                tg_predict_checker_nxn(cb_co, 1u, INTRA_CHECKER_PLANAR, pco8, tid);
                tg_predict_checker_nxn(cb_cg, 2u, INTRA_CHECKER_PLANAR, pcg8, tid);
                ResidResult r8 = tg_encode_resid_8(
                    sy8, sco8, scg8, py8, pco8, pcg8, true, false, u, lut, counters, coeff_pool,
                    oy8, oco8, ocg8, tg_res, tg_q, tg_rec, tg_bq, cand8, tg_small, tg_raw, tg_tmp, tg_mag, tid
                );
                split_c += r8.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + 2.0f + r8.bits);
            }
        }
        accept_16 = (best_cost <= split_c * 1.02f);
    }

    if (accept_16) {
        // Write pixels to cur_recon (safe: ready[bx0..+2, by0..+2] is still 0 so no Pass-3A peer reads us!)
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 16u, tg_by, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 16u, tg_bco, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 16u, tg_bcg, tid);
        if (tid == 0u) {
            GpuMb16Dec d;
            d.kind = MB16_INTRA; d.param = uchar(best_mode); d.has_resid = 1u;
            d.tx_y = best_rr.tx_y; d.chroma_mode = best_rr.chroma_mode; d._pad0 = 0u;
            d.mv_dx_q = 0; d.mv_dy_q = 0; d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0;
            d.off_y = best_rr.off_y[0]; d.off_co = best_rr.off_co; d.off_cg = best_rr.off_cg; d._pad1 = 0u;
            mb16_dec[mi] = d;
            uint p = atomic_fetch_add_explicit(&counters[CNT_PASS3A_MB16_ACC], 1u, memory_order_relaxed);
            wl_mb16_accepted[p] = mi;
        }
    } else {
        if (tid == 0u) {
            for (uint dy = 0u; dy < 2u; ++dy) {
                for (uint dx = 0u; dx < 2u; ++dx) {
                    uint bx = bx0 + dx, by = by0 + dy;
                    uint bi = by * u.bw + bx;
                    if (((bx + by) & 1u) != 0u) {
                        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_ODD], 1u, memory_order_relaxed);
                        wl_b8_odd[p] = bi;
                    } else {
                        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_EVEN_INTRA], 1u, memory_order_relaxed);
                        wl_b8_even_intra[p] = bi;
                    }
                }
            }
        }
    }
}

kernel void k_enc_prep_pass3a_even8(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint ne = atomic_load_explicit(&counters[CNT_WL_B8_EVEN_INTRA], memory_order_relaxed);
    uint nm = atomic_load_explicit(&counters[CNT_PASS3A_MB16_ACC], memory_order_relaxed);
    set_indirect(indirect, IND_PASS3A_EVEN8, ne);
    set_indirect(indirect, IND_PASS3A_MARK_READY, (ne + nm + 63u) / 64u);
}

kernel void k_enc_pass3a_even8(
    device const short* cur_ycc [[buffer(0)]],
    device short* recon_dpb [[buffer(1)]],
    device const uchar* ready [[buffer(2)]],
    device GpuB8Dec* b8_dec [[buffer(3)]],
    device const uint* wl_b8_even_intra [[buffer(4)]],
    device short* coeff_pool [[buffer(5)]],
    device atomic_uint* counters [[buffer(6)]],
    constant EncodeUniforms& u [[buffer(7)]],
    constant CostLut& lut [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint bi = wl_b8_even_intra[tgid];
    uint by = bi / u.bw;
    uint bx = bi % u.bw;
    uint x0 = bx * 8u;
    uint y0 = by * 8u;

    threadgroup short tg_sy[64], tg_sco[64], tg_scg[64];
    threadgroup short tg_py[64], tg_pco[64], tg_pcg[64];
    threadgroup short tg_oy[64], tg_oco[64], tg_ocg[64];
    threadgroup short tg_by[64], tg_bco[64], tg_bcg[64];
    threadgroup short tg_res[64], tg_q[64], tg_rec[64], tg_bq[64], tg_cand[64];
    threadgroup short tg_small[16];
    threadgroup int   tg_raw[64], tg_tmp[64];
    threadgroup uchar tg_mag[64];
    threadgroup CheckerBordersTG cb_y, cb_co, cb_cg;

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 8u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 8u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 8u, tg_scg, tid);

    device const short* rec_y  = recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u);
    device const short* rec_co = recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u);
    device const short* rec_cg = recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u);
    tg_gather_checker_borders(rec_y,  u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, 128, cb_y,  tid);
    tg_gather_checker_borders(rec_co, u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, 0,   cb_co, tid);
    tg_gather_checker_borders(rec_cg, u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, 0,   cb_cg, tid);

    uint m0 = INTRA_CHECKER_PLANAR, m1 = INTRA_CHECKER_DC;
    uint sad0 = 0xFFFFFFFFu, sad1 = 0xFFFFFFFFu;
    for (uint m = 6u; m < 12u; ++m) {
        tg_predict_checker_nxn(cb_y, 0u, m, tg_py, tid);
        uint s = tg_plane_sad(tg_sy, tg_py, 64u, tid);
        if (s < sad0) { sad1 = sad0; m1 = m0; sad0 = s; m0 = m; }
        else if (s < sad1) { sad1 = s; m1 = m; }
    }

    uint cands[2] = { m0, m1 };
    float best_cost = 1e30f;
    uint best_mode = m0;
    ResidResult best_rr;
    best_rr.tx_y = 0u; best_rr.split_4x4 = 0u; best_rr.chroma_mode = 0u; best_rr._pad = 0u;
    best_rr.off_y[0] = -1; best_rr.off_y[1] = -1; best_rr.off_y[2] = -1; best_rr.off_y[3] = -1;
    best_rr.off_co = -1; best_rr.off_cg = -1; best_rr.sse = 0.0f; best_rr.bits = 0.0f;

    for (uint ci = 0u; ci < 2u; ++ci) {
        uint mode = cands[ci];
        tg_predict_checker_nxn(cb_y,  0u, mode, tg_py,  tid);
        tg_predict_checker_nxn(cb_co, 1u, mode, tg_pco, tid);
        tg_predict_checker_nxn(cb_cg, 2u, mode, tg_pcg, tid);
        ResidResult rr = tg_encode_resid_8(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, true, true, u, lut, counters, coeff_pool,
            tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, tid
        );
        float bits = sym_cost(lut, CTX_B8_MODE, 2u) + sym_cost(lut, CTX_INTRA_EVEN, mode - 6u) + rr.bits;
        float cost = rr.sse + u.lambda * bits;
        if (cost < best_cost) {
            best_cost = cost; best_mode = mode; best_rr = rr;
            for (uint i = tid; i < 64u; i += 32u) {
                tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_by, tid);
    tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_bco, tid);
    tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_bcg, tid);
    if (tid == 0u) {
        GpuB8Dec d;
        d.kind = B8_INTRA; d.param = uchar(best_mode); d.has_resid = 1u;
        d.tx_y = best_rr.tx_y; d.split_4x4 = best_rr.split_4x4; d.chroma_mode = best_rr.chroma_mode;
        d.mv_dx = 0; d.mv_dy = 0; d._pad = 0u;
        d.off_y[0] = best_rr.off_y[0]; d.off_y[1] = best_rr.off_y[1];
        d.off_y[2] = best_rr.off_y[2]; d.off_y[3] = best_rr.off_y[3];
        d.off_co = best_rr.off_co; d.off_cg = best_rr.off_cg; d.rd_cost = best_cost;
        b8_dec[bi] = d;
    }
}

kernel void k_enc_pass3a_mark_ready(
    device const uint* wl_b8_even_intra [[buffer(0)]],
    device const uint* wl_mb16_accepted [[buffer(1)]],
    device uchar* ready [[buffer(2)]],
    device atomic_uint* counters [[buffer(3)]],
    constant EncodeUniforms& u [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint ne = atomic_load_explicit(&counters[CNT_WL_B8_EVEN_INTRA], memory_order_relaxed);
    if (gid < ne) {
        ready[wl_b8_even_intra[gid]] = 1u;
    } else {
        uint idx = gid - ne;
        uint nm = atomic_load_explicit(&counters[CNT_PASS3A_MB16_ACC], memory_order_relaxed);
        if (idx < nm) {
            uint mi = wl_mb16_accepted[idx];
            uint bx0 = (mi % u.mb_cols) * 2u;
            uint by0 = (mi / u.mb_cols) * 2u;
            for (uint dy = 0u; dy < 2u; ++dy) {
                for (uint dx = 0u; dx < 2u; ++dx) {
                    if (by0 + dy < u.bh && bx0 + dx < u.bw) {
                        ready[(by0 + dy) * u.bw + (bx0 + dx)] = 1u;
                    }
                }
            }
        }
    }
}

// ============================================================================================
// PASS 3B: Odd 8x8 Checkerboard 4-Sided Boundary Intra (Depth 2)
// ============================================================================================

kernel void k_enc_prep_pass3b(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint n = atomic_load_explicit(&counters[CNT_WL_B8_ODD], memory_order_relaxed);
    set_indirect(indirect, IND_PASS3B_ODD8, n);
}

// Bit-exact reconstruction of a saved Pass-2 B8 candidate (Skip/Inter/Cache/Palette) into cur_recon
inline void tg_reconstruct_saved_b8_pass2(
    GpuB8Dec d,
    uint x0,
    uint y0,
    device short* recon_dpb,
    device const short* cache_buf,
    device const short* coeff_pool,
    device const GpuPalettePayload* pal_pool,
    constant EncodeUniforms& u,
    threadgroup short* tg_pred,
    threadgroup short* tg_res,
    threadgroup short* tg_small,
    threadgroup int*   tg_dq,
    threadgroup int*   tg_tmp,
    uint tid
) {
    if (d.kind == B8_SKIP_ZERO) {
        tg_copy_rect_recon(recon_dpb, u.prev0_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 8u, u, tid);
        return;
    }
    if (d.kind == B8_SKIP_GOLDEN) {
        tg_copy_rect_recon(recon_dpb, u.golden_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 8u, u, tid);
        return;
    }
    if (d.kind == B8_PALETTE) {
        device const GpuPalettePayload& p = pal_pool[uint(d.off_y[0])];
        uint max_r = (y0 < u.height) ? min(8u, u.height - y0) : 0u;
        uint max_c = (x0 < u.width)  ? min(8u, u.width - x0)  : 0u;
        uint total = max_r * max_c;
        device short* dy  = recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u);
        device short* dco = recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u);
        device short* dcg = recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u);
        for (uint i = tid; i < total; i += 32u) {
            uint r = i / max_c, c = i % max_c;
            uchar idx = p.indices[r * 8u + c];
            uint dst_i = (y0 + r) * u.width + (x0 + c);
            dy[dst_i]  = p.colors_y[idx];
            dco[dst_i] = p.colors_co[idx];
            dcg[dst_i] = p.colors_cg[idx];
        }
        return;
    }
    // B8_INTER or B8_CACHE
    uint ridx = 0u; int vx = 0, vy = 0;
    if (d.kind == B8_INTER) {
        resolve_mv(uint(d.param), int(d.mv_dx), int(d.mv_dy), u, ridx, vx, vy);
    }
    for (uint pl = 0u; pl < 3u; ++pl) {
        if (d.kind == B8_INTER) {
            device const short* rp = recon_plane_ro(recon_dpb, u.slot_recon_idx[ridx], pl, u);
            tg_mc_block_qpel(rp, u.width, u.height, x0, y0, 8u, vx, vy, pl, tg_pred, tg_tmp, tid);
        } else {
            device const short* cb = cache_buf + uint(d.mv_dx) * 192u + pl * 64u;
            for (uint i = tid; i < 64u; i += 32u) tg_pred[i] = cb[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device short* dst_p = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
        if (d.has_resid == 0u) {
            tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 8u, tg_pred, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        if (pl == 0u) {
            if (d.split_4x4 != 0u) {
                for (uint sb = 0u; sb < 4u; ++sb) {
                    uint sy = sb >> 1, sx = sb & 1u;
                    int off = d.off_y[sb];
                    if (off >= 0) {
                        tg_dequant_and_inv_tx_2d(coeff_pool + off, 4u, uint(d.tx_y), u.qstep, tg_small, tg_dq, tg_tmp, tid);
                        if (tid < 16u) {
                            tg_res[(sy * 4u + (tid >> 2)) * 8u + (sx * 4u + (tid & 3u))] = tg_small[tid];
                        }
                    } else if (tid < 16u) {
                        tg_res[(sy * 4u + (tid >> 2)) * 8u + (sx * 4u + (tid & 3u))] = 0;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (d.off_y[0] >= 0) {
                tg_dequant_and_inv_tx_2d(coeff_pool + d.off_y[0], 8u, uint(d.tx_y), u.qstep, tg_res, tg_dq, tg_tmp, tid);
            } else {
                for (uint i = tid; i < 64u; i += 32u) tg_res[i] = 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint i = tid; i < 64u; i += 32u) tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), 0, 255));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 8u, tg_res, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (d.chroma_mode == uchar(CHROMA_ZERO)) {
                tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 8u, tg_pred, tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            int off = (pl == 1u) ? d.off_co : d.off_cg;
            if (d.chroma_mode == uchar(CHROMA_SUB420)) {
                int q420 = chroma_qstep_420_for(u.chroma_qstep);
                if (off >= 0) {
                    tg_dequant_and_inv_tx_2d(coeff_pool + off, 4u, TX_DCT_DCT, q420, tg_small, tg_dq, tg_tmp, tid);
                } else {
                    for (uint i = tid; i < 16u; i += 32u) tg_small[i] = 0;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                tg_upsample_2x_bilinear(tg_small, 4u, tg_res, tg_tmp, tid);
            } else {
                uint ctx_c = (uint(d.tx_y) == TX_IDTX) ? TX_IDTX : TX_DCT_DCT;
                if (off >= 0) {
                    tg_dequant_and_inv_tx_2d(coeff_pool + off, 8u, ctx_c, u.chroma_qstep, tg_res, tg_dq, tg_tmp, tid);
                } else {
                    for (uint i = tid; i < 64u; i += 32u) tg_res[i] = 0;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            for (uint i = tid; i < 64u; i += 32u) tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), -255, 255));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 8u, tg_res, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void k_enc_pass3b_odd8(
    device const short* cur_ycc [[buffer(0)]],
    device short* recon_dpb [[buffer(1)]],
    device const short* coarse_y [[buffer(2)]],
    device const short* coarse_co [[buffer(3)]],
    device const short* coarse_cg [[buffer(4)]],
    device uchar* ready [[buffer(5)]],
    device GpuB8Dec* b8_dec [[buffer(6)]],
    device const uint* wl_b8_odd [[buffer(7)]],
    device const short* cache_buf [[buffer(8)]],
    device short* coeff_pool [[buffer(9)]],
    device const GpuPalettePayload* pal_pool [[buffer(10)]],
    device atomic_uint* counters [[buffer(11)]],
    constant EncodeUniforms& u [[buffer(12)]],
    constant CostLut& lut [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint bi = wl_b8_odd[tgid];
    uint by = bi / u.bw;
    uint bx = bi % u.bw;
    uint x0 = bx * 8u;
    uint y0 = by * 8u;
    bool has_coarse = (atomic_load_explicit(&counters[CNT_HAS_COARSE], memory_order_relaxed) != 0u);

    threadgroup short tg_sy[64], tg_sco[64], tg_scg[64];
    threadgroup short tg_py[64], tg_pco[64], tg_pcg[64];
    threadgroup short tg_oy[64], tg_oco[64], tg_ocg[64];
    threadgroup short tg_by[64], tg_bco[64], tg_bcg[64];
    threadgroup short tg_res[64], tg_q[64], tg_rec[64], tg_bq[64], tg_cand[64];
    threadgroup short tg_small[16];
    threadgroup int   tg_raw[64], tg_tmp[120];
    threadgroup uchar tg_mag[64];
    threadgroup CheckerBordersTG cb_y, cb_co, cb_cg;

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 8u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 8u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 8u, tg_scg, tid);

    GpuB8Dec saved = b8_dec[bi];
    bool have_saved = (saved.kind != B8_UNDECIDED && saved.kind != B8_DEFERRED);
    float best_cost = have_saved ? saved.rd_cost : 1e30f;
    bool intra_won = false;
    GpuB8Dec best_d = saved;

    short cy_dc  = has_coarse ? short(sample_coarse(coarse_y,  u.bw, u.bh, int(bx), int(by))) : short(128);
    short cco_dc = has_coarse ? short(sample_coarse(coarse_co, u.bw, u.bh, int(bx), int(by))) : short(0);
    short ccg_dc = has_coarse ? short(sample_coarse(coarse_cg, u.bw, u.bh, int(bx), int(by))) : short(0);

    device const short* rec_y  = recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u);
    device const short* rec_co = recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u);
    device const short* rec_cg = recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u);
    tg_gather_checker_borders(rec_y,  u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, cy_dc,  cb_y,  tid);
    tg_gather_checker_borders(rec_co, u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, cco_dc, cb_co, tid);
    tg_gather_checker_borders(rec_cg, u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, ccg_dc, cb_cg, tid);

    bool any_avail = (cb_y.has_top | cb_y.has_bot | cb_y.has_left | cb_y.has_right) != 0u;
    uint m0 = has_coarse ? INTRA_COARSE_SMOOTH : INTRA_CHECKER_PLANAR;
    uint m1 = has_coarse ? INTRA_COARSE_FLAT   : INTRA_CHECKER_DC;
    uint sad0 = 0xFFFFFFFFu, sad1 = 0xFFFFFFFFu;

    if (has_coarse) {
        for (uint m = 0u; m < 6u; ++m) {
            tg_predict_coarse_block(coarse_y, u.bw, u.bh, 0u, x0, y0, 8u, m, tg_py, tid);
            uint s = tg_plane_sad(tg_sy, tg_py, 64u, tid);
            if (s < sad0) { sad1 = sad0; m1 = m0; sad0 = s; m0 = m; }
            else if (s < sad1) { sad1 = s; m1 = m; }
        }
        if ((u.enable_flags & EF_CHECKERBOARD) != 0u && any_avail) {
            for (uint m = 6u; m < 12u; ++m) {
                tg_predict_checker_nxn(cb_y, 0u, m, tg_py, tid);
                uint s = tg_plane_sad(tg_sy, tg_py, 64u, tid);
                if (s < sad0) { sad1 = sad0; m1 = m0; sad0 = s; m0 = m; }
                else if (s < sad1) { sad1 = s; m1 = m; }
            }
        }
    } else {
        for (uint m = 6u; m < 12u; ++m) {
            tg_predict_checker_nxn(cb_y, 0u, m, tg_py, tid);
            uint s = tg_plane_sad(tg_sy, tg_py, 64u, tid);
            if (s < sad0) { sad1 = sad0; m1 = m0; sad0 = s; m0 = m; }
            else if (s < sad1) { sad1 = s; m1 = m; }
        }
    }

    uint cands[2] = { m0, m1 };
    for (uint ci = 0u; ci < 2u; ++ci) {
        uint mode = cands[ci];
        if (mode >= 6u) {
            tg_predict_checker_nxn(cb_y,  0u, mode, tg_py,  tid);
            tg_predict_checker_nxn(cb_co, 1u, mode, tg_pco, tid);
            tg_predict_checker_nxn(cb_cg, 2u, mode, tg_pcg, tid);
        } else {
            tg_predict_coarse_block(coarse_y,  u.bw, u.bh, 0u, x0, y0, 8u, mode, tg_py,  tid);
            tg_predict_coarse_block(coarse_co, u.bw, u.bh, 1u, x0, y0, 8u, mode, tg_pco, tid);
            tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, x0, y0, 8u, mode, tg_pcg, tid);
        }
        ResidResult rr = tg_encode_resid_8(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, true, true, u, lut, counters, coeff_pool,
            tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, tid
        );
        float mbits = has_coarse ? sym_cost(lut, CTX_INTRA_ODD, mode) : sym_cost(lut, CTX_INTRA_EVEN, mode - 6u);
        float cost = rr.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + mbits + rr.bits);
        if ((!have_saved && !intra_won) || cost < best_cost) {
            best_cost = cost;
            intra_won = true;
            best_d.kind = B8_INTRA; best_d.param = uchar(mode); best_d.has_resid = 1u;
            best_d.tx_y = rr.tx_y; best_d.split_4x4 = rr.split_4x4; best_d.chroma_mode = rr.chroma_mode;
            best_d.mv_dx = 0; best_d.mv_dy = 0;
            best_d.off_y[0] = rr.off_y[0]; best_d.off_y[1] = rr.off_y[1];
            best_d.off_y[2] = rr.off_y[2]; best_d.off_y[3] = rr.off_y[3];
            best_d.off_co = rr.off_co; best_d.off_cg = rr.off_cg; best_d.rd_cost = cost;
            for (uint i = tid; i < 64u; i += 32u) {
                tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (intra_won) {
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_by, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_bco, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_bcg, tid);
        if (tid == 0u) {
            ready[bi] = 1u;
            b8_dec[bi] = best_d;
        }
    } else {
        // Saved Pass-2 candidate won: reconstruct it bit-exactly into cur_recon!
        tg_reconstruct_saved_b8_pass2(
            saved, x0, y0, recon_dpb, cache_buf, coeff_pool, pal_pool, u,
            tg_py, tg_res, tg_small, tg_raw, tg_tmp, tid
        );
        if (tid == 0u) ready[bi] = 1u;
    }
}

// ============================================================================================
// PASS 4: Key-Frame & Inter-Frame Parallel 2-Phase IBC Commit
// ============================================================================================

kernel void k_enc_prep_pass4_key(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint n = atomic_load_explicit(&counters[CNT_WL_B8_IBC], memory_order_relaxed);
    set_indirect(indirect, IND_PASS4_IBC, n);
}

kernel void k_enc_key_ibc_commit(
    device const short* cur_ycc [[buffer(0)]],
    device short* recon_dpb [[buffer(1)]],
    device GpuB8Dec* b8_dec [[buffer(2)]],
    device const uint* wl_b8_ibc [[buffer(3)]],
    device const atomic_uint* ibc_mv_freq [[buffer(4)]],
    device short* coeff_pool [[buffer(5)]],
    device atomic_uint* counters [[buffer(6)]],
    constant EncodeUniforms& u [[buffer(7)]],
    constant CostLut& lut [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint bi = wl_b8_ibc[tgid];
    uint by = bi / u.bw;
    uint bx = bi % u.bw;
    uint x0 = bx * 8u;
    uint y0 = by * 8u;

    GpuB8Dec d = b8_dec[bi];
    int dx = int(d.mv_dx);
    int dy = int(d.mv_dy);
    uint sx = uint(int(x0) + dx);
    uint sy = uint(int(y0) + dy);

    threadgroup short tg_sy[64], tg_sco[64], tg_scg[64];
    threadgroup short tg_py[64], tg_pco[64], tg_pcg[64];
    threadgroup short tg_oy[64], tg_oco[64], tg_ocg[64];
    threadgroup short tg_res[64], tg_q[64], tg_rec[64], tg_bq[64], tg_cand[64];
    threadgroup short tg_small[16];
    threadgroup int   tg_raw[64], tg_tmp[64];
    threadgroup uchar tg_mag[64];

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 8u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 8u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 8u, tg_scg, tid);

    // Read strictly from finished Pass 2/3A/3B `cur_recon` (disjoint anchor blocks!)
    tg_read_block_plane(recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, sx, sy, 8u, tg_py, tid);
    tg_read_block_plane(recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, sx, sy, 8u, tg_pco, tid);
    tg_read_block_plane(recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, sx, sy, 8u, tg_pcg, tid);

    uint freq = atomic_load_explicit(&ibc_mv_freq[ibc_mv_hash(dx, dy)], memory_order_relaxed);
    float mv_bits = sym_cost(lut, CTX_B8_MODE, 3u) + ((freq >= 2u)
        ? (sym_cost(lut, CTX_IBC_PAL_IDX, 0u) + 2.0f)
        : (sym_cost(lut, CTX_IBC_PAL_IDX, IBC_CUSTOM_IDX) + cost_mv_comp_lut(lut, dx) + cost_mv_comp_lut(lut, dy)));
    float sse_nr = tg_plane_sse(tg_sy, tg_py, 64u, tid)
                 + tg_plane_sse(tg_sco, tg_pco, 64u, tid) * W_CO
                 + tg_plane_sse(tg_scg, tg_pcg, 64u, tid) * W_CG;
    float cost_nr = sse_nr + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u));

    bool use_resid = false;
    ResidResult rr;
    rr.tx_y = 0u; rr.split_4x4 = 0u; rr.chroma_mode = 0u; rr._pad = 0u;
    rr.off_y[0] = -1; rr.off_y[1] = -1; rr.off_y[2] = -1; rr.off_y[3] = -1;
    rr.off_co = -1; rr.off_cg = -1; rr.sse = sse_nr; rr.bits = 0.0f;

    if (sse_nr > u.lambda * 1.5f) {
        rr = tg_encode_resid_8(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, false, true, u, lut, counters, coeff_pool,
            tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, tid
        );
        float cost_r = rr.sse + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits);
        if (cost_r < cost_nr) {
            use_resid = true;
        }
    }

    if (use_resid) {
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_oy, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_oco, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_ocg, tid);
    } else {
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_py, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_pco, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_pcg, tid);
    }

    if (tid == 0u) {
        d.kind = B8_IBC;
        d.has_resid = use_resid ? 1u : 0u;
        d.tx_y = rr.tx_y; d.split_4x4 = rr.split_4x4; d.chroma_mode = rr.chroma_mode;
        d.off_y[0] = rr.off_y[0]; d.off_y[1] = rr.off_y[1];
        d.off_y[2] = rr.off_y[2]; d.off_y[3] = rr.off_y[3];
        d.off_co = rr.off_co; d.off_cg = rr.off_cg;
        b8_dec[bi] = d;
    }
}

// --- Inter-Frame Pass 4 O(1) Pin-Drop IBC ---

inline bool is_b8_intra_at(
    device const GpuSb32Dec* sb32_dec,
    device const GpuMb16Dec* mb16_dec,
    device const GpuB8Dec* b8_dec,
    uint nx,
    uint ny,
    constant EncodeUniforms& u
) {
    uint nsb = (ny >> 2) * u.sb_cols + (nx >> 2);
    if (sb32_dec[nsb].kind != SB32_SPLIT16) return false;
    uint nmi = (ny >> 1) * u.mb_cols + (nx >> 1);
    if (mb16_dec[nmi].kind != MB16_SPLIT8) return false;
    return b8_dec[ny * u.bw + nx].kind == B8_INTRA;
}

kernel void k_enc_inter_ibc_elig(
    device const short* cur_ycc [[buffer(0)]],
    device const GpuSb32Dec* sb32_dec [[buffer(1)]],
    device const GpuMb16Dec* mb16_dec [[buffer(2)]],
    device const GpuB8Dec* b8_dec [[buffer(3)]],
    device uchar* ibc_elig [[buffer(4)]],
    device uchar* row_near [[buffer(5)]],
    device uint* wl_b8_ibc_elig [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant EncodeUniforms& u [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint bx = gid.x;
    uint by = gid.y;
    if (bx >= u.bw || by >= u.bh) return;
    uint bi = by * u.bw + bx;
    ibc_elig[bi] = 0u;

    // Must actually belong to a Split16 -> Split8 B8_INTRA block!
    uint sb_idx = (by >> 2) * u.sb_cols + (bx >> 2);
    if (sb32_dec[sb_idx].kind != SB32_SPLIT16) return;
    uint mi = (by >> 1) * u.mb_cols + (bx >> 1);
    if (mb16_dec[mi].kind != MB16_SPLIT8) return;
    if (b8_dec[bi].kind != B8_INTRA) return;

    uint x0 = bx * 8u, y0 = by * 8u;
    if (x0 + 8u > u.width || y0 + 8u > u.height) return;

    // Even Intra8 is only safe to convert to IBC if NO 4-neighbor is an Odd Intra8!
    bool is_odd = (((bx + by) & 1u) != 0u);
    if (!is_odd) {
        if ((bx > 0u && is_b8_intra_at(sb32_dec, mb16_dec, b8_dec, bx - 1u, by, u))
            || (bx + 1u < u.bw && is_b8_intra_at(sb32_dec, mb16_dec, b8_dec, bx + 1u, by, u))
            || (by > 0u && is_b8_intra_at(sb32_dec, mb16_dec, b8_dec, bx, by - 1u, u))
            || (by + 1u < u.bh && is_b8_intra_at(sb32_dec, mb16_dec, b8_dec, bx, by + 1u, u))) {
            return;
        }
    }

    device const short* py  = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* pco = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* pcg = ycc_plane_ro(cur_ycc, 2u, u);
    if (!has_contrast_ycc_8x8(py, pco, pcg, u.width, x0, y0, 20)) return;

    ibc_elig[bi] = 1u;
    uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_IBC_ELIG], 1u, memory_order_relaxed);
    wl_b8_ibc_elig[p] = bi;
    uint r0 = (by > 8u) ? (by - 8u) : 0u;
    uint r1 = min(by + 6u, u.bh - 1u);
    for (uint r = r0; r <= r1; ++r) row_near[r] = 1u;
}

kernel void k_enc_prep_inter_ibc(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    constant EncodeUniforms& u [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint n = atomic_load_explicit(&counters[CNT_WL_B8_IBC_ELIG], memory_order_relaxed);
    if (n >= 2u) {
        set_indirect(indirect, IND_INTER_IBC_HASH, (u.bw * u.bh + 63u) / 64u);
        set_indirect(indirect, IND_INTER_IBC_QUERY, (n + 63u) / 64u);
        set_indirect(indirect, IND_INTER_IBC_COMMIT, n);
    } else {
        set_indirect(indirect, IND_INTER_IBC_HASH, 0u);
        set_indirect(indirect, IND_INTER_IBC_QUERY, 0u);
        set_indirect(indirect, IND_INTER_IBC_COMMIT, 0u);
    }
}

// Hash `cur_recon` for Inter Pass-4 IBC: all 8x8 grid positions + 1-px stride on active `row_near` rows!
// Priority key = `(is_elig << 28) | (sy << 14) | sx` so finalized `!elig` anchors ALWAYS beat `elig` blocks!
kernel void k_enc_inter_ibc_hash(
    device const short* recon_dpb [[buffer(0)]],
    device const uchar* ibc_elig [[buffer(1)]],
    device const uchar* row_near [[buffer(2)]],
    device atomic_uint* ibc_exact_ht [[buffer(3)]],
    device atomic_uint* ibc_coarse_ht [[buffer(4)]],
    constant EncodeUniforms& u [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint nblocks = u.bw * u.bh;
    if (gid >= nblocks) return;
    uint by = gid / u.bw;
    uint bx = gid % u.bw;
    uint x0 = bx * 8u;
    uint y0 = by * 8u;
    if (x0 + 8u > u.width || y0 + 8u > u.height) return;

    device const short* py  = recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u);
    device const short* pco = recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u);
    device const short* pcg = recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u);

    uint elig0 = uint(ibc_elig[gid]);
    if (has_contrast_ycc_8x8(py, pco, pcg, u.width, x0, y0, 18)) {
        uint val = (elig0 << 28) | (y0 << 14) | x0;
        ulong eh = hash_patch_ycc_exact(py, pco, pcg, u.width, x0, y0);
        atomic_fetch_min_explicit(&ibc_exact_ht[uint(eh) & IBC_HT_MASK], val, memory_order_relaxed);
        ulong ch = hash_patch_ycc_coarse(py, pco, pcg, u.width, x0, y0);
        atomic_fetch_min_explicit(&ibc_coarse_ht[uint(ch) & IBC_HT_MASK], val, memory_order_relaxed);
    }

    // On active rows, also hash 1-px sub-offsets whose 4 overlapped blocks are all `!elig`!
    if (row_near[by] != 0u && elig0 == 0u) {
        uint ystep = u.ibc_y_stride;
        for (uint oy = 0u; oy < 8u; oy += ystep) {
            uint sy = y0 + oy;
            if (sy + 8u > u.height) break;
            for (uint ox = 0u; ox < 8u; ++ox) {
                if (ox == 0u && oy == 0u) continue;
                uint sx = x0 + ox;
                if (sx + 8u > u.width) break;
                uint bx1 = (sx + 7u) >> 3;
                uint by1 = (sy + 7u) >> 3;
                if (ibc_elig[by * u.bw + bx1] != 0u || ibc_elig[by1 * u.bw + bx] != 0u || ibc_elig[by1 * u.bw + bx1] != 0u) {
                    continue;
                }
                if (has_contrast_ycc_8x8(py, pco, pcg, u.width, sx, sy, 18)) {
                    uint val = (sy << 14) | sx;
                    ulong eh = hash_patch_ycc_exact(py, pco, pcg, u.width, sx, sy);
                    atomic_fetch_min_explicit(&ibc_exact_ht[uint(eh) & IBC_HT_MASK], val, memory_order_relaxed);
                    ulong ch = hash_patch_ycc_coarse(py, pco, pcg, u.width, sx, sy);
                    atomic_fetch_min_explicit(&ibc_coarse_ht[uint(ch) & IBC_HT_MASK], val, memory_order_relaxed);
                }
            }
        }
    }
}

kernel void k_enc_inter_ibc_query_pin(
    device const short* cur_ycc [[buffer(0)]],
    device const short* recon_dpb [[buffer(1)]],
    device const uint* wl_b8_ibc_elig [[buffer(2)]],
    device const uchar* ibc_elig [[buffer(3)]],
    device const atomic_uint* ibc_exact_ht [[buffer(4)]],
    device const atomic_uint* ibc_coarse_ht [[buffer(5)]],
    device uint* ibc_cand_mv [[buffer(6)]],
    device atomic_uint* ibc_pinned [[buffer(7)]],
    device atomic_uint* counters [[buffer(8)]],
    constant EncodeUniforms& u [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n_elig = atomic_load_explicit(&counters[CNT_WL_B8_IBC_ELIG], memory_order_relaxed);
    if (gid >= n_elig) return;
    uint bi = wl_b8_ibc_elig[gid];
    uint by = bi / u.bw;
    uint bx = bi % u.bw;
    uint x0 = bx * 8u;
    uint y0 = by * 8u;
    ibc_cand_mv[bi] = 0u;

    device const short* sy_p  = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* sco_p = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* scg_p = ycc_plane_ro(cur_ycc, 2u, u);
    device const short* ry_p  = recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u);
    device const short* rco_p = recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u);
    device const short* rcg_p = recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u);

    float max_near_sse = 18.0f * u.q_px * u.q_px;
    bool found = false;
    uint best_sx = 0u, best_sy = 0u;
    float best_sse = max_near_sse + 1.0f;

    uint cand_sx[10];
    uint cand_sy[10];
    uint cand_elig[10];
    uint nc = 0u;

    ulong eh = hash_patch_ycc_exact(sy_p, sco_p, scg_p, u.width, x0, y0);
    uint ev = atomic_load_explicit(&ibc_exact_ht[uint(eh) & IBC_HT_MASK], memory_order_relaxed);
    if (ev != 0xFFFFFFFFu) {
        cand_sx[nc] = ev & 0x3FFFu;
        cand_sy[nc] = (ev >> 14) & 0x3FFFu;
        cand_elig[nc] = (ev >> 28) & 1u;
        nc += 1u;
    }
    ulong ch = hash_patch_ycc_coarse(sy_p, sco_p, scg_p, u.width, x0, y0);
    uint cv = atomic_load_explicit(&ibc_coarse_ht[uint(ch) & IBC_HT_MASK], memory_order_relaxed);
    if (cv != 0xFFFFFFFFu) {
        cand_sx[nc] = cv & 0x3FFFu;
        cand_sy[nc] = (cv >> 14) & 0x3FFFu;
        cand_elig[nc] = (cv >> 28) & 1u;
        nc += 1u;
    }
    const int ldx[8] = { -8, -16, -24, -32, 0, 0, 0, 0 };
    const int ldy[8] = { 0, 0, 0, 0, -8, -16, -24, -32 };
    for (uint li = 0u; li < 8u; ++li) {
        int sx = int(x0) + ldx[li];
        int sy = int(y0) + ldy[li];
        if (sx >= 0 && sy >= 0 && uint(sx) + 8u <= u.width && uint(sy) + 8u <= u.height) {
            cand_sx[nc] = uint(sx);
            cand_sy[nc] = uint(sy);
            cand_elig[nc] = uint(ibc_elig[(uint(sy) >> 3) * u.bw + (uint(sx) >> 3)]);
            nc += 1u;
        }
    }

    for (uint ci = 0u; ci < nc; ++ci) {
        uint sx = cand_sx[ci];
        uint sy = cand_sy[ci];
        if (sx + 8u > u.width || sy + 8u > u.height) continue;
        if (sx + 8u > x0 && sx < x0 + 8u && sy + 8u > y0 && sy < y0 + 8u) continue;
        // If source is an eligible block, enforce strict earlier order so mutual pin-drop never cancels both!
        if (cand_elig[ci] != 0u && (sy > y0 || (sy == y0 && sx >= x0))) continue;
        int dx = int(sx) - int(x0);
        int dy = int(sy) - int(y0);
        if (abs(dx) > 16383 || abs(dy) > 16383) continue;
        float sse = patch_sse_ycc_8x8(sy_p, sco_p, scg_p, u.width, x0, y0, ry_p, rco_p, rcg_p, u.width, sx, sy);
        if (sse <= max_near_sse && (!found || sse < best_sse)) {
            found = true;
            best_sse = sse;
            best_sx = sx;
            best_sy = sy;
            if (sse == 0.0f) break;
        }
    }

    if (found) {
        int dx = int(best_sx) - int(x0);
        int dy = int(best_sy) - int(y0);
        ibc_cand_mv[bi] = (uint(ushort(short(dx))) << 16) | uint(ushort(short(dy)));
        pin_ibc_source_blocks(ibc_pinned, best_sx, best_sy, u.bw);
    }
}

kernel void k_enc_inter_ibc_drop(
    device const uint* wl_b8_ibc_elig [[buffer(0)]],
    device uint* ibc_cand_mv [[buffer(1)]],
    device const atomic_uint* ibc_pinned [[buffer(2)]],
    device atomic_uint* ibc_mv_freq [[buffer(3)]],
    device atomic_uint* counters [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n_elig = atomic_load_explicit(&counters[CNT_WL_B8_IBC_ELIG], memory_order_relaxed);
    if (gid >= n_elig) return;
    uint bi = wl_b8_ibc_elig[gid];
    uint mv = ibc_cand_mv[bi];
    if (mv == 0u) return;
    if (is_ibc_pinned(ibc_pinned, bi)) {
        ibc_cand_mv[bi] = 0u;
    } else {
        int dx = int(short(mv >> 16));
        int dy = int(short(mv & 0xFFFFu));
        atomic_fetch_add_explicit(&ibc_mv_freq[ibc_mv_hash(dx, dy)], 1u, memory_order_relaxed);
    }
}

kernel void k_enc_inter_ibc_commit(
    device const short* cur_ycc [[buffer(0)]],
    device short* recon_dpb [[buffer(1)]],
    device GpuB8Dec* b8_dec [[buffer(2)]],
    device const uint* wl_b8_ibc_elig [[buffer(3)]],
    device const uint* ibc_cand_mv [[buffer(4)]],
    device const atomic_uint* ibc_mv_freq [[buffer(5)]],
    device short* coeff_pool [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant EncodeUniforms& u [[buffer(8)]],
    constant CostLut& lut [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint bi = wl_b8_ibc_elig[tgid];
    uint mv_p = ibc_cand_mv[bi];
    if (mv_p == 0u) return;

    uint by = bi / u.bw;
    uint bx = bi % u.bw;
    uint x0 = bx * 8u;
    uint y0 = by * 8u;
    int dx = int(short(mv_p >> 16));
    int dy = int(short(mv_p & 0xFFFFu));
    uint sx = uint(int(x0) + dx);
    uint sy = uint(int(y0) + dy);

    threadgroup short tg_sy[64], tg_sco[64], tg_scg[64];
    threadgroup short tg_py[64], tg_pco[64], tg_pcg[64];
    threadgroup short tg_oy[64], tg_oco[64], tg_ocg[64];
    threadgroup short tg_res[64], tg_q[64], tg_rec[64], tg_bq[64], tg_cand[64];
    threadgroup short tg_small[16];
    threadgroup int   tg_raw[64], tg_tmp[64];
    threadgroup uchar tg_mag[64];

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 8u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 8u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 8u, tg_scg, tid);

    // Strictly disjoint read from pinned non-IBC anchors in `cur_recon`!
    tg_read_block_plane(recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, sx, sy, 8u, tg_py, tid);
    tg_read_block_plane(recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, sx, sy, 8u, tg_pco, tid);
    tg_read_block_plane(recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, sx, sy, 8u, tg_pcg, tid);

    float intra_cost = b8_dec[bi].rd_cost;
    uint freq = atomic_load_explicit(&ibc_mv_freq[ibc_mv_hash(dx, dy)], memory_order_relaxed);
    float mv_bits = sym_cost(lut, CTX_B8_MODE, 3u) + ((freq >= 2u)
        ? (sym_cost(lut, CTX_IBC_PAL_IDX, 0u) + 2.0f)
        : (sym_cost(lut, CTX_IBC_PAL_IDX, IBC_CUSTOM_IDX) + cost_mv_comp_lut(lut, dx) + cost_mv_comp_lut(lut, dy)));
    float sse_nr = tg_plane_sse(tg_sy, tg_py, 64u, tid)
                 + tg_plane_sse(tg_sco, tg_pco, 64u, tid) * W_CO
                 + tg_plane_sse(tg_scg, tg_pcg, 64u, tid) * W_CG;
    float best_cost = sse_nr + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u));
    bool use_resid = false;
    ResidResult rr;
    rr.tx_y = 0u; rr.split_4x4 = 0u; rr.chroma_mode = 0u; rr._pad = 0u;
    rr.off_y[0] = -1; rr.off_y[1] = -1; rr.off_y[2] = -1; rr.off_y[3] = -1;
    rr.off_co = -1; rr.off_cg = -1; rr.sse = sse_nr; rr.bits = 0.0f;

    if (sse_nr > u.lambda * 1.5f) {
        rr = tg_encode_resid_8(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, false, true, u, lut, counters, coeff_pool,
            tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, tid
        );
        float cost_r = rr.sse + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits);
        if (cost_r < best_cost) {
            best_cost = cost_r;
            use_resid = true;
        }
    }

    if (best_cost < intra_cost) {
        if (use_resid) {
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_oy, tid);
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_oco, tid);
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_ocg, tid);
        } else {
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_py, tid);
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_pco, tid);
            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_pcg, tid);
        }
        if (tid == 0u) {
            GpuB8Dec d;
            d.kind = B8_IBC; d.param = uchar(IBC_CUSTOM_IDX); d.has_resid = use_resid ? 1u : 0u;
            d.tx_y = rr.tx_y; d.split_4x4 = rr.split_4x4; d.chroma_mode = rr.chroma_mode;
            d.mv_dx = short(dx); d.mv_dy = short(dy); d._pad = 0u;
            d.off_y[0] = rr.off_y[0]; d.off_y[1] = rr.off_y[1];
            d.off_y[2] = rr.off_y[2]; d.off_y[3] = rr.off_y[3];
            d.off_co = rr.off_co; d.off_cg = rr.off_cg; d.rd_cost = best_cost;
            b8_dec[bi] = d;
        }
    }
}
