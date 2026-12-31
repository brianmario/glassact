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
//
// Loop exits: a loop with barriers or SIMD ops in it, or whose kernel commits a block after it, ends only
// by its own condition (`&& !decided`), never by `break` or `return`. On an M5 Ultra, half the threads
// leaving a loop that had a second exit skipped the code after it, so blocks kept a previous frame's
// decision or pixels. An M4 Pro never did.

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

// `k_enc_sb32_inter` checks shortcut matches for old detail above this step (q 39); finer output is unchanged.
constant int GHOST_CHECK_QSTEP = 108;
// A false edge is a step between neighbouring pixels that the reconstruction shows and the source doesn't: old text or
// a window's outline left on a smooth background. It is far easier to see than its squared error says, so above
// GHOST_CHECK_QSTEP each one adds to a match's cost, a smooth block refuses a match that carries them, and a smooth
// block left with them is coded again in the next frame if its content hasn't changed. Once only: another try at
// the same step rarely helps, and detailed blocks, which hide them, would cost video a lot of time.
constant float FALSE_EDGE_FLOOR = 2.0f;    // steps this much past twice the source's don't count
constant float FALSE_EDGE_WEIGHT = 4.0f;   // cost of a squared step, beside the squared error's 1
constant float FALSE_EDGE_REPAINT = 256.0f; // sum in a 32x32 block that has it coded again
constant float FALSE_EDGE_REFUSE = 2048.0f; // sum in a 16x16 quadrant that refuses a match
constant float SMOOTH_DETAIL = 1024.0f;     // a smooth 16x16 quadrant's sum of squared source steps, at most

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
constant uchar MB16_DEFERRED    = 254u; // pass 2B to route_deferred only, never coded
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
constant uint EF_GOLDEN             = 1u << 7;
constant uint EF_FROM_BGRA          = 1u << 8;
constant uint EF_SKIP_UNCHANGED_BGR    = 1u << 9;
constant uint EF_SPARSE_IN_PLACE       = 1u << 10;
constant uint EF_PRESCREEN_ACTIVE_ONLY = 1u << 11;
constant uint EF_REFINE_PASS           = 1u << 12;
constant uint EF_SUB420_ONLY           = 1u << 13;
constant uint EF_CHROMA_LF_ONLY        = 1u << 14;
constant uint EF_COMPACT_SYNC          = 1u << 15;
constant uint EF_HIGH_CHURN_FAST       = 1u << 16;
constant uint EF_EFFORT_FAST           = 1u << 17;
constant uint EF_EFFORT_FASTEST        = 1u << 18;
constant uint EF_LOSSLESS              = 1u << 19;
constant uint EF_REFINE_SLICE          = 1u << 20;

// Single-SIMD (32) threadgroup size for MB16 Pass 2B & Pass 3A (matches `MB16_TG` in `metal_encoder.rs`).
constant uint MB16_TG = 32u;

// Hash table sizes (powers of 2)
constant uint REF_HT_SIZE   = 1u << 20;
constant uint REF_HT_MASK   = REF_HT_SIZE - 1u;
constant uint GMV_VOTE_SIZE = 4096u;
constant uint GMV_VOTE_MASK = GMV_VOTE_SIZE - 1u;
constant uint IBC_HT_SIZE            = 1u << 21;
constant uint IBC_HT_MASK            = IBC_HT_SIZE - 1u;
constant uint KEY_IBC_EXACT_HT_SIZE  = 1u << 22;
constant uint KEY_IBC_EXACT_HT_MASK  = KEY_IBC_EXACT_HT_SIZE - 1u;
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
constant uint CNT_SB_GOLDEN         = 15u;
constant uint CNT_EXACT_REF_BASE    = 16u; // 16..21
constant uint CNT_SB_NON_EXACT      = 22u;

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
constant uint IND_CLEAR_COARSE      = 18u;
constant uint IND_BUILD_REF_HASH    = 19u;
constant uint IND_CLEAR_REF_HASH    = 20u;
constant uint IND_INTER_IBC_CLEAR   = 21u;
constant uint IND_INTER_IBC_ELIG    = 22u;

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
constant uchar SCAN8_INV[64] = {
    0, 1, 5, 6, 14, 15, 27, 28, 2, 4, 7, 13, 16, 26, 29, 42,
    3, 8, 12, 17, 25, 30, 41, 43, 9, 11, 18, 24, 31, 40, 44, 53,
    10, 19, 23, 32, 39, 45, 52, 54, 20, 22, 33, 38, 46, 51, 55, 60,
    21, 34, 37, 47, 50, 56, 59, 61, 35, 36, 48, 49, 57, 58, 62, 63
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
    uint  src_row_bytes;
    float refine_sse_thresh;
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

constant uchar SB32_FLAG_REFINING = 3u;
constant uchar SB32_FLAG_REPAINT = 4u; // unchanged, but shows false edges (`k_enc_ingest_bgra_and_diff`)

// Whether this block is being re-coded with its content unchanged, by a refine pass or to remove false edges. In a
// refine slice only the blocks it woke are
// (`SB32_FLAG_REFINING`); the frame's other blocks changed, and keep every match and skip.
static inline bool sb32_is_refining(GpuSb32Dec d, constant EncodeUniforms& u) {
    if (d.flags == SB32_FLAG_REPAINT) return true;
    if ((u.enable_flags & EF_REFINE_PASS) == 0u) return false;
    return (u.enable_flags & EF_REFINE_SLICE) == 0u || d.flags == SB32_FLAG_REFINING;
}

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
static_assert(sizeof(EncodeUniforms) == 328, "EncodeUniforms size");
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

inline uint cg_scan_inv_lookup(uint m, uint cg_pos) {
    if (m == 1u) return 0u;
    if (m == 2u) return cg_pos;
    if (m == 4u) return uint(SCAN4_INV[cg_pos]);
    return uint(SCAN8_INV[cg_pos]);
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
    indirect[base + 1u] = 1u;
    indirect[base + 2u] = 1u;
    indirect[base + 3u] = 0u;
}

inline void bump_indirect_1(device atomic_uint* indirect, uint slot) {
    atomic_fetch_add_explicit(&indirect[slot * 4u], 1u, memory_order_relaxed);
}

inline void bump_indirect_div64(device atomic_uint* indirect, uint slot, uint pos) {
    if ((pos & 63u) == 0u) {
        atomic_fetch_add_explicit(&indirect[slot * 4u], 1u, memory_order_relaxed);
    }
}

inline void push_wl_mb16_active(
    device uint* wl_mb16_active,
    device atomic_uint* counters,
    device atomic_uint* indirect,
    uint mi,
    bool may_route_deferred
) {
    uint p = atomic_fetch_add_explicit(&counters[CNT_WL_MB16_ACTIVE], 1u, memory_order_relaxed);
    wl_mb16_active[p] = mi;
    bump_indirect_1(indirect, IND_MB16_PASS2B);
    if ((p & 15u) == 0u) {
        bump_indirect_1(indirect, IND_INTER_IBC_ELIG);
    }
    if (may_route_deferred) {
        bump_indirect_div64(indirect, IND_ROUTE_DEFERRED, p);
    }
}

inline int bump_alloc_coeffs(device atomic_uint* counters, uint count, constant EncodeUniforms& u) {
    uint cur = atomic_load_explicit(&counters[CNT_COEFF_CURSOR], memory_order_relaxed);
    if (cur >= u.coeff_pool_cap || u.coeff_pool_cap - cur < count) {
        return -1;
    }
    uint off = atomic_fetch_add_explicit(&counters[CNT_COEFF_CURSOR], count, memory_order_relaxed);
    if (off >= u.coeff_pool_cap || u.coeff_pool_cap - off < count) {
        return -1;
    }
    return int(off);
}

inline int bump_alloc_pal(device atomic_uint* counters, constant EncodeUniforms& u) {
    uint cur = atomic_load_explicit(&counters[CNT_PAL_CURSOR], memory_order_relaxed);
    if (cur >= u.pal_pool_cap) {
        return -1;
    }
    uint slot = atomic_fetch_add_explicit(&counters[CNT_PAL_CURSOR], 1u, memory_order_relaxed);
    if (slot >= u.pal_pool_cap) {
        return -1;
    }
    return int(slot);
}

// --- Fused Multi-SIMD Reduction Helpers (`TG in {32, 64, 128}`, using `red[24]`) ---

inline uint simd_ballot_u32(bool b) {
    return uint(static_cast<simd_vote::vote_t>(simd_ballot(b)));
}

template <uint TG>
inline void tg_reduce_sum3_f32(
    float v0, float v1, float v2,
    thread float& o0, thread float& o1, thread float& o2,
    threadgroup uint* red, uint tid
) {
    float s0 = simd_sum(v0), s1 = simd_sum(v1), s2 = simd_sum(v2);
    if (TG == 32u) { o0 = s0; o1 = s1; o2 = s2; return; }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        red[sg]      = as_type<uint>(s0);
        red[4u + sg] = as_type<uint>(s1);
        red[8u + sg] = as_type<uint>(s2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t0 = as_type<float>(red[0]) + as_type<float>(red[1]);
    float t1 = as_type<float>(red[4]) + as_type<float>(red[5]);
    float t2 = as_type<float>(red[8]) + as_type<float>(red[9]);
    if (TG >= 128u) {
        t0 += as_type<float>(red[2])  + as_type<float>(red[3]);
        t1 += as_type<float>(red[6])  + as_type<float>(red[7]);
        t2 += as_type<float>(red[10]) + as_type<float>(red[11]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o0 = t0; o1 = t1; o2 = t2;
}

template <uint TG>
inline void tg_reduce_any_sum_f32(
    bool cond, float v,
    thread bool& out_any, thread float& out_sum,
    threadgroup uint* red, uint tid
) {
    uint sa = simd_any(cond) ? 1u : 0u;
    float ss = simd_sum(v);
    if (TG == 32u) { out_any = (sa != 0u); out_sum = ss; return; }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        red[sg]      = sa;
        red[4u + sg] = as_type<uint>(ss);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ra = red[0] | red[1];
    float rs = as_type<float>(red[4]) + as_type<float>(red[5]);
    if (TG >= 128u) {
        ra |= red[2] | red[3];
        rs += as_type<float>(red[6]) + as_type<float>(red[7]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_any = (ra != 0u);
    out_sum = rs;
}

template <uint TG>
inline void tg_reduce_or2_u64(
    ulong m0, ulong m1,
    thread ulong& o0, thread ulong& o1,
    threadgroup uint* red, uint tid
) {
    uint a0 = simd_or(uint(m0)),       a1 = simd_or(uint(m0 >> 32));
    uint b0 = simd_or(uint(m1)),       b1 = simd_or(uint(m1 >> 32));
    if (TG == 32u) {
        o0 = (ulong(a1) << 32) | ulong(a0);
        o1 = (ulong(b1) << 32) | ulong(b0);
        return;
    }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        red[sg]       = a0; red[4u + sg]  = a1;
        red[8u + sg]  = b0; red[12u + sg] = b1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ra0 = red[0] | red[1], ra1 = red[4]  | red[5];
    uint rb0 = red[8] | red[9], rb1 = red[12] | red[13];
    if (TG >= 128u) {
        ra0 |= red[2]  | red[3];  ra1 |= red[6]  | red[7];
        rb0 |= red[10] | red[11]; rb1 |= red[14] | red[15];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o0 = (ulong(ra1) << 32) | ulong(ra0);
    o1 = (ulong(rb1) << 32) | ulong(rb0);
}

template <uint TG>
inline void tg_reduce_or2_u64_any(
    ulong m0, ulong m1, bool cond,
    thread ulong& o0, thread ulong& o1, thread bool& out_any,
    threadgroup uint* red, uint tid
) {
    uint a0 = simd_or(uint(m0)), a1 = simd_or(uint(m0 >> 32));
    uint b0 = simd_or(uint(m1)), b1 = simd_or(uint(m1 >> 32));
    uint sa = simd_any(cond) ? 1u : 0u;
    if (TG == 32u) {
        o0 = (ulong(a1) << 32) | ulong(a0);
        o1 = (ulong(b1) << 32) | ulong(b0);
        out_any = (sa != 0u);
        return;
    }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        red[sg]       = a0; red[4u + sg]  = a1;
        red[8u + sg]  = b0; red[12u + sg] = b1;
        red[16u + sg] = sa;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint ra0 = red[0] | red[1], ra1 = red[4]  | red[5];
    uint rb0 = red[8] | red[9], rb1 = red[12] | red[13];
    uint ra  = red[16] | red[17];
    if (TG >= 128u) {
        ra0 |= red[2]  | red[3];  ra1 |= red[6]  | red[7];
        rb0 |= red[10] | red[11]; rb1 |= red[14] | red[15];
        ra  |= red[18] | red[19];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o0 = (ulong(ra1) << 32) | ulong(ra0);
    o1 = (ulong(rb1) << 32) | ulong(rb0);
    out_any = (ra != 0u);
}

template <uint TG>
inline void tg_reduce_fast_probe(
    ulong local_mask, uint local_nz, float lane_zd, float lane_d, float lane_b,
    thread ulong& out_mask, thread uint& out_nz,
    thread float& out_zd, thread float& out_d, thread float& out_b,
    threadgroup uint* red, uint tid
) {
    uint ml = simd_or(uint(local_mask)), mh = simd_or(uint(local_mask >> 32));
    uint sn = simd_sum(local_nz);
    float sz = simd_sum(lane_zd), sd = simd_sum(lane_d), sb = simd_sum(lane_b);
    if (TG == 32u) {
        out_mask = (ulong(mh) << 32) | ulong(ml);
        out_nz = sn; out_zd = sz; out_d = sd; out_b = sb;
        return;
    }
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    if (lane == 0u) {
        red[sg]       = ml;                red[4u + sg]  = mh;
        red[8u + sg]  = sn;                red[12u + sg] = as_type<uint>(sz);
        red[16u + sg] = as_type<uint>(sd); red[20u + sg] = as_type<uint>(sb);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rml = red[0] | red[1], rmh = red[4] | red[5];
    uint rsn = red[8] + red[9];
    float rsz = as_type<float>(red[12]) + as_type<float>(red[13]);
    float rsd = as_type<float>(red[16]) + as_type<float>(red[17]);
    float rsb = as_type<float>(red[20]) + as_type<float>(red[21]);
    if (TG >= 128u) {
        rml |= red[2] | red[3]; rmh |= red[6] | red[7];
        rsn += red[10] + red[11];
        rsz += as_type<float>(red[14]) + as_type<float>(red[15]);
        rsd += as_type<float>(red[18]) + as_type<float>(red[19]);
        rsb += as_type<float>(red[22]) + as_type<float>(red[23]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out_mask = (ulong(rmh) << 32) | ulong(rml);
    out_nz = rsn; out_zd = rsz; out_d = rsd; out_b = rsb;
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
        uint k = 31u - clz(max(am1, 7u) - 3u);
        bool small = (am1 < 7u);
        bool huge = (am1 >= 515u);
        uint cls = small ? am1 : (huge ? 14u : (k + 5u));
        uint nbits = small ? 0u : (huge ? 12u : k);
        bits += sym_cost(lut, lvl_ctx_cg_id(is_chroma, gx, gy, nb), cls) + float(nbits) + 1.0f;
    }
    return bits;
}

inline float cost_solid_val_lut(constant CostLut& lut, int v) {
    uint a = uint(abs(v));
    uint k = 31u - clz(max(a, 8u) - 4u);
    bool small = (a < 8u);
    bool huge = (a >= 516u);
    uint cls = small ? a : (huge ? 15u : (k + 6u));
    uint nbits = small ? 0u : (huge ? 12u : k);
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

template <uint TG = 32u>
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
    uint log2_n = (n == 8u) ? 3u : ((n == 16u) ? 4u : ((n == 32u) ? 5u : 2u));
    uint n_mask = n - 1u;
    if (x0 + n <= width && y0 + n <= height) {
        if (((width & 3u) == 0u) && ((x0 & 3u) == 0u) && ((n & 3u) == 0u)) {
            device const short4* p4 = (device const short4*)plane;
            uint w4 = width >> 2;
            uint x4 = x0 >> 2;
            uint log2_n4 = log2_n - 2u;
            uint n4_mask = (n >> 2) - 1u;
            uint cnt4 = cnt >> 2;
            for (uint i = tid; i < cnt4; i += TG) {
                uint r = i >> log2_n4;
                uint c4 = i & n4_mask;
                short4 v = p4[(y0 + r) * w4 + (x4 + c4)];
                uint j = i << 2;
                dst[j] = v.x;
                dst[j + 1u] = v.y;
                dst[j + 2u] = v.z;
                dst[j + 3u] = v.w;
            }
        } else {
            for (uint i = tid; i < cnt; i += TG) {
                uint r = i >> log2_n;
                uint c = i & n_mask;
                dst[i] = plane[(y0 + r) * width + (x0 + c)];
            }
        }
    } else {
        for (uint i = tid; i < cnt; i += TG) {
            uint r = i >> log2_n;
            uint c = i & n_mask;
            uint yy = min(y0 + r, height - 1u);
            uint xx = min(x0 + c, width - 1u);
            dst[i] = plane[yy * width + xx];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint TG = 32u>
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
    if (max_c == n && ((width & 3u) == 0u) && ((x0 & 3u) == 0u) && ((n & 3u) == 0u)) {
        device short4* d4 = (device short4*)dst_plane;
        uint w4 = width >> 2;
        uint x4 = x0 >> 2;
        uint log2_n4 = (n == 8u) ? 1u : ((n == 16u) ? 2u : ((n == 32u) ? 3u : 0u));
        uint n4_mask = (n >> 2) - 1u;
        uint total4 = max_r << log2_n4;
        for (uint i = tid; i < total4; i += TG) {
            uint r = i >> log2_n4;
            uint c4 = i & n4_mask;
            uint j = i << 2;
            d4[(y0 + r) * w4 + (x4 + c4)] = short4(blk[j], blk[j + 1u], blk[j + 2u], blk[j + 3u]);
        }
    } else {
        uint total = max_r * max_c;
        for (uint i = tid; i < total; i += TG) {
            uint r = i / max_c;
            uint c = i % max_c;
            dst_plane[(y0 + r) * width + (x0 + c)] = blk[r * n + c];
        }
    }
}

template <uint TG = 32u>
inline void tg_add_clamp_block_plane(
    device short* dst_plane,
    uint width,
    uint height,
    uint x0,
    uint y0,
    uint n,
    const threadgroup short* res_blk,
    int lo,
    int hi,
    uint tid
) {
    uint max_r = (y0 < height) ? min(n, height - y0) : 0u;
    uint max_c = (x0 < width)  ? min(n, width - x0)  : 0u;
    if (max_c == n && ((width & 3u) == 0u) && ((x0 & 3u) == 0u) && ((n & 3u) == 0u)) {
        device short4* d4 = (device short4*)dst_plane;
        uint w4 = width >> 2;
        uint x4 = x0 >> 2;
        uint log2_n4 = (n == 8u) ? 1u : ((n == 16u) ? 2u : ((n == 32u) ? 3u : 0u));
        uint n4_mask = (n >> 2) - 1u;
        uint total4 = max_r << log2_n4;
        for (uint i = tid; i < total4; i += TG) {
            uint r = i >> log2_n4;
            uint c4 = i & n4_mask;
            uint idx4 = (y0 + r) * w4 + (x4 + c4);
            short4 cur = d4[idx4];
            uint j = i << 2;
            d4[idx4] = short4(
                short(clamp(int(cur.x) + int(res_blk[j]),      lo, hi)),
                short(clamp(int(cur.y) + int(res_blk[j + 1u]), lo, hi)),
                short(clamp(int(cur.z) + int(res_blk[j + 2u]), lo, hi)),
                short(clamp(int(cur.w) + int(res_blk[j + 3u]), lo, hi))
            );
        }
    } else {
        uint total = max_r * max_c;
        for (uint i = tid; i < total; i += TG) {
            uint r = i / max_c;
            uint c = i % max_c;
            uint idx = (y0 + r) * width + (x0 + c);
            dst_plane[idx] = short(clamp(int(dst_plane[idx]) + int(res_blk[r * n + c]), lo, hi));
        }
    }
}

template <uint TG = 32u>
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
    bool aligned4 = (max_c > 0u) && ((u.width & 3u) == 0u) && ((x0 & 3u) == 0u) && ((max_c & 3u) == 0u);
    if (aligned4) {
        uint n4 = max_c >> 2;
        uint total4 = max_r * n4;
        uint w4 = u.width >> 2;
        uint x4 = x0 >> 2;
        bool pow2 = (n4 & (n4 - 1u)) == 0u;
        uint log2_n4 = pow2 ? ctz(n4) : 0u;
        uint n4_mask = n4 - 1u;
        for (uint pl = 0u; pl < 3u; ++pl) {
            device const short4* s4 = (device const short4*)recon_plane_ro(recon_dpb, src_buf, pl, u);
            device short4* d4 = (device short4*)recon_plane_mut(dst_dpb, dst_buf, pl, u);
            if (pow2) {
                for (uint i = tid; i < total4; i += TG) {
                    uint r = i >> log2_n4;
                    uint c4 = i & n4_mask;
                    uint idx4 = (y0 + r) * w4 + (x4 + c4);
                    d4[idx4] = s4[idx4];
                }
            } else {
                for (uint i = tid; i < total4; i += TG) {
                    uint r = i / n4;
                    uint c4 = i % n4;
                    uint idx4 = (y0 + r) * w4 + (x4 + c4);
                    d4[idx4] = s4[idx4];
                }
            }
        }
    } else {
        uint total = max_r * max_c;
        for (uint pl = 0u; pl < 3u; ++pl) {
            device const short* sp = recon_plane_ro(recon_dpb, src_buf, pl, u);
            device short* dp = recon_plane_mut(dst_dpb, dst_buf, pl, u);
            for (uint i = tid; i < total; i += TG) {
                uint r = i / max_c;
                uint c = i % max_c;
                uint idx = (y0 + r) * u.width + (x0 + c);
                dp[idx] = sp[idx];
            }
        }
    }
}

template <uint TG = 32u>
inline void tg_copy_rect_bgr(
    device const uint* src_bgr_dpb,
    uint src_buf,
    device uint* dst_bgr_dpb,
    uint dst_buf,
    uint x0,
    uint y0,
    uint sz,
    constant EncodeUniforms& u,
    uint tid
) {
    uint max_r = (y0 < u.height) ? min(sz, u.height - y0) : 0u;
    uint max_c = (x0 < u.width)  ? min(sz, u.width - x0)  : 0u;
    bool aligned4 = (max_c > 0u) && ((u.width & 3u) == 0u) && ((x0 & 3u) == 0u) && ((max_c & 3u) == 0u);
    if (aligned4) {
        uint n4 = max_c >> 2;
        uint total4 = max_r * n4;
        uint w4 = u.width >> 2;
        uint x4 = x0 >> 2;
        device const uint4* s4 = (device const uint4*)src_bgr_ro(src_bgr_dpb, src_buf, u);
        device uint4* d4 = (device uint4*)src_bgr_mut(dst_bgr_dpb, dst_buf, u);
        if ((n4 & (n4 - 1u)) == 0u) {
            uint log2_n4 = ctz(n4);
            uint n4_mask = n4 - 1u;
            for (uint i = tid; i < total4; i += TG) {
                uint r = i >> log2_n4;
                uint c4 = i & n4_mask;
                uint idx4 = (y0 + r) * w4 + (x4 + c4);
                d4[idx4] = s4[idx4];
            }
        } else {
            for (uint i = tid; i < total4; i += TG) {
                uint r = i / n4;
                uint c4 = i % n4;
                uint idx4 = (y0 + r) * w4 + (x4 + c4);
                d4[idx4] = s4[idx4];
            }
        }
    } else {
        uint total = max_r * max_c;
        device const uint* sp = src_bgr_ro(src_bgr_dpb, src_buf, u);
        device uint* dp = src_bgr_mut(dst_bgr_dpb, dst_buf, u);
        for (uint i = tid; i < total; i += TG) {
            uint r = i / max_c;
            uint c = i % max_c;
            uint idx = (y0 + r) * u.width + (x0 + c);
            dp[idx] = sp[idx];
        }
    }
}

template <uint TG = 32u>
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
    bool aligned4 = (max_c > 0u) && ((u.width & 3u) == 0u) && ((x0 & 3u) == 0u) && ((max_c & 3u) == 0u);
    if (aligned4) {
        uint n4 = max_c >> 2;
        uint total4 = max_r * n4;
        uint w4 = u.width >> 2;
        uint x4 = x0 >> 2;
        bool pow2 = (n4 & (n4 - 1u)) == 0u;
        uint log2_n4 = pow2 ? ctz(n4) : 0u;
        uint n4_mask = n4 - 1u;
        for (uint pl = 0u; pl < 3u; ++pl) {
            device short4* d4 = (device short4*)recon_plane_mut(dst_dpb, dst_buf, pl, u);
            short4 v4 = short4(vals[pl]);
            if (pow2) {
                for (uint i = tid; i < total4; i += TG) {
                    uint r = i >> log2_n4;
                    uint c4 = i & n4_mask;
                    d4[(y0 + r) * w4 + (x4 + c4)] = v4;
                }
            } else {
                for (uint i = tid; i < total4; i += TG) {
                    uint r = i / n4;
                    uint c4 = i % n4;
                    d4[(y0 + r) * w4 + (x4 + c4)] = v4;
                }
            }
        }
    } else {
        uint total = max_r * max_c;
        for (uint pl = 0u; pl < 3u; ++pl) {
            device short* dp = recon_plane_mut(dst_dpb, dst_buf, pl, u);
            short v = vals[pl];
            for (uint i = tid; i < total; i += TG) {
                uint r = i / max_c;
                uint c = i % max_c;
                dp[(y0 + r) * u.width + (x0 + c)] = v;
            }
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

template <uint TG>
inline bool tg_rect_exact_match_bgr_mt(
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
    threadgroup uint* tg_red,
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
    uint usx0 = uint(sx0);
    uint usy0 = uint(sy0);
    // 1-step 32-pixel scattered early-reject across 4 cache-line-coalesced rows (every SIMD checks
    // the exact same 32 pixels from L1 -> rejects >99% mismatches in 1 load with ZERO barriers!)
    uint lane = tid & 31u;
    if (len_x == 32u && len_y == 32u) {
        uint pr = (lane >> 3) * 8u + 3u;
        uint pc = (lane & 7u) * 4u + ((lane >> 3) & 3u);
        if (simd_any(a[(y0 + pr) * w + (x0 + pc)] != b[(usy0 + pr) * w + (usx0 + pc)])) {
            return false;
        }
    } else if (len_x == 16u && len_y == 16u) {
        uint pr = (lane >> 3) * 4u + 1u;
        uint pc = (lane & 7u) * 2u + ((lane >> 3) & 1u);
        if (simd_any(a[(y0 + pr) * w + (x0 + pc)] != b[(usy0 + pr) * w + (usx0 + pc)])) {
            return false;
        }
    }
    uint diff = 0u;
    bool vec4_ok = ((w & 3u) == 0u) && ((x0 & 3u) == 0u) && ((usx0 & 3u) == 0u);
    if (len_x == 32u) {
        if (vec4_ok) {
            device const uint4* a4 = (device const uint4*)a;
            device const uint4* b4 = (device const uint4*)b;
            uint w4 = w >> 2, ax4 = x0 >> 2, bx4 = usx0 >> 2;
            uint total4 = len_y << 3;
            for (uint i = tid; i < total4; i += TG) {
                uint r = i >> 3;
                uint c4 = i & 7u;
                if (any(a4[(y0 + r) * w4 + (ax4 + c4)] != b4[(usy0 + r) * w4 + (bx4 + c4)])) { diff = 1u; break; }
            }
        } else {
            uint total = len_y << 5;
            for (uint i = tid; i < total; i += TG) {
                uint r = i >> 5;
                uint c = i & 31u;
                if (a[(y0 + r) * w + (x0 + c)] != b[(usy0 + r) * w + (usx0 + c)]) { diff = 1u; break; }
            }
        }
    } else if (len_x == 16u) {
        if (vec4_ok) {
            device const uint4* a4 = (device const uint4*)a;
            device const uint4* b4 = (device const uint4*)b;
            uint w4 = w >> 2, ax4 = x0 >> 2, bx4 = usx0 >> 2;
            uint total4 = len_y << 2;
            for (uint i = tid; i < total4; i += TG) {
                uint r = i >> 2;
                uint c4 = i & 3u;
                if (any(a4[(y0 + r) * w4 + (ax4 + c4)] != b4[(usy0 + r) * w4 + (bx4 + c4)])) { diff = 1u; break; }
            }
        } else {
            uint total = len_y << 4;
            for (uint i = tid; i < total; i += TG) {
                uint r = i >> 4;
                uint c = i & 15u;
                if (a[(y0 + r) * w + (x0 + c)] != b[(usy0 + r) * w + (usx0 + c)]) { diff = 1u; break; }
            }
        }
    } else if (len_x == 8u) {
        if (vec4_ok) {
            device const uint4* a4 = (device const uint4*)a;
            device const uint4* b4 = (device const uint4*)b;
            uint w4 = w >> 2, ax4 = x0 >> 2, bx4 = usx0 >> 2;
            uint total4 = len_y << 1;
            for (uint i = tid; i < total4; i += TG) {
                uint r = i >> 1;
                uint c4 = i & 1u;
                if (any(a4[(y0 + r) * w4 + (ax4 + c4)] != b4[(usy0 + r) * w4 + (bx4 + c4)])) { diff = 1u; break; }
            }
        } else {
            uint total = len_y << 3;
            for (uint i = tid; i < total; i += TG) {
                uint r = i >> 3;
                uint c = i & 7u;
                if (a[(y0 + r) * w + (x0 + c)] != b[(usy0 + r) * w + (usx0 + c)]) { diff = 1u; break; }
            }
        }
    } else {
        uint total = len_x * len_y;
        for (uint i = tid; i < total; i += TG) {
            uint r = i / len_x;
            uint c = i % len_x;
            if (a[(y0 + r) * w + (x0 + c)] != b[(usy0 + r) * w + (usx0 + c)]) { diff = 1u; break; }
        }
    }
    return !tg_reduce_any<TG>(diff != 0u, tg_red, tid);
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
    return tg_rect_exact_match_bgr_mt<32u>(a, b, w, h, x0, y0, rw, rh, gx, gy, nullptr, tid);
}

inline bool solid_flatness_ok(
    int ry, int rco, int rcg,
    int dx_y, int dy_y, int dx_co, int dy_co, int dx_cg, int dy_cg,
    int half_x_cnt, int half_y_cnt,
    bool fast_mode
) {
    if (ry == 0 && rco == 0 && rcg == 0) return true;
    if (half_x_cnt <= 0 || half_y_cnt <= 0) return false;
    if (fast_mode) {
        return (ry <= 1 && rco <= 1 && rcg <= 1)
            && (abs(dx_y)  * 12 <= half_x_cnt) && (abs(dy_y)  * 12 <= half_y_cnt)
            && (abs(dx_co) *  6 <= half_x_cnt) && (abs(dy_co) *  6 <= half_y_cnt)
            && (abs(dx_cg) *  6 <= half_x_cnt) && (abs(dy_cg) *  6 <= half_y_cnt);
    } else {
        return (ry <= 1 && rco <= 2 && rcg <= 2)
            && (abs(dx_y)  * 8 <= half_x_cnt) && (abs(dy_y)  * 8 <= half_y_cnt)
            && (abs(dx_co) * 4 <= half_x_cnt) && (abs(dy_co) * 4 <= half_y_cnt)
            && (abs(dx_cg) * 4 <= half_x_cnt) && (abs(dy_cg) * 4 <= half_y_cnt);
    }
}

// Single-pass exact-integer mean color + SSE + directional flatness over a device rectangle (`TG == 32u`).
template <uint TG>
inline void tg_mean_color_rect_flat_mt(
    device const short* cur_ycc,
    uint x0,
    uint y0,
    uint rw,
    uint rh,
    constant EncodeUniforms& u,
    thread short3& out_col,
    thread float& out_sse,
    thread bool& out_fast_ok,
    thread bool& out_rd_ok,
    uint tid
) {
    static_assert(TG == 32u, "tg_mean_color_rect_flat_mt expects single-SIMD TG == 32");
    uint x1 = min(x0 + rw, u.width);
    uint y1 = min(y0 + rh, u.height);
    uint len_x = x1 - x0;
    uint len_y = y1 - y0;
    uint total = len_x * len_y;
    uint hx = len_x >> 1;
    uint hy = len_y >> 1;
    uint rx_s = len_x - hx;
    uint ry_s = len_y - hy;
    device const short* py = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* pco = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* pcg = ycc_plane_ro(cur_ycc, 2u, u);

    int sy = 0, sco = 0, scg = 0;
    int sy2 = 0, sco2 = 0, scg2 = 0;
    int min_y = 1000, max_y = -1000;
    int min_co = 1000, max_co = -1000;
    int min_cg = 1000, max_cg = -1000;
    int dx_y = 0, dy_y = 0, dx_co = 0, dy_co = 0, dx_cg = 0, dy_cg = 0;
    for (uint i = tid; i < total; i += 32u) {
        uint r = i / len_x;
        uint c = i % len_x;
        uint idx = (y0 + r) * u.width + (x0 + c);
        int yv = int(py[idx]), cov = int(pco[idx]), cgv = int(pcg[idx]);
        sy += yv; sco += cov; scg += cgv;
        sy2 += yv * yv; sco2 += cov * cov; scg2 += cgv * cgv;
        min_y = min(min_y, yv); max_y = max(max_y, yv);
        min_co = min(min_co, cov); max_co = max(max_co, cov);
        min_cg = min(min_cg, cgv); max_cg = max(max_cg, cgv);
        if (c < hx)       { dx_y -= yv; dx_co -= cov; dx_cg -= cgv; }
        else if (c >= rx_s) { dx_y += yv; dx_co += cov; dx_cg += cgv; }
        if (r < hy)       { dy_y -= yv; dy_co -= cov; dy_cg -= cgv; }
        else if (r >= ry_s) { dy_y += yv; dy_co += cov; dy_cg += cgv; }
    }
    int tsy = simd_sum(sy), tsco = simd_sum(sco), tscg = simd_sum(scg);
    int tsy2 = simd_sum(sy2), tsco2 = simd_sum(sco2), tscg2 = simd_sum(scg2);
    int ry = max(simd_max(max_y) - simd_min(min_y), 0);
    int rco = max(simd_max(max_co) - simd_min(min_co), 0);
    int rcg = max(simd_max(max_cg) - simd_min(min_cg), 0);
    int tdx_y = simd_sum(dx_y), tdy_y = simd_sum(dy_y);
    int tdx_co = simd_sum(dx_co), tdy_co = simd_sum(dy_co);
    int tdx_cg = simd_sum(dx_cg), tdy_cg = simd_sum(dy_cg);
    int cnt = max(int(total), 1);
    short my  = short(clamp((tsy + cnt / 2) / cnt, 0, 255));
    short mco = short(clamp(div_round_i32(tsco, cnt), -255, 255));
    short mcg = short(clamp(div_round_i32(tscg, cnt), -255, 255));
    out_col = short3(my, mco, mcg);
    int ey_i  = tsy2  - 2 * int(my)  * tsy  + cnt * int(my)  * int(my);
    int eco_i = tsco2 - 2 * int(mco) * tsco + cnt * int(mco) * int(mco);
    int ecg_i = tscg2 - 2 * int(mcg) * tscg + cnt * int(mcg) * int(mcg);
    out_sse = float(ey_i) + float(eco_i) * W_CO + float(ecg_i) * W_CG;
    int hxc = int(hx * len_y);
    int hyc = int(len_x * hy);
    out_fast_ok = solid_flatness_ok(ry, rco, rcg, tdx_y, tdy_y, tdx_co, tdy_co, tdx_cg, tdy_cg, hxc, hyc, true);
    out_rd_ok   = solid_flatness_ok(ry, rco, rcg, tdx_y, tdy_y, tdx_co, tdy_co, tdx_cg, tdy_cg, hxc, hyc, false);
}

// Single-pass exact-integer mean color + SSE + directional flatness on a 16x16 block in TG memory (`TG == 32u`).
template <uint TG>
inline void tg_mean_color_16_flat_mt(
    const threadgroup short* sy,
    const threadgroup short* sco,
    const threadgroup short* scg,
    thread short3& out_col,
    thread float& out_sse,
    thread bool& out_fast_ok,
    thread bool& out_rd_ok,
    uint tid
) {
    static_assert(TG == 32u, "tg_mean_color_16_flat_mt expects single-SIMD TG == 32");
    int sum_y = 0, sum_co = 0, sum_cg = 0;
    int sum_y2 = 0, sum_co2 = 0, sum_cg2 = 0;
    int min_y = 1000, max_y = -1000;
    int min_co = 1000, max_co = -1000;
    int min_cg = 1000, max_cg = -1000;
    int dx_y = 0, dy_y = 0, dx_co = 0, dy_co = 0, dx_cg = 0, dy_cg = 0;
    for (uint i = tid; i < 256u; i += 32u) {
        uint r = i >> 4;
        uint c = i & 15u;
        int yv = int(sy[i]), cov = int(sco[i]), cgv = int(scg[i]);
        sum_y  += yv;       sum_co  += cov;       sum_cg  += cgv;
        sum_y2 += yv * yv;  sum_co2 += cov * cov; sum_cg2 += cgv * cgv;
        min_y = min(min_y, yv); max_y = max(max_y, yv);
        min_co = min(min_co, cov); max_co = max(max_co, cov);
        min_cg = min(min_cg, cgv); max_cg = max(max_cg, cgv);
        if (c < 8u) { dx_y -= yv; dx_co -= cov; dx_cg -= cgv; }
        else        { dx_y += yv; dx_co += cov; dx_cg += cgv; }
        if (r < 8u) { dy_y -= yv; dy_co -= cov; dy_cg -= cgv; }
        else        { dy_y += yv; dy_co += cov; dy_cg += cgv; }
    }
    int tsy = simd_sum(sum_y), tsco = simd_sum(sum_co), tscg = simd_sum(sum_cg);
    int tsy2 = simd_sum(sum_y2), tsco2 = simd_sum(sum_co2), tscg2 = simd_sum(sum_cg2);
    int ry = max(simd_max(max_y) - simd_min(min_y), 0);
    int rco = max(simd_max(max_co) - simd_min(min_co), 0);
    int rcg = max(simd_max(max_cg) - simd_min(min_cg), 0);
    int tdx_y = simd_sum(dx_y), tdy_y = simd_sum(dy_y);
    int tdx_co = simd_sum(dx_co), tdy_co = simd_sum(dy_co);
    int tdx_cg = simd_sum(dx_cg), tdy_cg = simd_sum(dy_cg);
    short my  = short(clamp((tsy + 128) / 256, 0, 255));
    short mco = short(clamp(div_round_i32(tsco, 256), -255, 255));
    short mcg = short(clamp(div_round_i32(tscg, 256), -255, 255));
    out_col = short3(my, mco, mcg);
    int ey_i  = tsy2  - 2 * int(my)  * tsy  + 256 * int(my)  * int(my);
    int eco_i = tsco2 - 2 * int(mco) * tsco + 256 * int(mco) * int(mco);
    int ecg_i = tscg2 - 2 * int(mcg) * tscg + 256 * int(mcg) * int(mcg);
    out_sse = float(ey_i) + float(eco_i) * W_CO + float(ecg_i) * W_CG;
    out_fast_ok = solid_flatness_ok(ry, rco, rcg, tdx_y, tdy_y, tdx_co, tdy_co, tdx_cg, tdy_cg, 128, 128, true);
    out_rd_ok   = solid_flatness_ok(ry, rco, rcg, tdx_y, tdy_y, tdx_co, tdy_co, tdx_cg, tdy_cg, 128, 128, false);
}

// Single-pass exact-integer mean color + SSE over a device rectangle (1 pass + 1 fused reduction!)
template <uint TG>
inline void tg_mean_color_rect_mt(
    device const short* cur_ycc,
    uint x0,
    uint y0,
    uint rw,
    uint rh,
    constant EncodeUniforms& u,
    thread short3& out_col,
    thread float& out_sse,
    threadgroup uint* tg_red,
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
    int sy2 = 0, sco2 = 0, scg2 = 0;
    for (uint i = tid; i < total; i += TG) {
        uint r = i / len_x;
        uint c = i % len_x;
        uint idx = (y0 + r) * u.width + (x0 + c);
        int yv = int(py[idx]), cov = int(pco[idx]), cgv = int(pcg[idx]);
        sy += yv; sco += cov; scg += cgv;
        sy2 += yv * yv; sco2 += cov * cov; scg2 += cgv * cgv;
    }
    int tsy, tsco, tscg, tsy2, tsco2, tscg2;
    tg_reduce_sum6_i32<TG>(sy, sco, scg, sy2, sco2, scg2, tsy, tsco, tscg, tsy2, tsco2, tscg2, tg_red, tid);
    int cnt = max(int(total), 1);
    short my  = short(clamp((tsy + cnt / 2) / cnt, 0, 255));
    short mco = short(clamp(div_round_i32(tsco, cnt), -255, 255));
    short mcg = short(clamp(div_round_i32(tscg, cnt), -255, 255));
    out_col = short3(my, mco, mcg);
    int ey_i  = tsy2  - 2 * int(my)  * tsy  + cnt * int(my)  * int(my);
    int eco_i = tsco2 - 2 * int(mco) * tsco + cnt * int(mco) * int(mco);
    int ecg_i = tscg2 - 2 * int(mcg) * tscg + cnt * int(mcg) * int(mcg);
    out_sse = float(ey_i) + float(eco_i) * W_CO + float(ecg_i) * W_CG;
}

template <uint TG>
inline float tg_plane_sse_mt(const threadgroup short* a, const threadgroup short* b, uint cnt, threadgroup uint* tg_red, uint tid) {
    float acc = 0.0f;
    for (uint i = tid; i < cnt; i += TG) {
        float d = float(int(a[i]) - int(b[i]));
        acc += d * d;
    }
    return tg_reduce_sum_f32<TG>(acc, tg_red, tid);
}

inline float tg_plane_sse(const threadgroup short* a, const threadgroup short* b, uint cnt, uint tid) {
    return tg_plane_sse_mt<32u>(a, b, cnt, nullptr, tid);
}

template <uint TG>
inline void tg_plane_sse2_mt(
    const threadgroup short* a0, const threadgroup short* b0,
    const threadgroup short* a1, const threadgroup short* b1,
    uint cnt,
    thread float& out_s0, thread float& out_s1,
    threadgroup uint* tg_red, uint tid
) {
    float e0 = 0.0f, e1 = 0.0f;
    for (uint i = tid; i < cnt; i += TG) {
        float d0 = float(int(a0[i]) - int(b0[i]));
        float d1 = float(int(a1[i]) - int(b1[i]));
        e0 += d0 * d0;
        e1 += d1 * d1;
    }
    tg_reduce_sum2_f32<TG>(e0, e1, out_s0, out_s1, tg_red, tid);
}

template <uint TG>
inline float tg_plane_sse3_mt(
    const threadgroup short* sy,  const threadgroup short* py,
    const threadgroup short* sco, const threadgroup short* pco,
    const threadgroup short* scg, const threadgroup short* pcg,
    uint cnt, threadgroup uint* tg_red, uint tid
) {
    float ey = 0.0f, eco = 0.0f, ecg = 0.0f;
    for (uint i = tid; i < cnt; i += TG) {
        float dy  = float(int(sy[i])  - int(py[i]));
        float dco = float(int(sco[i]) - int(pco[i]));
        float dcg = float(int(scg[i]) - int(pcg[i]));
        ey  += dy  * dy;
        eco += dco * dco;
        ecg += dcg * dcg;
    }
    float ty, tco, tcg;
    tg_reduce_sum3_f32<TG>(ey, eco, ecg, ty, tco, tcg, tg_red, tid);
    return ty + tco * W_CO + tcg * W_CG;
}

// How far a step in the reconstruction exceeds the source's, squared.
inline float false_edge(float recon_step, float src_step) {
    float v = max(0.0f, abs(recon_step) - 2.0f * abs(src_step) - FALSE_EDGE_FLOOR);
    return v * v;
}

// The false edges `py` shows against the source `sy` in an N x N block.
template <uint TG, uint N>
inline float tg_false_edges(const threadgroup short* sy, const threadgroup short* py, threadgroup uint* tg_red, uint tid) {
    float e = 0.0f;
    for (uint i = tid; i < N * N; i += TG) {
        float s0 = float(sy[i]), p0 = float(py[i]);
        if ((i & (N - 1u)) != N - 1u) e += false_edge(float(py[i + 1u]) - p0, float(sy[i + 1u]) - s0);
        if (i + N < N * N) e += false_edge(float(py[i + N]) - p0, float(sy[i + N]) - s0);
    }
    float a, b, c;
    tg_reduce_sum3_f32<TG>(e, 0.0f, 0.0f, a, b, c, tg_red, tid);
    return a;
}

// The same for a block of the last frame's reconstruction, whose source is `src`.
template <uint TG, uint N>
inline float recon_false_edges(
    device const short* src, device const short* rec, uint stride, uint h, uint x0, uint y0, threadgroup uint* tg_red, uint tid
) {
    float e = 0.0f;
    uint max_c = min(N, stride - x0), max_r = min(N, h - y0);
    for (uint i = tid; i < N * N; i += TG) {
        uint r = i / N, c = i & (N - 1u);
        if (r >= max_r || c >= max_c) continue;
        uint k = (y0 + r) * stride + x0 + c;
        float s0 = float(src[k]), p0 = float(rec[k]);
        if (c + 1u < max_c) e += false_edge(float(rec[k + 1u]) - p0, float(src[k + 1u]) - s0);
        if (r + 1u < max_r) e += false_edge(float(rec[k + stride]) - p0, float(src[k + stride]) - s0);
    }
    float a, b, c;
    tg_reduce_sum3_f32<TG>(e, 0.0f, 0.0f, a, b, c, tg_red, tid);
    return a;
}

template <uint TG>
inline uint tg_plane_sad_mt(const threadgroup short* a, const threadgroup short* b, uint cnt, threadgroup uint* tg_red, uint tid) {
    uint acc = 0u;
    for (uint i = tid; i < cnt; i += TG) {
        acc += uint(abs(int(a[i]) - int(b[i])));
    }
    return tg_reduce_sum_u32<TG>(acc, tg_red, tid);
}

inline uint tg_plane_sad(const threadgroup short* a, const threadgroup short* b, uint cnt, uint tid) {
    return tg_plane_sad_mt<32u>(a, b, cnt, nullptr, tid);
}

// Single-pass exact-integer mean color + SSE in TG memory (1 pass + 1 fused reduction!)
template <uint TG>
inline void tg_mean_color_tg_mt(
    const threadgroup short* sy,
    const threadgroup short* sco,
    const threadgroup short* scg,
    uint cnt,
    thread short3& out_col,
    thread float& out_sse,
    threadgroup uint* tg_red,
    uint tid
) {
    int sum_y = 0, sum_co = 0, sum_cg = 0;
    int sum_y2 = 0, sum_co2 = 0, sum_cg2 = 0;
    for (uint i = tid; i < cnt; i += TG) {
        int yv = int(sy[i]), cov = int(sco[i]), cgv = int(scg[i]);
        sum_y  += yv;       sum_co  += cov;       sum_cg  += cgv;
        sum_y2 += yv * yv;  sum_co2 += cov * cov; sum_cg2 += cgv * cgv;
    }
    int tsy, tsco, tscg, tsy2, tsco2, tscg2;
    tg_reduce_sum6_i32<TG>(sum_y, sum_co, sum_cg, sum_y2, sum_co2, sum_cg2, tsy, tsco, tscg, tsy2, tsco2, tscg2, tg_red, tid);
    int icnt = max(int(cnt), 1);
    short my  = short(clamp((tsy + icnt / 2) / icnt, 0, 255));
    short mco = short(clamp(div_round_i32(tsco, icnt), -255, 255));
    short mcg = short(clamp(div_round_i32(tscg, icnt), -255, 255));
    out_col = short3(my, mco, mcg);
    int ey_i  = tsy2  - 2 * int(my)  * tsy  + icnt * int(my)  * int(my);
    int eco_i = tsco2 - 2 * int(mco) * tsco + icnt * int(mco) * int(mco);
    int ecg_i = tscg2 - 2 * int(mcg) * tscg + icnt * int(mcg) * int(mcg);
    out_sse = float(ey_i) + float(eco_i) * W_CO + float(ecg_i) * W_CG;
}

inline void tg_mean_color_tg(
    const threadgroup short* sy,
    const threadgroup short* sco,
    const threadgroup short* scg,
    uint cnt,
    thread short3& out_col,
    thread float& out_sse,
    uint tid
) {
    tg_mean_color_tg_mt<32u>(sy, sco, scg, cnt, out_col, out_sse, nullptr, tid);
}

template <uint TG = 32u>
inline void tg_downsample_2x(
    const threadgroup short* src,
    uint n,
    threadgroup short* dst,
    uint tid
) {
    uint sn = n >> 1;
    uint scnt = sn * sn;
    uint log2_sn = (sn == 4u) ? 2u : ((sn == 8u) ? 3u : 4u);
    uint sn_mask = sn - 1u;
    for (uint i = tid; i < scnt; i += TG) {
        uint sy = i >> log2_sn;
        uint sx = i & sn_mask;
        uint r0 = (sy << 1) * n + (sx << 1);
        int a = int(src[r0]);
        int b = int(src[r0 + 1u]);
        int c = int(src[r0 + n]);
        int d = int(src[r0 + n + 1u]);
        dst[i] = short(div_round_i32(a + b + c + d, 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Downsample 2x and return exact within-2x2-box alias SSE (for zero-IDCT Parseval 4:2:0 chroma!).
template <uint TG>
inline float tg_downsample_2x_with_var_mt(
    const threadgroup short* src,
    uint n,
    threadgroup short* dst,
    threadgroup uint* tg_red,
    uint tid
) {
    uint sn = n >> 1;
    uint scnt = sn * sn;
    uint log2_sn = (sn == 4u) ? 2u : ((sn == 8u) ? 3u : 4u);
    uint sn_mask = sn - 1u;
    float lane_var = 0.0f;
    for (uint i = tid; i < scnt; i += TG) {
        uint sy = i >> log2_sn;
        uint sx = i & sn_mask;
        uint r0 = (sy << 1) * n + (sx << 1);
        int a = int(src[r0]);
        int b = int(src[r0 + 1u]);
        int c = int(src[r0 + n]);
        int d = int(src[r0 + n + 1u]);
        int m = div_round_i32(a + b + c + d, 4);
        dst[i] = short(m);
        float da = float(a - m), db = float(b - m), dc = float(c - m), dd = float(d - m);
        lane_var += da * da + db * db + dc * dc + dd * dd;
    }
    float total_var = tg_reduce_sum_f32<TG>(lane_var, tg_red, tid);
    if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
    return total_var;
}

inline float tg_downsample_2x_with_var(
    const threadgroup short* src,
    uint n,
    threadgroup short* dst,
    uint tid
) {
    return tg_downsample_2x_with_var_mt<32u>(src, n, dst, nullptr, tid);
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

// Compute exact `cost_coeff_block` in TG memory in parallel across 32 lanes (used for DPCM).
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
    for (uint i = tid; i < cnt; i += 32u) {
        tg_mag[i] = uchar(min(abs(int(q2d[i])), 4));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel CG mask + pos mask via 32 threads
    ulong local_mask = 0UL;
    ulong local_pos = 0UL;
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
        if (nz) {
            local_mask |= (1UL << cg_idx);
            local_pos |= (1UL << cg_pos);
        }
    }
    ulong cg_mask = (ulong(simd_or(uint(local_mask >> 32))) << 32) | ulong(simd_or(uint(local_mask)));
    ulong cg_pos_mask = (ulong(simd_or(uint(local_pos >> 32))) << 32) | ulong(simd_or(uint(local_pos)));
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

    float lane_b = 0.0f;
    for (uint cg_idx = tid; cg_idx <= last_cg; cg_idx += 32u) {
        uint cg_pos = cg_scan_lookup(m, cg_idx);
        uint cgx = cg_pos % m;
        uint cgy = cg_pos / m;
        bool is_coded = ((cg_mask >> cg_idx) & 1UL) != 0UL;
        if (cg_idx < last_cg) {
            uint cg_nb = ((cgx + 1u < m && ((cg_pos_mask >> (cgy * m + cgx + 1u)) & 1UL) != 0UL) ? 1u : 0u)
                       + ((cgy + 1u < m && ((cg_pos_mask >> ((cgy + 1u) * m + cgx)) & 1UL) != 0UL) ? 1u : 0u);
            lane_b += sym_cost(lut, cg_coded_ctx_id(is_chroma, cg_nb), is_coded ? 1u : 0u);
        }
        if (!is_coded) continue;
        uint start_sk = (cg_idx == last_cg) ? sub_eob : 15u;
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
            lane_b += cost_coeff_cg_val(lut, is_chroma, n, gx, gy, uint(abs(int(v))), nb, is_imp);
            if (v != 0) any_nz = true;
        }
    }
    return sym_cost(lut, cbp_ctx, 1u)
         + cost_last_cg_val(lut, n, last_cg)
         + sym_cost(lut, CTX_SUB_EOB, sub_eob)
         + simd_sum(lane_b);
}

inline uint exact_recip_u32(int step) {
    uint s = uint(max(step, 1));
    if (s <= 1u) return 0u;
    return uint((0x100000000UL + ulong(s) - 1UL) / ulong(s));
}

inline int fast_div_pos_exact(int num, int step, uint recip) {
    if (step <= 1) return num;
    return int((ulong(uint(num)) * ulong(recip)) >> 32);
}

// Fast single-pass multi-SIMD Parseval deadzone R-D probe (N in {4, 8, 16, 32}; ZERO extra barriers, ZERO CG loops, ZERO IDCT!).
// Used ONLY for uncommitted split-decision / mode-selection probes (`FAST_PROBE == true`).
template <uint N, uint TG>
inline bool tg_quantize_fast_probe_mt(
    const threadgroup short* residual,
    uint tx,
    int qstep,
    bool is_chroma,
    float lambda_eff,
    constant CostLut& lut,
    threadgroup int* raw_or_dq,
    threadgroup int* tmp,
    threadgroup uint* tg_red,
    thread float& out_bits,
    thread float& out_sse,
    uint tid,
    bool lf_only = false
) {
    constexpr uint CNT = N * N;
    constexpr uint LOG2_N = (N == 4u) ? 2u : ((N == 8u) ? 3u : ((N == 16u) ? 4u : 5u));
    constexpr uint N_MASK = N - 1u;
    uint cbp_ctx = is_chroma ? CTX_CBP_C : CTX_CBP_Y;

    tg_forward_tx_t<N, TG>(residual, tx, raw_or_dq, tmp, tid);

    bool is_dct = (tx == TX_DCT_DCT);
    int const_step = (tx == TX_IDTX) ? (max(qstep / GSC_TX_SCALE, 1) * GSC_TX_SCALE) : max(qstep, 1);
    uint const_recip = exact_recip_u32(const_step);
    int qsteps[8];
    uint qrecips[8];
    if (is_dct) {
        for (uint k = 0u; k < 8u; ++k) {
            int st = coeff_qstep_from_idx(qstep, k);
            qsteps[k] = st;
            qrecips[k] = exact_recip_u32(st);
        }
    } else {
        qsteps[0] = const_step;
        qrecips[0] = const_recip;
    }

    const float inv_scale2 = 1.0f / 16.0f;
    float cbp0_bits = sym_cost(lut, cbp_ctx, 0u);
    float cbp1_bits = sym_cost(lut, cbp_ctx, 1u);

    ulong local_cg_mask = 0UL;
    uint local_nz_cnt = 0u;
    float lane_zd = 0.0f;
    float lane_d = 0.0f;
    float lane_b = 0.0f;
    constexpr uint LF_DIAG_CAP = N >> 2;
    #pragma clang loop unroll(disable)
    for (uint pos = tid; pos < CNT; pos += TG) {
        uint gx = pos & N_MASK;
        uint gy = pos >> LOG2_N;
        bool drop_ac = lf_only && (gx >= 4u || gy >= 4u || (gx + gy) > LF_DIAG_CAP);
        int step;
        uint recip;
        if (is_dct) {
            uint fidx = freq_idx_t<N>(gx, gy);
            step = qsteps[fidx];
            recip = qrecips[fidx];
        } else {
            step = const_step;
            recip = const_recip;
        }
        int v = raw_or_dq[pos];
        float vf = float(v);
        float zd = (vf * vf) * inv_scale2;
        lane_zd += zd;
        int a = abs(v);
        int zbin = (step * 11 + 8) >> 4;
        if (!drop_ac && a >= zbin) {
            int rnd = (step * 5 + 8) >> 4;
            uint qm = uint(min(fast_div_pos_exact(a + rnd, step, recip), 4095));
            float qs = (v < 0) ? -float(qm) : float(qm);
            float e = vf - qs * float(step);
            float d_q = (e * e) * inv_scale2;
            float b_q = cost_coeff_cg_val(lut, is_chroma, N, gx, gy, qm, 1u, false);
            if (d_q + lambda_eff * b_q < zd) {
                lane_d += d_q;
                uint cg_idx = 0u;
                if (N == 8u) {
                    cg_idx = ((gy >> 2) << 1) | (gx >> 2);
                } else if (N == 16u) {
                    cg_idx = uint(SCAN4_INV[((gy >> 2) << 2) | (gx >> 2)]);
                } else if (N == 32u) {
                    cg_idx = uint(SCAN8_INV[((gy >> 2) << 3) | (gx >> 2)]);
                }
                local_cg_mask |= (1UL << cg_idx);
                local_nz_cnt += 1u;
                lane_b += b_q;
            } else {
                lane_d += zd;
            }
        } else {
            lane_d += zd;
        }
    }
    ulong cg_mask;
    uint n_nz;
    float total_zd, coded_d, sum_b;
    tg_reduce_fast_probe<TG>(
        local_cg_mask, local_nz_cnt, lane_zd, lane_d, lane_b,
        cg_mask, n_nz, total_zd, coded_d, sum_b, tg_red, tid
    );
    if (cg_mask == 0UL) {
        out_bits = cbp0_bits;
        out_sse = total_zd;
        return false;
    }
    uint last_cg = (N == 32u) ? uint(highest_bit_u64(cg_mask)) : (31u - clz(uint(cg_mask)));
    uint n_coded = (N == 32u) ? (popcount(uint(cg_mask)) + popcount(uint(cg_mask >> 32))) : popcount(uint(cg_mask));
    float sig0_lo = sym_cost(lut, sig_ctx_cg_id(is_chroma, N, 2u, 2u, 0u), 0u);
    int n_zero_coded = max(int(n_coded * 16u) - int(n_nz) - 8, 0);
    float coded_b = cbp1_bits
                  + cost_last_cg_val(lut, N, last_cg)
                  + 2.8f
                  + float(n_coded - 1u) * sym_cost(lut, cg_coded_ctx_id(is_chroma, 1u), 1u)
                  + float(last_cg + 1u - n_coded) * sym_cost(lut, cg_coded_ctx_id(is_chroma, 0u), 0u)
                  + float(n_zero_coded) * sig0_lo
                  + sum_b;
    if (total_zd + lambda_eff * cbp0_bits <= coded_d + lambda_eff * coded_b) {
        out_bits = cbp0_bits;
        out_sse = total_zd;
        return false;
    }
    out_bits = coded_b;
    out_sse = coded_d;
    return true;
}

template <uint N>
inline bool tg_quantize_fast_probe_t(
    const threadgroup short* residual,
    uint tx,
    int qstep,
    bool is_chroma,
    float lambda_eff,
    constant CostLut& lut,
    threadgroup int* raw_or_dq,
    threadgroup int* tmp,
    thread float& out_bits,
    thread float& out_sse,
    uint tid,
    bool lf_only = false
) {
    return tg_quantize_fast_probe_mt<N, 32u>(
        residual, tx, qstep, is_chroma, lambda_eff, lut, raw_or_dq, tmp, nullptr, out_bits, out_sse, tid, lf_only
    );
}

template <uint TG>
inline bool tg_quantize_dpcm_8_mt(
    const threadgroup short* residual,
    uint tx,
    int qstep,
    constant CostLut& lut,
    threadgroup short* q2d,
    threadgroup uchar* tg_mag,
    threadgroup uint* tg_red,
    thread float& out_bits,
    thread float& out_sse,
    uint tid
) {
    int step_px = max(qstep / GSC_TX_SCALE, 1);
    int eff_step = step_px * GSC_TX_SCALE;
    uint eff_recip = exact_recip_u32(eff_step);
    int zbin = (eff_step * 5 + 4) >> 3;
    int rnd = (eff_step * 13 + 16) >> 5;
    uint local_nz = 0u;
    float lane_sse = 0.0f;
    bool horiz = (tx == TX_DPCM_H);
    if (tid < 8u) {
        int pred = 0;
        for (uint k = 0u; k < 8u; ++k) {
            uint idx = horiz ? (tid * 8u + k) : (k * 8u + tid);
            int rv = int(residual[idx]);
            int diff = rv - pred;
            int v = diff * GSC_TX_SCALE;
            int a = abs(v);
            short q = 0;
            if (a >= zbin) {
                int qm = min(fast_div_pos_exact(a + rnd, eff_step, eff_recip), 4095);
                q = (v < 0) ? short(-qm) : short(qm);
            }
            int dq = int(q) * step_px;
            pred = clamp(pred + dq, -512, 512);
            float e = float(rv - pred);
            lane_sse += e * e;
            q2d[idx] = q;
            if (q != 0) local_nz = 1u;
        }
    }
    bool has_nz;
    tg_reduce_any_sum_f32<TG>(local_nz != 0u, lane_sse, has_nz, out_sse, tg_red, tid);
    if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
    out_bits = tg_cost_coeff_block(lut, q2d, 8u, has_nz, false, tg_mag, tid);
    return has_nz;
}

// Compile-time size-specialized, multi-SIMD (`TG in {32, 64, 128}`) FULLY PARALLEL 4x4 CG Parseval RDOQ.
// - ZERO lane-0 serial loops! All level trims run TG-parallel; all CG zero checks run 1-lane-per-CG!
// - 100% deterministic (reads immutable `tg_mag` during parallel level trim) and 100% bit-exact!
// - When `NEED_RECON == false`, skips `tg_inverse_tx_mt<N, TG>` completely and returns exact Parseval `out_sse`!
template <uint N, bool NEED_RECON, uint TG>
inline bool tg_quantize_rdoq_cg_mt(
    const threadgroup short* residual,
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
    threadgroup uint* tg_red,
    thread float& out_bits,
    thread float& out_sse,
    uint tid,
    bool lf_only = false
) {
    constexpr uint CNT = N * N;
    constexpr uint M = N >> 2;
    constexpr uint NUM_CGS = M * M;
    constexpr uint LOG2_N = (N == 4u) ? 2u : ((N == 8u) ? 3u : ((N == 16u) ? 4u : 5u));
    constexpr uint N_MASK = N - 1u;
    uint cbp_ctx = is_chroma ? CTX_CBP_C : CTX_CBP_Y;

    // 1. Forward transform (compile-time size-specialized, multi-SIMD parallel!)
    tg_forward_tx_t<N, TG>(residual, tx, raw_or_dq, tmp, tid);

    // Precompute exact 8-entry step & reciprocal table in registers (zero int divs in inner loops!)
    bool is_dct = (tx == TX_DCT_DCT);
    int const_step = (tx == TX_IDTX) ? (max(qstep / GSC_TX_SCALE, 1) * GSC_TX_SCALE) : max(qstep, 1);
    uint const_recip = exact_recip_u32(const_step);
    int qsteps[8];
    uint qrecips[8];
    if (is_dct) {
        for (uint k = 0u; k < 8u; ++k) {
            int st = coeff_qstep_from_idx(qstep, k);
            qsteps[k] = st;
            qrecips[k] = exact_recip_u32(st);
        }
    } else {
        qsteps[0] = const_step;
        qrecips[0] = const_recip;
    }

    const float inv_scale2 = 1.0f / 16.0f;
    float cbp0_bits = sym_cost(lut, cbp_ctx, 0u);
    float cbp1_bits = sym_cost(lut, cbp_ctx, 1u);

    // 2. Parallel initial rounding + exact `total_zero_d` + initial `tg_mag` (for parallel level trim!)
    uint local_nz = 0u;
    float lane_zd = 0.0f;
    constexpr uint LF_DIAG_CAP = N >> 2;
    #pragma clang loop unroll(disable)
    for (uint pos = tid; pos < CNT; pos += TG) {
        uint gx = pos & N_MASK;
        uint gy = pos >> LOG2_N;
        bool drop_ac = lf_only && (gx >= 4u || gy >= 4u || (gx + gy) > LF_DIAG_CAP);
        int step;
        uint recip;
        if (is_dct) {
            uint fidx = freq_idx_t<N>(gx, gy);
            step = qsteps[fidx];
            recip = qrecips[fidx];
        } else {
            step = const_step;
            recip = const_recip;
        }
        int v = raw_or_dq[pos];
        float vf = float(v);
        lane_zd += (vf * vf) * inv_scale2;
        int a = abs(v);
        short q = 0;
        int zbin = step >> 1;
        if (!drop_ac && a >= zbin) {
            int rnd = (step * 15 + 16) >> 5;
            int qm = min(fast_div_pos_exact(a + rnd, step, recip), 4095);
            q = (v < 0) ? short(-qm) : short(qm);
            if (q != 0) local_nz = 1u;
        }
        q2d[pos] = q;
        tg_mag[pos] = uchar(min(abs(int(q)), 4));
    }
    bool any_init;
    float total_zero_d;
    tg_reduce_any_sum_f32<TG>(local_nz != 0u, lane_zd, any_init, total_zero_d, tg_red, tid);
    if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!any_init) {
        if (NEED_RECON) {
            for (uint pos = tid; pos < CNT; pos += TG) recon_res[pos] = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out_bits = cbp0_bits;
        out_sse = total_zero_d;
        return false;
    }

    // Specialized N == 4 single-CG fully-parallel fast path (called with TG == 32; safe for TG > 32 too)
    if (N == 4u) {
        int win_sk = -1;
        float win_d = total_zero_d;
        float win_b = cbp0_bits;
        if (tid < 32u) {
            uint init_nz_mask = simd_or((tid < 16u && q2d[uint(SCAN4[tid])] != 0) ? (1u << tid) : 0u);
            uint init_last_sk = 31u - clz(init_nz_mask);
            int local_sk = -1;
            if (tid < 16u) {
                uint pos = uint(SCAN4[tid]);
                short q = q2d[pos];
                if (q != 0) {
                    uint gx = pos & 3u;
                    uint gy = pos >> 2;
                    uint nb = tg_nb_mag_rev(tg_mag, 4u, gx, gy);
                    float step = float(is_dct ? qsteps[freq_idx_t<4u>(gx, gy)] : const_step);
                    float v = float(raw_or_dq[pos]);
                    uint abs_q = uint(abs(int(q)));
                    short q_lo = (q > 0) ? short(q - 1) : short(q + 1);
                    uint abs_lo = abs_q - 1u;
                    float e_hi = v - float(q) * step;
                    float e_lo = v - float(q_lo) * step;
                    float d_hi = (e_hi * e_hi) * inv_scale2;
                    float d_lo = (e_lo * e_lo) * inv_scale2;
                    bool is_imp = (tid == init_last_sk);
                    float b_hi = cost_coeff_cg_val(lut, is_chroma, 4u, gx, gy, abs_q, nb, is_imp);
                    float b_lo = (is_imp && abs_lo == 0u)
                        ? cost_coeff_cg_val(lut, is_chroma, 4u, gx, gy, 0u, nb, false)
                        : cost_coeff_cg_val(lut, is_chroma, 4u, gx, gy, abs_lo, nb, is_imp && abs_lo > 0u);
                    if (d_lo + lambda_eff * b_lo < d_hi + lambda_eff * b_hi) {
                        q = q_lo;
                        q2d[pos] = q;
                    }
                    if (q != 0) local_sk = int(tid);
                }
            }
            int cg_last_sk = simd_max(local_sk);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (cg_last_sk >= 0) {
                if (tid < 16u) {
                    tg_mag[tid] = uchar(min(abs(int(q2d[tid])), 4));
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                float top_oh = max(cbp1_bits - cbp0_bits, 0.0f);
                float my_rd = 1e30f;
                float my_d = 0.0f;
                float my_b = 0.0f;
                if (tid <= uint(cg_last_sk)) {
                    uint cand_eob = tid;
                    uint pos_e = uint(SCAN4[cand_eob]);
                    if (q2d[pos_e] != 0) {
                        float d_saving = 0.0f;
                        float b_acc = sym_cost(lut, CTX_SUB_EOB, cand_eob);
                        #pragma clang loop unroll(disable)
                        for (uint sk = 0u; sk <= cand_eob; ++sk) {
                            uint pos = uint(SCAN4[sk]);
                            uint gx = pos & 3u;
                            uint gy = pos >> 2;
                            short q = q2d[pos];
                            if (q != 0) {
                                float v = float(raw_or_dq[pos]);
                                float step = float(is_dct ? qsteps[freq_idx_t<4u>(gx, gy)] : const_step);
                                float e = v - float(q) * step;
                                d_saving += (v * v - e * e) * inv_scale2;
                            }
                            uint nb;
                            if (cand_eob == uint(cg_last_sk)) {
                                nb = tg_nb_mag_rev(tg_mag, 4u, gx, gy);
                            } else {
                                uint s = 0u;
                                if (gx + 1u < 4u) {
                                    uint p1 = gy * 4u + gx + 1u;
                                    if (q2d[p1] == 0 || uint(SCAN4_INV[p1]) <= cand_eob) s += uint(tg_mag[p1]);
                                }
                                if (gy + 1u < 4u) {
                                    uint p2 = (gy + 1u) * 4u + gx;
                                    if (q2d[p2] == 0 || uint(SCAN4_INV[p2]) <= cand_eob) s += uint(tg_mag[p2]);
                                }
                                if (gx + 1u < 4u && gy + 1u < 4u) {
                                    uint p3 = (gy + 1u) * 4u + gx + 1u;
                                    if (q2d[p3] == 0 || uint(SCAN4_INV[p3]) <= cand_eob) s += uint(tg_mag[p3]);
                                }
                                nb = min(s, 4u);
                            }
                            b_acc += cost_coeff_cg_val(lut, is_chroma, 4u, gx, gy, uint(abs(int(q))), nb, sk == cand_eob);
                        }
                        float d_acc = max(total_zero_d - d_saving, 0.0f);
                        my_d = d_acc;
                        my_b = cbp1_bits + b_acc;
                        my_rd = d_acc + lambda_eff * (b_acc + top_oh);
                    }
                }
                float best_rd = simd_min(my_rd);
                win_sk = simd_max((my_rd == best_rd && best_rd < total_zero_d) ? int(tid) : -1);
                win_d = (win_sk >= 0) ? simd_broadcast(my_d, uint(win_sk)) : total_zero_d;
                win_b = (win_sk >= 0) ? simd_broadcast(my_b, uint(win_sk)) : cbp0_bits;
            }
            if (TG > 32u && tid == 0u) {
                tg_red[0] = as_type<uint>(win_sk);
                tg_red[1] = as_type<uint>(win_d);
                tg_red[2] = as_type<uint>(win_b);
            }
        }
        if (TG > 32u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            win_sk = as_type<int>(tg_red[0]);
            win_d  = as_type<float>(tg_red[1]);
            win_b  = as_type<float>(tg_red[2]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (win_sk < 0 || total_zero_d + lambda_eff * cbp0_bits <= win_d + lambda_eff * win_b) {
            if (tid < 16u) {
                q2d[tid] = 0;
                if (NEED_RECON) recon_res[tid] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            out_bits = cbp0_bits;
            out_sse = total_zero_d;
            return false;
        }
        if (tid < 16u && tid > uint(win_sk)) {
            q2d[uint(SCAN4[tid])] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (NEED_RECON) {
            if (tid < 16u) {
                short q = q2d[tid];
                int step = is_dct ? qsteps[freq_idx_t<4u>(tid & 3u, tid >> 2)] : const_step;
                raw_or_dq[tid] = (q != 0) ? (int(q) * step) : 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_inverse_tx_mt<4u, TG>(raw_or_dq, tx, recon_res, tmp, tg_red, tid);
        }
        out_bits = win_b;
        out_sse = win_d;
        return true;
    }

    // 3. General path for N in {8, 16, 32}: TG-PARALLEL level trim (reads immutable `tg_mag`!)
    //    + fused active CG/pos mask build + sparse `tg_mag` update mask!
    ulong local_cg_mask = 0UL;
    ulong local_pos_mask = 0UL;
    uint trim_mask = 0u;
    uint iter_k = 0u;
    #pragma clang loop unroll(disable)
    for (uint pos = tid; pos < CNT; pos += TG, ++iter_k) {
        short q = q2d[pos];
        if (q != 0) {
            uint gx = pos & N_MASK;
            uint gy = pos >> LOG2_N;
            uint nb = tg_nb_mag_rev(tg_mag, N, gx, gy);
            float step = float(is_dct ? qsteps[freq_idx_t<N>(gx, gy)] : const_step);
            float v = float(raw_or_dq[pos]);
            uint abs_q = uint(abs(int(q)));
            short q_lo = (q > 0) ? short(q - 1) : short(q + 1);
            uint abs_lo = abs_q - 1u;
            float e_hi = v - float(q) * step;
            float e_lo = v - float(q_lo) * step;
            float d_hi = (e_hi * e_hi) * inv_scale2;
            float d_lo = (e_lo * e_lo) * inv_scale2;
            float b_hi = cost_coeff_cg_val(lut, is_chroma, N, gx, gy, abs_q, nb, false);
            float b_lo = cost_coeff_cg_val(lut, is_chroma, N, gx, gy, abs_lo, nb, false);
            if (d_lo + lambda_eff * b_lo < d_hi + lambda_eff * b_hi) {
                q = q_lo;
                q2d[pos] = q;
                trim_mask |= (1u << iter_k);
            }
            if (q != 0) {
                uint cg_pos = ((gy >> 2) * M) + (gx >> 2);
                local_pos_mask |= (1UL << cg_pos);
                local_cg_mask |= (1UL << cg_scan_inv_lookup(M, cg_pos));
            }
        }
    }
    ulong active_cg_mask, active_pos_mask;
    bool any_trimmed;
    tg_reduce_or2_u64_any<TG>(
        local_cg_mask, local_pos_mask, trim_mask != 0u,
        active_cg_mask, active_pos_mask, any_trimmed, tg_red, tid
    );
    int max_cg_i = highest_bit_u64(active_cg_mask);
    if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (max_cg_i < 0) {
        if (NEED_RECON) {
            for (uint pos = tid; pos < CNT; pos += TG) recon_res[pos] = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out_bits = cbp0_bits;
        out_sse = total_zero_d;
        return false;
    }

    // Sparse parallel update of `tg_mag` ONLY for trimmed positions (zero work & barrier if none trimmed!)
    if (any_trimmed) {
        while (trim_mask != 0u) {
            uint k = ctz(trim_mask);
            trim_mask &= trim_mask - 1u;
            uint pos = tid + k * TG;
            tg_mag[pos] = uchar(min(abs(int(q2d[pos])), 4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Parallel 1-lane-per-CG interior CG zero-out + exact zero-skip `(b_coeffs, d_saving)` saved in 2 regs/lane!
    float cg_b_saved[2] = { 0.0f, 0.0f };
    float cg_ds_saved[2] = { 0.0f, 0.0f };
    ulong local_kept_cg = 0UL;
    ulong local_kept_pos = 0UL;
    uint it = 0u;
    for (uint cg_idx = tid; cg_idx < NUM_CGS; cg_idx += TG, ++it) {
        if (((active_cg_mask >> cg_idx) & 1UL) == 0UL) continue;
        uint cg_pos = cg_scan_lookup(M, cg_idx);
        uint cgx = cg_pos % M;
        uint cgy = cg_pos / M;
        float cg_ds = 0.0f;
        float cg_bc = 0.0f;
        bool any_above = false;
        #pragma clang loop unroll(disable)
        for (int sk_i = 15; sk_i >= 0; --sk_i) {
            uint sk = uint(sk_i);
            uint spos = uint(SCAN4[sk]);
            uint gx = cgx * 4u + (spos & 3u);
            uint gy = cgy * 4u + (spos >> 2);
            uint pos = gy * N + gx;
            short q = q2d[pos];
            uint nb = tg_nb_mag_rev(tg_mag, N, gx, gy);
            bool is_imp = (cg_idx < uint(max_cg_i)) && (sk == 0u) && !any_above;
            if (q != 0) {
                float v = float(raw_or_dq[pos]);
                float step = float(is_dct ? qsteps[freq_idx_t<N>(gx, gy)] : const_step);
                float e = v - float(q) * step;
                cg_ds += (v * v - e * e) * inv_scale2;
                cg_bc += cost_coeff_cg_val(lut, is_chroma, N, gx, gy, uint(abs(int(q))), nb, is_imp);
                any_above = true;
            } else if (!is_imp) {
                cg_bc += sym_cost(lut, sig_ctx_cg_id(is_chroma, N, gx, gy, nb), 0u);
            }
        }
        bool keep = true;
        if (cg_idx < uint(max_cg_i)) {
            uint cg_nb = ((cgx + 1u < M && ((active_pos_mask >> (cgy * M + cgx + 1u)) & 1UL) != 0UL) ? 1u : 0u)
                       + ((cgy + 1u < M && ((active_pos_mask >> ((cgy + 1u) * M + cgx)) & 1UL) != 0UL) ? 1u : 0u);
            float b_coded = sym_cost(lut, cg_coded_ctx_id(is_chroma, cg_nb), 1u) + cg_bc;
            float b_zero  = sym_cost(lut, cg_coded_ctx_id(is_chroma, cg_nb), 0u);
            if (cg_ds + lambda_eff * b_zero <= lambda_eff * b_coded) {
                keep = false;
                for (uint r = 0u; r < 4u; ++r) {
                    uint row = (cgy * 4u + r) * N + cgx * 4u;
                    q2d[row] = 0; q2d[row + 1u] = 0; q2d[row + 2u] = 0; q2d[row + 3u] = 0;
                    tg_mag[row] = 0u; tg_mag[row + 1u] = 0u; tg_mag[row + 2u] = 0u; tg_mag[row + 3u] = 0u;
                }
            }
        }
        if (keep) {
            local_kept_cg |= (1UL << cg_idx);
            local_kept_pos |= (1UL << cg_pos);
            cg_b_saved[it] = cg_bc;
            cg_ds_saved[it] = cg_ds;
        }
    }
    ulong kept_cg_mask, kept_pos_mask;
    tg_reduce_or2_u64<TG>(local_kept_cg, local_kept_pos, kept_cg_mask, kept_pos_mask, tg_red, tid);
    if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Parallel 16-lane top-CG `sub_eob` & tail-CG trim (runs on SIMD 0, broadcasts via existing barrier!)
    int cur_last_cg = highest_bit_u64(kept_cg_mask);
    float top_win_b = 0.0f;
    float top_win_ds = 0.0f;
    bool top_found = false;
    while (cur_last_cg >= 0 && !top_found) {
        uint cg_idx = uint(cur_last_cg);
        uint cg_pos = cg_scan_lookup(M, cg_idx);
        uint cgx = cg_pos % M;
        uint cgy = cg_pos / M;

        int win_sk = -1;
        float win_d = 0.0f;
        float win_b = 0.0f;
        float cg_zero_d = 0.0f;

        if (tid < 32u) {
            float lane_zero_d = 0.0f;
            float lane_ds = 0.0f;
            uint gx_l = 0u, gy_l = 0u, pos_l = 0u;
            short q_l = 0;
            int local_lsk = -1;
            if (tid < 16u) {
                uint spos = uint(SCAN4[tid]);
                gx_l = cgx * 4u + (spos & 3u);
                gy_l = cgy * 4u + (spos >> 2);
                pos_l = gy_l * N + gx_l;
                float v = float(raw_or_dq[pos_l]);
                lane_zero_d = (v * v) * inv_scale2;
                q_l = q2d[pos_l];
                if (q_l != 0) {
                    local_lsk = int(tid);
                    float step_l = float(is_dct ? qsteps[freq_idx_t<N>(gx_l, gy_l)] : const_step);
                    float e_l = v - float(q_l) * step_l;
                    lane_ds = (v * v - e_l * e_l) * inv_scale2;
                }
            }
            cg_zero_d = simd_sum(lane_zero_d);
            int cg_last_sk = simd_max(local_lsk);
            float pref_ds = simd_prefix_inclusive_sum(lane_ds);
            float lane_bu = 0.0f;
            if (cg_last_sk >= 0 && tid <= uint(cg_last_sk)) {
                uint nb_u = tg_nb_mag_rev(tg_mag, N, gx_l, gy_l);
                lane_bu = cost_coeff_cg_val(
                    lut, is_chroma, N, gx_l, gy_l, uint(abs(int(q_l))), nb_u, tid == uint(cg_last_sk)
                );
            }
            float sum_bu = simd_sum(lane_bu);

            ulong lower_mask = (cg_idx > 0u) ? (kept_cg_mask & ((1UL << cg_idx) - 1UL)) : 0UL;
            int prev_nz = highest_bit_u64(lower_mask);
            float top_oh;
            if (prev_nz >= 0) {
                float dlcg = max(cost_last_cg_val(lut, N, cg_idx) - cost_last_cg_val(lut, N, uint(prev_nz)), 0.0f);
                float skip_cgs = float(cg_idx - 1u - uint(prev_nz)) * sym_cost(lut, cg_coded_ctx_id(is_chroma, 0u), 0u);
                top_oh = dlcg + skip_cgs;
            } else {
                top_oh = max((cbp1_bits + cost_last_cg_val(lut, N, cg_idx)) - cbp0_bits, 0.0f);
            }

            float my_rd = 1e30f;
            float my_d = 0.0f;
            float my_b = 0.0f;
            if (cg_last_sk >= 0 && tid <= uint(cg_last_sk) && q_l != 0) {
                uint cand_eob = tid;
                float b_acc = sym_cost(lut, CTX_SUB_EOB, cand_eob);
                if (cand_eob == uint(cg_last_sk)) {
                    b_acc += sum_bu;
                } else {
                    #pragma clang loop unroll(disable)
                    for (uint sk = 0u; sk <= cand_eob; ++sk) {
                        uint spos = uint(SCAN4[sk]);
                        uint gx = cgx * 4u + (spos & 3u);
                        uint gy = cgy * 4u + (spos >> 2);
                        uint pos = gy * N + gx;
                        short q = q2d[pos];
                        uint s = 0u;
                        if (gx + 1u < N) {
                            uint p1 = gy * N + gx + 1u;
                            bool trimmed = ((gx + 1u) >> 2 == cgx) && ((gy >> 2) == cgy)
                                && (q2d[p1] != 0)
                                && (uint(SCAN4_INV[(gy - cgy * 4u) * 4u + (gx + 1u - cgx * 4u)]) > cand_eob);
                            if (!trimmed) s += uint(tg_mag[p1]);
                        }
                        if (gy + 1u < N) {
                            uint p2 = (gy + 1u) * N + gx;
                            bool trimmed = ((gx >> 2) == cgx) && (((gy + 1u) >> 2) == cgy)
                                && (q2d[p2] != 0)
                                && (uint(SCAN4_INV[(gy + 1u - cgy * 4u) * 4u + (gx - cgx * 4u)]) > cand_eob);
                            if (!trimmed) s += uint(tg_mag[p2]);
                        }
                        if (gx + 1u < N && gy + 1u < N) {
                            uint p3 = (gy + 1u) * N + gx + 1u;
                            bool trimmed = (((gx + 1u) >> 2) == cgx) && (((gy + 1u) >> 2) == cgy)
                                && (q2d[p3] != 0)
                                && (uint(SCAN4_INV[(gy + 1u - cgy * 4u) * 4u + (gx + 1u - cgx * 4u)]) > cand_eob);
                            if (!trimmed) s += uint(tg_mag[p3]);
                        }
                        uint nb = min(s, 4u);
                        b_acc += cost_coeff_cg_val(lut, is_chroma, N, gx, gy, uint(abs(int(q))), nb, sk == cand_eob);
                    }
                }
                float d_acc = max(cg_zero_d - pref_ds, 0.0f);
                my_d = d_acc;
                my_b = b_acc;
                my_rd = d_acc + lambda_eff * (b_acc + top_oh);
            }
            float best_rd = simd_min(my_rd);
            win_sk = simd_max((my_rd == best_rd && best_rd < cg_zero_d) ? int(tid) : -1);
            if (win_sk < 0) {
                if (tid < 16u) {
                    q2d[pos_l] = 0;
                    tg_mag[pos_l] = 0u;
                }
            } else {
                uint bsk = uint(win_sk);
                win_d = simd_broadcast(my_d, bsk);
                win_b = simd_broadcast(my_b, bsk);
                if (tid < 16u && tid > bsk) {
                    q2d[pos_l] = 0;
                    tg_mag[pos_l] = 0u;
                }
            }
            if (TG > 32u && tid == 0u) {
                tg_red[0] = as_type<uint>(win_sk);
                tg_red[1] = as_type<uint>(win_d);
                tg_red[2] = as_type<uint>(win_b);
                tg_red[3] = as_type<uint>(cg_zero_d);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (TG > 32u) {
            win_sk    = as_type<int>(tg_red[0]);
            win_d     = as_type<float>(tg_red[1]);
            win_b     = as_type<float>(tg_red[2]);
            cg_zero_d = as_type<float>(tg_red[3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (win_sk < 0) {
            kept_cg_mask &= ~(1UL << cg_idx);
            kept_pos_mask &= ~(1UL << cg_pos);
            cur_last_cg = highest_bit_u64(kept_cg_mask);
        } else {
            top_win_b = cbp1_bits + cost_last_cg_val(lut, N, cg_idx) + win_b;
            top_win_ds = cg_zero_d - win_d;
            top_found = true;
        }
    }

    if (cur_last_cg < 0) {
        if (NEED_RECON) {
            for (uint pos = tid; pos < CNT; pos += TG) recon_res[pos] = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        out_bits = cbp0_bits;
        out_sse = total_zero_d;
        return false;
    }

    // 7. Parallel exact sum of `total_coded_b` and `acc_d_saving` across all CGs < cur_last_cg!
    float lane_b = 0.0f;
    float lane_ds = 0.0f;
    it = 0u;
    for (uint cg_idx = tid; cg_idx < uint(cur_last_cg); cg_idx += TG, ++it) {
        uint cg_pos = cg_scan_lookup(M, cg_idx);
        uint cgx = cg_pos % M;
        uint cgy = cg_pos / M;
        uint cg_nb = ((cgx + 1u < M && ((kept_pos_mask >> (cgy * M + cgx + 1u)) & 1UL) != 0UL) ? 1u : 0u)
                   + ((cgy + 1u < M && ((kept_pos_mask >> ((cgy + 1u) * M + cgx)) & 1UL) != 0UL) ? 1u : 0u);
        if (((kept_cg_mask >> cg_idx) & 1UL) != 0UL) {
            lane_b += sym_cost(lut, cg_coded_ctx_id(is_chroma, cg_nb), 1u) + cg_b_saved[it];
            lane_ds += cg_ds_saved[it];
        } else {
            lane_b += sym_cost(lut, cg_coded_ctx_id(is_chroma, cg_nb), 0u);
        }
    }
    float sum_b, sum_ds;
    tg_reduce_sum2_f32<TG>(lane_b, lane_ds, sum_b, sum_ds, tg_red, tid);
    float total_coded_b = top_win_b + sum_b;
    float acc_d_saving = top_win_ds + sum_ds;

    float total_coded_d = max(total_zero_d - acc_d_saving, 0.0f);
    if (total_zero_d + lambda_eff * cbp0_bits <= total_coded_d + lambda_eff * total_coded_b) {
        for (uint pos = tid; pos < CNT; pos += TG) {
            q2d[pos] = 0;
            if (NEED_RECON) recon_res[pos] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        out_bits = cbp0_bits;
        out_sse = total_zero_d;
        return false;
    }

    // 8. Dequantize & bit-exact inverse transform (ONLY when spatial recon is needed!)
    if (NEED_RECON) {
        for (uint pos = tid; pos < CNT; pos += TG) {
            short q = q2d[pos];
            int step = is_dct ? qsteps[freq_idx_t<N>(pos & N_MASK, pos >> LOG2_N)] : const_step;
            raw_or_dq[pos] = (q != 0) ? (int(q) * step) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_inverse_tx_mt<N, TG>(raw_or_dq, tx, recon_res, tmp, tg_red, tid);
    }
    out_bits = total_coded_b;
    out_sse = total_coded_d;
    return true;
}

template <uint N, bool NEED_RECON>
inline bool tg_quantize_rdoq_cg_t(
    const threadgroup short* residual,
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
    thread float& out_sse,
    uint tid,
    bool lf_only = false
) {
    return tg_quantize_rdoq_cg_mt<N, NEED_RECON, 32u>(
        residual, tx, qstep, is_chroma, lambda_eff, lut,
        q2d, raw_or_dq, tmp, recon_res, tg_mag, nullptr, out_bits, out_sse, tid, lf_only
    );
}

// Helper: reconstruct spatial residual from already-quantized `q2d` into `recon_res` (bit-exact!)
template <uint N>
inline void tg_dequant_inv_from_tg_t(
    const threadgroup short* q2d,
    uint tx,
    int qstep,
    threadgroup short* recon_res,
    threadgroup int* dq,
    threadgroup int* tmp,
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
    for (uint pos = tid; pos < CNT; pos += 32u) {
        short q = q2d[pos];
        if (q != 0) {
            int step = is_dct ? coeff_qstep_from_idx(qstep, freq_idx_t<N>(pos & N_MASK, pos >> LOG2_N)) : const_step;
            dq[pos] = int(q) * step;
        } else {
            dq[pos] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_inverse_tx_t<N>(dq, tx, recon_res, tmp, tid);
}

// --- Fast GPU Motion Search (mirror of `codec.rs::search_motion`) ---

template <uint TG>
inline float tg_eval_mv_luma_sse_mt(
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
    threadgroup uint* tg_red,
    uint tid
) {
    int w = int(width);
    int h = int(height);
    int ix = int(x0) + (mvx_q >> 2);
    int iy = int(y0) + (mvy_q >> 2);
    uint fx = uint(mvx_q) & 3u;
    uint fy = uint(mvy_q) & 3u;
    uint cnt = n * n;
    uint log2_n = (n == 8u) ? 3u : ((n == 16u) ? 4u : 5u);
    uint n_mask = n - 1u;

    if (fx == 0u && fy == 0u) {
        float acc = 0.0f;
        if (ix >= 0 && iy >= 0 && ix + int(n) <= w && iy + int(n) <= h) {
            uint uix = uint(ix), uiy = uint(iy);
            for (uint i = tid; i < cnt; i += TG) {
                uint r = i >> log2_n;
                uint c = i & n_mask;
                int p = int(ref_y[(uiy + r) * width + (uix + c)]);
                float d = float(int(src_y[i]) - p);
                acc += d * d;
            }
        } else {
            for (uint i = tid; i < cnt; i += TG) {
                int r = int(i >> log2_n);
                int c = int(i & n_mask);
                int p = sample_clamped(ref_y, w, h, ix + c, iy + r);
                float d = float(int(src_y[i]) - p);
                acc += d * d;
            }
        }
        return tg_reduce_sum_f32<TG>(acc, tg_red, tid);
    }
    if (fy == 0u) {
        float acc = 0.0f;
        if (ix >= 3 && iy >= 0 && ix + int(n) + 4 <= w && iy + int(n) <= h) {
            uint uix = uint(ix - 3), uiy = uint(iy);
            if (TG == 32u && n == 32u) {
                for (uint r = 0u; r < 32u; ++r) {
                    int s = simd_qpel_horiz8_32(ref_y + (uiy + r) * width + uix, fx, tid);
                    int p = clamp((s + 32) >> 6, 0, 255);
                    float d = float(int(src_y[(r << 5) | tid]) - p);
                    acc += d * d;
                }
            } else if (TG == 32u && n == 16u) {
                uint lane_r = tid >> 4, lane_c = tid & 15u;
                for (uint rb = 0u; rb < 16u; rb += 2u) {
                    uint r = rb + lane_r;
                    int s = simd_qpel_horiz8_16(ref_y + (uiy + r) * width + uix, fx, lane_r, lane_c);
                    int p = clamp((s + 32) >> 6, 0, 255);
                    float d = float(int(src_y[(r << 4) | lane_c]) - p);
                    acc += d * d;
                }
            } else {
                for (uint i = tid; i < cnt; i += TG) {
                    uint r = i >> log2_n, c = i & n_mask;
                    device const short* rp = ref_y + (uiy + r) * width + (uix + c);
                    int s = QPEL_TAPS[fx][0] * int(rp[0]) + QPEL_TAPS[fx][1] * int(rp[1])
                          + QPEL_TAPS[fx][2] * int(rp[2]) + QPEL_TAPS[fx][3] * int(rp[3])
                          + QPEL_TAPS[fx][4] * int(rp[4]) + QPEL_TAPS[fx][5] * int(rp[5])
                          + QPEL_TAPS[fx][6] * int(rp[6]) + QPEL_TAPS[fx][7] * int(rp[7]);
                    int p = clamp((s + 32) >> 6, 0, 255);
                    float d = float(int(src_y[i]) - p);
                    acc += d * d;
                }
            }
        } else {
            for (uint i = tid; i < cnt; i += TG) {
                int r = int(i >> log2_n), c = int(i & n_mask);
                int sx = ix + c, sy = iy + r, s = 0;
                for (int t = 0; t < 8; ++t) s += QPEL_TAPS[fx][t] * sample_clamped(ref_y, w, h, sx + t - 3, sy);
                int p = clamp((s + 32) >> 6, 0, 255);
                float d = float(int(src_y[i]) - p);
                acc += d * d;
            }
        }
        return tg_reduce_sum_f32<TG>(acc, tg_red, tid);
    }
    if (fx == 0u) {
        float acc = 0.0f;
        if (ix >= 0 && iy >= 3 && ix + int(n) <= w && iy + int(n) + 4 <= h) {
            uint uix = uint(ix), uiy = uint(iy - 3);
            for (uint i = tid; i < cnt; i += TG) {
                uint r = i >> log2_n, c = i & n_mask;
                device const short* rp = ref_y + (uiy + r) * width + (uix + c);
                int s = QPEL_TAPS[fy][0] * int(rp[0])          + QPEL_TAPS[fy][1] * int(rp[width])
                      + QPEL_TAPS[fy][2] * int(rp[2u * width]) + QPEL_TAPS[fy][3] * int(rp[3u * width])
                      + QPEL_TAPS[fy][4] * int(rp[4u * width]) + QPEL_TAPS[fy][5] * int(rp[5u * width])
                      + QPEL_TAPS[fy][6] * int(rp[6u * width]) + QPEL_TAPS[fy][7] * int(rp[7u * width]);
                int p = clamp((s + 32) >> 6, 0, 255);
                float d = float(int(src_y[i]) - p);
                acc += d * d;
            }
        } else {
            for (uint i = tid; i < cnt; i += TG) {
                int r = int(i >> log2_n), c = int(i & n_mask);
                int sx = ix + c, sy = iy + r, s = 0;
                for (int t = 0; t < 8; ++t) s += QPEL_TAPS[fy][t] * sample_clamped(ref_y, w, h, sx, sy + t - 3);
                int p = clamp((s + 32) >> 6, 0, 255);
                float d = float(int(src_y[i]) - p);
                acc += d * d;
            }
        }
        return tg_reduce_sum_f32<TG>(acc, tg_red, tid);
    }
    // Separable 2D 8-tap (short intermediate fits max |acc| <= 112*255 = 28560 < 32767!)
    threadgroup short* tg_h16 = (threadgroup short*)tg_h;
    uint tmp_cnt = (n + 7u) * n;
    if (ix >= 3 && iy >= 3 && ix + int(n) + 4 <= w && iy + int(n) + 4 <= h) {
        uint uix = uint(ix - 3), uiy = uint(iy - 3);
        if (TG == 32u && n == 32u) {
            for (uint r = 0u; r < 39u; ++r) {
                tg_h16[(r << 5) | tid] = short(simd_qpel_horiz8_32(ref_y + (uiy + r) * width + uix, fx, tid));
            }
        } else if (TG == 32u && n == 16u) {
            uint lane_r = tid >> 4, lane_c = tid & 15u;
            for (uint rb = 0u; rb < 23u; rb += 2u) {
                uint r = min(rb + lane_r, 22u);
                int s = simd_qpel_horiz8_16(ref_y + (uiy + r) * width + uix, fx, lane_r, lane_c);
                if (rb + lane_r < 23u) tg_h16[(r << 4) | lane_c] = short(s);
            }
        } else {
            for (uint i = tid; i < tmp_cnt; i += TG) {
                uint r = i >> log2_n, c = i & n_mask;
                device const short* rp = ref_y + (uiy + r) * width + (uix + c);
                int s = QPEL_TAPS[fx][0] * int(rp[0]) + QPEL_TAPS[fx][1] * int(rp[1])
                      + QPEL_TAPS[fx][2] * int(rp[2]) + QPEL_TAPS[fx][3] * int(rp[3])
                      + QPEL_TAPS[fx][4] * int(rp[4]) + QPEL_TAPS[fx][5] * int(rp[5])
                      + QPEL_TAPS[fx][6] * int(rp[6]) + QPEL_TAPS[fx][7] * int(rp[7]);
                tg_h16[i] = short(s);
            }
        }
    } else {
        for (uint i = tid; i < tmp_cnt; i += TG) {
            int r = int(i >> log2_n), c = int(i & n_mask);
            int sy = iy + r - 3, sx = ix + c, s = 0;
            for (int t = 0; t < 8; ++t) s += QPEL_TAPS[fx][t] * sample_clamped(ref_y, w, h, sx + t - 3, sy);
            tg_h16[i] = short(s);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    for (uint i = tid; i < cnt; i += TG) {
        uint r = i >> log2_n, c = i & n_mask;
        int s = QPEL_TAPS[fy][0] * int(tg_h16[r * n + c])        + QPEL_TAPS[fy][1] * int(tg_h16[(r + 1u) * n + c])
              + QPEL_TAPS[fy][2] * int(tg_h16[(r + 2u) * n + c]) + QPEL_TAPS[fy][3] * int(tg_h16[(r + 3u) * n + c])
              + QPEL_TAPS[fy][4] * int(tg_h16[(r + 4u) * n + c]) + QPEL_TAPS[fy][5] * int(tg_h16[(r + 5u) * n + c])
              + QPEL_TAPS[fy][6] * int(tg_h16[(r + 6u) * n + c]) + QPEL_TAPS[fy][7] * int(tg_h16[(r + 7u) * n + c]);
        int p = clamp((s + 2048) >> 12, 0, 255);
        float d = float(int(src_y[i]) - p);
        acc += d * d;
    }
    return tg_reduce_sum_f32<TG>(acc, tg_red, tid);
}

// Fast bilinear qpel MC into TG memory (for uncommitted split probes only; committed recon uses exact 8-tap!)
template <uint TG = 32u>
inline void tg_mc_block_qpel_fast(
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
    uint tid
) {
    int w = int(width);
    int h = int(height);
    int ix = int(x0) + (mvx_q >> 2);
    int iy = int(y0) + (mvy_q >> 2);
    uint fx = uint(mvx_q) & 3u;
    uint fy = uint(mvy_q) & 3u;
    uint cnt = n * n;
    uint log2_n = (n == 8u) ? 3u : ((n == 16u) ? 4u : 5u);
    uint n_mask = n - 1u;

    if (fx == 0u && fy == 0u) {
        if (ix >= 0 && iy >= 0 && ix + int(n) <= w && iy + int(n) <= h) {
            uint uix = uint(ix), uiy = uint(iy);
            for (uint i = tid; i < cnt; i += TG) {
                out_blk[i] = ref_plane[(uiy + (i >> log2_n)) * width + (uix + (i & n_mask))];
            }
        } else {
            for (uint i = tid; i < cnt; i += TG) {
                out_blk[i] = short(sample_clamped(ref_plane, w, h, ix + int(i & n_mask), iy + int(i >> log2_n)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        return;
    }
    int wx1 = int(fx), wx0 = 4 - wx1;
    int wy1 = int(fy), wy0 = 4 - wy1;
    bool in_bounds = (ix >= 0 && iy >= 0 && ix + int(n) < w && iy + int(n) < h);
    if (fy == 0u) {
        if (in_bounds) {
            uint uix = uint(ix), uiy = uint(iy);
            for (uint i = tid; i < cnt; i += TG) {
                uint idx = (uiy + (i >> log2_n)) * width + (uix + (i & n_mask));
                int p = (wx0 * int(ref_plane[idx]) + wx1 * int(ref_plane[idx + 1u]) + 2) >> 2;
                out_blk[i] = short(clamp_plane_val(p, plane));
            }
        } else {
            for (uint i = tid; i < cnt; i += TG) {
                int r = int(i >> log2_n), c = int(i & n_mask);
                int p = (wx0 * sample_clamped(ref_plane, w, h, ix + c, iy + r)
                       + wx1 * sample_clamped(ref_plane, w, h, ix + c + 1, iy + r) + 2) >> 2;
                out_blk[i] = short(clamp_plane_val(p, plane));
            }
        }
    } else if (fx == 0u) {
        if (in_bounds) {
            uint uix = uint(ix), uiy = uint(iy);
            for (uint i = tid; i < cnt; i += TG) {
                uint idx = (uiy + (i >> log2_n)) * width + (uix + (i & n_mask));
                int p = (wy0 * int(ref_plane[idx]) + wy1 * int(ref_plane[idx + width]) + 2) >> 2;
                out_blk[i] = short(clamp_plane_val(p, plane));
            }
        } else {
            for (uint i = tid; i < cnt; i += TG) {
                int r = int(i >> log2_n), c = int(i & n_mask);
                int p = (wy0 * sample_clamped(ref_plane, w, h, ix + c, iy + r)
                       + wy1 * sample_clamped(ref_plane, w, h, ix + c, iy + r + 1) + 2) >> 2;
                out_blk[i] = short(clamp_plane_val(p, plane));
            }
        }
    } else if (in_bounds) {
        uint uix = uint(ix), uiy = uint(iy);
        for (uint i = tid; i < cnt; i += TG) {
            uint idx = (uiy + (i >> log2_n)) * width + (uix + (i & n_mask));
            int top = wx0 * int(ref_plane[idx]) + wx1 * int(ref_plane[idx + 1u]);
            int bot = wx0 * int(ref_plane[idx + width]) + wx1 * int(ref_plane[idx + width + 1u]);
            int p = (wy0 * top + wy1 * bot + 8) >> 4;
            out_blk[i] = short(clamp_plane_val(p, plane));
        }
    } else {
        for (uint i = tid; i < cnt; i += TG) {
            int r = int(i >> log2_n), c = int(i & n_mask);
            int p00 = sample_clamped(ref_plane, w, h, ix + c, iy + r);
            int p01 = sample_clamped(ref_plane, w, h, ix + c + 1, iy + r);
            int p10 = sample_clamped(ref_plane, w, h, ix + c, iy + r + 1);
            int p11 = sample_clamped(ref_plane, w, h, ix + c + 1, iy + r + 1);
            int p = (wy0 * (wx0 * p00 + wx1 * p01) + wy1 * (wx0 * p10 + wx1 * p11) + 8) >> 4;
            out_blk[i] = short(clamp_plane_val(p, plane));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fast bilinear qpel luma SSE for motion search (8x fewer DRAM reads than 8-tap during search;
// exact 8-tap `tg_mc_block_qpel` is still used for final reconstruction and no-resid SSE!)
template <uint TG>
inline float tg_eval_mv_luma_sse_fast_mt(
    const threadgroup short* src_y,
    device const short* ref_y,
    uint width,
    uint height,
    uint x0,
    uint y0,
    uint n,
    int mvx_q,
    int mvy_q,
    bool subsample_2x,
    threadgroup uint* tg_red,
    uint tid
) {
    int w = int(width);
    int h = int(height);
    int ix = int(x0) + (mvx_q >> 2);
    int iy = int(y0) + (mvy_q >> 2);
    uint fx = uint(mvx_q) & 3u;
    uint fy = uint(mvy_q) & 3u;
    uint log2_n = (n == 8u) ? 3u : ((n == 16u) ? 4u : 5u);
    uint n_mask = n - 1u;
    uint stride_r = subsample_2x ? 2u : 1u;
    uint rows = subsample_2x ? (n >> 1) : n;
    uint total = rows * n;
    float scale = subsample_2x ? 2.0f : 1.0f;

    if (fx == 0u && fy == 0u) {
        float acc = 0.0f;
        if (ix >= 0 && iy >= 0 && ix + int(n) <= w && iy + int(n) <= h) {
            uint uix = uint(ix), uiy = uint(iy);
            for (uint i = tid; i < total; i += TG) {
                uint r = (i >> log2_n) * stride_r;
                uint c = i & n_mask;
                int p = int(ref_y[(uiy + r) * width + (uix + c)]);
                float d = float(int(src_y[(r << log2_n) | c]) - p);
                acc += d * d;
            }
        } else {
            for (uint i = tid; i < total; i += TG) {
                int r = int((i >> log2_n) * stride_r);
                int c = int(i & n_mask);
                int p = sample_clamped(ref_y, w, h, ix + c, iy + r);
                float d = float(int(src_y[(uint(r) << log2_n) | uint(c)]) - p);
                acc += d * d;
            }
        }
        return tg_reduce_sum_f32<TG>(acc, tg_red, tid) * scale;
    }

    int wx1 = int(fx), wx0 = 4 - wx1;
    int wy1 = int(fy), wy0 = 4 - wy1;
    float acc = 0.0f;
    bool in_bounds = (ix >= 0 && iy >= 0 && ix + int(n) < w && iy + int(n) < h);
    if (fy == 0u) {
        if (in_bounds) {
            uint uix = uint(ix), uiy = uint(iy);
            for (uint i = tid; i < total; i += TG) {
                uint r = (i >> log2_n) * stride_r, c = i & n_mask;
                uint idx = (uiy + r) * width + (uix + c);
                int p = (wx0 * int(ref_y[idx]) + wx1 * int(ref_y[idx + 1u]) + 2) >> 2;
                float d = float(int(src_y[(r << log2_n) | c]) - p);
                acc += d * d;
            }
        } else {
            for (uint i = tid; i < total; i += TG) {
                int r = int((i >> log2_n) * stride_r), c = int(i & n_mask);
                int p0 = sample_clamped(ref_y, w, h, ix + c, iy + r);
                int p1 = sample_clamped(ref_y, w, h, ix + c + 1, iy + r);
                int p = (wx0 * p0 + wx1 * p1 + 2) >> 2;
                float d = float(int(src_y[(uint(r) << log2_n) | uint(c)]) - p);
                acc += d * d;
            }
        }
        return tg_reduce_sum_f32<TG>(acc, tg_red, tid) * scale;
    }
    if (fx == 0u) {
        if (in_bounds) {
            uint uix = uint(ix), uiy = uint(iy);
            for (uint i = tid; i < total; i += TG) {
                uint r = (i >> log2_n) * stride_r, c = i & n_mask;
                uint idx = (uiy + r) * width + (uix + c);
                int p = (wy0 * int(ref_y[idx]) + wy1 * int(ref_y[idx + width]) + 2) >> 2;
                float d = float(int(src_y[(r << log2_n) | c]) - p);
                acc += d * d;
            }
        } else {
            for (uint i = tid; i < total; i += TG) {
                int r = int((i >> log2_n) * stride_r), c = int(i & n_mask);
                int p0 = sample_clamped(ref_y, w, h, ix + c, iy + r);
                int p1 = sample_clamped(ref_y, w, h, ix + c, iy + r + 1);
                int p = (wy0 * p0 + wy1 * p1 + 2) >> 2;
                float d = float(int(src_y[(uint(r) << log2_n) | uint(c)]) - p);
                acc += d * d;
            }
        }
        return tg_reduce_sum_f32<TG>(acc, tg_red, tid) * scale;
    }
    if (in_bounds) {
        uint uix = uint(ix), uiy = uint(iy);
        for (uint i = tid; i < total; i += TG) {
            uint r = (i >> log2_n) * stride_r, c = i & n_mask;
            uint idx = (uiy + r) * width + (uix + c);
            int top = wx0 * int(ref_y[idx]) + wx1 * int(ref_y[idx + 1u]);
            int bot = wx0 * int(ref_y[idx + width]) + wx1 * int(ref_y[idx + width + 1u]);
            int p = (wy0 * top + wy1 * bot + 8) >> 4;
            float d = float(int(src_y[(r << log2_n) | c]) - p);
            acc += d * d;
        }
    } else {
        for (uint i = tid; i < total; i += TG) {
            int r = int((i >> log2_n) * stride_r), c = int(i & n_mask);
            int p00 = sample_clamped(ref_y, w, h, ix + c, iy + r);
            int p01 = sample_clamped(ref_y, w, h, ix + c + 1, iy + r);
            int p10 = sample_clamped(ref_y, w, h, ix + c, iy + r + 1);
            int p11 = sample_clamped(ref_y, w, h, ix + c + 1, iy + r + 1);
            int p = (wy0 * (wx0 * p00 + wx1 * p01) + wy1 * (wx0 * p10 + wx1 * p11) + 8) >> 4;
            float d = float(int(src_y[(uint(r) << log2_n) | uint(c)]) - p);
            acc += d * d;
        }
    }
    return tg_reduce_sum_f32<TG>(acc, tg_red, tid) * scale;
}

template <uint TG>
inline void tg_search_motion_mt(
    const threadgroup short* src_y,
    device const short* recon_dpb,
    uint x0,
    uint y0,
    uint n,
    constant EncodeUniforms& u,
    constant CostLut& lut,
    threadgroup int* tg_h,
    threadgroup uint* tg_red,
    int seed_gi,
    float seed_sse,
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
    float best_sse = tg_eval_mv_luma_sse_fast_mt<TG>(src_y, prev0_y, u.width, u.height, x0, y0, n, 0, 0, n == 32u, tg_red, tid);
    float best_cost = best_sse + lam_half * cost_mv_spec_lut(lut, 15u, 0, 0, has_globals);
    if (best_sse <= cnt_f * 1.5f) {
        out_base_idx = 15u; out_dx_q = 0; out_dy_q = 0;
        out_ridx = 0u; out_vx = 0; out_vy = 0;
        return;
    }

    float q_noise_sse = max(cnt_f * 2.5f, 0.085f * u.q_px * u.q_px * cnt_f);
    uint g_start = 0u;
    if (seed_gi >= 0) {
        GpuGlobalMv g = u.gmvs[uint(seed_gi)];
        float c = seed_sse + lam_half * cost_mv_spec_lut(lut, uint(seed_gi), 0, 0, has_globals);
        if (c < best_cost) {
            best_cost = c;
            best_sse = seed_sse;
            best_base = uint(seed_gi);
            best_ridx = uint(g.ridx);
            best_vx = int(g.gx_q);
            best_vy = int(g.gy_q);
            if (best_sse <= q_noise_sse) {
                out_base_idx = best_base; out_dx_q = 0; out_dy_q = 0;
                out_ridx = best_ridx; out_vx = best_vx; out_vy = best_vy;
                return;
            }
        }
        g_start = min(u.num_gmvs, 4u);
    }

    bool effort_fast = (u.enable_flags & EF_EFFORT_FAST) != 0u;
    bool effort_fastest = (u.enable_flags & EF_EFFORT_FASTEST) != 0u;
    uint g_cap = effort_fastest
        ? ((n == 32u) ? min(u.num_gmvs, 3u) : min(u.num_gmvs, 2u))
        : (effort_fast
            ? ((n == 8u) ? min(u.num_gmvs, 2u) : ((n == 16u) ? min(u.num_gmvs, 3u) : min(u.num_gmvs, 4u)))
            : ((n == 8u) ? min(u.num_gmvs, 4u) : ((n == 16u) ? min(u.num_gmvs, 5u) : min(u.num_gmvs, 6u))));
    bool settled = false; // The loop's one exit: see "Loop exits" at the top of this file.
    #pragma clang loop unroll(disable)
    for (uint gi = g_start; gi < g_cap && !settled; ++gi) {
        GpuGlobalMv g = u.gmvs[gi];
        device const short* ry = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], 0u, u);
        bool g_sub2 = (n == 32u);
        float sse = tg_eval_mv_luma_sse_fast_mt<TG>(src_y, ry, u.width, u.height, x0, y0, n, int(g.gx_q), int(g.gy_q), g_sub2, tg_red, tid);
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
            if (best_sse <= q_noise_sse) {
                out_base_idx = best_base; out_dx_q = 0; out_dy_q = 0;
                out_ridx = best_ridx; out_vx = best_vx; out_vy = best_vy;
                settled = true;
            }
        }
    }
    if (settled) return;

    uint base_ridx = best_ridx;
    int base_gx = (best_base == 15u) ? 0 : int(u.gmvs[best_base].gx_q);
    int base_gy = (best_base == 15u) ? 0 : int(u.gmvs[best_base].gy_q);
    device const short* base_ry = recon_plane_ro(recon_dpb, u.slot_recon_idx[base_ridx], 0u, u);

    int cx = best_dx;
    int cy = best_dy;
    uint log2_n = (n == 8u) ? 3u : ((n == 16u) ? 4u : 5u);
    uint n_mask = n - 1u;
    bool sub2 = (n == 32u);
    uint stride_r = sub2 ? 2u : 1u;
    uint total_s = (sub2 ? (n >> 1) : n) * n;
    float scale_s = sub2 ? 2.0f : 1.0f;
    const int steps[5] = { 64, 32, 16, 8, 4 };
    const int dxs[4] = { 1, -1, 0, 0 };
    const int dys[4] = { 0, 0, 1, -1 };
    uint start_si = (n == 8u) ? 2u : ((n == 16u) ? 1u : 0u);
    bool high_churn_fast = (u.enable_flags & EF_HIGH_CHURN_FAST) != 0u;
    if (effort_fastest) {
        start_si = max(start_si, (n == 32u) ? 2u : 3u);
    } else if (effort_fast) {
        start_si = max(start_si, (n == 32u) ? 1u : 2u);
    } else if (high_churn_fast && n < 32u && start_si < 2u) {
        start_si = 2u;
    }
    if ((best_sse <= cnt_f * 5.0f || (best_base < 15u && best_sse <= cnt_f * 20.0f)) && start_si < 2u) start_si = 2u;
    if (best_base < 15u && best_sse <= max(cnt_f * 8.0f, 0.22f * u.q_px * u.q_px * cnt_f) && start_si < 4u) start_si = 4u;
    if (effort_fastest && !has_globals) {
        float uncorr_qpx2 = min(u.q_px * u.q_px, 196.0f);
        float uncorr_sse = max(
            cnt_f * 225.0f,
            3.5f * uncorr_qpx2 * cnt_f + ((n == 32u) ? 40000.0f : ((n == 16u) ? 12000.0f : 4000.0f))
        );
        if (best_sse > uncorr_sse) start_si = 5u;
    }
    bool base_int = ((uint(base_gx) & 3u) == 0u) && ((uint(base_gy) & 3u) == 0u);
    int w_i = int(u.width);
    int h_i = int(u.height);
    #pragma clang loop unroll(disable)
    for (uint si = start_si; si < 5u; ++si) {
        int step = steps[si];
        int spx = step >> 2;
        uint max_it = effort_fast ? 1u : 2u;
        bool coarse_2x2 = (n == 32u && step >= 16);
        bool improved = true;
        #pragma clang loop unroll(disable)
        for (uint iter = 0u; iter < max_it && improved; ++iter) {
            int nxs[4] = { cx + step, cx - step, cx, cx };
            int nys[4] = { cy, cy, cy + step, cy - step };
            int vxs[4] = { base_gx + nxs[0], base_gx + nxs[1], base_gx + nxs[2], base_gx + nxs[3] };
            int vys[4] = { base_gy + nys[0], base_gy + nys[1], base_gy + nys[2], base_gy + nys[3] };
            bool valids[4];
            for (uint d = 0u; d < 4u; ++d) {
                valids[d] = (abs(nxs[d]) <= 256 && abs(nys[d]) <= 256 && abs(vxs[d]) <= 16384 && abs(vys[d]) <= 16384);
            }
            float sses[4] = { 1e30f, 1e30f, 1e30f, 1e30f };
            int ix0 = int(x0) + ((base_gx + cx) >> 2);
            int iy0 = int(y0) + ((base_gy + cy) >> 2);
            bool fast4 = base_int && (ix0 >= spx) && (iy0 >= spx)
                      && (ix0 + int(n) + spx <= w_i) && (iy0 + int(n) + spx <= h_i);
            bool fast4_qpel = !base_int && (ix0 >= spx) && (iy0 >= spx)
                           && (ix0 + int(n) + spx < w_i) && (iy0 + int(n) + spx < h_i);
            if (fast4) {
                uint uix0 = uint(ix0);
                uint uiy0 = uint(iy0);
                uint uspx = uint(spx);
                uint uspy = uint(spx) * u.width;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (coarse_2x2) {
                    for (uint i = tid; i < 256u; i += TG) {
                        uint r = (i >> 4) << 1;
                        uint c = (i & 15u) << 1;
                        int s = int(src_y[(r << 5) | c]);
                        uint p = (uiy0 + r) * u.width + (uix0 + c);
                        float d0 = float(s - int(base_ry[p + uspx]));
                        float d1 = float(s - int(base_ry[p - uspx]));
                        float d2 = float(s - int(base_ry[p + uspy]));
                        float d3 = float(s - int(base_ry[p - uspy]));
                        a0 += d0 * d0; a1 += d1 * d1; a2 += d2 * d2; a3 += d3 * d3;
                    }
                    tg_reduce_sum4_f32<TG>(a0, a1, a2, a3, sses[0], sses[1], sses[2], sses[3], tg_red, tid);
                    sses[0] *= 4.0f; sses[1] *= 4.0f; sses[2] *= 4.0f; sses[3] *= 4.0f;
                } else {
                    for (uint i = tid; i < total_s; i += TG) {
                        uint r = (i >> log2_n) * stride_r;
                        uint c = i & n_mask;
                        int s = int(src_y[(r << log2_n) | c]);
                        uint p = (uiy0 + r) * u.width + (uix0 + c);
                        float d0 = float(s - int(base_ry[p + uspx]));
                        float d1 = float(s - int(base_ry[p - uspx]));
                        float d2 = float(s - int(base_ry[p + uspy]));
                        float d3 = float(s - int(base_ry[p - uspy]));
                        a0 += d0 * d0; a1 += d1 * d1; a2 += d2 * d2; a3 += d3 * d3;
                    }
                    tg_reduce_sum4_f32<TG>(a0, a1, a2, a3, sses[0], sses[1], sses[2], sses[3], tg_red, tid);
                    sses[0] *= scale_s; sses[1] *= scale_s; sses[2] *= scale_s; sses[3] *= scale_s;
                }
            } else if (fast4_qpel) {
                uint uix0 = uint(ix0), uiy0 = uint(iy0);
                uint uspx = uint(spx), uspy = uint(spx) * u.width;
                uint fx = uint(base_gx) & 3u, fy = uint(base_gy) & 3u;
                int wx1 = int(fx), wx0 = 4 - wx1, wy1 = int(fy), wy0 = 4 - wy1;
                uint loop_n = coarse_2x2 ? 256u : total_s;
                float q_sc = coarse_2x2 ? 4.0f : scale_s;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                if (fy == 0u) {
                    for (uint i = tid; i < loop_n; i += TG) {
                        uint r = coarse_2x2 ? ((i >> 4) << 1) : ((i >> log2_n) * stride_r);
                        uint c = coarse_2x2 ? ((i & 15u) << 1) : (i & n_mask);
                        int s = int(src_y[(r << log2_n) | c]);
                        uint p = (uiy0 + r) * u.width + (uix0 + c);
                        uint q0 = p + uspx, q1 = p - uspx, q2 = p + uspy, q3 = p - uspy;
                        float d0 = float(s - ((wx0 * int(base_ry[q0]) + wx1 * int(base_ry[q0 + 1u]) + 2) >> 2));
                        float d1 = float(s - ((wx0 * int(base_ry[q1]) + wx1 * int(base_ry[q1 + 1u]) + 2) >> 2));
                        float d2 = float(s - ((wx0 * int(base_ry[q2]) + wx1 * int(base_ry[q2 + 1u]) + 2) >> 2));
                        float d3 = float(s - ((wx0 * int(base_ry[q3]) + wx1 * int(base_ry[q3 + 1u]) + 2) >> 2));
                        a0 += d0 * d0; a1 += d1 * d1; a2 += d2 * d2; a3 += d3 * d3;
                    }
                } else if (fx == 0u) {
                    for (uint i = tid; i < loop_n; i += TG) {
                        uint r = coarse_2x2 ? ((i >> 4) << 1) : ((i >> log2_n) * stride_r);
                        uint c = coarse_2x2 ? ((i & 15u) << 1) : (i & n_mask);
                        int s = int(src_y[(r << log2_n) | c]);
                        uint p = (uiy0 + r) * u.width + (uix0 + c);
                        uint q0 = p + uspx, q1 = p - uspx, q2 = p + uspy, q3 = p - uspy;
                        float d0 = float(s - ((wy0 * int(base_ry[q0]) + wy1 * int(base_ry[q0 + u.width]) + 2) >> 2));
                        float d1 = float(s - ((wy0 * int(base_ry[q1]) + wy1 * int(base_ry[q1 + u.width]) + 2) >> 2));
                        float d2 = float(s - ((wy0 * int(base_ry[q2]) + wy1 * int(base_ry[q2 + u.width]) + 2) >> 2));
                        float d3 = float(s - ((wy0 * int(base_ry[q3]) + wy1 * int(base_ry[q3 + u.width]) + 2) >> 2));
                        a0 += d0 * d0; a1 += d1 * d1; a2 += d2 * d2; a3 += d3 * d3;
                    }
                } else {
                    for (uint i = tid; i < loop_n; i += TG) {
                        uint r = coarse_2x2 ? ((i >> 4) << 1) : ((i >> log2_n) * stride_r);
                        uint c = coarse_2x2 ? ((i & 15u) << 1) : (i & n_mask);
                        int s = int(src_y[(r << log2_n) | c]);
                        uint p = (uiy0 + r) * u.width + (uix0 + c);
                        uint q0 = p + uspx, q1 = p - uspx, q2 = p + uspy, q3 = p - uspy;
                        int p0 = (wy0 * (wx0 * int(base_ry[q0]) + wx1 * int(base_ry[q0 + 1u]))
                                + wy1 * (wx0 * int(base_ry[q0 + u.width]) + wx1 * int(base_ry[q0 + u.width + 1u])) + 8) >> 4;
                        int p1 = (wy0 * (wx0 * int(base_ry[q1]) + wx1 * int(base_ry[q1 + 1u]))
                                + wy1 * (wx0 * int(base_ry[q1 + u.width]) + wx1 * int(base_ry[q1 + u.width + 1u])) + 8) >> 4;
                        int p2 = (wy0 * (wx0 * int(base_ry[q2]) + wx1 * int(base_ry[q2 + 1u]))
                                + wy1 * (wx0 * int(base_ry[q2 + u.width]) + wx1 * int(base_ry[q2 + u.width + 1u])) + 8) >> 4;
                        int p3 = (wy0 * (wx0 * int(base_ry[q3]) + wx1 * int(base_ry[q3 + 1u]))
                                + wy1 * (wx0 * int(base_ry[q3 + u.width]) + wx1 * int(base_ry[q3 + u.width + 1u])) + 8) >> 4;
                        float d0 = float(s - p0), d1 = float(s - p1), d2 = float(s - p2), d3 = float(s - p3);
                        a0 += d0 * d0; a1 += d1 * d1; a2 += d2 * d2; a3 += d3 * d3;
                    }
                }
                tg_reduce_sum4_f32<TG>(a0, a1, a2, a3, sses[0], sses[1], sses[2], sses[3], tg_red, tid);
                sses[0] *= q_sc; sses[1] *= q_sc; sses[2] *= q_sc; sses[3] *= q_sc;
            } else {
                #pragma clang loop unroll(disable)
                for (uint d = 0u; d < 4u; ++d) {
                    if (!valids[d]) continue;
                    sses[d] = tg_eval_mv_luma_sse_fast_mt<TG>(src_y, base_ry, u.width, u.height, x0, y0, n, vxs[d], vys[d], sub2, tg_red, tid);
                }
            }
            improved = false;
            for (uint d = 0u; d < 4u; ++d) {
                if (!valids[d]) continue;
                float c = sses[d] + lam_half * cost_mv_spec_lut(lut, best_base, nxs[d], nys[d], has_globals);
                if (c + 0.5f < best_cost) {
                    best_cost = c;
                    best_sse = sses[d];
                    best_dx = nxs[d];
                    best_dy = nys[d];
                    best_vx = vxs[d];
                    best_vy = vys[d];
                    improved = true;
                }
            }
            cx = best_dx; // (Unchanged when nothing improved.)
            cy = best_dy;
        }
    }

    float qpel_floor = (best_base < 15u && best_dx == 0 && best_dy == 0)
        ? max(cnt_f * ((n == 8u) ? 3.5f : 2.0f), 0.11f * u.q_px * u.q_px * cnt_f)
        : (cnt_f * ((n == 8u) ? 3.5f : 2.0f));
    bool skip_hc_qpel = (effort_fast && (n < 32u || (best_base == 15u && best_dx == 0 && best_dy == 0) || best_sse > 0.16f * u.q_px * u.q_px * cnt_f))
                     || (high_churn_fast
                         && (u.qstep >= 48)
                         && ((best_base == 15u && best_dx == 0 && best_dy == 0)
                             || best_sse > 0.16f * u.q_px * u.q_px * cnt_f));
    bool do_qpel = (u.enable_flags & EF_QPEL) != 0u
                && !skip_hc_qpel
                && best_sse > qpel_floor
                && best_sse < 3.5f * u.q_px * u.q_px * cnt_f + ((n == 32u) ? 40000.0f : ((n == 16u) ? 12000.0f : 4000.0f));
    if (do_qpel) {
        int px0 = int(x0) + ((best_vx - 3) >> 2);
        int py0 = int(y0) + ((best_vy - 3) >> 2);
        uint pw = n + 3u;
        threadgroup short* ref_patch = (threadgroup short*)tg_h;
        if (px0 >= 0 && py0 >= 0 && px0 + int(pw) <= w_i && py0 + int(pw) <= h_i) {
            uint upx0 = uint(px0), upy0 = uint(py0);
            if (TG == 32u && pw <= 32u) {
                if (tid < pw) {
                    for (uint rr = 0u; rr < pw; ++rr) {
                        ref_patch[rr * pw + tid] = base_ry[(upy0 + rr) * u.width + (upx0 + tid)];
                    }
                }
            } else {
                for (uint rr = 0u; rr < pw; ++rr) {
                    uint dst_r = rr * pw;
                    uint src_r = (upy0 + rr) * u.width + upx0;
                    if (tid < pw) ref_patch[dst_r + tid] = base_ry[src_r + tid];
                    if (tid + TG < pw) ref_patch[dst_r + TG + tid] = base_ry[src_r + TG + tid];
                }
            }
        } else {
            for (uint rr = 0u; rr < pw; ++rr) {
                uint dst_r = rr * pw;
                int sy = py0 + int(rr);
                if (tid < pw) ref_patch[dst_r + tid] = short(sample_clamped(base_ry, w_i, h_i, px0 + int(tid), sy));
                if (tid + TG < pw) ref_patch[dst_r + TG + tid] = short(sample_clamped(base_ry, w_i, h_i, px0 + int(TG + tid), sy));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int qsteps[2] = { 2, 1 };
        uint q_total = (n == 32u) ? 256u : total_s;
        float q_scale = (n == 32u) ? 4.0f : scale_s;
        #pragma clang loop unroll(disable)
        for (uint qi = 0u; qi < 2u; ++qi) {
            int step = qsteps[qi];
            int bcx = best_dx;
            int bcy = best_dy;
            int nxs[4] = { bcx + step, bcx - step, bcx, bcx };
            int nys[4] = { bcy, bcy, bcy + step, bcy - step };
            int vxs[4] = { base_gx + nxs[0], base_gx + nxs[1], base_gx + nxs[2], base_gx + nxs[3] };
            int vys[4] = { base_gy + nys[0], base_gy + nys[1], base_gy + nys[2], base_gy + nys[3] };
            uint oxs[4], oys[4];
            int wx1s[4], wx0s[4], wy1s[4], wy0s[4];
            for (uint d = 0u; d < 4u; ++d) {
                oxs[d] = uint((int(x0) + (vxs[d] >> 2)) - px0);
                oys[d] = uint((int(y0) + (vys[d] >> 2)) - py0);
                wx1s[d] = int(uint(vxs[d]) & 3u); wx0s[d] = 4 - wx1s[d];
                wy1s[d] = int(uint(vys[d]) & 3u); wy0s[d] = 4 - wy1s[d];
            }
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint i = tid; i < q_total; i += TG) {
                uint r = (n == 32u) ? ((i >> 4) << 1) : ((i >> log2_n) * stride_r);
                uint c = (n == 32u) ? ((i & 15u) << 1) : (i & n_mask);
                int s = int(src_y[(r << log2_n) | c]);
                uint q0 = (oys[0] + r) * pw + (oxs[0] + c);
                int p0 = (wy0s[0] * (wx0s[0] * int(ref_patch[q0]) + wx1s[0] * int(ref_patch[q0 + 1u]))
                        + wy1s[0] * (wx0s[0] * int(ref_patch[q0 + pw]) + wx1s[0] * int(ref_patch[q0 + pw + 1u])) + 8) >> 4;
                uint q1 = (oys[1] + r) * pw + (oxs[1] + c);
                int p1 = (wy0s[1] * (wx0s[1] * int(ref_patch[q1]) + wx1s[1] * int(ref_patch[q1 + 1u]))
                        + wy1s[1] * (wx0s[1] * int(ref_patch[q1 + pw]) + wx1s[1] * int(ref_patch[q1 + pw + 1u])) + 8) >> 4;
                uint q2 = (oys[2] + r) * pw + (oxs[2] + c);
                int p2 = (wy0s[2] * (wx0s[2] * int(ref_patch[q2]) + wx1s[2] * int(ref_patch[q2 + 1u]))
                        + wy1s[2] * (wx0s[2] * int(ref_patch[q2 + pw]) + wx1s[2] * int(ref_patch[q2 + pw + 1u])) + 8) >> 4;
                uint q3 = (oys[3] + r) * pw + (oxs[3] + c);
                int p3 = (wy0s[3] * (wx0s[3] * int(ref_patch[q3]) + wx1s[3] * int(ref_patch[q3 + 1u]))
                        + wy1s[3] * (wx0s[3] * int(ref_patch[q3 + pw]) + wx1s[3] * int(ref_patch[q3 + pw + 1u])) + 8) >> 4;
                float d0 = float(s - p0), d1 = float(s - p1), d2 = float(s - p2), d3 = float(s - p3);
                a0 += d0 * d0; a1 += d1 * d1; a2 += d2 * d2; a3 += d3 * d3;
            }
            float qsses[4];
            tg_reduce_sum4_f32<TG>(a0, a1, a2, a3, qsses[0], qsses[1], qsses[2], qsses[3], tg_red, tid);
            qsses[0] *= q_scale; qsses[1] *= q_scale; qsses[2] *= q_scale; qsses[3] *= q_scale;
            int win_ox = 0, win_oy = 0;
            for (uint d = 0u; d < 4u; ++d) {
                if (abs(vxs[d]) > 16384 || abs(vys[d]) > 16384) continue;
                float c = qsses[d] + lam_half * cost_mv_spec_lut(lut, best_base, nxs[d], nys[d], has_globals);
                if (c + 0.5f < best_cost) {
                    best_cost = c;
                    best_dx = nxs[d];
                    best_dy = nys[d];
                    best_vx = vxs[d];
                    best_vy = vys[d];
                    win_ox = dxs[d] * step;
                    win_oy = dys[d] * step;
                }
            }
            if (win_ox != 0 || win_oy != 0) {
                int dnx[2] = { bcx + ((win_ox != 0) ? win_ox : step), bcx + ((win_ox != 0) ? win_ox : -step) };
                int dny[2] = { bcy + ((win_oy != 0) ? win_oy : step), bcy + ((win_oy != 0) ? win_oy : -step) };
                int dvx[2] = { base_gx + dnx[0], base_gx + dnx[1] };
                int dvy[2] = { base_gy + dny[0], base_gy + dny[1] };
                uint dox[2], doy[2];
                int dwx1[2], dwx0[2], dwy1[2], dwy0[2];
                for (uint di = 0u; di < 2u; ++di) {
                    dox[di] = uint((int(x0) + (dvx[di] >> 2)) - px0);
                    doy[di] = uint((int(y0) + (dvy[di] >> 2)) - py0);
                    dwx1[di] = int(uint(dvx[di]) & 3u); dwx0[di] = 4 - dwx1[di];
                    dwy1[di] = int(uint(dvy[di]) & 3u); dwy0[di] = 4 - dwy1[di];
                }
                float da0 = 0.0f, da1 = 0.0f;
                for (uint i = tid; i < q_total; i += TG) {
                    uint r = (n == 32u) ? ((i >> 4) << 1) : ((i >> log2_n) * stride_r);
                    uint c = (n == 32u) ? ((i & 15u) << 1) : (i & n_mask);
                    int s = int(src_y[(r << log2_n) | c]);
                    uint q0 = (doy[0] + r) * pw + (dox[0] + c);
                    int p0 = (dwy0[0] * (dwx0[0] * int(ref_patch[q0]) + dwx1[0] * int(ref_patch[q0 + 1u]))
                            + dwy1[0] * (dwx0[0] * int(ref_patch[q0 + pw]) + dwx1[0] * int(ref_patch[q0 + pw + 1u])) + 8) >> 4;
                    uint q1 = (doy[1] + r) * pw + (dox[1] + c);
                    int p1 = (dwy0[1] * (dwx0[1] * int(ref_patch[q1]) + dwx1[1] * int(ref_patch[q1 + 1u]))
                            + dwy1[1] * (dwx0[1] * int(ref_patch[q1 + pw]) + dwx1[1] * int(ref_patch[q1 + pw + 1u])) + 8) >> 4;
                    float e0 = float(s - p0), e1 = float(s - p1);
                    da0 += e0 * e0; da1 += e1 * e1;
                }
                float dsses[2];
                tg_reduce_sum2_f32<TG>(da0, da1, dsses[0], dsses[1], tg_red, tid);
                dsses[0] *= q_scale; dsses[1] *= q_scale;
                for (uint di = 0u; di < 2u; ++di) {
                    if (abs(dvx[di]) > 16384 || abs(dvy[di]) > 16384) continue;
                    float c = dsses[di] + lam_half * cost_mv_spec_lut(lut, best_base, dnx[di], dny[di], has_globals);
                    if (c + 0.5f < best_cost) {
                        best_cost = c;
                        best_dx = dnx[di];
                        best_dy = dny[di];
                        best_vx = dvx[di];
                        best_vy = dvy[di];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    out_base_idx = best_base;
    out_dx_q = best_dx;
    out_dy_q = best_dy;
    out_ridx = base_ridx;
    out_vx = best_vx;
    out_vy = best_vy;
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
    int seed_gi,
    float seed_sse,
    thread uint& out_base_idx,
    thread int& out_dx_q,
    thread int& out_dy_q,
    thread uint& out_ridx,
    thread int& out_vx,
    thread int& out_vy,
    uint tid
) {
    tg_search_motion_mt<32u>(
        src_y, recon_dpb, x0, y0, n, u, lut, tg_h, nullptr, seed_gi, seed_sse,
        out_base_idx, out_dx_q, out_dy_q, out_ridx, out_vx, out_vy, tid
    );
}

// --- Zero-Barrier 32-Lane Register-Only In-Block Palette Fitting (8x8, mirror of `screen::fit_palette_8x8`) ---

inline float pal_color_dist2(short3 a, short3 b) {
    float dy = float(int(a.x) - int(b.x));
    float dco = float(int(a.y) - int(b.y));
    float dcg = float(int(a.z) - int(b.z));
    return dy * dy + dco * dco * W_CO + dcg * dcg * W_CG;
}

inline float simd_cost_palette_reg(
    constant CostLut& lut,
    uint k,
    short3 my_col,
    uchar a0,
    uchar a1,
    uint lane
) {
    short px  = simd_shuffle_up(my_col.x, 1u);
    short pco = simd_shuffle_up(my_col.y, 1u);
    short pcg = simd_shuffle_up(my_col.z, 1u);
    float lane_b = 0.0f;
    if (lane < k) {
        if (lane == 0u) {
            lane_b += sym_cost(lut, CTX_PAL_COUNT, k - 2u);
            px = 128; pco = 0; pcg = 0;
        }
        lane_b += cost_solid_val_lut(lut, int(my_col.x) - int(px))
                + cost_solid_val_lut(lut, int(my_col.y) - int(pco))
                + cost_solid_val_lut(lut, int(my_col.z) - int(pcg));
    }

    // Uniform SIMD shuffles for left & up neighbors (0 TG reads, 0 barriers!)
    uint i0 = uint(a0), i1 = uint(a1);
    uint left0 = simd_shuffle_up(i0, 1u);
    uint up0   = simd_shuffle_up(i0, 8u);
    uint left1 = simd_shuffle_up(i1, 1u);
    uint up1_a = simd_shuffle(i0, ushort(24u + (lane & 7u)));
    uint up1_b = simd_shuffle_up(i1, 8u);
    uint up1   = (lane < 8u) ? up1_a : up1_b;

    uint r0 = lane >> 3, c = lane & 7u;

    // Pixel 0: (r0, c)
    if (r0 == 0u && c == 0u) {
        lane_b += sym_cost(lut, CTX_PAL_LIT, i0);
    } else if (c > 0u && r0 > 0u) {
        if (i0 == left0) {
            lane_b += sym_cost(lut, CTX_PAL_MATCH_L, 1u);
        } else {
            lane_b += sym_cost(lut, CTX_PAL_MATCH_L, 0u);
            if (left0 != up0) {
                lane_b += (i0 == up0) ? sym_cost(lut, CTX_PAL_MATCH_U, 1u)
                                      : (sym_cost(lut, CTX_PAL_MATCH_U, 0u) + sym_cost(lut, CTX_PAL_LIT, i0));
            } else {
                lane_b += sym_cost(lut, CTX_PAL_LIT, i0);
            }
        }
    } else if (c > 0u) {
        lane_b += (i0 == left0) ? sym_cost(lut, CTX_PAL_MATCH_L, 1u)
                                : (sym_cost(lut, CTX_PAL_MATCH_L, 0u) + sym_cost(lut, CTX_PAL_LIT, i0));
    } else {
        lane_b += (i0 == up0) ? sym_cost(lut, CTX_PAL_MATCH_U, 1u)
                              : (sym_cost(lut, CTX_PAL_MATCH_U, 0u) + sym_cost(lut, CTX_PAL_LIT, i0));
    }

    // Pixel 1: (r0 + 4, c) — r is ALWAYS >= 4 > 0!
    if (c > 0u) {
        if (i1 == left1) {
            lane_b += sym_cost(lut, CTX_PAL_MATCH_L, 1u);
        } else {
            lane_b += sym_cost(lut, CTX_PAL_MATCH_L, 0u);
            if (left1 != up1) {
                lane_b += (i1 == up1) ? sym_cost(lut, CTX_PAL_MATCH_U, 1u)
                                      : (sym_cost(lut, CTX_PAL_MATCH_U, 0u) + sym_cost(lut, CTX_PAL_LIT, i1));
            } else {
                lane_b += sym_cost(lut, CTX_PAL_LIT, i1);
            }
        }
    } else {
        lane_b += (i1 == up1) ? sym_cost(lut, CTX_PAL_MATCH_U, 1u)
                              : (sym_cost(lut, CTX_PAL_MATCH_U, 0u) + sym_cost(lut, CTX_PAL_LIT, i1));
    }

    return simd_sum(lane_b);
}

template <bool FAST_PAL, uint TG>
inline bool tg_fit_palette_8x8_mt(
    const threadgroup short* sy,
    const threadgroup short* sco,
    const threadgroup short* scg,
    int qstep,
    constant CostLut& lut,
    threadgroup short3* out_colors,   // [8] (written only if !FAST_PAL && found)
    threadgroup uchar* out_indices,   // [64] (written only if !FAST_PAL && found)
    threadgroup uint* tg_red,
    thread uint& out_k,
    thread float& out_sse,
    thread float& out_bits,
    uint tid
) {
    // Low-register zero-barrier 32-lane SIMD-ballot palette fit (1 short3/lane for colors!)
    bool found = false;
    uint res_k = 0u;
    float res_sse = 0.0f;
    float res_bits = 0.0f;

    if (tid < 32u) {
        short3 p0 = short3(sy[tid],       sco[tid],       scg[tid]);
        short3 p1 = short3(sy[tid + 32u], sco[tid + 32u], scg[tid + 32u]);
        uint k0 = uint(ushort(p0.x))
                | (uint(ushort(p0.y + 256)) << 9)
                | (uint(ushort(p0.z + 256)) << 19);
        uint k1 = uint(ushort(p1.x))
                | (uint(ushort(p1.y + 256)) << 9)
                | (uint(ushort(p1.z + 256)) << 19);

        // 1. 32-lane SIMD-ballot unique-color scan (exact first-appearance order, <= 9 iters, 0 barriers!)
        uint rem0 = 0xFFFFFFFFu;
        uint rem1 = 0xFFFFFFFFu;
        uint uniq_keys[8];
        uint uniq_cnts[8];
        uint uniq_k = 0u;
        uint top8_cov = 0u;
        while ((rem0 | rem1) != 0u) {
            if (uniq_k == 8u) { uniq_k = 9u; break; }
            uint target = (rem0 != 0u)
                ? simd_broadcast(k0, ushort(ctz(rem0)))
                : simd_broadcast(k1, ushort(ctz(rem1)));
            uint m0 = rem0 & simd_ballot_u32(k0 == target);
            uint m1 = rem1 & simd_ballot_u32(k1 == target);
            uint cnt = popcount(m0) + popcount(m1);
            uniq_keys[uniq_k] = target;
            uniq_cnts[uniq_k] = cnt;
            top8_cov += cnt;
            rem0 &= ~m0;
            rem1 &= ~m1;
            uniq_k += 1u;
        }

        if (uniq_k >= 2u && uniq_k <= 8u) {
            for (uint i = 0u; i < uniq_k; ++i) {
                uint best = i;
                for (uint j = i + 1u; j < uniq_k; ++j) {
                    if (uniq_cnts[j] > uniq_cnts[best]) best = j;
                }
                if (best != i) {
                    uint tk = uniq_keys[i]; uniq_keys[i] = uniq_keys[best]; uniq_keys[best] = tk;
                    uint tn = uniq_cnts[i]; uniq_cnts[i] = uniq_cnts[best]; uniq_cnts[best] = tn;
                }
            }
            uchar a0 = 0u, a1 = 0u;
            for (uint j = 0u; j < uniq_k; ++j) {
                if (k0 == uniq_keys[j]) a0 = uchar(j);
                if (k1 == uniq_keys[j]) a1 = uchar(j);
            }
            short3 my_col = short3(0);
            if (tid < uniq_k) {
                uint uk = uniq_keys[tid];
                my_col = short3(short(uk & 0x1FFu), short((uk >> 9) & 0x3FFu) - 256, short((uk >> 19) & 0x3FFu) - 256);
            }
            found = true;
            res_k = uniq_k;
            res_sse = 0.0f;
            res_bits = simd_cost_palette_reg(lut, uniq_k, my_col, a0, a1, tid);
            if (!FAST_PAL) {
                if (tid < uniq_k) out_colors[tid] = my_col;
                out_indices[tid] = a0;
                out_indices[tid + 32u] = a1;
            }
        } else if (uniq_k == 9u && top8_cov >= 20u && qstep > 4) {
            // 2. Low-register 32-lane k-means (0 TG writes, 0 barriers!), gated against smooth gradients:
            //    require a genuine flat background cluster (`max_cnt >= 10`) AND a sharp 1-pixel contrast step
            //    (`max_step * 2 >= y_range`) so smooth shadow/vibrancy ramps never posterize into 2-4 stripes!
            uint max_cnt = 0u;
            for (uint u_i = 0u; u_i < 8u; ++u_i) max_cnt = max(max_cnt, uniq_cnts[u_i]);
            uint col_l = tid & 7u;
            int ms = abs(int(p0.x) - int(sy[tid + 8u]));
            if (col_l < 7u) {
                ms = max(ms, abs(int(p0.x) - int(sy[tid + 1u])));
                ms = max(ms, abs(int(p1.x) - int(sy[tid + 33u])));
            }
            if (tid < 24u) {
                ms = max(ms, abs(int(p1.x) - int(sy[tid + 40u])));
            }
            int max_step = simd_max(ms);
            int y_range = int(simd_max(max(p0.x, p1.x))) - int(simd_min(min(p0.x, p1.x)));
            if (max_cnt >= 10u
                && ((!FAST_PAL && y_range >= 40) || (FAST_PAL && y_range >= 64))
                && (max_step * 2 >= y_range)) {
                float q4 = float(qstep) * 0.25f;
                float pal_lam = q4 * q4 * 0.25f;
                float best_cost = 1e30f;
                short3 best_col = short3(0);
                uchar best_a0 = 0u, best_a1 = 0u;
                constexpr uint K_START = FAST_PAL ? 3u : 2u;
                constexpr uint K_END   = FAST_PAL ? 3u : 4u;
                constexpr uint K_STEP  = FAST_PAL ? 1u : 2u;

                short3 c0_init = short3(sy[0], sco[0], scg[0]);
                #pragma clang loop unroll(disable)
                for (uint k = K_START; k <= K_END; k += K_STEP) {
                    short3 cent[4];
                    cent[0] = c0_init;
                    uint n_centers = 1u;
                    bool spread = true;
                    while (n_centers < k && spread) {
                        float d0 = 1e30f, d1 = 1e30f;
                        for (uint c = 0u; c < n_centers; ++c) {
                            d0 = min(d0, pal_color_dist2(p0, cent[c]));
                            d1 = min(d1, pal_color_dist2(p1, cent[c]));
                        }
                        float far_d = (d0 >= d1) ? d0 : d1;
                        uint far_idx = (d0 >= d1) ? tid : (tid + 32u);
                        float max_d = simd_max(far_d);
                        spread = max_d > 0.0f;
                        if (spread) {
                            uint win_i = simd_min((far_d == max_d) ? far_idx : 99u);
                            cent[n_centers] = short3(sy[win_i], sco[win_i], scg[win_i]);
                            n_centers += 1u;
                        }
                    }
                    if (n_centers < 2u) continue;

                    uchar a0 = 0u, a1 = 0u;
                    for (uint iter = 0u; iter < 2u; ++iter) {
                        uint b0 = 0u, b1 = 0u;
                        float bd0 = 1e30f, bd1 = 1e30f;
                        for (uint c = 0u; c < n_centers; ++c) {
                            float d0 = pal_color_dist2(p0, cent[c]);
                            if (d0 < bd0) { bd0 = d0; b0 = c; }
                            float d1 = pal_color_dist2(p1, cent[c]);
                            if (d1 < bd1) { bd1 = d1; b1 = c; }
                        }
                        a0 = uchar(b0);
                        a1 = uchar(b1);
                        for (uint c = 0u; c < n_centers; ++c) {
                            int s_y = 0, s_co = 0, s_cg = 0, s_n = 0;
                            if (b0 == c) { s_y += int(p0.x); s_co += int(p0.y); s_cg += int(p0.z); s_n += 1; }
                            if (b1 == c) { s_y += int(p1.x); s_co += int(p1.y); s_cg += int(p1.z); s_n += 1; }
                            int ty = simd_sum(s_y), tco = simd_sum(s_co), tcg = simd_sum(s_cg), tn = simd_sum(s_n);
                            if (tn > 0) {
                                cent[c] = short3(
                                    short(clamp((ty + tn / 2) / tn, 0, 255)),
                                    short(clamp(div_round_i32(tco, tn), -255, 255)),
                                    short(clamp(div_round_i32(tcg, tn), -255, 255))
                                );
                            }
                        }
                    }

                    uint cnts[4];
                    uchar order[4];
                    uint ord_n = 0u;
                    for (uint c = 0u; c < n_centers; ++c) {
                        uint ln = ((uint(a0) == c) ? 1u : 0u) + ((uint(a1) == c) ? 1u : 0u);
                        cnts[c] = simd_sum(ln);
                        if (cnts[c] > 0u) order[ord_n++] = uchar(c);
                    }
                    if (ord_n < 2u) continue;
                    for (uint i = 0u; i < ord_n; ++i) {
                        uint best = i;
                        for (uint j = i + 1u; j < ord_n; ++j) {
                            if (cnts[order[j]] > cnts[order[best]]) best = j;
                        }
                        if (best != i) { uchar t = order[i]; order[i] = order[best]; order[best] = t; }
                    }
                    uchar remap[4] = { 0u, 0u, 0u, 0u };
                    short3 sorted_c[4];
                    for (uint i = 0u; i < ord_n; ++i) {
                        remap[order[i]] = uchar(i);
                        sorted_c[i] = cent[order[i]];
                    }
                    a0 = remap[a0];
                    a1 = remap[a1];
                    float sse = simd_sum(pal_color_dist2(p0, sorted_c[a0]) + pal_color_dist2(p1, sorted_c[a1]));
                    float approx_bits = float(ord_n) * 22.0f + 64.0f * log2(float(ord_n)) * 0.55f;
                    float cost = sse + pal_lam * approx_bits;
                    if (!found || cost < best_cost) {
                        found = true;
                        best_cost = cost;
                        res_k = ord_n;
                        res_sse = sse;
                        best_a0 = a0;
                        best_a1 = a1;
                        if (tid < ord_n) best_col = sorted_c[tid];
                    }
                }
                if (found) {
                    res_bits = simd_cost_palette_reg(lut, res_k, best_col, best_a0, best_a1, tid);
                    if (!FAST_PAL) {
                        if (tid < res_k) out_colors[tid] = best_col;
                        out_indices[tid] = best_a0;
                        out_indices[tid + 32u] = best_a1;
                    }
                }
            }
        }
        if (TG > 32u && tid == 0u) {
            tg_red[0] = found ? 1u : 0u;
            tg_red[1] = res_k;
            tg_red[2] = as_type<uint>(res_sse);
            tg_red[3] = as_type<uint>(res_bits);
        }
    }

    if (TG > 32u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        found    = (tg_red[0] != 0u);
        res_k    = tg_red[1];
        res_sse  = as_type<float>(tg_red[2]);
        res_bits = as_type<float>(tg_red[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (!FAST_PAL && found) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!found) return false;
    out_k = res_k;
    out_sse = res_sse;
    out_bits = res_bits;
    return true;
}

inline bool tg_fit_palette_8x8(
    const threadgroup short* sy,
    const threadgroup short* sco,
    const threadgroup short* scg,
    int qstep,
    constant CostLut& lut,
    threadgroup short3* out_colors,
    threadgroup uchar* out_indices,
    thread uint& out_k,
    thread float& out_sse,
    thread float& out_bits,
    uint tid
) {
    return tg_fit_palette_8x8_mt<false, 32u>(
        sy, sco, scg, qstep, lut, out_colors, out_indices, nullptr,
        out_k, out_sse, out_bits, tid
    );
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

inline uint load_bgra_rgb24(device const uchar* bgra_bytes, uint src_row_bytes, uint x, uint y) {
    device const uchar* p = bgra_bytes + ulong(y) * ulong(src_row_bytes) + ulong(x) * 4ul;
    if ((src_row_bytes & 3u) == 0u) {
        return (*(device const uint*)p) & 0x00FFFFFFu;
    }
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16);
}

inline ulong hash_patch_bgra_8x8(device const uchar* bgra_bytes, uint src_row_bytes, uint x0, uint y0) {
    ulong h = 0xcbf29ce484222325UL;
    for (uint r = 0u; r < 8u; ++r) {
        for (uint c = 0u; c < 8u; ++c) {
            uint bgr = load_bgra_rgb24(bgra_bytes, src_row_bytes, x0 + c, y0 + r);
            h = (h ^ ulong(bgr)) * 0x100000001b3UL;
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

inline bool is_flat_bgra_8x8(device const uchar* bgra_bytes, uint src_row_bytes, uint w, uint h, uint x0, uint y0) {
    uint x1 = min(x0 + 8u, w);
    uint y1 = min(y0 + 8u, h);
    uint ref = load_bgra_rgb24(bgra_bytes, src_row_bytes, x0, y0);
    for (uint yy = y0; yy < y1; ++yy) {
        for (uint xx = x0; xx < x1; ++xx) {
            if (load_bgra_rgb24(bgra_bytes, src_row_bytes, xx, yy) != ref) return false;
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

// Fused single-pass flat-check + FNV-1a hash for 8x8 BGR patch (vectorized uint4 when 4-aligned!)
inline bool hash_patch_bgr_8x8_nonflat(device const uint* bgr, uint w, uint x0, uint y0, thread ulong& out_h) {
    ulong h = 0xcbf29ce484222325UL;
    if (((w & 3u) == 0u) && ((x0 & 3u) == 0u)) {
        device const uint4* bgr4 = (device const uint4*)bgr;
        uint w4 = w >> 2;
        uint x4 = x0 >> 2;
        uint4 v0 = bgr4[y0 * w4 + x4];
        uint ref = v0.x;
        uint diff = (v0.y ^ ref) | (v0.z ^ ref) | (v0.w ^ ref);
        h = (h ^ ulong(v0.x)) * 0x100000001b3UL;
        h = (h ^ ulong(v0.y)) * 0x100000001b3UL;
        h = (h ^ ulong(v0.z)) * 0x100000001b3UL;
        h = (h ^ ulong(v0.w)) * 0x100000001b3UL;
        uint4 v1 = bgr4[y0 * w4 + x4 + 1u];
        diff |= (v1.x ^ ref) | (v1.y ^ ref) | (v1.z ^ ref) | (v1.w ^ ref);
        h = (h ^ ulong(v1.x)) * 0x100000001b3UL;
        h = (h ^ ulong(v1.y)) * 0x100000001b3UL;
        h = (h ^ ulong(v1.z)) * 0x100000001b3UL;
        h = (h ^ ulong(v1.w)) * 0x100000001b3UL;
        for (uint r = 1u; r < 8u; ++r) {
            uint row4 = (y0 + r) * w4 + x4;
            uint4 a = bgr4[row4];
            uint4 b = bgr4[row4 + 1u];
            diff |= (a.x ^ ref) | (a.y ^ ref) | (a.z ^ ref) | (a.w ^ ref)
                  | (b.x ^ ref) | (b.y ^ ref) | (b.z ^ ref) | (b.w ^ ref);
            h = (h ^ ulong(a.x)) * 0x100000001b3UL;
            h = (h ^ ulong(a.y)) * 0x100000001b3UL;
            h = (h ^ ulong(a.z)) * 0x100000001b3UL;
            h = (h ^ ulong(a.w)) * 0x100000001b3UL;
            h = (h ^ ulong(b.x)) * 0x100000001b3UL;
            h = (h ^ ulong(b.y)) * 0x100000001b3UL;
            h = (h ^ ulong(b.z)) * 0x100000001b3UL;
            h = (h ^ ulong(b.w)) * 0x100000001b3UL;
        }
        out_h = h;
        return diff != 0u;
    }
    uint ref = bgr[y0 * w + x0];
    bool nonflat = false;
    for (uint r = 0u; r < 8u; ++r) {
        uint row = (y0 + r) * w + x0;
        for (uint c = 0u; c < 8u; ++c) {
            uint v = bgr[row + c];
            if (v != ref) nonflat = true;
            h = (h ^ ulong(v)) * 0x100000001b3UL;
        }
    }
    out_h = h;
    return nonflat;
}

// Fused single-pass contrast check + exact hash + coarse hash for 8x8 YCoCg patch (vectorized short4 when 4-aligned!)
inline bool hash_patch_ycc_contrast_both(
    device const short* py,
    device const short* pco,
    device const short* pcg,
    uint w,
    uint x0,
    uint y0,
    int min_range,
    thread ulong& out_eh,
    thread ulong& out_ch
) {
    ulong eh = 0xcbf29ce484222325UL;
    ulong ch = 0xcbf29ce484222325UL;
    if (((w & 3u) == 0u) && ((x0 & 3u) == 0u)) {
        device const short4* py4 = (device const short4*)py;
        device const short4* pco4 = (device const short4*)pco;
        device const short4* pcg4 = (device const short4*)pcg;
        uint w4 = w >> 2, x4 = x0 >> 2;
        short4 mn_y = short4(255), mx_y = short4(0);
        short4 mn_co = short4(255), mx_co = short4(-255);
        short4 mn_cg = short4(255), mx_cg = short4(-255);
        for (uint r = 0u; r < 8u; ++r) {
            uint row4 = (y0 + r) * w4 + x4;
            bool even_r = ((r & 1u) == 0u);
            for (uint q = 0u; q < 2u; ++q) {
                short4 yv = py4[row4 + q];
                short4 cov = pco4[row4 + q];
                short4 cgv = pcg4[row4 + q];
                mn_y = min(mn_y, yv); mx_y = max(mx_y, yv);
                mn_co = min(mn_co, cov); mx_co = max(mx_co, cov);
                mn_cg = min(mn_cg, cgv); mx_cg = max(mx_cg, cgv);
                short ys[4]  = { yv.x, yv.y, yv.z, yv.w };
                short cos[4] = { cov.x, cov.y, cov.z, cov.w };
                short cgs[4] = { cgv.x, cgv.y, cgv.z, cgv.w };
                for (uint k = 0u; k < 4u; ++k) {
                    ulong v = ulong(ushort(ys[k]))
                            | (ulong(ushort(cos[k] + 256)) << 10)
                            | (ulong(ushort(cgs[k] + 256)) << 20);
                    eh = (eh ^ v) * 0x100000001b3UL;
                    if (even_r && ((k & 1u) == 0u)) {
                        ulong yq  = ulong((ushort(ys[k]) + 8u) >> 4);
                        ulong coq = ulong((ushort(cos[k] + 256) + 16u) >> 5);
                        ulong cgq = ulong((ushort(cgs[k] + 256) + 16u) >> 5);
                        ulong cv = yq | (coq << 5) | (cgq << 10);
                        ch = (ch ^ cv) * 0x100000001b3UL;
                    }
                }
            }
        }
        out_eh = eh;
        out_ch = ch;
        int min_y = min(min(mn_y.x, mn_y.y), min(mn_y.z, mn_y.w));
        int max_y = max(max(mx_y.x, mx_y.y), max(mx_y.z, mx_y.w));
        int min_co = min(min(mn_co.x, mn_co.y), min(mn_co.z, mn_co.w));
        int max_co = max(max(mx_co.x, mx_co.y), max(mx_co.z, mx_co.w));
        int min_cg = min(min(mn_cg.x, mn_cg.y), min(mn_cg.z, mn_cg.w));
        int max_cg = max(max(mx_cg.x, mx_cg.y), max(mx_cg.z, mx_cg.w));
        return (max_y - min_y >= min_range)
            || (max_co - min_co >= min_range * 2)
            || (max_cg - min_cg >= min_range * 2);
    }
    uint i0 = y0 * w + x0;
    short min_y = py[i0], max_y = py[i0];
    short min_co = pco[i0], max_co = pco[i0];
    short min_cg = pcg[i0], max_cg = pcg[i0];
    for (uint r = 0u; r < 8u; ++r) {
        uint row = (y0 + r) * w + x0;
        bool even_r = ((r & 1u) == 0u);
        for (uint c = 0u; c < 8u; ++c) {
            uint i = row + c;
            short yv = py[i], cov = pco[i], cgv = pcg[i];
            min_y = min(min_y, yv); max_y = max(max_y, yv);
            min_co = min(min_co, cov); max_co = max(max_co, cov);
            min_cg = min(min_cg, cgv); max_cg = max(max_cg, cgv);
            ulong v = ulong(ushort(yv))
                    | (ulong(ushort(cov + 256)) << 10)
                    | (ulong(ushort(cgv + 256)) << 20);
            eh = (eh ^ v) * 0x100000001b3UL;
            if (even_r && ((c & 1u) == 0u)) {
                ulong yq  = ulong((ushort(yv) + 8u) >> 4);
                ulong coq = ulong((ushort(cov + 256) + 16u) >> 5);
                ulong cgq = ulong((ushort(cgv + 256) + 16u) >> 5);
                ulong cv = yq | (coq << 5) | (cgq << 10);
                ch = (ch ^ cv) * 0x100000001b3UL;
            }
        }
    }
    out_eh = eh;
    out_ch = ch;
    return (int(max_y - min_y) >= min_range)
        || (int(max_co - min_co) >= min_range * 2)
        || (int(max_cg - min_cg) >= min_range * 2);
}

// Luma-first early-exit 8x8 YCoCg SSE: rejects >99% of IBC mismatches without touching Co/Cg DRAM planes!
inline float patch_sse_ycc_8x8(
    device const short* ay, device const short* aco, device const short* acg, uint aw, uint ax, uint ay0,
    device const short* by, device const short* bco, device const short* bcg, uint bw_px, uint bx, uint by0,
    float max_sse
) {
    float sy = 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
        uint ra = (ay0 + r) * aw + ax;
        uint rb = (by0 + r) * bw_px + bx;
        for (uint c = 0u; c < 8u; ++c) {
            float dy = float(int(ay[ra + c]) - int(by[rb + c]));
            sy += dy * dy;
        }
        if (sy > max_sse) return sy;
    }
    float sco = 0.0f, scg = 0.0f;
    for (uint r = 0u; r < 8u; ++r) {
        uint ra = (ay0 + r) * aw + ax;
        uint rb = (by0 + r) * bw_px + bx;
        for (uint c = 0u; c < 8u; ++c) {
            float dco = float(int(aco[ra + c]) - int(bco[rb + c]));
            float dcg = float(int(acg[ra + c]) - int(bcg[rb + c]));
            sco += dco * dco;
            scg += dcg * dcg;
        }
        float cur = sy + sco * W_PATCH_CO + scg * W_PATCH_CG;
        if (cur > max_sse) return cur;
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

// --- Size-Specialized Residual R-D: 8x8 (Parseval-direct: skips IDCT on all losing transforms & probes!) ---

// Non-committing, non-lossless 8x8 Parseval fast probe (ZERO RDOQ, ZERO DPCM, ZERO IDCT, ZERO upsample!).
template <uint TG>
inline ResidResult tg_encode_resid_8_fast_probe_mt(
    const threadgroup short* src_y,
    const threadgroup short* src_co,
    const threadgroup short* src_cg,
    const threadgroup short* pred_y,
    const threadgroup short* pred_co,
    const threadgroup short* pred_cg,
    bool is_intra,
    constant EncodeUniforms& u,
    constant CostLut& lut,
    threadgroup short* tg_res,     // [64]
    threadgroup short* tg_cand,    // [64]
    threadgroup short* tg_small,   // [16]
    threadgroup int*   tg_raw,     // [64]
    threadgroup int*   tg_tmp,     // [64]
    threadgroup uint*  tg_red,     // [24]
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

    for (uint i = tid; i < 64u; i += TG) {
        tg_res[i] = short(int(src_y[i]) - int(pred_y[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint best_tx = TX_DCT_DCT;
    float best_y_sse = 0.0f;
    float best_y_bits = 0.0f;
    float best_y_cost = 1e30f;
    bool nz_dct = false;
    #pragma clang loop unroll(disable)
    for (uint fp_pass = 0u; fp_pass < 2u && (fp_pass == 0u || (nz_dct && en_tx_skip && best_y_bits > 18.0f)); ++fp_pass) {
        uint tx = (fp_pass == 0u) ? TX_DCT_DCT : TX_IDTX;
        float c_bits = 0.0f, c_sse = 0.0f;
        bool has_nz = tg_quantize_fast_probe_mt<8u, TG>(
            tg_res, tx, u.qstep, false, u.lambda, lut,
            tg_raw, tg_tmp, tg_red, c_bits, c_sse, tid
        );
        float bits = split0_bits + sym_cost(lut, tx_ctx, tx) + c_bits;
        float cost = c_sse + u.lambda * bits;
        if (fp_pass == 0u) {
            nz_dct = has_nz;
            best_y_sse = c_sse;
            best_y_bits = bits;
            best_y_cost = cost;
        } else if (cost < best_y_cost) {
            best_y_cost = cost;
            best_y_sse = c_sse;
            best_y_bits = bits;
            best_tx = TX_IDTX;
        }
    }

    float raw_co_z = 0.0f, raw_cg_z = 0.0f;
    tg_plane_sse2_mt<TG>(src_co, pred_co, src_cg, pred_cg, 64u, raw_co_z, raw_cg_z, tg_red, tid);
    float sse_co_zero = raw_co_z * W_CO;
    float sse_cg_zero = raw_cg_z * W_CG;
    float sse_c_zero = sse_co_zero + sse_cg_zero;
    float bits_c_zero = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_ZERO);
    uint best_cm = CHROMA_ZERO;
    float best_c_sse = sse_c_zero;
    float best_c_bits = bits_c_zero;
    bool smooth_dct = (best_tx == TX_DCT_DCT) && (best_y_bits <= 24.0f) && (best_y_sse <= u.lambda * 6.0f);
    float c_lam = smooth_dct ? (u.lambda * 0.45f) : u.lambda;
    float c_gate = smooth_dct ? (c_lam * 1.5f) : (u.lambda * 2.5f);
    float c_plane_gate = smooth_dct ? (c_lam * 0.4f) : (u.lambda * 0.5f);
    float best_c_cost = sse_c_zero + c_lam * bits_c_zero;

    if (sse_c_zero > c_gate) {
        bool sub420_only = en_adapt_c && ((u.enable_flags & EF_SUB420_ONLY) != 0u);
        bool lf_c = en_adapt_c && ((u.enable_flags & EF_CHROMA_LF_ONLY) != 0u);
        if (en_adapt_c) {
            int q420 = chroma_qstep_420_for(u.chroma_qstep);
            float b_420[2] = { sym_cost(lut, CTX_CBP_C, 0u), sym_cost(lut, CTX_CBP_C, 0u) };
            float sse_420[2] = { sse_co_zero, sse_cg_zero };
            bool nz_420[2] = { false, false };
            #pragma clang loop unroll(disable)
            for (uint cpl = 0u; cpl < 2u; ++cpl) {
                float sse_z = (cpl == 0u) ? sse_co_zero : sse_cg_zero;
                if (sse_z > c_plane_gate) {
                    const threadgroup short* sp = (cpl == 0u) ? src_co : src_cg;
                    const threadgroup short* pp = (cpl == 0u) ? pred_co : pred_cg;
                    threadgroup short* rp = (cpl == 0u) ? tg_res : tg_cand;
                    float wc = (cpl == 0u) ? W_CO : W_CG;
                    for (uint i = tid; i < 64u; i += TG) rp[i] = short(int(sp[i]) - int(pp[i]));
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float var_c = tg_downsample_2x_with_var_mt<TG>(rp, 8u, tg_small, tg_red, tid);
                    float d_c = 0.0f;
                    nz_420[cpl] = tg_quantize_fast_probe_mt<4u, TG>(
                        tg_small, TX_DCT_DCT, q420, true, c_lam / (wc * 4.0f), lut,
                        tg_raw, tg_tmp, tg_red, b_420[cpl], d_c, tid, lf_c
                    );
                    if (nz_420[cpl]) sse_420[cpl] = (var_c * 0.88f + 4.0f * d_c) * wc;
                }
            }
            if (nz_420[0] || nz_420[1]) {
                float sse = sse_420[0] + sse_420[1];
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_SUB420) + b_420[0] + b_420[1];
                float cost = sse + c_lam * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_SUB420;
                }
            }
        } else if (!sub420_only) {
            uint ctx_c = (best_tx == TX_IDTX) ? TX_IDTX : TX_DCT_DCT;
            float pb[2] = { 0.0f, 0.0f };
            float pd[2] = { 0.0f, 0.0f };
            bool pnz[2] = { false, false };
            #pragma clang loop unroll(disable)
            for (uint cpl = 0u; cpl < 2u; ++cpl) {
                const threadgroup short* sp = (cpl == 0u) ? src_co : src_cg;
                const threadgroup short* pp = (cpl == 0u) ? pred_co : pred_cg;
                float wc = (cpl == 0u) ? W_CO : W_CG;
                for (uint i = tid; i < 64u; i += TG) tg_res[i] = short(int(sp[i]) - int(pp[i]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pnz[cpl] = tg_quantize_fast_probe_mt<8u, TG>(
                    tg_res, ctx_c, u.chroma_qstep, true, c_lam / wc, lut,
                    tg_raw, tg_tmp, tg_red, pb[cpl], pd[cpl], tid
                );
            }
            if (pnz[0] || pnz[1]) {
                float fp_sse = pd[0] * W_CO + pd[1] * W_CG;
                float fp_bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + pb[0] + pb[1];
                float fp_cost = fp_sse + c_lam * fp_bits;
                if (fp_cost < best_c_cost) {
                    best_c_cost = fp_cost;
                    best_c_sse = fp_sse;
                    best_c_bits = fp_bits;
                    best_cm = CHROMA_FULL444;
                }
            }
        }
    }

    rr.tx_y = uchar(best_tx);
    rr.chroma_mode = uchar(best_cm);
    rr.sse = best_y_sse + best_c_sse;
    rr.bits = best_y_bits + best_c_bits;
    return rr;
}

template <uint TG>
inline ResidResult tg_encode_resid_8_rt_mt(
    const threadgroup short* src_y,
    const threadgroup short* src_co,
    const threadgroup short* src_cg,
    const threadgroup short* pred_y,
    const threadgroup short* pred_co,
    const threadgroup short* pred_cg,
    bool fast_probe,
    bool is_intra,
    bool commit_to_pool,
    constant EncodeUniforms& u,
    constant CostLut& lut,
    device atomic_uint* counters,
    device short* coeff_pool,
    threadgroup short* out_y,      // [64] (only written if commit_to_pool)
    threadgroup short* out_co,     // [64] (only written if commit_to_pool)
    threadgroup short* out_cg,     // [64] (only written if commit_to_pool)
    threadgroup short* tg_res,     // [64]
    threadgroup short* tg_q,       // [64]
    threadgroup short* tg_rec,     // [64]
    threadgroup short* tg_best_qy, // [64]
    threadgroup short* tg_cand,    // [64]
    threadgroup short* tg_small,   // [16]
    threadgroup int*   tg_raw,     // [64]
    threadgroup int*   tg_tmp,     // [64]
    threadgroup uchar* tg_mag,     // [64]
    threadgroup uint*  tg_red,     // [24] (unused when TG == 32u)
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
    if ((u.enable_flags & EF_LOSSLESS) != 0u) {
        static_assert(TG == 32u, "EF_LOSSLESS 8x8 path expects single-SIMD TG == 32");
        rr.tx_y = uchar(TX_IDTX);
        rr.split_4x4 = 0u;
        uint local_nz_y = 0u, local_nz_co = 0u, local_nz_cg = 0u;
        for (uint i = tid; i < 64u; i += 32u) {
            short dy  = short(int(src_y[i])  - int(pred_y[i]));
            short dco = short(int(src_co[i]) - int(pred_co[i]));
            short dcg = short(int(src_cg[i]) - int(pred_cg[i]));
            tg_q[i]    = dy;
            tg_res[i]  = dco;
            tg_cand[i] = dcg;
            if (dy  != 0) local_nz_y  = 1u;
            if (dco != 0) local_nz_co = 1u;
            if (dcg != 0) local_nz_cg = 1u;
            if (commit_to_pool) {
                out_y[i]  = src_y[i];
                out_co[i] = src_co[i];
                out_cg[i] = src_cg[i];
            }
        }
        bool nz_y  = simd_any(local_nz_y  != 0u);
        bool nz_co = simd_any(local_nz_co != 0u);
        bool nz_cg = simd_any(local_nz_cg != 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float y_bits = split0_bits + sym_cost(lut, tx_ctx, TX_IDTX)
                     + tg_cost_coeff_block(lut, tg_q, 8u, nz_y, false, tg_mag, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float c_bits;
        if (!nz_co && !nz_cg) {
            rr.chroma_mode = uchar(CHROMA_ZERO);
            c_bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_ZERO);
        } else {
            rr.chroma_mode = uchar(CHROMA_FULL444);
            float b_co = tg_cost_coeff_block(lut, tg_res, 8u, nz_co, true, tg_mag, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float b_cg = tg_cost_coeff_block(lut, tg_cand, 8u, nz_cg, true, tg_mag, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            c_bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + b_co + b_cg;
        }

        if (commit_to_pool) {
            if (nz_y) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
                off = simd_broadcast_first(off);
                rr.off_y[0] = off;
                if (off >= 0) {
                    for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off) + i] = tg_q[i];
                }
            }
            if (nz_co) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
                off = simd_broadcast_first(off);
                rr.off_co = off;
                if (off >= 0) {
                    for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off) + i] = tg_res[i];
                }
            }
            if (nz_cg) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
                off = simd_broadcast_first(off);
                rr.off_cg = off;
                if (off >= 0) {
                    for (uint i = tid; i < 64u; i += 32u) coeff_pool[uint(off) + i] = tg_cand[i];
                }
            }
        }
        rr.sse = 0.0f;
        rr.bits = y_bits + c_bits;
        return rr;
    }

    if (fast_probe) {
        return tg_encode_resid_8_fast_probe_mt<TG>(
            src_y, src_co, src_cg, pred_y, pred_co, pred_cg, is_intra, u, lut,
            tg_res, tg_cand, tg_small, tg_raw, tg_tmp, tg_red, tid
        );
    }

    bool en_tx_skip = (u.enable_flags & EF_TX_SKIP) != 0u;
    bool en_adapt_c = (u.enable_flags & EF_ADAPTIVE_CHROMA) != 0u;
    bool effort_fast = (u.enable_flags & EF_EFFORT_FAST) != 0u;

    // 1. Luma residual (Parseval R-D selection — zero IDCT on losing transforms!)
    for (uint i = tid; i < 64u; i += TG) {
        tg_res[i] = short(int(src_y[i]) - int(pred_y[i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint best_tx = TX_DCT_DCT;
    bool best_split = false;
    uint best_y_nz_mask = 0u;
    float best_y_sse = 0.0f;
    float best_y_bits = 0.0f;
    float best_y_cost = 1e30f;

    {
        bool nz_dct = false;
        bool had_alt_scan = false;
        uint idtx_nz = 0u, max_q_sad = 0u, min_q_sad = 0u;
        uint dpcm_txs[2] = { 0u, 0u };
        uint num_dpcm = 0u;
        uint best_p_tx = 255u;

        #pragma clang loop unroll(disable)
        for (uint y_pass = 0u; y_pass < 2u && (y_pass == 0u || best_p_tx != 255u); ++y_pass) {
            uint tx = (y_pass == 0u) ? TX_DCT_DCT : best_p_tx;
            float c_bits = 0.0f, c_sse = 0.0f;
            bool has_nz = tg_quantize_rdoq_cg_mt<8u, false, TG>(
                tg_res, tx, u.qstep, false, u.lambda, lut,
                tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, tg_red, c_bits, c_sse, tid, false
            );
            float bits = split0_bits + sym_cost(lut, tx_ctx, tx) + c_bits;
            float cost = c_sse + u.lambda * bits;
            if (y_pass == 0u) {
                nz_dct = has_nz;
                best_y_nz_mask = has_nz ? 1u : 0u;
                best_y_sse = c_sse;
                best_y_bits = bits;
                best_y_cost = cost;
                if (commit_to_pool && has_nz) {
                    for (uint i = tid; i < 64u; i += TG) tg_best_qy[i] = tg_q[i];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (nz_dct && best_y_bits > 8.0f) {
                    had_alt_scan = true;
                    int idtx_thr = max(((max(u.qstep >> 2, 1) * 3) + 2) >> 2, 1);
                    uint sad0_l = 0u, sadh_l = 0u, sadv_l = 0u, idtx_nz_l = 0u;
                    uint q0_l = 0u, q1_l = 0u, q2_l = 0u, q3_l = 0u;
                    for (uint i = tid; i < 64u; i += TG) {
                        uint r = i >> 3, c = i & 7u;
                        int v = int(tg_res[i]);
                        uint av = uint(abs(v));
                        sad0_l += av;
                        sadh_l += (c > 0u) ? uint(abs(v - int(tg_res[i - 1u]))) : av;
                        sadv_l += (r > 0u) ? uint(abs(v - int(tg_res[i - 8u]))) : av;
                        if (int(av) >= idtx_thr) idtx_nz_l += 1u;
                        uint qid = ((r >> 2) << 1) | (c >> 2);
                        if (qid == 0u) q0_l += av;
                        else if (qid == 1u) q1_l += av;
                        else if (qid == 2u) q2_l += av;
                        else q3_l += av;
                    }
                    uint sad_0 = simd_sum(sad0_l);
                    uint sad_h = simd_sum(sadh_l);
                    uint sad_v = simd_sum(sadv_l);
                    idtx_nz = simd_sum(idtx_nz_l);
                    uint q0 = simd_sum(q0_l), q1 = simd_sum(q1_l), q2 = simd_sum(q2_l), q3 = simd_sum(q3_l);
                    max_q_sad = max(max(q0, q1), max(q2, q3));
                    min_q_sad = min(min(q0, q1), min(q2, q3));

                    uint probe_txs[3];
                    uint num_probe = 0u;
                    if (sad_h * 10u <= sad_v * 9u || (best_y_bits > 24.0f && sad_h <= sad_v)) probe_txs[num_probe++] = TX_H_DCT;
                    if (sad_v * 10u <= sad_h * 9u || (best_y_bits > 24.0f && sad_v <= sad_h)) probe_txs[num_probe++] = TX_V_DCT;
                    if (en_tx_skip) {
                        if (float(idtx_nz) * 2.2f <= best_y_bits * 1.15f + 6.0f) probe_txs[num_probe++] = TX_IDTX;
                        if (is_intra && !effort_fast) {
                            if (sad_h * 4u < sad_0 * 3u && sad_h <= sad_v) dpcm_txs[num_dpcm++] = TX_DPCM_H;
                            if (sad_v * 4u < sad_0 * 3u && sad_v <= sad_h) dpcm_txs[num_dpcm++] = TX_DPCM_V;
                        }
                    }
                    float best_p_cost = best_y_cost * 1.04f;
                    #pragma clang loop unroll(disable)
                    for (uint pi = 0u; pi < num_probe; ++pi) {
                        uint ptx = probe_txs[pi];
                        float p_bits = 0.0f, p_sse = 0.0f;
                        tg_quantize_fast_probe_mt<8u, TG>(
                            tg_res, ptx, u.qstep, false, u.lambda, lut,
                            tg_raw, tg_tmp, tg_red, p_bits, p_sse, tid
                        );
                        float p_cost = p_sse + u.lambda * (split0_bits + sym_cost(lut, tx_ctx, ptx) + p_bits);
                        if (p_cost < best_p_cost) {
                            best_p_cost = p_cost;
                            best_p_tx = ptx;
                        }
                    }
                }
            } else if (cost < best_y_cost) {
                best_y_cost = cost;
                best_y_sse = c_sse;
                best_y_bits = bits;
                best_tx = tx;
                best_split = false;
                best_y_nz_mask = has_nz ? 1u : 0u;
                if (commit_to_pool && has_nz) {
                    for (uint i = tid; i < 64u; i += TG) tg_best_qy[i] = tg_q[i];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        #pragma clang loop unroll(disable)
        for (uint ai = 0u; ai < num_dpcm; ++ai) {
            uint tx = dpcm_txs[ai];
            float c_bits = 0.0f, c_sse = 0.0f;
            bool has_nz = tg_quantize_dpcm_8_mt<TG>(
                tg_res, tx, u.qstep, lut, tg_q, tg_mag, tg_red, c_bits, c_sse, tid
            );
            float bits = split0_bits + sym_cost(lut, tx_ctx, tx) + c_bits;
            float cost = c_sse + u.lambda * bits;
            if (cost < best_y_cost) {
                best_y_cost = cost;
                best_y_sse = c_sse;
                best_y_bits = bits;
                best_tx = tx;
                best_split = false;
                best_y_nz_mask = has_nz ? 1u : 0u;
                if (commit_to_pool && has_nz) {
                    for (uint i = tid; i < 64u; i += TG) tg_best_qy[i] = tg_q[i];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        // 4x4 sub-transforms for sharp 8x8 residuals (fast-probe pre-screen -> full RDOQ only if competitive!)
        if (had_alt_scan && !effort_fast && best_y_bits > 16.0f) {
            uint sub_txs[2];
            uint num_sub = 0u;
            if (best_y_bits > 20.0f && (max_q_sad > min_q_sad * 2u || best_y_bits > 44.0f)) {
                sub_txs[num_sub++] = TX_DCT_DCT;
            }
            if (en_tx_skip && float(idtx_nz) * 2.0f <= best_y_bits * 1.25f + 8.0f) {
                sub_txs[num_sub++] = TX_IDTX;
            }
            float split1_bits = sym_cost(lut, CTX_SPLIT_4X4, 1u);
            #pragma clang loop unroll(disable)
            for (uint si = 0u; si < num_sub; ++si) {
                uint tx = sub_txs[si];
                float fp_bits = split1_bits + sym_cost(lut, tx_ctx, tx);
                float fp_sse = 0.0f;
                #pragma clang loop unroll(disable)
                for (uint sb = 0u; sb < 4u; ++sb) {
                    uint sy = sb >> 1;
                    uint sx = sb & 1u;
                    if (tid < 16u) {
                        uint r = tid >> 2;
                        uint c = tid & 3u;
                        tg_small[tid] = tg_res[(sy * 4u + r) * 8u + (sx * 4u + c)];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sb_bits = 0.0f, sb_sse = 0.0f;
                    tg_quantize_fast_probe_mt<4u, TG>(
                        tg_small, tx, u.qstep, false, u.lambda, lut,
                        tg_raw, tg_tmp, tg_red, sb_bits, sb_sse, tid
                    );
                    fp_bits += sb_bits;
                    fp_sse += sb_sse;
                }
                if (fp_sse + u.lambda * fp_bits >= best_y_cost * 1.05f) continue;

                float total_bits = split1_bits + sym_cost(lut, tx_ctx, tx);
                float total_sse = 0.0f;
                uint sub_nz_mask = 0u;
                #pragma clang loop unroll(disable)
                for (uint sb = 0u; sb < 4u; ++sb) {
                    uint sy = sb >> 1;
                    uint sx = sb & 1u;
                    if (tid < 16u) {
                        uint r = tid >> 2;
                        uint c = tid & 3u;
                        tg_small[tid] = tg_res[(sy * 4u + r) * 8u + (sx * 4u + c)];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float sb_bits = 0.0f, sb_sse = 0.0f;
                    bool hnz = tg_quantize_rdoq_cg_mt<4u, false, TG>(
                        tg_small, tx, u.qstep, false, u.lambda, lut,
                        tg_q + sb * 16u, tg_raw, tg_tmp, tg_rec, tg_mag, tg_red, sb_bits, sb_sse, tid
                    );
                    total_bits += sb_bits;
                    total_sse += sb_sse;
                    if (hnz) sub_nz_mask |= (1u << sb);
                }
                float cost = total_sse + u.lambda * total_bits;
                if (cost < best_y_cost) {
                    best_y_cost = cost;
                    best_y_sse = total_sse;
                    best_y_bits = total_bits;
                    best_tx = tx;
                    best_split = true;
                    best_y_nz_mask = sub_nz_mask;
                    if (commit_to_pool) {
                        for (uint i = tid; i < 64u; i += TG) tg_best_qy[i] = tg_q[i];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }
    }

    // Reconstruct winning luma block ONCE (bit-exact with decoder) + commit to pool!
    if (commit_to_pool) {
        if (best_split) {
            #pragma clang loop unroll(disable)
            for (uint sb = 0u; sb < 4u; ++sb) {
                uint sy = sb >> 1, sx = sb & 1u;
                if ((best_y_nz_mask & (1u << sb)) != 0u) {
                    int off = 0;
                    if (tid == 0u) off = bump_alloc_coeffs(counters, 16u, u);
                    off = tg_broadcast_i32<TG>(off, tg_red, tid);
                    rr.off_y[sb] = off;
                    if (off >= 0 && tid < 16u) {
                        coeff_pool[uint(off) + tid] = tg_best_qy[sb * 16u + tid];
                    }
                    tg_dequant_inv_from_tg_t<4u>(tg_best_qy + sb * 16u, best_tx, u.qstep, tg_rec, tg_raw, tg_tmp, tid);
                    if (tid < 16u) {
                        uint idx = (sy * 4u + (tid >> 2)) * 8u + (sx * 4u + (tid & 3u));
                        out_y[idx] = short(clamp(int(pred_y[idx]) + int(tg_rec[tid]), 0, 255));
                    }
                } else if (tid < 16u) {
                    uint idx = (sy * 4u + (tid >> 2)) * 8u + (sx * 4u + (tid & 3u));
                    out_y[idx] = pred_y[idx];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            best_y_sse = tg_plane_sse_mt<TG>(src_y, out_y, 64u, tg_red, tid);
        } else if (best_y_nz_mask != 0u) {
            int off = 0;
            if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
            off = tg_broadcast_i32<TG>(off, tg_red, tid);
            rr.off_y[0] = off;
            if (off >= 0) {
                for (uint i = tid; i < 64u; i += TG) coeff_pool[uint(off) + i] = tg_best_qy[i];
            }
            tg_dequant_inv_from_tg_t<8u>(tg_best_qy, best_tx, u.qstep, tg_rec, tg_raw, tg_tmp, tid);
            for (uint i = tid; i < 64u; i += TG) {
                out_y[i] = short(clamp(int(pred_y[i]) + int(tg_rec[i]), 0, 255));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            best_y_sse = tg_plane_sse_mt<TG>(src_y, out_y, 64u, tg_red, tid);
        } else {
            for (uint i = tid; i < 64u; i += TG) out_y[i] = pred_y[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 2. Adaptive Chroma R-D: Zero vs Sub420 vs Full444
    float raw_co_z = 0.0f, raw_cg_z = 0.0f;
    tg_plane_sse2_mt<TG>(src_co, pred_co, src_cg, pred_cg, 64u, raw_co_z, raw_cg_z, tg_red, tid);
    float sse_co_zero = raw_co_z * W_CO;
    float sse_cg_zero = raw_cg_z * W_CG;
    float sse_c_zero = sse_co_zero + sse_cg_zero;
    float bits_c_zero = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_ZERO);
    uint best_cm = CHROMA_ZERO;
    if (commit_to_pool) {
        for (uint i = tid; i < 64u; i += TG) {
            out_co[i] = pred_co[i];
            out_cg[i] = pred_cg[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float best_c_sse = sse_c_zero;
    float best_c_bits = bits_c_zero;
    bool smooth_dct = (best_tx == TX_DCT_DCT) && !best_split && (best_y_bits <= 24.0f) && (best_y_sse <= u.lambda * 6.0f);
    float c_lam = smooth_dct ? (u.lambda * 0.45f) : u.lambda;
    float c_gate = smooth_dct ? (c_lam * 1.5f) : (u.lambda * 2.5f);
    float c_plane_gate = smooth_dct ? (c_lam * 0.4f) : (u.lambda * 0.5f);
    float best_c_cost = sse_c_zero + c_lam * bits_c_zero;
    bool best_nz_co = false;
    bool best_nz_cg = false;

    if (sse_c_zero > c_gate) {
        bool sub420_only = en_adapt_c && ((u.enable_flags & EF_SUB420_ONLY) != 0u);
        bool lf_c = en_adapt_c && ((u.enable_flags & EF_CHROMA_LF_ONLY) != 0u);
        if (en_adapt_c) {
            int q420 = chroma_qstep_420_for(u.chroma_qstep);
            float b_420[2] = { sym_cost(lut, CTX_CBP_C, 0u), sym_cost(lut, CTX_CBP_C, 0u) };
            float sse_420[2] = { sse_co_zero, sse_cg_zero };
            bool nz_420[2] = { false, false };
            #pragma clang loop unroll(disable)
            for (uint cpl = 0u; cpl < 2u; ++cpl) {
                float sse_z = (cpl == 0u) ? sse_co_zero : sse_cg_zero;
                if (sse_z > c_plane_gate) {
                    const threadgroup short* sp = (cpl == 0u) ? src_co : src_cg;
                    const threadgroup short* pp = (cpl == 0u) ? pred_co : pred_cg;
                    threadgroup short* rp = (cpl == 0u) ? tg_res : tg_cand;
                    float wc = (cpl == 0u) ? W_CO : W_CG;
                    for (uint i = tid; i < 64u; i += TG) rp[i] = short(int(sp[i]) - int(pp[i]));
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    tg_downsample_2x<TG>(rp, 8u, tg_small, tid);
                    float d_dummy = 0.0f;
                    nz_420[cpl] = tg_quantize_rdoq_cg_mt<4u, true, TG>(
                        tg_small, TX_DCT_DCT, q420, true, c_lam / (wc * 4.0f), lut,
                        tg_q, tg_raw, tg_tmp, tg_rec, tg_mag, tg_red, b_420[cpl], d_dummy, tid, lf_c
                    );
                    if (nz_420[cpl]) {
                        tg_upsample_2x_bilinear<TG>(tg_rec, 4u, rp, tg_tmp, tid);
                        for (uint i = tid; i < 64u; i += TG) {
                            rp[i] = short(clamp(int(pp[i]) + int(rp[i]), -255, 255));
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        sse_420[cpl] = tg_plane_sse_mt<TG>(sp, rp, 64u, tg_red, tid) * wc;
                        if (commit_to_pool && tid < 16u) tg_best_qy[cpl * 16u + tid] = tg_q[tid];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            if (nz_420[0] || nz_420[1]) {
                float sse = sse_420[0] + sse_420[1];
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_SUB420) + b_420[0] + b_420[1];
                float cost = sse + c_lam * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_SUB420;
                    best_nz_co = nz_420[0];
                    best_nz_cg = nz_420[1];
                    if (commit_to_pool) {
                        if (nz_420[0]) {
                            for (uint i = tid; i < 64u; i += TG) out_co[i] = tg_res[i];
                        }
                        if (nz_420[1]) {
                            for (uint i = tid; i < 64u; i += TG) out_cg[i] = tg_cand[i];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
        }

        // Full 4:4:4 chroma check (fast-probe pre-screen when 4:2:0 was tried -> full RDOQ only if competitive!)
        bool allow_444 = !sub420_only && (!en_adapt_c || (best_c_sse > c_lam * 4.5714286f));
        if (allow_444) {
            uint ctx_c = (best_tx == TX_IDTX) ? TX_IDTX : TX_DCT_DCT;
            bool run_full_444 = !en_adapt_c;
            if (en_adapt_c) {
                float pb[2] = { 0.0f, 0.0f };
                float pd[2] = { 0.0f, 0.0f };
                bool pnz[2] = { false, false };
                #pragma clang loop unroll(disable)
                for (uint cpl = 0u; cpl < 2u; ++cpl) {
                    const threadgroup short* sp = (cpl == 0u) ? src_co : src_cg;
                    const threadgroup short* pp = (cpl == 0u) ? pred_co : pred_cg;
                    float wc = (cpl == 0u) ? W_CO : W_CG;
                    for (uint i = tid; i < 64u; i += TG) tg_res[i] = short(int(sp[i]) - int(pp[i]));
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    pnz[cpl] = tg_quantize_fast_probe_mt<8u, TG>(
                        tg_res, ctx_c, u.chroma_qstep, true, c_lam / wc, lut,
                        tg_raw, tg_tmp, tg_red, pb[cpl], pd[cpl], tid
                    );
                }
                if (pnz[0] || pnz[1]) {
                    float fp_sse = pd[0] * W_CO + pd[1] * W_CG;
                    float fp_bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + pb[0] + pb[1];
                    run_full_444 = (fp_sse + c_lam * fp_bits < best_c_cost * 1.05f);
                }
            }
            if (run_full_444) {
                float b444[2] = { 0.0f, 0.0f };
                float d444[2] = { 0.0f, 0.0f };
                bool nz444[2] = { false, false };
                #pragma clang loop unroll(disable)
                for (uint cpl = 0u; cpl < 2u; ++cpl) {
                    const threadgroup short* sp = (cpl == 0u) ? src_co : src_cg;
                    const threadgroup short* pp = (cpl == 0u) ? pred_co : pred_cg;
                    threadgroup short* q_out = (cpl == 0u) ? tg_cand : tg_q;
                    float wc = (cpl == 0u) ? W_CO : W_CG;
                    for (uint i = tid; i < 64u; i += TG) tg_res[i] = short(int(sp[i]) - int(pp[i]));
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    nz444[cpl] = tg_quantize_rdoq_cg_mt<8u, false, TG>(
                        tg_res, ctx_c, u.chroma_qstep, true, c_lam / wc, lut,
                        q_out, tg_raw, tg_tmp, tg_rec, tg_mag, tg_red, b444[cpl], d444[cpl], tid
                    );
                }

                if (nz444[0] || nz444[1]) {
                    float sse = d444[0] * W_CO + d444[1] * W_CG;
                    float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + b444[0] + b444[1];
                    float cost = sse + c_lam * bits;
                    if (cost < best_c_cost) {
                        best_c_cost = cost;
                        best_c_sse = sse;
                        best_c_bits = bits;
                        best_cm = CHROMA_FULL444;
                        best_nz_co = nz444[0];
                        best_nz_cg = nz444[1];
                        if (commit_to_pool) {
                            #pragma clang loop unroll(disable)
                            for (uint cpl = 0u; cpl < 2u; ++cpl) {
                                const threadgroup short* pp = (cpl == 0u) ? pred_co : pred_cg;
                                threadgroup short* op = (cpl == 0u) ? out_co : out_cg;
                                threadgroup short* q_in = (cpl == 0u) ? tg_cand : tg_q;
                                if (nz444[cpl]) {
                                    int off = 0;
                                    if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
                                    off = tg_broadcast_i32<TG>(off, tg_red, tid);
                                    if (cpl == 0u) rr.off_co = off; else rr.off_cg = off;
                                    if (off >= 0) {
                                        for (uint i = tid; i < 64u; i += TG) coeff_pool[uint(off) + i] = q_in[i];
                                    }
                                    tg_dequant_inv_from_tg_t<8u>(q_in, ctx_c, u.chroma_qstep, tg_rec, tg_raw, tg_tmp, tid);
                                    for (uint i = tid; i < 64u; i += TG) {
                                        op[i] = short(clamp(int(pp[i]) + int(tg_rec[i]), -255, 255));
                                    }
                                } else {
                                    for (uint i = tid; i < 64u; i += TG) op[i] = pp[i];
                                }
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            float rco = 0.0f, rcg = 0.0f;
                            tg_plane_sse2_mt<TG>(src_co, out_co, src_cg, out_cg, 64u, rco, rcg, tg_red, tid);
                            best_c_sse = rco * W_CO + rcg * W_CG;
                        }
                    }
                }
            }
        }

        if (commit_to_pool && best_cm == CHROMA_SUB420) {
            if (best_nz_co) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 16u, u);
                off = tg_broadcast_i32<TG>(off, tg_red, tid);
                rr.off_co = off;
                if (off >= 0 && tid < 16u) coeff_pool[uint(off) + tid] = tg_best_qy[tid];
            }
            if (best_nz_cg) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 16u, u);
                off = tg_broadcast_i32<TG>(off, tg_red, tid);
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

template <bool FAST_PROBE, uint TG>
inline ResidResult tg_encode_resid_8_mt(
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
    threadgroup short* out_y,
    threadgroup short* out_co,
    threadgroup short* out_cg,
    threadgroup short* tg_res,
    threadgroup short* tg_q,
    threadgroup short* tg_rec,
    threadgroup short* tg_best_qy,
    threadgroup short* tg_cand,
    threadgroup short* tg_small,
    threadgroup int*   tg_raw,
    threadgroup int*   tg_tmp,
    threadgroup uchar* tg_mag,
    threadgroup uint*  tg_red,
    uint tid
) {
    if (FAST_PROBE) {
        return tg_encode_resid_8_fast_probe_mt<TG>(
            src_y, src_co, src_cg, pred_y, pred_co, pred_cg, is_intra, u, lut,
            tg_res, tg_cand, tg_small, tg_raw, tg_tmp, tg_red, tid
        );
    }
    return tg_encode_resid_8_rt_mt<TG>(
        src_y, src_co, src_cg, pred_y, pred_co, pred_cg, false, is_intra, commit_to_pool, u, lut, counters, coeff_pool,
        out_y, out_co, out_cg, tg_res, tg_q, tg_rec, tg_best_qy, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, tg_red, tid
    );
}

template <bool FAST_PROBE>
inline ResidResult tg_encode_resid_8_t(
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
    threadgroup short* out_y,
    threadgroup short* out_co,
    threadgroup short* out_cg,
    threadgroup short* tg_res,
    threadgroup short* tg_q,
    threadgroup short* tg_rec,
    threadgroup short* tg_best_qy,
    threadgroup short* tg_cand,
    threadgroup short* tg_small,
    threadgroup int*   tg_raw,
    threadgroup int*   tg_tmp,
    threadgroup uchar* tg_mag,
    uint tid
) {
    return tg_encode_resid_8_mt<FAST_PROBE, 32u>(
        src_y, src_co, src_cg, pred_y, pred_co, pred_cg, is_intra, commit_to_pool, u, lut, counters, coeff_pool,
        out_y, out_co, out_cg, tg_res, tg_q, tg_rec, tg_best_qy, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, nullptr, tid
    );
}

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
    threadgroup short* out_y,
    threadgroup short* out_co,
    threadgroup short* out_cg,
    threadgroup short* tg_res,
    threadgroup short* tg_q,
    threadgroup short* tg_rec,
    threadgroup short* tg_best_qy,
    threadgroup short* tg_cand,
    threadgroup short* tg_small,
    threadgroup int*   tg_raw,
    threadgroup int*   tg_tmp,
    threadgroup uchar* tg_mag,
    uint tid
) {
    return tg_encode_resid_8_mt<false, 32u>(
        src_y, src_co, src_cg, pred_y, pred_co, pred_cg, is_intra, commit_to_pool, u, lut, counters, coeff_pool,
        out_y, out_co, out_cg, tg_res, tg_q, tg_rec, tg_best_qy, tg_cand, tg_small, tg_raw, tg_tmp, tg_mag, nullptr, tid
    );
}

// --- Size-Specialized Residual R-D: 16x16 (Multi-SIMD Parseval-direct: zero 16x16 IDCT, zero out_y/co/cg TG buffers!) ---

template <bool FAST_PROBE, uint TG>
inline ResidResult tg_encode_resid_16_mt(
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
    threadgroup short* tg_res,     // [256]
    threadgroup short* tg_q,       // [256]
    threadgroup short* tg_best_q,  // [256]
    threadgroup short* tg_small,   // [64]
    threadgroup int*   tg_raw,     // [256]
    threadgroup int*   tg_tmp,     // [320] (tg_mag aliased at (uchar*)(tg_tmp + 256)!)
    threadgroup uint*  tg_red,     // [24]
    uint tid,
    bool y_precomputed = false,
    float pre_y_bits = 0.0f,
    float pre_y_sse = 0.0f
) {
    ResidResult rr;
    rr.tx_y = uchar(TX_DCT_DCT);
    rr.split_4x4 = 0u;
    rr.chroma_mode = uchar(CHROMA_ZERO);
    rr._pad = 0u;
    rr.off_y[0] = -1; rr.off_y[1] = -1; rr.off_y[2] = -1; rr.off_y[3] = -1;
    rr.off_co = -1;
    rr.off_cg = -1;

    (void)commit_to_pool;
    (void)counters;
    (void)coeff_pool;
    (void)tg_q;
    (void)tg_best_q;
    uint tx_ctx = is_intra ? CTX_TX_INTRA : CTX_TX_INTER;
    bool en_adapt_c = (u.enable_flags & EF_ADAPTIVE_CHROMA) != 0u;

    // 1. Luma fast probe (100% Parseval — zero 16x16 RDOQ, zero 16x16 IDCT!)
    uint best_tx = TX_DCT_DCT;
    float best_y_sse = pre_y_sse;
    float best_y_bits = sym_cost(lut, tx_ctx, TX_DCT_DCT) + pre_y_bits;

    if (!y_precomputed) {
        for (uint i = tid; i < 256u; i += TG) tg_res[i] = short(int(src_y[i]) - int(pred_y[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dct_bits = 0.0f, dct_sse = 0.0f;
        tg_quantize_fast_probe_mt<16u, TG>(
            tg_res, TX_DCT_DCT, u.qstep, false, u.lambda, lut,
            tg_raw, tg_tmp, tg_red, dct_bits, dct_sse, tid
        );
        best_y_sse = dct_sse;
        best_y_bits = sym_cost(lut, tx_ctx, TX_DCT_DCT) + dct_bits;
    }

    // 2. Adaptive Chroma fast probe (100% Parseval — ZERO 8x8 IDCT, ZERO 16x16 upsample!)
    float raw_co_z = 0.0f, raw_cg_z = 0.0f;
    tg_plane_sse2_mt<TG>(src_co, pred_co, src_cg, pred_cg, 256u, raw_co_z, raw_cg_z, tg_red, tid);
    float sse_co_zero = raw_co_z * W_CO;
    float sse_cg_zero = raw_cg_z * W_CG;
    float sse_c_zero = sse_co_zero + sse_cg_zero;
    float bits_c_zero = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_ZERO);
    uint best_cm = CHROMA_ZERO;
    float best_c_sse = sse_c_zero;
    float best_c_bits = bits_c_zero;
    bool smooth_dct = (best_y_bits <= 36.0f) && (best_y_sse <= u.lambda * 9.0f);
    float c_lam = smooth_dct ? (u.lambda * 0.45f) : u.lambda;
    float c_gate = smooth_dct ? (c_lam * 1.5f) : (u.lambda * 2.5f);
    float c_plane_gate = smooth_dct ? (c_lam * 0.4f) : (u.lambda * 0.5f);
    float best_c_cost = sse_c_zero + c_lam * bits_c_zero;

    if (sse_c_zero > c_gate) {
        bool sub420_only = en_adapt_c && ((u.enable_flags & EF_SUB420_ONLY) != 0u);
        bool lf_c = en_adapt_c && ((u.enable_flags & EF_CHROMA_LF_ONLY) != 0u);
        if (en_adapt_c) {
            int q420 = chroma_qstep_420_for(u.chroma_qstep);
            float b_420[2] = { sym_cost(lut, CTX_CBP_C, 0u), sym_cost(lut, CTX_CBP_C, 0u) };
            float sse_420[2] = { sse_co_zero, sse_cg_zero };
            bool nz_420[2] = { false, false };
            #pragma clang loop unroll(disable)
            for (uint cpl = 0u; cpl < 2u; ++cpl) {
                float sse_z = (cpl == 0u) ? sse_co_zero : sse_cg_zero;
                if (sse_z > c_plane_gate) {
                    const threadgroup short* sp = (cpl == 0u) ? src_co : src_cg;
                    const threadgroup short* pp = (cpl == 0u) ? pred_co : pred_cg;
                    float wc = (cpl == 0u) ? W_CO : W_CG;
                    for (uint i = tid; i < 256u; i += TG) tg_res[i] = short(int(sp[i]) - int(pp[i]));
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float var_c = tg_downsample_2x_with_var_mt<TG>(tg_res, 16u, tg_small, tg_red, tid);
                    float d_c = 0.0f;
                    nz_420[cpl] = tg_quantize_fast_probe_mt<8u, TG>(
                        tg_small, TX_DCT_DCT, q420, true, c_lam / (wc * 4.0f), lut,
                        tg_raw, tg_tmp, tg_red, b_420[cpl], d_c, tid, lf_c
                    );
                    if (nz_420[cpl]) {
                        sse_420[cpl] = (var_c * 0.88f + 4.0f * d_c) * wc;
                    }
                }
            }
            if (nz_420[0] || nz_420[1]) {
                float sse = sse_420[0] + sse_420[1];
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_SUB420) + b_420[0] + b_420[1];
                float cost = sse + c_lam * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_SUB420;
                }
            }
        } else if (!sub420_only) {
            float pb[2] = { 0.0f, 0.0f };
            float pd[2] = { 0.0f, 0.0f };
            bool pnz[2] = { false, false };
            #pragma clang loop unroll(disable)
            for (uint cpl = 0u; cpl < 2u; ++cpl) {
                const threadgroup short* sp = (cpl == 0u) ? src_co : src_cg;
                const threadgroup short* pp = (cpl == 0u) ? pred_co : pred_cg;
                float wc = (cpl == 0u) ? W_CO : W_CG;
                for (uint i = tid; i < 256u; i += TG) tg_res[i] = short(int(sp[i]) - int(pp[i]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                pnz[cpl] = tg_quantize_fast_probe_mt<16u, TG>(
                    tg_res, TX_DCT_DCT, u.chroma_qstep, true, c_lam / wc, lut,
                    tg_raw, tg_tmp, tg_red, pb[cpl], pd[cpl], tid
                );
            }
            if (pnz[0] || pnz[1]) {
                float fp_sse = pd[0] * W_CO + pd[1] * W_CG;
                float fp_bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + pb[0] + pb[1];
                float fp_cost = fp_sse + c_lam * fp_bits;
                if (fp_cost < best_c_cost) {
                    best_c_cost = fp_cost;
                    best_c_sse = fp_sse;
                    best_c_bits = fp_bits;
                    best_cm = CHROMA_FULL444;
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

// Compact 4,096 B committed 16x16 residual RDOQ + pool commit from precomputed TG spatial residuals
// (`res_y, res_co, res_cg`), AFTER predictors have already been written to `recon_dpb[cur_recon_idx]`.
template <uint TG>
inline ResidResult tg_encode_resid_16_from_res_rdoq_mt(
    const threadgroup short* res_y,   // [256] (read-only)
    const threadgroup short* res_co,  // [256] (read-only)
    const threadgroup short* res_cg,  // [256] (read-only)
    bool is_intra,
    constant EncodeUniforms& u,
    constant CostLut& lut,
    device atomic_uint* counters,
    device short* coeff_pool,
    threadgroup short* tg_q,          // [256]
    threadgroup short* tg_best_q,     // [256]
    threadgroup short* tg_small,      // [64]
    threadgroup uchar* tg_mag,        // [256]
    threadgroup int*   tg_raw,        // [256]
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
    bool effort_fast = (u.enable_flags & EF_EFFORT_FAST) != 0u;

    // 1. Luma (100% Parseval — zero 16x16 IDCT during R-D!)
    uint best_tx = TX_DCT_DCT;
    bool best_y_nz = false;
    float best_y_sse = 0.0f;
    float best_y_bits = 0.0f;
    float best_y_cost = 1e30f;
    uint best_p_tx = 255u;
    #pragma clang loop unroll(disable)
    for (uint y_pass = 0u; y_pass < 2u && (y_pass == 0u || best_p_tx != 255u); ++y_pass) {
        uint tx = (y_pass == 0u) ? TX_DCT_DCT : best_p_tx;
        float c_bits = 0.0f, c_sse = 0.0f;
        bool has_nz = tg_quantize_rdoq_cg_mt<16u, false, TG>(
            res_y, tx, u.qstep, false, u.lambda, lut,
            tg_q, tg_raw, tg_raw, nullptr, tg_mag, nullptr, c_bits, c_sse, tid, false
        );
        float bits = sym_cost(lut, tx_ctx, tx) + c_bits;
        float cost = c_sse + u.lambda * bits;
        if (y_pass == 0u) {
            best_y_nz = has_nz;
            best_y_sse = c_sse;
            best_y_bits = bits;
            best_y_cost = cost;
            if (has_nz) {
                for (uint i = tid; i < 256u; i += TG) tg_best_q[i] = tg_q[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (!effort_fast && has_nz && best_y_bits > 8.0f) {
                int idtx_thr = max(((max(u.qstep >> 2, 1) * 3) + 2) >> 2, 1);
                uint sadh_l = 0u, sadv_l = 0u, idtx_nz_l = 0u;
                for (uint i = tid; i < 256u; i += TG) {
                    uint r = i >> 4, c = i & 15u;
                    int v = int(res_y[i]);
                    uint av = uint(abs(v));
                    sadh_l += (c > 0u) ? uint(abs(v - int(res_y[i - 1u]))) : av;
                    sadv_l += (r > 0u) ? uint(abs(v - int(res_y[i - 16u]))) : av;
                    if (int(av) >= idtx_thr) idtx_nz_l += 1u;
                }
                uint sad_h, sad_v, idtx_nz;
                tg_reduce_sum3_u32<TG>(sadh_l, sadv_l, idtx_nz_l, sad_h, sad_v, idtx_nz, nullptr, tid);

                uint alt_txs[3];
                uint num_alts = 0u;
                if (sad_h * 5u <= sad_v * 4u) alt_txs[num_alts++] = TX_H_DCT;
                if (sad_v * 5u <= sad_h * 4u) alt_txs[num_alts++] = TX_V_DCT;
                if (en_tx_skip && float(idtx_nz) * 2.2f <= best_y_bits * 1.15f + 6.0f) alt_txs[num_alts++] = TX_IDTX;
                float best_p_cost = best_y_cost * 1.04f;
                #pragma clang loop unroll(disable)
                for (uint ai = 0u; ai < num_alts; ++ai) {
                    uint ptx = alt_txs[ai];
                    float p_bits = 0.0f, p_sse = 0.0f;
                    tg_quantize_fast_probe_mt<16u, TG>(
                        res_y, ptx, u.qstep, false, u.lambda, lut,
                        tg_raw, tg_raw, nullptr, p_bits, p_sse, tid
                    );
                    float p_cost = p_sse + u.lambda * (sym_cost(lut, tx_ctx, ptx) + p_bits);
                    if (p_cost < best_p_cost) {
                        best_p_cost = p_cost;
                        best_p_tx = ptx;
                    }
                }
            }
        } else if (cost < best_y_cost) {
            best_y_cost = cost;
            best_y_sse = c_sse;
            best_y_bits = bits;
            best_tx = tx;
            best_y_nz = has_nz;
            if (has_nz) {
                for (uint i = tid; i < 256u; i += TG) tg_best_q[i] = tg_q[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    if (best_y_nz) {
        int off = 0;
        if (tid == 0u) off = bump_alloc_coeffs(counters, 256u, u);
        off = tg_broadcast_i32<TG>(off, nullptr, tid);
        rr.off_y[0] = off;
        if (off >= 0) {
            for (uint i = tid; i < 256u; i += TG) coeff_pool[uint(off) + i] = tg_best_q[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Adaptive Chroma
    float eco = 0.0f, ecg = 0.0f;
    for (uint i = tid; i < 256u; i += TG) {
        float dco = float(int(res_co[i]));
        float dcg = float(int(res_cg[i]));
        eco += dco * dco;
        ecg += dcg * dcg;
    }
    float raw_co_z, raw_cg_z;
    tg_reduce_sum2_f32<TG>(eco, ecg, raw_co_z, raw_cg_z, nullptr, tid);
    float sse_co_zero = raw_co_z * W_CO;
    float sse_cg_zero = raw_cg_z * W_CG;
    float sse_c_zero = sse_co_zero + sse_cg_zero;
    float bits_c_zero = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_ZERO);
    uint best_cm = CHROMA_ZERO;
    float best_c_sse = sse_c_zero;
    float best_c_bits = bits_c_zero;
    bool smooth_dct = (best_tx == TX_DCT_DCT) && (best_y_bits <= 36.0f) && (best_y_sse <= u.lambda * 9.0f);
    float c_lam = smooth_dct ? (u.lambda * 0.45f) : u.lambda;
    float c_gate = smooth_dct ? (c_lam * 1.5f) : (u.lambda * 2.5f);
    float c_plane_gate = smooth_dct ? (c_lam * 0.4f) : (u.lambda * 0.5f);
    float best_c_cost = sse_c_zero + c_lam * bits_c_zero;
    bool best_nz_co = false;
    bool best_nz_cg = false;

    if (sse_c_zero > c_gate) {
        bool sub420_only = en_adapt_c && ((u.enable_flags & EF_SUB420_ONLY) != 0u);
        bool lf_c = en_adapt_c && ((u.enable_flags & EF_CHROMA_LF_ONLY) != 0u);
        if (en_adapt_c) {
            int q420 = chroma_qstep_420_for(u.chroma_qstep);
            float b_420[2] = { sym_cost(lut, CTX_CBP_C, 0u), sym_cost(lut, CTX_CBP_C, 0u) };
            float sse_420[2] = { sse_co_zero, sse_cg_zero };
            bool nz_420[2] = { false, false };
            #pragma clang loop unroll(disable)
            for (uint cpl = 0u; cpl < 2u; ++cpl) {
                float sse_z = (cpl == 0u) ? sse_co_zero : sse_cg_zero;
                if (sse_z > c_plane_gate) {
                    const threadgroup short* rp = (cpl == 0u) ? res_co : res_cg;
                    float wc = (cpl == 0u) ? W_CO : W_CG;
                    float var_c = tg_downsample_2x_with_var_mt<TG>(rp, 16u, tg_small, nullptr, tid);
                    float d_c = 0.0f;
                    nz_420[cpl] = tg_quantize_rdoq_cg_mt<8u, false, TG>(
                        tg_small, TX_DCT_DCT, q420, true, c_lam / (wc * 4.0f), lut,
                        tg_q, tg_raw, tg_raw, nullptr, tg_mag, nullptr, b_420[cpl], d_c, tid, lf_c
                    );
                    if (nz_420[cpl]) {
                        sse_420[cpl] = (var_c * 0.88f + 4.0f * d_c) * wc;
                        for (uint i = tid; i < 64u; i += TG) tg_best_q[cpl * 64u + i] = tg_q[i];
                    }
                }
            }
            if (nz_420[0] || nz_420[1]) {
                float sse = sse_420[0] + sse_420[1];
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_SUB420) + b_420[0] + b_420[1];
                float cost = sse + c_lam * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_SUB420;
                    best_nz_co = nz_420[0];
                    best_nz_cg = nz_420[1];
                }
            }
        }

        bool allow_444 = !sub420_only && (!en_adapt_c || (best_c_sse > c_lam * (256.0f / 14.0f)));
        if (allow_444) {
            uint ctx_c = (best_tx == TX_IDTX) ? TX_IDTX : TX_DCT_DCT;
            bool run_full_444 = !en_adapt_c;
            if (en_adapt_c) {
                float pb[2] = { 0.0f, 0.0f };
                float pd[2] = { 0.0f, 0.0f };
                bool pnz[2] = { false, false };
                #pragma clang loop unroll(disable)
                for (uint cpl = 0u; cpl < 2u; ++cpl) {
                    const threadgroup short* rp = (cpl == 0u) ? res_co : res_cg;
                    float wc = (cpl == 0u) ? W_CO : W_CG;
                    pnz[cpl] = tg_quantize_fast_probe_mt<16u, TG>(
                        rp, ctx_c, u.chroma_qstep, true, c_lam / wc, lut,
                        tg_raw, tg_raw, nullptr, pb[cpl], pd[cpl], tid
                    );
                }
                if (pnz[0] || pnz[1]) {
                    float fp_sse = pd[0] * W_CO + pd[1] * W_CG;
                    float fp_bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + pb[0] + pb[1];
                    run_full_444 = (fp_sse + c_lam * fp_bits < best_c_cost * 1.05f);
                }
            }
            if (run_full_444) {
                float b444[2] = { 0.0f, 0.0f };
                float d444[2] = { 0.0f, 0.0f };
                bool nz444[2] = { false, false };
                int tmp_off_co = -1;
                #pragma clang loop unroll(disable)
                for (uint cpl = 0u; cpl < 2u; ++cpl) {
                    const threadgroup short* rp = (cpl == 0u) ? res_co : res_cg;
                    float wc = (cpl == 0u) ? W_CO : W_CG;
                    nz444[cpl] = tg_quantize_rdoq_cg_mt<16u, false, TG>(
                        rp, ctx_c, u.chroma_qstep, true, c_lam / wc, lut,
                        tg_q, tg_raw, tg_raw, nullptr, tg_mag, nullptr, b444[cpl], d444[cpl], tid
                    );
                    if (cpl == 0u && nz444[0]) {
                        if (tid == 0u) tmp_off_co = bump_alloc_coeffs(counters, 256u, u);
                        tmp_off_co = tg_broadcast_i32<TG>(tmp_off_co, nullptr, tid);
                        if (tmp_off_co >= 0) {
                            for (uint i = tid; i < 256u; i += TG) coeff_pool[uint(tmp_off_co) + i] = tg_q[i];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                if (nz444[0] || nz444[1]) {
                    float sse = d444[0] * W_CO + d444[1] * W_CG;
                    float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + b444[0] + b444[1];
                    float cost = sse + c_lam * bits;
                    if (cost < best_c_cost) {
                        best_c_cost = cost;
                        best_c_sse = sse;
                        best_c_bits = bits;
                        best_cm = CHROMA_FULL444;
                        best_nz_co = nz444[0];
                        best_nz_cg = nz444[1];
                        rr.off_co = tmp_off_co;
                        if (nz444[1]) {
                            int off = 0;
                            if (tid == 0u) off = bump_alloc_coeffs(counters, 256u, u);
                            off = tg_broadcast_i32<TG>(off, nullptr, tid);
                            rr.off_cg = off;
                            if (off >= 0) {
                                for (uint i = tid; i < 256u; i += TG) coeff_pool[uint(off) + i] = tg_q[i];
                            }
                        }
                    }
                }
            }
        }

        if (best_cm == CHROMA_SUB420) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (best_nz_co) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
                off = tg_broadcast_i32<TG>(off, nullptr, tid);
                rr.off_co = off;
                if (off >= 0) {
                    for (uint i = tid; i < 64u; i += TG) coeff_pool[uint(off) + i] = tg_best_q[i];
                }
            }
            if (best_nz_cg) {
                int off = 0;
                if (tid == 0u) off = bump_alloc_coeffs(counters, 64u, u);
                off = tg_broadcast_i32<TG>(off, nullptr, tid);
                rr.off_cg = off;
                if (off >= 0) {
                    for (uint i = tid; i < 64u; i += TG) coeff_pool[uint(off) + i] = tg_best_q[64u + i];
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

// Add-clamp nonzero 16x16 planes from `coeff_pool` onto predictors ALREADY written in `recon_dpb[cur_recon_idx]`.
template <uint TG>
inline void tg_reconstruct_16_add_from_pool_mt(
    device short* recon_dpb,
    device const short* coeff_pool,
    uint x0,
    uint y0,
    ResidResult rr,
    constant EncodeUniforms& u,
    threadgroup short* tg_res,    // [256]
    threadgroup short* tg_small,  // [64]
    threadgroup int*   tg_raw,    // [256]
    uint tid
) {
    int q420 = chroma_qstep_420_for(u.chroma_qstep);
    uint ctx_c = (uint(rr.tx_y) == TX_IDTX) ? TX_IDTX : TX_DCT_DCT;
    #pragma clang loop unroll(disable)
    for (uint pl = 0u; pl < 3u && (pl == 0u || rr.chroma_mode != uchar(CHROMA_ZERO)); ++pl) {
        int off = (pl == 0u) ? rr.off_y[0] : ((pl == 1u) ? rr.off_co : rr.off_cg);
        if (off < 0) continue;
        device short* dst_p = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
        if (pl > 0u && rr.chroma_mode == uchar(CHROMA_SUB420)) {
            tg_dequant_and_inv_tx_2d_mt<8u, TG>(coeff_pool + off, TX_DCT_DCT, q420, tg_small, tg_raw, tg_raw, nullptr, tid);
            tg_upsample_2x_bilinear<TG>(tg_small, 8u, tg_res, tg_raw, tid);
        } else {
            uint tx_p = (pl == 0u) ? uint(rr.tx_y) : ctx_c;
            int q_p = (pl == 0u) ? u.qstep : u.chroma_qstep;
            tg_dequant_and_inv_tx_2d_mt<16u, TG>(coeff_pool + off, tx_p, q_p, tg_res, tg_raw, tg_raw, nullptr, tid);
        }
        tg_add_clamp_block_plane<TG>(dst_p, u.width, u.height, x0, y0, 16u, tg_res, (pl == 0u) ? 0 : -255, 255, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// --- Size-Specialized Residual R-D: 32x32 (Exact 8,192 B TG footprint -> 4 TGs/core x 4 SIMDs = 16 SIMDs/core!) ---
// Uses strictly disjoint dead slices of tg_a/tg_b/tg_raw for `tg_red[24]` (ZERO extra TG memory!).

inline float tg_plane_sse_and_dc_32(
    const threadgroup short* a,
    const threadgroup short* b,
    thread int& out_sum_d,
    uint tid
) {
    float acc = 0.0f;
    int sum_l = 0;
    for (uint i = tid; i < 1024u; i += 32u) {
        int d = int(a[i]) - int(b[i]);
        sum_l += d;
        acc += float(d * d);
    }
    out_sum_d = simd_sum(sum_l);
    return simd_sum(acc);
}

inline float tg_plane_sse_dev_vs_tg_32(
    device const short* dev_p,
    uint width,
    uint x0,
    uint y0,
    const threadgroup short* tg_p,
    uint tid
) {
    float acc = 0.0f;
    for (uint i = tid; i < 1024u; i += 32u) {
        uint r = i >> 5;
        uint c = i & 31u;
        float e = float(int(dev_p[(y0 + r) * width + (x0 + c)]) - int(tg_p[i]));
        acc += e * e;
    }
    return simd_sum(acc);
}

inline float tg_plane_sse_and_dc_dev_vs_tg_32(
    device const short* dev_p,
    uint width,
    uint x0,
    uint y0,
    const threadgroup short* tg_p,
    thread int& out_sum_d,
    uint tid
) {
    float acc = 0.0f;
    int sum_l = 0;
    for (uint i = tid; i < 1024u; i += 32u) {
        uint r = i >> 5;
        uint c = i & 31u;
        int d = int(dev_p[(y0 + r) * width + (x0 + c)]) - int(tg_p[i]);
        sum_l += d;
        acc += float(d * d);
    }
    out_sum_d = simd_sum(sum_l);
    return simd_sum(acc);
}

inline float tg_plane_sse3_dev_vs_tg_16(
    const threadgroup short* sy,
    const threadgroup short* sco,
    const threadgroup short* scg,
    device const short* py,
    device const short* pco,
    device const short* pcg,
    uint width,
    uint x0,
    uint y0,
    uint tid
) {
    float ey = 0.0f, eco = 0.0f, ecg = 0.0f;
    for (uint i = tid; i < 256u; i += 32u) {
        uint idx = (y0 + (i >> 4)) * width + (x0 + (i & 15u));
        float dy  = float(int(sy[i])  - int(py[idx]));
        float dco = float(int(sco[i]) - int(pco[idx]));
        float dcg = float(int(scg[i]) - int(pcg[idx]));
        ey  += dy  * dy;
        eco += dco * dco;
        ecg += dcg * dcg;
    }
    return simd_sum(ey) + simd_sum(eco) * W_CO + simd_sum(ecg) * W_CG;
}

// Zero-barrier 32-lane UI text/card 4x8x8 split proxy for 16x16 split probes (`TG == 32`).
// When all four 8x8 children are either flat UI background or sharp 1-pixel contrast edges
// (text, borders, icons) and at least one child is sharp UI, returns an upper bound on
// `MB16_SPLIT8` (`B8_PALETTE` / `B8_IBC` / flat `B8`) so 32x32 DCT at high Q does not ring
// across crisp UI text; returns `1e30f` on smooth gradients and natural photo textures.
inline float tg_mb16_split8_ui_proxy_32(
    const threadgroup short* sy16,
    const threadgroup short* sco16,
    const threadgroup short* scg16,
    float lambda,
    float split8_hdr_bits,
    uint tid,
    bool require_bimodal = false,
    bool multicolor_fast = false
) {
    uint sub8 = tid >> 3;
    uint row8 = tid & 7u;
    uint base = ((sub8 >> 1) * 8u + row8) * 16u + (sub8 & 1u) * 8u;
    int ymin = 32767, ymax = -32767;
    int comin = 32767, comax = -32767;
    int cgmin = 32767, cgmax = -32767;
    int mstep = 0;
    int mcstep = 0;
    uint flat_cnt = 0u;
    int prev_y = int(sy16[base]);
    int prev_co = int(sco16[base]);
    int prev_cg = int(scg16[base]);
    for (uint x = 0u; x < 8u; ++x) {
        int yv = int(sy16[base + x]);
        int cov = int(sco16[base + x]);
        int cgv = int(scg16[base + x]);
        ymin = min(ymin, yv); ymax = max(ymax, yv);
        comin = min(comin, cov); comax = max(comax, cov);
        cgmin = min(cgmin, cgv); cgmax = max(cgmax, cgv);
        if (x > 0u) {
            int dh = abs(yv - prev_y);
            mstep = max(mstep, dh);
            if (multicolor_fast) {
                int dch = max(abs(cov - prev_co), abs(cgv - prev_cg));
                mcstep = max(mcstep, dch);
                if (require_bimodal && dh <= 3 && dch <= 5) flat_cnt += 1u;
            } else if (require_bimodal && dh <= 2) {
                flat_cnt += 1u;
            }
        }
        if (row8 > 0u) {
            int dv = abs(yv - int(sy16[base - 16u + x]));
            mstep = max(mstep, dv);
            if (multicolor_fast) {
                int dcv = max(abs(cov - int(sco16[base - 16u + x])), abs(cgv - int(scg16[base - 16u + x])));
                mcstep = max(mcstep, dcv);
                if (require_bimodal && dv <= 3 && dcv <= 5) flat_cnt += 1u;
            } else if (require_bimodal && dv <= 2) {
                flat_cnt += 1u;
            }
        }
        prev_y = yv;
        prev_co = cov;
        prev_cg = cgv;
    }
    for (ushort off = 1u; off <= 4u; off <<= 1) {
        ymin = min(ymin, simd_shuffle_xor(ymin, off));
        ymax = max(ymax, simd_shuffle_xor(ymax, off));
        comin = min(comin, simd_shuffle_xor(comin, off));
        comax = max(comax, simd_shuffle_xor(comax, off));
        cgmin = min(cgmin, simd_shuffle_xor(cgmin, off));
        cgmax = max(cgmax, simd_shuffle_xor(cgmax, off));
        mstep = max(mstep, simd_shuffle_xor(mstep, off));
        if (multicolor_fast) {
            mcstep = max(mcstep, simd_shuffle_xor(mcstep, off));
        }
        if (require_bimodal) {
            flat_cnt += simd_shuffle_xor(flat_cnt, off);
        }
    }
    int ry = ymax - ymin;
    int rc = max(comax - comin, cgmax - cgmin);
    if (!multicolor_fast) {
        bool is_flat = (ry <= 4 && rc <= 6);
        bool is_sharp = (ry >= 36 && mstep * 2 >= ry) && (!require_bimodal || flat_cnt >= 28u);
        uint ok_flag = (is_flat || is_sharp) ? 1u : 0u;
        uint sharp_flag = is_sharp ? 1u : 0u;
        if (simd_and(ok_flag) == 0u || simd_or(sharp_flag) == 0u) {
            return 1e30f;
        }
        float child_c = is_flat
            ? (float(ry * ry * 4) + lambda * 6.0f)
            : (lambda * 28.0f);
        return lambda * split8_hdr_bits + simd_sum(child_c) * 0.125f;
    }
    bool is_flat = (ry <= 8 && rc <= 12 && mstep <= 3 && mcstep <= 5);
    bool luma_sharp = (ry >= 20 && (mstep * 2 >= ry || mstep >= 28));
    bool chroma_sharp = (rc >= 28 && (mcstep * 2 >= rc || mcstep >= 32));
    bool is_sharp = (luma_sharp || chroma_sharp) && (!require_bimodal || flat_cnt >= 32u);
    uint ok_flag = (is_flat || is_sharp) ? 1u : 0u;
    uint sharp_flag = is_sharp ? 1u : 0u;
    if (simd_sum(ok_flag) < 24u || simd_or(sharp_flag) == 0u) {
        return 1e30f;
    }
    float child_c = is_flat
        ? (float(ry * ry * 3 + rc * rc) + lambda * 6.0f)
        : (is_sharp
            ? (lambda * 28.0f)
            : (float(ry * ry + (rc * rc >> 1)) * 1.5f + lambda * 42.0f));
    return lambda * split8_hdr_bits + simd_sum(child_c) * 0.125f;
}

// Zero-barrier, zero-TG-SRAM 32-lane smoothness check over a 16x16 block in `tg_sy/sco/scg`.
// Covers all 240 horizontal and 240 vertical 1-px neighbor pairs (including the 8x8 split
// midlines `x = 7->8` and `y = 7->8`) with one load per pixel and no early loop exit.
inline bool tg_is_smooth_16_32(
    const threadgroup short* sy16,
    const threadgroup short* sco16,
    const threadgroup short* scg16,
    uint tid
) {
    uint col = tid & 15u;
    uint r_base = (tid >> 4) * 8u;
    int max_step_y = 0;
    int max_step_c = 0;
    uint grad_y2 = 0u;
    uint grad_c2 = 0u;
    int first_y = 0, first_co = 0, first_cg = 0;
    int prev_y = 0, prev_co = 0, prev_cg = 0;
    #pragma clang loop unroll(disable)
    for (uint k = 0u; k < 8u; ++k) {
        uint idx = ((r_base + k) << 4) | col;
        int yv = int(sy16[idx]);
        int cov = int(sco16[idx]);
        int cgv = int(scg16[idx]);
        if (k == 0u) {
            first_y = yv;
            first_co = cov;
            first_cg = cgv;
        } else {
            int dy = abs(yv - prev_y);
            int dco = abs(cov - prev_co);
            int dcg = abs(cgv - prev_cg);
            max_step_y = max(max_step_y, dy);
            max_step_c = max(max_step_c, max(dco, dcg));
            grad_y2 += uint(dy * dy);
            grad_c2 += uint(dco * dco + dcg * dcg);
        }
        int ny = simd_shuffle_down(yv, 1u);
        int nco = simd_shuffle_down(cov, 1u);
        int ncg = simd_shuffle_down(cgv, 1u);
        if (col < 15u) {
            int dx = abs(ny - yv);
            int dxco = abs(nco - cov);
            int dxcg = abs(ncg - cgv);
            max_step_y = max(max_step_y, dx);
            max_step_c = max(max_step_c, max(dxco, dxcg));
            grad_y2 += uint(dx * dx);
            grad_c2 += uint(dxco * dxco + dxcg * dxcg);
        }
        prev_y = yv;
        prev_co = cov;
        prev_cg = cgv;
    }
    int row8_y = simd_shuffle_down(first_y, 16u);
    int row8_co = simd_shuffle_down(first_co, 16u);
    int row8_cg = simd_shuffle_down(first_cg, 16u);
    if (tid < 16u) {
        int dy = abs(row8_y - prev_y);
        int dco = abs(row8_co - prev_co);
        int dcg = abs(row8_cg - prev_cg);
        max_step_y = max(max_step_y, dy);
        max_step_c = max(max_step_c, max(dco, dcg));
        grad_y2 += uint(dy * dy);
        grad_c2 += uint(dco * dco + dcg * dcg);
    }
    int msy = simd_max(max_step_y);
    int msc = simd_max(max_step_c);
    uint gy2 = simd_sum(grad_y2);
    uint gc2 = simd_sum(grad_c2);
    return (msy <= 16) && (msc <= 24) && (gy2 <= 4096u) && (gc2 <= 12288u);
}

// Zero-barrier 32-lane check for sharp 1-px UI text/borders on a flat background inside a 32x32 SB.
// Prevents `uniform_pan` / `uniform_key` from short-circuiting the `4x16x16` split probe on text cards
// while preserving the full `0.56 * q_px^2 * 1024` non-split ceiling on natural photos and smooth ramps.
inline bool tg_is_bimodal_ui_32(
    const threadgroup short* sy32,
    uint tid,
    thread bool* out_dense_ui = nullptr
) {
    uint flat_cnt = 0u;
    uint flat2_cnt = 0u;
    int max_step = 0;
    for (uint r = 0u; r < 32u; ++r) {
        int cur = int(sy32[(r << 5) | tid]);
        int right = simd_shuffle_down(cur, 1u);
        if (tid < 31u) {
            int ad = abs(cur - right);
            if (ad <= 1) flat_cnt += 1u;
            if (ad <= 2) flat2_cnt += 1u;
            max_step = max(max_step, ad);
        }
    }
    int ms = simd_max(max_step);
    if (out_dense_ui != nullptr) {
        *out_dense_ui = (simd_sum(flat2_cnt) >= 248u) && (ms >= 32);
    }
    return (simd_sum(flat_cnt) >= 440u) && (ms >= 32);
}

template <bool IS_INTRA, uint TG>
inline ResidResult tg_encode_resid_32_write_pred_rdoq_mt(
    device const short* cur_ycc,
    device short* recon_dpb,
    device const short* coarse_y,
    device const short* coarse_co,
    device const short* coarse_cg,
    uint x0,
    uint y0,
    uint intra_mode_or_ridx,
    int vx,
    int vy,
    bool y_src_preloaded,
    bool check_no_resid,
    float max_resid_sse,
    float mode_hdr_bits,
    float split_ceiling,
    float poor_sse_thresh,
    constant EncodeUniforms& u,
    constant CostLut& lut,
    device atomic_uint* counters,
    device short* coeff_pool,
    threadgroup short* tg_a,      // [1024] (2048 B: tg_mag[1024] in [0..511], tg_red[24] in [512..559] after fwd DCT!)
    threadgroup short* tg_b,      // [1024] (2048 B: tg_co_q in [0..255], tg_cg_q in [256..511], tg_red[24] in [512..559]!)
    threadgroup int*   tg_raw,    // [1024] (4096 B: qpel short[1248]=2496 B, in-place DCT, sm_co/cg at +640/+768!)
    thread float& out_sse_nr,
    thread bool& out_skip_resid,
    thread bool& out_dc_drift,
    thread float out_q_sse_y[4],
    uint tid,
    bool bimodal_ui = false,
    bool allow_homog_fastest = false
) {
    ResidResult rr;
    rr.tx_y = uchar(TX_DCT_DCT);
    rr.split_4x4 = 0u;
    rr.chroma_mode = uchar(CHROMA_ZERO);
    rr._pad = 0u;
    rr.off_y[0] = -1; rr.off_y[1] = -1; rr.off_y[2] = -1; rr.off_y[3] = -1;
    rr.off_co = -1;
    rr.off_cg = -1;
    rr.sse = 0.0f;
    rr.bits = 0.0f;
    out_sse_nr = 0.0f;
    out_skip_resid = false;
    out_dc_drift = false;
    out_q_sse_y[0] = 0.0f; out_q_sse_y[1] = 0.0f; out_q_sse_y[2] = 0.0f; out_q_sse_y[3] = 0.0f;

    constexpr uint tx_ctx = IS_INTRA ? CTX_TX_INTRA : CTX_TX_INTER;
    bool en_adapt_c = (u.enable_flags & EF_ADAPTIVE_CHROMA) != 0u;

    // 1. Luma: exact 8-tap MC or coarse pred -> exact Parseval RDOQ (defer `recon_dpb` write past early-outs!)
    if (!y_src_preloaded) {
        tg_read_block_plane<TG>(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 32u, tg_a, tid);
    }
    if (IS_INTRA) {
        tg_predict_coarse_block<TG>(coarse_y, u.bw, u.bh, 0u, x0, y0, 32u, intra_mode_or_ridx, tg_b, tid);
    } else {
        device const short* ry = recon_plane_ro(recon_dpb, u.slot_recon_idx[intra_mode_or_ridx], 0u, u);
        tg_mc_block_qpel<TG>(ry, u.width, u.height, x0, y0, 32u, vx, vy, 0u, tg_b, tg_raw, tid);
    }

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    int sum_d_l = 0;
    for (uint i = tid; i < 1024u; i += TG) {
        int d = int(tg_a[i]) - int(tg_b[i]);
        tg_a[i] = short(d);
        sum_d_l += d;
        float d2 = float(d * d);
        uint q = ((i >> 9) << 1) | ((i >> 4) & 1u);
        if (q == 0u) q0 += d2;
        else if (q == 1u) q1 += d2;
        else if (q == 2u) q2 += d2;
        else q3 += d2;
    }
    tg_reduce_sum4_f32<TG>(q0, q1, q2, q3, out_q_sse_y[0], out_q_sse_y[1], out_q_sse_y[2], out_q_sse_y[3], (threadgroup uint*)tg_raw, tid);
    int sum_d = simd_sum(sum_d_l);
    float sse_y_nr = out_q_sse_y[0] + out_q_sse_y[1] + out_q_sse_y[2] + out_q_sse_y[3];
    float ac_sse_y = sse_y_nr - float(sum_d) * float(sum_d) * (1.0f / 1024.0f);
    if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
    if (allow_homog_fastest && sse_y_nr <= poor_sse_thresh) {
        float min_q_e = min(min(out_q_sse_y[0], out_q_sse_y[1]), min(out_q_sse_y[2], out_q_sse_y[3]));
        float max_q_e = max(max(out_q_sse_y[0], out_q_sse_y[1]), max(out_q_sse_y[2], out_q_sse_y[3]));
        if (max_q_e <= min_q_e * 2.8f + u.lambda * 64.0f) {
            split_ceiling = 1e30f;
        }
    }

    float ac_qpx2 = u.q_px * u.q_px;
    if (check_no_resid
        && (sse_y_nr >= max_resid_sse
            || (sse_y_nr > poor_sse_thresh && ac_sse_y > 1.8f * ac_qpx2 * 1024.0f + 16000.0f))) {
        out_sse_nr = sse_y_nr;
        out_skip_resid = true;
        rr.sse = 1e30f;
        return rr;
    }
    tg_write_block_plane<TG>(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 32u, tg_b, tid);
    if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_cbits = sym_cost(lut, CTX_CBP_Y, 0u);
    float y_sse = sse_y_nr;
    bool nz_y = false;
    threadgroup uint* red_a = (threadgroup uint*)(tg_a + 512);
    bool compact_sync_intra = IS_INTRA && ((u.enable_flags & EF_COMPACT_SYNC) != 0u);
    bool run_y_rdoq = compact_sync_intra
        ? (sse_y_nr > (bimodal_ui ? 0.85f : 2.2f) * u.q_px * u.q_px * 1024.0f)
        : (!check_no_resid || (sse_y_nr > u.lambda * 2.5f) || (abs(sum_d) > 128));
    bool lf_y32 = compact_sync_intra
               || (!IS_INTRA && ((u.enable_flags & EF_HIGH_CHURN_FAST) != 0u) && !bimodal_ui && (u.qstep >= 112));
    if (run_y_rdoq) {
        nz_y = tg_quantize_rdoq_cg_mt<32u, false, TG>(
            tg_a, TX_DCT_DCT, u.qstep, false, u.lambda, lut,
            tg_b, tg_raw, tg_raw, tg_a, (threadgroup uchar*)tg_a, red_a, y_cbits, y_sse, tid, lf_y32
        );
    }
    float y_bits = sym_cost(lut, tx_ctx, TX_DCT_DCT) + y_cbits;

    // Exact mathematical lower-bound early-reject after exact 64-CG Luma RDOQ:
    float min_cost32 = check_no_resid
        ? min(
            sse_y_nr + u.lambda * (mode_hdr_bits + sym_cost(lut, CTX_HAS_RESID, 0u)),
            y_sse + u.lambda * (mode_hdr_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + y_bits)
        )
        : (y_sse + u.lambda * (mode_hdr_bits + y_bits));
    if (min_cost32 >= split_ceiling && (!check_no_resid || sse_y_nr > u.lambda * 14.0f)) {
        out_sse_nr = sse_y_nr;
        if (!IS_INTRA && check_no_resid && sse_y_nr <= poor_sse_thresh) {
            #pragma clang loop unroll(disable)
            for (uint cpl = 1u; cpl <= 2u && (cpl == 1u || out_sse_nr <= poor_sse_thresh); ++cpl) {
                if (cpl == 2u && TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
                device const short* rc = recon_plane_ro(recon_dpb, u.slot_recon_idx[intra_mode_or_ridx], cpl, u);
                tg_mc_block_qpel<TG>(rc, u.width, u.height, x0, y0, 32u, vx, vy, cpl, tg_b, tg_raw, tid);
                float wc = (cpl == 1u) ? W_CO : W_CG;
                out_sse_nr += tg_plane_sse_dev_vs_tg_32(ycc_plane_ro(cur_ycc, cpl, u), u.width, x0, y0, tg_b, tid) * wc;
            }
        }
        out_skip_resid = true;
        rr.sse = 1e30f;
        return rr;
    }

    if (nz_y) {
        int off = 0;
        if (tid == 0u) off = bump_alloc_coeffs(counters, 1024u, u);
        off = tg_broadcast_i32<TG>(off, red_a, tid);
        rr.off_y[0] = off;
        if (off >= 0) {
            for (uint i = tid; i < 1024u; i += TG) coeff_pool[uint(off) + i] = tg_b[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // tg_sm_co (bytes 2560..3071) & tg_sm_cg (bytes 3072..3583) live strictly above 32x32 short qpel scratch (bytes 0..2495)
    // AND strictly above 16x16 RDOQ tg_raw[0..255] (bytes 0..1023) + tg_mag16 (bytes 1024..1279)!
    threadgroup short* tg_sm_co = (threadgroup short*)(tg_raw + 640);
    threadgroup short* tg_sm_cg = (threadgroup short*)(tg_raw + 768);
    float var_co = 0.0f;
    bool smooth_dct = (y_bits <= 48.0f) && (y_sse <= u.lambda * 12.0f);
    float c_lam = smooth_dct ? (u.lambda * 0.45f) : u.lambda;
    float c_gate = smooth_dct ? (c_lam * 1.5f) : (u.lambda * 2.5f);
    float c_plane_gate = smooth_dct ? (c_lam * 0.4f) : (u.lambda * 0.5f);

    // 2 & 3. Chroma Co & Cg: single lexical exact pred/MC loop -> write pred to recon_dpb[cur_recon]
    float sse_cz[2] = { 0.0f, 0.0f };
    int sum_dc[2] = { 0, 0 };
    #pragma clang loop unroll(disable)
    for (uint cpl = 0u; cpl < 2u; ++cpl) {
        uint pl = cpl + 1u;
        float wc = (cpl == 0u) ? W_CO : W_CG;
        tg_read_block_plane<TG>(ycc_plane_ro(cur_ycc, pl, u), u.width, u.height, x0, y0, 32u, tg_a, tid);
        if (IS_INTRA) {
            device const short* cp = (cpl == 0u) ? coarse_co : coarse_cg;
            tg_predict_coarse_block<TG>(cp, u.bw, u.bh, pl, x0, y0, 32u, intra_mode_or_ridx, tg_b, tid);
        } else {
            device const short* rp = recon_plane_ro(recon_dpb, u.slot_recon_idx[intra_mode_or_ridx], pl, u);
            tg_mc_block_qpel<TG>(rp, u.width, u.height, x0, y0, 32u, vx, vy, pl, tg_b, tg_raw, tid);
        }
        tg_write_block_plane<TG>(recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u), u.width, u.height, x0, y0, 32u, tg_b, tid);
        float z_acc = 0.0f;
        int sum_dc_l = 0;
        for (uint i = tid; i < 1024u; i += TG) {
            int d = int(tg_a[i]) - int(tg_b[i]);
            tg_a[i] = short(d);
            sum_dc_l += d;
            z_acc += float(d * d);
        }
        if (TG > 32u) threadgroup_barrier(mem_flags::mem_threadgroup);
        sse_cz[cpl] = tg_reduce_sum_f32<TG>(z_acc, (threadgroup uint*)tg_b, tid) * wc;
        sum_dc[cpl] = simd_sum(sum_dc_l);
        if (TG == 32u) threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cpl == 0u && !compact_sync_intra && en_adapt_c && sse_cz[0] > c_plane_gate) {
            var_co = tg_downsample_2x_with_var_mt<TG>(tg_a, 32u, tg_sm_co, (threadgroup uint*)tg_b, tid);
        }
    }
    float sse_co_zero = sse_cz[0];
    float sse_cg_zero = sse_cz[1];
    float sse_c_zero = sse_co_zero + sse_cg_zero;
    out_sse_nr = sse_y_nr + sse_c_zero;
    bool dc_drift_32 = (abs(sum_d) > 128) || (abs(sum_dc[0]) > 192) || (abs(sum_dc[1]) > 192);
    out_dc_drift = dc_drift_32;
    if (check_no_resid && ((!dc_drift_32 && !nz_y && out_sse_nr <= u.lambda * 4.0f) || out_sse_nr >= max_resid_sse)) {
        out_skip_resid = true;
        if (out_sse_nr >= max_resid_sse) {
            rr.sse = 1e30f;
        }
        return rr;
    }
    float min_cost32_c0 = check_no_resid
        ? min(
            out_sse_nr + u.lambda * (mode_hdr_bits + sym_cost(lut, CTX_HAS_RESID, 0u)),
            y_sse + u.lambda * (mode_hdr_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + y_bits)
        )
        : (y_sse + u.lambda * (mode_hdr_bits + y_bits));
    if (min_cost32_c0 >= split_ceiling && (!check_no_resid || out_sse_nr > u.lambda * 14.0f)) {
        out_skip_resid = true;
        rr.sse = 1e30f;
        return rr;
    }

    float bits_c_zero = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_ZERO);
    uint best_cm = CHROMA_ZERO;
    float best_c_sse = sse_c_zero;
    float best_c_bits = bits_c_zero;
    float best_c_cost = sse_c_zero + c_lam * bits_c_zero;

    if (!compact_sync_intra && sse_c_zero > c_gate) {
        if (en_adapt_c) {
            bool lf_c = ((u.enable_flags & EF_CHROMA_LF_ONLY) != 0u)
                     || (!IS_INTRA && ((u.enable_flags & EF_HIGH_CHURN_FAST) != 0u) && (u.qstep >= 83));
            int q420 = chroma_qstep_420_for(u.chroma_qstep);
            threadgroup short* tg_co_q  = tg_b;
            threadgroup short* tg_cg_q  = tg_b + 256;
            threadgroup uint*  red_b    = (threadgroup uint*)(tg_b + 512);
            threadgroup uchar* tg_mag16 = (threadgroup uchar*)(tg_raw + 256);

            bool nz_420[2] = { false, false };
            float b_420[2] = { sym_cost(lut, CTX_CBP_C, 0u), sym_cost(lut, CTX_CBP_C, 0u) };
            float sse_420[2] = { sse_co_zero, sse_cg_zero };
            #pragma clang loop unroll(disable)
            for (uint cpl = 0u; cpl < 2u; ++cpl) {
                float sse_z = (cpl == 0u) ? sse_co_zero : sse_cg_zero;
                if (sse_z > c_plane_gate) {
                    threadgroup short* sm_p = (cpl == 0u) ? tg_sm_co : tg_sm_cg;
                    threadgroup short* q_p = (cpl == 0u) ? tg_co_q : tg_cg_q;
                    float wc = (cpl == 0u) ? W_CO : W_CG;
                    float var_c = (cpl == 0u) ? var_co : tg_downsample_2x_with_var_mt<TG>(tg_a, 32u, tg_sm_cg, red_b, tid);
                    float d_c = 0.0f;
                    nz_420[cpl] = tg_quantize_rdoq_cg_mt<16u, false, TG>(
                        sm_p, TX_DCT_DCT, q420, true, c_lam / (wc * 4.0f), lut,
                        q_p, tg_raw, tg_raw, sm_p, tg_mag16, red_b, b_420[cpl], d_c, tid, lf_c
                    );
                    if (nz_420[cpl]) sse_420[cpl] = (var_c * 0.88f + 4.0f * d_c) * wc;
                }
            }
            if (nz_420[0] || nz_420[1]) {
                float sse = sse_420[0] + sse_420[1];
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_SUB420) + b_420[0] + b_420[1];
                float cost = sse + c_lam * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_SUB420;
                    if (nz_420[0]) {
                        int off = 0;
                        if (tid == 0u) off = bump_alloc_coeffs(counters, 256u, u);
                        off = tg_broadcast_i32<TG>(off, red_b, tid);
                        rr.off_co = off;
                        if (off >= 0) {
                            for (uint i = tid; i < 256u; i += TG) coeff_pool[uint(off) + i] = tg_co_q[i];
                        }
                    }
                    if (nz_420[1]) {
                        int off = 0;
                        if (tid == 0u) off = bump_alloc_coeffs(counters, 256u, u);
                        off = tg_broadcast_i32<TG>(off, red_b, tid);
                        rr.off_cg = off;
                        if (off >= 0) {
                            for (uint i = tid; i < 256u; i += TG) coeff_pool[uint(off) + i] = tg_cg_q[i];
                        }
                    }
                }
            }
        } else {
            bool nz_444[2] = { false, false };
            float b_444[2] = { sym_cost(lut, CTX_CBP_C, 0u), sym_cost(lut, CTX_CBP_C, 0u) };
            float sse_444[2] = { sse_co_zero, sse_cg_zero };
            int off_444[2] = { -1, -1 };
            #pragma clang loop unroll(disable)
            for (uint cpl = 0u; cpl < 2u; ++cpl) {
                uint pl = cpl + 1u;
                float wc = (cpl == 0u) ? W_CO : W_CG;
                if (sse_cz[cpl] > c_plane_gate) {
                    device const short* src_p = ycc_plane_ro(cur_ycc, pl, u);
                    device const short* pred_p = recon_plane_ro(recon_dpb, u.cur_recon_idx, pl, u);
                    for (uint i = tid; i < 1024u; i += TG) {
                        uint idx = (y0 + (i >> 5)) * u.width + (x0 + (i & 31u));
                        tg_a[i] = short(int(src_p[idx]) - int(pred_p[idx]));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float d_c = 0.0f;
                    nz_444[cpl] = tg_quantize_rdoq_cg_mt<32u, false, TG>(
                        tg_a, TX_DCT_DCT, u.chroma_qstep, true, c_lam / wc, lut,
                        tg_b, tg_raw, tg_raw, tg_a, (threadgroup uchar*)tg_a, red_a, b_444[cpl], d_c, tid
                    );
                    sse_444[cpl] = d_c * wc;
                    if (nz_444[cpl]) {
                        int off = 0;
                        if (tid == 0u) off = bump_alloc_coeffs(counters, 1024u, u);
                        off = tg_broadcast_i32<TG>(off, red_a, tid);
                        off_444[cpl] = off;
                        if (off >= 0) {
                            for (uint i = tid; i < 1024u; i += TG) coeff_pool[uint(off) + i] = tg_b[i];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }
            if (nz_444[0] || nz_444[1]) {
                float sse = sse_444[0] + sse_444[1];
                float bits = sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444) + b_444[0] + b_444[1];
                float cost = sse + c_lam * bits;
                if (cost < best_c_cost) {
                    best_c_cost = cost;
                    best_c_sse = sse;
                    best_c_bits = bits;
                    best_cm = CHROMA_FULL444;
                    rr.off_co = off_444[0];
                    rr.off_cg = off_444[1];
                }
            }
        }
    }

    rr.chroma_mode = uchar(best_cm);
    rr.sse = y_sse + best_c_sse;
    rr.bits = y_bits + best_c_bits;
    return rr;
}

// Reconstruct nonzero 32x32 residual planes from `coeff_pool` and add onto `pred` ALREADY written
// in `recon_dpb[cur_recon]` (ZERO 2nd MC, ZERO coarse pred, ZERO writes on zero planes; 100% bit-exact!).
template <uint TG>
inline void tg_reconstruct_32_add_from_pool_mt(
    device short* recon_dpb,
    device const short* coeff_pool,
    uint x0,
    uint y0,
    ResidResult rr,
    constant EncodeUniforms& u,
    threadgroup short* tg_a,      // [1024]
    threadgroup short* tg_b,      // [1024]
    threadgroup int*   tg_raw,    // [1024]
    uint tid
) {
    int q420 = chroma_qstep_420_for(u.chroma_qstep);
    #pragma clang loop unroll(disable)
    for (uint pl = 0u; pl < 3u && (pl == 0u || rr.chroma_mode != uchar(CHROMA_ZERO)); ++pl) {
        int off = (pl == 0u) ? rr.off_y[0] : ((pl == 1u) ? rr.off_co : rr.off_cg);
        if (off < 0) continue;
        device short* dst_p = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
        if (pl > 0u && rr.chroma_mode == uchar(CHROMA_SUB420)) {
            tg_dequant_and_inv_tx_2d_mt<16u, TG>(coeff_pool + off, TX_DCT_DCT, q420, tg_b, tg_raw, tg_raw, (threadgroup uint*)tg_a, tid);
            tg_upsample_2x_bilinear<TG>(tg_b, 16u, tg_a, tg_raw, tid);
        } else {
            int q_p = (pl == 0u) ? u.qstep : u.chroma_qstep;
            tg_dequant_and_inv_tx_2d_mt<32u, TG>(coeff_pool + off, TX_DCT_DCT, q_p, tg_a, tg_raw, tg_raw, (threadgroup uint*)tg_b, tid);
        }
        tg_add_clamp_block_plane<TG>(dst_p, u.width, u.height, x0, y0, 32u, tg_a, (pl == 0u) ? 0 : -255, 255, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================================
// PASS 0 (CB 1): Ingest BGRA8 / YCoCg-R + SB32 Exact Diff & Solid Prescreen + Global MVs
// ============================================================================================

static inline float bgr_luma(uint bgr) {
    return float(rgb_to_ycocg(uchar((bgr >> 16) & 0xFFu), uchar((bgr >> 8) & 0xFFu), uchar(bgr & 0xFFu)).x);
}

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
    device uint* wl_golden [[buffer(9)]],
    device atomic_uint* indirect [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (u.is_key != 0u && tgid == 0u && tid == 0u) {
        atomic_store_explicit(&counters[CNT_HAS_COARSE], 1u, memory_order_relaxed);
    }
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
    device const uchar* bgra_bytes = (device const uchar*)bgra_in;

    bool check_prev0 = (u.is_key == 0u);
    bool check_gold = (u.is_key == 0u) && (u.has_golden != 0u) && ((u.enable_flags & EF_GOLDEN) != 0u);
    bool skip_unchanged = (u.enable_flags & EF_SKIP_UNCHANGED_BGR) != 0u;

    threadgroup uint tg_flags[8];
    threadgroup int tg_sums[72];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    bool vec4_ok = (max_c == 32u) && ((u.width & 3u) == 0u) && ((u.src_row_bytes & 15u) == 0u);

    if (check_prev0) {
        // Fast vectorized Pass 1: check prev0_bgr ONLY and register-cache bgr_c0/bgr_c1 (<= 2 iters/thread!)
        // so Pass 2 skips the 2nd 59 MB bgra_in DRAM read completely!
        uint diff_prev0 = 0u;
        uint4 bgr_c0 = uint4(0u), bgr_c1 = uint4(0u);
        uint idx4_0 = 0u, idx4_1 = 0u;
        uint total4 = max_r * 8u;
        bool has0 = vec4_ok && (tid < total4);
        bool has1 = vec4_ok && (tid + 128u < total4);
        if (vec4_ok) {
            device const uint4* bgra4 = (device const uint4*)bgra_in;
            device const uint4* prev4 = (device const uint4*)prev0_bgr;
            device uint4* dst4 = (device uint4*)dst_bgr;
            uint w4 = u.width >> 2;
            uint src_w4 = u.src_row_bytes >> 4;
            uint x4 = x0 >> 2;
            const uint4 mask4 = uint4(0x00FFFFFFu);
            if (has0) {
                uint r0 = y0 + (tid >> 3);
                uint c0_4 = x4 + (tid & 7u);
                idx4_0 = r0 * w4 + c0_4;
                bgr_c0 = bgra4[r0 * src_w4 + c0_4] & mask4;
                if (!skip_unchanged) dst4[idx4_0] = bgr_c0;
                if (any(bgr_c0 != prev4[idx4_0])) diff_prev0 = 1u;
            }
            if (has1) {
                uint i1 = tid + 128u;
                uint r1 = y0 + (i1 >> 3);
                uint c1_4 = x4 + (i1 & 7u);
                idx4_1 = r1 * w4 + c1_4;
                bgr_c1 = bgra4[r1 * src_w4 + c1_4] & mask4;
                if (!skip_unchanged) dst4[idx4_1] = bgr_c1;
                if (any(bgr_c1 != prev4[idx4_1])) diff_prev0 = 1u;
            }
        } else {
            for (uint i = tid; i < total; i += 128u) {
                uint r = i / max_c;
                uint c = i % max_c;
                uint idx = (y0 + r) * u.width + (x0 + c);
                uint bgr = load_bgra_rgb24(bgra_bytes, u.src_row_bytes, x0 + c, y0 + r);
                if (!skip_unchanged) dst_bgr[idx] = bgr;
                if (bgr != prev0_bgr[idx]) diff_prev0 = 1u;
            }
        }
        uint s_d0 = simd_any(diff_prev0 != 0u) ? 1u : 0u;
        if (lane == 0u) tg_flags[sg] = s_d0;
        // 1-uint4 golden early-reject BEFORE existing barrier (skips >99.5% of 59 MB gold_bgr reads + 2nd barrier!)
        if (tid == 0u) {
            uint g_diff0 = 0u;
            if (check_gold && vec4_ok && has0) {
                device const uint4* gold4 = (device const uint4*)gold_bgr;
                if (any(bgr_c0 != gold4[idx4_0])) g_diff0 = 1u;
            }
            tg_flags[4] = g_diff0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tg_flags[0] | tg_flags[1] | tg_flags[2] | tg_flags[3]) == 0u) {
            // `sb32_dec` still holds the last frame's choice: a block coded then may have been left with false edges.
            if (u.qstep > GHOST_CHECK_QSTEP && sb32_dec[tgid].kind != SB32_SKIP_ZERO
                && sb32_dec[tgid].flags != SB32_FLAG_REPAINT) {
                device const short* rec_y = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u);
                float e = 0.0f, g = 0.0f;
                for (uint i = tid; i < total; i += 128u) {
                    uint r = i / max_c, c = i % max_c;
                    uint k = (y0 + r) * u.width + x0 + c;
                    float s0 = bgr_luma(prev0_bgr[k]), p0 = float(rec_y[k]);
                    float sx = c + 1u < max_c ? bgr_luma(prev0_bgr[k + 1u]) - s0 : 0.0f;
                    float sy = r + 1u < max_r ? bgr_luma(prev0_bgr[k + u.width]) - s0 : 0.0f;
                    g += sx * sx + sy * sy;
                    if (max(abs(sx), abs(sy)) > 3.0f) continue;
                    if (c + 1u < max_c) e += false_edge(float(rec_y[k + 1u]) - p0, sx);
                    if (r + 1u < max_r) e += false_edge(float(rec_y[k + u.width]) - p0, sy);
                }
                float s_edges = simd_sum(e), s_detail = simd_sum(g);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u) {
                    tg_flags[sg] = as_type<uint>(s_edges);
                    tg_flags[4u + sg] = as_type<uint>(s_detail);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float edges = as_type<float>(tg_flags[0]) + as_type<float>(tg_flags[1])
                            + as_type<float>(tg_flags[2]) + as_type<float>(tg_flags[3]);
                float detail = as_type<float>(tg_flags[4]) + as_type<float>(tg_flags[5])
                             + as_type<float>(tg_flags[6]) + as_type<float>(tg_flags[7]);
                if (edges > FALSE_EDGE_REPAINT && detail < 16.0f * SMOOTH_DETAIL) {
                    if (skip_unchanged) {
                        for (uint i = tid; i < total; i += 128u) {
                            uint k = (y0 + i / max_c) * u.width + x0 + i % max_c;
                            dst_bgr[k] = prev0_bgr[k];
                        }
                    }
                    if (tid == 0u) {
                        GpuSb32Dec d;
                        d.kind = SB32_UNDECIDED; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
                        d.chroma_mode = 0u; d.flags = SB32_FLAG_REPAINT; d.mv_dx_q = 0; d.mv_dy_q = 0;
                        d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0; d.solid_sse = 0.0f;
                        d.off_y = -1; d.off_co = -1; d.off_cg = -1;
                        sb32_dec[tgid] = d;
                        uint pos = atomic_fetch_add_explicit(&counters[CNT_SB_CHANGED], 1u, memory_order_relaxed);
                        wl_out[pos] = tgid;
                    }
                    return;
                }
            }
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

        // Changed vs prev0: reuse register-cached bgr_c0/bgr_c1 (ZERO 2nd bgra_in DRAM read!).
        // Only read full `gold_bgr` if the 4-pixel early probe matched (bit-exact!).
        bool full_gold_check = check_gold && (tg_flags[4] == 0u);
        if (skip_unchanged || full_gold_check) {
            uint diff_gold = 0u;
            if (vec4_ok) {
                device const uint4* gold4 = (device const uint4*)gold_bgr;
                device uint4* dst4 = (device uint4*)dst_bgr;
                if (has0) {
                    if (skip_unchanged) dst4[idx4_0] = bgr_c0;
                    if (full_gold_check && any(bgr_c0 != gold4[idx4_0])) diff_gold = 1u;
                }
                if (has1) {
                    if (skip_unchanged) dst4[idx4_1] = bgr_c1;
                    if (full_gold_check && any(bgr_c1 != gold4[idx4_1])) diff_gold = 1u;
                }
            } else {
                for (uint i = tid; i < total; i += 128u) {
                    uint r = i / max_c;
                    uint c = i % max_c;
                    uint idx = (y0 + r) * u.width + (x0 + c);
                    uint bgr = load_bgra_rgb24(bgra_bytes, u.src_row_bytes, x0 + c, y0 + r);
                    if (skip_unchanged) dst_bgr[idx] = bgr;
                    if (full_gold_check && bgr != gold_bgr[idx]) diff_gold = 1u;
                }
            }
            if (full_gold_check) {
                uint s_dg = simd_any(diff_gold != 0u) ? 1u : 0u;
                if (lane == 0u) tg_flags[4u + sg] = s_dg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if ((tg_flags[4] | tg_flags[5] | tg_flags[6] | tg_flags[7]) == 0u) {
                    if (tid == 0u) {
                        GpuSb32Dec d;
                        d.kind = SB32_SKIP_GOLDEN; d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
                        d.chroma_mode = 0u; d.flags = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
                        d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0; d.solid_sse = 0.0f;
                        d.off_y = -1; d.off_co = -1; d.off_cg = -1;
                        sb32_dec[tgid] = d;
                        uint gpos = atomic_fetch_add_explicit(&counters[CNT_SB_GOLDEN], 1u, memory_order_relaxed);
                        wl_golden[gpos] = tgid;
                    }
                    return;
                }
            }
        }
        if (tid == 0u) {
            GpuSb32Dec d;
            d.kind = SB32_UNDECIDED;
            d.param = 0u; d.has_resid = 0u; d.tx_y = 0u; d.chroma_mode = 0u;
            d.flags = 1u; d.mv_dx_q = 0; d.mv_dy_q = 0;
            d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0; d.solid_sse = 0.0f;
            d.off_y = -1; d.off_co = -1; d.off_cg = -1;
            sb32_dec[tgid] = d;
            uint pos = atomic_fetch_add_explicit(&counters[CNT_SB_CHANGED], 1u, memory_order_relaxed);
            wl_out[pos] = tgid;
        }
        return;
    } else {
        // Key frame: single vectorized pass ingest BGRA -> dst_bgr + cur_ycc + exact sum, sum-of-squares & flatness
        uint hx = max_c >> 1, hy = max_r >> 1;
        uint rx_s = max_c - hx, ry_s = max_r - hy;
        int sy = 0, sco = 0, scg = 0;
        int sy2 = 0, sco2 = 0, scg2 = 0;
        int min_y = 1000, max_y = -1000;
        int min_co = 1000, max_co = -1000;
        int min_cg = 1000, max_cg = -1000;
        int dx_y = 0, dy_y = 0, dx_co = 0, dy_co = 0, dx_cg = 0, dy_cg = 0;
        if (vec4_ok) {
            device const uint4* bgra4 = (device const uint4*)bgra_in;
            device uint4* dst4 = (device uint4*)dst_bgr;
            device short4* dy4 = (device short4*)dst_y;
            device short4* dco4 = (device short4*)dst_co;
            device short4* dcg4 = (device short4*)dst_cg;
            uint w4 = u.width >> 2;
            uint src_w4 = u.src_row_bytes >> 4;
            uint x4 = x0 >> 2;
            uint total4 = max_r * 8u;
            const uint4 mask4 = uint4(0x00FFFFFFu);
            for (uint i = tid; i < total4; i += 128u) {
                uint r_rel = i >> 3;
                uint c4_rel = i & 7u;
                uint rr = y0 + r_rel;
                uint cc4 = x4 + c4_rel;
                uint idx4 = rr * w4 + cc4;
                uint4 bgr4 = bgra4[rr * src_w4 + cc4] & mask4;
                dst4[idx4] = bgr4;
                short3 c0 = rgb_to_ycocg(uchar((bgr4.x >> 16) & 0xFFu), uchar((bgr4.x >> 8) & 0xFFu), uchar(bgr4.x & 0xFFu));
                short3 c1 = rgb_to_ycocg(uchar((bgr4.y >> 16) & 0xFFu), uchar((bgr4.y >> 8) & 0xFFu), uchar(bgr4.y & 0xFFu));
                short3 c2 = rgb_to_ycocg(uchar((bgr4.z >> 16) & 0xFFu), uchar((bgr4.z >> 8) & 0xFFu), uchar(bgr4.z & 0xFFu));
                short3 c3 = rgb_to_ycocg(uchar((bgr4.w >> 16) & 0xFFu), uchar((bgr4.w >> 8) & 0xFFu), uchar(bgr4.w & 0xFFu));
                dy4[idx4]  = short4(c0.x, c1.x, c2.x, c3.x);
                dco4[idx4] = short4(c0.y, c1.y, c2.y, c3.y);
                dcg4[idx4] = short4(c0.z, c1.z, c2.z, c3.z);
                int s4_y  = int(c0.x) + int(c1.x) + int(c2.x) + int(c3.x);
                int s4_co = int(c0.y) + int(c1.y) + int(c2.y) + int(c3.y);
                int s4_cg = int(c0.z) + int(c1.z) + int(c2.z) + int(c3.z);
                sy   += s4_y;
                sco  += s4_co;
                scg  += s4_cg;
                sy2  += int(c0.x) * int(c0.x) + int(c1.x) * int(c1.x) + int(c2.x) * int(c2.x) + int(c3.x) * int(c3.x);
                sco2 += int(c0.y) * int(c0.y) + int(c1.y) * int(c1.y) + int(c2.y) * int(c2.y) + int(c3.y) * int(c3.y);
                scg2 += int(c0.z) * int(c0.z) + int(c1.z) * int(c1.z) + int(c2.z) * int(c2.z) + int(c3.z) * int(c3.z);
                min_y  = min(min_y,  min(min(int(c0.x), int(c1.x)), min(int(c2.x), int(c3.x))));
                max_y  = max(max_y,  max(max(int(c0.x), int(c1.x)), max(int(c2.x), int(c3.x))));
                min_co = min(min_co, min(min(int(c0.y), int(c1.y)), min(int(c2.y), int(c3.y))));
                max_co = max(max_co, max(max(int(c0.y), int(c1.y)), max(int(c2.y), int(c3.y))));
                min_cg = min(min_cg, min(min(int(c0.z), int(c1.z)), min(int(c2.z), int(c3.z))));
                max_cg = max(max_cg, max(max(int(c0.z), int(c1.z)), max(int(c2.z), int(c3.z))));
                if (c4_rel < 4u) { dx_y -= s4_y; dx_co -= s4_co; dx_cg -= s4_cg; }
                else             { dx_y += s4_y; dx_co += s4_co; dx_cg += s4_cg; }
                if (r_rel < hy)       { dy_y -= s4_y; dy_co -= s4_co; dy_cg -= s4_cg; }
                else if (r_rel >= ry_s) { dy_y += s4_y; dy_co += s4_co; dy_cg += s4_cg; }
            }
        } else {
            for (uint i = tid; i < total; i += 128u) {
                uint r = i / max_c;
                uint c = i % max_c;
                uint idx = (y0 + r) * u.width + (x0 + c);
                uint bgr = load_bgra_rgb24(bgra_bytes, u.src_row_bytes, x0 + c, y0 + r);
                dst_bgr[idx] = bgr;
                short3 ycc = rgb_to_ycocg(uchar((bgr >> 16) & 0xFFu), uchar((bgr >> 8) & 0xFFu), uchar(bgr & 0xFFu));
                dst_y[idx]  = ycc.x;
                dst_co[idx] = ycc.y;
                dst_cg[idx] = ycc.z;
                int yv = int(ycc.x), cov = int(ycc.y), cgv = int(ycc.z);
                sy += yv; sco += cov; scg += cgv;
                sy2 += yv * yv; sco2 += cov * cov; scg2 += cgv * cgv;
                min_y = min(min_y, yv); max_y = max(max_y, yv);
                min_co = min(min_co, cov); max_co = max(max_co, cov);
                min_cg = min(min_cg, cgv); max_cg = max(max_cg, cgv);
                if (c < hx)       { dx_y -= yv; dx_co -= cov; dx_cg -= cgv; }
                else if (c >= rx_s) { dx_y += yv; dx_co += cov; dx_cg += cgv; }
                if (r < hy)       { dy_y -= yv; dy_co -= cov; dy_cg -= cgv; }
                else if (r >= ry_s) { dy_y += yv; dy_co += cov; dy_cg += cgv; }
            }
        }
        int s_y = simd_sum(sy), s_co = simd_sum(sco), s_cg = simd_sum(scg);
        int s_y2 = simd_sum(sy2), s_co2 = simd_sum(sco2), s_cg2 = simd_sum(scg2);
        int s_miny = simd_min(min_y), s_maxy = simd_max(max_y);
        int s_minco = simd_min(min_co), s_maxco = simd_max(max_co);
        int s_mincg = simd_min(min_cg), s_maxcg = simd_max(max_cg);
        int s_dxy = simd_sum(dx_y), s_dyy = simd_sum(dy_y);
        int s_dxco = simd_sum(dx_co), s_dyco = simd_sum(dy_co);
        int s_dxcg = simd_sum(dx_cg), s_dycg = simd_sum(dy_cg);
        if (lane == 0u) {
            tg_sums[sg]       = s_y;     tg_sums[4u + sg]  = s_co;    tg_sums[8u + sg]  = s_cg;
            tg_sums[12u + sg] = s_y2;    tg_sums[16u + sg] = s_co2;   tg_sums[20u + sg] = s_cg2;
            tg_sums[24u + sg] = s_miny;  tg_sums[28u + sg] = s_maxy;
            tg_sums[32u + sg] = s_minco; tg_sums[36u + sg] = s_maxco;
            tg_sums[40u + sg] = s_mincg; tg_sums[44u + sg] = s_maxcg;
            tg_sums[48u + sg] = s_dxy;   tg_sums[52u + sg] = s_dyy;
            tg_sums[56u + sg] = s_dxco;  tg_sums[60u + sg] = s_dyco;
            tg_sums[64u + sg] = s_dxcg;  tg_sums[68u + sg] = s_dycg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    int cnt = max(int(total), 1);
    int tsy   = tg_sums[0]  + tg_sums[1]  + tg_sums[2]  + tg_sums[3];
    int tsco  = tg_sums[4]  + tg_sums[5]  + tg_sums[6]  + tg_sums[7];
    int tscg  = tg_sums[8]  + tg_sums[9]  + tg_sums[10] + tg_sums[11];
    int tsy2  = tg_sums[12] + tg_sums[13] + tg_sums[14] + tg_sums[15];
    int tsco2 = tg_sums[16] + tg_sums[17] + tg_sums[18] + tg_sums[19];
    int tscg2 = tg_sums[20] + tg_sums[21] + tg_sums[22] + tg_sums[23];
    short my  = short(clamp((tsy + cnt / 2) / cnt, 0, 255));
    short mco = short(clamp(div_round_i32(tsco, cnt), -255, 255));
    short mcg = short(clamp(div_round_i32(tscg, cnt), -255, 255));

    // Exact integer single-pass SSE: sum(x - m)^2 = sum(x^2) - 2*m*sum(x) + cnt*m^2 (max <= 133M << 2^31)
    int ey_i  = tsy2  - 2 * int(my)  * tsy  + cnt * int(my)  * int(my);
    int eco_i = tsco2 - 2 * int(mco) * tsco + cnt * int(mco) * int(mco);
    int ecg_i = tscg2 - 2 * int(mcg) * tscg + cnt * int(mcg) * int(mcg);
    float solid_sse = float(ey_i) + float(eco_i) * W_CO + float(ecg_i) * W_CG;
    int ry  = max(max(max(tg_sums[28], tg_sums[29]), max(tg_sums[30], tg_sums[31])) - min(min(tg_sums[24], tg_sums[25]), min(tg_sums[26], tg_sums[27])), 0);
    int rco = max(max(max(tg_sums[36], tg_sums[37]), max(tg_sums[38], tg_sums[39])) - min(min(tg_sums[32], tg_sums[33]), min(tg_sums[34], tg_sums[35])), 0);
    int rcg = max(max(max(tg_sums[44], tg_sums[45]), max(tg_sums[46], tg_sums[47])) - min(min(tg_sums[40], tg_sums[41]), min(tg_sums[42], tg_sums[43])), 0);
    int tdx_y  = tg_sums[48] + tg_sums[49] + tg_sums[50] + tg_sums[51];
    int tdy_y  = tg_sums[52] + tg_sums[53] + tg_sums[54] + tg_sums[55];
    int tdx_co = tg_sums[56] + tg_sums[57] + tg_sums[58] + tg_sums[59];
    int tdy_co = tg_sums[60] + tg_sums[61] + tg_sums[62] + tg_sums[63];
    int tdx_cg = tg_sums[64] + tg_sums[65] + tg_sums[66] + tg_sums[67];
    int tdy_cg = tg_sums[68] + tg_sums[69] + tg_sums[70] + tg_sums[71];
    bool solid_ok = solid_flatness_ok(
        ry, rco, rcg, tdx_y, tdy_y, tdx_co, tdy_co, tdx_cg, tdy_cg,
        int((max_c >> 1) * max_r), int(max_c * (max_r >> 1)), true
    );

    bool lossless = (u.enable_flags & EF_LOSSLESS) != 0u;
    bool solid32_accept = lossless
        ? (ry == 0 && rco == 0 && rcg == 0)
        : (solid_ok && solid_sse <= min(u.lambda * 3.0f, 24.0f));
    if (u.is_key != 0u && solid32_accept) {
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
            bump_indirect_1(indirect, IND_SB32_INTRA);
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
    device uint* wl_golden [[buffer(9)]],
    device atomic_uint* indirect [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (u.is_key != 0u && tgid == 0u && tid == 0u) {
        atomic_store_explicit(&counters[CNT_HAS_COARSE], 1u, memory_order_relaxed);
    }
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

    uint hx = max_c >> 1, hy = max_r >> 1;
    uint rx_s = max_c - hx, ry_s = max_r - hy;
    uint diff_prev0 = 0u;
    uint diff_gold = 0u;
    int sy = 0, sco = 0, scg = 0;
    int sy2 = 0, sco2 = 0, scg2 = 0;
    int min_y = 1000, max_y = -1000;
    int min_co = 1000, max_co = -1000;
    int min_cg = 1000, max_cg = -1000;
    int dx_y = 0, dy_y = 0, dx_co = 0, dy_co = 0, dx_cg = 0, dy_cg = 0;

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
        int yi = int(yv), coi = int(cov), cgi = int(cgv);
        sy += yi; sco += coi; scg += cgi;
        sy2 += yi * yi; sco2 += coi * coi; scg2 += cgi * cgi;
        min_y = min(min_y, yi); max_y = max(max_y, yi);
        min_co = min(min_co, coi); max_co = max(max_co, coi);
        min_cg = min(min_cg, cgi); max_cg = max(max_cg, cgi);
        if (c < hx)       { dx_y -= yi; dx_co -= coi; dx_cg -= cgi; }
        else if (c >= rx_s) { dx_y += yi; dx_co += coi; dx_cg += cgi; }
        if (r < hy)       { dy_y -= yi; dy_co -= coi; dy_cg -= cgi; }
        else if (r >= ry_s) { dy_y += yi; dy_co += coi; dy_cg += cgi; }
        if (check_prev0 && key != prev0_bgr[idx]) diff_prev0 = 1u;
        if (check_gold  && key != gold_bgr[idx])  diff_gold  = 1u;
    }

    threadgroup uint tg_flags[8];
    threadgroup int tg_sums[72];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint s_d0 = simd_any(diff_prev0 != 0u) ? 1u : 0u;
    uint s_dg = simd_any(diff_gold != 0u) ? 1u : 0u;
    int s_y = simd_sum(sy), s_co = simd_sum(sco), s_cg = simd_sum(scg);
    int s_y2 = simd_sum(sy2), s_co2 = simd_sum(sco2), s_cg2 = simd_sum(scg2);
    int s_miny = simd_min(min_y), s_maxy = simd_max(max_y);
    int s_minco = simd_min(min_co), s_maxco = simd_max(max_co);
    int s_mincg = simd_min(min_cg), s_maxcg = simd_max(max_cg);
    int s_dxy = simd_sum(dx_y), s_dyy = simd_sum(dy_y);
    int s_dxco = simd_sum(dx_co), s_dyco = simd_sum(dy_co);
    int s_dxcg = simd_sum(dx_cg), s_dycg = simd_sum(dy_cg);
    if (lane == 0u) {
        tg_flags[sg] = s_d0;
        tg_flags[4u + sg] = s_dg;
        tg_sums[sg]       = s_y;     tg_sums[4u + sg]  = s_co;    tg_sums[8u + sg]  = s_cg;
        tg_sums[12u + sg] = s_y2;    tg_sums[16u + sg] = s_co2;   tg_sums[20u + sg] = s_cg2;
        tg_sums[24u + sg] = s_miny;  tg_sums[28u + sg] = s_maxy;
        tg_sums[32u + sg] = s_minco; tg_sums[36u + sg] = s_maxco;
        tg_sums[40u + sg] = s_mincg; tg_sums[44u + sg] = s_maxcg;
        tg_sums[48u + sg] = s_dxy;   tg_sums[52u + sg] = s_dyy;
        tg_sums[56u + sg] = s_dxco;  tg_sums[60u + sg] = s_dyco;
        tg_sums[64u + sg] = s_dxcg;  tg_sums[68u + sg] = s_dycg;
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
            if (!exact_prev0) {
                uint gpos = atomic_fetch_add_explicit(&counters[CNT_SB_GOLDEN], 1u, memory_order_relaxed);
                wl_golden[gpos] = tgid;
            }
        }
        return;
    }

    int cnt = max(int(total), 1);
    int tsy   = tg_sums[0]  + tg_sums[1]  + tg_sums[2]  + tg_sums[3];
    int tsco  = tg_sums[4]  + tg_sums[5]  + tg_sums[6]  + tg_sums[7];
    int tscg  = tg_sums[8]  + tg_sums[9]  + tg_sums[10] + tg_sums[11];
    int tsy2  = tg_sums[12] + tg_sums[13] + tg_sums[14] + tg_sums[15];
    int tsco2 = tg_sums[16] + tg_sums[17] + tg_sums[18] + tg_sums[19];
    int tscg2 = tg_sums[20] + tg_sums[21] + tg_sums[22] + tg_sums[23];
    short my  = short(clamp((tsy + cnt / 2) / cnt, 0, 255));
    short mco = short(clamp(div_round_i32(tsco, cnt), -255, 255));
    short mcg = short(clamp(div_round_i32(tscg, cnt), -255, 255));

    int ey_i  = tsy2  - 2 * int(my)  * tsy  + cnt * int(my)  * int(my);
    int eco_i = tsco2 - 2 * int(mco) * tsco + cnt * int(mco) * int(mco);
    int ecg_i = tscg2 - 2 * int(mcg) * tscg + cnt * int(mcg) * int(mcg);
    float raw_solid_sse = float(ey_i) + float(eco_i) * W_CO + float(ecg_i) * W_CG;
    int ry  = max(max(max(tg_sums[28], tg_sums[29]), max(tg_sums[30], tg_sums[31])) - min(min(tg_sums[24], tg_sums[25]), min(tg_sums[26], tg_sums[27])), 0);
    int rco = max(max(max(tg_sums[36], tg_sums[37]), max(tg_sums[38], tg_sums[39])) - min(min(tg_sums[32], tg_sums[33]), min(tg_sums[34], tg_sums[35])), 0);
    int rcg = max(max(max(tg_sums[44], tg_sums[45]), max(tg_sums[46], tg_sums[47])) - min(min(tg_sums[40], tg_sums[41]), min(tg_sums[42], tg_sums[43])), 0);
    int tdx_y  = tg_sums[48] + tg_sums[49] + tg_sums[50] + tg_sums[51];
    int tdy_y  = tg_sums[52] + tg_sums[53] + tg_sums[54] + tg_sums[55];
    int tdx_co = tg_sums[56] + tg_sums[57] + tg_sums[58] + tg_sums[59];
    int tdy_co = tg_sums[60] + tg_sums[61] + tg_sums[62] + tg_sums[63];
    int tdx_cg = tg_sums[64] + tg_sums[65] + tg_sums[66] + tg_sums[67];
    int tdy_cg = tg_sums[68] + tg_sums[69] + tg_sums[70] + tg_sums[71];
    bool solid_ok = solid_flatness_ok(
        ry, rco, rcg, tdx_y, tdy_y, tdx_co, tdy_co, tdx_cg, tdy_cg,
        int((max_c >> 1) * max_r), int(max_c * (max_r >> 1)), true
    );
    bool lossless = (u.enable_flags & EF_LOSSLESS) != 0u;
    float solid_sse = (lossless ? (ry == 0 && rco == 0 && rcg == 0) : solid_ok) ? raw_solid_sse : 1e30f;

    if (u.is_key != 0u && (lossless ? (solid_sse == 0.0f) : (solid_sse <= min(u.lambda * 3.0f, 24.0f)))) {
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
            bump_indirect_1(indirect, IND_SB32_INTRA);
            atomic_fetch_add_explicit(&counters[CNT_SB_CHANGED], 1u, memory_order_relaxed);
        } else {
            uint pos = atomic_fetch_add_explicit(&counters[CNT_SB_CHANGED], 1u, memory_order_relaxed);
            wl_out[pos] = tgid;
        }
    }
}

// --- Multi-Ref Global MV Discovery (CB 1 Inter) ---

// 32-bit Apple7+ (M1+) reference hash table entry (`device atomic_uint*`):
//   bits 31..28: 4-bit folded hash tag `tag4`
//   bits 27..14: `0x3FFFu - py` (14-bit inverted Y; valid for all `height <= 16,384` since `py + 8 <= height`)
//   bits 13..0 : `0x3FFFu - px` (14-bit inverted X; valid for all `width <= 16,384` since `px + 8 <= width`)
// Because `px <= 16,376` and `py <= 16,376`, every populated entry is `>= (7u << 14) | 7u > 0u`,
// reserving `0u` strictly for empty buckets without spending a tag bit, while `atomic_fetch_max_explicit`
// resolves collisions deterministically (highest `tag4`, then top-most `py`, then left-most `px`).
inline uint ref_hash_tag4(ulong h) {
    return (uint(h >> 60) ^ uint(h >> 44) ^ uint(h >> 28)) & 0xFu;
}

inline uint pack_ref_hash_entry(uint tag4, uint px, uint py) {
    return (tag4 << 28) | ((0x3FFFu - py) << 14) | (0x3FFFu - px);
}

kernel void k_enc_clear_ref_hash(
    device uint4* ref_hash_tables [[buffer(0)]],
    constant EncodeUniforms& u [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    constexpr uint N4 = REF_HT_SIZE >> 2;
    if (gid >= N4) return;
    uint slot = u.hash_build_slot;
    ref_hash_tables[ulong(slot) * ulong(N4) + ulong(gid)] = uint4(0u);
}

kernel void k_enc_build_ref_hash(
    device const uint* src_bgr_dpb [[buffer(0)]],
    device atomic_uint* ref_hash_tables [[buffer(1)]], // 7 * REF_HT_SIZE
    constant EncodeUniforms& u [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]],
    uint flat_tid [[thread_index_in_threadgroup]]
) {
    threadgroup uint4 tile4[36][17];
    uint slot = u.hash_build_slot;
    device const uint* bgr = src_bgr_ro(src_bgr_dpb, slot, u);
    uint step = u.gmv_hash_step;

    if (step == 4u && (u.width & 3u) == 0u) {
        uint base_x4 = tgid.x * 16u;
        uint base_y = tgid.y * 32u;
        uint w4 = u.width >> 2;
        device const uint4* bgr4 = (device const uint4*)bgr;
        uint valid_r = (base_y < u.height) ? min(36u, u.height - base_y) : 0u;
        uint valid_c4 = (base_x4 < w4) ? min(17u, w4 - base_x4) : 0u;
        uint total_v4 = valid_r * 17u;
        for (uint i = flat_tid; i < total_v4; i += 128u) {
            uint r = i / 17u;
            uint c4 = i - r * 17u;
            tile4[r][c4] = (c4 < valid_c4) ? bgr4[(base_y + r) * w4 + (base_x4 + c4)] : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint px = gid.x * 4u;
        uint py = gid.y * 4u;
        if (px + 8u > u.width || py + 8u > u.height) return;

        uint r0 = ltid.y * 4u;
        uint c0 = ltid.x;
        uint4 v0 = tile4[r0][c0];
        uint4 v1 = tile4[r0][c0 + 1u];
        uint ref = v0.x;
        uint diff = (v0.y ^ ref) | (v0.z ^ ref) | (v0.w ^ ref)
                  | (v1.x ^ ref) | (v1.y ^ ref) | (v1.z ^ ref) | (v1.w ^ ref);
        ulong h = 0xcbf29ce484222325UL;
        h = (h ^ ulong(v0.x)) * 0x100000001b3UL;
        h = (h ^ ulong(v0.y)) * 0x100000001b3UL;
        h = (h ^ ulong(v0.z)) * 0x100000001b3UL;
        h = (h ^ ulong(v0.w)) * 0x100000001b3UL;
        h = (h ^ ulong(v1.x)) * 0x100000001b3UL;
        h = (h ^ ulong(v1.y)) * 0x100000001b3UL;
        h = (h ^ ulong(v1.z)) * 0x100000001b3UL;
        h = (h ^ ulong(v1.w)) * 0x100000001b3UL;
        for (uint r = 1u; r < 8u; ++r) {
            uint4 a = tile4[r0 + r][c0];
            uint4 b = tile4[r0 + r][c0 + 1u];
            diff |= (a.x ^ ref) | (a.y ^ ref) | (a.z ^ ref) | (a.w ^ ref)
                  | (b.x ^ ref) | (b.y ^ ref) | (b.z ^ ref) | (b.w ^ ref);
            h = (h ^ ulong(a.x)) * 0x100000001b3UL;
            h = (h ^ ulong(a.y)) * 0x100000001b3UL;
            h = (h ^ ulong(a.z)) * 0x100000001b3UL;
            h = (h ^ ulong(a.w)) * 0x100000001b3UL;
            h = (h ^ ulong(b.x)) * 0x100000001b3UL;
            h = (h ^ ulong(b.y)) * 0x100000001b3UL;
            h = (h ^ ulong(b.z)) * 0x100000001b3UL;
            h = (h ^ ulong(b.w)) * 0x100000001b3UL;
        }
        if (diff == 0u) return;
        uint idx = uint(h) & REF_HT_MASK;
        uint val = pack_ref_hash_entry(ref_hash_tag4(h), px, py);
        atomic_fetch_max_explicit(&ref_hash_tables[ulong(slot) * ulong(REF_HT_SIZE) + ulong(idx)], val, memory_order_relaxed);
        return;
    }

    uint px = gid.x * step;
    uint py = gid.y * step;
    if (px + 8u > u.width || py + 8u > u.height) return;
    ulong h = 0UL;
    if (!hash_patch_bgr_8x8_nonflat(bgr, u.width, px, py, h)) return;
    uint idx = uint(h) & REF_HT_MASK;
    uint val = pack_ref_hash_entry(ref_hash_tag4(h), px, py);
    atomic_fetch_max_explicit(&ref_hash_tables[ulong(slot) * ulong(REF_HT_SIZE) + ulong(idx)], val, memory_order_relaxed);
}

kernel void k_enc_prep_gmv_indirect(
    device atomic_uint* counters [[buffer(0)]],
    device uint* indirect [[buffer(1)]],
    constant EncodeUniforms& u [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid != 0u) return;
    uint changed = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed);
    uint total_sbs = u.sb_cols * u.sb_rows;
    uint gmv_min_changed = max(total_sbs / 900u, 4u);
    bool run_gmv = (changed >= gmv_min_changed);
    uint blocks_per_sb = (u.b8_vote_step == 2u) ? 4u : 16u;
    set_indirect(indirect, IND_GMV_INT, run_gmv ? ((changed * blocks_per_sb + 31u) / 32u) : 0u);
    uint qpel_cap = (u.width >= 2560u) ? 48u : 80u;
    uint qpel_n = (run_gmv && u.width >= 32u && u.height >= 32u) ? qpel_cap : 0u;
    set_indirect(indirect, IND_GMV_QPEL, qpel_n);
    bool run_hash = (run_gmv && u.width >= 16u && u.height >= 16u);
    set_indirect(indirect, IND_CLEAR_REF_HASH, run_hash ? ((REF_HT_SIZE >> 2) / 256u) : 0u);
    uint b_off = IND_BUILD_REF_HASH * 4u;
    if (run_hash) {
        uint hw = (u.width + u.gmv_hash_step - 1u) / u.gmv_hash_step;
        uint hh = (u.height + u.gmv_hash_step - 1u) / u.gmv_hash_step;
        indirect[b_off]      = (hw + 15u) / 16u;
        indirect[b_off + 1u] = (hh + 7u) / 8u;
        indirect[b_off + 2u] = 1u;
    } else {
        indirect[b_off]      = 0u;
        indirect[b_off + 1u] = 0u;
        indirect[b_off + 2u] = 0u;
    }
    indirect[b_off + 3u] = 0u;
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
    device const uint* ref_hash_tables [[buffer(1)]],
    device const uint* wl_sb32_changed [[buffer(2)]],
    device atomic_uint* vote_keys [[buffer(3)]],
    device atomic_uint* vote_counts [[buffer(4)]],
    constant EncodeUniforms& u [[buffer(5)]],
    device const uchar* bgra_in [[buffer(6)]],
    device const atomic_uint* counters [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    // Deterministic coordinate-filtered voting (independent of atomic `wl_sb32_changed` order!)
    uint changed = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed);
    uint sb_stride = (u.width >= 2560u) ? max(changed / 2048u, 1u) : max(changed / 4096u, 1u);
    uint blocks_per_sb = (u.b8_vote_step == 2u) ? 4u : 16u;
    if (gid >= changed * blocks_per_sb) return;
    uint sb_pos = gid / blocks_per_sb;
    uint sub = gid % blocks_per_sb;
    uint sb_idx = wl_sb32_changed[sb_pos];
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    if (sb_stride > 1u && ((sbx + sby) % sb_stride) != 0u) return;
    uint dx = (u.b8_vote_step == 2u) ? ((sub & 1u) << 1) : (sub & 3u);
    uint dy = (u.b8_vote_step == 2u) ? ((sub >> 1) << 1) : (sub >> 2);
    uint x = (sbx * 4u + dx) * 8u;
    uint y = (sby * 4u + dy) * 8u;
    if (x + 8u > u.width || y + 8u > u.height) return;

    bool use_bgra = (u.enable_flags & EF_FROM_BGRA) != 0u;
    device const uint* cur_bgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
    device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
    if (use_bgra ? is_flat_bgra_8x8(bgra_in, u.src_row_bytes, u.width, u.height, x, y)
                 : is_flat_bgr_8x8(cur_bgr, u.width, u.height, x, y)) return;

    // Skip unchanged 8x8 block vs prev0
    bool same0 = true;
    for (uint r = 0u; r < 8u && same0; ++r) {
        uint row = (y + r) * u.width + x;
        for (uint c = 0u; c < 8u; ++c) {
            uint cv = use_bgra ? load_bgra_rgb24(bgra_in, u.src_row_bytes, x + c, y + r) : cur_bgr[row + c];
            if (cv != prev0_bgr[row + c]) { same0 = false; break; }
        }
    }
    if (same0) return;

    uint step = u.gmv_hash_step;
    uint rem_mask = u.active_ref_mask;
    for (uint oy = 0u; oy < step && rem_mask != 0u; ++oy) {
        if (y + oy + 8u > u.height) break;
        for (uint ox = 0u; ox < step && rem_mask != 0u; ++ox) {
            if (x + ox + 8u > u.width) break;
            ulong h = use_bgra
                ? hash_patch_bgra_8x8(bgra_in, u.src_row_bytes, x + ox, y + oy)
                : hash_patch_bgr_8x8(cur_bgr, u.width, x + ox, y + oy);
            uint idx = uint(h) & REF_HT_MASK;
            uint tag4 = ref_hash_tag4(h);
            uint m = rem_mask;
            while (m != 0u) {
                uint ridx = ctz(m);
                m &= m - 1u;
                uint ref_slot = u.slot_src_idx[ridx];
                uint entry = ref_hash_tables[ulong(ref_slot) * ulong(REF_HT_SIZE) + ulong(idx)];
                if (entry != 0u && (entry >> 28) == tag4) {
                    uint usx = 0x3FFFu - (entry & 0x3FFFu);
                    uint usy = 0x3FFFu - ((entry >> 14) & 0x3FFFu);
                    if (usx + 8u <= u.width && usy + 8u <= u.height) {
                        int mvx = int(usx) - int(x + ox);
                        int mvy = int(usy) - int(y + oy);
                        bool allow_zero = (ridx > 0u);
                        if ((allow_zero || mvx != 0 || mvy != 0) && abs(mvx) <= 2048 && abs(mvy) <= 2048) {
                            // Verify exact 8x8 24-bit BGR patch equality so 1/16 `tag4` bucket collisions
                            // never prematurely clear `rem_mask` or overflow `GMV_VOTE_SIZE` non-deterministically.
                            device const uint* ref_bgr = src_bgr_ro(src_bgr_dpb, ref_slot, u);
                            bool exact = true;
                            for (uint r = 0u; r < 8u && exact; ++r) {
                                uint ref_row = (usy + r) * u.width + usx;
                                uint cur_row = (y + oy + r) * u.width + (x + ox);
                                for (uint c = 0u; c < 8u; ++c) {
                                    uint cv = use_bgra
                                        ? load_bgra_rgb24(bgra_in, u.src_row_bytes, x + ox + c, y + oy + r)
                                        : cur_bgr[cur_row + c];
                                    if (cv != ref_bgr[ref_row + c]) {
                                        exact = false;
                                        break;
                                    }
                                }
                            }
                            if (exact) {
                                uint key = 0x80000000u
                                         | ((ridx & 7u) << 26)
                                         | (uint(mvx + 2048) << 13)
                                         | uint(mvy + 2048);
                                vote_gmv_key(vote_keys, vote_counts, key);
                                rem_mask &= ~(1u << ridx);
                            }
                        }
                    }
                }
            }
        }
    }
}

// 48/80-sample 16x16 diamond + qpel global MV search against `prev0` (matches `screen.rs:299-439`)
kernel void k_enc_global_mv_vote_qpel(
    device const short* cur_ycc [[buffer(0)]],
    device const short* recon_dpb [[buffer(1)]],
    device const GpuSb32Dec* sb32_dec [[buffer(2)]],
    device atomic_uint* counters [[buffer(3)]],
    device GpuQpelVote* qpel_out [[buffer(4)]],
    constant EncodeUniforms& u [[buffer(5)]],
    device const uint* src_bgr_dpb [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint qpel_cap = (u.width >= 2560u) ? 48u : 80u;
    if (tgid >= qpel_cap) return;
    uint changed = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed);
    if (changed == 0u) {
        if (tid == 0u) qpel_out[tgid] = GpuQpelVote { 0, 0, 0u };
        return;
    }
    // Deterministically pick the `target_rank`-th undecided SB32 in raster order
    // (independent of atomic insertion order into `wl_sb32_changed`).
    uint total_sbs = u.sb_cols * u.sb_rows;
    uint target_rank = (tgid * changed) / qpel_cap;
    uint seen = 0u;
    uint sb_idx = 0xFFFFFFFFu;
    bool picked = false;
    for (uint base = 0u; base < total_sbs && !picked; base += 32u) {
        uint idx = base + tid;
        uint is_u = (idx < total_sbs && sb32_dec[idx].kind == SB32_UNDECIDED) ? 1u : 0u;
        uint sg_tot = simd_sum(is_u);
        if (seen + sg_tot > target_rank) {
            uint rank = seen + simd_prefix_exclusive_sum(is_u);
            uint match = (is_u != 0u && rank == target_rank) ? idx : 0xFFFFFFFFu;
            sb_idx = simd_min(match);
            picked = true;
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

    bool from_bgra = (u.enable_flags & EF_FROM_BGRA) != 0u;
    device const short* cy = ycc_plane_ro(cur_ycc, 0u, u);
    device const uint* cbgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
    device const short* py = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u);

    threadgroup short tg_src[256];
    uint diff0_lane = 0u;
    short mn_l = 255, mx_l = 0;
    for (uint i = tid; i < 256u; i += 32u) {
        uint r = i >> 4;
        uint c = i & 15u;
        uint idx = (y0 + r) * u.width + (x0 + c);
        short v;
        if (from_bgra) {
            uint bgr = cbgr[idx];
            v = rgb_to_ycocg(uchar((bgr >> 16) & 0xFFu), uchar((bgr >> 8) & 0xFFu), uchar(bgr & 0xFFu)).x;
        } else {
            v = cy[idx];
        }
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
        bool imp = true;
        for (uint iter = 0u; iter < 3u && imp; ++iter) {
            imp = false;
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
        }
    }

    int qx = bx * 4;
    int qy = by * 4;
    if ((u.enable_flags & EF_QPEL) != 0u && best_sad > 0u) {
        int w = int(u.width), h = int(u.height);
        const int qsteps[2] = { 2, 1 };
        #pragma clang loop unroll(disable)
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
                    int wx1 = int(fx), wx0 = 4 - wx1;
                    int wy1 = int(fy), wy0 = 4 - wy1;
                    bool in_b = (ix >= 0 && iy >= 0 && ix + 16 < w && iy + 16 < h);
                    uint sad_l = 0u;
                    if (fy == 0u) {
                        if (in_b) {
                            uint uix = uint(ix), uiy = uint(iy);
                            for (uint i = tid; i < 256u; i += 32u) {
                                uint idx = (uiy + (i >> 4)) * u.width + (uix + (i & 15u));
                                int p = (wx0 * int(py[idx]) + wx1 * int(py[idx + 1u]) + 2) >> 2;
                                sad_l += uint(abs(int(tg_src[i]) - p));
                            }
                        } else {
                            for (uint i = tid; i < 256u; i += 32u) {
                                int r = int(i >> 4), c = int(i & 15u);
                                int p = (wx0 * sample_clamped(py, w, h, ix + c, iy + r)
                                       + wx1 * sample_clamped(py, w, h, ix + c + 1, iy + r) + 2) >> 2;
                                sad_l += uint(abs(int(tg_src[i]) - p));
                            }
                        }
                    } else if (fx == 0u) {
                        if (in_b) {
                            uint uix = uint(ix), uiy = uint(iy);
                            for (uint i = tid; i < 256u; i += 32u) {
                                uint idx = (uiy + (i >> 4)) * u.width + (uix + (i & 15u));
                                int p = (wy0 * int(py[idx]) + wy1 * int(py[idx + u.width]) + 2) >> 2;
                                sad_l += uint(abs(int(tg_src[i]) - p));
                            }
                        } else {
                            for (uint i = tid; i < 256u; i += 32u) {
                                int r = int(i >> 4), c = int(i & 15u);
                                int p = (wy0 * sample_clamped(py, w, h, ix + c, iy + r)
                                       + wy1 * sample_clamped(py, w, h, ix + c, iy + r + 1) + 2) >> 2;
                                sad_l += uint(abs(int(tg_src[i]) - p));
                            }
                        }
                    } else if (in_b) {
                        uint uix = uint(ix), uiy = uint(iy);
                        for (uint i = tid; i < 256u; i += 32u) {
                            uint idx = (uiy + (i >> 4)) * u.width + (uix + (i & 15u));
                            int top = wx0 * int(py[idx]) + wx1 * int(py[idx + 1u]);
                            int bot = wx0 * int(py[idx + u.width]) + wx1 * int(py[idx + u.width + 1u]);
                            int p = (wy0 * top + wy1 * bot + 8) >> 4;
                            sad_l += uint(abs(int(tg_src[i]) - p));
                        }
                    } else {
                        for (uint i = tid; i < 256u; i += 32u) {
                            int r = int(i >> 4), c = int(i & 15u);
                            int p00 = sample_clamped(py, w, h, ix + c, iy + r);
                            int p01 = sample_clamped(py, w, h, ix + c + 1, iy + r);
                            int p10 = sample_clamped(py, w, h, ix + c, iy + r + 1);
                            int p11 = sample_clamped(py, w, h, ix + c + 1, iy + r + 1);
                            int p = (wy0 * (wx0 * p00 + wx1 * p01) + wy1 * (wx0 * p10 + wx1 * p11) + 8) >> 4;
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

// Sparse in-place recon prep (only when prev0 is exclusive to slot 0 and changed + golden <= cap):
// copies SkipGolden SBs from golden_recon and 1-px cardinal borders of SkipZero neighbors from prev0_recon
// into cur_recon so Pass 3A/3B checkerboard borders are 100% valid without an 88.5 MB frame blit!
kernel void k_enc_sparse_prep_recon(
    device short* recon_dpb [[buffer(0)]],
    device const GpuSb32Dec* sb32_dec [[buffer(1)]],
    device const uint* wl_sb32_changed [[buffer(2)]],
    device const uint* wl_sb32_golden [[buffer(3)]],
    device const atomic_uint* counters [[buffer(4)]],
    constant EncodeUniforms& u [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint sb_golden = atomic_load_explicit(&counters[CNT_SB_GOLDEN], memory_order_relaxed);
    uint sb_changed = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed);
    if (tgid >= sb_golden + sb_changed) return;

    if (tgid < sb_golden) {
        uint sb_idx = wl_sb32_golden[tgid];
        uint sby = sb_idx / u.sb_cols;
        uint sbx = sb_idx % u.sb_cols;
        tg_copy_rect_recon<128u>(recon_dpb, u.golden_recon_idx, recon_dpb, u.cur_recon_idx, sbx * 32u, sby * 32u, 32u, u, tid);
        return;
    }

    uint sb_idx = wl_sb32_changed[tgid - sb_golden];
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;
    uint max_c = (x0 < u.width)  ? min(32u, u.width - x0)  : 0u;
    uint max_r = (y0 < u.height) ? min(32u, u.height - y0) : 0u;

    // Copy 1-px cardinal edges of any adjacent SB32_SKIP_ZERO neighbor into cur_recon
    if (sby > 0u && sb32_dec[(sby - 1u) * u.sb_cols + sbx].kind == SB32_SKIP_ZERO) {
        if (tid < max_c) {
            uint idx = (y0 - 1u) * u.width + (x0 + tid);
            for (uint pl = 0u; pl < 3u; ++pl) {
                recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u)[idx] =
                    recon_plane_ro(recon_dpb, u.prev0_recon_idx, pl, u)[idx];
            }
        }
    }
    if (sby + 1u < u.sb_rows && y0 + 32u < u.height && sb32_dec[(sby + 1u) * u.sb_cols + sbx].kind == SB32_SKIP_ZERO) {
        if (tid < max_c) {
            uint idx = (y0 + 32u) * u.width + (x0 + tid);
            for (uint pl = 0u; pl < 3u; ++pl) {
                recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u)[idx] =
                    recon_plane_ro(recon_dpb, u.prev0_recon_idx, pl, u)[idx];
            }
        }
    }
    if (sbx > 0u && sb32_dec[sby * u.sb_cols + (sbx - 1u)].kind == SB32_SKIP_ZERO) {
        if (tid < max_r) {
            uint idx = (y0 + tid) * u.width + (x0 - 1u);
            for (uint pl = 0u; pl < 3u; ++pl) {
                recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u)[idx] =
                    recon_plane_ro(recon_dpb, u.prev0_recon_idx, pl, u)[idx];
            }
        }
    }
    if (sbx + 1u < u.sb_cols && x0 + 32u < u.width && sb32_dec[sby * u.sb_cols + (sbx + 1u)].kind == SB32_SKIP_ZERO) {
        if (tid < max_r) {
            uint idx = (y0 + tid) * u.width + (x0 + 32u);
            for (uint pl = 0u; pl < 3u; ++pl) {
                recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u)[idx] =
                    recon_plane_ro(recon_dpb, u.prev0_recon_idx, pl, u)[idx];
            }
        }
    }
}

// Sparse in-place recon commit (runs after Pass 3B, before Pass 4 Inter IBC):
// copies changed + SkipGolden SBs from cur_recon/cur_src -> prev0_recon/prev0_src so prev0 becomes
// the complete up-to-date frame buffer with zero full-frame copies!
kernel void k_enc_sparse_commit(
    device short* recon_dpb [[buffer(0)]],
    device uint* src_bgr_dpb [[buffer(1)]],
    device const uint* wl_sb32_changed [[buffer(2)]],
    device const uint* wl_sb32_golden [[buffer(3)]],
    device const atomic_uint* counters [[buffer(4)]],
    constant EncodeUniforms& u [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint sb_golden = atomic_load_explicit(&counters[CNT_SB_GOLDEN], memory_order_relaxed);
    uint sb_changed = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed);
    if (tgid >= sb_golden + sb_changed) return;
    uint sb_idx = (tgid < sb_golden) ? wl_sb32_golden[tgid] : wl_sb32_changed[tgid - sb_golden];
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;
    tg_copy_rect_recon<128u>(recon_dpb, u.cur_recon_idx, recon_dpb, u.prev0_recon_idx, x0, y0, 32u, u, tid);
    tg_copy_rect_bgr<128u>(src_bgr_dpb, u.cur_src_idx, src_bgr_dpb, u.prev0_src_idx, x0, y0, 32u, u, tid);
}

kernel void k_enc_sb32_prescreen_and_init(
    device uint* src_bgr_dpb [[buffer(0)]],
    device short* cur_ycc [[buffer(1)]],
    device short* recon_dpb [[buffer(2)]],
    device uchar* ready [[buffer(3)]],
    device GpuSb32Dec* sb32_dec [[buffer(4)]],
    device uint* wl_sb32_inter [[buffer(5)]],
    device uint* wl_mb16_active [[buffer(6)]],
    device atomic_uint* counters [[buffer(7)]],
    constant EncodeUniforms& u [[buffer(8)]],
    device const uint* wl_sb32_changed [[buffer(9)]],
    device const uint* wl_sb32_golden [[buffer(10)]],
    device atomic_uint* indirect [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint total_sbs = u.sb_cols * u.sb_rows;
    uint sb_idx;
    if ((u.enable_flags & EF_SPARSE_IN_PLACE) != 0u) {
        uint changed = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed);
        if (tgid >= changed) return;
        sb_idx = wl_sb32_changed[tgid];
    } else if ((u.enable_flags & EF_PRESCREEN_ACTIVE_ONLY) != 0u) {
        uint sb_golden  = atomic_load_explicit(&counters[CNT_SB_GOLDEN], memory_order_relaxed);
        uint sb_changed = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed);
        if (tgid >= sb_golden + sb_changed) return;
        sb_idx = (tgid < sb_golden) ? wl_sb32_golden[tgid] : wl_sb32_changed[tgid - sb_golden];
    } else {
        if (tgid >= total_sbs) return;
        sb_idx = tgid;
    }
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    uint bx0 = sbx * 4u;
    uint by0 = sby * 4u;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;

    GpuSb32Dec d = sb32_dec[sb_idx];
    if (d.kind == SB32_SKIP_ZERO) {
        if (u.blit_copied_prev0 == 0u) {
            tg_copy_rect_recon<32u>(recon_dpb, u.prev0_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 32u, u, tid);
        }
        if ((u.enable_flags & EF_SKIP_UNCHANGED_BGR) != 0u) {
            tg_copy_rect_bgr<32u>(src_bgr_dpb, u.prev0_src_idx, src_bgr_dpb, u.cur_src_idx, x0, y0, 32u, u, tid);
        }
        tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 1u, tid);
        return;
    }
    if (d.kind == SB32_SKIP_GOLDEN) {
        tg_copy_rect_recon<32u>(recon_dpb, u.golden_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 32u, u, tid);
        tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 1u, tid);
        return;
    }

    // Check exact integer global_mvs against `src_bgr_dpb[ridx]` with 2-row register pre-check (0 barriers, 0 cur_bgr re-reads!)
    device const uint* cur_bgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
    bool full_32 = (x0 + 32u <= u.width) && (y0 + 32u <= u.height);
    uint eff_gmvs = sb32_is_refining(d, u) ? 0u : u.num_gmvs;
    uint cur_r0  = (full_32 && eff_gmvs > 0u) ? cur_bgr[y0 * u.width + x0 + tid] : 0u;
    uint cur_r16 = (full_32 && eff_gmvs > 0u) ? cur_bgr[(y0 + 16u) * u.width + x0 + tid] : 0u;
    bool decided = false; // The loop's one exit: see "Loop exits" at the top of this file.
    for (uint gi = 0u; gi < eff_gmvs && !decided; ++gi) {
        GpuGlobalMv g = u.gmvs[gi];
        if ((int(g.gx_q) & 3) == 0 && (int(g.gy_q) & 3) == 0) {
            device const uint* rbgr = src_bgr_ro(src_bgr_dpb, u.slot_src_idx[g.ridx], u);
            int dx = int(g.gx_q) >> 2;
            int dy = int(g.gy_q) >> 2;
            int ix = int(x0) + dx;
            int iy = int(y0) + dy;
            if (full_32 && ix >= 0 && iy >= 0 && ix + 32 <= int(u.width) && iy + 32 <= int(u.height)) {
                uint uix = uint(ix), uiy = uint(iy);
                if (simd_any(cur_r0 != rbgr[uiy * u.width + uix + tid])) continue;
                if (simd_any(cur_r16 != rbgr[(uiy + 16u) * u.width + uix + tid])) continue;
            }
            if (tg_rect_exact_match_bgr_mt<32u>(cur_bgr, rbgr, u.width, u.height, x0, y0, 32u, 32u, dx, dy, nullptr, tid)) {
                uint max_r = (y0 < u.height) ? min(32u, u.height - y0) : 0u;
                uint max_c = (x0 < u.width)  ? min(32u, u.width - x0)  : 0u;
                bool vec_ok = (max_c == 32u) && ((u.width & 3u) == 0u)
                           && (ix >= 0) && (iy >= 0)
                           && (uint(ix) + 32u <= u.width) && (uint(iy) + max_r <= u.height);
                if (vec_ok) {
                    uint w4 = u.width >> 2;
                    uint x4 = x0 >> 2;
                    uint uix = uint(ix), uiy = uint(iy);
                    uint total4 = max_r * 8u;
                    bool src_aligned = ((uix & 3u) == 0u);
                    for (uint pl = 0u; pl < 3u; ++pl) {
                        device const short* sp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                        device short4* dp4 = (device short4*)recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                        if (src_aligned) {
                            device const short4* sp4 = (device const short4*)sp;
                            uint sx4 = uix >> 2;
                            for (uint i = tid; i < total4; i += 32u) {
                                uint r = i >> 3, c4 = i & 7u;
                                dp4[(y0 + r) * w4 + (x4 + c4)] = sp4[(uiy + r) * w4 + (sx4 + c4)];
                            }
                        } else {
                            for (uint i = tid; i < total4; i += 32u) {
                                uint r = i >> 3, c4 = i & 7u;
                                uint sidx = (uiy + r) * u.width + (uix + (c4 << 2));
                                dp4[(y0 + r) * w4 + (x4 + c4)] = short4(sp[sidx], sp[sidx + 1u], sp[sidx + 2u], sp[sidx + 3u]);
                            }
                        }
                    }
                } else {
                    uint total = max_r * max_c;
                    for (uint pl = 0u; pl < 3u; ++pl) {
                        device const short* sp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                        device short* dp = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                        for (uint i = tid; i < total; i += 32u) {
                            int r = int(i / max_c);
                            int c = int(i % max_c);
                            dp[(y0 + uint(r)) * u.width + (x0 + uint(c))] = short(sample_clamped(sp, int(u.width), int(u.height), ix + c, iy + r));
                        }
                    }
                }
                tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 1u, tid);
                if (tid == 0u) {
                    d.kind = SB32_GLOBAL_SKIP;
                    d.param = uchar(gi);
                    sb32_dec[sb_idx] = d;
                    atomic_fetch_add_explicit(&counters[CNT_EXACT_REF_BASE + uint(g.ridx)], 1u, memory_order_relaxed);
                }
                decided = true;
            }
        }
    }
    if (decided) return;

    bool lossless = (u.enable_flags & EF_LOSSLESS) != 0u;
    // Deferred single-SIMD `src_bgr_dpb -> cur_ycc` + exact `solid_sse` ONLY on SBs that fail exact GlobalSkip!
    if ((u.enable_flags & EF_FROM_BGRA) != 0u) {
        uint max_c = (x0 < u.width)  ? min(32u, u.width - x0)  : 0u;
        uint max_r = (y0 < u.height) ? min(32u, u.height - y0) : 0u;
        uint total = max_r * max_c;
        uint hx = max_c >> 1, hy = max_r >> 1;
        uint rx_s = max_c - hx, ry_s = max_r - hy;
        device short* dst_y  = ycc_plane_mut(cur_ycc, 0u, u);
        device short* dst_co = ycc_plane_mut(cur_ycc, 1u, u);
        device short* dst_cg = ycc_plane_mut(cur_ycc, 2u, u);
        int sy = 0, sco = 0, scg = 0;
        int sy2 = 0, sco2 = 0, scg2 = 0;
        int min_y = 1000, max_y = -1000;
        int min_co = 1000, max_co = -1000;
        int min_cg = 1000, max_cg = -1000;
        int dx_y = 0, dy_y = 0, dx_co = 0, dy_co = 0, dx_cg = 0, dy_cg = 0;
        bool vec4_ok = (max_c == 32u) && ((u.width & 3u) == 0u);
        if (vec4_ok) {
            device const uint4* bgr4_p = (device const uint4*)cur_bgr;
            device short4* dy4  = (device short4*)dst_y;
            device short4* dco4 = (device short4*)dst_co;
            device short4* dcg4 = (device short4*)dst_cg;
            uint w4 = u.width >> 2, x4 = x0 >> 2;
            uint total4 = max_r * 8u;
            for (uint i = tid; i < total4; i += 32u) {
                uint r_rel = i >> 3;
                uint c4_rel = i & 7u;
                uint idx4 = (y0 + r_rel) * w4 + (x4 + c4_rel);
                uint4 bgr4 = bgr4_p[idx4];
                short3 c0 = rgb_to_ycocg(uchar((bgr4.x >> 16) & 0xFFu), uchar((bgr4.x >> 8) & 0xFFu), uchar(bgr4.x & 0xFFu));
                short3 c1 = rgb_to_ycocg(uchar((bgr4.y >> 16) & 0xFFu), uchar((bgr4.y >> 8) & 0xFFu), uchar(bgr4.y & 0xFFu));
                short3 c2 = rgb_to_ycocg(uchar((bgr4.z >> 16) & 0xFFu), uchar((bgr4.z >> 8) & 0xFFu), uchar(bgr4.z & 0xFFu));
                short3 c3 = rgb_to_ycocg(uchar((bgr4.w >> 16) & 0xFFu), uchar((bgr4.w >> 8) & 0xFFu), uchar(bgr4.w & 0xFFu));
                dy4[idx4]  = short4(c0.x, c1.x, c2.x, c3.x);
                dco4[idx4] = short4(c0.y, c1.y, c2.y, c3.y);
                dcg4[idx4] = short4(c0.z, c1.z, c2.z, c3.z);
                int s4_y  = int(c0.x) + int(c1.x) + int(c2.x) + int(c3.x);
                int s4_co = int(c0.y) + int(c1.y) + int(c2.y) + int(c3.y);
                int s4_cg = int(c0.z) + int(c1.z) + int(c2.z) + int(c3.z);
                sy   += s4_y;
                sco  += s4_co;
                scg  += s4_cg;
                sy2  += int(c0.x) * int(c0.x) + int(c1.x) * int(c1.x) + int(c2.x) * int(c2.x) + int(c3.x) * int(c3.x);
                sco2 += int(c0.y) * int(c0.y) + int(c1.y) * int(c1.y) + int(c2.y) * int(c2.y) + int(c3.y) * int(c3.y);
                scg2 += int(c0.z) * int(c0.z) + int(c1.z) * int(c1.z) + int(c2.z) * int(c2.z) + int(c3.z) * int(c3.z);
                min_y  = min(min_y,  min(min(int(c0.x), int(c1.x)), min(int(c2.x), int(c3.x))));
                max_y  = max(max_y,  max(max(int(c0.x), int(c1.x)), max(int(c2.x), int(c3.x))));
                min_co = min(min_co, min(min(int(c0.y), int(c1.y)), min(int(c2.y), int(c3.y))));
                max_co = max(max_co, max(max(int(c0.y), int(c1.y)), max(int(c2.y), int(c3.y))));
                min_cg = min(min_cg, min(min(int(c0.z), int(c1.z)), min(int(c2.z), int(c3.z))));
                max_cg = max(max_cg, max(max(int(c0.z), int(c1.z)), max(int(c2.z), int(c3.z))));
                if (c4_rel < 4u) { dx_y -= s4_y; dx_co -= s4_co; dx_cg -= s4_cg; }
                else             { dx_y += s4_y; dx_co += s4_co; dx_cg += s4_cg; }
                if (r_rel < hy)       { dy_y -= s4_y; dy_co -= s4_co; dy_cg -= s4_cg; }
                else if (r_rel >= ry_s) { dy_y += s4_y; dy_co += s4_co; dy_cg += s4_cg; }
            }
        } else {
            for (uint i = tid; i < total; i += 32u) {
                uint r = i / max_c;
                uint c = i % max_c;
                uint idx = (y0 + r) * u.width + (x0 + c);
                uint bgr = cur_bgr[idx];
                short3 ycc = rgb_to_ycocg(uchar((bgr >> 16) & 0xFFu), uchar((bgr >> 8) & 0xFFu), uchar(bgr & 0xFFu));
                dst_y[idx]  = ycc.x;
                dst_co[idx] = ycc.y;
                dst_cg[idx] = ycc.z;
                int yv = int(ycc.x), cov = int(ycc.y), cgv = int(ycc.z);
                sy += yv; sco += cov; scg += cgv;
                sy2 += yv * yv; sco2 += cov * cov; scg2 += cgv * cgv;
                min_y = min(min_y, yv); max_y = max(max_y, yv);
                min_co = min(min_co, cov); max_co = max(max_co, cov);
                min_cg = min(min_cg, cgv); max_cg = max(max_cg, cgv);
                if (c < hx)       { dx_y -= yv; dx_co -= cov; dx_cg -= cgv; }
                else if (c >= rx_s) { dx_y += yv; dx_co += cov; dx_cg += cgv; }
                if (r < hy)       { dy_y -= yv; dy_co -= cov; dy_cg -= cgv; }
                else if (r >= ry_s) { dy_y += yv; dy_co += cov; dy_cg += cgv; }
            }
        }
        int cnt = max(int(total), 1);
        int tsy = simd_sum(sy), tsco = simd_sum(sco), tscg = simd_sum(scg);
        int tsy2 = simd_sum(sy2), tsco2 = simd_sum(sco2), tscg2 = simd_sum(scg2);
        int ry = max(simd_max(max_y) - simd_min(min_y), 0);
        int rco = max(simd_max(max_co) - simd_min(min_co), 0);
        int rcg = max(simd_max(max_cg) - simd_min(min_cg), 0);
        int tdx_y = simd_sum(dx_y), tdy_y = simd_sum(dy_y);
        int tdx_co = simd_sum(dx_co), tdy_co = simd_sum(dy_co);
        int tdx_cg = simd_sum(dx_cg), tdy_cg = simd_sum(dy_cg);
        short my  = short(clamp((tsy + cnt / 2) / cnt, 0, 255));
        short mco = short(clamp(div_round_i32(tsco, cnt), -255, 255));
        short mcg = short(clamp(div_round_i32(tscg, cnt), -255, 255));
        int ey_i  = tsy2  - 2 * int(my)  * tsy  + cnt * int(my)  * int(my);
        int eco_i = tsco2 - 2 * int(mco) * tsco + cnt * int(mco) * int(mco);
        int ecg_i = tscg2 - 2 * int(mcg) * tscg + cnt * int(mcg) * int(mcg);
        bool solid_ok = solid_flatness_ok(
            ry, rco, rcg, tdx_y, tdy_y, tdx_co, tdy_co, tdx_cg, tdy_cg,
            int(hx * max_r), int(max_c * hy), true
        );
        d.solid_y = my;
        d.solid_co = mco;
        d.solid_cg = mcg;
        d.solid_sse = (lossless ? (ry == 0 && rco == 0 && rcg == 0) : solid_ok)
            ? (float(ey_i) + float(eco_i) * W_CO + float(ecg_i) * W_CG)
            : 1e30f;
    }

    if (lossless ? (d.solid_sse == 0.0f) : (d.solid_sse <= min(u.lambda * 3.0f, 24.0f))) {
        tg_fill_solid_recon<32u>(recon_dpb, u.cur_recon_idx, x0, y0, 32u, d.solid_y, d.solid_co, d.solid_cg, u, tid);
        tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 1u, tid);
        if (tid == 0u) {
            d.kind = SB32_SOLID;
            sb32_dec[sb_idx] = d;
        }
        return;
    }

    // Undecided: clear ready[4x4], push to wl_sb32_inter (if full_32 && !lossless) else split directly to wl_mb16_active!
    tg_mark_ready_rect(ready, bx0, by0, 4u, u.bw, u.bh, 0u, tid);
    if (tid == 0u) {
        if (full_32 && !lossless) {
            uint pos = atomic_fetch_add_explicit(&counters[CNT_WL_SB32_INTER], 1u, memory_order_relaxed);
            wl_sb32_inter[pos] = sb_idx;
            bump_indirect_1(indirect, IND_SB32_INTER);
        } else {
            d.kind = SB32_SPLIT16;
            sb32_dec[sb_idx] = d;
            for (uint my = 0u; my < 2u; ++my) {
                uint by_m = sby * 4u + my * 2u;
                if (by_m >= u.bh) continue;
                for (uint mx = 0u; mx < 2u; ++mx) {
                    uint bx_m = sbx * 4u + mx * 2u;
                    if (bx_m >= u.bw) continue;
                    uint mi = (by_m >> 1) * u.mb_cols + (bx_m >> 1);
                    push_wl_mb16_active(wl_mb16_active, counters, indirect, mi, true);
                }
            }
        }
    }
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
    device atomic_uint* indirect [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint sb_idx = wl_sb32_inter[tgid];
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;
    bool repaint = sb32_dec[sb_idx].flags == SB32_FLAG_REPAINT;
    bool has_globals = (u.num_gmvs > 0u);

    // Compact exact 8,192 B TG memory (single-SIMD TG=32 -> 0 cross-SIMD barriers!)
    threadgroup short tg_a[1024];
    threadgroup short tg_b[1024];
    threadgroup int   tg_raw[1024];

    tg_read_block_plane<32u>(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 32u, tg_a, tid);
    bool dense_ui = false;
    bool bimodal_ui = tg_is_bimodal_ui_32(tg_a, tid, &dense_ui);
    bool high_churn_fast = (u.enable_flags & EF_HIGH_CHURN_FAST) != 0u;
    bool effort_fast = (u.enable_flags & EF_EFFORT_FAST) != 0u;
    bool effort_fastest = (u.enable_flags & EF_EFFORT_FASTEST) != 0u;
    bool allow_homog_fastest = effort_fastest
                            && ((u.enable_flags & EF_SUB420_ONLY) != 0u)
                            && (u.qstep >= 8)
                            && !bimodal_ui
                            && !dense_ui;

    // Fast zero-MV stationary film-grain skip (before motion search, MC, and 32x32 DCT/RDOQ!):
    if (high_churn_fast && !bimodal_ui && (u.enable_flags & EF_REFINE_PASS) == 0u) {
        device const short* p0y = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u);
        float zq0 = 0.0f, zq1 = 0.0f, zq2 = 0.0f, zq3 = 0.0f;
        int zdy_l = 0;
        for (uint i = tid; i < 1024u; i += 32u) {
            uint r = i >> 5, c = i & 31u;
            int d = int(tg_a[i]) - int(p0y[(y0 + r) * u.width + (x0 + c)]);
            zdy_l += d;
            float d2 = float(d * d);
            uint q = ((i >> 9) << 1) | ((i >> 4) & 1u);
            if (q == 0u) zq0 += d2;
            else if (q == 1u) zq1 += d2;
            else if (q == 2u) zq2 += d2;
            else zq3 += d2;
        }
        zq0 = simd_sum(zq0); zq1 = simd_sum(zq1); zq2 = simd_sum(zq2); zq3 = simd_sum(zq3);
        int zsum_dy = simd_sum(zdy_l);
        float zmax_qy = max(max(zq0, zq1), max(zq2, zq3));
        if (zmax_qy <= max(u.lambda * 3.5f, 0.065f * u.q_px * u.q_px * 256.0f)
            && abs(zsum_dy) <= max(128, u.qstep * 3)) {
            device const short* cy_co = ycc_plane_ro(cur_ycc, 1u, u);
            device const short* p0_co = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u);
            device const short* cy_cg = ycc_plane_ro(cur_ycc, 2u, u);
            device const short* p0_cg = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u);
            float zco_l = 0.0f, zcg_l = 0.0f;
            int zdco_l = 0, zdcg_l = 0;
            for (uint i = tid; i < 1024u; i += 32u) {
                uint idx = (y0 + (i >> 5)) * u.width + (x0 + (i & 31u));
                int dco = int(cy_co[idx]) - int(p0_co[idx]);
                int dcg = int(cy_cg[idx]) - int(p0_cg[idx]);
                zdco_l += dco; zdcg_l += dcg;
                zco_l += float(dco * dco);
                zcg_l += float(dcg * dcg);
            }
            float zsse = (zq0 + zq1 + zq2 + zq3) + simd_sum(zco_l) * W_CO + simd_sum(zcg_l) * W_CG;
            int c_dc_lim = max(192, u.chroma_qstep * 3);
            if (zsse <= max(u.lambda * 14.0f, 0.24f * u.q_px * u.q_px * 1024.0f)
                && abs(simd_sum(zdco_l)) <= c_dc_lim
                && abs(simd_sum(zdcg_l)) <= c_dc_lim) {
                if (u.blit_copied_prev0 == 0u) {
                    tg_copy_rect_recon<32u>(recon_dpb, u.prev0_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 32u, u, tid);
                }
                tg_mark_ready_rect(ready, sbx * 4u, sby * 4u, 4u, u.bw, u.bh, 1u, tid);
                if (tid == 0u) {
                    GpuSb32Dec d = sb32_dec[sb_idx];
                    d.kind = SB32_SKIP_ZERO;
                    d.param = 0u; d.has_resid = 0u; d.tx_y = 0u; d.chroma_mode = 0u;
                    d.mv_dx_q = 0; d.mv_dy_q = 0;
                    d.off_y = -1; d.off_co = -1; d.off_cg = -1;
                    sb32_dec[sb_idx] = d;
                }
                return;
            }
        }
    }

    // 0. Fast inexact / qpel GlobalSkip check on gmvs[0..4] — also seeds tg_search_motion so gmvs[0..4] are never tested twice!
    int seed_gmv_gi = -1;
    float seed_gmv_sse = 1e30f;
    float seed_gmv_cost = 1e30f;
    if (u.num_gmvs > 0u) {
        float thresh = u.lambda * 8.0f;
        float lam_half = u.lambda * 0.5f;
        uint max_g = min(u.num_gmvs, 4u);
        int best_gi = -1;
        int cur_recon_gi = -1;
        float best_sse = 1e30f;
        float zero_mv_sse_y = -1.0f;
        bool close_enough = false;
        #pragma clang loop unroll(disable)
        for (uint gi = 0u; gi < max_g && !close_enough; ++gi) {
            GpuGlobalMv g = u.gmvs[gi];
            device const short* ry = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], 0u, u);
            float fast_y = tg_eval_mv_luma_sse_fast_mt<32u>(tg_a, ry, u.width, u.height, x0, y0, 32u, int(g.gx_q), int(g.gy_q), true, nullptr, tid);
            float g_cost = fast_y + lam_half * cost_mv_spec_lut(lut, gi, 0, 0, true);
            if (g_cost < seed_gmv_cost) {
                seed_gmv_cost = g_cost;
                seed_gmv_gi = int(gi);
                seed_gmv_sse = fast_y;
            }
            if (fast_y > thresh * 1.5f) continue;
            float sse_acc = 0.0f;
            bool ok_gmv = true;
            #pragma clang loop unroll(disable)
            for (uint pl = 0u; pl < 3u && ok_gmv; ++pl) {
                device const short* rp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                tg_mc_block_qpel<32u>(rp, u.width, u.height, x0, y0, 32u, int(g.gx_q), int(g.gy_q), pl, tg_b, tg_raw, tid);
                int sum_d_pl = 0;
                if (pl == 0u) {
                    float sse_y = tg_plane_sse_and_dc_32(tg_a, tg_b, sum_d_pl, tid);
                    float exact_g_cost = sse_y + lam_half * cost_mv_spec_lut(lut, gi, 0, 0, true);
                    if (exact_g_cost < seed_gmv_cost) {
                        seed_gmv_cost = exact_g_cost;
                        seed_gmv_gi = int(gi);
                        seed_gmv_sse = sse_y;
                    } else if (seed_gmv_gi == int(gi) && sse_y < seed_gmv_sse) {
                        seed_gmv_sse = sse_y;
                    }
                    if (sse_y > thresh || sse_y >= best_sse || abs(sum_d_pl) > 128) {
                        ok_gmv = false;
                    } else if (g.ridx != 0u || g.gx_q != 0 || g.gy_q != 0) {
                        if (zero_mv_sse_y < 0.0f) {
                            device const short* prev0_y = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u);
                            zero_mv_sse_y = tg_plane_sse_dev_vs_tg_32(prev0_y, u.width, x0, y0, tg_a, tid);
                        }
                        if (zero_mv_sse_y + min(u.lambda * 1.5f, 32.0f) < sse_y) {
                            ok_gmv = false;
                        }
                    }
                    if (ok_gmv && u.qstep > GHOST_CHECK_QSTEP
                        && tg_false_edges<32u, 32u>(tg_a, tg_b, nullptr, tid) > FALSE_EDGE_REPAINT) {
                        ok_gmv = false;
                    }
                    if (ok_gmv) sse_acc = sse_y;
                    if (ok_gmv && best_gi < 0) {
                        tg_write_block_plane<32u>(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 32u, tg_b, tid);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                } else {
                    float wc = (pl == 1u) ? W_CO : W_CG;
                    float sse_c = tg_plane_sse_and_dc_dev_vs_tg_32(ycc_plane_ro(cur_ycc, pl, u), u.width, x0, y0, tg_b, sum_d_pl, tid) * wc;
                    sse_acc += sse_c;
                    if (pl == 1u) {
                        if (sse_acc > thresh || sse_acc >= best_sse || abs(sum_d_pl) > 192) {
                            ok_gmv = false;
                        } else if (best_gi < 0) {
                            tg_write_block_plane<32u>(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 32u, tg_b, tid);
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    } else {
                        if (abs(sum_d_pl) > 192 || sse_acc > thresh || sse_acc >= best_sse) {
                            ok_gmv = false;
                        } else if (best_gi < 0) {
                            tg_write_block_plane<32u>(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 32u, tg_b, tid);
                            cur_recon_gi = int(gi);
                        }
                    }
                }
            }
            if (ok_gmv) {
                best_sse = sse_acc;
                best_gi = int(gi);
                close_enough = sse_acc <= thresh * 0.5f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (best_gi >= 0) {
            if (cur_recon_gi != best_gi) {
                GpuGlobalMv g = u.gmvs[uint(best_gi)];
                #pragma clang loop unroll(disable)
                for (uint pl = 0u; pl < 3u; ++pl) {
                    device const short* rp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                    tg_mc_block_qpel<32u>(rp, u.width, u.height, x0, y0, 32u, int(g.gx_q), int(g.gy_q), pl, tg_b, tg_raw, tid);
                    device short* dp = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                    tg_write_block_plane<32u>(dp, u.width, u.height, x0, y0, 32u, tg_b, tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            tg_mark_ready_rect(ready, sbx * 4u, sby * 4u, 4u, u.bw, u.bh, 1u, tid);
            if (tid == 0u) {
                GpuSb32Dec d = sb32_dec[sb_idx];
                d.kind = SB32_GLOBAL_SKIP;
                d.param = uchar(best_gi);
                sb32_dec[sb_idx] = d;
            }
            return;
        }
    }

    uint mv_base, ridx;
    int mv_dx, mv_dy, vx, vy;
    tg_search_motion_mt<32u>(tg_a, recon_dpb, x0, y0, 32u, u, lut, tg_raw, nullptr, seed_gmv_gi, seed_gmv_sse, mv_base, mv_dx, mv_dy, ridx, vx, vy, tid);

    // Single-pass exact 8-tap MC + pred write to cur_recon + exact Parseval RDOQ (ZERO 2nd MC, ZERO duplicate DCT!)
    float inter32_qpx2 = effort_fastest ? min(u.q_px * u.q_px, 196.0f) : (u.q_px * u.q_px);
    float max_resid_sse = 3.5f * inter32_qpx2 * 1024.0f + 40000.0f;
    float mv_bits = sym_cost(lut, CTX_SB32_MODE, 5u) + cost_mv_spec_lut(lut, mv_base, mv_dx, mv_dy, has_globals);
    float split_ceil_mul = (!bimodal_ui && !dense_ui && effort_fastest)
        ? 2.40f
        : ((!bimodal_ui && !dense_ui && effort_fast) ? 1.65f : (high_churn_fast ? 1.35f : 0.65f));
    float split_ceiling = max(split_ceil_mul * u.q_px * u.q_px * 1024.0f, u.lambda * 24.0f + 1.0f);
    float poor_sse_thresh = 1.5f * inter32_qpx2 * 1024.0f + 30000.0f;
    float sse_nr = 0.0f;
    bool skip_resid = false;
    bool dc_drift_32 = false;
    float q_sse_y[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    ResidResult best_rr = tg_encode_resid_32_write_pred_rdoq_mt<false, 32u>(
        cur_ycc, recon_dpb, cur_ycc, cur_ycc, cur_ycc,
        x0, y0, ridx, vx, vy, true, true, max_resid_sse, mv_bits, split_ceiling, poor_sse_thresh,
        u, lut, counters, coeff_pool, tg_a, tg_b, tg_raw, sse_nr, skip_resid, dc_drift_32, q_sse_y, tid, bimodal_ui || (effort_fast && dense_ui), allow_homog_fastest
    );
    float best_cost32 = (skip_resid && best_rr.sse >= 1e29f)
        ? 1e30f
        : (sse_nr + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u)));
    bool best_has_resid = false;

    if (!skip_resid) {
        float cost_r = best_rr.sse + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + best_rr.bits);
        if (cost_r < best_cost32) {
            best_cost32 = cost_r;
            best_has_resid = true;
        }
    }

    bool dense_inter = (atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed) * 2u > u.sb_cols * u.sb_rows)
                    || (atomic_load_explicit(&counters[CNT_WL_SB32_INTER], memory_order_relaxed) > 512u)
                    || (u.qstep < 48);
    float min_q = min(min(q_sse_y[0], q_sse_y[1]), min(q_sse_y[2], q_sse_y[3]));
    float max_q = max(max(q_sse_y[0], q_sse_y[1]), max(q_sse_y[2], q_sse_y[3]));
    float pan_ratio = high_churn_fast ? 3.4f : 2.2f;
    float pan_bias  = high_churn_fast ? (u.lambda * 64.0f) : (u.lambda * 24.0f);
    float pan_ceil  = (high_churn_fast ? 1.35f : 0.56f) * u.q_px * u.q_px * 1024.0f;
    bool uniform_pan = !bimodal_ui
                    && dense_inter
                    && (high_churn_fast || ridx != 0u || vx != 0 || vy != 0)
                    && (max_q <= min_q * pan_ratio + pan_bias)
                    && (best_cost32 < pan_ceil);
    float eff_fast_qpx2 = min(u.q_px * u.q_px, 400.0f);
    bool quad_homog_inter = (max_q <= min_q * 2.8f + u.lambda * 64.0f);
    bool hc_inter_accept = (!bimodal_ui && !dense_ui && effort_fast && (u.qstep > 4)
                            && quad_homog_inter
                            && sse_nr <= poor_sse_thresh
                            && (best_cost32 < (effort_fastest ? 2.20f : 1.40f) * eff_fast_qpx2 * 1024.0f
                                || (allow_homog_fastest && best_cost32 < 1e29f)))
                        || (high_churn_fast
                            && !bimodal_ui
                            && (u.qstep >= 64)
                            && (best_cost32 < 1.25f * u.q_px * u.q_px * 1024.0f));
    // The two limits above grow with q_px^2, so at coarse steps (q >= 40) they pass a match that carries old text
    // onto a smooth background, and neighbours then copy it. Refuse a match with a 16x16 quadrant that has far more
    // detail than the source; a whole-block sum hides a small piece of text. Refuse any match, whatever its cost,
    // that shows false edges in a smooth quadrant.
    bool ghost = false;
    float match_sse = best_has_resid ? best_rr.sse : sse_nr;
    if (u.qstep > GHOST_CHECK_QSTEP && best_cost32 < 1e29f && match_sse > 2.0f * 1024.0f) {
        threadgroup_barrier(mem_flags::mem_device); // other threads wrote the prediction read here
        device const short* src_y = ycc_plane_ro(cur_ycc, 0u, u);
        device const short* pred_y = recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u);
        // Each thread takes one column: .x is its top 16 rows, .y the bottom 16.
        float2 extra = float2(0.0f), lines = float2(0.0f), detail = float2(0.0f);
        #pragma clang loop unroll(disable)
        for (uint r = 0u; r < 32u; ++r) {
            uint idx = (y0 + r) * u.width + x0 + tid;
            float s0 = float(src_y[idx]), p0 = float(pred_y[idx]);
            float d = 0.0f, f = 0.0f, g = 0.0f;
            if (tid < 31u) {
                float sx = float(src_y[idx + 1u]) - s0, px = float(pred_y[idx + 1u]) - p0;
                d += px * px - 8.0f * sx * sx;
                f += false_edge(px, sx);
                g += sx * sx;
            }
            if (r < 31u) {
                float sy = float(src_y[idx + u.width]) - s0, py = float(pred_y[idx + u.width]) - p0;
                d += py * py - 8.0f * sy * sy;
                f += false_edge(py, sy);
                g += sy * sy;
            }
            float2 half_mask = r < 16u ? float2(1.0f, 0.0f) : float2(0.0f, 1.0f);
            extra += d * half_mask;
            lines += f * half_mask;
            detail += g * half_mask;
        }
        float2 left = simd_sum(tid < 16u ? extra : float2(0.0f));
        float2 right = simd_sum(tid < 16u ? float2(0.0f) : extra);
        ghost = (uniform_pan || hc_inter_accept) && max(max(left.x, left.y), max(right.x, right.y)) > 40.0f * 1024.0f;
        float2 ll = simd_sum(tid < 16u ? lines : float2(0.0f)), lr = simd_sum(tid < 16u ? float2(0.0f) : lines);
        float2 dl = simd_sum(tid < 16u ? detail : float2(0.0f)), dr = simd_sum(tid < 16u ? float2(0.0f) : detail);
        ghost = ghost || any(ll > FALSE_EDGE_REFUSE && (repaint || dl < SMOOTH_DETAIL))
                      || any(lr > FALSE_EDGE_REFUSE && (repaint || dr < SMOOTH_DETAIL));
        if (ghost) {
            uniform_pan = false;
            hc_inter_accept = false;
        }
    }
    bool accept_32 = false;
    if ((!ghost && !best_has_resid && !skip_resid && !dc_drift_32 && sse_nr <= u.lambda * 12.0f)
        || (!ghost && !best_has_resid && skip_resid && best_rr.sse < 1e29f && sse_nr <= u.lambda * 4.0f)
        || (!ghost && best_cost32 <= u.lambda * 22.0f)
        || uniform_pan
        || hc_inter_accept) {
        accept_32 = true;
    } else if (!ghost && best_cost32 < 0.65f * u.q_px * u.q_px * 1024.0f) {
        // Fast single-SIMD Parseval 4x16x16 split probe reusing ALREADY-WRITTEN exact 8-tap pred in cur_recon!
        threadgroup short* sy16   = tg_a;
        threadgroup short* sco16  = tg_a + 256;
        threadgroup short* scg16  = tg_a + 512;
        threadgroup short* res16  = tg_a + 768;
        threadgroup short* py16   = tg_b;
        threadgroup short* pco16  = tg_b + 256;
        threadgroup short* pcg16  = tg_b + 512;
        threadgroup short* q16    = tg_b + 768;
        threadgroup short* bq16   = (threadgroup short*)(tg_raw + 512);
        threadgroup short* sm16   = (threadgroup short*)(tg_raw + 640);

        float split_cost = u.lambda * sym_cost(lut, CTX_SB32_MODE, 3u);
        float mv16_b = sym_cost(lut, CTX_MB16_MODE, 1u) + cost_mv_spec_lut(lut, mv_base, mv_dx, mv_dy, has_globals);
        float min_q16 = u.lambda * min(
            min(sym_cost(lut, CTX_MB16_MODE, 0u), sym_cost(lut, CTX_MB16_MODE, 3u)),
            min(mv16_b, sym_cost(lut, CTX_MB16_MODE, 2u) + 2.5f)
        );
        bool force_accept32 = false;
        #pragma clang loop unroll(disable)
        for (uint q_idx = 0u; q_idx < 4u && !force_accept32; ++q_idx) {
            uint my = q_idx >> 1, mx = q_idx & 1u;
            uint rem = 4u - q_idx;
            if (best_cost32 <= (split_cost + float(rem) * min_q16) * 1.02f) {
                force_accept32 = true;
            } else {
                uint qx0 = x0 + mx * 16u;
                uint qy0 = y0 + my * 16u;
                tg_read_block_plane<32u>(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, qx0, qy0, 16u, sy16, tid);
                tg_read_block_plane<32u>(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, qx0, qy0, 16u, sco16, tid);
                tg_read_block_plane<32u>(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, qx0, qy0, 16u, scg16, tid);

                short3 sc; float ssse; bool s_fast_ok, s_rd_ok;
                tg_mean_color_16_flat_mt<32u>(sy16, sco16, scg16, sc, ssse, s_fast_ok, s_rd_ok, tid);
                float qbest = s_rd_ok
                    ? (ssse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 3u) + cost_solid_color_lut(lut, sc.x, sc.y, sc.z)))
                    : 1e30f;
                if (!high_churn_fast || bimodal_ui || u.qstep <= 180) {
                    qbest = min(qbest, tg_mb16_split8_ui_proxy_32(sy16, sco16, scg16, u.lambda, sym_cost(lut, CTX_MB16_MODE, 4u), tid, false, effort_fast));
                }

                // SkipZero 16x16 (direct register SSE when `!(ridx == 0 && vx == 0 && vy == 0)` avoids 3 TG stores + 3 barriers!)
                bool zero_mv_p0 = (ridx == 0u && vx == 0 && vy == 0);
                float sse0;
                if (zero_mv_p0) {
                    tg_read_block_plane<32u>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, qx0, qy0, 16u, py16, tid);
                    tg_read_block_plane<32u>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, qx0, qy0, 16u, pco16, tid);
                    tg_read_block_plane<32u>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, qx0, qy0, 16u, pcg16, tid);
                    sse0 = tg_plane_sse3_mt<32u>(sy16, py16, sco16, pco16, scg16, pcg16, 256u, nullptr, tid);
                } else {
                    sse0 = tg_plane_sse3_dev_vs_tg_16(
                        sy16, sco16, scg16,
                        recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u),
                        recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u),
                        recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u),
                        u.width, qx0, qy0, tid
                    );
                }
                qbest = min(qbest, sse0 + u.lambda * sym_cost(lut, CTX_MB16_MODE, 0u));

                if (qbest > u.lambda * 8.0f) {
                    float qsse_nr = sse0;
                    if (!zero_mv_p0) {
                        tg_read_block_plane<32u>(recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, qx0, qy0, 16u, py16, tid);
                        tg_read_block_plane<32u>(recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, qx0, qy0, 16u, pco16, tid);
                        tg_read_block_plane<32u>(recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, qx0, qy0, 16u, pcg16, tid);
                        qsse_nr = tg_plane_sse3_mt<32u>(sy16, py16, sco16, pco16, scg16, pcg16, 256u, nullptr, tid);
                    }
                    qbest = min(qbest, qsse_nr + u.lambda * (mv16_b + sym_cost(lut, CTX_HAS_RESID, 0u)));
                    #pragma clang loop unroll(disable)
                    for (uint p_idx = 0u; p_idx < 2u; ++p_idx) {
                        bool run_p = (p_idx == 0u)
                            ? (qsse_nr > u.lambda * 2.5f && qbest > u.lambda * 8.0f)
                            : (!effort_fastest && qbest > u.lambda * 42.0f);
                        if (!run_p) continue;
                        if (p_idx == 1u) {
                            for (uint i = tid; i < 256u; i += 32u) {
                                py16[i] = sc.x; pco16[i] = sc.y; pcg16[i] = sc.z;
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                        ResidResult qr = tg_encode_resid_16_mt<true, 32u>(
                            sy16, sco16, scg16, py16, pco16, pcg16, p_idx == 1u, false, u, lut, counters, coeff_pool,
                            res16, q16, bq16, sm16, tg_raw, tg_raw, nullptr, tid
                        );
                        float hdr_b = (p_idx == 0u)
                            ? (mv16_b + sym_cost(lut, CTX_HAS_RESID, 1u))
                            : (sym_cost(lut, CTX_MB16_MODE, 2u) + 2.5f);
                        qbest = min(qbest, qr.sse + u.lambda * (hdr_b + qr.bits));
                    }
                }
                split_cost += qbest;
            }
        }
        accept_32 = force_accept32 || (best_cost32 <= split_cost * 1.02f);
    }

    if (accept_32) {
        if (best_has_resid) {
            tg_reconstruct_32_add_from_pool_mt<32u>(recon_dpb, coeff_pool, x0, y0, best_rr, u, tg_a, tg_b, tg_raw, tid);
        }
        tg_mark_ready_rect(ready, sbx * 4u, sby * 4u, 4u, u.bw, u.bh, 1u, tid);
        if (tid == 0u) {
            GpuSb32Dec d = sb32_dec[sb_idx];
            d.kind = SB32_INTER;
            d.param = uchar(mv_base);
            d.has_resid = best_has_resid ? 1u : 0u;
            d.tx_y = best_has_resid ? best_rr.tx_y : 0u;
            d.chroma_mode = best_has_resid ? best_rr.chroma_mode : uchar(CHROMA_ZERO);
            d.mv_dx_q = short(mv_dx);
            d.mv_dy_q = short(mv_dy);
            d.off_y = best_has_resid ? best_rr.off_y[0] : -1;
            d.off_co = best_has_resid ? best_rr.off_co : -1;
            d.off_cg = best_has_resid ? best_rr.off_cg : -1;
            sb32_dec[sb_idx] = d;
        }
    } else {
        if (tid == 0u) {
            GpuSb32Dec d = sb32_dec[sb_idx];
            d.kind = SB32_SPLIT16;
            sb32_dec[sb_idx] = d;
            uint pos = atomic_fetch_add_explicit(&counters[CNT_WL_SB32_SPLIT], 1u, memory_order_relaxed);
            wl_sb32_split[pos] = sb_idx;
            bump_indirect_div64(indirect, IND_EXPAND_MB16, pos);
            float raw_poor_thresh = (high_churn_fast ? 1.35f : 0.45f) * u.q_px * u.q_px * 1024.0f + 3072.0f;
            float poor_cnt_thresh = (u.qstep <= 32)
                ? clamp(raw_poor_thresh, 6144.0f, 28672.0f)
                : max(raw_poor_thresh, 28672.0f);
            if (sse_nr > poor_cnt_thresh) {
                atomic_fetch_add_explicit(&counters[CNT_INTER32_POOR], 1u, memory_order_relaxed);
            }
        }
    }
}

// ============================================================================================
// KEY-FRAME O(1) PIN-DROP CYCLE-FREE PARALLEL IBC (CB 1 Key)
// ============================================================================================

// Threadgroup-tiled 1x1 full-precision Key IBC hash (`16x8 = 128` threads per TG):
// - All 128 threads map into a single 32x32 SB, enabling a 100% uniform TG-level `SB32_SOLID` skip!
// - Loads the `24 x (7*y_stride + 8)` YCoCg halo once via coalesced `short4` reads (`< 1` `short4`/thread,
//   2.7x less DRAM traffic than strided global reads) into `3.2 KB` TG SRAM (`max_tpg = 1024`), then
//   hashes every `(sx, sy)` at `x_stride = 1` (`0, 1, 2, 3 mod 4`) with zero unaligned device loads!
kernel void k_enc_key_ibc_hash(
    device const short* cur_ycc [[buffer(0)]],
    device const GpuSb32Dec* sb32_dec [[buffer(1)]],
    device atomic_uint* ibc_exact_ht [[buffer(2)]],
    device atomic_uint* ibc_coarse_ht [[buffer(3)]],
    constant EncodeUniforms& u [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    uint y_stride = max(u.ibc_y_stride, 1u);
    uint tile_x = tgid.x * 16u;
    uint tile_y = tgid.y * (8u * y_stride);
    if (tile_x + 8u > u.width || tile_y + 8u > u.height) return;
    // Uniform across all 128 threads (`[tile_x..tile_x+15] >> 5` and `[tile_y..tile_y+7*y_stride] >> 5` are constant!)
    uint sb_idx = (tile_y >> 5) * u.sb_cols + (tile_x >> 5);
    if (sb32_dec[sb_idx].kind == SB32_SOLID) return;

    threadgroup short tg_y[22][24];
    threadgroup short tg_co[22][24];
    threadgroup short tg_cg[22][24];

    device const short* py  = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* pco = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* pcg = ycc_plane_ro(cur_ycc, 2u, u);

    uint h_rows = min(7u * y_stride + 8u, 22u);
    uint flat_tid = ltid.y * 16u + ltid.x;
    if (((u.width & 3u) == 0u) && (tile_x + 24u <= u.width) && (tile_y + h_rows <= u.height)) {
        device const short4* py4  = (device const short4*)py;
        device const short4* pco4 = (device const short4*)pco;
        device const short4* pcg4 = (device const short4*)pcg;
        uint w4 = u.width >> 2;
        uint tx4 = tile_x >> 2;
        uint total_q4 = h_rows * 6u;
        for (uint qi = flat_tid; qi < total_q4; qi += 128u) {
            uint r = qi / 6u;
            uint q = qi - r * 6u;
            uint idx4 = (tile_y + r) * w4 + tx4 + q;
            short4 yv  = py4[idx4];
            short4 cov = pco4[idx4];
            short4 cgv = pcg4[idx4];
            uint c0 = q * 4u;
            tg_y[r][c0]      = yv.x;  tg_y[r][c0 + 1u]  = yv.y;  tg_y[r][c0 + 2u]  = yv.z;  tg_y[r][c0 + 3u]  = yv.w;
            tg_co[r][c0]     = cov.x; tg_co[r][c0 + 1u] = cov.y; tg_co[r][c0 + 2u] = cov.z; tg_co[r][c0 + 3u] = cov.w;
            tg_cg[r][c0]     = cgv.x; tg_cg[r][c0 + 1u] = cgv.y; tg_cg[r][c0 + 2u] = cgv.z; tg_cg[r][c0 + 3u] = cgv.w;
        }
    } else {
        uint total_elems = h_rows * 24u;
        for (uint idx = flat_tid; idx < total_elems; idx += 128u) {
            uint r = idx / 24u;
            uint c = idx - r * 24u;
            uint gx = min(tile_x + c, u.width - 1u);
            uint gy = min(tile_y + r, u.height - 1u);
            uint gi = gy * u.width + gx;
            tg_y[r][c]  = py[gi];
            tg_co[r][c] = pco[gi];
            tg_cg[r][c] = pcg[gi];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lx = ltid.x;
    uint ly = ltid.y;
    uint sx = tile_x + lx;
    uint sy = tile_y + ly * y_stride;
    if (sx + 8u > u.width || sy + 8u > u.height) return;

    ulong eh = 0xcbf29ce484222325UL;
    ulong ch = 0xcbf29ce484222325UL;
    uint r_base = ly * y_stride;
    short min_y = 255, max_y = 0;
    short min_co = 255, max_co = -255;
    short min_cg = 255, max_cg = -255;
    for (uint r = 0u; r < 8u; ++r) {
        uint tr = r_base + r;
        bool even_r = ((r & 1u) == 0u);
        for (uint c = 0u; c < 8u; ++c) {
            uint tc = lx + c;
            short yv  = tg_y[tr][tc];
            short cov = tg_co[tr][tc];
            short cgv = tg_cg[tr][tc];
            min_y = min(min_y, yv);   max_y = max(max_y, yv);
            min_co = min(min_co, cov); max_co = max(max_co, cov);
            min_cg = min(min_cg, cgv); max_cg = max(max_cg, cgv);
            ulong v = ulong(ushort(yv))
                    | (ulong(ushort(cov + 256)) << 10)
                    | (ulong(ushort(cgv + 256)) << 20);
            eh = (eh ^ v) * 0x100000001b3UL;
            if (even_r && ((c & 1u) == 0u)) {
                ulong yq  = ulong((ushort(yv) + 8u) >> 4);
                ulong coq = ulong((ushort(cov + 256) + 16u) >> 5);
                ulong cgq = ulong((ushort(cgv + 256) + 16u) >> 5);
                ulong cv = yq | (coq << 5) | (cgq << 10);
                ch = (ch ^ cv) * 0x100000001b3UL;
            }
        }
    }
    bool has_c = (int(max_y - min_y) >= 20)
              || (int(max_co - min_co) >= 40)
              || (int(max_cg - min_cg) >= 40);
    if (has_c) {
        uint packed_pos = (sy << 14) | sx;
        uint e_idx = uint(eh) & KEY_IBC_EXACT_HT_MASK;
        uint c_idx = uint(ch) & IBC_HT_MASK;
        if (packed_pos < atomic_load_explicit(&ibc_exact_ht[e_idx], memory_order_relaxed)) {
            atomic_fetch_min_explicit(&ibc_exact_ht[e_idx], packed_pos, memory_order_relaxed);
        }
        if (packed_pos < atomic_load_explicit(&ibc_coarse_ht[c_idx], memory_order_relaxed)) {
            atomic_fetch_min_explicit(&ibc_coarse_ht[c_idx], packed_pos, memory_order_relaxed);
        }
    }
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
    ulong eh = 0UL, ch = 0UL;
    if (!hash_patch_ycc_contrast_both(py, pco, pcg, u.width, x0, y0, 20, eh, ch)) return;

    float max_near_sse = min(18.0f * u.q_px * u.q_px, 4096.0f);
    bool found = false;
    uint best_sx = 0u, best_sy = 0u;
    float best_sse = max_near_sse + 1.0f;

    // Candidate list: 8.4M-bucket exact hash, 8.4M-bucket coarse hash, + 18 local 2x-Retina line/col strides
    uint cand_sx[20];
    uint cand_sy[20];
    uint nc = 0u;

    uint ev = atomic_load_explicit(&ibc_exact_ht[uint(eh) & KEY_IBC_EXACT_HT_MASK], memory_order_relaxed);
    if (ev != 0xFFFFFFFFu) {
        cand_sx[nc] = ev & 0x3FFFu;
        cand_sy[nc] = (ev >> 14) & 0x3FFFu;
        nc += 1u;
    }
    uint cv = atomic_load_explicit(&ibc_coarse_ht[uint(ch) & IBC_HT_MASK], memory_order_relaxed);
    if (cv != 0xFFFFFFFFu) {
        cand_sx[nc] = cv & 0x3FFFu;
        cand_sy[nc] = (cv >> 14) & 0x3FFFu;
        nc += 1u;
    }
    const int ldx[18] = { -8, -12, -16, -24, -32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const int ldy[18] = { 0, 0, 0, 0, 0, -8, -16, -18, -20, -22, -24, -26, -28, -30, -32, -36, -40, -48 };
    for (uint li = 0u; li < 18u; ++li) {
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
        float limit_sse = found ? best_sse : max_near_sse;
        float sse = patch_sse_ycc_8x8(py, pco, pcg, u.width, x0, y0, py, pco, pcg, u.width, sx, sy, limit_sse);
        if (sse <= max_near_sse && (!found || sse < best_sse)) {
            found = true;
            best_sse = sse;
            best_sx = sx;
            best_sy = sy;
            if (sse == 0.0f) break;
        }
    }

    if (found && best_sse > 0.0f) {
        uint base_sx = best_sx;
        for (int ox = -2; ox <= 2; ++ox) {
            if (ox == 0) continue;
            int nsx_i = int(base_sx) + ox;
            if (nsx_i < 0) continue;
            uint nsx = uint(nsx_i);
            if (nsx + 8u > u.width) continue;
            if (best_sy > y0 || (best_sy == y0 && nsx >= x0)) continue;
            if (nsx + 8u > x0 && nsx < x0 + 8u && best_sy + 8u > y0 && best_sy < y0 + 8u) continue;
            int dx_n = int(nsx) - int(x0);
            if (abs(dx_n) > 16383) continue;
            float sse_n = patch_sse_ycc_8x8(py, pco, pcg, u.width, x0, y0, py, pco, pcg, u.width, nsx, best_sy, best_sse);
            if (sse_n < best_sse) {
                best_sse = sse_n;
                best_sx = nsx;
                if (sse_n == 0.0f) break;
            }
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
        set_indirect(indirect, IND_CLEAR_COARSE, (u.bw * u.bh + 63u) / 64u);
        set_indirect(indirect, IND_MARK_COARSE, (u.is_key != 0u) ? 0u : ((split_n + 63u) / 64u));
        set_indirect(indirect, IND_ENCODE_COARSE, u.c_cols * u.c_rows);
        set_indirect(indirect, IND_SB32_INTRA, split_n);
        set_indirect(indirect, IND_EXPAND_MB16, 0u);
        set_indirect(indirect, IND_ROUTE_DEFERRED, 0u);
    } else {
        set_indirect(indirect, IND_CLEAR_COARSE, 0u);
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
    constant EncodeUniforms& u [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = u.bw * u.bh;
    if (gid < total) {
        coarse_y[gid] = 128;
        coarse_co[gid] = 0;
        coarse_cg[gid] = 0;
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
    device const uint* src_bgr_dpb [[buffer(10)]],
    device const GpuSb32Dec* sb32_dec [[buffer(11)]],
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
    threadgroup uchar tg_mag[64];

    // Compute exact 8x8 block means for the 64 blocks in this 64x64 tile (2 blocks per thread!)
    // When `EF_FROM_BGRA` is set, decode directly from 4-byte `src_bgr_dpb` (and from `prev0_bgr` for
    // unchanged `SB32_SKIP_ZERO` SBs when `EF_SPARSE_IN_PLACE` is active — 100% bit-exact!).
    bool from_bgra = (u.enable_flags & EF_FROM_BGRA) != 0u;
    bool sparse = (u.enable_flags & (EF_SPARSE_IN_PLACE | EF_SKIP_UNCHANGED_BGR)) != 0u;
    device const uint* cur_bgr   = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
    device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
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
        if (from_bgra) {
            uint sb_i = (cy >> 2) * u.sb_cols + (cx >> 2);
            device const uint* bgr_src = (sparse && sb32_dec[sb_i].kind == SB32_SKIP_ZERO) ? prev0_bgr : cur_bgr;
            if (x1 - x0 == 8u && ((u.width & 3u) == 0u)) {
                device const uint4* bgr4 = (device const uint4*)bgr_src;
                uint w4 = u.width >> 2, x4 = x0 >> 2;
                for (uint yy = y0; yy < y1; ++yy) {
                    uint r4 = yy * w4 + x4;
                    uint4 a = bgr4[r4];
                    uint4 b = bgr4[r4 + 1u];
                    short3 c0 = rgb_to_ycocg(uchar((a.x >> 16) & 0xFFu), uchar((a.x >> 8) & 0xFFu), uchar(a.x & 0xFFu));
                    short3 c1 = rgb_to_ycocg(uchar((a.y >> 16) & 0xFFu), uchar((a.y >> 8) & 0xFFu), uchar(a.y & 0xFFu));
                    short3 c2 = rgb_to_ycocg(uchar((a.z >> 16) & 0xFFu), uchar((a.z >> 8) & 0xFFu), uchar(a.z & 0xFFu));
                    short3 c3 = rgb_to_ycocg(uchar((a.w >> 16) & 0xFFu), uchar((a.w >> 8) & 0xFFu), uchar(a.w & 0xFFu));
                    short3 c4 = rgb_to_ycocg(uchar((b.x >> 16) & 0xFFu), uchar((b.x >> 8) & 0xFFu), uchar(b.x & 0xFFu));
                    short3 c5 = rgb_to_ycocg(uchar((b.y >> 16) & 0xFFu), uchar((b.y >> 8) & 0xFFu), uchar(b.y & 0xFFu));
                    short3 c6 = rgb_to_ycocg(uchar((b.z >> 16) & 0xFFu), uchar((b.z >> 8) & 0xFFu), uchar(b.z & 0xFFu));
                    short3 c7 = rgb_to_ycocg(uchar((b.w >> 16) & 0xFFu), uchar((b.w >> 8) & 0xFFu), uchar(b.w & 0xFFu));
                    sy  += int(c0.x) + int(c1.x) + int(c2.x) + int(c3.x) + int(c4.x) + int(c5.x) + int(c6.x) + int(c7.x);
                    sco += int(c0.y) + int(c1.y) + int(c2.y) + int(c3.y) + int(c4.y) + int(c5.y) + int(c6.y) + int(c7.y);
                    scg += int(c0.z) + int(c1.z) + int(c2.z) + int(c3.z) + int(c4.z) + int(c5.z) + int(c6.z) + int(c7.z);
                }
                cnt = int((y1 - y0) * 8u);
            } else {
                for (uint yy = y0; yy < y1; ++yy) {
                    uint row = yy * u.width;
                    for (uint xx = x0; xx < x1; ++xx) {
                        uint bgr = bgr_src[row + xx];
                        short3 ycc = rgb_to_ycocg(uchar((bgr >> 16) & 0xFFu), uchar((bgr >> 8) & 0xFFu), uchar(bgr & 0xFFu));
                        sy += int(ycc.x);
                        sco += int(ycc.y);
                        scg += int(ycc.z);
                        cnt += 1;
                    }
                }
            }
        } else {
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
        }
        tg_by[i]  = short(clamp((sy + cnt / 2) / cnt, 0, 255) - 128);
        tg_bco[i] = short(clamp(div_round_i32(sco, cnt), -255, 255));
        tg_bcg[i] = short(clamp(div_round_i32(scg, cnt), -255, 255));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int q_c = max(u.qstep, 4);
    int q_cc = max(u.chroma_qstep, 4);
    int off_y = -1, off_co = -1, off_cg = -1;
    float dummy_bits = 0.0f, dummy_sse = 0.0f;

    // Y
    bool nz_y = tg_quantize_rdoq_cg_t<8u, true>(
        tg_by, TX_DCT_DCT, q_c, false, u.lambda, lut,
        tg_q, tg_raw, tg_raw, tg_rec, tg_mag, dummy_bits, dummy_sse, tid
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

    bool lf_coarse_c = ((u.enable_flags & EF_COMPACT_SYNC) != 0u)
                    || (((u.enable_flags & EF_CHROMA_LF_ONLY) != 0u) && (u.qstep >= 320));

    // Co
    bool nz_co = tg_quantize_rdoq_cg_t<8u, true>(
        tg_bco, TX_DCT_DCT, q_cc, true, u.lambda / W_CO, lut,
        tg_q, tg_raw, tg_raw, tg_rec, tg_mag, dummy_bits, dummy_sse, tid, lf_coarse_c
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
    bool nz_cg = tg_quantize_rdoq_cg_t<8u, true>(
        tg_bcg, TX_DCT_DCT, q_cc, true, u.lambda / W_CG, lut,
        tg_q, tg_raw, tg_raw, tg_rec, tg_mag, dummy_bits, dummy_sse, tid, lf_coarse_c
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
    device atomic_uint* indirect [[buffer(15)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint sb_idx = wl_sb32_split[tgid];
    uint sby = sb_idx / u.sb_cols;
    uint sbx = sb_idx % u.sb_cols;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;

    // Exact 8,192 B TG memory (single-SIMD TG=32 -> 0 cross-SIMD barriers!)
    threadgroup short tg_a[1024];
    threadgroup short tg_b[1024];
    threadgroup int   tg_raw[1024];

    bool eligible = ((u.enable_flags & EF_LOSSLESS) == 0u)
                 && (x0 + 32u <= u.width)
                 && (y0 + 32u <= u.height);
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
    if (eligible && u.is_key == 0u && !sb32_is_refining(sb32_dec[sb_idx], u)) {
        device const uint* cur_bgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
        device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
        device const uint* gold_bgr  = src_bgr_ro(src_bgr_dpb, u.golden_src_idx, u);
        bool chk_g = (u.has_golden != 0u) && ((u.enable_flags & EF_GOLDEN) != 0u);
        for (uint q = 0u; q < 4u && eligible; ++q) {
            uint qx0 = x0 + (q & 1u) * 16u;
            uint qy0 = y0 + (q >> 1) * 16u;
            if (tg_rect_exact_match_bgr_mt<32u>(cur_bgr, prev0_bgr, u.width, u.height, qx0, qy0, 16u, 16u, 0, 0, nullptr, tid)) {
                eligible = false;
            } else if (chk_g && tg_rect_exact_match_bgr_mt<32u>(cur_bgr, gold_bgr, u.width, u.height, qx0, qy0, 16u, 16u, 0, 0, nullptr, tid)) {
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
                    push_wl_mb16_active(wl_mb16_active, counters, indirect, mi, false);
                }
            }
        }
        return;
    }

    tg_read_block_plane<32u>(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 32u, tg_a, tid);
    bool dense_ui = false;
    bool bimodal_ui = tg_is_bimodal_ui_32(tg_a, tid, &dense_ui);
    bool effort_fast = (u.enable_flags & EF_EFFORT_FAST) != 0u;
    bool effort_fastest = (u.enable_flags & EF_EFFORT_FASTEST) != 0u;
    bool allow_homog_fastest = effort_fastest
                            && ((u.enable_flags & EF_SUB420_ONLY) != 0u)
                            && (u.qstep >= 8)
                            && !bimodal_ui
                            && !dense_ui;
    bool compact_sync_key = (u.is_key != 0u) && ((u.enable_flags & EF_COMPACT_SYNC) != 0u);
    bool high_q_key = compact_sync_key || ((u.is_key != 0u) && (u.qstep >= 550));
    if (effort_fastest && (bimodal_ui || dense_ui) && !high_q_key && u.qstep <= 240) {
        if (tid == 0u) {
            for (uint my = 0u; my < 2u; ++my) {
                uint by_m = sby * 4u + my * 2u;
                if (by_m >= u.bh) continue;
                for (uint mx = 0u; mx < 2u; ++mx) {
                    uint bx_m = sbx * 4u + mx * 2u;
                    if (bx_m >= u.bw) continue;
                    uint mi = (by_m >> 1) * u.mb_cols + (bx_m >> 1);
                    push_wl_mb16_active(wl_mb16_active, counters, indirect, mi, false);
                }
            }
        }
        return;
    }
    uint win_mode = INTRA_COARSE_SMOOTH;
    float best_yc = 0.0f;
    bool have_yc = false;
    float mode32_bits = sym_cost(lut, CTX_SB32_MODE, 6u);
    if (!compact_sync_key) {
        uint csads[6];
        tg_coarse_6mode_sad_mt<32u>(tg_a, coarse_y, u.bw, u.bh, x0, y0, 32u, csads, nullptr, tid);
        uint best_m = INTRA_COARSE_SMOOTH;
        uint best_sad = 0xFFFFFFFFu;
        uint smooth_sad = csads[INTRA_COARSE_SMOOTH];
        uint flat_sad = csads[INTRA_COARSE_FLAT];
        for (uint m = 0u; m < 6u; ++m) {
            if (csads[m] < best_sad) { best_sad = csads[m]; best_m = m; }
        }
        uint cands[2];
        uint n_cands = effort_fast ? 1u : 2u;
        if (best_m == INTRA_COARSE_FLAT || best_m == INTRA_COARSE_SMOOTH) {
            uint other_m = (best_m == INTRA_COARSE_FLAT) ? INTRA_COARSE_SMOOTH : INTRA_COARSE_FLAT;
            uint other_sad = (best_m == INTRA_COARSE_FLAT) ? smooth_sad : flat_sad;
            cands[0] = best_m; cands[1] = other_m;
            if (best_sad * 10u <= other_sad * 9u) n_cands = 1u;
        } else {
            cands[0] = best_m; cands[1] = INTRA_COARSE_SMOOTH;
            if (best_sad * 10u <= smooth_sad * 9u) n_cands = 1u;
        }

        // Pick winning mode via Y-only single-SIMD fast probe AND early-reject high-cost SBs BEFORE full 32x32 RDOQ!
        win_mode = cands[0];
        uint probe_n = (n_cands == 2u)
            ? 2u
            : ((!effort_fast && float(best_sad) > u.q_px * 1024.0f * 1.15f) ? 1u : 0u);
        if (probe_n > 0u) {
            best_yc = 1e30f;
            have_yc = true;
            #pragma clang loop unroll(disable)
            for (uint ci = 0u; ci < probe_n; ++ci) {
                uint mode = cands[ci];
                tg_predict_coarse_block<32u>(coarse_y, u.bw, u.bh, 0u, x0, y0, 32u, mode, tg_b, tid);
                for (uint i = tid; i < 1024u; i += 32u) tg_b[i] = short(int(tg_a[i]) - int(tg_b[i]));
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float yb = 0.0f, yd = 0.0f;
                tg_quantize_fast_probe_mt<32u, 32u>(tg_b, TX_DCT_DCT, u.qstep, false, u.lambda, lut, tg_raw, tg_raw, nullptr, yb, yd, tid);
                float yc = yd + u.lambda * (mode32_bits + sym_cost(lut, CTX_INTRA_EVEN, mode) + yb);
                if (yc < best_yc) {
                    best_yc = yc;
                    win_mode = mode;
                }
            }
        }
    }
    if (!high_q_key && have_yc && best_yc >= 0.72f * u.q_px * u.q_px * 1024.0f) {
        if (tid == 0u) {
            for (uint my = 0u; my < 2u; ++my) {
                uint by_m = sby * 4u + my * 2u;
                if (by_m >= u.bh) continue;
                for (uint mx = 0u; mx < 2u; ++mx) {
                    uint bx_m = sbx * 4u + mx * 2u;
                    if (bx_m >= u.bw) continue;
                    uint mi = (by_m >> 1) * u.mb_cols + (bx_m >> 1);
                    push_wl_mb16_active(wl_mb16_active, counters, indirect, mi, false);
                }
            }
        }
        return;
    }

    // Single-pass exact coarse pred -> write pred to cur_recon -> exact Parseval RDOQ!
    float intra_hdr_bits = mode32_bits + sym_cost(lut, CTX_INTRA_EVEN, win_mode);
    float intra_split_mul = (!bimodal_ui && !dense_ui && effort_fastest)
        ? 2.40f
        : ((!bimodal_ui && !dense_ui && effort_fast) ? 1.55f : 0.65f);
    float split_ceiling = high_q_key
        ? 1e30f
        : max(intra_split_mul * u.q_px * u.q_px * 1024.0f, u.lambda * 24.0f + 1.0f);
    float dummy_nr = 0.0f;
    bool dummy_skip = false;
    bool dummy_drift = false;
    float q_sse_y[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    ResidResult best_rr = tg_encode_resid_32_write_pred_rdoq_mt<true, 32u>(
        cur_ycc, recon_dpb, coarse_y, coarse_co, coarse_cg,
        x0, y0, win_mode, 0, 0, true, false, 1e30f, intra_hdr_bits, split_ceiling, 1e30f,
        u, lut, counters, coeff_pool, tg_a, tg_b, tg_raw, dummy_nr, dummy_skip, dummy_drift, q_sse_y, tid, bimodal_ui || (effort_fast && dense_ui), allow_homog_fastest
    );
    float best_cost32 = dummy_skip ? 1e30f : (best_rr.sse + u.lambda * (intra_hdr_bits + best_rr.bits));

    float min_q = min(min(q_sse_y[0], q_sse_y[1]), min(q_sse_y[2], q_sse_y[3]));
    float max_q = max(max(q_sse_y[0], q_sse_y[1]), max(q_sse_y[2], q_sse_y[3]));
    bool uniform_key = !bimodal_ui
                    && (u.is_key != 0u)
                    && (max_q <= min_q * 2.2f + u.lambda * 24.0f)
                    && (best_cost32 < 0.52f * u.q_px * u.q_px * 1024.0f);
    bool quad_homog_intra = (max_q <= min_q * 2.8f + u.lambda * 64.0f);
    bool fast_intra_accept = effort_fast
                          && (u.qstep > 4)
                          && !bimodal_ui
                          && !dense_ui
                          && quad_homog_intra
                          && ((best_cost32 < (effort_fastest ? 2.20f : 1.35f) * u.q_px * u.q_px * 1024.0f)
                              || (allow_homog_fastest && !dummy_skip));
    bool accept_32 = false;
    if (high_q_key || best_cost32 <= u.lambda * 22.0f || uniform_key || fast_intra_accept) {
        accept_32 = true;
    } else if (best_cost32 < 0.65f * u.q_px * u.q_px * 1024.0f) {
        // Fast single-SIMD Parseval 4x16x16 split probe using slices of tg_a/tg_b/tg_raw!
        threadgroup short* sy16  = tg_a;
        threadgroup short* sco16 = tg_a + 256;
        threadgroup short* scg16 = tg_a + 512;
        threadgroup short* res16 = tg_a + 768;
        threadgroup short* py16  = tg_b;
        threadgroup short* pco16 = tg_b + 256;
        threadgroup short* pcg16 = tg_b + 512;
        threadgroup short* q16   = tg_b + 768;
        threadgroup short* bq16  = (threadgroup short*)(tg_raw + 512);
        threadgroup short* sm16  = (threadgroup short*)(tg_raw + 640);

        float split_cost = u.lambda * sym_cost(lut, CTX_SB32_MODE, 3u);
        float min_q16_k = min(sym_cost(lut, CTX_MB16_MODE, 3u), sym_cost(lut, CTX_MB16_MODE, 2u) + 2.0f);
        float min_q16 = u.lambda * ((u.is_key != 0u) ? min_q16_k : min(min_q16_k, sym_cost(lut, CTX_MB16_MODE, 0u)));
        bool force_accept32 = false;
        #pragma clang loop unroll(disable)
        for (uint q_idx = 0u; q_idx < 4u && !force_accept32; ++q_idx) {
            uint my = q_idx >> 1, mx = q_idx & 1u;
            uint rem = 4u - q_idx;
            if (best_cost32 <= (split_cost + float(rem) * min_q16) * 1.02f) {
                force_accept32 = true;
            } else {
                uint qx0 = x0 + mx * 16u;
                uint qy0 = y0 + my * 16u;
                tg_read_block_plane<32u>(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, qx0, qy0, 16u, sy16, tid);
                tg_read_block_plane<32u>(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, qx0, qy0, 16u, sco16, tid);
                tg_read_block_plane<32u>(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, qx0, qy0, 16u, scg16, tid);

                short3 sc; float ssse; bool s_fast_ok, s_rd_ok;
                tg_mean_color_16_flat_mt<32u>(sy16, sco16, scg16, sc, ssse, s_fast_ok, s_rd_ok, tid);
                float qbest = s_rd_ok
                    ? (ssse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 3u) + cost_solid_color_lut(lut, sc.x, sc.y, sc.z)))
                    : 1e30f;
                if (!high_q_key && (bimodal_ui || u.qstep <= 180)) {
                    qbest = min(qbest, tg_mb16_split8_ui_proxy_32(sy16, sco16, scg16, u.lambda, sym_cost(lut, CTX_MB16_MODE, 4u), tid, false, effort_fast));
                }
                if (u.is_key == 0u) {
                    tg_read_block_plane<32u>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, qx0, qy0, 16u, py16, tid);
                    tg_read_block_plane<32u>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, qx0, qy0, 16u, pco16, tid);
                    tg_read_block_plane<32u>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, qx0, qy0, 16u, pcg16, tid);
                    float sse0 = tg_plane_sse3_mt<32u>(sy16, py16, sco16, pco16, scg16, pcg16, 256u, nullptr, tid);
                    qbest = min(qbest, sse0 + u.lambda * sym_cost(lut, CTX_MB16_MODE, 0u));
                }
                if (qbest > u.lambda * 8.0f) {
                    tg_predict_coarse_block<32u>(coarse_y,  u.bw, u.bh, 0u, qx0, qy0, 16u, INTRA_COARSE_SMOOTH, py16,  tid);
                    tg_predict_coarse_block<32u>(coarse_co, u.bw, u.bh, 1u, qx0, qy0, 16u, INTRA_COARSE_SMOOTH, pco16, tid);
                    tg_predict_coarse_block<32u>(coarse_cg, u.bw, u.bh, 2u, qx0, qy0, 16u, INTRA_COARSE_SMOOTH, pcg16, tid);
                    ResidResult ir = tg_encode_resid_16_mt<true, 32u>(
                        sy16, sco16, scg16, py16, pco16, pcg16, true, false, u, lut, counters, coeff_pool,
                        res16, q16, bq16, sm16, tg_raw, tg_raw, nullptr, tid
                    );
                    qbest = min(qbest, ir.sse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 2u) + 2.0f + ir.bits));
                }
                split_cost += qbest;
            }
        }
        accept_32 = force_accept32 || (best_cost32 <= split_cost * 1.02f);
    }

    if (accept_32) {
        tg_reconstruct_32_add_from_pool_mt<32u>(recon_dpb, coeff_pool, x0, y0, best_rr, u, tg_a, tg_b, tg_raw, tid);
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
                    push_wl_mb16_active(wl_mb16_active, counters, indirect, mi, false);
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
    device atomic_uint* indirect [[buffer(4)]],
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
            push_wl_mb16_active(wl_mb16_active, counters, indirect, mi, true);
        }
    }
}

// ============================================================================================
// PASS 2B: MB16 & B8 Parallel Evaluation
// ============================================================================================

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
    device atomic_uint* indirect [[buffer(15)]],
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

    // Exact 4,096 B TG memory -> 8 TGs/core x 1 SIMD = 8 SIMDs/core (+60% occupancy!)
    static_assert(MB16_TG == 32u, "MB16_TG must be single-SIMD (32) for zero-tg_red 4,096 B layout");
    threadgroup short tg_sy[256], tg_sco[256], tg_scg[256];
    threadgroup short tg_py[256], tg_pco[256], tg_pcg[256];
    threadgroup int   tg_raw[256];
    threadgroup uint*  tg_red   = nullptr;
    threadgroup short* tg_small = (threadgroup short*)(tg_raw + 192); // [64], disjoint from 8x8 tg_raw[0..63]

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
        any_ibc_cand = tg_reduce_any<MB16_TG>(flag != 0u, tg_red, tid);
    }

    // 1. Inter exact matches (SkipZero / SkipGolden / exact-int global_mv)
    if (u.is_key == 0u && (u.enable_flags & EF_REFINE_PASS) == 0u) {
        device const uint* cur_bgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
        device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
        if (tg_rect_exact_match_bgr_mt<MB16_TG>(cur_bgr, prev0_bgr, u.width, u.height, x0, y0, 16u, 16u, 0, 0, tg_red, tid)
            && (u.qstep <= GHOST_CHECK_QSTEP
                || recon_false_edges<MB16_TG, 16u>(ycc_plane_ro(cur_ycc, 0u, u), recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u),
                                                   u.width, u.height, x0, y0, tg_red, tid) <= FALSE_EDGE_REPAINT * 0.5f)) {
            tg_copy_rect_recon<MB16_TG>(recon_dpb, u.prev0_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 16u, u, tid);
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
            if (tg_rect_exact_match_bgr_mt<MB16_TG>(cur_bgr, gold_bgr, u.width, u.height, x0, y0, 16u, 16u, 0, 0, tg_red, tid)) {
                tg_copy_rect_recon<MB16_TG>(recon_dpb, u.golden_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 16u, u, tid);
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
            bool decided = false; // The loop's one exit: see "Loop exits" at the top of this file.
            for (uint gi = 0u; gi < u.num_gmvs && !decided; ++gi) {
                GpuGlobalMv g = u.gmvs[gi];
                if ((int(g.gx_q) & 3) == 0 && (int(g.gy_q) & 3) == 0) {
                    device const uint* rbgr = src_bgr_ro(src_bgr_dpb, u.slot_src_idx[g.ridx], u);
                    if (tg_rect_exact_match_bgr_mt<MB16_TG>(cur_bgr, rbgr, u.width, u.height, x0, y0, 16u, 16u, int(g.gx_q) >> 2, int(g.gy_q) >> 2, tg_red, tid)) {
                        uint max_r = (y0 < u.height) ? min(16u, u.height - y0) : 0u;
                        uint max_c = (x0 < u.width)  ? min(16u, u.width - x0)  : 0u;
                        int ix = int(x0) + (int(g.gx_q) >> 2);
                        int iy = int(y0) + (int(g.gy_q) >> 2);
                        bool vec_ok = (max_c == 16u) && ((u.width & 3u) == 0u) && ((x0 & 3u) == 0u)
                                   && (ix >= 0) && (iy >= 0)
                                   && (uint(ix) + 16u <= u.width) && (uint(iy) + max_r <= u.height);
                        if (vec_ok) {
                            uint w4 = u.width >> 2, x4 = x0 >> 2;
                            uint uix = uint(ix), uiy = uint(iy);
                            uint total4 = max_r << 2;
                            bool src_aligned = ((uix & 3u) == 0u);
                            for (uint pl = 0u; pl < 3u; ++pl) {
                                device const short* sp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                                device short4* dp4 = (device short4*)recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                                if (src_aligned) {
                                    device const short4* sp4 = (device const short4*)sp;
                                    uint sx4 = uix >> 2;
                                    for (uint i = tid; i < total4; i += MB16_TG) {
                                        uint r = i >> 2, c4 = i & 3u;
                                        dp4[(y0 + r) * w4 + (x4 + c4)] = sp4[(uiy + r) * w4 + (sx4 + c4)];
                                    }
                                } else {
                                    for (uint i = tid; i < total4; i += MB16_TG) {
                                        uint r = i >> 2, c4 = i & 3u;
                                        uint sidx = (uiy + r) * u.width + (uix + (c4 << 2));
                                        dp4[(y0 + r) * w4 + (x4 + c4)] = short4(sp[sidx], sp[sidx + 1u], sp[sidx + 2u], sp[sidx + 3u]);
                                    }
                                }
                            }
                        } else {
                            uint total = max_r * max_c;
                            for (uint pl = 0u; pl < 3u; ++pl) {
                                device const short* sp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                                device short* dp = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                                for (uint i = tid; i < total; i += MB16_TG) {
                                    int r = int(i / max_c), c = int(i % max_c);
                                    dp[(y0 + uint(r)) * u.width + (x0 + uint(c))] = short(sample_clamped(sp, int(u.width), int(u.height), ix + c, iy + r));
                                }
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
                        decided = true;
                    }
                }
            }
            if (decided) return;
        }
    }

    // 2. Solid16 fast-accept + single cur_ycc load into TG memory (0 redundant cur_ycc DRAM reads!)
    if (any_ibc_cand) {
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
                    bump_indirect_1(indirect, IND_B8_PASS2B);
                }
            }
        }
        return;
    }

    bool lossless = (u.enable_flags & EF_LOSSLESS) != 0u;
    short3 solid_col;
    float solid_sse;
    bool solid_fast_ok = false, solid_rd_ok = false;
    if (full_16) {
        tg_read_block_plane<MB16_TG>(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 16u, tg_sy, tid);
        tg_read_block_plane<MB16_TG>(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 16u, tg_sco, tid);
        tg_read_block_plane<MB16_TG>(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 16u, tg_scg, tid);
        tg_mean_color_16_flat_mt<MB16_TG>(tg_sy, tg_sco, tg_scg, solid_col, solid_sse, solid_fast_ok, solid_rd_ok, tid);
    } else {
        tg_mean_color_rect_flat_mt<MB16_TG>(cur_ycc, x0, y0, 16u, 16u, u, solid_col, solid_sse, solid_fast_ok, solid_rd_ok, tid);
    }
    if (solid_fast_ok && (lossless ? (solid_sse == 0.0f) : (solid_sse <= min(u.lambda * 2.5f, 16.0f)))) {
        tg_fill_solid_recon<MB16_TG>(recon_dpb, u.cur_recon_idx, x0, y0, 16u, solid_col.x, solid_col.y, solid_col.z, u, tid);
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

    if (lossless && full_16 && u.is_key == 0u) {
        tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, x0, y0, 16u, tg_py, tid);
        tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, x0, y0, 16u, tg_pco, tid);
        tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, x0, y0, 16u, tg_pcg, tid);
        if (tg_plane_sse3_mt<MB16_TG>(tg_sy, tg_py, tg_sco, tg_pco, tg_scg, tg_pcg, 256u, tg_red, tid) == 0.0f) {
            tg_copy_rect_recon<MB16_TG>(recon_dpb, u.prev0_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 16u, u, tid);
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
    }

    // If partial edge MB16 or lossless non-skip/non-solid MB16 -> Split8 immediately!
    if (!full_16 || lossless) {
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
                    bump_indirect_1(indirect, IND_B8_PASS2B);
                }
            }
        }
        return;
    }

    // 3. Full 16x16 multi-SIMD fast-probe mode selection
    bool effort_fast = (u.enable_flags & EF_EFFORT_FAST) != 0u;
    bool effort_fastest = (u.enable_flags & EF_EFFORT_FASTEST) != 0u;
    uchar best_kind = solid_rd_ok ? MB16_SOLID : MB16_UNDECIDED;
    uchar best_param = 0u;
    uchar best_has_resid = 0u;
    short best_mv_dx = 0, best_mv_dy = 0;
    uint best_ridx = 0u;
    int best_vx = 0, best_vy = 0;
    ResidResult best_rr;
    best_rr.tx_y = 0u; best_rr.split_4x4 = 0u; best_rr.chroma_mode = 0u; best_rr._pad = 0u;
    best_rr.off_y[0] = -1; best_rr.off_y[1] = -1; best_rr.off_y[2] = -1; best_rr.off_y[3] = -1;
    best_rr.off_co = -1; best_rr.off_cg = -1; best_rr.sse = solid_sse; best_rr.bits = 0.0f;

    float best_cost = solid_rd_ok
        ? (solid_sse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 3u) + cost_solid_color_lut(lut, solid_col.x, solid_col.y, solid_col.z)))
        : 1e30f;

    float fast_ui_split = (effort_fast && u.qstep > 4)
        ? tg_mb16_split8_ui_proxy_32(tg_sy, tg_sco, tg_scg, u.lambda, sym_cost(lut, CTX_MB16_MODE, 4u), tid, true, true)
        : 1e30f;
    bool fast_bimodal_split = effort_fastest && (fast_ui_split < 1e29f) && (u.qstep <= 240);
    // A smooth block that inter can't match goes straight to pass 3A: the 8x8 search usually ends up deferring it anyway.
    bool defer_smooth_16 = (u.qstep > GHOST_CHECK_QSTEP) && (u.is_key == 0u) && !has_coarse
                        && !(fast_ui_split < 1e29f)
                        && tg_is_smooth_16_32(tg_sy, tg_sco, tg_scg, tid);

    bool inter_ok = true;
    uint mb_inter_mv_base = 0u, mb_inter_ridx = 0u;
    int mb_inter_dx = 0, mb_inter_dy = 0, mb_inter_vx = 0, mb_inter_vy = 0;
    float mb_inter_mv_bits = 0.0f;
    uint mb_coarse_mode = INTRA_COARSE_SMOOTH;

    // Single lexical `tg_encode_resid_16_mt<true, MB16_TG>` site across Inter16, Coarse Intra16, and !has_coarse proxy!
    #pragma clang loop unroll(disable)
    for (uint m_stage = 0u; m_stage < 3u; ++m_stage) {
        bool run_r16 = false;
        bool r16_intra = false;
        bool r16_y_pre = false;
        float r16_yb = 0.0f, r16_yd = 0.0f;

        if (m_stage == 0u) {
            if (u.is_key == 0u) {
                // SkipZero
                tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, x0, y0, 16u, tg_py, tid);
                tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, x0, y0, 16u, tg_pco, tid);
                tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, x0, y0, 16u, tg_pcg, tid);
                float sse0 = tg_plane_sse3_mt<MB16_TG>(tg_sy, tg_py, tg_sco, tg_pco, tg_scg, tg_pcg, 256u, tg_red, tid);
                float cost0 = sse0 + u.lambda * sym_cost(lut, CTX_MB16_MODE, 0u)
                    + (u.qstep > GHOST_CHECK_QSTEP ? FALSE_EDGE_WEIGHT * tg_false_edges<MB16_TG, 16u>(tg_sy, tg_py, tg_red, tid) : 0.0f);
                if (cost0 < best_cost) {
                    best_cost = cost0; best_kind = MB16_SKIP_ZERO; best_has_resid = 0u;
                }

                // SkipGolden
                if (u.has_golden != 0u && (u.enable_flags & EF_GOLDEN) != 0u && best_cost > u.lambda * 10.0f) {
                    tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.golden_recon_idx, 0u, u), u.width, u.height, x0, y0, 16u, tg_py, tid);
                    tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.golden_recon_idx, 1u, u), u.width, u.height, x0, y0, 16u, tg_pco, tid);
                    tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.golden_recon_idx, 2u, u), u.width, u.height, x0, y0, 16u, tg_pcg, tid);
                    float sseg = tg_plane_sse3_mt<MB16_TG>(tg_sy, tg_py, tg_sco, tg_pco, tg_scg, tg_pcg, 256u, tg_red, tid);
                    float costg = sseg + u.lambda * sym_cost(lut, CTX_MB16_MODE, 5u)
                        + (u.qstep > GHOST_CHECK_QSTEP ? FALSE_EDGE_WEIGHT * tg_false_edges<MB16_TG, 16u>(tg_sy, tg_py, tg_red, tid) : 0.0f);
                    if (costg < best_cost) {
                        best_cost = costg; best_kind = MB16_SKIP_GOLDEN; best_has_resid = 0u;
                    }
                }

                float uncorr16_qpx2 = min(u.q_px * u.q_px, 196.0f);
                bool skip_uncorr_inter16 = effort_fastest
                    && !has_globals
                    && ((has_coarse && (sse0 > max(256.0f * 225.0f, 3.5f * uncorr16_qpx2 * 256.0f + 12000.0f)))
                        || (fast_bimodal_split && sse0 > fast_ui_split * 3.0f));
                if (best_cost > u.lambda * 10.0f && !skip_uncorr_inter16) {
                    tg_search_motion_mt<MB16_TG>(tg_sy, recon_dpb, x0, y0, 16u, u, lut, tg_raw, tg_red, -1, 1e30f, mb_inter_mv_base, mb_inter_dx, mb_inter_dy, mb_inter_ridx, mb_inter_vx, mb_inter_vy, tid);
                    #pragma clang loop unroll(disable)
                    for (uint pl = 0u; pl < 3u; ++pl) {
                        device const short* rp = recon_plane_ro(recon_dpb, u.slot_recon_idx[mb_inter_ridx], pl, u);
                        threadgroup short* dst_p = (pl == 0u) ? tg_py : ((pl == 1u) ? tg_pco : tg_pcg);
                        tg_mc_block_qpel_fast<MB16_TG>(rp, u.width, u.height, x0, y0, 16u, mb_inter_vx, mb_inter_vy, pl, dst_p, tid);
                    }
                    mb_inter_mv_bits = sym_cost(lut, CTX_MB16_MODE, 1u) + cost_mv_spec_lut(lut, mb_inter_mv_base, mb_inter_dx, mb_inter_dy, has_globals);
                    float sse_nr = tg_plane_sse3_mt<MB16_TG>(tg_sy, tg_py, tg_sco, tg_pco, tg_scg, tg_pcg, 256u, tg_red, tid);
                    float cost_nr = sse_nr + u.lambda * (mb_inter_mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u))
                        + (u.qstep > GHOST_CHECK_QSTEP ? FALSE_EDGE_WEIGHT * tg_false_edges<MB16_TG, 16u>(tg_sy, tg_py, tg_red, tid) : 0.0f);
                    if (cost_nr < best_cost) {
                        best_cost = cost_nr; best_kind = MB16_INTER; best_param = uchar(mb_inter_mv_base);
                        best_has_resid = 0u; best_mv_dx = short(mb_inter_dx); best_mv_dy = short(mb_inter_dy);
                        best_ridx = mb_inter_ridx; best_vx = mb_inter_vx; best_vy = mb_inter_vy;
                    }
                    if (sse_nr > u.lambda * 2.5f && !fast_bimodal_split) {
                        run_r16 = true;
                        r16_intra = false;
                    }
                }
            }
        } else if (m_stage == 1u) {
            if (has_coarse && best_cost > u.lambda * 10.0f && !fast_bimodal_split) {
                uint csads[6];
                tg_coarse_6mode_sad_mt<MB16_TG>(tg_sy, coarse_y, u.bw, u.bh, x0, y0, 16u, csads, tg_red, tid);
                uint best_m = INTRA_COARSE_SMOOTH;
                uint best_sad = 0xFFFFFFFFu;
                uint smooth_sad = csads[INTRA_COARSE_SMOOTH];
                uint flat_sad = csads[INTRA_COARSE_FLAT];
                for (uint m = 0u; m < 6u; ++m) {
                    if (csads[m] < best_sad) { best_sad = csads[m]; best_m = m; }
                }
                uint cands[2];
                uint n_cands = effort_fast ? 1u : 2u;
                if (best_m == INTRA_COARSE_FLAT || best_m == INTRA_COARSE_SMOOTH) {
                    uint other_m = (best_m == INTRA_COARSE_FLAT) ? INTRA_COARSE_SMOOTH : INTRA_COARSE_FLAT;
                    uint other_sad = (best_m == INTRA_COARSE_FLAT) ? smooth_sad : flat_sad;
                    cands[0] = best_m; cands[1] = other_m;
                    if (best_sad * 10u <= other_sad * 9u) n_cands = 1u;
                } else {
                    cands[0] = best_m; cands[1] = INTRA_COARSE_SMOOTH;
                    if (best_sad * 10u <= smooth_sad * 9u) n_cands = 1u;
                }
                mb_coarse_mode = cands[0];
                if (n_cands == 2u) {
                    float best_yc = 1e30f;
                    #pragma clang loop unroll(disable)
                    for (uint ci = 0u; ci < 2u; ++ci) {
                        uint mode = cands[ci];
                        tg_predict_coarse_block<MB16_TG>(coarse_y, u.bw, u.bh, 0u, x0, y0, 16u, mode, tg_py, tid);
                        for (uint i = tid; i < 256u; i += MB16_TG) tg_py[i] = short(int(tg_sy[i]) - int(tg_py[i]));
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float yb = 0.0f, yd = 0.0f;
                        tg_quantize_fast_probe_mt<16u, MB16_TG>(tg_py, TX_DCT_DCT, u.qstep, false, u.lambda, lut, tg_raw, tg_raw, tg_red, yb, yd, tid);
                        float yc = yd + u.lambda * (sym_cost(lut, CTX_INTRA_EVEN, mode) + yb);
                        if (yc < best_yc) { best_yc = yc; mb_coarse_mode = mode; r16_yb = yb; r16_yd = yd; }
                    }
                    r16_y_pre = true;
                }
                if (!r16_y_pre) tg_predict_coarse_block<MB16_TG>(coarse_y, u.bw, u.bh, 0u, x0, y0, 16u, mb_coarse_mode, tg_py, tid);
                tg_predict_coarse_block<MB16_TG>(coarse_co, u.bw, u.bh, 1u, x0, y0, 16u, mb_coarse_mode, tg_pco, tid);
                tg_predict_coarse_block<MB16_TG>(coarse_cg, u.bw, u.bh, 2u, x0, y0, 16u, mb_coarse_mode, tg_pcg, tid);
                run_r16 = true;
                r16_intra = true;
            }
        } else {
            bool is_triv_now = (best_kind == MB16_SKIP_ZERO) || (best_kind == MB16_SKIP_GOLDEN)
                            || (best_kind == MB16_SOLID && solid_sse == 0.0f)
                            || (best_kind == MB16_INTER && best_has_resid == 0u);
            if (!effort_fast && !has_coarse && !is_triv_now && best_cost > u.lambda * 14.0f) {
                for (uint i = tid; i < 256u; i += MB16_TG) {
                    tg_py[i] = solid_col.x; tg_pco[i] = solid_col.y; tg_pcg[i] = solid_col.z;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                run_r16 = true;
                r16_intra = true;
            }
        }

        if (!run_r16) continue;
        ResidResult rr = tg_encode_resid_16_mt<true, MB16_TG>(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, r16_intra, false, u, lut, counters, coeff_pool,
            tg_py, nullptr, nullptr, tg_small, tg_raw, tg_raw, tg_red, tid, r16_y_pre, r16_yb, r16_yd
        );
        if (m_stage == 0u) {
            float cost_r = rr.sse + u.lambda * (mb_inter_mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits)
                + (u.qstep > GHOST_CHECK_QSTEP ? FALSE_EDGE_WEIGHT * tg_false_edges<MB16_TG, 16u>(tg_sy, tg_py, tg_red, tid) : 0.0f);
            if (cost_r < best_cost) {
                best_cost = cost_r; best_kind = MB16_INTER; best_param = uchar(mb_inter_mv_base);
                best_has_resid = 1u; best_mv_dx = short(mb_inter_dx); best_mv_dy = short(mb_inter_dy);
                best_ridx = mb_inter_ridx; best_vx = mb_inter_vx; best_vy = mb_inter_vy;
            }
        } else if (m_stage == 1u) {
            float bits = sym_cost(lut, CTX_MB16_MODE, 2u) + sym_cost(lut, CTX_INTRA_EVEN, mb_coarse_mode) + rr.bits;
            float cost = rr.sse + u.lambda * bits;
            if (cost < best_cost) {
                best_cost = cost; best_kind = MB16_INTRA; best_param = uchar(mb_coarse_mode);
                best_has_resid = 1u;
            }
        } else {
            float intra_proxy = rr.sse + u.lambda * (sym_cost(lut, CTX_MB16_MODE, 2u) + 2.5f + rr.bits);
            inter_ok = (best_cost <= intra_proxy * 1.03f);
        }
    }

    // 4. ZERO-DRAM-READ 4x8x8 split check
    bool is_trivial = (best_kind == MB16_SKIP_ZERO) || (best_kind == MB16_SKIP_GOLDEN)
                   || (best_kind == MB16_SOLID && solid_sse == 0.0f)
                   || (best_kind == MB16_INTER && best_has_resid == 0u);

    float min_q8 = (u.is_key != 0u)
        ? (u.lambda * min(
            sym_cost(lut, CTX_B8_MODE, 2u) + 2.5f + sym_cost(lut, CTX_SPLIT_4X4, 0u)
                + min(sym_cost(lut, CTX_TX_INTRA, TX_DCT_DCT), sym_cost(lut, CTX_TX_INTRA, TX_IDTX))
                + min(sym_cost(lut, CTX_CBP_Y, 0u), sym_cost(lut, CTX_CBP_Y, 1u) + 2.8f)
                + min(sym_cost(lut, CTX_CHROMA_MODE, CHROMA_ZERO), min(sym_cost(lut, CTX_CHROMA_MODE, CHROMA_SUB420), sym_cost(lut, CTX_CHROMA_MODE, CHROMA_FULL444))),
            sym_cost(lut, CTX_B8_MODE, 5u) + 16.0f
          ))
        : (u.lambda * min(
            min(sym_cost(lut, CTX_B8_MODE, 0u), sym_cost(lut, CTX_B8_MODE, 1u)),
            min(sym_cost(lut, CTX_B8_MODE, 2u) + 2.5f, sym_cost(lut, CTX_B8_MODE, 5u) + 16.0f)
          ));
    float min_split16 = u.lambda * sym_cost(lut, CTX_MB16_MODE, 4u) + 4.0f * min_q8;

    bool accept_16 = false;
    if (!inter_ok) {
        accept_16 = false;
    } else if ((is_trivial && (!fast_bimodal_split || best_cost <= fast_ui_split * 1.02f))
               || best_cost <= u.lambda * 14.0f
               || best_cost <= min_split16 * 1.02f) {
        accept_16 = true;
    } else if (effort_fast && u.qstep > 4) {
        float eff_mb_qpx2 = min(u.q_px * u.q_px, 625.0f);
        float mb16_ceil = (effort_fastest && has_coarse && ((u.enable_flags & EF_REFINE_PASS) == 0u))
            ? 1e30f
            : max((effort_fastest ? 2.40f : 1.75f) * eff_mb_qpx2 * 256.0f + 8000.0f, u.lambda * 96.0f);
        accept_16 = (best_cost <= fast_ui_split * 1.02f) && (best_cost < mb16_ceil);
    } else if (best_cost < max(2.0f * u.q_px * u.q_px * 256.0f + 8000.0f, u.lambda * 96.0f)) {
        threadgroup short* sy8    = tg_py;
        threadgroup short* sco8   = tg_py + 64;
        threadgroup short* scg8   = tg_py + 128;
        threadgroup short* res8   = tg_py + 192;
        threadgroup short* py8    = tg_pco;
        threadgroup short* pco8   = tg_pco + 64;
        threadgroup short* pcg8   = tg_pco + 128;
        threadgroup short* q8     = tg_pco + 192;
        threadgroup short* rec8   = tg_pcg;
        threadgroup short* oy8    = tg_pcg + 64;
        threadgroup short* oco8   = tg_pcg + 128;
        threadgroup short* ocg8   = tg_pcg + 192;
        threadgroup short* bq8    = (threadgroup short*)(tg_raw + 64);
        threadgroup short* cand8  = (threadgroup short*)(tg_raw + 96);
        threadgroup short* small8 = (threadgroup short*)(tg_raw + 128);
        threadgroup uchar* mag8   = (threadgroup uchar*)(tg_raw + 160);

        float split_cost = u.lambda * sym_cost(lut, CTX_MB16_MODE, 4u);
        bool force_accept16 = false;
        #pragma clang loop unroll(disable)
        for (uint q_idx = 0u; q_idx < 4u && !force_accept16; ++q_idx) {
            uint qy = q_idx >> 1, qx = q_idx & 1u;
            uint rem = 4u - q_idx;
            if (best_cost <= (split_cost + float(rem) * min_q8) * 1.02f) {
                force_accept16 = true;
            } else {
                uint qx0 = x0 + qx * 8u;
                uint qy0 = y0 + qy * 8u;
                for (uint i = tid; i < 64u; i += MB16_TG) {
                    uint idx16 = (qy * 8u + (i >> 3)) * 16u + (qx * 8u + (i & 7u));
                    sy8[i]  = tg_sy[idx16];
                    sco8[i] = tg_sco[idx16];
                    scg8[i] = tg_scg[idx16];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float qbest = 1e30f;

                #pragma clang loop unroll(disable)
                for (uint p_idx = 0u; p_idx < 2u; ++p_idx) {
                    bool run_p8 = false;
                    bool p8_intra = false;
                    if (p_idx == 0u) {
                        if (u.is_key == 0u) {
                            tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, qx0, qy0, 8u, py8, tid);
                            tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, qx0, qy0, 8u, pco8, tid);
                            tg_read_block_plane<MB16_TG>(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, qx0, qy0, 8u, pcg8, tid);
                            float sse0 = tg_plane_sse3_mt<MB16_TG>(sy8, py8, sco8, pco8, scg8, pcg8, 64u, tg_red, tid);
                            qbest = min(qbest, sse0 + u.lambda * sym_cost(lut, CTX_B8_MODE, 0u));

                            if (best_kind == MB16_INTER && qbest > u.lambda * 8.0f) {
                                if (!(best_ridx == 0u && best_vx == 0 && best_vy == 0)) {
                                    #pragma clang loop unroll(disable)
                                    for (uint pl = 0u; pl < 3u; ++pl) {
                                        device const short* rp = recon_plane_ro(recon_dpb, u.slot_recon_idx[best_ridx], pl, u);
                                        threadgroup short* dst_p = (pl == 0u) ? py8 : ((pl == 1u) ? pco8 : pcg8);
                                        tg_mc_block_qpel_fast<MB16_TG>(rp, u.width, u.height, qx0, qy0, 8u, best_vx, best_vy, pl, dst_p, tid);
                                    }
                                }
                                run_p8 = true;
                                p8_intra = false;
                            }
                        }
                    } else if (qbest > u.lambda * 8.0f) {
                        if (has_coarse && (u.is_key != 0u || best_kind != MB16_INTER || qbest > u.lambda * 16.0f)) {
                            tg_predict_coarse_block<MB16_TG>(coarse_y,  u.bw, u.bh, 0u, qx0, qy0, 8u, INTRA_COARSE_SMOOTH, py8,  tid);
                            tg_predict_coarse_block<MB16_TG>(coarse_co, u.bw, u.bh, 1u, qx0, qy0, 8u, INTRA_COARSE_SMOOTH, pco8, tid);
                            tg_predict_coarse_block<MB16_TG>(coarse_cg, u.bw, u.bh, 2u, qx0, qy0, 8u, INTRA_COARSE_SMOOTH, pcg8, tid);
                            run_p8 = true;
                            p8_intra = true;
                        } else if (!has_coarse && qbest > u.lambda * 14.0f) {
                            short3 sc8; float dummy_s;
                            tg_mean_color_tg_mt<MB16_TG>(sy8, sco8, scg8, 64u, sc8, dummy_s, tg_red, tid);
                            for (uint i = tid; i < 64u; i += MB16_TG) { py8[i] = sc8.x; pco8[i] = sc8.y; pcg8[i] = sc8.z; }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            run_p8 = true;
                            p8_intra = true;
                        }
                    }

                    if (run_p8) {
                        ResidResult rr8 = tg_encode_resid_8_mt<true, MB16_TG>(
                            sy8, sco8, scg8, py8, pco8, pcg8, p8_intra, false, u, lut, counters, coeff_pool,
                            oy8, oco8, ocg8, res8, q8, rec8, bq8, cand8, small8, tg_raw, tg_raw, mag8, tg_red, tid
                        );
                        if (!p8_intra) {
                            float mvb8 = sym_cost(lut, CTX_B8_MODE, 1u) + cost_mv_spec_lut(lut, uint(best_param), int(best_mv_dx), int(best_mv_dy), has_globals);
                            qbest = min(qbest, rr8.sse + u.lambda * (mvb8 + sym_cost(lut, CTX_HAS_RESID, 1u) + rr8.bits));
                        } else {
                            qbest = min(qbest, rr8.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + 2.5f + rr8.bits));
                        }
                    }
                }

                if (qbest > u.lambda * 8.0f && (u.enable_flags & EF_PALETTE) != 0u && qbest > u.lambda * 42.0f) {
                    uint pk; float psse, pbits;
                    if (tg_fit_palette_8x8_mt<true, MB16_TG>(sy8, sco8, scg8, u.qstep, lut, nullptr, nullptr, tg_red, pk, psse, pbits, tid)) {
                        qbest = min(qbest, psse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 5u) + pbits));
                    }
                }
                split_cost += qbest;
            }
        }
        accept_16 = force_accept16 || (best_cost <= split_cost * 1.02f);
    }

    if (accept_16) {
        if (best_kind == MB16_SOLID) {
            tg_fill_solid_recon<MB16_TG>(recon_dpb, u.cur_recon_idx, x0, y0, 16u, solid_col.x, solid_col.y, solid_col.z, u, tid);
        } else if (best_kind == MB16_SKIP_ZERO) {
            tg_copy_rect_recon<MB16_TG>(recon_dpb, u.prev0_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 16u, u, tid);
        } else if (best_kind == MB16_SKIP_GOLDEN) {
            tg_copy_rect_recon<MB16_TG>(recon_dpb, u.golden_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 16u, u, tid);
        } else {
            bool is_inter16 = (best_kind == MB16_INTER);
            bool need_rdoq16 = !is_inter16;
            float sse_nr = 0.0f;
            if (is_inter16) {
                #pragma clang loop unroll(disable)
                for (uint pl = 0u; pl < 3u; ++pl) {
                    device const short* rp = recon_plane_ro(recon_dpb, u.slot_recon_idx[best_ridx], pl, u);
                    threadgroup short* dst_p = (pl == 0u) ? tg_py : ((pl == 1u) ? tg_pco : tg_pcg);
                    tg_mc_block_qpel<MB16_TG>(rp, u.width, u.height, x0, y0, 16u, best_vx, best_vy, pl, dst_p, tg_raw, tid);
                    tg_write_block_plane<MB16_TG>(recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u), u.width, u.height, x0, y0, 16u, dst_p, tid);
                }
                if (best_has_resid != 0u || ((uint(best_vx) | uint(best_vy)) & 3u) != 0u) {
                    sse_nr = tg_plane_sse3_mt<MB16_TG>(tg_sy, tg_py, tg_sco, tg_pco, tg_scg, tg_pcg, 256u, tg_red, tid);
                    need_rdoq16 = (best_has_resid != 0u || sse_nr > u.lambda * 6.0f);
                }
            } else {
                uint mode = uint(best_param);
                #pragma clang loop unroll(disable)
                for (uint pl = 0u; pl < 3u; ++pl) {
                    device const short* cp = (pl == 0u) ? coarse_y : ((pl == 1u) ? coarse_co : coarse_cg);
                    threadgroup short* dst_p = (pl == 0u) ? tg_py : ((pl == 1u) ? tg_pco : tg_pcg);
                    tg_predict_coarse_block<MB16_TG>(cp, u.bw, u.bh, pl, x0, y0, 16u, mode, dst_p, tid);
                    tg_write_block_plane<MB16_TG>(recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u), u.width, u.height, x0, y0, 16u, dst_p, tid);
                }
            }
            if (need_rdoq16) {
                for (uint i = tid; i < 256u; i += MB16_TG) {
                    tg_sy[i]  = short(int(tg_sy[i])  - int(tg_py[i]));
                    tg_sco[i] = short(int(tg_sco[i]) - int(tg_pco[i]));
                    tg_scg[i] = short(int(tg_scg[i]) - int(tg_pcg[i]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ResidResult rr = tg_encode_resid_16_from_res_rdoq_mt<MB16_TG>(
                    tg_sy, tg_sco, tg_scg, !is_inter16, u, lut, counters, coeff_pool,
                    tg_py, tg_pco, tg_pcg, (threadgroup uchar*)(tg_pcg + 64), tg_raw, tid
                );
                if (is_inter16) {
                    float mv_bits = sym_cost(lut, CTX_MB16_MODE, 1u)
                                  + cost_mv_spec_lut(lut, uint(best_param), int(best_mv_dx), int(best_mv_dy), has_globals);
                    float cost_nr = sse_nr + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u));
                    float cost_r  = rr.sse + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits);
                    if (cost_r < cost_nr) {
                        best_has_resid = 1u;
                        best_rr = rr;
                    } else {
                        best_has_resid = 0u;
                        best_rr.off_y[0] = -1; best_rr.off_co = -1; best_rr.off_cg = -1;
                        best_rr.chroma_mode = uchar(CHROMA_ZERO);
                    }
                } else {
                    best_rr = rr;
                }
            }
            if (!is_inter16 || best_has_resid != 0u) {
                tg_reconstruct_16_add_from_pool_mt<MB16_TG>(
                    recon_dpb, coeff_pool, x0, y0, best_rr, u, tg_py, tg_pcg, tg_raw, tid
                );
            }
        }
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
            bool defer_mb16_direct = defer_smooth_16 && !inter_ok;
            GpuMb16Dec d;
            d.kind = defer_mb16_direct ? MB16_DEFERRED : MB16_SPLIT8;
            d.param = 0u; d.has_resid = 0u; d.tx_y = 0u;
            d.chroma_mode = 0u; d._pad0 = 0u; d.mv_dx_q = 0; d.mv_dy_q = 0;
            d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0;
            d.off_y = -1; d.off_co = -1; d.off_cg = -1; d._pad1 = 0u;
            mb16_dec[mi] = d;
            if (!defer_mb16_direct) {
                for (uint dy = 0u; dy < 2u; ++dy) {
                    for (uint dx = 0u; dx < 2u; ++dx) {
                        uint bi = (by0 + dy) * u.bw + (bx0 + dx);
                        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_PASS2B], 1u, memory_order_relaxed);
                        wl_b8_pass2b[p] = bi;
                        bump_indirect_1(indirect, IND_B8_PASS2B);
                    }
                }
            }
        }
    }
}

// GPU PatchCache lookup helper (hashes TG sy8/sco8/scg8 directly — ZERO cur_ycc DRAM reads!)
inline int tg_cache_lookup(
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

    // 1. Exact hash probe (directly from TG memory!)
    int ex_slot_l0 = -1;
    if (tid == 0u) {
        ulong eh = 0xcbf29ce484222325UL;
        for (uint i = 0u; i < 64u; ++i) {
            ulong v = ulong(ushort(sy8[i]))
                    | (ulong(ushort(sco8[i] + 256)) << 10)
                    | (ulong(ushort(scg8[i] + 256)) << 20);
            eh = (eh ^ v) * 0x100000001b3UL;
        }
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

    // 2. Coarse hash probe (directly from TG memory!)
    int co_slot_l0 = -1;
    if (tid == 0u) {
        ulong ch = 0xcbf29ce484222325UL;
        for (uint r = 0u; r < 8u; r += 2u) {
            for (uint c = 0u; c < 8u; c += 2u) {
                uint i = (r << 3) | c;
                ulong yq  = ulong((ushort(sy8[i]) + 8u) >> 4);
                ulong coq = ulong((ushort(sco8[i] + 256) + 16u) >> 5);
                ulong cgq = ulong((ushort(scg8[i] + 256) + 16u) >> 5);
                ulong v = yq | (coq << 5) | (cgq << 10);
                ch = (ch ^ v) * 0x100000001b3UL;
            }
        }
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
    device atomic_uint* indirect [[buffer(21)]],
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

    // 1. Inter exact 8x8 matches (2-pixel register cache eliminates cur_bgr re-reads across prev0/golden/15 GMVs!)
    if (u.is_key == 0u && (u.enable_flags & EF_REFINE_PASS) == 0u) {
        device const uint* cur_bgr = src_bgr_ro(src_bgr_dpb, u.cur_src_idx, u);
        device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
        bool full_8 = (x0 + 8u <= u.width) && (y0 + 8u <= u.height);
        uint r0_l = tid >> 3, c_l = tid & 7u;
        uint cur_p0 = full_8 ? cur_bgr[(y0 + r0_l) * u.width + (x0 + c_l)] : 0u;
        uint cur_p1 = full_8 ? cur_bgr[(y0 + r0_l + 4u) * u.width + (x0 + c_l)] : 0u;
        bool eq_prev0 = full_8
            ? (!simd_any(cur_p0 != prev0_bgr[(y0 + r0_l) * u.width + (x0 + c_l)]
                      || cur_p1 != prev0_bgr[(y0 + r0_l + 4u) * u.width + (x0 + c_l)]))
            : tg_rect_exact_match_bgr(cur_bgr, prev0_bgr, u.width, u.height, x0, y0, 8u, 8u, 0, 0, tid);
        if (eq_prev0 && u.qstep > GHOST_CHECK_QSTEP) {
            eq_prev0 = recon_false_edges<32u, 8u>(ycc_plane_ro(cur_ycc, 0u, u), recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u),
                                                  u.width, u.height, x0, y0, nullptr, tid) <= FALSE_EDGE_REPAINT * 0.25f;
        }
        if (eq_prev0) {
            tg_copy_rect_recon(recon_dpb, u.prev0_recon_idx, recon_dpb, u.cur_recon_idx, x0, y0, 8u, u, tid);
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
            bool eq_gold = full_8
                ? (!simd_any(cur_p0 != gold_bgr[(y0 + r0_l) * u.width + (x0 + c_l)]
                          || cur_p1 != gold_bgr[(y0 + r0_l + 4u) * u.width + (x0 + c_l)]))
                : tg_rect_exact_match_bgr(cur_bgr, gold_bgr, u.width, u.height, x0, y0, 8u, 8u, 0, 0, tid);
            if (eq_gold) {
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
        bool decided = false; // The loop's one exit: see "Loop exits" at the top of this file.
        for (uint gi = 0u; gi < u.num_gmvs && !decided; ++gi) {
            GpuGlobalMv g = u.gmvs[gi];
            if ((int(g.gx_q) & 3) == 0 && (int(g.gy_q) & 3) == 0) {
                device const uint* rbgr = src_bgr_ro(src_bgr_dpb, u.slot_src_idx[g.ridx], u);
                int dx = int(g.gx_q) >> 2;
                int dy = int(g.gy_q) >> 2;
                int ix = int(x0) + dx;
                int iy = int(y0) + dy;
                bool eq_gmv;
                if (full_8 && ix >= 0 && iy >= 0 && ix + 8 <= int(u.width) && iy + 8 <= int(u.height)) {
                    uint uix = uint(ix), uiy = uint(iy);
                    eq_gmv = !simd_any(cur_p0 != rbgr[(uiy + r0_l) * u.width + (uix + c_l)]
                                    || cur_p1 != rbgr[(uiy + r0_l + 4u) * u.width + (uix + c_l)]);
                } else {
                    eq_gmv = tg_rect_exact_match_bgr(cur_bgr, rbgr, u.width, u.height, x0, y0, 8u, 8u, dx, dy, tid);
                }
                if (eq_gmv) {
                    uint max_r = (y0 < u.height) ? min(8u, u.height - y0) : 0u;
                    uint max_c = (x0 < u.width)  ? min(8u, u.width - x0)  : 0u;
                    bool vec_ok = (max_c == 8u) && ((u.width & 3u) == 0u) && ((x0 & 3u) == 0u)
                               && (ix >= 0) && (iy >= 0)
                               && (uint(ix) + 8u <= u.width) && (uint(iy) + max_r <= u.height);
                    if (vec_ok) {
                        uint w4 = u.width >> 2, x4 = x0 >> 2;
                        uint uix = uint(ix), uiy = uint(iy);
                        uint total4 = max_r << 1;
                        bool src_aligned = ((uix & 3u) == 0u);
                        for (uint pl = 0u; pl < 3u; ++pl) {
                            device const short* sp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                            device short4* dp4 = (device short4*)recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                            if (src_aligned) {
                                device const short4* sp4 = (device const short4*)sp;
                                uint sx4 = uix >> 2;
                                for (uint i = tid; i < total4; i += 32u) {
                                    uint r = i >> 1, c4 = i & 1u;
                                    dp4[(y0 + r) * w4 + (x4 + c4)] = sp4[(uiy + r) * w4 + (sx4 + c4)];
                                }
                            } else {
                                for (uint i = tid; i < total4; i += 32u) {
                                    uint r = i >> 1, c4 = i & 1u;
                                    uint sidx = (uiy + r) * u.width + (uix + (c4 << 2));
                                    dp4[(y0 + r) * w4 + (x4 + c4)] = short4(sp[sidx], sp[sidx + 1u], sp[sidx + 2u], sp[sidx + 3u]);
                                }
                            }
                        }
                    } else {
                        uint total = max_r * max_c;
                        for (uint pl = 0u; pl < 3u; ++pl) {
                            device const short* sp = recon_plane_ro(recon_dpb, u.slot_recon_idx[g.ridx], pl, u);
                            device short* dp = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
                            for (uint i = tid; i < total; i += 32u) {
                                int r = int(i / max_c), c = int(i % max_c);
                                dp[(y0 + uint(r)) * u.width + (x0 + uint(c))] = short(sample_clamped(sp, int(u.width), int(u.height), ix + c, iy + r));
                            }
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
                    decided = true;
                }
            }
        }
        if (decided) return;
    }

    // Key-frame Odd B8 without IBC candidate or cache: skip cur_ycc load & defer straight to Pass 3B
    // (Pass 3B runs B8_INTRA first and only tests Palette8 when B8_INTRA cost > 22*lambda!).
    if (u.is_key != 0u && is_odd && u.cache_count == 0u
        && ((u.enable_flags & EF_IBC) == 0u || ibc_cand_mv[bi] == 0u)) {
        if (tid == 0u) {
            ready[bi] = 0u;
            GpuB8Dec d;
            d.kind = B8_UNDECIDED; d.param = 0u; d.has_resid = 0u;
            d.tx_y = 0u; d.split_4x4 = 0u; d.chroma_mode = 0u;
            d.mv_dx = 0; d.mv_dy = 0; d._pad = 0u;
            d.off_y[0] = -1; d.off_y[1] = -1; d.off_y[2] = -1; d.off_y[3] = -1;
            d.off_co = -1; d.off_cg = -1; d.rd_cost = 1e30f;
            b8_dec[bi] = d;
            uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_ODD], 1u, memory_order_relaxed);
            wl_b8_odd[p] = bi;
            bump_indirect_1(indirect, IND_PASS3B_ODD8);
        }
        return;
    }

    // Compact 2,528 B TG memory (12 TGs/core!) — in-place DCT/IDCT & aliased tg_mag/pal_*!
    threadgroup short tg_sy[64], tg_sco[64], tg_scg[64];
    threadgroup short tg_py[64], tg_pco[64], tg_pcg[64];
    threadgroup short tg_oy[64], tg_oco[64], tg_ocg[64];
    threadgroup short tg_by[64], tg_bco[64], tg_bcg[64];
    threadgroup short tg_res[64], tg_q[64], tg_rec[64], tg_bq[64], tg_cand[64];
    threadgroup short tg_small[16];
    threadgroup ulong tg_raw_u64[40]; // 320 B (8-byte aligned): tg_raw[64]+tg_mag[64] OR pal_c[8]+pal_i[64] (128 B)!
    threadgroup int*    tg_raw  = (threadgroup int*)tg_raw_u64;
    threadgroup uchar*  tg_mag  = (threadgroup uchar*)(tg_raw + 64);
    threadgroup short3* pal_c   = (threadgroup short3*)tg_raw_u64;
    threadgroup uchar*  pal_i   = (threadgroup uchar*)(tg_raw_u64 + 8);

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 8u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 8u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 8u, tg_scg, tid);

    bool lossless = (u.enable_flags & EF_LOSSLESS) != 0u;
    bool effort_fast = (u.enable_flags & EF_EFFORT_FAST) != 0u;
    bool effort_fastest = (u.enable_flags & EF_EFFORT_FASTEST) != 0u;
    bool have_best = false;
    float best_cost = 1e30f;
    GpuB8Dec best_d;
    best_d.kind = B8_UNDECIDED; best_d.param = 0u; best_d.has_resid = 0u;
    best_d.tx_y = 0u; best_d.split_4x4 = 0u; best_d.chroma_mode = 0u;
    best_d.mv_dx = 0; best_d.mv_dy = 0; best_d._pad = 0u;
    best_d.off_y[0] = -1; best_d.off_y[1] = -1; best_d.off_y[2] = -1; best_d.off_y[3] = -1;
    best_d.off_co = -1; best_d.off_cg = -1; best_d.rd_cost = 1e30f;

    bool inter_cand_resid = false;
    float inter_fast_cost = 1e30f;
    float inter_mv_bits = 0.0f;
    uint inter_mv_base = 0u, inter_ridx = 0u;
    int inter_mv_dx = 0, inter_mv_dy = 0, inter_vx = 0, inter_vy = 0;
    float sse0 = 1e30f;
    bool early_pal_checked = false;
    bool early_pal_possible = true;
    float min_cache_cost = u.lambda * (sym_cost(lut, CTX_B8_MODE, 4u)
                         + min(sym_cost(lut, CTX_HAS_RESID, 0u), sym_cost(lut, CTX_HAS_RESID, 1u)));
    float intra_proxy = 1e30f;
    bool need_proxy = false;

    int ibc_dx = 0, ibc_dy = 0;
    float ibc_est_cost = 1e30f;
    uint st2_mv_base = 0u, st2_ridx = 0u;
    int st2_mv_dx = 0, st2_mv_dy = 0, st2_vx = 0, st2_vy = 0;
    float st2_mv_bits = 0.0f;
    int st3_slot = -1;
    float st3_hdr_bits = 0.0f;
    uint st4_mode = INTRA_COARSE_SMOOTH;

    // Single lexical `tg_mc_block_qpel`, `tg_encode_resid_8_rt_mt`, and `tg_fit_palette_8x8` site across all B8 stages!
    bool decided = false; // The loop's one exit: see "Loop exits" at the top of this file.
    #pragma clang loop unroll(disable)
    for (uint stage = 0u; stage < 7u && !decided; ++stage) {
        bool run_mc = false;
        uint mc_ridx = 0u;
        int mc_vx = 0, mc_vy = 0;
        bool run_resid = false;
        bool r_fast = true, r_intra = false, r_commit = false, r_use_best_pred = false;
        bool run_pal = false;
        bool pal_early = false;

        if (stage == 0u) {
            if (u.is_key != 0u && (u.enable_flags & EF_IBC) != 0u) {
                uint mv_p = ibc_cand_mv[bi];
                if (mv_p != 0u) {
                    ibc_dx = int(short(mv_p >> 16));
                    ibc_dy = int(short(mv_p & 0xFFFFu));
                    uint sx = uint(int(x0) + ibc_dx);
                    uint sy = uint(int(y0) + ibc_dy);
                    uint freq = atomic_load_explicit(&ibc_mv_freq[ibc_mv_hash(ibc_dx, ibc_dy)], memory_order_relaxed);
                    uint pal_min_freq = (u.width >= 2560u) ? 12u : 5u;
                    float ibc_bits = sym_cost(lut, CTX_B8_MODE, 3u) + sym_cost(lut, CTX_HAS_RESID, 0u);
                    if (freq >= pal_min_freq) {
                        ibc_bits += sym_cost(lut, CTX_IBC_PAL_IDX, 4u) + 3.0f;
                    } else {
                        ibc_bits += sym_cost(lut, CTX_IBC_PAL_IDX, IBC_CUSTOM_IDX)
                                  + cost_mv_comp_lut(lut, ibc_dx) + cost_mv_comp_lut(lut, ibc_dy);
                    }
                    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, sx, sy, 8u, tg_py, tid);
                    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, sx, sy, 8u, tg_pco, tid);
                    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, sx, sy, 8u, tg_pcg, tid);
                    float ibc_sse = tg_plane_sse3_mt<32u>(tg_sy, tg_py, tg_sco, tg_pco, tg_scg, tg_pcg, 64u, nullptr, tid);
                    ibc_est_cost = ibc_sse + u.lambda * ibc_bits;
                    bool take_ibc = (!lossless || ibc_sse == 0.0f) && (ibc_est_cost <= u.lambda * 9.0f);
                    if (take_ibc) {
                        if (tid == 0u) {
                            ready[bi] = 0u;
                            GpuB8Dec d;
                            d.kind = B8_PENDING_IBC; d.param = uchar(IBC_CUSTOM_IDX); d.has_resid = 0u;
                            d.tx_y = 0u; d.split_4x4 = 0u; d.chroma_mode = 0u;
                            d.mv_dx = short(ibc_dx); d.mv_dy = short(ibc_dy); d._pad = 0u;
                            d.off_y[0] = -1; d.off_y[1] = -1; d.off_y[2] = -1; d.off_y[3] = -1;
                            d.off_co = -1; d.off_cg = -1; d.rd_cost = ibc_est_cost;
                            b8_dec[bi] = d;
                            uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_IBC], 1u, memory_order_relaxed);
                            wl_b8_ibc[p] = bi;
                            bump_indirect_1(indirect, IND_PASS4_IBC);
                        }
                        decided = true;
                    } else {
                        tg_predict_coarse_block(coarse_y,  u.bw, u.bh, 0u, x0, y0, 8u, INTRA_COARSE_FLAT, tg_py,  tid);
                        tg_predict_coarse_block(coarse_co, u.bw, u.bh, 1u, x0, y0, 8u, INTRA_COARSE_FLAT, tg_pco, tid);
                        tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, x0, y0, 8u, INTRA_COARSE_FLAT, tg_pcg, tid);
                        run_resid = true; r_fast = true; r_intra = true; r_commit = false;
                    }
                }
            }
        } else if (stage == 1u) {
            if (u.is_key == 0u) {
                tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_py, tid);
                tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_pco, tid);
                tg_read_block_plane(recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_pcg, tid);
                sse0 = tg_plane_sse3_mt<32u>(tg_sy, tg_py, tg_sco, tg_pco, tg_scg, tg_pcg, 64u, nullptr, tid);
                if (!lossless || sse0 == 0.0f) {
                    float cost0 = sse0 + u.lambda * sym_cost(lut, CTX_B8_MODE, 0u)
                        + ((u.qstep > GHOST_CHECK_QSTEP && !lossless) ? FALSE_EDGE_WEIGHT * tg_false_edges<32u, 8u>(tg_sy, tg_py, nullptr, tid) : 0.0f);
                    have_best = true; best_cost = cost0;
                    best_d.kind = B8_SKIP_ZERO; best_d.has_resid = 0u; best_d.rd_cost = cost0;
                    for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i]; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                if (u.has_golden != 0u && (u.enable_flags & EF_GOLDEN) != 0u) {
                    tg_read_block_plane(recon_plane_ro(recon_dpb, u.golden_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_py, tid);
                    tg_read_block_plane(recon_plane_ro(recon_dpb, u.golden_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_pco, tid);
                    tg_read_block_plane(recon_plane_ro(recon_dpb, u.golden_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_pcg, tid);
                    float sseg = tg_plane_sse3_mt<32u>(tg_sy, tg_py, tg_sco, tg_pco, tg_scg, tg_pcg, 64u, nullptr, tid);
                    float costg = sseg + u.lambda * sym_cost(lut, CTX_B8_MODE, 6u)
                        + ((u.qstep > GHOST_CHECK_QSTEP && !lossless) ? FALSE_EDGE_WEIGHT * tg_false_edges<32u, 8u>(tg_sy, tg_py, nullptr, tid) : 0.0f);
                    if ((!lossless || sseg == 0.0f) && (!have_best || costg < best_cost)) {
                        have_best = true;
                        best_cost = costg; best_d.kind = B8_SKIP_GOLDEN; best_d.has_resid = 0u; best_d.rd_cost = costg;
                        for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i]; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            }

            if (effort_fastest && (!have_best || best_cost > u.lambda * 8.0f)) {
                if ((u.enable_flags & EF_PATCH_CACHE) != 0u && u.cache_count > 0u && (!have_best || best_cost > min_cache_cost)) {
                    float csse = 0.0f;
                    int cslot = tg_cache_lookup(cache_buf, cache_exact_ht, cache_coarse_ht, x0, y0, u, tg_sy, tg_sco, tg_scg, csse, tid);
                    if (cslot >= 0 && csse == 0.0f) {
                        float hdr_b = sym_cost(lut, CTX_B8_MODE, 4u)
                                    + sym_cost(lut, CTX_CACHE_HI, uint(cslot) >> 5)
                                    + sym_cost(lut, CTX_CACHE_LO, uint(cslot) & 31u);
                        float ccost = u.lambda * (hdr_b + sym_cost(lut, CTX_HAS_RESID, 0u));
                        if (!have_best || ccost < best_cost) {
                            device const short* cb = cache_buf + uint(cslot) * 192u;
                            for (uint i = tid; i < 64u; i += 32u) {
                                tg_by[i] = cb[i]; tg_bco[i] = cb[64u + i]; tg_bcg[i] = cb[128u + i];
                            }
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_by, tid);
                            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_bco, tid);
                            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_bcg, tid);
                            if (tid == 0u) {
                                ready[bi] = 1u;
                                best_d.kind = B8_CACHE; best_d.param = 0u; best_d.has_resid = 0u;
                                best_d.mv_dx = short(cslot); best_d.mv_dy = 0; best_d.rd_cost = ccost;
                                b8_dec[bi] = best_d;
                            }
                            decided = true;
                        }
                    }
                }
                if (!decided && (u.enable_flags & EF_PALETTE) != 0u && (!have_best || best_cost > u.lambda * 18.0f)) {
                    early_pal_checked = true;
                    run_pal = true;
                    pal_early = true;
                }
            }
        } else if (stage == 2u) {
            if (u.is_key == 0u) {
                float uncorr8_qpx2 = min(u.q_px * u.q_px, 196.0f);
                bool skip_uncorr_inter8 = effort_fastest
                    && !has_globals
                    && has_coarse
                    && (sse0 > max(64.0f * 225.0f, 3.5f * uncorr8_qpx2 * 64.0f + 4000.0f));
                if (best_cost > u.lambda * 8.0f && !skip_uncorr_inter8) {
                    tg_search_motion(tg_sy, recon_dpb, x0, y0, 8u, u, lut, tg_raw, -1, 1e30f, st2_mv_base, st2_mv_dx, st2_mv_dy, st2_ridx, st2_vx, st2_vy, tid);
                    run_mc = true;
                    mc_ridx = st2_ridx; mc_vx = st2_vx; mc_vy = st2_vy;
                }
            }
        } else if (stage == 3u) {
            float cur_est_best = inter_cand_resid ? min(best_cost, inter_fast_cost) : best_cost;
            if ((u.enable_flags & EF_PATCH_CACHE) != 0u && u.cache_count > 0u && (!have_best || cur_est_best > min_cache_cost)) {
                float sse_nr = 0.0f;
                st3_slot = tg_cache_lookup(cache_buf, cache_exact_ht, cache_coarse_ht, x0, y0, u, tg_sy, tg_sco, tg_scg, sse_nr, tid);
                if (st3_slot >= 0) {
                    device const short* cb = cache_buf + uint(st3_slot) * 192u;
                    for (uint i = tid; i < 64u; i += 32u) {
                        tg_py[i] = cb[i]; tg_pco[i] = cb[64u + i]; tg_pcg[i] = cb[128u + i];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    st3_hdr_bits = sym_cost(lut, CTX_B8_MODE, 4u)
                                 + sym_cost(lut, CTX_CACHE_HI, uint(st3_slot) >> 5)
                                 + sym_cost(lut, CTX_CACHE_LO, uint(st3_slot) & 31u);
                    float cost_nr = sse_nr + u.lambda * (st3_hdr_bits + sym_cost(lut, CTX_HAS_RESID, 0u));
                    if ((!lossless || sse_nr == 0.0f) && (!have_best || cost_nr < best_cost)) {
                        have_best = true; best_cost = cost_nr;
                        best_d.kind = B8_CACHE; best_d.has_resid = 0u; best_d.mv_dx = short(st3_slot); best_d.rd_cost = cost_nr;
                        for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i]; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    if ((lossless ? (sse_nr > 0.0f) : (sse_nr > u.lambda * 1.5f))
                        && sse_nr < (lossless ? 4096.0f : (u.lambda * 80.0f))) {
                        run_resid = true; r_fast = false; r_intra = false; r_commit = true;
                    }
                }
            }
        } else if (stage == 4u) {
            if (!has_coarse) {
                float cmp_cost = inter_cand_resid ? min(best_cost, inter_fast_cost) : best_cost;
                need_proxy = !have_best || (cmp_cost > u.lambda * 10.0f);
                if (need_proxy) {
                    short3 sc; float dummy_s;
                    tg_mean_color_tg(tg_sy, tg_sco, tg_scg, 64u, sc, dummy_s, tid);
                    for (uint i = tid; i < 64u; i += 32u) { tg_py[i] = sc.x; tg_pco[i] = sc.y; tg_pcg[i] = sc.z; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    run_resid = true; r_fast = true; r_intra = true; r_commit = false;
                }
            } else if (!is_odd) {
                uint csads[6];
                tg_coarse_6mode_sad(tg_sy, coarse_y, u.bw, u.bh, x0, y0, 8u, csads, tid);
                uint best_m = INTRA_COARSE_SMOOTH;
                uint best_sad = 0xFFFFFFFFu;
                uint smooth_sad = csads[INTRA_COARSE_SMOOTH];
                uint flat_sad = csads[INTRA_COARSE_FLAT];
                for (uint m = 0u; m < 6u; ++m) {
                    if (csads[m] < best_sad) { best_sad = csads[m]; best_m = m; }
                }
                uint cands[2];
                uint n_cands = effort_fast ? 1u : 2u;
                if (best_m == INTRA_COARSE_FLAT || best_m == INTRA_COARSE_SMOOTH) {
                    uint other_m = (best_m == INTRA_COARSE_FLAT) ? INTRA_COARSE_SMOOTH : INTRA_COARSE_FLAT;
                    uint other_sad = (best_m == INTRA_COARSE_FLAT) ? smooth_sad : flat_sad;
                    cands[0] = best_m; cands[1] = other_m;
                    if (best_sad * 10u <= other_sad * 9u) n_cands = 1u;
                } else {
                    cands[0] = best_m; cands[1] = INTRA_COARSE_SMOOTH;
                    if (best_sad * 10u <= smooth_sad * 9u) n_cands = 1u;
                }
                st4_mode = cands[0];
                if (n_cands == 2u) {
                    float best_p = 1e30f;
                    #pragma clang loop unroll(disable)
                    for (uint ci = 0u; ci < 2u; ++ci) {
                        uint mode = cands[ci];
                        tg_predict_coarse_block(coarse_y, u.bw, u.bh, 0u, x0, y0, 8u, mode, tg_py, tid);
                        for (uint i = tid; i < 64u; i += 32u) tg_res[i] = short(int(tg_sy[i]) - int(tg_py[i]));
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        float yb = 0.0f, yd = 0.0f;
                        tg_quantize_fast_probe_t<8u>(tg_res, TX_DCT_DCT, u.qstep, false, u.lambda, lut, tg_raw, tg_raw, yb, yd, tid);
                        float pcost = yd + u.lambda * (sym_cost(lut, CTX_INTRA_EVEN, mode) + yb);
                        if (pcost < best_p) { best_p = pcost; st4_mode = mode; }
                    }
                }
                tg_predict_coarse_block(coarse_y,  u.bw, u.bh, 0u, x0, y0, 8u, st4_mode, tg_py,  tid);
                tg_predict_coarse_block(coarse_co, u.bw, u.bh, 1u, x0, y0, 8u, st4_mode, tg_pco, tid);
                tg_predict_coarse_block(coarse_cg, u.bw, u.bh, 2u, x0, y0, 8u, st4_mode, tg_pcg, tid);
                run_resid = true; r_fast = false; r_intra = true; r_commit = true;
            }
        } else if (stage == 5u) {
            if (inter_cand_resid
                && (!have_best || inter_fast_cost < best_cost * 1.25f)
                && (has_coarse || !need_proxy || inter_fast_cost <= intra_proxy * 1.15f)) {
                r_use_best_pred = have_best && best_d.kind == B8_INTER && best_d.has_resid == 0u;
                if (!r_use_best_pred) {
                    run_mc = true;
                    mc_ridx = inter_ridx; mc_vx = inter_vx; mc_vy = inter_vy;
                }
                run_resid = true; r_fast = false; r_intra = false; r_commit = true;
            }
        } else {
            float pal_gate = has_coarse ? 22.0f : 20.0f;
            if ((!early_pal_checked || early_pal_possible)
                && (u.enable_flags & EF_PALETTE) != 0u
                && (!have_best || best_cost > u.lambda * pal_gate)) {
                run_pal = true;
                pal_early = false;
            }
        }

        if (run_mc) {
            #pragma clang loop unroll(disable)
            for (uint pl = 0u; pl < 3u; ++pl) {
                device const short* rp = recon_plane_ro(recon_dpb, u.slot_recon_idx[mc_ridx], pl, u);
                threadgroup short* dst_p = (pl == 0u) ? tg_py : ((pl == 1u) ? tg_pco : tg_pcg);
                tg_mc_block_qpel(rp, u.width, u.height, x0, y0, 8u, mc_vx, mc_vy, pl, dst_p, tg_raw, tid);
            }
            if (stage == 2u) {
                st2_mv_bits = sym_cost(lut, CTX_B8_MODE, 1u) + cost_mv_spec_lut(lut, st2_mv_base, st2_mv_dx, st2_mv_dy, has_globals);
                float sse_nr = tg_plane_sse3_mt<32u>(tg_sy, tg_py, tg_sco, tg_pco, tg_scg, tg_pcg, 64u, nullptr, tid);
                float cost_nr = sse_nr + u.lambda * (st2_mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u))
                    + ((u.qstep > GHOST_CHECK_QSTEP && !lossless) ? FALSE_EDGE_WEIGHT * tg_false_edges<32u, 8u>(tg_sy, tg_py, nullptr, tid) : 0.0f);
                if ((!lossless || sse_nr == 0.0f) && (!have_best || cost_nr < best_cost)) {
                    have_best = true;
                    best_cost = cost_nr;
                    best_d.kind = B8_INTER; best_d.param = uchar(st2_mv_base); best_d.has_resid = 0u;
                    best_d.mv_dx = short(st2_mv_dx); best_d.mv_dy = short(st2_mv_dy); best_d.rd_cost = cost_nr;
                    for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_py[i]; tg_bco[i] = tg_pco[i]; tg_bcg[i] = tg_pcg[i]; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                if (lossless ? (sse_nr > 0.0f) : (sse_nr > u.lambda * 1.5f)) {
                    run_resid = true; r_fast = true; r_intra = false; r_commit = false;
                }
            }
        }

        if (run_resid) {
            ResidResult rr = tg_encode_resid_8_rt_mt<32u>(
                tg_sy, tg_sco, tg_scg,
                r_use_best_pred ? tg_by  : tg_py,
                r_use_best_pred ? tg_bco : tg_pco,
                r_use_best_pred ? tg_bcg : tg_pcg,
                r_fast, r_intra, r_commit, u, lut, counters, coeff_pool,
                tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_raw, tg_mag, nullptr, tid
            );
            if (stage == 0u) {
                float intra_est_cost = rr.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + sym_cost(lut, CTX_INTRA_EVEN, 0u) + rr.bits);
                if (ibc_est_cost < intra_est_cost) {
                    if (tid == 0u) {
                        ready[bi] = 0u;
                        GpuB8Dec d;
                        d.kind = B8_PENDING_IBC; d.param = uchar(IBC_CUSTOM_IDX); d.has_resid = 0u;
                        d.tx_y = 0u; d.split_4x4 = 0u; d.chroma_mode = 0u;
                        d.mv_dx = short(ibc_dx); d.mv_dy = short(ibc_dy); d._pad = 0u;
                        d.off_y[0] = -1; d.off_y[1] = -1; d.off_y[2] = -1; d.off_y[3] = -1;
                        d.off_co = -1; d.off_cg = -1; d.rd_cost = ibc_est_cost;
                        b8_dec[bi] = d;
                        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_IBC], 1u, memory_order_relaxed);
                        wl_b8_ibc[p] = bi;
                        bump_indirect_1(indirect, IND_PASS4_IBC);
                    }
                    decided = true;
                }
            } else if (stage == 2u) {
                inter_fast_cost = rr.sse + u.lambda * (st2_mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits);
                if (!have_best || inter_fast_cost < best_cost * 1.25f) {
                    inter_cand_resid = true;
                    inter_mv_bits = st2_mv_bits;
                    inter_mv_base = st2_mv_base;
                    inter_ridx = st2_ridx;
                    inter_mv_dx = st2_mv_dx;
                    inter_mv_dy = st2_mv_dy;
                    inter_vx = st2_vx;
                    inter_vy = st2_vy;
                }
            } else if (stage == 3u) {
                float cost_r = rr.sse + u.lambda * (st3_hdr_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits);
                if (!have_best || cost_r < best_cost) {
                    have_best = true; best_cost = cost_r;
                    best_d.kind = B8_CACHE; best_d.has_resid = 1u; best_d.mv_dx = short(st3_slot);
                    best_d.tx_y = rr.tx_y; best_d.split_4x4 = rr.split_4x4; best_d.chroma_mode = rr.chroma_mode;
                    best_d.off_y[0] = rr.off_y[0]; best_d.off_y[1] = rr.off_y[1];
                    best_d.off_y[2] = rr.off_y[2]; best_d.off_y[3] = rr.off_y[3];
                    best_d.off_co = rr.off_co; best_d.off_cg = rr.off_cg; best_d.rd_cost = cost_r;
                    for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i]; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (stage == 4u) {
                if (!has_coarse) {
                    intra_proxy = rr.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + 2.5f + rr.bits);
                } else {
                    float bits = sym_cost(lut, CTX_B8_MODE, 2u) + sym_cost(lut, CTX_INTRA_EVEN, st4_mode) + rr.bits;
                    float cost = rr.sse + u.lambda * bits;
                    if (!have_best || cost < best_cost) {
                        have_best = true; best_cost = cost;
                        best_d.kind = B8_INTRA; best_d.param = uchar(st4_mode); best_d.has_resid = 1u;
                        best_d.tx_y = rr.tx_y; best_d.split_4x4 = rr.split_4x4; best_d.chroma_mode = rr.chroma_mode;
                        best_d.mv_dx = 0; best_d.mv_dy = 0;
                        best_d.off_y[0] = rr.off_y[0]; best_d.off_y[1] = rr.off_y[1];
                        best_d.off_y[2] = rr.off_y[2]; best_d.off_y[3] = rr.off_y[3];
                        best_d.off_co = rr.off_co; best_d.off_cg = rr.off_cg; best_d.rd_cost = cost;
                        for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i]; }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
            } else if (stage == 5u) {
                float cost_r = rr.sse + u.lambda * (inter_mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits)
                    + ((u.qstep > GHOST_CHECK_QSTEP && !lossless) ? FALSE_EDGE_WEIGHT * tg_false_edges<32u, 8u>(tg_sy, tg_oy, nullptr, tid) : 0.0f);
                if (!have_best || cost_r < best_cost) {
                    have_best = true; best_cost = cost_r;
                    best_d.kind = B8_INTER; best_d.param = uchar(inter_mv_base); best_d.has_resid = 1u;
                    best_d.tx_y = rr.tx_y; best_d.split_4x4 = rr.split_4x4; best_d.chroma_mode = rr.chroma_mode;
                    best_d.mv_dx = short(inter_mv_dx); best_d.mv_dy = short(inter_mv_dy);
                    best_d.off_y[0] = rr.off_y[0]; best_d.off_y[1] = rr.off_y[1];
                    best_d.off_y[2] = rr.off_y[2]; best_d.off_y[3] = rr.off_y[3];
                    best_d.off_co = rr.off_co; best_d.off_cg = rr.off_cg; best_d.rd_cost = cost_r;
                    for (uint i = tid; i < 64u; i += 32u) { tg_by[i] = tg_oy[i]; tg_bco[i] = tg_oco[i]; tg_bcg[i] = tg_ocg[i]; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        if (stage == 5u && has_coarse && is_odd) {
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
                if (tid == 0u) {
                    ready[bi] = 0u;
                    if (!have_best) {
                        best_d.kind = B8_UNDECIDED;
                        best_d.rd_cost = 1e30f;
                    }
                    b8_dec[bi] = best_d;
                    uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_ODD], 1u, memory_order_relaxed);
                    wl_b8_odd[p] = bi;
                    bump_indirect_1(indirect, IND_PASS3B_ODD8);
                }
            }
            decided = true;
        }

        if (run_pal) {
            uint pk; float psse, pbits;
            bool pal_ok = tg_fit_palette_8x8(tg_sy, tg_sco, tg_scg, u.qstep, lut, pal_c, pal_i, pk, psse, pbits, tid);
            if (pal_early) early_pal_possible = pal_ok;
            if (pal_ok && (!pal_early || psse == 0.0f)) {
                float pcost = psse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 5u) + pbits);
                bool accept_pal = (!have_best || pcost < best_cost);
                if (accept_pal) {
                    if (pal_early) {
                        short3 mc; float flat_sse;
                        tg_mean_color_tg(tg_sy, tg_sco, tg_scg, 64u, mc, flat_sse, tid);
                        accept_pal = (pcost < flat_sse * 0.85f);
                    } else {
                        accept_pal = (has_coarse || pcost <= u.lambda * 10.0f || pcost <= intra_proxy * 1.02f);
                    }
                }
                if (accept_pal) {
                    int pidx = -1;
                    if (tid == 0u) pidx = bump_alloc_pal(counters, u);
                    pidx = simd_broadcast_first(pidx);
                    if (pidx >= 0) {
                        have_best = true; best_cost = pcost;
                        best_d.kind = B8_PALETTE; best_d.param = 0u; best_d.has_resid = 0u;
                        best_d.tx_y = 0u; best_d.split_4x4 = 0u; best_d.chroma_mode = 0u;
                        best_d.mv_dx = 0; best_d.mv_dy = 0;
                        best_d.off_y[0] = pidx; best_d.off_y[1] = -1; best_d.off_y[2] = -1; best_d.off_y[3] = -1;
                        best_d.off_co = -1; best_d.off_cg = -1; best_d.rd_cost = pcost;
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
                        if (pal_early) {
                            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_by, tid);
                            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_bco, tid);
                            tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_bcg, tid);
                            if (tid == 0u) {
                                ready[bi] = 1u;
                                b8_dec[bi] = best_d;
                            }
                            decided = true;
                        }
                    }
                }
            }
            if (pal_early) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (decided) return;

    bool commit_b8 = has_coarse || (have_best && (best_cost <= u.lambda * 10.0f || best_cost <= intra_proxy * 1.02f));
    if (commit_b8) {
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
}

// ============================================================================================
// PASS 3A (!has_coarse): Deferred MB16 Intra + Even B8 Checkerboard Intra
// ============================================================================================

kernel void k_enc_route_deferred(
    device const uint* wl_mb16_active [[buffer(0)]],
    device GpuMb16Dec* mb16_dec [[buffer(1)]],
    device GpuB8Dec* b8_dec [[buffer(2)]],
    device uint* wl_mb16_intra [[buffer(3)]],
    device uint* wl_b8_even_intra [[buffer(4)]],
    device uint* wl_b8_odd [[buffer(5)]],
    device atomic_uint* counters [[buffer(6)]],
    constant EncodeUniforms& u [[buffer(7)]],
    device atomic_uint* indirect [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (atomic_load_explicit(&counters[CNT_HAS_COARSE], memory_order_relaxed) != 0u) return;
    uint n_mb = atomic_load_explicit(&counters[CNT_WL_MB16_ACTIVE], memory_order_relaxed);
    if (gid >= n_mb) return;
    uint mi = wl_mb16_active[gid];
    uchar mk = mb16_dec[mi].kind;
    uint my_g = mi / u.mb_cols;
    uint mx_g = mi % u.mb_cols;
    uint bx0 = mx_g * 2u;
    uint by0 = my_g * 2u;
    if (mk == MB16_DEFERRED) {
        // Pre-set `MB16_SPLIT8` and reset stale previous-frame `b8_dec` slots to `B8_DEFERRED`
        // in case `k_enc_pass3a_mb16` rejects 16x16 intra and splits to `Even8` + `Odd8`.
        mb16_dec[mi].kind = MB16_SPLIT8;
        GpuB8Dec bd;
        bd.kind = B8_DEFERRED; bd.param = 0u; bd.has_resid = 0u;
        bd.tx_y = 0u; bd.split_4x4 = 0u; bd.chroma_mode = 0u;
        bd.mv_dx = 0; bd.mv_dy = 0; bd._pad = 0u;
        bd.off_y[0] = -1; bd.off_y[1] = -1; bd.off_y[2] = -1; bd.off_y[3] = -1;
        bd.off_co = -1; bd.off_cg = -1; bd.rd_cost = 1e30f;
        for (uint dy = 0u; dy < 2u; ++dy) {
            if (by0 + dy >= u.bh) continue;
            for (uint dx = 0u; dx < 2u; ++dx) {
                if (bx0 + dx >= u.bw) continue;
                b8_dec[(by0 + dy) * u.bw + (bx0 + dx)] = bd;
            }
        }
        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_MB16_INTRA], 1u, memory_order_relaxed);
        wl_mb16_intra[p] = mi;
        bump_indirect_1(indirect, IND_PASS3A_MB16);
        return;
    }
    if (mk != MB16_SPLIT8) return;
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
    if (((u.enable_flags & EF_LOSSLESS) == 0u) && full_16 && def_cnt == 4u) {
        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_MB16_INTRA], 1u, memory_order_relaxed);
        wl_mb16_intra[p] = mi;
        bump_indirect_1(indirect, IND_PASS3A_MB16);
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
                        bump_indirect_1(indirect, IND_PASS3B_ODD8);
                    } else {
                        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_EVEN_INTRA], 1u, memory_order_relaxed);
                        wl_b8_even_intra[p] = bi;
                        bump_indirect_1(indirect, IND_PASS3A_EVEN8);
                        bump_indirect_div64(indirect, IND_PASS3A_MARK_READY, p);
                    }
                }
            }
        }
    }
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
    device atomic_uint* indirect [[buffer(12)]],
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

    // Compact ~4,600 B TG footprint -> 7 TGs/core x 1 SIMD = 7 SIMDs/core (+75% occupancy!)
    threadgroup short tg_sy[256], tg_sco[256], tg_scg[256];
    threadgroup short tg_py[256], tg_pco[256], tg_pcg[256];
    threadgroup int   tg_raw[256];
    threadgroup CheckerBordersTG cb_y, cb_co, cb_cg;
    threadgroup uint*  tg_red   = nullptr;
    threadgroup short* tg_small = (threadgroup short*)(tg_raw + 192);

    tg_read_block_plane<MB16_TG>(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 16u, tg_sy, tid);
    tg_read_block_plane<MB16_TG>(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 16u, tg_sco, tid);
    tg_read_block_plane<MB16_TG>(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 16u, tg_scg, tid);

    bool effort_fast = (u.enable_flags & EF_EFFORT_FAST) != 0u;
    bool effort_fastest = (u.enable_flags & EF_EFFORT_FASTEST) != 0u;
    float fast_ui_split = (effort_fast && u.qstep > 4)
        ? tg_mb16_split8_ui_proxy_32(tg_sy, tg_sco, tg_scg, u.lambda, sym_cost(lut, CTX_MB16_MODE, 4u), tid, true, true)
        : 1e30f;
    if (effort_fastest && fast_ui_split < 1e29f && u.qstep <= 240) {
        if (tid == 0u) {
            for (uint dy = 0u; dy < 2u; ++dy) {
                for (uint dx = 0u; dx < 2u; ++dx) {
                    uint bx = bx0 + dx, by = by0 + dy;
                    uint bi = by * u.bw + bx;
                    if (((bx + by) & 1u) != 0u) {
                        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_ODD], 1u, memory_order_relaxed);
                        wl_b8_odd[p] = bi;
                        bump_indirect_1(indirect, IND_PASS3B_ODD8);
                    } else {
                        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_EVEN_INTRA], 1u, memory_order_relaxed);
                        wl_b8_even_intra[p] = bi;
                        bump_indirect_1(indirect, IND_PASS3A_EVEN8);
                        bump_indirect_div64(indirect, IND_PASS3A_MARK_READY, p);
                    }
                }
            }
        }
        return;
    }

    device const short* rec_y  = recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u);
    device const short* rec_co = recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u);
    device const short* rec_cg = recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u);
    tg_gather_checker_borders(rec_y,  u.width, u.height, ready, u.bw, u.bh, bx0, by0, 16u, 128, cb_y,  tid);
    tg_gather_checker_borders(rec_co, u.width, u.height, ready, u.bw, u.bh, bx0, by0, 16u, 0,   cb_co, tid);
    tg_gather_checker_borders(rec_cg, u.width, u.height, ready, u.bw, u.bh, bx0, by0, 16u, 0,   cb_cg, tid);

    // Single-pass register-only 6-mode checker SAD scan (modes 6..11, 0 intermediate barriers!)
    uint ksads[6];
    tg_checker_6mode_sad_mt<MB16_TG>(tg_sy, cb_y, ksads, tg_red, tid);
    uint m0 = INTRA_CHECKER_PLANAR, m1 = INTRA_CHECKER_DC;
    uint sad0 = 0xFFFFFFFFu, sad1 = 0xFFFFFFFFu;
    for (uint k = 0u; k < 6u; ++k) {
        uint s = ksads[k];
        if (s < sad0) { sad1 = sad0; m1 = m0; sad0 = s; m0 = 6u + k; }
        else if (s < sad1) { sad1 = s; m1 = 6u + k; }
    }

    uint cands[2] = { m0, m1 };
    uint n_cands = (effort_fast || sad0 * 10u <= sad1 * 9u) ? 1u : 2u;
    float best_cost = 1e30f;
    uint best_mode = m0;

    #pragma clang loop unroll(disable)
    for (uint ci = 0u; ci < n_cands; ++ci) {
        uint mode = cands[ci];
        tg_predict_checker_nxn<MB16_TG>(cb_y,  0u, mode, tg_py,  tid);
        tg_predict_checker_nxn<MB16_TG>(cb_co, 1u, mode, tg_pco, tid);
        tg_predict_checker_nxn<MB16_TG>(cb_cg, 2u, mode, tg_pcg, tid);
        ResidResult rr = tg_encode_resid_16_mt<true, MB16_TG>(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, true, false, u, lut, counters, coeff_pool,
            tg_py, nullptr, nullptr, tg_small, tg_raw, tg_raw, tg_red, tid
        );
        float bits = sym_cost(lut, CTX_MB16_MODE, 2u) + sym_cost(lut, CTX_INTRA_EVEN, mode - 6u) + rr.bits;
        float cost = rr.sse + u.lambda * bits;
        if (cost < best_cost) {
            best_cost = cost;
            best_mode = mode;
        }
    }

    bool cb_clobbered = false;
    bool accept_16 = (best_cost <= u.lambda * 14.0f);
    if (!accept_16 && effort_fast && u.qstep > 4) {
        float eff_mb_qpx2 = min(u.q_px * u.q_px, 625.0f);
        float mb16_ceil = (effort_fastest && ((u.enable_flags & EF_REFINE_PASS) == 0u))
            ? 1e30f
            : max(1.75f * eff_mb_qpx2 * 256.0f + 8000.0f, u.lambda * 96.0f);
        accept_16 = (best_cost <= fast_ui_split * 1.02f) && (best_cost < mb16_ceil);
    } else if (!accept_16) {
        cb_clobbered = true;
        threadgroup short* sy8    = tg_py;
        threadgroup short* sco8   = tg_py + 64;
        threadgroup short* scg8   = tg_py + 128;
        threadgroup short* res8   = tg_py + 192;
        threadgroup short* py8    = tg_pco;
        threadgroup short* pco8   = tg_pco + 64;
        threadgroup short* pcg8   = tg_pco + 128;
        threadgroup short* q8     = tg_pco + 192;
        threadgroup short* rec8   = tg_pcg;
        threadgroup short* oy8    = tg_pcg + 64;
        threadgroup short* oco8   = tg_pcg + 128;
        threadgroup short* ocg8   = tg_pcg + 192;
        threadgroup short* bq8    = (threadgroup short*)(tg_raw + 64);
        threadgroup short* cand8  = (threadgroup short*)(tg_raw + 96);
        threadgroup short* small8 = (threadgroup short*)(tg_raw + 128);
        threadgroup uchar* mag8   = (threadgroup uchar*)(tg_raw + 160);

        float split_c = u.lambda * sym_cost(lut, CTX_MB16_MODE, 4u);
        #pragma clang loop unroll(disable)
        for (uint q_idx = 0u; q_idx < 4u && split_c <= best_cost * 1.02f; ++q_idx) {
            uint qy = q_idx >> 1, qx = q_idx & 1u;
            uint qbx = bx0 + qx;
            uint qby = by0 + qy;
            for (uint i = tid; i < 64u; i += MB16_TG) {
                uint idx16 = (qy * 8u + (i >> 3)) * 16u + (qx * 8u + (i & 7u));
                sy8[i]  = tg_sy[idx16];
                sco8[i] = tg_sco[idx16];
                scg8[i] = tg_scg[idx16];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            tg_gather_checker_borders(rec_y,  u.width, u.height, ready, u.bw, u.bh, qbx, qby, 8u, 128, cb_y,  tid);
            tg_gather_checker_borders(rec_co, u.width, u.height, ready, u.bw, u.bh, qbx, qby, 8u, 0,   cb_co, tid);
            tg_gather_checker_borders(rec_cg, u.width, u.height, ready, u.bw, u.bh, qbx, qby, 8u, 0,   cb_cg, tid);
            tg_predict_checker_nxn<MB16_TG>(cb_y,  0u, INTRA_CHECKER_PLANAR, py8,  tid);
            tg_predict_checker_nxn<MB16_TG>(cb_co, 1u, INTRA_CHECKER_PLANAR, pco8, tid);
            tg_predict_checker_nxn<MB16_TG>(cb_cg, 2u, INTRA_CHECKER_PLANAR, pcg8, tid);
            ResidResult r8 = tg_encode_resid_8_mt<true, MB16_TG>(
                sy8, sco8, scg8, py8, pco8, pcg8, true, false, u, lut, counters, coeff_pool,
                oy8, oco8, ocg8, res8, q8, rec8, bq8, cand8, small8, tg_raw, tg_raw, mag8, tg_red, tid
            );
            split_c += r8.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + 2.0f + r8.bits);
        }
        accept_16 = (best_cost <= split_c * 1.02f);
    }

    if (accept_16) {
        if (cb_clobbered) {
            tg_gather_checker_borders(rec_y,  u.width, u.height, ready, u.bw, u.bh, bx0, by0, 16u, 128, cb_y,  tid);
            tg_gather_checker_borders(rec_co, u.width, u.height, ready, u.bw, u.bh, bx0, by0, 16u, 0,   cb_co, tid);
            tg_gather_checker_borders(rec_cg, u.width, u.height, ready, u.bw, u.bh, bx0, by0, 16u, 0,   cb_cg, tid);
        }
        tg_predict_checker_nxn<MB16_TG>(cb_y,  0u, best_mode, tg_py,  tid);
        tg_predict_checker_nxn<MB16_TG>(cb_co, 1u, best_mode, tg_pco, tid);
        tg_predict_checker_nxn<MB16_TG>(cb_cg, 2u, best_mode, tg_pcg, tid);
        tg_write_block_plane<MB16_TG>(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 16u, tg_py,  tid);
        tg_write_block_plane<MB16_TG>(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 16u, tg_pco, tid);
        tg_write_block_plane<MB16_TG>(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 16u, tg_pcg, tid);
        for (uint i = tid; i < 256u; i += MB16_TG) {
            tg_sy[i]  = short(int(tg_sy[i])  - int(tg_py[i]));
            tg_sco[i] = short(int(tg_sco[i]) - int(tg_pco[i]));
            tg_scg[i] = short(int(tg_scg[i]) - int(tg_pcg[i]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ResidResult best_rr = tg_encode_resid_16_from_res_rdoq_mt<MB16_TG>(
            tg_sy, tg_sco, tg_scg, true, u, lut, counters, coeff_pool,
            tg_py, tg_pco, tg_pcg, (threadgroup uchar*)(tg_pcg + 64), tg_raw, tid
        );
        tg_reconstruct_16_add_from_pool_mt<MB16_TG>(
            recon_dpb, coeff_pool, x0, y0, best_rr, u, tg_py, tg_pcg, tg_raw, tid
        );
        if (tid == 0u) {
            GpuMb16Dec d;
            d.kind = MB16_INTRA; d.param = uchar(best_mode); d.has_resid = 1u;
            d.tx_y = best_rr.tx_y; d.chroma_mode = best_rr.chroma_mode; d._pad0 = 0u;
            d.mv_dx_q = 0; d.mv_dy_q = 0; d.solid_y = 0; d.solid_co = 0; d.solid_cg = 0;
            d.off_y = best_rr.off_y[0]; d.off_co = best_rr.off_co; d.off_cg = best_rr.off_cg; d._pad1 = 0u;
            mb16_dec[mi] = d;
            uint p = atomic_fetch_add_explicit(&counters[CNT_PASS3A_MB16_ACC], 1u, memory_order_relaxed);
            wl_mb16_accepted[p] = mi;
            bump_indirect_div64(indirect, IND_PASS3A_MARK_READY, p);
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
                        bump_indirect_1(indirect, IND_PASS3B_ODD8);
                    } else {
                        uint p = atomic_fetch_add_explicit(&counters[CNT_WL_B8_EVEN_INTRA], 1u, memory_order_relaxed);
                        wl_b8_even_intra[p] = bi;
                        bump_indirect_1(indirect, IND_PASS3A_EVEN8);
                        bump_indirect_div64(indirect, IND_PASS3A_MARK_READY, p);
                    }
                }
            }
        }
    }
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
    threadgroup short tg_res[64], tg_q[64], tg_rec[64], tg_bq[64], tg_cand[64];
    threadgroup short tg_small[16];
    threadgroup int   tg_raw[80]; // [0..63] in-place DCT/IDCT/up, [64..79] uchar tg_mag[64]!
    threadgroup CheckerBordersTG cb_y, cb_co, cb_cg;
    threadgroup uchar* tg_mag = (threadgroup uchar*)(tg_raw + 64);

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 8u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 8u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 8u, tg_scg, tid);

    device const short* rec_y  = recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u);
    device const short* rec_co = recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u);
    device const short* rec_cg = recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u);
    tg_gather_checker_borders(rec_y,  u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, 128, cb_y,  tid);
    tg_gather_checker_borders(rec_co, u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, 0,   cb_co, tid);
    tg_gather_checker_borders(rec_cg, u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, 0,   cb_cg, tid);

    uint ksads[6];
    tg_checker_6mode_sad_mt<32u>(tg_sy, cb_y, ksads, nullptr, tid);
    uint m0 = INTRA_CHECKER_PLANAR, m1 = INTRA_CHECKER_DC;
    uint sad0 = 0xFFFFFFFFu, sad1 = 0xFFFFFFFFu;
    for (uint k = 0u; k < 6u; ++k) {
        uint s = ksads[k];
        if (s < sad0) { sad1 = sad0; m1 = m0; sad0 = s; m0 = 6u + k; }
        else if (s < sad1) { sad1 = s; m1 = 6u + k; }
    }

    bool effort_fast = (u.enable_flags & EF_EFFORT_FAST) != 0u;
    uint cands[2] = { m0, m1 };
    uint n_cands = (effort_fast || sad0 * 10u <= sad1 * 9u) ? 1u : 2u;
    uint best_mode = m0;
    if (n_cands == 2u) {
        float best_p = 1e30f;
        #pragma clang loop unroll(disable)
        for (uint ci = 0u; ci < 2u; ++ci) {
            uint mode = cands[ci];
            tg_predict_checker_nxn(cb_y, 0u, mode, tg_py, tid);
            for (uint i = tid; i < 64u; i += 32u) tg_res[i] = short(int(tg_sy[i]) - int(tg_py[i]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float yb = 0.0f, yd = 0.0f;
            tg_quantize_fast_probe_t<8u>(tg_res, TX_DCT_DCT, u.qstep, false, u.lambda, lut, tg_raw, tg_raw, yb, yd, tid);
            float pcost = yd + u.lambda * (sym_cost(lut, CTX_INTRA_EVEN, mode - 6u) + yb);
            if (pcost < best_p) { best_p = pcost; best_mode = mode; }
        }
    }

    tg_predict_checker_nxn(cb_y,  0u, best_mode, tg_py,  tid);
    tg_predict_checker_nxn(cb_co, 1u, best_mode, tg_pco, tid);
    tg_predict_checker_nxn(cb_cg, 2u, best_mode, tg_pcg, tid);
    ResidResult best_rr = tg_encode_resid_8(
        tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, true, true, u, lut, counters, coeff_pool,
        tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_raw, tg_mag, tid
    );
    float best_cost = best_rr.sse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 2u) + sym_cost(lut, CTX_INTRA_EVEN, best_mode - 6u) + best_rr.bits);

    tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_oy, tid);
    tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_oco, tid);
    tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_ocg, tid);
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
    #pragma clang loop unroll(disable)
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
                #pragma clang loop unroll(disable)
                for (uint sb = 0u; sb < 4u; ++sb) {
                    uint sy = sb >> 1, sx = sb & 1u;
                    int off = d.off_y[sb];
                    if (off >= 0) {
                        tg_dequant_and_inv_tx_2d_t<4u>(coeff_pool + off, uint(d.tx_y), u.qstep, tg_small, tg_dq, tg_tmp, tid);
                        if (tid < 16u) {
                            tg_res[(sy * 4u + (tid >> 2)) * 8u + (sx * 4u + (tid & 3u))] = tg_small[tid];
                        }
                    } else if (tid < 16u) {
                        tg_res[(sy * 4u + (tid >> 2)) * 8u + (sx * 4u + (tid & 3u))] = 0;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else if (d.off_y[0] >= 0) {
                tg_dequant_and_inv_tx_2d_t<8u>(coeff_pool + d.off_y[0], uint(d.tx_y), u.qstep, tg_res, tg_dq, tg_tmp, tid);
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
                    tg_dequant_and_inv_tx_2d_t<4u>(coeff_pool + off, TX_DCT_DCT, q420, tg_small, tg_dq, tg_tmp, tid);
                } else {
                    for (uint i = tid; i < 16u; i += 32u) tg_small[i] = 0;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                tg_upsample_2x_bilinear(tg_small, 4u, tg_res, tg_tmp, tid);
            } else {
                uint ctx_c = (uint(d.tx_y) == TX_IDTX) ? TX_IDTX : TX_DCT_DCT;
                if (off >= 0) {
                    tg_dequant_and_inv_tx_2d_t<8u>(coeff_pool + off, ctx_c, u.chroma_qstep, tg_res, tg_dq, tg_tmp, tid);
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
    device GpuPalettePayload* pal_pool [[buffer(10)]],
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

    // Compact 2,552 B TG memory (12 TGs/core!) — in-place DCT/IDCT & aliased tg_mag/pal_*!
    threadgroup short tg_sy[64], tg_sco[64], tg_scg[64];
    threadgroup short tg_py[64], tg_pco[64], tg_pcg[64];
    threadgroup short tg_oy[64], tg_oco[64], tg_ocg[64];
    threadgroup short tg_res[64], tg_q[64], tg_rec[64], tg_bq[64], tg_cand[64];
    threadgroup short tg_small[16];
    threadgroup ulong tg_raw_u64[40]; // 320 B (8-byte aligned): tg_raw[64]+tg_mag[64] OR pal_c[8]+pal_i[64] (128 B)!
    threadgroup CheckerBordersTG cb_y, cb_co, cb_cg;
    threadgroup int*    tg_raw  = (threadgroup int*)tg_raw_u64;
    threadgroup uchar*  tg_mag  = (threadgroup uchar*)(tg_raw + 64);
    threadgroup short3* pal_c   = (threadgroup short3*)tg_raw_u64;
    threadgroup uchar*  pal_i   = (threadgroup uchar*)(tg_raw_u64 + 8);

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 8u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 8u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 8u, tg_scg, tid);

    GpuB8Dec saved = b8_dec[bi];
    bool have_saved = (saved.kind != B8_UNDECIDED && saved.kind != B8_DEFERRED);
    float best_cost = have_saved ? saved.rd_cost : 1e30f;
    bool intra_won = false;
    GpuB8Dec best_d = saved;

    bool effort_fast = (u.enable_flags & EF_EFFORT_FAST) != 0u;
    bool effort_fastest = (u.enable_flags & EF_EFFORT_FASTEST) != 0u;
    bool odd_pal_checked = false;
    bool odd_pal_possible = true;
    bool pal_done = false;
    #pragma clang loop unroll(disable)
    for (uint p_stage = 0u; p_stage < 2u && !pal_done; ++p_stage) {
        bool run_pal = false;
        if (p_stage == 0u) {
            if (effort_fastest && has_coarse && (u.enable_flags & EF_PALETTE) != 0u && (!have_saved || best_cost > u.lambda * 18.0f)) {
                odd_pal_checked = true;
                run_pal = true;
            }
        } else {
            bool need_checker = !has_coarse || ((u.enable_flags & EF_CHECKERBOARD) != 0u);
            bool any_avail = false;
            if (need_checker) {
                short cy_dc  = has_coarse ? short(sample_coarse(coarse_y,  u.bw, u.bh, int(bx), int(by))) : short(128);
                short cco_dc = has_coarse ? short(sample_coarse(coarse_co, u.bw, u.bh, int(bx), int(by))) : short(0);
                short ccg_dc = has_coarse ? short(sample_coarse(coarse_cg, u.bw, u.bh, int(bx), int(by))) : short(0);

                device const short* rec_y  = recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u);
                device const short* rec_co = recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u);
                device const short* rec_cg = recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u);
                tg_gather_checker_borders(rec_y,  u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, cy_dc,  cb_y,  tid);
                tg_gather_checker_borders(rec_co, u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, cco_dc, cb_co, tid);
                tg_gather_checker_borders(rec_cg, u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, ccg_dc, cb_cg, tid);
                any_avail = (cb_y.has_top | cb_y.has_bot | cb_y.has_left | cb_y.has_right) != 0u;
            }
            uint m0 = has_coarse ? INTRA_COARSE_SMOOTH : INTRA_CHECKER_PLANAR;
            uint m1 = has_coarse ? INTRA_COARSE_FLAT   : INTRA_CHECKER_DC;
            uint sad0 = 0xFFFFFFFFu, sad1 = 0xFFFFFFFFu;

            if (has_coarse) {
                uint csads[6];
                tg_coarse_6mode_sad(tg_sy, coarse_y, u.bw, u.bh, x0, y0, 8u, csads, tid);
                for (uint m = 0u; m < 6u; ++m) {
                    uint s = csads[m];
                    if (s < sad0) { sad1 = sad0; m1 = m0; sad0 = s; m0 = m; }
                    else if (s < sad1) { sad1 = s; m1 = m; }
                }
                if ((u.enable_flags & EF_CHECKERBOARD) != 0u && any_avail) {
                    uint ksads[6];
                    tg_checker_6mode_sad_mt<32u>(tg_sy, cb_y, ksads, nullptr, tid);
                    for (uint k = 0u; k < 6u; ++k) {
                        uint s = ksads[k];
                        if (s < sad0) { sad1 = sad0; m1 = m0; sad0 = s; m0 = 6u + k; }
                        else if (s < sad1) { sad1 = s; m1 = 6u + k; }
                    }
                }
            } else {
                uint ksads[6];
                tg_checker_6mode_sad_mt<32u>(tg_sy, cb_y, ksads, nullptr, tid);
                for (uint k = 0u; k < 6u; ++k) {
                    uint s = ksads[k];
                    if (s < sad0) { sad1 = sad0; m1 = m0; sad0 = s; m0 = 6u + k; }
                    else if (s < sad1) { sad1 = s; m1 = 6u + k; }
                }
            }

            uint cands[2] = { m0, m1 };
            uint n_cands = (effort_fast || sad0 * 10u <= sad1 * 9u) ? 1u : 2u;
            uint win_mode = m0;
            if (n_cands == 2u) {
                float best_p = 1e30f;
                #pragma clang loop unroll(disable)
                for (uint ci = 0u; ci < 2u; ++ci) {
                    uint mode = cands[ci];
                    if (mode >= 6u) {
                        tg_predict_checker_nxn(cb_y, 0u, mode, tg_py, tid);
                    } else {
                        tg_predict_coarse_block(coarse_y, u.bw, u.bh, 0u, x0, y0, 8u, mode, tg_py, tid);
                    }
                    for (uint i = tid; i < 64u; i += 32u) tg_res[i] = short(int(tg_sy[i]) - int(tg_py[i]));
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    float yb = 0.0f, yd = 0.0f;
                    tg_quantize_fast_probe_t<8u>(tg_res, TX_DCT_DCT, u.qstep, false, u.lambda, lut, tg_raw, tg_raw, yb, yd, tid);
                    float mbits = has_coarse ? sym_cost(lut, CTX_INTRA_ODD, mode) : sym_cost(lut, CTX_INTRA_EVEN, mode - 6u);
                    float pcost = yd + u.lambda * (mbits + yb);
                    if (pcost < best_p) { best_p = pcost; win_mode = mode; }
                }
            }
            {
                uint mode = win_mode;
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
                    tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_raw, tg_mag, tid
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
                }
            }
            if ((!odd_pal_checked || odd_pal_possible)
                && has_coarse
                && (u.enable_flags & EF_PALETTE) != 0u
                && best_cost > u.lambda * 22.0f) {
                run_pal = true;
            }
        }

        if (run_pal) {
            bool pal_early = (p_stage == 0u);
            uint pk; float psse, pbits;
            bool pal_ok = tg_fit_palette_8x8(tg_sy, tg_sco, tg_scg, u.qstep, lut, pal_c, pal_i, pk, psse, pbits, tid);
            if (pal_early) odd_pal_possible = pal_ok;
            if (pal_ok && (!pal_early || psse == 0.0f)) {
                float pcost = psse + u.lambda * (sym_cost(lut, CTX_B8_MODE, 5u) + pbits);
                bool accept_pal = pal_early ? (!have_saved || pcost < best_cost) : (pcost < best_cost);
                if (accept_pal && pal_early) {
                    short3 mc; float flat_sse;
                    tg_mean_color_tg(tg_sy, tg_sco, tg_scg, 64u, mc, flat_sse, tid);
                    accept_pal = (pcost < flat_sse * 0.85f);
                }
                if (accept_pal) {
                    int pidx = -1;
                    if (tid == 0u) pidx = bump_alloc_pal(counters, u);
                    pidx = simd_broadcast_first(pidx);
                    if (pidx >= 0) {
                        best_cost = pcost;
                        intra_won = true;
                        best_d.kind = B8_PALETTE; best_d.param = 0u; best_d.has_resid = 0u;
                        best_d.tx_y = 0u; best_d.split_4x4 = 0u; best_d.chroma_mode = 0u;
                        best_d.mv_dx = 0; best_d.mv_dy = 0;
                        best_d.off_y[0] = pidx; best_d.off_y[1] = -1; best_d.off_y[2] = -1; best_d.off_y[3] = -1;
                        best_d.off_co = -1; best_d.off_cg = -1; best_d.rd_cost = pcost;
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
                            tg_oy[i] = c.x; tg_oco[i] = c.y; tg_ocg[i] = c.z;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        pal_done = pal_early;
                    }
                }
            }
            if (pal_early) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (intra_won) {
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, x0, y0, 8u, tg_oy, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, x0, y0, 8u, tg_oco, tid);
        tg_write_block_plane(recon_plane_mut(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, x0, y0, 8u, tg_ocg, tid);
        if (tid == 0u) {
            ready[bi] = 1u;
            b8_dec[bi] = best_d;
        }
    } else {
        // Saved Pass-2 candidate won: reconstruct it bit-exactly into cur_recon!
        tg_reconstruct_saved_b8_pass2(
            saved, x0, y0, recon_dpb, cache_buf, coeff_pool, pal_pool, u,
            tg_py, tg_res, tg_small, tg_raw, tg_raw, tid
        );
        if (tid == 0u) ready[bi] = 1u;
    }
}

// ============================================================================================
// PASS 4: Key-Frame & Inter-Frame Parallel 2-Phase IBC Commit
// ============================================================================================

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
    threadgroup int   tg_raw[80];
    threadgroup uchar* tg_mag = (threadgroup uchar*)(tg_raw + 64);

    tg_read_block_plane(ycc_plane_ro(cur_ycc, 0u, u), u.width, u.height, x0, y0, 8u, tg_sy, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 1u, u), u.width, u.height, x0, y0, 8u, tg_sco, tid);
    tg_read_block_plane(ycc_plane_ro(cur_ycc, 2u, u), u.width, u.height, x0, y0, 8u, tg_scg, tid);

    // Read strictly from finished Pass 2/3A/3B `cur_recon` (disjoint anchor blocks!)
    tg_read_block_plane(recon_plane_ro(recon_dpb, u.cur_recon_idx, 0u, u), u.width, u.height, sx, sy, 8u, tg_py, tid);
    tg_read_block_plane(recon_plane_ro(recon_dpb, u.cur_recon_idx, 1u, u), u.width, u.height, sx, sy, 8u, tg_pco, tid);
    tg_read_block_plane(recon_plane_ro(recon_dpb, u.cur_recon_idx, 2u, u), u.width, u.height, sx, sy, 8u, tg_pcg, tid);

    uint freq = atomic_load_explicit(&ibc_mv_freq[ibc_mv_hash(dx, dy)], memory_order_relaxed);
    uint pal_min_freq = (u.width >= 2560u) ? 12u : 5u;
    float mv_bits = sym_cost(lut, CTX_B8_MODE, 3u) + ((freq >= pal_min_freq)
        ? (sym_cost(lut, CTX_IBC_PAL_IDX, 4u) + 3.0f)
        : (sym_cost(lut, CTX_IBC_PAL_IDX, IBC_CUSTOM_IDX) + cost_mv_comp_lut(lut, dx) + cost_mv_comp_lut(lut, dy)));
    float sse_nr = tg_plane_sse(tg_sy, tg_py, 64u, tid)
                 + tg_plane_sse(tg_sco, tg_pco, 64u, tid) * W_CO
                 + tg_plane_sse(tg_scg, tg_pcg, 64u, tid) * W_CG;
    float cost_nr = sse_nr + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u));

    bool lossless = (u.enable_flags & EF_LOSSLESS) != 0u;
    bool use_resid = false;
    ResidResult rr;
    rr.tx_y = 0u; rr.split_4x4 = 0u; rr.chroma_mode = 0u; rr._pad = 0u;
    rr.off_y[0] = -1; rr.off_y[1] = -1; rr.off_y[2] = -1; rr.off_y[3] = -1;
    rr.off_co = -1; rr.off_cg = -1; rr.sse = sse_nr; rr.bits = 0.0f;

    if (lossless ? (sse_nr > 0.0f) : (sse_nr > u.lambda * 1.5f)) {
        rr = tg_encode_resid_8(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, false, true, u, lut, counters, coeff_pool,
            tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_raw, tg_mag, tid
        );
        float cost_r = rr.sse + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 1u) + rr.bits);
        if (lossless || cost_r < cost_nr) {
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

// Sparse 1D over `wl_mb16_active * 4` (`ibc_elig` is blit-zeroed in CB2 -> 1 TG on cursor-drag vs 1,800!)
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
    device const uint* wl_mb16_active [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n_mb = atomic_load_explicit(&counters[CNT_WL_MB16_ACTIVE], memory_order_relaxed);
    if (gid >= n_mb * 4u) return;
    uint mi = wl_mb16_active[gid >> 2];
    if (mb16_dec[mi].kind != MB16_SPLIT8) return;
    uint sub = gid & 3u;
    uint bx = (mi % u.mb_cols) * 2u + (sub & 1u);
    uint by = (mi / u.mb_cols) * 2u + (sub >> 1);
    if (bx >= u.bw || by >= u.bh) return;
    uint bi = by * u.bw + bx;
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
    bool is_dense = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed) * 2u > u.sb_cols * u.sb_rows;
    if (is_dense) {
        uint eq_p = 0u;
        for (uint r = 0u; r < 8u; ++r) {
            uint row = (y0 + r) * u.width + x0;
            for (uint c = 0u; c < 7u; ++c) {
                if (py[row + c] == py[row + c + 1u]) eq_p += 1u;
            }
        }
        if (eq_p < 14u) return;
    }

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
    uint sb_chg = atomic_load_explicit(&counters[CNT_SB_CHANGED], memory_order_relaxed);
    bool dense_chg = sb_chg * 2u > u.sb_cols * u.sb_rows;
    bool allow_ibc = (u.ibc_y_stride == 1u) || (sb_chg >= 6u);
    uint min_elig = (u.width >= 2560u && u.bw * u.bh > 90000u) ? (dense_chg ? 96u : 16u) : 2u;
    if (allow_ibc && n >= min_elig) {
        set_indirect(indirect, IND_INTER_IBC_CLEAR, (IBC_HT_SIZE >> 2) / 256u);
        set_indirect(indirect, IND_INTER_IBC_HASH, (u.bw * u.bh + 63u) / 64u);
        set_indirect(indirect, IND_INTER_IBC_QUERY, (n + 63u) / 64u);
        set_indirect(indirect, IND_INTER_IBC_COMMIT, n);
    } else {
        set_indirect(indirect, IND_INTER_IBC_CLEAR, 0u);
        set_indirect(indirect, IND_INTER_IBC_HASH, 0u);
        set_indirect(indirect, IND_INTER_IBC_QUERY, 0u);
        set_indirect(indirect, IND_INTER_IBC_COMMIT, 0u);
    }
}

kernel void k_enc_clear_inter_ibc(
    device uint4* ibc_exact_ht [[buffer(0)]],
    device uint4* ibc_coarse_ht [[buffer(1)]],
    device uint*  ibc_pinned [[buffer(2)]],
    device uint*  ibc_mv_freq [[buffer(3)]],
    constant EncodeUniforms& u [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    constexpr uint N4 = IBC_HT_SIZE >> 2;
    if (gid < N4) {
        ibc_exact_ht[gid]  = uint4(0xFFFFFFFFu);
        ibc_coarse_ht[gid] = uint4(0xFFFFFFFFu);
    }
    uint pinned_words = (u.bw * u.bh + 31u) >> 5;
    if (gid < pinned_words) ibc_pinned[gid] = 0u;
    if (gid < IBC_FREQ_SIZE) ibc_mv_freq[gid] = 0u;
}

// Hash `cur_recon` for Inter Pass-4 IBC: all 8x8 grid positions + sub-offsets on active `row_near` rows!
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
    if (u.ibc_y_stride > 1u && row_near[by] == 0u) return;
    ulong eh0 = 0UL, ch0 = 0UL;
    if (hash_patch_ycc_contrast_both(py, pco, pcg, u.width, x0, y0, 18, eh0, ch0)) {
        uint val = (elig0 << 28) | (y0 << 14) | x0;
        uint e_idx = uint(eh0) & IBC_HT_MASK;
        uint c_idx = uint(ch0) & IBC_HT_MASK;
        if (val < atomic_load_explicit(&ibc_exact_ht[e_idx], memory_order_relaxed)) {
            atomic_fetch_min_explicit(&ibc_exact_ht[e_idx], val, memory_order_relaxed);
        }
        if (val < atomic_load_explicit(&ibc_coarse_ht[c_idx], memory_order_relaxed)) {
            atomic_fetch_min_explicit(&ibc_coarse_ht[c_idx], val, memory_order_relaxed);
        }
    }

    // On active rows, also hash sub-offsets whose 4 overlapped blocks are all `!elig`!
    if (row_near[by] != 0u && elig0 == 0u) {
        uint ystep = u.ibc_y_stride;
        uint xstep = (u.ibc_y_stride > 1u) ? 4u : 1u;
        for (uint oy = 0u; oy < 8u; oy += ystep) {
            uint sy = y0 + oy;
            if (sy + 8u > u.height) break;
            for (uint ox = 0u; ox < 8u; ox += xstep) {
                if (ox == 0u && oy == 0u) continue;
                uint sx = x0 + ox;
                if (sx + 8u > u.width) break;
                uint bx1 = (sx + 7u) >> 3;
                uint by1 = (sy + 7u) >> 3;
                if (ibc_elig[by * u.bw + bx1] != 0u || ibc_elig[by1 * u.bw + bx] != 0u || ibc_elig[by1 * u.bw + bx1] != 0u) {
                    continue;
                }
                ulong eh = 0UL, ch = 0UL;
                if (hash_patch_ycc_contrast_both(py, pco, pcg, u.width, sx, sy, 18, eh, ch)) {
                    uint val = (sy << 14) | sx;
                    uint e_idx = uint(eh) & IBC_HT_MASK;
                    uint c_idx = uint(ch) & IBC_HT_MASK;
                    if (val < atomic_load_explicit(&ibc_exact_ht[e_idx], memory_order_relaxed)) {
                        atomic_fetch_min_explicit(&ibc_exact_ht[e_idx], val, memory_order_relaxed);
                    }
                    if (val < atomic_load_explicit(&ibc_coarse_ht[c_idx], memory_order_relaxed)) {
                        atomic_fetch_min_explicit(&ibc_coarse_ht[c_idx], val, memory_order_relaxed);
                    }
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

    float max_near_sse = min(18.0f * u.q_px * u.q_px, 4096.0f);
    bool found = false;
    uint best_sx = 0u, best_sy = 0u;
    float best_sse = max_near_sse + 1.0f;

    uint cand_sx[18];
    uint cand_sy[18];
    uint cand_elig[18];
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
    const int ldx[16] = { -8, -16, -24, -32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    const int ldy[16] = { 0, 0, 0, 0, -8, -16, -18, -20, -22, -24, -26, -28, -30, -32, -36, -40 };
    for (uint li = 0u; li < 16u; ++li) {
        int sx = int(x0) + ldx[li];
        int sy = int(y0) + ldy[li];
        if (sx >= 0 && sy >= 0 && uint(sx) + 8u <= u.width && uint(sy) + 8u <= u.height) {
            uint usx = uint(sx), usy = uint(sy);
            uint bx0 = usx >> 3, bx1 = (usx + 7u) >> 3;
            uint by0 = usy >> 3, by1 = (usy + 7u) >> 3;
            uchar e_any = ibc_elig[by0 * u.bw + bx0] | ibc_elig[by0 * u.bw + bx1]
                        | ibc_elig[by1 * u.bw + bx0] | ibc_elig[by1 * u.bw + bx1];
            cand_sx[nc] = usx;
            cand_sy[nc] = usy;
            cand_elig[nc] = (e_any != 0u) ? 1u : 0u;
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
        float limit_sse = found ? best_sse : max_near_sse;
        float sse = patch_sse_ycc_8x8(sy_p, sco_p, scg_p, u.width, x0, y0, ry_p, rco_p, rcg_p, u.width, sx, sy, limit_sse);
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
    threadgroup int   tg_raw[80];
    threadgroup uchar* tg_mag = (threadgroup uchar*)(tg_raw + 64);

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
    bool lossless = (u.enable_flags & EF_LOSSLESS) != 0u;
    float sse_nr = tg_plane_sse(tg_sy, tg_py, 64u, tid)
                 + tg_plane_sse(tg_sco, tg_pco, 64u, tid) * W_CO
                 + tg_plane_sse(tg_scg, tg_pcg, 64u, tid) * W_CG;
    float best_cost = (lossless && sse_nr > 0.0f)
        ? 1e30f
        : (sse_nr + u.lambda * (mv_bits + sym_cost(lut, CTX_HAS_RESID, 0u)));
    bool use_resid = false;
    ResidResult rr;
    rr.tx_y = 0u; rr.split_4x4 = 0u; rr.chroma_mode = 0u; rr._pad = 0u;
    rr.off_y[0] = -1; rr.off_y[1] = -1; rr.off_y[2] = -1; rr.off_y[3] = -1;
    rr.off_co = -1; rr.off_cg = -1; rr.sse = sse_nr; rr.bits = 0.0f;

    if (lossless ? (sse_nr > 0.0f) : (sse_nr > u.lambda * 1.5f)) {
        rr = tg_encode_resid_8(
            tg_sy, tg_sco, tg_scg, tg_py, tg_pco, tg_pcg, false, true, u, lut, counters, coeff_pool,
            tg_oy, tg_oco, tg_ocg, tg_res, tg_q, tg_rec, tg_bq, tg_cand, tg_small, tg_raw, tg_raw, tg_mag, tid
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

// ============================================================================================
// POST-MOTION STATIONARY REFINEMENT WAKEUP & PARALLEL POST-FILTER (EXACT MIRROR OF filter.rs)
// ============================================================================================

kernel void k_enc_wake_refine_sbs(
    device uint* src_bgr_dpb [[buffer(0)]],
    device const short* cur_ycc [[buffer(1)]],
    device const short* recon_dpb [[buffer(2)]],
    device GpuSb32Dec* sb32_dec [[buffer(3)]],
    device uint* wl_sb32_changed [[buffer(4)]],
    device atomic_uint* counters [[buffer(5)]],
    constant EncodeUniforms& u [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    uint total_sbs = u.sb_cols * u.sb_rows;
    if (tgid >= total_sbs) return;
    if (sb32_dec[tgid].kind != SB32_SKIP_ZERO) return;

    uint sby = tgid / u.sb_cols;
    uint sbx = tgid % u.sb_cols;
    uint x0 = sbx * 32u;
    uint y0 = sby * 32u;
    uint max_c = (x0 < u.width)  ? min(32u, u.width - x0)  : 0u;
    uint max_r = (y0 < u.height) ? min(32u, u.height - y0) : 0u;
    uint total = max_r * max_c;

    bool from_bgra = (u.enable_flags & EF_FROM_BGRA) != 0u;
    bool skip_unchanged = (u.enable_flags & EF_SKIP_UNCHANGED_BGR) != 0u;
    device const uint* prev0_bgr = src_bgr_ro(src_bgr_dpb, u.prev0_src_idx, u);
    device uint* dst_bgr = src_bgr_mut(src_bgr_dpb, u.cur_src_idx, u);
    device const short* sy_p  = ycc_plane_ro(cur_ycc, 0u, u);
    device const short* sco_p = ycc_plane_ro(cur_ycc, 1u, u);
    device const short* scg_p = ycc_plane_ro(cur_ycc, 2u, u);
    device const short* ry_p  = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 0u, u);
    device const short* rco_p = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 1u, u);
    device const short* rcg_p = recon_plane_ro(recon_dpb, u.prev0_recon_idx, 2u, u);

    if ((u.enable_flags & EF_LOSSLESS) != 0u) {
        uint any_diff = 0u;
        for (uint i = tid; i < total; i += 128u) {
            uint r = i / max_c;
            uint c = i % max_c;
            uint idx = (y0 + r) * u.width + (x0 + c);
            short3 src_c;
            if (from_bgra) {
                uint bgr = dst_bgr[idx];
                src_c = rgb_to_ycocg(uchar((bgr >> 16) & 0xFFu), uchar((bgr >> 8) & 0xFFu), uchar(bgr & 0xFFu));
            } else {
                src_c = short3(sy_p[idx], sco_p[idx], scg_p[idx]);
            }
            if (src_c.x != ry_p[idx] || src_c.y != rco_p[idx] || src_c.z != rcg_p[idx]) {
                any_diff = 1u;
            }
        }
        threadgroup uint tg_diff[4];
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        uint s_diff = simd_any(any_diff != 0u) ? 1u : 0u;
        if (lane == 0u) tg_diff[sg] = s_diff;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((tg_diff[0] | tg_diff[1] | tg_diff[2] | tg_diff[3]) != 0u && tid == 0u) {
            sb32_dec[tgid].flags = 2u;
            atomic_fetch_add_explicit(&counters[CNT_SB_NON_EXACT], 1u, memory_order_relaxed);
        }
        return;
    }

    float acc_sse = 0.0f;
    float max_px_err = 0.0f;
    for (uint i = tid; i < total; i += 128u) {
        uint r = i / max_c;
        uint c = i % max_c;
        uint idx = (y0 + r) * u.width + (x0 + c);
        short3 src_c;
        if (from_bgra) {
            uint bgr = prev0_bgr[idx];
            src_c = rgb_to_ycocg(uchar((bgr >> 16) & 0xFFu), uchar((bgr >> 8) & 0xFFu), uchar(bgr & 0xFFu));
        } else {
            src_c = short3(sy_p[idx], sco_p[idx], scg_p[idx]);
        }
        float dy  = float(int(src_c.x) - int(ry_p[idx]));
        float dco = float(int(src_c.y) - int(rco_p[idx]));
        float dcg = float(int(src_c.z) - int(rcg_p[idx]));
        float pe = dy * dy + dco * dco * W_CO + dcg * dcg * W_CG;
        acc_sse += pe;
        max_px_err = max(max_px_err, pe);
    }

    threadgroup float tg_f[8];
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    float s_sse = simd_sum(acc_sse);
    float s_max = simd_max(max_px_err);
    if (lane == 0u) {
        tg_f[sg] = s_sse;
        tg_f[4u + sg] = s_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sb_sse = tg_f[0] + tg_f[1] + tg_f[2] + tg_f[3];
    float sb_max = max(max(tg_f[4], tg_f[5]), max(tg_f[6], tg_f[7]));
    bool wake = (sb_sse > u.refine_sse_thresh) || (sb_max * 28.0f > u.refine_sse_thresh);
    if (!wake) return;

    if (from_bgra && skip_unchanged) {
        for (uint i = tid; i < total; i += 128u) {
            uint r = i / max_c;
            uint c = i % max_c;
            uint idx = (y0 + r) * u.width + (x0 + c);
            dst_bgr[idx] = prev0_bgr[idx];
        }
    }
    if ((u.enable_flags & EF_REFINE_SLICE) != 0u) {
        // The CPU wakes this frame's share of the marked blocks (`refine_wake_cursor`).
        if (tid == 0u) {
            sb32_dec[tgid].flags = 2u;
            atomic_fetch_add_explicit(&counters[CNT_SB_NON_EXACT], 1u, memory_order_relaxed);
        }
        return;
    }
    if (tid == 0u) {
        GpuSb32Dec d = sb32_dec[tgid];
        d.kind = SB32_UNDECIDED;
        d.flags = 1u;
        d.solid_sse = 1e30f;
        sb32_dec[tgid] = d;
        uint pos = atomic_fetch_add_explicit(&counters[CNT_SB_CHANGED], 1u, memory_order_relaxed);
        wl_sb32_changed[pos] = tgid;
    }
}

kernel void k_enc_build_allow_filter(
    device const GpuSb32Dec* sb32_dec [[buffer(0)]],
    device const GpuMb16Dec* mb16_dec [[buffer(1)]],
    device const GpuB8Dec* b8_dec [[buffer(2)]],
    device uchar* allow_filter [[buffer(3)]],
    constant EncodeUniforms& u [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint bx = gid.x;
    uint by = gid.y;
    if (bx >= u.bw || by >= u.bh) return;
    uint bi = by * u.bw + bx;
    uint sb_idx = (by >> 2) * u.sb_cols + (bx >> 2);
    GpuSb32Dec sb = sb32_dec[sb_idx];
    uchar af = 0u;
    if (sb.kind == SB32_INTER) {
        af = (sb.has_resid != 0u && sb.tx_y != uchar(TX_IDTX)) ? 1u : 0u;
    } else if (sb.kind == SB32_INTRA) {
        af = (sb.tx_y < uchar(TX_IDTX)) ? 1u : 0u;
    } else if (sb.kind == SB32_SPLIT16) {
        uint mi = (by >> 1) * u.mb_cols + (bx >> 1);
        GpuMb16Dec mb = mb16_dec[mi];
        if (mb.kind == MB16_INTER) {
            af = (mb.has_resid != 0u && mb.tx_y != uchar(TX_IDTX)) ? 1u : 0u;
        } else if (mb.kind == MB16_INTRA) {
            af = (mb.tx_y < uchar(TX_IDTX)) ? 1u : 0u;
        } else if (mb.kind == MB16_SPLIT8) {
            GpuB8Dec b8 = b8_dec[bi];
            if (b8.kind == B8_INTER) {
                af = (b8.has_resid != 0u && b8.tx_y != uchar(TX_IDTX)) ? 1u : 0u;
            } else if (b8.kind == B8_INTRA) {
                af = (b8.tx_y < uchar(TX_IDTX)) ? 1u : 0u;
            }
        }
    }
    allow_filter[bi] = af;
}

kernel void k_enc_deblock_v(
    device short* recon_dpb [[buffer(0)]],
    device const uchar* allow_filter [[buffer(1)]],
    constant EncodeUniforms& u [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint bw_full = u.width / 8u;
    uint bh_full = u.height / 8u;
    if (bw_full < 2u || bh_full < 2u) return;
    uint bx = gid.x + 1u;
    uint by_row = gid.y;
    uint pl = gid.z;
    if (bx >= bw_full || by_row >= bh_full * 8u || pl >= 3u) return;

    uint by = by_row / 8u;
    if (allow_filter[by * u.bw + (bx - 1u)] == 0u && allow_filter[by * u.bw + bx] == 0u) return;
    uint x = bx * 8u;
    if (x < 2u || x + 2u > u.width || by_row >= u.height) return;

    int pf_strength = clamp(u.qstep / 4, 1, 48);
    int strength = (pl == 0u) ? pf_strength : max((pf_strength * 3) / 4, 1);
    int beta = min(strength * 2, 64);
    int tc = max(strength / 2, 1);
    int min_v = (pl == 0u) ? 0 : -255;

    device short* plane = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
    uint row = by_row * u.width;
    int p1 = int(plane[row + x - 2u]);
    int p0 = int(plane[row + x - 1u]);
    int q0 = int(plane[row + x]);
    int q1 = int(plane[row + x + 1u]);
    if (abs(p0 - q0) < beta && abs(p1 - p0) < tc * 2 && abs(q1 - q0) < tc * 2) {
        int delta = clamp((9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4, -tc, tc);
        int d2 = delta >> 1;
        plane[row + x - 1u] = short(clamp(p0 + delta, min_v, 255));
        plane[row + x]      = short(clamp(q0 - delta, min_v, 255));
        plane[row + x - 2u] = short(clamp(p1 + d2, min_v, 255));
        plane[row + x + 1u] = short(clamp(q1 - d2, min_v, 255));
    }
}

kernel void k_enc_deblock_h(
    device short* recon_dpb [[buffer(0)]],
    device const uchar* allow_filter [[buffer(1)]],
    constant EncodeUniforms& u [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint bw_full = u.width / 8u;
    uint bh_full = u.height / 8u;
    if (bw_full < 2u || bh_full < 2u) return;
    uint x = gid.x;
    uint by = gid.y + 1u;
    uint pl = gid.z;
    if (x >= bw_full * 8u || by >= bh_full || pl >= 3u) return;

    uint bx = x / 8u;
    if (allow_filter[(by - 1u) * u.bw + bx] == 0u && allow_filter[by * u.bw + bx] == 0u) return;
    uint y = by * 8u;
    if (y < 2u || y + 2u > u.height || x >= u.width) return;

    int pf_strength = clamp(u.qstep / 4, 1, 48);
    int strength = (pl == 0u) ? pf_strength : max((pf_strength * 3) / 4, 1);
    int beta = min(strength * 2, 64);
    int tc = max(strength / 2, 1);
    int min_v = (pl == 0u) ? 0 : -255;

    device short* plane = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);
    int p1 = int(plane[(y - 2u) * u.width + x]);
    int p0 = int(plane[(y - 1u) * u.width + x]);
    int q0 = int(plane[y * u.width + x]);
    int q1 = int(plane[(y + 1u) * u.width + x]);
    if (abs(p0 - q0) < beta && abs(p1 - p0) < tc * 2 && abs(q1 - q0) < tc * 2) {
        int delta = clamp((9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4, -tc, tc);
        int d2 = delta >> 1;
        plane[(y - 1u) * u.width + x] = short(clamp(p0 + delta, min_v, 255));
        plane[y * u.width + x]        = short(clamp(q0 - delta, min_v, 255));
        plane[(y - 2u) * u.width + x] = short(clamp(p1 + d2, min_v, 255));
        plane[(y + 1u) * u.width + x] = short(clamp(q1 - d2, min_v, 255));
    }
}

kernel void k_enc_copy_dering_src(
    device const short* recon_dpb [[buffer(0)]],
    device short* cur_ycc [[buffer(1)]],
    device const uchar* allow_filter [[buffer(2)]],
    constant EncodeUniforms& u [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint bw_full = u.width / 8u;
    uint bh_full = u.height / 8u;
    if (bw_full == 0u || bh_full == 0u) return;
    uint bx = tgid.x * 4u + (sg_id & 3u);
    uint by = tgid.y * 2u + (sg_id >> 2);
    if (bx >= u.bw || by >= u.bh) return;

    uchar nb_af = 0u;
    if (lane < 9u) {
        int dx = int(lane % 3u) - 1;
        int dy = int(lane / 3u) - 1;
        int nx = int(bx) + dx;
        int ny = int(by) + dy;
        if (nx >= 0 && nx < int(bw_full) && ny >= 0 && ny < int(bh_full)) {
            nb_af = allow_filter[uint(ny) * u.bw + uint(nx)];
        }
    }
    if (!simd_any(nb_af != 0u)) return;

    uint x0 = bx * 8u;
    uint y0 = by * 8u;
    uint max_c = (x0 < u.width)  ? min(8u, u.width - x0)  : 0u;
    uint max_r = (y0 < u.height) ? min(8u, u.height - y0) : 0u;
    uint total = max_r * max_c;
    for (uint pl = 0u; pl < 3u; ++pl) {
        device const short* src = recon_plane_ro(recon_dpb, u.cur_recon_idx, pl, u);
        device short* dst = ycc_plane_mut(cur_ycc, pl, u);
        for (uint i = lane; i < total; i += 32u) {
            uint r = i / max_c;
            uint c = i % max_c;
            uint idx = (y0 + r) * u.width + (x0 + c);
            dst[idx] = src[idx];
        }
    }
}

inline int enc_dering_constrain(int diff, int s) {
    int a = abs(diff);
    if (a == 0) return 0;
    int t = max(s - (a >> 1), 0);
    return (diff < 0) ? -min(t, a) : min(t, a);
}

kernel void k_enc_dering(
    device const short* cur_ycc [[buffer(0)]],
    device short* recon_dpb [[buffer(1)]],
    device const uchar* allow_filter [[buffer(2)]],
    constant EncodeUniforms& u [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint bw_full = u.width / 8u;
    uint bh_full = u.height / 8u;
    if (u.width < 4u || u.height < 4u) return;
    uint bx = tgid.x * 4u + (sg_id & 3u);
    uint by = tgid.y * 2u + (sg_id >> 2);
    if (bx >= bw_full || by >= bh_full) return;
    if (allow_filter[by * u.bw + bx] == 0u) return;

    int pf_strength = clamp(u.qstep / 4, 1, 48);
    int pri = clamp(pf_strength / 2, 1, 20);
    uint x0 = bx * 8u;
    uint y0 = by * 8u;
    const int2 dirs[4] = { int2(1, 0), int2(0, 1), int2(1, 1), int2(1, -1) };

    for (uint pl = 0u; pl < 3u; ++pl) {
        int strength = (pl == 0u) ? pri : max((pri * 2) / 3, 1);
        int damping = max(strength * 2, 4);
        int min_v = (pl == 0u) ? 0 : -255;

        device const short* src = ycc_plane_ro(cur_ycc, pl, u);
        device short* dst = recon_plane_mut(recon_dpb, u.cur_recon_idx, pl, u);

        uint best_dir = 0u;
        int best_grad = 0x7FFFFFFF;
        for (uint di = 0u; di < 4u; ++di) {
            int dx = dirs[di].x;
            int dy = dirs[di].y;
            int local_g = 0;
            for (uint i = lane; i < 36u; i += 32u) {
                uint r = (i / 6u) + 1u;
                uint c = (i % 6u) + 1u;
                int y = int(y0 + r);
                int x = int(x0 + c);
                int v  = int(src[uint(y) * u.width + uint(x)]);
                int vp = int(src[uint(y + dy) * u.width + uint(x + dx)]);
                int vn = int(src[uint(y - dy) * u.width + uint(x - dx)]);
                local_g += abs(v - vp) + abs(v - vn);
            }
            int g = simd_sum(local_g);
            if (g < best_grad) {
                best_grad = g;
                best_dir = di;
            }
        }

        int dx = dirs[best_dir].x;
        int dy = dirs[best_dir].y;
        int sdx = -dy;
        int sdy = dx;

        for (uint i = lane; i < 64u; i += 32u) {
            uint r = i >> 3;
            uint c = i & 7u;
            uint y = y0 + r;
            uint x = x0 + c;
            if (y == 0u || y + 1u >= u.height || x == 0u || x + 1u >= u.width) continue;
            int center = int(src[y * u.width + x]);
            int p1 = int(src[uint(int(y) + dy) * u.width + uint(int(x) + dx)]);
            int p2 = int(src[uint(int(y) - dy) * u.width + uint(int(x) - dx)]);
            int s1 = int(src[uint(int(y) + sdy) * u.width + uint(int(x) + sdx)]);
            int s2 = int(src[uint(int(y) - sdy) * u.width + uint(int(x) - sdx)]);
            int sum = 4 * enc_dering_constrain(p1 - center, strength)
                    + 4 * enc_dering_constrain(p2 - center, strength)
                    + 2 * enc_dering_constrain(s1 - center, strength / 2)
                    + 2 * enc_dering_constrain(s2 - center, strength / 2);
            int delta = (sum >= 0) ? ((sum + 8) >> 4) : -((-sum + 8) >> 4);
            delta = clamp(delta, -damping, damping);
            dst[y * u.width + x] = short(clamp(center + delta, min_v, 255));
        }
    }
}

// ============================================================================================
// PER-64x64-TILE HVS PERCEPTUAL SCORER FOR TWO-TIER POST-DISSOLVE SETTLE
// (Bit-exact integer mirror of `color::score_single_tile_64`, Apple7+ M1+ compatible)
// ============================================================================================

struct TileScoreUniforms {
    uint width;
    uint height;
    uint plane_stride;
    uint recon_buf_idx;
    uint tcols;
    uint trows;
    uint _pad0;
    uint _pad1;
};

inline uint gsc_isqrt_u64(ulong n) {
    if (n < 2ul) return uint(n);
    uint lz = uint(clz(n));
    uint shift = (63u - lz) & ~1u;
    ulong bit = 1ul << shift;
    ulong rem = n;
    ulong res = 0ul;
    while (bit != 0ul) {
        ulong cand = res + bit;
        res >>= 1;
        if (rem >= cand) {
            rem -= cand;
            res += bit;
        }
        bit >>= 2;
    }
    return uint(res);
}

kernel void k_enc_score_tiles_64(
    device const uchar4* src_bgra [[buffer(0)]],
    device const short* recon_dpb [[buffer(1)]],
    device ushort* out_scores [[buffer(2)]],
    constant TileScoreUniforms& u [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint tx = tgid.x;
    uint ty = tgid.y;
    if (tx >= u.tcols || ty >= u.trows) return;

    uint x0 = tx * 64u;
    uint y0 = ty * 64u;
    uint tw = (x0 < u.width)  ? min(64u, u.width - x0)  : 0u;
    uint th = (y0 < u.height) ? min(64u, u.height - y0) : 0u;
    if (tw == 0u || th == 0u) {
        if (tid == 0u) out_scores[ty * u.tcols + tx] = 0;
        return;
    }

    ulong recon_base = ulong(u.recon_buf_idx) * ulong(u.plane_stride) * 3ul;
    device const short* ry_plane  = recon_dpb + recon_base;
    device const short* rco_plane = recon_dpb + recon_base + ulong(u.plane_stride);
    device const short* rcg_plane = recon_dpb + recon_base + ulong(u.plane_stride) * 2ul;

    uint sub_rows = (th + 7u) >> 3;
    uint sub_cols = (tw + 7u) >> 3;
    uint bx = tid >> 3;
    uint lx = tid & 7u;
    uint bw = (bx < sub_cols) ? min(8u, tw - bx * 8u) : 0u;
    bool active_col = (lx < bw);

    uint my_max_rgb_err = 0u;
    uint my_max_b8 = 0u;
    ulong my_sum_b8 = 0ul;
    uint my_num_b8 = 0u;

    for (uint by = 0u; by < sub_rows; ++by) {
        uint py0 = y0 + by * 8u;
        uint bh = min(8u, th - by * 8u);

        uint col_err_sum = 0u;
        uint col_max_pe = 0u;
        int col_sum_dy = 0;
        int col_sum_dco = 0;
        int col_sum_dcg = 0;
        uint col_flat_pairs = 0u;
        uint col_active_pairs = 0u;
        uint col_tex_grad = 0u;
        int prev_row_sy = 0;

        for (uint ly = 0u; ly < bh; ++ly) {
            int sy = 0;
            if (active_col) {
                uint px = x0 + tid;
                uint py = py0 + ly;
                uint idx = py * u.width + px;
                uchar4 bgra = src_bgra[idx];
                uchar sb = bgra.x;
                uchar sg = bgra.y;
                uchar sr = bgra.z;
                short3 sycc = rgb_to_ycocg(sr, sg, sb);
                sy = int(sycc.x);
                int sco = int(sycc.y);
                int scg = int(sycc.z);

                short ry_s  = ry_plane[idx];
                short rco_s = rco_plane[idx];
                short rcg_s = rcg_plane[idx];
                uchar3 rrgb = ycocg_to_rgb(ry_s, rco_s, rcg_s);

                uint dr = uint(abs(int(sr) - int(rrgb.x)));
                uint dg = uint(abs(int(sg) - int(rrgb.y)));
                uint db = uint(abs(int(sb) - int(rrgb.z)));
                uint px_rgb_max = max(dr, max(dg, db));
                my_max_rgb_err = max(my_max_rgb_err, px_rgb_max);

                int dy  = sy - int(ry_s);
                int dco = sco - int(rco_s);
                int dcg = scg - int(rcg_s);
                col_sum_dy  += dy;
                col_sum_dco += dco;
                col_sum_dcg += dcg;

                bool neutral_src = (uint(abs(sco)) + uint(abs(scg))) <= 12u;
                uint w_co = neutral_src ? 3u : 1u;
                uint w_cg = neutral_src ? 4u : 2u;
                uint pe = 4u * uint(dy * dy) + w_co * uint(dco * dco) + w_cg * uint(dcg * dcg);
                col_err_sum += pe;
                col_max_pe = max(col_max_pe, pe);

                if (ly > 0u) {
                    uint gv = uint(abs(sy - prev_row_sy));
                    if (gv <= 2u) col_flat_pairs += 1u;
                    else if (gv >= 8u) col_active_pairs += 1u;
                    col_tex_grad += min(gv, 64u);
                }
                prev_row_sy = sy;
            }
            int left_sy = simd_shuffle_up(sy, 1);
            if (active_col && lx > 0u) {
                uint gh = uint(abs(sy - left_sy));
                if (gh <= 2u) col_flat_pairs += 1u;
                else if (gh >= 8u) col_active_pairs += 1u;
                col_tex_grad += min(gh, 64u);
            }
        }

        for (ushort off = 4; off >= 1; off >>= 1) {
            col_err_sum      += simd_shuffle_xor(col_err_sum, off);
            col_max_pe        = max(col_max_pe, simd_shuffle_xor(col_max_pe, off));
            col_sum_dy       += simd_shuffle_xor(col_sum_dy, off);
            col_sum_dco      += simd_shuffle_xor(col_sum_dco, off);
            col_sum_dcg      += simd_shuffle_xor(col_sum_dcg, off);
            col_flat_pairs   += simd_shuffle_xor(col_flat_pairs, off);
            col_active_pairs += simd_shuffle_xor(col_active_pairs, off);
            col_tex_grad     += simd_shuffle_xor(col_tex_grad, off);
        }

        if (bx < sub_cols && lx == 0u) {
            uint npix = bw * bh;
            uint npairs = bw * (bh > 0u ? (bh - 1u) : 0u) + (bw > 0u ? (bw - 1u) : 0u) * bh;
            uint mask_q8;
            if (npairs == 0u || col_flat_pairs * 4u >= npairs) {
                if (npairs > 0u && col_flat_pairs * 2u >= npairs && col_active_pairs >= 4u) {
                    mask_q8 = 320u;
                } else {
                    mask_q8 = 256u;
                }
            } else {
                uint mean_grad = col_tex_grad / npairs;
                mask_q8 = (256u * 12u) / (12u + mean_grad);
            }

            uint mse_x16 = uint((ulong(col_err_sum) * 4ul) / ulong(npix));
            uint dc_x16 = 0u;
            if (npairs == 0u || col_flat_pairs * 2u >= npairs) {
                long dy64  = long(col_sum_dy);
                long dco64 = long(col_sum_dco);
                long dcg64 = long(col_sum_dcg);
                ulong dc_num = ulong(dy64 * dy64) * 4ul
                             + ulong(dco64 * dco64) * 6ul
                             + ulong(dcg64 * dcg64) * 6ul;
                ulong denom = ulong(npix) * ulong(npix);
                dc_x16 = uint(dc_num / denom);
            }
            uint peak_x16 = col_max_pe >> 1;
            ulong raw_b8_64 = min(ulong(0xFFFFFFFFu),
                                  ulong(mse_x16) + ulong(dc_x16) + ulong(peak_x16 >> 2));
            uint masked_b8 = uint((raw_b8_64 * ulong(mask_q8)) >> 8);
            my_max_b8 = max(my_max_b8, masked_b8);
            my_sum_b8 += ulong(masked_b8);
            my_num_b8 += 1u;
        }
    }

    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint sg_max_rgb = simd_max(my_max_rgb_err);
    uint sg_max_b8  = simd_max(my_max_b8);
    uint sg_num_b8  = simd_sum(my_num_b8);
    uint sg_sum_lo  = simd_sum(uint(my_sum_b8 & 0xFFFFul));
    uint sg_sum_hi  = simd_sum(uint(my_sum_b8 >> 16));

    threadgroup uint tg_u[6];
    threadgroup ulong tg_sum[2];
    if (lane == 0u) {
        tg_u[sg]      = sg_max_rgb;
        tg_u[2u + sg] = sg_max_b8;
        tg_u[4u + sg] = sg_num_b8;
        tg_sum[sg]    = (ulong(sg_sum_hi) << 16) + ulong(sg_sum_lo);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint tile_max_rgb = max(tg_u[0], tg_u[1]);
        ushort score = 0;
        if (tile_max_rgb > 0u) {
            uint max_b8 = max(tg_u[2], tg_u[3]);
            uint num_b8 = tg_u[4] + tg_u[5];
            ulong sum_b8 = tg_sum[0] + tg_sum[1];
            uint mean_b8 = (num_b8 > 0u) ? uint(sum_b8 / ulong(num_b8)) : 0u;
            ulong tile_energy = (ulong(max_b8) + ulong(mean_b8)) * 16ul;
            uint sq = gsc_isqrt_u64(tile_energy);
            score = ushort(clamp(sq, 1u, 65535u));
        }
        out_scores[ty * u.tcols + tx] = score;
    }
}
