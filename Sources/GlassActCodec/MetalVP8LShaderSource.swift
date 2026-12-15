#if os(macOS)
// DUAL-IMPLEMENTATION SYNC NOTICE:
// This MSL 3.1 VP8L lossless tile encoder mirrors Glass Act's CPU Rust VP8L encoder
// in `rust/webp/src/vp8l_enc*.rs` (`vp8l_enc.rs`, `vp8l_enc_transforms.rs`,
// `vp8l_lz77.rs`, `vp8l_huffman_enc.rs`) for 64x64 `exact = 1` tiles.
// Whenever RFC 9649 container framing, transform semantics, 2D distance mapping, or
// Huffman encoding changes in `rust/webp`, update this shader in the same change and
// verify `MetalVP8LTileEncoderTests` parity against `RustWebPDecoder` and Apple `ImageIO`.

internal enum MetalVP8LShaderSource {
    /// Complete self-contained MSL 3.1 (macOS 14.4+) source for the v4 high-occupancy
    /// 3-pass batched 64x64 VP8L (`exact = 1`) tile encoder:
    ///   - 1 SIMD-group (32 lanes) per tile -> 100% coalesced 128-byte loads/stores
    ///   - `<= 4.6 KB` threadgroup SRAM per pass -> 6-7x hardware occupancy across all 20 cores
    ///   - `simd_shuffle_up` / `simd_shuffle_down` register neighbor propagation
    ///   - 32-way parallel LZ77 match probe + parallel hash update + coalesced token flush
    ///   - 3-bucket compaction skipping solid tiles completely in Passes 2 & 3
    ///   1. `k_vp8l_transform`        — coalesced load + solid + in-SRAM palette / half-row strategy / 7-mode predictor / CrossColor
    ///   2. `k_vp8l_lz77`             — 32-lane parallel match probe + 2-way TG hash + zero-device-I/O lane-0 greedy walk
    ///   3. `k_vp8l_huffman_and_emit` — 5-lane parallel Huffman + 32-lane `simd_prefix_exclusive_sum` emit
    static let source: String = #"""
#include <metal_stdlib>
using namespace metal;

constant uint VP8L_TILE_W       = 64u;
constant uint VP8L_TILE_H       = 64u;
constant uint VP8L_TILE_PIXELS  = 4096u;
constant uint VP8L_OUT_STRIDE   = 16384u;
constant uint VP8L_RIFF_HDR_LEN = 20u;
constant uint VP8L_MAGIC        = 0x2Fu;
constant uint ARGB_BLACK        = 0xFF000000u;

constant uint STRAT_SOLID          = 0u;
constant uint STRAT_PALETTE        = 1u;
constant uint STRAT_DIRECT         = 2u;
constant uint STRAT_SUBGREEN       = 3u;
constant uint STRAT_SPATIAL        = 4u;
constant uint STRAT_SPATIAL_SUBGRN = 5u;

constant uint NUM_LITERAL_CODES  = 256u;
constant uint NUM_LENGTH_CODES   = 24u;
constant uint NUM_DISTANCE_CODES = 40u;
constant uint MAX_CODE_LEN       = 15u;
constant uint LEVEL1_MAX_BITS    = 7u;

// Channel offsets in flat 1152-entry tables:
//   G: [0..344), R: [344..600), B: [600..856), A: [856..1112), D: [1112..1152)
constant uint CH_OFF[5] = { 0u, 344u, 600u, 856u, 1112u };

constant uint CODE_LENGTH_CODE_ORDER[19] = {
    17u, 18u, 0u, 1u, 2u, 3u, 4u, 5u, 16u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u
};

constant uint FAST_PRED_MODES[7] = { 0u, 1u, 2u, 7u, 11u, 12u, 13u };

// Reverse lookup table for `dy in 0..=7`, `dx in -7..=8` -> plane code `1..=120` (0 = not in table).
constant uchar PLANE_LUT[128] = {
      0,   0,   0,   0,   0,   0,   0,   0,   2,   6,  14,  24,  40,  56,  74,  97,
     80,  60,  44,  28,  18,  10,   4,   1,   3,   9,  17,  27,  43,  59,  79, 102,
     88,  64,  48,  34,  22,  12,   8,   5,   7,  11,  21,  33,  47,  63,  87, 103,
     92,  72,  54,  39,  30,  20,  16,  13,  15,  19,  29,  38,  53,  71,  91, 106,
    101,  84,  68,  50,  37,  32,  26,  23,  25,  31,  36,  49,  67,  83, 100, 111,
    110,  96,  78,  66,  52,  46,  42,  35,  41,  45,  51,  65,  77,  95, 109, 116,
    115, 105,  94,  82,  70,  62,  58,  55,  57,  61,  69,  81,  93, 104, 114, 119,
    118, 113, 108,  99,  90,  86,  76,  73,  75,  85,  89,  98, 107, 112, 117, 120
};

struct TileDesc {
    uint srcOffsetBytes;
    uint srcRowStride;
};

struct TileMeta {
    uint strategy;
    uint hasAlpha;
    uint greenOnly;
    uint packedW;
    uint packedN;
    uint numColors;
    uint predSizeBits;
    uint useCC;
    uint cacheBits;
    uint tokCount;
    uint litEstBits;
    uint opaqueAlphaSym;
    uint predModes[4];
    uint ccCodes[4];
    uint palDelta[256];
};

// Off-chip per-tile scratch (14,336 B exact) used ONLY for:
//   - Pass 1: 1 KB backup of pal_colors[256] when 17 <= numColors <= 256
//   - Pass 3: 5-lane Huffman tree build arrays
struct T1DevScratch {
    uint pal_backup[256];       // 1,024 B
};

struct T3DevScratch {
    uint   h_leaves[1152];      // 4,608 B
    ushort h_ifreq[1152];       // 2,304 B
    ushort h_parent[2304];      // 4,608 B
    uchar  h_depth[2304];       // 2,304 B
}; // 13,824 B

union TileScratch {
    T1DevScratch t1;
    T3DevScratch t3;
    uint         raw[3584];     // exact 14,336 B
};

static_assert(sizeof(TileDesc)    == 8,     "TileDesc size mismatch");
static_assert(sizeof(TileMeta)    == 1104,  "TileMeta size mismatch");
static_assert(sizeof(TileScratch) == 14336, "TileScratch size mismatch");

// ============================================================================
// Pixel, Transform, Distance, and Prefix-Code Helpers
// ============================================================================

static inline uint sub_pixels(uint a, uint b) {
    uint ag = (((a & 0xFF00FF00u) >> 8) | 0x01000100u) - ((b & 0xFF00FF00u) >> 8);
    uint rb = ((a & 0x00FF00FFu) | 0x01000100u) - (b & 0x00FF00FFu);
    return ((ag & 0x00FF00FFu) << 8) | (rb & 0x00FF00FFu);
}

static inline uint sub_green(uint px) {
    uint g = (px >> 8) & 0xFFu;
    uint r = ((px >> 16) - g) & 0xFFu;
    uint b = (px - g) & 0xFFu;
    return (px & 0xFF00FF00u) | (r << 16) | b;
}

static inline uint average2(uint a0, uint a1) {
    return (((a0 ^ a1) & 0xFEFEFEFEu) >> 1) + (a0 & a1);
}

static inline uint average3(uint a0, uint a1, uint a2) {
    return average2(average2(a0, a2), a1);
}

static inline uint average4(uint a0, uint a1, uint a2, uint a3) {
    return average2(average2(a0, a1), average2(a2, a3));
}

static inline uint clip255(int v) {
    return uint(clamp(v, 0, 255));
}

static inline uint clamped_add_sub_full(uint c0, uint c1, uint c2) {
    uint a = clip255(int((c0 >> 24) & 0xFFu) + int((c1 >> 24) & 0xFFu) - int((c2 >> 24) & 0xFFu));
    uint r = clip255(int((c0 >> 16) & 0xFFu) + int((c1 >> 16) & 0xFFu) - int((c2 >> 16) & 0xFFu));
    uint g = clip255(int((c0 >>  8) & 0xFFu) + int((c1 >>  8) & 0xFFu) - int((c2 >>  8) & 0xFFu));
    uint b = clip255(int( c0        & 0xFFu) + int( c1        & 0xFFu) - int( c2        & 0xFFu));
    return (a << 24) | (r << 16) | (g << 8) | b;
}

static inline uint clamped_add_sub_half(uint c0, uint c1, uint c2) {
    uint ave = average2(c0, c1);
    int a0 = int((ave >> 24) & 0xFFu), a2 = int((c2 >> 24) & 0xFFu);
    int r0 = int((ave >> 16) & 0xFFu), r2 = int((c2 >> 16) & 0xFFu);
    int g0 = int((ave >>  8) & 0xFFu), g2 = int((c2 >>  8) & 0xFFu);
    int b0 = int( ave        & 0xFFu), b2 = int( c2        & 0xFFu);
    uint a = clip255(a0 + ((a0 - a2) / 2));
    uint r = clip255(r0 + ((r0 - r2) / 2));
    uint g = clip255(g0 + ((g0 - g2) / 2));
    uint b = clip255(b0 + ((b0 - b2) / 2));
    return (a << 24) | (r << 16) | (g << 8) | b;
}

static inline uint select_predictor(uint top, uint left, uint tl) {
    int pa_pb =
        (abs(int((left >> 24) & 0xFFu) - int((tl >> 24) & 0xFFu)) - abs(int((top >> 24) & 0xFFu) - int((tl >> 24) & 0xFFu))) +
        (abs(int((left >> 16) & 0xFFu) - int((tl >> 16) & 0xFFu)) - abs(int((top >> 16) & 0xFFu) - int((tl >> 16) & 0xFFu))) +
        (abs(int((left >>  8) & 0xFFu) - int((tl >>  8) & 0xFFu)) - abs(int((top >>  8) & 0xFFu) - int((tl >>  8) & 0xFFu))) +
        (abs(int( left        & 0xFFu) - int( tl        & 0xFFu)) - abs(int( top        & 0xFFu) - int( tl        & 0xFFu)));
    return (pa_pb <= 0) ? top : left;
}

static inline uint predict_pixel(uint mode, uint left, uint tl, uint top, uint tr) {
    switch (mode) {
        case 0u:  return ARGB_BLACK;
        case 1u:  return left;
        case 2u:  return top;
        case 3u:  return tr;
        case 4u:  return tl;
        case 5u:  return average3(left, top, tr);
        case 6u:  return average2(left, tl);
        case 7u:  return average2(left, top);
        case 8u:  return average2(tl, top);
        case 9u:  return average2(top, tr);
        case 10u: return average4(left, tl, top, tr);
        case 11u: return select_predictor(top, left, tl);
        case 12u: return clamped_add_sub_full(left, top, tl);
        case 13u: return clamped_add_sub_half(left, top, tl);
        default:  return ARGB_BLACK;
    }
}

static inline uint residual_sad(uint res) {
    uint a = uint(abs(int(char(res >> 24))));
    uint r = uint(abs(int(char(res >> 16))));
    uint g = uint(abs(int(char(res >>  8))));
    uint b = uint(abs(int(char(res))));
    return a + r + g + b;
}

static inline uint argb_l1(uint a, uint b) {
    uint da = uint(abs(int((a >> 24) & 0xFFu) - int((b >> 24) & 0xFFu)));
    uint dr = uint(abs(int((a >> 16) & 0xFFu) - int((b >> 16) & 0xFFu)));
    uint dg = uint(abs(int((a >>  8) & 0xFFu) - int((b >>  8) & 0xFFu)));
    uint db = uint(abs(int( a        & 0xFFu) - int( b        & 0xFFu)));
    return da + dr + dg + db;
}

static inline uchar color_transform_delta(char t, uchar c) {
    return uchar((int(t) * int(char(c))) >> 5);
}

static inline uint apply_cross_color_px(uint v, char g2r, char g2b, char r2b) {
    uchar g = uchar(v >> 8);
    uchar r = uchar(v >> 16);
    uchar b = uchar(v);
    uchar nr = uchar(r - color_transform_delta(g2r, g));
    uchar nb = uchar(b - color_transform_delta(g2b, g) - color_transform_delta(r2b, r));
    return (v & 0xFF00FF00u) | (uint(nr) << 16) | uint(nb);
}

static inline uint dist_to_plane_code(uint dist, uint width) {
    uint w_shift = ctz(width);
    uint dy = (dist + 7u) >> w_shift;
    if (dy <= 7u) {
        int dx = int(dist) - int(dy << w_shift);
        if (dx >= -7 && dx <= 8) {
            uchar code = PLANE_LUT[dy * 16u + uint(dx + 7)];
            if (code != 0u) return uint(code);
        }
    }
    return dist + 120u;
}

static inline uint3 prefix_encode(uint val) {
    if (val <= 4u) return uint3(val - 1u, 0u, 0u);
    uint v = val - 1u;
    uint highest_bit = 31u - clz(v);
    uint second_highest = (v >> (highest_bit - 1u)) & 1u;
    uint extra_bits = highest_bit - 1u;
    uint code = 2u * highest_bit + second_highest;
    uint extra_val = v & ((1u << extra_bits) - 1u);
    return uint3(code, extra_bits, extra_val);
}

static inline uint hash_pair_10(uint p0, uint p1) {
    return ((p0 * 0x1e35a7bdU) ^ (p1 * 0x9e3779b1U)) >> 22;
}

// ============================================================================
// Lane-0 Serial BitWriter (headers, solid tiles, sub-images)
// ============================================================================

struct SerialBW {
    device uchar* dst;
    uint bytePos;
    uint64_t acc;
    uint bits;
    uint overflow;
};

static inline void sbw_init(thread SerialBW& bw, device uchar* dst) {
    bw.dst = dst;
    bw.bytePos = VP8L_RIFF_HDR_LEN;
    bw.acc = 0ul;
    bw.bits = 0u;
    bw.overflow = 0u;
}

static inline void sbw_put(thread SerialBW& bw, uint val, uint n) {
    if (n == 0u) return;
    bw.acc |= (uint64_t(val) << bw.bits);
    bw.bits += n;
    while (bw.bits >= 8u) {
        if (bw.bytePos < VP8L_OUT_STRIDE) {
            bw.dst[bw.bytePos++] = uchar(bw.acc & 0xFFul);
        } else {
            bw.overflow = 1u;
        }
        bw.acc >>= 8;
        bw.bits -= 8u;
    }
}

static inline void write_riff_vp8l_header(device uchar* dst, uint payloadLen, uint pad) {
    uint riffSize = 4u + 8u + payloadLen + pad;
    dst[0] = 'R'; dst[1] = 'I'; dst[2] = 'F'; dst[3] = 'F';
    dst[4] = uchar(riffSize);
    dst[5] = uchar(riffSize >> 8);
    dst[6] = uchar(riffSize >> 16);
    dst[7] = uchar(riffSize >> 24);
    dst[8] = 'W'; dst[9] = 'E'; dst[10] = 'B'; dst[11] = 'P';
    dst[12] = 'V'; dst[13] = 'P'; dst[14] = '8'; dst[15] = 'L';
    dst[16] = uchar(payloadLen);
    dst[17] = uchar(payloadLen >> 8);
    dst[18] = uchar(payloadLen >> 16);
    dst[19] = uchar(payloadLen >> 24);
}

static inline void write_vp8l_5b_header(thread SerialBW& bw, uint hasAlpha) {
    sbw_put(bw, VP8L_MAGIC, 8u);
    sbw_put(bw, VP8L_TILE_W - 1u, 14u);
    sbw_put(bw, VP8L_TILE_H - 1u, 14u);
    sbw_put(bw, hasAlpha & 1u, 1u);
    sbw_put(bw, 0u, 3u);
}

static inline void write_simple_single(thread SerialBW& bw, uint sym) {
    sbw_put(bw, 1u, 1u);
    sbw_put(bw, 0u, 1u);
    if (sym <= 1u) {
        sbw_put(bw, 0u, 1u);
        sbw_put(bw, sym, 1u);
    } else {
        sbw_put(bw, 1u, 1u);
        sbw_put(bw, sym, 8u);
    }
}

// ============================================================================
// KERNEL 1: k_vp8l_transform
// 1 SIMD-group (32 lanes) per 64x64 tile. ONLY 4,112 B threadgroup SRAM!
// Uses `tokensBuf` (unused in Pass 1!) as L1d-cached `origPixels`.
// ============================================================================

struct K1TG {
    // Shared 4,096 B SRAM:
    //   - Histogram mode: hist[0..3][0..255]
    //   - Palette mode:   hist[0..1] = ht_keys[512], hist[2] = pal_colors[256], hist[3] = pal_vals_packed[256] (512 x u16)
    atomic_uint hist[4][256]; // 4,096 B
    atomic_uint pal_count;    //     4 B
    atomic_uint has_zero;     //     4 B
    uint        zero_idx;     //     4 B
    uint        _pad;         //     4 B
}; // 4,112 B!

static inline float hist_entropy_simd(threadgroup atomic_uint* h, uint lane) {
    uint tot_l = 0u;
    float xlogx_l = 0.0f;
    uint base = lane * 8u;
    for (uint k = 0u; k < 8u; ++k) {
        uint c = atomic_load_explicit(&h[base + k], memory_order_relaxed);
        if (c > 0u) {
            tot_l += c;
            if (c > 1u) {
                float cf = float(c);
                xlogx_l += cf * log2(cf);
            }
        }
    }
    uint tot = simd_sum(tot_l);
    float xlogx = simd_sum(xlogx_l);
    if (tot <= 1u) return 0.0f;
    float tf = float(tot);
    return tf * log2(tf) - xlogx;
}

static inline void zero_hist4(threadgroup atomic_uint (&h)[4][256], uint lane) {
    uint base = lane * 8u;
    for (uint c = 0u; c < 4u; ++c) {
        for (uint k = 0u; k < 8u; ++k) {
            atomic_store_explicit(&h[c][base + k], 0u, memory_order_relaxed);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

static inline uint lookup_pal_ht_tg(
    threadgroup const atomic_uint* keys,
    threadgroup const atomic_uint* vals_packed,
    uint zero_idx,
    uint px
) {
    if (px == 0u) return zero_idx;
    uint slot = (px * 0x1e35a7bdU) >> 23;
    for (uint p = 0u; p < 512u; ++p) {
        if (atomic_load_explicit(&keys[slot], memory_order_relaxed) == px) {
            uint word = atomic_load_explicit(&vals_packed[slot >> 1], memory_order_relaxed);
            return (word >> ((slot & 1u) * 16u)) & 0xFFFFu;
        }
        slot = (slot + 1u) & 511u;
    }
    return 0u;
}

static inline uint rgb10a2_to_msb8_argb(uint w) {
    uint b8 = (w >>  2) & 0xFFu;
    uint g8 = (w >> 12) & 0xFFu;
    uint r8 = (w >> 22) & 0xFFu;
    uint a8 = 0xFCu | (w >> 30);
    return (a8 << 24) | (r8 << 16) | (g8 << 8) | b8;
}

kernel void k_vp8l_transform(
    device const uchar*    inBuf       [[buffer(0)]],
    device const TileDesc* descs       [[buffer(1)]],
    device uint*           workPixels  [[buffer(2)]],
    device TileMeta*       metas       [[buffer(3)]],
    device TileScratch*    scratches   [[buffer(4)]],
    device uint*           origBuf     [[buffer(5)]], // aliases tokensBuf (unused in Pass 1!)
    device uchar*          outBytes    [[buffer(6)]],
    device uint*           outLens     [[buffer(7)]],
    device uint*           bucket0     [[buffer(8)]],
    device uint*           bucket1     [[buffer(9)]],
    device uint*           bucket2     [[buffer(10)]],
    device atomic_uint*    bucketCnts  [[buffer(11)]],
    constant uint&         tileCount   [[buffer(12)]],
    constant uint&         pixelMode   [[buffer(13)]], // 0 = BGRA8, 1 = RGB10A2 ('l10r') MSB8 split
    uint                   tileIdx     [[threadgroup_position_in_grid]],
    uint                   lane        [[thread_index_in_simdgroup]]
) {
    if (tileIdx >= tileCount) return;

    threadgroup K1TG tg;
    TileDesc desc = descs[tileIdx];
    device uint* orig    = origBuf    + tileIdx * VP8L_TILE_PIXELS;
    device uint* outWork = workPixels + tileIdx * VP8L_TILE_PIXELS;
    device T1DevScratch& sc = scratches[tileIdx].t1;

    // 1. 100% coalesced row-wise load of 64x64 BGRA8 (or RGB10A2 MSB8) -> ARGB into `orig` (stays hot in L1d).
    bool aligned4 = (((desc.srcOffsetBytes | desc.srcRowStride) & 3u) == 0u);
    bool is10Bit  = (pixelMode != 0u);
    uint pix0;
    if (aligned4) {
        pix0 = *(device const uint*)(inBuf + desc.srcOffsetBytes);
    } else {
        device const uchar* p0 = inBuf + desc.srcOffsetBytes;
        pix0 = uint(p0[0]) | (uint(p0[1]) << 8) | (uint(p0[2]) << 16) | (uint(p0[3]) << 24);
    }
    if (is10Bit) {
        pix0 = rgb10a2_to_msb8_argb(pix0);
    }

    uint alphaAnd = 0xFF000000u;
    uint diffOr   = 0u;
    if (aligned4) {
        uint rowStrideU32 = desc.srcRowStride >> 2;
        device const uint* srcU32 = (device const uint*)(inBuf + desc.srcOffsetBytes);
        if (is10Bit) {
            for (uint y = 0u; y < 64u; ++y) {
                device const uint* srow = srcU32 + y * rowStrideU32;
                device uint* drow = orig + y * 64u;
                uint pL = rgb10a2_to_msb8_argb(srow[lane]);
                uint pR = rgb10a2_to_msb8_argb(srow[lane + 32u]);
                drow[lane]       = pL;
                drow[lane + 32u] = pR;
                alphaAnd &= (pL & pR);
                diffOr   |= ((pL ^ pix0) | (pR ^ pix0));
            }
        } else {
            for (uint y = 0u; y < 64u; ++y) {
                device const uint* srow = srcU32 + y * rowStrideU32;
                device uint* drow = orig + y * 64u;
                uint pL = srow[lane];
                uint pR = srow[lane + 32u];
                drow[lane]       = pL;
                drow[lane + 32u] = pR;
                alphaAnd &= (pL & pR);
                diffOr   |= ((pL ^ pix0) | (pR ^ pix0));
            }
        }
    } else {
        for (uint y = 0u; y < 64u; ++y) {
            device const uchar* srow = inBuf + desc.srcOffsetBytes + y * desc.srcRowStride;
            device uint* drow = orig + y * 64u;
            uint oL = lane * 4u;
            uint oR = (lane + 32u) * 4u;
            uint pL = uint(srow[oL]) | (uint(srow[oL + 1u]) << 8) | (uint(srow[oL + 2u]) << 16) | (uint(srow[oL + 3u]) << 24);
            uint pR = uint(srow[oR]) | (uint(srow[oR + 1u]) << 8) | (uint(srow[oR + 2u]) << 16) | (uint(srow[oR + 3u]) << 24);
            if (is10Bit) {
                pL = rgb10a2_to_msb8_argb(pL);
                pR = rgb10a2_to_msb8_argb(pR);
            }
            drow[lane]       = pL;
            drow[lane + 32u] = pR;
            alphaAnd &= (pL & pR);
            diffOr   |= ((pL ^ pix0) | (pR ^ pix0));
        }
    }

    uint hasAlpha = ((simd_and(alphaAnd) >> 24) != 0xFFu) ? 1u : 0u;
    bool isSolid  = (simd_or(diffOr) == 0u);

    if (isSolid) {
        if (lane == 0u) {
            metas[tileIdx].strategy = STRAT_SOLID;
            metas[tileIdx].hasAlpha = hasAlpha;
            metas[tileIdx].numColors = 1u;
            device uchar* dst = outBytes + tileIdx * VP8L_OUT_STRIDE;
            SerialBW bw;
            sbw_init(bw, dst);
            write_vp8l_5b_header(bw, hasAlpha);
            sbw_put(bw, 0u, 1u); // no transforms
            sbw_put(bw, 0u, 1u); // no color cache
            sbw_put(bw, 0u, 1u); // no meta-Huffman
            write_simple_single(bw, (pix0 >>  8) & 0xFFu);
            write_simple_single(bw, (pix0 >> 16) & 0xFFu);
            write_simple_single(bw,  pix0        & 0xFFu);
            write_simple_single(bw, (pix0 >> 24) & 0xFFu);
            write_simple_single(bw, 0u);
            if (bw.bits > 0u) dst[bw.bytePos++] = uchar(bw.acc & 0xFFul);
            uint payloadLen = bw.bytePos - VP8L_RIFF_HDR_LEN;
            uint pad = payloadLen & 1u;
            if (pad != 0u) dst[bw.bytePos++] = 0u;
            write_riff_vp8l_header(dst, payloadLen, pad);
            outLens[tileIdx] = bw.bytePos;
        }
        return;
    }

    // 2. Lock-free parallel palette scan in TG SRAM (`hist[0..1]` = `ht_keys[512]`, `hist[2]` = `pal_colors[256]`).
    threadgroup atomic_uint* ht_keys   = &tg.hist[0][0];
    threadgroup atomic_uint* tg_pal    = &tg.hist[2][0];
    threadgroup atomic_uint* tg_pvals  = &tg.hist[3][0];
    for (uint k = lane; k < 512u; k += 32u) {
        atomic_store_explicit(&ht_keys[k], 0u, memory_order_relaxed);
    }
    if (lane == 0u) {
        atomic_store_explicit(&tg.pal_count, 0u, memory_order_relaxed);
        atomic_store_explicit(&tg.has_zero, 0u, memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint y = 0u; y < 64u; ++y) {
        if (atomic_load_explicit(&tg.pal_count, memory_order_relaxed) > 256u) break;
        uint rowOff = y * 64u;
        for (uint h = 0u; h < 2u; ++h) {
            uint px = orig[rowOff + h * 32u + lane];
            uint left = simd_shuffle_up(px, 1u);
            if (lane > 0u && px == left) continue;
            if (px == 0u) {
                if (atomic_exchange_explicit(&tg.has_zero, 1u, memory_order_relaxed) == 0u) {
                    uint idx = atomic_fetch_add_explicit(&tg.pal_count, 1u, memory_order_relaxed);
                    if (idx < 256u) atomic_store_explicit(&tg_pal[idx], 0u, memory_order_relaxed);
                }
            } else {
                uint slot = (px * 0x1e35a7bdU) >> 23;
                for (uint p = 0u; p < 512u; ++p) {
                    uint cur = atomic_load_explicit(&ht_keys[slot], memory_order_relaxed);
                    if (cur == px) break;
                    if (cur == 0u) {
                        uint expected = 0u;
                        if (atomic_compare_exchange_weak_explicit(
                                &ht_keys[slot], &expected, px,
                                memory_order_relaxed, memory_order_relaxed)) {
                            uint idx = atomic_fetch_add_explicit(&tg.pal_count, 1u, memory_order_relaxed);
                            if (idx < 256u) atomic_store_explicit(&tg_pal[idx], px, memory_order_relaxed);
                            break;
                        }
                        if (expected == px) break;
                    }
                    slot = (slot + 1u) & 511u;
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint numColors = atomic_load_explicit(&tg.pal_count, memory_order_relaxed);

    // 3. Transform Strategy Selection (even rows `y = 0, 2, ..., 62` -> 2x faster, exact half-scale thresholds!).
    uint strategy = STRAT_SPATIAL_SUBGRN;
    if (numColors <= 16u) {
        strategy = STRAT_PALETTE;
    } else {
        if (numColors <= 256u) {
            for (uint i = lane; i < numColors; i += 32u) {
                sc.pal_backup[i] = atomic_load_explicit(&tg_pal[i], memory_order_relaxed);
            }
        }

        // Pass A: Direct G, R, B, A on even rows.
        zero_hist4(tg.hist, lane);
        uint localNonTriv = 0u;
        for (uint y = 0u; y < 64u; y += 2u) {
            uint rowOff = y * 64u;
            uint pL = orig[rowOff + lane];
            uint pR = orig[rowOff + 32u + lane];
            uint prevL = (y > 0u) ? orig[rowOff - 64u + lane] : 0u;
            uint prevR = (y > 0u) ? orig[rowOff - 32u + lane] : 0u;
            uint leftL = simd_shuffle_up(pL, 1u);
            uint leftR = simd_shuffle_up(pR, 1u);
            uint pL31  = simd_broadcast(pL, 31u);
            if (lane == 0u) leftR = pL31;

            if (!((lane > 0u && pL == leftL) || (lane == 0u && y == 0u) || (y > 0u && pL == prevL))) {
                localNonTriv += 1u;
                atomic_fetch_add_explicit(&tg.hist[0][(pL >>  8) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[1][(pL >> 16) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[2][ pL        & 0xFFu], 1u, memory_order_relaxed);
                if (hasAlpha != 0u) atomic_fetch_add_explicit(&tg.hist[3][(pL >> 24) & 0xFFu], 1u, memory_order_relaxed);
            }
            if (!((pR == leftR) || (y > 0u && pR == prevR))) {
                localNonTriv += 1u;
                atomic_fetch_add_explicit(&tg.hist[0][(pR >>  8) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[1][(pR >> 16) & 0xFFu], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[2][ pR        & 0xFFu], 1u, memory_order_relaxed);
                if (hasAlpha != 0u) atomic_fetch_add_explicit(&tg.hist[3][(pR >> 24) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint nonTriv = simd_sum(localNonTriv);

        if (nonTriv == 0u) {
            strategy = (numColors <= 256u) ? STRAT_PALETTE : STRAT_SPATIAL_SUBGRN;
        } else {
            float h_g = hist_entropy_simd(tg.hist[0], lane);
            float h_r = hist_entropy_simd(tg.hist[1], lane);
            float h_b = hist_entropy_simd(tg.hist[2], lane);
            float h_a = (hasAlpha != 0u) ? hist_entropy_simd(tg.hist[3], lane) : 0.0f;

            // Pass B: SubGreen (R-G, B-G) + Spatial (dG, dA) on even rows.
            zero_hist4(tg.hist, lane);
            for (uint y = 0u; y < 64u; y += 2u) {
                uint rowOff = y * 64u;
                uint pL = orig[rowOff + lane];
                uint pR = orig[rowOff + 32u + lane];
                uint prevL = (y > 0u) ? orig[rowOff - 64u + lane] : 0u;
                uint prevR = (y > 0u) ? orig[rowOff - 32u + lane] : 0u;
                uint leftL = simd_shuffle_up(pL, 1u);
                uint leftR = simd_shuffle_up(pR, 1u);
                uint pL31  = simd_broadcast(pL, 31u);
                if (lane == 0u) leftR = pL31;

                if (!((lane > 0u && pL == leftL) || (lane == 0u && y == 0u) || (y > 0u && pL == prevL))) {
                    uint refPx = (lane > 0u) ? ((y > 0u) ? average2(leftL, prevL) : leftL) : prevL;
                    uint g = (pL >> 8) & 0xFFu;
                    atomic_fetch_add_explicit(&tg.hist[0][(((pL >> 16) & 0xFFu) - g) & 0xFFu], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[1][(( pL        & 0xFFu) - g) & 0xFFu], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[2][(g - ((refPx >> 8) & 0xFFu)) & 0xFFu], 1u, memory_order_relaxed);
                    if (hasAlpha != 0u) {
                        atomic_fetch_add_explicit(&tg.hist[3][(((pL >> 24) & 0xFFu) - ((refPx >> 24) & 0xFFu)) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
                if (!((pR == leftR) || (y > 0u && pR == prevR))) {
                    uint refPx = (y > 0u) ? average2(leftR, prevR) : leftR;
                    uint g = (pR >> 8) & 0xFFu;
                    atomic_fetch_add_explicit(&tg.hist[0][(((pR >> 16) & 0xFFu) - g) & 0xFFu], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[1][(( pR        & 0xFFu) - g) & 0xFFu], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[2][(g - ((refPx >> 8) & 0xFFu)) & 0xFFu], 1u, memory_order_relaxed);
                    if (hasAlpha != 0u) {
                        atomic_fetch_add_explicit(&tg.hist[3][(((pR >> 24) & 0xFFu) - ((refPx >> 24) & 0xFFu)) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
            }
            if (lane == 0u) {
                atomic_fetch_add_explicit(&tg.hist[2][0], 1u, memory_order_relaxed);
                if (hasAlpha != 0u) atomic_fetch_add_explicit(&tg.hist[3][0], 1u, memory_order_relaxed);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float h_rg = hist_entropy_simd(tg.hist[0], lane);
            float h_bg = hist_entropy_simd(tg.hist[1], lane);
            float h_dg = hist_entropy_simd(tg.hist[2], lane);
            float h_da = (hasAlpha != 0u) ? hist_entropy_simd(tg.hist[3], lane) : 0.0f;

            // Pass C: Spatial (dR, dB, dR-dG, dB-dG) on even rows.
            zero_hist4(tg.hist, lane);
            for (uint y = 0u; y < 64u; y += 2u) {
                uint rowOff = y * 64u;
                uint pL = orig[rowOff + lane];
                uint pR = orig[rowOff + 32u + lane];
                uint prevL = (y > 0u) ? orig[rowOff - 64u + lane] : 0u;
                uint prevR = (y > 0u) ? orig[rowOff - 32u + lane] : 0u;
                uint leftL = simd_shuffle_up(pL, 1u);
                uint leftR = simd_shuffle_up(pR, 1u);
                uint pL31  = simd_broadcast(pL, 31u);
                if (lane == 0u) leftR = pL31;

                if (!((lane > 0u && pL == leftL) || (lane == 0u && y == 0u) || (y > 0u && pL == prevL))) {
                    uint refPx = (lane > 0u) ? ((y > 0u) ? average2(leftL, prevL) : leftL) : prevL;
                    uint dg = (((pL >>  8) & 0xFFu) - ((refPx >>  8) & 0xFFu)) & 0xFFu;
                    uint dr = (((pL >> 16) & 0xFFu) - ((refPx >> 16) & 0xFFu)) & 0xFFu;
                    uint db = (( pL        & 0xFFu) - ( refPx        & 0xFFu)) & 0xFFu;
                    atomic_fetch_add_explicit(&tg.hist[0][dr], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[1][db], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[2][(dr - dg) & 0xFFu], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[3][(db - dg) & 0xFFu], 1u, memory_order_relaxed);
                }
                if (!((pR == leftR) || (y > 0u && pR == prevR))) {
                    uint refPx = (y > 0u) ? average2(leftR, prevR) : leftR;
                    uint dg = (((pR >>  8) & 0xFFu) - ((refPx >>  8) & 0xFFu)) & 0xFFu;
                    uint dr = (((pR >> 16) & 0xFFu) - ((refPx >> 16) & 0xFFu)) & 0xFFu;
                    uint db = (( pR        & 0xFFu) - ( refPx        & 0xFFu)) & 0xFFu;
                    atomic_fetch_add_explicit(&tg.hist[0][dr], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[1][db], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[2][(dr - dg) & 0xFFu], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[3][(db - dg) & 0xFFu], 1u, memory_order_relaxed);
                }
            }
            if (lane == 0u) {
                atomic_fetch_add_explicit(&tg.hist[0][0], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[1][0], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[2][0], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&tg.hist[3][0], 1u, memory_order_relaxed);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float h_dr  = hist_entropy_simd(tg.hist[0], lane);
            float h_db  = hist_entropy_simd(tg.hist[1], lane);
            float h_drg = hist_entropy_simd(tg.hist[2], lane);
            float h_dbg = hist_entropy_simd(tg.hist[3], lane);

            float cDirect   = h_g + h_r + h_b + h_a;
            float cSubGreen = h_g + h_rg + h_bg + h_a + 1.5f;
            float cSpatial  = h_dg + h_dr + h_db + h_da + 31.6f;
            float cSpatSG   = h_dg + h_drg + h_dbg + h_da + 33.1f;
            float bestCost  = cDirect;
            strategy        = STRAT_DIRECT;
            if (cSubGreen < bestCost) { bestCost = cSubGreen; strategy = STRAT_SUBGREEN; }
            if (cSpatial  < bestCost) { bestCost = cSpatial;  strategy = STRAT_SPATIAL; }
            if (cSpatSG   < bestCost) { bestCost = cSpatSG;   strategy = STRAT_SPATIAL_SUBGRN; }

            if (numColors <= 256u) {
                for (uint k = lane * 8u; k < lane * 8u + 8u; ++k) {
                    atomic_store_explicit(&tg.hist[0][k], 0u, memory_order_relaxed);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint y = 0u; y < 64u; y += 2u) {
                    uint rowOff = y * 64u;
                    uint pL = orig[rowOff + lane];
                    uint pR = orig[rowOff + 32u + lane];
                    uint prevL = (y > 0u) ? orig[rowOff - 64u + lane] : 0u;
                    uint prevR = (y > 0u) ? orig[rowOff - 32u + lane] : 0u;
                    uint leftL = simd_shuffle_up(pL, 1u);
                    uint leftR = simd_shuffle_up(pR, 1u);
                    uint pL31  = simd_broadcast(pL, 31u);
                    if (lane == 0u) leftR = pL31;
                    if (!((lane > 0u && pL == leftL) || (lane == 0u && y == 0u) || (y > 0u && pL == prevL))) {
                        atomic_fetch_add_explicit(&tg.hist[0][(pL * 0x1e35a7bdU) >> 24], 1u, memory_order_relaxed);
                    }
                    if (!((pR == leftR) || (y > 0u && pR == prevR))) {
                        atomic_fetch_add_explicit(&tg.hist[0][(pR * 0x1e35a7bdU) >> 24], 1u, memory_order_relaxed);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                float h_pal = hist_entropy_simd(tg.hist[0], lane);
                float cPal  = h_pal + float(numColors) * 4.5f + 24.0f;
                if (cPal < bestCost) {
                    strategy = STRAT_PALETTE;
                }
            }
        }
    }

    // 4. Execute chosen strategy (100% in TG SRAM for palette sort & lookup!).
    if (strategy == STRAT_PALETTE) {
        if (numColors > 16u) {
            for (uint i = lane; i < numColors; i += 32u) {
                atomic_store_explicit(&tg_pal[i], sc.pal_backup[i], memory_order_relaxed);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (numColors <= 4u) {
            uint c[4] = { 0u, 0u, 0u, 0u };
            for (uint k = 0u; k < numColors; ++k) c[k] = atomic_load_explicit(&tg_pal[k], memory_order_relaxed);
            uint cnt[4] = { 0u, 0u, 0u, 0u };
            for (uint i = lane; i < 4096u; i += 32u) {
                uint p = orig[i];
                if (p == c[0]) cnt[0] += 1u;
                else if (p == c[1]) cnt[1] += 1u;
                else if (numColors > 2u && p == c[2]) cnt[2] += 1u;
                else cnt[3] += 1u;
            }
            for (uint k = 0u; k < numColors; ++k) cnt[k] = simd_sum(cnt[k]);
            if (lane == 0u) {
                for (uint i = 0u; i < numColors; ++i) {
                    uint best = i;
                    for (uint j = i + 1u; j < numColors; ++j) {
                        if (cnt[j] > cnt[best]) best = j;
                    }
                    uint tc = c[i]; c[i] = c[best]; c[best] = tc;
                    uint tn = cnt[i]; cnt[i] = cnt[best]; cnt[best] = tn;
                    atomic_store_explicit(&tg_pal[i], c[i], memory_order_relaxed);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            // In-place swap-to-front greedy L1 NN tour 100% inside TG SRAM (ZERO mem_device barriers!).
            uint startLocal = 0xFFFFFFFFu;
            for (uint j = lane; j < numColors; j += 32u) {
                uint d = argb_l1(pix0, atomic_load_explicit(&tg_pal[j], memory_order_relaxed));
                uint key = (d << 9) | j;
                if (key < startLocal) startLocal = key;
            }
            uint startWin = simd_min(startLocal) & 511u;
            if (lane == 0u && startWin != 0u) {
                uint a = atomic_load_explicit(&tg_pal[0], memory_order_relaxed);
                uint b = atomic_load_explicit(&tg_pal[startWin], memory_order_relaxed);
                atomic_store_explicit(&tg_pal[0], b, memory_order_relaxed);
                atomic_store_explicit(&tg_pal[startWin], a, memory_order_relaxed);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (uint step = 1u; step < numColors; ++step) {
                uint prevC = atomic_load_explicit(&tg_pal[step - 1u], memory_order_relaxed);
                uint bestLocal = 0xFFFFFFFFu;
                for (uint j = step + lane; j < numColors; j += 32u) {
                    uint d = argb_l1(prevC, atomic_load_explicit(&tg_pal[j], memory_order_relaxed));
                    uint key = (d << 9) | j;
                    if (key < bestLocal) bestLocal = key;
                }
                uint win = simd_min(bestLocal) & 511u;
                if (lane == 0u && win != step) {
                    uint a = atomic_load_explicit(&tg_pal[step], memory_order_relaxed);
                    uint b = atomic_load_explicit(&tg_pal[win], memory_order_relaxed);
                    atomic_store_explicit(&tg_pal[step], b, memory_order_relaxed);
                    atomic_store_explicit(&tg_pal[win], a, memory_order_relaxed);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // Write delta-encoded palette & rebuild TG ht_keys + TG packed pal_vals (`tg_pvals`)!
        for (uint k = lane; k < 512u; k += 32u) {
            atomic_store_explicit(&ht_keys[k], 0u, memory_order_relaxed);
        }
        for (uint k = lane; k < 256u; k += 32u) {
            atomic_store_explicit(&tg_pvals[k], 0u, memory_order_relaxed);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lane; i < numColors; i += 32u) {
            uint c = atomic_load_explicit(&tg_pal[i], memory_order_relaxed);
            uint prevC = (i == 0u) ? 0u : atomic_load_explicit(&tg_pal[i - 1u], memory_order_relaxed);
            metas[tileIdx].palDelta[i] = (i == 0u) ? c : sub_pixels(c, prevC);
            if (c == 0u) {
                tg.zero_idx = i;
            } else {
                uint slot = (c * 0x1e35a7bdU) >> 23;
                for (uint p = 0u; p < 512u; ++p) {
                    uint expected = 0u;
                    if (atomic_compare_exchange_weak_explicit(
                            &ht_keys[slot], &expected, c,
                            memory_order_relaxed, memory_order_relaxed)) {
                        atomic_fetch_or_explicit(&tg_pvals[slot >> 1], i << ((slot & 1u) * 16u), memory_order_relaxed);
                        break;
                    }
                    slot = (slot + 1u) & 511u;
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint packedW = 64u;
        if (numColors <= 2u) {
            packedW = 8u;
            uint c0 = atomic_load_explicit(&tg_pal[0], memory_order_relaxed);
            for (uint i = lane; i < 512u; i += 32u) {
                uint b = i * 8u;
                uint v = (uint(orig[b     ] != c0)      ) |
                         (uint(orig[b + 1u] != c0) << 1u) |
                         (uint(orig[b + 2u] != c0) << 2u) |
                         (uint(orig[b + 3u] != c0) << 3u) |
                         (uint(orig[b + 4u] != c0) << 4u) |
                         (uint(orig[b + 5u] != c0) << 5u) |
                         (uint(orig[b + 6u] != c0) << 6u) |
                         (uint(orig[b + 7u] != c0) << 7u);
                outWork[i] = v << 8;
            }
        } else if (numColors <= 4u) {
            packedW = 16u;
            uint c0 = atomic_load_explicit(&tg_pal[0], memory_order_relaxed);
            uint c1 = atomic_load_explicit(&tg_pal[1], memory_order_relaxed);
            uint c2 = atomic_load_explicit(&tg_pal[2], memory_order_relaxed);
            for (uint i = lane; i < 1024u; i += 32u) {
                uint b = i * 4u;
                uint v = 0u;
                for (uint k = 0u; k < 4u; ++k) {
                    uint px = orig[b + k];
                    uint idx = (px == c0) ? 0u : ((px == c1) ? 1u : ((px == c2) ? 2u : 3u));
                    v |= idx << (k * 2u);
                }
                outWork[i] = v << 8;
            }
        } else if (numColors <= 16u) {
            packedW = 32u;
            for (uint i = lane; i < 2048u; i += 32u) {
                uint lo = lookup_pal_ht_tg(ht_keys, tg_pvals, tg.zero_idx, orig[i * 2u]);
                uint hi = lookup_pal_ht_tg(ht_keys, tg_pvals, tg.zero_idx, orig[i * 2u + 1u]);
                outWork[i] = (lo | (hi << 4)) << 8;
            }
        } else {
            packedW = 64u;
            for (uint i = lane; i < 4096u; i += 32u) {
                uint idx = lookup_pal_ht_tg(ht_keys, tg_pvals, tg.zero_idx, orig[i]);
                outWork[i] = idx << 8;
            }
        }

        if (lane == 0u) {
            metas[tileIdx].strategy       = STRAT_PALETTE;
            metas[tileIdx].hasAlpha       = hasAlpha;
            metas[tileIdx].greenOnly      = 1u;
            metas[tileIdx].packedW        = packedW;
            metas[tileIdx].packedN        = packedW * 64u;
            metas[tileIdx].numColors      = numColors;
            metas[tileIdx].predSizeBits   = 0u;
            metas[tileIdx].useCC          = 0u;
            metas[tileIdx].litEstBits     = (numColors <= 16u) ? 6u : 7u;
            metas[tileIdx].opaqueAlphaSym = 0u;
            if (packedW < 64u) {
                uint pos = atomic_fetch_add_explicit(&bucketCnts[0], 1u, memory_order_relaxed);
                bucket0[pos] = tileIdx;
            } else {
                uint pos = atomic_fetch_add_explicit(&bucketCnts[1], 1u, memory_order_relaxed);
                bucket1[pos] = tileIdx;
            }
        }
        return;
    }

    if (strategy == STRAT_DIRECT || strategy == STRAT_SUBGREEN) {
        bool doSG = (strategy == STRAT_SUBGREEN);
        for (uint i = lane; i < 4096u; i += 32u) {
            uint px = orig[i];
            outWork[i] = doSG ? sub_green(px) : px;
        }
        if (lane == 0u) {
            metas[tileIdx].strategy       = strategy;
            metas[tileIdx].hasAlpha       = hasAlpha;
            metas[tileIdx].greenOnly      = 0u;
            metas[tileIdx].packedW        = 64u;
            metas[tileIdx].packedN        = 4096u;
            metas[tileIdx].numColors      = 0u;
            metas[tileIdx].predSizeBits   = 0u;
            metas[tileIdx].useCC          = 0u;
            metas[tileIdx].litEstBits     = (hasAlpha != 0u) ? 18u : 14u;
            metas[tileIdx].opaqueAlphaSym = 0xFFu;
            uint pos = atomic_fetch_add_explicit(&bucketCnts[2], 1u, memory_order_relaxed);
            bucket2[pos] = tileIdx;
        }
        return;
    }

    // STRAT_SPATIAL or STRAT_SPATIAL_SUBGRN
    if (strategy == STRAT_SPATIAL_SUBGRN) {
        for (uint i = lane; i < 4096u; i += 32u) {
            orig[i] = sub_green(orig[i]);
        }
        simdgroup_barrier(mem_flags::mem_device);
    }

    // 7-mode fast predictor search on 2x2 (32x32) blocks with coalesced `x = bx + lane` + `simd_shuffle`.
    // Only runs exact entropy tiebreak when top-2 SAD modes are within 12.5%!
    uint blockModes[4] = { 0u, 0u, 0u, 0u };
    uint globalSad[7]  = { 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    uint tiledSadSum   = 0u;

    for (uint b = 0u; b < 4u; ++b) {
        uint bx = (b & 1u) * 32u;
        uint by = (b >> 1u) * 32u;
        uint ys = max(by, 1u);
        uint ye = by + 32u;
        bool activeX = (bx > 0u || lane > 0u);

        uint sad[7] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u };
        uint top = orig[(ys - 1u) * 64u + bx + lane];
        uint topRowLeft = (bx > 0u) ? orig[(ys - 1u) * 64u + bx - 1u] : 0u;

        for (uint y = ys; y < ye; ++y) {
            uint rowOff = y * 64u;
            uint cur = orig[rowOff + bx + lane];
            uint left = simd_shuffle_up(cur, 1u);
            if (lane == 0u && bx > 0u) left = orig[rowOff + bx - 1u];
            uint tl = simd_shuffle_up(top, 1u);
            if (lane == 0u && bx > 0u) tl = topRowLeft;

            if (activeX) {
                sad[0] += residual_sad(sub_pixels(cur, ARGB_BLACK));
                sad[1] += residual_sad(sub_pixels(cur, left));
                sad[2] += residual_sad(sub_pixels(cur, top));
                sad[3] += residual_sad(sub_pixels(cur, average2(left, top)));
                sad[4] += residual_sad(sub_pixels(cur, select_predictor(top, left, tl)));
                sad[5] += residual_sad(sub_pixels(cur, clamped_add_sub_full(left, top, tl)));
                sad[6] += residual_sad(sub_pixels(cur, clamped_add_sub_half(left, top, tl)));
            }
            top = cur;
            if (lane == 0u && bx > 0u) topRowLeft = left;
        }

        uint bestS0 = 0xFFFFFFFFu, bestI0 = 0u;
        uint bestS1 = 0xFFFFFFFFu, bestI1 = 1u;
        for (uint mi = 0u; mi < 7u; ++mi) {
            uint s = simd_sum(sad[mi]);
            globalSad[mi] += s;
            if (s < bestS0) {
                bestS1 = bestS0; bestI1 = bestI0;
                bestS0 = s;      bestI0 = mi;
            } else if (s < bestS1) {
                bestS1 = s;      bestI1 = mi;
            }
        }
        tiledSadSum += bestS0;

        if (bestS0 == 0u || bestS1 * 8u >= bestS0 * 9u) {
            blockModes[b] = FAST_PRED_MODES[bestI0];
            continue;
        }

        // Exact entropy tiebreak only on close top-2 SAD candidates!
        uint cands[2] = { FAST_PRED_MODES[bestI0], FAST_PRED_MODES[bestI1] };
        uint winMode = cands[0];
        float winEnt = 1e30f;

        for (uint ci = 0u; ci < 2u; ++ci) {
            uint m = cands[ci];
            zero_hist4(tg.hist, lane);
            top = orig[(ys - 1u) * 64u + bx + lane];
            topRowLeft = (bx > 0u) ? orig[(ys - 1u) * 64u + bx - 1u] : 0u;
            uint topRowRight = (bx + 32u < 64u) ? orig[(ys - 1u) * 64u + bx + 32u] : 0u;

            for (uint y = ys; y < ye; ++y) {
                uint rowOff = y * 64u;
                uint cur = orig[rowOff + bx + lane];
                uint left = simd_shuffle_up(cur, 1u);
                if (lane == 0u && bx > 0u) left = orig[rowOff + bx - 1u];
                uint tl = simd_shuffle_up(top, 1u);
                if (lane == 0u && bx > 0u) tl = topRowLeft;
                uint tr = simd_shuffle_down(top, 1u);
                if (lane == 31u) tr = (bx + 32u < 64u) ? topRowRight : orig[rowOff];

                if (activeX) {
                    uint res = sub_pixels(cur, predict_pixel(m, left, tl, top, tr));
                    atomic_fetch_add_explicit(&tg.hist[0][(res >>  8) & 0xFFu], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[1][(res >> 16) & 0xFFu], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.hist[2][ res        & 0xFFu], 1u, memory_order_relaxed);
                    if (hasAlpha != 0u) {
                        atomic_fetch_add_explicit(&tg.hist[3][(res >> 24) & 0xFFu], 1u, memory_order_relaxed);
                    }
                }
                top = cur;
                if (lane == 0u && bx > 0u) topRowLeft = left;
                if (lane == 31u && bx + 32u < 64u) topRowRight = orig[rowOff + bx + 32u];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float ent = hist_entropy_simd(tg.hist[0], lane) +
                        hist_entropy_simd(tg.hist[1], lane) +
                        hist_entropy_simd(tg.hist[2], lane) +
                        ((hasAlpha != 0u) ? hist_entropy_simd(tg.hist[3], lane) : 0.0f);
            if (ent < winEnt) {
                winEnt = ent;
                winMode = m;
            }
        }
        blockModes[b] = winMode;
    }

    // Zero-cost SAD-based global predictor mode collapse (`size_bits = 6`, 1x1 map).
    uint predSizeBits = 5u;
    bool allSame = (blockModes[0] == blockModes[1] && blockModes[0] == blockModes[2] && blockModes[0] == blockModes[3]);
    if (allSame) {
        predSizeBits = 6u;
    } else {
        uint gBest0 = 0xFFFFFFFFu, gI0 = 0u;
        for (uint mi = 0u; mi < 7u; ++mi) {
            if (globalSad[mi] < gBest0) { gBest0 = globalSad[mi]; gI0 = mi; }
        }
        if (gBest0 * 100u <= tiledSadSum * 102u) {
            uint gm = FAST_PRED_MODES[gI0];
            predSizeBits = 6u;
            blockModes[0] = gm; blockModes[1] = gm; blockModes[2] = gm; blockModes[3] = gm;
        }
    }

    // Apply Forward Predictor (100% coalesced, 1 load + 1 store per pixel via `simd_shuffle`!).
    {
        uint curL = orig[lane];
        uint curR = orig[32u + lane];
        uint leftL = simd_shuffle_up(curL, 1u);
        if (lane == 0u) leftL = ARGB_BLACK;
        uint leftR = simd_shuffle_up(curR, 1u);
        uint curL31 = simd_broadcast(curL, 31u);
        if (lane == 0u) leftR = curL31;
        outWork[lane]       = sub_pixels(curL, leftL);
        outWork[32u + lane] = sub_pixels(curR, leftR);

        uint topL = curL;
        uint topR = curR;
        for (uint y = 1u; y < 64u; ++y) {
            uint rowOff = y * 64u;
            curL = orig[rowOff + lane];
            curR = orig[rowOff + 32u + lane];
            leftL = simd_shuffle_up(curL, 1u);
            leftR = simd_shuffle_up(curR, 1u);
            curL31 = simd_broadcast(curL, 31u);
            if (lane == 0u) leftR = curL31;

            uint tlL = simd_shuffle_up(topL, 1u);
            uint tlR = simd_shuffle_up(topR, 1u);
            uint topL31 = simd_broadcast(topL, 31u);
            if (lane == 0u) tlR = topL31;

            uint trL = simd_shuffle_down(topL, 1u);
            uint topR0 = simd_broadcast(topR, 0u);
            if (lane == 31u) trL = topR0;
            uint trR = simd_shuffle_down(topR, 1u);
            uint curL0 = simd_broadcast(curL, 0u);
            if (lane == 31u) trR = curL0;

            uint mLeft  = blockModes[(y >> 5u) * 2u];
            uint mRight = blockModes[(y >> 5u) * 2u + 1u];
            uint predL  = (lane == 0u) ? topL : predict_pixel(mLeft, leftL, tlL, topL, trL);
            uint predR  = predict_pixel(mRight, leftR, tlR, topR, trR);
            outWork[rowOff + lane]       = sub_pixels(curL, predL);
            outWork[rowOff + 32u + lane] = sub_pixels(curR, predR);
            topL = curL;
            topR = curR;
        }
    }
    simdgroup_barrier(mem_flags::mem_device);

    // Analytical least-squares CrossColor on 2x2 (32x32) blocks (100% coalesced `x = bx + lane`!).
    uint ccCodes[4] = { 0u, 0u, 0u, 0u };
    float totalCCSaved = 0.0f;
    bool anyCC = false;

    for (uint b = 0u; b < 4u; ++b) {
        uint bx = (b & 1u) * 32u;
        uint by = (b >> 1u) * 32u;
        int sgg = 0, srr = 0, srg = 0, sbg = 0, sbr = 0;
        for (uint dy = 0u; dy < 32u; ++dy) {
            uint p = outWork[(by + dy) * 64u + bx + lane];
            int g  = int(char(p >> 8));
            int rv = int(char(p >> 16));
            int bv = int(char(p));
            sgg += g * g;
            srr += rv * rv;
            srg += rv * g;
            sbg += bv * g;
            sbr += bv * rv;
        }
        float gg = float(simd_sum(sgg));
        float rr = float(simd_sum(srr));
        float rg = float(simd_sum(srg));
        float bg = float(simd_sum(sbg));
        float br = float(simd_sum(sbr));

        int g2r_i = (gg > 0.0f) ? int(clamp(rint((rg / gg) * 32.0f), -128.0f, 127.0f)) : 0;
        float det = gg * rr - rg * rg;
        int g2b_i = 0, r2b_i = 0;
        if (det > 1e-3f) {
            g2b_i = int(clamp(rint(((rr * bg - rg * br) / det) * 32.0f), -128.0f, 127.0f));
            r2b_i = int(clamp(rint(((gg * br - rg * bg) / det) * 32.0f), -128.0f, 127.0f));
        } else if (gg > 0.0f) {
            g2b_i = int(clamp(rint((bg / gg) * 32.0f), -128.0f, 127.0f));
        } else if (rr > 0.0f) {
            r2b_i = int(clamp(rint((br / rr) * 32.0f), -128.0f, 127.0f));
        }
        char g2r = char(g2r_i), g2b = char(g2b_i), r2b = char(r2b_i);
        if (abs(g2r_i) <= 2 && abs(g2b_i) <= 2 && abs(r2b_i) <= 2) continue;

        zero_hist4(tg.hist, lane);
        for (uint dy = 0u; dy < 32u; ++dy) {
            uint p = outWork[(by + dy) * 64u + bx + lane];
            uchar g = uchar(p >> 8), rv = uchar(p >> 16), bv = uchar(p);
            uchar nr = uchar(rv - color_transform_delta(g2r, g));
            uchar nb = uchar(bv - color_transform_delta(g2b, g) - color_transform_delta(r2b, rv));
            atomic_fetch_add_explicit(&tg.hist[0][rv], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg.hist[1][nr], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg.hist[2][bv], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg.hist[3][nb], 1u, memory_order_relaxed);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float rSaved = (g2r != 0) ? (hist_entropy_simd(tg.hist[0], lane) - hist_entropy_simd(tg.hist[1], lane)) : 0.0f;
        float bSaved = ((g2b | r2b) != 0) ? (hist_entropy_simd(tg.hist[2], lane) - hist_entropy_simd(tg.hist[3], lane)) : 0.0f;
        char fg2r = (rSaved > 2.0f) ? g2r : char(0);
        char fg2b = (bSaved > 2.0f) ? g2b : char(0);
        char fr2b = (bSaved > 2.0f) ? r2b : char(0);
        float saved = (fg2r != 0 ? rSaved : 0.0f) + ((fg2b | fr2b) != 0 ? bSaved : 0.0f);
        if (saved > 4.0f) {
            ccCodes[b] = (uint(uchar(fr2b)) << 16) | (uint(uchar(fg2b)) << 8) | uint(uchar(fg2r));
            totalCCSaved += saved;
            anyCC = true;
        }
    }

    uint useCC = (anyCC && totalCCSaved > 176.0f) ? 1u : 0u;
    if (useCC != 0u) {
        for (uint b = 0u; b < 4u; ++b) {
            uint code = ccCodes[b];
            if (code == 0u) continue;
            uint bx = (b & 1u) * 32u;
            uint by = (b >> 1u) * 32u;
            char g2r = char(code & 0xFFu), g2b = char((code >> 8) & 0xFFu), r2b = char((code >> 16) & 0xFFu);
            for (uint dy = 0u; dy < 32u; ++dy) {
                uint idx = (by + dy) * 64u + bx + lane;
                outWork[idx] = apply_cross_color_px(outWork[idx], g2r, g2b, r2b);
            }
        }
    }

    // Zero-pass analytic `litEstBits` from `tiledSadSum` (Laplacian residual entropy approximation)!
    float avgSad = float(tiledSadSum) / 4096.0f;
    uint litEst = clamp(uint(rint(log2(avgSad + 1.0f) * (hasAlpha != 0u ? 3.5f : 2.8f))), 4u, 32u);

    if (lane == 0u) {
        metas[tileIdx].strategy       = strategy;
        metas[tileIdx].hasAlpha       = hasAlpha;
        metas[tileIdx].greenOnly      = 0u;
        metas[tileIdx].packedW        = 64u;
        metas[tileIdx].packedN        = 4096u;
        metas[tileIdx].numColors      = 0u;
        metas[tileIdx].predSizeBits   = predSizeBits;
        metas[tileIdx].useCC          = useCC;
        metas[tileIdx].litEstBits     = litEst;
        metas[tileIdx].opaqueAlphaSym = 0u;
        for (uint b = 0u; b < 4u; ++b) {
            metas[tileIdx].predModes[b] = blockModes[b] << 8;
            metas[tileIdx].ccCodes[b]   = ccCodes[b];
        }
        uint pos = atomic_fetch_add_explicit(&bucketCnts[2], 1u, memory_order_relaxed);
        bucket2[pos] = tileIdx;
    }
}

// ============================================================================
// Helper: Resolve non-solid tileIdx from 3 compacted buckets (1 TG per tile)
// ============================================================================

static inline uint resolve_tg_tile(
    uint tgIdx,
    device const uint* bucket0,
    device const uint* bucket1,
    device const uint* bucket2,
    device const uint* bucketCnts
) {
    uint c0 = bucketCnts[0];
    if (tgIdx < c0) return bucket0[tgIdx];
    uint r1 = tgIdx - c0;
    uint c1 = bucketCnts[1];
    if (r1 < c1) return bucket1[r1];
    uint r2 = r1 - c1;
    uint c2 = bucketCnts[2];
    if (r2 < c2) return bucket2[r2];
    return 0xFFFFFFFFu;
}

// ============================================================================
// KERNEL 2: k_vp8l_lz77
// 1 SIMD-group (32 lanes) per tile. ONLY 4,608 B threadgroup SRAM!
// 32-way parallel match probe + 32-way parallel hash update + coalesced token flush!
// Lane 0 does ZERO device I/O and ZERO hashing!
// ============================================================================

struct K2TG {
    ushort ht0[1024];      // 2,048 B (newest match candidate)
    ushort ht1[1024];      // 2,048 B (previous match candidate)
    uint   ccache[64];     //   256 B
    uint   chunkMatch[32]; //   128 B
    uint   chunkToks[32];  //   128 B (coalesced 32-lane flush buffer!)
}; // 4,608 B!

static inline uint match_len_dev(device const uint* pix, uint p, uint c, uint maxLen) {
    uint l = 2u;
    while (l < maxLen && pix[p + l] == pix[c + l]) l += 1u;
    return l;
}

static inline int score_match(uint len, uint dist, uint width, int litBits) {
    uint pcode = dist_to_plane_code(dist, width);
    uint3 lp = prefix_encode(len);
    uint3 dp = prefix_encode(pcode);
    int cost = 6 + int(lp.y) + ((pcode <= 120u) ? 5 : 8) + int(dp.y);
    return int(len) * litBits - cost;
}

kernel void k_vp8l_lz77(
    device const uint* workPixels [[buffer(0)]],
    device TileMeta*   metas      [[buffer(1)]],
    device uint*       tokensBuf  [[buffer(2)]],
    device const uint* bucket0    [[buffer(3)]],
    device const uint* bucket1    [[buffer(4)]],
    device const uint* bucket2    [[buffer(5)]],
    device const uint* bucketCnts [[buffer(6)]],
    uint               tgIdx      [[threadgroup_position_in_grid]],
    uint               lane       [[thread_index_in_simdgroup]]
) {
    uint tileIdx = resolve_tg_tile(tgIdx, bucket0, bucket1, bucket2, bucketCnts);
    if (tileIdx == 0xFFFFFFFFu) return;

    threadgroup K2TG tg;
    uint strat     = metas[tileIdx].strategy;
    uint packedW   = metas[tileIdx].packedW;
    uint packedN   = metas[tileIdx].packedN;
    int  litBits   = int(metas[tileIdx].litEstBits);

    device const uint* pix = workPixels + tileIdx * VP8L_TILE_PIXELS;
    device uint* dstToks   = tokensBuf  + tileIdx * VP8L_TILE_PIXELS;

    for (uint i = lane; i < 1024u; i += 32u) {
        tg.ht0[i] = 0xFFFFu;
        tg.ht1[i] = 0xFFFFu;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint curPos = 0u;
    uint tokCount = 0u;
    uint dTopLeft  = packedW + 1u;
    uint dTopRight = (packedW > 2u) ? (packedW - 1u) : 2u;

    for (uint base = 0u; base < packedN; base += 32u) {
        uint chunkEnd = min(base + 32u, packedN);

        uint p = base + lane;
        uint p0 = (p < packedN) ? pix[p] : 0u;
        uint p1 = simd_shuffle_down(p0, 1u);
        if (lane == 31u && p + 1u < packedN) p1 = pix[p + 1u];
        uint pPrev = simd_shuffle_up(p0, 1u);
        if (lane == 0u && p > 0u) pPrev = pix[p - 1u];

        bool isRleInterior = (p > 0u && p + 1u < packedN && pPrev == p0 && p1 == p0);
        uint h = (p + 1u < packedN) ? hash_pair_10(p0, p1) : 0u;
        uint tag4 = (p0 ^ (p0 >> 8) ^ (p0 >> 16) ^ (p1 >> 4) ^ (p1 >> 12)) & 0xFu;

        // If `curPos < chunkEnd`, all 32 lanes probe matches in parallel using coalesced register shuffles!
        if (curPos < chunkEnd) {
            // Coalesced previous-row fetch + register shuffles for 2D neighbors and dist=2/3/4.
            uint up0 = (p >= packedW && p < packedN) ? pix[p - packedW] : 0u;
            uint up1 = simd_shuffle_down(up0, 1u);
            if (lane == 31u && p >= packedW && p + 1u < packedN) up1 = pix[p - packedW + 1u];
            uint upPrev = simd_shuffle_up(up0, 1u);
            if (lane == 0u && p >= packedW + 1u && p < packedN) upPrev = pix[p - packedW - 1u];
            uint up2 = simd_shuffle_down(up0, 2u);
            if (lane >= 30u && p >= packedW && p + 1u < packedN && (p - packedW + 2u) < packedN) {
                up2 = pix[p - packedW + 2u];
            }

            uint m2 = simd_shuffle_up(p0, 2u);
            if (lane < 2u && p >= 2u && p < packedN) m2 = pix[p - 2u];
            uint m3 = simd_shuffle_up(p0, 3u);
            if (lane < 3u && p >= 3u && p < packedN) m3 = pix[p - 3u];
            uint m4 = simd_shuffle_up(p0, 4u);
            if (lane < 4u && p >= 4u && p < packedN) m4 = pix[p - 4u];

            uint bestLen = 0u;
            uint bestDist = 0u;
            int  bestScore = 0;

            if (p >= curPos && p > 0u && p + 1u < packedN) {
                uint maxLen = min(packedN - p, 256u);

                // 1. Direct RLE (`dist = 1`): allow full tile run length!
                if (isRleInterior) {
                    uint rleMax = packedN - p;
                    uint rle = 2u;
                    while (rle < rleMax && pix[p + rle] == p0) rle += 1u;
                    int sc = score_match(rle, 1u, packedW, litBits);
                    if (sc > bestScore) { bestScore = sc; bestLen = rle; bestDist = 1u; }
                }

                // 2. Register-checked 2D spatial neighbors (`packedW`, `packedW+1`, `packedW-1`) + `dist = 2, 3, 4`!
                if (bestLen < 16u) {
                    if (p >= packedW && up0 == p0 && up1 == p1) {
                        uint l = match_len_dev(pix, p, p - packedW, packedN - p);
                        int sc = score_match(l, packedW, packedW, litBits);
                        if (sc > bestScore) { bestScore = sc; bestLen = l; bestDist = packedW; }
                    }
                    if (bestLen < 32u) {
                        if (p >= dTopLeft && upPrev == p0 && up0 == p1) {
                            uint l = match_len_dev(pix, p, p - dTopLeft, maxLen);
                            int sc = score_match(l, dTopLeft, packedW, litBits);
                            if (sc > bestScore) { bestScore = sc; bestLen = l; bestDist = dTopLeft; }
                        }
                        if (p >= packedW && up1 == p0 && up2 == p1) {
                            uint l = match_len_dev(pix, p, p - dTopRight, maxLen);
                            int sc = score_match(l, dTopRight, packedW, litBits);
                            if (sc > bestScore) { bestScore = sc; bestLen = l; bestDist = dTopRight; }
                        }
                        if (p >= 2u && m2 == p0 && pPrev == p1) {
                            uint l = match_len_dev(pix, p, p - 2u, maxLen);
                            int sc = score_match(l, 2u, packedW, litBits);
                            if (sc > bestScore) { bestScore = sc; bestLen = l; bestDist = 2u; }
                        }
                        if (p >= 3u && m3 == p0 && m2 == p1) {
                            uint l = match_len_dev(pix, p, p - 3u, maxLen);
                            int sc = score_match(l, 3u, packedW, litBits);
                            if (sc > bestScore) { bestScore = sc; bestLen = l; bestDist = 3u; }
                        }
                        if (p >= 4u && m4 == p0 && m3 == p1) {
                            uint l = match_len_dev(pix, p, p - 4u, maxLen);
                            int sc = score_match(l, 4u, packedW, litBits);
                            if (sc > bestScore) { bestScore = sc; bestLen = l; bestDist = 4u; }
                        }
                    }
                    // 3. 2-way 4-bit-tagged TG hash table (rejects 93.75% of collisions without device load!).
                    if (bestLen < 32u) {
                        uint e0 = uint(tg.ht0[h]);
                        uint c0 = e0 & 0xFFFu;
                        if ((e0 >> 12) == tag4 && c0 < p && pix[c0] == p0 && pix[c0 + 1u] == p1) {
                            uint d = p - c0;
                            uint l = match_len_dev(pix, p, c0, maxLen);
                            int sc = score_match(l, d, packedW, litBits);
                            if (sc > bestScore) { bestScore = sc; bestLen = l; bestDist = d; }
                        }
                        uint e1 = uint(tg.ht1[h]);
                        uint c1 = e1 & 0xFFFu;
                        if ((e1 >> 12) == tag4 && c1 < p && pix[c1] == p0 && pix[c1 + 1u] == p1) {
                            uint d = p - c1;
                            uint l = match_len_dev(pix, p, c1, maxLen);
                            int sc = score_match(l, d, packedW, litBits);
                            if (sc > bestScore) { bestScore = sc; bestLen = l; bestDist = d; }
                        }
                    }
                }
            }

            tg.chunkMatch[lane] = (bestLen >= 2u && bestScore > 0) ? ((bestDist << 12) | bestLen) : 0u;
        }

        // 32-way parallel tagged hash table update (skip RLE interiors so runs don't poison `ht`)!
        ushort prevSlot0 = (p + 1u < packedN && !isRleInterior) ? tg.ht0[h] : 0xFFFFu;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (p + 1u < packedN && !isRleInterior) {
            tg.ht1[h] = prevSlot0;
            tg.ht0[h] = ushort((tag4 << 12) | p);
        }

        if (curPos >= chunkEnd) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // Ultra-lean lane-0 greedy walk: 100% TG SRAM, ZERO device I/O, ZERO hashing!
        uint chunkTokCnt = 0u;
        if (lane == 0u) {
            uint pos = max(curPos, base);
            while (pos < chunkEnd) {
                uint pack = tg.chunkMatch[pos - base];
                if (pack != 0u) {
                    uint blen = pack & 0xFFFu;
                    tg.chunkToks[chunkTokCnt++] = 0x80000000u | (pack & 0x00FFF000u) | (blen - 1u);
                    pos += blen;
                } else {
                    tg.chunkToks[chunkTokCnt++] = pos;
                    pos += 1u;
                }
            }
            curPos = pos;
        }
        curPos = simd_broadcast(curPos, 0u);
        chunkTokCnt = simd_broadcast(chunkTokCnt, 0u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // Coalesced 32-lane flush of chunk tokens to device memory!
        if (lane < chunkTokCnt) {
            dstToks[tokCount + lane] = tg.chunkToks[lane];
        }
        tokCount += chunkTokCnt;
    }

    // Color Cache only for 32-bit Direct/SubGreen tiles (skips wasteful serial scan on Spatial & 8-bit Palette!).
    uint cacheBits = 0u;
    if (packedW == 64u && tokCount > 64u && (strat == STRAT_DIRECT || strat == STRAT_SUBGREEN)) {
        uint candBits = 6u;
        uint cacheShift = 32u - candBits;
        for (uint k = lane; k < 64u; k += 32u) tg.ccache[k] = 0u;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint hits = 0u;
        if (lane == 0u) {
            uint pos = 0u;
            for (uint ti = 0u; ti < tokCount; ++ti) {
                uint tok = dstToks[ti];
                if ((tok & 0x80000000u) == 0u) {
                    uint px = pix[pos];
                    uint idx = (px * 0x1e35a7bdU) >> cacheShift;
                    if (tg.ccache[idx] == px) {
                        dstToks[ti] = 0x40000000u | (idx << 12) | pos;
                        hits += 1u;
                    } else {
                        tg.ccache[idx] = px;
                    }
                    pos += 1u;
                } else {
                    uint len = (tok & 0xFFFu) + 1u;
                    for (uint k = 0u; k < len; ++k) {
                        uint px = pix[pos + k];
                        uint idx = (px * 0x1e35a7bdU) >> cacheShift;
                        tg.ccache[idx] = px;
                    }
                    pos += len;
                }
            }
        }
        hits = simd_broadcast(hits, 0u);
        int perHitSave = max(1, litBits - 7);
        if (int(hits) * perHitSave > 160) {
            cacheBits = candBits;
            for (uint ti = lane; ti < tokCount; ti += 32u) {
                uint tok = dstToks[ti];
                if ((tok & 0xC0000000u) == 0x40000000u) {
                    dstToks[ti] = 0x40000000u | ((tok >> 12) & 0xFFu);
                }
            }
        } else {
            for (uint ti = lane; ti < tokCount; ti += 32u) {
                uint tok = dstToks[ti];
                if ((tok & 0xC0000000u) == 0x40000000u) {
                    dstToks[ti] = tok & 0xFFFu;
                }
            }
        }
    }

    if (lane == 0u) {
        metas[tileIdx].tokCount  = tokCount;
        metas[tileIdx].cacheBits = cacheBits;
    }
}

// ============================================================================
// KERNEL 3: k_vp8l_huffman_and_emit
// 1 SIMD-group (32 lanes) per tile. ONLY 4,664 B threadgroup SRAM!
// ============================================================================

struct K3Emit {
    ushort      codes[1152];     // 2,304 B
    uchar       lens[1152];      // 1,152 B
    atomic_uint chunk_words[68]; //   272 B
}; // 3,728 B

union K3Union {
    atomic_uint hist[1152];      // 4,608 B
    K3Emit      emit;            // 3,728 B
}; // 4,608 B

struct K3TG {
    K3Union u;                   // 4,608 B
    uint    active_cnt[5];       //    20 B
    ushort  sym0[5];             //    10 B
    ushort  sym1[5];             //    10 B
    uint    hdr_byte_pos;        //     4 B
    uint    hdr_carry_bits;      //     4 B
    uint    hdr_carry_val;       //     4 B
    uint    overflow;            //     4 B
}; // 4,664 B!

static inline uint huff_collect_leaves(
    threadgroup K3TG& tg,
    device T3DevScratch& sc,
    uint ch,
    uint alphaSize
) {
    uint off = CH_OFF[ch];
    uint n = 0u;
    for (uint s = 0u; s < alphaSize; ++s) {
        uint f = atomic_load_explicit(&tg.u.hist[off + s], memory_order_relaxed);
        if (f > 0u) {
            sc.h_leaves[off + n] = (f << 9) | s;
            n += 1u;
        }
    }
    tg.active_cnt[ch] = n;
    tg.sym0[ch] = 0u;
    tg.sym1[ch] = 0u;
    return n;
}

static inline void huff_build_codes(
    threadgroup K3TG& tg,
    device T3DevScratch& sc,
    uint ch,
    uint n,
    uint alphaSize,
    uint maxBits
) {
    uint off = CH_OFF[ch];
    uint pOff = off * 2u;

    for (uint s = 0u; s < alphaSize; ++s) {
        tg.u.emit.lens[off + s]  = 0u;
        tg.u.emit.codes[off + s] = 0u;
    }
    if (n == 0u) return;
    if (n == 1u) {
        tg.sym0[ch] = ushort(sc.h_leaves[off] & 511u);
        return;
    }
    if (n == 2u) {
        uint a = sc.h_leaves[off] & 511u;
        uint b = sc.h_leaves[off + 1u] & 511u;
        uint lo = min(a, b);
        uint hi = max(a, b);
        tg.sym0[ch] = ushort(lo);
        tg.sym1[ch] = ushort(hi);
        tg.u.emit.lens[off + lo]  = 1u;
        tg.u.emit.lens[off + hi]  = 1u;
        tg.u.emit.codes[off + lo] = 0u;
        tg.u.emit.codes[off + hi] = 1u;
        return;
    }

    for (uint gap = n >> 1; gap > 0u; gap >>= 1) {
        for (uint i = gap; i < n; ++i) {
            uint tmp = sc.h_leaves[off + i];
            uint j = i;
            while (j >= gap && sc.h_leaves[off + j - gap] > tmp) {
                sc.h_leaves[off + j] = sc.h_leaves[off + j - gap];
                j -= gap;
            }
            sc.h_leaves[off + j] = tmp;
        }
    }

    uint leafI = 0u, intI = 0u, intCnt = 0u;
    uint totalInternal = n - 1u;
    for (uint k = 0u; k < totalInternal; ++k) {
        uint f0, i0;
        if (leafI < n && (intI >= intCnt || (sc.h_leaves[off + leafI] >> 9) <= uint(sc.h_ifreq[off + intI]))) {
            f0 = sc.h_leaves[off + leafI] >> 9; i0 = leafI++;
        } else {
            f0 = uint(sc.h_ifreq[off + intI]); i0 = n + intI++;
        }
        uint f1, i1;
        if (leafI < n && (intI >= intCnt || (sc.h_leaves[off + leafI] >> 9) <= uint(sc.h_ifreq[off + intI]))) {
            f1 = sc.h_leaves[off + leafI] >> 9; i1 = leafI++;
        } else {
            f1 = uint(sc.h_ifreq[off + intI]); i1 = n + intI++;
        }
        uint parentIdx = n + k;
        sc.h_ifreq[off + k]    = ushort(f0 + f1);
        sc.h_parent[pOff + i0] = ushort(parentIdx);
        sc.h_parent[pOff + i1] = ushort(parentIdx);
        intCnt += 1u;
    }

    uint root = n + totalInternal - 1u;
    sc.h_depth[pOff + root] = 0u;
    for (int idx = int(root) - 1; idx >= 0; --idx) {
        uint par = uint(sc.h_parent[pOff + uint(idx)]);
        sc.h_depth[pOff + uint(idx)] = uchar(sc.h_depth[pOff + par] + 1u);
    }

    uint maxDepth = 0u;
    for (uint i = 0u; i < n; ++i) maxDepth = max(maxDepth, uint(sc.h_depth[pOff + i]));

    if (maxDepth > maxBits) {
        int kraftTarget = 1 << maxBits;
        int kraft = 0;
        for (uint i = 0u; i < n; ++i) {
            uint d = min(uint(sc.h_depth[pOff + i]), maxBits);
            sc.h_depth[pOff + i] = uchar(d);
            kraft += 1 << (maxBits - d);
        }
        int excess = kraft - kraftTarget;
        while (excess > 0) {
            bool changed = false;
            for (uint i = 0u; i < n; ++i) {
                uint d = uint(sc.h_depth[pOff + i]);
                if (d < maxBits) {
                    d += 1u;
                    sc.h_depth[pOff + i] = uchar(d);
                    excess -= 1 << (maxBits - d);
                    changed = true;
                    if (excess <= 0) break;
                }
            }
            if (!changed) break;
        }
        int slack = -excess;
        while (slack > 0) {
            bool changed = false;
            for (int i = int(n) - 1; i >= 0; --i) {
                uint d = uint(sc.h_depth[pOff + uint(i)]);
                if (d > 1u) {
                    int gain = 1 << (maxBits - d);
                    if (gain <= slack) {
                        sc.h_depth[pOff + uint(i)] = uchar(d - 1u);
                        slack -= gain;
                        changed = true;
                        if (slack == 0) break;
                    }
                }
            }
            if (!changed) break;
        }
    }

    ushort blCount[16];
    for (uint b = 0u; b < 16u; ++b) blCount[b] = 0u;
    for (uint i = 0u; i < n; ++i) {
        uint s = sc.h_leaves[off + i] & 511u;
        uchar d = sc.h_depth[pOff + i];
        tg.u.emit.lens[off + s] = d;
        blCount[d] += 1u;
    }
    blCount[0] = 0u;

    uint nextCode[16];
    uint code = 0u;
    for (uint b = 1u; b <= maxBits; ++b) {
        code = (code + uint(blCount[b - 1u])) << 1;
        nextCode[b] = code;
    }
    for (uint s = 0u; s < alphaSize; ++s) {
        uint l = uint(tg.u.emit.lens[off + s]);
        if (l > 0u) {
            uint c = nextCode[l]++;
            tg.u.emit.codes[off + s] = ushort(reverse_bits(c) >> (32u - l));
        }
    }
}

static inline void write_huffman_header(
    thread SerialBW& bw,
    threadgroup K3TG& tg,
    device T3DevScratch& sc,
    uint ch,
    uint alphaSize
) {
    uint active = tg.active_cnt[ch];
    uint s0 = uint(tg.sym0[ch]);
    uint s1 = uint(tg.sym1[ch]);

    if (active == 0u) { write_simple_single(bw, 0u); return; }
    if (active == 1u && s0 < 256u) { write_simple_single(bw, s0); return; }
    if (active == 2u && s0 < 256u && s1 < 256u) {
        sbw_put(bw, 1u, 1u);
        sbw_put(bw, 1u, 1u);
        if (s0 <= 1u) { sbw_put(bw, 0u, 1u); sbw_put(bw, s0, 1u); }
        else          { sbw_put(bw, 1u, 1u); sbw_put(bw, s0, 8u); }
        sbw_put(bw, s1, 8u);
        return;
    }

    sbw_put(bw, 0u, 1u);
    uint off = CH_OFF[ch];
    bool restoreSingle = (active == 1u);
    if (restoreSingle) tg.u.emit.lens[off + s0] = 1u;

    uint trimmedLen = 1u;
    for (int s = int(alphaSize) - 1; s >= 0; --s) {
        if (tg.u.emit.lens[off + uint(s)] != 0u) {
            trimmedLen = uint(s) + 1u;
            break;
        }
    }

    uint rleCount = 0u;
    bool useMaxSym = false;
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint encLen = (pass == 0u) ? trimmedLen : alphaSize;
        rleCount = 0u;
        uint i = 0u;
        uchar prevNZ = 8u;
        while (i < encLen) {
            uchar v = tg.u.emit.lens[off + i];
            uint run = 1u;
            while (i + run < encLen && tg.u.emit.lens[off + i + run] == v) run += 1u;
            if (v == 0u) {
                uint rem = run;
                while (rem >= 11u) {
                    uint take = min(rem, 138u);
                    sc.h_leaves[rleCount++] = 18u | (7u << 8) | ((take - 11u) << 16);
                    rem -= take;
                }
                if (rem >= 3u) {
                    sc.h_leaves[rleCount++] = 17u | (3u << 8) | ((rem - 3u) << 16);
                } else {
                    for (uint k = 0u; k < rem; ++k) sc.h_leaves[rleCount++] = 0u;
                }
            } else {
                uint rem = run;
                if (v != prevNZ) {
                    sc.h_leaves[rleCount++] = uint(v);
                    prevNZ = v;
                    rem -= 1u;
                }
                while (rem >= 3u) {
                    uint take = min(rem, 6u);
                    sc.h_leaves[rleCount++] = 16u | (2u << 8) | ((take - 3u) << 16);
                    rem -= take;
                }
                for (uint k = 0u; k < rem; ++k) sc.h_leaves[rleCount++] = uint(v);
            }
            i += run;
        }
        if (pass == 0u) {
            if (trimmedLen < alphaSize && rleCount >= 2u && rleCount <= alphaSize) {
                useMaxSym = true; break;
            }
            if (trimmedLen == alphaSize) {
                useMaxSym = false; break;
            }
        }
    }
    if (restoreSingle) tg.u.emit.lens[off + s0] = 0u;

    uint clFreq[19];
    uchar clLen[19];
    ushort clCode[19];
    for (uint i = 0u; i < 19u; ++i) { clFreq[i] = 0u; clLen[i] = 0u; clCode[i] = 0u; }
    for (uint i = 0u; i < rleCount; ++i) clFreq[sc.h_leaves[i] & 0xFFu] += 1u;

    uint clLeaves[19];
    uint clN = 0u;
    for (uint s = 0u; s < 19u; ++s) {
        if (clFreq[s] > 0u) clLeaves[clN++] = (clFreq[s] << 5) | s;
    }
    if (clN == 1u) {
        clLen[clLeaves[0] & 31u] = 1u;
    } else if (clN == 2u) {
        uint lo = min(clLeaves[0] & 31u, clLeaves[1] & 31u);
        uint hi = max(clLeaves[0] & 31u, clLeaves[1] & 31u);
        clLen[lo] = 1u; clLen[hi] = 1u;
        clCode[lo] = 0u; clCode[hi] = 1u;
    } else if (clN >= 3u) {
        for (uint i = 1u; i < clN; ++i) {
            uint tmp = clLeaves[i];
            int j = int(i) - 1;
            while (j >= 0 && clLeaves[j] > tmp) { clLeaves[j + 1] = clLeaves[j]; --j; }
            clLeaves[j + 1] = tmp;
        }
        uint ifreq[19];
        uchar parent[38];
        uchar depth[38];
        uint lI = 0u, iI = 0u, iC = 0u;
        for (uint k = 0u; k < clN - 1u; ++k) {
            uint f0, idx0;
            if (lI < clN && (iI >= iC || (clLeaves[lI] >> 5) <= ifreq[iI])) {
                f0 = clLeaves[lI] >> 5; idx0 = lI++;
            } else {
                f0 = ifreq[iI]; idx0 = clN + iI++;
            }
            uint f1, idx1;
            if (lI < clN && (iI >= iC || (clLeaves[lI] >> 5) <= ifreq[iI])) {
                f1 = clLeaves[lI] >> 5; idx1 = lI++;
            } else {
                f1 = ifreq[iI]; idx1 = clN + iI++;
            }
            ifreq[k] = f0 + f1;
            parent[idx0] = uchar(clN + k);
            parent[idx1] = uchar(clN + k);
            iC += 1u;
        }
        uint root = 2u * clN - 2u;
        depth[root] = 0u;
        for (int idx = int(root) - 1; idx >= 0; --idx) depth[idx] = uchar(depth[parent[idx]] + 1u);
        uint md = 0u;
        for (uint i = 0u; i < clN; ++i) md = max(md, uint(depth[i]));
        if (md > LEVEL1_MAX_BITS) {
            int kt = 1 << LEVEL1_MAX_BITS;
            int kraft = 0;
            for (uint i = 0u; i < clN; ++i) {
                uint d = min(uint(depth[i]), LEVEL1_MAX_BITS);
                depth[i] = uchar(d);
                kraft += 1 << (LEVEL1_MAX_BITS - d);
            }
            int excess = kraft - kt;
            while (excess > 0) {
                bool chg = false;
                for (uint i = 0u; i < clN; ++i) {
                    if (depth[i] < LEVEL1_MAX_BITS) {
                        depth[i] += 1u;
                        excess -= 1 << (LEVEL1_MAX_BITS - uint(depth[i]));
                        chg = true;
                        if (excess <= 0) break;
                    }
                }
                if (!chg) break;
            }
            int slack = -excess;
            while (slack > 0) {
                bool chg = false;
                for (int i = int(clN) - 1; i >= 0; --i) {
                    if (depth[i] > 1u) {
                        int gain = 1 << (LEVEL1_MAX_BITS - uint(depth[i]));
                        if (gain <= slack) {
                            depth[i] -= 1u;
                            slack -= gain;
                            chg = true;
                            if (slack == 0) break;
                        }
                    }
                }
                if (!chg) break;
            }
        }
        ushort bc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        for (uint i = 0u; i < clN; ++i) {
            uint s = clLeaves[i] & 31u;
            clLen[s] = depth[i];
            bc[depth[i]] += 1u;
        }
        uint nc[8];
        uint c = 0u;
        for (uint b = 1u; b <= 7u; ++b) {
            c = (c + uint(bc[b - 1u])) << 1;
            nc[b] = c;
        }
        for (uint s = 0u; s < 19u; ++s) {
            uint l = uint(clLen[s]);
            if (l > 0u) {
                uint cw = nc[l]++;
                clCode[s] = ushort(reverse_bits(cw) >> (32u - l));
            }
        }
    }

    uint numCodes = 19u;
    while (numCodes > 4u && clLen[CODE_LENGTH_CODE_ORDER[numCodes - 1u]] == 0u) numCodes -= 1u;
    sbw_put(bw, numCodes - 4u, 4u);
    for (uint i = 0u; i < numCodes; ++i) {
        sbw_put(bw, uint(clLen[CODE_LENGTH_CODE_ORDER[i]]), 3u);
    }

    if (useMaxSym) {
        uint diff = rleCount - 2u;
        uint bitsNeeded = (diff == 0u) ? 1u : (32u - clz(diff));
        uint k = (bitsNeeded > 0u) ? ((bitsNeeded - 1u) >> 1) : 0u;
        uint lenNBits = 2u + 2u * k;
        sbw_put(bw, 1u, 1u);
        sbw_put(bw, k, 3u);
        sbw_put(bw, diff, lenNBits);
    } else {
        sbw_put(bw, 0u, 1u);
    }

    for (uint i = 0u; i < rleCount; ++i) {
        uint tok = sc.h_leaves[i];
        uint sym = tok & 0xFFu;
        uint eb  = (tok >> 8) & 0xFFu;
        uint ev  = (tok >> 16) & 0xFFu;
        if (clN >= 2u) sbw_put(bw, uint(clCode[sym]), uint(clLen[sym]));
        if (eb > 0u)   sbw_put(bw, ev, eb);
    }
}

static inline void emit_sub_image_stream(
    threadgroup K3TG& tg,
    device T3DevScratch& sc,
    thread SerialBW& bw,
    device const uint* subPixels,
    uint count,
    uint lane
) {
    if (count == 1u) {
        if (lane == 0u) {
            uint p = subPixels[0];
            sbw_put(bw, 0u, 1u);
            write_simple_single(bw, (p >>  8) & 0xFFu);
            write_simple_single(bw, (p >> 16) & 0xFFu);
            write_simple_single(bw,  p        & 0xFFu);
            write_simple_single(bw, (p >> 24) & 0xFFu);
            write_simple_single(bw, 0u);
        }
        return;
    }

    for (uint i = lane; i < 1152u; i += 32u) {
        atomic_store_explicit(&tg.u.hist[i], 0u, memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane; i < count; i += 32u) {
        uint p = subPixels[i];
        atomic_fetch_add_explicit(&tg.u.hist[CH_OFF[0] + ((p >>  8) & 0xFFu)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg.u.hist[CH_OFF[1] + ((p >> 16) & 0xFFu)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg.u.hist[CH_OFF[2] + ( p        & 0xFFu)], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&tg.u.hist[CH_OFF[3] + ((p >> 24) & 0xFFu)], 1u, memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint myN = 0u;
    uint myAlpha = (lane == 0u) ? (NUM_LITERAL_CODES + NUM_LENGTH_CODES) : 256u;
    if (lane < 4u) {
        myN = huff_collect_leaves(tg, sc, lane, myAlpha);
    } else if (lane == 4u) {
        tg.active_cnt[4] = 0u;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < 4u) {
        huff_build_codes(tg, sc, lane, myN, myAlpha, MAX_CODE_LEN);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (lane == 0u) {
        sbw_put(bw, 0u, 1u);
        write_huffman_header(bw, tg, sc, 0u, NUM_LITERAL_CODES + NUM_LENGTH_CODES);
        write_huffman_header(bw, tg, sc, 1u, 256u);
        write_huffman_header(bw, tg, sc, 2u, 256u);
        write_huffman_header(bw, tg, sc, 3u, 256u);
        write_huffman_header(bw, tg, sc, 4u, NUM_DISTANCE_CODES);
        for (uint i = 0u; i < count; ++i) {
            uint p = subPixels[i];
            uint g = (p >>  8) & 0xFFu;
            uint r = (p >> 16) & 0xFFu;
            uint b =  p        & 0xFFu;
            uint a = (p >> 24) & 0xFFu;
            sbw_put(bw, uint(tg.u.emit.codes[CH_OFF[0] + g]), uint(tg.u.emit.lens[CH_OFF[0] + g]));
            sbw_put(bw, uint(tg.u.emit.codes[CH_OFF[1] + r]), uint(tg.u.emit.lens[CH_OFF[1] + r]));
            sbw_put(bw, uint(tg.u.emit.codes[CH_OFF[2] + b]), uint(tg.u.emit.lens[CH_OFF[2] + b]));
            sbw_put(bw, uint(tg.u.emit.codes[CH_OFF[3] + a]), uint(tg.u.emit.lens[CH_OFF[3] + a]));
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void k_vp8l_huffman_and_emit(
    device const uint*     workPixels [[buffer(0)]],
    device const TileMeta* metas      [[buffer(1)]],
    device TileScratch*    scratches  [[buffer(2)]],
    device const uint*     tokensBuf  [[buffer(3)]],
    device uchar*          outBytes   [[buffer(4)]],
    device uint*           outLens    [[buffer(5)]],
    device const uint*     bucket0    [[buffer(6)]],
    device const uint*     bucket1    [[buffer(7)]],
    device const uint*     bucket2    [[buffer(8)]],
    device const uint*     bucketCnts [[buffer(9)]],
    uint                   tgIdx      [[threadgroup_position_in_grid]],
    uint                   lane       [[thread_index_in_simdgroup]]
) {
    uint tileIdx = resolve_tg_tile(tgIdx, bucket0, bucket1, bucket2, bucketCnts);
    if (tileIdx == 0xFFFFFFFFu) return;

    threadgroup K3TG tg;

    uint strat      = metas[tileIdx].strategy;
    uint hasAlpha   = metas[tileIdx].hasAlpha;
    uint greenOnly  = metas[tileIdx].greenOnly;
    uint packedW    = metas[tileIdx].packedW;
    uint numColors  = metas[tileIdx].numColors;
    uint predBits   = metas[tileIdx].predSizeBits;
    uint useCC      = metas[tileIdx].useCC;
    uint cacheBits  = metas[tileIdx].cacheBits;
    uint tokCount   = metas[tileIdx].tokCount;
    uint opAlphaSym = metas[tileIdx].opaqueAlphaSym;

    device const uint* srcWork = workPixels + tileIdx * VP8L_TILE_PIXELS;
    device const uint* toks    = tokensBuf  + tileIdx * VP8L_TILE_PIXELS;
    device uchar*      dst     = outBytes   + tileIdx * VP8L_OUT_STRIDE;
    device T3DevScratch& sc    = scratches[tileIdx].t3;

    SerialBW bw;
    if (lane == 0u) {
        sbw_init(bw, dst);
        write_vp8l_5b_header(bw, hasAlpha);
    }

    // 1. Emit transforms + transform sub-image streams.
    if (strat == STRAT_PALETTE) {
        if (lane == 0u) {
            sbw_put(bw, 1u, 1u);
            sbw_put(bw, 3u, 2u);
            sbw_put(bw, numColors - 1u, 8u);
        }
        emit_sub_image_stream(tg, sc, bw, metas[tileIdx].palDelta, numColors, lane);
    } else if (strat == STRAT_SUBGREEN) {
        if (lane == 0u) {
            sbw_put(bw, 1u, 1u);
            sbw_put(bw, 2u, 2u);
        }
    } else if (strat == STRAT_SPATIAL || strat == STRAT_SPATIAL_SUBGRN) {
        if (strat == STRAT_SPATIAL_SUBGRN && lane == 0u) {
            sbw_put(bw, 1u, 1u);
            sbw_put(bw, 2u, 2u);
        }
        if (lane == 0u) {
            sbw_put(bw, 1u, 1u);
            sbw_put(bw, 0u, 2u);
            sbw_put(bw, predBits - 2u, 3u);
        }
        uint predN = (predBits == 6u) ? 1u : 4u;
        emit_sub_image_stream(tg, sc, bw, metas[tileIdx].predModes, predN, lane);

        if (useCC != 0u) {
            if (lane == 0u) {
                sbw_put(bw, 1u, 1u);
                sbw_put(bw, 1u, 2u);
                sbw_put(bw, 5u - 2u, 3u);
            }
            emit_sub_image_stream(tg, sc, bw, metas[tileIdx].ccCodes, 4u, lane);
        }
    }
    if (lane == 0u) {
        sbw_put(bw, 0u, 1u);
    }

    // 2. Parallel 32-lane histogram over active channels only.
    uint greenAlpha = NUM_LITERAL_CODES + NUM_LENGTH_CODES + ((cacheBits > 0u) ? (1u << cacheBits) : 0u);
    if (greenOnly != 0u) {
        for (uint i = lane; i < greenAlpha; i += 32u) atomic_store_explicit(&tg.u.hist[i], 0u, memory_order_relaxed);
        for (uint i = CH_OFF[4] + lane; i < 1152u; i += 32u) atomic_store_explicit(&tg.u.hist[i], 0u, memory_order_relaxed);
    } else {
        for (uint i = lane; i < 1152u; i += 32u) atomic_store_explicit(&tg.u.hist[i], 0u, memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ti = lane; ti < tokCount; ti += 32u) {
        uint tok = toks[ti];
        if ((tok & 0x80000000u) == 0u) {
            if ((tok & 0x40000000u) != 0u) {
                atomic_fetch_add_explicit(&tg.u.hist[NUM_LITERAL_CODES + NUM_LENGTH_CODES + (tok & 0xFFu)], 1u, memory_order_relaxed);
            } else {
                uint px = srcWork[tok & 0xFFFu];
                atomic_fetch_add_explicit(&tg.u.hist[(px >> 8) & 0xFFu], 1u, memory_order_relaxed);
                if (greenOnly == 0u) {
                    atomic_fetch_add_explicit(&tg.u.hist[CH_OFF[1] + ((px >> 16) & 0xFFu)], 1u, memory_order_relaxed);
                    atomic_fetch_add_explicit(&tg.u.hist[CH_OFF[2] + ( px        & 0xFFu)], 1u, memory_order_relaxed);
                    if (hasAlpha != 0u) {
                        atomic_fetch_add_explicit(&tg.u.hist[CH_OFF[3] + ((px >> 24) & 0xFFu)], 1u, memory_order_relaxed);
                    }
                }
            }
        } else {
            uint len   = (tok & 0xFFFu) + 1u;
            uint dist  = (tok >> 12) & 0xFFFu;
            uint pcode = dist_to_plane_code(dist, packedW);
            uint3 lp   = prefix_encode(len);
            uint3 dp   = prefix_encode(pcode);
            atomic_fetch_add_explicit(&tg.u.hist[NUM_LITERAL_CODES + lp.x], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&tg.u.hist[CH_OFF[4] + dp.x], 1u, memory_order_relaxed);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. 5-lane parallel Huffman build.
    uint myN = 0u;
    uint myAlpha = 0u;
    bool runBuild = false;
    if (lane == 0u) {
        myAlpha = greenAlpha; runBuild = true;
    } else if (lane == 1u || lane == 2u) {
        if (greenOnly != 0u) { tg.active_cnt[lane] = 1u; tg.sym0[lane] = 0u; }
        else                 { myAlpha = 256u; runBuild = true; }
    } else if (lane == 3u) {
        if (greenOnly != 0u)     { tg.active_cnt[3] = 1u; tg.sym0[3] = 0u; }
        else if (hasAlpha == 0u) { tg.active_cnt[3] = 1u; tg.sym0[3] = ushort(opAlphaSym); }
        else                     { myAlpha = 256u; runBuild = true; }
    } else if (lane == 4u) {
        myAlpha = NUM_DISTANCE_CODES; runBuild = true;
    }
    if (runBuild) {
        myN = huff_collect_leaves(tg, sc, lane, myAlpha);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (runBuild) {
        huff_build_codes(tg, sc, lane, myN, myAlpha, MAX_CODE_LEN);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Lane 0 writes headers.
    if (lane == 0u) {
        if (cacheBits > 0u) {
            sbw_put(bw, 1u, 1u);
            sbw_put(bw, cacheBits, 4u);
        } else {
            sbw_put(bw, 0u, 1u);
        }
        sbw_put(bw, 0u, 1u);

        write_huffman_header(bw, tg, sc, 0u, greenAlpha);
        write_huffman_header(bw, tg, sc, 1u, 256u);
        write_huffman_header(bw, tg, sc, 2u, 256u);
        write_huffman_header(bw, tg, sc, 3u, 256u);
        write_huffman_header(bw, tg, sc, 4u, NUM_DISTANCE_CODES);

        tg.hdr_byte_pos   = bw.bytePos;
        tg.hdr_carry_bits = bw.bits;
        tg.hdr_carry_val  = uint(bw.acc & 0xFFul);
        tg.overflow       = bw.overflow;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 5. 32-lane parallel `simd_prefix_exclusive_sum` bitstream packing in TG SRAM!
    uint byteCursor = tg.hdr_byte_pos;
    uint carryBits  = tg.hdr_carry_bits;
    uint carryVal   = tg.hdr_carry_val;
    uint overflow   = tg.overflow;

    for (uint base = 0u; base < tokCount && overflow == 0u; base += 32u) {
        for (uint w = lane; w < 68u; w += 32u) {
            atomic_store_explicit(&tg.u.emit.chunk_words[w], 0u, memory_order_relaxed);
        }
        if (lane == 0u && carryVal != 0u) {
            atomic_store_explicit(&tg.u.emit.chunk_words[0], carryVal, memory_order_relaxed);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint ti = base + lane;
        uint64_t bitsK = 0ul;
        uint nbitsK = 0u;

        if (ti < tokCount) {
            uint tok = toks[ti];
            if ((tok & 0x80000000u) == 0u) {
                if ((tok & 0x40000000u) != 0u) {
                    uint sym = NUM_LITERAL_CODES + NUM_LENGTH_CODES + (tok & 0xFFu);
                    bitsK  = uint64_t(tg.u.emit.codes[sym]);
                    nbitsK = uint(tg.u.emit.lens[sym]);
                } else {
                    uint px = srcWork[tok & 0xFFFu];
                    uint g  = (px >> 8) & 0xFFu;
                    bitsK   = uint64_t(tg.u.emit.codes[g]);
                    nbitsK  = uint(tg.u.emit.lens[g]);
                    if (greenOnly == 0u) {
                        uint r = (px >> 16) & 0xFFu;
                        uint b =  px        & 0xFFu;
                        uint lr = uint(tg.u.emit.lens[CH_OFF[1] + r]);
                        uint lb = uint(tg.u.emit.lens[CH_OFF[2] + b]);
                        bitsK |= uint64_t(tg.u.emit.codes[CH_OFF[1] + r]) << nbitsK; nbitsK += lr;
                        bitsK |= uint64_t(tg.u.emit.codes[CH_OFF[2] + b]) << nbitsK; nbitsK += lb;
                        if (hasAlpha != 0u) {
                            uint a = (px >> 24) & 0xFFu;
                            uint la = uint(tg.u.emit.lens[CH_OFF[3] + a]);
                            bitsK |= uint64_t(tg.u.emit.codes[CH_OFF[3] + a]) << nbitsK; nbitsK += la;
                        }
                    }
                }
            } else {
                uint len   = (tok & 0xFFFu) + 1u;
                uint dist  = (tok >> 12) & 0xFFFu;
                uint pcode = dist_to_plane_code(dist, packedW);
                uint3 lp   = prefix_encode(len);
                uint3 dp   = prefix_encode(pcode);
                uint lsym  = NUM_LITERAL_CODES + lp.x;
                uint ll    = uint(tg.u.emit.lens[lsym]);
                uint dl    = uint(tg.u.emit.lens[CH_OFF[4] + dp.x]);
                bitsK  = uint64_t(tg.u.emit.codes[lsym]); nbitsK = ll;
                bitsK |= uint64_t(lp.z) << nbitsK;        nbitsK += lp.y;
                bitsK |= uint64_t(tg.u.emit.codes[CH_OFF[4] + dp.x]) << nbitsK; nbitsK += dl;
                bitsK |= uint64_t(dp.z) << nbitsK;        nbitsK += dp.y;
            }
        }

        uint relOff = simd_prefix_exclusive_sum(nbitsK);
        uint chunkBits = simd_broadcast(relOff + nbitsK, 31u);

        if (nbitsK > 0u) {
            uint bitOff = carryBits + relOff;
            uint w = bitOff >> 5;
            uint s = bitOff & 31u;
            uint lo = uint(bitsK << s);
            if (lo != 0u) atomic_fetch_or_explicit(&tg.u.emit.chunk_words[w], lo, memory_order_relaxed);
            uint64_t rem = (s == 0u) ? (bitsK >> 32) : (bitsK >> (32u - s));
            uint mid = uint(rem);
            if (mid != 0u) atomic_fetch_or_explicit(&tg.u.emit.chunk_words[w + 1u], mid, memory_order_relaxed);
            uint hi = uint(rem >> 32);
            if (hi != 0u) atomic_fetch_or_explicit(&tg.u.emit.chunk_words[w + 2u], hi, memory_order_relaxed);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        uint totalBits  = carryBits + chunkBits;
        uint wholeBytes = totalBits >> 3;
        if (byteCursor + wholeBytes >= VP8L_OUT_STRIDE) {
            overflow = 1u;
            break;
        }
        for (uint b = lane; b < wholeBytes; b += 32u) {
            uint word = atomic_load_explicit(&tg.u.emit.chunk_words[b >> 2], memory_order_relaxed);
            dst[byteCursor + b] = uchar((word >> ((b & 3u) * 8u)) & 0xFFu);
        }
        carryBits = totalBits & 7u;
        if (carryBits > 0u) {
            uint word = atomic_load_explicit(&tg.u.emit.chunk_words[wholeBytes >> 2], memory_order_relaxed);
            carryVal = (word >> ((wholeBytes & 3u) * 8u)) & ((1u << carryBits) - 1u);
        } else {
            carryVal = 0u;
        }
        byteCursor += wholeBytes;
    }

    // 6. Finalize trailing bits, even chunk padding, and 20-byte RIFF/WEBP/VP8L header.
    if (lane == 0u) {
        if (overflow == 0u && carryBits > 0u) {
            if (byteCursor < VP8L_OUT_STRIDE) dst[byteCursor++] = uchar(carryVal);
            else                              overflow = 1u;
        }
        if (overflow != 0u || byteCursor <= VP8L_RIFF_HDR_LEN) {
            outLens[tileIdx] = 0u;
            return;
        }
        uint payloadLen = byteCursor - VP8L_RIFF_HDR_LEN;
        uint pad = payloadLen & 1u;
        uint totalLen = byteCursor + pad;
        if (totalLen >= VP8L_OUT_STRIDE) {
            outLens[tileIdx] = 0u;
            return;
        }
        if (pad != 0u) dst[byteCursor] = 0u;
        write_riff_vp8l_header(dst, payloadLen, pad);
        outLens[tileIdx] = totalLen;
    }
}
"""#
}
#endif
