// Bit-exact Metal GPU decoder kernels for Glass Act's GSC4 screen codec (MSL 3.1).
//
// Zero intra-frame serial prediction chain: every pixel pass runs data-parallel in a single
// MTLCommandBuffer with O(1) dependency depth:
//   Pass 1:  k_dec_clear_coarse + k_dec_coarse     (1/8-scale 8x8 DCT coarse layer)
//   Pass 2:  k_dec_copy_solid + k_dec_pass2_resid + k_dec_pass2_palette
//   Pass 3A: k_dec_pass3_intra (Even / 16x16 / 32x32) + k_dec_mark_ready
//   Pass 3B: k_dec_pass3_intra (Odd 8x8 Checkerboard 4-sided boundary intra)
//   Pass 4:  k_dec_pass4_ibc   (Cycle-free 2-phase IBC reading Pass 2/3A/3B anchors)
//   Pass 5:  k_dec_deblock_v -> k_dec_deblock_h -> k_dec_dering (when FilterMode != None)
//   Output:  k_dec_ycocg_to_bgra (reversible YCoCg-R -> BGRA8)

struct DecodeUniforms {
    uint width;
    uint height;
    uint bw;
    uint bh;
    uint cw;
    uint ch;
    uint plane_stride;
    uint frame_stride;
    int  qstep;
    int  chroma_qstep;
    uint has_coarse;
    uint cur_buf_idx;
    uint slot_buf_idx[6];
    uint num_ops;
    int  pf_strength;
    uint bgra_row_bytes;
    uint _pad0;
};

struct GpuCoarseOp {
    ushort tx;
    ushort ty;
    int off_y;
    int off_co;
    int off_cg;
};

struct GpuCopyOp {
    ushort x0;
    ushort y0;
    ushort size;
    uchar  kind;     // 0 = RefCopy (0,0), 1 = QpelMc, 2 = Solid
    uchar  ref_idx;
    short  mvx_q;
    short  mvy_q;
    short  solid_y;
    short  solid_co;
    short  solid_cg;
    ushort _pad;
};

struct GpuBlockOp {
    ushort x0;
    ushort y0;
    ushort n;
    uchar  kind;         // Pass2: 0=Inter, 1=Cache; Pass3: IntraPred mode (0..11); Pass4: has_resid (0/1)
    uchar  ref_or_flags; // Pass2 Inter: ref_idx; Pass2 Cache: has_resid (0/1)
    short  param0;       // Pass2 Inter: mvx_q; Pass2 Cache: slot; Pass4: dx
    short  param1;       // Pass2 Inter: mvy_q; Pass4: dy
    uchar  tx_y;
    uchar  split_4x4;
    uchar  chroma_mode;
    uchar  allow_filt;
    int    off_y[4];
    int    off_co;
    int    off_cg;
};

struct GpuPaletteOp {
    ushort x0;
    ushort y0;
    ushort num_colors;
    ushort _pad;
    short  colors_y[8];
    short  colors_co[8];
    short  colors_cg[8];
    uchar  indices[64];
};

static_assert(sizeof(DecodeUniforms) == 88, "DecodeUniforms size mismatch");
static_assert(sizeof(GpuCoarseOp) == 16, "GpuCoarseOp size mismatch");
static_assert(sizeof(GpuCopyOp) == 20, "GpuCopyOp size mismatch");
static_assert(sizeof(GpuBlockOp) == 40, "GpuBlockOp size mismatch");
static_assert(sizeof(GpuPaletteOp) == 120, "GpuPaletteOp size mismatch");

inline device short* dpb_plane_mut(device short* dpb_pool, uint buf_idx, uint plane, constant DecodeUniforms& u) {
    ulong off = ulong(buf_idx) * ulong(u.frame_stride) + ulong(plane) * ulong(u.plane_stride);
    return dpb_pool + off;
}

inline device const short* dpb_plane_ro(device const short* dpb_pool, uint buf_idx, uint plane, constant DecodeUniforms& u) {
    ulong off = ulong(buf_idx) * ulong(u.frame_stride) + ulong(plane) * ulong(u.plane_stride);
    return dpb_pool + off;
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

// Reconstruct one plane (`0=Y`, `1=Co`, `2=Cg`) from `tg_pred` + quantized residual in `coeff_pool`
// and write clipped block directly to `dst_plane`.
inline void tg_apply_resid_one_plane(
    const threadgroup short* tg_pred,
    device const short* coeff_pool,
    GpuBlockOp op,
    uint plane,
    int qstep,
    int chroma_qstep,
    device short* dst_plane,
    uint width,
    uint height,
    threadgroup short* tg_res,
    threadgroup short* tg_small,
    threadgroup int* tg_dq,
    threadgroup int* tg_tmp,
    uint tid
) {
    uint n = uint(op.n);
    uint cnt = n * n;

    if (plane == 0u) {
        if (op.split_4x4 != 0u && n == 8u) {
            for (uint sb = 0u; sb < 4u; ++sb) {
                uint sy = sb >> 1;
                uint sx = sb & 1u;
                int off = op.off_y[sb];
                if (off >= 0) {
                    tg_dequant_and_inv_tx_2d(coeff_pool + off, 4u, uint(op.tx_y), qstep, tg_small, tg_dq, tg_tmp, tid);
                    if (tid < 16u) {
                        uint r = tid >> 2;
                        uint c = tid & 3u;
                        tg_res[(sy * 4u + r) * 8u + (sx * 4u + c)] = tg_small[tid];
                    }
                } else {
                    if (tid < 16u) {
                        uint r = tid >> 2;
                        uint c = tid & 3u;
                        tg_res[(sy * 4u + r) * 8u + (sx * 4u + c)] = 0;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            int off = op.off_y[0];
            if (off >= 0) {
                tg_dequant_and_inv_tx_2d(coeff_pool + off, n, uint(op.tx_y), qstep, tg_res, tg_dq, tg_tmp, tid);
            } else {
                for (uint i = tid; i < cnt; i += 32u) tg_res[i] = 0;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        for (uint i = tid; i < cnt; i += 32u) {
            tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), 0, 255));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_write_block_plane(dst_plane, width, height, uint(op.x0), uint(op.y0), n, tg_res, tid);
        return;
    }

    // Chroma plane (1 = Co, 2 = Cg)
    if (op.chroma_mode == CHROMA_ZERO) {
        tg_write_block_plane(dst_plane, width, height, uint(op.x0), uint(op.y0), n, tg_pred, tid);
        return;
    }
    int off = (plane == 1u) ? op.off_co : op.off_cg;
    if (op.chroma_mode == CHROMA_SUB420) {
        uint sn = n >> 1;
        uint scnt = sn * sn;
        int q420 = chroma_qstep_420_for(chroma_qstep);
        if (off >= 0) {
            tg_dequant_and_inv_tx_2d(coeff_pool + off, sn, TX_DCT_DCT, q420, tg_small, tg_dq, tg_tmp, tid);
        } else {
            for (uint i = tid; i < scnt; i += 32u) tg_small[i] = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        tg_upsample_2x_bilinear(tg_small, sn, tg_res, tg_tmp, tid);
    } else {
        uint ctx_c = (uint(op.tx_y) == TX_IDTX) ? TX_IDTX : TX_DCT_DCT;
        if (off >= 0) {
            tg_dequant_and_inv_tx_2d(coeff_pool + off, n, ctx_c, chroma_qstep, tg_res, tg_dq, tg_tmp, tid);
        } else {
            for (uint i = tid; i < cnt; i += 32u) tg_res[i] = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    for (uint i = tid; i < cnt; i += 32u) {
        tg_res[i] = short(clamp(int(tg_pred[i]) + int(tg_res[i]), -255, 255));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tg_write_block_plane(dst_plane, width, height, uint(op.x0), uint(op.y0), n, tg_res, tid);
}

// --- Pass 1: Clear + Decode 1/8-scale Coarse Layer ---

kernel void k_dec_clear_coarse(
    device short* coarse_y [[buffer(0)]],
    device short* coarse_co [[buffer(1)]],
    device short* coarse_cg [[buffer(2)]],
    constant DecodeUniforms& u [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = u.cw * u.ch;
    if (gid >= total) return;
    coarse_y[gid] = 128;
    coarse_co[gid] = 0;
    coarse_cg[gid] = 0;
}

kernel void k_dec_coarse(
    device const GpuCoarseOp* ops [[buffer(0)]],
    device const short* coeff_pool [[buffer(1)]],
    device short* coarse_y [[buffer(2)]],
    device short* coarse_co [[buffer(3)]],
    device short* coarse_cg [[buffer(4)]],
    constant DecodeUniforms& u [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuCoarseOp op = ops[tgid];
    threadgroup short tg_res[64];
    threadgroup int tg_dq[64];
    threadgroup int tg_tmp[64];

    int q_c = max(u.qstep, 4);
    int q_cc = max(u.chroma_qstep, 4);
    uint x0 = uint(op.tx) * 8u;
    uint y0 = uint(op.ty) * 8u;

    // Y
    if (op.off_y >= 0) {
        tg_dequant_and_inv_tx_2d(coeff_pool + op.off_y, 8u, TX_DCT_DCT, q_c, tg_res, tg_dq, tg_tmp, tid);
    } else {
        for (uint i = tid; i < 64u; i += 32u) tg_res[i] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < 64u; i += 32u) {
        uint r = i >> 3;
        uint c = i & 7u;
        if (y0 + r < u.ch && x0 + c < u.cw) {
            coarse_y[(y0 + r) * u.cw + (x0 + c)] = short(clamp(128 + int(tg_res[i]), 0, 255));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Co
    if (op.off_co >= 0) {
        tg_dequant_and_inv_tx_2d(coeff_pool + op.off_co, 8u, TX_DCT_DCT, q_cc, tg_res, tg_dq, tg_tmp, tid);
    } else {
        for (uint i = tid; i < 64u; i += 32u) tg_res[i] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < 64u; i += 32u) {
        uint r = i >> 3;
        uint c = i & 7u;
        if (y0 + r < u.ch && x0 + c < u.cw) {
            coarse_co[(y0 + r) * u.cw + (x0 + c)] = short(clamp(int(tg_res[i]), -255, 255));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Cg
    if (op.off_cg >= 0) {
        tg_dequant_and_inv_tx_2d(coeff_pool + op.off_cg, 8u, TX_DCT_DCT, q_cc, tg_res, tg_dq, tg_tmp, tid);
    } else {
        for (uint i = tid; i < 64u; i += 32u) tg_res[i] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = tid; i < 64u; i += 32u) {
        uint r = i >> 3;
        uint c = i & 7u;
        if (y0 + r < u.ch && x0 + c < u.cw) {
            coarse_cg[(y0 + r) * u.cw + (x0 + c)] = short(clamp(int(tg_res[i]), -255, 255));
        }
    }
}

// --- Pass 2A-fast: Zero-TG-memory Copy (0,0) / Integer-MV Copy / Solid ---

kernel void k_dec_copy_fast(
    device const GpuCopyOp* ops [[buffer(0)]],
    device short* dpb_pool [[buffer(1)]],
    device uchar* ready [[buffer(2)]],
    constant DecodeUniforms& u [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuCopyOp op = ops[tgid];
    uint x0 = uint(op.x0);
    uint y0 = uint(op.y0);
    uint sz = uint(op.size);
    uint max_r = (y0 < u.height) ? min(sz, u.height - y0) : 0u;
    uint max_c = (x0 < u.width)  ? min(sz, u.width - x0)  : 0u;
    bool aligned4 = ((u.width & 3u) == 0u) && ((x0 & 3u) == 0u) && ((max_c & 3u) == 0u);

    if (op.kind == 0u) {
        uint rbuf = u.slot_buf_idx[op.ref_idx];
        if (aligned4) {
            uint n4 = max_c >> 2;
            uint total4 = max_r * n4;
            uint w4 = u.width >> 2;
            uint x4 = x0 >> 2;
            for (uint pl = 0u; pl < 3u; ++pl) {
                device const short4* src4 = (device const short4*)dpb_plane_ro(dpb_pool, rbuf, pl, u);
                device short4* dst4 = (device short4*)dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
                for (uint i = tid; i < total4; i += 32u) {
                    uint r = i / n4;
                    uint c4 = i % n4;
                    uint idx4 = (y0 + r) * w4 + (x4 + c4);
                    dst4[idx4] = src4[idx4];
                }
            }
        } else {
            uint total = max_r * max_c;
            for (uint pl = 0u; pl < 3u; ++pl) {
                device const short* src_p = dpb_plane_ro(dpb_pool, rbuf, pl, u);
                device short* dst_p = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
                for (uint i = tid; i < total; i += 32u) {
                    uint r = i / max_c;
                    uint c = i % max_c;
                    uint idx = (y0 + r) * u.width + (x0 + c);
                    dst_p[idx] = src_p[idx];
                }
            }
        }
    } else if (op.kind == 2u) {
        short vals[3] = { op.solid_y, op.solid_co, op.solid_cg };
        if (aligned4) {
            uint n4 = max_c >> 2;
            uint total4 = max_r * n4;
            uint w4 = u.width >> 2;
            uint x4 = x0 >> 2;
            for (uint pl = 0u; pl < 3u; ++pl) {
                device short4* dst4 = (device short4*)dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
                short4 fv = short4(vals[pl]);
                for (uint i = tid; i < total4; i += 32u) {
                    uint r = i / n4;
                    uint c4 = i % n4;
                    dst4[(y0 + r) * w4 + (x4 + c4)] = fv;
                }
            }
        } else {
            uint total = max_r * max_c;
            for (uint pl = 0u; pl < 3u; ++pl) {
                device short* dst_p = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
                short fv = vals[pl];
                for (uint i = tid; i < total; i += 32u) {
                    uint r = i / max_c;
                    uint c = i % max_c;
                    dst_p[(y0 + r) * u.width + (x0 + c)] = fv;
                }
            }
        }
    } else {
        // Integer-pixel shifted copy (`(mvx_q & 3) == 0 && (mvy_q & 3) == 0`)
        uint rbuf = u.slot_buf_idx[op.ref_idx];
        int ix = int(x0) + (int(op.mvx_q) >> 2);
        int iy = int(y0) + (int(op.mvy_q) >> 2);
        int w = int(u.width);
        int h = int(u.height);
        if (aligned4 && ix >= 0 && ix + int(max_c) <= w && ((uint(ix) & 3u) == 0u)) {
            uint n4 = max_c >> 2;
            uint total4 = max_r * n4;
            uint w4 = u.width >> 2;
            uint x4 = x0 >> 2;
            uint ix4 = uint(ix) >> 2;
            for (uint pl = 0u; pl < 3u; ++pl) {
                device const short4* src4 = (device const short4*)dpb_plane_ro(dpb_pool, rbuf, pl, u);
                device short4* dst4 = (device short4*)dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
                for (uint i = tid; i < total4; i += 32u) {
                    uint r = i / n4;
                    uint c4 = i % n4;
                    uint sy = uint(clamp(iy + int(r), 0, h - 1));
                    dst4[(y0 + r) * w4 + (x4 + c4)] = src4[sy * w4 + (ix4 + c4)];
                }
            }
        } else {
            uint total = max_r * max_c;
            for (uint pl = 0u; pl < 3u; ++pl) {
                device const short* src_p = dpb_plane_ro(dpb_pool, rbuf, pl, u);
                device short* dst_p = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
                for (uint i = tid; i < total; i += 32u) {
                    uint r = i / max_c;
                    uint c = i % max_c;
                    uint sy = uint(clamp(iy + int(r), 0, h - 1));
                    uint sx = uint(clamp(ix + int(c), 0, w - 1));
                    dst_p[(y0 + r) * u.width + (x0 + c)] = src_p[sy * u.width + sx];
                }
            }
        }
    }

    uint bx0 = x0 / 8u;
    uint by0 = y0 / 8u;
    uint nb = sz / 8u;
    uint nb_cnt = nb * nb;
    for (uint i = tid; i < nb_cnt; i += 32u) {
        uint dy = i / nb;
        uint dx = i % nb;
        if (by0 + dy < u.bh && bx0 + dx < u.bw) {
            ready[(by0 + dy) * u.bw + (bx0 + dx)] = 1u;
        }
    }
}

// --- Pass 2A-qpel: 64-thread Row-Buffered Zero-`tg_out` Fractional 8-tap Qpel MC ---

kernel void k_dec_copy_qpel(
    device const GpuCopyOp* ops [[buffer(0)]],
    device short* dpb_pool [[buffer(1)]],
    device uchar* ready [[buffer(2)]],
    constant DecodeUniforms& u [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuCopyOp op = ops[tgid];
    uint x0 = uint(op.x0);
    uint y0 = uint(op.y0);
    uint sz = uint(op.size);
    uint rbuf = u.slot_buf_idx[op.ref_idx];
    uint max_r = (y0 < u.height) ? min(sz, u.height - y0) : 0u;
    uint max_c = (x0 < u.width)  ? min(sz, u.width - x0)  : 0u;
    int w = int(u.width);
    int h = int(u.height);
    int ix = int(x0) + (int(op.mvx_q) >> 2);
    int iy = int(y0) + (int(op.mvy_q) >> 2);
    uint fx = uint(int(op.mvx_q)) & 3u;
    uint fy = uint(int(op.mvy_q)) & 3u;
    uint lane_g = tid >> 5;   // 0 or 1
    uint c_lane = tid & 31u;  // 0..31

    threadgroup short tg_row[2 * 40];
    threadgroup int tg_h[39 * 32];

    for (uint pl = 0u; pl < 3u; ++pl) {
        device const short* src_p = dpb_plane_ro(dpb_pool, rbuf, pl, u);
        device short* dst_p = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
        if (fy == 0u) {
            uint span = max_c + 7u;
            for (uint r_base = 0u; r_base < max_r; r_base += 2u) {
                uint r = r_base + lane_g;
                if (r < max_r) {
                    int sy = iy + int(r);
                    uint row_off = lane_g * 40u;
                    if (c_lane < span) {
                        tg_row[row_off + c_lane] = short(sample_clamped(src_p, w, h, ix + int(c_lane) - 3, sy));
                    }
                    if (c_lane + 32u < span) {
                        tg_row[row_off + c_lane + 32u] = short(sample_clamped(src_p, w, h, ix + int(c_lane + 32u) - 3, sy));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (r < max_r && c_lane < max_c) {
                    uint row_off = lane_g * 40u;
                    int acc = 0;
                    for (uint t = 0u; t < 8u; ++t) {
                        acc += QPEL_TAPS[fx][t] * int(tg_row[row_off + c_lane + t]);
                    }
                    dst_p[(y0 + r) * u.width + (x0 + c_lane)] = short(clamp_plane_val((acc + 32) >> 6, pl));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else if (fx == 0u) {
            uint mid_r = max_r >> 1;
            uint r_start = (lane_g == 0u) ? 0u : mid_r;
            uint r_end   = (lane_g == 0u) ? mid_r : max_r;
            if (c_lane < max_c && r_start < r_end) {
                int sx = ix + int(c_lane);
                int s0 = sample_clamped(src_p, w, h, sx, iy + int(r_start) - 3);
                int s1 = sample_clamped(src_p, w, h, sx, iy + int(r_start) - 2);
                int s2 = sample_clamped(src_p, w, h, sx, iy + int(r_start) - 1);
                int s3 = sample_clamped(src_p, w, h, sx, iy + int(r_start));
                int s4 = sample_clamped(src_p, w, h, sx, iy + int(r_start) + 1);
                int s5 = sample_clamped(src_p, w, h, sx, iy + int(r_start) + 2);
                int s6 = sample_clamped(src_p, w, h, sx, iy + int(r_start) + 3);
                for (uint r = r_start; r < r_end; ++r) {
                    int s7 = sample_clamped(src_p, w, h, sx, iy + int(r) + 4);
                    int acc = QPEL_TAPS[fy][0] * s0 + QPEL_TAPS[fy][1] * s1
                            + QPEL_TAPS[fy][2] * s2 + QPEL_TAPS[fy][3] * s3
                            + QPEL_TAPS[fy][4] * s4 + QPEL_TAPS[fy][5] * s5
                            + QPEL_TAPS[fy][6] * s6 + QPEL_TAPS[fy][7] * s7;
                    dst_p[(y0 + r) * u.width + (x0 + c_lane)] = short(clamp_plane_val((acc + 32) >> 6, pl));
                    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            uint h_rows = max_r + 7u;
            uint span = max_c + 7u;
            for (uint r_base = 0u; r_base < h_rows; r_base += 2u) {
                uint r = r_base + lane_g;
                if (r < h_rows) {
                    int sy = iy + int(r) - 3;
                    uint row_off = lane_g * 40u;
                    if (c_lane < span) {
                        tg_row[row_off + c_lane] = short(sample_clamped(src_p, w, h, ix + int(c_lane) - 3, sy));
                    }
                    if (c_lane + 32u < span) {
                        tg_row[row_off + c_lane + 32u] = short(sample_clamped(src_p, w, h, ix + int(c_lane + 32u) - 3, sy));
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (r < h_rows && c_lane < max_c) {
                    uint row_off = lane_g * 40u;
                    int acc = 0;
                    for (uint t = 0u; t < 8u; ++t) {
                        acc += QPEL_TAPS[fx][t] * int(tg_row[row_off + c_lane + t]);
                    }
                    tg_h[r * sz + c_lane] = acc;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            uint total = max_r * max_c;
            for (uint i = tid; i < total; i += 64u) {
                uint r = i / max_c;
                uint c = i % max_c;
                int acc = 0;
                for (uint t = 0u; t < 8u; ++t) {
                    acc += QPEL_TAPS[fy][t] * tg_h[(r + t) * sz + c];
                }
                dst_p[(y0 + r) * u.width + (x0 + c)] = short(clamp_plane_val((acc + 2048) >> 12, pl));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint bx0 = x0 / 8u;
    uint by0 = y0 / 8u;
    uint nb = sz / 8u;
    uint nb_cnt = nb * nb;
    for (uint i = tid; i < nb_cnt; i += 64u) {
        uint dy = i / nb;
        uint dx = i % nb;
        if (by0 + dy < u.bh && bx0 + dx < u.bw) {
            ready[(by0 + dy) * u.bw + (bx0 + dx)] = 1u;
        }
    }
}

// --- Pass 2B (8x8 high-occupancy fast path: ~1.1 KB TG mem vs 13 KB!) ---

kernel void k_dec_pass2_resid8(
    device const GpuBlockOp* ops [[buffer(0)]],
    device const short* coeff_pool [[buffer(1)]],
    device const short* cache_buf [[buffer(2)]],
    device short* dpb_pool [[buffer(3)]],
    device uchar* ready [[buffer(4)]],
    device uchar* allow_filter [[buffer(5)]],
    constant DecodeUniforms& u [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuBlockOp op = ops[tgid];
    uint x0 = uint(op.x0);
    uint y0 = uint(op.y0);

    threadgroup short tg_pred[64];
    threadgroup short tg_res[64];
    threadgroup short tg_small[16];
    threadgroup int tg_dq[64];
    threadgroup int tg_tmp[15 * 8]; // (8 + 7) * 8 = 120 ints

    for (uint pl = 0u; pl < 3u; ++pl) {
        device short* dst_p = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
        if (op.kind == 0u) {
            uint rbuf = u.slot_buf_idx[op.ref_or_flags];
            device const short* src_p = dpb_plane_ro(dpb_pool, rbuf, pl, u);
            tg_mc_block_qpel(src_p, u.width, u.height, x0, y0, 8u, int(op.param0), int(op.param1), pl, tg_pred, tg_tmp, tid);
            tg_apply_resid_one_plane(tg_pred, coeff_pool, op, pl, u.qstep, u.chroma_qstep, dst_p, u.width, u.height, tg_res, tg_small, tg_dq, tg_tmp, tid);
        } else {
            ulong coff = ulong(uint(op.param0)) * 192ul + ulong(pl) * 64ul;
            for (uint i = tid; i < 64u; i += 32u) tg_pred[i] = cache_buf[coff + i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (op.ref_or_flags != 0u) {
                tg_apply_resid_one_plane(tg_pred, coeff_pool, op, pl, u.qstep, u.chroma_qstep, dst_p, u.width, u.height, tg_res, tg_small, tg_dq, tg_tmp, tid);
            } else {
                tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 8u, tg_pred, tid);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        uint bx = x0 / 8u;
        uint by = y0 / 8u;
        if (by < u.bh && bx < u.bw) {
            uint bi = by * u.bw + bx;
            ready[bi] = 1u;
            if (op.allow_filt != 0u) allow_filter[bi] = 1u;
        }
    }
}

// --- Pass 2B (16x16 medium-occupancy fast path: ~3.6 KB TG mem vs 13 KB!) ---

kernel void k_dec_pass2_resid16(
    device const GpuBlockOp* ops [[buffer(0)]],
    device const short* coeff_pool [[buffer(1)]],
    device const short* cache_buf [[buffer(2)]],
    device short* dpb_pool [[buffer(3)]],
    device uchar* ready [[buffer(4)]],
    device uchar* allow_filter [[buffer(5)]],
    constant DecodeUniforms& u [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuBlockOp op = ops[tgid];
    uint x0 = uint(op.x0);
    uint y0 = uint(op.y0);
    uint rbuf = u.slot_buf_idx[op.ref_or_flags];

    threadgroup short tg_pred[256];
    threadgroup short tg_res[256];
    threadgroup short tg_small[64];
    threadgroup int tg_dq[256];
    threadgroup int tg_tmp[23 * 16]; // (16 + 7) * 16 = 368 ints

    for (uint pl = 0u; pl < 3u; ++pl) {
        device const short* src_p = dpb_plane_ro(dpb_pool, rbuf, pl, u);
        device short* dst_p = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
        tg_mc_block_qpel(src_p, u.width, u.height, x0, y0, 16u, int(op.param0), int(op.param1), pl, tg_pred, tg_tmp, tid);
        tg_apply_resid_one_plane(tg_pred, coeff_pool, op, pl, u.qstep, u.chroma_qstep, dst_p, u.width, u.height, tg_res, tg_small, tg_dq, tg_tmp, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint bx0 = x0 / 8u;
    uint by0 = y0 / 8u;
    if (tid < 4u) {
        uint dy = tid >> 1;
        uint dx = tid & 1u;
        if (by0 + dy < u.bh && bx0 + dx < u.bw) {
            uint bi = (by0 + dy) * u.bw + (bx0 + dx);
            ready[bi] = 1u;
            if (op.allow_filt != 0u) allow_filter[bi] = 1u;
        }
    }
}

// --- Pass 2B: Inter with Residual & PatchCache Blocks (32x32) ---

kernel void k_dec_pass2_resid(
    device const GpuBlockOp* ops [[buffer(0)]],
    device const short* coeff_pool [[buffer(1)]],
    device const short* cache_buf [[buffer(2)]], // 1024 slots x 3 planes x 64 shorts
    device short* dpb_pool [[buffer(3)]],
    device uchar* ready [[buffer(4)]],
    device uchar* allow_filter [[buffer(5)]],
    constant DecodeUniforms& u [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuBlockOp op = ops[tgid];
    uint x0 = uint(op.x0);
    uint y0 = uint(op.y0);
    uint n  = uint(op.n);

    threadgroup short tg_pred[1024];
    threadgroup short tg_res[1024];
    threadgroup short tg_small[256];
    threadgroup int tg_dq[1024];
    threadgroup int tg_tmp[39 * 32];

    for (uint pl = 0u; pl < 3u; ++pl) {
        device short* dst_p = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
        if (op.kind == 0u) {
            // Inter with residual
            uint rbuf = u.slot_buf_idx[op.ref_or_flags];
            device const short* src_p = dpb_plane_ro(dpb_pool, rbuf, pl, u);
            tg_mc_block_qpel(src_p, u.width, u.height, x0, y0, n, int(op.param0), int(op.param1), pl, tg_pred, tg_tmp, tid);
            tg_apply_resid_one_plane(tg_pred, coeff_pool, op, pl, u.qstep, u.chroma_qstep, dst_p, u.width, u.height, tg_res, tg_small, tg_dq, tg_tmp, tid);
        } else {
            // Cache8 (`n == 8`, `param0 == slot`, `ref_or_flags == has_resid`)
            ulong coff = ulong(uint(op.param0)) * 192ul + ulong(pl) * 64ul;
            for (uint i = tid; i < 64u; i += 32u) {
                tg_pred[i] = cache_buf[coff + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (op.ref_or_flags != 0u) {
                tg_apply_resid_one_plane(tg_pred, coeff_pool, op, pl, u.qstep, u.chroma_qstep, dst_p, u.width, u.height, tg_res, tg_small, tg_dq, tg_tmp, tid);
            } else {
                tg_write_block_plane(dst_p, u.width, u.height, x0, y0, 8u, tg_pred, tid);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint bx0 = x0 / 8u;
    uint by0 = y0 / 8u;
    uint nb = n / 8u;
    uint nb_cnt = nb * nb;
    for (uint i = tid; i < nb_cnt; i += 32u) {
        uint dy = i / nb;
        uint dx = i % nb;
        if (by0 + dy < u.bh && bx0 + dx < u.bw) {
            uint bi = (by0 + dy) * u.bw + (bx0 + dx);
            ready[bi] = 1u;
            if (op.allow_filt != 0u) {
                allow_filter[bi] = 1u;
            }
        }
    }
}

// --- Pass 2C: In-Block 8x8 Palette ---

kernel void k_dec_pass2_palette(
    device const GpuPaletteOp* ops [[buffer(0)]],
    device short* dpb_pool [[buffer(1)]],
    device uchar* ready [[buffer(2)]],
    constant DecodeUniforms& u [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuPaletteOp op = ops[tgid];
    uint x0 = uint(op.x0);
    uint y0 = uint(op.y0);

    device short* dst_y  = dpb_plane_mut(dpb_pool, u.cur_buf_idx, 0u, u);
    device short* dst_co = dpb_plane_mut(dpb_pool, u.cur_buf_idx, 1u, u);
    device short* dst_cg = dpb_plane_mut(dpb_pool, u.cur_buf_idx, 2u, u);

    for (uint i = tid; i < 64u; i += 32u) {
        uint r = i >> 3;
        uint c = i & 7u;
        if (y0 + r < u.height && x0 + c < u.width) {
            uchar idx = op.indices[i];
            uint p = (y0 + r) * u.width + (x0 + c);
            dst_y[p]  = op.colors_y[idx];
            dst_co[p] = op.colors_co[idx];
            dst_cg[p] = op.colors_cg[idx];
        }
    }
    if (tid == 0u) {
        uint bx = x0 / 8u;
        uint by = y0 / 8u;
        if (by < u.bh && bx < u.bw) {
            ready[by * u.bw + bx] = 1u;
        }
    }
}

// --- Pass 3A & 3B (8x8 high-occupancy fast path: ~1.1 KB TG mem vs 12 KB!) ---

kernel void k_dec_pass3_intra8(
    device const GpuBlockOp* ops [[buffer(0)]],
    device const short* coeff_pool [[buffer(1)]],
    device const short* coarse_y [[buffer(2)]],
    device const short* coarse_co [[buffer(3)]],
    device const short* coarse_cg [[buffer(4)]],
    device const uchar* ready [[buffer(5)]],
    device short* dpb_pool [[buffer(6)]],
    device uchar* allow_filter [[buffer(7)]],
    constant DecodeUniforms& u [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuBlockOp op = ops[tgid];
    uint x0 = uint(op.x0);
    uint y0 = uint(op.y0);
    uint bx = x0 / 8u;
    uint by = y0 / 8u;
    uint mode = uint(op.kind);

    threadgroup short tg_pred[64];
    threadgroup short tg_res[64];
    threadgroup short tg_small[16];
    threadgroup int tg_dq[64];
    threadgroup int tg_tmp[64];
    threadgroup CheckerBordersTG cb;

    for (uint pl = 0u; pl < 3u; ++pl) {
        device short* dst_p = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
        device const short* c_plane = (pl == 0u) ? coarse_y : ((pl == 1u) ? coarse_co : coarse_cg);
        short default_dc = (pl == 0u) ? 128 : 0;

        if (mode >= 6u) {
            short cdc = (u.has_coarse != 0u)
                ? short(sample_coarse(c_plane, u.cw, u.ch, int(bx), int(by)))
                : default_dc;
            tg_gather_checker_borders(dst_p, u.width, u.height, ready, u.bw, u.bh, bx, by, 8u, cdc, cb, tid);
            tg_predict_checker_nxn(cb, pl, mode, tg_pred, tid);
        } else if (u.has_coarse != 0u) {
            tg_predict_coarse_block(c_plane, u.cw, u.ch, pl, x0, y0, 8u, mode, tg_pred, tid);
        } else {
            for (uint i = tid; i < 64u; i += 32u) tg_pred[i] = default_dc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        tg_apply_resid_one_plane(tg_pred, coeff_pool, op, pl, u.qstep, u.chroma_qstep, dst_p, u.width, u.height, tg_res, tg_small, tg_dq, tg_tmp, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u && op.allow_filt != 0u && by < u.bh && bx < u.bw) {
        allow_filter[by * u.bw + bx] = 1u;
    }
}

// --- Pass 3A (16x16 medium-occupancy fast path: ~3.2 KB TG mem vs 12 KB!) ---

kernel void k_dec_pass3_intra16(
    device const GpuBlockOp* ops [[buffer(0)]],
    device const short* coeff_pool [[buffer(1)]],
    device const short* coarse_y [[buffer(2)]],
    device const short* coarse_co [[buffer(3)]],
    device const short* coarse_cg [[buffer(4)]],
    device const uchar* ready [[buffer(5)]],
    device short* dpb_pool [[buffer(6)]],
    device uchar* allow_filter [[buffer(7)]],
    constant DecodeUniforms& u [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuBlockOp op = ops[tgid];
    uint x0 = uint(op.x0);
    uint y0 = uint(op.y0);
    uint bx = x0 / 8u;
    uint by = y0 / 8u;
    uint mode = uint(op.kind);

    threadgroup short tg_pred[256];
    threadgroup short tg_res[256];
    threadgroup short tg_small[64];
    threadgroup int tg_dq[256];
    threadgroup int tg_tmp[256];
    threadgroup CheckerBordersTG cb;

    for (uint pl = 0u; pl < 3u; ++pl) {
        device short* dst_p = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
        device const short* c_plane = (pl == 0u) ? coarse_y : ((pl == 1u) ? coarse_co : coarse_cg);
        short default_dc = (pl == 0u) ? 128 : 0;

        if (mode >= 6u) {
            short cdc = (u.has_coarse != 0u)
                ? short(sample_coarse(c_plane, u.cw, u.ch, int(bx), int(by)))
                : default_dc;
            tg_gather_checker_borders(dst_p, u.width, u.height, ready, u.bw, u.bh, bx, by, 16u, cdc, cb, tid);
            tg_predict_checker_nxn(cb, pl, mode, tg_pred, tid);
        } else if (u.has_coarse != 0u) {
            tg_predict_coarse_block(c_plane, u.cw, u.ch, pl, x0, y0, 16u, mode, tg_pred, tid);
        } else {
            for (uint i = tid; i < 256u; i += 32u) tg_pred[i] = default_dc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        tg_apply_resid_one_plane(tg_pred, coeff_pool, op, pl, u.qstep, u.chroma_qstep, dst_p, u.width, u.height, tg_res, tg_small, tg_dq, tg_tmp, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (op.allow_filt != 0u && tid < 4u) {
        uint dy = tid >> 1;
        uint dx = tid & 1u;
        if (by + dy < u.bh && bx + dx < u.bw) {
            allow_filter[(by + dy) * u.bw + (bx + dx)] = 1u;
        }
    }
}

// --- Pass 3A: 32x32 Coarse-to-Fine & Checkerboard Intra (strictly read-only on `ready`) ---

kernel void k_dec_pass3_intra(
    device const GpuBlockOp* ops [[buffer(0)]],
    device const short* coeff_pool [[buffer(1)]],
    device const short* coarse_y [[buffer(2)]],
    device const short* coarse_co [[buffer(3)]],
    device const short* coarse_cg [[buffer(4)]],
    device const uchar* ready [[buffer(5)]],
    device short* dpb_pool [[buffer(6)]],
    device uchar* allow_filter [[buffer(7)]],
    constant DecodeUniforms& u [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuBlockOp op = ops[tgid];
    uint x0 = uint(op.x0);
    uint y0 = uint(op.y0);
    uint bx = x0 / 8u;
    uint by = y0 / 8u;
    uint n  = uint(op.n);
    uint mode = uint(op.kind);

    threadgroup short tg_pred[1024];
    threadgroup short tg_res[1024];
    threadgroup short tg_small[256];
    threadgroup int tg_dq[1024];
    threadgroup int tg_tmp[1024];
    threadgroup CheckerBordersTG cb;

    for (uint pl = 0u; pl < 3u; ++pl) {
        device short* dst_p = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
        device const short* c_plane = (pl == 0u) ? coarse_y : ((pl == 1u) ? coarse_co : coarse_cg);
        short default_dc = (pl == 0u) ? 128 : 0;

        if (mode >= 6u) {
            short cdc = (u.has_coarse != 0u)
                ? short(sample_coarse(c_plane, u.cw, u.ch, int(bx), int(by)))
                : default_dc;
            tg_gather_checker_borders(dst_p, u.width, u.height, ready, u.bw, u.bh, bx, by, n, cdc, cb, tid);
            tg_predict_checker_nxn(cb, pl, mode, tg_pred, tid);
        } else if (u.has_coarse != 0u) {
            tg_predict_coarse_block(c_plane, u.cw, u.ch, pl, x0, y0, n, mode, tg_pred, tid);
        } else {
            uint cnt = n * n;
            for (uint i = tid; i < cnt; i += 32u) tg_pred[i] = default_dc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        tg_apply_resid_one_plane(tg_pred, coeff_pool, op, pl, u.qstep, u.chroma_qstep, dst_p, u.width, u.height, tg_res, tg_small, tg_dq, tg_tmp, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (op.allow_filt != 0u) {
        uint nb = n / 8u;
        uint nb_cnt = nb * nb;
        for (uint i = tid; i < nb_cnt; i += 32u) {
            uint dy = i / nb;
            uint dx = i % nb;
            if (by + dy < u.bh && bx + dx < u.bw) {
                allow_filter[(by + dy) * u.bw + (bx + dx)] = 1u;
            }
        }
    }
}

kernel void k_dec_mark_ready(
    device const GpuBlockOp* ops [[buffer(0)]],
    device uchar* ready [[buffer(1)]],
    constant DecodeUniforms& u [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= u.num_ops) return;
    GpuBlockOp op = ops[gid];
    uint bx = uint(op.x0) / 8u;
    uint by = uint(op.y0) / 8u;
    uint nb = uint(op.n) / 8u;
    for (uint dy = 0u; dy < nb; ++dy) {
        if (by + dy >= u.bh) break;
        for (uint dx = 0u; dx < nb; ++dx) {
            if (bx + dx >= u.bw) break;
            ready[(by + dy) * u.bw + (bx + dx)] = 1u;
        }
    }
}

kernel void k_dec_clear_ready(
    device const GpuBlockOp* ops [[buffer(0)]],
    device uchar* ready [[buffer(1)]],
    constant DecodeUniforms& u [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= u.num_ops) return;
    GpuBlockOp op = ops[gid];
    uint bx = uint(op.x0) / 8u;
    uint by = uint(op.y0) / 8u;
    uint nb = uint(op.n) / 8u;
    for (uint dy = 0u; dy < nb; ++dy) {
        if (by + dy >= u.bh) break;
        for (uint dx = 0u; dx < nb; ++dx) {
            if (bx + dx >= u.bw) break;
            ready[(by + dy) * u.bw + (bx + dx)] = 0u;
        }
    }
}

// --- Pass 4: Cycle-Free 2-Phase Parallel IBC ---

kernel void k_dec_pass4_ibc(
    device const GpuBlockOp* ops [[buffer(0)]],
    device const short* coeff_pool [[buffer(1)]],
    device short* dpb_pool [[buffer(2)]],
    constant DecodeUniforms& u [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    if (tgid >= u.num_ops) return;
    GpuBlockOp op = ops[tgid];
    uint x0 = uint(op.x0);
    uint y0 = uint(op.y0);
    uint sx = uint(int(x0) + int(op.param0));
    uint sy = uint(int(y0) + int(op.param1));

    threadgroup short tg_pred[64];
    threadgroup short tg_res[64];
    threadgroup short tg_small[16];
    threadgroup int tg_dq[64];
    threadgroup int tg_tmp[64];

    for (uint pl = 0u; pl < 3u; ++pl) {
        device short* plane = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
        for (uint i = tid; i < 64u; i += 32u) {
            uint r = i >> 3;
            uint c = i & 7u;
            uint yy = min(sy + r, u.height - 1u);
            uint xx = min(sx + c, u.width - 1u);
            tg_pred[i] = plane[yy * u.width + xx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (op.kind != 0u) {
            tg_apply_resid_one_plane(tg_pred, coeff_pool, op, pl, u.qstep, u.chroma_qstep, plane, u.width, u.height, tg_res, tg_small, tg_dq, tg_tmp, tid);
        } else {
            tg_write_block_plane(plane, u.width, u.height, x0, y0, 8u, tg_pred, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// --- Pass 5: Parallel Post-Filtering (exact bit-for-bit mirror of filter.rs) ---

kernel void k_dec_deblock_v(
    device short* dpb_pool [[buffer(0)]],
    device const uchar* allow_filter [[buffer(1)]],
    constant DecodeUniforms& u [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint bw_full = u.width / 8u;
    uint bh_full = u.height / 8u;
    if (bw_full < 2u || bh_full < 2u) return;
    uint bx = gid.x + 1u;
    uint by_row = gid.y; // 0 .. bh_full * 8
    uint pl = gid.z;
    if (bx >= bw_full || by_row >= bh_full * 8u || pl >= 3u) return;

    uint by = by_row / 8u;
    if (allow_filter[by * u.bw + (bx - 1u)] == 0u && allow_filter[by * u.bw + bx] == 0u) return;
    uint x = bx * 8u;
    if (x < 2u || x + 2u > u.width || by_row >= u.height) return;

    int strength = (pl == 0u) ? u.pf_strength : max((u.pf_strength * 3) / 4, 1);
    int beta = min(strength * 2, 64);
    int tc = max(strength / 2, 1);
    int min_v = (pl == 0u) ? 0 : -255;

    device short* plane = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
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

kernel void k_dec_deblock_h(
    device short* dpb_pool [[buffer(0)]],
    device const uchar* allow_filter [[buffer(1)]],
    constant DecodeUniforms& u [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint bw_full = u.width / 8u;
    uint bh_full = u.height / 8u;
    if (bw_full < 2u || bh_full < 2u) return;
    uint x = gid.x; // 0 .. bw_full * 8
    uint by = gid.y + 1u;
    uint pl = gid.z;
    if (x >= bw_full * 8u || by >= bh_full || pl >= 3u) return;

    uint bx = x / 8u;
    if (allow_filter[(by - 1u) * u.bw + bx] == 0u && allow_filter[by * u.bw + bx] == 0u) return;
    uint y = by * 8u;
    if (y < 2u || y + 2u > u.height || x >= u.width) return;

    int strength = (pl == 0u) ? u.pf_strength : max((u.pf_strength * 3) / 4, 1);
    int beta = min(strength * 2, 64);
    int tc = max(strength / 2, 1);
    int min_v = (pl == 0u) ? 0 : -255;

    device short* plane = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);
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

inline int dering_constrain(int diff, int s) {
    int a = abs(diff);
    if (a == 0) return 0;
    int t = max(s - (a >> 1), 0);
    return (diff < 0) ? -min(t, a) : min(t, a);
}

kernel void k_dec_dering(
    device const short* src_frame [[buffer(0)]],
    device short* dpb_pool [[buffer(1)]],
    device const uchar* allow_filter [[buffer(2)]],
    constant DecodeUniforms& u [[buffer(3)]],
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

    int pri = clamp(u.pf_strength / 2, 1, 20);
    uint x0 = bx * 8u;
    uint y0 = by * 8u;
    const int2 dirs[4] = { int2(1, 0), int2(0, 1), int2(1, 1), int2(1, -1) };

    for (uint pl = 0u; pl < 3u; ++pl) {
        int strength = (pl == 0u) ? pri : max((pri * 2) / 3, 1);
        int damping = max(strength * 2, 4);
        int min_v = (pl == 0u) ? 0 : -255;

        device const short* src = src_frame + ulong(pl) * ulong(u.plane_stride);
        device short* dst = dpb_plane_mut(dpb_pool, u.cur_buf_idx, pl, u);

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
            int sum = 4 * dering_constrain(p1 - center, strength)
                    + 4 * dering_constrain(p2 - center, strength)
                    + 2 * dering_constrain(s1 - center, strength / 2)
                    + 2 * dering_constrain(s2 - center, strength / 2);
            int delta = (sum >= 0) ? ((sum + 8) >> 4) : -((-sum + 8) >> 4);
            delta = clamp(delta, -damping, damping);
            dst[y * u.width + x] = short(clamp(center + delta, min_v, 255));
        }
    }
}

// --- Final Reversible YCoCg-R -> BGRA8 Output (vectorized short4 -> uint4, 4 px/thread) ---

kernel void k_dec_ycocg_to_bgra(
    device const short* dpb_pool [[buffer(0)]],
    device uchar* bgra_out [[buffer(1)]],
    constant DecodeUniforms& u [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = u.width * u.height;
    uint base = gid * 4u;
    if (base >= total) return;
    device const short* py  = dpb_plane_ro(dpb_pool, u.cur_buf_idx, 0u, u);
    device const short* pco = dpb_plane_ro(dpb_pool, u.cur_buf_idx, 1u, u);
    device const short* pcg = dpb_plane_ro(dpb_pool, u.cur_buf_idx, 2u, u);
    uint tight_row = u.width * 4u;
    if (base + 4u <= total) {
        short4 vy  = *(device const short4*)(py + base);
        short4 vco = *(device const short4*)(pco + base);
        short4 vcg = *(device const short4*)(pcg + base);
        uchar3 c0 = ycocg_to_rgb(vy.x, vco.x, vcg.x);
        uchar3 c1 = ycocg_to_rgb(vy.y, vco.y, vcg.y);
        uchar3 c2 = ycocg_to_rgb(vy.z, vco.z, vcg.z);
        uchar3 c3 = ycocg_to_rgb(vy.w, vco.w, vcg.w);
        if (u.bgra_row_bytes == tight_row) {
            uint p0 = uint(c0.z) | (uint(c0.y) << 8) | (uint(c0.x) << 16) | 0xFF000000u;
            uint p1 = uint(c1.z) | (uint(c1.y) << 8) | (uint(c1.x) << 16) | 0xFF000000u;
            uint p2 = uint(c2.z) | (uint(c2.y) << 8) | (uint(c2.x) << 16) | 0xFF000000u;
            uint p3 = uint(c3.z) | (uint(c3.y) << 8) | (uint(c3.x) << 16) | 0xFF000000u;
            *(device uint4*)(bgra_out + ulong(base) * 4ul) = uint4(p0, p1, p2, p3);
        } else {
            uint y0 = base / u.width;
            uint x0 = base - y0 * u.width;
            if (x0 + 4u <= u.width && ((u.bgra_row_bytes & 15u) == 0u) && ((x0 & 3u) == 0u)) {
                uint p0 = uint(c0.z) | (uint(c0.y) << 8) | (uint(c0.x) << 16) | 0xFF000000u;
                uint p1 = uint(c1.z) | (uint(c1.y) << 8) | (uint(c1.x) << 16) | 0xFF000000u;
                uint p2 = uint(c2.z) | (uint(c2.y) << 8) | (uint(c2.x) << 16) | 0xFF000000u;
                uint p3 = uint(c3.z) | (uint(c3.y) << 8) | (uint(c3.x) << 16) | 0xFF000000u;
                *(device uint4*)(bgra_out + ulong(y0) * ulong(u.bgra_row_bytes) + ulong(x0) * 4ul) = uint4(p0, p1, p2, p3);
            } else {
                uchar3 cs[4] = { c0, c1, c2, c3 };
                for (uint k = 0u; k < 4u; ++k) {
                    uint p = base + k;
                    uint ry = p / u.width;
                    uint rx = p - ry * u.width;
                    ulong o = ulong(ry) * ulong(u.bgra_row_bytes) + ulong(rx) * 4ul;
                    bgra_out[o + 0ul] = cs[k].z;
                    bgra_out[o + 1ul] = cs[k].y;
                    bgra_out[o + 2ul] = cs[k].x;
                    bgra_out[o + 3ul] = 255u;
                }
            }
        }
    } else {
        uint lim = total - base;
        for (uint k = 0u; k < lim; ++k) {
            uint p = base + k;
            uchar3 rgb = ycocg_to_rgb(py[p], pco[p], pcg[p]);
            uint ry = p / u.width;
            uint rx = p - ry * u.width;
            ulong o = ulong(ry) * ulong(u.bgra_row_bytes) + ulong(rx) * 4ul;
            bgra_out[o + 0ul] = rgb.z;
            bgra_out[o + 1ul] = rgb.y;
            bgra_out[o + 2ul] = rgb.x;
            bgra_out[o + 3ul] = 255u;
        }
    }
}
