use super::*;
use crate::dsp::Rng;

/// A random frame: legal-looking block tilings (random partitions of every 64x64, or 128x128 with
/// [`random_case_ex`]), random filter parameters, and planes of piecewise-smooth content (flat
/// areas, small steps, noise, edges), so every filter path runs.
pub(crate) struct Case {
    pub fp: FrameParams,
    pub blocks: Vec<Block>,
    pub planes: [Vec<u8>; 3],
    pub stride: [usize; 3],
    /// per block, [`PfMapsBuf::mark_block_flags`]' flags (inter blocks, level 0), or empty: none
    pub flags: Vec<u8>,
}

impl Case {
    /// The maps of the case's blocks.
    pub fn maps(&self, f: &PfFrame) -> PfMapsBuf {
        let mut mb = PfMapsBuf::new(f);
        for (i, b) in self.blocks.iter().enumerate() {
            mb.mark_block_flags(f, b, self.flags.get(i).copied().unwrap_or(0));
        }
        mb
    }
}

fn partition(r: &mut Rng, row: i32, col: i32, log2: i32, mr: i32, mc: i32, out: &mut Vec<Block>) {
    if row >= mr || col >= mc {
        return;
    }
    if log2 == 7 {
        // a 128x128: one block, halves, or its 64x64s
        let mut push = |bs: i32, row: i32, col: i32, r: &mut Rng| {
            if row < mr && col < mc {
                let tx_depth = r.range(0, max_tx_depth(bs)) as u8;
                out.push(Block {
                    mi_row: row as u16,
                    mi_col: col as u16,
                    bsize: bs as u8,
                    tx_depth,
                    skip: (r.below(2) == 0) as u8,
                    ..Default::default()
                });
            }
        };
        match r.below(5) {
            0 => push(BLOCK_128X128, row, col, r),
            1 => {
                push(BLOCK_128X64, row, col, r);
                push(BLOCK_128X64, row + 16, col, r);
            }
            2 => {
                push(BLOCK_64X128, row, col, r);
                push(BLOCK_64X128, row, col + 16, r);
            }
            _ => {
                for (dr, dc) in [(0, 0), (0, 16), (16, 0), (16, 16)] {
                    partition(r, row + dr, col + dc, 6, mr, mc, out);
                }
            }
        }
        return;
    }
    let sq = [BLOCK_4X4, BLOCK_8X8, BLOCK_16X16, BLOCK_32X32, BLOCK_64X64][(log2 - 2) as usize];
    let n4 = 1 << (log2 - 2);
    let k = if log2 == 2 {
        0
    } else {
        r.below(if log2 == 6 { 6 } else { 4 })
    };
    let mut push = |bs: i32, row: i32, col: i32, r: &mut Rng| {
        if row < mr && col < mc {
            let tx_depth = r.range(0, max_tx_depth(bs)) as u8;
            out.push(Block {
                mi_row: row as u16,
                mi_col: col as u16,
                bsize: bs as u8,
                tx_depth,
                skip: (r.below(3) == 0) as u8,
                ..Default::default()
            });
        }
    };
    match k {
        0 => push(sq, row, col, r),
        1 if log2 > 2 => {
            // horizontal halves
            let bs = Partition_Subsize[PARTITION_HORZ as usize][sq as usize] as i32;
            push(bs, row, col, r);
            push(bs, row + n4 / 2, col, r);
        }
        2 if log2 > 2 => {
            let bs = Partition_Subsize[PARTITION_VERT as usize][sq as usize] as i32;
            push(bs, row, col, r);
            push(bs, row, col + n4 / 2, r);
        }
        4 if log2 >= 4 => {
            // 4-way horizontal (16x4 .. 64x16)
            let bs = Partition_Subsize[PARTITION_HORZ_4 as usize][sq as usize] as i32;
            for i in 0..4 {
                push(bs, row + i * n4 / 4, col, r);
            }
        }
        _ => {
            for (dr, dc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                partition(r, row + dr * n4 / 2, col + dc * n4 / 2, log2 - 1, mr, mc, out);
            }
        }
    }
}

pub(crate) fn random_case(r: &mut Rng, max_dim: i32) -> Case {
    random_case_ex(r, max_dim, false)
}

/// [`random_case`], or (`sb128`) with partitions of 128x128s (blocks up to 128x128) and random
/// inter flags.
pub(crate) fn random_case_ex(r: &mut Rng, max_dim: i32, sb128: bool) -> Case {
    random_case_fmt(r, max_dim, sb128, false)
}

/// [`random_case_ex`], or (`c444`) a 4:4:4 frame (fp.chroma_format, never monochrome) with the
/// same draws: full-size chroma planes.
pub(crate) fn random_case_fmt(r: &mut Rng, max_dim: i32, sb128: bool, c444: bool) -> Case {
    let mut fp = FrameParams {
        width: r.range(1, max_dim) as u32,
        height: r.range(1, max_dim) as u32,
        ..Default::default()
    };
    fp.monochrome = (r.below(6) == 0) as u8;
    if c444 {
        (fp.version, fp.chroma_format, fp.monochrome) = (crate::types::DECISIONS_VERSION, crate::types::CHROMA_444, 0);
    }
    let lv = |r: &mut Rng| if r.below(6) == 0 { 0 } else if r.below(2) == 0 { r.range(0, 63) } else { r.range(20, 63) } as u8;
    fp.loop_filter_level = [lv(r), lv(r), lv(r), lv(r)];
    fp.loop_filter_sharpness = if r.below(2) == 0 { 0 } else { r.range(0, 7) as u8 };
    fp.enable_cdef = (r.below(5) != 0) as u8;
    fp.cdef_damping_minus_3 = r.range(0, 3) as u8;
    fp.cdef_bits = 3;
    for i in 0..8 {
        fp.cdef_y_pri[i] = r.range(0, 15) as u8;
        fp.cdef_y_sec[i] = [0, 1, 2, 4][r.below(4) as usize];
        fp.cdef_uv_pri[i] = r.range(0, 15) as u8;
        fp.cdef_uv_sec[i] = [0, 1, 2, 4][r.below(4) as usize];
    }
    let (mr, mc) = (mi_rows(fp.height as i32), mi_cols(fp.width as i32));
    let mut blocks = Vec::new();
    let (step, log2) = if sb128 { (32, 7) } else { (16, 6) };
    for sr in (0..mr).step_by(step) {
        for sc in (0..mc).step_by(step) {
            let n0 = blocks.len();
            partition(r, sr, sc, log2, mr, mc, &mut blocks);
            let idx = r.range(0, 7) as i8;
            for b in &mut blocks[n0..] {
                b.cdef_idx = idx;
            }
        }
    }
    let flags: Vec<u8> = if sb128 {
        let lf_zero = r.below(3) == 0;
        (0..blocks.len())
            .map(|_| match r.below(3) {
                0 => 0,
                _ if lf_zero => PF_BLK_LF_ZERO | PF_BLK_INTER,
                _ => PF_BLK_INTER,
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut planes: [Vec<u8>; 3] = Default::default();
    let mut stride = [0usize; 3];
    let ss = chroma_ss(&fp);
    for p in 0..3 {
        let sub = if p != 0 { ss } else { 0 };
        let (w, h) = (((mc * 4) >> sub) as usize, ((mr * 4) >> sub) as usize);
        stride[p] = w + r.below(3) as usize * 8;
        let mut v = vec![0u8; stride[p] * h];
        // piecewise smooth: a base level per 8x8 area (mostly close to its neighbour), plus noise
        let mut base = r.range(30, 220);
        for by in (0..h).step_by(8) {
            for bx in (0..w).step_by(8) {
                base = match r.below(10) {
                    0 => r.range(0, 255),
                    1..=3 => clip3(0, 255, base + r.range(-12, 12)),
                    _ => clip3(0, 255, base + r.range(-2, 2)),
                };
                let noise = [0, 1, 2, 6][r.below(4) as usize];
                let grad = r.range(-1, 1);
                for y in by..(by + 8).min(h) {
                    for x in bx..(bx + 8).min(w) {
                        let g = grad * ((x - bx) as i32 + (y - by) as i32) / 4;
                        v[y * stride[p] + x] = clip3(0, 255, base + g + r.range(-noise, noise)) as u8;
                    }
                }
            }
        }
        planes[p] = v;
    }
    Case {
        fp,
        blocks,
        planes,
        stride,
        flags,
    }
}

fn split(p: &mut [Vec<u8>; 3]) -> [&mut [u8]; 3] {
    let [a, b, c] = p;
    [a, b, c]
}

#[test]
fn deblock_simd_matches_scalar() {
    let mut r = Rng(31);
    let mut changed = 0;
    for k in 0..400 {
        let c = random_case_ex(&mut r, 200, k >= 300);
        let f = PfFrame::new(&c.fp);
        let mb = c.maps(&f);
        let m = mb.maps();
        let (mut a, mut b) = (c.planes.clone(), c.planes.clone());
        deblock_frame(&f, &m, &mut split(&mut a), &c.stride);
        deblock_frame_scalar(&f, &m, &mut split(&mut b), &c.stride);
        assert!(a == b, "{:?}", c.fp);
        changed += (a != c.planes) as u32;
    }
    assert!(changed > 250);
}

/// A skipped inter block 128 wide or high isn't filtered at its 64x64 tx blocks' edge inside it
/// (applyFilter's isBlockEdge), while an intra or coded one is, as are two 64-wide skipped inter
/// blocks' block edge.
#[test]
fn skipped_inter_128_blocks_keep_their_inner_edges() {
    let fp = FrameParams {
        width: 128,
        height: 128,
        loop_filter_level: [40, 40, 30, 30],
        ..Default::default()
    };
    let f = PfFrame::new(&fp);
    // a step at x = 64 and y = 64 in every plane
    let mut planes: [Vec<u8>; 3] = Default::default();
    let mut stride = [0usize; 3];
    for p in 0..3 {
        let n = 128 >> (p != 0) as usize;
        stride[p] = n;
        planes[p] = (0..n * n)
            .map(|i| 100 + 8 * ((i % n >= n / 2) as u8 + (i / n >= n / 2) as u8))
            .collect();
    }
    let run = |blocks: &[Block], flags: u8| {
        let mut mb = PfMapsBuf::new(&f);
        for b in blocks {
            mb.mark_block_flags(&f, b, flags);
        }
        let mut a = planes.clone();
        deblock_frame(&f, &mb.maps(), &mut split(&mut a), &stride);
        let mut b = planes.clone();
        deblock_frame_scalar(&f, &mb.maps(), &mut split(&mut b), &stride);
        assert!(a == b);
        a != planes
    };
    let blk = |bs: i32, r: u16, c: u16, skip: u8| Block {
        mi_row: r,
        mi_col: c,
        bsize: bs as u8,
        skip,
        ..Default::default()
    };
    let one = [blk(BLOCK_128X128, 0, 0, 1)];
    assert!(!run(&one, PF_BLK_INTER), "skipped inter 128x128");
    assert!(run(&one, 0), "skipped intra 128x128");
    assert!(run(&[blk(BLOCK_128X128, 0, 0, 0)], PF_BLK_INTER), "coded inter 128x128");
    let halves = [blk(BLOCK_128X64, 0, 0, 1), blk(BLOCK_128X64, 16, 0, 1)];
    assert!(run(&halves, PF_BLK_INTER), "two 128x64s: a block edge at y = 64");
    let quads: Vec<Block> = [(0, 0), (0, 16), (16, 0), (16, 16)]
        .iter()
        .map(|&(r, c)| blk(BLOCK_64X64, r, c, 1))
        .collect();
    assert!(run(&quads, PF_BLK_INTER), "four 64x64s");
}

/// [`deblock_simd_matches_scalar`] of 4:4:4 frames: chroma edges on luma's grid.
#[test]
fn deblock_simd_matches_scalar_444() {
    let mut r = Rng(33);
    let mut changed = 0;
    for k in 0..200 {
        let c = random_case_fmt(&mut r, 200, k >= 150, true);
        let f = PfFrame::new(&c.fp);
        assert_eq!(f.ss, 0);
        let mb = c.maps(&f);
        let m = mb.maps();
        let (mut a, mut b) = (c.planes.clone(), c.planes.clone());
        deblock_frame(&f, &m, &mut split(&mut a), &c.stride);
        deblock_frame_scalar(&f, &m, &mut split(&mut b), &c.stride);
        assert!(a == b, "{:?}", c.fp);
        changed += (a[1] != c.planes[1] || a[2] != c.planes[2]) as u32;
    }
    assert!(changed > 100);
}

/// [`cdef_simd_matches_scalar`] of 4:4:4 frames: 8x8 chroma blocks.
#[test]
fn cdef_simd_matches_scalar_444() {
    let mut r = Rng(34);
    let mut changed = 0;
    for k in 0..60 {
        let c = random_case_fmt(&mut r, 200, k % 4 == 3, true);
        let mut fp = c.fp;
        fp.enable_cdef = 1;
        let f = PfFrame::new(&fp);
        let mut mb = PfMapsBuf::new(&f);
        for b in &c.blocks {
            mb.mark_block(&f, b);
        }
        let m = mb.maps();
        let src: [&[u8]; 3] = [&c.planes[0], &c.planes[1], &c.planes[2]];
        let (mut a, mut b) = (c.planes.clone(), c.planes.clone());
        for p in 0..3 {
            a[p].fill(0);
            b[p].fill(0);
        }
        cdef_frame(&f, &m, &src, &c.stride, &mut split(&mut a), &c.stride);
        cdef_frame_scalar(&f, &m, &src, &c.stride, &mut split(&mut b), &c.stride);
        assert!(a == b, "{fp:?}");
        changed += (a[1] != c.planes[1] || a[2] != c.planes[2]) as u32;
    }
    assert!(changed > 40, "{changed}");
}

#[test]
fn cdef_simd_matches_scalar() {
    let mut r = Rng(32);
    for _ in 0..60 {
        let c = random_case(&mut r, 200);
        let mut fp = c.fp;
        fp.enable_cdef = 1;
        let f = PfFrame::new(&fp);
        let mut mb = PfMapsBuf::new(&f);
        for b in &c.blocks {
            mb.mark_block(&f, b);
        }
        let m = mb.maps();
        let src: [&[u8]; 3] = [&c.planes[0], &c.planes[1], &c.planes[2]];
        let (mut a, mut b) = (c.planes.clone(), c.planes.clone());
        for p in 0..3 {
            a[p].fill(0);
            b[p].fill(0);
        }
        cdef_frame(&f, &m, &src, &c.stride, &mut split(&mut a), &c.stride);
        cdef_frame_scalar(&f, &m, &src, &c.stride, &mut split(&mut b), &c.stride);
        assert!(a == b, "{fp:?}");
    }
}

/// [`cdef_simd_matches_scalar`] with strengths of 0, by 64x64 as the decoder filters: entries with
/// every strength 0 (whole rects copied), and with only the primary or only the secondary 0 (the
/// filters without the other's taps and the clamp).
#[test]
fn cdef_zero_strengths_match_scalar() {
    let mut r = Rng(35);
    let (mut quiet, mut changed) = (0, 0);
    for k in 0..80 {
        let c = random_case_fmt(&mut r, 200, false, k % 3 == 2);
        let mut fp = c.fp;
        fp.enable_cdef = 1;
        for i in 0..8 {
            match r.below(4) {
                0 => (fp.cdef_y_pri[i], fp.cdef_y_sec[i], fp.cdef_uv_pri[i], fp.cdef_uv_sec[i]) = (0, 0, 0, 0),
                1 => (fp.cdef_y_pri[i], fp.cdef_uv_pri[i]) = (0, 0),
                2 => (fp.cdef_y_sec[i], fp.cdef_uv_sec[i]) = (0, 0),
                _ => {}
            }
        }
        let f = PfFrame::new(&fp);
        let mut mb = PfMapsBuf::new(&f);
        for b in &c.blocks {
            mb.mark_block(&f, b);
        }
        let m = mb.maps();
        let src: [&[u8]; 3] = [&c.planes[0], &c.planes[1], &c.planes[2]];
        let (mut a, mut b) = (c.planes.clone(), c.planes.clone());
        for p in 0..3 {
            a[p].fill(0);
            b[p].fill(0);
        }
        for r0 in (0..f.mi_rows).step_by(16) {
            for c0 in (0..f.mi_cols).step_by(16) {
                let (rs, cs) = ((r0, r0 + 16), (c0, c0 + 16));
                cdef_rect(&f, &m, &src, &c.stride, &mut split(&mut a), &c.stride, 0, rs, cs);
                cdef_rect_scalar(&f, &m, &src, &c.stride, &mut split(&mut b), &c.stride, 0, rs, cs);
                let i = m.cdef_idx[((r0 >> 4) * f.sb_cols + (c0 >> 4)) as usize];
                quiet += (i < 0 || fp.cdef_y_pri[i as usize] | fp.cdef_y_sec[i as usize] == 0) as u32;
            }
        }
        assert!(a == b, "{fp:?}");
        changed += (a[0] != c.planes[0]) as u32;
    }
    assert!(quiet > 100 && changed > 40, "{quiet} {changed}");
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn cdef_direction_simd_matches_scalar() {
    #[cfg(target_arch = "x86_64")]
    if !sse::available() {
        return;
    }
    let mut r = Rng(35);
    for k in 0..200000 {
        let blk: Vec<u8> = match k % 4 {
            0 => (0..64).map(|_| r.next() as u8).collect(),
            1 => (0..64).map(|_| [0u8, 255][r.below(2) as usize]).collect(),
            2 => {
                let (a, b, c) = (r.range(-30, 30), r.range(-30, 30), r.range(0, 255));
                (0..64)
                    .map(|i| clip3(0, 255, c + a * (i % 8) / 4 + b * (i / 8) / 4 + r.range(-2, 2)) as u8)
                    .collect()
            }
            _ => (0..64).map(|_| r.range(120, 136) as u8).collect(),
        };
        #[cfg(target_arch = "aarch64")]
        let got = neon::cdef_direction_neon(&blk, 8);
        #[cfg(target_arch = "x86_64")]
        let got = sse::cdef_direction_sse(&blk, 8);
        assert_eq!(got, cdef_direction(&blk, 8), "{blk:?}");
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore]
fn bench_cdef_direction() {
    let mut r = Rng(36);
    let blk: Vec<u8> = (0..64 * 8).map(|_| r.range(100, 160) as u8).collect();
    let n = 200000;
    let t = std::time::Instant::now();
    for i in 0..n {
        std::hint::black_box(cdef_direction(std::hint::black_box(&blk[(i % 8) * 8..]), 64));
    }
    let s = t.elapsed().as_nanos() as f64 / n as f64;
    let t = std::time::Instant::now();
    for i in 0..n {
        std::hint::black_box(neon::cdef_direction_neon(std::hint::black_box(&blk[(i % 8) * 8..]), 64));
    }
    let v = t.elapsed().as_nanos() as f64 / n as f64;
    println!("cdef_direction: scalar {s:.1} ns  neon {v:.1} ns  ({:.1}x)", s / v);
}

#[test]
fn filter_paths_covered() {
    let mut r = Rng(34);
    for _ in 0..30 {
        let c = random_case(&mut r, 200);
        let mut fp = c.fp;
        fp.enable_cdef = 1;
        let f = PfFrame::new(&fp);
        let mb = c.maps(&f);
        let m = mb.maps();
        let mut a = c.planes.clone();
        deblock_frame_scalar(&f, &m, &mut split(&mut a), &c.stride);
        let src: [&[u8]; 3] = [&c.planes[0], &c.planes[1], &c.planes[2]];
        cdef_frame_scalar(&f, &m, &src, &c.stride, &mut split(&mut a), &c.stride);
    }
    let n: Vec<u64> = PF_STAT
        .iter()
        .map(|v| v.load(std::sync::atomic::Ordering::Relaxed))
        .collect();
    assert!(n.iter().all(|&v| v > 20), "filter paths {n:?}");
}

// ---- micro-benchmarks: cargo test --release postfilter::tests::bench -- --ignored --nocapture ----

#[test]
#[ignore]
fn bench_postfilter() {
    let mut r = Rng(33);
    let mut c = random_case(&mut r, 8);
    // a 1920 x 1088 frame of the same content generator
    while c.fp.width != 1920 {
        c = random_case(&mut r, 1920);
        if c.fp.width > 1800 {
            c.fp.width = 1920;
            c.fp.height = 1080;
            let (mr, mc) = (mi_rows(1080), mi_cols(1920));
            let mut blocks = Vec::new();
            for sr in (0..mr).step_by(16) {
                for sc in (0..mc).step_by(16) {
                    partition(&mut r, sr, sc, 6, mr, mc, &mut blocks);
                }
            }
            c.blocks = blocks;
            for p in 0..3 {
                let sub = (p != 0) as i32;
                c.stride[p] = ((mc * 4) >> sub) as usize;
                c.planes[p] = (0..c.stride[p] * ((mr * 4) >> sub) as usize)
                    .map(|i| (128 + ((i / 7) % 9) as i32 - 4 + r.range(-1, 1)) as u8)
                    .collect();
            }
        }
    }
    let mut fp = c.fp;
    fp.loop_filter_level = [30, 30, 20, 20];
    fp.enable_cdef = 1;
    fp.cdef_y_pri = [6; 8];
    fp.cdef_y_sec = [2; 8];
    fp.cdef_uv_pri = [3; 8];
    fp.cdef_uv_sec = [1; 8];
    let f = PfFrame::new(&fp);
    let mut mb = PfMapsBuf::new(&f);
    for b in &c.blocks {
        mb.mark_block(&f, b);
    }
    let m = mb.maps();
    let time = |name: &str, g: &mut dyn FnMut()| {
        g();
        let t = std::time::Instant::now();
        for _ in 0..5 {
            g();
        }
        let ns = t.elapsed().as_nanos() as f64 / 5.0;
        println!("{name}: {:.2} ms per 1080p frame", ns / 1e6);
        ns
    };
    let mut a = c.planes.clone();
    let s = time("deblock scalar", &mut || {
        a = c.planes.clone();
        deblock_frame_scalar(&f, &m, &mut split(&mut a), &c.stride)
    });
    let v = time("deblock simd  ", &mut || {
        a = c.planes.clone();
        deblock_frame(&f, &m, &mut split(&mut a), &c.stride)
    });
    println!("  deblock {:.1}x", s / v);
    let src: [&[u8]; 3] = [&c.planes[0], &c.planes[1], &c.planes[2]];
    let mut d = c.planes.clone();
    let s = time("cdef scalar   ", &mut || {
        cdef_frame_scalar(&f, &m, &src, &c.stride, &mut split(&mut d), &c.stride)
    });
    let v = time("cdef simd     ", &mut || {
        cdef_frame(&f, &m, &src, &c.stride, &mut split(&mut d), &c.stride)
    });
    println!("  cdef {:.1}x", s / v);

    // 10-bit 1080p frame with the same block layout
    let mut fp10 = fp;
    fp10.version = crate::types::DECISIONS_VERSION;
    fp10.bit_depth = 10;
    let f10 = PfFrame::new(&fp10);
    let planes10: [Vec<u16>; 3] = core::array::from_fn(|p| c.planes[p].iter().map(|&v| (v as u16) << 2).collect());
    let mut a10 = planes10.clone();
    let s10 = time("deblock10 scl ", &mut || {
        a10 = planes10.clone();
        deblock_frame_scalar_sample(&f10, &m, &mut split16(&mut a10), &c.stride)
    });
    let v10 = time("deblock10 simd", &mut || {
        a10 = planes10.clone();
        deblock_frame_sample(&f10, &m, &mut split16(&mut a10), &c.stride)
    });
    println!("  deblock10 {:.1}x", s10 / v10);
    let src10: [&[u16]; 3] = [&planes10[0], &planes10[1], &planes10[2]];
    let mut d10 = planes10.clone();
    let s10 = time("cdef10 scalar ", &mut || {
        cdef_frame_scalar_sample(&f10, &m, &src10, &c.stride, &mut split16(&mut d10), &c.stride)
    });
    let v10 = time("cdef10 simd   ", &mut || {
        cdef_frame_sample(&f10, &m, &src10, &c.stride, &mut split16(&mut d10), &c.stride)
    });
    println!("  cdef10 {:.1}x", s10 / v10);
}

mod snapshots {
    use super::*;
    use crate::testsupport::snapshot::Snapshot;

    /// The fuzzer's random legal records (testsupport's FuzzCase), with
    /// this case's planes and random filter parameters on top of the record's.
    fn fuzz_case(r: &mut Rng, seed: u64) -> Case {
        let k = crate::testsupport::FuzzCase::make(seed, 160, 10).unwrap();
        let (mut fp, blocks) = (k.fp, k.blocks);
        let mut c = random_case(r, 8);
        let keep = r.below(2) == 0; // the fuzzer's own filter parameters, or the random ones
        let (w, h, mono) = (fp.width, fp.height, fp.monochrome);
        if !keep {
            let cdef_bits = fp.cdef_bits;
            fp = c.fp;
            fp.cdef_bits = cdef_bits;
            (fp.width, fp.height, fp.monochrome) = (w, h, mono);
        }
        let (mr, mc) = (mi_rows(h as i32), mi_cols(w as i32));
        for p in 0..3 {
            let sub = (p != 0) as i32;
            let (pw, ph) = (((mc * 4) >> sub) as usize, ((mr * 4) >> sub) as usize);
            c.stride[p] = pw + 8;
            let mut v = vec![0u8; c.stride[p] * ph];
            let mut base = r.range(0, 255);
            for (i, x) in v.iter_mut().enumerate() {
                if i % 8 == 0 && r.below(4) == 0 {
                    base = clip3(0, 255, base + r.range(-8, 8));
                }
                *x = clip3(0, 255, base + r.range(-1, 1)) as u8;
            }
            c.planes[p] = v;
        }
        c.fp = fp;
        c.blocks = blocks;
        c
    }

    fn cases(r: &mut Rng) -> Vec<Case> {
        let mut v: Vec<Case> = (0..40).map(|_| random_case(r, 220)).collect();
        for seed in 1..40 {
            v.push(fuzz_case(r, seed));
        }
        // 128x128 superblocks, inter blocks (also at loop filter level 0)
        v.extend((0..30).map(|_| random_case_ex(r, 300, true)));
        v
    }

    #[test]
    fn frame_and_maps_snapshot() {
        let mut s = Snapshot::new(&["frame", "maps"]);
        let mut r = Rng(41);
        for c in cases(&mut r) {
            let f = PfFrame::new(&c.fp);
            let mut mine = vec![f.w, f.h, f.mi_rows, f.mi_cols, f.mono as i32, f.sb_cols, f.sb_rows];
            mine.extend(f.lf_level);
            mine.extend([f.sharpness, f.enable_cdef as i32, f.cdef_damping]);
            for a in [f.cdef_y_pri, f.cdef_y_sec, f.cdef_uv_pri, f.cdef_uv_sec] {
                mine.extend(a);
            }
            s.put("frame", &(mine));
            let mb = c.maps(&f);
            s.put("maps", &(&mb.skip, &mb.lf_tx, &mb.cdef_idx));
        }
        s.check(&[("frame", 0x996e2705a150ddaa), ("maps", 0x5be4dc6b9c633b7c)]);
    }

    #[test]
    fn lf_line_snapshot() {
        let mut s = Snapshot::new(&["lf_line"]);
        let mut r = Rng(42);
        for _ in 0..200000 {
            // one line of 16 samples across the edge at index 8, step 1 or 3
            let step = [1usize, 3][r.below(2) as usize];
            let mut buf = vec![0u8; 16 * step];
            let base = r.range(0, 255);
            let (dp, dq) = (r.range(-3, 3), r.range(-3, 3));
            let jump = if r.below(3) == 0 {
                r.range(-40, 40)
            } else {
                r.range(-3, 3)
            };
            let noise = r.range(0, 2);
            for k in 0..16 {
                let v = base
                    + if k < 8 {
                        dp * (8 - k as i32) / 4
                    } else {
                        jump + dq * (k as i32 - 8) / 4
                    };
                buf[k * step] = clip3(0, 255, v + r.range(-noise, noise)) as u8;
            }
            if r.below(10) == 0 {
                for k in 0..16 {
                    buf[k * step] = r.next() as u8;
                }
            }
            let plane = r.range(0, 2) as usize;
            let fs = if plane == 0 {
                [4, 8, 16][r.below(3) as usize]
            } else {
                [4, 8][r.below(2) as usize]
            };
            let lvl = r.range(1, 63);
            let sharp = r.range(0, 7);
            let f = PfFrame {
                lf_level: [lvl; 4],
                sharpness: sharp,
                ..Default::default()
            };
            let (limit, blimit, thresh) = lf_limits(&f, plane, 0).unwrap();
            lf_line(&mut buf, 8 * step, step, plane, fs, limit, blimit, thresh);
            s.put("lf_line", &buf);
        }
        s.check(&[("lf_line", 0x1144525607661505)]);
    }

    #[test]
    fn deblock_snapshot() {
        let mut s = Snapshot::new(&["deblock"]);
        let mut r = Rng(43);
        for c in cases(&mut r) {
            let f = PfFrame::new(&c.fp);
            let mb = c.maps(&f);
            let mut mine = c.planes.clone();
            deblock_frame(&f, &mb.maps(), &mut split(&mut mine), &c.stride);
            s.put("deblock", &mine);
        }
        s.check(&[("deblock", 0x4cfe0314162368d8)]);
    }

    #[test]
    fn cdef_snapshot() {
        let mut snap = Snapshot::new(&["cdef"]);
        let mut r = Rng(44);
        for c in cases(&mut r) {
            let mut fp = c.fp;
            fp.enable_cdef = 1;
            let f = PfFrame::new(&fp);
            let mb = c.maps(&f);
            let src: [&[u8]; 3] = [&c.planes[0], &c.planes[1], &c.planes[2]];
            let mut mine = c.planes.clone();
            cdef_frame(&f, &mb.maps(), &src, &c.stride, &mut split(&mut mine), &c.stride);
            snap.put("cdef", &mine);
        }
        snap.check(&[("cdef", 0xb5ba6d91314d539f)]);
    }

    #[test]
    fn postfilter_snapshot() {
        let mut s = Snapshot::new(&["postfilter"]);
        let mut r = Rng(45);
        // (the C++ av1g_postfilter had no inter blocks)
        for c in cases(&mut r).into_iter().filter(|c| c.flags.is_empty()) {
            let mut mine = c.planes.clone();
            postfilter(&c.fp, &c.blocks, &mut split(&mut mine), &c.stride);
            s.put("postfilter", &mine);
        }
        s.check(&[("postfilter", 0x407357a4acf9e6f4)]);
    }

    #[test]
    fn cdef_pieces_snapshot() {
        let mut s = Snapshot::new(&["direction", "constrain", "pixel"]);
        let mut r = Rng(46);
        let src: Vec<u8> = (0..64 * 64).map(|_| r.next() as u8).collect();
        for _ in 0..20000 {
            let (x, y) = (r.range(0, 56) as usize, r.range(0, 56) as usize);
            let smooth: Vec<u8> = (0..64)
                .map(|i| (src[i] / 16).wrapping_add(100 + (i % 8) as u8 * 3))
                .collect();
            let (blk, stride): (&[u8], usize) = if r.below(2) == 0 {
                (&src[y * 64 + x..], 64)
            } else {
                (&smooth, 8)
            };
            s.put("direction", &(cdef_direction(blk, stride)));
            let (diff, th, damp) = (r.range(-255, 255), r.range(0, 20), r.range(2, 7));
            s.put("constrain", &(cdef_constrain(diff, th, damp)));
            // a pixel near the frame's edges: MiRows x MiCols cut the 64 x 64 plane
            let (mr, mc) = (r.range(1, 16), r.range(1, 16));
            let plane = r.range(0, 2) as usize;
            let sub = (plane != 0) as i32;
            let (px, py) = (r.range(0, ((mc * 4) >> sub) - 1), r.range(0, ((mr * 4) >> sub) - 1));
            let (pri, sec, dmp, dir) = (
                r.range(0, 15),
                [0, 1, 2, 4][r.below(4) as usize],
                r.range(2, 6),
                r.range(0, 7),
            );
            let f = PfFrame {
                mi_rows: mr,
                mi_cols: mc,
                ss: 1,
                ..Default::default()
            };
            s.put("pixel", &(cdef_pixel(&f, &src, 64, plane, px, py, pri, sec, dmp, dir)));
        }
        s.check(&[
            ("direction", 0x02ed5f980c530c8d),
            ("constrain", 0xbbc02925bfd7e03e),
            ("pixel", 0x2fc3bb700f4adb0f),
        ]);
    }
}

// ---- 10-bit post-filter tests ----

struct Case10 {
    fp: FrameParams,
    blocks: Vec<Block>,
    planes: [Vec<u16>; 3],
    stride: [usize; 3],
    flags: Vec<u8>,
}

impl Case10 {
    fn maps(&self, f: &PfFrame) -> PfMapsBuf {
        let mut mb = PfMapsBuf::new(f);
        for (i, b) in self.blocks.iter().enumerate() {
            mb.mark_block_flags(f, b, self.flags.get(i).copied().unwrap_or(0));
        }
        mb
    }
}

fn random_case_10(r: &mut Rng, max_dim: i32, sb128: bool, c444: bool) -> Case10 {
    let base = random_case_fmt(r, max_dim, sb128, c444);
    let mut fp = base.fp;
    fp.version = crate::types::DECISIONS_VERSION;
    fp.bit_depth = 10;
    let (mr, mc) = (mi_rows(fp.height as i32), mi_cols(fp.width as i32));
    let ss = chroma_ss(&fp);
    let mut planes: [Vec<u16>; 3] = Default::default();
    let stride = base.stride;
    for p in 0..3 {
        let sub = if p != 0 { ss } else { 0 };
        let (w, h) = (((mc * 4) >> sub) as usize, ((mr * 4) >> sub) as usize);
        let mut v = vec![0u16; stride[p] * h];
        let mut lv = r.range(120, 900);
        for by in (0..h).step_by(8) {
            for bx in (0..w).step_by(8) {
                lv = match r.below(10) {
                    0 => r.range(0, 1023),
                    1..=3 => clip3(0, 1023, lv + r.range(-48, 48)),
                    4..=5 => [0, 1023][r.below(2) as usize],
                    _ => clip3(0, 1023, lv + r.range(-4, 4)),
                };
                let noise = [0, 1, 4, 16][r.below(4) as usize];
                let grad = r.range(-2, 2);
                for y in by..(by + 8).min(h) {
                    for x in bx..(bx + 8).min(w) {
                        let g = grad * ((x - bx) as i32 + (y - by) as i32) / 4;
                        v[y * stride[p] + x] = clip3(0, 1023, lv + g + r.range(-noise, noise)) as u16;
                    }
                }
            }
        }
        planes[p] = v;
    }
    Case10 {
        fp,
        blocks: base.blocks,
        planes,
        stride,
        flags: base.flags,
    }
}

fn split16(p: &mut [Vec<u16>; 3]) -> [&mut [u16]; 3] {
    let [a, b, c] = p;
    [a, b, c]
}

#[test]
fn deblock_10bit_simd_matches_scalar() {
    let mut r = Rng(131);
    let mut changed = 0;
    for k in 0..300 {
        let c = random_case_10(&mut r, 200, k >= 200, k % 3 == 2);
        let f = PfFrame::new(&c.fp);
        assert_eq!(f.bd(), 10);
        let mb = c.maps(&f);
        let m = mb.maps();
        let (mut a, mut b) = (c.planes.clone(), c.planes.clone());
        deblock_frame_sample(&f, &m, &mut split16(&mut a), &c.stride);
        deblock_frame_scalar_sample(&f, &m, &mut split16(&mut b), &c.stride);
        assert!(a == b, "{:?}", c.fp);
        for p in 0..f.planes() {
            assert!(a[p].iter().all(|&v| v <= 1023));
        }
        changed += (a != c.planes) as u32;
    }
    assert!(changed > 200, "{changed}");
}

#[test]
fn cdef_10bit_simd_matches_scalar() {
    let mut r = Rng(132);
    let mut changed = 0;
    for k in 0..100 {
        let mut c = random_case_10(&mut r, 200, k >= 70, k % 3 == 2);
        c.fp.enable_cdef = 1;
        // Include zero-strength presets so all (PRI, SEC) specializations are tested.
        for i in 0..8 {
            match r.below(5) {
                0 => (c.fp.cdef_y_pri[i], c.fp.cdef_y_sec[i], c.fp.cdef_uv_pri[i], c.fp.cdef_uv_sec[i]) = (0, 0, 0, 0),
                1 => (c.fp.cdef_y_pri[i], c.fp.cdef_uv_pri[i]) = (0, 0),
                2 => (c.fp.cdef_y_sec[i], c.fp.cdef_uv_sec[i]) = (0, 0),
                _ => {}
            }
        }
        let f = PfFrame::new(&c.fp);
        assert_eq!(f.bd(), 10);
        let mb = c.maps(&f);
        let m = mb.maps();
        let src: [&[u16]; 3] = [&c.planes[0], &c.planes[1], &c.planes[2]];
        let (mut a, mut b) = (c.planes.clone(), c.planes.clone());
        for p in 0..3 {
            a[p].fill(0);
            b[p].fill(0);
        }
        // Test both whole-frame and 64x64 rect tiling (as the decoder / CPU postfilter uses).
        if k % 2 == 0 {
            cdef_frame_sample(&f, &m, &src, &c.stride, &mut split16(&mut a), &c.stride);
            cdef_frame_scalar_sample(&f, &m, &src, &c.stride, &mut split16(&mut b), &c.stride);
        } else {
            for r0 in (0..f.mi_rows).step_by(16) {
                for c0 in (0..f.mi_cols).step_by(16) {
                    let (rs, cs) = ((r0, r0 + 16), (c0, c0 + 16));
                    cdef_rect_sample(&f, &m, &src, &c.stride, &mut split16(&mut a), &c.stride, 0, rs, cs);
                    cdef_rect_scalar_sample(&f, &m, &src, &c.stride, &mut split16(&mut b), &c.stride, 0, rs, cs);
                }
            }
        }
        assert!(a == b, "{:?}", c.fp);
        for p in 0..f.planes() {
            assert!(a[p].iter().all(|&v| v <= 1023));
        }
        changed += (a[0] != c.planes[0]) as u32;
    }
    assert!(changed > 60, "{changed}");
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn cdef_10bit_direction_simd_matches_scalar() {
    #[cfg(target_arch = "x86_64")]
    if !sse::available() {
        return;
    }
    let mut r = Rng(135);
    for k in 0..100000 {
        let blk: Vec<u16> = match k % 4 {
            0 => (0..64).map(|_| (r.next() & 1023) as u16).collect(),
            1 => (0..64).map(|_| [0u16, 1023][r.below(2) as usize]).collect(),
            2 => {
                let (a, b, c) = (r.range(-120, 120), r.range(-120, 120), r.range(0, 1023));
                (0..64)
                    .map(|i| clip3(0, 1023, c + a * (i % 8) / 4 + b * (i / 8) / 4 + r.range(-8, 8)) as u16)
                    .collect()
            }
            _ => (0..64).map(|_| r.range(480, 544) as u16).collect(),
        };
        #[cfg(target_arch = "aarch64")]
        let got = neon::cdef_direction_neon_16(&blk, 8);
        #[cfg(target_arch = "x86_64")]
        let got = sse::cdef_direction_sse_16(&blk, 8);
        assert_eq!(got, cdef_direction_sample(&blk, 8), "{blk:?}");
    }
}

#[test]
fn ten_bit_postfilter_spec_edge_cases() {
    // Verify CDEF spec 7.15.1: pri shifted left by (bd - 8) BEFORE var_str modulation.
    let mut fp = FrameParams {
        version: crate::types::DECISIONS_VERSION,
        width: 64,
        height: 64,
        bit_depth: 10,
        enable_cdef: 1,
        cdef_damping_minus_3: 2,
        ..Default::default()
    };
    fp.cdef_y_pri[0] = 1;
    fp.cdef_y_sec[0] = 2;
    fp.cdef_uv_pri[0] = 3;
    fp.cdef_uv_sec[0] = 4;
    let f = PfFrame::new(&fp);
    // var = 128 => var >> 6 = 2 => floor_log2(2) = 1 => var_str = 1
    // Spec: ((1 << 2) * (4 + 1) + 8) >> 4 = 28 >> 4 = 1 (NOT ((1 * 5 + 8) >> 4) << 2 = 0!)
    let blk = cdef_params(&f, 0, 5, 128);
    assert_eq!(blk.y_pri, 1);
    assert_eq!(blk.y_sec, 8);
    assert_eq!(blk.uv_pri, 12);
    assert_eq!(blk.uv_sec, 16);
    assert_eq!(blk.y_dir, 5);
    assert_eq!(blk.uv_dir, 5);

    // Verify lf_limits scaling by << 2 for 10-bit.
    fp.loop_filter_level = [20, 20, 16, 16];
    fp.loop_filter_sharpness = 0;
    let f10 = PfFrame::new(&fp);
    assert_eq!(lf_limits(&f10, 0, 0), Some((80, 256, 4)));
    fp.bit_depth = 8;
    let f8 = PfFrame::new(&fp);
    assert_eq!(lf_limits(&f8, 0, 0), Some((20, 64, 1)));
}
