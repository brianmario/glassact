//! The encoder (Encoder::run, av1g::encode_with_hook): frame checks, tiles on parallel threads,
//! the OBUs, the post-filters of the reconstruction and the outputs.
use super::headers::{BitWriter, frame_obus};
use super::recon::{PlanCtx, PlanOut, Ready, ReconBufs, ReconRec, ReconTile, TilePlan, recon_block};
use super::sink::{EcSink, NullSink, TeeSink};
use super::walk::{Frame, Rec, TileBufs, TileState, walk_tile};
use super::*;
use crate::blockinfo::{bit_depth, chroma_ss, mi_cols, mi_rows};
use crate::dsp::{
    RefPlane, RefPlane16, Sample, get_tx_set_inter, get_tx_set_intra, tx_coeffs, tx_h, tx_type_in_set_inter,
    tx_type_in_set_intra, tx_w,
};
use crate::entropy::{Ec, FrameCdfs};
use crate::postfilter::{
    PF_BLK_INTER, PF_BLK_LF_ZERO, PfFrame, PfMaps, cdef_frame_sample, deblock_frame_sample, pf_skip_value,
};
use crate::tables::{LAST_FRAME, TX_SIZES_ALL, TX_TYPES};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Symbol coding only (validation): AV1G_ENC_SKIP_RECON.
pub const ENC_SKIP_RECON: u32 = ENC_BITSTREAM_ONLY;
/// Internal: cross-check [`crate::blockinfo::txb_edges`] against BlockDecoded (AV1G_ENC_CHECK_EDGES; 64x64
/// superblocks only, as txb_edges: ignored with fp.sb128).
pub const ENC_CHECK_EDGES: u32 = 0x20000;
/// Internal: reconstruct each tile in its coding walk, even on several threads (where the blocks
/// are otherwise reconstructed on all of them, apart from their coding: [`super::recon`]).
pub const ENC_ONE_PASS: u32 = 0x40000;
/// Internal: count each block's bits ([`Writer::block_bits`]; the partition symbols before it
/// aren't its).
pub const ENC_BLOCK_BITS: u32 = 0x80000;
/// Internal: with the blocks reconstructed on several threads, the tiles aren't coded after them
/// (no payloads, saved CDFs or symbols): the hybrid's closed loop, which codes the frame again
/// once its filters are chosen. A tile reconstructed in its coding walk is coded as ever.
pub const ENC_NO_CODE: u32 = 0x100000;

/// One tile thread's state. Reused.
#[derive(Default)]
struct Worker {
    st: Box<TileState>,
    ec: Ec,
    /// for blocks' reconstructions ([`super::recon`])
    rb: ReconBufs,
}

/// The frame-level buffers the post-filters run on when a picture has several tiles (one tile's
/// own buffers are frame-shaped).
#[derive(Default)]
struct FrameBufs {
    plane: [Vec<u8>; 3],
    plane16: [Vec<u16>; 3],
    skip: Vec<u8>,
    /// the post-filters' skip map with fp.lf_inter_off (postfilter::LF_ZERO on inter blocks)
    pf_skip: Vec<u8>,
    tx: Vec<u8>,
    lf_uv: [Vec<u8>; 2],
    sb_cdef: Vec<i8>,
}

/// Optional inputs and outputs of [`Writer::encode_with_hook`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Extras<'a> {
    /// one entry per tile (raster order): tiles the caller already has
    pub tile_skip: Option<&'a [TileSkip<'a>]>,
    /// record every coded tile's packed symbol stream ([`Writer::tile_syms`]; intra frames only:
    /// the GPU entropy coder's symbol streams have no inter syntax)
    pub record_syms: bool,
    /// the reference pictures by slot (video mode, 8-bit): an inter frame predicts from
    /// `refs[fp.ref_slot]`, which must be present unless the reconstruction is skipped
    pub refs: Option<&'a RefSlots<'a>>,
    /// 10-bit reference pictures by slot (video mode, `bit_depth == 10`)
    pub refs16: Option<&'a RefSlots16<'a>>,
}

/// The DecisionRecord writer with its scratch: per-thread tile state, per-tile reconstruction
/// buffers and payloads, the post-filters' frame. One per stream: once its buffers have grown, a
/// writer encoding same-sized pictures doesn't allocate in the walk.
pub struct Writer {
    workers: Vec<Worker>,
    tiles: Vec<TileBufs>,
    payloads: Vec<Vec<u8>>,
    syms: Vec<Vec<u32>>,
    ordmap: [Vec<u32>; 3],
    tile_first: Vec<u32>,
    ranges: Vec<(usize, usize, usize, usize)>,
    frame: FrameBufs,
    cdef_out: [Vec<u8>; 3],
    cdef_out16: [Vec<u16>; 3],
    seq: BitWriter,
    fh: BitWriter,
    threads: usize,
    /// Coarse tile-level thread cap (P-cores on Apple silicon when `threads == 0`) so one-tile-per-
    /// thread passes don't stall on Efficiency cores.
    tile_threads: usize,
    /// the context tile's saved CDFs, as its worker leaves them (captured, CDFs)
    saved: Mutex<(bool, Box<FrameCdfs>)>,
    /// tiles by block count, for the context tile
    tile_order: Vec<(u32, usize)>,
    /// the tiles' reconstruction plans and the split pictures' task queue
    plans: Vec<TilePlan>,
    plan_outs: Vec<PlanOut>,
    /// a split picture's groups' side in 4x4s, or 0 for [`group_unit`]'s
    group_unit: i32,
    ready: Ready,
    /// [`ENC_BLOCK_BITS`]
    block_bits: Vec<AtomicU32>,
}

impl Default for Writer {
    fn default() -> Self {
        Self::new()
    }
}

/// One tile's work for a thread.
struct TileTask<'a> {
    rec: Rec<'a>,
    bufs: &'a mut TileBufs,
    payload: &'a mut Vec<u8>,
    syms: Option<&'a mut Vec<u32>>,
    nsym: u64,
    nfixed: u64,
    err: Option<Box<Error>>,
}

/// Codes tile `i` (raster order) of the frame into `payload`, its tile buffers' planes sized when
/// `planes`; with `plan`, plans its reconstruction instead (nothing coded), the tile buffers and
/// the plan set up by the caller. Returns (symbols, repaired tx blocks).
#[allow(clippy::too_many_arguments)]
fn code_tile<H: TxbHook>(
    w: &mut Worker,
    f: &Frame,
    rec: &mut Rec,
    bufs: &mut TileBufs,
    payload: &mut Vec<u8>,
    syms: Option<&mut Vec<u32>>,
    hook: Option<&H>,
    hs: &mut H::Scratch,
    i: usize,
    first: u32,
    end: u32,
    plan: Option<PlanCtx>,
    planes: bool,
) -> Res<(u64, u64)> {
    let cols = f.tiles.cols as usize;
    let (tr, tc) = (i / cols, i % cols);
    if plan.is_none() {
        bufs.setup(f, tr, tc, planes);
    }
    w.st.cursor = first;
    w.st.tile_end = end;
    w.st.n_fixed = 0;
    w.ec.reset();
    let nsym = match (plan, syms) {
        (Some(p), _) => {
            walk_tile(&mut w.st, NullSink, f, bufs, hook, hs, Some(p), rec, tr, tc)?;
            0
        }
        (None, Some(out)) => {
            out.clear();
            let base = &w.st.cdf as *const _ as usize;
            let sk = TeeSink {
                ec: EcSink { ec: &mut w.ec, nsym: 0 },
                base,
                out,
            };
            walk_tile(&mut w.st, sk, f, bufs, hook, hs, None, rec, tr, tc)?.ec.nsym
        }
        (None, None) => {
            let sk = EcSink { ec: &mut w.ec, nsym: 0 };
            walk_tile(&mut w.st, sk, f, bufs, hook, hs, None, rec, tr, tc)?.nsym
        }
    };
    payload.clear();
    w.ec.finish(payload);
    if w.st.cursor != w.st.tile_end {
        fail!(
            ERR_INVALID,
            "tile {tr},{tc}: block {} not consumed by the partition walk",
            w.st.cursor
        );
    }
    Ok((nsym, w.st.n_fixed))
}

/// Codes the tiles not `skipped`, on the workers in parallel with the
/// record's `ranges` (tile_ranges), else one after the other. Returns (symbols, repaired tx
/// blocks); the first error in tile order.
#[allow(clippy::too_many_arguments)]
fn code_tiles<H: TxbHook>(
    workers: &mut [Worker],
    tiles: &mut [TileBufs],
    payloads: &mut [Vec<u8>],
    syms: &mut [Vec<u32>],
    ranges: Option<&[(usize, usize, usize, usize)]>,
    tile_first: &[u32],
    rec: &mut RecordMut,
    f: &Frame,
    hook: Option<&H>,
    skipped: &(impl Fn(usize) -> bool + Sync),
    planes: bool,
) -> Res<(u64, u64)> {
    let (mut nsym, mut nfixed) = (0u64, 0u64);
    let Some(ranges) = ranges else {
        let mut r = Rec::Write {
            blocks: rec.blocks,
            inter: rec.inter,
            palette: rec.palette,
            palette_map: rec.palette_map,
            block_txb: rec.block_txb,
            txb: &mut *rec.txb,
            txb_base: 0,
            coeffs: &mut *rec.coeffs,
            coeff_base: 0,
        };
        let mut hs = H::Scratch::default();
        let w = &mut workers[0];
        for (i, (bufs, payload)) in tiles.iter_mut().zip(payloads.iter_mut()).enumerate() {
            if skipped(i) {
                continue;
            }
            let (s, x) = code_tile(
                w,
                f,
                &mut r,
                bufs,
                payload,
                syms.get_mut(i),
                hook,
                &mut hs,
                i,
                tile_first[i],
                tile_first[i + 1],
                None,
                planes,
            )?;
            nsym += s;
            nfixed += x;
        }
        return Ok((nsym, nfixed));
    };
    // the tiles' parts of the record, buffers and outputs
    let mut txb_rest: &mut [Txb] = &mut *rec.txb;
    let mut coeff_rest: &mut [i16] = &mut *rec.coeffs;
    let (mut txb_at, mut coeff_at) = (0usize, 0usize);
    let mut tasks = Vec::with_capacity(tiles.len());
    let mut syms_iter = syms.iter_mut();
    for (i, ((bufs, payload), &(t0, t1, c0, c1))) in tiles.iter_mut().zip(payloads.iter_mut()).zip(ranges).enumerate() {
        let (_, rest) = core::mem::take(&mut txb_rest).split_at_mut(t0 - txb_at);
        let (tx, rest) = rest.split_at_mut(t1 - t0);
        txb_rest = rest;
        txb_at = t1;
        let (_, rest) = core::mem::take(&mut coeff_rest).split_at_mut(c0 - coeff_at);
        let (co, rest) = rest.split_at_mut(c1 - c0);
        coeff_rest = rest;
        coeff_at = c1;
        let syms = syms_iter.next();
        if skipped(i) {
            continue;
        }
        tasks.push((
            i,
            Mutex::new(TileTask {
                rec: Rec::Write {
                    blocks: rec.blocks,
                    inter: rec.inter,
                    palette: rec.palette,
                    palette_map: rec.palette_map,
                    block_txb: rec.block_txb,
                    txb: tx,
                    txb_base: t0,
                    coeffs: co,
                    coeff_base: c0,
                },
                bufs,
                payload,
                syms,
                nsym: 0,
                nfixed: 0,
                err: None,
            }),
        ));
    }
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let work = |w: &mut Worker| {
        let mut hs = H::Scratch::default();
        loop {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            let k = next.fetch_add(1, Ordering::Relaxed);
            let Some((i, task)) = tasks.get(k) else { break };
            let mut guard = task.lock().unwrap();
            let t = &mut *guard;
            match code_tile(
                w,
                f,
                &mut t.rec,
                t.bufs,
                t.payload,
                t.syms.as_deref_mut(),
                hook,
                &mut hs,
                *i,
                tile_first[*i],
                tile_first[*i + 1],
                None,
                planes,
            ) {
                Ok((s, x)) => {
                    t.nsym = s;
                    t.nfixed = x;
                }
                Err(e) => {
                    t.err = Some(e);
                    stop.store(true, Ordering::Relaxed);
                }
            }
        }
    };
    crate::pool::each(workers, work);
    // the first error in tile order: every tile before an erroneous one was taken (and
    // completed), so it is the one sequential coding reports
    for (_, task) in tasks {
        let t = task.into_inner().unwrap();
        if let Some(e) = t.err {
            return Err(e);
        }
        nsym += t.nsym;
        nfixed += t.nfixed;
    }
    Ok((nsym, nfixed))
}

/// A coded tile's work in a split picture ([`super::recon`]), which its tasks share: its parts of
/// the record and of the writer's buffers, each used by one task at a time (its plan, then its
/// blocks' reconstructions, which only read the plan and the maps, then its coding; or a one-pass
/// walk), its progress and its results.
struct TileJob {
    first: u32,
    end: u32,
    bufs: *mut TileBufs,
    plan: *mut TilePlan,
    payload: *mut Vec<u8>,
    /// null: no symbol stream
    syms: *mut Vec<u32>,
    /// the tile's tx blocks and coefficients: record ranges
    txb: (usize, usize),
    coeffs: (usize, usize),
    /// what its groups read of its plan
    pout: *mut PlanOut,
    /// holds on its coding: its plan's, and its published groups not done
    left: AtomicU32,
    /// coded in one pass, its plan having rejected it
    one_pass: AtomicBool,
    /// GA_CRIT: its plan's thread CPU time at its start
    plan_cpu0: AtomicU64,
    /// symbols, repaired tx blocks, the error
    out: Mutex<(u64, u64, Option<Box<Error>>)>,
}

/// A split picture's tasks: group g of a tile at its first block's record index plus g (a tile has
/// at most as many groups as blocks), then three per tile.
const TASK_PLAN: usize = 0;
const TASK_CODE: usize = 1;
const TASK_ONE_PASS: usize = 2;

/// A split picture: its tiles' tasks on every thread. A tile's plan publishes its groups as it
/// closes them, each queued once the groups it reads are done (by the last of them, which takes one
/// on itself); a tile's last hold released (its plan's or a group's) queues its coding. A tile the
/// plan rejects is coded in one pass instead.
struct Split<'a, H: TxbHook> {
    /// the reconstruction's (and one-pass walks')
    f: Frame<'a>,
    plan_f: Frame<'a>,
    code_f: Frame<'a>,
    hook: Option<&'a H>,
    blocks: &'a [Block],
    inter: &'a [BlockInter],
    palette: &'a [BlockPalette],
    palette_map: &'a [u8],
    block_txb: &'a [u32],
    txb: *mut Txb,
    coeffs: *mut i16,
    /// per tile: Some if coded
    jobs: &'a [Option<TileJob>],
    tile_first: &'a [u32],
    n_blocks: usize,
    ready: &'a Ready,
    /// coded tiles not finished
    left: AtomicUsize,
    n_fixed: AtomicU64,
    /// [`ENC_NO_CODE`]
    no_code: bool,
    /// a group's side in 4x4s ([`TilePlan`])
    unit: i32,
    /// GA_CRIT: per task its start and end (ns from t0), or empty
    prof: &'a [AtomicU64],
    t0: std::time::Instant,
    /// GA_CRIT: the workers' thread CPU time (ns) in plans, blocks, codings, and in all
    cpu: [AtomicU64; 4],
    /// GA_CRIT: each thread's time in the loop (ns from t0: entry, exit)
    live: [[AtomicU64; 2]; 64],
    nlive: AtomicUsize,
    /// GA_CRIT: wall and CPU ns spinning, yielding and sleeping for a task
    idle_ns: [AtomicU64; 6],
}

/// A split picture's groups' side in 4x4s: 8 (32x32 luma samples), or (diagnostics) GA_GROUP's, a
/// power of two; at most the superblock's. On new 5K pictures (`--tiles 3x0`), 32x32s gave the
/// shortest critical path: one block a group costs 2.4x the CPU in the order's lock, 64x64s
/// lengthen the wavefront.
fn group_unit(sb4: i32) -> i32 {
    static UNIT: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    let u = *UNIT.get_or_init(|| {
        std::env::var("GA_GROUP")
            .ok()
            .and_then(|v| v.parse::<i32>().ok())
            .filter(|&u| u > 0 && u & (u - 1) == 0)
            .unwrap_or(8)
    });
    u.min(sb4)
}

/// GA_CRIT: this thread's CPU time in ns (0 where there's no such clock).
fn thread_cpu_ns() -> u64 {
    #[cfg(target_vendor = "apple")]
    {
        unsafe extern "C" {
            fn clock_gettime_nsec_np(clock: u32) -> u64;
        }
        // SAFETY: a libc call with no pointers; 16 is CLOCK_THREAD_CPUTIME_ID
        unsafe { clock_gettime_nsec_np(16) }
    }
    #[cfg(not(target_vendor = "apple"))]
    0
}

// SAFETY: the raw pointers are the record's and the writer's buffers, which the tasks' order keeps
// apart: a tile's plan, coding or one-pass walk is the only task using its parts then, and its
// blocks' reconstructions touch only their own tx blocks, coefficients and samples (and read
// finished ones), between its plan and its coding.
unsafe impl<H: TxbHook> Sync for Split<'_, H> {}

impl<H: TxbHook> Split<'_, H> {
    fn task(&self, tile: usize, kind: usize) -> u32 {
        (self.n_blocks + 3 * tile + kind) as u32
    }

    /// GA_CRIT: task k is ready from now
    #[inline]
    fn mark(&self, k: u32) {
        if !self.prof.is_empty() {
            self.prof[6 * k as usize + 2].store(self.t0.elapsed().as_nanos() as u64 + 1, Ordering::Relaxed);
        }
    }

    /// Queues task k.
    #[inline]
    fn push(&self, k: u32) {
        self.mark(k);
        self.ready.push(k);
    }

    /// The tile's part of the record.
    ///
    /// # Safety
    ///
    /// Only for the tile's plan, coding or one-pass walk, which nothing else runs alongside.
    unsafe fn rec(&self, j: &TileJob) -> Rec<'_> {
        Rec::Write {
            blocks: self.blocks,
            inter: self.inter,
            palette: self.palette,
            palette_map: self.palette_map,
            block_txb: self.block_txb,
            // SAFETY: (the caller's) the tile's ranges, inside the record (tile_ranges)
            txb: unsafe { core::slice::from_raw_parts_mut(self.txb.add(j.txb.0), j.txb.1 - j.txb.0) },
            txb_base: j.txb.0,
            coeffs: unsafe { core::slice::from_raw_parts_mut(self.coeffs.add(j.coeffs.0), j.coeffs.1 - j.coeffs.0) },
            coeff_base: j.coeffs.0,
        }
    }

    /// Runs tasks until every tile is coded.
    fn work(&self, w: &mut Worker) {
        let c0 = if self.prof.is_empty() { 0 } else { thread_cpu_ns() };
        let me = if self.prof.is_empty() {
            64
        } else {
            self.nlive.fetch_add(1, Ordering::Relaxed)
        };
        if me < 64 {
            self.live[me][0].store(self.t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        let mut hs = H::Scratch::default();
        let (mut next, mut idle, mut n_fixed) = (None, 0u32, 0u64);
        let done = || self.left.load(Ordering::SeqCst) == 0;
        loop {
            let Some(task) = next.take().or_else(|| self.ready.pop()) else {
                if done() {
                    break;
                }
                idle += 1;
                if self.prof.is_empty() {
                    self.ready.idle(idle, done);
                } else {
                    let (t, c) = (std::time::Instant::now(), thread_cpu_ns());
                    self.ready.idle(idle, done);
                    let (spin, yields) = super::recon::idle_limits();
                    let ph = if idle < spin {
                        0
                    } else if idle < yields {
                        1
                    } else {
                        2
                    };
                    self.idle_ns[ph].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    self.idle_ns[3 + ph].fetch_add(thread_cpu_ns() - c, Ordering::Relaxed);
                }
                if idle >= super::recon::idle_limits().1 {
                    idle = 0;
                }
                continue;
            };
            idle = 0;
            let k = task as usize;
            let mut tc = 0;
            if !self.prof.is_empty() {
                self.prof[6 * k].store(self.t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                tc = thread_cpu_ns();
            }
            self.task_run(w, k, &mut hs, &mut n_fixed, &mut next);
            if !self.prof.is_empty() {
                self.prof[6 * k + 1].store(self.t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let kind = if k < self.n_blocks {
                    1
                } else if (k - self.n_blocks) % 3 == TASK_PLAN {
                    0
                } else {
                    2
                };
                let dc = thread_cpu_ns() - tc;
                self.prof[6 * k + 4].store(dc, Ordering::Relaxed);
                self.cpu[kind].fetch_add(dc, Ordering::Relaxed);
            }
        }
        if !self.prof.is_empty() {
            self.cpu[3].fetch_add(thread_cpu_ns() - c0, Ordering::Relaxed);
        }
        if me < 64 {
            self.live[me][1].store(self.t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        self.n_fixed.fetch_add(n_fixed, Ordering::Relaxed);
    }

    /// One task: a block's reconstruction, a tile's plan, or its coding or one-pass walk.
    fn task_run(&self, w: &mut Worker, k: usize, hs: &mut H::Scratch, n_fixed: &mut u64, next: &mut Option<u32>) {
        if k < self.n_blocks {
            self.group(w, k, hs, n_fixed, next);
            return;
        }
        let (i, kind) = ((k - self.n_blocks) / 3, (k - self.n_blocks) % 3);
        let j = self.jobs[i].as_ref().unwrap();
        if kind == TASK_PLAN {
            self.plan(w, i, j, hs);
            return;
        }
        // SAFETY: the tile's coding or one-pass walk: its other tasks are done
        let (bufs, payload) = unsafe { (&mut *j.bufs, &mut *j.payload) };
        let syms = (!j.syms.is_null()).then(|| unsafe { &mut *j.syms });
        let mut rec = unsafe { self.rec(j) };
        let one_pass = kind == TASK_ONE_PASS;
        let f = if one_pass { &self.f } else { &self.code_f };
        let r = if self.no_code && !one_pass {
            payload.clear();
            Ok((0, 0))
        } else {
            code_tile(
                w, f, &mut rec, bufs, payload, syms, self.hook, hs, i, j.first, j.end, None, one_pass,
            )
        };
        let mut out = j.out.lock().unwrap_or_else(|e| e.into_inner());
        match r {
            Ok((s, x)) => (out.0, out.1) = (s, x),
            Err(e) => out.2 = out.2.take().or(Some(e)),
        }
        drop(out);
        if self.left.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.ready.wake_all();
        }
    }

    /// Tile i's plan, its groups published as the walk closes them (or, for a tile [`Self::accepts`]
    /// can't vouch for, once the walk has accepted it); a tile the plan rejects is coded in one
    /// pass once its published groups are done.
    fn plan(&self, w: &mut Worker, i: usize, j: &TileJob, hs: &mut H::Scratch) {
        // SAFETY: the tile's plan: its first task, before any of its groups is published, so
        // nothing else uses its buffers, plan or payload
        let (bufs, plan, payload) = unsafe { (&mut *j.bufs, &mut *j.plan, &mut *j.payload) };
        let cols = self.plan_f.tiles.cols as usize;
        bufs.setup(&self.plan_f, i / cols, i % cols, true);
        let (first, end) = (j.first as usize, j.end as usize);
        let (t0, t1) = (self.block_txb[first] as usize, self.block_txb[end] as usize);
        // SAFETY: as above; the &mut ends before the groups' shared reads start
        plan.setup(
            unsafe { &mut *j.pout },
            bufs,
            first,
            end,
            t0,
            t1,
            self.unit,
            self.plan_f.ss,
            self.plan_f.bd,
        );
        // SAFETY: from here on, only shared: the plan's walk writes its atomics, and the groups it
        // publishes read them
        let out: &PlanOut = unsafe { &*j.pout };
        if !self.prof.is_empty() {
            j.plan_cpu0.store(thread_cpu_ns(), Ordering::Relaxed);
        }
        static STREAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let stream = *STREAM.get_or_init(|| std::env::var_os("GA_NO_STREAM").is_none()) && self.accepts(j);
        // the plan's hold on the tile's coding
        j.left.store(1, Ordering::Relaxed);
        let publish = |p: &TilePlan, g: u32| self.publish(j, out, p, g);
        // SAFETY: the plan's walk reads the tile's tx blocks in walk order and writes none; the
        // published groups write only their own, which the walk has passed
        let mut rec = unsafe { self.rec(j) };
        let planned = code_tile(
            w,
            &self.plan_f,
            &mut rec,
            bufs,
            payload,
            None,
            self.hook,
            hs,
            i,
            j.first,
            j.end,
            Some(PlanCtx {
                plan: &mut *plan,
                out,
                publish: stream.then_some(&publish),
            }),
            true,
        );
        let last = plan.end(out);
        // a tile the plan rejects, or whose tx blocks can't own their coefficients, is coded in
        // one pass (which fails where the walk does)
        let ok = planned.is_ok() && plan.ok;
        debug_assert!(
            !stream || planned.is_err() || plan.ok,
            "tile {i}: accepted, then rejected"
        );
        if ok {
            #[cfg(test)]
            super::recon::SPLIT.fetch_add(1, Ordering::Relaxed);
            if stream {
                if let Some(g) = last {
                    publish(plan, g);
                }
            } else {
                for g in 0..plan.n_groups as u32 {
                    publish(plan, g);
                }
            }
        } else {
            j.one_pass.store(true, Ordering::Relaxed);
        }
        self.release(i, j);
    }

    /// Whether tile j's plan accepts it ([`TilePlan::ok`]) if its walk succeeds: its tx blocks'
    /// coefficients in order and disjoint, its coded luma tx types in their sets. Then its groups
    /// can be reconstructed as the walk closes them, since nothing will code it in one pass.
    fn accepts(&self, j: &TileJob) -> bool {
        let fp = &self.f.fp;
        let reduced = fp.reduced_tx_set != 0;
        // SAFETY: the tile's plan, before any of its groups is published: nothing writes its tx
        // blocks
        let txb = unsafe { core::slice::from_raw_parts(self.txb.add(j.txb.0), j.txb.1 - j.txb.0) };
        let mut end = 0usize;
        for k in j.first as usize..j.end as usize {
            let b = &self.blocks[k];
            // as the walk's read_is_inter writes it
            let is_inter = (self.f.inter || self.f.intrabc) && self.inter.get(k).is_some_and(|x| x.is_inter != 0);
            for ti in self.block_txb[k] as usize..self.block_txb[k + 1] as usize {
                let Some(t) = txb.get(ti.wrapping_sub(j.txb.0)) else {
                    return false;
                };
                let tx_sz = t.tx_size as i32;
                if tx_sz >= TX_SIZES_ALL {
                    return false;
                }
                let off = (t.coeff_off as usize).wrapping_sub(j.coeffs.0);
                if off < end {
                    return false;
                }
                end = off.wrapping_add(tx_coeffs(tx_sz));
                if t.plane == 0 && b.skip == 0 {
                    let ty = t.tx_type as i32;
                    let in_set = ty < TX_TYPES
                        && if is_inter {
                            tx_type_in_set_inter(get_tx_set_inter(tx_sz, reduced), ty)
                        } else {
                            tx_type_in_set_intra(get_tx_set_intra(tx_sz, reduced), ty)
                        };
                    if !in_set {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Group g of tile j, closed by its plan: queued if the groups it reads are done, else left
    /// to the last of them.
    fn publish(&self, j: &TileJob, out: &PlanOut, plan: &TilePlan, g: u32) {
        if !self.prof.is_empty() {
            let k = j.first as usize + g as usize;
            self.prof[6 * k + 3].store(self.t0.elapsed().as_nanos() as u64 + 1, Ordering::Relaxed);
            let c0 = j.plan_cpu0.load(Ordering::Relaxed);
            self.prof[6 * k + 5].store(thread_cpu_ns().saturating_sub(c0), Ordering::Relaxed);
        }
        // (the group's own hold on the coding, before it can finish)
        j.left.fetch_add(1, Ordering::Relaxed);
        let mut o = out.order.lock().unwrap_or_else(|e| e.into_inner());
        let mut waits = 0;
        for &d in plan.deps(g as usize) {
            let d = d as usize;
            if !o.done[d] {
                let (n, h) = (o.nodes.len() as u32, o.head[d]);
                o.nodes.push((g, h));
                o.head[d] = n;
                waits += 1;
            }
        }
        o.waits[g as usize] = waits;
        drop(o);
        if waits == 0 {
            self.push(j.first + g);
        }
    }

    /// A hold on tile i's coding released: after the last (its plan's and its groups'), its
    /// coding or one-pass walk queued.
    fn release(&self, i: usize, j: &TileJob) {
        if j.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            let kind = if j.one_pass.load(Ordering::Relaxed) {
                TASK_ONE_PASS
            } else {
                TASK_CODE
            };
            self.push(self.task(i, kind));
        }
    }

    /// Group task k's blocks reconstructed in order; the groups it was the last wait of queued
    /// (one into `next`), and its hold on the coding released.
    fn group(&self, w: &mut Worker, k: usize, hs: &mut H::Scratch, n_fixed: &mut u64, next: &mut Option<u32>) {
        let i = self.tile_first.partition_point(|&s| s as usize <= k) - 1;
        let j = self.jobs[i].as_ref().unwrap();
        // SAFETY: published, so its plan set the tile's view up and wrote the group's entries;
        // nothing takes `&mut` of the plan's output until the next picture
        let out = unsafe { &*j.pout };
        let g = k - j.first as usize;
        let t = ReconTile::new(out);
        let rec = ReconRec {
            blocks: self.blocks,
            palette: self.palette,
            palette_map: self.palette_map,
            block_txb: self.block_txb,
            txb: self.txb,
            coeffs: self.coeffs,
        };
        for b in out.group(g) {
            // SAFETY: the group is queued once, after the groups its blocks read (the order's
            // lock and the queue order their writes before this), and its blocks run in walk
            // order here; their tx blocks, coefficients and samples are their own; the plan's
            // walk checked them
            let k = j.first as usize + b;
            let r = unsafe {
                if self.f.ss != 0 {
                    recon_block::<H, 1>(&self.f, self.hook, rec, t, k, &mut w.rb, hs, n_fixed)
                } else {
                    recon_block::<H, 0>(&self.f, self.hook, rec, t, k, &mut w.rb, hs, n_fixed)
                }
            };
            if let Err(e) = r {
                // (not reached: a split tile's reconstruction can't fail)
                let mut o = j.out.lock().unwrap_or_else(|e| e.into_inner());
                o.2 = o.2.take().or(Some(e));
            }
        }
        let mut o = out.order.lock().unwrap_or_else(|e| e.into_inner());
        o.done[g] = true;
        let mut h = o.head[g];
        while h != u32::MAX {
            let (r, nx) = o.nodes[h as usize];
            let wr = &mut o.waits[r as usize];
            *wr -= 1;
            if *wr == 0 {
                let m = j.first + r;
                match next {
                    None => {
                        self.mark(m);
                        *next = Some(m)
                    }
                    Some(_) => self.push(m),
                }
            }
            h = nx;
        }
        drop(o);
        self.release(i, j);
    }
}

/// GA_CRIT: the split picture's wall time, work and critical path (plan, then its blocks by their
/// reads, then its coding), on stderr.
fn crit_report<H: TxbHook>(sp: &Split<'_, H>, prof: &[AtomicU64], ntiles: usize, threads: usize) {
    let t = |k: usize| {
        (
            prof[6 * k].load(Ordering::Relaxed),
            prof[6 * k + 1].load(Ordering::Relaxed),
        )
    };
    let d = |k: usize| {
        let (a, b) = t(k);
        b.saturating_sub(a)
    };
    let (mut lo, mut hi, mut work) = (u64::MAX, 0u64, 0u64);
    let (mut wplan, mut wblk, mut wcode) = (0u64, 0u64, 0u64);
    let mut cp = 0u64;
    let (mut cp_plan, mut cp_rec, mut cp_code) = (0u64, 0u64, 0u64);
    let mut longest_block = 0u64;
    let (mut cpu_cp, mut cpu_plan_max) = (0u64, 0u64);
    for i in 0..ntiles {
        let Some(j) = sp.jobs[i].as_ref() else { continue };
        // SAFETY: every task is done (the pool returned), so nothing writes the plan
        let plan = unsafe { &*j.plan };
        let tp = sp.task(i, TASK_PLAN) as usize;
        let tc = sp.task(i, TASK_CODE) as usize;
        for k in [tp, tc] {
            let (a, b) = t(k);
            if b > 0 {
                lo = lo.min(a);
                hi = hi.max(b);
            }
        }
        let (pd, cd) = (d(tp), d(tc));
        wplan += pd;
        wcode += cd;
        let first = j.first as usize;
        let plan_start = t(tp).0;
        // per group: its earliest finish given its publication and the groups it reads, and the
        // groups' durations along that chain
        let ng = plan.n_groups;
        let (mut ef, mut chain) = (vec![0u64; ng], vec![0u64; ng]);
        // the same in thread CPU time: the path on a machine with nothing else running
        let mut efc = vec![0u64; ng];
        for g in 0..ng {
            let k = first + g;
            let mut s0 = prof[6 * k + 5].load(Ordering::Relaxed);
            for &dd in plan.deps(g) {
                s0 = s0.max(efc[dd as usize]);
            }
            efc[g] = s0 + prof[6 * k + 4].load(Ordering::Relaxed);
            cpu_cp = cpu_cp.max(efc[g]);
        }
        cpu_plan_max = cpu_plan_max.max(prof[6 * tp + 4].load(Ordering::Relaxed));
        let mut rmax = pd;
        let mut rchain = 0;
        for g in 0..ng {
            let k = first + g;
            let (a, e) = t(k);
            lo = lo.min(a);
            hi = hi.max(e);
            let bd = e.saturating_sub(a);
            wblk += bd;
            longest_block = longest_block.max(bd);
            let pubt = prof[6 * k + 3]
                .load(Ordering::Relaxed)
                .saturating_sub(1)
                .saturating_sub(plan_start);
            let (mut s0, mut c0) = (pubt, 0);
            for &dd in plan.deps(g) {
                let dd = dd as usize;
                if ef[dd] > s0 {
                    (s0, c0) = (ef[dd], chain[dd]);
                }
            }
            ef[g] = s0 + bd;
            chain[g] = c0 + bd;
            if ef[g] > rmax {
                rmax = ef[g];
                rchain = chain[g];
            }
        }
        let tcp = rmax + cd;
        if tcp > cp {
            cp = tcp;
            cp_plan = rmax - rchain;
            cp_rec = rchain;
            cp_code = cd;
        }
    }
    work += wplan + wblk + wcode;
    let wall = hi.saturating_sub(lo);
    let ms = |x: u64| x as f64 / 1e6;
    // the ready queue over the picture: tasks ready (queued or handed on, not started), running,
    // and the threads in the loop
    {
        let ntask = prof.len() / 6;
        // (time, d ready, d running, d plans, d threads)
        let mut ev: Vec<(u64, i32, i32, i32, i32)> = Vec::with_capacity(3 * ntask + 128);
        for k in 0..ntask {
            let (a, b) = t(k);
            if b == 0 {
                continue;
            }
            let r = prof[6 * k + 2].load(Ordering::Relaxed).saturating_sub(1).min(a);
            let pl = (k >= sp.n_blocks && (k - sp.n_blocks) % 3 == TASK_PLAN) as i32;
            ev.push((r, 1, 0, 0, 0));
            ev.push((a, -1, 1, pl, 0));
            ev.push((b, 0, -1, -pl, 0));
        }
        let nlive = sp.nlive.load(Ordering::Relaxed).min(64);
        for l in &sp.live[..nlive] {
            let (a, b) = (l[0].load(Ordering::Relaxed), l[1].load(Ordering::Relaxed));
            ev.push((a.max(lo), 0, 0, 0, 1));
            ev.push((b.max(lo), 0, 0, 0, -1));
        }
        ev.sort_unstable();
        let nb = 20usize;
        let span = wall.max(1);
        let (mut rq, mut run, mut pl, mut th) = (0i64, 0i64, 0i64, 0i64);
        let mut last = lo;
        let thr = threads as i64;
        // core-ns: threads not in the loop; in it, idle with nothing ready; idle with tasks ready
        let (mut absent, mut starved, mut lag) = (0u64, 0u64, 0u64);
        let (mut sum_r, mut sum_run) = (0f64, 0f64);
        // per 20th: running, ready, plans, threads
        let mut bk = vec![[0f64; 4]; nb];
        for &(tt, dr, drun, dpl, dth) in &ev {
            let (a0, a1) = (last.clamp(lo, hi), tt.clamp(lo, hi));
            if a1 > a0 {
                let d = a1 - a0;
                let idle = (th - run).max(0) as u64;
                absent += d * (thr - th).max(0) as u64;
                if rq == 0 {
                    starved += d * idle;
                } else {
                    lag += d * idle.min(rq as u64);
                    starved += d * idle.saturating_sub(rq as u64);
                }
                sum_r += d as f64 * rq as f64;
                sum_run += d as f64 * run as f64;
                let mut a = a0;
                while a < a1 {
                    let bi = (((a - lo) as u128 * nb as u128) / span as u128).min(nb as u128 - 1) as usize;
                    let be = lo + ((bi as u128 + 1) * span as u128 / nb as u128) as u64;
                    let e = be.min(a1).max(a + 1);
                    let x = (e - a) as f64;
                    for (q, v) in bk[bi].iter_mut().zip([run, rq, pl, th]) {
                        *q += x * v as f64;
                    }
                    a = e;
                }
            }
            last = last.max(tt);
            rq += dr as i64;
            run += drun as i64;
            pl += dpl as i64;
            th += dth as i64;
        }
        let w = span as f64;
        eprintln!(
            "queue: {} blocks; running {:.1} ready {:.1} on average; core-ms of {} threads: absent {:.1}, idle with nothing ready {:.1}, idle with tasks ready {:.1}",
            sp.n_blocks,
            sum_run / w,
            sum_r / w,
            threads,
            ms(absent),
            ms(starved),
            ms(lag)
        );
        let bw = w / nb as f64;
        let line: Vec<String> = bk
            .iter()
            .map(|v| format!("{:.1}/{:.0}/{:.0}/{:.0}", v[0] / bw, v[1] / bw, v[2] / bw, v[3] / bw))
            .collect();
        eprintln!("queue by 20ths (running/ready/plans/threads): {}", line.join(" "));
        let id = |k: usize| ms(sp.idle_ns[k].load(Ordering::Relaxed));
        eprintln!(
            "idle: spin {:.1} ({:.1} CPU) yield {:.1} ({:.1} CPU) sleep {:.1} ({:.1} CPU) thread-ms",
            id(0),
            id(3),
            id(1),
            id(4),
            id(2),
            id(5)
        );
    }
    let cpu = |k: usize| ms(sp.cpu[k].load(Ordering::Relaxed));
    eprintln!(
        "cpu: plan {:.2} blocks {:.2} code {:.2} all {:.2} (ms of thread CPU), critical path {:.2} (longest plan {:.2})",
        cpu(0),
        cpu(1),
        cpu(2),
        cpu(3),
        ms(cpu_cp),
        ms(cpu_plan_max)
    );
    eprintln!(
        "crit: wall {:.2} ms, work {:.2} (plan {:.2} blocks {:.2} code {:.2}), {:.1} busy, critical path {:.2} (plan {:.2} + blocks {:.2} + code {:.2}), longest block {:.3}, tiles {}",
        ms(wall),
        ms(work),
        ms(wplan),
        ms(wblk),
        ms(wcode),
        work as f64 / wall.max(1) as f64,
        ms(cp),
        ms(cp_plan),
        ms(cp_rec),
        ms(cp_code),
        ms(longest_block),
        ntiles
    );
}

fn check_frame(fp: &FrameParams) -> Res<()> {
    if fp.version != DECISIONS_VERSION && fp.version != 1 {
        fail!(ERR_INVALID, "record version {} (1 or {DECISIONS_VERSION})", fp.version);
    }
    if fp.width < 1 || fp.height < 1 || fp.width > 65535 || fp.height > 65535 {
        fail!(ERR_INVALID, "bad size {}x{}", fp.width, fp.height);
    }
    if fp.base_q_idx < 1 {
        fail!(ERR_INVALID, "base_q_idx must be >= 1 (lossless unsupported)");
    }
    if fp.monochrome > 1 || fp.tx_mode_select > 1 || fp.reduced_tx_set > 1 {
        fail!(ERR_INVALID, "bad frame flags");
    }
    let dqs = [
        fp.delta_q_y_dc,
        fp.delta_q_u_dc,
        fp.delta_q_u_ac,
        fp.delta_q_v_dc,
        fp.delta_q_v_ac,
    ];
    if dqs.iter().any(|&d| !(-64..=63).contains(&d)) {
        fail!(ERR_INVALID, "delta_q out of range");
    }
    if fp.enable_filter_intra > 1 || fp.enable_intra_edge_filter > 1 {
        fail!(
            ERR_INVALID,
            "enable_filter_intra / enable_intra_edge_filter must be 0/1"
        );
    }
    if fp.loop_filter_level.iter().any(|&l| l > 63) {
        fail!(ERR_INVALID, "loop_filter_level > 63");
    }
    if fp.loop_filter_sharpness > 7 {
        fail!(ERR_INVALID, "loop_filter_sharpness > 7");
    }
    let lf = fp.loop_filter_level;
    if lf[0] == 0 && lf[1] == 0 && (lf[2] != 0 || lf[3] != 0) {
        fail!(
            ERR_INVALID,
            "chroma loop filter levels need a nonzero luma level (spec loop_filter_params)"
        );
    }
    if fp.enable_cdef > 1 || fp.cdef_damping_minus_3 > 3 || fp.cdef_bits > 3 {
        fail!(ERR_INVALID, "bad CDEF parameters");
    }
    let sec_ok = |v: u8| matches!(v, 0 | 1 | 2 | 4);
    for i in 0..8 {
        if fp.cdef_y_pri[i] > 15 || fp.cdef_uv_pri[i] > 15 || !sec_ok(fp.cdef_y_sec[i]) || !sec_ok(fp.cdef_uv_sec[i]) {
            fail!(ERR_INVALID, "CDEF strengths: pri 0..15, sec 0/1/2/4");
        }
    }
    if fp.delta_q_present > 1
        || fp.delta_q_res > 3
        || fp.using_qmatrix > 1
        || fp.qm_y > 15
        || fp.qm_u > 15
        || fp.qm_v > 15
    {
        fail!(ERR_INVALID, "bad delta_q / quantizer matrix parameters");
    }
    if fp.allow_screen_content_tools > 1 {
        fail!(ERR_INVALID, "allow_screen_content_tools must be 0/1");
    }
    // 4:4:4 and 10-bit (version 2)
    if fp.version >= 2 {
        if fp.chroma_format > CHROMA_444 {
            fail!(ERR_INVALID, "chroma_format must be 0 (4:2:0) or 1 (4:4:4)");
        }
        if !matches!(fp.bit_depth, 0 | 8 | 10) {
            fail!(ERR_INVALID, "bit_depth must be 0, 8 or 10");
        }
        if fp.color_description_present > 1 || fp.color_range > 1 {
            fail!(ERR_INVALID, "color_description_present / color_range must be 0/1");
        }
    } else if fp.bit_depth != 0
        || fp.color_description_present != 0
        || fp.color_primaries != 0
        || fp.transfer_characteristics != 0
        || fp.matrix_coefficients != 0
        || fp.color_range != 0
    {
        fail!(ERR_INVALID, "reserved frame_params fields must be 0 in interface v1");
    }
    if chroma_ss(fp) == 0 && fp.monochrome != 0 {
        fail!(ERR_INVALID, "4:4:4 (chroma_format 1) has chroma: not monochrome");
    }
    if fp.allow_intrabc > 1
        || (fp.allow_intrabc != 0
            && (fp.frame_type != FRAME_KEY || fp.allow_screen_content_tools != 1 || fp.loop_filter_level != [0; 4]))
    {
        fail!(
            ERR_INVALID,
            "allow_intrabc must be 0/1, and 1 only in a key frame with allow_screen_content_tools and no deblocking"
        );
    }
    // v2: video mode (in v1 these were reserved bytes, which must be 0)
    let v2 = [
        fp.video,
        fp.frame_type,
        fp.ref_slot,
        fp.refresh_frame_flags,
        fp.error_resilient_mode,
        fp.lf_inter_off,
        fp.cdf_from_ref,
        fp.mv_precision,
        fp.sb128,
        (fp.stream_width | fp.stream_height != 0) as u8,
        fp.golden_slot,
    ];
    if fp.version == 1 && v2.iter().any(|&r| r != 0) {
        fail!(ERR_INVALID, "reserved frame_params fields must be 0 in interface v1");
    }
    if fp.video > 1 || fp.frame_type > FRAME_INTER {
        fail!(ERR_INVALID, "video must be 0/1, frame_type key or inter");
    }
    if fp.sb128 > 1 {
        fail!(ERR_INVALID, "sb128 must be 0/1");
    }
    if fp.video == 0 && fp.frame_type != FRAME_KEY {
        fail!(ERR_INVALID, "inter frames need video mode");
    }
    if (fp.stream_width != 0 || fp.stream_height != 0)
        && (fp.video == 0 || (fp.stream_width as u32) < fp.width || (fp.stream_height as u32) < fp.height)
    {
        fail!(
            ERR_INVALID,
            "stream_width/height (reduced frames) need video mode and a stream at least the frame's size"
        );
    }
    if fp.frame_type == FRAME_KEY {
        if fp.ref_slot != 0
            || fp.refresh_frame_flags != 0
            || fp.error_resilient_mode != 0
            || fp.lf_inter_off != 0
            || fp.cdf_from_ref != 0
            || fp.mv_precision != 0
            || fp.golden_slot != 0
        {
            fail!(
                ERR_INVALID,
                "key frames refresh every slot: ref_slot, refresh_frame_flags, error_resilient_mode, lf_inter_off, cdf_from_ref, mv_precision and golden_slot must be 0"
            );
        }
    } else {
        if fp.ref_slot > 7
            || fp.golden_slot > 8
            || fp.error_resilient_mode > 1
            || fp.lf_inter_off > 1
            || fp.cdf_from_ref > 1
            || fp.mv_precision > 2
        {
            fail!(
                ERR_INVALID,
                "ref_slot must be 0..7, golden_slot 0..8, error_resilient_mode, lf_inter_off and cdf_from_ref 0/1, mv_precision 0..2"
            );
        }
        if fp.cdf_from_ref != 0 && fp.error_resilient_mode != 0 {
            fail!(
                ERR_INVALID,
                "cdf_from_ref needs error_resilient_mode 0 (which codes primary_ref_frame NONE)"
            );
        }
        if fp.mv_precision == 0 && fp.allow_screen_content_tools != 1 {
            fail!(
                ERR_INVALID,
                "whole-sample inter frames (mv_precision 0) need allow_screen_content_tools = 1 (it carries force_integer_mv)"
            );
        }
    }
    Ok(())
}

/// A reference's planes for an inter frame: slot `slot`'s, checked against the picture size.
fn ref_planes<'a>(fp: &FrameParams, refs: Option<&RefSlots<'a>>, slot: u8) -> Res<[RefPlane<'a>; 3]> {
    let Some(r) = refs.and_then(|r| r[slot as usize]) else {
        fail!(ERR_INVALID, "inter frame: reference slot {slot} is empty");
    };
    let mut out = [RefPlane {
        data: &[],
        stride: 0,
        w: 0,
        h: 0,
    }; 3];
    for p in 0..if fp.monochrome != 0 { 1 } else { 3 } {
        let sub = if p != 0 { chroma_ss(fp) as u32 } else { 0 };
        let (w, h) = ((fp.width + sub) >> sub, (fp.height + sub) >> sub);
        let (data, stride) = (r.plane[p], r.stride[p]);
        if stride < w as usize || data.len() < (h as usize - 1) * stride + w as usize {
            fail!(
                ERR_INVALID,
                "reference slot {slot} plane {p}: {} samples at stride {stride} don't hold {w}x{h}",
                data.len()
            );
        }
        out[p] = RefPlane {
            data,
            stride,
            w: w as i32,
            h: h as i32,
        };
    }
    Ok(out)
}

/// A reference's planes for a 10-bit inter frame: slot `slot`'s, checked against the picture size.
fn ref_planes_16<'a>(fp: &FrameParams, refs: Option<&RefSlots16<'a>>, slot: u8) -> Res<[RefPlane16<'a>; 3]> {
    let Some(r) = refs.and_then(|r| r[slot as usize]) else {
        fail!(ERR_INVALID, "inter frame: reference slot {slot} is empty");
    };
    let mut out = [RefPlane16 {
        data: &[],
        stride: 0,
        w: 0,
        h: 0,
    }; 3];
    for p in 0..if fp.monochrome != 0 { 1 } else { 3 } {
        let sub = if p != 0 { chroma_ss(fp) as u32 } else { 0 };
        let (w, h) = ((fp.width + sub) >> sub, (fp.height + sub) >> sub);
        let (data, stride) = (r.plane[p], r.stride[p]);
        if stride < w as usize || data.len() < (h as usize - 1) * stride + w as usize {
            fail!(
                ERR_INVALID,
                "reference slot {slot} plane {p}: {} samples at stride {stride} don't hold {w}x{h}",
                data.len()
            );
        }
        out[p] = RefPlane16 {
            data,
            stride,
            w: w as i32,
            h: h as i32,
        };
    }
    Ok(out)
}

/// The tx-block and coefficient ranges of each tile, if they are ordered and disjoint (always so
/// for a layout from [`super::layout`]): then the tiles can own their parts of the record's arrays
/// and run in parallel, exactly as they run one after the other. Per tile: (txb start, txb end,
/// coefficient start, coefficient end).
fn tile_ranges(
    block_txb: &[u32],
    tile_first: &[u32],
    txb: &[Txb],
    n_coeffs: usize,
    coded: impl Fn(usize) -> bool,
    out: &mut Vec<(usize, usize, usize, usize)>,
) -> bool {
    out.clear();
    // every block's tx blocks inside its tile's
    if block_txb.windows(2).any(|w| w[1] < w[0]) || *block_txb.last().unwrap() as usize > txb.len() {
        return false;
    }
    let mut prev_c = 0usize;
    for i in 0..tile_first.len() - 1 {
        let (t0, t1) = (
            block_txb[tile_first[i] as usize] as usize,
            block_txb[tile_first[i + 1] as usize] as usize,
        );
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        if coded(i) {
            for t in &txb[t0..t1] {
                if (t.tx_size as i32) < TX_SIZES_ALL {
                    let o = t.coeff_off as usize;
                    lo = lo.min(o);
                    hi = hi.max(o + tx_coeffs(t.tx_size as i32));
                }
            }
        }
        if lo == usize::MAX {
            (lo, hi) = (prev_c, prev_c);
        }
        if lo < prev_c || hi > n_coeffs {
            return false;
        }
        prev_c = hi;
        out.push((t0, t1, lo, hi));
    }
    true
}

impl Writer {
    pub fn new() -> Writer {
        Self::with_threads(0)
    }

    /// A writer coding tiles on at most `threads` threads (0: the available parallelism for
    /// fine-grained split work, P-cores for coarse tile-level passes).
    pub fn with_threads(threads: usize) -> Writer {
        let (threads, tile_threads) = if threads == 0 {
            let total = std::thread::available_parallelism().map_or(1, |n| n.get());
            (total, crate::pool::performance_parallelism().min(total))
        } else {
            (threads, threads)
        };
        Writer {
            workers: Vec::new(),
            tiles: Vec::new(),
            payloads: Vec::new(),
            syms: Vec::new(),
            ordmap: Default::default(),
            tile_first: Vec::new(),
            ranges: Vec::new(),
            frame: FrameBufs::default(),
            cdef_out: Default::default(),
            cdef_out16: Default::default(),
            saved: Mutex::new((false, Box::new(FrameCdfs::new(0)))),
            tile_order: Vec::new(),
            plans: Vec::new(),
            plan_outs: Vec::new(),
            group_unit: 0,
            ready: Ready::default(),
            block_bits: Vec::new(),
            seq: BitWriter::default(),
            fh: BitWriter::default(),
            threads,
            tile_threads,
        }
    }

    /// Split pictures' groups of `unit` x `unit` 4x4s (a power of two; 0: the default), for the
    /// tests.
    #[cfg(test)]
    pub(crate) fn set_group_unit(&mut self, unit: i32) {
        self.group_unit = unit;
    }

    /// Block `k`'s bits in the last encode with [`ENC_BLOCK_BITS`].
    pub fn block_bits(&self, k: usize) -> f32 {
        f32::from_bits(self.block_bits[k].load(Ordering::Relaxed))
    }

    /// The tile payloads of the last successful encode (raster order; a skipped tile's as given).
    pub fn tile_payloads(&self) -> &[Vec<u8>] {
        &self.payloads
    }

    /// The packed symbol streams (symstream) of the last encode with [`Extras::record_syms`] (raster
    /// order; empty for skipped tiles).
    pub fn tile_syms(&self) -> &[Vec<u32>] {
        &self.syms
    }

    /// av1g_encode: the record must have a valid layout ([`super::layout`]). On success the record's
    /// txb eob and chroma tx_type are written (the luma tx_type of all-zero tx blocks becomes
    /// DCT_DCT, as the spec has it); with [`ENC_FIX_RANGE`] offending coefficients are halved in
    /// place. `out` is overwritten (cleared on error).
    pub fn encode(&mut self, rec: RecordMut, opts: &EncodeOpts, out: &mut Output) -> Result<(), Error> {
        self.encode_with_hook::<NoHook>(rec, opts, None, &Extras::default(), out)
    }

    /// av1g_encode_ex: [`Writer::encode`] with the reference pictures (inter frames).
    pub fn encode_ex(
        &mut self,
        rec: RecordMut,
        opts: &EncodeOpts,
        refs: &RefSlots,
        out: &mut Output,
    ) -> Result<(), Error> {
        let extras = Extras {
            refs: Some(refs),
            ..Extras::default()
        };
        self.encode_with_hook::<NoHook>(rec, opts, None, &extras, out)
    }

    /// 10-bit [`Writer::encode_ex`]: inter frames with 10-bit reference slots.
    pub fn encode_ex_16(
        &mut self,
        rec: RecordMut,
        opts: &EncodeOpts,
        refs16: &RefSlots16,
        out: &mut Output,
    ) -> Result<(), Error> {
        let extras = Extras {
            refs16: Some(refs16),
            ..Extras::default()
        };
        self.encode_with_hook::<NoHook>(rec, opts, None, &extras, out)
    }

    /// av1g::encode_with_hook: [`Writer::encode`] with the closed-loop hook, tile skips and the
    /// per-tile symbol streams.
    pub fn encode_with_hook<H: TxbHook>(
        &mut self,
        rec: RecordMut,
        opts: &EncodeOpts,
        hook: Option<&H>,
        extras: &Extras,
        out: &mut Output,
    ) -> Result<(), Error> {
        self.encode_into(rec, opts, hook, extras, None, out)
    }

    /// [`Writer::encode_with_hook`] with [`ENC_PREFILTER_RECON`]'s reconstruction written into
    /// the caller's planes (`recon_into`: each at least MiCols * 4 x MiRows * 4 samples, 4:2:0 chroma
    /// half each way, rows that wide), not `out.recon`, which stays empty (`recon_w` and `recon_h` are
    /// set). The samples outside the decoded area are left as they were.
    pub fn encode_into<H: TxbHook>(
        &mut self,
        mut rec: RecordMut,
        opts: &EncodeOpts,
        hook: Option<&H>,
        extras: &Extras,
        recon_into: Option<[&mut [u8]; 3]>,
        out: &mut Output,
    ) -> Result<(), Error> {
        out.clear();
        let r = self.run(&mut rec, opts, hook, extras, recon_into, None, out);
        r.map_err(|e| {
            out.clear();
            *e
        })
    }

    /// 10-bit [`Writer::encode_into`]: writes [`ENC_PREFILTER_RECON`] into caller's 16-bit planes.
    pub fn encode_into_16<H: TxbHook>(
        &mut self,
        mut rec: RecordMut,
        opts: &EncodeOpts,
        hook: Option<&H>,
        extras: &Extras,
        recon_into16: Option<[&mut [u16]; 3]>,
        out: &mut Output,
    ) -> Result<(), Error> {
        out.clear();
        let r = self.run(&mut rec, opts, hook, extras, None, recon_into16, out);
        r.map_err(|e| {
            out.clear();
            *e
        })
    }

    fn run<H: TxbHook>(
        &mut self,
        rec: &mut RecordMut,
        opts: &EncodeOpts,
        hook: Option<&H>,
        extras: &Extras,
        recon_into: Option<[&mut [u8]; 3]>,
        recon_into16: Option<[&mut [u16]; 3]>,
        out: &mut Output,
    ) -> Res<()> {
        let fp = rec.fp;
        check_frame(&fp)?;
        let do_recon = opts.flags & ENC_SKIP_RECON == 0;
        let fix_range = opts.flags & ENC_FIX_RANGE != 0;
        let n_blocks = rec.blocks.len();
        if rec.block_txb.len() < n_blocks + 1 {
            fail!(ERR_INVALID, "record arrays missing");
        }
        if rec.block_txb[n_blocks] as usize != rec.txb.len() {
            fail!(ERR_INVALID, "layout stale (call av1g_layout)");
        }
        if !rec.inter.is_empty() && rec.inter.len() != n_blocks {
            fail!(ERR_INVALID, "{} inter entries for {n_blocks} blocks", rec.inter.len());
        }
        if !rec.palette.is_empty() && rec.palette.len() != n_blocks {
            fail!(
                ERR_INVALID,
                "{} palette entries for {n_blocks} blocks",
                rec.palette.len()
            );
        }
        let inter = fp.frame_type == FRAME_INTER;
        let intrabc = fp.allow_intrabc != 0;
        if (inter || intrabc) && extras.record_syms {
            fail!(
                ERR_INVALID,
                "symbol streams are for intra frames without intra block copy only"
            );
        }
        if extras.record_syms && rec.palette.iter().any(|p| p.size_y != 0 || p.size_uv != 0) {
            fail!(
                ERR_INVALID,
                "symbol streams have no palette syntax (the GPU entropy coder's)"
            );
        }
        let sb128 = fp.sb128 != 0;
        if sb128 && extras.record_syms {
            fail!(
                ERR_INVALID,
                "symbol streams are for 64x64 superblocks only (the GPU entropy coder's)"
            );
        }
        let seq_header = opts.flags & ENC_NO_SEQ_HEADER == 0;
        if !seq_header && (fp.video == 0 || opts.flags & ENC_AVIF != 0) {
            fail!(
                ERR_INVALID,
                "ENC_NO_SEQ_HEADER is for frames of a video stream (not still pictures or AVIF)"
            );
        }
        let bd = bit_depth(&fp);
        if bd == 10 && extras.record_syms {
            fail!(ERR_INVALID, "symbol streams are for 8-bit only (the GPU entropy coder's)");
        }
        let (refs, refs_golden, refs16, refs_golden16) = if inter && do_recon {
            if bd == 10 {
                let r = Some(ref_planes_16(&fp, extras.refs16, fp.ref_slot)?);
                let g = if fp.golden_slot != 0 {
                    Some(ref_planes_16(&fp, extras.refs16, fp.golden_slot - 1)?)
                } else {
                    r
                };
                (None, None, r, g)
            } else {
                let r = Some(ref_planes(&fp, extras.refs, fp.ref_slot)?);
                let g = if fp.golden_slot != 0 {
                    Some(ref_planes(&fp, extras.refs, fp.golden_slot - 1)?)
                } else {
                    r
                };
                (r, g, None, None)
            }
        } else {
            (None, None, None, None)
        };
        let (w, h) = (fp.width, fp.height);
        let mono = fp.monochrome != 0;
        let ss = chroma_ss(&fp);
        if ss == 0 && extras.record_syms {
            fail!(
                ERR_INVALID,
                "symbol streams are for 4:2:0 only (the GPU entropy coder's)"
            );
        }
        let (mi_cols, mi_rows) = (mi_cols(w as i32), mi_rows(h as i32));
        let (sb_cols, sb_rows) = ((mi_cols + 15) >> 4, (mi_rows + 15) >> 4);
        let mut tiles = TileInfo::default();
        if !compute_tiles(
            w,
            h,
            fp.tile_cols_log2 as i32,
            fp.tile_rows_log2 as i32,
            sb128,
            &mut tiles,
        ) {
            fail!(
                ERR_INVALID,
                "illegal tiling {}/{} for {w}x{h}",
                fp.tile_cols_log2,
                fp.tile_rows_log2
            );
        }
        let nplanes = if mono { 1 } else { 3 };
        // (txb_edges models 64x64 superblocks: the GPU's)
        let check_edges = opts.flags & ENC_CHECK_EDGES != 0 && !sb128;
        if check_edges {
            for p in 0..nplanes {
                let sub = if p != 0 { ss } else { 0 };
                let (stride, rows) = (((sb_cols * 16) >> sub) as usize, ((sb_rows * 16) >> sub) as usize);
                self.ordmap[p].clear();
                self.ordmap[p].resize(stride * rows, u32::MAX);
            }
            for (i, x) in rec.txb.iter().enumerate() {
                if x.plane as usize >= nplanes || x.tx_size as i32 >= TX_SIZES_ALL {
                    continue;
                }
                let sub = if x.plane != 0 { ss } else { 0 };
                let (stride, rows) = (((sb_cols * 16) >> sub) as usize, ((sb_rows * 16) >> sub) as usize);
                let (w4, h4) = (
                    tx_w(x.tx_size as i32) as usize >> 2,
                    tx_h(x.tx_size as i32) as usize >> 2,
                );
                let m = &mut self.ordmap[x.plane as usize];
                for yy in 0..h4 {
                    let y = x.y4 as usize + yy;
                    if y >= rows {
                        break;
                    }
                    for xx in 0..w4 {
                        let xp = x.x4 as usize + xx;
                        if xp >= stride {
                            break;
                        }
                        m[y * stride + xp] = i as u32;
                    }
                }
            }
        }
        let qm_level = [
            fp.qm_y as i32,
            fp.qm_u as i32,
            if !mono && fp.using_qmatrix != 0 {
                fp.qm_v
            } else {
                fp.qm_u
            } as i32,
        ];

        // ---- tiles ----
        // Every tile's blocks: all blocks whose position is inside it, contiguous in tile order.
        let ntiles = (tiles.rows * tiles.cols) as usize;
        self.tile_first.clear();
        let mut cursor = 0usize;
        for tr in 0..tiles.rows as usize {
            for tc in 0..tiles.cols as usize {
                self.tile_first.push(cursor as u32);
                let (r0, r1) = (tiles.mi_row_starts[tr], tiles.mi_row_starts[tr + 1]);
                let (c0, c1) = (tiles.mi_col_starts[tc], tiles.mi_col_starts[tc + 1]);
                while cursor < n_blocks {
                    let b = &rec.blocks[cursor];
                    let (br, bc) = (b.mi_row as u32, b.mi_col as u32);
                    if br < r0 || br >= r1 || bc < c0 || bc >= c1 {
                        break;
                    }
                    cursor += 1;
                }
            }
        }
        self.tile_first.push(cursor as u32);
        if cursor != n_blocks {
            fail!(ERR_INVALID, "block {cursor} is outside the expected tile order");
        }
        let skip = extras.tile_skip;
        if let Some(s) = skip
            && s.len() != ntiles
        {
            fail!(ERR_INVALID, "tile skip list of {} for {ntiles} tiles", s.len());
        }
        let skipped = |i: usize| skip.is_some_and(|s| s[i].skip);
        let ncoded = (0..ntiles).filter(|&i| !skipped(i)).count();
        // the frame's CDFs: its reference's saved ones, or the defaults
        let cdfs_in = if inter && fp.cdf_from_ref != 0 {
            let c = if bd == 10 {
                extras.refs16.and_then(|r| r[fp.ref_slot as usize]).and_then(|r| r.cdfs)
            } else {
                extras.refs.and_then(|r| r[fp.ref_slot as usize]).and_then(|r| r.cdfs)
            };
            match c {
                Some(c) => Some(c),
                None => fail!(
                    ERR_INVALID,
                    "cdf_from_ref: reference slot {} has no saved CDFs",
                    fp.ref_slot
                ),
            }
        } else {
            None
        };
        // In video mode the frame saves the CDFs of its median tile by block count (ties: the lower
        // index), which on screen content is neither an all-skip tile nor the busiest: smaller inter
        // frames than libaom's largest tile, by up to 22 % at 5K (BENCHMARKS). Whether tiles are
        // reused doesn't change it: a reused tile's CDFs aren't known, and none are saved then. A still
        // picture names tile 0.
        let mut context_tile = 0usize;
        if fp.video != 0 {
            let order = &mut self.tile_order;
            order.clear();
            order.extend((0..ntiles).map(|i| (self.tile_first[i + 1] - self.tile_first[i], i)));
            order.sort_unstable();
            context_tile = order[ntiles / 2].1;
        }
        self.saved.get_mut().unwrap().0 = false;
        let f = Frame {
            fp,
            mi_cols,
            mi_rows,
            mono,
            ss,
            bd,
            sb_cols,
            sb_rows,
            tiles,
            qm_level,
            do_recon,
            fix_range,
            check_edges,
            ordmap: &self.ordmap,
            inter,
            intrabc,
            refs,
            refs_golden,
            refs16,
            refs_golden16,
            cdfs_in,
            cdfs_out: (fp.video != 0).then_some(&self.saved),
            context_tile,
            sb128,
            palettes: !rec.palette.is_empty(),
            block_bits: (opts.flags & ENC_BLOCK_BITS != 0).then(|| {
                if self.block_bits.len() < n_blocks {
                    self.block_bits.resize_with(n_blocks, || AtomicU32::new(0));
                }
                &self.block_bits[..n_blocks]
            }),
            elide: None,
        };

        if self.tiles.len() < ntiles {
            self.tiles.resize_with(ntiles, TileBufs::default);
        }
        self.payloads.resize_with(ntiles.max(self.payloads.len()), Vec::new);
        self.payloads.truncate(ntiles);
        self.syms.resize_with(ntiles.max(self.syms.len()), Vec::new);
        self.syms.truncate(if extras.record_syms { ntiles } else { 0 });
        for s in &mut self.syms {
            s.clear();
        }
        let need_planes = do_recon && opts.flags & ENC_NO_RECON == 0;
        for i in 0..ntiles {
            if let Some(s) = skip
                && s[i].skip
            {
                // the caller has this tile
                self.payloads[i].clear();
                if let Some(p) = s[i].payload {
                    self.payloads[i].extend_from_slice(p);
                }
                let cols = tiles.cols as usize;
                self.tiles[i].setup(&f, i / cols, i % cols, need_planes);
                self.tiles[i].zero_planes(nplanes, bd);
            }
        }

        let nworkers = if ntiles > 1 { ncoded.min(self.tile_threads).max(1) } else { 1 };
        if self.workers.len() < nworkers {
            self.workers.resize_with(nworkers, Worker::default);
        }
        for w in &mut self.workers[..nworkers] {
            w.st.setup(mi_cols, mi_rows);
        }
        let ordered = tile_ranges(
            rec.block_txb,
            &self.tile_first,
            rec.txb,
            rec.coeffs.len(),
            |i| !skipped(i),
            &mut self.ranges,
        );
        let parallel = nworkers > 1 && ordered;
        let ranges = parallel.then_some(&self.ranges[..]);
        // With a reconstruction on several threads, the blocks are reconstructed on all of them
        // apart from their coding ([`super::recon`]): plan, reconstruct, code.
        let split = do_recon
            && fix_range
            && H::KEEPS_TX_SETS
            && ordered
            && self.threads > 1
            && opts.flags & ENC_ONE_PASS == 0
            && ncoded > 0;
        let coded = if split {
            // every coded tile planned, its blocks reconstructed, coded, on every thread
            let nthreads = self.threads;
            if self.workers.len() < nthreads {
                self.workers.resize_with(nthreads, Worker::default);
            }
            for w in &mut self.workers[nworkers..nthreads] {
                w.st.setup(mi_cols, mi_rows);
            }
            self.plans.resize_with(ntiles.max(self.plans.len()), TilePlan::default);
            self.plan_outs
                .resize_with(ntiles.max(self.plan_outs.len()), PlanOut::default);
            self.ready.reset(n_blocks + 3 * ntiles);
            let (txb, coeffs) = (rec.txb.as_mut_ptr(), rec.coeffs.as_mut_ptr());
            let mut syms = self.syms.iter_mut();
            let jobs: Vec<Option<TileJob>> = self
                .tiles
                .iter_mut()
                .zip(&mut self.plans)
                .zip(&mut self.plan_outs)
                .zip(&mut self.payloads)
                .zip(&self.ranges)
                .take(ntiles)
                .enumerate()
                .map(|(i, ((((bufs, plan), pout), payload), &(t0, t1, c0, c1)))| {
                    let syms = syms.next();
                    (!skipped(i)).then(|| TileJob {
                        first: self.tile_first[i],
                        end: self.tile_first[i + 1],
                        bufs,
                        plan,
                        payload,
                        syms: syms.map_or(core::ptr::null_mut(), |s| s as *mut _),
                        txb: (t0, t1),
                        coeffs: (c0, c1),
                        pout,
                        left: AtomicU32::new(0),
                        one_pass: AtomicBool::new(false),
                        plan_cpu0: AtomicU64::new(0),
                        out: Mutex::new((0, 0, None)),
                    })
                })
                .collect();
            // GA_CRIT: each split picture's critical path on stderr (diagnostics)
            static CRIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let crit = *CRIT.get_or_init(|| std::env::var_os("GA_CRIT").is_some());
            let prof: Vec<AtomicU64> = if crit {
                (0..6 * (n_blocks + 3 * ntiles)).map(|_| AtomicU64::new(0)).collect()
            } else {
                Vec::new()
            };
            let sp = Split {
                f,
                plan_f: Frame {
                    do_recon: false,
                    cdfs_out: None,
                    ..f
                },
                code_f: Frame { do_recon: false, ..f },
                hook,
                blocks: rec.blocks,
                inter: rec.inter,
                palette: rec.palette,
                palette_map: rec.palette_map,
                block_txb: rec.block_txb,
                txb,
                coeffs,
                jobs: &jobs,
                tile_first: &self.tile_first,
                n_blocks,
                ready: &self.ready,
                left: AtomicUsize::new(ncoded),
                n_fixed: AtomicU64::new(0),
                no_code: opts.flags & ENC_NO_CODE != 0,
                unit: if self.group_unit > 0 {
                    self.group_unit.min(f.sb_size4())
                } else {
                    group_unit(f.sb_size4())
                },
                prof: &prof,
                t0: std::time::Instant::now(),
                cpu: Default::default(),
                live: core::array::from_fn(|_| Default::default()),
                nlive: AtomicUsize::new(0),
                idle_ns: Default::default(),
            };
            for i in 0..ntiles {
                if !skipped(i) {
                    sp.push(sp.task(i, TASK_PLAN));
                }
            }
            crate::pool::each(&mut self.workers[..nthreads], |w| sp.work(w));
            if crit {
                crit_report(&sp, &prof, ntiles, nthreads);
            }
            // the first error in tile order, as sequential coding reports
            let (mut nsym, mut nfixed) = (0, sp.n_fixed.into_inner());
            for j in jobs.into_iter().flatten() {
                let (s, x, e) = j.out.into_inner().unwrap_or_else(|e| e.into_inner());
                if let Some(e) = e {
                    return Err(e);
                }
                nsym += s;
                nfixed += x;
            }
            Some((nsym, nfixed))
        } else {
            None
        };
        let (nsym, nfixed) = match coded {
            Some(c) => c,
            None => code_tiles(
                &mut self.workers[..nworkers],
                &mut self.tiles[..ntiles],
                &mut self.payloads,
                &mut self.syms,
                ranges,
                &self.tile_first,
                rec,
                &f,
                hook,
                &skipped,
                f.do_recon,
            )?,
        };

        let level = (opts.seq_level_idx >= 0).then_some(opts.seq_level_idx);
        let mut tiles_hdr = tiles;
        let context_tile = f.context_tile as u32;
        {
            let g = self.saved.lock().unwrap();
            match (g.0, &mut out.saved_cdfs) {
                (true, Some(b)) => b.clone_from(&g.1),
                (true, o) => *o = Some(g.1.clone()),
                (false, o) => *o = None,
            }
        }
        let (tile_bytes, level) = frame_obus(
            &fp,
            &mut tiles_hdr,
            context_tile,
            level,
            &self.payloads,
            opts.flags & ENC_TD != 0,
            seq_header,
            &mut self.seq,
            &mut self.fh,
            &mut out.obu,
        );
        out.seq_level_idx = level as u32;
        out.tile_cols = tiles.cols;
        out.tile_rows = tiles.rows;
        out.tile_bytes = tile_bytes;
        out.header_bytes = (out.obu.len() as u64 - tile_bytes) as u32;
        out.n_symbols = nsym;
        out.n_fixed_txb = nfixed as u32;
        if opts.flags & ENC_AVIF != 0 {
            // AVIF item data never carries a temporal delimiter
            let skip = if opts.flags & ENC_TD != 0 { 2 } else { 0 };
            match crate::avif::mux_avif(&out.obu[skip..], w, h) {
                Ok(a) => out.avif = a,
                Err(_) => fail!(ERR_INTERNAL, "AVIF mux failed"),
            }
        }
        if need_planes {
            if bd == 10 {
                recon_sample::<u16>(
                    &mut self.tiles,
                    &mut self.frame,
                    &mut self.cdef_out16,
                    &f,
                    ntiles,
                    opts.flags & ENC_PREFILTER_RECON != 0,
                    self.threads,
                    recon_into16,
                    out,
                );
            } else {
                recon_sample::<u8>(
                    &mut self.tiles,
                    &mut self.frame,
                    &mut self.cdef_out,
                    &f,
                    ntiles,
                    opts.flags & ENC_PREFILTER_RECON != 0,
                    self.threads,
                    recon_into,
                    out,
                );
            }
        }
        Ok(())
    }
}

#[allow(clippy::type_complexity)]
trait ReconSample: Sample {
    fn tile_planes(t: &TileBufs) -> &[Vec<Self>; 3];
    fn tile_split(t: &mut TileBufs) -> (&mut [Vec<Self>; 3], &[u8], &[u8], &[Vec<u8>; 2], &[i8]);
    fn frame_split(fb: &mut FrameBufs) -> (&mut [Vec<Self>; 3], &mut Vec<u8>, &mut Vec<u8>, &mut [Vec<u8>; 2], &mut Vec<i8>);
    fn out_recon(out: &mut Output) -> &mut [Vec<Self>; 3];
}

impl ReconSample for u8 {
    fn tile_planes(t: &TileBufs) -> &[Vec<u8>; 3] {
        &t.plane
    }
    fn tile_split(t: &mut TileBufs) -> (&mut [Vec<u8>; 3], &[u8], &[u8], &[Vec<u8>; 2], &[i8]) {
        (&mut t.plane, &t.skip, &t.tx_size, &t.lf_uv, &t.sb_cdef)
    }
    fn frame_split(fb: &mut FrameBufs) -> (&mut [Vec<u8>; 3], &mut Vec<u8>, &mut Vec<u8>, &mut [Vec<u8>; 2], &mut Vec<i8>) {
        (&mut fb.plane, &mut fb.skip, &mut fb.tx, &mut fb.lf_uv, &mut fb.sb_cdef)
    }
    fn out_recon(out: &mut Output) -> &mut [Vec<u8>; 3] {
        &mut out.recon
    }
}

impl ReconSample for u16 {
    fn tile_planes(t: &TileBufs) -> &[Vec<u16>; 3] {
        &t.plane16
    }
    fn tile_split(t: &mut TileBufs) -> (&mut [Vec<u16>; 3], &[u8], &[u8], &[Vec<u8>; 2], &[i8]) {
        (&mut t.plane16, &t.skip, &t.tx_size, &t.lf_uv, &t.sb_cdef)
    }
    fn frame_split(fb: &mut FrameBufs) -> (&mut [Vec<u16>; 3], &mut Vec<u8>, &mut Vec<u8>, &mut [Vec<u8>; 2], &mut Vec<i8>) {
        (&mut fb.plane16, &mut fb.skip, &mut fb.tx, &mut fb.lf_uv, &mut fb.sb_cdef)
    }
    fn out_recon(out: &mut Output) -> &mut [Vec<u16>; 3] {
        &mut out.recon16
    }
}

/// The reconstruction outputs: the padded pre-filter frame, or the post-filtered, cropped one.
#[allow(clippy::too_many_arguments)]
fn recon_sample<P: ReconSample>(
    tiles: &mut [TileBufs],
    frame: &mut FrameBufs,
    cdef_out: &mut [Vec<P>; 3],
    f: &Frame,
    ntiles: usize,
    prefilter: bool,
    threads: usize,
    recon_into: Option<[&mut [P]; 3]>,
    out: &mut Output,
) {
    let fp = &f.fp;
    let nplanes = if f.mono { 1 } else { 3 };
    if prefilter {
        let tiles = &tiles[..ntiles];
        let mut bands: Vec<(usize, usize, &mut [P])> = Vec::new();
        let mut into = recon_into.map(|p| p.into_iter());
        for p in 0..nplanes {
            let sub = f.sub(p) as usize;
            let (w, h) = ((f.mi_cols as usize * 4) >> sub, (f.mi_rows as usize * 4) >> sub);
            out.recon_w[p] = w as u32;
            out.recon_h[p] = h as u32;
        }
        for (p, o) in P::out_recon(out).iter_mut().enumerate().take(nplanes) {
            let sub = f.sub(p) as usize;
            let (w, h) = ((f.mi_cols as usize * 4) >> sub, (f.mi_rows as usize * 4) >> sub);
            let plane: &mut [P] = match into.as_mut().and_then(Iterator::next) {
                Some(d) => &mut d[..w * h],
                None => {
                    o.resize(w * h, P::default());
                    o
                }
            };
            let rows = h.div_ceil(threads.clamp(1, 8)).max(16);
            for (k, band) in plane.chunks_mut(rows * w).enumerate() {
                bands.push((p, k * rows, band));
            }
        }
        let copy = |(p, y0, band): &mut (usize, usize, &mut [P])| {
            let sub = f.sub(*p) as usize;
            let w = (f.mi_cols as usize * 4) >> sub;
            let (b0, b1) = (*y0, *y0 + band.len() / w);
            for t in tiles {
                let (x0, ty0) = ((t.c0 as usize * 4) >> sub, (t.r0 as usize * 4) >> sub);
                let (tw, th) = ((t.mw as usize * 4) >> sub, (t.mh as usize * 4) >> sub);
                let s = t.stride[*p];
                let tp = &P::tile_planes(t)[*p];
                for y in b0.max(ty0)..b1.min(ty0 + th) {
                    band[(y - b0) * w + x0..][..tw].copy_from_slice(&tp[(y - ty0) * s..][..tw]);
                }
            }
        };
        if threads <= 1 || bands.len() <= 1 {
            bands.iter_mut().for_each(copy);
        } else {
            crate::pool::each(&mut bands, copy);
        }
        return;
    }
    let pstride: [usize; 3] = core::array::from_fn(|p| ((f.sb_cols as usize) * 64) >> f.sub(p));
    let pheight: [usize; 3] = core::array::from_fn(|p| ((f.sb_rows as usize) * 64) >> f.sub(p));
    let ss = f.ss as usize;
    let (mc, mr) = (f.mi_cols as usize, f.mi_rows as usize);
    let lf_off = f.inter && fp.lf_inter_off != 0;
    let inner = f.inter && (f.sb128 || f.ss == 0);
    let mut pf_skip = core::mem::take(&mut frame.pf_skip);
    if lf_off || inner {
        pf_skip.clear();
        pf_skip.resize(mr * mc, 0);
        let flags = if lf_off {
            PF_BLK_LF_ZERO | PF_BLK_INTER
        } else {
            PF_BLK_INTER
        };
        for t in &tiles[..ntiles] {
            let (c0, r0, mw, mh) = (t.c0 as usize, t.r0 as usize, t.mw as usize, t.mh as usize);
            for y in 0..mh {
                for (x, d) in pf_skip[(r0 + y) * mc + c0..][..mw].iter_mut().enumerate() {
                    let k = y * mw + x;
                    *d = if t.ref0[k] as i32 == LAST_FRAME || t.ref0[k] == crate::types::GOLDEN {
                        pf_skip_value(t.skip[k] != 0, flags, t.mi_size[k] as i32, f.ss)
                    } else {
                        t.skip[k]
                    };
                }
            }
        }
    }
    let (planes, skip, tx, lf_uv, sb_cdef) = if ntiles == 1 {
        P::tile_split(&mut tiles[0])
    } else {
        let (fb_plane, fb_skip, fb_tx, fb_lf_uv, fb_sb_cdef) = P::frame_split(frame);
        fb_skip.resize(mr * mc, 0);
        fb_tx.resize(mr * mc, 0);
        for m in fb_lf_uv.iter_mut() {
            m.resize((mr >> ss) * (mc >> ss), 0);
        }
        fb_sb_cdef.resize((f.sb_cols * f.sb_rows) as usize, -1);
        for p in 0..nplanes {
            fb_plane[p].resize(pstride[p] * pheight[p], P::default());
        }
        for t in &tiles[..ntiles] {
            let (c0, r0, mw, mh) = (t.c0 as usize, t.r0 as usize, t.mw as usize, t.mh as usize);
            for y in 0..mh {
                fb_skip[(r0 + y) * mc + c0..][..mw].copy_from_slice(&t.skip[y * mw..][..mw]);
                fb_tx[(r0 + y) * mc + c0..][..mw].copy_from_slice(&t.tx_size[y * mw..][..mw]);
            }
            let (cc, cw) = (mc >> ss, mw >> ss);
            for k in 0..2 {
                for y in 0..mh >> ss {
                    fb_lf_uv[k][((r0 >> ss) + y) * cc + (c0 >> ss)..][..cw]
                        .copy_from_slice(&t.lf_uv[k][y * cw..][..cw]);
                }
            }
            let (sc0, sr0, tsc) = (c0 >> 4, r0 >> 4, t.sb_cols as usize);
            for y in 0..t.sb_rows as usize {
                fb_sb_cdef[(sr0 + y) * f.sb_cols as usize + sc0..][..tsc]
                    .copy_from_slice(&t.sb_cdef[y * tsc..][..tsc]);
            }
            let tp = P::tile_planes(t);
            for p in 0..nplanes {
                let sub = f.sub(p) as usize;
                let (x0, y0) = ((c0 * 4) >> sub, (r0 * 4) >> sub);
                let (tw, th) = ((mw * 4) >> sub, (mh * 4) >> sub);
                let s = t.stride[p];
                for y in 0..th {
                    fb_plane[p][(y0 + y) * pstride[p] + x0..][..tw].copy_from_slice(&tp[p][y * s..][..tw]);
                }
            }
        }
        (fb_plane, &fb_skip[..], &fb_tx[..], &*fb_lf_uv, &fb_sb_cdef[..])
    };
    let skip: &[u8] = if lf_off || inner { &pf_skip } else { skip };
    let pf = PfFrame::new(fp);
    let m = PfMaps {
        skip,
        lf_tx: [tx, &lf_uv[0], &lf_uv[1]],
        cdef_idx: sb_cdef,
    };
    {
        let [p0, p1, p2] = &mut *planes;
        let mut pl: [&mut [P]; 3] = [p0, p1, p2];
        deblock_frame_sample(&pf, &m, &mut pl, &pstride);
    }
    let result: &[Vec<P>; 3] = if fp.enable_cdef != 0 && fp.allow_intrabc == 0 {
        for p in 0..nplanes {
            cdef_out[p].resize(planes[p].len(), P::default());
        }
        let [d0, d1, d2] = cdef_out;
        let mut dst: [&mut [P]; 3] = [d0, d1, d2];
        let src: [&[P]; 3] = [&planes[0], &planes[1], &planes[2]];
        cdef_frame_sample(&pf, &m, &src, &pstride, &mut dst, &pstride);
        cdef_out
    } else {
        planes
    };
    for p in 0..nplanes {
        let sub = f.sub(p) as u32;
        let (w, h) = ((fp.width + sub) >> sub, (fp.height + sub) >> sub);
        let o = &mut P::out_recon(out)[p];
        o.resize((w * h) as usize, P::default());
        for y in 0..h as usize {
            o[y * w as usize..][..w as usize].copy_from_slice(&result[p][y * pstride[p]..][..w as usize]);
        }
        out.recon_w[p] = w;
        out.recon_h[p] = h;
    }
    frame.pf_skip = pf_skip;
}

/// av1g_encode with a fresh [`Writer`].
pub fn encode(rec: RecordMut, opts: &EncodeOpts) -> Result<Output, Error> {
    let mut out = Output::default();
    Writer::new().encode(rec, opts, &mut out)?;
    Ok(out)
}

/// av1g_validate: block sequence / partition derivation and field ranges, by coding the symbols
/// without a reconstruction. As av1g_validate, it writes the tx blocks' eob and chroma tx_type.
pub fn validate(rec: RecordMut) -> Result<(), Error> {
    let opts = EncodeOpts {
        flags: ENC_SKIP_RECON | ENC_NO_RECON,
        seq_level_idx: -1,
    };
    Writer::with_threads(1).encode(rec, &opts, &mut Output::default())
}
