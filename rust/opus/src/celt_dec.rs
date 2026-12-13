//! RFC 6716 §4.3 & §4.4 CELT decoder and Packet Loss Concealment (PLC)
//! at 48 kHz mono/stereo, 2.5/5/10/20 ms, zero steady-state allocations (INV-7).

#![forbid(unsafe_code)]

use crate::bands::{BandsScratch, anti_collapse, denormalise_bands_range, quant_all_bands_with_scratch};
use crate::entcode::{BITRES, EntropyCoder, RangeDecoder};
use crate::math::celt_lcg_rand;
use crate::mdct::{MdctScratch, MdctTables, compute_inv_mdcts_with_scratch, mdct_tables};
use crate::packet::{CeltFrameSize, Mode, parse_packet};
use crate::pitch::{
    celt_fir_in_place, celt_iir_in_place, comb_filter_fir, comb_filter_iir, compute_plc_lpc, pitch_downsample,
    pitch_search,
};
use crate::quant_bands::{log2_amp, unquant_coarse_energy, unquant_energy_finalise, unquant_fine_energy};
use crate::rate::{AllocationOutput, compute_allocation, init_caps};
use crate::tables::{
    CELT_SIG_SCALE, COMBFILTER_MINPERIOD, DECODE_BUFFER_SIZE, EBANDS, LPC_ORDER, MAX_PERIOD, NB_EBANDS, OVERLAP,
    PREEMPH_COEF, SHORT_MDCT_SIZE, SPREAD_ICDF, SPREAD_NORMAL, TAPSET_ICDF, TF_SELECT_TABLE, TRIM_ICDF, WINDOW120,
};
use crate::vq::renormalise_vector;
use crate::{Error, Result};

const DECODE_STORAGE_SIZE: usize = 8192;

/// Reusable 48 kHz RFC 6716 CELT decoder with built-in PLC and zero per-frame allocations.
pub struct CeltDecoder {
    channels: usize,
    stream_channels: usize,
    start: usize,
    end: usize,

    rng: u32,
    range_final: u32,
    last_pitch_index: usize,
    loss_count: usize,
    last_frame_size: usize,
    has_decoded: bool,

    postfilter_period: usize,
    postfilter_period_old: usize,
    postfilter_gain: f32,
    postfilter_gain_old: f32,
    postfilter_tapset: usize,
    postfilter_tapset_old: usize,

    preemph_mem_d: [f32; 2],
    /// Sliding decode history (`decode_mem[c][decode_pos - DECODE_BUFFER_SIZE .. decode_pos]` is current history).
    decode_mem: [[f32; DECODE_STORAGE_SIZE]; 2],
    decode_pos: usize,
    overlap_mem: [[f32; OVERLAP]; 2],
    lpc: [[f32; LPC_ORDER]; 2],

    old_band_e: [f32; 2 * NB_EBANDS],
    old_log_e: [f32; 2 * NB_EBANDS],
    old_log_e2: [f32; 2 * NB_EBANDS],
    background_log_e: [f32; 2 * NB_EBANDS],

    // Cached static tables & reusable per-frame scratch (zero heap churn or stack zeroing, INV-7).
    mdct_tables: &'static MdctTables,
    mdct_scratch: MdctScratch,
    bands_scratch: BandsScratch,
    freq: [f32; 2 * 960],
    x_norm: [f32; 2 * 960],
    band_e: [f32; 2 * NB_EBANDS],
}

impl CeltDecoder {
    /// Creates a new 48 kHz CELT decoder (`channels` must be `1` or `2`).
    pub fn new(channels: usize) -> Result<Self> {
        if channels != 1 && channels != 2 {
            return Err(Error::InvalidArgument);
        }
        let mut dec = Self {
            channels,
            stream_channels: channels,
            start: 0,
            end: NB_EBANDS,
            rng: 0,
            range_final: 0,
            last_pitch_index: 0,
            loss_count: 0,
            last_frame_size: 120,
            has_decoded: false,
            postfilter_period: 0,
            postfilter_period_old: 0,
            postfilter_gain: 0.0,
            postfilter_gain_old: 0.0,
            postfilter_tapset: 0,
            postfilter_tapset_old: 0,
            preemph_mem_d: [0.0; 2],
            decode_mem: [[0.0; DECODE_STORAGE_SIZE]; 2],
            decode_pos: DECODE_BUFFER_SIZE,
            overlap_mem: [[0.0; OVERLAP]; 2],
            lpc: [[0.0; LPC_ORDER]; 2],
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
            background_log_e: [0.0; 2 * NB_EBANDS],
            mdct_tables: mdct_tables(),
            mdct_scratch: MdctScratch::default(),
            bands_scratch: BandsScratch::default(),
            freq: [0.0; 2 * 960],
            x_norm: [0.0; 2 * 960],
            band_e: [0.0; 2 * NB_EBANDS],
        };
        dec.reset();
        Ok(dec)
    }

    /// Resets all decoder history to initial state (`OPUS_RESET_STATE`).
    pub fn reset(&mut self) {
        self.rng = 0;
        self.range_final = 0;
        self.last_pitch_index = 0;
        self.loss_count = 0;
        self.last_frame_size = 120;
        self.has_decoded = false;
        self.postfilter_period = 0;
        self.postfilter_period_old = 0;
        self.postfilter_gain = 0.0;
        self.postfilter_gain_old = 0.0;
        self.postfilter_tapset = 0;
        self.postfilter_tapset_old = 0;
        self.preemph_mem_d = [0.0; 2];
        for mem in &mut self.decode_mem {
            mem[..DECODE_BUFFER_SIZE].fill(0.0);
        }
        self.decode_pos = DECODE_BUFFER_SIZE;
        self.overlap_mem = [[0.0; OVERLAP]; 2];
        self.lpc = [[0.0; LPC_ORDER]; 2];
        self.old_band_e = [0.0; 2 * NB_EBANDS];
        self.old_log_e = [-28.0; 2 * NB_EBANDS];
        self.old_log_e2 = [-28.0; 2 * NB_EBANDS];
        self.background_log_e = [0.0; 2 * NB_EBANDS];
    }

    /// Compacts `decode_mem` back to `[0..DECODE_BUFFER_SIZE]` so rare PLC code sees canonical layout.
    #[inline]
    fn compact_decode_mem_to_origin(&mut self) {
        if self.decode_pos != DECODE_BUFFER_SIZE {
            let src = self.decode_pos - DECODE_BUFFER_SIZE;
            for mem in self.decode_mem.iter_mut().take(self.channels) {
                mem.copy_within(src..self.decode_pos, 0);
            }
            self.decode_pos = DECODE_BUFFER_SIZE;
        }
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Final range coder state after the most recent packet (`OPUS_GET_FINAL_RANGE`).
    #[inline]
    pub fn final_range(&self) -> u32 {
        self.range_final
    }

    /// Last decoded postfilter pitch period (`OPUS_GET_PITCH`).
    #[inline]
    pub fn pitch(&self) -> usize {
        self.postfilter_period
    }

    #[inline]
    pub(crate) fn set_start_band(&mut self, start: usize) {
        self.start = start.min(NB_EBANDS);
    }

    #[inline]
    pub(crate) fn set_end_band(&mut self, end: usize) {
        self.end = end.min(NB_EBANDS);
    }

    #[inline]
    pub(crate) fn set_stream_channels(&mut self, stream_channels: usize) {
        self.stream_channels = stream_channels.clamp(1, 2);
    }

    /// Decodes a complete RFC 6716 CELT-only Opus packet (or conceals a lost packet when `packet` is `None`)
    /// into interleaved 48 kHz `f32` PCM (`pcm.len() >= frame_samples * channels`).
    ///
    /// Returns the number of decoded samples per channel.
    pub fn decode_packet(&mut self, packet: Option<&[u8]>, pcm: &mut [f32], frame_samples: usize) -> Result<usize> {
        let Some(bytes) = packet else {
            return self.conceal_samples(pcm, frame_samples);
        };
        if bytes.is_empty() {
            return self.conceal_samples(pcm, frame_samples);
        }

        let parsed = parse_packet(bytes)?;
        if parsed.toc.mode != Mode::CeltOnly {
            return Err(Error::UnsupportedMode);
        }
        let frame_size =
            CeltFrameSize::from_samples_48k(parsed.toc.samples_per_frame_48k).ok_or(Error::InvalidPacket)?;
        let total_samples = parsed.total_samples_48k();
        if total_samples > frame_samples || pcm.len() < total_samples * self.channels {
            return Err(Error::BufferTooSmall);
        }

        self.start = 0;
        self.end = parsed.toc.bandwidth.celt_end_band();
        self.stream_channels = parsed.toc.channels();
        self.last_frame_size = frame_size.samples_48k();

        let mut offset = 0usize;
        let mut packet_range = 0u32;
        for &frame in parsed.frame_slices() {
            let n = frame_size.samples_48k();
            let out_slice = &mut pcm[offset * self.channels..(offset + n) * self.channels];
            if frame.len() <= 1 {
                self.decode_lost_frame(out_slice, frame_size)?;
            } else {
                self.decode_celt_frame(frame, frame_size, out_slice)?;
                packet_range ^= self.range_final;
            }
            self.has_decoded = true;
            offset += n;
        }
        self.range_final = packet_range;
        Ok(offset)
    }

    /// Conceals `frame_samples` (must be a multiple of 120 samples = 2.5 ms, up to 5760 = 120 ms).
    fn conceal_samples(&mut self, pcm: &mut [f32], frame_samples: usize) -> Result<usize> {
        if frame_samples < 120 || !frame_samples.is_multiple_of(120) || frame_samples > 5760 {
            return Err(Error::InvalidArgument);
        }
        if pcm.len() < frame_samples * self.channels {
            return Err(Error::BufferTooSmall);
        }
        if !self.has_decoded {
            pcm[..frame_samples * self.channels].fill(0.0);
            self.range_final = 0;
            return Ok(frame_samples);
        }
        let mut remaining = frame_samples;
        let mut offset = 0usize;
        while remaining > 0 {
            let chunk = if remaining >= 960 {
                CeltFrameSize::Ms20
            } else if remaining >= 480 {
                CeltFrameSize::Ms10
            } else if remaining >= 240 {
                CeltFrameSize::Ms5
            } else {
                CeltFrameSize::Ms2_5
            };
            let n = chunk.samples_48k();
            let out_slice = &mut pcm[offset * self.channels..(offset + n) * self.channels];
            self.decode_lost_frame(out_slice, chunk)?;
            offset += n;
            remaining -= n;
        }
        self.range_final = 0;
        Ok(frame_samples)
    }

    /// Decodes a single raw CELT frame (`celt_decode_with_ec`, RFC 6716 §4.3).
    pub fn decode_celt_frame(&mut self, data: &[u8], frame_size: CeltFrameSize, pcm: &mut [f32]) -> Result<usize> {
        self.decode_celt_frame_with_ec(Some(data), data.len(), frame_size, pcm, None)
    }

    /// Decodes a single CELT frame, optionally sharing an active `RangeDecoder` (used by Hybrid mode).
    pub(crate) fn decode_celt_frame_with_ec<'a>(
        &mut self,
        data: Option<&'a [u8]>,
        len: usize,
        frame_size: CeltFrameSize,
        pcm: &mut [f32],
        external_dec: Option<&mut RangeDecoder<'a>>,
    ) -> Result<usize> {
        let lm = frame_size.lm();
        let m = 1usize << lm;
        let n = SHORT_MDCT_SIZE << lm;
        let cc = self.channels;
        let c_stream = self.stream_channels;
        if len > 1275 || pcm.len() < n * cc {
            return Err(Error::InvalidArgument);
        }
        let Some(bytes) = data else {
            self.range_final = 0;
            return self.decode_lost_frame(pcm, frame_size);
        };
        if len <= 1 || bytes.len() < len {
            self.range_final = 0;
            return self.decode_lost_frame(pcm, frame_size);
        }

        let eff_end = self.end.min(NB_EBANDS);
        for c in 0..c_stream {
            let base = c * n;
            self.x_norm[base..base + m * EBANDS[self.start]].fill(0.0);
            self.x_norm[base + m * EBANDS[eff_end]..base + n].fill(0.0);
        }

        let mut local_dec;
        let dec: &mut RangeDecoder<'_> = match external_dec {
            Some(rd) => rd,
            None => {
                local_dec = RangeDecoder::new(&bytes[..len]);
                &mut local_dec
            }
        };

        if c_stream == 1 {
            for i in 0..NB_EBANDS {
                self.old_band_e[i] = self.old_band_e[i].max(self.old_band_e[NB_EBANDS + i]);
            }
        }

        let mut total_bits = (len * 8) as i32;
        let mut tell = dec.tell();

        let silence = if tell >= total_bits {
            true
        } else if tell == 1 {
            dec.dec_bit_logp(15) != 0
        } else {
            false
        };
        if silence {
            tell = total_bits;
            let cur_tell = dec.tell();
            dec.set_nbits_total(dec.nbits_total() + (tell - cur_tell));
        }

        let mut postfilter_gain = 0.0f32;
        let mut postfilter_pitch = 0usize;
        let mut postfilter_tapset = 0usize;
        if self.start == 0 && tell + 16 <= total_bits {
            if dec.dec_bit_logp(1) != 0 {
                let octave = dec.dec_uint(6);
                postfilter_pitch = ((16u32 << octave) + dec.dec_bits(4 + octave) - 1) as usize;
                let qg = dec.dec_bits(3);
                if dec.tell() + 2 <= total_bits {
                    postfilter_tapset = dec.dec_icdf(&TAPSET_ICDF, 2);
                }
                postfilter_gain = 0.09375 * ((qg + 1) as f32);
            }
            tell = dec.tell();
        }

        let is_transient = if lm > 0 && tell + 3 <= total_bits {
            let t = dec.dec_bit_logp(3) != 0;
            tell = dec.tell();
            t
        } else {
            false
        };
        let short_blocks = if is_transient { m } else { 0 };

        let intra_ener = if tell + 3 <= total_bits {
            dec.dec_bit_logp(3) != 0
        } else {
            false
        };
        unquant_coarse_energy(
            self.start,
            self.end,
            &mut self.old_band_e,
            intra_ener,
            dec,
            c_stream,
            lm,
        );

        let mut tf_res = [0i32; NB_EBANDS];
        tf_decode(self.start, self.end, is_transient, &mut tf_res, lm, dec);

        tell = dec.tell();
        let spread_decision = if tell + 4 <= total_bits {
            dec.dec_icdf(&SPREAD_ICDF, 5)
        } else {
            SPREAD_NORMAL
        };

        let mut cap = [0i32; NB_EBANDS];
        let mut offsets = [0i32; NB_EBANDS];
        init_caps(&mut cap, lm, c_stream);

        let mut dynalloc_logp = 6u32;
        total_bits <<= BITRES;
        let mut tell_frac = dec.tell_frac();
        for i in self.start..self.end {
            let width = ((c_stream * (EBANDS[i + 1] - EBANDS[i])) << lm) as i32;
            let quanta = (width << BITRES).min((6 << BITRES).max(width));
            let mut loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            while tell_frac + ((loop_logp as i32) << BITRES) < total_bits && boost < cap[i] {
                let flag = dec.dec_bit_logp(loop_logp);
                tell_frac = dec.tell_frac();
                if flag == 0 {
                    break;
                }
                boost += quanta;
                total_bits -= quanta;
                loop_logp = 1;
            }
            offsets[i] = boost;
            if boost > 0 {
                dynalloc_logp = (dynalloc_logp - 1).max(2);
            }
        }

        let alloc_trim = if tell_frac + (6 << BITRES) <= total_bits {
            dec.dec_icdf(&TRIM_ICDF, 7) as i32
        } else {
            5
        };

        let mut bits = ((len as i32 * 8) << BITRES) - dec.tell_frac() - 1;
        let anti_collapse_rsv = if is_transient && lm >= 2 && bits >= (((lm + 2) as i32) << BITRES) {
            1 << BITRES
        } else {
            0
        };
        bits -= anti_collapse_rsv;

        let mut intensity = 0usize;
        let mut dual_stereo = 0i32;
        let mut balance = 0i32;
        let mut pulses = [0i32; NB_EBANDS];
        let mut fine_quant = [0i32; NB_EBANDS];
        let mut fine_priority = [0i32; NB_EBANDS];

        let coded_bands = {
            let mut ec = EntropyCoder::Decode(dec);
            compute_allocation(
                self.start,
                self.end,
                &offsets,
                &cap,
                alloc_trim,
                bits,
                c_stream,
                lm,
                &mut ec,
                0,
                AllocationOutput {
                    intensity: &mut intensity,
                    dual_stereo: &mut dual_stereo,
                    balance: &mut balance,
                    pulses: &mut pulses,
                    ebits: &mut fine_quant,
                    fine_priority: &mut fine_priority,
                },
            )
        };

        unquant_fine_energy(self.start, self.end, &mut self.old_band_e, &fine_quant, dec, c_stream);

        let mut collapse_masks = [0u8; 2 * NB_EBANDS];
        {
            let (x0, x1) = self.x_norm.split_at_mut(n);
            let y_opt = if c_stream == 2 { Some(&mut x1[..n]) } else { None };
            let mut ec = EntropyCoder::Decode(dec);
            quant_all_bands_with_scratch(
                self.start,
                self.end,
                &mut x0[..n],
                y_opt,
                &mut collapse_masks[..c_stream * NB_EBANDS],
                None,
                &pulses,
                short_blocks,
                spread_decision,
                dual_stereo != 0,
                intensity,
                &tf_res,
                (len as i32) * (8 << BITRES) - anti_collapse_rsv,
                balance,
                &mut ec,
                lm,
                coded_bands,
                &mut self.rng,
                true,
                cc == 1 && c_stream == 2,
                &mut self.bands_scratch,
            );
        }

        let anti_collapse_on = if anti_collapse_rsv > 0 {
            dec.dec_bits(1) != 0
        } else {
            false
        };

        unquant_energy_finalise(
            self.start,
            self.end,
            &mut self.old_band_e,
            &fine_quant,
            &fine_priority,
            (len as i32) * 8 - dec.tell(),
            dec,
            c_stream,
        );

        if anti_collapse_on {
            anti_collapse(
                &mut self.x_norm,
                &collapse_masks[..c_stream * NB_EBANDS],
                lm,
                c_stream,
                n,
                self.start,
                self.end,
                &self.old_band_e,
                &self.old_log_e,
                &self.old_log_e2,
                &pulses,
                self.rng,
            );
        }

        log2_amp(self.start, self.end, &mut self.band_e, &self.old_band_e, c_stream);

        if silence {
            for i in 0..c_stream * NB_EBANDS {
                self.band_e[i] = 0.0;
                self.old_band_e[i] = -28.0;
            }
        }

        denormalise_bands_range(
            &self.x_norm,
            &mut self.freq,
            &self.band_e,
            self.start,
            eff_end,
            c_stream,
            m,
        );

        // Advance sliding decode history cursor; compact only once per ~13 frames instead of every frame.
        if self.decode_pos + n > DECODE_STORAGE_SIZE {
            let keep = DECODE_BUFFER_SIZE - n;
            let src = self.decode_pos - keep;
            for mem in self.decode_mem.iter_mut().take(cc) {
                mem.copy_within(src..self.decode_pos, 0);
            }
            self.decode_pos = keep;
        }
        let syn_start = self.decode_pos;
        self.decode_pos += n;

        if cc == 2 && c_stream == 1 {
            let (f0, f1) = self.freq.split_at_mut(n);
            f1[..n].copy_from_slice(&f0[..n]);
        } else if cc == 1 && c_stream == 2 {
            for i in 0..n {
                self.freq[i] = 0.5 * (self.freq[i] + self.freq[n + i]);
            }
        }

        // Inverse MDCT into `decode_mem[c][syn_start .. syn_start + n]`.
        {
            let (d0, d1) = self.decode_mem.split_at_mut(1);
            if cc == 1 {
                let mut outs: [&mut [f32]; 1] = [&mut d0[0][syn_start..syn_start + n]];
                compute_inv_mdcts_with_scratch(
                    short_blocks,
                    &self.freq,
                    &mut outs,
                    &mut self.overlap_mem,
                    1,
                    lm,
                    self.mdct_tables,
                    &mut self.mdct_scratch,
                );
            } else {
                let mut outs: [&mut [f32]; 2] = [
                    &mut d0[0][syn_start..syn_start + n],
                    &mut d1[0][syn_start..syn_start + n],
                ];
                compute_inv_mdcts_with_scratch(
                    short_blocks,
                    &self.freq,
                    &mut outs,
                    &mut self.overlap_mem,
                    2,
                    lm,
                    self.mdct_tables,
                    &mut self.mdct_scratch,
                );
            }
        }

        // Pitch post-filter (IIR comb filter).
        self.postfilter_period = self.postfilter_period.max(COMBFILTER_MINPERIOD);
        self.postfilter_period_old = self.postfilter_period_old.max(COMBFILTER_MINPERIOD);
        let pf_pitch_clamped = postfilter_pitch.max(COMBFILTER_MINPERIOD);
        for c in 0..cc {
            comb_filter_iir(
                &mut self.decode_mem[c],
                syn_start,
                self.postfilter_period_old,
                self.postfilter_period,
                SHORT_MDCT_SIZE,
                self.postfilter_gain_old,
                self.postfilter_gain,
                self.postfilter_tapset_old,
                self.postfilter_tapset,
                OVERLAP,
            );
            if lm != 0 {
                comb_filter_iir(
                    &mut self.decode_mem[c],
                    syn_start + SHORT_MDCT_SIZE,
                    self.postfilter_period,
                    pf_pitch_clamped,
                    n - SHORT_MDCT_SIZE,
                    self.postfilter_gain,
                    postfilter_gain,
                    self.postfilter_tapset,
                    postfilter_tapset,
                    OVERLAP,
                );
            }
        }
        self.postfilter_period_old = self.postfilter_period;
        self.postfilter_gain_old = self.postfilter_gain;
        self.postfilter_tapset_old = self.postfilter_tapset;
        self.postfilter_period = postfilter_pitch;
        self.postfilter_gain = postfilter_gain;
        self.postfilter_tapset = postfilter_tapset;
        if lm != 0 {
            self.postfilter_period_old = self.postfilter_period;
            self.postfilter_gain_old = self.postfilter_gain;
            self.postfilter_tapset_old = self.postfilter_tapset;
        }

        if c_stream == 1 {
            let (e0, e1) = self.old_band_e.split_at_mut(NB_EBANDS);
            e1.copy_from_slice(e0);
        }

        if !is_transient {
            self.old_log_e2 = self.old_log_e;
            self.old_log_e = self.old_band_e;
            let bg_inc = (m as f32) * 0.001;
            for i in 0..2 * NB_EBANDS {
                self.background_log_e[i] = (self.background_log_e[i] + bg_inc).min(self.old_band_e[i]);
            }
        } else {
            for i in 0..2 * NB_EBANDS {
                self.old_log_e[i] = self.old_log_e[i].min(self.old_band_e[i]);
            }
        }

        for c in 0..2 {
            let base = c * NB_EBANDS;
            for i in 0..self.start {
                self.old_band_e[base + i] = 0.0;
                self.old_log_e[base + i] = -28.0;
                self.old_log_e2[base + i] = -28.0;
            }
            for i in self.end..NB_EBANDS {
                self.old_band_e[base + i] = 0.0;
                self.old_log_e[base + i] = -28.0;
                self.old_log_e2[base + i] = -28.0;
            }
        }

        self.rng = dec.rng();
        self.range_final = dec.rng();
        self.deemphasis(syn_start, pcm, n);
        self.loss_count = 0;

        if dec.tell() > (len as i32) * 8 {
            return Err(Error::CorruptedStream);
        }
        Ok(n)
    }

    /// CELT Packet Loss Concealment (`celt_decode_lost`, RFC 6716 §4.4).
    fn decode_lost_frame(&mut self, pcm: &mut [f32], frame_size: CeltFrameSize) -> Result<usize> {
        self.compact_decode_mem_to_origin();
        let lm = frame_size.lm();
        let m = 1usize << lm;
        let n = SHORT_MDCT_SIZE << lm;
        let cc = self.channels;
        let syn_start = DECODE_BUFFER_SIZE - n;
        let out_mem_start = DECODE_BUFFER_SIZE - MAX_PERIOD;
        let len = n + OVERLAP;

        if self.loss_count >= 5 || self.start != 0 {
            // Noise-based PLC / comfort noise.
            let eff_end = self.end.min(NB_EBANDS);
            if self.loss_count >= 5 {
                log2_amp(self.start, self.end, &mut self.band_e, &self.background_log_e, cc);
            } else {
                let decay = if self.loss_count == 0 { 1.5 } else { 0.5 };
                for c in 0..cc {
                    for i in self.start..self.end {
                        self.old_band_e[c * NB_EBANDS + i] -= decay;
                    }
                }
                log2_amp(self.start, self.end, &mut self.band_e, &self.old_band_e, cc);
            }

            let mut seed = self.rng;
            for c in 0..cc {
                let base = c * n;
                self.x_norm[base..base + (EBANDS[self.start] << lm)].fill(0.0);
                for i in self.start..NB_EBANDS {
                    let boffs = base + (EBANDS[i] << lm);
                    let blen = (EBANDS[i + 1] - EBANDS[i]) << lm;
                    for j in 0..blen {
                        seed = celt_lcg_rand(seed);
                        self.x_norm[boffs + j] = ((seed as i32) >> 20) as f32;
                    }
                    renormalise_vector(&mut self.x_norm[boffs..boffs + blen], blen, 1.0);
                }
                self.x_norm[base + (EBANDS[self.end] << lm)..base + n].fill(0.0);
            }
            self.rng = seed;

            denormalise_bands_range(&self.x_norm, &mut self.freq, &self.band_e, self.start, eff_end, cc, m);
            // Shift history buffer so `out_syn` writes into tail.
            for mem in self.decode_mem.iter_mut().take(cc) {
                mem.copy_within(n..DECODE_BUFFER_SIZE, 0);
            }
            let (d0, d1) = self.decode_mem.split_at_mut(1);
            if cc == 1 {
                let mut outs: [&mut [f32]; 1] = [&mut d0[0][syn_start..syn_start + n]];
                compute_inv_mdcts_with_scratch(
                    0,
                    &self.freq,
                    &mut outs,
                    &mut self.overlap_mem,
                    1,
                    lm,
                    self.mdct_tables,
                    &mut self.mdct_scratch,
                );
            } else {
                let mut outs: [&mut [f32]; 2] = [
                    &mut d0[0][syn_start..syn_start + n],
                    &mut d1[0][syn_start..syn_start + n],
                ];
                compute_inv_mdcts_with_scratch(
                    0,
                    &self.freq,
                    &mut outs,
                    &mut self.overlap_mem,
                    2,
                    lm,
                    self.mdct_tables,
                    &mut self.mdct_scratch,
                );
            }
        } else {
            // Pitch + LPC based PLC with TDAC blending.
            let (pitch_index, fade) = if self.loss_count == 0 {
                let mut pitch_buf = [0.0f32; DECODE_BUFFER_SIZE >> 1];
                let poffset = 720usize;
                let ch1 = if cc == 2 {
                    Some(&self.decode_mem[1][..DECODE_BUFFER_SIZE])
                } else {
                    None
                };
                pitch_downsample(
                    &self.decode_mem[0][..DECODE_BUFFER_SIZE],
                    ch1,
                    &mut pitch_buf,
                    DECODE_BUFFER_SIZE,
                );
                let found = pitch_search(
                    &pitch_buf[poffset >> 1..],
                    &pitch_buf,
                    DECODE_BUFFER_SIZE - poffset,
                    poffset - 100,
                );
                let p = (poffset - found).clamp(COMBFILTER_MINPERIOD, MAX_PERIOD - 1);
                self.last_pitch_index = p;
                (p, 1.0f32)
            } else {
                (
                    self.last_pitch_index.clamp(COMBFILTER_MINPERIOD, MAX_PERIOD - 1),
                    0.8f32,
                )
            };

            let pf_period = self.postfilter_period.max(COMBFILTER_MINPERIOD);
            for c in 0..cc {
                let mut exc = [0.0f32; MAX_PERIOD];
                exc.copy_from_slice(&self.decode_mem[c][out_mem_start..DECODE_BUFFER_SIZE]);

                if self.loss_count == 0 {
                    compute_plc_lpc(&exc, &mut self.lpc[c]);
                }

                let mut mem = [0.0f32; LPC_ORDER];
                for i in 0..LPC_ORDER {
                    mem[i] = self.decode_mem[c][DECODE_BUFFER_SIZE - 1 - i];
                }
                celt_fir_in_place(&mut exc, &self.lpc[c], MAX_PERIOD, LPC_ORDER, &mut mem);

                // Estimate waveform decay rate.
                let period = pitch_index.min(MAX_PERIOD / 2);
                let mut e1 = 1.0f32;
                let mut e2 = 1.0f32;
                for i in 0..period {
                    let a = exc[MAX_PERIOD - period + i];
                    let b = exc[MAX_PERIOD - 2 * period + i];
                    e1 += a * a;
                    e2 += b * b;
                }
                if e1 > e2 {
                    e1 = e2;
                }
                let mut decay = (e1 / e2).sqrt();

                let ext_len = len + OVERLAP;
                let mut e = [0.0f32; MAX_PERIOD + 2 * OVERLAP];
                let mut offset = MAX_PERIOD - pitch_index;
                let mut s1 = 0.0f32;
                for i in 0..ext_len {
                    while offset + i >= MAX_PERIOD {
                        offset -= pitch_index;
                        decay *= decay;
                    }
                    e[i] = fade * decay * exc[offset + i];
                    let tmp = self.decode_mem[c][out_mem_start + offset + i];
                    s1 += tmp * tmp;
                }

                for i in 0..LPC_ORDER {
                    mem[i] = self.decode_mem[c][DECODE_BUFFER_SIZE - 1 - i];
                }
                celt_iir_in_place(&mut e, &self.lpc[c], ext_len, LPC_ORDER, &mut mem);

                let mut s2 = 0.0f32;
                for &v in &e[..ext_len] {
                    s2 += v * v;
                }
                if !s1.is_finite() || !s2.is_finite() || s1 <= 0.2 * s2 {
                    e[..ext_len].fill(0.0);
                } else if s1 < s2 {
                    let ratio = ((s1 + 1.0) / (s2 + 1.0)).sqrt();
                    for v in &mut e[..ext_len] {
                        *v *= ratio;
                    }
                }

                // Combine `decode_mem[c]` + `overlap_mem[c]` temporarily to apply postfilter to previous overlap,
                // shift history, apply TDAC, and prefilter new overlap.
                let mut full = [0.0f32; DECODE_BUFFER_SIZE + OVERLAP];
                full[..DECODE_BUFFER_SIZE].copy_from_slice(&self.decode_mem[c][..DECODE_BUFFER_SIZE]);
                full[DECODE_BUFFER_SIZE..].copy_from_slice(&self.overlap_mem[c]);

                comb_filter_iir(
                    &mut full,
                    DECODE_BUFFER_SIZE,
                    pf_period,
                    pf_period,
                    OVERLAP,
                    self.postfilter_gain,
                    self.postfilter_gain,
                    self.postfilter_tapset,
                    self.postfilter_tapset,
                    0,
                );

                // Shift full history + overlap left by N samples so `full[syn_start..syn_start + OVERLAP]`
                // holds the postfiltered overlap of the previous frame.
                full.copy_within(n..DECODE_BUFFER_SIZE + OVERLAP, 0);

                // Left-side TDAC: blend concealed `e[0..OVERLAP]` seamlessly with the previous frame's overlap.
                for i in 0..(OVERLAP / 2) {
                    let w0 = WINDOW120[i];
                    let w1 = WINDOW120[OVERLAP - 1 - i];
                    let tmp = w1 * e[OVERLAP - 1 - i] - w0 * e[i];
                    full[syn_start + i] -= w0 * tmp;
                    full[syn_start + OVERLAP - 1 - i] += w1 * tmp;
                }
                if n > OVERLAP {
                    full[syn_start + OVERLAP..DECODE_BUFFER_SIZE].copy_from_slice(&e[OVERLAP..n]);
                }

                // Right-side TDAC: fold `e[n..n + OVERLAP]` so it blends with the next frame.
                for i in 0..(OVERLAP / 2) {
                    let w0 = WINDOW120[i];
                    let w1 = WINDOW120[OVERLAP - 1 - i];
                    let tmp = w0 * e[n + OVERLAP - 1 - i] + w1 * e[n + i];
                    full[DECODE_BUFFER_SIZE + i] = w1 * tmp;
                    full[DECODE_BUFFER_SIZE + OVERLAP - 1 - i] = w0 * tmp;
                }

                // Pre-filter the new MDCT overlap so the next frame's postfilter restores it.
                let mut pre_ov = [0.0f32; OVERLAP];
                comb_filter_fir(
                    &mut pre_ov,
                    &full,
                    DECODE_BUFFER_SIZE,
                    pf_period,
                    pf_period,
                    OVERLAP,
                    -self.postfilter_gain,
                    -self.postfilter_gain,
                    self.postfilter_tapset,
                    self.postfilter_tapset,
                    0,
                );
                self.decode_mem[c][..DECODE_BUFFER_SIZE].copy_from_slice(&full[..DECODE_BUFFER_SIZE]);
                self.overlap_mem[c].copy_from_slice(&pre_ov);
            }
        }

        self.deemphasis(syn_start, pcm, n);
        self.loss_count += 1;
        Ok(n)
    }

    fn deemphasis(&mut self, syn_start: usize, pcm: &mut [f32], n: usize) {
        let inv_scale = 1.0 / CELT_SIG_SCALE;
        if self.channels == 2 {
            let mut m0 = self.preemph_mem_d[0];
            let mut m1 = self.preemph_mem_d[1];
            crate::simd::deemphasis_stereo(
                &self.decode_mem[0][syn_start..syn_start + n],
                &self.decode_mem[1][syn_start..syn_start + n],
                &mut pcm[..n * 2],
                &mut m0,
                &mut m1,
                PREEMPH_COEF,
                inv_scale,
            );
            self.preemph_mem_d[0] = m0;
            self.preemph_mem_d[1] = m1;
        } else {
            let mut m = self.preemph_mem_d[0];
            let src = &self.decode_mem[0][syn_start..syn_start + n];
            for (dst, &s) in pcm[..n].iter_mut().zip(src.iter()) {
                let tmp = s + m;
                m = PREEMPH_COEF * tmp;
                *dst = tmp * inv_scale;
            }
            self.preemph_mem_d[0] = m;
        }
    }
}

fn tf_decode(
    start: usize,
    end: usize,
    is_transient: bool,
    tf_res: &mut [i32; NB_EBANDS],
    lm: usize,
    dec: &mut RangeDecoder<'_>,
) {
    let mut budget = (dec.storage() * 8) as i32;
    let mut tell = dec.tell();
    let mut logp = if is_transient { 2u32 } else { 4u32 };
    let tf_select_rsv = lm > 0 && tell + (logp as i32) < budget;
    if tf_select_rsv {
        budget -= 1;
    }
    let mut tf_changed = 0usize;
    let mut curr = 0usize;
    for slot in tf_res.iter_mut().take(end).skip(start) {
        if tell + (logp as i32) <= budget {
            curr ^= dec.dec_bit_logp(logp) as usize;
            tell = dec.tell();
            tf_changed |= curr;
        }
        *slot = curr as i32;
        logp = if is_transient { 4 } else { 5 };
    }
    let tr = usize::from(is_transient);
    let tf_select =
        if tf_select_rsv && TF_SELECT_TABLE[lm][4 * tr + tf_changed] != TF_SELECT_TABLE[lm][4 * tr + 2 + tf_changed] {
            dec.dec_bit_logp(1) as usize
        } else {
            0
        };
    for slot in tf_res.iter_mut().take(end).skip(start) {
        *slot = TF_SELECT_TABLE[lm][4 * tr + 2 * tf_select + (*slot as usize)];
    }
}
