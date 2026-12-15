//! RFC 6716 §5 CELT encoder (`RESTRICTED_LOWDELAY`, 2.5 ms lookahead) at 48 kHz
//! mono/stereo, 2.5/5/10/20 ms, with VBR/CVBR/CBR rate control, pitch prefilter,
//! transient analysis, Viterbi TF analysis, spreading analysis, dynalloc, stereo
//! analysis, and VBR 3-byte silence frames — zero steady-state allocations (INV-7).

#![forbid(unsafe_code)]

use crate::bands::{
    BandsScratch, compute_band_energies, haar1, normalise_bands, quant_all_bands_with_scratch, spreading_decision,
};
use crate::entcode::{BITRES, EntropyCoder, RangeEncoder};
use crate::math::ec_ilog;
use crate::mdct::{MdctScratch, MdctTables, compute_mdcts_with_scratch, mdct_tables};
use crate::packet::{Bandwidth, CeltFrameSize, MAX_FRAME_BYTES, Toc};
use crate::pitch::{comb_filter_fir, pitch_downsample, pitch_search, remove_doubling};
use crate::quant_bands::{amp2_log2, quant_coarse_energy, quant_energy_finalise, quant_fine_energy};
use crate::rate::{AllocationOutput, compute_allocation, init_caps};
use crate::tables::{
    CELT_SIG_SCALE, COMBFILTER_MAXPERIOD, COMBFILTER_MINPERIOD, EBANDS, MAX_LM, NB_EBANDS, OVERLAP, PREEMPH_COEF,
    SHORT_MDCT_SIZE, SPREAD_ICDF, SPREAD_NONE, SPREAD_NORMAL, TAPSET_ICDF, TF_SELECT_TABLE, TRIM_ICDF,
};
use crate::{Error, Result};

const MAX_FRAME_SAMPLES: usize = SHORT_MDCT_SIZE << MAX_LM; // 960
const PRE_BUF_STORAGE: usize = 8192;

/// Reusable 48 kHz RFC 6716 CELT encoder (`RESTRICTED_LOWDELAY`, 120-sample / 2.5 ms lookahead)
/// with zero steady-state heap allocations.
pub struct CeltEncoder {
    channels: usize,
    force_channels: Option<usize>,
    bandwidth: Bandwidth,
    start: usize,
    end: usize,

    bitrate: u32,
    vbr: bool,
    constrained_vbr: bool,
    complexity: u32,
    loss_rate: i32,
    clip: bool,
    disable_pf: bool,
    force_intra: bool,
    lfe: bool,

    // Persistent encoder state cleared by `reset()`.
    rng: u32,
    spread_decision: usize,
    delayed_intra: f32,
    tonal_average: i32,
    last_coded_bands: usize,
    hf_average: i32,
    tapset_decision: usize,

    prefilter_period: usize,
    prefilter_gain: f32,
    prefilter_tapset: usize,
    consec_transient: usize,

    preemph_mem_e: [f32; 2],
    vbr_reservoir: i32,
    vbr_drift: i32,
    vbr_offset: i32,
    vbr_count: i32,

    in_mem: [[f32; OVERLAP]; 2],
    old_band_e: [f32; 2 * NB_EBANDS],
    old_log_e: [f32; 2 * NB_EBANDS],
    old_log_e2: [f32; 2 * NB_EBANDS],

    // Cached static tables & reusable per-frame scratch (zero heap churn or stack zeroing, INV-7).
    mdct_tables: &'static MdctTables,
    mdct_scratch: MdctScratch,
    bands_scratch: BandsScratch,
    /// Sliding prefilter history (`pre_buf[c][pre_pos - COMBFILTER_MAXPERIOD .. pre_pos]` is history).
    pre_buf: [[f32; PRE_BUF_STORAGE]; 2],
    pre_pos: usize,
    pitch_buf: [f32; (COMBFILTER_MAXPERIOD + MAX_FRAME_SAMPLES) >> 1],
    in_buf: [f32; 2 * (MAX_FRAME_SAMPLES + OVERLAP)],
    freq: [f32; 2 * MAX_FRAME_SAMPLES],
    x_norm: [f32; 2 * MAX_FRAME_SAMPLES],
}

impl CeltEncoder {
    /// Creates a new 48 kHz CELT encoder (`channels` must be `1` or `2`).
    /// Defaults match `OPUS_APPLICATION_RESTRICTED_LOWDELAY`: Fullband, CVBR enabled,
    /// complexity 10, 64 kbit/s mono / 96 kbit/s stereo.
    pub fn new(channels: usize) -> Result<Self> {
        if channels != 1 && channels != 2 {
            return Err(Error::InvalidArgument);
        }
        let default_bitrate = if channels == 2 { 96_000 } else { 64_000 };
        let mut enc = Self {
            channels,
            force_channels: None,
            bandwidth: Bandwidth::Fullband,
            start: 0,
            end: Bandwidth::Fullband.celt_end_band(),
            bitrate: default_bitrate,
            vbr: true,
            constrained_vbr: true,
            complexity: 10,
            loss_rate: 0,
            clip: true,
            disable_pf: false,
            force_intra: false,
            lfe: false,
            rng: 0,
            spread_decision: SPREAD_NORMAL,
            delayed_intra: 1.0,
            tonal_average: 256,
            last_coded_bands: 0,
            hf_average: 0,
            tapset_decision: 0,
            prefilter_period: 0,
            prefilter_gain: 0.0,
            prefilter_tapset: 0,
            consec_transient: 0,
            preemph_mem_e: [0.0; 2],
            vbr_reservoir: 0,
            vbr_drift: 0,
            vbr_offset: 0,
            vbr_count: 0,
            in_mem: [[0.0; OVERLAP]; 2],
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
            mdct_tables: mdct_tables(),
            mdct_scratch: MdctScratch::default(),
            bands_scratch: BandsScratch::default(),
            pre_buf: [[0.0; PRE_BUF_STORAGE]; 2],
            pre_pos: COMBFILTER_MAXPERIOD,
            pitch_buf: [0.0; (COMBFILTER_MAXPERIOD + MAX_FRAME_SAMPLES) >> 1],
            in_buf: [0.0; 2 * (MAX_FRAME_SAMPLES + OVERLAP)],
            freq: [0.0; 2 * MAX_FRAME_SAMPLES],
            x_norm: [0.0; 2 * MAX_FRAME_SAMPLES],
        };
        enc.reset();
        Ok(enc)
    }

    /// Resets all dynamic encoder history (`OPUS_RESET_STATE`) while preserving configuration.
    pub fn reset(&mut self) {
        self.rng = 0;
        self.spread_decision = SPREAD_NORMAL;
        self.delayed_intra = 1.0;
        self.tonal_average = 256;
        self.last_coded_bands = 0;
        self.hf_average = 0;
        self.tapset_decision = 0;
        self.prefilter_period = 0;
        self.prefilter_gain = 0.0;
        self.prefilter_tapset = 0;
        self.consec_transient = 0;
        self.preemph_mem_e = [0.0; 2];
        self.vbr_reservoir = 0;
        self.vbr_drift = 0;
        self.vbr_offset = 0;
        self.vbr_count = 0;
        self.in_mem = [[0.0; OVERLAP]; 2];
        for buf in &mut self.pre_buf {
            buf[..COMBFILTER_MAXPERIOD].fill(0.0);
        }
        self.pre_pos = COMBFILTER_MAXPERIOD;
        self.old_band_e = [0.0; 2 * NB_EBANDS];
        self.old_log_e = [-28.0; 2 * NB_EBANDS];
        self.old_log_e2 = [-28.0; 2 * NB_EBANDS];
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Algorithmic lookahead in 48 kHz samples (`OVERLAP = 120` = 2.5 ms for `RESTRICTED_LOWDELAY`).
    #[inline]
    pub fn lookahead(&self) -> usize {
        OVERLAP
    }

    /// Final range coder state after the most recent packet (`OPUS_GET_FINAL_RANGE`).
    #[inline]
    pub fn final_range(&self) -> u32 {
        self.rng
    }

    #[inline]
    pub fn bitrate(&self) -> u32 {
        self.bitrate
    }

    /// Sets target bitrate in bits/sec (`500..=512_000`, clamped to `260_000 * channels`, or `u32::MAX` for max).
    pub fn set_bitrate(&mut self, bitrate_bps: u32) -> Result<()> {
        if bitrate_bps != u32::MAX && bitrate_bps < 500 {
            return Err(Error::InvalidArgument);
        }
        if bitrate_bps == u32::MAX {
            self.bitrate = u32::MAX;
        } else {
            self.bitrate = bitrate_bps.min(260_000 * (self.channels as u32));
        }
        Ok(())
    }

    #[inline]
    pub fn bandwidth(&self) -> Bandwidth {
        self.bandwidth
    }

    /// Sets encoded audio bandwidth (`Mediumband` maps to `Wideband` for CELT per RFC 6716 §3.1).
    pub fn set_bandwidth(&mut self, bandwidth: Bandwidth) {
        let effective = match bandwidth {
            Bandwidth::Mediumband => Bandwidth::Wideband,
            other => other,
        };
        self.bandwidth = effective;
        self.end = effective.celt_end_band();
    }

    pub fn set_vbr(&mut self, vbr: bool) {
        self.vbr = vbr;
    }

    pub fn set_vbr_constraint(&mut self, constrained: bool) {
        self.constrained_vbr = constrained;
    }

    /// Sets encoder complexity (`0..=10`).
    pub fn set_complexity(&mut self, complexity: u32) -> Result<()> {
        if complexity > 10 {
            return Err(Error::InvalidArgument);
        }
        self.complexity = complexity;
        Ok(())
    }

    /// Sets expected packet loss percentage (`0..=100`) to bias intra energy and prefilter gain.
    pub fn set_packet_loss_perc(&mut self, loss_perc: u32) -> Result<()> {
        if loss_perc > 100 {
            return Err(Error::InvalidArgument);
        }
        self.loss_rate = loss_perc as i32;
        Ok(())
    }

    /// Forces encoded stream channels (`None` = match input channels, `Some(1)` = mono downmix).
    pub fn set_force_channels(&mut self, channels: Option<usize>) -> Result<()> {
        if let Some(c) = channels
            && (c == 0 || c > self.channels)
        {
            return Err(Error::InvalidArgument);
        }
        self.force_channels = channels;
        Ok(())
    }

    /// Marks this encoder as an LFE (Low-Frequency Effects) channel, restricting active
    /// coding to the lowest two Bark bands (0–400 Hz) and skipping pitch/transient work.
    pub fn set_lfe(&mut self, lfe: bool) {
        self.lfe = lfe;
    }

    /// Encodes one frame of interleaved 48 kHz `f32` PCM into a complete code-0 CELT Opus packet
    /// (1-byte TOC + CELT payload) and returns the total packet length in bytes.
    pub fn encode_packet(&mut self, pcm: &[f32], frame_size: CeltFrameSize, out: &mut [u8]) -> Result<usize> {
        let n = frame_size.samples_48k();
        if pcm.len() < n * self.channels {
            return Err(Error::InvalidArgument);
        }
        if out.len() < 3 {
            return Err(Error::BufferTooSmall);
        }
        let stream_channels = self.force_channels.unwrap_or(self.channels);
        out[0] = Toc::encode_celt(self.bandwidth, frame_size, stream_channels == 2, 0);
        let max_payload = (out.len() - 1).min(MAX_FRAME_BYTES);
        let payload_len = self.encode_celt_frame_internal(pcm, frame_size, &mut out[1..1 + max_payload], true)?;
        Ok(1 + payload_len)
    }

    /// Encodes one raw CELT frame (without TOC byte) into `out` and returns the payload length.
    pub fn encode_celt_frame(&mut self, pcm: &[f32], frame_size: CeltFrameSize, out: &mut [u8]) -> Result<usize> {
        let n = frame_size.samples_48k();
        if pcm.len() < n * self.channels {
            return Err(Error::InvalidArgument);
        }
        if out.len() < 2 {
            return Err(Error::BufferTooSmall);
        }
        let max_payload = out.len().min(MAX_FRAME_BYTES);
        self.encode_celt_frame_internal(pcm, frame_size, &mut out[..max_payload], false)
    }

    fn encode_celt_frame_internal(
        &mut self,
        pcm: &[f32],
        frame_size: CeltFrameSize,
        compressed: &mut [u8],
        has_toc: bool,
    ) -> Result<usize> {
        let lm = frame_size.lm();
        let m = 1usize << lm;
        let n = SHORT_MDCT_SIZE << lm;
        let cc = self.channels;
        let c_stream = self.force_channels.unwrap_or(self.channels);

        let mut nb_compressed_bytes = compressed.len().min(MAX_FRAME_BYTES);
        if nb_compressed_bytes < 2 {
            return Err(Error::BufferTooSmall);
        }
        let nb_filled_bytes = 0usize;
        let mut nb_available_bytes = nb_compressed_bytes - nb_filled_bytes;
        let toc_overhead_bytes = usize::from(has_toc);

        let vbr_rate: i32;
        let mut effective_bytes: usize;
        if self.vbr && self.bitrate != u32::MAX {
            let den = 48_000i64 >> BITRES; // 6000
            let raw_rate = (((self.bitrate as i64) * (n as i64) + (den >> 1)) / den) as i32;
            let adjusted = raw_rate - ((toc_overhead_bytes as i32) * (8 << BITRES));
            vbr_rate = adjusted.max(2 * (8 << BITRES));
            effective_bytes = (vbr_rate >> (3 + BITRES)) as usize;
        } else {
            vbr_rate = 0;
            if self.bitrate != u32::MAX {
                let target_total = (((self.bitrate as i64) * (n as i64) + 4 * 48_000) / (8 * 48_000)) as i32;
                let target_payload = (target_total - toc_overhead_bytes as i32).max(2) as usize;
                nb_compressed_bytes = target_payload.min(nb_compressed_bytes);
                nb_available_bytes = nb_compressed_bytes;
            }
            effective_bytes = nb_compressed_bytes;
        }

        let mut enc = RangeEncoder::new(compressed, nb_compressed_bytes);

        if vbr_rate > 0 && self.constrained_vbr {
            let vbr_bound = vbr_rate;
            let max_allowed = ((vbr_rate + vbr_bound - self.vbr_reservoir) >> (BITRES + 3))
                .max(2)
                .min(nb_available_bytes as i32) as usize;
            if max_allowed < nb_available_bytes {
                nb_compressed_bytes = nb_filled_bytes + max_allowed;
                nb_available_bytes = max_allowed;
                enc.shrink(nb_compressed_bytes);
            }
        }
        let mut total_bits = (nb_compressed_bytes * 8) as i32;
        let eff_end = if self.lfe {
            2.min(self.end)
        } else {
            self.end.min(NB_EBANDS)
        };
        let in_stride = n + OVERLAP;

        // Slide prefilter history buffer once every ~14 frames instead of copying 8 KB/frame.
        if self.pre_pos + n > PRE_BUF_STORAGE {
            let src = self.pre_pos - COMBFILTER_MAXPERIOD;
            for buf in self.pre_buf.iter_mut().take(cc) {
                buf.copy_within(src..self.pre_pos, 0);
            }
            self.pre_pos = COMBFILTER_MAXPERIOD;
        }
        let pre_start = self.pre_pos;
        let hist_start = pre_start - COMBFILTER_MAXPERIOD;

        // Pre-emphasis + NaN/clamp + silence detection (also verify `in_mem` overlap has drained).
        let mut silence = if cc == 2 {
            let (in0_all, in1_all) = self.in_buf.split_at_mut(in_stride);
            let (pre0_all, pre1_all) = self.pre_buf.split_at_mut(1);
            let mut m0 = self.preemph_mem_e[0];
            let mut m1 = self.preemph_mem_e[1];
            let body_silent = crate::simd::preemphasis_stereo(
                &pcm[..n * 2],
                &mut in0_all[OVERLAP..OVERLAP + n],
                &mut in1_all[OVERLAP..OVERLAP + n],
                &mut pre0_all[0][pre_start..pre_start + n],
                &mut pre1_all[0][pre_start..pre_start + n],
                &mut m0,
                &mut m1,
                CELT_SIG_SCALE,
                PREEMPH_COEF,
                self.clip,
            );
            self.preemph_mem_e[0] = m0;
            self.preemph_mem_e[1] = m1;
            body_silent && !self.in_mem[0].iter().any(|&v| v != 0.0) && !self.in_mem[1].iter().any(|&v| v != 0.0)
        } else {
            let mut sil = !self.in_mem[0].iter().any(|&v| v != 0.0);
            let in_c = &mut self.in_buf[..in_stride];
            let pre_dst = &mut self.pre_buf[0][pre_start..pre_start + n];
            let mut mem = self.preemph_mem_e[0];
            for i in 0..n {
                let mut x = pcm[i] * CELT_SIG_SCALE;
                if !x.is_finite() {
                    x = 0.0;
                }
                if self.clip {
                    x = x.clamp(-65536.0, 65536.0);
                }
                let y = x + mem;
                mem = -PREEMPH_COEF * x;
                in_c[OVERLAP + i] = y;
                pre_dst[i] = y;
                if y != 0.0 {
                    sil = false;
                }
            }
            self.preemph_mem_e[0] = mem;
            sil
        };

        // Encode silence flag (logp = 15, tell == 1).
        let mut tell = enc.tell();
        if tell == 1 {
            enc.enc_bit_logp(i32::from(silence), 15);
        } else {
            silence = false;
        }
        if silence {
            if vbr_rate > 0 {
                nb_compressed_bytes = nb_compressed_bytes.min(nb_filled_bytes + 2);
                effective_bytes = nb_compressed_bytes;
                total_bits = (nb_compressed_bytes * 8) as i32;
                nb_available_bytes = 2;
                enc.shrink(nb_compressed_bytes);
            }
            tell = (nb_compressed_bytes * 8) as i32;
            let cur_tell = enc.tell();
            enc.set_nbits_total(enc.nbits_total() + (tell - cur_tell));
        }

        // Pitch prefilter search and encoding.
        let mut pitch_index = COMBFILTER_MINPERIOD;
        let mut gain1 = 0.0f32;
        let mut prefilter_tapset = 0usize;
        if nb_available_bytes > 12 * c_stream
            && self.start == 0
            && !silence
            && !self.disable_pf
            && !self.lfe
            && self.complexity >= 5
        {
            let p_len = COMBFILTER_MAXPERIOD + n;
            let p_half = p_len >> 1;
            let ch1 = if cc == 2 {
                Some(&self.pre_buf[1][hist_start..hist_start + p_len])
            } else {
                None
            };
            pitch_downsample(
                &self.pre_buf[0][hist_start..hist_start + p_len],
                ch1,
                &mut self.pitch_buf[..p_half],
                p_len,
            );
            let raw_pitch = pitch_search(
                &self.pitch_buf[COMBFILTER_MAXPERIOD >> 1..p_half],
                &self.pitch_buf[..p_half],
                n,
                COMBFILTER_MAXPERIOD - COMBFILTER_MINPERIOD,
            );
            pitch_index = COMBFILTER_MAXPERIOD - raw_pitch;
            gain1 = remove_doubling(
                &self.pitch_buf[..p_half],
                COMBFILTER_MAXPERIOD,
                COMBFILTER_MINPERIOD,
                n,
                &mut pitch_index,
                self.prefilter_period,
                self.prefilter_gain,
            );
            if pitch_index > COMBFILTER_MAXPERIOD - 2 {
                pitch_index = COMBFILTER_MAXPERIOD - 2;
            }
            gain1 *= 0.7;
            if self.loss_rate > 2 {
                gain1 *= 0.5;
            }
            if self.loss_rate > 4 {
                gain1 *= 0.5;
            }
            if self.loss_rate > 8 {
                gain1 = 0.0;
            }
            prefilter_tapset = self.tapset_decision;
        }

        let mut pf_threshold = 0.2f32;
        if pitch_index.abs_diff(self.prefilter_period) * 10 > pitch_index {
            pf_threshold += 0.2;
        }
        if nb_available_bytes < 25 {
            pf_threshold += 0.1;
        }
        if nb_available_bytes < 35 {
            pf_threshold += 0.1;
        }
        if self.prefilter_gain > 0.4 {
            pf_threshold -= 0.1;
        }
        if self.prefilter_gain > 0.55 {
            pf_threshold -= 0.1;
        }
        pf_threshold = pf_threshold.max(0.2);

        let pf_on: bool;
        if gain1 < pf_threshold || self.start != 0 || tell + 16 > total_bits {
            if self.start == 0 && tell + 16 <= total_bits {
                enc.enc_bit_logp(0, 1);
            }
            gain1 = 0.0;
            pf_on = false;
        } else {
            if (gain1 - self.prefilter_gain).abs() < 0.1 {
                gain1 = self.prefilter_gain;
            }
            let qg = (((0.5 + gain1 * (32.0 / 3.0)).floor() as i32) - 1).clamp(0, 7) as u32;
            enc.enc_bit_logp(1, 1);
            let pi_p1 = (pitch_index + 1) as u32;
            let octave = ec_ilog(pi_p1) - 5;
            enc.enc_uint(octave, 6);
            enc.enc_bits(pi_p1 - (16u32 << octave), 4 + octave);
            enc.enc_bits(qg, 3);
            if enc.tell() + 2 <= total_bits {
                enc.enc_icdf(prefilter_tapset, &TAPSET_ICDF, 2);
            } else {
                prefilter_tapset = 0;
            }
            gain1 = 0.09375 * ((qg + 1) as f32);
            pf_on = true;
        }

        // Apply pitch prefilter (FIR comb) and advance `in_mem` & sliding `pre_pos`.
        self.prefilter_period = self.prefilter_period.max(COMBFILTER_MINPERIOD);
        let pitch_clamped = pitch_index.clamp(COMBFILTER_MINPERIOD, COMBFILTER_MAXPERIOD - 2);
        for c in 0..cc {
            let in_c = &mut self.in_buf[c * in_stride..(c + 1) * in_stride];
            in_c[..OVERLAP].copy_from_slice(&self.in_mem[c]);
            if self.prefilter_gain != 0.0 || gain1 != 0.0 {
                comb_filter_fir(
                    &mut in_c[OVERLAP..OVERLAP + n],
                    &self.pre_buf[c],
                    pre_start,
                    self.prefilter_period,
                    pitch_clamped,
                    n,
                    -self.prefilter_gain,
                    -gain1,
                    self.prefilter_tapset,
                    prefilter_tapset,
                    OVERLAP,
                );
            }
            self.in_mem[c].copy_from_slice(&in_c[n..n + OVERLAP]);
        }
        self.pre_pos += n;

        // Transient analysis and signaling.
        let mut is_transient = false;
        let mut short_blocks = 0usize;
        if lm > 0 && enc.tell() + 3 <= total_bits {
            if self.complexity > 1 && !self.lfe {
                is_transient = transient_analysis(&self.in_buf[..cc * in_stride], in_stride, cc);
                if is_transient {
                    short_blocks = m;
                }
            }
            enc.enc_bit_logp(i32::from(is_transient), 3);
        }

        // Forward MDCTs.
        compute_mdcts_with_scratch(
            short_blocks,
            &self.in_buf[..cc * in_stride],
            &mut self.freq[..cc * n],
            cc,
            lm,
            self.mdct_tables,
            &mut self.mdct_scratch,
        );

        // Optional stereo -> mono downmix in MDCT domain.
        if cc == 2 && c_stream == 1 {
            for i in 0..n {
                self.freq[i] = 0.5 * (self.freq[i] + self.freq[n + i]);
            }
        }

        // Band energies and normalization.
        let mut band_e = [0.0f32; 2 * NB_EBANDS];
        let mut band_log_e = [0.0f32; 2 * NB_EBANDS];
        compute_band_energies(&self.freq[..c_stream * n], &mut band_e, eff_end, c_stream, m);
        amp2_log2(eff_end, self.end, &band_e, &mut band_log_e, c_stream);
        normalise_bands(
            &self.freq[..c_stream * n],
            &mut self.x_norm[..c_stream * n],
            &band_e,
            eff_end,
            c_stream,
            m,
        );
        if eff_end < self.end {
            let start_bin = EBANDS[eff_end] << lm;
            let end_bin = (EBANDS[self.end] << lm).min(n);
            for c in 0..c_stream {
                self.x_norm[c * n + start_bin..c * n + end_bin].fill(0.0);
            }
        }

        // Time-frequency resolution analysis.
        let mut tf_res = [0i32; NB_EBANDS];
        let mut tf_sum = 0i32;
        let tf_select = tf_analysis(
            eff_end,
            c_stream,
            is_transient,
            &mut tf_res,
            effective_bytes,
            &self.x_norm[..c_stream * n],
            n,
            lm,
            &mut tf_sum,
        );
        for i in eff_end..self.end {
            tf_res[i] = tf_res[eff_end - 1];
        }

        // Two-pass coarse energy quantization.
        let mut error = [0.0f32; 2 * NB_EBANDS];
        quant_coarse_energy(
            self.start,
            self.end,
            eff_end,
            &band_log_e,
            &mut self.old_band_e,
            total_bits,
            &mut error,
            &mut enc,
            c_stream,
            lm,
            nb_available_bytes as i32,
            self.force_intra,
            &mut self.delayed_intra,
            self.complexity >= 4,
            self.loss_rate,
        );

        // Encode TF decisions.
        tf_encode(self.start, self.end, is_transient, &mut tf_res, lm, tf_select, &mut enc);

        // Spreading analysis and signaling.
        self.spread_decision = SPREAD_NORMAL;
        if enc.tell() + 4 <= total_bits {
            if self.lfe {
                self.spread_decision = SPREAD_NONE;
            } else if short_blocks != 0 || self.complexity < 3 || nb_available_bytes < 10 * c_stream {
                if self.complexity == 0 {
                    self.spread_decision = SPREAD_NONE;
                }
            } else {
                self.spread_decision = spreading_decision(
                    &self.x_norm[..c_stream * n],
                    &mut self.tonal_average,
                    self.spread_decision,
                    &mut self.hf_average,
                    &mut self.tapset_decision,
                    pf_on && short_blocks == 0,
                    eff_end,
                    c_stream,
                    m,
                );
            }
            enc.enc_icdf(self.spread_decision, &SPREAD_ICDF, 5);
        }

        // Dynamic allocation (tonal peak boosting).
        let mut cap = [0i32; NB_EBANDS];
        let mut offsets = [0i32; NB_EBANDS];
        init_caps(&mut cap, lm, c_stream);

        if self.lfe {
            // Focus available PVQ bits into bands 0..2 (0-400 Hz) via standard RFC 6716 dynalloc.
            offsets[0] = 8;
            if self.end > 1 {
                offsets[1] = 2;
            }
        } else if effective_bytes > 50 && lm >= 1 {
            let (t1, t2) = if lm <= 1 { (3.0f32, 5.0f32) } else { (2.0f32, 4.0f32) };
            for i in (self.start + 1)..(self.end - 1) {
                let mut d2 = 2.0 * band_log_e[i] - band_log_e[i - 1] - band_log_e[i + 1];
                if c_stream == 2 {
                    d2 = 0.5
                        * (d2 + 2.0 * band_log_e[i + NB_EBANDS]
                            - band_log_e[i - 1 + NB_EBANDS]
                            - band_log_e[i + 1 + NB_EBANDS]);
                }
                if d2 > t1 {
                    offsets[i] += 1;
                }
                if d2 > t2 {
                    offsets[i] += 1;
                }
            }
        }

        let mut dynalloc_logp = 6u32;
        let total_bits_frac = total_bits << BITRES;
        let mut total_boost = 0i32;
        let mut tell_frac = enc.tell_frac();
        for i in self.start..self.end {
            let width = ((c_stream * (EBANDS[i + 1] - EBANDS[i])) << lm) as i32;
            let quanta = (width << BITRES).min((6 << BITRES).max(width));
            let mut loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            let mut j = 0i32;
            while tell_frac + ((loop_logp as i32) << BITRES) < total_bits_frac - total_boost && boost < cap[i] {
                let flag = j < offsets[i];
                enc.enc_bit_logp(i32::from(flag), loop_logp);
                tell_frac = enc.tell_frac();
                if !flag {
                    break;
                }
                boost += quanta;
                total_boost += quanta;
                loop_logp = 1;
                j += 1;
            }
            if j > 0 {
                dynalloc_logp = (dynalloc_logp - 1).max(2);
            }
            offsets[i] = boost;
        }

        // Allocation trim (spectral tilt + stereo correlation).
        // RFC 6716 §4.3.2.2: when omitted due to bit budget, decoder defaults to 5.
        let mut alloc_trim = 5i32;
        if tell_frac + (6 << BITRES) <= total_bits_frac - total_boost {
            if self.lfe {
                alloc_trim = 0;
            } else {
                alloc_trim = alloc_trim_analysis(&self.x_norm[..c_stream * n], &band_log_e, self.end, lm, c_stream, n);
            }
            enc.enc_icdf(alloc_trim as usize, &TRIM_ICDF, 7);
            tell_frac = enc.tell_frac();
        }

        // VBR / CVBR target size selection (`ec_enc_shrink`).
        if vbr_rate > 0 {
            let lm_diff = MAX_LM - lm;
            let mut target = vbr_rate + (self.vbr_offset >> lm_diff) - ((40 * (c_stream as i32) + 20) << BITRES);

            if short_blocks != 0 || tf_sum < -2 * ((self.end - self.start) as i32) {
                target = 7 * target / 4;
            } else if tf_sum < -((self.end - self.start) as i32) {
                target = 3 * target / 2;
            } else if m > 1 {
                target -= (target + 14) / 28;
            }

            target += tell_frac;

            let min_allowed = (((tell_frac + total_boost + (1 << (BITRES + 3)) - 1) >> (BITRES + 3)) + 2
                - nb_filled_bytes as i32)
                .max(2);
            let mut nb_avail = (target + (1 << (BITRES + 2))) >> (BITRES + 3);
            nb_avail = nb_avail.max(min_allowed);
            nb_avail = (nb_avail + nb_filled_bytes as i32).min(nb_compressed_bytes as i32) - nb_filled_bytes as i32;

            let mut delta = target - vbr_rate;
            let mut target_bits = nb_avail << (BITRES + 3);
            if silence {
                nb_avail = 2;
                target_bits = 2 * (8 << BITRES);
                delta = 0;
            }

            let alpha = if self.vbr_count < 970 {
                self.vbr_count += 1;
                1.0 / ((self.vbr_count + 20) as f32)
            } else {
                0.001
            };

            if self.constrained_vbr {
                self.vbr_reservoir += target_bits - vbr_rate;
            }
            self.vbr_drift += (alpha * (((delta << lm_diff) - self.vbr_offset - self.vbr_drift) as f32)) as i32;
            self.vbr_offset = -self.vbr_drift;

            if self.constrained_vbr && self.vbr_reservoir < 0 {
                let adjust = (-self.vbr_reservoir) / (8 << BITRES);
                if !silence {
                    nb_avail += adjust;
                }
                self.vbr_reservoir = 0;
            }

            nb_compressed_bytes = nb_compressed_bytes.min((nb_avail + nb_filled_bytes as i32) as usize);
            enc.shrink(nb_compressed_bytes);
        }

        // Stereo intensity cutoff and dual-stereo decision.
        let mut intensity = 0usize;
        let mut dual_stereo = 0i32;
        if c_stream == 2 {
            if lm != 0 {
                dual_stereo = i32::from(stereo_analysis(&self.x_norm[..2 * n], lm, n));
            }
            let effective_rate = (2 * (((8 * effective_bytes as i32) - 80) >> lm)) / 5;
            intensity = if effective_rate < 35 {
                8
            } else if effective_rate < 50 {
                12
            } else if effective_rate < 68 {
                16
            } else if effective_rate < 84 {
                18
            } else if effective_rate < 102 {
                19
            } else if effective_rate < 130 {
                20
            } else {
                100
            };
            intensity = intensity.clamp(self.start, self.end);
        }

        // Bit allocation (shared bit-exact routine with decoder).
        let mut balance = 0i32;
        let mut pulses = [0i32; NB_EBANDS];
        let mut fine_quant = [0i32; NB_EBANDS];
        let mut fine_priority = [0i32; NB_EBANDS];

        let mut bits = (((nb_compressed_bytes as i32) * 8) << BITRES) - enc.tell_frac() - 1;
        let anti_collapse_rsv = if is_transient && lm >= 2 && bits >= (((lm + 2) as i32) << BITRES) {
            1 << BITRES
        } else {
            0
        };
        bits -= anti_collapse_rsv;

        let coded_bands = {
            let mut ec = EntropyCoder::Encode(&mut enc);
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
                self.last_coded_bands,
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
        self.last_coded_bands = coded_bands;

        // Fine energy quantization.
        quant_fine_energy(
            self.start,
            self.end,
            &mut self.old_band_e,
            &mut error,
            &fine_quant,
            &mut enc,
            c_stream,
        );

        // PVQ band shape coding.
        let mut collapse_masks = [0u8; 2 * NB_EBANDS];
        {
            let (x0, x1) = self.x_norm.split_at_mut(n);
            let y_opt = if c_stream == 2 { Some(&mut x1[..n]) } else { None };
            let mut ec = EntropyCoder::Encode(&mut enc);
            quant_all_bands_with_scratch(
                self.start,
                self.end,
                &mut x0[..n],
                y_opt,
                &mut collapse_masks[..c_stream * NB_EBANDS],
                Some(&band_e),
                &pulses,
                short_blocks,
                self.spread_decision,
                dual_stereo != 0,
                intensity,
                &tf_res,
                (nb_compressed_bytes as i32) * (8 << BITRES) - anti_collapse_rsv,
                balance,
                &mut ec,
                lm,
                coded_bands,
                &mut self.rng,
                false,
                false,
                &mut self.bands_scratch,
            );
        }

        // Anti-collapse flag.
        if anti_collapse_rsv > 0 {
            let anti_collapse_on = u32::from(self.consec_transient < 2);
            enc.enc_bits(anti_collapse_on, 1);
        }

        // Final remaining fine energy bits.
        quant_energy_finalise(
            self.start,
            self.end,
            &mut self.old_band_e,
            &error,
            &fine_quant,
            &fine_priority,
            (nb_compressed_bytes as i32) * 8 - enc.tell(),
            &mut enc,
            c_stream,
        );

        if silence {
            self.old_band_e[..c_stream * NB_EBANDS].fill(-28.0);
        }

        // Update persistent state for next frame.
        self.prefilter_period = pitch_index;
        self.prefilter_gain = gain1;
        self.prefilter_tapset = prefilter_tapset;

        if cc == 2 && c_stream == 1 {
            let (e0, e1) = self.old_band_e.split_at_mut(NB_EBANDS);
            e1.copy_from_slice(e0);
        }

        if !is_transient {
            self.old_log_e2 = self.old_log_e;
            self.old_log_e = self.old_band_e;
        } else {
            for i in 0..cc * NB_EBANDS {
                self.old_log_e[i] = self.old_log_e[i].min(self.old_band_e[i]);
            }
        }
        for c in 0..cc {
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

        if is_transient {
            self.consec_transient += 1;
        } else {
            self.consec_transient = 0;
        }

        self.rng = enc.rng();
        enc.done();

        if enc.error() {
            return Err(Error::InternalError);
        }
        Ok(nb_compressed_bytes)
    }
}

/// High-pass transient detector (`transient_analysis`, RFC 6716 §5.3.1).
/// Runs per channel and takes the max peak per 60-sample sub-block so out-of-phase
/// stereo transients cannot cancel.
fn transient_analysis(input: &[f32], len: usize, channels: usize) -> bool {
    const BLOCK: usize = OVERLAP / 2; // 60 samples (1.25 ms)
    let n_bins = len / BLOCK;
    debug_assert!(len <= MAX_FRAME_SAMPLES + OVERLAP && n_bins <= 18);

    let mut bins = [0.0f32; 18];

    if channels == 2 {
        let ch0 = &input[..len];
        let ch1 = &input[len..2 * len];
        let mut mem0_0 = 0.0f32;
        let mut mem1_0 = 0.0f32;
        let mut mem0_1 = 0.0f32;
        let mut mem1_1 = 0.0f32;
        for (bi, bin) in bins.iter_mut().take(n_bins).enumerate() {
            let base = bi * BLOCK;
            let start = if bi == 0 { 12.min(BLOCK) } else { 0 };
            for j in 0..start {
                let x0 = ch0[base + j];
                let y0 = mem0_0 + x0;
                mem0_0 = mem1_0 + y0 - 2.0 * x0;
                mem1_0 = x0 - 0.5 * y0;
                let x1 = ch1[base + j];
                let y1 = mem0_1 + x1;
                mem0_1 = mem1_1 + y1 - 2.0 * x1;
                mem1_1 = x1 - 0.5 * y1;
            }
            let mut max_abs = 0.0f32;
            for j in start..BLOCK {
                let x0 = ch0[base + j];
                let y0 = mem0_0 + x0;
                mem0_0 = mem1_0 + y0 - 2.0 * x0;
                mem1_0 = x0 - 0.5 * y0;
                let x1 = ch1[base + j];
                let y1 = mem0_1 + x1;
                mem0_1 = mem1_1 + y1 - 2.0 * x1;
                mem1_1 = x1 - 0.5 * y1;
                max_abs = max_abs.max(y0.abs()).max(y1.abs());
            }
            *bin = max_abs;
        }
    } else {
        let ch = &input[..len];
        let mut mem0 = 0.0f32;
        let mut mem1 = 0.0f32;
        for (bi, bin) in bins.iter_mut().take(n_bins).enumerate() {
            let base = bi * BLOCK;
            let start = if bi == 0 { 12.min(BLOCK) } else { 0 };
            for j in 0..start {
                let x = ch[base + j];
                let y = mem0 + x;
                mem0 = mem1 + y - 2.0 * x;
                mem1 = x - 0.5 * y;
            }
            let mut max_abs = 0.0f32;
            for j in start..BLOCK {
                let x = ch[base + j];
                let y = mem0 + x;
                mem0 = mem1 + y - 2.0 * x;
                mem1 = x - 0.5 * y;
                max_abs = max_abs.max(y.abs());
            }
            *bin = max_abs;
        }
    }

    let mut is_transient = false;
    for i in 0..n_bins {
        let bi = bins[i];
        let t1 = 0.15 * bi;
        let t2 = 0.40 * bi;
        let t3 = 0.15 * bi;

        let mut conseq = 0usize;
        for &bj in &bins[..i] {
            if bj < t1 {
                conseq += 1;
            }
            if bj < t2 {
                conseq += 1;
            } else {
                conseq = 0;
            }
        }
        if conseq >= 3 {
            is_transient = true;
        }

        conseq = 0;
        for &bj in &bins[i + 1..n_bins] {
            if bj < t3 {
                conseq += 1;
            } else {
                conseq = 0;
            }
        }
        if conseq >= 7 {
            is_transient = true;
        }
    }
    is_transient
}

fn l1_metric(tmp: &[f32], n: usize, lm: usize, width: usize) -> f32 {
    const SQRT_M_1: [f32; 4] = [1.0, std::f32::consts::FRAC_1_SQRT_2, 0.5, 0.353_553_39];
    let groups = 1usize << lm;
    let per_group = n >> lm;
    let mut l1 = 0.0f32;
    for i in 0..groups {
        let mut l2 = 0.0f32;
        for j in 0..per_group {
            let v = tmp[(j << lm) + i];
            l2 += v * v;
        }
        l1 += l2.sqrt();
    }
    l1 *= SQRT_M_1[lm];
    let bias = match width {
        1 => 0.12 * (lm as f32),
        2 => 0.05 * (lm as f32),
        _ => 0.02 * (lm as f32),
    };
    l1 + bias * l1
}

/// Viterbi time-frequency resolution analysis (`tf_analysis`, RFC 6716 §5.3.4).
#[allow(clippy::too_many_arguments)]
fn tf_analysis(
    len: usize,
    channels: usize,
    is_transient: bool,
    tf_res: &mut [i32; NB_EBANDS],
    nb_compressed_bytes: usize,
    x: &[f32],
    n0: usize,
    lm: usize,
    tf_sum: &mut i32,
) -> usize {
    if nb_compressed_bytes < 15 * channels {
        *tf_sum = 0;
        for slot in tf_res.iter_mut().take(len) {
            *slot = i32::from(is_transient);
        }
        return 0;
    }
    let lambda = if nb_compressed_bytes < 40 {
        12
    } else if nb_compressed_bytes < 60 {
        6
    } else if nb_compressed_bytes < 100 {
        4
    } else {
        3
    };

    let mut metric = [0i32; NB_EBANDS];
    let mut path0 = [0i32; NB_EBANDS];
    let mut path1 = [0i32; NB_EBANDS];
    let mut tmp = [0.0f32; 176];

    *tf_sum = 0;
    for (i, metric_slot) in metric.iter_mut().take(len).enumerate() {
        let b_start = EBANDS[i] << lm;
        let n = (EBANDS[i + 1] - EBANDS[i]) << lm;
        tmp[..n].copy_from_slice(&x[b_start..b_start + n]);
        if channels == 2 {
            for j in 0..n {
                tmp[j] += x[n0 + b_start + j];
            }
        }
        let width = n >> lm;
        let mut best_l1 = l1_metric(&tmp[..n], n, if is_transient { lm } else { 0 }, width);
        let mut best_level = 0i32;
        for k in 0..lm {
            let b = if is_transient { lm - k - 1 } else { k + 1 };
            if is_transient {
                haar1(&mut tmp[..n], n >> (lm - k), 1 << (lm - k));
            } else {
                haar1(&mut tmp[..n], n >> k, 1 << k);
            }
            let l1 = l1_metric(&tmp[..n], n, b, width);
            if l1 < best_l1 {
                best_l1 = l1;
                best_level = (k + 1) as i32;
            }
        }
        *metric_slot = if is_transient { best_level } else { -best_level };
        *tf_sum += *metric_slot;
    }

    let tf_select = 0usize;
    let tr = usize::from(is_transient);
    let mut cost0 = 0i32;
    let mut cost1 = if is_transient { 0 } else { lambda };

    for i in 1..len {
        let (curr0, p0) = if cost0 < cost1 + lambda {
            (cost0, 0)
        } else {
            (cost1 + lambda, 1)
        };
        path0[i] = p0;

        let (curr1, p1) = if cost0 + lambda < cost1 {
            (cost0 + lambda, 0)
        } else {
            (cost1, 1)
        };
        path1[i] = p1;

        cost0 = curr0 + (metric[i] - TF_SELECT_TABLE[lm][4 * tr + 2 * tf_select]).abs();
        cost1 = curr1 + (metric[i] - TF_SELECT_TABLE[lm][4 * tr + 2 * tf_select + 1]).abs();
    }

    tf_res[len - 1] = i32::from(cost0 >= cost1);
    for i in (0..len - 1).rev() {
        tf_res[i] = if tf_res[i + 1] == 1 { path1[i + 1] } else { path0[i + 1] };
    }
    tf_select
}

/// Encodes TF decisions into the range coder (`tf_encode`, RFC 6716 §5.3.4).
fn tf_encode(
    start: usize,
    end: usize,
    is_transient: bool,
    tf_res: &mut [i32; NB_EBANDS],
    lm: usize,
    mut tf_select: usize,
    enc: &mut RangeEncoder<'_>,
) {
    let mut budget = (enc.storage() * 8) as i32;
    let mut tell = enc.tell();
    let mut logp = if is_transient { 2u32 } else { 4u32 };
    let tf_select_rsv = lm > 0 && tell + (logp as i32) < budget;
    if tf_select_rsv {
        budget -= 1;
    }
    let mut curr = 0i32;
    let mut tf_changed = 0usize;
    for slot in tf_res.iter_mut().take(end).skip(start) {
        if tell + (logp as i32) <= budget {
            enc.enc_bit_logp(*slot ^ curr, logp);
            tell = enc.tell();
            curr = *slot;
            tf_changed |= curr as usize;
        } else {
            *slot = curr;
        }
        logp = if is_transient { 4 } else { 5 };
    }
    let tr = usize::from(is_transient);
    if tf_select_rsv && TF_SELECT_TABLE[lm][4 * tr + tf_changed] != TF_SELECT_TABLE[lm][4 * tr + 2 + tf_changed] {
        enc.enc_bit_logp(tf_select as i32, 1);
    } else {
        tf_select = 0;
    }
    for slot in tf_res.iter_mut().take(end).skip(start) {
        *slot = TF_SELECT_TABLE[lm][4 * tr + 2 * tf_select + (*slot as usize)];
    }
}

/// Spectral tilt + low-band stereo correlation allocation trim (`alloc_trim_analysis`).
fn alloc_trim_analysis(x: &[f32], band_log_e: &[f32], end: usize, lm: usize, channels: usize, n0: usize) -> i32 {
    let mut trim_index = 5i32;
    if channels == 2 {
        let len = EBANDS[8] << lm;
        let sum = 0.125 * crate::simd::inner_prod(&x[..len], &x[n0..n0 + len]);
        if sum > 0.995 {
            trim_index -= 4;
        } else if sum > 0.92 {
            trim_index -= 3;
        } else if sum > 0.85 {
            trim_index -= 2;
        } else if sum > 0.80 {
            trim_index -= 1;
        }
    }

    if end > 1 {
        let mut diff = 0.0f32;
        for c in 0..channels {
            let base = c * NB_EBANDS;
            for i in 0..(end - 1) {
                diff += band_log_e[base + i] * ((2 + 2 * (i as i32) - (NB_EBANDS as i32)) as f32);
            }
        }
        diff /= (2 * channels * (end - 1)) as f32;
        if diff > 2.0 {
            trim_index -= 1;
        }
        if diff > 8.0 {
            trim_index -= 1;
        }
        if diff < -4.0 {
            trim_index += 1;
        }
        if diff < -10.0 {
            trim_index += 1;
        }
    }

    trim_index.clamp(0, 10)
}

/// L1 mid/side vs left/right stereo entropy heuristic (`stereo_analysis`).
fn stereo_analysis(x: &[f32], lm: usize, n0: usize) -> bool {
    let len = EBANDS[13] << lm;
    let mut sum_lr = 1e-15_f32;
    let mut sum_ms = 1e-15_f32;
    for (&l, &r) in x[..len].iter().zip(x[n0..n0 + len].iter()) {
        let m = l + r;
        let s = l - r;
        sum_lr += l.abs() + r.abs();
        sum_ms += m.abs() + s.abs();
    }
    sum_ms *= std::f32::consts::FRAC_1_SQRT_2;
    let thetas = if lm <= 1 { 5 } else { 13 };
    let bins = (len << 1) as f32;
    (bins + thetas as f32) * sum_ms > bins * sum_lr
}
