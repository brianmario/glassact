//! Unified RFC 6716 §4.5 + RFC 8251 48 kHz Opus decoder supporting all three operating modes
//! (SILK-only, Hybrid, CELT-only), redundancy framing, seamless mode transitions, multi-frame
//! packets, and Packet Loss Concealment with zero steady-state heap allocations (`INV-7`).

#![forbid(unsafe_code)]

use crate::celt_dec::CeltDecoder;
use crate::entcode::RangeDecoder;
use crate::packet::{Bandwidth, CeltFrameSize, MAX_PACKET_SAMPLES_48K, Mode, ParsedPacket, parse_packet};
use crate::silk::dec::{FLAG_DECODE_NORMAL, FLAG_PACKET_LOST, SilkDecControl, SilkDecoder};
use crate::tables::WINDOW120;
use crate::{Error, Result};

const F2_5: usize = 120;
const F5: usize = 240;
const F10: usize = 480;
const F20: usize = 960;
const MAX_SILK_FRAME_SAMPLES: usize = 2880; // 60 ms at 48 kHz

/// Reusable 48 kHz mono/stereo RFC 6716 / RFC 8251 Opus decoder (SILK + Hybrid + CELT)
/// with built-in PLC and zero per-frame heap allocations (`INV-7`).
pub struct OpusDecoder {
    silk: Box<SilkDecoder>,
    celt: Box<CeltDecoder>,
    channels: usize,
    dec_control: SilkDecControl,

    stream_channels: usize,
    bandwidth: Bandwidth,
    mode: Mode,
    prev_mode: Option<Mode>,
    frame_size: usize,
    prev_redundancy: bool,
    range_final: u32,

    // Reusable per-frame scratch buffers (allocated once in `new`, zero churn in steady state).
    pcm_silk: [i16; MAX_SILK_FRAME_SAMPLES * 2],
    redundant_audio: [f32; F5 * 2],
}

impl OpusDecoder {
    /// Creates a new 48 kHz Opus decoder (`channels` must be `1` or `2`).
    pub fn new(channels: usize) -> Result<Self> {
        if channels != 1 && channels != 2 {
            return Err(Error::InvalidArgument);
        }
        let mut dec = Self {
            silk: Box::new(SilkDecoder::new()),
            celt: Box::new(CeltDecoder::new(channels)?),
            channels,
            dec_control: SilkDecControl::new(channels),
            stream_channels: channels,
            bandwidth: Bandwidth::Fullband,
            mode: Mode::CeltOnly,
            prev_mode: None,
            frame_size: F2_5,
            prev_redundancy: false,
            range_final: 0,
            pcm_silk: [0; MAX_SILK_FRAME_SAMPLES * 2],
            redundant_audio: [0.0; F5 * 2],
        };
        dec.reset();
        Ok(dec)
    }

    /// Resets all dynamic decoder state (`OPUS_RESET_STATE`).
    pub fn reset(&mut self) {
        self.silk.reset();
        self.celt.reset();
        self.dec_control = SilkDecControl::new(self.channels);
        self.stream_channels = self.channels;
        self.bandwidth = Bandwidth::Fullband;
        self.mode = Mode::CeltOnly;
        self.prev_mode = None;
        self.frame_size = F2_5;
        self.prev_redundancy = false;
        self.range_final = 0;
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Final range coder state after the most recent decoded packet (`OPUS_GET_FINAL_RANGE`).
    #[inline]
    pub fn final_range(&self) -> u32 {
        self.range_final
    }

    /// Last decoded bandwidth (`OPUS_GET_BANDWIDTH`).
    #[inline]
    pub fn bandwidth(&self) -> Bandwidth {
        self.bandwidth
    }

    /// Last decoded pitch period at 48 kHz (`OPUS_GET_PITCH`).
    #[inline]
    pub fn pitch(&self) -> usize {
        if self.prev_mode == Some(Mode::CeltOnly) {
            self.celt.pitch()
        } else {
            self.dec_control.prev_pitch_lag.max(0) as usize
        }
    }

    /// Decodes a complete RFC 6716 / RFC 8251 Opus packet (SILK, Hybrid, or CELT, single or
    /// multi-frame), or conceals a lost packet when `packet` is `None` or empty, into interleaved
    /// 48 kHz `f32` PCM (`pcm.len() >= frame_samples * channels`).
    ///
    /// Returns the number of decoded samples per channel.
    pub fn decode_packet(&mut self, packet: Option<&[u8]>, pcm: &mut [f32], frame_samples: usize) -> Result<usize> {
        let Some(bytes) = packet.filter(|b| !b.is_empty()) else {
            if frame_samples < F2_5 || !frame_samples.is_multiple_of(F2_5) || frame_samples > MAX_PACKET_SAMPLES_48K {
                return Err(Error::InvalidArgument);
            }
            if pcm.len() < frame_samples * self.channels {
                return Err(Error::BufferTooSmall);
            }
            let n = self.decode_frame(None, pcm, frame_samples)?;
            self.range_final = 0;
            return Ok(n);
        };

        let parsed = parse_packet(bytes)?;
        self.decode_parsed_packet(&parsed, pcm, frame_samples)
    }

    /// Decodes a pre-parsed Opus packet (including self-delimiting substreams inside an
    /// RFC 7845 multistream packet) into interleaved 48 kHz `f32` PCM.
    pub(crate) fn decode_parsed_packet(
        &mut self,
        parsed: &ParsedPacket<'_>,
        pcm: &mut [f32],
        frame_samples: usize,
    ) -> Result<usize> {
        let total_samples = parsed.total_samples_48k();
        if total_samples > frame_samples || pcm.len() < total_samples * self.channels {
            return Err(Error::BufferTooSmall);
        }

        self.mode = parsed.toc.mode;
        self.bandwidth = parsed.toc.bandwidth;
        self.frame_size = parsed.toc.samples_per_frame_48k;
        self.stream_channels = parsed.toc.channels();

        let mut offset = 0usize;
        for &frame in parsed.frame_slices() {
            let out_slice = &mut pcm[offset * self.channels..];
            let decoded = self.decode_frame(Some(frame), out_slice, frame_samples - offset)?;
            offset += decoded;
        }
        Ok(offset)
    }

    /// Decodes a single Opus frame or conceals a lost frame (`opus_decode_frame`, RFC 6716 §4.5).
    fn decode_frame(&mut self, mut data: Option<&[u8]>, pcm: &mut [f32], mut frame_size: usize) -> Result<usize> {
        let cc = self.channels;
        if frame_size < F2_5 {
            return Err(Error::BufferTooSmall);
        }

        // Payloads of 0 or 1 bytes (excluding TOC) trigger PLC/DTX; cap to the TOC frame size.
        if let Some(bytes) = data
            && bytes.len() <= 1
        {
            data = None;
            frame_size = frame_size.min(self.frame_size);
        }

        let (audiosize, mode, mut dec) = if let Some(bytes) = data {
            (self.frame_size, self.mode, Some(RangeDecoder::new(bytes)))
        } else {
            let Some(prev) = self.prev_mode else {
                pcm[..frame_size * cc].fill(0.0);
                self.range_final = 0;
                return Ok(frame_size);
            };
            (frame_size, prev, None)
        };

        // For CELT / Hybrid PLC exceeding 20 ms, or non-standard PLC durations, split into valid CELT chunks.
        if data.is_none() && mode != Mode::SilkOnly && CeltFrameSize::from_samples_48k(frame_size).is_none() {
            let mut nb_samples = 0usize;
            while nb_samples < frame_size {
                let rem = frame_size - nb_samples;
                let chunk = if rem >= F20 {
                    F20
                } else if rem >= F10 {
                    F10
                } else if rem >= F5 {
                    F5
                } else {
                    F2_5
                };
                let ret = self.decode_frame(None, &mut pcm[nb_samples * cc..], chunk)?;
                if ret != chunk {
                    return Err(Error::InternalError);
                }
                nb_samples += ret;
            }
            self.range_final = 0;
            return Ok(frame_size);
        }

        // For SILK-only PLC of durations > 60 ms or non-10/20/40/60 ms multiples (e.g., 30 ms), split cleanly.
        if data.is_none() && mode == Mode::SilkOnly && frame_size > MAX_SILK_FRAME_SAMPLES {
            let mut nb_samples = 0usize;
            while nb_samples < frame_size {
                let rem = frame_size - nb_samples;
                let chunk = rem.min(F20);
                let ret = self.decode_frame(None, &mut pcm[nb_samples * cc..], chunk)?;
                nb_samples += ret;
            }
            self.range_final = 0;
            return Ok(frame_size);
        }

        let mut pcm_transition = [0.0f32; F5 * 2];
        let mut transition = false;
        if data.is_some()
            && let Some(prev) = self.prev_mode
            && ((mode == Mode::CeltOnly && prev != Mode::CeltOnly && !self.prev_redundancy)
                || (mode != Mode::CeltOnly && prev == Mode::CeltOnly))
        {
            transition = true;
            if mode == Mode::CeltOnly {
                let trans_len = F5.min(audiosize);
                let _ = self.decode_frame(None, &mut pcm_transition, trans_len)?;
            }
        }

        if audiosize > frame_size {
            return Err(Error::BufferTooSmall);
        }
        frame_size = audiosize;
        if pcm.len() < frame_size * cc {
            return Err(Error::BufferTooSmall);
        }

        // --- SILK processing ---
        if mode != Mode::CeltOnly {
            if self.prev_mode == Some(Mode::CeltOnly) {
                self.silk.reset();
            }

            // SILK PLC cannot produce frames shorter than 10 ms (480 samples).
            let payload_ms = match audiosize {
                0..=F10 => 10,
                F20 => 20,
                1920 => 40,
                2880 => 60,
                _ => 10,
            };
            self.dec_control.payload_size_ms = payload_ms;

            if data.is_some() {
                self.dec_control.n_channels_internal = self.stream_channels;
                self.dec_control.internal_sample_rate = if mode == Mode::SilkOnly {
                    match self.bandwidth {
                        Bandwidth::Narrowband => 8000,
                        Bandwidth::Mediumband => 12000,
                        _ => 16000,
                    }
                } else {
                    16000
                };
            }

            let lost_flag = if data.is_none() {
                FLAG_PACKET_LOST
            } else {
                FLAG_DECODE_NORMAL
            };
            let mut decoded_samples = 0usize;
            while decoded_samples < frame_size {
                let first_frame = decoded_samples == 0;
                match self.silk.decode(
                    &mut self.dec_control,
                    lost_flag,
                    first_frame,
                    dec.as_mut(),
                    &mut self.pcm_silk[decoded_samples * cc..],
                ) {
                    Ok(silk_frame_size) => {
                        decoded_samples += silk_frame_size;
                    }
                    Err(_) if lost_flag != FLAG_DECODE_NORMAL => {
                        self.pcm_silk[decoded_samples * cc..frame_size * cc].fill(0);
                        decoded_samples = frame_size;
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        // --- Redundancy signaling (RFC 6716 §4.5.1.3) ---
        let mut start_band = 0usize;
        let mut redundancy = false;
        let mut redundancy_bytes = 0usize;
        let mut celt_to_silk = false;
        let mut redundant_rng = 0u32;
        let mut effective_len = data.map_or(0, |b| b.len());

        if mode != Mode::CeltOnly {
            if let (Some(_), Some(rd)) = (data, dec.as_mut()) {
                let thresh = 17 + if mode == Mode::Hybrid { 20 } else { 0 };
                if rd.tell() + thresh <= (effective_len as i32) * 8 {
                    redundancy = if mode == Mode::Hybrid {
                        rd.dec_bit_logp(12) != 0
                    } else {
                        true
                    };
                    if redundancy {
                        celt_to_silk = rd.dec_bit_logp(1) != 0;
                        redundancy_bytes = if mode == Mode::Hybrid {
                            rd.dec_uint(256) as usize + 2
                        } else {
                            let used_bytes = ((rd.tell() + 7) >> 3).max(0) as usize;
                            effective_len.saturating_sub(used_bytes)
                        };
                        if redundancy_bytes > effective_len {
                            effective_len = 0;
                            redundancy_bytes = 0;
                            redundancy = false;
                        } else {
                            effective_len -= redundancy_bytes;
                            if (effective_len as i32) * 8 < rd.tell() {
                                effective_len = 0;
                                redundancy_bytes = 0;
                                redundancy = false;
                            } else {
                                rd.shrink_storage(effective_len);
                            }
                        }
                    }
                }
            }
            start_band = 17;
        }

        self.celt.set_end_band(self.bandwidth.celt_end_band());
        self.celt.set_stream_channels(self.stream_channels);

        if redundancy {
            transition = false;
        }

        if transition && mode != Mode::CeltOnly {
            let trans_len = F5.min(audiosize);
            let _ = self.decode_frame(None, &mut pcm_transition, trans_len)?;
        }

        // 5 ms redundant CELT frame for CELT -> SILK/Hybrid.
        if redundancy
            && celt_to_silk
            && let Some(bytes) = data
        {
            self.celt.set_start_band(0);
            let red_slice = &bytes[effective_len..effective_len + redundancy_bytes];
            let _ = self.celt.decode_celt_frame_with_ec(
                Some(red_slice),
                redundancy_bytes,
                CeltFrameSize::Ms5,
                &mut self.redundant_audio,
                None,
            );
            redundant_rng = self.celt.final_range();
        }

        // MUST be set after PLC / CELT->SILK redundancy.
        self.celt.set_start_band(start_band);

        // --- CELT processing & SILK/CELT output combine ---
        const SCALE: f32 = 1.0 / 32768.0;
        let total_samples = frame_size * cc;
        if mode != Mode::SilkOnly {
            let celt_fs = CeltFrameSize::from_samples_48k(F20.min(frame_size)).ok_or(Error::InvalidArgument)?;
            if self.prev_mode.is_some() && self.prev_mode != Some(mode) && !self.prev_redundancy {
                self.celt.reset();
            }
            self.celt
                .decode_celt_frame_with_ec(data, effective_len, celt_fs, pcm, dec.as_mut())?;
            if mode == Mode::Hybrid {
                for (dst, &s) in pcm[..total_samples]
                    .iter_mut()
                    .zip(self.pcm_silk[..total_samples].iter())
                {
                    *dst += SCALE * (s as f32);
                }
            }
        } else {
            // Hybrid -> SILK fade-out via a 2.5 ms CELT silence frame on the opening 2.5 ms.
            let need_fade =
                self.prev_mode == Some(Mode::Hybrid) && !(redundancy && celt_to_silk && self.prev_redundancy);
            if need_fade {
                const SILENCE: [u8; 2] = [0xFF, 0xFF];
                self.celt.set_start_band(0);
                let _ = self
                    .celt
                    .decode_celt_frame_with_ec(Some(&SILENCE), 2, CeltFrameSize::Ms2_5, pcm, None);
                let fade_samples = (F2_5 * cc).min(total_samples);
                for (dst, &s) in pcm[..fade_samples].iter_mut().zip(self.pcm_silk[..fade_samples].iter()) {
                    *dst += SCALE * (s as f32);
                }
                for (dst, &s) in pcm[fade_samples..total_samples]
                    .iter_mut()
                    .zip(self.pcm_silk[fade_samples..total_samples].iter())
                {
                    *dst = SCALE * (s as f32);
                }
            } else {
                for (dst, &s) in pcm[..total_samples]
                    .iter_mut()
                    .zip(self.pcm_silk[..total_samples].iter())
                {
                    *dst = SCALE * (s as f32);
                }
            }
        }

        // 5 ms redundant CELT frame for SILK/Hybrid -> CELT.
        if redundancy
            && !celt_to_silk
            && let Some(bytes) = data
        {
            self.celt.reset();
            self.celt.set_start_band(0);
            let red_slice = &bytes[effective_len..effective_len + redundancy_bytes];
            let _ = self.celt.decode_celt_frame_with_ec(
                Some(red_slice),
                redundancy_bytes,
                CeltFrameSize::Ms5,
                &mut self.redundant_audio,
                None,
            );
            redundant_rng = self.celt.final_range();
            smooth_fade_into_first(
                &mut pcm[(frame_size - F2_5) * cc..frame_size * cc],
                &self.redundant_audio[F2_5 * cc..F5 * cc],
                F2_5,
                cc,
            );
        }

        if redundancy && celt_to_silk {
            pcm[..F2_5 * cc].copy_from_slice(&self.redundant_audio[..F2_5 * cc]);
            smooth_fade_into_second(
                &self.redundant_audio[F2_5 * cc..F5 * cc],
                &mut pcm[F2_5 * cc..F5 * cc],
                F2_5,
                cc,
            );
        }

        if transition {
            if audiosize >= F5 {
                pcm[..F2_5 * cc].copy_from_slice(&pcm_transition[..F2_5 * cc]);
                smooth_fade_into_second(
                    &pcm_transition[F2_5 * cc..F5 * cc],
                    &mut pcm[F2_5 * cc..F5 * cc],
                    F2_5,
                    cc,
                );
            } else {
                smooth_fade_into_second(&pcm_transition[..F2_5 * cc], &mut pcm[..F2_5 * cc], F2_5, cc);
            }
        }

        if effective_len <= 1 {
            self.range_final = 0;
        } else if let Some(rd) = dec.as_ref() {
            self.range_final = rd.rng() ^ redundant_rng;
        } else {
            self.range_final = 0;
        }

        self.prev_mode = Some(mode);
        self.prev_redundancy = redundancy && !celt_to_silk;
        Ok(audiosize)
    }
}

/// Cross-fades `in1` -> `in2` over `overlap` samples using squared CELT window, writing into `in1`.
#[inline]
fn smooth_fade_into_first(in1: &mut [f32], in2: &[f32], overlap: usize, channels: usize) {
    for (i, &win) in WINDOW120.iter().enumerate().take(overlap) {
        let w = win * win;
        let one_minus_w = 1.0 - w;
        for c in 0..channels {
            let idx = i * channels + c;
            in1[idx] = one_minus_w * in1[idx] + w * in2[idx];
        }
    }
}

/// Cross-fades `in1` -> `in2` over `overlap` samples using squared CELT window, writing into `in2`.
#[inline]
fn smooth_fade_into_second(in1: &[f32], in2: &mut [f32], overlap: usize, channels: usize) {
    for (i, &win) in WINDOW120.iter().enumerate().take(overlap) {
        let w = win * win;
        let one_minus_w = 1.0 - w;
        for c in 0..channels {
            let idx = i * channels + c;
            in2[idx] = one_minus_w * in1[idx] + w * in2[idx];
        }
    }
}
