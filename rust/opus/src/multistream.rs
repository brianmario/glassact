//! RFC 7845 §5.1 Opus Multistream encoder & decoder (Mapping Family 1 for 5.1 / 7.1
//! surround and general channel mappings) built on `CeltEncoder` and `OpusDecoder`,
//! with zero steady-state heap allocations (`INV-7`).

#![forbid(unsafe_code)]

use crate::packet::{
    Bandwidth, CeltFrameSize, MAX_FRAME_BYTES, MAX_PACKET_SAMPLES_48K, encode_frame_length, parse_packet,
    parse_self_delimited_packet,
};
use crate::{CeltEncoder, Error, OpusDecoder, Result};

const MAX_ENC_FRAME_SAMPLES: usize = 960; // 20 ms at 48 kHz
const F2_5: usize = 120;

/// RFC 7845 §5.1.1.2 Channel Mapping Family 1 standard surround presets (Vorbis order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurroundLayout {
    /// 2.0 Stereo (`FL, FR`): 1 stream, 1 coupled, mapping `[0, 1]`.
    Stereo,
    /// 5.1 Surround (`FL, FC, FR, RL, RR, LFE`): 4 streams, 2 coupled, mapping `[0, 4, 1, 2, 3, 5]`.
    Surround51,
    /// 7.1 Surround (`FL, FC, FR, SL, SR, RL, RR, LFE`): 5 streams, 3 coupled, mapping `[0, 6, 1, 2, 3, 4, 5, 7]`.
    Surround71,
}

impl SurroundLayout {
    pub const fn channels(self) -> usize {
        match self {
            Self::Stereo => 2,
            Self::Surround51 => 6,
            Self::Surround71 => 8,
        }
    }

    pub const fn streams(self) -> usize {
        match self {
            Self::Stereo => 1,
            Self::Surround51 => 4,
            Self::Surround71 => 5,
        }
    }

    pub const fn coupled_streams(self) -> usize {
        match self {
            Self::Stereo => 1,
            Self::Surround51 => 2,
            Self::Surround71 => 3,
        }
    }

    pub const fn mapping(self) -> &'static [u8] {
        match self {
            Self::Stereo => &[0, 1],
            Self::Surround51 => &[0, 4, 1, 2, 3, 5],
            Self::Surround71 => &[0, 6, 1, 2, 3, 4, 5, 7],
        }
    }

    pub const fn lfe_stream(self) -> Option<usize> {
        match self {
            Self::Stereo => None,
            Self::Surround51 => Some(3),
            Self::Surround71 => Some(4),
        }
    }

    pub const fn default_bitrate(self) -> u32 {
        match self {
            Self::Stereo => 96_000,
            Self::Surround51 => 256_000,
            Self::Surround71 => 450_000,
        }
    }
}

fn validate_layout(channels: usize, streams: usize, coupled_streams: usize, mapping: &[u8]) -> Result<()> {
    if channels == 0 || channels > 255 || streams == 0 || streams > 255 {
        return Err(Error::InvalidArgument);
    }
    if coupled_streams > streams || streams + coupled_streams > 255 {
        return Err(Error::InvalidArgument);
    }
    if mapping.len() != channels {
        return Err(Error::InvalidArgument);
    }
    let max_idx = streams + coupled_streams;
    for &m in mapping {
        if m != 255 && (m as usize) >= max_idx {
            return Err(Error::InvalidArgument);
        }
    }
    Ok(())
}

/// Validates an RFC 7845 multistream Opus packet containing `streams` substreams
/// (streams `0..streams-1` self-delimiting, stream `streams-1` regular) with zero
/// heap allocations (`INV-6`, `INV-7`). If `expected_samples_48k` is `Some(n)`,
/// requires every substream to represent exactly `n` samples at 48 kHz.
pub fn validate_multistream_packet(packet: &[u8], streams: usize, expected_samples_48k: Option<usize>) -> bool {
    if streams == 0 || streams > 255 || packet.is_empty() {
        return false;
    }
    let mut pos = 0usize;
    let mut duration: Option<usize> = None;
    for s in 0..streams {
        let slice = &packet[pos..];
        let parsed = if s + 1 < streams {
            match parse_self_delimited_packet(slice) {
                Ok((p, consumed)) => {
                    pos += consumed;
                    p
                }
                Err(_) => return false,
            }
        } else {
            match parse_packet(slice) {
                Ok(p) => {
                    pos = packet.len();
                    p
                }
                Err(_) => return false,
            }
        };
        let total = parsed.total_samples_48k();
        if let Some(exp) = expected_samples_48k
            && total != exp
        {
            return false;
        }
        match duration {
            None => duration = Some(total),
            Some(prev) if prev != total => return false,
            Some(_) => {}
        }
    }
    pos == packet.len()
}

/// Input channel indices feeding one substream encoder.
#[derive(Debug, Clone, Copy)]
enum StreamInput {
    Coupled { left: Option<usize>, right: Option<usize> },
    Uncoupled { ch: Option<usize> },
}

/// Reusable 48 kHz RFC 7845 Multistream CELT encoder (`RESTRICTED_LOWDELAY`,
/// 2.5 ms / 120-sample lookahead) with zero steady-state heap allocations (`INV-7`).
pub struct OpusMultistreamEncoder {
    channels: usize,
    streams: usize,
    coupled_streams: usize,
    lfe_stream: Option<usize>,
    encoders: Vec<CeltEncoder>,
    stream_inputs: Vec<StreamInput>,
    stream_weights: Vec<u32>,
    bitrate: u32,
    bandwidth: Bandwidth,
    rng: u32,
    // Preallocated scratch buffers (allocated once in `new`).
    stream_pcm: Vec<f32>,
    stream_pkt: [u8; 1 + MAX_FRAME_BYTES],
}

impl OpusMultistreamEncoder {
    /// Creates a multistream encoder for an arbitrary RFC 7845 channel layout.
    /// `lfe_stream`, if present, must refer to an uncoupled stream (`>= coupled_streams`).
    pub fn new(
        channels: usize,
        streams: usize,
        coupled_streams: usize,
        mapping: &[u8],
        lfe_stream: Option<usize>,
    ) -> Result<Self> {
        validate_layout(channels, streams, coupled_streams, mapping)?;
        if let Some(lfe) = lfe_stream
            && (lfe < coupled_streams || lfe >= streams)
        {
            return Err(Error::InvalidArgument);
        }

        // Validate encoder mapping uniqueness: each stream-output index may appear at most once.
        let mut seen = [false; 255];
        for &m in mapping {
            if m != 255 {
                let idx = m as usize;
                if seen[idx] {
                    return Err(Error::InvalidArgument);
                }
                seen[idx] = true;
            }
        }

        let mut encoders = Vec::with_capacity(streams);
        let mut stream_inputs = Vec::with_capacity(streams);
        let mut stream_weights = Vec::with_capacity(streams);
        for s in 0..streams {
            if s < coupled_streams {
                let left = mapping.iter().position(|&m| m as usize == 2 * s);
                let right = mapping.iter().position(|&m| m as usize == 2 * s + 1);
                encoders.push(CeltEncoder::new(2)?);
                stream_inputs.push(StreamInput::Coupled { left, right });
                stream_weights.push(16); // 1.6x mono weight for coupled stereo pairs
            } else {
                let ch = mapping.iter().position(|&m| m as usize == s + coupled_streams);
                let mut enc = CeltEncoder::new(1)?;
                if lfe_stream == Some(s) {
                    enc.set_lfe(true);
                    enc.set_bandwidth(Bandwidth::Narrowband);
                    stream_weights.push(0); // LFE gets dedicated low-frequency allocation
                } else {
                    stream_weights.push(10); // 1.0x mono weight
                }
                encoders.push(enc);
                stream_inputs.push(StreamInput::Uncoupled { ch });
            }
        }

        let default_bitrate = ((coupled_streams as u32) * 96_000)
            + ((streams - coupled_streams - usize::from(lfe_stream.is_some())) as u32) * 64_000
            + if lfe_stream.is_some() { 16_000 } else { 0 };

        let mut ms = Self {
            channels,
            streams,
            coupled_streams,
            lfe_stream,
            encoders,
            stream_inputs,
            stream_weights,
            bitrate: default_bitrate.max(6_000),
            bandwidth: Bandwidth::Fullband,
            rng: 0,
            stream_pcm: vec![0.0; MAX_ENC_FRAME_SAMPLES * 2],
            stream_pkt: [0u8; 1 + MAX_FRAME_BYTES],
        };
        ms.apply_bitrate_distribution()?;
        Ok(ms)
    }

    /// Creates a multistream encoder for a standard RFC 7845 Mapping Family 1 layout.
    pub fn new_surround(layout: SurroundLayout) -> Result<Self> {
        let mut ms = Self::new(
            layout.channels(),
            layout.streams(),
            layout.coupled_streams(),
            layout.mapping(),
            layout.lfe_stream(),
        )?;
        ms.set_bitrate(layout.default_bitrate())?;
        Ok(ms)
    }

    pub fn reset(&mut self) {
        for enc in &mut self.encoders {
            enc.reset();
        }
        self.rng = 0;
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[inline]
    pub fn streams(&self) -> usize {
        self.streams
    }

    #[inline]
    pub fn coupled_streams(&self) -> usize {
        self.coupled_streams
    }

    #[inline]
    pub fn lookahead(&self) -> usize {
        self.encoders[0].lookahead()
    }

    /// XOR of all substream final range coder states (`OPUS_GET_FINAL_RANGE`).
    #[inline]
    pub fn final_range(&self) -> u32 {
        self.rng
    }

    #[inline]
    pub fn bitrate(&self) -> u32 {
        self.bitrate
    }

    /// Sets total multistream target bitrate in bits/sec across all substreams.
    pub fn set_bitrate(&mut self, bitrate_bps: u32) -> Result<()> {
        let min_total = (self.streams as u32).saturating_mul(500);
        if bitrate_bps != u32::MAX && bitrate_bps < min_total {
            return Err(Error::InvalidArgument);
        }
        let max_total = (self.channels as u32).saturating_mul(260_000);
        self.bitrate = if bitrate_bps == u32::MAX {
            u32::MAX
        } else {
            bitrate_bps.min(max_total)
        };
        self.apply_bitrate_distribution()
    }

    pub fn set_bandwidth(&mut self, bandwidth: Bandwidth) {
        self.bandwidth = bandwidth;
        for (s, enc) in self.encoders.iter_mut().enumerate() {
            if self.lfe_stream == Some(s) {
                enc.set_bandwidth(Bandwidth::Narrowband);
            } else {
                enc.set_bandwidth(bandwidth);
            }
        }
    }

    pub fn set_vbr(&mut self, vbr: bool) {
        for enc in &mut self.encoders {
            enc.set_vbr(vbr);
        }
    }

    pub fn set_vbr_constraint(&mut self, constrained: bool) {
        for enc in &mut self.encoders {
            enc.set_vbr_constraint(constrained);
        }
    }

    pub fn set_complexity(&mut self, complexity: u32) -> Result<()> {
        if complexity > 10 {
            return Err(Error::InvalidArgument);
        }
        for enc in &mut self.encoders {
            enc.set_complexity(complexity)?;
        }
        Ok(())
    }

    pub fn set_packet_loss_perc(&mut self, loss_perc: u32) -> Result<()> {
        if loss_perc > 100 {
            return Err(Error::InvalidArgument);
        }
        for enc in &mut self.encoders {
            enc.set_packet_loss_perc(loss_perc)?;
        }
        Ok(())
    }

    fn apply_bitrate_distribution(&mut self) -> Result<()> {
        if self.streams == 1 {
            return self.encoders[0].set_bitrate(self.bitrate);
        }
        if self.bitrate == u32::MAX {
            for (s, enc) in self.encoders.iter_mut().enumerate() {
                let target = if self.lfe_stream == Some(s) { 16_000 } else { u32::MAX };
                enc.set_bitrate(target)?;
            }
            return Ok(());
        }

        let has_lfe = self.lfe_stream.is_some();
        let lfe_bps = if has_lfe {
            let max_lfe = (self.bitrate / (self.streams as u32)).max(500);
            (self.bitrate / 16).clamp(8_000, 16_000).min(max_lfe)
        } else {
            0
        };
        let remaining_bps = self.bitrate.saturating_sub(lfe_bps);
        let total_weight: u64 = self.stream_weights.iter().map(|&w| u64::from(w)).sum();

        for (s, enc) in self.encoders.iter_mut().enumerate() {
            let target = if self.lfe_stream == Some(s) {
                lfe_bps
            } else if let Some(share) =
                (u64::from(remaining_bps) * u64::from(self.stream_weights[s])).checked_div(total_weight)
            {
                (share as u32).max(500)
            } else {
                (self.bitrate / (self.streams as u32)).max(500)
            };
            enc.set_bitrate(target)?;
        }
        Ok(())
    }

    /// Encodes one interleaved 48 kHz `f32` multistream frame (`frame_size.samples_48k() * channels`)
    /// into a complete RFC 7845 multistream packet and returns total packet bytes written.
    pub fn encode_packet(&mut self, pcm: &[f32], frame_size: CeltFrameSize, out: &mut [u8]) -> Result<usize> {
        let n = frame_size.samples_48k();
        let cc = self.channels;
        if pcm.len() < n * cc {
            return Err(Error::InvalidArgument);
        }
        // Minimum possible multistream packet: 4 bytes per self-delimiting stream + 3 bytes last stream.
        let min_out = (self.streams - 1) * 4 + 3;
        if out.len() < min_out {
            return Err(Error::BufferTooSmall);
        }

        let mut pos = 0usize;
        let mut rng = 0u32;

        // Remaining bitrate sum across streams `s..streams`, used to cap per-stream buffer
        // proportionally when `out` is tight so later streams are never starved.
        let mut rem_rate_sum: u64 = self
            .encoders
            .iter()
            .map(|e| {
                let r = e.bitrate();
                if r == u32::MAX { 256_000 } else { u64::from(r) }
            })
            .sum();

        for s in 0..self.streams {
            let is_last = s + 1 == self.streams;
            let enc = &mut self.encoders[s];
            let stream_rate = {
                let r = enc.bitrate();
                if r == u32::MAX { 256_000 } else { u64::from(r) }
            };

            // De-interleave stream channels into reusable `stream_pcm`.
            let stream_slice = match self.stream_inputs[s] {
                StreamInput::Coupled { left, right } => {
                    let dst = &mut self.stream_pcm[..n * 2];
                    match (left, right) {
                        (Some(lc), Some(rc)) => {
                            for i in 0..n {
                                let base = i * cc;
                                dst[2 * i] = pcm[base + lc];
                                dst[2 * i + 1] = pcm[base + rc];
                            }
                        }
                        (Some(lc), None) => {
                            for i in 0..n {
                                dst[2 * i] = pcm[i * cc + lc];
                                dst[2 * i + 1] = 0.0;
                            }
                        }
                        (None, Some(rc)) => {
                            for i in 0..n {
                                dst[2 * i] = 0.0;
                                dst[2 * i + 1] = pcm[i * cc + rc];
                            }
                        }
                        (None, None) => dst.fill(0.0),
                    }
                    &self.stream_pcm[..n * 2]
                }
                StreamInput::Uncoupled { ch } => {
                    let dst = &mut self.stream_pcm[..n];
                    if let Some(c) = ch {
                        for i in 0..n {
                            dst[i] = pcm[i * cc + c];
                        }
                    } else {
                        dst.fill(0.0);
                    }
                    &self.stream_pcm[..n]
                }
            };

            let remaining_out = out.len() - pos;
            let tail_streams = self.streams - 1 - s;
            let tail_min = if is_last { 0 } else { (tail_streams - 1) * 4 + 3 };
            let self_delim_overhead = if is_last { 0 } else { 2 };
            let hard_cap = remaining_out
                .saturating_sub(tail_min + self_delim_overhead)
                .min(1 + MAX_FRAME_BYTES);
            if hard_cap < 3 {
                return Err(Error::BufferTooSmall);
            }

            let stream_cap = if is_last || rem_rate_sum == 0 {
                hard_cap
            } else {
                // Allow up to 1.5x proportional share (for VBR bursts) while reserving space for tail streams.
                let usable = remaining_out.saturating_sub(tail_streams * 2 + self_delim_overhead);
                let proportional = ((usable as u64 * stream_rate * 3) / (rem_rate_sum * 2)) as usize;
                proportional.clamp(3, hard_cap)
            };
            rem_rate_sum = rem_rate_sum.saturating_sub(stream_rate);

            let pkt_len = enc.encode_packet(stream_slice, frame_size, &mut self.stream_pkt[..stream_cap])?;
            rng ^= enc.final_range();

            if is_last {
                if pos + pkt_len > out.len() {
                    return Err(Error::BufferTooSmall);
                }
                out[pos..pos + pkt_len].copy_from_slice(&self.stream_pkt[..pkt_len]);
                pos += pkt_len;
            } else {
                let payload_len = pkt_len - 1;
                if pos + 1 >= out.len() {
                    return Err(Error::BufferTooSmall);
                }
                out[pos] = self.stream_pkt[0]; // TOC byte
                pos += 1;
                let hdr_len = encode_frame_length(payload_len, &mut out[pos..])?;
                pos += hdr_len;
                if pos + payload_len > out.len() {
                    return Err(Error::BufferTooSmall);
                }
                out[pos..pos + payload_len].copy_from_slice(&self.stream_pkt[1..pkt_len]);
                pos += payload_len;
            }
        }

        self.rng = rng;
        Ok(pos)
    }
}

/// Output channel routing entry precomputed from `mapping`.
#[derive(Debug, Clone, Copy)]
enum ChannelRoute {
    /// Output channel `ch` reads left sample (`0`) or right sample (`1`) of coupled stream `stream`.
    FromStream { out_ch: usize, stream_ch: usize },
}

/// Reusable 48 kHz RFC 7845 Multistream Opus decoder (full SILK + Hybrid + CELT + PLC
/// per substream) with zero steady-state heap allocations (`INV-7`).
pub struct OpusMultistreamDecoder {
    channels: usize,
    streams: usize,
    coupled_streams: usize,
    decoders: Vec<OpusDecoder>,
    /// Per-stream list of output channels fed by that stream (flattened for zero-alloc scatter).
    stream_routes_start: Vec<usize>,
    stream_routes: Vec<ChannelRoute>,
    silent_channels: Vec<usize>,
    rng: u32,
    // Preallocated scratch buffer for one decoded substream (max 120 ms stereo).
    stream_pcm: Vec<f32>,
}

impl OpusMultistreamDecoder {
    /// Creates a multistream decoder for an arbitrary RFC 7845 channel layout.
    pub fn new(channels: usize, streams: usize, coupled_streams: usize, mapping: &[u8]) -> Result<Self> {
        validate_layout(channels, streams, coupled_streams, mapping)?;

        let mut decoders = Vec::with_capacity(streams);
        for s in 0..streams {
            let stream_ch = if s < coupled_streams { 2 } else { 1 };
            decoders.push(OpusDecoder::new(stream_ch)?);
        }

        let mut stream_routes_start = Vec::with_capacity(streams + 1);
        let mut stream_routes = Vec::with_capacity(channels);
        let mut silent_channels = Vec::new();
        for (out_ch, &m) in mapping.iter().enumerate() {
            if m == 255 {
                silent_channels.push(out_ch);
            }
        }

        for s in 0..streams {
            stream_routes_start.push(stream_routes.len());
            if s < coupled_streams {
                let left_idx = 2 * s;
                let right_idx = 2 * s + 1;
                for (out_ch, &m) in mapping.iter().enumerate() {
                    if m as usize == left_idx {
                        stream_routes.push(ChannelRoute::FromStream { out_ch, stream_ch: 0 });
                    } else if m as usize == right_idx {
                        stream_routes.push(ChannelRoute::FromStream { out_ch, stream_ch: 1 });
                    }
                }
            } else {
                let mono_idx = s + coupled_streams;
                for (out_ch, &m) in mapping.iter().enumerate() {
                    if m as usize == mono_idx {
                        stream_routes.push(ChannelRoute::FromStream { out_ch, stream_ch: 0 });
                    }
                }
            }
        }
        stream_routes_start.push(stream_routes.len());

        Ok(Self {
            channels,
            streams,
            coupled_streams,
            decoders,
            stream_routes_start,
            stream_routes,
            silent_channels,
            rng: 0,
            stream_pcm: vec![0.0; MAX_PACKET_SAMPLES_48K * 2],
        })
    }

    /// Creates a multistream decoder for a standard RFC 7845 Mapping Family 1 layout.
    pub fn new_surround(layout: SurroundLayout) -> Result<Self> {
        Self::new(
            layout.channels(),
            layout.streams(),
            layout.coupled_streams(),
            layout.mapping(),
        )
    }

    pub fn reset(&mut self) {
        for dec in &mut self.decoders {
            dec.reset();
        }
        self.rng = 0;
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[inline]
    pub fn streams(&self) -> usize {
        self.streams
    }

    #[inline]
    pub fn coupled_streams(&self) -> usize {
        self.coupled_streams
    }

    /// XOR of all substream final range coder states (`OPUS_GET_FINAL_RANGE`).
    #[inline]
    pub fn final_range(&self) -> u32 {
        self.rng
    }

    /// Decodes a complete RFC 7845 multistream Opus packet, or conceals a lost packet when
    /// `packet` is `None` or empty, into interleaved 48 kHz `f32` PCM (`pcm.len() >= frame_samples * channels`).
    /// Returns decoded samples per channel.
    pub fn decode_packet(&mut self, packet: Option<&[u8]>, pcm: &mut [f32], frame_samples: usize) -> Result<usize> {
        let cc = self.channels;
        if !(F2_5..=MAX_PACKET_SAMPLES_48K).contains(&frame_samples) {
            return Err(Error::InvalidArgument);
        }
        if pcm.len() < frame_samples * cc {
            return Err(Error::BufferTooSmall);
        }

        let Some(bytes) = packet.filter(|b| !b.is_empty()) else {
            if !frame_samples.is_multiple_of(F2_5) {
                return Err(Error::InvalidArgument);
            }
            // Packet Loss Concealment across every substream.
            for &ch in &self.silent_channels {
                for i in 0..frame_samples {
                    pcm[i * cc + ch] = 0.0;
                }
            }
            for s in 0..self.streams {
                let stream_cc = self.decoders[s].channels();
                let decoded = self.decoders[s].decode_packet(
                    None,
                    &mut self.stream_pcm[..frame_samples * stream_cc],
                    frame_samples,
                )?;
                if decoded != frame_samples {
                    return Err(Error::InternalError);
                }
                let routes = &self.stream_routes[self.stream_routes_start[s]..self.stream_routes_start[s + 1]];
                scatter_stream(pcm, cc, &self.stream_pcm, stream_cc, decoded, routes);
            }
            self.rng = 0;
            return Ok(frame_samples);
        };

        // Pass 1: validate every substream boundary & matching duration before mutating any decoder.
        let mut pos = 0usize;
        let mut expected_samples: Option<usize> = None;
        for s in 0..self.streams {
            let slice = &bytes[pos..];
            let parsed = if s + 1 < self.streams {
                let (p, consumed) = parse_self_delimited_packet(slice)?;
                pos += consumed;
                p
            } else {
                let p = parse_packet(slice)?;
                pos = bytes.len();
                p
            };
            let total = parsed.total_samples_48k();
            if total > frame_samples {
                return Err(Error::BufferTooSmall);
            }
            match expected_samples {
                None => expected_samples = Some(total),
                Some(prev) if prev != total => return Err(Error::InvalidPacket),
                Some(_) => {}
            }
        }
        let Some(total_samples) = expected_samples else {
            return Err(Error::InvalidPacket);
        };

        // Pass 2: decode each substream directly from its parsed frames and scatter to output channels.
        for &ch in &self.silent_channels {
            for i in 0..total_samples {
                pcm[i * cc + ch] = 0.0;
            }
        }
        let mut pos = 0usize;
        let mut rng = 0u32;
        for s in 0..self.streams {
            let slice = &bytes[pos..];
            let parsed = if s + 1 < self.streams {
                let (p, consumed) = parse_self_delimited_packet(slice)?;
                pos += consumed;
                p
            } else {
                parse_packet(slice)?
            };
            let stream_cc = self.decoders[s].channels();
            let decoded = self.decoders[s].decode_parsed_packet(
                &parsed,
                &mut self.stream_pcm[..total_samples * stream_cc],
                total_samples,
            )?;
            if decoded != total_samples {
                return Err(Error::InvalidPacket);
            }
            rng ^= self.decoders[s].final_range();
            let routes = &self.stream_routes[self.stream_routes_start[s]..self.stream_routes_start[s + 1]];
            scatter_stream(pcm, cc, &self.stream_pcm, stream_cc, decoded, routes);
        }

        self.rng = rng;
        Ok(total_samples)
    }
}

#[inline]
fn scatter_stream(
    pcm: &mut [f32],
    out_channels: usize,
    stream_pcm: &[f32],
    stream_channels: usize,
    samples: usize,
    routes: &[ChannelRoute],
) {
    for &route in routes {
        let ChannelRoute::FromStream { out_ch, stream_ch } = route;
        for i in 0..samples {
            pcm[i * out_channels + out_ch] = stream_pcm[i * stream_channels + stream_ch];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generate_surround_pcm(channels: usize, frames: usize, frame_idx: usize) -> Vec<f32> {
        let freqs = [440.0, 660.0, 554.37, 880.0, 987.77, 80.0, 739.99, 60.0];
        let mut pcm = vec![0.0f32; frames * channels];
        for i in 0..frames {
            let t = (frame_idx * frames + i) as f64 / 48_000.0;
            for ch in 0..channels {
                let f = freqs[ch % freqs.len()];
                pcm[i * channels + ch] = (0.35 * (std::f64::consts::TAU * f * t).sin()) as f32;
            }
        }
        pcm
    }

    #[test]
    fn roundtrip_51_and_71_with_exact_final_range_and_plc() {
        for layout in [
            SurroundLayout::Stereo,
            SurroundLayout::Surround51,
            SurroundLayout::Surround71,
        ] {
            let mut enc = OpusMultistreamEncoder::new_surround(layout).unwrap();
            let mut dec = OpusMultistreamDecoder::new_surround(layout).unwrap();
            let ch = layout.channels();
            let mut pkt = [0u8; 1190];
            let mut decoded = vec![0.0f32; 480 * ch];

            for f in 0..20 {
                let input = generate_surround_pcm(ch, 480, f);
                let len = enc.encode_packet(&input, CeltFrameSize::Ms10, &mut pkt).unwrap();
                assert!(len <= 1190, "layout={layout:?} len={len}");
                assert!(validate_multistream_packet(&pkt[..len], layout.streams(), Some(480)));
                assert!(!validate_multistream_packet(&pkt[..len], layout.streams(), Some(960)));

                let n = dec.decode_packet(Some(&pkt[..len]), &mut decoded, 480).unwrap();
                assert_eq!(n, 480);
                assert_eq!(enc.final_range(), dec.final_range(), "range mismatch on frame {f}");
                assert!(decoded.iter().all(|v| v.is_finite()));
            }

            // Packet loss concealment across all channels.
            let plc_n = dec.decode_packet(None, &mut decoded, 480).unwrap();
            assert_eq!(plc_n, 480);
            assert!(decoded.iter().all(|v| v.is_finite()));
            let energy: f32 = decoded.iter().map(|&v| v * v).sum();
            assert!(energy > 0.01, "PLC should produce audio energy for {layout:?}");
        }
    }

    #[test]
    fn mapping_validation_and_silent_channel_255() {
        // Invalid mappings rejected.
        assert!(OpusMultistreamEncoder::new(0, 1, 0, &[], None).is_err());
        assert!(OpusMultistreamEncoder::new(6, 4, 5, &[0, 4, 1, 2, 3, 5], None).is_err());
        assert!(OpusMultistreamEncoder::new(2, 1, 1, &[0, 0], None).is_err()); // duplicate in encoder
        assert!(OpusMultistreamEncoder::new(6, 4, 2, &[0, 4, 1, 2, 3, 5], Some(0)).is_err()); // LFE in coupled stream

        // Channel mapped to 255 outputs silence cleanly.
        let mut enc = OpusMultistreamEncoder::new(3, 1, 1, &[0, 255, 1], None).unwrap();
        let mut dec = OpusMultistreamDecoder::new(3, 1, 1, &[0, 255, 1]).unwrap();
        let input = generate_surround_pcm(3, 480, 0);
        let mut pkt = [0u8; 512];
        let len = enc.encode_packet(&input, CeltFrameSize::Ms10, &mut pkt).unwrap();
        let mut out = vec![1.0f32; 480 * 3];
        assert_eq!(dec.decode_packet(Some(&pkt[..len]), &mut out, 480).unwrap(), 480);
        for i in 0..480 {
            assert_eq!(out[i * 3 + 1], 0.0);
        }
    }

    #[test]
    fn truncated_or_mismatched_duration_packet_does_not_corrupt_decoder() {
        let mut enc = OpusMultistreamEncoder::new_surround(SurroundLayout::Surround51).unwrap();
        let mut dec = OpusMultistreamDecoder::new_surround(SurroundLayout::Surround51).unwrap();
        let mut pkt = [0u8; 1190];
        let mut out = vec![0.0f32; 480 * 6];
        let input = generate_surround_pcm(6, 480, 0);
        let len = enc.encode_packet(&input, CeltFrameSize::Ms10, &mut pkt).unwrap();
        assert_eq!(dec.decode_packet(Some(&pkt[..len]), &mut out, 480).unwrap(), 480);
        let good_rng = dec.final_range();

        // Truncating before the final substream must fail before touching decoder state.
        assert!(dec.decode_packet(Some(&pkt[..10]), &mut out, 480).is_err());
        assert_eq!(dec.final_range(), good_rng);

        // Mismatched duration on the final substream (20 ms vs 10 ms) must also fail cleanly.
        let mut bad_dur = pkt[..len].to_vec();
        // Walk the first 3 self-delimited substreams to find stream 3's TOC byte.
        let mut off = 0usize;
        for _ in 0..3 {
            let (_, consumed) = parse_self_delimited_packet(&bad_dur[off..]).unwrap();
            off += consumed;
        }
        bad_dur[off] = crate::packet::Toc::encode_celt(Bandwidth::Narrowband, CeltFrameSize::Ms20, false, 0);
        assert!(dec.decode_packet(Some(&bad_dur), &mut out, 480).is_err());
        assert_eq!(dec.final_range(), good_rng);

        // Next valid frame still matches encoder final_range bit-for-bit.
        let input2 = generate_surround_pcm(6, 480, 1);
        let len2 = enc.encode_packet(&input2, CeltFrameSize::Ms10, &mut pkt).unwrap();
        assert_eq!(dec.decode_packet(Some(&pkt[..len2]), &mut out, 480).unwrap(), 480);
        assert_eq!(enc.final_range(), dec.final_range());
    }
}
