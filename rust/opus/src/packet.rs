//! RFC 6716 §3 and RFC 8251 §4 Opus internal packet framing and TOC parsing.

#![forbid(unsafe_code)]

use crate::{Error, Result};

/// Maximum single Opus frame payload size in bytes (RFC 6716 §3.2.1 [R2]).
pub const MAX_FRAME_BYTES: usize = 1275;

/// Maximum frames in a single Opus packet (48 × 2.5 ms = 120 ms, RFC 6716 §3.2.5 [R5]).
pub const MAX_FRAMES_PER_PACKET: usize = 48;

/// Maximum total audio duration in a single packet at 48 kHz (120 ms).
pub const MAX_PACKET_SAMPLES_48K: usize = 5760;

/// Opus operating mode signaled by the TOC byte (RFC 6716 §3.1 Table 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    SilkOnly,
    Hybrid,
    CeltOnly,
}

/// Opus audio bandwidth signaled by the TOC byte (RFC 6716 §3.1 Table 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Bandwidth {
    Narrowband,
    Mediumband,
    Wideband,
    Superwideband,
    Fullband,
}

impl Bandwidth {
    /// End Bark band index (`effEnd`) for CELT at 48 kHz (RFC 6716 §4.3).
    #[inline]
    pub const fn celt_end_band(self) -> usize {
        match self {
            Self::Narrowband => 13,
            Self::Mediumband | Self::Wideband => 17,
            Self::Superwideband => 19,
            Self::Fullband => 21,
        }
    }
}

/// Frame size for CELT-only packets at 48 kHz.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CeltFrameSize {
    /// 2.5 ms = 120 samples per channel (LM = 0).
    Ms2_5 = 0,
    /// 5 ms = 240 samples per channel (LM = 1).
    Ms5 = 1,
    /// 10 ms = 480 samples per channel (LM = 2).
    Ms10 = 2,
    /// 20 ms = 960 samples per channel (LM = 3).
    Ms20 = 3,
}

impl CeltFrameSize {
    #[inline]
    pub const fn from_samples_48k(samples: usize) -> Option<Self> {
        match samples {
            120 => Some(Self::Ms2_5),
            240 => Some(Self::Ms5),
            480 => Some(Self::Ms10),
            960 => Some(Self::Ms20),
            _ => None,
        }
    }

    #[inline]
    pub const fn from_lm(lm: usize) -> Option<Self> {
        match lm {
            0 => Some(Self::Ms2_5),
            1 => Some(Self::Ms5),
            2 => Some(Self::Ms10),
            3 => Some(Self::Ms20),
            _ => None,
        }
    }

    #[inline]
    pub const fn lm(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn samples_48k(self) -> usize {
        120usize << (self as usize)
    }
}

/// Decoded Table-of-Contents (TOC) byte (RFC 6716 §3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Toc {
    pub raw: u8,
    pub config: u8,
    pub mode: Mode,
    pub bandwidth: Bandwidth,
    /// Samples per channel per frame at 48 kHz (120, 240, 480, 960, 1920, or 2880).
    pub samples_per_frame_48k: usize,
    pub stereo: bool,
    pub frame_count_code: u8,
}

impl Toc {
    /// Parses a TOC byte according to RFC 6716 §3.1 Table 2.
    #[inline]
    pub const fn parse(toc: u8) -> Self {
        let config = toc >> 3;
        let stereo = (toc & 0x04) != 0;
        let frame_count_code = toc & 0x03;

        let (mode, bandwidth, samples_per_frame_48k) = match config {
            0 => (Mode::SilkOnly, Bandwidth::Narrowband, 480),
            1 => (Mode::SilkOnly, Bandwidth::Narrowband, 960),
            2 => (Mode::SilkOnly, Bandwidth::Narrowband, 1920),
            3 => (Mode::SilkOnly, Bandwidth::Narrowband, 2880),
            4 => (Mode::SilkOnly, Bandwidth::Mediumband, 480),
            5 => (Mode::SilkOnly, Bandwidth::Mediumband, 960),
            6 => (Mode::SilkOnly, Bandwidth::Mediumband, 1920),
            7 => (Mode::SilkOnly, Bandwidth::Mediumband, 2880),
            8 => (Mode::SilkOnly, Bandwidth::Wideband, 480),
            9 => (Mode::SilkOnly, Bandwidth::Wideband, 960),
            10 => (Mode::SilkOnly, Bandwidth::Wideband, 1920),
            11 => (Mode::SilkOnly, Bandwidth::Wideband, 2880),
            12 => (Mode::Hybrid, Bandwidth::Superwideband, 480),
            13 => (Mode::Hybrid, Bandwidth::Superwideband, 960),
            14 => (Mode::Hybrid, Bandwidth::Fullband, 480),
            15 => (Mode::Hybrid, Bandwidth::Fullband, 960),
            16 => (Mode::CeltOnly, Bandwidth::Narrowband, 120),
            17 => (Mode::CeltOnly, Bandwidth::Narrowband, 240),
            18 => (Mode::CeltOnly, Bandwidth::Narrowband, 480),
            19 => (Mode::CeltOnly, Bandwidth::Narrowband, 960),
            20 => (Mode::CeltOnly, Bandwidth::Wideband, 120),
            21 => (Mode::CeltOnly, Bandwidth::Wideband, 240),
            22 => (Mode::CeltOnly, Bandwidth::Wideband, 480),
            23 => (Mode::CeltOnly, Bandwidth::Wideband, 960),
            24 => (Mode::CeltOnly, Bandwidth::Superwideband, 120),
            25 => (Mode::CeltOnly, Bandwidth::Superwideband, 240),
            26 => (Mode::CeltOnly, Bandwidth::Superwideband, 480),
            27 => (Mode::CeltOnly, Bandwidth::Superwideband, 960),
            28 => (Mode::CeltOnly, Bandwidth::Fullband, 120),
            29 => (Mode::CeltOnly, Bandwidth::Fullband, 240),
            30 => (Mode::CeltOnly, Bandwidth::Fullband, 480),
            _ => (Mode::CeltOnly, Bandwidth::Fullband, 960),
        };

        Self {
            raw: toc,
            config,
            mode,
            bandwidth,
            samples_per_frame_48k,
            stereo,
            frame_count_code,
        }
    }

    /// Encodes a CELT-only TOC byte for a single-frame (code 0) or multi-frame packet.
    /// Mediumband is mapped to Wideband per RFC 6716 §3.1 (CELT has no MB config).
    #[inline]
    pub const fn encode_celt(bandwidth: Bandwidth, frame_size: CeltFrameSize, stereo: bool, code: u8) -> u8 {
        let base_config: u8 = match bandwidth {
            Bandwidth::Narrowband => 16,
            Bandwidth::Mediumband | Bandwidth::Wideband => 20,
            Bandwidth::Superwideband => 24,
            Bandwidth::Fullband => 28,
        };
        let config = base_config + (frame_size as u8);
        (config << 3) | ((stereo as u8) << 2) | (code & 0x03)
    }

    #[inline]
    pub const fn channels(self) -> usize {
        if self.stereo { 2 } else { 1 }
    }
}

/// Parsed Opus packet referencing frame slices directly in the caller's buffer
/// (zero heap allocations, INV-7).
#[derive(Debug, Clone, Copy)]
pub struct ParsedPacket<'a> {
    pub toc: Toc,
    pub frame_count: usize,
    pub frames: [&'a [u8]; MAX_FRAMES_PER_PACKET],
    pub padding_bytes: usize,
}

impl<'a> ParsedPacket<'a> {
    #[inline]
    pub fn frame_slices(&self) -> &[&'a [u8]] {
        &self.frames[..self.frame_count]
    }

    #[inline]
    pub const fn total_samples_48k(&self) -> usize {
        self.frame_count * self.toc.samples_per_frame_48k
    }
}

#[inline]
fn parse_frame_length(data: &[u8]) -> Result<(usize, usize)> {
    let &b0 = data.first().ok_or(Error::InvalidPacket)?;
    if b0 < 252 {
        Ok((b0 as usize, 1))
    } else {
        let &b1 = data.get(1).ok_or(Error::InvalidPacket)?;
        Ok(((b1 as usize) * 4 + (b0 as usize), 2))
    }
}

/// Encodes a single RFC 6716 §3.2.1 frame length (`0..=1275`) in 1 or 2 bytes.
#[inline]
pub fn encode_frame_length(len: usize, out: &mut [u8]) -> Result<usize> {
    if len > MAX_FRAME_BYTES {
        return Err(Error::InvalidArgument);
    }
    if len < 252 {
        let first = out.first_mut().ok_or(Error::BufferTooSmall)?;
        *first = len as u8;
        Ok(1)
    } else {
        if out.len() < 2 {
            return Err(Error::BufferTooSmall);
        }
        out[0] = (252 + (len & 3)) as u8;
        out[1] = ((len - 252) >> 2) as u8;
        Ok(2)
    }
}

/// Parses an RFC 6716 §3 Opus packet enforcing rules [R1]..[R7] and RFC 8251 §4.
pub fn parse_packet(packet: &[u8]) -> Result<ParsedPacket<'_>> {
    parse_packet_impl(packet, false).map(|(parsed, _)| parsed)
}

/// Parses an RFC 6716 Appendix B self-delimiting Opus packet (used for streams
/// `0..N-1` in RFC 7845 multistream packets) and returns `(parsed, bytes_consumed)`.
pub fn parse_self_delimited_packet(packet: &[u8]) -> Result<(ParsedPacket<'_>, usize)> {
    parse_packet_impl(packet, true)
}

fn parse_packet_impl(packet: &[u8], self_delimited: bool) -> Result<(ParsedPacket<'_>, usize)> {
    // [R1] Packets are at least one byte.
    let (&toc_byte, rest) = packet.split_first().ok_or(Error::InvalidPacket)?;
    let toc = Toc::parse(toc_byte);
    let mut frames: [&[u8]; MAX_FRAMES_PER_PACKET] = [&[]; MAX_FRAMES_PER_PACKET];
    let mut sizes = [0usize; MAX_FRAMES_PER_PACKET];
    let mut pos = 0usize;
    let mut remaining = rest.len();
    let mut padding_bytes = 0usize;
    let frame_count: usize;

    match toc.frame_count_code {
        0 => {
            // Code 0: 1 frame in packet.
            frame_count = 1;
            if self_delimited {
                let (n0, hdr_len) = parse_frame_length(rest)?;
                pos = hdr_len;
                remaining = remaining.checked_sub(hdr_len).ok_or(Error::InvalidPacket)?;
                if n0 > remaining {
                    return Err(Error::InvalidPacket);
                }
                sizes[0] = n0;
            } else {
                if remaining > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket); // [R2]
                }
                sizes[0] = remaining;
            }
        }
        1 => {
            // Code 1: 2 equal-size frames; [R3] remaining must be even when not self-delimited.
            frame_count = 2;
            if self_delimited {
                let (n0, hdr_len) = parse_frame_length(rest)?;
                pos = hdr_len;
                remaining = remaining.checked_sub(hdr_len).ok_or(Error::InvalidPacket)?;
                let total = n0.checked_mul(2).ok_or(Error::InvalidPacket)?;
                if total > remaining {
                    return Err(Error::InvalidPacket);
                }
                sizes[0] = n0;
                sizes[1] = n0;
            } else {
                if (remaining & 1) != 0 {
                    return Err(Error::InvalidPacket);
                }
                let half = remaining / 2;
                if half > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket); // [R2]
                }
                sizes[0] = half;
                sizes[1] = half;
            }
        }
        2 => {
            // Code 2: 2 frames, explicit length for frame 1 [R4] (and frame 2 when self-delimited).
            frame_count = 2;
            let (n1, hdr1) = parse_frame_length(rest)?;
            pos = hdr1;
            remaining = remaining.checked_sub(hdr1).ok_or(Error::InvalidPacket)?;
            if self_delimited {
                let (n2, hdr2) = parse_frame_length(&rest[pos..])?;
                pos += hdr2;
                remaining = remaining.checked_sub(hdr2).ok_or(Error::InvalidPacket)?;
                let total = n1.checked_add(n2).ok_or(Error::InvalidPacket)?;
                if total > remaining {
                    return Err(Error::InvalidPacket);
                }
                sizes[0] = n1;
                sizes[1] = n2;
            } else {
                if n1 > remaining {
                    return Err(Error::InvalidPacket);
                }
                let n2 = remaining - n1;
                if n2 > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket); // [R2]
                }
                sizes[0] = n1;
                sizes[1] = n2;
            }
        }
        _ => {
            // Code 3: arbitrary M frames, optional padding, CBR or VBR [R5][R6][R7].
            let &ch = rest.first().ok_or(Error::InvalidPacket)?;
            pos = 1;
            remaining = remaining.checked_sub(1).ok_or(Error::InvalidPacket)?;

            let vbr = (ch & 0x80) != 0;
            let has_padding = (ch & 0x40) != 0;
            let count = (ch & 0x3F) as usize;

            // [R5] M != 0 and total duration <= 120 ms (5760 samples at 48 kHz).
            if count == 0 || count > MAX_FRAMES_PER_PACKET {
                return Err(Error::InvalidPacket);
            }
            if toc
                .samples_per_frame_48k
                .checked_mul(count)
                .is_none_or(|total| total > MAX_PACKET_SAMPLES_48K)
            {
                return Err(Error::InvalidPacket);
            }

            // RFC 8251 §4: decrement remaining directly to prevent integer overflow.
            if has_padding {
                loop {
                    if remaining == 0 {
                        return Err(Error::InvalidPacket);
                    }
                    let &p = rest.get(pos).ok_or(Error::InvalidPacket)?;
                    pos += 1;
                    remaining -= 1;
                    let pad = if p == 255 { 254usize } else { p as usize };
                    remaining = remaining.checked_sub(pad).ok_or(Error::InvalidPacket)?;
                    padding_bytes = padding_bytes.checked_add(pad).ok_or(Error::InvalidPacket)?;
                    if p != 255 {
                        break;
                    }
                }
            }

            frame_count = count;
            if vbr {
                // [R7] M - 1 explicit lengths (or all M when self-delimited).
                let explicit_count = if self_delimited { count } else { count - 1 };
                let mut rem_payload = remaining;
                for size_slot in sizes.iter_mut().take(explicit_count) {
                    let (n, hdr_len) = parse_frame_length(&rest[pos..pos + rem_payload])?;
                    pos += hdr_len;
                    rem_payload = rem_payload.checked_sub(hdr_len).ok_or(Error::InvalidPacket)?;
                    if n > rem_payload {
                        return Err(Error::InvalidPacket);
                    }
                    *size_slot = n;
                    rem_payload -= n;
                }
                if !self_delimited {
                    if rem_payload > MAX_FRAME_BYTES {
                        return Err(Error::InvalidPacket); // [R2]
                    }
                    sizes[count - 1] = rem_payload;
                }
            } else if self_delimited {
                // Appendix B CBR: one explicit frame length shared by all M frames.
                let (frame_len, hdr_len) = parse_frame_length(&rest[pos..pos + remaining])?;
                pos += hdr_len;
                remaining = remaining.checked_sub(hdr_len).ok_or(Error::InvalidPacket)?;
                let total = frame_len.checked_mul(count).ok_or(Error::InvalidPacket)?;
                if total > remaining {
                    return Err(Error::InvalidPacket);
                }
                for size_slot in sizes.iter_mut().take(count) {
                    *size_slot = frame_len;
                }
            } else {
                // [R6] CBR: remaining payload must be an exact multiple of M.
                if !remaining.is_multiple_of(count) {
                    return Err(Error::InvalidPacket);
                }
                let frame_len = remaining / count;
                if frame_len > MAX_FRAME_BYTES {
                    return Err(Error::InvalidPacket); // [R2]
                }
                for size_slot in sizes.iter_mut().take(count) {
                    *size_slot = frame_len;
                }
            }
        }
    }

    let payload_end = rest.len().checked_sub(padding_bytes).ok_or(Error::InvalidPacket)?;
    for i in 0..frame_count {
        let end = pos.checked_add(sizes[i]).ok_or(Error::InvalidPacket)?;
        if end > payload_end {
            return Err(Error::InvalidPacket);
        }
        frames[i] = &rest[pos..end];
        pos = end;
    }
    let consumed = if self_delimited {
        let end_with_pad = pos.checked_add(padding_bytes).ok_or(Error::InvalidPacket)?;
        if end_with_pad > rest.len() {
            return Err(Error::InvalidPacket);
        }
        1 + end_with_pad
    } else {
        if pos != payload_end {
            return Err(Error::InvalidPacket);
        }
        packet.len()
    };

    Ok((
        ParsedPacket {
            toc,
            frame_count,
            frames,
            padding_bytes,
        },
        consumed,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toc_parses_all_32_configs() {
        for cfg in 0u8..32 {
            let toc = Toc::parse((cfg << 3) | 0x04);
            assert_eq!(toc.config, cfg);
            assert!(toc.stereo);
            assert_eq!(toc.frame_count_code, 0);
            match cfg {
                0..=11 => assert_eq!(toc.mode, Mode::SilkOnly),
                12..=15 => assert_eq!(toc.mode, Mode::Hybrid),
                16..=31 => assert_eq!(toc.mode, Mode::CeltOnly),
                _ => unreachable!(),
            }
        }
        assert_eq!(
            Toc::encode_celt(Bandwidth::Fullband, CeltFrameSize::Ms10, true, 0),
            0xF4
        );
        assert_eq!(
            Toc::encode_celt(Bandwidth::Fullband, CeltFrameSize::Ms20, true, 0),
            0xFC
        );
        assert_eq!(
            Toc::encode_celt(Bandwidth::Fullband, CeltFrameSize::Ms5, false, 1),
            0xE9
        );
    }

    #[test]
    fn packet_parser_enforces_rfc6716_and_rfc8251() {
        // [R1] empty packet
        assert!(parse_packet(&[]).is_err());

        // Code 0, 10 ms FB stereo CELT
        let p = parse_packet(&[0xF4, 0xFF, 0xFE]).unwrap();
        assert_eq!(p.frame_count, 1);
        assert_eq!(p.frame_slices()[0], &[0xFF, 0xFE]);
        assert_eq!(p.total_samples_48k(), 480);

        // [R2] > 1275 byte frame rejected
        let mut oversized = vec![0xF4; 1 + 1276];
        oversized[0] = 0xF4;
        assert!(parse_packet(&oversized).is_err());

        // [R3] Code 1 odd payload rejected, even accepted
        assert!(parse_packet(&[0xF5, 1, 2, 3]).is_err());
        let p1 = parse_packet(&[0xF5, 1, 2, 3, 4]).unwrap();
        assert_eq!(p1.frame_count, 2);
        assert_eq!(p1.frame_slices()[0], &[1, 2]);
        assert_eq!(p1.frame_slices()[1], &[3, 4]);

        // [R4] Code 2 valid & invalid
        assert!(parse_packet(&[0xF6]).is_err());
        assert!(parse_packet(&[0xF6, 1]).is_err());
        let p2_zero = parse_packet(&[0xF6, 0]).unwrap();
        assert_eq!(p2_zero.frame_slices()[0], &[]);
        assert_eq!(p2_zero.frame_slices()[1], &[]);
        let p2 = parse_packet(&[0xF6, 2, 0xAA, 0xBB, 0xCC]).unwrap();
        assert_eq!(p2.frame_slices()[0], &[0xAA, 0xBB]);
        assert_eq!(p2.frame_slices()[1], &[0xCC]);

        // Code 3 CBR with padding
        let p3 = parse_packet(&[0xF7, 0x42, 0x02, 10, 20, 30, 40, 0, 0]).unwrap();
        assert_eq!(p3.frame_count, 2);
        assert_eq!(p3.padding_bytes, 2);
        assert_eq!(p3.frame_slices()[0], &[10, 20]);
        assert_eq!(p3.frame_slices()[1], &[30, 40]);

        // Code 3 VBR with 3 frames (including 0-byte DTX middle frame)
        let p3v = parse_packet(&[0xF7, 0x83, 2, 0, 1, 2, 3]).unwrap();
        assert_eq!(p3v.frame_count, 3);
        assert_eq!(p3v.frame_slices()[0], &[1, 2]);
        assert_eq!(p3v.frame_slices()[1], &[]);
        assert_eq!(p3v.frame_slices()[2], &[3]);

        // [R5] > 120 ms rejected (13 * 10 ms = 130 ms)
        assert!(parse_packet(&[0xF7, 13]).is_err());
        // M = 0 rejected
        assert!(parse_packet(&[0xF7, 0]).is_err());
        // RFC 8251 §4: pathological padding chain rejected safely without overflow
        let mut bad_pad = vec![0xF7, 0x41];
        bad_pad.extend(std::iter::repeat_n(255u8, 100));
        assert!(parse_packet(&bad_pad).is_err());
    }

    #[test]
    fn self_delimited_framing_and_frame_length_roundtrip() {
        let mut buf = [0u8; 2];
        for len in 0..=MAX_FRAME_BYTES {
            let n = encode_frame_length(len, &mut buf).unwrap();
            assert_eq!(n, if len < 252 { 1 } else { 2 });
            let (decoded, used) = parse_frame_length(&buf[..n]).unwrap();
            assert_eq!(decoded, len);
            assert_eq!(used, n);
        }
        assert!(encode_frame_length(MAX_FRAME_BYTES + 1, &mut buf).is_err());

        // Code 0 self-delimited with trailing second stream.
        let (p0, c0) = parse_self_delimited_packet(&[0xF4, 2, 0xAA, 0xBB, 0xF0, 0xCC]).unwrap();
        assert_eq!(c0, 4);
        assert_eq!(p0.frame_slices()[0], &[0xAA, 0xBB]);

        // Code 1 self-delimited (2 equal frames).
        let (p1, c1) = parse_self_delimited_packet(&[0xF5, 2, 1, 2, 3, 4, 0xFF]).unwrap();
        assert_eq!(c1, 6);
        assert_eq!(p1.frame_slices(), &[&[1, 2][..], &[3, 4][..]]);

        // Code 2 self-delimited (2 variable frames).
        let (p2, c2) = parse_self_delimited_packet(&[0xF6, 1, 2, 0x10, 0x20, 0x30, 0x99]).unwrap();
        assert_eq!(c2, 6);
        assert_eq!(p2.frame_slices(), &[&[0x10][..], &[0x20, 0x30][..]]);

        // Code 3 CBR self-delimited with padding and trailing bytes.
        let (p3c, c3c) = parse_self_delimited_packet(&[0xF7, 0x42, 0x02, 2, 10, 20, 30, 40, 0, 0, 0xEE]).unwrap();
        assert_eq!(c3c, 10);
        assert_eq!(p3c.padding_bytes, 2);
        assert_eq!(p3c.frame_slices(), &[&[10, 20][..], &[30, 40][..]]);

        // Code 3 VBR self-delimited with padding and trailing bytes.
        let (p3v, c3v) = parse_self_delimited_packet(&[0xF7, 0xC2, 0x01, 2, 1, 0xAA, 0xBB, 0xCC, 0x00, 0xDD]).unwrap();
        assert_eq!(c3v, 9);
        assert_eq!(p3v.padding_bytes, 1);
        assert_eq!(p3v.frame_slices(), &[&[0xAA, 0xBB][..], &[0xCC][..]]);

        // Truncated self-delimited packets rejected.
        assert!(parse_self_delimited_packet(&[0xF4]).is_err());
        assert!(parse_self_delimited_packet(&[0xF4, 5, 1, 2]).is_err());
        assert!(parse_self_delimited_packet(&[0xF5, 3, 1, 2, 3, 4]).is_err());
        assert!(parse_self_delimited_packet(&[0xF6, 1, 2, 1, 2]).is_err());
        assert!(parse_self_delimited_packet(&[0xF7, 0xC2, 0x03, 1, 1, 0xAA, 0xBB, 0]).is_err());
    }
}
