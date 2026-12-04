//! RFC 9649 §2 WebP RIFF container parser.

#![forbid(unsafe_code)]

use crate::{Error, MAX_DIMENSION, Result};

const RIFF_HEADER_SIZE: usize = 12;
const CHUNK_HEADER_SIZE: usize = 8;
const VP8X_CHUNK_SIZE: usize = 10;
const MAX_CHUNK_PAYLOAD: usize = (1usize << 31) - 10;

pub enum Stream<'a> {
    Lossless(&'a [u8]),
    Lossy {
        payload: &'a [u8],
        alpha: Option<&'a [u8]>,
    },
}

pub struct Container<'a> {
    pub is_extended: bool,
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub has_alpha: bool,
    pub has_animation: bool,
    pub stream: Stream<'a>,
}

#[inline]
fn le32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn le24(b: &[u8]) -> u32 {
    (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16)
}

/// Parses a RIFF/WEBP container (simple `VP8L`/`VP8 ` or extended `VP8X` + optional `ALPH`).
///
/// Mirrors `libwebp`'s strict size checks: every declared chunk size must fit
/// within both the input slice and the declared RIFF size, odd chunk payloads
/// include a 1-byte pad in the container (except possibly the final chunk if
/// omitted), and animations are flagged so callers can reject them.
pub fn parse_container(data: &[u8]) -> Result<Container<'_>> {
    if data.len() < RIFF_HEADER_SIZE {
        return Err(Error::Truncated);
    }

    // Standard RIFF/WEBP container.
    if &data[0..4] == b"RIFF" {
        if &data[8..12] != b"WEBP" {
            return Err(Error::InvalidHeader);
        }
        let riff_size = le32(&data[4..8]) as usize;
        // Minimum RIFF payload: "WEBP" (4) + 8-byte chunk header.
        if riff_size < 4 + CHUNK_HEADER_SIZE {
            return Err(Error::InvalidHeader);
        }
        // RFC 9649: RIFF chunk size excludes the 8-byte "RIFF" + size header.
        let riff_end = 8usize.checked_add(riff_size).ok_or(Error::InvalidHeader)?;
        if riff_end > data.len() {
            return Err(Error::Truncated);
        }
        let body = &data[RIFF_HEADER_SIZE..riff_end];
        if body.len() < CHUNK_HEADER_SIZE {
            return Err(Error::Truncated);
        }
        let tag = &body[0..4];
        let chunk_size = le32(&body[4..8]) as usize;
        if chunk_size > MAX_CHUNK_PAYLOAD {
            return Err(Error::InvalidHeader);
        }
        let payload_end = CHUNK_HEADER_SIZE
            .checked_add(chunk_size)
            .ok_or(Error::InvalidHeader)?;
        if payload_end > body.len() {
            return Err(Error::Truncated);
        }
        let payload = &body[CHUNK_HEADER_SIZE..payload_end];

        if tag == b"VP8L" {
            return Ok(Container {
                is_extended: false,
                canvas_width: 0,
                canvas_height: 0,
                has_alpha: false,
                has_animation: false,
                stream: Stream::Lossless(payload),
            });
        }
        if tag == b"VP8 " {
            return Ok(Container {
                is_extended: false,
                canvas_width: 0,
                canvas_height: 0,
                has_alpha: false,
                has_animation: false,
                stream: Stream::Lossy {
                    payload,
                    alpha: None,
                },
            });
        }
        if tag == b"VP8X" {
            if chunk_size != VP8X_CHUNK_SIZE {
                return Err(Error::InvalidHeader);
            }
            let flags = payload[0];
            // Reserved bits 0, 6, 7 must be 0 per RFC 9649 §2.7 (libwebp checks reserved).
            let has_animation = (flags & 0x02) != 0;
            let has_alpha_flag = (flags & 0x10) != 0;
            let canvas_width = le24(&payload[4..7]) + 1;
            let canvas_height = le24(&payload[7..10]) + 1;
            if canvas_width > MAX_DIMENSION || canvas_height > MAX_DIMENSION {
                return Err(Error::InvalidHeader);
            }
            if has_animation {
                return Ok(Container {
                    is_extended: true,
                    canvas_width,
                    canvas_height,
                    has_alpha: has_alpha_flag,
                    has_animation: true,
                    stream: Stream::Lossless(&[]),
                });
            }

            let mut pos = CHUNK_HEADER_SIZE + VP8X_CHUNK_SIZE; // VP8X is even (10 B)
            let mut alpha: Option<&[u8]> = None;

            while pos + CHUNK_HEADER_SIZE <= body.len() {
                let ctag = &body[pos..pos + 4];
                let csize = le32(&body[pos + 4..pos + 8]) as usize;
                if csize > MAX_CHUNK_PAYLOAD {
                    return Err(Error::InvalidHeader);
                }
                let cstart = pos + CHUNK_HEADER_SIZE;
                let cend = cstart.checked_add(csize).ok_or(Error::InvalidHeader)?;
                if cend > body.len() {
                    return Err(Error::Truncated);
                }
                let cdata = &body[cstart..cend];

                if ctag == b"VP8L" {
                    if alpha.is_some() {
                        return Err(Error::InvalidHeader);
                    }
                    return Ok(Container {
                        is_extended: true,
                        canvas_width,
                        canvas_height,
                        has_alpha: has_alpha_flag,
                        has_animation: false,
                        stream: Stream::Lossless(cdata),
                    });
                }
                if ctag == b"VP8 " {
                    if has_alpha_flag && alpha.is_none() {
                        return Err(Error::InvalidHeader);
                    }
                    return Ok(Container {
                        is_extended: true,
                        canvas_width,
                        canvas_height,
                        has_alpha: alpha.is_some(),
                        has_animation: false,
                        stream: Stream::Lossy {
                            payload: cdata,
                            alpha,
                        },
                    });
                }
                if ctag == b"ALPH" {
                    if alpha.is_some() {
                        return Err(Error::InvalidHeader);
                    }
                    alpha = Some(cdata);
                }
                let padded = csize.checked_add(csize & 1).ok_or(Error::InvalidHeader)?;
                pos = cstart.checked_add(padded).ok_or(Error::InvalidHeader)?;
            }
            return Err(Error::Truncated);
        }
        return Err(Error::InvalidHeader);
    }

    // Bare VP8L / VP8 bitstream without RIFF container is rejected: Glass Act
    // only ever transmits RIFF/WEBP containers (and strict rejection prevents
    // ambiguity on mutated payloads).
    Err(Error::InvalidHeader)
}
