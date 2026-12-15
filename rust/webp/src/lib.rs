//! RFC 9649 WebP codec (VP8L lossless + VP8 intra-only keyframes) in `std`-only Rust.

#![forbid(unsafe_op_in_unsafe_fn)]
#![warn(clippy::all)]

pub mod bitreader;
pub mod bitwriter;
pub mod rgb10a2;
pub mod riff;
pub mod simd_vp8_dsp;
pub mod simd_vp8_enc;
pub mod simd_vp8_filter;
pub mod simd_vp8_yuv;
pub mod simd_vp8l;
pub mod simd_vp8l_enc;
pub mod vp8;
pub mod vp8_bool;
pub mod vp8_bool_enc;
pub mod vp8_dsp;
pub mod vp8_enc;
pub mod vp8_enc_dsp;
pub mod vp8_loopfilter;
pub mod vp8_tables;
pub mod vp8_yuv;
pub mod vp8l;
pub mod vp8l_enc;
pub mod vp8l_enc_transforms;
pub mod vp8l_huffman;
pub mod vp8l_huffman_enc;
pub mod vp8l_lz77;
pub mod vp8l_transforms;

#[cfg(feature = "capi")]
pub mod capi;

/// Maximum single-dimension size supported by WebP (14-bit VP8/VP8L limit).
pub const MAX_DIMENSION: u32 = 16_384;

/// Maximum decoded pixel count accepted by the decoder (64 megapixels) to
/// bound memory against hostile headers claiming 16384x16384 tiles.
pub const MAX_PIXELS: usize = 64 * 1024 * 1024;

/// WebP image flavour reported by header inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Lossy VP8 intra keyframe (with optional `ALPH` chunk).
    Lossy,
    /// Lossless VP8L bitstream.
    Lossless,
}

/// Basic image features extracted from a WebP header without decoding pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Features {
    pub width: u32,
    pub height: u32,
    pub format: Format,
    pub has_alpha: bool,
    pub has_animation: bool,
}

/// Codec error returned for invalid, truncated, unsupported, or mismatched inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Truncated,
    InvalidHeader,
    Unsupported,
    InvalidBitstream,
    DimensionMismatch,
    BufferTooSmall,
}

pub type Result<T> = core::result::Result<T, Error>;

/// Inspects WebP container and bitstream headers without decoding pixel data.
pub fn probe(data: &[u8]) -> Result<Features> {
    let parsed = riff::parse_container(data)?;
    if parsed.has_animation {
        return Ok(Features {
            width: parsed.canvas_width,
            height: parsed.canvas_height,
            format: Format::Lossy,
            has_alpha: parsed.has_alpha,
            has_animation: true,
        });
    }
    match parsed.stream {
        riff::Stream::Lossless(payload) => {
            let hdr = vp8l::parse_header(payload)?;
            if parsed.is_extended && (hdr.width != parsed.canvas_width || hdr.height != parsed.canvas_height) {
                return Err(Error::InvalidHeader);
            }
            Ok(Features {
                width: hdr.width,
                height: hdr.height,
                format: Format::Lossless,
                has_alpha: hdr.has_alpha,
                has_animation: false,
            })
        }
        riff::Stream::Lossy { payload, alpha } => {
            let hdr = vp8::parse_header(payload)?;
            if parsed.is_extended && (hdr.width != parsed.canvas_width || hdr.height != parsed.canvas_height) {
                return Err(Error::InvalidHeader);
            }
            Ok(Features {
                width: hdr.width,
                height: hdr.height,
                format: Format::Lossy,
                has_alpha: alpha.is_some(),
                has_animation: false,
            })
        }
    }
}

/// Reusable WebP decoder keeping scratch buffers across tiles/frames (INV-7).
#[derive(Default)]
pub struct Decoder {
    vp8l: vp8l::Vp8lDecoder,
    vp8: vp8::Vp8Decoder,
    alpha_scratch: Vec<u8>,
}

impl Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Decodes a lossless (VP8L) WebP payload into tight BGRA (`width * height * 4` bytes).
    /// Rejects lossy VP8 payloads, animated files, and dimension mismatches.
    pub fn decode_lossless_bgra(
        &mut self,
        data: &[u8],
        expected_width: u32,
        expected_height: u32,
        dst: &mut [u8],
    ) -> Result<usize> {
        self.decode_bgra_inner(data, expected_width, expected_height, dst, true)
    }

    /// Decodes either VP8L lossless or VP8 lossy (with optional `ALPH`) into tight BGRA.
    pub fn decode_bgra(
        &mut self,
        data: &[u8],
        expected_width: u32,
        expected_height: u32,
        dst: &mut [u8],
    ) -> Result<usize> {
        self.decode_bgra_inner(data, expected_width, expected_height, dst, false)
    }

    /// Decodes a lossless VP8L MSB8 bitstream and merges it with `lsb_mode`/`lsb_bytes`
    /// (`LSB_MODE_CONST`, `LSB_MODE_PACKED6_RAW`, or `LSB_MODE_MSB_TOP2`) directly into
    /// tight `'l10r'` `RGB10A2` (`width * height * 4` bytes) with zero intermediate copy.
    pub fn decode_lossless_rgb10a2(
        &mut self,
        msb_webp: &[u8],
        lsb_mode: u8,
        lsb_bytes: &[u8],
        expected_width: u32,
        expected_height: u32,
        dst: &mut [u8],
    ) -> Result<usize> {
        if expected_width == 0
            || expected_height == 0
            || expected_width > MAX_DIMENSION
            || expected_height > MAX_DIMENSION
        {
            return Err(Error::DimensionMismatch);
        }
        let pixels = (expected_width as usize)
            .checked_mul(expected_height as usize)
            .ok_or(Error::DimensionMismatch)?;
        if pixels > MAX_PIXELS {
            return Err(Error::DimensionMismatch);
        }
        let needed = pixels.checked_mul(4).ok_or(Error::BufferTooSmall)?;
        if dst.len() < needed {
            return Err(Error::BufferTooSmall);
        }
        // Validate LSB shape before decoding VP8L so malformed packets reject fast.
        match lsb_mode {
            rgb10a2::LSB_MODE_MSB_TOP2 => {
                if !lsb_bytes.is_empty() {
                    return Err(Error::InvalidBitstream);
                }
            }
            rgb10a2::LSB_MODE_CONST => {
                if lsb_bytes.len() != 1 || lsb_bytes[0] >= 64 {
                    return Err(Error::InvalidBitstream);
                }
            }
            rgb10a2::LSB_MODE_PACKED6_RAW => {
                if lsb_bytes.len() != rgb10a2::packed6_byte_count(pixels) {
                    return Err(Error::InvalidBitstream);
                }
            }
            _ => return Err(Error::InvalidBitstream),
        }

        let parsed = riff::parse_container(msb_webp)?;
        if parsed.has_animation {
            return Err(Error::Unsupported);
        }
        if parsed.is_extended && (parsed.canvas_width != expected_width || parsed.canvas_height != expected_height) {
            return Err(Error::DimensionMismatch);
        }
        match parsed.stream {
            riff::Stream::Lossless(payload) => {
                let hdr = vp8l::parse_header(payload)?;
                if hdr.width != expected_width || hdr.height != expected_height {
                    return Err(Error::DimensionMismatch);
                }
                let argb = self.vp8l.decode_to_argb_slice(payload)?;
                rgb10a2::merge_argb_and_lsb6_to_rgb10a2(argb, lsb_mode, lsb_bytes, &mut dst[..needed])
            }
            riff::Stream::Lossy { .. } => Err(Error::InvalidBitstream),
        }
    }

    /// Decodes a lossy or lossless WebP image and expands its 8-bit channels in-place
    /// into opaque `'l10r'` `RGB10A2` (`(v8 << 2) | (v8 >> 6)`, `a2 = 3`) for transient
    /// 10-bit lossy cold-start first paints (`KeyframeCodec.webpLossy10Striped`).
    pub fn decode_bgra_to_rgb10a2(
        &mut self,
        data: &[u8],
        expected_width: u32,
        expected_height: u32,
        dst: &mut [u8],
    ) -> Result<usize> {
        let n = self.decode_bgra_inner(data, expected_width, expected_height, dst, false)?;
        rgb10a2::expand_bgra8_to_rgb10a2_inplace(&mut dst[..n]);
        Ok(n)
    }

    fn decode_bgra_inner(
        &mut self,
        data: &[u8],
        expected_width: u32,
        expected_height: u32,
        dst: &mut [u8],
        require_lossless: bool,
    ) -> Result<usize> {
        if expected_width == 0
            || expected_height == 0
            || expected_width > MAX_DIMENSION
            || expected_height > MAX_DIMENSION
        {
            return Err(Error::DimensionMismatch);
        }
        let pixels = (expected_width as usize)
            .checked_mul(expected_height as usize)
            .ok_or(Error::DimensionMismatch)?;
        if pixels > MAX_PIXELS {
            return Err(Error::DimensionMismatch);
        }
        let needed = pixels.checked_mul(4).ok_or(Error::BufferTooSmall)?;
        if dst.len() < needed {
            return Err(Error::BufferTooSmall);
        }

        let parsed = riff::parse_container(data)?;
        if parsed.has_animation {
            return Err(Error::Unsupported);
        }
        if parsed.is_extended && (parsed.canvas_width != expected_width || parsed.canvas_height != expected_height) {
            return Err(Error::DimensionMismatch);
        }

        match parsed.stream {
            riff::Stream::Lossless(payload) => {
                let hdr = vp8l::parse_header(payload)?;
                if hdr.width != expected_width || hdr.height != expected_height {
                    return Err(Error::DimensionMismatch);
                }
                self.vp8l.decode_to_bgra(payload, &mut dst[..needed])?;
                Ok(needed)
            }
            riff::Stream::Lossy { payload, alpha } => {
                if require_lossless {
                    return Err(Error::InvalidBitstream);
                }
                let hdr = vp8::parse_header(payload)?;
                if hdr.width != expected_width || hdr.height != expected_height {
                    return Err(Error::DimensionMismatch);
                }
                // Decode & validate optional ALPH before writing to `dst` so failures
                // stay atomic and alpha fuses directly into the YUV->BGRA store pass.
                let alpha_slice = if let Some(alpha_chunk) = alpha {
                    decode_alpha_chunk(
                        alpha_chunk,
                        expected_width,
                        expected_height,
                        &mut self.vp8l,
                        &mut self.alpha_scratch,
                    )?;
                    Some(&self.alpha_scratch[..pixels])
                } else {
                    None
                };
                self.vp8.decode_to_bgra(payload, alpha_slice, &mut dst[..needed])?;
                Ok(needed)
            }
        }
    }
}

/// Reusable WebP encoder (VP8L lossless + VP8 intra-only lossy) keeping scratch
/// buffers across tiles/frames (INV-7).
#[derive(Default)]
pub struct Encoder {
    vp8l: vp8l_enc::Vp8lEncoder,
    vp8: vp8_enc::Vp8Encoder,
}

impl Encoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Encodes tight BGRA pixels (`width * height * 4` bytes) as an RFC 9649 lossless
    /// `RIFF/WEBP/VP8L` image (`exact = 1`, preserving RGB under `alpha == 0`).
    ///
    /// Returns the number of bytes written to `dst`.
    pub fn encode_lossless_bgra(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        effort: u8,
        dst: &mut [u8],
    ) -> Result<usize> {
        self.vp8l.encode_bgra(bgra, width, height, effort, dst)
    }

    /// Splits tight `'l10r'` `RGB10A2` pixels directly into internal VP8L ARGB (MSB8 + `A8 = 0xFC | a2`)
    /// and packed 6-bit LSBs (`lsb_dst`), encoding the MSB8 plane as an RFC 9649 lossless
    /// `RIFF/WEBP/VP8L` image (`exact = 1`).
    ///
    /// Returns `(msb_bytes_written, lsb_kind)`.
    pub fn encode_lossless_rgb10a2_msb(
        &mut self,
        rgb10a2: &[u8],
        width: u32,
        height: u32,
        effort: u8,
        msb_dst: &mut [u8],
        lsb_dst: &mut [u8],
    ) -> Result<(usize, rgb10a2::Lsb6Kind)> {
        self.vp8l
            .encode_rgb10a2_msb(rgb10a2, width, height, effort, msb_dst, lsb_dst)
    }

    /// Encodes tight BGRA pixels (`width * height * 4` bytes) as an RFC 9649 lossy
    /// `RIFF/WEBP/VP8 ` intra keyframe at `quality` (`0.0..=100.0`).
    ///
    /// Returns the number of bytes written to `dst`.
    pub fn encode_lossy_bgra(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        quality: f32,
        dst: &mut [u8],
    ) -> Result<usize> {
        let bpr = (width as usize).checked_mul(4).ok_or(Error::DimensionMismatch)?;
        self.vp8.encode_bgra_strided(bgra, width, height, bpr, quality, dst)
    }

    /// Encodes strided BGRA pixels (`bytes_per_row >= width * 4`) as an RFC 9649 lossy
    /// `RIFF/WEBP/VP8 ` intra keyframe at `quality` (`0.0..=100.0`).
    ///
    /// Returns the number of bytes written to `dst`.
    pub fn encode_lossy_bgra_strided(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        bytes_per_row: usize,
        quality: f32,
        dst: &mut [u8],
    ) -> Result<usize> {
        self.vp8
            .encode_bgra_strided(bgra, width, height, bytes_per_row, quality, dst)
    }

    /// Fast single-pass I16x16 + deadzone lossy `RIFF/WEBP/VP8 ` encoder for churning
    /// 64×64 tiles (`#121`): ~4–5× faster than full RDO/trellis while emitting valid
    /// RFC 6386 / RFC 9649 VP8 bitstreams.
    pub fn encode_lossy_fast_bgra(
        &mut self,
        bgra: &[u8],
        width: u32,
        height: u32,
        quality: f32,
        dst: &mut [u8],
    ) -> Result<usize> {
        let bpr = (width as usize).checked_mul(4).ok_or(Error::DimensionMismatch)?;
        self.vp8
            .encode_bgra_strided_fast(bgra, width, height, bpr, quality, dst)
    }
}

/// Decodes an RFC 9649 `ALPH` chunk (raw or VP8L-compressed + optional spatial unfilter).
fn decode_alpha_chunk(
    chunk: &[u8],
    width: u32,
    height: u32,
    vp8l: &mut vp8l::Vp8lDecoder,
    out: &mut Vec<u8>,
) -> Result<()> {
    let (&header, body) = chunk.split_first().ok_or(Error::Truncated)?;
    let rsv = (header >> 6) & 0x03;
    if rsv != 0 {
        return Err(Error::InvalidBitstream);
    }
    let _preprocessing = (header >> 4) & 0x03;
    let filtering = (header >> 2) & 0x03;
    let compression = header & 0x03;

    let w = width as usize;
    let h = height as usize;
    let total = w.checked_mul(h).ok_or(Error::InvalidBitstream)?;
    out.clear();
    out.resize(total, 0);

    match compression {
        0 => {
            if body.len() < total {
                return Err(Error::Truncated);
            }
            out.copy_from_slice(&body[..total]);
        }
        1 => {
            // Lossless alpha is stored as a VP8L image whose green channel holds alpha.
            vp8l.decode_alpha_plane(body, width, height, out)?;
        }
        _ => return Err(Error::InvalidBitstream),
    }

    match filtering {
        0 => {} // None
        1 => {
            // Horizontal filter
            for y in 0..h {
                let row = y * w;
                if y > 0 {
                    out[row] = out[row].wrapping_add(out[row - w]);
                }
                for x in 1..w {
                    out[row + x] = out[row + x].wrapping_add(out[row + x - 1]);
                }
            }
        }
        2 => {
            // Vertical filter
            for x in 1..w {
                out[x] = out[x].wrapping_add(out[x - 1]);
            }
            for y in 1..h {
                let row = y * w;
                let prev = row - w;
                for x in 0..w {
                    out[row + x] = out[row + x].wrapping_add(out[prev + x]);
                }
            }
        }
        3 => {
            // Gradient filter
            for x in 1..w {
                out[x] = out[x].wrapping_add(out[x - 1]);
            }
            for y in 1..h {
                let row = y * w;
                let prev = row - w;
                out[row] = out[row].wrapping_add(out[prev]);
                for x in 1..w {
                    let a = out[row + x - 1] as i32;
                    let b = out[prev + x] as i32;
                    let c = out[prev + x - 1] as i32;
                    let pred = (a + b - c).clamp(0, 255) as u8;
                    out[row + x] = out[row + x].wrapping_add(pred);
                }
            }
        }
        _ => unreachable!(),
    }

    Ok(())
}
