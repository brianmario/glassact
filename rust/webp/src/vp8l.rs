//! VP8L lossless bitstream decoder (RFC 9649 §3).

#![forbid(unsafe_code)]

use crate::bitreader::BitReader;
use crate::vp8l_huffman::{HTreeGroup, HuffTable, read_huffman_code};
use crate::vp8l_transforms::{
    Transform, TransformKind, add_pixels, inverse_color_indexing, inverse_cross_color,
    inverse_predictor, inverse_subtract_green, subsample_size,
};
use crate::{Error, MAX_DIMENSION, MAX_PIXELS, Result};

const VP8L_MAGIC: u8 = 0x2F;
const NUM_LITERAL_CODES: usize = 256;
const NUM_LENGTH_CODES: usize = 24;
const NUM_DISTANCE_CODES: usize = 40;
const MAX_COLOR_CACHE_BITS: u32 = 11;
const COLOR_CACHE_HASH_MUL: u32 = 0x1e35_a7bd;

/// 120-entry 2D spatial distance lookup table (RFC 9649 §3.5.2.2).
/// Each entry is `(dx, dy)` where `dist = dy * width + dx` (clamped to >= 1).
const DISTANCE_MAP: [(i32, i32); 120] = [
    (0, 1),  (1, 0),  (1, 1),  (-1, 1), (0, 2),  (2, 0),  (1, 2),  (-1, 2),
    (2, 1),  (-2, 1), (2, 2),  (-2, 2), (0, 3),  (3, 0),  (1, 3),  (-1, 3),
    (3, 1),  (-3, 1), (2, 3),  (-2, 3), (3, 2),  (-3, 2), (0, 4),  (4, 0),
    (1, 4),  (-1, 4), (4, 1),  (-4, 1), (3, 3),  (-3, 3), (2, 4),  (-2, 4),
    (4, 2),  (-4, 2), (0, 5),  (3, 4),  (-3, 4), (4, 3),  (-4, 3), (5, 0),
    (1, 5),  (-1, 5), (5, 1),  (-5, 1), (2, 5),  (-2, 5), (5, 2),  (-5, 2),
    (4, 4),  (-4, 4), (3, 5),  (-3, 5), (5, 3),  (-5, 3), (0, 6),  (6, 0),
    (1, 6),  (-1, 6), (6, 1),  (-6, 1), (2, 6),  (-2, 6), (6, 2),  (-6, 2),
    (4, 5),  (-4, 5), (5, 4),  (-5, 4), (3, 6),  (-3, 6), (6, 3),  (-6, 3),
    (0, 7),  (7, 0),  (1, 7),  (-1, 7), (5, 5),  (-5, 5), (7, 1),  (-7, 1),
    (4, 6),  (-4, 6), (6, 4),  (-6, 4), (2, 7),  (-2, 7), (7, 2),  (-7, 2),
    (3, 7),  (-3, 7), (7, 3),  (-7, 3), (5, 6),  (-5, 6), (6, 5),  (-6, 5),
    (8, 0),  (4, 7),  (-4, 7), (7, 4),  (-7, 4), (8, 1),  (8, 2),  (6, 6),
    (-6, 6), (8, 3),  (5, 7),  (-5, 7), (7, 5),  (-7, 5), (8, 4),  (6, 7),
    (-6, 7), (7, 6),  (-7, 6), (8, 5),  (7, 7),  (-7, 7), (8, 6),  (8, 7),
];

#[derive(Debug, Clone, Copy)]
pub struct Vp8lHeader {
    pub width: u32,
    pub height: u32,
    pub has_alpha: bool,
}

/// Parses the 5-byte VP8L header (signature, 14-bit width/height, alpha hint, version == 0).
pub fn parse_header(data: &[u8]) -> Result<Vp8lHeader> {
    if data.len() < 5 {
        return Err(Error::Truncated);
    }
    if data[0] != VP8L_MAGIC {
        return Err(Error::InvalidHeader);
    }
    let bits = u32::from_le_bytes([data[1], data[2], data[3], data[4]]);
    let width = (bits & 0x3FFF) + 1;
    let height = ((bits >> 14) & 0x3FFF) + 1;
    let has_alpha = ((bits >> 28) & 1) != 0;
    let version = (bits >> 29) & 0x07;
    if version != 0 || width > MAX_DIMENSION || height > MAX_DIMENSION {
        return Err(Error::InvalidHeader);
    }
    Ok(Vp8lHeader {
        width,
        height,
        has_alpha,
    })
}

/// Reusable VP8L lossless decoder holding scratch buffers across tiles/frames (INV-7).
#[derive(Default)]
pub struct Vp8lDecoder {
    pixels: Vec<u32>,
    unpack_scratch: Vec<u32>,
    color_cache: Vec<u32>,
    code_lengths_scratch: Vec<u8>,
    level1_scratch: HuffTable,
    discard_table: HuffTable,
    huff_image: Vec<u32>,
    htree_groups: Vec<HTreeGroup>,
    sub_htree_group: HTreeGroup,
    sub_color_cache: Vec<u32>,
}

impl Vp8lDecoder {
    /// Decodes a VP8L bitstream (including its 5-byte header) into tight BGRA.
    pub fn decode_to_bgra(&mut self, data: &[u8], dst: &mut [u8]) -> Result<()> {
        let hdr = parse_header(data)?;
        let width = hdr.width as usize;
        let height = hdr.height as usize;
        let total = width.checked_mul(height).ok_or(Error::InvalidHeader)?;
        if total > MAX_PIXELS {
            return Err(Error::DimensionMismatch);
        }
        if dst.len() < total * 4 {
            return Err(Error::BufferTooSmall);
        }

        let mut br = BitReader::new(&data[5..]);
        self.decode_image_with_transforms(&mut br, width, height)?;

        // Convert internal ARGB (`0xAA_RR_GG_BB`) to tight BGRA (`[B, G, R, A]`).
        let out = &mut dst[..total * 4];
        for (slot, &argb) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(self.pixels[..total].iter())
        {
            slot[0] = (argb & 0xFF) as u8;
            slot[1] = ((argb >> 8) & 0xFF) as u8;
            slot[2] = ((argb >> 16) & 0xFF) as u8;
            slot[3] = ((argb >> 24) & 0xFF) as u8;
        }
        Ok(())
    }

    /// Decodes a lossless `ALPH` chunk's VP8L bitstream (no 5-byte VP8L header!)
    /// and writes its green channel into `out[0..width*height]`.
    pub fn decode_alpha_plane(
        &mut self,
        data: &[u8],
        width: u32,
        height: u32,
        out: &mut [u8],
    ) -> Result<()> {
        let w = width as usize;
        let h = height as usize;
        let total = w.checked_mul(h).ok_or(Error::InvalidBitstream)?;
        if total > MAX_PIXELS || out.len() < total {
            return Err(Error::BufferTooSmall);
        }
        let mut br = BitReader::new(data);
        self.decode_image_with_transforms(&mut br, w, h)?;
        for (dst, &argb) in out[..total].iter_mut().zip(self.pixels[..total].iter()) {
            *dst = ((argb >> 8) & 0xFF) as u8;
        }
        Ok(())
    }

    fn decode_image_with_transforms(
        &mut self,
        br: &mut BitReader<'_>,
        orig_width: usize,
        orig_height: usize,
    ) -> Result<()> {
        let mut transforms: Vec<Transform> = Vec::with_capacity(4);
        let mut seen_mask: u8 = 0;
        let mut cur_width = orig_width;
        let cur_height = orig_height;

        while br.read_bit() != 0 {
            if br.is_eos() {
                return Err(Error::Truncated);
            }
            let ttype = br.read_bits(2);
            let bit = 1u8 << ttype;
            if (seen_mask & bit) != 0 {
                // RFC 9649 §3.4: each transform type may appear at most once.
                return Err(Error::InvalidBitstream);
            }
            seen_mask |= bit;

            match ttype {
                0 => {
                    // Predictor transform
                    let size_bits = br.read_bits(3) + 2;
                    let tw = subsample_size(cur_width, size_bits);
                    let th = subsample_size(cur_height, size_bits);
                    let data = self.decode_sub_image(br, tw, th)?;
                    transforms.push(Transform {
                        kind: TransformKind::Predictor,
                        bits: size_bits,
                        xsize: cur_width,
                        ysize: cur_height,
                        data,
                    });
                }
                1 => {
                    // Cross-color transform
                    let size_bits = br.read_bits(3) + 2;
                    let tw = subsample_size(cur_width, size_bits);
                    let th = subsample_size(cur_height, size_bits);
                    let data = self.decode_sub_image(br, tw, th)?;
                    transforms.push(Transform {
                        kind: TransformKind::CrossColor,
                        bits: size_bits,
                        xsize: cur_width,
                        ysize: cur_height,
                        data,
                    });
                }
                2 => {
                    // Subtract green transform
                    transforms.push(Transform {
                        kind: TransformKind::SubtractGreen,
                        bits: 0,
                        xsize: cur_width,
                        ysize: cur_height,
                        data: Vec::new(),
                    });
                }
                3 => {
                    // Color indexing transform
                    let color_table_size = br.read_bits(8) as usize + 1;
                    let mut raw_palette = self.decode_sub_image(br, color_table_size, 1)?;
                    // Delta-decode palette entries.
                    for i in 1..raw_palette.len() {
                        raw_palette[i] = add_pixels(raw_palette[i], raw_palette[i - 1]);
                    }
                    // Pad to 256 entries with 0x0000_0000 (RFC 9649 §3.4.4).
                    raw_palette.resize(256, 0);
                    let width_bits = if color_table_size <= 2 {
                        3
                    } else if color_table_size <= 4 {
                        2
                    } else if color_table_size <= 16 {
                        1
                    } else {
                        0
                    };
                    transforms.push(Transform {
                        kind: TransformKind::ColorIndexing,
                        bits: width_bits,
                        xsize: cur_width,
                        ysize: cur_height,
                        data: raw_palette,
                    });
                    cur_width = subsample_size(cur_width, width_bits);
                }
                _ => unreachable!(),
            }
        }

        if br.is_eos() {
            return Err(Error::Truncated);
        }

        // Decode main image into `self.pixels`.
        self.decode_main_image(br, cur_width, cur_height)?;

        // Apply inverse transforms in reverse order.
        for t in transforms.iter().rev() {
            match t.kind {
                TransformKind::Predictor => inverse_predictor(t, &mut self.pixels),
                TransformKind::CrossColor => inverse_cross_color(t, &mut self.pixels),
                TransformKind::SubtractGreen => {
                    inverse_subtract_green(&mut self.pixels[..t.xsize * t.ysize]);
                }
                TransformKind::ColorIndexing => {
                    inverse_color_indexing(t, &mut self.pixels, &mut self.unpack_scratch);
                }
            }
        }

        Ok(())
    }

    /// Decodes a non-top-level sub-image (predictor/color/palette/entropy image).
    /// Sub-images have no transforms and no meta-Huffman codes.
    fn decode_sub_image(
        &mut self,
        br: &mut BitReader<'_>,
        width: usize,
        height: usize,
    ) -> Result<Vec<u32>> {
        let total = width.checked_mul(height).ok_or(Error::InvalidBitstream)?;
        if total == 0 || total > MAX_PIXELS {
            return Err(Error::InvalidBitstream);
        }

        let cache_bits = read_color_cache_bits(br)?;
        let green_alphabet = NUM_LITERAL_CODES
            + NUM_LENGTH_CODES
            + if cache_bits > 0 { 1usize << cache_bits } else { 0 };

        read_huffman_code(
            br,
            green_alphabet,
            &mut self.code_lengths_scratch,
            &mut self.level1_scratch,
            &mut self.sub_htree_group.green,
        )?;
        read_huffman_code(
            br,
            NUM_LITERAL_CODES,
            &mut self.code_lengths_scratch,
            &mut self.level1_scratch,
            &mut self.sub_htree_group.red,
        )?;
        read_huffman_code(
            br,
            NUM_LITERAL_CODES,
            &mut self.code_lengths_scratch,
            &mut self.level1_scratch,
            &mut self.sub_htree_group.blue,
        )?;
        read_huffman_code(
            br,
            NUM_LITERAL_CODES,
            &mut self.code_lengths_scratch,
            &mut self.level1_scratch,
            &mut self.sub_htree_group.alpha,
        )?;
        read_huffman_code(
            br,
            NUM_DISTANCE_CODES,
            &mut self.code_lengths_scratch,
            &mut self.level1_scratch,
            &mut self.sub_htree_group.dist,
        )?;

        self.sub_color_cache.clear();
        if cache_bits > 0 {
            self.sub_color_cache.resize(1usize << cache_bits, 0);
        }

        let mut out = vec![0u32; total];
        decode_pixel_stream(
            br,
            width,
            height,
            cache_bits,
            &mut self.sub_color_cache,
            core::slice::from_ref(&self.sub_htree_group),
            &[],
            0,
            &mut out,
        )?;
        Ok(out)
    }

    fn decode_main_image(
        &mut self,
        br: &mut BitReader<'_>,
        width: usize,
        height: usize,
    ) -> Result<()> {
        let total = width.checked_mul(height).ok_or(Error::InvalidBitstream)?;
        if total == 0 || total > MAX_PIXELS {
            return Err(Error::InvalidBitstream);
        }

        let cache_bits = read_color_cache_bits(br)?;
        let green_alphabet = NUM_LITERAL_CODES
            + NUM_LENGTH_CODES
            + if cache_bits > 0 { 1usize << cache_bits } else { 0 };

        // Optional meta-Huffman entropy image (top-level only).
        let mut huff_bits: u32 = 0;
        let mut num_groups_max: usize = 1;
        let mut num_groups: usize = 1;
        let mut mapping: Option<Vec<i32>> = None;
        self.huff_image.clear();

        if br.read_bit() != 0 {
            huff_bits = br.read_bits(3) + 2;
            let hw = subsample_size(width, huff_bits);
            let hh = subsample_size(height, huff_bits);
            let mut himg = self.decode_sub_image(br, hw, hh)?;
            num_groups_max = 1;
            for px in &mut himg {
                let g = ((*px >> 8) & 0xFFFF) as usize;
                *px = g as u32;
                if g >= num_groups_max {
                    num_groups_max = g + 1;
                }
            }
            // Remap sparse high group indices to avoid allocating huge tables
            // on hostile entropy images (same technique as libwebp).
            if num_groups_max > 1000 || num_groups_max > total {
                let mut map = vec![-1i32; num_groups_max];
                let mut used = 0usize;
                for px in &mut himg {
                    let g = *px as usize;
                    if map[g] == -1 {
                        map[g] = used as i32;
                        used += 1;
                    }
                    *px = map[g] as u32;
                }
                num_groups = used;
                mapping = Some(map);
            } else {
                num_groups = num_groups_max;
            }
            self.huff_image = himg;
        }
        if br.is_eos() {
            return Err(Error::Truncated);
        }

        // Reuse `self.htree_groups` allocation across calls.
        while self.htree_groups.len() < num_groups {
            self.htree_groups.push(HTreeGroup::default());
        }

        for g in 0..num_groups_max {
            let mapped = match &mapping {
                Some(m) => {
                    if m[g] < 0 {
                        None
                    } else {
                        Some(m[g] as usize)
                    }
                }
                None => Some(g),
            };

            if let Some(dst_idx) = mapped {
                let grp = &mut self.htree_groups[dst_idx];
                read_huffman_code(
                    br,
                    green_alphabet,
                    &mut self.code_lengths_scratch,
                    &mut self.level1_scratch,
                    &mut grp.green,
                )?;
                read_huffman_code(
                    br,
                    NUM_LITERAL_CODES,
                    &mut self.code_lengths_scratch,
                    &mut self.level1_scratch,
                    &mut grp.red,
                )?;
                read_huffman_code(
                    br,
                    NUM_LITERAL_CODES,
                    &mut self.code_lengths_scratch,
                    &mut self.level1_scratch,
                    &mut grp.blue,
                )?;
                read_huffman_code(
                    br,
                    NUM_LITERAL_CODES,
                    &mut self.code_lengths_scratch,
                    &mut self.level1_scratch,
                    &mut grp.alpha,
                )?;
                read_huffman_code(
                    br,
                    NUM_DISTANCE_CODES,
                    &mut self.code_lengths_scratch,
                    &mut self.level1_scratch,
                    &mut grp.dist,
                )?;
            } else {
                // Unused group: must still parse & validate from bitstream.
                for &alpha_size in &[
                    green_alphabet,
                    NUM_LITERAL_CODES,
                    NUM_LITERAL_CODES,
                    NUM_LITERAL_CODES,
                    NUM_DISTANCE_CODES,
                ] {
                    read_huffman_code(
                        br,
                        alpha_size,
                        &mut self.code_lengths_scratch,
                        &mut self.level1_scratch,
                        &mut self.discard_table,
                    )?;
                }
            }
        }

        self.color_cache.clear();
        if cache_bits > 0 {
            self.color_cache.resize(1usize << cache_bits, 0);
        }

        self.pixels.clear();
        self.pixels.resize(total, 0);

        decode_pixel_stream(
            br,
            width,
            height,
            cache_bits,
            &mut self.color_cache,
            &self.htree_groups[..num_groups],
            &self.huff_image,
            huff_bits,
            &mut self.pixels[..total],
        )
    }
}

#[inline]
fn read_color_cache_bits(br: &mut BitReader<'_>) -> Result<u32> {
    if br.read_bit() == 0 {
        return Ok(0);
    }
    let bits = br.read_bits(4);
    if bits == 0 || bits > MAX_COLOR_CACHE_BITS {
        return Err(Error::InvalidBitstream);
    }
    Ok(bits)
}

#[inline]
fn read_prefix_value(br: &mut BitReader<'_>, prefix_code: u32) -> usize {
    if prefix_code < 4 {
        return (prefix_code + 1) as usize;
    }
    let extra_bits = (prefix_code - 2) >> 1;
    let offset = (2 + (prefix_code & 1)) << extra_bits;
    (offset + br.read_bits(extra_bits) + 1) as usize
}

#[inline]
fn plane_code_to_distance(width: usize, plane_code: usize) -> usize {
    if plane_code > 120 {
        plane_code - 120
    } else {
        let (dx, dy) = DISTANCE_MAP[plane_code - 1];
        let dist = dy * (width as i32) + dx;
        if dist < 1 { 1 } else { dist as usize }
    }
}

#[inline]
fn color_cache_insert(cache: &mut [u32], cache_shift: u32, argb: u32) {
    let idx = (argb.wrapping_mul(COLOR_CACHE_HASH_MUL) >> cache_shift) as usize;
    cache[idx] = argb;
}

#[allow(clippy::too_many_arguments)]
fn decode_pixel_stream(
    br: &mut BitReader<'_>,
    width: usize,
    height: usize,
    cache_bits: u32,
    color_cache: &mut [u32],
    groups: &[HTreeGroup],
    huff_image: &[u32],
    huff_bits: u32,
    out: &mut [u32],
) -> Result<()> {
    let total = width * height;
    let use_cache = cache_bits > 0;
    let cache_shift = 32u32.saturating_sub(cache_bits);
    let use_meta = !huff_image.is_empty();
    let huff_xsize = if use_meta {
        subsample_size(width, huff_bits)
    } else {
        0
    };
    let huff_mask = if use_meta { (1usize << huff_bits) - 1 } else { 0 };

    let mut pos = 0usize;
    let mut x = 0usize;
    let mut y = 0usize;
    let mut cur_group = &groups[0];
    if use_meta {
        cur_group = &groups[huff_image[0] as usize];
    }

    while pos < total {
        if use_meta && (x & huff_mask) == 0 {
            let gidx = huff_image[(y >> huff_bits) * huff_xsize + (x >> huff_bits)] as usize;
            cur_group = &groups[gidx];
        }

        let code = cur_group.green.read_symbol(br) as usize;
        if br.is_eos() {
            return Err(Error::Truncated);
        }

        if code < NUM_LITERAL_CODES {
            let red = cur_group.red.read_symbol(br) as u32;
            let blue = cur_group.blue.read_symbol(br) as u32;
            let alpha = cur_group.alpha.read_symbol(br) as u32;
            let argb = (alpha << 24) | (red << 16) | ((code as u32) << 8) | blue;
            out[pos] = argb;
            if use_cache {
                color_cache_insert(color_cache, cache_shift, argb);
            }
            pos += 1;
            x += 1;
            if x == width {
                x = 0;
                y += 1;
            }
        } else if code < NUM_LITERAL_CODES + NUM_LENGTH_CODES {
            let length_prefix = (code - NUM_LITERAL_CODES) as u32;
            let length = read_prefix_value(br, length_prefix);
            let dist_symbol = cur_group.dist.read_symbol(br) as u32;
            let plane_code = read_prefix_value(br, dist_symbol);
            if br.is_eos() {
                return Err(Error::Truncated);
            }
            let dist = plane_code_to_distance(width, plane_code);
            if dist > pos || pos + length > total {
                return Err(Error::InvalidBitstream);
            }

            // Copy `length` pixels from `pos - dist` (may overlap: RLE when dist < length).
            let src_start = pos - dist;
            for i in 0..length {
                let px = out[src_start + i];
                out[pos + i] = px;
                if use_cache {
                    color_cache_insert(color_cache, cache_shift, px);
                }
            }
            pos += length;
            x += length;
            while x >= width {
                x -= width;
                y += 1;
            }
            if use_meta && pos < total {
                let gidx = huff_image[(y >> huff_bits) * huff_xsize + (x >> huff_bits)] as usize;
                cur_group = &groups[gidx];
            }
        } else {
            // Color cache lookup.
            let cache_idx = code - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
            if !use_cache || cache_idx >= color_cache.len() {
                return Err(Error::InvalidBitstream);
            }
            let argb = color_cache[cache_idx];
            out[pos] = argb;
            pos += 1;
            x += 1;
            if x == width {
                x = 0;
                y += 1;
            }
        }
    }

    if br.is_eos() {
        return Err(Error::Truncated);
    }
    Ok(())
}
