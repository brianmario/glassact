//! VP8L lossless bitstream decoder (RFC 9649 §3).

#![forbid(unsafe_code)]

use crate::bitreader::BitReader;
use crate::vp8l_huffman::{
    HTreeGroup, HuffTable, PACKED_DRAIN_LIMIT, PACKED_MASK, PACKED_MISS, PACKED_SIZE, ROOT_SIZE, decode_fast_root_n,
    read_huffman_code,
};
use crate::vp8l_transforms::{
    Transform, TransformKind, add_pixels, inverse_color_indexing, inverse_cross_color, inverse_predictor,
    inverse_subtract_green, subsample_size,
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
    (0, 1),
    (1, 0),
    (1, 1),
    (-1, 1),
    (0, 2),
    (2, 0),
    (1, 2),
    (-1, 2),
    (2, 1),
    (-2, 1),
    (2, 2),
    (-2, 2),
    (0, 3),
    (3, 0),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
    (2, 3),
    (-2, 3),
    (3, 2),
    (-3, 2),
    (0, 4),
    (4, 0),
    (1, 4),
    (-1, 4),
    (4, 1),
    (-4, 1),
    (3, 3),
    (-3, 3),
    (2, 4),
    (-2, 4),
    (4, 2),
    (-4, 2),
    (0, 5),
    (3, 4),
    (-3, 4),
    (4, 3),
    (-4, 3),
    (5, 0),
    (1, 5),
    (-1, 5),
    (5, 1),
    (-5, 1),
    (2, 5),
    (-2, 5),
    (5, 2),
    (-5, 2),
    (4, 4),
    (-4, 4),
    (3, 5),
    (-3, 5),
    (5, 3),
    (-5, 3),
    (0, 6),
    (6, 0),
    (1, 6),
    (-1, 6),
    (6, 1),
    (-6, 1),
    (2, 6),
    (-2, 6),
    (6, 2),
    (-6, 2),
    (4, 5),
    (-4, 5),
    (5, 4),
    (-5, 4),
    (3, 6),
    (-3, 6),
    (6, 3),
    (-6, 3),
    (0, 7),
    (7, 0),
    (1, 7),
    (-1, 7),
    (5, 5),
    (-5, 5),
    (7, 1),
    (-7, 1),
    (4, 6),
    (-4, 6),
    (6, 4),
    (-6, 4),
    (2, 7),
    (-2, 7),
    (7, 2),
    (-7, 2),
    (3, 7),
    (-3, 7),
    (7, 3),
    (-7, 3),
    (5, 6),
    (-5, 6),
    (6, 5),
    (-6, 5),
    (8, 0),
    (4, 7),
    (-4, 7),
    (7, 4),
    (-7, 4),
    (8, 1),
    (8, 2),
    (6, 6),
    (-6, 6),
    (8, 3),
    (5, 7),
    (-5, 7),
    (7, 5),
    (-7, 5),
    (8, 4),
    (6, 7),
    (-6, 7),
    (7, 6),
    (-7, 6),
    (8, 5),
    (7, 7),
    (-7, 7),
    (8, 6),
    (8, 7),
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
    sorted_scratch: Vec<u16>,
    level1_scratch: HuffTable,
    discard_table: HuffTable,
    huff_image: Vec<u32>,
    huff_map: Vec<i32>,
    htree_groups: Vec<HTreeGroup>,
    sub_htree_group: HTreeGroup,
    sub_color_cache: Vec<u32>,
    transforms: [Transform; 4],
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
        for (slot, &argb) in out.as_chunks_mut::<4>().0.iter_mut().zip(self.pixels[..total].iter()) {
            *slot = argb.to_le_bytes();
        }
        Ok(())
    }

    /// Decodes a VP8L bitstream into internal ARGB scratch (`0xAA_RR_GG_BB`) and
    /// returns a slice view of the decoded `width * height` pixels.
    pub fn decode_to_argb_slice(&mut self, data: &[u8]) -> Result<&[u32]> {
        let hdr = parse_header(data)?;
        let width = hdr.width as usize;
        let height = hdr.height as usize;
        let total = width.checked_mul(height).ok_or(Error::InvalidHeader)?;
        if total > MAX_PIXELS {
            return Err(Error::DimensionMismatch);
        }
        let mut br = BitReader::new(&data[5..]);
        self.decode_image_with_transforms(&mut br, width, height)?;
        Ok(&self.pixels[..total])
    }

    /// Decodes a lossless `ALPH` chunk's VP8L bitstream (no 5-byte VP8L header!)
    /// and writes its green channel into `out[0..width*height]`.
    pub fn decode_alpha_plane(&mut self, data: &[u8], width: u32, height: u32, out: &mut [u8]) -> Result<()> {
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
        let mut order = [0usize; 4];
        let mut num_transforms = 0usize;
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
            let slot = ttype as usize;
            order[num_transforms] = slot;
            num_transforms += 1;

            match ttype {
                0 => {
                    // Predictor transform
                    let size_bits = br.read_bits(3) + 2;
                    let tw = subsample_size(cur_width, size_bits);
                    let th = subsample_size(cur_height, size_bits);
                    let mut buf = core::mem::take(&mut self.transforms[slot].data);
                    let res = self.decode_sub_image_into(br, tw, th, &mut buf);
                    self.transforms[slot] = Transform {
                        kind: TransformKind::Predictor,
                        bits: size_bits,
                        xsize: cur_width,
                        ysize: cur_height,
                        data: buf,
                    };
                    res?;
                }
                1 => {
                    // Cross-color transform
                    let size_bits = br.read_bits(3) + 2;
                    let tw = subsample_size(cur_width, size_bits);
                    let th = subsample_size(cur_height, size_bits);
                    let mut buf = core::mem::take(&mut self.transforms[slot].data);
                    let res = self.decode_sub_image_into(br, tw, th, &mut buf);
                    self.transforms[slot] = Transform {
                        kind: TransformKind::CrossColor,
                        bits: size_bits,
                        xsize: cur_width,
                        ysize: cur_height,
                        data: buf,
                    };
                    res?;
                }
                2 => {
                    // Subtract green transform
                    let t = &mut self.transforms[slot];
                    t.kind = TransformKind::SubtractGreen;
                    t.bits = 0;
                    t.xsize = cur_width;
                    t.ysize = cur_height;
                }
                3 => {
                    // Color indexing transform
                    let color_table_size = br.read_bits(8) as usize + 1;
                    let mut buf = core::mem::take(&mut self.transforms[slot].data);
                    let res = self.decode_sub_image_into(br, color_table_size, 1, &mut buf);
                    if res.is_ok() {
                        // Delta-decode palette entries.
                        for i in 1..color_table_size {
                            buf[i] = add_pixels(buf[i], buf[i - 1]);
                        }
                        // Pad unused palette entries [color_table_size..256) with 0x0000_0000 (RFC 9649 §3.4.4).
                        if buf.len() < 256 {
                            buf.resize(256, 0);
                        }
                        buf[color_table_size..256].fill(0);
                    }
                    let width_bits = if color_table_size <= 2 {
                        3
                    } else if color_table_size <= 4 {
                        2
                    } else if color_table_size <= 16 {
                        1
                    } else {
                        0
                    };
                    self.transforms[slot] = Transform {
                        kind: TransformKind::ColorIndexing,
                        bits: width_bits,
                        xsize: cur_width,
                        ysize: cur_height,
                        data: buf,
                    };
                    res?;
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
        for &slot in order[..num_transforms].iter().rev() {
            let t = &self.transforms[slot];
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

    /// Decodes a non-top-level sub-image (predictor/color/palette/entropy image) into `out`,
    /// reusing `out`'s allocation across tiles without redundant zero-fills.
    fn decode_sub_image_into(
        &mut self,
        br: &mut BitReader<'_>,
        width: usize,
        height: usize,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        let total = width.checked_mul(height).ok_or(Error::InvalidBitstream)?;
        if total == 0 || total > MAX_PIXELS {
            return Err(Error::InvalidBitstream);
        }

        let cache_bits = read_color_cache_bits(br)?;
        let green_alphabet =
            NUM_LITERAL_CODES + NUM_LENGTH_CODES + if cache_bits > 0 { 1usize << cache_bits } else { 0 };

        read_huffman_code(
            br,
            green_alphabet,
            &mut self.code_lengths_scratch,
            &mut self.sorted_scratch,
            &mut self.level1_scratch,
            &mut self.sub_htree_group.green,
        )?;
        read_huffman_code(
            br,
            NUM_LITERAL_CODES,
            &mut self.code_lengths_scratch,
            &mut self.sorted_scratch,
            &mut self.level1_scratch,
            &mut self.sub_htree_group.red,
        )?;
        read_huffman_code(
            br,
            NUM_LITERAL_CODES,
            &mut self.code_lengths_scratch,
            &mut self.sorted_scratch,
            &mut self.level1_scratch,
            &mut self.sub_htree_group.blue,
        )?;
        read_huffman_code(
            br,
            NUM_LITERAL_CODES,
            &mut self.code_lengths_scratch,
            &mut self.sorted_scratch,
            &mut self.level1_scratch,
            &mut self.sub_htree_group.alpha,
        )?;
        read_huffman_code(
            br,
            NUM_DISTANCE_CODES,
            &mut self.code_lengths_scratch,
            &mut self.sorted_scratch,
            &mut self.level1_scratch,
            &mut self.sub_htree_group.dist,
        )?;
        self.sub_htree_group.prepare(false);

        self.sub_color_cache.clear();
        if cache_bits > 0 {
            self.sub_color_cache.resize(1usize << cache_bits, 0);
        }

        if out.len() < total {
            out.resize(total, 0);
        }
        decode_pixel_stream(
            br,
            width,
            height,
            cache_bits,
            &mut self.sub_color_cache,
            core::slice::from_ref(&self.sub_htree_group),
            &[],
            0,
            &mut out[..total],
        )
    }

    fn decode_main_image(&mut self, br: &mut BitReader<'_>, width: usize, height: usize) -> Result<()> {
        let total = width.checked_mul(height).ok_or(Error::InvalidBitstream)?;
        if total == 0 || total > MAX_PIXELS {
            return Err(Error::InvalidBitstream);
        }

        let cache_bits = read_color_cache_bits(br)?;
        let green_alphabet =
            NUM_LITERAL_CODES + NUM_LENGTH_CODES + if cache_bits > 0 { 1usize << cache_bits } else { 0 };

        // Optional meta-Huffman entropy image (top-level only).
        let mut huff_bits: u32 = 0;
        let mut num_groups_max: usize = 1;
        let mut num_groups: usize = 1;
        let mut has_mapping = false;
        let mut huff_len = 0usize;

        if br.read_bit() != 0 {
            huff_bits = br.read_bits(3) + 2;
            let hw = subsample_size(width, huff_bits);
            let hh = subsample_size(height, huff_bits);
            huff_len = hw * hh;
            let mut himg = core::mem::take(&mut self.huff_image);
            let res = self.decode_sub_image_into(br, hw, hh, &mut himg);
            if let Err(e) = res {
                self.huff_image = himg;
                return Err(e);
            }
            num_groups_max = 1;
            for px in &mut himg[..huff_len] {
                let g = ((*px >> 8) & 0xFFFF) as usize;
                *px = g as u32;
                if g >= num_groups_max {
                    num_groups_max = g + 1;
                }
            }
            // Remap sparse high group indices to avoid allocating huge tables
            // on hostile entropy images (same technique as libwebp), reusing `self.huff_map`.
            if num_groups_max > 1000 || num_groups_max > total {
                if self.huff_map.len() < num_groups_max {
                    self.huff_map.resize(num_groups_max, -1);
                }
                self.huff_map[..num_groups_max].fill(-1);
                let mut used = 0usize;
                for px in &mut himg[..huff_len] {
                    let g = *px as usize;
                    if self.huff_map[g] == -1 {
                        self.huff_map[g] = used as i32;
                        used += 1;
                    }
                    *px = self.huff_map[g] as u32;
                }
                num_groups = used;
                has_mapping = true;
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

        let build_packed = total >= 256;
        for g in 0..num_groups_max {
            let mapped = if has_mapping {
                let m = self.huff_map[g];
                if m < 0 { None } else { Some(m as usize) }
            } else {
                Some(g)
            };

            if let Some(dst_idx) = mapped {
                let grp = &mut self.htree_groups[dst_idx];
                read_huffman_code(
                    br,
                    green_alphabet,
                    &mut self.code_lengths_scratch,
                    &mut self.sorted_scratch,
                    &mut self.level1_scratch,
                    &mut grp.green,
                )?;
                read_huffman_code(
                    br,
                    NUM_LITERAL_CODES,
                    &mut self.code_lengths_scratch,
                    &mut self.sorted_scratch,
                    &mut self.level1_scratch,
                    &mut grp.red,
                )?;
                read_huffman_code(
                    br,
                    NUM_LITERAL_CODES,
                    &mut self.code_lengths_scratch,
                    &mut self.sorted_scratch,
                    &mut self.level1_scratch,
                    &mut grp.blue,
                )?;
                read_huffman_code(
                    br,
                    NUM_LITERAL_CODES,
                    &mut self.code_lengths_scratch,
                    &mut self.sorted_scratch,
                    &mut self.level1_scratch,
                    &mut grp.alpha,
                )?;
                read_huffman_code(
                    br,
                    NUM_DISTANCE_CODES,
                    &mut self.code_lengths_scratch,
                    &mut self.sorted_scratch,
                    &mut self.level1_scratch,
                    &mut grp.dist,
                )?;
                grp.prepare(build_packed);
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
                        &mut self.sorted_scratch,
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

        if self.pixels.len() < total {
            self.pixels.resize(total, 0);
        }

        // If a meta-Huffman image resolves to a single active group, skip meta-group
        // coordinate tracking entirely in the pixel loop.
        let active_huff = if num_groups > 1 {
            &self.huff_image[..huff_len]
        } else {
            // For single-group non-trivial images (`total >= 256`), expand root tables
            // to 256 entries so the hot pixel loop indexes `&[u32; 256]` directly with
            // zero bounds checks and zero enum dispatch.
            if total >= 256 {
                let grp = &mut self.htree_groups[0];
                if grp.trivial_code.is_none() {
                    grp.green.ensure_fast_root();
                    if grp.trivial_arb.is_none() {
                        grp.red.ensure_fast_root();
                        grp.blue.ensure_fast_root();
                        if grp.alpha.single_symbol().is_none() {
                            grp.alpha.ensure_fast_root();
                        }
                    }
                }
            }
            &[]
        };

        decode_pixel_stream(
            br,
            width,
            height,
            cache_bits,
            &mut self.color_cache,
            &self.htree_groups[..num_groups],
            active_huff,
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

#[inline(always)]
fn read_prefix_value(br: &mut BitReader<'_>, prefix_code: u32) -> usize {
    if prefix_code < 4 {
        return (prefix_code + 1) as usize;
    }
    let extra_bits = (prefix_code - 2) >> 1;
    let offset = (2 + (prefix_code & 1)) << extra_bits;
    (offset + br.read_bits(extra_bits) + 1) as usize
}

#[inline(always)]
fn plane_code_to_distance(width: usize, plane_code: usize) -> usize {
    if plane_code > 120 {
        plane_code - 120
    } else {
        let (dx, dy) = DISTANCE_MAP[plane_code - 1];
        let dist = dy * (width as i32) + dx;
        if dist < 1 { 1 } else { dist as usize }
    }
}

#[inline(always)]
fn color_cache_insert(cache: &mut [u32], cache_shift: u32, argb: u32) {
    let idx = (argb.wrapping_mul(COLOR_CACHE_HASH_MUL) >> cache_shift) as usize;
    cache[idx] = argb;
}

/// Lazily inserts pending pixels `[cache_pos..pos)` into `color_cache` on demand.
#[inline]
fn catch_up_color_cache(out: &[u32], cache_pos: &mut usize, pos: usize, color_cache: &mut [u32], cache_shift: u32) {
    let start = *cache_pos;
    if start < pos {
        for &px in &out[start..pos] {
            color_cache_insert(color_cache, cache_shift, px);
        }
        *cache_pos = pos;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn copy_lz77_lazy(
    out: &mut [u32],
    pos: usize,
    dist: usize,
    length: usize,
    use_cache: bool,
    cache_pos: &mut usize,
    color_cache: &mut [u32],
    cache_shift: u32,
) {
    let src_start = pos - dist;
    if dist == 1 {
        let px = out[src_start];
        out[pos..pos + length].fill(px);
        // For long solid runs with color cache enabled, avoid re-hashing the same
        // pixel `length` times when a future cache lookup catches up.
        if use_cache && length >= 16 {
            catch_up_color_cache(out, cache_pos, pos, color_cache, cache_shift);
            color_cache_insert(color_cache, cache_shift, px);
            *cache_pos = pos + length;
        }
    } else if dist >= length {
        out.copy_within(src_start..src_start + length, pos);
    } else {
        let mut copied = dist;
        out.copy_within(src_start..pos, pos);
        while copied < length {
            let chunk = copied.min(length - copied);
            out.copy_within(pos..pos + chunk, pos + copied);
            copied += chunk;
        }
    }
}

#[inline(always)]
fn read_prefix_cached(buf: &mut u64, prefix_code: u32) -> (usize, u32) {
    if prefix_code < 4 {
        return ((prefix_code + 1) as usize, 0);
    }
    let extra_bits = (prefix_code - 2) >> 1;
    let offset = (2 + (prefix_code & 1)) << extra_bits;
    let extra = (*buf as u32) & ((1u32 << extra_bits) - 1);
    *buf >>= extra_bits;
    ((offset + extra + 1) as usize, extra_bits)
}

#[inline(always)]
fn refill_consumed(data: &[u8], safe_end: usize, byte_pos: &mut usize, buf: &mut u64, consumed: &mut u32) -> bool {
    *byte_pos += (*consumed >> 3) as usize;
    *consumed &= 7;
    if *byte_pos > safe_end {
        return false;
    }
    let chunk: [u8; 8] = data[*byte_pos..*byte_pos + 8].try_into().unwrap();
    *buf = u64::from_le_bytes(chunk) >> *consumed;
    true
}

/// Register-resident bit-stream + pixel cursor passed BY VALUE to cold non-literal helpers
/// so LLVM never allocates stack `alloca` slots for `(byte_pos, buf, consumed, pos)`.
#[derive(Clone, Copy)]
struct StreamState {
    byte_pos: usize,
    buf: u64,
    consumed: u32,
    pos: usize,
}

/// Cold-path state for LZ77 back-references and color-cache lookups, passed behind a
/// single pointer register so single-group literal hot loops keep zero stack spills.
struct NonLiteralCtx<'a, 'b> {
    br: &'a mut BitReader<'b>,
    width: usize,
    use_cache: bool,
    cache_pos: &'a mut usize,
    color_cache: &'a mut [u32],
    cache_shift: u32,
}

/// Inline non-literal (LZ77 + color-cache) handler for LZ77-heavy loops (`trivial_arb`
/// and multi-group keyframe stripes) so back-references avoid cold call overhead.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn handle_non_literal_inline(
    code: u16,
    dist_table: &HuffTable,
    data: &[u8],
    safe_end: usize,
    byte_pos: &mut usize,
    buf: &mut u64,
    consumed: &mut u32,
    out: &mut [u32],
    pos: &mut usize,
    ctx: &mut NonLiteralCtx<'_, '_>,
) -> Result<bool> {
    if code < (NUM_LITERAL_CODES + NUM_LENGTH_CODES) as u16 {
        let (length, b_len) = read_prefix_cached(buf, (code as u32) - NUM_LITERAL_CODES as u32);
        *consumed += b_len;
        let (dist, fast_ok) = if *consumed <= 31 || refill_consumed(data, safe_end, byte_pos, buf, consumed) {
            let (dsym, b_ds) = dist_table.decode_cached_n(buf);
            let (plane_code, b_de) = read_prefix_cached(buf, dsym as u32);
            *consumed += b_ds + b_de;
            (plane_code_to_distance(ctx.width, plane_code), true)
        } else {
            ctx.br.seek_bit_pos(*byte_pos * 8 + *consumed as usize);
            let dsym = dist_table.read_symbol(ctx.br) as u32;
            let plane_code = read_prefix_value(ctx.br, dsym);
            if ctx.br.is_eos() {
                return Err(Error::Truncated);
            }
            (plane_code_to_distance(ctx.width, plane_code), false)
        };
        if dist > *pos || *pos + length > out.len() {
            return Err(Error::InvalidBitstream);
        }
        copy_lz77_lazy(
            out,
            *pos,
            dist,
            length,
            ctx.use_cache,
            ctx.cache_pos,
            ctx.color_cache,
            ctx.cache_shift,
        );
        *pos += length;
        Ok(fast_ok)
    } else {
        let cache_idx = (code as usize) - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
        if !ctx.use_cache || cache_idx >= ctx.color_cache.len() {
            return Err(Error::InvalidBitstream);
        }
        catch_up_color_cache(out, ctx.cache_pos, *pos, ctx.color_cache, ctx.cache_shift);
        out[*pos] = ctx.color_cache[cache_idx];
        *pos += 1;
        Ok(true)
    }
}

/// Outlined non-literal (LZ77 + color-cache) handler for literal-heavy single-group loops.
/// Takes `StreamState` by value and returns `(updated_state, fast_ok)` so callers never
/// take the address of hot loop registers.
#[cold]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn handle_non_literal_cached(
    code: u16,
    dist_table: &HuffTable,
    data: &[u8],
    safe_end: usize,
    mut st: StreamState,
    out: &mut [u32],
    ctx: &mut NonLiteralCtx<'_, '_>,
) -> Result<(StreamState, bool)> {
    let fast_ok = handle_non_literal_inline(
        code,
        dist_table,
        data,
        safe_end,
        &mut st.byte_pos,
        &mut st.buf,
        &mut st.consumed,
        out,
        &mut st.pos,
        ctx,
    )?;
    Ok((st, fast_ok))
}

/// Dedicated `#[inline(never)]` single-group constant-alpha hot loop (photos & rich tiles).
/// Const-specialized on `OPAQUE_FF` so `0xFF00_0000` uses an immediate `orr` (0 registers),
/// passes `StreamState` by value to the `#[cold]` non-literal handler (0 stack `alloca`s),
/// and derives root slices from `g_ent/r_ent/b_ent` so root and subtable share base registers.
#[inline(never)]
fn decode_single_opaque_fast<const OPAQUE_FF: bool>(
    g_ent: &[u32],
    r_ent: &[u32],
    b_ent: &[u32],
    dist_table: &HuffTable,
    alpha_hi: u32,
    out: &mut [u32],
    ctx: &mut NonLiteralCtx<'_, '_>,
) -> Result<usize> {
    let (Some(g_root), Some(r_root), Some(b_root)) = (
        g_ent.first_chunk::<ROOT_SIZE>(),
        r_ent.first_chunk::<ROOT_SIZE>(),
        b_ent.first_chunk::<ROOT_SIZE>(),
    ) else {
        return Ok(0);
    };
    let total = out.len();
    let data = ctx.br.data();
    let Some(safe_end) = data.len().checked_sub(8) else {
        return Ok(0);
    };

    let start_bit = ctx.br.bit_pos();
    let mut byte_pos = start_bit >> 3;
    let mut consumed = (start_bit & 7) as u32;
    if byte_pos > safe_end {
        return Ok(0);
    }
    let chunk: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
    let mut buf = u64::from_le_bytes(chunk) >> consumed;
    let mut pos = 0usize;
    let mut synced = false;

    while pos < total {
        if consumed > 19 {
            byte_pos += (consumed >> 3) as usize;
            consumed &= 7;
            if byte_pos > safe_end {
                break;
            }
            let c: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
            buf = u64::from_le_bytes(c) >> consumed;
        }
        let (code, b_g) = decode_fast_root_n(g_root, g_ent, &mut buf);
        if code < NUM_LITERAL_CODES as u16 {
            let (r, b_r) = decode_fast_root_n(r_root, r_ent, &mut buf);
            let (b, b_b) = decode_fast_root_n(b_root, b_ent, &mut buf);
            consumed += b_g + b_r + b_b;
            let a = if OPAQUE_FF { 0xFF00_0000 } else { alpha_hi };
            out[pos] = a | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
            pos += 1;
        } else {
            consumed += b_g;
            let (st, fast_ok) = handle_non_literal_cached(
                code,
                dist_table,
                data,
                safe_end,
                StreamState {
                    byte_pos,
                    buf,
                    consumed,
                    pos,
                },
                out,
                ctx,
            )?;
            byte_pos = st.byte_pos;
            buf = st.buf;
            consumed = st.consumed;
            pos = st.pos;
            if !fast_ok {
                synced = true;
                break;
            }
        }
    }

    if !synced {
        ctx.br.seek_bit_pos(byte_pos * 8 + consumed as usize);
    }
    Ok(pos)
}

/// Dedicated `#[inline(never)]` single-group packed-table hot loop with constant alpha
/// (UI, text, and opaque screen tiles). Uses single-load `u64` packed entries (bit 63 == 0
/// means direct ARGB literal with unmasked `(packed >> 32)` length), multi-pixel drain,
/// and by-value `StreamState` handoff for zero stack spills.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_single_packed_opaque_fast<const OPAQUE_FF: bool>(
    packed_tbl: &[u64; PACKED_SIZE],
    g_ent: &[u32],
    r_ent: &[u32],
    b_ent: &[u32],
    dist_table: &HuffTable,
    alpha_hi: u32,
    out: &mut [u32],
    ctx: &mut NonLiteralCtx<'_, '_>,
) -> Result<usize> {
    let (Some(g_root), Some(r_root), Some(b_root)) = (
        g_ent.first_chunk::<ROOT_SIZE>(),
        r_ent.first_chunk::<ROOT_SIZE>(),
        b_ent.first_chunk::<ROOT_SIZE>(),
    ) else {
        return Ok(0);
    };
    let total = out.len();
    let data = ctx.br.data();
    let Some(safe_end) = data.len().checked_sub(8) else {
        return Ok(0);
    };

    let start_bit = ctx.br.bit_pos();
    let mut byte_pos = start_bit >> 3;
    let mut consumed = (start_bit & 7) as u32;
    if byte_pos > safe_end {
        return Ok(0);
    }
    let chunk: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
    let mut buf = u64::from_le_bytes(chunk) >> consumed;
    let mut pos = 0usize;
    let mut synced = false;

    while pos < total {
        if consumed > 19 {
            byte_pos += (consumed >> 3) as usize;
            consumed &= 7;
            if byte_pos > safe_end {
                break;
            }
            let c: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
            buf = u64::from_le_bytes(c) >> consumed;
        }
        let packed = packed_tbl[(buf & PACKED_MASK) as usize];
        let (code, b_g): (u16, u32) = if (packed as i64) >= 0 {
            let n = (packed >> 32) as u32;
            out[pos] = packed as u32;
            pos += 1;
            buf >>= n;
            consumed += n;
            // Drain additional packed literals while >= PACKED_BITS valid bits remain in `buf`.
            while pos < total && consumed <= PACKED_DRAIN_LIMIT {
                let p2 = packed_tbl[(buf & PACKED_MASK) as usize];
                if (p2 as i64) < 0 {
                    break;
                }
                let n2 = (p2 >> 32) as u32;
                out[pos] = p2 as u32;
                pos += 1;
                buf >>= n2;
                consumed += n2;
            }
            continue;
        } else if packed != PACKED_MISS {
            let n = ((packed >> 32) as u32) & 0x3F;
            buf >>= n;
            (packed as u16, n)
        } else {
            decode_fast_root_n(g_root, g_ent, &mut buf)
        };

        if code < NUM_LITERAL_CODES as u16 {
            let (r, b_r) = decode_fast_root_n(r_root, r_ent, &mut buf);
            let (b, b_b) = decode_fast_root_n(b_root, b_ent, &mut buf);
            consumed += b_g + b_r + b_b;
            let a = if OPAQUE_FF { 0xFF00_0000 } else { alpha_hi };
            out[pos] = a | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
            pos += 1;
        } else {
            consumed += b_g;
            if !handle_non_literal_inline(
                code,
                dist_table,
                data,
                safe_end,
                &mut byte_pos,
                &mut buf,
                &mut consumed,
                out,
                &mut pos,
                ctx,
            )? {
                synced = true;
                break;
            }
        }
    }

    if !synced {
        ctx.br.seek_bit_pos(byte_pos * 8 + consumed as usize);
    }
    Ok(pos)
}

/// Dedicated `#[inline(never)]` single-group packed-table hot loop with variable alpha.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_single_packed_alpha_fast(
    grp: &HTreeGroup,
    g_ent: &[u32],
    r_ent: &[u32],
    b_ent: &[u32],
    a_ent: &[u32],
    out: &mut [u32],
    ctx: &mut NonLiteralCtx<'_, '_>,
) -> Result<usize> {
    let (Some(g_root), Some(r_root), Some(b_root), Some(a_root)) = (
        g_ent.first_chunk::<ROOT_SIZE>(),
        r_ent.first_chunk::<ROOT_SIZE>(),
        b_ent.first_chunk::<ROOT_SIZE>(),
        a_ent.first_chunk::<ROOT_SIZE>(),
    ) else {
        return Ok(0);
    };
    let total = out.len();
    let data = ctx.br.data();
    let Some(safe_end) = data.len().checked_sub(8) else {
        return Ok(0);
    };

    let start_bit = ctx.br.bit_pos();
    let mut byte_pos = start_bit >> 3;
    let mut consumed = (start_bit & 7) as u32;
    if byte_pos > safe_end {
        return Ok(0);
    }
    let chunk: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
    let mut buf = u64::from_le_bytes(chunk) >> consumed;
    let mut pos = 0usize;
    let mut synced = false;

    while pos < total {
        if consumed > 7 {
            byte_pos += (consumed >> 3) as usize;
            consumed &= 7;
            if byte_pos > safe_end {
                break;
            }
            let c: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
            buf = u64::from_le_bytes(c) >> consumed;
        }
        let packed = grp.packed[(buf & PACKED_MASK) as usize];
        let (code, b_g): (u16, u32) = if (packed as i64) >= 0 {
            let n = (packed >> 32) as u32;
            out[pos] = packed as u32;
            pos += 1;
            buf >>= n;
            consumed += n;
            while pos < total && consumed <= PACKED_DRAIN_LIMIT {
                let p2 = grp.packed[(buf & PACKED_MASK) as usize];
                if (p2 as i64) < 0 {
                    break;
                }
                let n2 = (p2 >> 32) as u32;
                out[pos] = p2 as u32;
                pos += 1;
                buf >>= n2;
                consumed += n2;
            }
            continue;
        } else if packed != PACKED_MISS {
            let n = ((packed >> 32) as u32) & 0x3F;
            buf >>= n;
            (packed as u16, n)
        } else {
            decode_fast_root_n(g_root, g_ent, &mut buf)
        };

        if code < NUM_LITERAL_CODES as u16 {
            let (r, b_r) = decode_fast_root_n(r_root, r_ent, &mut buf);
            let (b, b_b) = decode_fast_root_n(b_root, b_ent, &mut buf);
            consumed += b_g + b_r + b_b;
            if grp.one_fill_literal
                || consumed <= 49
                || refill_consumed(data, safe_end, &mut byte_pos, &mut buf, &mut consumed)
            {
                let (a, b_a) = decode_fast_root_n(a_root, a_ent, &mut buf);
                consumed += b_a;
                out[pos] = ((a as u32) << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
            } else {
                ctx.br.seek_bit_pos(byte_pos * 8 + consumed as usize);
                let a = grp.alpha.read_symbol(ctx.br) as u32;
                if ctx.br.is_eos() {
                    return Err(Error::Truncated);
                }
                out[pos] = (a << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                pos += 1;
                synced = true;
                break;
            }
            pos += 1;
        } else {
            consumed += b_g;
            let (st, fast_ok) = handle_non_literal_cached(
                code,
                &grp.dist,
                data,
                safe_end,
                StreamState {
                    byte_pos,
                    buf,
                    consumed,
                    pos,
                },
                out,
                ctx,
            )?;
            byte_pos = st.byte_pos;
            buf = st.buf;
            consumed = st.consumed;
            pos = st.pos;
            if !fast_ok {
                synced = true;
                break;
            }
        }
    }

    if !synced {
        ctx.br.seek_bit_pos(byte_pos * 8 + consumed as usize);
    }
    Ok(pos)
}

/// Dedicated `#[inline(never)]` single-group trivial-ARB hot loop (palette / delta tiles).
#[inline(never)]
fn decode_single_trivial_arb_fast(
    g_ent: &[u32],
    dist_table: &HuffTable,
    arb: u32,
    out: &mut [u32],
    ctx: &mut NonLiteralCtx<'_, '_>,
) -> Result<usize> {
    let Some(g_root) = g_ent.first_chunk::<ROOT_SIZE>() else {
        return Ok(0);
    };
    let total = out.len();
    let data = ctx.br.data();
    let Some(safe_end) = data.len().checked_sub(8) else {
        return Ok(0);
    };

    let start_bit = ctx.br.bit_pos();
    let mut byte_pos = start_bit >> 3;
    let mut consumed = (start_bit & 7) as u32;
    if byte_pos > safe_end {
        return Ok(0);
    }
    let chunk: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
    let mut buf = u64::from_le_bytes(chunk) >> consumed;
    let mut pos = 0usize;
    let mut synced = false;

    while pos < total {
        if consumed > 39 {
            byte_pos += (consumed >> 3) as usize;
            consumed &= 7;
            if byte_pos > safe_end {
                break;
            }
            let c: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
            buf = u64::from_le_bytes(c) >> consumed;
        }
        let (code, b_g) = decode_fast_root_n(g_root, g_ent, &mut buf);
        consumed += b_g;
        if code < NUM_LITERAL_CODES as u16 {
            out[pos] = arb | ((code as u32) << 8);
            pos += 1;
        } else if !handle_non_literal_inline(
            code,
            dist_table,
            data,
            safe_end,
            &mut byte_pos,
            &mut buf,
            &mut consumed,
            out,
            &mut pos,
            ctx,
        )? {
            synced = true;
            break;
        }
    }

    if !synced {
        ctx.br.seek_bit_pos(byte_pos * 8 + consumed as usize);
    }
    Ok(pos)
}

/// Dedicated `#[inline(never)]` multi-group meta-Huffman fast loop using merged horizontal
/// group spans and a persistent `(byte_pos, buf, consumed)` register reservoir across spans.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_multi_group_fast(
    width: usize,
    groups: &[HTreeGroup],
    huff_image: &[u32],
    huff_bits: u32,
    huff_xsize: usize,
    out: &mut [u32],
    ctx: &mut NonLiteralCtx<'_, '_>,
) -> Result<(usize, usize, usize)> {
    let total = out.len();
    let data = ctx.br.data();
    let Some(safe_end) = data.len().checked_sub(8) else {
        return Ok((0, 0, 0));
    };

    let start_bit = ctx.br.bit_pos();
    let mut byte_pos = start_bit >> 3;
    let mut consumed = (start_bit & 7) as u32;
    if byte_pos > safe_end {
        return Ok((0, 0, 0));
    }
    let chunk: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
    let mut buf = u64::from_le_bytes(chunk) >> consumed;

    let mut pos = 0usize;
    let mut x = 0usize;
    let mut y = 0usize;
    let mut synced = false;

    'outer: while pos < total {
        let row_base = (y >> huff_bits) * huff_xsize;
        let mut bx = x >> huff_bits;
        let gidx = huff_image[row_base + bx] as usize;
        // Merge contiguous horizontal blocks on row `y` sharing the same Huffman group.
        let mut span_end_x = ((bx + 1) << huff_bits).min(width);
        while span_end_x < width {
            bx += 1;
            if huff_image[row_base + bx] as usize != gidx {
                break;
            }
            span_end_x = ((bx + 1) << huff_bits).min(width);
        }
        let span_start_pos = pos;
        let block_end = pos + (span_end_x - x);
        let cur_group = &groups[gidx];

        if let Some(argb) = cur_group.trivial_code {
            let block_rem = block_end - pos;
            out[pos..block_end].fill(argb);
            if ctx.use_cache && block_rem >= 16 {
                catch_up_color_cache(out, ctx.cache_pos, pos, ctx.color_cache, ctx.cache_shift);
                color_cache_insert(ctx.color_cache, ctx.cache_shift, argb);
                *ctx.cache_pos = block_end;
            }
            pos = block_end;
            x = span_end_x;
            if x == width {
                x = 0;
                y += 1;
            }
            continue;
        }

        if let Some(arb) = cur_group.trivial_arb {
            while pos < block_end {
                if consumed > 39 {
                    byte_pos += (consumed >> 3) as usize;
                    consumed &= 7;
                    if byte_pos > safe_end {
                        x += pos - span_start_pos;
                        while x >= width {
                            x -= width;
                            y += 1;
                        }
                        break 'outer;
                    }
                    let c: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
                    buf = u64::from_le_bytes(c) >> consumed;
                }
                let (code, b_g) = cur_group.green.decode_cached_n(&mut buf);
                consumed += b_g;
                if code < NUM_LITERAL_CODES as u16 {
                    out[pos] = arb | ((code as u32) << 8);
                    pos += 1;
                } else if !handle_non_literal_inline(
                    code,
                    &cur_group.dist,
                    data,
                    safe_end,
                    &mut byte_pos,
                    &mut buf,
                    &mut consumed,
                    out,
                    &mut pos,
                    ctx,
                )? {
                    synced = true;
                    x += pos - span_start_pos;
                    while x >= width {
                        x -= width;
                        y += 1;
                    }
                    break 'outer;
                }
            }
        } else if let Some(a_sym) = cur_group.alpha.single_symbol() {
            let alpha_hi = (a_sym as u32) << 24;
            if cur_group.use_packed {
                let packed_tbl = &cur_group.packed;
                while pos < block_end {
                    if consumed > 19 {
                        byte_pos += (consumed >> 3) as usize;
                        consumed &= 7;
                        if byte_pos > safe_end {
                            x += pos - span_start_pos;
                            while x >= width {
                                x -= width;
                                y += 1;
                            }
                            break 'outer;
                        }
                        let c: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
                        buf = u64::from_le_bytes(c) >> consumed;
                    }
                    let packed = packed_tbl[(buf & PACKED_MASK) as usize];
                    let (code, b_g): (u16, u32) = if (packed as i64) >= 0 {
                        let n = (packed >> 32) as u32;
                        out[pos] = packed as u32;
                        pos += 1;
                        buf >>= n;
                        consumed += n;
                        while pos < block_end && consumed <= PACKED_DRAIN_LIMIT {
                            let p2 = packed_tbl[(buf & PACKED_MASK) as usize];
                            if (p2 as i64) < 0 {
                                break;
                            }
                            let n2 = (p2 >> 32) as u32;
                            out[pos] = p2 as u32;
                            pos += 1;
                            buf >>= n2;
                            consumed += n2;
                        }
                        continue;
                    } else if packed != PACKED_MISS {
                        let n = ((packed >> 32) as u32) & 0x3F;
                        buf >>= n;
                        (packed as u16, n)
                    } else {
                        cur_group.green.decode_cached_n(&mut buf)
                    };
                    if code < NUM_LITERAL_CODES as u16 {
                        let (r, b_r) = cur_group.red.decode_cached_n(&mut buf);
                        let (b, b_b) = cur_group.blue.decode_cached_n(&mut buf);
                        consumed += b_g + b_r + b_b;
                        out[pos] = alpha_hi | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                        pos += 1;
                    } else {
                        consumed += b_g;
                        if !handle_non_literal_inline(
                            code,
                            &cur_group.dist,
                            data,
                            safe_end,
                            &mut byte_pos,
                            &mut buf,
                            &mut consumed,
                            out,
                            &mut pos,
                            ctx,
                        )? {
                            synced = true;
                            x += pos - span_start_pos;
                            while x >= width {
                                x -= width;
                                y += 1;
                            }
                            break 'outer;
                        }
                    }
                }
            } else {
                while pos < block_end {
                    if consumed > 19 {
                        byte_pos += (consumed >> 3) as usize;
                        consumed &= 7;
                        if byte_pos > safe_end {
                            x += pos - span_start_pos;
                            while x >= width {
                                x -= width;
                                y += 1;
                            }
                            break 'outer;
                        }
                        let c: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
                        buf = u64::from_le_bytes(c) >> consumed;
                    }
                    let (code, b_g) = cur_group.green.decode_cached_n(&mut buf);
                    if code < NUM_LITERAL_CODES as u16 {
                        let (r, b_r) = cur_group.red.decode_cached_n(&mut buf);
                        let (b, b_b) = cur_group.blue.decode_cached_n(&mut buf);
                        consumed += b_g + b_r + b_b;
                        out[pos] = alpha_hi | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                        pos += 1;
                    } else {
                        consumed += b_g;
                        if !handle_non_literal_inline(
                            code,
                            &cur_group.dist,
                            data,
                            safe_end,
                            &mut byte_pos,
                            &mut buf,
                            &mut consumed,
                            out,
                            &mut pos,
                            ctx,
                        )? {
                            synced = true;
                            x += pos - span_start_pos;
                            while x >= width {
                                x -= width;
                                y += 1;
                            }
                            break 'outer;
                        }
                    }
                }
            }
        } else {
            // General variable-alpha group span.
            let packed_tbl = &cur_group.packed;
            let use_packed = cur_group.use_packed;
            while pos < block_end {
                if consumed > 7 {
                    byte_pos += (consumed >> 3) as usize;
                    consumed &= 7;
                    if byte_pos > safe_end {
                        x += pos - span_start_pos;
                        while x >= width {
                            x -= width;
                            y += 1;
                        }
                        break 'outer;
                    }
                    let c: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
                    buf = u64::from_le_bytes(c) >> consumed;
                }
                let (code, b_g): (u16, u32) = if use_packed {
                    let packed = packed_tbl[(buf & PACKED_MASK) as usize];
                    if (packed as i64) >= 0 {
                        let n = (packed >> 32) as u32;
                        out[pos] = packed as u32;
                        pos += 1;
                        buf >>= n;
                        consumed += n;
                        while pos < block_end && consumed <= PACKED_DRAIN_LIMIT {
                            let p2 = packed_tbl[(buf & PACKED_MASK) as usize];
                            if (p2 as i64) < 0 {
                                break;
                            }
                            let n2 = (p2 >> 32) as u32;
                            out[pos] = p2 as u32;
                            pos += 1;
                            buf >>= n2;
                            consumed += n2;
                        }
                        continue;
                    } else if packed != PACKED_MISS {
                        let n = ((packed >> 32) as u32) & 0x3F;
                        buf >>= n;
                        (packed as u16, n)
                    } else {
                        cur_group.green.decode_cached_n(&mut buf)
                    }
                } else {
                    cur_group.green.decode_cached_n(&mut buf)
                };
                if code < NUM_LITERAL_CODES as u16 {
                    let (r, b_r) = cur_group.red.decode_cached_n(&mut buf);
                    let (b, b_b) = cur_group.blue.decode_cached_n(&mut buf);
                    consumed += b_g + b_r + b_b;
                    if cur_group.one_fill_literal
                        || consumed <= 49
                        || refill_consumed(data, safe_end, &mut byte_pos, &mut buf, &mut consumed)
                    {
                        let (a, b_a) = cur_group.alpha.decode_cached_n(&mut buf);
                        consumed += b_a;
                        out[pos] = ((a as u32) << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                    } else {
                        ctx.br.seek_bit_pos(byte_pos * 8 + consumed as usize);
                        let a = cur_group.alpha.read_symbol(ctx.br) as u32;
                        if ctx.br.is_eos() {
                            return Err(Error::Truncated);
                        }
                        out[pos] = (a << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                        pos += 1;
                        synced = true;
                        x += pos - span_start_pos;
                        while x >= width {
                            x -= width;
                            y += 1;
                        }
                        break 'outer;
                    }
                    pos += 1;
                } else {
                    consumed += b_g;
                    if !handle_non_literal_inline(
                        code,
                        &cur_group.dist,
                        data,
                        safe_end,
                        &mut byte_pos,
                        &mut buf,
                        &mut consumed,
                        out,
                        &mut pos,
                        ctx,
                    )? {
                        synced = true;
                        x += pos - span_start_pos;
                        while x >= width {
                            x -= width;
                            y += 1;
                        }
                        break 'outer;
                    }
                }
            }
        }

        if pos == block_end {
            x = span_end_x;
            if x == width {
                x = 0;
                y += 1;
            }
        } else {
            x += pos - span_start_pos;
            while x >= width {
                x -= width;
                y += 1;
            }
        }
    }

    if !synced {
        ctx.br.seek_bit_pos(byte_pos * 8 + consumed as usize);
    }
    Ok((pos, x, y))
}

#[inline(always)]
fn decode_literal_channels(grp: &HTreeGroup, br: &mut BitReader<'_>, green_code: usize) -> u32 {
    if let Some(arb) = grp.trivial_arb {
        return arb | ((green_code as u32) << 8);
    }
    let red = grp.red.read_symbol_prefilled(br) as u32;
    br.fill();
    let blue = grp.blue.read_symbol_prefilled(br) as u32;
    let alpha = grp.alpha.read_symbol_prefilled(br) as u32;
    (alpha << 24) | (red << 16) | ((green_code as u32) << 8) | blue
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
    let out = &mut out[..total];
    let use_cache = cache_bits > 0;
    let cache_shift = 32u32.saturating_sub(cache_bits);
    let mut cache_pos = 0usize;

    // Fast path: single Huffman group (all sub-images and most tiles).
    if huff_image.is_empty() {
        let grp = &groups[0];
        if let Some(argb) = grp.trivial_code {
            if br.is_eos() {
                return Err(Error::Truncated);
            }
            out.fill(argb);
            return Ok(());
        }

        let mut pos = 0usize;

        if !br.is_eos()
            && let Some(g_ent) = grp.green.fast_entries()
        {
            let mut ctx = NonLiteralCtx {
                br,
                width,
                use_cache,
                cache_pos: &mut cache_pos,
                color_cache,
                cache_shift,
            };
            if let Some(arb) = grp.trivial_arb {
                pos = decode_single_trivial_arb_fast(g_ent, &grp.dist, arb, out, &mut ctx)?;
            } else if grp.use_packed
                && let Some(r_ent) = grp.red.fast_entries()
                && let Some(b_ent) = grp.blue.fast_entries()
            {
                if let Some(a_sym) = grp.alpha.single_symbol() {
                    if a_sym == 0xFF {
                        pos = decode_single_packed_opaque_fast::<true>(
                            &grp.packed,
                            g_ent,
                            r_ent,
                            b_ent,
                            &grp.dist,
                            0xFF00_0000,
                            out,
                            &mut ctx,
                        )?;
                    } else {
                        pos = decode_single_packed_opaque_fast::<false>(
                            &grp.packed,
                            g_ent,
                            r_ent,
                            b_ent,
                            &grp.dist,
                            (a_sym as u32) << 24,
                            out,
                            &mut ctx,
                        )?;
                    }
                } else if let Some(a_ent) = grp.alpha.fast_entries() {
                    pos = decode_single_packed_alpha_fast(grp, g_ent, r_ent, b_ent, a_ent, out, &mut ctx)?;
                }
            } else if let Some(a_sym) = grp.alpha.single_symbol()
                && let Some(r_ent) = grp.red.fast_entries()
                && let Some(b_ent) = grp.blue.fast_entries()
            {
                if a_sym == 0xFF {
                    pos =
                        decode_single_opaque_fast::<true>(g_ent, r_ent, b_ent, &grp.dist, 0xFF00_0000, out, &mut ctx)?;
                } else {
                    pos = decode_single_opaque_fast::<false>(
                        g_ent,
                        r_ent,
                        b_ent,
                        &grp.dist,
                        (a_sym as u32) << 24,
                        out,
                        &mut ctx,
                    )?;
                }
            } else if let Some((r_root, r_ent)) = grp.red.as_fast_root()
                && let Some((b_root, b_ent)) = grp.blue.as_fast_root()
                && let Some((a_root, a_ent)) = grp.alpha.as_fast_root()
                && let Some((g_root, _)) = grp.green.as_fast_root()
                && let Some(safe_end) = ctx.br.data().len().checked_sub(8)
            {
                let data = ctx.br.data();
                let start_bit = ctx.br.bit_pos();
                let mut byte_pos = start_bit >> 3;
                let mut consumed = (start_bit & 7) as u32;
                let mut synced = false;
                if byte_pos <= safe_end {
                    let chunk: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
                    let mut buf = u64::from_le_bytes(chunk) >> consumed;
                    while pos < total {
                        if consumed > 7 && !refill_consumed(data, safe_end, &mut byte_pos, &mut buf, &mut consumed) {
                            break;
                        }
                        let (code, b_g) = decode_fast_root_n(g_root, g_ent, &mut buf);
                        if code < NUM_LITERAL_CODES as u16 {
                            let (r, b_r) = decode_fast_root_n(r_root, r_ent, &mut buf);
                            let (b, b_b) = decode_fast_root_n(b_root, b_ent, &mut buf);
                            consumed += b_g + b_r + b_b;
                            if grp.one_fill_literal
                                || consumed <= 49
                                || refill_consumed(data, safe_end, &mut byte_pos, &mut buf, &mut consumed)
                            {
                                let (a, b_a) = decode_fast_root_n(a_root, a_ent, &mut buf);
                                consumed += b_a;
                                out[pos] = ((a as u32) << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                            } else {
                                ctx.br.seek_bit_pos(byte_pos * 8 + consumed as usize);
                                let a = grp.alpha.read_symbol(ctx.br) as u32;
                                if ctx.br.is_eos() {
                                    return Err(Error::Truncated);
                                }
                                out[pos] = (a << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                                pos += 1;
                                synced = true;
                                break;
                            }
                            pos += 1;
                        } else {
                            consumed += b_g;
                            let (st, fast_ok) = handle_non_literal_cached(
                                code,
                                &grp.dist,
                                data,
                                safe_end,
                                StreamState {
                                    byte_pos,
                                    buf,
                                    consumed,
                                    pos,
                                },
                                out,
                                &mut ctx,
                            )?;
                            byte_pos = st.byte_pos;
                            buf = st.buf;
                            consumed = st.consumed;
                            pos = st.pos;
                            if !fast_ok {
                                synced = true;
                                break;
                            }
                        }
                    }
                    if !synced {
                        ctx.br.seek_bit_pos(byte_pos * 8 + consumed as usize);
                    }
                }
            }
        }

        // Tail / sub-image safe `BitReader` loop (final <= 8 bytes or tiny sub-images).
        while pos < total {
            if (pos & 63) == 0 && br.is_eos() {
                return Err(Error::Truncated);
            }
            br.fill();
            let code = grp.green.read_symbol_prefilled(br) as usize;
            if code < NUM_LITERAL_CODES {
                out[pos] = decode_literal_channels(grp, br, code);
                pos += 1;
            } else if code < NUM_LITERAL_CODES + NUM_LENGTH_CODES {
                let length_prefix = (code - NUM_LITERAL_CODES) as u32;
                let length = read_prefix_value(br, length_prefix);
                let dist_symbol = grp.dist.read_symbol(br) as u32;
                let plane_code = read_prefix_value(br, dist_symbol);
                if br.is_eos() {
                    return Err(Error::Truncated);
                }
                let dist = plane_code_to_distance(width, plane_code);
                if dist > pos || pos + length > total {
                    return Err(Error::InvalidBitstream);
                }
                copy_lz77_lazy(
                    out,
                    pos,
                    dist,
                    length,
                    use_cache,
                    &mut cache_pos,
                    color_cache,
                    cache_shift,
                );
                pos += length;
            } else {
                let cache_idx = code - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
                if !use_cache || cache_idx >= color_cache.len() {
                    return Err(Error::InvalidBitstream);
                }
                catch_up_color_cache(out, &mut cache_pos, pos, color_cache, cache_shift);
                out[pos] = color_cache[cache_idx];
                pos += 1;
            }
        }
        if br.is_eos() {
            return Err(Error::Truncated);
        }
        return Ok(());
    }

    // Multi-group meta-Huffman path (large striped keyframes & rich images).
    let huff_xsize = subsample_size(width, huff_bits);
    let huff_mask = (1usize << huff_bits) - 1;

    let (mut pos, mut x, mut y) = if !br.is_eos() {
        let mut ctx = NonLiteralCtx {
            br,
            width,
            use_cache,
            cache_pos: &mut cache_pos,
            color_cache,
            cache_shift,
        };
        decode_multi_group_fast(width, groups, huff_image, huff_bits, huff_xsize, out, &mut ctx)?
    } else {
        (0, 0, 0)
    };

    // Multi-group tail loop (final <= 8 bytes). Refresh `cur_group` in case the fast loop
    // exited mid-block where `(x & huff_mask) != 0`.
    let mut cur_group = if pos < total {
        &groups[huff_image[(y >> huff_bits) * huff_xsize + (x >> huff_bits)] as usize]
    } else {
        &groups[0]
    };
    while pos < total {
        if (x & huff_mask) == 0 {
            let gidx = huff_image[(y >> huff_bits) * huff_xsize + (x >> huff_bits)] as usize;
            cur_group = &groups[gidx];
            if br.is_eos() {
                return Err(Error::Truncated);
            }
            if let Some(argb) = cur_group.trivial_code {
                let block_rem = ((x | huff_mask) + 1).min(width) - x;
                out[pos..pos + block_rem].fill(argb);
                if use_cache && block_rem >= 16 {
                    catch_up_color_cache(out, &mut cache_pos, pos, color_cache, cache_shift);
                    color_cache_insert(color_cache, cache_shift, argb);
                    cache_pos = pos + block_rem;
                }
                pos += block_rem;
                x += block_rem;
                if x == width {
                    x = 0;
                    y += 1;
                }
                continue;
            }
        }

        br.fill();
        let code = cur_group.green.read_symbol_prefilled(br) as usize;
        if code < NUM_LITERAL_CODES {
            out[pos] = decode_literal_channels(cur_group, br, code);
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
            copy_lz77_lazy(
                out,
                pos,
                dist,
                length,
                use_cache,
                &mut cache_pos,
                color_cache,
                cache_shift,
            );
            pos += length;
            x += length;
            while x >= width {
                x -= width;
                y += 1;
            }
            if pos < total {
                let gidx = huff_image[(y >> huff_bits) * huff_xsize + (x >> huff_bits)] as usize;
                cur_group = &groups[gidx];
            }
        } else {
            let cache_idx = code - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
            if !use_cache || cache_idx >= color_cache.len() {
                return Err(Error::InvalidBitstream);
            }
            catch_up_color_cache(out, &mut cache_pos, pos, color_cache, cache_shift);
            out[pos] = color_cache[cache_idx];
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
