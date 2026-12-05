//! VP8L lossless bitstream decoder (RFC 9649 §3).

#![forbid(unsafe_code)]

use crate::bitreader::BitReader;
use crate::vp8l_huffman::{HTreeGroup, HuffTable, ROOT_SIZE, decode_fast_root_n, read_huffman_code};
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
fn refill_cached(data: &[u8], safe_end: usize, bit_pos: usize, buf: &mut u64, bits: &mut u32) -> bool {
    let byte_pos = bit_pos >> 3;
    if byte_pos > safe_end {
        return false;
    }
    let chunk: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
    let off = (bit_pos & 7) as u32;
    *buf = u64::from_le_bytes(chunk) >> off;
    *bits = 64 - off;
    true
}

/// Dedicated `#[inline(never)]` single-group opaque-alpha hot loop (photos & rich tiles).
/// Keeping this in its own small function prevents register spills across the 3 tables
/// (`g_root`, `r_root`, `b_root`), `alpha_hi`, `out`, `data`, and `(bit_pos, buf, bits)`.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_single_opaque_fast(
    br: &mut BitReader<'_>,
    width: usize,
    grp: &HTreeGroup,
    g_root: &[u32; ROOT_SIZE],
    g_ent: &[u32],
    r_root: &[u32; ROOT_SIZE],
    r_ent: &[u32],
    b_root: &[u32; ROOT_SIZE],
    b_ent: &[u32],
    alpha_hi: u32,
    use_cache: bool,
    cache_pos: &mut usize,
    color_cache: &mut [u32],
    cache_shift: u32,
    out: &mut [u32],
) -> Result<usize> {
    let total = out.len();
    let data = br.data();
    let Some(safe_end) = data.len().checked_sub(8) else {
        return Ok(0);
    };

    let mut pos = 0usize;
    let mut bit_pos = br.bit_pos();
    let mut buf = 0u64;
    let mut bits = 0u32;
    let mut synced = false;

    while pos < total {
        if bits < 45 && !refill_cached(data, safe_end, bit_pos, &mut buf, &mut bits) {
            break;
        }
        let (code, b_g) = decode_fast_root_n(g_root, g_ent, &mut buf);
        if code < NUM_LITERAL_CODES as u16 {
            let (r, b_r) = decode_fast_root_n(r_root, r_ent, &mut buf);
            let (b, b_b) = decode_fast_root_n(b_root, b_ent, &mut buf);
            let used = b_g + b_r + b_b;
            bit_pos += used as usize;
            bits -= used;
            out[pos] = alpha_hi | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
            pos += 1;
        } else if code < (NUM_LITERAL_CODES + NUM_LENGTH_CODES) as u16 {
            let (length, b_len) = read_prefix_cached(&mut buf, (code as u32) - NUM_LITERAL_CODES as u32);
            let used = b_g + b_len;
            bit_pos += used as usize;
            bits -= used;
            let (dist, fast_ok) = if bits >= 33 || refill_cached(data, safe_end, bit_pos, &mut buf, &mut bits) {
                let (dsym, b_ds) = grp.dist.decode_cached_n(&mut buf);
                let (plane_code, b_de) = read_prefix_cached(&mut buf, dsym as u32);
                let d_used = b_ds + b_de;
                bit_pos += d_used as usize;
                bits -= d_used;
                (plane_code_to_distance(width, plane_code), true)
            } else {
                br.seek_bit_pos(bit_pos);
                let dsym = grp.dist.read_symbol(br) as u32;
                let plane_code = read_prefix_value(br, dsym);
                if br.is_eos() {
                    return Err(Error::Truncated);
                }
                (plane_code_to_distance(width, plane_code), false)
            };
            if dist > pos || pos + length > total {
                return Err(Error::InvalidBitstream);
            }
            copy_lz77_lazy(out, pos, dist, length, use_cache, cache_pos, color_cache, cache_shift);
            pos += length;
            if !fast_ok {
                synced = true;
                break;
            }
        } else {
            bit_pos += b_g as usize;
            bits -= b_g;
            let cache_idx = (code as usize) - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
            if !use_cache || cache_idx >= color_cache.len() {
                return Err(Error::InvalidBitstream);
            }
            catch_up_color_cache(out, cache_pos, pos, color_cache, cache_shift);
            out[pos] = color_cache[cache_idx];
            pos += 1;
        }
    }

    if !synced {
        br.seek_bit_pos(bit_pos);
    }
    Ok(pos)
}

/// Dedicated `#[inline(never)]` single-group packed-table hot loop (UI/text tiles).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_single_packed_fast(
    br: &mut BitReader<'_>,
    width: usize,
    grp: &HTreeGroup,
    g_root: &[u32; ROOT_SIZE],
    g_ent: &[u32],
    r_root: &[u32; ROOT_SIZE],
    r_ent: &[u32],
    b_root: &[u32; ROOT_SIZE],
    b_ent: &[u32],
    use_cache: bool,
    cache_pos: &mut usize,
    color_cache: &mut [u32],
    cache_shift: u32,
    out: &mut [u32],
) -> Result<usize> {
    let total = out.len();
    let data = br.data();
    let Some(safe_end) = data.len().checked_sub(8) else {
        return Ok(0);
    };
    let alpha_const = grp.alpha.single_symbol().map(|a| (a as u32) << 24);
    let alpha_fast = grp.alpha.as_fast_root();

    let mut pos = 0usize;
    let mut bit_pos = br.bit_pos();
    let mut buf = 0u64;
    let mut bits = 0u32;
    let mut synced = false;

    while pos < total {
        let need = if alpha_const.is_some() { 45 } else { 57 };
        if bits < need && !refill_cached(data, safe_end, bit_pos, &mut buf, &mut bits) {
            break;
        }
        let packed = grp.packed[(buf & 63) as usize];
        let (code, b_g): (u16, u32) = if packed.bits >= 0x80 {
            let mut n = (packed.bits & 0x7F) as u32;
            out[pos] = packed.value;
            pos += 1;
            buf >>= n;
            bits -= n;
            // Drain additional packed literals while >= 6 valid bits remain in `buf`.
            while pos < total && bits >= 6 {
                let p2 = grp.packed[(buf & 63) as usize];
                if p2.bits < 0x80 {
                    break;
                }
                let n2 = (p2.bits & 0x7F) as u32;
                out[pos] = p2.value;
                pos += 1;
                buf >>= n2;
                bits -= n2;
                n += n2;
            }
            bit_pos += n as usize;
            continue;
        } else if packed.bits > 0 {
            let n = packed.bits as u32;
            buf >>= n;
            (packed.value as u16, n)
        } else {
            decode_fast_root_n(g_root, g_ent, &mut buf)
        };

        if code < NUM_LITERAL_CODES as u16 {
            let (r, b_r) = decode_fast_root_n(r_root, r_ent, &mut buf);
            let (b, b_b) = decode_fast_root_n(b_root, b_ent, &mut buf);
            if let Some(alpha_hi) = alpha_const {
                let used = b_g + b_r + b_b;
                bit_pos += used as usize;
                bits -= used;
                out[pos] = alpha_hi | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
            } else if let Some((a_root, a_ent)) = alpha_fast {
                let rgb_used = b_g + b_r + b_b;
                if grp.one_fill_literal {
                    let (a, b_a) = decode_fast_root_n(a_root, a_ent, &mut buf);
                    let used = rgb_used + b_a;
                    bit_pos += used as usize;
                    bits -= used;
                    out[pos] = ((a as u32) << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                } else {
                    bit_pos += rgb_used as usize;
                    bits -= rgb_used;
                    if bits >= 15 || refill_cached(data, safe_end, bit_pos, &mut buf, &mut bits) {
                        let (a, b_a) = decode_fast_root_n(a_root, a_ent, &mut buf);
                        bit_pos += b_a as usize;
                        bits -= b_a;
                        out[pos] = ((a as u32) << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                    } else {
                        br.seek_bit_pos(bit_pos);
                        let a = grp.alpha.read_symbol(br) as u32;
                        if br.is_eos() {
                            return Err(Error::Truncated);
                        }
                        out[pos] = (a << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                        pos += 1;
                        synced = true;
                        break;
                    }
                }
            } else {
                break;
            }
            pos += 1;
        } else if code < (NUM_LITERAL_CODES + NUM_LENGTH_CODES) as u16 {
            let (length, b_len) = read_prefix_cached(&mut buf, (code as u32) - NUM_LITERAL_CODES as u32);
            let used = b_g + b_len;
            bit_pos += used as usize;
            bits -= used;
            let (dist, fast_ok) = if bits >= 33 || refill_cached(data, safe_end, bit_pos, &mut buf, &mut bits) {
                let (dsym, b_ds) = grp.dist.decode_cached_n(&mut buf);
                let (plane_code, b_de) = read_prefix_cached(&mut buf, dsym as u32);
                let d_used = b_ds + b_de;
                bit_pos += d_used as usize;
                bits -= d_used;
                (plane_code_to_distance(width, plane_code), true)
            } else {
                br.seek_bit_pos(bit_pos);
                let dsym = grp.dist.read_symbol(br) as u32;
                let plane_code = read_prefix_value(br, dsym);
                if br.is_eos() {
                    return Err(Error::Truncated);
                }
                (plane_code_to_distance(width, plane_code), false)
            };
            if dist > pos || pos + length > total {
                return Err(Error::InvalidBitstream);
            }
            copy_lz77_lazy(out, pos, dist, length, use_cache, cache_pos, color_cache, cache_shift);
            pos += length;
            if !fast_ok {
                synced = true;
                break;
            }
        } else {
            bit_pos += b_g as usize;
            bits -= b_g;
            let cache_idx = (code as usize) - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
            if !use_cache || cache_idx >= color_cache.len() {
                return Err(Error::InvalidBitstream);
            }
            catch_up_color_cache(out, cache_pos, pos, color_cache, cache_shift);
            out[pos] = color_cache[cache_idx];
            pos += 1;
        }
    }

    if !synced {
        br.seek_bit_pos(bit_pos);
    }
    Ok(pos)
}

/// Dedicated `#[inline(never)]` single-group trivial-ARB hot loop (palette / delta tiles).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn decode_single_trivial_arb_fast(
    br: &mut BitReader<'_>,
    width: usize,
    grp: &HTreeGroup,
    g_root: &[u32; ROOT_SIZE],
    g_ent: &[u32],
    arb: u32,
    use_cache: bool,
    cache_pos: &mut usize,
    color_cache: &mut [u32],
    cache_shift: u32,
    out: &mut [u32],
) -> Result<usize> {
    let total = out.len();
    let data = br.data();
    let Some(safe_end) = data.len().checked_sub(8) else {
        return Ok(0);
    };

    let mut pos = 0usize;
    let mut bit_pos = br.bit_pos();
    let mut buf = 0u64;
    let mut bits = 0u32;
    let mut synced = false;

    while pos < total {
        if bits < 25 && !refill_cached(data, safe_end, bit_pos, &mut buf, &mut bits) {
            break;
        }
        let (code, b_g) = decode_fast_root_n(g_root, g_ent, &mut buf);
        if code < NUM_LITERAL_CODES as u16 {
            bit_pos += b_g as usize;
            bits -= b_g;
            out[pos] = arb | ((code as u32) << 8);
            pos += 1;
        } else if code < (NUM_LITERAL_CODES + NUM_LENGTH_CODES) as u16 {
            let (length, b_len) = read_prefix_cached(&mut buf, (code as u32) - NUM_LITERAL_CODES as u32);
            let used = b_g + b_len;
            bit_pos += used as usize;
            bits -= used;
            let (dist, fast_ok) = if bits >= 33 || refill_cached(data, safe_end, bit_pos, &mut buf, &mut bits) {
                let (dsym, b_ds) = grp.dist.decode_cached_n(&mut buf);
                let (plane_code, b_de) = read_prefix_cached(&mut buf, dsym as u32);
                let d_used = b_ds + b_de;
                bit_pos += d_used as usize;
                bits -= d_used;
                (plane_code_to_distance(width, plane_code), true)
            } else {
                br.seek_bit_pos(bit_pos);
                let dsym = grp.dist.read_symbol(br) as u32;
                let plane_code = read_prefix_value(br, dsym);
                if br.is_eos() {
                    return Err(Error::Truncated);
                }
                (plane_code_to_distance(width, plane_code), false)
            };
            if dist > pos || pos + length > total {
                return Err(Error::InvalidBitstream);
            }
            copy_lz77_lazy(out, pos, dist, length, use_cache, cache_pos, color_cache, cache_shift);
            pos += length;
            if !fast_ok {
                synced = true;
                break;
            }
        } else {
            bit_pos += b_g as usize;
            bits -= b_g;
            let cache_idx = (code as usize) - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
            if !use_cache || cache_idx >= color_cache.len() {
                return Err(Error::InvalidBitstream);
            }
            catch_up_color_cache(out, cache_pos, pos, color_cache, cache_shift);
            out[pos] = color_cache[cache_idx];
            pos += 1;
        }
    }

    if !synced {
        br.seek_bit_pos(bit_pos);
    }
    Ok(pos)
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
            && let Some((g_root, g_ent)) = grp.green.as_fast_root()
        {
            if let Some(arb) = grp.trivial_arb {
                pos = decode_single_trivial_arb_fast(
                    br,
                    width,
                    grp,
                    g_root,
                    g_ent,
                    arb,
                    use_cache,
                    &mut cache_pos,
                    color_cache,
                    cache_shift,
                    out,
                )?;
            } else if grp.use_packed
                && let Some((r_root, r_ent)) = grp.red.as_fast_root()
                && let Some((b_root, b_ent)) = grp.blue.as_fast_root()
            {
                pos = decode_single_packed_fast(
                    br,
                    width,
                    grp,
                    g_root,
                    g_ent,
                    r_root,
                    r_ent,
                    b_root,
                    b_ent,
                    use_cache,
                    &mut cache_pos,
                    color_cache,
                    cache_shift,
                    out,
                )?;
            } else if let Some(a_sym) = grp.alpha.single_symbol()
                && let Some((r_root, r_ent)) = grp.red.as_fast_root()
                && let Some((b_root, b_ent)) = grp.blue.as_fast_root()
            {
                pos = decode_single_opaque_fast(
                    br,
                    width,
                    grp,
                    g_root,
                    g_ent,
                    r_root,
                    r_ent,
                    b_root,
                    b_ent,
                    (a_sym as u32) << 24,
                    use_cache,
                    &mut cache_pos,
                    color_cache,
                    cache_shift,
                    out,
                )?;
            } else if let Some((r_root, r_ent)) = grp.red.as_fast_root()
                && let Some((b_root, b_ent)) = grp.blue.as_fast_root()
                && let Some((a_root, a_ent)) = grp.alpha.as_fast_root()
                && let Some(safe_end) = br.data().len().checked_sub(8)
            {
                let data = br.data();
                let mut bit_pos = br.bit_pos();
                let mut buf = 0u64;
                let mut bits = 0u32;
                let mut synced = false;
                while pos < total {
                    if bits < 57 && !refill_cached(data, safe_end, bit_pos, &mut buf, &mut bits) {
                        break;
                    }
                    let (code, b_g) = decode_fast_root_n(g_root, g_ent, &mut buf);
                    if code < NUM_LITERAL_CODES as u16 {
                        let (r, b_r) = decode_fast_root_n(r_root, r_ent, &mut buf);
                        let (b, b_b) = decode_fast_root_n(b_root, b_ent, &mut buf);
                        let rgb_used = b_g + b_r + b_b;
                        if grp.one_fill_literal {
                            let (a, b_a) = decode_fast_root_n(a_root, a_ent, &mut buf);
                            let used = rgb_used + b_a;
                            bit_pos += used as usize;
                            bits -= used;
                            out[pos] = ((a as u32) << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                        } else {
                            bit_pos += rgb_used as usize;
                            bits -= rgb_used;
                            if bits >= 15 || refill_cached(data, safe_end, bit_pos, &mut buf, &mut bits) {
                                let (a, b_a) = decode_fast_root_n(a_root, a_ent, &mut buf);
                                bit_pos += b_a as usize;
                                bits -= b_a;
                                out[pos] = ((a as u32) << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                            } else {
                                br.seek_bit_pos(bit_pos);
                                let a = grp.alpha.read_symbol(br) as u32;
                                if br.is_eos() {
                                    return Err(Error::Truncated);
                                }
                                out[pos] = (a << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                                pos += 1;
                                synced = true;
                                break;
                            }
                        }
                        pos += 1;
                    } else if code < (NUM_LITERAL_CODES + NUM_LENGTH_CODES) as u16 {
                        let (length, b_len) = read_prefix_cached(&mut buf, (code as u32) - NUM_LITERAL_CODES as u32);
                        let used = b_g + b_len;
                        bit_pos += used as usize;
                        bits -= used;
                        let (dist, fast_ok) =
                            if bits >= 33 || refill_cached(data, safe_end, bit_pos, &mut buf, &mut bits) {
                                let (dsym, b_ds) = grp.dist.decode_cached_n(&mut buf);
                                let (plane_code, b_de) = read_prefix_cached(&mut buf, dsym as u32);
                                let d_used = b_ds + b_de;
                                bit_pos += d_used as usize;
                                bits -= d_used;
                                (plane_code_to_distance(width, plane_code), true)
                            } else {
                                br.seek_bit_pos(bit_pos);
                                let dsym = grp.dist.read_symbol(br) as u32;
                                let plane_code = read_prefix_value(br, dsym);
                                if br.is_eos() {
                                    return Err(Error::Truncated);
                                }
                                (plane_code_to_distance(width, plane_code), false)
                            };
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
                        if !fast_ok {
                            synced = true;
                            break;
                        }
                    } else {
                        bit_pos += b_g as usize;
                        bits -= b_g;
                        let cache_idx = (code as usize) - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
                        if !use_cache || cache_idx >= color_cache.len() {
                            return Err(Error::InvalidBitstream);
                        }
                        catch_up_color_cache(out, &mut cache_pos, pos, color_cache, cache_shift);
                        out[pos] = color_cache[cache_idx];
                        pos += 1;
                    }
                }
                if !synced {
                    br.seek_bit_pos(bit_pos);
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

    let mut pos = 0usize;
    let mut x = 0usize;
    let mut y = 0usize;
    let mut cur_group = &groups[huff_image[0] as usize];

    // Register-cached branchless fast loop for multi-group images while >= 8 bytes remain.
    let data = br.data();
    if !br.is_eos()
        && let Some(safe_end) = data.len().checked_sub(8)
    {
        let mut bit_pos = br.bit_pos();
        let mut synced = false;

        while pos < total {
            if (x & huff_mask) == 0 {
                let gidx = huff_image[(y >> huff_bits) * huff_xsize + (x >> huff_bits)] as usize;
                cur_group = &groups[gidx];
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

            let byte_pos = bit_pos >> 3;
            if byte_pos > safe_end {
                break;
            }
            let chunk: [u8; 8] = data[byte_pos..byte_pos + 8].try_into().unwrap();
            let mut buf = u64::from_le_bytes(chunk) >> (bit_pos & 7);

            let (code, b_g): (u16, u32) = if cur_group.use_packed {
                let packed = cur_group.packed[(buf & 63) as usize];
                if packed.bits >= 0x80 {
                    let mut n = (packed.bits & 0x7F) as u32;
                    let block_rem = ((x | huff_mask) + 1).min(width) - x;
                    out[pos] = packed.value;
                    let mut drained = 1usize;
                    buf >>= n;
                    while drained < block_rem && n <= 51 {
                        let p2 = cur_group.packed[(buf & 63) as usize];
                        if p2.bits < 0x80 {
                            break;
                        }
                        let n2 = (p2.bits & 0x7F) as u32;
                        out[pos + drained] = p2.value;
                        drained += 1;
                        buf >>= n2;
                        n += n2;
                    }
                    bit_pos += n as usize;
                    pos += drained;
                    x += drained;
                    if x == width {
                        x = 0;
                        y += 1;
                    }
                    continue;
                } else if packed.bits > 0 {
                    let n = packed.bits as u32;
                    buf >>= n;
                    (packed.value as u16, n)
                } else {
                    cur_group.green.decode_cached_n(&mut buf)
                }
            } else {
                cur_group.green.decode_cached_n(&mut buf)
            };

            if code < NUM_LITERAL_CODES as u16 {
                if let Some(arb) = cur_group.trivial_arb {
                    bit_pos += b_g as usize;
                    out[pos] = arb | ((code as u32) << 8);
                } else {
                    let (r, b_r) = cur_group.red.decode_cached_n(&mut buf);
                    let (b, b_b) = cur_group.blue.decode_cached_n(&mut buf);
                    if cur_group.one_fill_literal {
                        let (a, b_a) = cur_group.alpha.decode_cached_n(&mut buf);
                        bit_pos += (b_g + b_r + b_b + b_a) as usize;
                        out[pos] = ((a as u32) << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                    } else {
                        bit_pos += (b_g + b_r + b_b) as usize;
                        let a_byte = bit_pos >> 3;
                        if a_byte <= safe_end {
                            let a_chunk: [u8; 8] = data[a_byte..a_byte + 8].try_into().unwrap();
                            let mut a_buf = u64::from_le_bytes(a_chunk) >> (bit_pos & 7);
                            let (a, b_a) = cur_group.alpha.decode_cached_n(&mut a_buf);
                            bit_pos += b_a as usize;
                            out[pos] = ((a as u32) << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                        } else {
                            br.seek_bit_pos(bit_pos);
                            let a = cur_group.alpha.read_symbol(br) as u32;
                            if br.is_eos() {
                                return Err(Error::Truncated);
                            }
                            out[pos] = (a << 24) | ((r as u32) << 16) | ((code as u32) << 8) | (b as u32);
                            pos += 1;
                            x += 1;
                            if x == width {
                                x = 0;
                                y += 1;
                            }
                            synced = true;
                            break;
                        }
                    }
                }
                pos += 1;
                x += 1;
                if x == width {
                    x = 0;
                    y += 1;
                }
            } else if code < (NUM_LITERAL_CODES + NUM_LENGTH_CODES) as u16 {
                let (length, b_len) = read_prefix_cached(&mut buf, (code as u32) - NUM_LITERAL_CODES as u32);
                bit_pos += (b_g + b_len) as usize;
                let d_byte = bit_pos >> 3;
                let (dist, fast_ok) = if d_byte <= safe_end {
                    let d_chunk: [u8; 8] = data[d_byte..d_byte + 8].try_into().unwrap();
                    let mut d_buf = u64::from_le_bytes(d_chunk) >> (bit_pos & 7);
                    let (dsym, b_ds) = cur_group.dist.decode_cached_n(&mut d_buf);
                    let (plane_code, b_de) = read_prefix_cached(&mut d_buf, dsym as u32);
                    bit_pos += (b_ds + b_de) as usize;
                    (plane_code_to_distance(width, plane_code), true)
                } else {
                    br.seek_bit_pos(bit_pos);
                    let dsym = cur_group.dist.read_symbol(br) as u32;
                    let plane_code = read_prefix_value(br, dsym);
                    if br.is_eos() {
                        return Err(Error::Truncated);
                    }
                    (plane_code_to_distance(width, plane_code), false)
                };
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
                if !fast_ok {
                    synced = true;
                    break;
                }
            } else {
                bit_pos += b_g as usize;
                let cache_idx = (code as usize) - (NUM_LITERAL_CODES + NUM_LENGTH_CODES);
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

        if !synced {
            br.seek_bit_pos(bit_pos);
        }
    }

    // Multi-group tail loop (final <= 8 bytes).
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
