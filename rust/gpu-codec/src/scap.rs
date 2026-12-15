//! Pure std-only `.scap` trace reader (with Apple `bv41`/`bv4-`/`bv4$` LZ4 block decoder)
//! and minimal uncompressed sRGB PNG writer (for invoking external `ssimulacra2` scoring
//! without adding any external crate dependencies).

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct ScapHeader {
    pub version: u8,
    pub width: usize,
    pub height: usize,
    pub pixfmt: u8,
    pub tile: u8,
}

pub struct ScapReader {
    pub header: ScapHeader,
    reader: BufReader<File>,
    compressed: Vec<u8>,
}

impl ScapReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref()).map_err(|e| format!("open scap: {e}"))?;
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let mut hdr = [0u8; 11];
        reader
            .read_exact(&mut hdr)
            .map_err(|e| format!("read scap header: {e}"))?;
        if &hdr[0..4] != b"SCAP" {
            return Err("bad SCAP magic".into());
        }
        let version = hdr[4];
        let width = u16::from_le_bytes([hdr[5], hdr[6]]) as usize;
        let height = u16::from_le_bytes([hdr[7], hdr[8]]) as usize;
        let pixfmt = hdr[9];
        let tile = hdr[10];
        if width == 0 || height == 0 {
            return Err("zero scap dimensions".into());
        }
        Ok(Self {
            header: ScapHeader {
                version,
                width,
                height,
                pixfmt,
                tile,
            },
            reader,
            compressed: Vec::new(),
        })
    }

    /// Read next BGRA frame into `out` (length `width * height * 4`).
    /// Returns `Ok(Some(timestamp_us))`, `Ok(None)` at EOF, or `Err`.
    pub fn read_frame(&mut self, out: &mut [u8]) -> Result<Option<u64>, String> {
        let expected = self.header.width * self.header.height * 4;
        if out.len() != expected {
            return Err("output buffer size mismatch".into());
        }
        let mut meta = [0u8; 10];
        match self.reader.read_exact(&mut meta) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(e) => return Err(format!("read frame meta: {e}")),
        }
        let ts_us = u64::from_le_bytes(meta[0..8].try_into().unwrap());
        let rect_cnt = u16::from_le_bytes([meta[8], meta[9]]) as usize;
        if rect_cnt > 0 {
            let mut skip = vec![0u8; rect_cnt * 8];
            self.reader
                .read_exact(&mut skip)
                .map_err(|e| format!("read dirty rects: {e}"))?;
        }
        let mut len_bytes = [0u8; 4];
        self.reader
            .read_exact(&mut len_bytes)
            .map_err(|e| format!("read lz4 len: {e}"))?;
        let lz4_len = u32::from_le_bytes(len_bytes) as usize;
        self.compressed.resize(lz4_len, 0);
        self.reader
            .read_exact(&mut self.compressed)
            .map_err(|e| format!("read lz4 payload: {e}"))?;

        let decoded = decode_apple_lz4(&self.compressed, out)?;
        if decoded != expected {
            return Err(format!("lz4 decoded {decoded} != expected {expected}"));
        }
        Ok(Some(ts_us))
    }
}

/// Decode Apple `COMPRESSION_LZ4` framed stream (`bv41` compressed blocks, `bv4-` raw blocks,
/// terminated by `bv4$`).
pub fn decode_apple_lz4(src: &[u8], dst: &mut [u8]) -> Result<usize, String> {
    let mut sp = 0usize;
    let mut dp = 0usize;
    while sp + 4 <= src.len() {
        let magic = &src[sp..sp + 4];
        sp += 4;
        if magic == b"bv4$" {
            return Ok(dp);
        } else if magic == b"bv4-" {
            if sp + 4 > src.len() {
                return Err("truncated bv4- header".into());
            }
            let raw_len = u32::from_le_bytes(src[sp..sp + 4].try_into().unwrap()) as usize;
            sp += 4;
            if sp + raw_len > src.len() || dp + raw_len > dst.len() {
                return Err("bv4- bounds overflow".into());
            }
            dst[dp..dp + raw_len].copy_from_slice(&src[sp..sp + raw_len]);
            sp += raw_len;
            dp += raw_len;
        } else if magic == b"bv41" {
            if sp + 8 > src.len() {
                return Err("truncated bv41 header".into());
            }
            let uncomp_len = u32::from_le_bytes(src[sp..sp + 4].try_into().unwrap()) as usize;
            let comp_len = u32::from_le_bytes(src[sp + 4..sp + 8].try_into().unwrap()) as usize;
            sp += 8;
            if sp + comp_len > src.len() || dp + uncomp_len > dst.len() {
                return Err("bv41 bounds overflow".into());
            }
            let got = decode_raw_lz4_block(&src[sp..sp + comp_len], dst, dp, dp + uncomp_len)?;
            if got != uncomp_len {
                return Err(format!("bv41 block size {got} != {uncomp_len}"));
            }
            sp += comp_len;
            dp += uncomp_len;
        } else {
            return Err(format!("unknown Apple LZ4 magic: {:?}", magic));
        }
    }
    Err("missing bv4$ terminator".into())
}

/// Standard raw LZ4 block decoder writing into `dst[dst_start..dst_end]` (matches can look back
/// into earlier decoded bytes of `dst` across `bv41` block boundaries!).
fn decode_raw_lz4_block(
    src: &[u8],
    dst: &mut [u8],
    dst_start: usize,
    dst_end: usize,
) -> Result<usize, String> {
    let mut sp = 0usize;
    let mut dp = dst_start;
    while sp < src.len() {
        let token = src[sp];
        sp += 1;
        let mut lit_len = (token >> 4) as usize;
        if lit_len == 15 {
            loop {
                if sp >= src.len() {
                    return Err("truncated lz4 literal length".into());
                }
                let b = src[sp] as usize;
                sp += 1;
                lit_len += b;
                if b != 255 {
                    break;
                }
            }
        }
        if sp + lit_len > src.len() || dp + lit_len > dst_end {
            return Err("lz4 literal overflow".into());
        }
        dst[dp..dp + lit_len].copy_from_slice(&src[sp..sp + lit_len]);
        sp += lit_len;
        dp += lit_len;

        if sp == src.len() {
            break;
        }
        if sp + 2 > src.len() {
            return Err("truncated lz4 offset".into());
        }
        let offset = u16::from_le_bytes([src[sp], src[sp + 1]]) as usize;
        sp += 2;
        if offset == 0 || offset > dp {
            return Err(format!("invalid lz4 offset {offset} at dp={dp}"));
        }

        let mut match_len = (token & 0x0F) as usize + 4;
        if (token & 0x0F) == 15 {
            loop {
                if sp >= src.len() {
                    return Err("truncated lz4 match length".into());
                }
                let b = src[sp] as usize;
                sp += 1;
                match_len += b;
                if b != 255 {
                    break;
                }
            }
        }
        if dp + match_len > dst_end {
            return Err("lz4 match overflow".into());
        }
        for mp in (dp - offset..).take(match_len) {
            let b = dst[mp];
            dst[dp] = b;
            dp += 1;
        }
    }
    Ok(dp - dst_start)
}

/// Write an opaque BGRA buffer as a standard uncompressed (zlib-stored) 8-bit RGB PNG file.
/// Zero external crates; directly readable by `/opt/homebrew/bin/ssimulacra2`.
pub fn write_bgra_as_png<P: AsRef<Path>>(
    path: P,
    bgra: &[u8],
    width: usize,
    height: usize,
) -> Result<(), String> {
    assert_eq!(bgra.len(), width * height * 4);
    let file = File::create(path.as_ref()).map_err(|e| format!("create png: {e}"))?;
    let mut w = BufWriter::new(file);
    w.write_all(&[137, 80, 78, 71, 13, 10, 26, 10])
        .map_err(|e| e.to_string())?;

    // IHDR: RGB8, deflate, filter 0, non-interlaced
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // color type: Truecolor RGB
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    write_png_chunk(&mut w, *b"IHDR", &ihdr)?;

    // Build filtered raw scanlines (filter byte 0 + RGB rows).
    let row_bytes = 1 + width * 3;
    let raw_len = row_bytes * height;
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..height {
        raw.push(0u8); // filter type None
        let row = y * width * 4;
        for x in 0..width {
            let i = row + x * 4;
            raw.push(bgra[i + 2]); // R
            raw.push(bgra[i + 1]); // G
            raw.push(bgra[i]); // B
        }
    }

    // Wrap raw scanlines in zlib header + stored DEFLATE blocks + Adler-32.
    let mut z = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
    z.push(0x78); // CMF: deflate, 32K window
    z.push(0x01); // FLG: no dict, check bits (0x7801 % 31 == 0)
    let mut off = 0usize;
    while off < raw.len() {
        let chunk_len = (raw.len() - off).min(65535);
        let is_final = off + chunk_len == raw.len();
        z.push(if is_final { 1 } else { 0 }); // BFINAL + BTYPE=00 (stored)
        let len16 = chunk_len as u16;
        z.extend_from_slice(&len16.to_le_bytes());
        z.extend_from_slice(&(!len16).to_le_bytes());
        z.extend_from_slice(&raw[off..off + chunk_len]);
        off += chunk_len;
    }
    let adler = adler32(&raw);
    z.extend_from_slice(&adler.to_be_bytes());

    write_png_chunk(&mut w, *b"IDAT", &z)?;
    write_png_chunk(&mut w, *b"IEND", &[])?;
    w.flush().map_err(|e| e.to_string())
}

fn write_png_chunk<W: Write>(w: &mut W, chunk_type: [u8; 4], data: &[u8]) -> Result<(), String> {
    w.write_all(&(data.len() as u32).to_be_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&chunk_type).map_err(|e| e.to_string())?;
    w.write_all(data).map_err(|e| e.to_string())?;
    let mut crc = crc32_update(0xFFFF_FFFF, &chunk_type);
    crc = crc32_update(crc, data);
    w.write_all(&(!crc).to_be_bytes())
        .map_err(|e| e.to_string())
}

fn crc32_update(mut crc: u32, data: &[u8]) -> u32 {
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    crc
}

fn adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &b in data {
        s1 = (s1 + b as u32) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}
