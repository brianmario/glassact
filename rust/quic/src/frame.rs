//! Variable-length integers (RFC 9000 §16) and the frames the spike uses (§19, RFC 9221 §4),
//! parsed without copying and written into caller buffers. Parsing is always checked.

/// A frame or varint that runs past its buffer, or a value out of range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Malformed;

pub const MAX_VARINT: u64 = (1 << 62) - 1;

pub fn varint_len(v: u64) -> usize {
    match v {
        0..=63 => 1,
        64..=16383 => 2,
        16384..=1_073_741_823 => 4,
        _ => 8,
    }
}

/// A cursor over a received payload.
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    pub fn u8(&mut self) -> Result<u8, Malformed> {
        let b = *self.buf.get(self.pos).ok_or(Malformed)?;
        self.pos += 1;
        Ok(b)
    }

    pub fn varint(&mut self) -> Result<u64, Malformed> {
        let first = self.u8()?;
        let len = 1usize << (first >> 6);
        let mut v = (first & 0x3f) as u64;
        for _ in 1..len {
            v = v << 8 | self.u8()? as u64;
        }
        Ok(v)
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8], Malformed> {
        let end = self.pos.checked_add(n).ok_or(Malformed)?;
        let b = self.buf.get(self.pos..end).ok_or(Malformed)?;
        self.pos = end;
        Ok(b)
    }

    pub fn rest(&mut self) -> &'a [u8] {
        let b = &self.buf[self.pos.min(self.buf.len())..];
        self.pos = self.buf.len();
        b
    }
}

/// A cursor writing into a packet buffer.
pub struct Writer<'a> {
    pub buf: &'a mut [u8],
    pub pos: usize,
}

impl<'a> Writer<'a> {
    pub fn new(buf: &'a mut [u8], pos: usize) -> Self {
        Writer { buf, pos }
    }

    pub fn left(&self) -> usize {
        self.buf.len() - self.pos
    }

    pub fn u8(&mut self, v: u8) {
        self.buf[self.pos] = v;
        self.pos += 1;
    }

    pub fn varint(&mut self, v: u64) {
        debug_assert!(v <= MAX_VARINT);
        let len = varint_len(v);
        let tag = (len.trailing_zeros() as u64) << (len * 8 - 2);
        let x = (v | tag).to_be_bytes();
        self.buf[self.pos..self.pos + len].copy_from_slice(&x[8 - len..]);
        self.pos += len;
    }

    pub fn bytes(&mut self, b: &[u8]) {
        self.buf[self.pos..self.pos + b.len()].copy_from_slice(b);
        self.pos += b.len();
    }
}

pub const PADDING: u64 = 0x00;
pub const PING: u64 = 0x01;
pub const ACK: u64 = 0x02;
pub const STREAM: u64 = 0x08; // 0x08–0x0f: OFF 0x04, LEN 0x02, FIN 0x01
pub const CONNECTION_CLOSE: u64 = 0x1c;
pub const DATAGRAM: u64 = 0x30; // 0x31 with a length
pub const DATAGRAM_LEN: u64 = 0x31;

/// An ACK frame's ranges, walked from the largest down (RFC 9000 §19.3.1).
#[derive(Clone, Copy, Debug)]
pub struct AckRanges<'a> {
    pub largest: u64,
    pub delay: u64,
    pub first: u64,
    count: u64,
    rest: &'a [u8],
}

impl<'a> AckRanges<'a> {
    /// Each acknowledged range as `(smallest, largest)`, largest first.
    pub fn iter(&self) -> impl Iterator<Item = Result<(u64, u64), Malformed>> + 'a {
        let mut r = Reader::new(self.rest);
        let mut hi = Some(self.largest);
        let mut lo = self.largest.checked_sub(self.first);
        let mut left = self.count + 1;
        std::iter::from_fn(move || {
            if left == 0 {
                return None;
            }
            left -= 1;
            let (Some(h), Some(l)) = (hi, lo) else {
                return Some(Err(Malformed));
            };
            let item = (l, h);
            if left > 0 {
                let next = (|| {
                    let gap = r.varint().ok()?;
                    let len = r.varint().ok()?;
                    let h = l.checked_sub(gap)?.checked_sub(2)?;
                    Some((h, h.checked_sub(len)?))
                })();
                match next {
                    Some((h, l)) => (hi, lo) = (Some(h), Some(l)),
                    None => (hi, lo) = (None, None),
                }
            }
            Some(Ok(item))
        })
    }
}

/// A frame, borrowing from the payload.
#[derive(Debug)]
pub enum Frame<'a> {
    Padding,
    Ping,
    Ack(AckRanges<'a>),
    Stream {
        id: u64,
        offset: u64,
        data: &'a [u8],
        fin: bool,
    },
    Datagram(&'a [u8]),
    Close,
}

/// Parses the next frame. Unknown types are malformed: the spike's peers send only these.
pub fn parse<'a>(r: &mut Reader<'a>) -> Result<Frame<'a>, Malformed> {
    let t = r.varint()?;
    Ok(match t {
        PADDING => {
            // Runs of PADDING: skip the rest of a zero run in one step.
            while r.buf.get(r.pos) == Some(&0) {
                r.pos += 1;
            }
            Frame::Padding
        }
        PING => Frame::Ping,
        ACK => {
            let largest = r.varint()?;
            let delay = r.varint()?;
            let count = r.varint()?;
            let first = r.varint()?;
            if first > largest {
                return Err(Malformed);
            }
            let start = r.pos;
            for _ in 0..count {
                r.varint()?;
                r.varint()?;
            }
            Frame::Ack(AckRanges {
                largest,
                delay,
                first,
                count,
                rest: &r.buf[start..r.pos],
            })
        }
        0x08..=0x0f => {
            let id = r.varint()?;
            let offset = if t & 0x04 != 0 { r.varint()? } else { 0 };
            let data = if t & 0x02 != 0 {
                let n = r.varint()?;
                r.bytes(usize::try_from(n).map_err(|_| Malformed)?)?
            } else {
                r.rest()
            };
            if offset + data.len() as u64 > MAX_VARINT {
                return Err(Malformed);
            }
            Frame::Stream {
                id,
                offset,
                data,
                fin: t & 0x01 != 0,
            }
        }
        CONNECTION_CLOSE => {
            r.varint()?;
            r.varint()?;
            let n = r.varint()?;
            r.bytes(usize::try_from(n).map_err(|_| Malformed)?)?;
            Frame::Close
        }
        DATAGRAM => Frame::Datagram(r.rest()),
        DATAGRAM_LEN => {
            let n = r.varint()?;
            Frame::Datagram(r.bytes(usize::try_from(n).map_err(|_| Malformed)?)?)
        }
        _ => return Err(Malformed),
    })
}

/// The bytes a STREAM frame's header takes, with an explicit length.
pub fn stream_header_len(id: u64, offset: u64, len: usize) -> usize {
    1 + varint_len(id) + if offset > 0 { varint_len(offset) } else { 0 } + varint_len(len as u64)
}

pub fn write_stream(w: &mut Writer, id: u64, offset: u64, data: &[u8], fin: bool) {
    let t = STREAM | 0x02 | if offset > 0 { 0x04 } else { 0 } | fin as u64;
    w.varint(t);
    w.varint(id);
    if offset > 0 {
        w.varint(offset);
    }
    w.varint(data.len() as u64);
    w.bytes(data);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varints_rfc9000_a1() {
        for (hex, v) in [
            ("c2197c5eff14e88c", 151_288_809_941_952_652u64),
            ("9d7f3e7d", 494_878_333),
            ("7bbd", 15_293),
            ("25", 37),
            ("4025", 37),
        ] {
            let b = crate::crypto::tests::hex(hex);
            let mut r = Reader::new(&b);
            assert_eq!(r.varint().unwrap(), v);
            assert!(r.is_empty());
        }
        let mut buf = [0u8; 8];
        for v in [0, 63, 64, 16383, 16384, 1_073_741_823, 1_073_741_824, MAX_VARINT] {
            let mut w = Writer::new(&mut buf, 0);
            w.varint(v);
            let n = w.pos;
            assert_eq!(n, varint_len(v));
            assert_eq!(Reader::new(&buf[..n]).varint().unwrap(), v);
        }
        assert!(Reader::new(&[0x40]).varint().is_err());
    }

    #[test]
    fn ack_ranges() {
        // Largest 100, first range 2 (98–100), gap 3 → next largest 93, length 4 (89–93).
        let mut buf = [0u8; 32];
        let mut w = Writer::new(&mut buf, 0);
        for v in [ACK, 100, 0, 1, 2, 3, 4] {
            w.varint(v);
        }
        let n = w.pos;
        let mut r = Reader::new(&buf[..n]);
        let Frame::Ack(a) = parse(&mut r).unwrap() else {
            panic!()
        };
        let got: Vec<_> = a.iter().map(Result::unwrap).collect();
        assert_eq!(got, [(98, 100), (89, 93)]);
        // A gap that runs below zero is malformed.
        let mut w = Writer::new(&mut buf, 0);
        for v in [ACK, 5, 0, 1, 2, 9, 0] {
            w.varint(v);
        }
        let n = w.pos;
        let Frame::Ack(a) = parse(&mut Reader::new(&buf[..n])).unwrap() else {
            panic!()
        };
        assert!(a.iter().any(|x| x.is_err()));
    }

    #[test]
    fn truncated_frames_are_malformed() {
        let mut buf = [0u8; 64];
        let mut w = Writer::new(&mut buf, 0);
        write_stream(&mut w, 1, 70_000, b"hello", true);
        let n = w.pos;
        let Frame::Stream { id, offset, data, fin } = parse(&mut Reader::new(&buf[..n])).unwrap() else {
            panic!()
        };
        assert_eq!((id, offset, data, fin), (1, 70_000, &b"hello"[..], true));
        for cut in 0..n {
            assert!(parse(&mut Reader::new(&buf[..cut])).is_err(), "cut at {cut}");
        }
    }
}
