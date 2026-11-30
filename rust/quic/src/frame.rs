//! Variable-length integers (RFC 9000 §16) and QUIC v1 frames (§19, RFC 9221 §4),
//! parsed without copying and written into caller buffers. Parsing is always checked.

/// A frame or varint that runs past its buffer, or a value out of range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Malformed;

pub const MAX_VARINT: u64 = (1 << 62) - 1;
pub const MAX_STREAMS_LIMIT: u64 = 1 << 60;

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

    pub fn pos(&self) -> usize {
        self.pos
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

    pub fn pad_zeros(&mut self, n: usize) {
        self.buf[self.pos..self.pos + n].fill(0);
        self.pos += n;
    }
}

pub const PADDING: u64 = 0x00;
pub const PING: u64 = 0x01;
pub const ACK: u64 = 0x02;
pub const ACK_ECN: u64 = 0x03;
pub const RESET_STREAM: u64 = 0x04;
pub const STOP_SENDING: u64 = 0x05;
pub const CRYPTO: u64 = 0x06;
pub const NEW_TOKEN: u64 = 0x07;
pub const STREAM: u64 = 0x08; // 0x08–0x0f: OFF 0x04, LEN 0x02, FIN 0x01
pub const MAX_DATA: u64 = 0x10;
pub const MAX_STREAM_DATA: u64 = 0x11;
pub const MAX_STREAMS_BIDI: u64 = 0x12;
pub const MAX_STREAMS_UNI: u64 = 0x13;
pub const DATA_BLOCKED: u64 = 0x14;
pub const STREAM_DATA_BLOCKED: u64 = 0x15;
pub const STREAMS_BLOCKED_BIDI: u64 = 0x16;
pub const STREAMS_BLOCKED_UNI: u64 = 0x17;
pub const NEW_CONNECTION_ID: u64 = 0x18;
pub const RETIRE_CONNECTION_ID: u64 = 0x19;
pub const PATH_CHALLENGE: u64 = 0x1a;
pub const PATH_RESPONSE: u64 = 0x1b;
pub const CONNECTION_CLOSE: u64 = 0x1c;
pub const CONNECTION_CLOSE_APP: u64 = 0x1d;
pub const HANDSHAKE_DONE: u64 = 0x1e;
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

/// A parsed QUIC v1 frame, borrowing from the payload.
#[derive(Debug)]
pub enum Frame<'a> {
    Padding,
    Ping,
    Ack(AckRanges<'a>),
    ResetStream {
        id: u64,
        error: u64,
        final_size: u64,
    },
    StopSending {
        id: u64,
        error: u64,
    },
    Crypto {
        offset: u64,
        data: &'a [u8],
    },
    NewToken(&'a [u8]),
    Stream {
        id: u64,
        offset: u64,
        data: &'a [u8],
        fin: bool,
    },
    MaxData(u64),
    MaxStreamData {
        id: u64,
        max: u64,
    },
    MaxStreams {
        bidi: bool,
        max: u64,
    },
    DataBlocked(u64),
    StreamDataBlocked {
        id: u64,
        limit: u64,
    },
    StreamsBlocked {
        bidi: bool,
        limit: u64,
    },
    NewConnectionId {
        seq: u64,
        retire_prior_to: u64,
        cid: &'a [u8],
        reset_token: [u8; 16],
    },
    RetireConnectionId(u64),
    PathChallenge([u8; 8]),
    PathResponse([u8; 8]),
    ConnectionClose {
        app: bool,
        error: u64,
        frame_type: u64,
        reason: &'a [u8],
    },
    HandshakeDone,
    Datagram(&'a [u8]),
}

impl Frame<'_> {
    /// RFC 9000 Table 3: frames permitted in Initial and Handshake packets.
    pub fn allowed_in_initial_or_handshake(&self) -> bool {
        matches!(
            self,
            Frame::Padding
                | Frame::Ping
                | Frame::Ack(_)
                | Frame::Crypto { .. }
                | Frame::ConnectionClose { app: false, .. }
        )
    }

    /// RFC 9002 §2: frames that elicit an ACK.
    pub fn is_ack_eliciting(&self) -> bool {
        !matches!(self, Frame::Padding | Frame::Ack(_) | Frame::ConnectionClose { .. })
    }
}

/// Parses the next QUIC v1 frame. Unknown or malformed frames return `Err(Malformed)`.
pub fn parse<'a>(r: &mut Reader<'a>) -> Result<Frame<'a>, Malformed> {
    let t = r.varint()?;
    Ok(match t {
        PADDING => {
            while r.buf.get(r.pos) == Some(&0) {
                r.pos += 1;
            }
            Frame::Padding
        }
        PING => Frame::Ping,
        ACK | ACK_ECN => {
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
            let end = r.pos;
            if t == ACK_ECN {
                r.varint()?;
                r.varint()?;
                r.varint()?;
            }
            Frame::Ack(AckRanges {
                largest,
                delay,
                first,
                count,
                rest: &r.buf[start..end],
            })
        }
        RESET_STREAM => Frame::ResetStream {
            id: r.varint()?,
            error: r.varint()?,
            final_size: r.varint()?,
        },
        STOP_SENDING => Frame::StopSending {
            id: r.varint()?,
            error: r.varint()?,
        },
        CRYPTO => {
            let offset = r.varint()?;
            let n = r.varint()?;
            let data = r.bytes(usize::try_from(n).map_err(|_| Malformed)?)?;
            if offset.checked_add(data.len() as u64).is_none_or(|e| e > MAX_VARINT) {
                return Err(Malformed);
            }
            Frame::Crypto { offset, data }
        }
        NEW_TOKEN => {
            let n = r.varint()?;
            if n == 0 {
                return Err(Malformed);
            }
            Frame::NewToken(r.bytes(usize::try_from(n).map_err(|_| Malformed)?)?)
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
            if offset.checked_add(data.len() as u64).is_none_or(|e| e > MAX_VARINT) {
                return Err(Malformed);
            }
            Frame::Stream {
                id,
                offset,
                data,
                fin: t & 0x01 != 0,
            }
        }
        MAX_DATA => Frame::MaxData(r.varint()?),
        MAX_STREAM_DATA => Frame::MaxStreamData {
            id: r.varint()?,
            max: r.varint()?,
        },
        MAX_STREAMS_BIDI | MAX_STREAMS_UNI => {
            let max = r.varint()?;
            if max > MAX_STREAMS_LIMIT {
                return Err(Malformed);
            }
            Frame::MaxStreams {
                bidi: t == MAX_STREAMS_BIDI,
                max,
            }
        }
        DATA_BLOCKED => Frame::DataBlocked(r.varint()?),
        STREAM_DATA_BLOCKED => Frame::StreamDataBlocked {
            id: r.varint()?,
            limit: r.varint()?,
        },
        STREAMS_BLOCKED_BIDI | STREAMS_BLOCKED_UNI => {
            let limit = r.varint()?;
            if limit > MAX_STREAMS_LIMIT {
                return Err(Malformed);
            }
            Frame::StreamsBlocked {
                bidi: t == STREAMS_BLOCKED_BIDI,
                limit,
            }
        }
        NEW_CONNECTION_ID => {
            let seq = r.varint()?;
            let retire_prior_to = r.varint()?;
            let len = r.u8()? as usize;
            if len == 0 || len > 20 || retire_prior_to > seq {
                return Err(Malformed);
            }
            let cid = r.bytes(len)?;
            let tok: [u8; 16] = r.bytes(16)?.try_into().unwrap();
            Frame::NewConnectionId {
                seq,
                retire_prior_to,
                cid,
                reset_token: tok,
            }
        }
        RETIRE_CONNECTION_ID => Frame::RetireConnectionId(r.varint()?),
        PATH_CHALLENGE => Frame::PathChallenge(r.bytes(8)?.try_into().unwrap()),
        PATH_RESPONSE => Frame::PathResponse(r.bytes(8)?.try_into().unwrap()),
        CONNECTION_CLOSE => {
            let error = r.varint()?;
            let frame_type = r.varint()?;
            let n = r.varint()?;
            let reason = r.bytes(usize::try_from(n).map_err(|_| Malformed)?)?;
            Frame::ConnectionClose {
                app: false,
                error,
                frame_type,
                reason,
            }
        }
        CONNECTION_CLOSE_APP => {
            let error = r.varint()?;
            let n = r.varint()?;
            let reason = r.bytes(usize::try_from(n).map_err(|_| Malformed)?)?;
            Frame::ConnectionClose {
                app: true,
                error,
                frame_type: 0,
                reason,
            }
        }
        HANDSHAKE_DONE => Frame::HandshakeDone,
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

pub fn crypto_header_len(offset: u64, len: usize) -> usize {
    1 + varint_len(offset) + varint_len(len as u64)
}

pub fn write_crypto(w: &mut Writer, offset: u64, data: &[u8]) {
    w.varint(CRYPTO);
    w.varint(offset);
    w.varint(data.len() as u64);
    w.bytes(data);
}

pub fn write_max_data(w: &mut Writer, max: u64) {
    w.varint(MAX_DATA);
    w.varint(max);
}

pub fn write_max_stream_data(w: &mut Writer, id: u64, max: u64) {
    w.varint(MAX_STREAM_DATA);
    w.varint(id);
    w.varint(max);
}

pub fn write_max_streams(w: &mut Writer, bidi: bool, max: u64) {
    w.varint(if bidi { MAX_STREAMS_BIDI } else { MAX_STREAMS_UNI });
    w.varint(max);
}

pub fn write_retire_cid(w: &mut Writer, seq: u64) {
    w.varint(RETIRE_CONNECTION_ID);
    w.varint(seq);
}

pub fn write_path_response(w: &mut Writer, data: &[u8; 8]) {
    w.varint(PATH_RESPONSE);
    w.bytes(data);
}

pub fn write_handshake_done(w: &mut Writer) {
    w.varint(HANDSHAKE_DONE);
}

pub fn write_reset_stream(w: &mut Writer, id: u64, error: u64, final_size: u64) {
    w.varint(RESET_STREAM);
    w.varint(id);
    w.varint(error);
    w.varint(final_size);
}

pub fn connection_close_len(app: bool, error: u64, frame_type: u64, reason: &[u8]) -> usize {
    1 + varint_len(error)
        + if app { 0 } else { varint_len(frame_type) }
        + varint_len(reason.len() as u64)
        + reason.len()
}

pub fn write_connection_close(w: &mut Writer, app: bool, error: u64, frame_type: u64, reason: &[u8]) {
    w.varint(if app { CONNECTION_CLOSE_APP } else { CONNECTION_CLOSE });
    w.varint(error);
    if !app {
        w.varint(frame_type);
    }
    w.varint(reason.len() as u64);
    w.bytes(reason);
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
        // ACK_ECN skips the three trailing ECN counts.
        let mut w = Writer::new(&mut buf, 0);
        for v in [ACK_ECN, 100, 0, 1, 2, 3, 4, 10, 20, 1] {
            w.varint(v);
        }
        let n = w.pos;
        let mut r = Reader::new(&buf[..n]);
        let Frame::Ack(a) = parse(&mut r).unwrap() else {
            panic!()
        };
        assert!(r.is_empty());
        assert_eq!(a.iter().map(Result::unwrap).collect::<Vec<_>>(), [(98, 100), (89, 93)]);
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

    #[test]
    fn quic_v1_control_and_crypto_frames() {
        let mut buf = [0u8; 256];
        let mut w = Writer::new(&mut buf, 0);
        write_crypto(&mut w, 128, b"handshake");
        write_max_data(&mut w, 64 << 20);
        write_max_stream_data(&mut w, 1, 24 << 20);
        write_max_streams(&mut w, true, 64);
        write_max_streams(&mut w, false, 16);
        write_path_response(&mut w, &[1, 2, 3, 4, 5, 6, 7, 8]);
        write_handshake_done(&mut w);
        write_connection_close(&mut w, false, 0x12a, 0x06, b"bad cert");
        write_connection_close(&mut w, true, 7, 0, b"bye");
        let n = w.pos;
        let mut r = Reader::new(&buf[..n]);
        assert!(matches!(parse(&mut r).unwrap(), Frame::Crypto { offset: 128, data } if data == b"handshake"));
        assert!(matches!(parse(&mut r).unwrap(), Frame::MaxData(m) if m == (64 << 20)));
        assert!(matches!(parse(&mut r).unwrap(), Frame::MaxStreamData { id: 1, max } if max == (24 << 20)));
        assert!(matches!(
            parse(&mut r).unwrap(),
            Frame::MaxStreams { bidi: true, max: 64 }
        ));
        assert!(matches!(
            parse(&mut r).unwrap(),
            Frame::MaxStreams { bidi: false, max: 16 }
        ));
        assert!(matches!(
            parse(&mut r).unwrap(),
            Frame::PathResponse([1, 2, 3, 4, 5, 6, 7, 8])
        ));
        assert!(matches!(parse(&mut r).unwrap(), Frame::HandshakeDone));
        assert!(matches!(
            parse(&mut r).unwrap(),
            Frame::ConnectionClose { app: false, error: 0x12a, frame_type: 0x06, reason } if reason == b"bad cert"
        ));
        assert!(matches!(
            parse(&mut r).unwrap(),
            Frame::ConnectionClose { app: true, error: 7, frame_type: 0, reason } if reason == b"bye"
        ));
        assert!(r.is_empty());

        // NEW_CONNECTION_ID validation.
        let mut w = Writer::new(&mut buf, 0);
        w.varint(NEW_CONNECTION_ID);
        w.varint(2); // seq
        w.varint(1); // retire_prior_to
        w.u8(8);
        w.bytes(b"newcid02");
        w.bytes(&[0xaa; 16]);
        let n = w.pos;
        assert!(matches!(
            parse(&mut Reader::new(&buf[..n])).unwrap(),
            Frame::NewConnectionId { seq: 2, retire_prior_to: 1, cid, reset_token } if cid == b"newcid02" && reset_token == [0xaa; 16]
        ));
        // retire_prior_to > seq is malformed.
        buf[2] = 3;
        assert!(parse(&mut Reader::new(&buf[..n])).is_err());
    }
}
