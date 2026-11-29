//! Stream send and receive buffers. The spike has no flow control (fixed large limits), so a send
//! buffer holds everything written and not yet acknowledged, and a receive buffer everything
//! received and not yet read.

use crate::ranges::RangeSet;

#[derive(Default)]
pub struct SendStream {
    /// Bytes from offset `buf_start` to `written`; those below `base` are acknowledged, and dropped
    /// once they're half the buffer.
    buf: Vec<u8>,
    buf_start: u64,
    base: u64,
    written: u64,
    /// The next offset never sent.
    next: u64,
    /// Lost ranges to send again.
    retx: RangeSet,
    acked: RangeSet,
    fin: bool,
    fin_sent: bool,
}

impl SendStream {
    pub fn write(&mut self, data: &[u8]) {
        debug_assert!(!self.fin);
        self.buf.extend_from_slice(data);
        self.written += data.len() as u64;
    }

    pub fn finish(&mut self) {
        self.fin = true;
    }

    pub fn has_data(&self) -> bool {
        !self.retx.is_empty() || self.next < self.written || (self.fin && !self.fin_sent)
    }

    pub fn unacked(&self) -> u64 {
        self.written - self.base
    }

    /// The next piece to send, at most `max` bytes: lost ranges first, then new data. Returns
    /// `(offset, bytes, fin)`; the caller must send it.
    pub fn next_chunk(&mut self, max: usize) -> Option<(u64, &[u8], bool)> {
        if max == 0 {
            return None;
        }
        let (s, e) = if let Some((s, e)) = self.retx.pop_first(max as u64) {
            // A lost range may have been acknowledged since, through another copy, or dropped off the
            // front: send only what's still held.
            let s = s.max(self.base);
            if s >= e {
                return self.next_chunk(max);
            }
            (s, e)
        } else if self.next < self.written {
            let e = self.written.min(self.next + max as u64);
            let s = self.next;
            self.next = e;
            (s, e)
        } else if self.fin && !self.fin_sent {
            (self.written, self.written)
        } else {
            return None;
        };
        let fin = self.fin && e == self.written;
        if fin {
            self.fin_sent = true;
        }
        let (i, j) = ((s - self.buf_start) as usize, (e - self.buf_start) as usize);
        Some((s, &self.buf[i..j], fin))
    }

    pub fn on_acked(&mut self, offset: u64, len: u64) {
        self.acked.insert(offset, offset + len);
        if let Some((s, e)) = self.acked.first()
            && s <= self.base
            && e > self.base
        {
            self.base = e;
            self.acked.remove_below(e);
            let done = (self.base - self.buf_start) as usize;
            if done * 2 >= self.buf.len() {
                self.buf.drain(..done);
                self.buf_start = self.base;
            }
        }
    }

    pub fn on_lost(&mut self, offset: u64, len: u64, fin: bool) {
        let e = offset + len;
        if e > self.base {
            self.retx.insert(offset.max(self.base), e);
        }
        if fin {
            self.fin_sent = false;
        }
    }
}

#[derive(Default)]
pub struct RecvStream {
    /// Bytes from offset `start`; `read` ≥ `start` is the next offset the app reads.
    buf: Vec<u8>,
    start: u64,
    read: u64,
    received: RangeSet,
    fin_at: Option<u64>,
}

impl RecvStream {
    /// Stores a STREAM frame's data. Returns false if it was all a duplicate, or lies beyond what
    /// the spike buffers (its stand-in for flow control).
    pub fn insert(&mut self, offset: u64, data: &[u8], fin: bool) -> bool {
        const LIMIT: u64 = 64 << 20;
        if offset + data.len() as u64 > self.read + LIMIT {
            return false;
        }
        if fin {
            self.fin_at = Some(offset + data.len() as u64);
        }
        let end = offset + data.len() as u64;
        if end <= self.read {
            return false;
        }
        let s = offset.max(self.read);
        let skip = (s - offset) as usize;
        let need = (end - self.start) as usize;
        if self.buf.len() < need {
            self.buf.resize(need, 0);
        }
        let i = (s - self.start) as usize;
        self.buf[i..need].copy_from_slice(&data[skip..]);
        self.received.insert(s, end)
    }

    /// Bytes readable in order now.
    pub fn readable(&self) -> &[u8] {
        match self.received.first() {
            Some((s, e)) if s <= self.read => &self.buf[(self.read - self.start) as usize..(e - self.start) as usize],
            _ => &[],
        }
    }

    /// Marks `n` readable bytes read.
    pub fn consume(&mut self, n: usize) {
        self.read += n as u64;
        self.received.remove_below(self.read);
        let done = (self.read - self.start) as usize;
        if done >= 64 * 1024 && done * 2 >= self.buf.len() {
            self.buf.drain(..done);
            self.start = self.read;
        }
    }

    pub fn finished(&self) -> bool {
        self.fin_at == Some(self.read)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn send_retransmits_lost_and_frees_acked() {
        let mut s = SendStream::default();
        s.write(&[1; 100]);
        let (o, d, f) = s.next_chunk(60).unwrap();
        assert_eq!((o, d.len(), f), (0, 60, false));
        s.finish();
        let (o, d, f) = s.next_chunk(60).unwrap();
        assert_eq!((o, d.len(), f), (60, 40, true));
        assert!(s.next_chunk(60).is_none());
        s.on_lost(0, 60, false);
        s.on_acked(60, 40);
        assert_eq!(s.unacked(), 100);
        let (o, d, _) = s.next_chunk(1000).unwrap();
        assert_eq!((o, d.len()), (0, 60));
        s.on_acked(0, 60);
        assert_eq!(s.unacked(), 0);
        assert!(!s.has_data());
    }

    #[test]
    fn recv_reassembles_out_of_order() {
        let mut r = RecvStream::default();
        assert!(r.insert(5, b"world", true));
        assert_eq!(r.readable(), b"");
        assert!(r.insert(0, b"hello", false));
        assert!(!r.insert(2, b"llo", false));
        assert_eq!(r.readable(), b"helloworld");
        r.consume(7);
        assert_eq!(r.readable(), b"rld");
        r.consume(3);
        assert!(r.finished());
    }
}
