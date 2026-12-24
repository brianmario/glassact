//! Stream send and receive buffers with QUIC flow-control accounting (RFC 9000 §4).

use crate::ranges::RangeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamError {
    FlowControl,
    FinalSize,
}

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
    stopped: bool,
}

impl SendStream {
    pub fn write(&mut self, data: &[u8]) {
        debug_assert!(!self.fin);
        if self.stopped {
            return;
        }
        self.buf.extend_from_slice(data);
        self.written += data.len() as u64;
    }

    pub fn finish(&mut self) {
        self.fin = true;
    }

    pub fn stop(&mut self) {
        self.stopped = true;
        self.retx.clear();
        self.acked.clear();
        self.buf.clear();
        self.base = self.written;
        self.buf_start = self.written;
    }

    pub fn has_data(&self) -> bool {
        !self.stopped && (!self.retx.is_empty() || self.next < self.written || (self.fin && !self.fin_sent))
    }

    pub fn has_sendable(&self, new_data_max: usize) -> bool {
        !self.stopped
            && (!self.retx.is_empty()
                || (self.next < self.written && new_data_max > 0)
                || (self.fin && !self.fin_sent && self.next == self.written))
    }

    pub fn unacked(&self) -> u64 {
        self.written - self.base
    }

    /// Bytes written to the stream that have not yet been sent (plus lost ranges queued for
    /// retransmission). Unlike `unacked()`, this excludes bytes currently in flight on the wire,
    /// matching a transport send-queue backlog (e.g. `VideoRateController`'s `videoBacklogBytes`).
    pub fn unsent(&self) -> u64 {
        if self.stopped {
            0
        } else {
            (self.written - self.next) + self.retx.span_sum()
        }
    }

    pub fn highest_sent(&self) -> u64 {
        self.next
    }

    /// The next piece to send, at most `max` bytes (and at most `new_data_max` bytes of never-sent
    /// data for flow control): lost ranges first, then new data. Returns
    /// `(offset, bytes, fin, new_bytes_consumed)`.
    pub fn next_chunk_capped(&mut self, max: usize, new_data_max: usize) -> Option<(u64, &[u8], bool, usize)> {
        if max == 0 || self.stopped {
            return None;
        }
        let mut new_used = 0usize;
        let (s, e) = if let Some((s, e)) = self.retx.pop_first(max as u64) {
            let s = s.max(self.base);
            if s >= e {
                return self.next_chunk_capped(max, new_data_max);
            }
            (s, e)
        } else if self.next < self.written {
            let allowed = max.min(new_data_max);
            if allowed == 0 {
                return None;
            }
            let e = self.written.min(self.next + allowed as u64);
            let s = self.next;
            self.next = e;
            new_used = (e - s) as usize;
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
        Some((s, &self.buf[i..j], fin, new_used))
    }

    /// Uncapped convenience wrapper (CRYPTO streams and tests).
    pub fn next_chunk(&mut self, max: usize) -> Option<(u64, &[u8], bool)> {
        self.next_chunk_capped(max, max).map(|(o, d, f, _)| (o, d, f))
    }

    pub fn on_acked(&mut self, offset: u64, len: u64) {
        if self.stopped {
            return;
        }
        // A resent range can be acknowledged twice. A range left below `base` would stay the first
        // one in `acked` and stop `base` from ever advancing again.
        self.acked.insert(offset.max(self.base), offset + len);
        if let Some((s, e)) = self.acked.first()
            && s <= self.base
            && e > self.base
        {
            self.base = e;
            self.acked.remove_below(e);
            self.retx.remove_below(e);
            let done = (self.base - self.buf_start) as usize;
            if done * 2 >= self.buf.len() {
                self.buf.drain(..done);
                self.buf_start = self.base;
            }
        }
    }

    pub fn on_lost(&mut self, offset: u64, len: u64, fin: bool) {
        if self.stopped {
            return;
        }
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
    max_recv: u64,
    received: RangeSet,
    fin_at: Option<u64>,
    reset: bool,
}

impl RecvStream {
    /// Stores a STREAM frame's data under a flow-control limit `max_offset`.
    /// Returns `(any_new, new_highest_offset_delta)` for connection-level flow control.
    pub fn insert_checked(
        &mut self,
        offset: u64,
        data: &[u8],
        fin: bool,
        max_offset: u64,
    ) -> Result<(bool, u64), StreamError> {
        let end = offset.checked_add(data.len() as u64).ok_or(StreamError::FlowControl)?;
        if end > max_offset {
            return Err(StreamError::FlowControl);
        }
        if let Some(f) = self.fin_at {
            if end > f || (fin && end != f) {
                return Err(StreamError::FinalSize);
            }
        } else if fin {
            if end < self.max_recv {
                return Err(StreamError::FinalSize);
            }
            self.fin_at = Some(end);
        }
        let delta = end.saturating_sub(self.max_recv);
        self.max_recv = self.max_recv.max(end);

        if self.reset || end <= self.read {
            return Ok((false, delta));
        }
        let s = offset.max(self.read);
        let skip = (s - offset) as usize;
        let need = (end - self.start) as usize;
        if self.buf.len() < need {
            self.buf.resize(need, 0);
        }
        let i = (s - self.start) as usize;
        self.buf[i..need].copy_from_slice(&data[skip..]);
        Ok((self.received.insert(s, end), delta))
    }

    /// Processes a RESET_STREAM frame; returns connection-level received-bytes delta.
    pub fn on_reset(&mut self, final_size: u64, max_offset: u64) -> Result<u64, StreamError> {
        if final_size > max_offset {
            return Err(StreamError::FlowControl);
        }
        if let Some(f) = self.fin_at {
            if f != final_size {
                return Err(StreamError::FinalSize);
            }
        } else if final_size < self.max_recv {
            return Err(StreamError::FinalSize);
        }
        let delta = final_size.saturating_sub(self.max_recv);
        self.max_recv = self.max_recv.max(final_size);
        self.fin_at = Some(final_size);
        self.reset = true;
        self.buf.clear();
        self.received.clear();
        self.start = final_size;
        self.read = final_size;
        Ok(delta)
    }

    /// Unchecked convenience insert (for CRYPTO streams and tests, capped at 64 MiB).
    pub fn insert(&mut self, offset: u64, data: &[u8], fin: bool) -> bool {
        const LIMIT: u64 = 64 << 20;
        self.insert_checked(offset, data, fin, self.read.saturating_add(LIMIT))
            .map(|(new, _)| new)
            .unwrap_or(false)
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

    pub fn read_offset(&self) -> u64 {
        self.read
    }

    pub fn max_recv_offset(&self) -> u64 {
        self.max_recv
    }

    pub fn finished(&self) -> bool {
        self.reset || self.fin_at == Some(self.read)
    }

    pub fn was_reset(&self) -> bool {
        self.reset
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
        assert_eq!(s.unsent(), 0);
        assert!(!s.has_data());
    }

    #[test]
    fn send_unsent_tracks_queued_and_retx_not_in_flight() {
        let mut s = SendStream::default();
        s.write(&[1; 100]);
        assert_eq!(s.unsent(), 100);
        assert_eq!(s.unacked(), 100);
        let _ = s.next_chunk(60).unwrap();
        assert_eq!(s.unsent(), 40);
        assert_eq!(s.unacked(), 100);
        let _ = s.next_chunk(60).unwrap();
        // All bytes are in flight on the wire: unsent is 0 while unacked stays 100.
        assert_eq!(s.unsent(), 0);
        assert_eq!(s.unacked(), 100);
        // Marking a lost chunk re-queues it as unsent until retransmitted or late-acked.
        s.on_lost(0, 60, false);
        assert_eq!(s.unsent(), 60);
        s.on_acked(0, 60);
        assert_eq!(s.unsent(), 0);
        assert_eq!(s.unacked(), 40);
    }

    /// A resent range whose original also arrived is acknowledged twice. The second ACK, for bytes
    /// already below `base`, must not stop later ACKs from advancing it.
    #[test]
    fn a_second_ack_for_a_resent_range_leaves_later_acks_working() {
        let mut s = SendStream::default();
        s.write(&[3; 300]);
        for _ in 0..3 {
            let _ = s.next_chunk(100).unwrap();
        }
        s.on_lost(0, 100, false); // a probe resends it
        let _ = s.next_chunk(100).unwrap();
        s.on_acked(0, 100);
        s.on_acked(100, 100);
        assert_eq!(s.unacked(), 100);
        s.on_acked(0, 100); // the resent copy's ACK
        s.on_acked(200, 100);
        assert_eq!(s.unacked(), 0);
        // Partly below `base`: only the new part counts.
        s.write(&[4; 100]);
        let _ = s.next_chunk(100).unwrap();
        s.on_acked(250, 100);
        assert_eq!(s.unacked(), 50);
        s.on_acked(350, 50);
        assert_eq!(s.unacked(), 0);
    }

    #[test]
    fn send_respects_flow_control_cap_but_allows_retransmit() {
        let mut s = SendStream::default();
        s.write(&[2; 100]);
        let (o, d, _, used) = s.next_chunk_capped(60, 30).unwrap();
        assert_eq!((o, d.len(), used), (0, 30, 30));
        assert!(s.next_chunk_capped(60, 0).is_none());
        s.on_lost(0, 30, false);
        let (o, d, _, used) = s.next_chunk_capped(60, 0).unwrap();
        assert_eq!((o, d.len(), used), (0, 30, 0));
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

    #[test]
    fn recv_enforces_flow_control_and_final_size() {
        let mut r = RecvStream::default();
        assert_eq!(r.insert_checked(0, b"hello", true, 10), Ok((true, 5)));
        assert_eq!(r.insert_checked(0, b"hello!", false, 10), Err(StreamError::FinalSize));
        assert_eq!(r.insert_checked(0, b"hi", true, 10), Err(StreamError::FinalSize));
        let mut r2 = RecvStream::default();
        assert_eq!(r2.insert_checked(8, b"abcd", false, 10), Err(StreamError::FlowControl));
    }
}
