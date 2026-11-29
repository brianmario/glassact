//! A QUIC connection's 1-RTT half, with no I/O and an injected clock: packets in through `recv`,
//! packets out through `poll_transmit`, timers through `timeout` / `on_timeout`.
//!
//! The spike has no handshake: both ends start from fixed per-direction keys (`Keys`), a fixed
//! connection ID each way, the control stream (ID 1, bidirectional, the Host's) and the video
//! stream (ID 3, the Host's, one way). The Host is QUIC's server, so those are server-initiated
//! IDs (RFC 9000 §2.1).
//!
//! Sending order is control, then video, then datagrams (README gate 2):
//! - Datagrams and video may fill the congestion window only up to `RESERVE` short of it; control
//!   may use all of it, so a full window of pixels never queues control behind it.
//! - A datagram that doesn't fit the window when its turn comes is dropped, not queued: Glass Act
//!   repairs loss by re-encoding current content (DESIGN §1), so a late tile is worth less than a
//!   new one.
//! - Datagrams aren't retransmitted (RFC 9221 §5.2). They're ack-eliciting and count toward the
//!   window like any other packet.

use crate::frame::{self, Frame, Malformed, Reader, Writer};
use crate::protect::PacketKey;
use crate::ranges::RangeSet;
use crate::recovery::{Chunk, Controller, Events, MAX_CHUNKS, NewReno, Recovery, SentPacket};
use crate::stream::{RecvStream, SendStream};

pub const CID_LEN: usize = 8;
pub const PN_LEN: usize = 4;
pub const HEADER_LEN: usize = 1 + CID_LEN + PN_LEN;
pub const TAG_LEN: usize = 16;
pub const MAX_DATAGRAM: usize = 1400;

pub const CONTROL: u64 = 1;
pub const VIDEO: u64 = 3;

/// ACK every this many ack-eliciting packets, or after `ACK_DELAY_US`; control-stream data and
/// gaps are acknowledged at once.
pub const ACK_EVERY: u32 = 8;
pub const ACK_DELAY_US: u64 = 5_000;
/// Advertised max_ack_delay: what a peer adds to its PTO for our delayed ACKs.
pub const MAX_ACK_DELAY_US: u64 = 25_000;
const ACK_DELAY_EXPONENT: u32 = 3;
/// The ACK frame carries at most this many ranges; older ones are forgotten.
const ACK_RANGES: usize = 32;
const DGRAM_QUEUE: usize = 512;

pub struct Keys {
    pub tx: PacketKey,
    pub rx: PacketKey,
    pub tx_cid: [u8; CID_LEN],
    pub rx_cid: [u8; CID_LEN],
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub packets_sent: u64,
    pub packets_received: u64,
    pub packets_dropped: u64,
    pub datagrams_sent: u64,
    pub datagrams_dropped_send: u64,
    pub datagrams_lost: u64,
    pub datagrams_received: u64,
    pub ptos: u64,
}

/// A ring of fixed-size datagram buffers.
struct DgRing {
    bufs: Box<[[u8; MAX_DATAGRAM]]>,
    lens: Box<[u16]>,
    times: Box<[u64]>,
    head: usize,
    len: usize,
}

impl DgRing {
    fn new(n: usize) -> Self {
        DgRing {
            bufs: vec![[0; MAX_DATAGRAM]; n].into_boxed_slice(),
            lens: vec![0; n].into_boxed_slice(),
            times: vec![0; n].into_boxed_slice(),
            head: 0,
            len: 0,
        }
    }

    fn push(&mut self, now: u64, d: &[u8]) -> bool {
        if self.len == self.bufs.len() || d.len() > MAX_DATAGRAM {
            return false;
        }
        let i = (self.head + self.len) % self.bufs.len();
        self.bufs[i][..d.len()].copy_from_slice(d);
        self.lens[i] = d.len() as u16;
        self.times[i] = now;
        self.len += 1;
        true
    }

    fn front(&self) -> Option<(&[u8], u64)> {
        (self.len > 0).then(|| {
            (
                &self.bufs[self.head][..self.lens[self.head] as usize],
                self.times[self.head],
            )
        })
    }

    fn pop(&mut self) {
        self.head = (self.head + 1) % self.bufs.len();
        self.len -= 1;
    }
}

pub struct Connection<C = NewReno> {
    keys: Keys,
    max_packet: usize,
    pub rec: Recovery<C>,
    // Receiving.
    rx_pns: RangeSet,
    largest_rx: Option<u64>,
    largest_rx_time: u64,
    ack_pending: u32,
    ack_now: bool,
    ack_deadline: Option<u64>,
    // Streams: [control, video].
    send: [SendStream; 2],
    recv: [RecvStream; 2],
    dg_out: DgRing,
    dg_in: DgRing,
    probes: u8,
    closed: bool,
    /// When the window last held back stream data or a datagram.
    blocked_at: Option<u64>,
    /// How long a queued datagram may wait for the window before it's dropped; 0 drops at once.
    pub dg_max_wait_us: u64,
    pub stats: Stats,
}

/// Room kept free of datagrams and video for control: two packets, or a quarter of a small window.
fn reserve(max_packet: usize, cwnd: u64) -> u64 {
    (2 * max_packet as u64).min(cwnd / 4)
}

fn stream_index(id: u64) -> Option<usize> {
    match id {
        CONTROL => Some(0),
        VIDEO => Some(1),
        _ => None,
    }
}

struct Ev<'a> {
    send: &'a mut [SendStream; 2],
    stats: &'a mut Stats,
}

impl Events for Ev<'_> {
    fn acked(&mut self, p: &SentPacket) {
        for c in p.chunks() {
            self.send[c.stream as usize].on_acked(c.offset, c.len as u64);
        }
    }

    fn lost(&mut self, p: &SentPacket) {
        for c in p.chunks() {
            self.send[c.stream as usize].on_lost(c.offset, c.len as u64, c.fin);
        }
        if p.has_datagram {
            self.stats.datagrams_lost += 1;
        }
    }
}

impl Connection<NewReno> {
    pub fn new(keys: Keys, max_packet: usize) -> Self {
        Self::with_controller(keys, max_packet, NewReno::new(max_packet as u64))
    }
}

impl<C: Controller> Connection<C> {
    pub fn with_controller(keys: Keys, max_packet: usize, cc: C) -> Self {
        Connection {
            keys,
            max_packet,
            rec: Recovery::new(cc, MAX_ACK_DELAY_US),
            rx_pns: RangeSet::with_capacity(ACK_RANGES + 1),
            largest_rx: None,
            largest_rx_time: 0,
            ack_pending: 0,
            ack_now: false,
            ack_deadline: None,
            send: Default::default(),
            recv: Default::default(),
            dg_out: DgRing::new(DGRAM_QUEUE),
            dg_in: DgRing::new(DGRAM_QUEUE),
            probes: 0,
            closed: false,
            blocked_at: None,
            dg_max_wait_us: 0,
            stats: Stats::default(),
        }
    }

    // MARK: the application's side

    pub fn write_control(&mut self, data: &[u8]) {
        self.send[0].write(data);
    }

    pub fn write_video(&mut self, data: &[u8]) {
        self.send[1].write(data);
    }

    pub fn finish_video(&mut self) {
        self.send[1].finish();
    }

    /// Queues a datagram. False if it's too big or the queue is full (the caller hasn't been
    /// calling `poll_transmit`).
    pub fn send_datagram(&mut self, now: u64, d: &[u8]) -> bool {
        let ok = self.dg_out.push(now, d);
        if !ok {
            self.stats.datagrams_dropped_send += 1;
        }
        ok
    }

    pub fn recv_datagram(&mut self, out: &mut [u8]) -> Option<usize> {
        let (d, _) = self.dg_in.front()?;
        let n = d.len().min(out.len());
        out[..n].copy_from_slice(&d[..n]);
        self.dg_in.pop();
        Some(n)
    }

    pub fn control_readable(&self) -> &[u8] {
        self.recv[0].readable()
    }

    pub fn consume_control(&mut self, n: usize) {
        self.recv[0].consume(n);
    }

    pub fn video_readable(&self) -> &[u8] {
        self.recv[1].readable()
    }

    pub fn consume_video(&mut self, n: usize) {
        self.recv[1].consume(n);
    }

    pub fn video_unacked(&self) -> u64 {
        self.send[1].unacked()
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    // MARK: receiving

    /// Takes one UDP payload (the spike never coalesces packets). Bad packets are dropped and
    /// counted.
    pub fn recv(&mut self, now: u64, pkt: &mut [u8]) {
        if self.recv_packet(now, pkt).is_err() {
            self.stats.packets_dropped += 1;
        }
    }

    fn recv_packet(&mut self, now: u64, pkt: &mut [u8]) -> Result<(), Malformed> {
        // A short header: fixed bit set, long-header bit clear, then our connection ID.
        if pkt.len() < HEADER_LEN + TAG_LEN || pkt[0] & 0xc0 != 0x40 || pkt[1..1 + CID_LEN] != self.keys.rx_cid {
            return Err(Malformed);
        }
        let (pn, range) = self
            .keys
            .rx
            .unprotect(pkt, 1 + CID_LEN, self.largest_rx)
            .map_err(|_| Malformed)?;
        if pkt[0] & 0x18 != 0 {
            return Err(Malformed); // reserved bits (and the key phase: no key update yet)
        }
        if self.rx_pns.contains(pn) {
            return Ok(()); // a duplicate
        }
        self.stats.packets_received += 1;
        let mut eliciting = false;
        let mut urgent = false;
        let mut r = Reader::new(&pkt[range]);
        while !r.is_empty() {
            match frame::parse(&mut r)? {
                Frame::Padding => {}
                Frame::Ping => eliciting = true,
                Frame::Ack(a) => {
                    let delay = a.delay << ACK_DELAY_EXPONENT;
                    let mut ev = Ev {
                        send: &mut self.send,
                        stats: &mut self.stats,
                    };
                    self.rec.on_ack(now, &a, delay, &mut ev)?;
                }
                Frame::Stream { id, offset, data, fin } => {
                    eliciting = true;
                    // Control is acknowledged at once, so its losses are found in a round trip; video
                    // waits for the every-ACK_EVERY rule like datagrams.
                    urgent |= id == CONTROL;
                    if let Some(i) = stream_index(id) {
                        self.recv[i].insert(offset, data, fin);
                    }
                }
                Frame::Datagram(d) => {
                    eliciting = true;
                    self.stats.datagrams_received += 1;
                    self.dg_in.push(now, d);
                }
                Frame::Close => self.closed = true,
            }
        }
        let in_order = self.largest_rx.is_none_or(|l| pn == l + 1);
        self.rx_pns.insert(pn, pn + 1);
        self.rx_pns.keep_highest(ACK_RANGES);
        if self.largest_rx.is_none_or(|l| pn > l) {
            self.largest_rx = Some(pn);
            self.largest_rx_time = now;
        }
        if eliciting {
            self.ack_pending += 1;
            if urgent || !in_order || self.ack_pending >= ACK_EVERY {
                self.ack_now = true;
            } else if self.ack_deadline.is_none() {
                self.ack_deadline = Some(now + ACK_DELAY_US);
            }
        }
        Ok(())
    }

    // MARK: timers

    pub fn timeout(&self) -> Option<u64> {
        // A datagram waiting for the window is dropped at its deadline even if nothing else happens.
        let dg = self.dg_out.front().map(|(_, t)| t + self.dg_max_wait_us);
        [self.rec.timeout(), self.ack_deadline, dg].into_iter().flatten().min()
    }

    pub fn on_timeout(&mut self, now: u64) {
        if self.ack_deadline.is_some_and(|t| t <= now) {
            self.ack_now = true;
            self.ack_deadline = None;
        }
        if self.rec.timeout().is_some_and(|t| t <= now) {
            let mut ev = Ev {
                send: &mut self.send,
                stats: &mut self.stats,
            };
            if self.rec.on_timeout(now, &mut ev) {
                self.stats.ptos += 1;
                self.probes = 2;
            }
        }
    }

    // MARK: sending

    /// Writes the next packet into `out` (at least `max_packet` long). Returns its length, or
    /// None when there's nothing to send now.
    pub fn poll_transmit(&mut self, now: u64, out: &mut [u8]) -> Option<usize> {
        let max = self.max_packet.min(out.len());
        let probe = self.probes > 0;
        if probe && !self.send[0].has_data() && !self.send[1].has_data() {
            // A probe with nothing new to carry resends the oldest stream data in flight (RFC 9002
            // §6.2.4); with none, it's a PING.
            if let Some(old) = self.rec.oldest_in_flight().copied() {
                for c in old.chunks() {
                    self.send[c.stream as usize].on_lost(c.offset, c.len as u64, c.fin);
                }
            }
        }
        // A class may start a packet while the window has more room than its floor (a packet may run
        // past the window, as RFC 9002 §7 allows): control's floor is 0, video's and datagrams' the
        // reserve.
        let room = if probe { u64::MAX } else { self.rec.room() };
        let res = reserve(self.max_packet, self.rec.cc.window());
        let mut blocked = false;
        let pn = self.rec.next_pn();
        out[0] = 0x40 | (PN_LEN as u8 - 1);
        out[1..1 + CID_LEN].copy_from_slice(&self.keys.tx_cid);
        out[1 + CID_LEN..HEADER_LEN].copy_from_slice(&(pn as u32).to_be_bytes());
        let limit = max - TAG_LEN;
        let mut w = Writer::new(&mut out[..limit], HEADER_LEN);
        let mut sent = SentPacket::new(pn, now, 0, false);

        let want_ack = self.ack_pending > 0 && (self.ack_now || self.ack_deadline.is_some_and(|t| t <= now));
        // An ACK also rides along on anything else this packet carries.
        let mut wrote_ack = false;
        if want_ack {
            self.write_ack(now, &mut w);
            wrote_ack = true;
        }

        let fits = |floor: u64| room > floor;
        for (i, floor) in [(0usize, 0u64), (1, res)] {
            if !fits(floor) {
                blocked |= self.send[i].has_data();
                continue;
            }
            while (sent.n_chunks as usize) < MAX_CHUNKS {
                let id = if i == 0 { CONTROL } else { VIDEO };
                let left = w.left();
                let overhead = frame::stream_header_len(id, u32::MAX as u64, 0) + 2;
                if left <= overhead + 1 {
                    break;
                }
                let Some((offset, data, fin)) = self.send[i].next_chunk(left - overhead) else {
                    break;
                };
                frame::write_stream(&mut w, id, offset, data, fin);
                sent.chunks[sent.n_chunks as usize] = Chunk {
                    stream: i as u8,
                    offset,
                    len: data.len() as u32,
                    fin,
                };
                sent.n_chunks += 1;
                sent.ack_eliciting = true;
            }
        }
        // Datagrams: one that can't fit the window within `dg_max_wait_us` of being queued is dropped.
        while let Some((d, queued)) = self.dg_out.front() {
            let need = 1 + frame::varint_len(d.len() as u64) + d.len();
            if !probe && !fits(res) {
                blocked = true;
                if now.saturating_sub(queued) < self.dg_max_wait_us {
                    break;
                }
                self.dg_out.pop();
                self.stats.datagrams_dropped_send += 1;
                continue;
            }
            if w.left() < need || sent.has_datagram {
                break; // the next packet
            }
            w.varint(frame::DATAGRAM_LEN);
            w.varint(d.len() as u64);
            w.bytes(d);
            self.dg_out.pop();
            sent.has_datagram = true;
            sent.ack_eliciting = true;
            self.stats.datagrams_sent += 1;
        }
        if probe && !sent.ack_eliciting {
            w.varint(frame::PING);
            sent.ack_eliciting = true;
        }
        if !sent.ack_eliciting && !wrote_ack {
            return None;
        }
        // The sample needs 4 bytes of packet number plus payload (RFC 9001 §5.4.2): always true here.
        let payload = w.pos - HEADER_LEN;
        let n = self.keys.tx.protect(out, 1 + CID_LEN, PN_LEN, pn, payload);
        if blocked {
            self.blocked_at = Some(now);
        }
        if sent.ack_eliciting {
            sent.size = n as u32;
            // Window-limited (§7.8): the window was half full or more, or the window held something
            // back within the last round trip. Only such packets' ACKs grow the window.
            let in_flight = self.rec.bytes_in_flight + n as u64;
            sent.cwnd_limited = 2 * in_flight >= self.rec.cc.window()
                || self
                    .blocked_at
                    .is_some_and(|t| now.saturating_sub(t) <= self.rec.smoothed_rtt);
            if probe {
                self.probes -= 1;
            }
        }
        // ACK-only packets aren't in flight (size 0) but keep the packet numbers contiguous.
        self.rec.on_sent(sent);
        self.stats.packets_sent += 1;
        Some(n)
    }

    fn write_ack(&mut self, now: u64, w: &mut Writer) {
        let Some((_, end)) = self.rx_pns.last() else { return };
        let largest = end - 1;
        let delay = now.saturating_sub(self.largest_rx_time) >> ACK_DELAY_EXPONENT;
        let mut ranges = self.rx_pns.iter().rev();
        let (s0, _) = ranges.next().unwrap();
        // Ranges that fit: each gap/length pair is at most 16 bytes.
        let extra = (self.rx_pns.len() - 1).min(w.left().saturating_sub(40) / 16);
        w.varint(frame::ACK);
        w.varint(largest);
        w.varint(delay);
        w.varint(extra as u64);
        w.varint(largest - s0);
        let mut prev_lo = s0;
        for (s, e) in ranges.take(extra) {
            // RFC 9000 §19.3.1: gap = previous smallest − this largest − 2.
            let hi = e - 1;
            w.varint(prev_lo - hi - 2);
            w.varint(hi - s);
            prev_lo = s;
        }
        self.ack_pending = 0;
        self.ack_now = false;
        self.ack_deadline = None;
    }
}
