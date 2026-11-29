//! Loss detection and congestion control (RFC 9002), for the application packet-number space only:
//! the spike has no handshake. Times are microseconds on the caller's clock.
//!
//! Left out for the spike: persistent congestion (§7.6), ECN, and pacing by the stack (the
//! application paces its datagrams, as Glass Act's Host does, §4.9).

use crate::frame::{AckRanges, Malformed};
use std::collections::VecDeque;

pub const GRANULARITY_US: u64 = 1000;
pub const INITIAL_RTT_US: u64 = 333_000;
pub const PACKET_THRESHOLD: u64 = 3;

/// Up to this many stream pieces ride in one packet.
pub const MAX_CHUNKS: usize = 4;

/// A piece of stream data a packet carried, to resend if the packet is lost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Chunk {
    pub stream: u8,
    pub offset: u64,
    pub len: u32,
    pub fin: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    InFlight,
    Acked,
    Lost,
}

#[derive(Clone, Copy, Debug)]
pub struct SentPacket {
    pub pn: u64,
    pub time: u64,
    pub size: u32,
    pub ack_eliciting: bool,
    /// The window was full or nearly when it was sent, so its ACK may grow the window (§7.8).
    pub cwnd_limited: bool,
    pub has_datagram: bool,
    pub chunks: [Chunk; MAX_CHUNKS],
    pub n_chunks: u8,
    state: State,
    // Delivery-rate sampling (draft-cheng-iccrg-delivery-rate-estimation): the connection's
    // counters when this packet was sent.
    delivered: u64,
    delivered_time: u64,
    first_sent_time: u64,
}

impl SentPacket {
    pub fn new(pn: u64, time: u64, size: u32, ack_eliciting: bool) -> Self {
        SentPacket {
            pn,
            time,
            size,
            ack_eliciting,
            cwnd_limited: false,
            has_datagram: false,
            chunks: [Chunk::default(); MAX_CHUNKS],
            n_chunks: 0,
            state: State::InFlight,
            delivered: 0,
            delivered_time: 0,
            first_sent_time: 0,
        }
    }

    pub fn chunks(&self) -> &[Chunk] {
        &self.chunks[..self.n_chunks as usize]
    }
}

/// A delivery-rate sample, taken once per ACK from the most recently sent packet it acknowledged.
#[derive(Clone, Copy, Debug)]
pub struct RateSample {
    pub bytes_per_s: u64,
    pub min_rtt_us: u64,
    /// The packet was sent while the window wasn't limiting: the rate may be the application's.
    pub app_limited: bool,
    /// The connection's delivered-bytes count, for counting round trips.
    pub delivered: u64,
    /// What the sampled packet saw delivered when it was sent.
    pub prior_delivered: u64,
}

/// A congestion controller.
pub trait Controller {
    fn window(&self) -> u64;
    fn on_acked(&mut self, now: u64, p: &SentPacket);
    /// One loss event: the largest lost packet's send time.
    fn on_congestion(&mut self, now: u64, sent_time: u64);
    fn on_rate_sample(&mut self, _now: u64, _s: &RateSample) {}
    /// The controller's state, for logs.
    fn describe(&self) -> String {
        String::new()
    }
}

/// NewReno (RFC 9002 §7, Appendix B).
pub struct NewReno {
    mds: u64,
    cwnd: u64,
    ssthresh: u64,
    acked: u64,
    recovery_start: Option<u64>,
}

impl NewReno {
    pub fn new(max_datagram_size: u64) -> Self {
        let mds = max_datagram_size;
        NewReno {
            mds,
            cwnd: (10 * mds).min(14720.max(2 * mds)),
            ssthresh: u64::MAX,
            acked: 0,
            recovery_start: None,
        }
    }

    fn in_recovery(&self, sent: u64) -> bool {
        self.recovery_start.is_some_and(|r| sent <= r)
    }
}

impl Controller for NewReno {
    fn window(&self) -> u64 {
        self.cwnd
    }

    fn on_acked(&mut self, _now: u64, p: &SentPacket) {
        if self.in_recovery(p.time) || !p.cwnd_limited {
            return;
        }
        if self.cwnd < self.ssthresh {
            self.cwnd += p.size as u64;
        } else {
            self.acked += p.size as u64;
            if self.acked >= self.cwnd {
                self.acked -= self.cwnd;
                self.cwnd += self.mds;
            }
        }
    }

    fn on_congestion(&mut self, now: u64, sent_time: u64) {
        if self.in_recovery(sent_time) {
            return;
        }
        self.recovery_start = Some(now);
        self.ssthresh = (self.cwnd / 2).max(2 * self.mds);
        self.cwnd = self.ssthresh;
        self.acked = 0;
    }
}

/// A window from measured delivery rate, after BBRv1's startup and its steady window, without its
/// pacing or probing cycles (exploratory, README gate 2):
/// - the window grows on ACKs only while it's below `gain` × bandwidth × min RTT, so it tracks the
///   estimate instead of growing without bound;
/// - the gain is 2.89 in startup, then 2 once the rate stopped growing 25 % a round for 3
///   window-limited rounds;
/// - the bandwidth is the largest sample over the last 10 window-limited rounds: rounds where the
///   application, not the window, limited the rate don't age it, so an idle spell keeps it;
/// - loss doesn't shrink the window (BBRv1 also ignores random loss).
pub struct DeliveryRate {
    mds: u64,
    cwnd: u64,
    initial: u64,
    /// The largest rate per window-limited round, for the last 10: (round, bytes/s).
    bw: [(u64, u64); 10],
    bw_round: u64,
    next_round_delivered: u64,
    delivered: u64,
    full_bw: u64,
    full_bw_rounds: u32,
    filled: bool,
    min_rtt: u64,
}

impl DeliveryRate {
    pub fn new(max_datagram_size: u64) -> Self {
        let mds = max_datagram_size;
        let initial = (10 * mds).min(14720.max(2 * mds));
        DeliveryRate {
            mds,
            cwnd: initial,
            initial,
            bw: [(0, 0); 10],
            bw_round: 0,
            next_round_delivered: 0,
            delivered: 0,
            full_bw: 0,
            full_bw_rounds: 0,
            filled: false,
            min_rtt: 0,
        }
    }

    pub fn filled(&self) -> bool {
        self.filled
    }

    pub fn max_bw(&self) -> u64 {
        self.bw
            .iter()
            .filter(|&&(r, _)| r + 10 > self.bw_round)
            .map(|&(_, b)| b)
            .max()
            .unwrap_or(0)
    }

    pub fn target(&self) -> u64 {
        // Gains as fractions: 2.89 ≈ 2/ln 2 in startup, 2 after.
        let (num, den) = if self.filled { (2, 1) } else { (289, 100) };
        (self.max_bw() * self.min_rtt / 1_000_000 * num / den).max(4 * self.mds)
    }
}

impl Controller for DeliveryRate {
    fn window(&self) -> u64 {
        self.cwnd
    }

    fn on_acked(&mut self, _now: u64, p: &SentPacket) {
        if p.size == 0 {
            return;
        }
        self.delivered += p.size as u64;
        let target = self.target();
        if self.filled {
            self.cwnd = (self.cwnd + p.size as u64).min(target);
        } else if self.cwnd < target || self.delivered < self.initial {
            self.cwnd += p.size as u64;
        }
        self.cwnd = self.cwnd.max(4 * self.mds);
    }

    fn on_congestion(&mut self, _now: u64, _sent_time: u64) {}

    fn describe(&self) -> String {
        format!(
            "filled {} max_bw {} B/s min_rtt {} µs target {}",
            self.filled,
            self.max_bw(),
            self.min_rtt,
            self.target()
        )
    }

    fn on_rate_sample(&mut self, _now: u64, s: &RateSample) {
        self.min_rtt = if self.min_rtt == 0 {
            s.min_rtt_us
        } else {
            self.min_rtt.min(s.min_rtt_us)
        };
        let new_round = s.prior_delivered >= self.next_round_delivered;
        if new_round {
            self.next_round_delivered = s.delivered;
            if !s.app_limited {
                self.bw_round += 1;
            }
        }
        // An application-limited sample only counts if it raises the estimate.
        if !s.app_limited || s.bytes_per_s > self.max_bw() {
            let slot = &mut self.bw[(self.bw_round % 10) as usize];
            if slot.0 != self.bw_round {
                *slot = (self.bw_round, 0);
            }
            slot.1 = slot.1.max(s.bytes_per_s);
        }
        if new_round && !self.filled && !s.app_limited {
            let bw = self.max_bw();
            if bw >= self.full_bw + self.full_bw / 4 {
                self.full_bw = bw;
                self.full_bw_rounds = 0;
            } else {
                self.full_bw_rounds += 1;
                self.filled = self.full_bw_rounds >= 3;
            }
        }
    }
}

/// What an ACK or a timeout did, for the connection to act on.
pub trait Events {
    fn acked(&mut self, p: &SentPacket);
    fn lost(&mut self, p: &SentPacket);
}

pub struct Recovery<C> {
    /// Packets from `sent.front().pn` on, one per number, in order.
    sent: VecDeque<SentPacket>,
    next_pn: u64,
    pub largest_acked: Option<u64>,
    pub latest_rtt: u64,
    pub smoothed_rtt: u64,
    pub rttvar: u64,
    pub min_rtt: u64,
    has_rtt: bool,
    loss_time: Option<u64>,
    pub pto_count: u32,
    last_ack_eliciting: Option<u64>,
    ack_eliciting_in_flight: u64,
    pub bytes_in_flight: u64,
    /// The peer's max_ack_delay, µs.
    pub max_ack_delay: u64,
    pub cc: C,
    pub lost_packets: u64,
    delivered: u64,
    delivered_time: u64,
    first_sent_time: u64,
}

impl<C: Controller> Recovery<C> {
    pub fn new(cc: C, max_ack_delay: u64) -> Self {
        Recovery {
            sent: VecDeque::with_capacity(16 * 1024),
            next_pn: 0,
            largest_acked: None,
            latest_rtt: 0,
            smoothed_rtt: INITIAL_RTT_US,
            rttvar: INITIAL_RTT_US / 2,
            min_rtt: 0,
            has_rtt: false,
            loss_time: None,
            pto_count: 0,
            last_ack_eliciting: None,
            ack_eliciting_in_flight: 0,
            bytes_in_flight: 0,
            max_ack_delay,
            cc,
            lost_packets: 0,
            delivered: 0,
            delivered_time: 0,
            first_sent_time: 0,
        }
    }

    pub fn next_pn(&self) -> u64 {
        self.next_pn
    }

    /// Bytes the window has room for.
    pub fn room(&self) -> u64 {
        self.cc.window().saturating_sub(self.bytes_in_flight)
    }

    pub fn on_sent(&mut self, mut p: SentPacket) {
        debug_assert_eq!(p.pn, self.next_pn);
        if self.bytes_in_flight == 0 {
            // Nothing in flight: a sample's send interval starts now.
            self.first_sent_time = p.time;
            self.delivered_time = p.time;
        }
        p.delivered = self.delivered;
        p.delivered_time = self.delivered_time;
        p.first_sent_time = self.first_sent_time;
        self.next_pn += 1;
        self.bytes_in_flight += p.size as u64;
        if p.ack_eliciting {
            self.last_ack_eliciting = Some(p.time);
            self.ack_eliciting_in_flight += 1;
        }
        self.sent.push_back(p);
    }

    fn index(&self, pn: u64) -> Option<usize> {
        let front = self.sent.front()?.pn;
        (pn >= front && pn < self.next_pn).then(|| (pn - front) as usize)
    }

    /// Processes an ACK frame (§A.7). `ack_delay` is already scaled to µs.
    pub fn on_ack(&mut self, now: u64, ack: &AckRanges, ack_delay: u64, ev: &mut impl Events) -> Result<(), Malformed> {
        if ack.largest >= self.next_pn {
            return Err(Malformed);
        }
        self.largest_acked = Some(self.largest_acked.map_or(ack.largest, |l| l.max(ack.largest)));
        let mut newly_largest: Option<(u64, u64, bool)> = None; // pn, time, ack-eliciting
        let mut sample_from: Option<SentPacket> = None;
        let mut any_eliciting = false;
        for range in ack.iter() {
            let (lo, hi) = range?;
            let Some(front) = self.sent.front().map(|p| p.pn) else {
                break;
            };
            let lo = lo.max(front);
            if hi < lo {
                continue;
            }
            for pn in lo..=hi {
                let i = (pn - front) as usize;
                let p = &mut self.sent[i];
                if p.state != State::InFlight {
                    continue;
                }
                p.state = State::Acked;
                let p = *p;
                self.bytes_in_flight -= p.size as u64;
                if p.ack_eliciting {
                    self.ack_eliciting_in_flight -= 1;
                    any_eliciting = true;
                }
                if newly_largest.is_none_or(|(l, _, _)| pn > l) {
                    newly_largest = Some((pn, p.time, p.ack_eliciting));
                }
                if p.size > 0 {
                    self.delivered += p.size as u64;
                    self.delivered_time = now;
                    if sample_from.is_none_or(|q| p.time >= q.time) {
                        sample_from = Some(p);
                    }
                }
                self.cc.on_acked(now, &p);
                ev.acked(&p);
            }
        }
        if let Some((pn, time, eliciting)) = newly_largest
            && pn == ack.largest
            && eliciting
        {
            self.update_rtt(now.saturating_sub(time), ack_delay);
        }
        if let Some(p) = sample_from {
            self.first_sent_time = p.time;
            let send_elapsed = p.time.saturating_sub(p.first_sent_time);
            let ack_elapsed = self.delivered_time.saturating_sub(p.delivered_time);
            let interval = send_elapsed.max(ack_elapsed);
            if interval > 0 && self.has_rtt {
                let s = RateSample {
                    bytes_per_s: (self.delivered - p.delivered) * 1_000_000 / interval,
                    min_rtt_us: self.min_rtt,
                    app_limited: !p.cwnd_limited,
                    delivered: self.delivered,
                    prior_delivered: p.delivered,
                };
                self.cc.on_rate_sample(now, &s);
            }
        }
        if newly_largest.is_some() {
            self.detect_lost(now, ev);
            if any_eliciting {
                self.pto_count = 0;
            }
        }
        self.trim();
        Ok(())
    }

    fn update_rtt(&mut self, latest: u64, ack_delay: u64) {
        self.latest_rtt = latest;
        if !self.has_rtt {
            self.has_rtt = true;
            self.min_rtt = latest;
            self.smoothed_rtt = latest;
            self.rttvar = latest / 2;
            return;
        }
        self.min_rtt = self.min_rtt.min(latest);
        let delay = ack_delay.min(self.max_ack_delay);
        let adjusted = if latest >= self.min_rtt + delay {
            latest - delay
        } else {
            latest
        };
        self.rttvar = (3 * self.rttvar + self.smoothed_rtt.abs_diff(adjusted)) / 4;
        self.smoothed_rtt = (7 * self.smoothed_rtt + adjusted) / 8;
    }

    fn detect_lost(&mut self, now: u64, ev: &mut impl Events) {
        self.loss_time = None;
        let Some(largest) = self.largest_acked else { return };
        let delay = (9 * self.latest_rtt.max(self.smoothed_rtt) / 8).max(GRANULARITY_US);
        let lost_before = now.saturating_sub(delay);
        let mut lost_largest_time: Option<u64> = None;
        let Some(end) = self.index(largest) else { return };
        for i in 0..=end {
            let p = &mut self.sent[i];
            if p.state != State::InFlight {
                continue;
            }
            if p.time <= lost_before || largest >= p.pn + PACKET_THRESHOLD {
                p.state = State::Lost;
                let p = *p;
                self.bytes_in_flight -= p.size as u64;
                if p.ack_eliciting {
                    self.ack_eliciting_in_flight -= 1;
                }
                self.lost_packets += 1;
                if p.size > 0 {
                    // Only in-flight packets make a loss event (§B.8); a lost ACK-only packet doesn't.
                    lost_largest_time = Some(p.time);
                }
                ev.lost(&p);
            } else {
                let t = p.time + delay;
                self.loss_time = Some(self.loss_time.map_or(t, |l| l.min(t)));
            }
        }
        if let Some(t) = lost_largest_time {
            self.cc.on_congestion(now, t);
        }
    }

    /// Drops resolved packets off the front.
    fn trim(&mut self) {
        while self.sent.front().is_some_and(|p| p.state != State::InFlight) {
            self.sent.pop_front();
        }
    }

    pub fn pto_period(&self) -> u64 {
        self.smoothed_rtt + (4 * self.rttvar).max(GRANULARITY_US) + self.max_ack_delay
    }

    /// When the loss-detection timer fires, if it's armed (§6.2, §A.8).
    pub fn timeout(&self) -> Option<u64> {
        if let Some(t) = self.loss_time {
            return Some(t);
        }
        if self.ack_eliciting_in_flight == 0 {
            return None;
        }
        let last = self.last_ack_eliciting?;
        Some(last + (self.pto_period() << self.pto_count.min(16)))
    }

    /// Fires the timer. Returns true for a PTO: the caller sends one or two ack-eliciting probes.
    pub fn on_timeout(&mut self, now: u64, ev: &mut impl Events) -> bool {
        if self.loss_time.is_some() {
            self.detect_lost(now, ev);
            self.trim();
            return false;
        }
        self.pto_count += 1;
        true
    }

    /// The oldest unacknowledged packet still in flight, for a PTO probe to resend.
    pub fn oldest_in_flight(&self) -> Option<&SentPacket> {
        self.sent.iter().find(|p| p.state == State::InFlight && p.n_chunks > 0)
    }
}
