//! Loss detection and congestion control (RFC 9002), across all three QUIC v1 packet number
//! spaces (Initial, Handshake, Application Data). Times are microseconds on the caller's clock.
//!
//! Left out: persistent congestion (§7.6), ECN, and pacing by the stack (the application paces
//! its datagrams, as Glass Act's Host does, DESIGN §4.9).

use crate::frame::{AckRanges, Malformed};
use std::collections::VecDeque;

pub const GRANULARITY_US: u64 = 1000;
pub const INITIAL_RTT_US: u64 = 333_000;
pub const PACKET_THRESHOLD: u64 = 3;

/// Up to this many stream/crypto pieces ride in one packet.
pub const MAX_CHUNKS: usize = 4;

/// Sentinel stream ID in `Chunk` for a space's CRYPTO stream.
pub const STREAM_CRYPTO: u64 = u64::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Initial = 0,
    Handshake = 1,
    App = 2,
}

impl Space {
    pub const ALL: [Space; 3] = [Space::Initial, Space::Handshake, Space::App];
}

/// A piece of STREAM or CRYPTO data a packet carried, to resend if the packet is lost.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Chunk {
    pub stream: u64,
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
    pub has_handshake_done: bool,
    pub max_data_sent: u64,
    pub max_streams_bidi_sent: u64,
    pub max_stream_data_sent: Option<(u64, u64)>,
    pub reset_stream_id: Option<u64>,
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
            has_handshake_done: false,
            max_data_sent: 0,
            max_streams_bidi_sent: 0,
            max_stream_data_sent: None,
            reset_stream_id: None,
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
    /// This ACK's round trip, unsmoothed.
    pub rtt_us: u64,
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
    fn on_path_migration(&mut self) {}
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
/// pacing or probing cycles (README gate 2, kept after gate 3):
/// - the window grows on ACKs only while it's below `gain` × bandwidth × min RTT, so it tracks the
///   estimate instead of growing without bound;
/// - the gain is 2.89 in startup, then 2 once the rate stopped growing 25 % a round for 3
///   window-limited rounds;
/// - the bandwidth is the largest sample over the last 10 window-limited rounds: rounds where the
///   application, not the window, limited the rate don't age it, so an idle spell keeps it;
/// - loss doesn't shrink the window (BBRv1 also ignores random loss).
///
/// A window of 2 × bandwidth × min RTT can't hold the rate once the round trip stays past twice its
/// minimum: the window limits the rate, the rate sets the next window, and the two shrink together to
/// four packets. So the round trip the window allows for can be raised above the minimum:
/// - once `patience` more window-limited rounds averaged past twice what's allowed than didn't, the
///   usual round trip is allowed instead, if the rate has fallen too, and kept only if the rate rises
///   with it. If it doesn't, the link is the limit and the round trip was the window's own queue;
/// - it follows the usual round trip down, and when a queue may be hiding a shorter path, the window
///   drains to four packets to look (`RECHECK_US`).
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
    /// This round's round trips: their sum and count.
    round_rtt: (u64, u64),
    /// The usual round trip: an average over about eight rounds.
    usual_rtt: u64,
    /// Window-limited rounds that averaged past twice the allowed round trip, less those that didn't,
    /// and how many it takes to raise it: doubles each time that didn't help.
    long_rounds: u32,
    patience: u32,
    /// The usual round trip when a raise last didn't help. Well past it, `patience` starts over.
    failed_rtt: u64,
    /// The highest bandwidth since a raise last didn't help: that showed what the link carries.
    peak_bw: u64,
    raised: Option<Raised>,
}

/// How long a raised round trip stands without a round near it.
const RECHECK_US: u64 = 10_000_000;
/// Long rounds before the allowed round trip is raised, at first and at most. After a drop in the
/// link's rate, the bandwidth's 10 rounds keep the window too large and the rounds long that long.
const PATIENCE: (u32, u32) = (16, 128);
/// Window-limited rounds a raise has to show a higher rate.
const TRIAL_ROUNDS: u32 = 4;

/// A raise that hasn't shown a higher rate yet.
#[derive(Clone, Copy)]
struct Trial {
    /// The round trip allowed, and the rate, before it.
    rtt: u64,
    rate: u64,
    /// Window-limited rounds so far.
    rounds: u32,
}

/// A round trip allowed above the path's minimum.
#[derive(Clone, Copy)]
struct Raised {
    rtt: u64,
    /// Until the rate has risen by a quarter.
    trial: Option<Trial>,
    /// When a round that the window didn't limit last averaged near `rtt`.
    confirmed: u64,
    /// Rounds spent at four packets: one drains the path, the next measures it.
    draining: Option<u32>,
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
            round_rtt: (0, 0),
            usual_rtt: 0,
            long_rounds: 0,
            patience: PATIENCE.0,
            failed_rtt: 0,
            peak_bw: 0,
            raised: None,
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
        (self.max_bw() * self.allowed_rtt() / 1_000_000 * num / den).max(4 * self.mds)
    }

    /// The round trip the window allows for.
    fn allowed_rtt(&self) -> u64 {
        self.raised.map_or(self.min_rtt, |r| r.rtt)
    }

    fn draining(&self) -> bool {
        self.raised.is_some_and(|r| r.draining.is_some())
    }

    /// A round ended with `s`: raises, keeps or lowers the round trip the window allows for.
    fn end_round(&mut self, now: u64, s: &RateSample) {
        let round = self.round_rtt.0 / self.round_rtt.1.max(1);
        self.round_rtt = (0, 0);
        self.usual_rtt = if self.usual_rtt == 0 {
            round
        } else {
            (7 * self.usual_rtt + round) / 8
        };
        let bw = self.max_bw();
        self.peak_bw = self.peak_bw.max(bw);
        if let Some(mut r) = self.raised {
            match r.draining {
                Some(0) => r.draining = Some(1),
                Some(_) => {
                    r.rtt = r.rtt.min(round);
                    (r.draining, r.confirmed, self.usual_rtt) = (None, now, round);
                }
                None => {
                    // Jitter moves the average too: only a clear drop is a shorter path.
                    if self.usual_rtt < r.rtt - r.rtt / 4 {
                        r.rtt = self.usual_rtt;
                    }
                    // A full window's own queue can look like the longer path.
                    if s.app_limited && round <= r.rtt + r.rtt / 4 {
                        r.confirmed = now;
                    }
                    if let Some(t) = &mut r.trial {
                        t.rounds += !s.app_limited as u32;
                        if bw >= t.rate + t.rate / 4 {
                            r.trial = None;
                            self.patience = PATIENCE.0;
                        } else if t.rounds >= TRIAL_ROUNDS {
                            r.rtt = r.rtt.min(t.rtt);
                            r.trial = None;
                            self.patience = (self.patience * 2).min(PATIENCE.1);
                            (self.failed_rtt, self.peak_bw) = (self.usual_rtt, bw);
                        }
                    }
                    if r.trial.is_none() && now.saturating_sub(r.confirmed) >= RECHECK_US {
                        r.draining = Some(0);
                    }
                }
            }
            // Twice the minimum covers a round trip this close to it.
            self.raised = (r.rtt > self.min_rtt + self.min_rtt / 4).then_some(r);
            self.cwnd = self.cwnd.min(self.target());
            if r.trial.is_some() || r.draining.is_some() {
                self.long_rounds = 0;
                return;
            }
        }
        if !self.filled || s.app_limited {
            return;
        }
        if round <= 2 * self.allowed_rtt() {
            // Not back to none: jitter around the limit has short rounds too.
            self.long_rounds = self.long_rounds.saturating_sub(1);
            return;
        }
        self.long_rounds += 1;
        if self.usual_rtt > self.failed_rtt + self.failed_rtt / 2 {
            self.patience = PATIENCE.0;
        }
        // On a link that's simply full, the rate hasn't fallen. At four packets it may never have risen.
        let fell = bw < self.peak_bw - self.peak_bw / 4 || self.cwnd <= 4 * self.mds;
        if self.long_rounds >= self.patience && fell {
            self.long_rounds = 0;
            self.raised = Some(Raised {
                rtt: self.usual_rtt,
                trial: Some(Trial {
                    rtt: self.allowed_rtt(),
                    rate: bw,
                    rounds: 0,
                }),
                confirmed: now,
                draining: None,
            });
        }
    }
}

impl Controller for DeliveryRate {
    fn window(&self) -> u64 {
        if self.draining() { 4 * self.mds } else { self.cwnd }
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
            "filled {} max_bw {} B/s min_rtt {} µs allowed {} µs target {}",
            self.filled,
            self.max_bw(),
            self.min_rtt,
            self.allowed_rtt(),
            self.target()
        )
    }

    fn on_rate_sample(&mut self, now: u64, s: &RateSample) {
        self.min_rtt = if self.min_rtt == 0 {
            s.min_rtt_us
        } else {
            self.min_rtt.min(s.min_rtt_us)
        };
        self.round_rtt.0 += s.rtt_us;
        self.round_rtt.1 += 1;
        let new_round = s.prior_delivered >= self.next_round_delivered;
        let drained = self.draining();
        if new_round {
            self.end_round(now, s);
            self.next_round_delivered = s.delivered;
        }
        if drained {
            // Four packets a round say nothing about the link's rate.
            return;
        }
        if new_round && !s.app_limited {
            self.bw_round += 1;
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

    fn on_path_migration(&mut self) {
        self.min_rtt = 0;
        self.raised = None;
        (self.round_rtt, self.usual_rtt) = ((0, 0), 0);
        (self.long_rounds, self.patience) = (0, PATIENCE.0);
        (self.failed_rtt, self.peak_bw) = (0, 0);
    }
}

/// What an ACK or a timeout did, for the connection to act on.
pub trait Events {
    fn acked(&mut self, space: Space, p: &SentPacket);
    fn lost(&mut self, space: Space, p: &SentPacket);
}

struct SpaceRecovery {
    /// Packets from `sent.front().pn` on, one per number, in order.
    sent: VecDeque<SentPacket>,
    next_pn: u64,
    largest_acked: Option<u64>,
    loss_time: Option<u64>,
    last_ack_eliciting: Option<u64>,
    ack_eliciting_in_flight: u64,
    bytes_in_flight: u64,
    discarded: bool,
}

impl SpaceRecovery {
    fn new(cap: usize) -> Self {
        SpaceRecovery {
            sent: VecDeque::with_capacity(cap),
            next_pn: 0,
            largest_acked: None,
            loss_time: None,
            last_ack_eliciting: None,
            ack_eliciting_in_flight: 0,
            bytes_in_flight: 0,
            discarded: false,
        }
    }

    fn index(&self, pn: u64) -> Option<usize> {
        let front = self.sent.front()?.pn;
        (pn >= front && pn < self.next_pn).then(|| (pn - front) as usize)
    }

    fn trim(&mut self) {
        while self.sent.front().is_some_and(|p| p.state != State::InFlight) {
            self.sent.pop_front();
        }
    }
}

pub struct Recovery<C> {
    spaces: [SpaceRecovery; 3],
    pub latest_rtt: u64,
    pub smoothed_rtt: u64,
    pub rttvar: u64,
    pub min_rtt: u64,
    has_rtt: bool,
    pub pto_count: u32,
    pub bytes_in_flight: u64,
    /// The peer's max_ack_delay, µs.
    pub max_ack_delay: u64,
    pub handshake_confirmed: bool,
    pub cc: C,
    pub lost_packets: u64,
    delivered: u64,
    delivered_time: u64,
    first_sent_time: u64,
}

impl<C: Controller> Recovery<C> {
    pub fn new(cc: C, max_ack_delay: u64) -> Self {
        Recovery {
            spaces: [
                SpaceRecovery::new(16),
                SpaceRecovery::new(16),
                SpaceRecovery::new(16 * 1024),
            ],
            latest_rtt: 0,
            smoothed_rtt: INITIAL_RTT_US,
            rttvar: INITIAL_RTT_US / 2,
            min_rtt: 0,
            has_rtt: false,
            pto_count: 0,
            bytes_in_flight: 0,
            max_ack_delay,
            handshake_confirmed: false,
            cc,
            lost_packets: 0,
            delivered: 0,
            delivered_time: 0,
            first_sent_time: 0,
        }
    }

    pub fn next_pn(&self, space: Space) -> u64 {
        self.spaces[space as usize].next_pn
    }

    pub fn largest_acked(&self, space: Space) -> Option<u64> {
        self.spaces[space as usize].largest_acked
    }

    pub fn is_discarded(&self, space: Space) -> bool {
        self.spaces[space as usize].discarded
    }

    /// Bytes the window has room for.
    pub fn room(&self) -> u64 {
        self.cc.window().saturating_sub(self.bytes_in_flight)
    }

    /// Resets RTT tracking when migrating to a new network path so the next ACK re-seeds
    /// `smoothed_rtt` and `min_rtt` without stale high-RTT tunnel lag or stale low-RTT floors.
    pub fn note_path_migration(&mut self) {
        self.has_rtt = false;
        self.min_rtt = 0;
        self.pto_count = 0;
        self.cc.on_path_migration();
    }

    pub fn on_sent(&mut self, space: Space, mut p: SentPacket) {
        let sp = &mut self.spaces[space as usize];
        debug_assert!(!sp.discarded);
        debug_assert_eq!(p.pn, sp.next_pn);
        if self.bytes_in_flight == 0 {
            self.first_sent_time = p.time;
            self.delivered_time = p.time;
        }
        p.delivered = self.delivered;
        p.delivered_time = self.delivered_time;
        p.first_sent_time = self.first_sent_time;
        sp.next_pn += 1;
        sp.bytes_in_flight += p.size as u64;
        self.bytes_in_flight += p.size as u64;
        if p.ack_eliciting {
            sp.last_ack_eliciting = Some(p.time);
            sp.ack_eliciting_in_flight += 1;
        }
        sp.sent.push_back(p);
    }

    /// Discards a packet number space once its keys are discarded (RFC 9002 §A.11).
    pub fn discard_space(&mut self, space: Space) {
        let sp = &mut self.spaces[space as usize];
        if sp.discarded {
            return;
        }
        self.bytes_in_flight = self.bytes_in_flight.saturating_sub(sp.bytes_in_flight);
        sp.bytes_in_flight = 0;
        sp.ack_eliciting_in_flight = 0;
        sp.sent.clear();
        sp.loss_time = None;
        sp.last_ack_eliciting = None;
        sp.discarded = true;
        self.pto_count = 0;
    }

    /// Processes an ACK frame in `space` (RFC 9002 §A.7). `ack_delay` is already scaled to µs.
    pub fn on_ack(
        &mut self,
        space: Space,
        now: u64,
        ack: &AckRanges,
        ack_delay: u64,
        ev: &mut impl Events,
    ) -> Result<(), Malformed> {
        let sidx = space as usize;
        if self.spaces[sidx].discarded {
            return Ok(());
        }
        if ack.largest >= self.spaces[sidx].next_pn {
            return Err(Malformed);
        }
        let sp = &mut self.spaces[sidx];
        sp.largest_acked = Some(sp.largest_acked.map_or(ack.largest, |l| l.max(ack.largest)));
        let mut newly_largest: Option<(u64, u64, bool)> = None;
        let mut sample_from: Option<SentPacket> = None;
        let mut any_eliciting = false;
        for range in ack.iter() {
            let (lo, hi) = range?;
            let Some(front) = sp.sent.front().map(|p| p.pn) else {
                break;
            };
            let lo = lo.max(front);
            if hi < lo {
                continue;
            }
            for pn in lo..=hi {
                let i = (pn - front) as usize;
                let p = &mut sp.sent[i];
                if p.state != State::InFlight {
                    continue;
                }
                p.state = State::Acked;
                let p = *p;
                sp.bytes_in_flight -= p.size as u64;
                self.bytes_in_flight -= p.size as u64;
                if p.ack_eliciting {
                    sp.ack_eliciting_in_flight -= 1;
                    any_eliciting = true;
                }
                if newly_largest.is_none_or(|(l, _, _)| pn > l) {
                    newly_largest = Some((pn, p.time, p.ack_eliciting));
                }
                if p.size > 0 {
                    self.delivered += p.size as u64;
                    self.delivered_time = now;
                    if space == Space::App && sample_from.is_none_or(|q| p.time >= q.time) {
                        sample_from = Some(p);
                    }
                }
                self.cc.on_acked(now, &p);
                ev.acked(space, &p);
            }
        }
        if let Some((pn, time, eliciting)) = newly_largest
            && pn == ack.largest
            && (eliciting || any_eliciting)
        {
            // RFC 9002 §5.3: ack_delay only applies to 1-RTT after handshake confirmation.
            let effective_delay = if space == Space::App && self.handshake_confirmed {
                ack_delay
            } else {
                0
            };
            self.update_rtt(now.saturating_sub(time), effective_delay);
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
                    rtt_us: self.latest_rtt,
                    app_limited: !p.cwnd_limited,
                    delivered: self.delivered,
                    prior_delivered: p.delivered,
                };
                self.cc.on_rate_sample(now, &s);
            }
        }
        if newly_largest.is_some() {
            self.detect_lost(space, now, ev);
            if any_eliciting {
                self.pto_count = 0;
            }
        }
        self.spaces[sidx].trim();
        Ok(())
    }

    fn update_rtt(&mut self, latest: u64, ack_delay: u64) {
        // Clamp to 1 µs: sub-microsecond loopback round trips or coarse VM clock
        // ticks can yield `now == sent_time` (0 µs), which would permanently pin
        // `min_rtt = 0` (treated as "unset" by `gq_rtt` and collapsing `DeliveryRate::target`).
        let latest = latest.max(1);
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

    fn detect_lost(&mut self, space: Space, now: u64, ev: &mut impl Events) {
        let sp = &mut self.spaces[space as usize];
        sp.loss_time = None;
        let Some(largest) = sp.largest_acked else { return };
        let delay = (9 * self.latest_rtt.max(self.smoothed_rtt) / 8).max(GRANULARITY_US);
        let lost_before = now.saturating_sub(delay);
        let mut lost_largest_time: Option<u64> = None;
        let Some(end) = sp.index(largest) else { return };
        for i in 0..=end {
            let p = &mut sp.sent[i];
            if p.state != State::InFlight {
                continue;
            }
            if p.time <= lost_before || largest >= p.pn + PACKET_THRESHOLD {
                p.state = State::Lost;
                let p = *p;
                sp.bytes_in_flight -= p.size as u64;
                self.bytes_in_flight -= p.size as u64;
                if p.ack_eliciting {
                    sp.ack_eliciting_in_flight -= 1;
                }
                self.lost_packets += 1;
                if p.size > 0 {
                    // Only in-flight packets make a loss event (§B.8); a lost ACK-only packet doesn't.
                    lost_largest_time = Some(p.time);
                }
                ev.lost(space, &p);
            } else {
                let t = p.time + delay;
                sp.loss_time = Some(sp.loss_time.map_or(t, |l| l.min(t)));
            }
        }
        if let Some(t) = lost_largest_time {
            self.cc.on_congestion(now, t);
        }
    }

    pub fn pto_period(&self) -> u64 {
        self.smoothed_rtt + (4 * self.rttvar).max(GRANULARITY_US) + self.max_ack_delay
    }

    fn earliest_loss_time(&self) -> Option<(u64, Space)> {
        let mut best: Option<(u64, Space)> = None;
        for space in Space::ALL {
            let sp = &self.spaces[space as usize];
            if sp.discarded {
                continue;
            }
            if let Some(t) = sp.loss_time
                && best.is_none_or(|(bt, _)| t < bt)
            {
                best = Some((t, space));
            }
        }
        best
    }

    fn pto_time_and_space(&self, is_client: bool, has_handshake_keys: bool) -> Option<(u64, Space)> {
        let base = self.smoothed_rtt + (4 * self.rttvar).max(GRANULARITY_US);
        let shift = self.pto_count.min(16);
        let total_eliciting: u64 = self
            .spaces
            .iter()
            .filter(|s| !s.discarded)
            .map(|s| s.ack_eliciting_in_flight)
            .sum();
        if total_eliciting == 0 {
            // RFC 9002 §6.2.2.1: client with unconfirmed handshake arms PTO even with nothing in
            // flight so it can unblock an amplification-limited server.
            if is_client && !self.handshake_confirmed {
                let s = if has_handshake_keys && !self.spaces[Space::Handshake as usize].discarded {
                    Space::Handshake
                } else if !self.spaces[Space::Initial as usize].discarded {
                    Space::Initial
                } else {
                    return None;
                };
                if let Some(last) = self.spaces[s as usize].last_ack_eliciting {
                    return Some((last + (base << shift), s));
                }
            }
            return None;
        }
        let mut best: Option<(u64, Space)> = None;
        for space in Space::ALL {
            let sp = &self.spaces[space as usize];
            if sp.discarded || sp.ack_eliciting_in_flight == 0 {
                continue;
            }
            // RFC 9002 §6.2.1: never arm PTO for App space until handshake is confirmed.
            if space == Space::App && !self.handshake_confirmed {
                continue;
            }
            let Some(last) = sp.last_ack_eliciting else {
                continue;
            };
            let dur = base + if space == Space::App { self.max_ack_delay } else { 0 };
            let t = last + (dur << shift);
            if best.is_none_or(|(bt, _)| t < bt) {
                best = Some((t, space));
            }
        }
        best
    }

    /// When the loss-detection timer fires, if armed (RFC 9002 §6.2, §A.8).
    pub fn timeout(&self, is_client: bool, has_handshake_keys: bool) -> Option<u64> {
        if let Some((t, _)) = self.earliest_loss_time() {
            return Some(t);
        }
        self.pto_time_and_space(is_client, has_handshake_keys).map(|(t, _)| t)
    }

    /// Fires the timer. Returns `Some(space)` for a PTO: caller sends 1–2 probes in `space`.
    pub fn on_timeout(
        &mut self,
        now: u64,
        is_client: bool,
        has_handshake_keys: bool,
        ev: &mut impl Events,
    ) -> Option<Space> {
        if let Some((t, space)) = self.earliest_loss_time() {
            if t <= now {
                self.detect_lost(space, now, ev);
                self.spaces[space as usize].trim();
            }
            return None;
        }
        if let Some((t, space)) = self.pto_time_and_space(is_client, has_handshake_keys)
            && t <= now
        {
            self.pto_count += 1;
            return Some(space);
        }
        None
    }

    /// The oldest unacknowledged packet still in flight in `space` carrying re-sendable state, for a PTO probe.
    pub fn oldest_in_flight(&self, space: Space) -> Option<&SentPacket> {
        self.spaces[space as usize].sent.iter().find(|p| {
            p.state == State::InFlight
                && (p.n_chunks > 0
                    || p.has_handshake_done
                    || p.max_data_sent > 0
                    || p.max_streams_bidi_sent > 0
                    || p.max_stream_data_sent.is_some()
                    || p.reset_stream_id.is_some())
        })
    }

    pub fn has_rtt(&self) -> bool {
        self.has_rtt
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_us_rtt_sample_never_collapses_min_rtt_to_zero() {
        let mut rec = Recovery::new(DeliveryRate::new(1200), 25_000);
        rec.update_rtt(0, 0);
        assert!(rec.has_rtt());
        assert_eq!(rec.min_rtt, 1);
        assert_eq!(rec.smoothed_rtt, 1);

        let mut rec2 = Recovery::new(DeliveryRate::new(1200), 25_000);
        rec2.update_rtt(2_000, 0);
        assert_eq!(rec2.min_rtt, 2_000);
        rec2.update_rtt(0, 0);
        assert!(rec2.has_rtt());
        assert_eq!(rec2.min_rtt, 1);
        assert!(rec2.smoothed_rtt >= 1);
    }
}
