//! A seeded, virtual-time link between a Host and a Viewer connection, running the #10 harness's
//! `dg` round: datagrams Host → Viewer from a 50 MB/s token bucket (256 KiB burst, refilled each
//! millisecond, as `pairPaced` does), and a control ping every 5 ms that the Viewer echoes.
//!
//! The link is the relay's: a fixed one-way delay and independent random loss each way, no rate
//! limit, unless `bottleneck` gives one (a FIFO with a byte budget that drops when full).

use crate::conn::{Connection, Keys, Stats, VIDEO};
use crate::crypto::aes::NoHardware;
use crate::crypto::hkdf;
use crate::protect::PacketKey;
use crate::recovery::{Controller, DeliveryRate, NewReno};
use std::collections::VecDeque;

#[derive(Clone, Copy)]
pub struct Config {
    pub seed: u64,
    pub loss: f64,
    pub delay_us: u64,
    pub rate_bytes_s: u64,
    pub count: usize,
    pub datagram: usize,
    pub max_packet: usize,
    pub dg_max_wait_us: u64,
    /// (bytes per second, queue bytes)
    pub bottleneck: Option<(u64, u64)>,
    pub cc: Cc,
    /// Run the round twice and report the second, from a warm window.
    pub warm: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cc {
    NewReno,
    DeliveryRate,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            seed: 1,
            loss: 0.0,
            delay_us: 10_000,
            rate_bytes_s: 50_000_000,
            count: 12_000,
            datagram: 1150,
            max_packet: 1452,
            dg_max_wait_us: 0,
            bottleneck: None,
            cc: Cc::NewReno,
            warm: false,
        }
    }
}

#[derive(Debug, Default)]
pub struct Report {
    pub pings_sent: usize,
    pub rtts_us: Vec<u64>,
    /// Datagrams the Viewer got within the deadline: the send time plus 500 ms after the first.
    pub on_time: usize,
    pub received: usize,
    pub host: Stats,
    /// The Host's counters for the last round alone.
    pub host_round: Stats,
    pub viewer: Stats,
    pub final_cwnd: u64,
    pub cc_state: String,
    pub srtt_us: u64,
}

impl Report {
    pub fn rtt_percentile(&self, f: f64) -> Option<u64> {
        let mut s = self.rtts_us.clone();
        s.sort_unstable();
        (!s.is_empty()).then(|| s[((s.len() as f64 * f) as usize).min(s.len() - 1)])
    }
}

/// Fixed per-direction test keys from a label: the spike has no handshake. Distinct keys each
/// way, so the two ends never reuse a nonce.
pub fn test_keys(label: &[u8]) -> Result<(Keys, Keys), NoHardware> {
    let mut h2v = [0u8; 32];
    let mut v2h = [0u8; 32];
    let base = hkdf::extract(b"glassact-quic spike", label);
    hkdf::expand_label(&base, b"host to viewer", &[], &mut h2v);
    hkdf::expand_label(&base, b"viewer to host", &[], &mut v2h);
    let (hcid, vcid) = (*b"glassvwr", *b"glasshst");
    let host = Keys {
        tx: PacketKey::from_secret(&h2v)?,
        rx: PacketKey::from_secret(&v2h)?,
        tx_cid: hcid,
        rx_cid: vcid,
    };
    let viewer = Keys {
        tx: PacketKey::from_secret(&v2h)?,
        rx: PacketKey::from_secret(&h2v)?,
        tx_cid: vcid,
        rx_cid: hcid,
    };
    Ok((host, viewer))
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
}

struct Link {
    q: VecDeque<(u64, usize, [u8; 1500])>,
    rng: Rng,
    threshold: u64,
    delay: u64,
    bottleneck: Option<(u64, u64)>,
    /// When the bottleneck finishes sending what's queued.
    busy_until: u64,
    dropped: u64,
}

impl Link {
    fn send(&mut self, now: u64, pkt: &[u8]) {
        if self.rng.next() < self.threshold {
            self.dropped += 1;
            return;
        }
        let mut at = now + self.delay;
        if let Some((rate, buf)) = self.bottleneck {
            let start = self.busy_until.max(now);
            let backlog = (start - now) * rate / 1_000_000;
            if backlog + pkt.len() as u64 > buf {
                self.dropped += 1;
                return;
            }
            self.busy_until = start + pkt.len() as u64 * 1_000_000 / rate;
            at = self.busy_until + self.delay;
        }
        let mut b = [0u8; 1500];
        b[..pkt.len()].copy_from_slice(pkt);
        self.q.push_back((at, pkt.len(), b));
    }

    fn next_at(&self) -> Option<u64> {
        self.q.front().map(|p| p.0)
    }
}

fn line_number(line: &[u8], prefix: u8) -> Option<u64> {
    (line.first() == Some(&prefix)).then(|| std::str::from_utf8(&line[1..]).ok()?.parse().ok())?
}

pub fn run(cfg: &Config) -> Report {
    let mds = cfg.max_packet as u64;
    match cfg.cc {
        Cc::NewReno => run_with(cfg, || NewReno::new(mds)),
        Cc::DeliveryRate => run_with(cfg, || DeliveryRate::new(mds)),
    }
}

fn run_with<C: Controller>(cfg: &Config, cc: impl Fn() -> C) -> Report {
    let (hk, vk) = test_keys(b"sim").expect("AES instructions");
    let mut host = Connection::with_controller(hk, cfg.max_packet, cc());
    let mut viewer = Connection::with_controller(vk, cfg.max_packet, cc());
    host.dg_max_wait_us = cfg.dg_max_wait_us;
    let threshold = (cfg.loss * u64::MAX as f64) as u64;
    let link = |seed| Link {
        q: VecDeque::new(),
        rng: Rng(seed),
        threshold,
        delay: cfg.delay_us,
        bottleneck: cfg.bottleneck,
        busy_until: 0,
        dropped: 0,
    };
    let (mut down, mut up) = (link(cfg.seed), link(cfg.seed ^ 0xdead_beef));
    let mut report = Report::default();
    let mut payload = vec![0xabu8; cfg.datagram];
    let mut buf = [0u8; 1500];
    let mut line = Vec::with_capacity(64);
    let mut now = 0u64;
    let rounds = if cfg.warm { 2 } else { 1 };
    for round in 0..rounds {
        // Only the last round counts; a warm-up round leaves the window as it ended.
        report = Report::default();
        let host_stats0 = host.stats;
        payload[0] = round as u8 + 1;
        // The token bucket: full at the round's start, refilled each millisecond, as pairPaced.
        let cap = (cfg.rate_bytes_s / 20).clamp(16 * 1024, 256 * 1024) as i64;
        let mut tokens = cap;
        let start = now;
        let (mut left, mut last_pump) = (cfg.count, now);
        let mut next_pump = now;
        let mut next_ping = now;
        let mut first_dg: Option<u64> = None;
        let send_us = (cfg.count * cfg.datagram) as u64 * 1_000_000 / cfg.rate_bytes_s;
        let end = start + send_us + 1_500_000;
        while now < end {
            // The Host's application.
            if now >= next_pump && left > 0 {
                tokens = (tokens + ((now - last_pump) * cfg.rate_bytes_s / 1_000_000) as i64).min(cap);
                last_pump = now;
                while left > 0 && tokens > 0 {
                    host.send_datagram(now, &payload);
                    left -= 1;
                    tokens -= cfg.datagram as i64;
                }
                next_pump = now + 1000;
            }
            if now >= next_ping && now < start + send_us + 800_000 {
                host.write_control(format!("P{now}\n").as_bytes());
                report.pings_sent += 1;
                next_ping = now + 5000;
            }
            // Deliveries.
            while down.next_at().is_some_and(|t| t <= now) {
                let (_, n, mut b) = down.q.pop_front().unwrap();
                viewer.recv(now, &mut b[..n]);
            }
            while up.next_at().is_some_and(|t| t <= now) {
                let (_, n, mut b) = up.q.pop_front().unwrap();
                host.recv(now, &mut b[..n]);
            }
            // The Viewer's application: count this round's datagrams, echo pings.
            while let Some(n) = viewer.recv_datagram(&mut buf) {
                if n == 0 || buf[0] != payload[0] {
                    continue;
                }
                report.received += 1;
                let first = *first_dg.get_or_insert(now);
                if now <= first + send_us + 500_000 {
                    report.on_time += 1;
                }
            }
            while let Some(i) = viewer.control_readable().iter().position(|&b| b == b'\n') {
                line.clear();
                line.extend_from_slice(&viewer.control_readable()[..i]);
                viewer.consume_control(i + 1);
                if let Some(t) = line_number(&line, b'P') {
                    viewer.write_control(format!("E{t}\n").as_bytes());
                }
            }
            while let Some(i) = host.control_readable().iter().position(|&b| b == b'\n') {
                if let Some(t) = line_number(&host.control_readable()[..i], b'E')
                    && t >= start
                {
                    report.rtts_us.push(now - t);
                }
                host.consume_control(i + 1);
            }
            // Timers, then everything each side has to send.
            for (c, l) in [(&mut host, &mut down), (&mut viewer, &mut up)] {
                if c.timeout().is_some_and(|t| t <= now) {
                    c.on_timeout(now);
                }
                while let Some(n) = c.poll_transmit(now, &mut buf) {
                    l.send(now, &buf[..n]);
                }
            }
            // The next thing to happen.
            let mut next = end;
            for t in [
                down.next_at(),
                up.next_at(),
                host.timeout(),
                viewer.timeout(),
                (left > 0).then_some(next_pump),
                (now < start + send_us + 800_000).then_some(next_ping),
            ]
            .into_iter()
            .flatten()
            {
                next = next.min(t);
            }
            now = next.max(now + 1);
        }
        report.host_round = Stats {
            datagrams_sent: host.stats.datagrams_sent - host_stats0.datagrams_sent,
            datagrams_dropped_send: host.stats.datagrams_dropped_send - host_stats0.datagrams_dropped_send,
            datagrams_lost: host.stats.datagrams_lost - host_stats0.datagrams_lost,
            ptos: host.stats.ptos - host_stats0.ptos,
            packets_sent: host.stats.packets_sent - host_stats0.packets_sent,
            ..Stats::default()
        };
    }
    report.host = host.stats;
    report.viewer = viewer.stats;
    report.final_cwnd = host.rec.cc.window();
    report.cc_state = host.rec.cc.describe();
    report.srtt_us = host.rec.smoothed_rtt;
    report
}

/// One stretch of a path whose round trip changes: from `from_us` on, each packet takes a one-way
/// delay drawn from `delay_us` (order is kept, as on Wi-Fi).
#[derive(Clone, Copy, Debug)]
pub struct Phase {
    pub from_us: u64,
    pub delay_us: (u64, u64),
}

/// A video stream Host → Viewer over a path whose round trip changes, with room to spare.
#[derive(Clone, Copy, Debug)]
pub struct VideoConfig<'a> {
    pub seed: u64,
    pub loss: f64,
    pub max_packet: usize,
    pub frame_bytes: usize,
    pub frame_us: u64,
    pub link_bytes_s: u64,
    pub end_us: u64,
    pub phases: &'a [Phase],
    /// The Host withholds a frame while this much is unsent (`VideoRateController.frameGate`).
    pub gate_bytes: u64,
}

/// When the Host's delivery watchdog (`HostEngine.checkVideoDeliveryBudget`, Rung 0) would have
/// called the stream stalled.
#[derive(Clone, Copy, Debug)]
pub struct Trip {
    pub at_us: u64,
    pub drained_bytes_s: u64,
    pub in_flight: u64,
    pub unsent: u64,
    pub srtt_us: u64,
    pub cwnd: u64,
}

/// A port of the watchdog's flight tracking (`HostEngine+Video.swift`), Rung 0 only.
#[derive(Default)]
struct Flight {
    start: Option<u64>,
    target: u64,
    after: u64,
}

impl Flight {
    fn sent(&mut self, now: u64, before: u64, n: u64) {
        match self.start {
            Some(s) if before > 0 && now - s < 50_000 => self.target += n,
            Some(_) if before > 0 => self.after += n,
            _ => (self.start, self.target, self.after) = (Some(now), before + n, 0),
        }
    }

    /// Drained bytes per second if the budget is blown now.
    fn check(&mut self, now: u64, in_flight: u64, unsent: u64, srtt: u64, min_rtt: u64) -> Option<u64> {
        let start = self.start?;
        if in_flight <= self.after {
            *self = Flight::default();
            if in_flight > 0 {
                (self.start, self.target) = (Some(now), in_flight);
            }
            return None;
        }
        let elapsed = now - start;
        let budget = (1_200_000 + 2 * min_rtt).clamp(1_500_000, 3_000_000);
        if elapsed < budget {
            return None;
        }
        let drained = in_flight.max(self.target + self.after) - in_flight;
        let left = self.target.saturating_sub(drained);
        let rate = drained * 1_000_000 / elapsed;
        let lan_quiet = unsent.saturating_sub(self.after) < 65_536 && min_rtt < 10_000 && srtt < min_rtt + 30_000;
        let nearly_done = rate > 0 && elapsed < budget * 2 && left * 1_000_000 <= rate * 650_000;
        (rate < 125_000 && left >= 16_384 && !lan_quiet && !nearly_done).then_some(rate)
    }
}

/// What happened in one second of `run_video`.
#[derive(Clone, Copy, Debug, Default)]
pub struct VideoSecond {
    pub offered: u64,
    pub delivered: u64,
    /// The most video written but not acknowledged.
    pub max_unacked: u64,
    pub min_cwnd: u64,
    pub srtt_us: u64,
}

pub fn run_video<C: Controller>(cfg: &VideoConfig, cc: impl Fn() -> C) -> (Vec<VideoSecond>, Option<Trip>, String) {
    let (hk, vk) = test_keys(b"sim video").expect("AES instructions");
    let mut host = Connection::with_controller(hk, cfg.max_packet, cc());
    let mut viewer = Connection::with_controller(vk, cfg.max_packet, cc());
    viewer.role = crate::tls::Role::Client; // the video stream is the server's to open
    let threshold = (cfg.loss * u64::MAX as f64) as u64;
    let (mut down, mut up) = (VecDeque::new(), VecDeque::new());
    let mut rng = Rng(cfg.seed);
    let mut busy_until = 0u64;
    let frame = vec![0x5au8; cfg.frame_bytes];
    let mut buf = [0u8; 1500];
    let mut seconds = vec![
        VideoSecond {
            min_cwnd: u64::MAX,
            ..Default::default()
        };
        (cfg.end_us / 1_000_000) as usize
    ];
    let (mut now, mut next_frame) = (0u64, 0u64);
    let (mut flight, mut trip) = (Flight::default(), None);
    while now < cfg.end_us {
        let sec = &mut seconds[(now / 1_000_000) as usize];
        if now >= next_frame {
            if host.stream_unsent(VIDEO) < cfg.gate_bytes {
                flight.sent(now, host.video_unacked(), frame.len() as u64);
                host.write_video(&frame);
                sec.offered += frame.len() as u64;
            }
            next_frame += cfg.frame_us;
        }
        while down.front().is_some_and(|p: &(u64, Vec<u8>)| p.0 <= now) {
            viewer.recv(now, &mut down.pop_front().unwrap().1);
        }
        while up.front().is_some_and(|p: &(u64, Vec<u8>)| p.0 <= now) {
            host.recv(now, &mut up.pop_front().unwrap().1);
        }
        let n = viewer.video_readable().len();
        viewer.consume_video(n);
        sec.delivered += n as u64;
        let phase = cfg
            .phases
            .iter()
            .rev()
            .find(|p| p.from_us <= now)
            .expect("a phase from 0");
        for down_link in [true, false] {
            let (c, q) = if down_link {
                (&mut host, &mut down)
            } else {
                (&mut viewer, &mut up)
            };
            if c.timeout().is_some_and(|t| t <= now) {
                c.on_timeout(now);
            }
            while let Some(n) = c.poll_transmit(now, &mut buf[..cfg.max_packet]) {
                if rng.next() < threshold {
                    continue;
                }
                let (lo, hi) = phase.delay_us;
                let mut at = now + lo + rng.next() % (hi - lo + 1);
                if down_link {
                    busy_until = busy_until.max(now) + n as u64 * 1_000_000 / cfg.link_bytes_s;
                    at = at.max(busy_until + lo);
                }
                at = at.max(q.back().map_or(0, |p| p.0));
                q.push_back((at, buf[..n].to_vec()));
            }
        }
        let (in_flight, unsent, srtt) = (host.video_unacked(), host.stream_unsent(VIDEO), host.rec.smoothed_rtt);
        if let Some(rate) = flight.check(now, in_flight, unsent, srtt, host.rec.min_rtt)
            && trip.is_none()
        {
            trip = Some(Trip {
                at_us: now,
                drained_bytes_s: rate,
                in_flight,
                unsent,
                srtt_us: srtt,
                cwnd: host.rec.cc.window(),
            });
        }
        sec.max_unacked = sec.max_unacked.max(host.video_unacked());
        sec.min_cwnd = sec.min_cwnd.min(host.rec.cc.window());
        sec.srtt_us = host.rec.smoothed_rtt;
        let next = [
            down.front().map(|p| p.0),
            up.front().map(|p| p.0),
            host.timeout(),
            viewer.timeout(),
        ]
        .into_iter()
        .flatten()
        .fold(next_frame, u64::min);
        now = next.max(now + 1);
    }
    (seconds, trip, host.rec.cc.describe())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(r: &Report) -> String {
        format!(
            "control median {:?} µs p95 {:?} µs ({} of {} pings); datagrams on time {}, received {}; host {:?}; cwnd {} srtt {}",
            r.rtt_percentile(0.5),
            r.rtt_percentile(0.95),
            r.rtts_us.len(),
            r.pings_sent,
            r.on_time,
            r.received,
            r.host,
            r.final_cwnd,
            r.srtt_us
        )
    }

    fn rate(c: Config) -> Config {
        Config {
            cc: Cc::DeliveryRate,
            warm: true,
            ..c
        }
    }

    #[test]
    fn no_loss_delivers_and_control_stays_near_the_round_trip() {
        for cc in [Cc::NewReno, Cc::DeliveryRate] {
            let r = run(&Config {
                cc,
                warm: true,
                ..Config::default()
            });
            eprintln!("no loss {cc:?}: {}", summary(&r));
            assert_eq!(r.rtts_us.len(), r.pings_sent);
            assert!(r.rtt_percentile(0.95).unwrap() < 30_000, "{}", summary(&r));
            assert_eq!(r.on_time, 12_000, "{}", summary(&r));
        }
    }

    /// The point of the stack: control near the round trip under a datagram flood with loss, with
    /// either controller.
    #[test]
    fn control_under_a_datagram_flood_with_loss() {
        for cc in [Cc::NewReno, Cc::DeliveryRate] {
            for loss in [0.01, 0.03] {
                for seed in 1..=3 {
                    let r = run(&Config {
                        loss,
                        seed,
                        cc,
                        warm: true,
                        ..Config::default()
                    });
                    eprintln!("{cc:?} loss {loss} seed {seed}: {}", summary(&r));
                    assert!(r.rtt_percentile(0.5).unwrap() < 30_000, "{}", summary(&r));
                    assert!(r.rtt_percentile(0.95).unwrap() < 60_000, "{}", summary(&r));
                    assert!(r.rtts_us.len() + 2 >= r.pings_sent, "{}", summary(&r));
                }
            }
        }
    }

    /// The delivery-rate controller loses only what the link drops (plus a little), warm.
    #[test]
    fn delivery_rate_keeps_datagrams_flowing_through_random_loss() {
        for (loss, rate_bytes_s, count, min) in [
            (0.01, 50_000_000, 12_000, 11_800),
            (0.03, 50_000_000, 12_000, 11_500),
            (0.01, 500_000, 1000, 980),
            (0.01, 250_000, 1000, 980),
        ] {
            for seed in 1..=2 {
                let r = run(&rate(Config {
                    loss,
                    rate_bytes_s,
                    count,
                    seed,
                    ..Config::default()
                }));
                eprintln!("rate {rate_bytes_s} loss {loss} seed {seed}: {}", summary(&r));
                assert!(r.on_time >= min, "{}", summary(&r));
            }
        }
    }

    /// NewReno reads random loss as congestion (README: Mathis's estimate), so a flood mostly
    /// drops. Pinned so a change to it is noticed.
    #[test]
    fn newreno_drops_most_of_a_flood_under_random_loss() {
        let r = run(&Config {
            loss: 0.01,
            warm: true,
            ..Config::default()
        });
        assert!(r.on_time < 1200, "{}", summary(&r));
    }

    /// A thin link: 5 MB/s with one bandwidth-delay product of buffer (100 KB at 20 ms), 50 MB/s
    /// offered. The window must settle near the path's capacity, not fill the buffer with seconds
    /// of datagrams ahead of control.
    #[test]
    fn bottleneck_keeps_control_near_the_round_trip() {
        for cc in [Cc::NewReno, Cc::DeliveryRate] {
            for loss in [0.0, 0.01] {
                let r = run(&Config {
                    cc,
                    loss,
                    warm: true,
                    bottleneck: Some((5_000_000, 100_000)),
                    ..Config::default()
                });
                eprintln!("bottleneck {cc:?} loss {loss}: {} {}", summary(&r), r.cc_state);
                // Sending control first can't skip a queue inside the link: DeliveryRate's gain of 2
                // keeps up to one BDP (20 ms) queued there (BBR's probe cycles, left out, would drain
                // it), and a lost control packet costs a round trip more. So: two round trips plus
                // the queue.
                assert!(r.rtt_percentile(0.95).unwrap() < 80_000, "{}", summary(&r));
                // While the round sends (~0.28 s), the link carries ~1,200 datagrams. NewReno gets half
                // of that with no loss and, as Mathis predicts, little with random loss.
                if cc == Cc::DeliveryRate || loss == 0.0 {
                    assert!(r.on_time > 500, "{}", summary(&r));
                }
                if cc == Cc::DeliveryRate {
                    // At most 2 × BDP plus the startup gain's slack.
                    assert!(r.final_cwnd < 300_000, "{}", summary(&r));
                }
            }
        }
    }

    /// Wi-Fi with room to spare and two short round-trip spikes, each past the probe timeout. The
    /// Host probes for video the Viewer already has; that must not leave the stream's
    /// unacknowledged count stuck, nor make the delivery watchdog call a stall.
    #[test]
    fn round_trip_spikes_do_not_look_like_stalled_video() {
        let phase = |from_ms: u64, lo_ms: u64, hi_ms: u64| Phase {
            from_us: from_ms * 1000,
            delay_us: (lo_ms * 500, hi_ms * 500),
        };
        let (mut runs, mut stuck, mut trips) = (0, 0, 0);
        for seed in 1..=20 {
            for (spike_ms, len_ms) in [(40, 100), (60, 100), (95, 100), (95, 200), (95, 400)] {
                let phases = [
                    phase(0, 3, 4),
                    phase(1000, 5, 7),
                    phase(5000, spike_ms, spike_ms),
                    phase(5000 + len_ms, 5, 7),
                    phase(8000, spike_ms, spike_ms),
                    phase(8000 + len_ms, 5, 7),
                ];
                let (seconds, trip, _) = run_video(
                    &VideoConfig {
                        seed,
                        loss: 0.0,
                        max_packet: 1452,
                        frame_bytes: 39_000,
                        frame_us: 37_037,
                        link_bytes_s: 12_500_000,
                        end_us: 12_000_000,
                        phases: &phases,
                        gate_bytes: 256 * 1024,
                    },
                    || DeliveryRate::new(1452),
                );
                runs += 1;
                stuck += (seconds[7].max_unacked > 1_000_000) as u32;
                trips += trip.is_some() as u32;
            }
        }
        eprintln!("{runs} runs: unacked count stuck in {stuck}, watchdog trips in {trips}");
        assert_eq!((stuck, trips), (0, 0));
    }

    #[test]
    fn deterministic() {
        for cc in [Cc::NewReno, Cc::DeliveryRate] {
            let a = run(&Config {
                loss: 0.02,
                seed: 5,
                cc,
                ..Config::default()
            });
            let b = run(&Config {
                loss: 0.02,
                seed: 5,
                cc,
                ..Config::default()
            });
            assert_eq!(
                (a.rtts_us, a.on_time, a.host.packets_sent),
                (b.rtts_us, b.on_time, b.host.packets_sent)
            );
        }
    }
}
