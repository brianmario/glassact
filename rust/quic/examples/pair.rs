//! Gate 3 (README): the #10 harness's pair rounds over this stack, one connection, real UDP.
//! It speaks `spikes/ncspike-2026-11-26`'s Pair.swift protocol (newline-delimited lines on the
//! control stream) and prints its result lines, so `run-pair.sh` and the relay work unchanged.
//!
//!   pair host <port>                 SPIKE_ROUNDS (2), SPIKE_DG_COUNT (12000), SPIKE_DG_RATE (50000000 B/s)
//!   pair viewer <host:port>
//!   SPIKE_CC=rate|reno (rate), SPIKE_DG_WAIT_US (0), SPIKE_MAX_UDP (1452)
//!
//! Rounds, driven by the host: `dg` (datagrams host → viewer paced at the rate, control pings every
//! 5 ms), `mixed` (the same plus 8 MiB on the video stream), `up` (4,000 datagrams viewer → host).
//! The viewer counts a round's datagrams two ways: until it reads `Q` (the old count), and within a
//! fixed deadline after the round's first datagram (its send time plus 500 ms), which doesn't
//! depend on how fast control is.

use glassact_quic::conn::Connection;
use glassact_quic::recovery::{Controller, DeliveryRate, NewReno};
use glassact_quic::sim::test_keys;
use std::net::{SocketAddr, UdpSocket};
use std::time::Instant;

const VIDEO_TOTAL: usize = 128 * 64 * 1024;
const DATAGRAM: usize = 1150;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Timeval {
    sec: i64,
    usec: i32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct Rusage {
    utime: Timeval,
    stime: Timeval,
    rest: [i64; 14],
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

unsafe extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    fn setsockopt(fd: i32, level: i32, name: i32, value: *const core::ffi::c_void, len: u32) -> i32;
    fn poll(fds: *mut PollFd, n: u32, timeout_ms: i32) -> i32;
}

fn cpu_us() -> u64 {
    let mut r = Rusage::default();
    // SAFETY: `r` is a writable Darwin `struct rusage`.
    unsafe { getrusage(0, &mut r) };
    let t = |v: Timeval| v.sec as u64 * 1_000_000 + v.usec as u64;
    t(r.utime) + t(r.stime)
}

fn env(k: &str, d: u64) -> u64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

struct Clock(Instant);

impl Clock {
    fn us(&self) -> u64 {
        self.0.elapsed().as_micros() as u64
    }
}

fn log(clock: &Clock, s: &str) {
    println!("[{:8.1}] {s}", clock.us() as f64 / 1000.0);
}

/// A token bucket refilled each millisecond, as Pair.swift's pairPaced.
struct Pacer {
    left: usize,
    tokens: i64,
    cap: i64,
    rate: u64,
    last: u64,
    next: u64,
}

impl Pacer {
    fn new(now: u64, count: usize, rate: u64) -> Self {
        let cap = (rate / 20).clamp(16 * 1024, 256 * 1024) as i64;
        Pacer {
            left: count,
            tokens: cap,
            cap,
            rate,
            last: now,
            next: now,
        }
    }

    /// How many datagrams to send now.
    fn due(&mut self, now: u64) -> usize {
        if self.left == 0 || now < self.next {
            return 0;
        }
        self.tokens = (self.tokens + ((now - self.last) * self.rate / 1_000_000) as i64).min(self.cap);
        self.last = now;
        let mut n = 0;
        while self.left > 0 && self.tokens > 0 {
            self.left -= 1;
            self.tokens -= DATAGRAM as i64;
            n += 1;
        }
        self.next = now + 1000;
        n
    }
}

trait App {
    /// A control line arrived.
    fn line<C: Controller>(&mut self, now: u64, line: &str, c: &mut Connection<C>);
    /// Called every loop: timers and pacing.
    fn tick<C: Controller>(&mut self, now: u64, c: &mut Connection<C>);
    fn datagram(&mut self, now: u64, d: &[u8]);
    fn video(&mut self, _now: u64, _n: usize, _c: &mut dyn FnMut(&str)) {}
    /// When it next needs a tick.
    fn next(&self) -> Option<u64>;
    fn done(&self) -> bool;
}

fn send_line<C: Controller>(c: &mut Connection<C>, s: &str) {
    c.write_control(s.as_bytes());
    c.write_control(b"\n");
}

// MARK: the host

struct Host {
    clock: Clock,
    label: String,
    plan: Vec<&'static str>,
    current: &'static str,
    tag: u8,
    run_at: Option<u64>,
    pacer: Option<Pacer>,
    ping_at: Option<u64>,
    round_start: u64,
    cpu0: u64,
    /// When the pacer finished; then `q_at`, when the round's `Q` goes out.
    sent_at: Option<u64>,
    q_at: Option<u64>,
    next_round_at: Option<u64>,
    video_us: Option<u64>,
    rtts: Vec<u64>,
    pings: usize,
    host_dg: usize,
    up_report_at: Option<u64>,
    count: usize,
    rate: u64,
    exit_at: Option<u64>,
    payload: [u8; DATAGRAM],
    stats0: glassact_quic::conn::Stats,
}

impl Host {
    fn next_round<C: Controller>(&mut self, now: u64, c: &mut Connection<C>) {
        if self.plan.is_empty() {
            send_line(c, "X");
            self.exit_at = Some(now + 500_000);
            return;
        }
        self.current = self.plan.remove(0);
        self.rtts.clear();
        self.pings = 0;
        self.video_us = None;
        self.host_dg = 0;
        self.tag = self.tag.wrapping_add(1);
        send_line(c, &format!("S {} {}", self.current, self.tag));
        self.run_at = Some(now + 200_000);
    }

    fn run<C: Controller>(&mut self, now: u64, c: &mut Connection<C>) {
        self.cpu0 = cpu_us();
        self.round_start = now;
        self.stats0 = c.stats;
        if self.current == "up" {
            send_line(c, "U");
            return;
        }
        self.ping_at = Some(now);
        if self.current == "mixed" {
            let chunk = [0x11u8; 64 * 1024];
            for _ in 0..128 {
                c.write_video(&chunk);
            }
        }
        self.payload[0] = self.tag;
        self.pacer = Some(Pacer::new(now, self.count, self.rate));
        self.sent_at = None;
        self.q_at = None;
    }
}

impl App for Host {
    fn line<C: Controller>(&mut self, now: u64, line: &str, c: &mut Connection<C>) {
        if let Some(t) = line.strip_prefix('E').and_then(|t| t.parse::<u64>().ok()) {
            self.rtts.push(now.saturating_sub(t));
        } else if line == "READY" {
            log(&self.clock, &format!("host: viewer ready ({})", self.label));
            self.next_round_at = Some(now + 500_000);
        } else if line == "V" {
            self.video_us = Some(now - self.round_start);
        } else if let Some(rest) = line.strip_prefix("R ") {
            let field = |k: &str| {
                rest.split(' ')
                    .find_map(|f| f.strip_prefix(k))
                    .and_then(|v| v.parse::<i64>().ok())
                    .unwrap_or(-1)
            };
            let (got, stale, vb, ontime) = (field("dg="), field("stale="), field("video="), field("ontime="));
            let mut s = self.rtts.clone();
            s.sort_unstable();
            let p = |f: f64| {
                if s.is_empty() {
                    -1
                } else {
                    s[((s.len() as f64 * f) as usize).min(s.len() - 1)] as i64
                }
            };
            let pct = |n: i64| n as f64 * 100.0 / self.count as f64;
            let mut out = format!(
                "[{}] {} @{} kB/s: datagrams on time {got}/{} ({:.1} %), late from earlier rounds {stale}; within deadline {ontime}/{} ({:.1} %); pings {}/{} answered, RTT median {} µs, p95 {} µs, max {} µs",
                self.label,
                self.current,
                self.rate / 1000,
                self.count,
                pct(got),
                self.count,
                pct(ontime),
                s.len(),
                self.pings,
                p(0.5),
                p(0.95),
                s.last().map_or(-1, |&m| m as i64),
            );
            if self.current == "mixed" {
                match self.video_us {
                    Some(v) => out += &format!("; video 8 MiB delivered in {:.1} ms", v as f64 / 1000.0),
                    None => out += &format!("; video incomplete, {vb} of {VIDEO_TOTAL} bytes"),
                }
            }
            let st = c.stats;
            out += &format!(
                "; stack: datagrams dropped at send {}, lost {}, PTOs {}, cwnd {}, srtt {} µs",
                st.datagrams_dropped_send - self.stats0.datagrams_dropped_send,
                st.datagrams_lost - self.stats0.datagrams_lost,
                st.ptos - self.stats0.ptos,
                c.rec.cc.window(),
                c.rec.smoothed_rtt
            );
            log(&self.clock, &out);
            self.next_round(now, c);
        } else if line == "D" {
            self.up_report_at = Some(now + 800_000);
        }
    }

    fn tick<C: Controller>(&mut self, now: u64, c: &mut Connection<C>) {
        if self.next_round_at.is_some_and(|t| t <= now) {
            self.next_round_at = None;
            self.next_round(now, c);
        }
        if self.run_at.is_some_and(|t| t <= now) {
            self.run_at = None;
            self.run(now, c);
        }
        if self.ping_at.is_some_and(|t| t <= now) {
            send_line(c, &format!("P{now}"));
            self.pings += 1;
            self.ping_at = Some(now + 5000);
        }
        if let Some(p) = &mut self.pacer {
            for _ in 0..p.due(now) {
                c.send_datagram(now, &self.payload);
            }
            if p.left == 0 {
                self.pacer = None;
                self.sent_at = Some(now);
            }
        }
        if let Some(sent_at) = self.sent_at
            && self.q_at.is_none()
        {
            // Settle: in a mixed round, wait for the video (at most 10 s), then 800 ms.
            let waiting = self.current == "mixed" && self.video_us.is_none() && now - sent_at < 10_000_000;
            if !waiting {
                self.q_at = Some(now + 800_000);
            }
        }
        if self.q_at.is_some_and(|t| t <= now) {
            self.q_at = None;
            self.sent_at = None;
            self.ping_at = None;
            let cpu = cpu_us() - self.cpu0;
            log(
                &self.clock,
                &format!(
                    "{}: host sent {} at {} kB/s, host CPU {:.1} ms ({:.2} µs/datagram)",
                    self.current,
                    self.count,
                    self.rate / 1000,
                    cpu as f64 / 1000.0,
                    cpu as f64 / self.count as f64
                ),
            );
            send_line(c, "Q");
        }
        if self.up_report_at.is_some_and(|t| t <= now) {
            self.up_report_at = None;
            log(
                &self.clock,
                &format!(
                    "[{}] up: host received {}/4000 ({:.1} %) in {:.1} ms",
                    self.label,
                    self.host_dg,
                    self.host_dg as f64 / 40.0,
                    (now - self.round_start) as f64 / 1000.0
                ),
            );
            self.next_round(now, c);
        }
    }

    fn datagram(&mut self, _now: u64, d: &[u8]) {
        if d.len() > 100 {
            self.host_dg += 1;
        }
    }

    fn next(&self) -> Option<u64> {
        [
            self.next_round_at,
            self.run_at,
            self.ping_at,
            self.pacer.as_ref().map(|p| p.next),
            // While a mixed round waits for its video, check back every 50 ms.
            self.sent_at
                .filter(|_| self.q_at.is_none())
                .map(|_| self.clock.us() + 50_000),
            self.q_at,
            self.up_report_at,
            self.exit_at,
        ]
        .into_iter()
        .flatten()
        .min()
    }

    fn done(&self) -> bool {
        self.exit_at.is_some_and(|t| self.clock.us() >= t)
    }
}

// MARK: the viewer

struct Viewer {
    clock: Clock,
    label: String,
    tag: u8,
    dg: usize,
    stale: usize,
    ontime: usize,
    first_dg: Option<u64>,
    window_us: u64,
    video_bytes: usize,
    video_reported: bool,
    up: Option<Pacer>,
    up_done: bool,
    exit: bool,
    hello: bool,
    payload: [u8; DATAGRAM],
}

impl App for Viewer {
    fn line<C: Controller>(&mut self, _now: u64, line: &str, c: &mut Connection<C>) {
        if let Some(t) = line.strip_prefix('P') {
            send_line(c, &format!("E{t}"));
        } else if line == "HELLO" && !self.hello {
            self.hello = true;
            log(&self.clock, &format!("viewer: ready ({})", self.label));
            send_line(c, "READY");
        } else if let Some(rest) = line.strip_prefix("S ") {
            self.dg = 0;
            self.stale = 0;
            self.ontime = 0;
            self.first_dg = None;
            self.video_bytes = 0;
            self.video_reported = false;
            self.tag = rest.rsplit(' ').next().and_then(|t| t.parse().ok()).unwrap_or(0);
        } else if line == "Q" {
            send_line(
                c,
                &format!(
                    "R dg={} stale={} video={} ontime={}",
                    self.dg, self.stale, self.video_bytes, self.ontime
                ),
            );
        } else if line == "U" {
            self.up = Some(Pacer::new(self.clock.us(), 4000, 50_000_000));
            self.up_done = false;
        } else if line == "X" {
            self.exit = true;
        }
    }

    fn tick<C: Controller>(&mut self, now: u64, c: &mut Connection<C>) {
        if let Some(p) = &mut self.up {
            for _ in 0..p.due(now) {
                c.send_datagram(now, &self.payload);
            }
            if p.left == 0 && !self.up_done {
                self.up_done = true;
                send_line(c, "D");
            }
        }
    }

    fn datagram(&mut self, now: u64, d: &[u8]) {
        if d.len() <= 100 {
            return;
        }
        if d[0] == self.tag {
            self.dg += 1;
            let first = *self.first_dg.get_or_insert(now);
            if now - first <= self.window_us {
                self.ontime += 1;
            }
        } else {
            self.stale += 1;
        }
    }

    fn video(&mut self, _now: u64, n: usize, send: &mut dyn FnMut(&str)) {
        self.video_bytes += n;
        if self.video_bytes >= VIDEO_TOTAL && !self.video_reported {
            self.video_reported = true;
            send("V");
        }
    }

    fn next(&self) -> Option<u64> {
        self.up.as_ref().filter(|p| p.left > 0).map(|p| p.next)
    }

    fn done(&self) -> bool {
        self.exit
    }
}

// MARK: the loop

fn big_buffers(sock: &UdpSocket) {
    use std::os::fd::AsRawFd;
    let size: i32 = 8 << 20;
    for opt in [0x1001, 0x1002] {
        // SAFETY: a valid socket; SOL_SOCKET SO_SNDBUF / SO_RCVBUF with a 4-byte int.
        unsafe { setsockopt(sock.as_raw_fd(), 0xffff, opt, &size as *const i32 as *const _, 4) };
    }
}

fn run<C: Controller, A: App>(
    sock: UdpSocket,
    mut peer: Option<SocketAddr>,
    mut conn: Connection<C>,
    app: &mut A,
    clock: &Clock,
    hello: bool,
) {
    use std::os::fd::AsRawFd;
    sock.set_nonblocking(true).unwrap();
    let mut buf = [0u8; 2048];
    let mut out = [0u8; 2048];
    let mut line = Vec::<u8>::with_capacity(256);
    let mut said_hello = false;
    let deadline = clock.us() + 300_000_000;
    let (mut loops, mut rx, mut tx) = (0u64, 0u64, 0u64);
    loop {
        loops += 1;
        let now = clock.us();
        if app.done() || now > deadline {
            if now > deadline {
                log(clock, "timeout");
            }
            log(
                clock,
                &format!("loop: {loops} iterations, {rx} packets in, {tx} out; {:?}", conn.stats),
            );
            // Flush what's queued (the last line), then stop.
            while let Some(n) = conn.poll_transmit(now, &mut out) {
                if let Some(p) = peer {
                    let _ = sock.send_to(&out[..n], p);
                }
            }
            return;
        }
        let wake = [conn.timeout(), app.next()].into_iter().flatten().min();
        let wait_ms = wake.map_or(5, |t| (t.saturating_sub(now)).div_ceil(1000).min(5)) as i32;
        let mut pfd = PollFd {
            fd: sock.as_raw_fd(),
            events: 1,
            revents: 0,
        };
        // SAFETY: one valid pollfd.
        unsafe { poll(&mut pfd, 1, wait_ms) };
        let now = clock.us();
        while let Ok((n, from)) = sock.recv_from(&mut buf) {
            if peer.is_none() {
                peer = Some(from);
            }
            conn.recv(now, &mut buf[..n]);
            rx += 1;
        }
        if hello && !said_hello && peer.is_some() {
            said_hello = true;
            send_line(&mut conn, "HELLO");
        }
        if conn.timeout().is_some_and(|t| t <= now) {
            conn.on_timeout(now);
        }
        while let Some(n) = conn.recv_datagram(&mut buf) {
            app.datagram(now, &buf[..n]);
        }
        loop {
            let r = conn.control_readable();
            let Some(i) = r.iter().position(|&b| b == b'\n') else {
                break;
            };
            line.clear();
            line.extend_from_slice(&r[..i]);
            conn.consume_control(i + 1);
            if let Ok(s) = std::str::from_utf8(&line) {
                let s = s.to_owned();
                app.line(now, &s, &mut conn);
            }
        }
        let n = conn.video_readable().len();
        if n > 0 {
            conn.consume_video(n);
            let mut reply = None;
            app.video(now, n, &mut |s| reply = Some(s.to_owned()));
            if let Some(s) = reply {
                send_line(&mut conn, &s);
            }
        }
        app.tick(now, &mut conn);
        if let Some(p) = peer {
            while let Some(n) = conn.poll_transmit(now, &mut out) {
                let _ = sock.send_to(&out[..n], p);
                tx += 1;
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let clock = Clock(Instant::now());
    let cc = std::env::var("SPIKE_CC").unwrap_or_else(|_| "rate".into());
    let max_udp = env("SPIKE_MAX_UDP", 1452) as usize;
    let wait = env("SPIKE_DG_WAIT_US", 0);
    let label = format!(
        "one-conn rust {cc}{}",
        if wait > 0 {
            format!(" wait {} ms", wait / 1000)
        } else {
            String::new()
        }
    );
    let (hk, vk) = test_keys(b"pair").expect("this CPU has no AES instructions");
    let is_host = args.get(1).map(String::as_str) == Some("host");
    let keys = if is_host { hk } else { vk };
    macro_rules! go {
        ($cc:expr) => {{
            let mut conn = Connection::with_controller(keys, max_udp, $cc);
            conn.dg_max_wait_us = wait;
            if is_host {
                let sock = UdpSocket::bind(("0.0.0.0", args[2].parse::<u16>().unwrap())).unwrap();
                big_buffers(&sock);
                log(&clock, &format!("host: listening on {} ({label})", args[2]));
                let count = env("SPIKE_DG_COUNT", 12_000) as usize;
                let rate = env("SPIKE_DG_RATE", 50_000_000);
                let mut plan = Vec::new();
                for _ in 0..env("SPIKE_ROUNDS", 2) {
                    plan.extend(["dg", "mixed"]);
                }
                plan.push("up");
                let mut host = Host {
                    clock: Clock(clock.0),
                    label: label.clone(),
                    plan,
                    current: "",
                    tag: 0,
                    run_at: None,
                    pacer: None,
                    ping_at: None,
                    round_start: 0,
                    cpu0: 0,
                    sent_at: None,
                    q_at: None,
                    next_round_at: None,
                    video_us: None,
                    rtts: Vec::with_capacity(4096),
                    pings: 0,
                    host_dg: 0,
                    up_report_at: None,
                    count,
                    rate,
                    exit_at: None,
                    payload: [0xab; DATAGRAM],
                    stats0: Default::default(),
                };
                run(sock, None, conn, &mut host, &clock, true);
                log(&clock, "done");
            } else {
                let peer: SocketAddr = args[2].parse().unwrap();
                let sock = UdpSocket::bind("0.0.0.0:0").unwrap();
                big_buffers(&sock);
                let count = env("SPIKE_DG_COUNT", 12_000);
                let rate = env("SPIKE_DG_RATE", 50_000_000);
                let mut viewer = Viewer {
                    clock: Clock(clock.0),
                    label: label.clone(),
                    tag: 0,
                    dg: 0,
                    stale: 0,
                    ontime: 0,
                    first_dg: None,
                    window_us: count * DATAGRAM as u64 * 1_000_000 / rate + 500_000,
                    video_bytes: 0,
                    video_reported: false,
                    up: None,
                    up_done: false,
                    exit: false,
                    hello: false,
                    payload: [0xab; DATAGRAM],
                };
                // The viewer speaks first on the wire, so the relay and the host learn its address.
                send_line(&mut conn, "HI");
                run(sock, Some(peer), conn, &mut viewer, &clock, false);
            }
        }};
    }
    match cc.as_str() {
        "reno" => go!(NewReno::new(max_udp as u64)),
        _ => go!(DeliveryRate::new(max_udp as u64)),
    }
}
