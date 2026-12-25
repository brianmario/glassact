//! Video through `DeliveryRate`'s window on links whose round trip or rate changes (src/sim.rs
//! `run_video`): roomy, full, shallow, thin, jittery. BENCHMARKS.md "Congestion window collapse".
//!   window [sweep | drains] [name filter]
use glassact_quic::recovery::DeliveryRate;
use glassact_quic::sim::{Phase, VideoConfig, VideoSecond, run_video};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Link bytes/s and buffer, frame bytes (27 a second), loss, and round trips as (from s, low ms,
/// high ms). A name with "adapts" has a source that backs off.
type Case = (&'static str, u64, Option<u64>, usize, f64, &'static [(u64, f64, f64)]);

/// Cases whose link goes from 5 to 1 MB/s at 5 s.
const STEP: &str = "5->1 MB/s";

#[rustfmt::skip]
const CASES: &[Case] = &[
    ("roomy 12.5 MB/s, 1->10 ms", 12_500_000, None, 39_000, 0., &[(0, 1., 1.), (3, 10., 10.)]),
    ("roomy 12.5 MB/s, 1->40 ms", 12_500_000, None, 39_000, 0., &[(0, 1., 1.), (3, 40., 40.)]),
    ("roomy 12.5 MB/s, 1->95 ms", 12_500_000, None, 39_000, 0., &[(0, 1., 1.), (3, 95., 95.)]),
    ("roomy 12.5 MB/s, 1->15 ms, 300 KB frames", 12_500_000, None, 300_000, 0., &[(0, 1., 1.), (3, 15., 15.)]),
    ("1.5 MB/s, 1->10 ms", 1_500_000, None, 39_000, 0., &[(0, 1., 1.), (3, 10., 10.)]),
    ("1.5 MB/s, 1->40 ms", 1_500_000, None, 39_000, 0., &[(0, 1., 1.), (3, 40., 40.)]),
    ("adapts, 12.5 MB/s, 1->10 ms", 12_500_000, None, 39_000, 0., &[(0, 1., 1.), (3, 10., 10.)]),
    ("adapts, 12.5 MB/s, 1->40 ms", 12_500_000, None, 39_000, 0., &[(0, 1., 1.), (3, 40., 40.)]),
    ("adapts, 1.5 MB/s, 1->40 ms", 1_500_000, None, 39_000, 0., &[(0, 1., 1.), (3, 40., 40.)]),
    ("adapts, 1.5 MB/s, 20->60 ms", 1_500_000, None, 39_000, 0., &[(0, 20., 20.), (3, 60., 60.)]),
    ("adapts, 12.5 MB/s, 1->15 ms, 300 KB frames", 12_500_000, None, 300_000, 0., &[(0, 1., 1.), (3, 15., 15.)]),
    ("full 0.5 MB/s, 1->10 ms", 500_000, None, 39_000, 0., &[(0, 1., 1.), (3, 10., 10.)]),
    ("full 0.5 MB/s, 1->40 ms", 500_000, None, 39_000, 0., &[(0, 1., 1.), (3, 40., 40.)]),
    ("full 5 MB/s, 1->40 ms", 5_000_000, None, 250_000, 0., &[(0, 1., 1.), (3, 40., 40.)]),
    ("full 1.5 MB/s, 20->60 ms", 1_500_000, None, 80_000, 0., &[(0, 20., 20.), (3, 60., 60.)]),
    ("full 5 MB/s, 1->40->1 ms", 5_000_000, None, 250_000, 0., &[(0, 1., 1.), (3, 40., 40.), (6, 1., 1.)]),
    ("full 5 MB/s, 1->40->1 ms, 100 KB buffer", 5_000_000, Some(100_000), 250_000, 0., &[(0, 1., 1.), (3, 40., 40.), (6, 1., 1.)]),
    ("5 MB/s, 1->40->1 ms", 5_000_000, None, 39_000, 0., &[(0, 1., 1.), (3, 40., 40.), (6, 1., 1.)]),
    ("wifi 1.9..8 ms, 5 MB/s", 5_000_000, None, 39_000, 0., &[(0, 1.9, 1.9), (1, 1.9, 8.)]),
    ("wifi 1.9..8 ms, full 5 MB/s", 5_000_000, None, 250_000, 0., &[(0, 1.9, 1.9), (1, 1.9, 8.)]),
    ("wifi 3..30 ms, 1 % loss, full 5 MB/s", 5_000_000, None, 250_000, 0.01, &[(0, 1., 1.), (3, 3., 30.)]),
    ("wifi 5..60 ms, 5 MB/s", 5_000_000, None, 39_000, 0., &[(0, 1., 1.), (3, 5., 60.)]),
    ("wifi 5..60 ms, adapts, 5 MB/s", 5_000_000, None, 39_000, 0., &[(0, 1., 1.), (3, 5., 60.)]),
    ("wifi 5..60 ms, full 5 MB/s", 5_000_000, None, 250_000, 0., &[(0, 1., 1.), (3, 5., 60.)]),
    ("full 5 MB/s, 1 ms", 5_000_000, None, 250_000, 0., &[(0, 1., 1.)]),
    ("full 5 MB/s, 1 ms, 32 KB buffer", 5_000_000, Some(32_000), 250_000, 0., &[(0, 1., 1.)]),
    ("full 0.5 MB/s, 1 ms, 32 KB buffer", 500_000, Some(32_000), 39_000, 0., &[(0, 1., 1.)]),
    ("110 MB/s, 1 ms, 512 KB buffer, 1 MB frames", 110_000_000, Some(512_000), 1_000_000, 0., &[(0, 1., 1.)]),
    ("12.5 MB/s, 1 ms, 128 KB buffer, 300 KB frames", 12_500_000, Some(128_000), 300_000, 0., &[(0, 1., 1.)]),
    ("full 100 KB/s, 5 ms", 100_000, None, 12_000, 0., &[(0, 5., 5.)]),
    ("full 50 KB/s, 5 ms", 50_000, None, 8_000, 0., &[(0, 5., 5.)]),
    ("full 25 KB/s, 5 ms", 25_000, None, 4_000, 0., &[(0, 5., 5.)]),
    ("full 25 KB/s, 80 ms", 25_000, None, 4_000, 0., &[(0, 80., 80.)]),
    ("full 375 KB/s, 80 ms, 64 KB buffer", 375_000, Some(64_000), 39_000, 0., &[(0, 80., 80.)]),
    ("full 5 MB/s, 20 ms, 200 KB buffer", 5_000_000, Some(200_000), 250_000, 0., &[(0, 20., 20.)]),
    ("full 5->1 MB/s, 20 ms, 100 KB buffer", 5_000_000, Some(100_000), 250_000, 0., &[(0, 20., 20.)]),
    ("wan 20..30 ms, full 5 MB/s, 200 KB buffer", 5_000_000, Some(200_000), 250_000, 0., &[(0, 20., 30.)]),
    ("wan 80..110 ms, full 375 KB/s, 64 KB buffer", 375_000, Some(64_000), 39_000, 0., &[(0, 80., 110.)]),
    ("wan 20..30 ms, 5->1 MB/s, 100 KB buffer", 5_000_000, Some(100_000), 250_000, 0., &[(0, 20., 30.)]),
    ("full 5->1 MB/s, 1 ms, 100 KB buffer", 5_000_000, Some(100_000), 250_000, 0., &[(0, 1., 1.)]),
];

/// Runs `c` for `end_s` seconds: each second, and when the delivery watchdog would have restarted
/// the stream.
fn seconds(c: &Case, seed: u64, end_s: u64, audio_us: u64) -> (Vec<VideoSecond>, Option<u64>, String) {
    let phases: Vec<Phase> =
        c.5.iter()
            .map(|&(from, lo, hi)| Phase {
                from_us: from * 1_000_000,
                delay_us: ((lo * 500.) as u64, (hi * 500.) as u64),
            })
            .collect();
    let cfg = VideoConfig {
        seed,
        loss: c.4,
        max_packet: 1452,
        frame_bytes: c.3,
        frame_us: 37_037,
        link_bytes_s: c.1,
        end_us: end_s * 1_000_000,
        phases: &phases,
        gate_bytes: 256 * 1024,
        buffer_bytes: c.2,
        step: c.0.contains(STEP).then_some((5_000_000, 1_000_000)),
        adapts: c.0.contains("adapts"),
        ping_us: 10_000,
        audio_us,
    };
    let (s, trip, state) = run_video(&cfg, || DeliveryRate::new(1452));
    (s, trip.map(|t| t.at_us), state)
}

/// What the video could get, bytes/s: all that's offered, or the link less its headers.
fn possible(c: &Case) -> u64 {
    let link = if c.0.contains(STEP) { 1_000_000 } else { c.1 };
    (c.3 as u64 * 1_000_000 / 37_037).min(link * 95 / 100)
}

/// The first second after 3 s with 90 % of what's possible.
fn back(c: &Case, s: &[VideoSecond]) -> Option<usize> {
    (3..s.len()).find(|&i| s[i].delivered * 10 >= possible(c) * 9)
}

fn detail(c: &Case) -> String {
    let (s, trip, state) = seconds(c, 1, 34, 0);
    let mut text = format!(
        "{}\n  90 % again in second {:?}; watchdog trip {:?} us\n",
        c.0,
        back(c, &s),
        trip
    );
    for r in [3..6, 6..14, 20..34usize] {
        let range = format!("{}-{}", r.start, r.end - 1);
        let s = &s[r];
        let mean = |f: fn(&VideoSecond) -> u64| s.iter().map(f).sum::<u64>() / s.len() as u64;
        text += &format!(
            "  s {range:>5}: {:>5} KB/s; ping median {:>5.1} p95 {:>5.1} ms; drops/s {:>5}; least window {:>7}\n",
            mean(|x| x.delivered) / 1000,
            mean(|x| x.ping_median_us) as f64 / 1e3,
            mean(|x| x.ping_p95_us) as f64 / 1e3,
            mean(|x| x.drops),
            s.iter().map(|x| x.min_cwnd).min().unwrap(),
        );
    }
    text + "  " + &state + "\n"
}

/// Thirty seeds of one case: how much of what's possible arrived in seconds 16 to 25.
fn sweep(c: &Case) -> String {
    let (mut percent, mut backs, mut trips) = (vec![], vec![], 0);
    for seed in 1..=30 {
        let (s, trip, _) = seconds(c, seed, 26, 0);
        percent.push(s[16..].iter().map(|x| x.delivered).sum::<u64>() * 10 / possible(c));
        backs.push(back(c, &s).unwrap_or(99));
        trips += trip.is_some() as u32;
    }
    percent.sort_unstable();
    backs.sort_unstable();
    format!(
        "{:<44} % of possible: worst {:>3} {:>3} {:>3} median {:>3}; 90 % in second: median {:>2} worst {:>2}; trips {trips:>2}\n",
        c.0, percent[0], percent[1], percent[2], percent[15], backs[15], backs[29]
    )
}

/// Two minutes with audio, for what the window's drains cost.
fn drains(c: &Case) -> String {
    let (s, trip, _) = seconds(c, 1, 120, 5_000);
    let s = &s[20..];
    let sum = |f: fn(&VideoSecond) -> u64| s.iter().map(f).sum::<u64>();
    format!(
        "{:<44} {:>5} KB/s; ping median {:>5.1} p95 {:>5.1} ms; link drops {:>6}; audio dropped {:>4} of {}, worst second {:>3} of 200, in {:>2} of {} s; trip {trip:?}\n",
        c.0,
        sum(|x| x.delivered) / s.len() as u64 / 1000,
        sum(|x| x.ping_median_us) as f64 / s.len() as f64 / 1e3,
        sum(|x| x.ping_p95_us) as f64 / s.len() as f64 / 1e3,
        sum(|x| x.drops),
        sum(|x| x.audio_dropped),
        s.len() * 200,
        s.iter().map(|x| x.audio_dropped).max().unwrap(),
        s.iter().filter(|x| x.audio_dropped > 0).count(),
        s.len(),
    )
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let run: fn(&Case) -> String = match args.next_if(|a| a == "sweep" || a == "drains").as_deref() {
        Some("sweep") => sweep,
        Some(_) => drains,
        None => detail,
    };
    let filter = args.next().unwrap_or_default();
    let cases: Vec<&Case> = CASES.iter().filter(|c| c.0.contains(&filter)).collect();
    let next = AtomicUsize::new(0);
    let out: Vec<Mutex<String>> = cases.iter().map(|_| Mutex::default()).collect();
    // Virtual time: running cases side by side can't change a result.
    std::thread::scope(|s| {
        for _ in 0..6 {
            s.spawn(|| {
                while let Some((i, c)) = Some(next.fetch_add(1, Relaxed)).and_then(|i| Some((i, cases.get(i)?))) {
                    *out[i].lock().unwrap() = run(c);
                }
            });
        }
    });
    out.iter().for_each(|t| print!("{}", t.lock().unwrap()));
}
