//! Gate 1 (README): the floor cost of std-only QUIC datagrams. Protected 1-RTT packets, each one
//! DATAGRAM frame of 1150 B, sent with `std::net::UdpSocket` (one `send` a packet: std has no
//! batched send), opened by a receiver. Reports each side's CPU per datagram, as the #10 spike
//! harness did for Network.framework (6.3–7.3 µs sent, 11.6–13.3 µs received, 50 MB/s paced).
//!
//!   floor recv <port>                     prints a line per round it saw
//!   floor send <host:port> [rate kB/s]    5 rounds of 12,000, 0.5 s apart; rate 0 = unpaced
//!   floor seal                            the packet protection alone: protect and unprotect, no socket
//!
//! The key is a fixed test secret: there's no handshake here, so this measures packets, not security.

use glassact_quic::protect::PacketKey;
use std::net::UdpSocket;
use std::time::{Duration, Instant};

const DATAGRAM: usize = 1150;
const COUNT: usize = 12_000;
const ROUNDS: usize = 5;
const DCID: [u8; 8] = [0x47, 0x41, 0x51, 0x55, 0x49, 0x43, 0x00, 0x01];
const PN_LEN: usize = 4;
const PN_OFFSET: usize = 1 + DCID.len();
/// A DATAGRAM frame without a length: type 0x30, then the payload to the end of the packet.
const FRAME_DATAGRAM: u8 = 0x30;
const TEST_SECRET: [u8; 32] = [0x5a; 32];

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

unsafe extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    fn setsockopt(fd: i32, level: i32, name: i32, value: *const core::ffi::c_void, len: u32) -> i32;
}

/// This process's user + system CPU time, µs.
fn cpu_us() -> i64 {
    let mut r = Rusage::default();
    // SAFETY: `r` is a writable rusage-sized struct (Darwin's `struct rusage`: two timevals and 14 longs).
    unsafe { getrusage(0, &mut r) };
    let t = |v: Timeval| v.sec * 1_000_000 + v.usec as i64;
    t(r.utime) + t(r.stime)
}

fn big_buffers(sock: &UdpSocket) {
    use std::os::fd::AsRawFd;
    const SOL_SOCKET: i32 = 0xffff;
    const SO_SNDBUF: i32 = 0x1001;
    const SO_RCVBUF: i32 = 0x1002;
    let size: i32 = 8 << 20;
    for opt in [SO_SNDBUF, SO_RCVBUF] {
        // SAFETY: a valid socket and a 4-byte int option value.
        unsafe { setsockopt(sock.as_raw_fd(), SOL_SOCKET, opt, &size as *const i32 as *const _, 4) };
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let key = PacketKey::from_secret(&TEST_SECRET).expect("this CPU has no AES instructions");
    match args.get(1).map(String::as_str) {
        Some("send") => send(&key, &args[2], args.get(3).map_or(50_000, |r| r.parse().unwrap())),
        Some("recv") => recv(&key, args[2].parse().unwrap()),
        Some("seal") => seal(&key),
        _ => eprintln!("usage: floor recv <port> | floor send <host:port> [rate kB/s] | floor seal"),
    }
}

fn send(key: &PacketKey, to: &str, rate_kbs: u64) {
    let sock = UdpSocket::bind("0.0.0.0:0").unwrap();
    big_buffers(&sock);
    sock.connect(to).unwrap();
    let mut payload = [0u8; DATAGRAM];
    for (i, b) in payload.iter_mut().enumerate() {
        *b = (i * 31) as u8;
    }
    let mut buf = [0u8; 1500];
    let mut pn = 0u64;
    // Paced in 1 ms bursts: the packets due by each millisecond, then sleep to the next.
    let per_ms = (rate_kbs * 1000 / 1000) as f64 / DATAGRAM as f64;
    for round in 0..ROUNDS {
        let (cpu0, t0) = (cpu_us(), Instant::now());
        let mut errors = 0;
        for i in 0..COUNT {
            if rate_kbs > 0 {
                let due = t0 + Duration::from_secs_f64(i as f64 / per_ms / 1000.0);
                let now = Instant::now();
                if due > now {
                    std::thread::sleep((due - now).max(Duration::from_millis(1)));
                }
            }
            buf[0] = 0x40 | (PN_LEN as u8 - 1);
            buf[1..PN_OFFSET].copy_from_slice(&DCID);
            buf[PN_OFFSET..PN_OFFSET + PN_LEN].copy_from_slice(&(pn as u32).to_be_bytes());
            let body = PN_OFFSET + PN_LEN;
            buf[body] = FRAME_DATAGRAM;
            // The round and index, so the receiver can count rounds.
            payload[..2].copy_from_slice(&(round as u16).to_be_bytes());
            payload[2..6].copy_from_slice(&(i as u32).to_be_bytes());
            buf[body + 1..body + 1 + DATAGRAM].copy_from_slice(&payload);
            let n = key.protect(&mut buf, PN_OFFSET, PN_LEN, pn, 1 + DATAGRAM);
            if sock.send(&buf[..n]).is_err() {
                errors += 1;
            }
            pn += 1;
        }
        let (cpu, wall) = (cpu_us() - cpu0, t0.elapsed());
        println!(
            "send round {round}: {COUNT} datagrams in {:.1} ms ({:.0} MB/s), CPU {:.2} µs per datagram, {errors} send errors",
            wall.as_secs_f64() * 1e3,
            (COUNT * DATAGRAM) as f64 / wall.as_secs_f64() / 1e6,
            cpu as f64 / COUNT as f64
        );
        std::thread::sleep(Duration::from_millis(500));
    }
}

fn recv(key: &PacketKey, port: u16) {
    let sock = UdpSocket::bind(("0.0.0.0", port)).unwrap();
    big_buffers(&sock);
    let mut buf = [0u8; 2048];
    let mut largest: Option<u64> = None;
    let (mut got, mut bad, mut round) = (0usize, 0usize, None::<u16>);
    let mut cpu0 = 0;
    sock.set_read_timeout(Some(Duration::from_millis(250))).unwrap();
    loop {
        match sock.recv(&mut buf) {
            Ok(n) => {
                if round.is_none() {
                    cpu0 = cpu_us();
                }
                match key.unprotect(&mut buf[..n], PN_OFFSET, largest) {
                    Ok((pn, range)) => {
                        largest = Some(largest.map_or(pn, |l| l.max(pn)));
                        let p = &buf[range];
                        debug_assert_eq!(p[0], FRAME_DATAGRAM);
                        round = Some(u16::from_be_bytes([p[1], p[2]]));
                        got += 1;
                    }
                    Err(_) => bad += 1,
                }
            }
            Err(_) => {
                if let Some(r) = round.take() {
                    // The 250 ms timeout's own wait isn't CPU, so the count is the round's.
                    let cpu = cpu_us() - cpu0;
                    println!(
                        "recv round {r}: {got}/{COUNT} ({:.1} %), {bad} bad, CPU {:.2} µs per datagram",
                        got as f64 * 100.0 / COUNT as f64,
                        cpu as f64 / got.max(1) as f64
                    );
                    (got, bad) = (0, 0);
                }
            }
        }
    }
}

fn seal(key: &PacketKey) {
    let mut buf = [0u8; 1500];
    let n = PN_OFFSET + PN_LEN + 1 + DATAGRAM;
    for round in 0..3 {
        let iters = 200_000u64;
        let (cpu0, t0) = (cpu_us(), Instant::now());
        for pn in 0..iters {
            buf[0] = 0x40 | (PN_LEN as u8 - 1);
            buf[PN_OFFSET..PN_OFFSET + PN_LEN].copy_from_slice(&(pn as u32).to_be_bytes());
            core::hint::black_box(key.protect(&mut buf, PN_OFFSET, PN_LEN, pn, 1 + DATAGRAM));
        }
        let protect = (cpu_us() - cpu0) as f64 / iters as f64;
        let t_protect = t0.elapsed();
        let mut sealed = buf;
        sealed[0] = 0x40 | (PN_LEN as u8 - 1);
        sealed[PN_OFFSET..PN_OFFSET + PN_LEN].copy_from_slice(&7u32.to_be_bytes());
        key.protect(&mut sealed, PN_OFFSET, PN_LEN, 7, 1 + DATAGRAM);
        let cpu1 = cpu_us();
        for _ in 0..iters {
            let mut b = sealed;
            core::hint::black_box(key.unprotect(&mut b[..n + 16], PN_OFFSET, Some(6)).unwrap());
        }
        let unprotect = (cpu_us() - cpu1) as f64 / iters as f64;
        println!(
            "seal round {round}: protect {protect:.3} µs ({:.2} GB/s), unprotect {unprotect:.3} µs per {n} B packet (incl. a 1.5 KB copy)",
            (iters as f64 * n as f64) / t_protect.as_secs_f64() / 1e9
        );
    }
}
