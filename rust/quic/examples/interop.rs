//! Gate 4 interop oracle peer: real UDP QUIC v1 + TLS 1.3 mutual auth (P-256 via macOS
//! Security.framework, DESIGN §13 SPKI key IDs), streams, datagrams, and RFC 9001 §6 key updates.
//!
//! Usage:
//!   interop server <port> <expected_peer_key_id|any|deny> [alpn] [key_updates]
//!   interop client <host:port> <expected_peer_key_id|any|deny> [alpn] [key_updates]
//!
//! Env:
//!   INTEROP_WAIT_GO=1  (client) print LOCAL_KEY_ID=... then wait for a line on stdin before dialing
//!   INTEROP_DG_ONLY=1  exchange datagrams only (tests Apple's legacy isDatagram NWConnection)
//!   INTEROP_NO_CLIENT_AUTH=1  (server) skip CertificateRequest
//!   INTEROP_VIDEO_BYTES=<n>   (server) bytes to send on video stream (default 262144)

use glassact_quic::apple_crypto::AppleCrypto;
use glassact_quic::conn::{ClientConfig, Connection, ServerConfig, StreamPriority};
use glassact_quic::recovery::DeliveryRate;
use glassact_quic::transport_params::TransportParams;
use std::io::{BufRead, Write};
use std::net::{SocketAddr, UdpSocket};
use std::time::Instant;

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

unsafe extern "C" {
    fn poll(fds: *mut PollFd, n: u32, timeout_ms: i32) -> i32;
}

fn env_u64(k: &str, default: u64) -> u64 {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn env_flag(k: &str) -> bool {
    std::env::var(k).is_ok_and(|v| v == "1" || v == "true")
}

fn wait_socket(sock: &UdpSocket, now: u64, wake: Option<u64>) {
    use std::os::fd::AsRawFd;
    let wait_ms = wake.map_or(10, |t| t.saturating_sub(now).div_ceil(1000).min(10)) as i32;
    let mut pfd = PollFd {
        fd: sock.as_raw_fd(),
        events: 1, // POLLIN
        revents: 0,
    };
    // SAFETY: one valid pollfd.
    unsafe { poll(&mut pfd, 1, wait_ms) };
}

fn make_verify_fn(expected: String) -> glassact_quic::conn::PeerVerifyFn {
    Box::new(move |peer, _alpn| {
        let got = peer.key_id_hex();
        eprintln!("rust: verify_peer key_id={got} cn={:?}", peer.common_name);
        match expected.as_str() {
            "any" => true,
            "deny" => false,
            want => got == want,
        }
    })
}

fn video_byte(i: usize) -> u8 {
    ((i.wrapping_mul(31) ^ (i >> 7)) & 0xff) as u8
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("");
    let expected = args.get(3).cloned().unwrap_or_else(|| "any".into());
    let alpn = args.get(4).cloned().unwrap_or_else(|| "glassact".into());
    let key_updates: u64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(2);
    let dg_only = env_flag("INTEROP_DG_ONLY");
    let video_bytes = env_u64("INTEROP_VIDEO_BYTES", 256 * 1024) as usize;

    match mode {
        "server" => {
            let port: u16 = args[2].parse().expect("port");
            run_server(port, expected, alpn, key_updates, dg_only, video_bytes);
        }
        "client" => {
            let addr: SocketAddr = args[2].parse().expect("host:port");
            run_client(addr, expected, alpn, key_updates, dg_only);
        }
        _ => {
            eprintln!("usage: interop <server|client> <port|host:port> <expected_key|any|deny> [alpn] [key_updates]");
            std::process::exit(2);
        }
    }
}

fn run_server(port: u16, expected: String, alpn: String, key_updates: u64, dg_only: bool, video_bytes: usize) {
    let crypto = AppleCrypto::generate("glassact-host").expect("AppleCrypto");
    let local_key = crypto.key_id_hex();
    let cert_der = crypto.cert_der().to_vec();

    let sock = UdpSocket::bind(("127.0.0.1", port)).expect("bind");
    sock.set_nonblocking(true).unwrap();
    let actual_port = sock.local_addr().unwrap().port();
    println!("LISTEN_PORT={actual_port}");
    println!("LOCAL_KEY_ID={local_key}");
    std::io::stdout().flush().unwrap();

    let mut tp = TransportParams::glassact(1452);
    tp.max_idle_timeout = 15_000;
    let mut conn = Connection::server(
        ServerConfig {
            alpns: vec![alpn.into_bytes()],
            cert_der,
            require_client_auth: !env_flag("INTEROP_NO_CLIENT_AUTH"),
            max_packet: 1452,
            transport_params: tp,
        },
        DeliveryRate::new(1452),
        Box::new(crypto),
        make_verify_fn(expected),
    )
    .expect("server conn");

    let start = Instant::now();
    let mut buf = [0u8; 2048];
    let mut out = [0u8; 2048];
    let mut peer: Option<SocketAddr> = None;
    let mut ctl_id: Option<u64> = None;
    let mut sent_video = false;
    let mut got_hello_ok = false;
    let mut got_video_ok = false;
    let mut ku_in_flight: u64 = 0;
    let mut ku_done: u64 = 0;
    let mut ku_pong_ok = false;
    let mut ku_dg_ok = false;
    let mut dg_rx: u64 = 0;
    let mut dg_tx: u64 = 0;
    let mut line_buf = Vec::new();
    let mut bye_sent_at: Option<u64> = None;

    let debug = env_flag("INTEROP_DEBUG");
    loop {
        let now = start.elapsed().as_micros() as u64;
        if now > 15_000_000 {
            eprintln!(
                "rust server: timeout (established={} confirmed={} closed={} reason={:?} dg_rx={dg_rx} ku_done={ku_done} stats={:?})",
                conn.is_established(),
                conn.is_confirmed(),
                conn.is_closed(),
                conn.close_reason(),
                conn.stats
            );
            std::process::exit(1);
        }
        wait_socket(&sock, now, conn.timeout());
        let now = start.elapsed().as_micros() as u64;

        while let Ok((n, from)) = sock.recv_from(&mut buf) {
            if peer.is_none() {
                peer = Some(from);
            }
            if debug {
                eprintln!(
                    "rust server RX {n} B from {from} hdr=0x{:02x} (est={} conf={})",
                    buf[0],
                    conn.is_established(),
                    conn.is_confirmed()
                );
            }
            conn.recv(now, &mut buf[..n]);
            if debug {
                eprintln!(
                    "  after recv: est={} conf={} closed={} reason={:?} rx={} dropped={}",
                    conn.is_established(),
                    conn.is_confirmed(),
                    conn.is_closed(),
                    conn.close_reason(),
                    conn.stats.packets_received,
                    conn.stats.packets_dropped
                );
            }
        }
        if conn.timeout().is_some_and(|t| t <= now) {
            conn.on_timeout(now);
        }

        if conn.is_confirmed() && !conn.is_closed() {
            if dg_only {
                if dg_tx == 0 {
                    for i in 0..10u32 {
                        conn.send_datagram(now, format!("SDG:{i:04}").as_bytes());
                        dg_tx += 1;
                    }
                }
                while let Some(n) = conn.recv_datagram(&mut buf) {
                    dg_rx += 1;
                    if buf[..n].starts_with(b"CDG:") && dg_rx >= 5 && bye_sent_at.is_none() {
                        bye_sent_at = Some(now + 100_000);
                    }
                }
            } else {
                if ctl_id.is_none() {
                    let id = conn.open_stream(true, StreamPriority::Control).expect("open ctl");
                    conn.stream_write(id, b"HELLO\n");
                    ctl_id = Some(id);
                }
                while let Some(n) = conn.recv_datagram(&mut buf) {
                    dg_rx += 1;
                    if let Ok(s) = std::str::from_utf8(&buf[..n])
                        && s == format!("KU_DG_ACK:{ku_in_flight}")
                    {
                        ku_dg_ok = true;
                    }
                }
                if let Some(id) = ctl_id {
                    loop {
                        let r = conn.stream_readable(id);
                        let Some(pos) = r.iter().position(|&b| b == b'\n') else {
                            break;
                        };
                        line_buf.clear();
                        line_buf.extend_from_slice(&r[..pos]);
                        conn.stream_consume(id, pos + 1);
                        let line = String::from_utf8_lossy(&line_buf).into_owned();
                        if line == "HELLO_OK" {
                            got_hello_ok = true;
                            if !sent_video {
                                sent_video = true;
                                let vid = conn.open_stream(true, StreamPriority::Normal).expect("open vid");
                                let mut payload = Vec::with_capacity(1 + video_bytes);
                                payload.push(0x56); // 'V' preamble (Glass Act §6)
                                for i in 0..video_bytes {
                                    payload.push(video_byte(i));
                                }
                                conn.stream_write(vid, &payload);
                                conn.stream_finish(vid);
                            }
                        } else if line == format!("VIDEO_OK:{video_bytes}") {
                            got_video_ok = true;
                            for i in 0..10u32 {
                                conn.send_datagram(now, format!("SDG:{i:04}").as_bytes());
                                dg_tx += 1;
                            }
                        } else if line == format!("KU_PONG:{ku_in_flight}") {
                            ku_pong_ok = true;
                        }
                    }
                }
                // Drive key updates once initial stream + video checks pass!
                if got_hello_ok && got_video_ok {
                    if ku_in_flight > ku_done && ku_pong_ok && ku_dg_ok {
                        ku_done = ku_in_flight;
                    }
                    if ku_done == ku_in_flight && ku_done < key_updates {
                        if conn.initiate_key_update() {
                            ku_in_flight += 1;
                            ku_pong_ok = false;
                            ku_dg_ok = false;
                            let id = ctl_id.unwrap();
                            conn.stream_write(id, format!("KU_PING:{ku_in_flight}\n").as_bytes());
                            conn.send_datagram(now, format!("KU_DG:{ku_in_flight}").as_bytes());
                        }
                    } else if ku_done >= key_updates && bye_sent_at.is_none() {
                        let id = ctl_id.unwrap();
                        conn.stream_write(id, b"BYE\n");
                        bye_sent_at = Some(now + 100_000);
                    }
                }
            }
        }

        if let Some(p) = peer {
            while let Some(n) = conn.poll_transmit(now, &mut out) {
                let _ = sock.send_to(&out[..n], p);
            }
        }

        if bye_sent_at.is_some_and(|t| now >= t) {
            let peer_key = conn.peer_cert().map(|c| c.key_id_hex()).unwrap_or_default();
            let peer_cn = conn.peer_cert().map(|c| c.common_name.clone()).unwrap_or_default();
            let neg_alpn = conn
                .negotiated_alpn()
                .map(|a| String::from_utf8_lossy(a).into_owned())
                .unwrap_or_default();
            conn.close(true, 0, b"done");
            if let Some(p) = peer {
                while let Some(n) = conn.poll_transmit(now, &mut out) {
                    let _ = sock.send_to(&out[..n], p);
                }
            }
            println!(
                "INTEROP_OK role=server peer={peer_key} cn={peer_cn} alpn={neg_alpn} dg_rx={dg_rx} ku={} video={}",
                conn.key_updates_completed(),
                if dg_only { 0 } else { video_bytes }
            );
            return;
        }

        if conn.is_closed() {
            println!("INTEROP_CLOSED role=server reason={:?}", conn.close_reason());
            std::process::exit(1);
        }
    }
}

fn run_client(addr: SocketAddr, expected: String, alpn: String, key_updates: u64, dg_only: bool) {
    let crypto = AppleCrypto::generate("glassact-viewer").expect("AppleCrypto");
    let local_key = crypto.key_id_hex();
    let cert_der = crypto.cert_der().to_vec();
    println!("LOCAL_KEY_ID={local_key}");
    std::io::stdout().flush().unwrap();

    if env_flag("INTEROP_WAIT_GO") {
        let mut line = String::new();
        let _ = std::io::stdin().lock().read_line(&mut line);
    }

    let sock = UdpSocket::bind("127.0.0.1:0").expect("bind");
    sock.set_nonblocking(true).unwrap();

    let mut tp = TransportParams::glassact(1452);
    tp.max_idle_timeout = 15_000;
    let mut conn = Connection::client(
        ClientConfig {
            alpns: vec![alpn.into_bytes()],
            cert_der,
            server_name: None,
            max_packet: 1452,
            transport_params: tp,
        },
        DeliveryRate::new(1452),
        Box::new(crypto),
        make_verify_fn(expected),
    )
    .expect("client conn");

    let start = Instant::now();
    let mut buf = [0u8; 2048];
    let mut out = [0u8; 2048];
    let mut ctl_id: Option<u64> = None;
    let mut vid_id: Option<u64> = None;
    let mut vid_bytes: usize = 0;
    let mut vid_preamble_ok = false;
    let mut vid_reported = false;
    let mut dg_rx: u64 = 0;
    let mut dg_tx: u64 = 0;
    let mut ku_in_flight: u64 = 0;
    let mut ku_done: u64 = 0;
    let mut ku_pong_ok = false;
    let mut ku_dg_ok = false;
    let mut line_buf = Vec::new();
    let mut bye_sent_at: Option<u64> = None;

    let debug = env_flag("INTEROP_DEBUG");
    loop {
        let now = start.elapsed().as_micros() as u64;
        if now > 15_000_000 {
            eprintln!(
                "rust client: timeout (established={} confirmed={} closed={} reason={:?} dg_rx={dg_rx} vid_bytes={vid_bytes} ku_done={ku_done} stats={:?})",
                conn.is_established(),
                conn.is_confirmed(),
                conn.is_closed(),
                conn.close_reason(),
                conn.stats
            );
            std::process::exit(1);
        }
        while let Some(n) = conn.poll_transmit(now, &mut out) {
            if debug {
                eprintln!(
                    "rust client TX {n} B hdr=0x{:02x} (est={} conf={})",
                    out[0],
                    conn.is_established(),
                    conn.is_confirmed()
                );
            }
            let _ = sock.send_to(&out[..n], addr);
        }
        wait_socket(&sock, now, conn.timeout());
        let now = start.elapsed().as_micros() as u64;

        while let Ok((n, from)) = sock.recv_from(&mut buf) {
            if debug {
                eprintln!(
                    "rust client RX {n} B from {from} hdr=0x{:02x} (est={} conf={} dropped={})",
                    buf[0],
                    conn.is_established(),
                    conn.is_confirmed(),
                    conn.stats.packets_dropped
                );
            }
            conn.recv(now, &mut buf[..n]);
            if debug {
                eprintln!(
                    "  after recv: est={} conf={} closed={} reason={:?} rx={} dropped={}",
                    conn.is_established(),
                    conn.is_confirmed(),
                    conn.is_closed(),
                    conn.close_reason(),
                    conn.stats.packets_received,
                    conn.stats.packets_dropped
                );
            }
        }
        if conn.timeout().is_some_and(|t| t <= now) {
            conn.on_timeout(now);
        }

        if conn.is_confirmed() && !conn.is_closed() {
            if dg_only {
                if dg_tx == 0 {
                    for i in 0..10u32 {
                        conn.send_datagram(now, format!("CDG:{i:04}").as_bytes());
                        dg_tx += 1;
                    }
                }
                while let Some(n) = conn.recv_datagram(&mut buf) {
                    dg_rx += 1;
                    if buf[..n].starts_with(b"SDG:") && dg_rx >= 5 && bye_sent_at.is_none() {
                        bye_sent_at = Some(now + 100_000);
                    }
                }
            } else {
                while let Some(n) = conn.recv_datagram(&mut buf) {
                    dg_rx += 1;
                    if let Ok(s) = std::str::from_utf8(&buf[..n])
                        && s == format!("KU_DG_ACK:{ku_in_flight}")
                    {
                        ku_dg_ok = true;
                    }
                }
                // Discover server-initiated streams: control starts with 'H' ("HELLO\n"), video with 0x56 ('V').
                for sid in conn.readable_streams() {
                    if ctl_id != Some(sid) && vid_id != Some(sid) {
                        let first = conn.stream_readable(sid)[0];
                        if first == 0x56 {
                            vid_id = Some(sid);
                            vid_preamble_ok = true;
                            conn.stream_consume(sid, 1);
                        } else {
                            ctl_id = Some(sid);
                        }
                    }
                }
                if let Some(id) = ctl_id {
                    loop {
                        let r = conn.stream_readable(id);
                        let Some(pos) = r.iter().position(|&b| b == b'\n') else {
                            break;
                        };
                        line_buf.clear();
                        line_buf.extend_from_slice(&r[..pos]);
                        conn.stream_consume(id, pos + 1);
                        let line = String::from_utf8_lossy(&line_buf).into_owned();
                        if line == "HELLO" {
                            conn.stream_write(id, b"HELLO_OK\n");
                            for i in 0..10u32 {
                                conn.send_datagram(now, format!("CDG:{i:04}").as_bytes());
                                dg_tx += 1;
                            }
                        } else if line == format!("KU_PONG:{ku_in_flight}") {
                            ku_pong_ok = true;
                        }
                    }
                }
                if let Some(vid) = vid_id {
                    let r = conn.stream_readable(vid);
                    if !r.is_empty() {
                        for (off, &b) in r.iter().enumerate() {
                            let want = video_byte(vid_bytes + off);
                            if b != want {
                                eprintln!(
                                    "rust client: video byte mismatch at {}: got {b} want {want}",
                                    vid_bytes + off
                                );
                                std::process::exit(1);
                            }
                        }
                        let n = r.len();
                        vid_bytes += n;
                        conn.stream_consume(vid, n);
                    }
                    if conn.stream_finished(vid) && !vid_reported {
                        vid_reported = true;
                        if let Some(id) = ctl_id {
                            conn.stream_write(id, format!("VIDEO_OK:{vid_bytes}\n").as_bytes());
                        }
                    }
                }
                if vid_reported && vid_preamble_ok {
                    if ku_in_flight > ku_done && ku_pong_ok && ku_dg_ok {
                        ku_done = ku_in_flight;
                    }
                    if ku_done == ku_in_flight && ku_done < key_updates {
                        if conn.initiate_key_update() {
                            ku_in_flight += 1;
                            ku_pong_ok = false;
                            ku_dg_ok = false;
                            let id = ctl_id.unwrap();
                            conn.stream_write(id, format!("KU_PING:{ku_in_flight}\n").as_bytes());
                            conn.send_datagram(now, format!("KU_DG:{ku_in_flight}").as_bytes());
                        }
                    } else if ku_done >= key_updates && bye_sent_at.is_none() {
                        let id = ctl_id.unwrap();
                        conn.stream_write(id, b"BYE\n");
                        bye_sent_at = Some(now + 100_000);
                    }
                }
            }
        }

        while let Some(n) = conn.poll_transmit(now, &mut out) {
            let _ = sock.send_to(&out[..n], addr);
        }

        if bye_sent_at.is_some_and(|t| now >= t) {
            let peer_key = conn.peer_cert().map(|c| c.key_id_hex()).unwrap_or_default();
            let peer_cn = conn.peer_cert().map(|c| c.common_name.clone()).unwrap_or_default();
            let neg_alpn = conn
                .negotiated_alpn()
                .map(|a| String::from_utf8_lossy(a).into_owned())
                .unwrap_or_default();
            conn.close(true, 0, b"done");
            while let Some(n) = conn.poll_transmit(now, &mut out) {
                let _ = sock.send_to(&out[..n], addr);
            }
            println!(
                "INTEROP_OK role=client peer={peer_key} cn={peer_cn} alpn={neg_alpn} dg_rx={dg_rx} ku={} video={vid_bytes}",
                conn.key_updates_completed()
            );
            return;
        }

        if conn.is_closed() {
            println!("INTEROP_CLOSED role=client reason={:?}", conn.close_reason());
            std::process::exit(1);
        }
    }
}
