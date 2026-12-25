# glassact-quic (branch `rust-quic`, exploratory)

A QUIC v1 transport of Glass Act's own, in Rust, std only. The question it answers (issue #10): can
one connection carry the control stream, the video stream and the pixel datagrams without the
datagrams starving control? Network.framework can't: on one connection, under 1–3 % loss, control's
median round trip was 1.4–6.7 s, against 22–43 ms on today's two tunnels, and neither its stream
priorities nor a 256 KiB cap on datagrams in flight helped (BENCHMARKS "One QUIC tunnel spike on
macOS 27"). A stack of our own can schedule control first and drop a datagram at send time rather
than queue it behind the congestion window.

Nothing here is linked into the package or the apps. It's a branch to measure, with nothing
committed to.

## Decisions (owner, 2026-11-28)

- **Standard QUIC v1 (RFC 9000/9001/9002/9221) with TLS 1.3**, not a protocol of our own: §13's
  promises stay true, Apple's QUIC is a test oracle, and a Host on this stack could still serve
  released Viewers on today's two tunnels.
- **Symmetric crypto in Rust**, on the CPU's AES and carry-less-multiply instructions
  (`aarch64` AES + PMULL; `x86_64` AES-NI + PCLMULQDQ, which every Intel Mac on macOS 14 has).
  AES-128-GCM and header protection, the one cipher suite offered (`TLS_AES_128_GCM_SHA256`).
  A scalar reference stays for the tests; at run time the stack refuses to start without the
  instructions, so no table-based AES ever runs on secrets.
- **Asymmetric crypto stays Apple's**, through callbacks the Swift side provides: hybrid
  post-quantum `X25519MLKEM768` (`0x11ec`, ML-KEM-768 + X25519 via CryptoKit on macOS 26+ /
  iPadOS 26+), classical P-256 ECDH fallback (`secp256r1`), and ECDSA signing with the Secure
  Enclave key (it can't leave Security.framework), and verifying.

## Gates, in order

Each gate is a go/no-go; the next starts only if this one passes.

1. **Floor test** (`examples/floor.rs`): a `std::net::UdpSocket` loop sending AEAD-protected
   1150 B datagrams at 50 MB/s to a receiver that opens them. Win: Host CPU per datagram within
   today's 6.3–7.3 µs (datagram-only `NWConnection`, batched idempotent sends). std has no batched
   send (`sendmsg_x`), so this is where std only could lose first.
2. **Minimal stack, fixed test key, no handshake:** 1-RTT packets, ACKs, loss recovery and NewReno
   (RFC 9002), the control and video streams, DATAGRAM frames, and a scheduler that sends control
   first, then video, and drops a datagram that doesn't fit the window. A standalone binary in the
   harness, never reachable from the apps.
   - **Added after NewReno's simulator numbers, so exploratory:** a second controller,
     `DeliveryRate`, after BBRv1's startup and steady window (no pacing, no probe cycles). It
     doesn't shrink the window on random loss. The criteria below were set for NewReno; the
     `DeliveryRate` arm is measured beside it, and which one to keep is the owner's call.
   - In the simulator, warm, NewReno delivers 0.3–1.3 % of a 50 MB/s flood at 1–3 % loss and
     80–88 % at 250–500 kB/s; `DeliveryRate` 97–99 % and 98.5–99.2 %. Control: median 20 ms,
     p95 27–45 ms, either way.
   - Through a 5 MB/s bottleneck with one BDP of buffer, `DeliveryRate` settles at 2 × BDP and
     delivers the link's capacity, but its gain of 2 keeps up to a BDP queued, so control's p95 is
     38–60 ms there. NewReno keeps control at 20 ms and delivers half the capacity, or almost
     nothing at 1 % loss.
   - Since 2026-12-24 `DeliveryRate` can allow for a longer round trip than the path's minimum. With
     the minimum alone, the window collapsed for good once the round trip stayed past twice it.
     `examples/window.rs` runs video over such links (BENCHMARKS "Congestion window collapse").
3. **The relay matrix** (`spikes/ncspike-2026-11-26`, `run-pair.sh` / `vm-matrix.sh`), interleaved
   with two tunnels, on an idle Mac, 10 ms each way. Criteria, fixed before any gate 2 numbers:
   - **Control**, at 1 % and 3 % loss with 50 MB/s offered: median within 2× of two tunnels'
     (22–43 ms in the VM cells), p95 ≤ 150 ms.
   - **Datagram delivery, counted against a fixed deadline** (the round's send time plus 500 ms
     after its first datagram), in both harnesses. The harness's old "on time" count closed when the
     viewer read `Q` on the control stream, so it rewarded a slow control stream: Apple's one
     connection scored 99 % with `Q` seconds late, two tunnels 0–84 % with `Q` prompt.
   - **At 50 MB/s under random loss, low delivery is expected.** The relay drops at random with no
     rate limit, and a loss-based controller reads every drop as congestion. Mathis's estimate for
     NewReno at ~22 ms: 1200 B / 22 ms × 1.22 / √p ≈ 0.67 MB/s at 1 % and 0.38 MB/s at 3 %, so
     1.3 % and 0.8 % of what's offered. That's a finding for the owner, not something to tune away.
   - **Under capacity** (the 250 and 500 kB/s cells of `matrix-prio-under.sh`, 1 % loss), where
     delivery is comparable: delivery no worse than two tunnels', control p95 within 2× of theirs
     (24–36 ms).
   - The video stream's 8 MiB completes.
   - **Host CPU per datagram** no worse than today's datagram tunnel (6.3–7.3 µs), timed
     interleaved. (Gate 1 has no ACKs or receive path on the Host, so it isn't the bar.)
4. **Only if gate 3 wins:** the TLS 1.3 handshake (mutual, P-256, the self-signed certificates and
   SPKI key IDs of §13), Apple's QUIC as the interop oracle both ways, then `GlassActTransport`
   wiring, and how a one-connection session is negotiated (a new ALPN, or a caps bit: the owner's
   sign-off first, AGENTS.md).
   - **Key update is required here** (RFC 9001 §6.1, §6.6). AES-GCM's confidentiality limit is 2^23
     packets per key, about 3 minutes at 50 MB/s of 1150 B datagrams.
   - **Implemented (2026-11-29):** QUIC v1 Initial/Handshake/1-RTT packet spaces, coalesced packets,
     CRYPTO frames, transport parameters (RFC 9000 §18.2 + RFC 9221 `max_datagram_frame_size`),
     connection & stream flow control (`MAX_DATA` / `MAX_STREAM_DATA`), peer CID tracking, TLS 1.3
     (`TLS_AES_128_GCM_SHA256`, `X25519MLKEM768` (`0x11ec`) hybrid post-quantum key exchange with
     1-RTT `secp256r1` fallback and `HelloRetryRequest`, `ecdsa_secp256r1_sha256`),
     mutual auth with X.509 P-256 SPKI key IDs (§13) over caller `Crypto` callbacks, RFC 9001 §6 key
     updates (automatic before 2^23 packets + explicit + peer-initiated), and a 5-case both-ways
     interop oracle (`tests/interop/oracle.swift` + `examples/interop.rs`) passing against Apple's
     `Network.framework` QUIC on arm64 and x86_64.
   - **Wired into `GlassActTransport` (2026-11-29):** merged with `rust/av1` in umbrella staticlib
     `rust/native` (`libglassact_rust.a`), bridged through `Sources/GlassActQUICC` +
     `Sources/GlassActTransport/{RustQUIC,QUICTransport}.swift`. Negotiates `glassact-2` (one QUIC
     connection) between new peers and falls back to `glassact` + `port + 1` for released
     `Network.framework` peers (`QUICCompatTests`).

Left out: Retry, connection migration, PMTU discovery, 0-RTT, version negotiation beyond v1.

## Rules

As `rust/av1`'s: std only, no crates; safe Rust by default, with `unsafe` for SIMD intrinsics and
the C API, each block with a `// SAFETY:` comment; a scalar reference for every SIMD path, held to it
by a test; no per-packet heap allocation (buffers live in long-lived structs); `cargo fmt`
(max_width 120) and `cargo clippy --release`. Crypto is held to published vectors (RFC 9001
Appendix A, RFC 8448 §3, RFC 4231, NIST GCM) and to CryptoKit on random inputs.

Linked into the Swift package through `rust/native` (`libglassact_rust.a`) alongside `rust/av1` so
both crates share one Rust `std`.

## Building and testing

```sh
cargo test --release --manifest-path rust/quic/Cargo.toml
cargo test --release --manifest-path rust/quic/Cargo.toml --no-default-features
cargo test --release --manifest-path rust/quic/Cargo.toml --target x86_64-apple-darwin
cargo build --release --manifest-path rust/quic/Cargo.toml --features apple-crypto --example interop
swift rust/quic/tests/interop/oracle.swift rust/quic/target/release/examples/interop     # gate 4 interop oracle
cargo run --release --manifest-path rust/quic/Cargo.toml --example floor -- recv 47300 &   # gate 1
cargo run --release --manifest-path rust/quic/Cargo.toml --example floor -- send 127.0.0.1:47300
```
