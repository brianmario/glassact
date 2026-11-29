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
- **Asymmetric crypto stays Apple's**, through callbacks the Swift side provides: P-256 ECDH, and
  ECDSA signing with the Secure Enclave key (it can't leave Security.framework), and verifying.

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
3. **The relay matrix** (`spikes/ncspike-2026-11-26`, `run-pair.sh` / `vm-matrix.sh`), interleaved
   with two tunnels, on an idle Mac. Win, at 1 % and 3 % loss, 10 ms each way, 50 MB/s offered:
   - control median within 2× of two tunnels' (≤ ~50 ms), p95 ≤ 150 ms;
   - datagrams on time no worse than two tunnels' (so control doesn't win by starving pixels);
   - the video stream's 8 MiB completes;
   - Host CPU per datagram no worse than gate 1's.
4. **Only if gate 3 wins:** the TLS 1.3 handshake (mutual, P-256, the self-signed certificates and
   SPKI key IDs of §13), Apple's QUIC as the interop oracle both ways, then `GlassActTransport`
   wiring, and how a one-connection session is negotiated (a new ALPN, or a caps bit: the owner's
   sign-off first, AGENTS.md).

Left out until gate 4 at least: Retry, connection migration, key update, PMTU discovery, 0-RTT,
version negotiation beyond v1.

## Rules

As `rust/av1`'s: std only, no crates; safe Rust by default, with `unsafe` for SIMD intrinsics and
the C API, each block with a `// SAFETY:` comment; a scalar reference for every SIMD path, held to it
by a test; no per-packet heap allocation (buffers live in long-lived structs); `cargo fmt`
(max_width 120) and `cargo clippy --release`. Crypto is held to published vectors (RFC 9001
Appendix A, RFC 4231, NIST GCM) and to CryptoKit on random inputs.

If this crate is ever linked into the package, it can't be a second Rust static library next to
`libglassact_av1.a`: two Rust staticlibs in one binary each carry std and collide. It would become
a path dependency of one umbrella staticlib instead.

## Building and testing

```sh
cargo test --release --manifest-path rust/quic/Cargo.toml
cargo run --release --manifest-path rust/quic/Cargo.toml --example floor -- recv 47300 &   # gate 1
cargo run --release --manifest-path rust/quic/Cargo.toml --example floor -- send 127.0.0.1:47300
```
