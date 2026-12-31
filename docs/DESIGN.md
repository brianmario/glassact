# Glass Act — Design

How Glass Act works, as built. Code comments cite this document by section
(`§3.5`, `§8.8`…), so **keep the section numbers stable**: add new
subsections rather than renumbering. When the code and this document
disagree, the code wins. Fix this document in the same change.

Measurements and the reasons for each choice live in
[`BENCHMARKS.md`](../BENCHMARKS.md), which this document points into by
section title. Open work is in GitHub issues.

---

## 0. What this is

Glass Act is a **state-synchronization system, not a video streamer**:
- The Host has the real screen. The Viewer holds a replica, the **canvas**: a grid
  of 64×64 tiles, each a last-writer-wins register stamped with the sequence
  number that wrote it.
- Static and text content travels as **absolute, lossless tile records** in
  datagrams small enough to survive a lossy network. Records may arrive late,
  out of order, duplicated or never, and the canvas still converges.
- Loss is repaired by **re-encoding the current content**, never by
  retransmitting stale pixels.
- Motion-heavy content (scrolling pages, video, window drags) is sent as
  **hardware HEVC** on a separate reliable stream and drawn as an **overlay**
  above the canvas. Each tile hands back to lossless records once it goes still.
  The overlay never writes into the canvas.

There are no keyframes or timestamps in the scheduling sense, and no
container. QUIC provides the framing, and the compositor provides the clock.

---

## 1. Invariants

These are frozen. Each one has a named `INV_*` test, and a failing invariant
test blocks merge. Several carry extensions, spelled out here, so the rule
a test checks is the rule in this document.

- **INV-1 Absolute or pinned payloads.** No tile record depends on
  *unspecified* prior content:
  - RAW, LZ4, LZBITMAP and WEBPL fully define the tile.
  - DELTA (0x0B) and CACHE REF (0x07) do refer to earlier content, but only to
    content that was ACK-confirmed. They also carry a hash of it, and the viewer
    refuses (and NACKs) on a mismatch (§4.8).
  - HEVC video predicts across frames, but it sits outside the canvas (§4.6).
- **INV-2 Per-tile LWW.** The viewer stores a `seq` per tile. A record applies
  iff its `frame_seq` is `newer` (§3.6) than the tile's seq. Batches are never
  dropped whole; the check is per tile. Extensions:
  - Reassembled fragments are re-checked against LWW when they complete.
  - Video stamps are LWW-gated but don't advance `tileSeq`, so a record with
    the same seq wins the tie.
  - Cache slots are LWW by seq of their own; a STORE stores even when its
    apply loses LWW.
- **INV-3 ACK-gated references.** The encoder only predicts from state the
  viewer has ACKed: the shadow map, DELTA bases, scroll sources and cache REF
  targets all require the tile to be settled (ACKed, nothing in flight).
  - The one exception is scroll promotion. It is speculative, and the
    SCROLL_ACK digest verifies it afterwards (§4.8).
- **INV-4 Newest wins, never queue.** With ≥ 2 batches open, or the pacer
  holding > 20 ms of data, the host skips the capture.
  - The skipped capture's dirty rects carry forward (`missedDirty`), so the
    damage still qualifies next tick.
  - The same rule appears elsewhere: video frames are submitted newest-wins,
    and a deferred tile is never queued; it re-qualifies against the current
    frame.
- **INV-5 Reliability is for state, not pixels.** Tile records ride datagrams
  and are never retransmitted. Reliable streams carry control (including
  SCROLL) and the video stream (HEVC, keyframes, lossy first paints), whose
  content is superseded rather than repaired.
  - A timed-out tile goes **cold** (`ackedHash = 0`) and is repainted from the
    current capture.
- **INV-6 Parser safety.** Every wire parse uses checked reads. Malformed
  input never crashes, over-reads or allocates without bound. Datagrams,
  control, video, claims, window lists, cache and DELTA payloads are all
  fuzzed.
  - Past the parser, WebP decoding runs in Glass Act's own Rust decoder
    (`rust/webp`, `#![forbid(unsafe_code)]` for all container, bitstream,
    entropy and transform orchestration, audited NEON/SSE2 SIMD kernels
    tested against scalar references, and a `catch_unwind` C ABI). It is
    fuzzed with mutated real WEBPL tiles, lossy VP8 payloads and striped
    keyframes (`WebPDecodeFuzzTests`, `RustWebPTests`). A decode either fails
    or fills exactly the expected rect, and never writes outside it.
  - So is Glass Act's own AV1 decoder (`rust/av1`'s `decoder`, the
    Viewer's AV1 where VideoToolbox has none, §4.6): truncated, bit-flipped,
    overwritten and random temporal units of real streams, random OBU
    structures, reordering and resets (`hostile_input`, 7,200 cases in
    `cargo test --release`; `hostile_input_long`, 270,000). Every decoded
    frame is checked against the parser and the writer's reconstruction, and
    the decoder is capped at the region's size before it allocates
    (`decoder_cap.rs`). Anything outside the writer's toolset is refused.
  - So is Glass Act's own Opus codec (`rust/opus`, `#![forbid(unsafe_code)]`
    for packet framing, range coding, SILK fixed-point decoder/PLC/resampler,
    Hybrid redundancy framing, CELT PVQ/MDCT/pitch decoder, and CELT encoder,
    audited NEON/SSE2 SIMD kernels tested against scalar references, and a
    `catch_unwind` C ABI). `RustOpusDecoder` is fuzzed with mutated and random
    packets across all 32 TOC configs (SILK, Hybrid, and CELT;
    `opus_decoder_hostile_input_all_modes_bounded_and_finite`, `RustOpusTests`)
    and rejects malformed packets cleanly.
  - So is Glass Act's GPU-native `GSC4` screen video decoder (`rust/gpu-codec`,
    `MetalDecoderSession` and bit-exact CPU `DecoderSession`, `GlassActGSCC` /
    `GSCRegionDecoder`, §3.7, §4.6): `VIDEO_START` validates the 8-byte `gscC`
    record (`"GSC4" | 1 | 8 | flags | 0`), creates a region-size-capped session
    (`new_capped`) that rejects any frame header whose `(width, height)` differs
    from `VIDEO_START`'s region before allocating DPB buffers, wraps every C ABI
    entry point in `std::panic::catch_unwind`, and is fuzzed with dimension
    bombs, inter-before-key frames, truncated/bit-flipped rANS strips, and stream
    resets (`GSCVideoTests`, `rust/gpu-codec` hostile-input tests).
- **INV-7 No allocation / no ARC in per-frame tile paths** (§8). These
  exceptions are known and documented:
  - `DispatchQueue.concurrentPerform` makes ~4 internal GCD allocations per
    parallel tile-encode or keyframe-stripe fan-out.
  - Region and keyframe buffers are allocated when they form.
  - One `Data` is created per datagram, and per control frame, at the
    transport boundary.
  - Host-side per-batch control parsing (`ACK`, `SCROLL_ACK`, `DELTA_NACK`)
    decodes into reused buffers (`ControlFrames.decode*`) with zero steady-state
    allocations.
  - Both WebP encode — lossless VP8L tiles/keyframes and lossy VP8 first
    paints (`HostEngine.EncodeWorker` / `kfWebpEncoders`) — and decode
    (`ViewerEngine` / `KeyframeApplier`) reuse dedicated `rust/webp` instances
    with zero steady-state heap allocations.
  - Opus encode and decode (`RustOpusEncoder` / `RustOpusDecoder` via
    `rust/opus`, covering CELT, SILK, Hybrid, and PLC) reuse fixed per-instance
    scratch buffers with zero steady-state heap allocations
    (`RustOpusTests.INV_7_zeroSteadyStateAllocationsOnEncodeAndDecode`).
  - `GSC4` video encode and decode (`rust/gpu-codec`, `GSCRegionEncoder` /
    `GSCRegionDecoder`) preallocate DPB/pool `MTLBuffer`s, rANS strip scratch
    (`FastRansState::deserialize_into`, `segs_scratch`), and a 3-slot
    `16_384`-byte page-aligned zero-copy input ring (`newBufferWithBytesNoCopy`)
    plus flat change-history bitmaps with zero steady-state Rust or pixel heap
    allocations (`CountingAlloc` in `rust/gpu-codec`, `GSCVideoTests`).
- **INV-8 Canvas is exactly-as-coded.** Nothing filters the canvas. Video and
  the cursor composite at present time from separate buffers.
  - Transient lossy paints (the cold-start first paint) do write
    the canvas. They write it as coded, never advance `tileSeq`, and are
    always overwritten by lossless records.
- **INV-9 One in-flight slot per tile.** A tile is in flight in at most one
  send. Re-sending overwrites the slot (`TileLedger`), and stale ACKs or
  timeouts for older sends are ignored.
  - Keyframes take slots. SCROLL clears the slots in its rect. A DELTA_NACK
    clears the slot under the seq guard.
- **INV-10 Idle = zero bytes.** No change → no tile datagrams. The traffic that
  remains on an idle session:
  - PING at 1 Hz and the viewer's 100 ms re-ACK of the newest batch;
  - a single re-sharpen sync frame when a video region goes quiet;
  - QUIC's own keepalive.

**Tests** (`Tests/CoreTests/InvariantTests.swift` unless noted):
- `INV_1_absolutePayloads`, `INV_1_absolutePayloads_parallelHashPath`
- `INV_2_perTileLWW`
- `INV_3_ackGatedReferences`
- `INV_4_newestWinsNeverQueue`, `INV_4_droppedCaptureDamageStillRequalifies`
- `INV_5_reliabilityForStateNotPixels`
- `INV_6_parserSafetyEngineLevel`, plus `INV_6_mutatedRealPayloadsNeverCrashTheViewer`
  in `EngineFuzzTests.swift`, the `INV_6_mutated*` decoder fuzz in
  `Tests/CodecTests/WebPDecodeFuzzTests.swift` and
  `INV_6_mutatedStripedKeyframesApplyExactlyOrDropCleanly` in
  `KeyframeDecodeFuzzTests.swift` (100× iterations under `just test-exhaustive`)
- `INV_7_noPerFrameArenaGrowth`, plus
  `INV_7_steadyStateScrollTickAllocatesOnlyTheControlFrame` and
  `INV_7_hostControlParsingAllocatesNothing` in `ScrollAllocationTests.swift`
- `INV_8_canvasExactlyAsCoded`
- `INV_9_oneInflightSlotPerTile`, plus `INV_9_staleAckAndStaleTimeoutAreIgnored`
  in `TileLedgerTests.swift`
- `INV_10_idleZeroBytes`

---

## 2. Architecture

```
HOST                                          VIEWER
ScreenCaptureKit                              present (CAMetalLayer or IOSurface flip pool)
   │ CMSampleBuffer + dirtyRects                 ▲ display link; main only flips
   ▼                                             │
latest-frame slot (newest wins)               compose canvas ⊕ video overlay ⊕ cursor
   ▼ encodeQueue (.userInteractive)              ▲ applyQueue (.userInteractive)
hash vs shadow → qualify → governor           Canvas (BGRA + per-tile seq)
   ├─ tile encode (RAW/LZ4/LZBITMAP/VP8L/WEBP/  ▲          ▲            ▲
   │   DELTA/CACHE) → pack ── QUIC datagrams ───┘          │            │
   ├─ SCROLL ─────────────── QUIC control ──────────────────┘            │
   └─ video region (VT HEVC) / keyframes ── QUIC video stream ── overlay ┘
TileLedger / batches ◄────── QUIC control ─── ACK, NACKs, SCROLL_ACK, PONG
```

**Concurrency** (§8.8):
- `HostEngine` and `ViewerEngine` are plain `final class`es, confined to their
  serial queues and marked `@unchecked Sendable`, with a doc comment that names
  the queue.
- **No actors or async/await in the capture→present pixel path.**
- Parallel work inside a tick (hashing, per-tile encode, VP8L stripes) fans out
  with `DispatchQueue.concurrentPerform` over disjoint per-tile writes, and the
  tick stays synchronous.
- Actors are fine in the control plane: apps, sessions, the agent driver.

**Modules** (§9):
- `GlassActWire` (bytes) → `GlassActCodec` (tile codecs, hash) →
  `GlassActCore` (engines) → `GlassActTransport` (QUIC, identity) →
  `GlassActSession` (viewer session, agents).
- `GlassActShare` (on `GlassActCore`) is the sharing side: capture and its
  recovery so far (§4.1). The rest of what the Host app does to share
  (geometry, input, session lifecycle) moves there in steps (#42).
- The apps are thin shells over these modules.

---

## 3. Wire format (`WireVersion.current = 4`)

- All integers are little-endian.
- `varint` = unsigned LEB128, ≤ 4 bytes, so values are < 2²⁸. The reader accepts
  overlong encodings that are in range; the writer is canonical and traps
  out of range.
- The version is checked as an **exact match**: the datagram header nibble,
  HELLO and HELLO_OK. It counts deliberate breaks only, which should be very
  rare; v4 is the first released protocol (26.10.0).
- Everything else is additive, so different releases work together (§12):
  new message types, caps bits (§3.8), INPUT kinds and tile opcodes, and
  fields appended to a fixed-layout message.

### 3.1 Geometry

- `tile = 64`, `cols = ceil(w/64)`, `rows = ceil(h/64)`,
  `tile_idx = row*cols + col` (u16). Width and height are 1…8192.
- Edge tiles crop: `tw = min(64, w − col*64)`, `th = min(64, h − row*64)`.
- RAW tile content is `th` rows × `tw*4` bytes of BGRA, tightly packed (no stride).
  This is also the canonical byte order for hashing (§4.5).
- Reference sizes:
  - 4K (3840×2160) is 60×34 = 2040 tiles.
  - 5K (5120×2880, the usual dev geometry) is 3600 tiles.
  - A full RAW tile is 16,384 B.

### 3.2 Pixel format

- `pixfmt = 1` (`PixelFormat.bgra8sRGB`): 8-bit BGRA (4 B/px). Uses sRGB by
  default, or Display P3 when both peers negotiate `WireCaps.colorP3` (§3.8) —
  zero bandwidth overhead over sRGB.
- `pixfmt = 2` (`PixelFormat.rgb10a2`): 10-bit `RGB10A2` (`'l10r'`,
  `kCVPixelFormatType_ARGB2101010LEPacked`, little-endian `A[31:30] R[29:20]
  G[19:10] B[9:0]`, 4 B/px). Requires `WireCaps.colorP3 | WireCaps.color10Bit`
  for Display P3 SDR, or `WireCaps.colorP3 | WireCaps.color10Bit |
  WireCaps.colorHDR` for Display P3 PQ HDR (`CGColorSpace.displayP3_PQ`,
  SMPTE ST 2084 with Apple's 203-nit canonical SDR reference white).
- Value `3` (`RGBA16F`) is reserved.

The Host's initial pre-finalization `HELLO` always carries `pixfmt = 1` (with
the Host's offered color capability bits in `caps`) so older Viewers that only
accept `pixfmt = 1` never fail the handshake (§12). If the Viewer's `HELLO_OK`
negotiates a color upgrade (`p3_8`, `p3_10`, or `p3HDR10`), the Host switches
capture and re-offers a finalized `HELLO` (`geometryFinal`) with the active
`pixfmt` and exact `ColorMode.requiredCaps`.

### 3.3 Datagrams

**Tile header** (17 bytes)

| off | field | type | notes |
|---|---|---|---|
| 0 | ver_flags | u8 | high nibble = wire version; low nibble reserved (written 0, ignored) |
| 1 | frame_seq | u32 | batch id, increments per batch |
| 5 | dgram_idx | u16 | 0-based, `< dgram_cnt` |
| 7 | dgram_cnt | u16 | ≥ 1 |
| 9 | capture_ts_us | u64 | µs; telemetry only |

**Audio datagrams** use a separate header and one complete encoded
packet. The entire datagram must fit both the transport limit and 1,200
bytes. All multi-byte fields are little-endian. Compact 10 ms framing uses
the 10-byte `0x41` header:

| off | field | type | notes |
|---|---|---|---|
| 0 | ver_flags | u8 | `0x41` for compact v4 audio |
| 1 | sequence | u32 | starts at zero within a generation, advances per encoded block |
| 5 | generation | u16 | advances on restart, codec/duration switch or return from suppressed silence |
| 7 | zero | u16 | invalid tile count, including for legacy readers that ignore the low flag bits |
| 9 | codec_id | u8 | active codec (`1` Opus 2.0, `2` Opus 5.1, `3` Opus 7.1, `0` invalid) |
| 10 | payload | bytes | nonempty (≤ 1,190 B), bounded and checked by the selected decoder |

When both peers negotiate `WireCaps.systemAudio` and a common `audioCodecs` bit
(§3.8), the Host sends **extended audio datagrams** (`0x42`, 20-byte header)
carrying optional 5 ms framing flags, optional piggybacked low-bitrate CELT
redundancy (`RED`) blocks, and Host monotonic capture timestamps for shared A/V sync (§5):

| off | field | type | notes |
|---|---|---|---|
| 0 | ver_flags | u8 | `0x42` for v4 extended audio |
| 1 | sequence | u32 | starts at zero within a generation, advances per encoded block |
| 5 | generation | u16 | advances on restart, codec/duration switch or return from suppressed silence |
| 7 | zero | u16 | invalid tile count so tile parsers reject it |
| 9 | codec_id | u8 | active codec (`1` stereo, `2` 5.1, `3` 7.1) |
| 10 | flags | u8 | bit 0: `frameDuration5ms` (`0` = 10 ms / 480 frames, `1` = 5 ms / 240 frames); bit 1: `hasRedundancy` (piggybacked CELT `RED`); bit 2: `redStereoFallback` (RED blocks are 2.0 stereo downmix for 5.1/7.1, valid only with bit 1); bits 3–7 reserved 0 |
| 11 | red_count | u8 | `0` when `hasRedundancy == 0`; `1–2` piggybacked RED block count when `hasRedundancy == 1` |
| 12 | capture_ts_us | u64 | Host monotonic capture timestamp (µs; `0` if unavailable) |
| 20 | [red_blocks] | bytes | Present only when `hasRedundancy == 1`: `red_count` blocks of `{offset u8 (1–8), len u8 (≥ 2), celt_bytes[len]}` covering `sequence - offset` |
| … | payload | bytes | primary Opus payload, nonempty (combined datagram ≤ 1,200 B), bounded and checked by the selected decoder |

When adaptive FEC activates under packet loss (§4.1), the Host also sends
**audio FEC parity datagrams** (`0x43`, 16-byte header) covering `group_count`
media packets at spacing `stride` (`base_sequence + k * stride` for `0 ≤ k < group_count`):

| off | field | type | notes |
|---|---|---|---|
| 0 | ver_flags | u8 | `0x43` for v4 audio strided XOR parity |
| 1 | base_sequence | u32 | sequence of the first covered media packet |
| 5 | generation | u16 | matches covered media generation |
| 7 | zero | u16 | invalid tile count so tile parsers reject it |
| 9 | codec_id | u8 | active codec ID |
| 10 | flags | u16 | bit 0: `frameDuration5ms`; bits 1–15 reserved 0 |
| 12 | group_count | u8 | `1–8` media packets XOR'd into this parity |
| 13 | stride | u8 | `1–4` sequence step (`K=2, S=2` recovers isolated and 2-packet bursts) |
| 14 | length_xor | u16 | XOR of covered media payload byte lengths (exact VBR length recovery) |
| 16 | parity_payload | bytes | nonempty (≤ 1,184 B), bytewise XOR of zero-padded media payloads |

The Viewer recognizes audio (`0x41` / `0x42` / `0x43`) before processing tiles.
Audio has no tile ACKs, fragmentation or retransmission and contributes no
bytes to the tile delivery estimate. The packet carries the codec ID even after
a switch so the first packet can be lost. On a clean LAN, FEC stays `.off`,
emits zero `0x43` packets, and sets `hasRedundancy = 0` (0 % overhead).

**Tile records**, repeated until the datagram ends:

`opcode u8 (≠0) | tile_idx u16 | frag_idx u8 | frag_cnt u8 (≥1, idx<cnt) | len varint | payload`

**Parsing:**
- The parse is atomic: the whole datagram is validated before any record is
  delivered, and a malformed datagram is dropped whole.
- Records never span datagrams.
- The viewer rejects any record payload over 16,400 B.

**Budget:**
- The budget is `min(max − 32, 1200)` and is re-read from
  `transport.maxDatagramSize` every tick. Below 1024 it is invalid.
- QUIC requests a 1400-byte datagram frame, so in practice the budget is 1200.
- A fragment carries at most `budget − 25` bytes of payload.

**Fragmentation:**
- A tile's logical payload is split into ≤ 255 fragments. The logical payload
  is the CACHE/DELTA prefix plus the body.
- A batch is ≤ 65,535 datagrams; the host stops admitting tiles 256 short of that.

**Reassembly** (`TileReassembler`):
- All-or-nothing per (tile, seq), one slot per tile.
- A newer seq replaces a partial. A `frag_cnt` mismatch rejects the tile.
- Duplicates are ignored. A partial expires after 250 ms. The total is bounded.

### 3.4 Tile opcodes

| op | name | payload |
|---|---|---|
| 0x01 | RAW | cropped canvas pixels (§3.1, §3.2: BGRA8 or RGB10A2, 4 B/px) |
| 0x02 | LZ4 | Apple Compression `COMPRESSION_LZ4` (framed) of RAW |
| 0x07 | CACHE | `sub=0 STORE_APPLY {slot u16, inner u8, inner…}`: apply, and store in `cache[slot]`; `sub=1 REF {slot u16, contentHash u64}` (11 B): tile := cache[slot] if its hash matches |
| 0x09 | LZBITMAP | `COMPRESSION_LZBITMAP` of RAW |
| 0x0A | WEBPL | VP8L lossless (`exact = 1`, encoded by `rust/webp` on CPU or `MetalVP8LTileEncoder` on Apple-silicon GPU; decoded by `rust/webp`) of RAW |
| 0x0B | DELTA | `mode u8, baseHash u64, [x,y,w,h u8 if mode 1], inner u8, inner…`. Mode 0 = whole-tile XOR against the base; mode 1 = an absolute sub-rect. The viewer applies it only if its tile hashes to `baseHash`, else it NACKs |
| 0x0C | WEBP | VP8 lossy (`rust/webp`, single-pass fast mode) of RAW — transient paint for actively churning tiles when no video region can form (§4.3). Sent only to viewers advertising `lossyTiles` (§3.8) in 8-bit modes; advances `tileSeq` under LWW and is overwritten by a lossless record once the tile holds still (INV-8) |
| 0x0D | WEBPL10 | `{lsbMode u8, msbLen varint, msbVP8L[msbLen], lsbData…}` — 8+2 bit-split lossless VP8L for 10-bit `'l10r'` (`RGB10A2`, `pixfmt = 2`) tiles and sub-rects (§4.3). MSB8 BGRA (`B8 = b10 >> 2`, `G8 = g10 >> 2`, `R8 = r10 >> 2`, `A8 = 0xFC \| a2`) is encoded as RFC 9649 `exact = 1` VP8L (`rust/webp` CPU or `MetalVP8LTileEncoder` `pixelMode = 1` on Apple-silicon GPU); 6-bit RGB LSBs `((r10 & 3) << 4) \| ((g10 & 3) << 2) \| (b10 & 3)` follow per `WebPL10LSBMode`: `0` = `const` (1 B `0...63`), `1` = `packed6Raw` (`(px × 6 + 7) / 8` B, 4 px → 3 LE bytes), `2` = `packed6LZ4`, `3` = `packed6LZBITMAP`, `4` = `msbTop2` (0 B: every pixel satisfies `c10 == (c8 << 2) \| (c8 >> 6)`). Sent only in 10-bit/HDR sessions (`WireCaps.color10Bit`, §3.8); rejected in 8-bit modes |

- **Inner opcodes** (inside DELTA and CACHE STORE) are one of 0x01, 0x02, 0x09, 0x0A or 0x0D (`0x0C WEBP` is never valid as an inner opcode).
- **Cache** has 4096 slots on each end. The host allocates slots.
- **Reserved, never reuse:** `0x03 COPY`, `0x04 PALETTE`, `0x05 DCT`,
  `0x06 REFINE`, `0x08 VIDEO_REGION`. Scroll is a control TLV (§3.5) and
  video has its own stream (§3.7).
- **Invalid:** `0x00`. Opcodes 0x0E+ are unassigned, and the viewer skips
  opcodes it doesn't know.
- **SKIP** is the absence of a record.

### 3.5 Control stream

**Framing:** reliable and ordered, as TLVs `{type u8, len varint, body}`.
- A body is at most 1 MiB. Bytes after the fields a receiver knows are
  ignored, so a newer peer may append fields; releases before 26.10.2
  reject them, so an appended field still needs a caps bit (§12).
- Unknown types with a valid length are skipped.
- Any malformed frame latches the stream, and the connection is torn down.

| type | name | dir | body |
|---|---|---|---|
| 0x01 | HELLO | H→V | ver u8, w u16, h u16, tile u8, pixfmt u8, caps u32. The host speaks first; re-sent in-session on a geometry change |
| 0x02 | HELLO_OK | V→H | ver u8, caps u32, geoMode u8 (0–4), geoW u16, geoH u16, geoScale u8 |
| 0x03 | ACK | V→H | frameSeq u32, dgramCnt u16, bitmap[ceil(cnt/8)] (bit set = received) |
| 0x04 | PING | H→V | nonce u64, tUS u64 (the host also answers a PING) |
| 0x05 | PONG | V→H | nonce u64, tUS u64, recvTUS u64 |
| 0x06 | SCROLL | H→V | frameSeq u32, x, y, w, h u16, dx, dy i16 |
| 0x07 | SCROLL_ACK | V→H | frameSeq u32, cnt u16, skipped u16×cnt, digest u64 |
| 0x08 | PAUSE_HINT | V→H | paused u8 (0 resume, 1 pause; §4.10) |
| 0x09 | KEYFRAME_ACK | V→H | seq u32 |
| 0x0A | DELTA_NACK | V→H | frameSeq u32, cnt u16, tiles u16×cnt. Also used for any received-but-unapplied record (§5) |
| 0x0B | CURSOR_POS | H→V | x u16, y u16, visible u8 |
| 0x0C | CURSOR_IMAGE | H→V | w, h u16 (1–512), hotX, hotY u16, scale u8 (1–4), bgra |
| 0x0D | RESIZE | V→H | mode u8 (1, 2, 4), w u16, h u16, scale u8 |
| 0x0E | INPUT | V→H | kind u8, x u16, y u16, a i32, b i32 (§3.8) |
| 0x0F | CLIPBOARD | both | format u8 (1 = UTF-8), data |
| 0x10 | QUALITY | V→H | presentedScalePct u8, floor u8 (0 automatic, 1–3 keep high/medium/low), preferSharpness u8 (0 balanced, 1 prefer sharpness, 2 prefer smooth motion; 2 only to a host with caps bit 3) |
| 0x11 | WINDOW_LIST | H→V | count u16, then per window: id u32, app, title, thumbFmt u8, thumbW, thumbH u16, thumb |
| 0x12 | WINDOW_SELECT | V→H | windowID u32 (0 = full display) |
| 0x13 | WINDOW_CONTROL | V→H | action u8 (1 fullscreen, 2 resize, 3 end), w u16, h u16 |
| 0x14 | VIEWER_LOG | V→H | nameLen u8, name, offset u32, total u32 (≤ 16 MiB), data (≤ 64 KiB) |
| 0x15 | TEXT_INPUT | V→H | UTF-8, 1–4096 B |
| 0x16 | AGENT_STATE | V→H | active u8, len u8, label |
| 0x17 | UI_TREE_REQUEST | V→H | requestID u32, windowID u32, maxNodes u16 |
| 0x18 | UI_TREE | H→V | requestID u32, status u8, json |
| 0x19 | AGENT_SCOPE | H→V | control u8, len u8, reason |
| 0x1A | VIEWER_INFO | V→H | UTF-8 machine name, 1–64 B |
| 0x1B | SYNC_REQUEST | V→H | region u8, generation u32. The viewer can't decode that region and asks for a sync frame (§4.6, §5) |
| 0x1C | RECEIVED | V→H | bytes u64, tUS u64: datagram and video-stream bytes received this session, at the viewer's clock. Sent only to a host advertising `deliveryReports` (§3.8), at most every 250 ms, and only when the count changed (§4.9) |
| 0x1D | HOST_NOTICE | H→V | code u8 (`HostNotice`: 0 none, 1 the host's session is off the screen, 2 the host's screen is locked). Sent on a change, and at the handshake while one is in force. Viewers ignore codes they don't know |
| 0x1E | VIEWER_BYE | V→H | reason u8 (`ViewerBye`: 1 its user disconnected or closed the window, 2 its user quit, 3 nothing from the host, redialing, 4 the session failed at the viewer, redialing). The control stream's last message: the viewer then ends the stream and gives the host 1 s to hang up before closing (a quitting Viewer waits that long). Hosts treat codes they don't know as no goodbye |
| 0x1F | HOST_DISPLAY | H→V | width u16, height u16: the pixel size of the display the host shares, its current mode's. Sent at the handshake and on a change, only to a viewer whose HELLO_OK carries `hostDisplaySize` (§3.8), never in single-window mode. The viewer shows it beside its picture's size where they differ (Scale Down, a halved capture). Display only |
| 0x20 | AUDIO_CONFIG | V→H | bitrateBPS u32 (`0` = layout default, else clamped to layout bounds), frameDuration u8 (`0` = 10 ms, `1` = 5 ms), fecMode u8 (`0` = automatic, `1` = off, `2` = on), reserved u16 (`0`). Fixed 8 B. Sent at handshake and on live Viewer menu changes only when `systemAudio` and a common `audioCodecs` bit (§3.8) are negotiated; preserved across in-session geometry rebuilds |
| 0x21 | AUDIO_FEEDBACK | V→H | generation u16, lossPermille u16 (pre-FEC true network loss), unrecoveredPermille u16 (post-FEC concealments), jitterUS u32, playoutDelayUS u32. Fixed 14 B. Sent only while audio is actively playing (2 Hz steady, 100 ms fast trigger on loss; zero idle traffic, INV-10) when `systemAudio` and a common `audioCodecs` bit (§3.8) are negotiated |
| 0x22 | DIAGNOSTICS_COLLECT | H→V | requestID u32 (`≥ 1`). Fixed 4 B. Asks a `diagnosticsBundle` (§3.8) Viewer to flush `SessionLog`, upload `viewer-snapshot.json`, single-host 24 h logs, and crash reports via `VIEWER_LOG` (`0x14`), and answer with `DIAGNOSTICS_BUNDLE` echoing `requestID` (§13) |
| 0x23 | DIAGNOSTICS_BUNDLE | V→H | requestID u32 (`0` = Viewer-initiated trigger, `≥ 1` = answering `DIAGNOSTICS_COLLECT`), count u8 (`0–32`), then `count` × (nameLen u8, bare safe filename UTF-8). Asks the Host to assemble a unified `.zip` diagnostics bundle incorporating `files` (§13) |
| 0x24 | DIAGNOSTICS_RESULT | H→V | requestID u32, status u8 (`DiagnosticsStatus`: `0` ok, `1` busy, `2` failed; unknown codes treated as non-fatal failures per §12), msgLen u8 (`0–160`), message UTF-8 (on `ok`, the saved `.zip` filename on the Host, §13) |
| 0x25 | HOST_ENDPOINTS | H→V | count u8 (`0–16`), then `count` × (kind u8: `0` other, `1` direct LAN, `2` Tailscale; port u16 (`1–65535`); hostLen u8 (`1–253`); host UTF-8 free of ASCII control/whitespace). Sent once after `HELLO_OK` and whenever the Host's active `utun*` / physical LAN addresses change (`INV-10`), only when both peers negotiated `hostEndpoints` (§3.8, §6); keeps Tailnet IPs off unauthenticated local mDNS TXT |
| 0x60 | DISPLAY_LIST | H→V | count u8, then each display: id u32, name (varint length + UTF-8), x i32, y i32 (global points), width u16, height u16 (points), pixelsPerPoint×100 u16, rotation u16 (degrees), flags u8 (1 main, 2 shown now), thumbFormat u8 (as WINDOW_LIST's, ≤ 2), thumbWidth u16, thumbHeight u16, thumb (varint length + bytes). Sent on DISPLAY_SELECT 0 and again when displays change, to a viewer that asked (§4.10 display choice) |
| 0x61 | DISPLAY_SELECT | V→H | displayID u32 (0 = send DISPLAY_LIST), placePointer u8 (0/1), pointerX i32, pointerY i32 (global points). Share that display, in session; with placePointer, put the pointer there, clamped inside it. Only to a host whose HELLO carries `displayList` (§3.8) |
| 0x62 | DISPLAY_SELECTED | H→V | requestedID u32, status u8 (0 ok, 1 not offered, 2 not now, 3 failed; 255 is the viewer's own "connection lost", never sent), displayID u32 (now shared; on a refusal the one still shared), x i32, y i32, width u16, height u16 (its place, points), pictureWidth u16, pictureHeight u16 (the picture sent, pixels), pointerPlaced u8, pointerX i32, pointerY i32. The answer to each DISPLAY_SELECT but 0, once the new session runs |
| 0x64 | TEXT_FOCUS | H→V | hasText u8 (0/1), fieldX i32, fieldY i32, fieldW u16, fieldH u16, caretX i32, caretY i32, caretW u16, caretH u16 (fixed 25 B, global points, numbers only; never text content). Sent on focus changes to a controlling full-display viewer while unlocked, on console, and unpaused (§4.10 text focus) |
| 0x65 | DISPLAY_SNAPSHOT_REQUEST | V→H | maxSide u16: long side in pixels (clamped to 64–960 by the host). Ask for a fresh still of every offered physical display (§4.10 overview snapshots) |
| 0x66 | DISPLAY_SNAPSHOT | H→V | displayID u32, format u8 (`WindowThumbFormat`: 1 lossy WebP, 2 AVIF, 3 JPEG), width u16, height u16, bytes (varint length + image). One display's still, sent in answer to DISPLAY_SNAPSHOT_REQUEST (§4.10) |
| 0x67 | UNLOCK_TYPE | V→H | len varint (1–256), UTF-8 Mac login password bytes. Typed with Return only when the session is on console, still locked, and owned by an approved controlling human viewer (never agents or View Only; rate-limited; never logged or stored, §4.10 remote unlock) |
| 0x68 | UNLOCK_STATE | H→V | state u8 (`UnlockState`: 0 available — sent once after handshake for eligible human viewers, 1 typed, 2 notLocked, 3 failed). The host's answer to UNLOCK_TYPE (§4.10 remote unlock) |

**Cadence:**
- **ACKs:**
  - A completion ACK is sent when a batch completes.
  - A partial ACK is sent 8 ms after a batch's first datagram (with the same
    minimum gap between partials).
  - Every 100 ms the newest batch is re-ACKed as a keepalive. Every active
    incomplete batch is re-ACKed too, so the stragglers of an older open batch
    don't force a timeout.
  - The tracker has 4 slots, each expiring after 5 s.
  - NACKs precede their batch's ACK on the ordered stream.
- **PING/PONG:** the host PINGs at 1 Hz and keeps SRTT as an EWMA with α = 0.125.
- **Fast paths:** the hot frames (ACK, the NACKs, SCROLL_ACK, KEYFRAME_ACK and
  PONG) are built without allocating (`ControlFrames.swift`). They encode to
  the same bytes as `ControlMessage.encoded()`.

### 3.6 Sequence arithmetic

u32, wraparound-safe: `newer(a,b) := a != b && (a &- b) < 0x8000_0000`.
Every seq in the system uses this: batches, scrolls, keyframes, video stamps
and cache slots.

### 3.7 Video stream

The video stream is opened by the host inside the control QUIC group. It starts
with a single preamble byte `0x56` ('V'), then carries TLVs framed as in §3.5.
- A body is at most 8 MiB.
- A newer video stream replaces the old one (`onVideoReset`). When an oversized
  in-flight video frame blows its delivery time budget on a thin or stalled link
  (§4.6), the host actively truncates the unsent tail with QUIC `RESET_STREAM`
  (`error = 1`, `abortVideoStream()`) and opens a replacement `'V'` stream under
  a new region `generation` without dropping the session.

| type | name | body |
|---|---|---|
| 0x01 | START | region u8, generation u32, x, y, w, h u16, codec u8, cfgLen varint, config (hvcC / av1C / gscC) |
| 0x02 | FRAME | region u8, generation u32, seq u32, sync u8, captureUS u64, claimsMode u8, [claims], data |
| 0x03 | STOP | region u8, generation u32, reveal bitmap (may be empty) |
| 0x04 | KEYFRAME | seq u32, x, y, w, h u16, codec u8, stripeCount u8, stripes × (len varint, bytes) |
| 0x05 | REVEAL | region u8, generation u32, tile bitmap |

**Claims** say which tiles a frame changed:
- `claimsMode 0` means all tiles.
- `claimsMode 1` means runs: `n varint`, then n pairs of `(gap varint, count varint ≥ 1)`.
  The runs are region-relative and row-major over the region's tile box.

**Bitmaps** have one bit per tile over the session grid: bit t lives in
byte t/8, LSB first. Missing trailing bytes count as 0.

**Codec ids:**
- `VideoCodec`: 1 = HEVC (`hvcC`), 3 = AV1 (config record: the ISO `av1C` box,
  from Glass Act's encoder or libaom's, the same id for both; §4.6 has why
  and the pairings), 4 = `GSC4` (Glass Act's GPU-native 8-bit 4:4:4 reversible
  `YCoCg-R` screen codec, `WireCaps.videoGSC4`; config record: 8-byte `gscC`
  `"GSC4" | version=1 (u8) | bit_depth=8 (u8) | flags (u8, bit 0 = patch_cache) | reserved=0 (u8)`).
  2 (H.264) is reserved. 0x7E and 0x7F are mock codecs for tests.
- `KeyframeCodec`: 1 = striped VP8L (lossless), 2 = reserved (JXL),
  3 = striped WebP-lossy (8-bit transient paint), 4 = striped `WEBPL10`
  (10-bit 8+2 bit-split lossless, `pixfmt = 2` + `WireCaps.color10Bit`),
  5 = striped MSB8 WebP-lossy (10-bit transient first paint, `pixfmt = 2` +
  `WireCaps.color10Bit`; decoded 8-bit BGRA expands via `(c8 << 2) | (c8 >> 6)`
  with `a = 3`). Codecs 3 and 5 are transient paints: they never advance
  `tileSeq` and are never ACKed. `KeyframeApplier` drops codecs 4 and 5 in
  8-bit sessions and drops codec 3 in 10-bit sessions.

### 3.8 Capabilities and enums

**WireCaps** (u32): a capability is active only when both sides advertise it.

| bit | name | meaning |
|---|---|---|
| 0 | videoHEVC | HEVC video regions |
| 1 | videoAV1 | AV1 regions (codec 3): a Host with an AV1 encoder offers it; a Viewer advertises it only when its user opts in and it decodes any AV1 stream (VideoToolbox, in hardware). The test rig's alternate mock codec (0x7E) maps here too |
| 2 | deliveryReports | the host asks for RECEIVED (§3.5) and bounds video by the link it reports (§4.9). Only the host's bit matters: a viewer sends RECEIVED when the host's HELLO carries it |
| 3 | smoothnessPreference | the host understands QUALITY preference 2 (§4.6). Hosts without it reject a 2 as malformed, so only the host's bit matters: a viewer sends 2 only when the host's HELLO carries it |
| 4 | cursor | cursor as metadata (host stops burning it into pixels) |
| 5 | geometryFinal | this HELLO is final; don't request geometry again |
| 6 | windowList | single-window mode available |
| 7 | videoAV1GlassAct | AV1 from Glass Act's encoder (codec 3, §4.6): a Viewer advertises it when its user opts in and it decodes the hybrid's streams (VideoToolbox, or Glass Act's decoder, which takes only that toolset); a Host, when its AV1 is Glass Act's. Such a Host sends AV1 to a Viewer with bit 1 or 7; a libaom Host only with bit 1. (Bit 7 was `videoOverlay` before wire version 4, which no peer of this one ever sent) |
| 8 | videoReducedFrames | reduced AV1 frames (§4.6): coded smaller than the region, the region their render size. A Viewer advertises it with either AV1 decoder, each of which shows a reduced frame for less than a full-size one: VideoToolbox's scales them as it decodes, Glass Act's with its own upscaler; a Host whose AV1 is Glass Act's, which codes them only to a Viewer with the bit. Released Viewers fail on such a frame |
| 9 | logUpload | host accepts VIEWER_LOG |
| 10 | virtualDisplay | geoMode 4 allowed |
| 11 | agentControl | TEXT_INPUT, AGENT_STATE, UI_TREE*, agent-flagged INPUT |
| 12 | hostDisplaySize | the viewer shows the shared display's size: a host sends it HOST_DISPLAY (§3.5). Only the viewer's bit matters |
| 13 | lossyTiles | the viewer decodes `Opcode.webp` (`0x0C`, transient lossy VP8 tiles for churning motion when no video region can form, §4.3). Only the viewer's bit matters: interactive Viewers advertise it; lossless-only headless agents (`video: false`) and older Viewers omit it and never receive `0x0C` |
| 14 | highRefresh | the Host offers capture up to 120 Hz. A Viewer on a display above 60 Hz echoes the offer in HELLO_OK, including its first geometry request. Both bits are required (§4.1, §4.10) |
| 15 | systemAudio | both peers support sharing system output, subject to Host consent (§4.1): `0x42` extended audio datagrams (10 ms or 5 ms framing, Host capture timestamps, and piggybacked low-bitrate CELT `RED` redundancy), `0x43` strided XOR FEC parity datagrams, and `0x20 AUDIO_CONFIG` / `0x21 AUDIO_FEEDBACK` control TLVs when paired with at least one common `audioCodecs` bit |
| 16 | audioOpus | Opus, codec ID 1, 48 kHz stereo, one 10 ms or 5 ms frame per packet |
| 17 | colorP3 | Display P3 wide color gamut (§3.2). With `pixfmt = 1`, 8-bit BGRA pixels are Display P3; with `pixfmt = 2`, 10-bit `RGB10A2` pixels are Display P3 |
| 18 | color10Bit | 10-bit `PixelFormat.rgb10a2` (`pixfmt = 2`, `'l10r'`) lossless tiles (including 8+2 bit-split VP8L `Opcode.webpl10 = 0x0D`, `KeyframeCodec.webpl10Striped = 4`, and `KeyframeCodec.webpLossy10Striped = 5` MSB8 lossy first paint, §3.4, §3.7, §4.3, §4.7) and 10-bit video (HEVC `Main10` / `P010`, or 10-bit AV1 Main Profile when `videoAV1` or `videoAV1GlassAct` is also negotiated with Glass Act's hybrid AV1 encoder, §3.2, §4.6). Requires `colorP3` |
| 19 | colorHDR | Display P3 PQ HDR/EDR (`CGColorSpace.displayP3_PQ`, ST 2084, 203-nit SDR white) over `pixfmt = 2` and 10-bit PQ video (HEVC Main10 PQ, or 10-bit AV1 PQ when `videoAV1` or `videoAV1GlassAct` is also negotiated, §3.2, §4.6, §5). Requires `colorP3` and `color10Bit` |
| 20 | audioOpus51 | Opus Multistream 5.1 surround, codec ID 2, RFC 7845 Mapping Family 1 (4 streams / 2 coupled: `(FL, FR)`, `(RL, RR)`, `FC`, `LFE`), 48 kHz, one 10 ms or 5 ms frame per packet |
| 21 | audioOpus71 | Opus Multistream 7.1 surround, codec ID 3, RFC 7845 Mapping Family 1 (5 streams / 3 coupled: `(FL, FR)`, `(SL, SR)`, `(RL, RR)`, `FC`, `LFE`), 48 kHz, one 10 ms or 5 ms frame per packet |
| 22 | videoMultiRegion | 2-region spatial tandem video (§4.6, §5): the Host may split a large high-refresh display (≥ 8 MP, e.g. 4K/5K at 120 Hz) horizontally into two disjoint regions (region 0 top VT HEVC + region 1 bottom Glass Act Hybrid AV1) decoded concurrently on the Viewer and composited in one Metal pass. Advertised by Hosts with Glass Act AV1 + HEVC (`tandemEnabled`) and Viewers with hardware AV1 + HEVC decode; released peers omit it and stay on 1-region video (§12) |
| 23 | diagnosticsBundle | Unified Host-assembled `.zip` diagnostics bundles (§3.5, §13): bidirectional `DIAGNOSTICS_COLLECT` (`0x22`), `DIAGNOSTICS_BUNDLE` (`0x23`), and `DIAGNOSTICS_RESULT` (`0x24`) orchestration layered on `VIEWER_LOG` (`0x14`). Advertised by Hosts with `viewerLogs` enabled and echoed in `HELLO_OK` by Viewers; released peers omit it and fall back to `VIEWER_LOG`-only upload or immediate Host-only export (§12) |
| 24 | videoGSC4 | GPU-native 8-bit 4:4:4 `YCoCg-R` `GSC4` video regions (`VideoCodec.gsc4 = 4`, §3.7, §4.6, §5). Advertised by Apple-silicon Hosts (unless `GLASSACT_NO_GSC4=1`) for 8-bit SDR (`.sRGB8`, `.p3_8`) sessions and echoed in `HELLO_OK` by Viewers when the user opts in (**Use GSC4 4:4:4 video**, default off), an `Apple7+` Metal 3.1 GPU is available, iPad Low Power Mode is off, and the remote canvas `(width, height)` fits `GSCRegionDecoder.fitsMetalWorkingSet`; never advertised or accepted on 10-bit / PQ HDR sessions (which stay on 10-bit Hybrid AV1 or HEVC Main10), and omitted by released peers (§12) |
| 25 | hostEndpoints | Authenticated Host endpoint exchange (`HOST_ENDPOINTS`, `0x25`, §3.5, §6). Advertised by Hosts and echoed in `HELLO_OK` by Viewers so the Host pushes its dialable Tailscale (`100.64.0.0/10`, `fd7a:115c:a1e0::/48`) and physical LAN endpoints over the authenticated control stream; released peers omit it and never receive `0x25` (§12) |
| 31 | displayList | the host lists its displays and shares the one the viewer picks (DISPLAY_LIST, DISPLAY_SELECT, §4.10). Only the host's bit matters. Bit 31 and types 0x60–0x62 are Duo Desktop's (github.com/Stratechery/duo-desktop), taken as its builds send them |

**Color negotiation (`ColorMode`, `ColorPreference`).** Both peers compute the
intersection of `colorP3 | color10Bit | colorHDR`: `sRGB8` (none), `p3_8`
(`colorP3`), `p3_10` (`colorP3 | color10Bit`), or `p3HDR10` (all three).
Interactive Viewers advertise caps from their **Color** setting
(`ColorPreference`: `0` Automatic Display P3, `1` 10-bit Color, `2` HDR;
per-host overridable on Mac and iPad) gated by the destination display's P3
gamut (`canRepresent(.p3)` / `.P3`) and EDR headroom (`> 1.0`). Display P3
8-bit is automatic on P3 displays; 10-bit and HDR are opt-in. Headless sessions
and agents leave `requestedColorCaps = 0` and stay on sRGB 8-bit. Older peers
ignore bits 17–19 and remain on `pixfmt = 1` sRGB 8-bit.

Audio requires `systemAudio` and a common codec in the final HELLO and
HELLO_OK. `audioCodecs` (`audioOpus | audioOpus51 | audioOpus71`) is the mask
of known codec bits. Each codec has its own bit and datagram `codec` ID
(`1` stereo, `2` 5.1, `3` 7.1). Interactive Viewers default to **Stereo**
(`AudioChannelLayout.stereo`, advertising `audioOpus` only so surround bandwidth
is strictly opt-in) and can opt in per host or globally to **5.1 Surround**
(`audioOpus | audioOpus51`) or **7.1 Surround** (`audioOpus | audioOpus51 | audioOpus71`).
The Host chooses the highest common codec in preference order (`7.1 > 5.1 > 2.0`)
and can switch within the intersection (for example, stepping down to stereo on
a new `generation`) without another handshake. `HostShareServer.preferredAudioCodec`
can request a codec ID during a session. An unavailable ID leaves selection
in Host preference order. When system audio (`systemAudio` + a common
`audioCodecs` bit) is negotiated, the Viewer
also sends `AUDIO_CONFIG` (`0x20`) specifying its `AudioBitratePreset` (`Low`,
`Balanced`, `High`, or `Studio` — scaled per Stereo / 5.1 / 7.1 and resolved
against the actually negotiated layout if the Host cannot supply surround),
frame duration (`10 ms` default or `5 ms` Low Latency), and `AudioFECMode`
(`Automatic` default, `Off`, `On`). Peers without a common codec continue silently.
A geometry request alone never starts audio.

**Enums:**
- **INPUT kinds** (low 7 bits): 1 move, 2 down / 3 up (a = clicks, b = button),
  4 scroll in lines / 7 scroll in points (a = dx, b = dy), 5 keyDown / 6 keyUp
  (x = CGKeyCode, a = CGEventFlags, b = the character meant, or 0).
  - A key's x is a US key position. b lets a viewer whose keyboard isn't the
    Mac's (a phone's on-screen one) say what the key means, and the host then
    presses the key for it on the Mac's current layout (`LayoutKeyTable`, built
    from the layout's own data and rebuilt when the input source changes), so a
    Dvorak Mac gets what was typed:
    - b > 0: completed text, that Unicode scalar. The host posts the layout's
      own Shift and Option for it, whatever a says, or types it as Unicode text
      if no key does. With ⌘ or ⌃ in a, b is ignored.
    - b < 0: a shortcut, −b its base character ("c" for ⌘C). a is kept. ⌘
      looks in the layout's Command table; ⌃ in the ordinary one, then the
      Command one. With no key for it nothing is posted, except that a digit
      goes by position (French needs Shift for it, on the same key).
    - b = 0: x is posted as sent. Glass Act's own Viewers always send this.
    - An agent's key (§14) ignores b, so its audit log names the key pressed.
    - The down decides: its repeats, up and end-of-session release go to the
      key it chose, even if the layout changes meanwhile.
    - Older hosts ignore b, so x and a always carry the US key too. b needs no
      caps bit: it is 0 in every key a released Viewer sends. Its use is Duo
      Desktop's (github.com/Stratechery/duo-desktop).
  - Flag `0x80` marks agent-generated input, which the host runs through agent
    policy (§14).
  - Sharing a display, the host clamps a move's or click's x and y to the
    picture (`PointerInput`), so a drag past its edge can't land on a
    neighbouring display the viewer doesn't see.
  - Receivers ignore kinds they don't know.
- **GeometryMode:** 0 none, 1 client resolution, 2 scale, 3 native, 4 virtual
  display. RESIZE accepts only 1, 2 and 4.
- **UITreeStatus:** 0 ok, 1 notPermitted, 2 noWindow, 3 refused, 4 tooLarge.
- **DiagnosticsStatus:** 0 ok, 1 busy, 2 failed.
- **WindowThumbFormat:** 0 none, 1 WebP-lossy, 2 AVIF.

### 3.9 Sign-in exchange

A viewer the host hasn't approved can sign in with the host Mac's account
(§13). This runs on its **own QUIC connection**, never inside a session:
- same port as the control tunnel, ALPN `glassact-signin`;
- the viewer presents its key as usual, and that key is what gets approved;
- one viewer-opened stream: one request, FIN, one response, close.

**Request** (≤ 1349 B; strict parse, exact consumption):

`ver u8 (1) | op u8 | userLen u8, user | passwordLen u16, password | deviceLen u8, device`

- `op`: 1 = query (how do new viewers get in? no credentials allowed),
  2 = sign in.
- UTF-8 throughout. Limits: user 255 B, password 1024 B, device 64 B.

**Response** (4 B): `ver u8 (1) | status u8 | retryAfterS u16`

| status | meaning |
|---|---|
| 1 signInAvailable | (query) new viewers sign in with this Mac's account |
| 2 askOnHost | the host's user approves new viewers by hand: dial and wait, comparing codes |
| 3 closed | not taking new viewers |
| 4 approved | this connection's key is approved (just now, or already) |
| 5 wrongCredentials | |
| 6 tooManyAttempts | try again in `retryAfterS` |

---

## 4. Host engine

### 4.1 Capture

- `SCStream` on the chosen display (or a single window, §4.10):
  - format: starts as `BGRA8` sRGB at native pixel size; once the Viewer's
    `HELLO_OK` negotiates a `ColorMode` (§3.8), capture switches in-session to
    `BGRA8` Display P3 (`p3_8`), `'l10r'` `RGB10A2` Display P3 (`p3_10`), or
    `'l10r'` `RGB10A2` `displayP3_PQ` with `captureDynamicRange =
    .hdrCanonicalDisplay` on Apple silicon macOS 15+ (`p3HDR10`, set before
    `pixelFormat`/`colorSpaceName` because Apple's HDR setter rewrites both).
    The Host clamps `p3HDR10 → p3_10` on SDR-only displays, single-window
    capture, and virtual displays (`HostDisplayController.effectiveColorMode`).
    If `SCStream.start()` fails in a higher color tier, `ScreenCapture.restart`
    steps down `p3HDR10 → p3_10 → p3_8 → sRGB8` and rebuilds the session engine
    in-place via `onColorModeFallback`. On disconnect, capture resets to sRGB
    8-bit. `HostFramePipeline` drops any stale pixel buffer whose `OSType` does
    not match the active engine's bit depth, and trace recording stays BGRA8-only;
  - `queueDepth = 3`. The minimum frame interval starts at 1/60 s and
    changes to 1/120 s after both peers negotiate `highRefresh`. The
    source display and its content determine how often frames arrive.
    Physical display modes stay under the existing geometry policy.
    The Host carries the rate through capture restarts and recovery and
    returns to 60 Hz between sessions (§4.10 covers occlusion).
  - `showsCursor = false` when the `cursor` cap is active (CURSOR_POS/IMAGE
    instead), true otherwise.
- The callback holds the newest sample in a one-deep **latest slot**: newest
  replaces unprocessed older, which is the drop we want. It then signals
  `encodeQueue`. A replaced frame's dirty rects are merged in, not lost.
- Frames with no content (`.idle`, `.complete`) are skipped. `dirtyRects` are
  treated as hints.
- **`bytesPerRow` is padded, so every tile address is stride-aware.**

**System audio.** The Host's **Share System Audio** option is off by
default. It can change mid-session. The Host advertises capability
independently of this local preference. The built-in capture path needs
both system audio and lock observation enabled. The Host withholds audio
from headless agents, custom frame sources and single-window captures.
The Mac Viewer omits audio from a One Window session from the first
HELLO_OK, including while it displays the window picker.
Pausing, locking, switching users, losing capture or ending the session
revokes the destination. The audio queue checks the live transport,
capture scope, lock state and destination generation before each send.

`ScreenCaptureKitBackend` can register a separate `.audio` output for a
display. The microphone, window capture and the Host process's own audio
are excluded. Streams start with audio disabled. Only an adopted stream
can enable it. `SystemAudioCapture` discards partial blocks when the source
or destination changes, timestamps jump or the input format is invalid.

Capture and playout share 48 kHz Float32 PCM (2-channel stereo, 6-channel 5.1
in Core Audio `MPEG_5_1_A` order `L, R, C, LFE, Ls, Rs`, or 8-channel 7.1 in
Core Audio `MPEG_7_1_C` order `L, R, C, LFE, Ls, Rs, Rls, Rrs`). An explicit
`SystemAudioCodec` supplies the wire ID, capability bit, channel count, default
bitrate, encoder and decoder factories, packet validator, byte limit, frames
per packet and number of trailing packets. If either factory fails, that codec
is unavailable. Capture and playout never select a fallback on their own.

Host audio capture has two paths:
- **Zero-install Stereo (default):** ScreenCaptureKit (`SystemAudioCapture`)
  captures 48 kHz stereo directly with no driver install and without switching
  the Mac's speakers. When `GlassActAudio.driver` is not installed (or when the
  Viewer negotiates Stereo, which is the Viewer's default), the Host uses this
  path exclusively.
- **Discrete 5.1 / 7.1 Surround (opt-in):** An optional universal (`arm64` +
  `x86_64`) std-only Rust `AudioServerPlugIn` (`rust/audio-driver`,
  `GlassActAudio.driver`, embedded under
  `Contents/Library/Audio/Plug-Ins/HAL/` inside `Glass Act Host.app` and
  installed into `/Library/Audio/Plug-Ins/HAL/GlassActAudio.driver` from the
  Host's **Settings › Picture & Sound**). The plug-in is **strictly output-only**
  (zero input streams, `CanBeDefaultDevice(input) == 0`) so macOS never creates
  a fake microphone and never prompts for Microphone permission, and stays
  **hidden by default** (`kAudioPlugInPropertyDeviceList` empty) on `coreaudiod`
  startup. Only when `GlassActAudio.driver` is loaded in `coreaudiod` does
  `HostShareServer` advertise `WireCaps.audioOpus51 | WireCaps.audioOpus71` in
  `HELLO`. When a Viewer negotiates 5.1 or 7.1, `VirtualAudioSessionController`
  atomically persists the Mac's current physical default output device UID to
  `saved-audio-output.json` (`VirtualAudioOutputStore`), publishes
  `GlassActAudio.driver` in `MPEG_5_1_A` or `MPEG_7_1_C` layout via its custom
  HAL property (`'gacg'`), switches macOS's default output device, and captures
  discrete multichannel PCM via **Core Audio Process Tap**
  (`AudioHardwareCreateProcessTap` + Objective-C
  `-[CATapDescription initExcludingProcesses:andDeviceUID:withStream:]`,
  avoiding the macOS 15-only `libswiftCoreAudio.dylib` Swift overlay symbols on
  the macOS 14.4 floor,
  with `NSAudioCaptureUsageDescription`) through a lock-free SPSC ring buffer
  (`AudioPCMRingBuffer`, zero real-time allocations, INV-7) into
  `SystemAudioCapture`. If Process Tap startup fails (for example, System Audio
  Recording permission denied), the Host immediately restores the Mac's speakers,
  hides the virtual device, and falls back to ScreenCaptureKit stereo if
  `WireCaps.audioOpus` was negotiated. On disconnect, pause, lock, single-window,
  Host quit, or startup after a crash (`recoverInterruptedAudioOutput`), the Host
  restores the saved physical output device (leaving any manual user speaker
  change intact) and hides `GlassActAudio.driver`.

On its own serial queue, `SystemAudioEncoder` groups planar or interleaved
N-channel PCM into blocks of the selected size (`480` frames = 10 ms default, or
optional `240` frames = 5 ms Low Latency via `AUDIO_CONFIG`,
cutting packetization + framing + 2.5 ms CELT lookahead from 12.5 ms to 7.5 ms).
Both capture backends attach Host monotonic capture timestamps (`capture_ts_us`
on `0x42`): ScreenCaptureKit converts `CMSampleBuffer` PTS via an anchored
monotonic offset, and Core Audio Process Tap converts `AudioTimeStamp.mHostTime`
via `MachTimebase.hostTicksToUS` into lock-free `AudioPCMRingBuffer` sample
anchors. Opus is the codec family:
- **Stereo (`AudioCodec.opus`, ID 1):** 48 kHz at 96 kbit/s default CVBR
  (`AudioBitratePreset`: Low 64 / Balanced 96 / High 160 / Studio 256 kbit/s;
  clamped `32–510 kbit/s`) via `RustOpusEncoder` (`rust/opus`,
  `RESTRICTED_LOWDELAY`, 2.5 ms lookahead), decoded by `RustOpusDecoder` (full
  SILK + Hybrid + CELT + PLC for §12 compatibility with older Hosts, zero
  AudioToolbox dependency).
- **5.1 & 7.1 Surround (`AudioCodec.opus51` ID 2, `AudioCodec.opus71` ID 3):**
  48 kHz at 256 kbit/s (5.1: Low 192 / Balanced 256 / High 384 / Studio 512,
  clamped `128–512 kbit/s`) and 450 kbit/s (7.1: Low 320 / Balanced 450 /
  High 512 / Studio 640, clamped `192–640 kbit/s`) default CVBR via
  `RustOpusMultistreamEncoder` / `RustOpusMultistreamDecoder` (RFC 7845
  Mapping Family 1 with self-delimiting substreams `0..N-2` + regular final
  substream, dedicated Narrowband LFE dynalloc coding on bands 0–1, and native
  platform channel mappings so Core Audio, PipeWire, and WASAPI emit identical
  wire streams without an extra swizzle). Both encoders apply live
  `AUDIO_CONFIG` `setBitrate(_:)` with zero glitches and swap 10 ms ↔ 5 ms on a
  new `generation`, keeping every packet inside the 1,180-byte `0x42` ceiling.

**Adaptive audio FEC (`AdaptiveAudioFECController` + `AudioREDEncoder` / `AudioFECEncoder`):**
when system audio is negotiated and `fecMode == .automatic` (the default),
FEC starts `.off` (**0 % bandwidth, packet, CPU, and latency tax on clean LAN**).
`AdaptiveAudioFECController` smooths `AUDIO_FEEDBACK` pre-FEC `lossPermille`
and post-FEC `unrecoveredPermille` with a time-weighted EWMA (`τ = 1.5 s`,
preventing 100 ms fast-trigger windows from inflating single drops into false
spikes), fast-attacks `.off → tier 1` on first loss, gates every higher-tier
escalation strictly on actual residual `unrecoveredPermille > 0` after a
post-escalation settling grace (400–600 ms), and steps down smoothly one tier
every 5 s as the path improves:
- **Piggybacked CELT redundancy (`RED`, default):**
  `AudioREDEncoder` piggybacks 1–2 compact low-bitrate stereo CELT fallback
  blocks (`24–48 kbit/s` for 2.0 Stereo scaled to primary bitrate/frame size;
  `40–48 kbit/s` unity-loudness stereo downmix for 5.1/7.1 Surround;
  complexity 5) right inside outgoing `0x42` datagrams with **zero extra
  UDP/QUIC packets**, stepping through `.redSingle` (`offset = 1`, 5/10 ms
  lookahead, ~95–98 % uniform recovery), `.redBurst` (`offset = 2`, 10/20 ms
  lookahead, same bandwidth, recovers 2-packet consecutive bursts), and
  `.redDouble` (`offsets = 1, 3`, 15/30 ms lookahead under sustained severe
  loss or 3-packet bursts). Tiny DTX silence-tail frames skip RED
  (`primaryPayloadBytes <= redBytes`) to preserve `INV-10`.
- **Strided XOR parity (`0x43`, optional / bench comparison path):**
  `AudioFECEncoder` emits `0x43` strided XOR parity stepping through `.light`
  (`K=4, S=1` at 5 ms = 25 %; `K=3, S=1` at 10 ms = 33 %), `.burst` (`K=2, S=2`
  = 50 %, recovering 2-packet bursts within playout headroom), and `.heavy`
  (`K=1, S=1` delayed copy under sustained severe loss).

Both paths run with zero steady-state heap allocations (`INV-7`).

Silence gating uses hysteresis across all channels: capture wakes when
any channel exceeds 1/4096 (-72.2 dBFS, ignoring 16-bit dither and app
noise floors) and holds while active above 1/8192 (-78.3 dBFS). Opus
continues encoding for a 200 ms hangover (20 quiet blocks at 10 ms, 40 at 5 ms,
which drains lookahead and shrinks under VBR to 3-byte stereo / 15-byte 5.1 /
19-byte 7.1 silence frames after ~20 ms) so brief speech or music pauses stay
continuous without resetting the codec, then resets and emits zero packets
during sustained silence (INV-10). The screen trace recorder continues to store
pixels only.

**When the Host captures.** The listener runs from launch (once the identity
and Screen Recording are there) until the Host quits; there is no sharing
switch, and quitting the Host is how the person at the Mac stops sharing.
Capture runs only while something needs frames:
- A viewer's transport is adopted: capture starts on the chosen display
  (Choose Display…) or the main one, never another in its place
  (`CaptureTarget.pick`, enumerating displays via `ShareableDisplays.fetch`
  with `excludingDesktopWindows(true, onScreenWindowsOnly: true)` and falling
  back to the broad query only when CoreGraphics reports a requested display
  online that the narrowed snapshot omitted): with that display missing
  (asleep, or behind a KVM switched away) capture waits for it, as it does
  with no display at all. The session's engine is made at the
  size of the first frame, its HELLO then (if `SCStream` already delivered a
  retained frame while `HELLO_OK` was in flight on a static desktop,
  `HostFramePipeline.drainRetainedImmediatelyIfReady` encodes it immediately
  on handshake completion without waiting for the static drain timer; static
  post-dissolve repaints on uncongested `< 10 ms` LAN paths also drain at
  `100 Hz` via `isFastStaticRepaintDrainEligible` rather than the `30 Hz` idle
  cadence). With no frame within 10 s (under
  the viewer's 15 s handshake deadline, §4.10) the session resets.
- The session ends: capture stops a second after a viewer that left on
  purpose, or after the lock grace (`lockGraceSeconds`, 30 s) after a dropped
  one, whose reconnect meanwhile resumes without restarting capture (pooled
  GPU video encoder resources are likewise held for a cancellable 30 s
  `encoderIdleReleaseSeconds` grace across transient reconnects and released
  immediately on `HostShareServer.stop()`). Stopping
  puts back what the session changed (the display's mode, a shared window's
  frame).
- A trace being recorded (Settings › Developer) keeps capture running with
  or without a viewer.
- Disconnect Viewer in the Host's menu ends the session from the Mac, with no
  lock afterwards: someone is there.

**Lifecycle and recovery** (`GlassActShare.ScreenCapture`, over a
`CaptureBackend`: ScreenCaptureKit in the Host, a scripted fake in
`ShareTests`):
- Every start, restart, recovery and stop bumps a generation. A task that
  finds it moved on stops its own stream, so overlapping restarts never
  leave one capturing untracked. A restart stops the old stream before the
  new one starts. Tearing down a virtual display (or restoring a modified
  display or window on disconnect while nothing is watching or recording)
  suspends the active stream and bumps the generation immediately so no
  in-flight restart or live `SCStream` targets a removed display; native
  capture rebuilds only if recording continues or a viewer reconnects before
  idle stop.
- The system stopping a stream (display sleep or disconnect, the lock
  screen) keeps the share: capture is rebuilt from fresh content at the same
  settings, and the session carries on as if frames had paused.
- **Fast user switching** takes the Host's login session off the screen
  (another user, or a login window for one, has it), and macOS lets no app
  capture another session's screen. The Host watches the workspace's
  session notifications and tells the viewer (HOST_NOTICE 1), which shows
  why its picture froze and how to get back: switch users at the Mac, or
  use Screen Sharing, which can reach the login window. When the session
  is back on the screen, HOST_NOTICE 0 clears it and capture retries at
  once. So does a
  stream that stalled without telling its delegate (macOS 27's
  `isCapturing`, two 1 Hz checks in a row).
- Retries back off (immediately, then 1 s, 2 s, … 5 s). With no display at
  all, after 6 attempts capture waits for one: the screens waking, a display
  change or a viewer connecting retries at once, and a 60 s poll is the
  safety net.
- Recovery ends on the menu-bar screen-recording control (the Host ends the
  session and stops capturing; it keeps listening), a revoked Screen
  Recording grant, or the shared window closing (§4.10: the session ends
  rather than show the whole display).

### 4.2 Tile bookkeeping (`TileLedger`)

Per tile, in a flat array: `ackedHash` (0 = unknown, cold, or showing transient
lossy pixels), `lossyAckedHash` (transient lossy content acknowledged, never
valid as a DELTA/SCROLL base), `inflightHash`, `inflightSeq` and `inflightLossy`.

The ledger also holds:
- `pendingRepaint`: cold tiles owed a repaint (including settled lossy tiles),
  partitioned into five O(1)-counted priority buckets `0...4` (`repaintPriority`,
  defaulting to `priorityDefault = 4`; on a `GSC4` video dissolve, perceptual tile
  scores classify tiles into Tier 1 buckets `4` (`> 96`), `3` (`49...96`), and `2`
  (`25...48`) for `score > 24`, and Tier 2 buckets `1` for sub-JND `1...24` and `0`
  for `score == 0` overlay-exact tiles, promoting back to `4` on fresh user damage,
  timeout, or NACK);
- `carry`: warm tiles the governor deferred;
- `lossyPending`: tiles whose latest viewer paint is (or may be) lossy and that
  owe an exact lossless settle once still (INV-8).

Each open batch records its seq, send time and per-datagram tile lists. A tile
commits only when *all* its datagrams are confirmed. The host also keeps an
**ACKed shadow canvas**: the pixels the viewer is known to have. Scroll
verification, DELTA bases and the cache all read it.

### 4.3 Encode tick (`HostEngine.encodeTick`)

**1. Gates**, in this order:
- resolve timeouts;
- a paused viewer (PAUSE_HINT, §4.10) stops here;
- **INV-4**: `openBatchCount < 2 && !pacerBacklogged`.

A skipped tick still has work to do:
- it stashes its dirty rects in `missedDirty`;
- an INV-4 skip with video negotiated still runs `videoSaturatedTick`, so
  regions keep streaming (a paused tick doesn't).

**2. Candidates:** fresh tiles from this tick's dirty rects plus missed damage
(or all non-video tiles on the first tick after connect / `nil` dirty rects).
`HostController.drainPendingWhileStatic` passes `dirtyRects: []` against the
retained frame, so static drains service only owed/missed work instead of
re-hashing the whole frame or re-diffing an active video region.

**3. Cold start:**
- With video negotiated (§4.6) a full-screen region forms immediately, so the
  first picture is the video sync frame.
- Otherwise (a video-less session, or the encoder refused to start) the host
  sends a lossy q90 first paint (`KeyframeCodec` 3 in 8-bit modes;
  `KeyframeCodec` 5 MSB8-VP8 in 10-bit/HDR modes) followed by a lossless
  striped keyframe (`KeyframeCodec` 1 in 8-bit modes; `KeyframeCodec` 4
  `WEBPL10` in 10-bit/HDR modes, §4.7).

**4. Scroll detection** runs before the batch claims its seq (§4.8), scoped to
fresh tiles outside any active video region (`worklistFresh >= scrollMinQualified`)
and skipped when too few settled shadow tiles exist to satisfy a shift
(`< scrollMinSatisfied / 2`). Emitted scrolls append any newly exposed rect
residuals into the fresh set (`worklistFresh`).

**5. Qualify:** `h = xxh64(tile)`. The tile is sent iff
`h != ackedHash && h != inflightHash`.
- Admission goes through the `SendGovernor` (§4.9) in two passes. Pass 0 takes
  fresh dirty tiles; pass 1 pops and hashes owed tiles (`carry` before
  `pendingRepaint`) lazily from `TileLedger` in bounded batches
  (`min(governorBudget, owedCap)`, capped at 50 ms of the send rate), counting
  unvisited eligible owed tiles toward `governorDeferred` without hashing them.
  When a `GSC4` post-dissolve perceptual settle is active (`ledger.hasMultiTierRepaint`),
  Pass 0 admits only tiles whose content actually changed since dissolve
  (`h != lastObservedHash[idx]`, promoting any touched repaint tile to bucket `4`
  and recording pre-computed hashes in `prehashedSlot` for unchanged full-scan
  candidates so they aren't hashed twice), then Pass 1 drains warm `carry` ahead
  of perceptual `pendingRepaint` buckets `4 → 3 → 2` (Tier 1, visible error)
  `→ 1 → 0` (Tier 2, sub-JND and overlay-exact, halving bucket `0`'s per-tile
  admission estimate to `max(512, estimate / 2)` for compact UI chrome while still
  charging exact packed bytes to `governor.tokens`).
  When a visible pointer position is known (`publishCursor` / pointer `INPUT`),
  pass 1 pops owed tiles inside the `9×9` (`cursorFoveaTileRadius = 4`,
  `576×576 px`) cursor neighborhood first (`TileLedger.popOwedAround` /
  `popCarryAround` / `popRepaintAround`) before
  sweeping the rest of the screen via the rotating `rotor`, so the active focus
  area settles sharp first on thin links without stranding off-cursor tiles.
- A rotor varies the starting tile from tick to tick.

**6. Per-tile codec choice** (`PayloadEncodeJob`, parallel; smallest wins):
- RAW and LZ4 are always tried.
- **LZBITMAP** is tried on tiles that are *not* probing VP8L (tiles in VP8L
  positional backoff or on large CPU-only ticks above the 320-tile limit) —
  with `rust/webp` Pass 2 + Metal VP8L, skipping redundant LZBITMAP on
  VP8L-probed tiles cuts total tile encode CPU by ~21–48 % for ~0–0.4 % bytes.
- **VP8L** is tried only:
  - on ticks of ≤ 320 tiles on CPU-only / Intel hosts, widening to 4096 while
    draining a settle — and widening to 4096 on active bursts too on
    Apple-silicon macOS Hosts when `MetalVP8LTileEncoder` is active (no
    explicit `vp8lEffort` override);
  - and when the tile's position isn't in VP8L backoff. That backoff is a
    per-position memory of losses: 8 ticks, doubling up to 64.
  - Effort is 4 on ticks of ≤ 32 tiles and 1 above that.
  - On Apple-silicon macOS Hosts (`#if os(macOS)`, disabled by
    `GLASSACT_NO_METAL_WEBP=1` or explicit `vp8lEffort`), ticks with ≥ 768 full
    64×64 VP8L candidates (`≥ 192` on base `Apple7` `≤ 4` P-core Hosts,
    `baseApple7MetalWebpMinTiles`, so `SendGovernor`-chunked `192–512`-tile
    post-dissolve repaints offload to the M1 GPU without regressing cold-clock
    GPU DVFS on `12+`-core Macs) offload full-tile VP8L asynchronously to
    `MetalVP8LTileEncoder` (3-pass MSL 3.1 compute pipeline, ≤ 4.6 KB
    threadgroup SRAM, 3-bucket worklist compaction, zero-copy `bytesNoCopy` on
    page-aligned capture buffers, grow-only GPU buffers per `INV-7`),
    overlapping GPU VP8L with CPU `extract + LZ4 + DELTA` (plus LZBITMAP on
    backoff-skipped tiles). Partial edge tiles and DELTA sub-rects remain on
    CPU `rust/webp`, with sub-rect VP8L strictly bounded by
    `deltaWebpPixelBudgetPerWorker` on bursts past 320 tiles or Metal tiles.
    Both encoders emit standard RFC 9649 `exact = 1` bitstreams and must be
    kept in sync whenever VP8L tile framing or transform behaviour changes.
- **WEBP (lossy-first churning tiles, `0x0C`):** active only when no video
  region can form (`!videoNegotiated || videoStalled`, no active region) and
  the viewer advertised `WireCaps.lossyTiles` (§3.8). Churn tracking runs
  *after* scroll detection; ticks that emit a `SCROLL` suppress lossy-first and
  reset churn streaks so newly exposed strips stay exact (`ackedHash != 0`) for
  the next 16-byte `SCROLL`. Lossy-first engages when ≥ 32 tiles on the tick
  are actively churning (`lossyChurnMinTiles`, mirroring video's
  `pinnedFormMinTiles`, each tile on its 3rd change within 500 ms so typing,
  streamed terminal output, small spinners, and 1–2 frame UI switches stay
  100 % lossless). Qualifying churning tiles try single-pass fast VP8
  (`RustWebPEncoder.encodeLossyFast`, `q = 65`), skipping LZBITMAP, VP8L and
  DELTA, and send `0x0C WEBP` only when it beats `min(RAW, LZ4)` by > 2× (so
  compact text/UI stays crisp lossless). Sending `0x0C` clears `ackedHash = 0`
  at send time (INV-3: never a DELTA or SCROLL base), marks `lossyPending`, and
  never stores into the tile cache (exact memcmp-verified `CACHE REF` hits
  still win and settle the tile lossless). Once a lossy tile holds still for
  1 s (`lossySettleStillUS`, matching video's `defaultHandoffStillUS`), both
  `HostEngine.tick(nowUS:)` and `encodeTick` promote it into `pendingRepaint`
  (waking static drain even when captures stop), re-encoding it exact lossless
  (`INV-8`) and clearing `lossyPending` on ACK.
- **10-bit tile coding (`pixfmt = 2`):** packed `RGB10A2` splits 10-bit
  channels across byte boundaries, so plain 8-bit `VP8L` (`0x0A`) and lossy
  VP8 churning tiles (`0x0C WEBP`) are skipped on `colorMode.is10Bit`. With
  `WireCaps.color10Bit` (§3.8), the host uses 8+2
  bit-split lossless VP8L (`Opcode.webpl10 = 0x0D`, `WebPL10Codec` + NEON/SSE2
  `rust/webp/src/rgb10a2.rs`) across full tiles, partial edge tiles, `CACHE
  STORE_APPLY`, and `DELTA` modes 0/1:
  - each `'l10r'` word splits into an MSB8 BGRA pixel (`A8 = 0xFC | a2`)
    coded with `exact = 1` VP8L and a 6-bit RGB LSB stream (`WebPL10LSBMode`).
    `msbTop2` (`lsbMode = 4`, 0 bytes) triggers automatically whenever every
    pixel satisfies `c10 == (c8 << 2) | (c8 >> 6)`, reducing 8-bit-origin
    10-bit SDR tiles (and PQ black / canonical white / peak) to pure 8-bit
    VP8L size; `const` (`1` B) handles constant low bits, and
    `packed6{Raw,LZ4,LZBITMAP}` carries true 10-bit gradients losslessly;
  - on Apple-silicon macOS Hosts, large 10-bit ticks (`≥ 768` full 64×64
    tiles, or `≥ 192` on base `Apple7` Hosts, including post-dissolve settles) offload MSB8 VP8L to
    `MetalVP8LTileEncoder` (`pixelMode = 1` reading `'l10r'` words directly in
    `k_vp8l_transform`) overlapped with CPU `extractRGB10A2LSB6` + LZ4
    compression (`MetalLsbMeta`), assembling `0x0D` payloads in the merge pass
    with zero steady-state heap allocations (`INV-7`).
  - when `webpl10` is disabled (`--no-webpl10` / `webpl10Enabled = false`),
    10-bit sessions skip `webpl10` probes and
    converge exact bit-for-bit (`INV-8`) through `RAW`, `LZ4`, `LZBITMAP`,
    `DELTA`, `CACHE`, and `SCROLL`.
- **DELTA** is tried only on settled tiles (§4.8), and it must strictly beat the
  best full-tile result.
- **CACHE** applies to full 64×64 tiles only:
  - a memcmp-verified hit sends an 11-byte REF, which beats everything;
  - otherwise a non-DELTA, non-WEBP tile is wrapped in STORE_APPLY.

**7. Pack** (`DatagramPacker`) into the budgeted datagrams (§3.3), send the
whole batch with one `transport.sendDatagrams`, then
`ledger.markInflight(idx, h, seq)` (INV-9).

### 4.4 ACK and timeout resolution

**On an ACK for batch S:**
- For every tile whose datagrams are now all confirmed:
  `if inflightSeq == S { ackedHash = inflightHash; clear inflight }`. Otherwise
  the ACK is stale, from an overwritten send, and is ignored.
- Committing also copies the tile's retained pixels into the ACKed shadow.

**Timeout:**
- `max(3·SRTT, 50 ms) + serialization allowance`, floored at
  `min(2·ackDelay, 3 s)`.
- On timeout, each tile that still owns its slot goes **cold**: `ackedHash = 0`
  and it is queued for repaint.

  Clearing only the in-flight slot isn't enough: an un-ACKed tile can sit
  on stale content that the hash comparison would never see again (golden
  replay diverges).
- The timeout also releases cache pins and feeds `PaceController` and the
  governor's loss signal.

**No pixel retransmission, ever (INV-5).**

### 4.5 Hash

**xxHash64**, seed 0, over the tightly-packed cropped tile bytes (§3.1). It hashes
row by row straight from the strided capture buffer, with results identical
to hashing a tight copy.

Required tests:
- the known vector `xxh64("") == 0xEF46_DB37_51D8_E999`;
- determinism and avalanche;
- zero collisions across 10⁶ random 16 KB buffers (`just test-exhaustive`).

A collision costs one missed visual update, about 2⁻⁶⁴ per changed tile. It
never causes divergence. Cache hits and scroll moves are memcmp-verified, so
they don't rely on the hash.

Hashing fans out across cores at ≥ 128 candidates.

### 4.6 Video regions (`HostEngine+Video`, `VTVideo`, `VideoRegionTable`)

**The one mode: pinned full-screen HEVC, drawn as an overlay** (§5). Video
is on whenever both sides negotiate a codec. The Host's `GLASSACT_TILE_ONLY=1`
passes no encoder factory, so it offers no video caps and the session is
tiles only; headless agents (`video: false`) do the same from the viewer
side.

**Formation:**
- A full-screen region forms on the very first tick (the cold start, §4.3),
  except in **Prefer Sharpness** on an eligible low-RTT LAN (`CrispMotionGate`),
  which starts with lossy VP8 first paint + striped VP8L keyframe directly and
  falls back to cold-start video if the frame exceeds the keyframe budget
  (refreshing `coldNowUS` after the failed keyframe encode, skipping any
  duplicate cold-start WebP pass, and subtracting `lastLossyFirstPaintBytes`
  from `videoBacklogBytes` on a generation's first cold-start sync frame so the
  sync frame never stalls behind the initial `64 KB` `.backlog` gate while the
  transient lossy first paint drains). In
  **Balanced** on an eligible LAN, a calm cold-start region dissolves faster
  (400 ms, with a 20-tick shortcut only without `highRefresh`) unless sustained heavy motion
  (`≥ 3` ticks touching `≥ 25 %` of the grid, capped at 768 tiles) promotes it
  to a full-patience motion region; a calm cold-start dissolve does not arm the
  paging escalation.
- After that it forms **before Step 7 (`DatagramPacker`, `cache.pinRef` /
  `beginStore`, and `ledger.markInflight`, preserving `INV-1` and `INV-9`)**
  when both demand and genuinely churning candidates are
  ≥ 32 tiles, at least 50 ms after a dissolve with `highRefresh`, otherwise
  at least 3 ticks. *Churning* means the hash
  changed since the tile's last observation (`lastObservedHash`), not merely
  that it differs from `ackedHash`: a dissolve repaint's cold tiles stay
  un-ACKed for a round trip and must not re-form the region.
  `encodeTick` evaluates formation at three pre-pack points so full-screen
  formations send `0` obsolete tile datagrams while keeping any uncovered
  odd-edge tiles (`!inRegion[idx]`) intact:
  1. **Before Step 5 qualification (`preStep5ChurnReady`):** when
     `CrispMotionGate` is disabled or ineligible, forms immediately and compacts
     `worklist` to `!videoHolds(idx)` odd-edge tiles before qualification or
     VP8L encoding runs.
  2. **Between Step 5 qualification and Step 6 encoding (`wouldFormOnBackpressure`):**
     when `CrispMotionGate` triggers `.backpressure` from governor deferrals or
     recent INV-4 drops, forms before per-tile VP8L encoding runs and compacts
     `qualTiles` to `!inRegion[idx]` odd-edge tiles.
  3. **Between Step 6 encoding and Step 7 packing:** evaluates `CrispMotionGate`
     byte, heavy-tile, and encode-time budgets directly from `encodeMeta` +
     read-only `cache.lookup`, compacting `qualTiles`, `qualHashes`,
     `encodeMeta`, `lossyTryFlags`, `retention[slot]`, and `encodeOut` in place
     to `!inRegion[idx]` odd-edge tiles before `cache.pinRef`/`beginStore` or
     `transport.sendDatagrams` runs.
- **LAN lossless-first motion gate (`CrispMotionGate`, `GLASSACT_NO_CRISP_LAN=1`
  to disable):** when the path has LAN-class headroom (`0 < srttUS ≤ 15 ms`,
  standing `queueDelayUS < 20 ms`, `!inLossHold`, `governorRate ≥ 2 MB/s`
  and `≥ 6.25 MB/s` = `50 Mbit/s` once out of slow start and not encode-bound,
  no explicit cap or post-slow-start queued capacity `< 50 Mbit/s`, and not
  **Prefer Smooth Motion**), `encodeTick` evaluates churning ticks
  over a 500 ms sliding window (`INV-7` preallocated ring) and keeps discrete
  UI switches (`tabs`, `app-switch`), `SCROLL`-assisted code/web scrolling
  (`ide`, `scroll-win`), and light window moves 100 % lossless on the tile path
  (`SCROLL` + `CACHE` + `DELTA` + `MetalVP8L`). Sustained heavy lossless churn
  (`maps`, `photos`, `images-scroll`, `movie`, or a low-RTT `< 50 Mbit/s` Wi-Fi /
  thin link that leaves slow start or backpressures) hands off to video as soon
  as it breaches any physical budget:
  - **Wire rate:** `≥ 2` churning ticks totaling
    `≥ 3.5 MB / 0.5 s` (`56 Mbit/s`; `5.0 MB / 0.5 s` = `80 Mbit/s` in Prefer
    Sharpness), stopping multi-megabyte 2-tick slow-start tile floods while
    keeping 1-tick UI switches lossless.
  - **Heavy VP8L decode rate:** `≥ 4`/`5` churning ticks totaling `≥ 5,000`
    (`7,500` in Prefer Sharpness) VP8L-coded tiles / `0.5 s` (excluding 11-byte
    `CACHE REF`s and cheap `LZ4`/`DELTA`).
  - **Host encode time:** `≥ 4`/`5` slow churning ticks (`≥ 20 ms`) or
    `governor.isEncodeBound`.
  - **Backpressure:** `≥ 2` post-slow-start churning ticks with `≥ 256` fresh
    Pass-0 deferrals (`4` during unqueued slow start so 1–3 frame bursts ramp
    `SendGovernor` while continuous photo scrolls hand off by frame 4) or
    `≥ 2` INV-4 capture drops in `500 ms` (counted during active lossless
    streaming and whenever explicit fresh `dirtyRects` damage arrives during a
    post-dissolve repaint drain, excluding `dirtyRects: []` / `nil` static
    drains).
  Thin/WAN links (`srttUS > 15 ms`, `< 50 Mbit/s` post-slow-start rate, or
  queued/capped) bypass the gate at Point 1 before Step 5/6.
- INV-4-skipped ticks have no hashes and never form a region; neither do
  paused ticks (§4.10).
- Region edges are trimmed to even dimensions, because HEVC 4:2:0 needs them.

**Codecs:** the encoder factory is keyed by codec id. The host's preference
list is intersected with the viewer's caps, and the region starts on the
first negotiated codec whose encoder starts; START carries its id.
- **Color modes and bit depth (`VideoRegionEncoder.setColorMode` /
  `VideoRegionDecoder.setColorMode`):** Display P3 8-bit (`p3_8`) works with
  HEVC (`HEVC_Main`, tagged P3-D65 / sRGB / BT.709), 8-bit Glass Act AV1, and
  8-bit 4:4:4 `GSC4` (reversible `YCoCg-R`, preserving exact `.sRGB8` and `.p3_8`
  code values). In 10-bit modes (`p3_10` and `p3HDR10`, `pixfmt = 2`), `GSC4`
  is excluded by both `HostEngine` (omitted from `HELLO` `videoCaps` and
  `negotiatedVideoCodecs`) and `ViewerEngine.applyVideoStart` so 10-bit SDR and
  PQ HDR sessions stay seamlessly on 10-bit Hybrid AV1 or HEVC Main10:
  - **10-bit AV1 (`WireCaps.color10Bit` + `videoAV1` / `videoAV1GlassAct`):** when the Host runs
    Glass Act's hybrid AV1 encoder (`videoAV1FromGlassAct`) and the Viewer
    echoes `color10Bit` alongside `videoAV1` or `videoAV1GlassAct`, video
    negotiates 10-bit AV1 Main Profile (`seq_profile = 0`, `high_bitdepth = 1`,
    4:2:0, `av1C` byte 2 `0x4C`) ahead of HEVC Main10. `HybridRegionEncoder`
    converts `'l10r'` (`RGB10A2`) directly into pooled 10-bit shared
    `MTLBuffer` planes via zero-alloc SIMD `I420_10Converter` (with
    incremental 64×64 superblock updates) and tags the AV1 sequence header
    CICP `12 / 13 / 1 / full=1` (`.p3_10`, BT.709 full range) or
    `12 / 16 / 9 / full=1` (`.p3HDR10`, ST 2084 PQ BT.2020 full range).
    Inside `AV1HybridEncoder`, GPU mode/partition/motion analysis runs on an
    8-bit (`sample >> 2`, `k_proxy8`) proxy so GPU speed, SRAM footprint, and
    learned pruner weights match 8-bit, while the Rust closed loop, inverse
    transforms, motion compensation, IntraBC, palettes, Metal `*_16`
    deblocking/CDEF post-filters, and bitstream writer run bit-exact 10-bit.
    `videoReducedFrames` stays disabled on 10-bit sessions.
  - **HEVC Main10 fallback:** when AV1 is omitted from `HELLO_OK` (AV1 turned
    off, Intel/VM Hosts, or hardware without 10-bit AV1
    decode), video runs on hardware `HEVC_Main10_AutoLevel` fed from a `'l10r'`
    pixel-buffer pool and tagged P3-D65 / sRGB / BT.709 for SDR or P3-D65 /
    SMPTE ST 2084 PQ / BT.2020 for HDR.
- An Apple-silicon Host (`HostVideoEncoders`) prefers `[GSC4, AV1, HEVC]` in 8-bit
  SDR sessions (`[AV1, HEVC]` when `GLASSACT_NO_GSC4=1`, `[HEVC]` on Intel/VM Hosts;
  on base `Apple7` GPUs — `hostIsBaseApple7GPU`, `7/8`-core M1 with `≤ 4` P-cores —
  regions `≥ 4.50 MP` (`baseApple7HEVCPreferredPixels = 4_500_000`, e.g. `4K`
  `3840×2160`, `3682×2380`, `5K` `5120×2880`) on unmeasured or `≥ 1.5 Mbit/s` Rung-0
  links route directly to hardware `VTHEVCRegionEncoder` via
  `prefersHardwareHEVCForBaseApple7` without prewarming or allocating a `GSC4` DPB,
  while `< 4.50 MP` resolutions (`1080p`, 24" iMac `2240×1260`, `2560×1440` `3.69 MP`,
  13" Retina `2560×1600` `4.10 MP`) that pass `GSCRegionEncoder.fitsWorkingSet` run
  `GSC4` Tier 2 with 2-slot GPU/rANS overlap and step down hitlessly to hardware
  `HEVC` only if `start` refuses the working set or the rolling 3-of-5 `≥ 65 ms`
  continuous-motion overload latch fires, retrying `GSC4` on a new region after the
  `60 s` cooldown and preserving `< 1.5 Mbit/s` `GSC4` / `AV1` thin-link compact recovery).
  A Viewer advertises `videoGSC4` and AV1 independently only when its user opts in
  (**Use GSC4 4:4:4 video** and **Use AV1 video**, both default off), so codec
  selection remains the Viewer's choice; every default session runs HEVC.
- **GPU-native 4:4:4 screen codec (`GSC4`, `VideoCodec.gsc4 = 4`,
  `WireCaps.videoGSC4` bit 24; `GlassActGSCVideo` / `GlassActGSCDecode`,
  `rust/gpu-codec`):** std-only Rust + MSL 3.1 zero-chain screen codec running
  reversible `YCoCg-R` with adaptive `0` / `4:2:0` / `4:4:4` chroma (clamping
  transform residuals to `{Zero, Sub420}` when `vcap < 6 Mbit/s` or `q ≥ 36` and
  to low-frequency `Sub420` AC coefficients when `vcap < 1.5 Mbit/s` or `q ≥ 52`,
  while keeping `B8_PALETTE`, `B8_IBC`, `B8_CACHE`, and `Solid` in full `4:4:4`
  with zero wire change at `GSCC_VERSION = 1`), `32→16→8` R-D partitioning,
  `DCT`/`H_DCT`/`V_DCT`/`IDTX`/`DPCM`, 8-tap quarter-pel motion compensation
  across a 6-slot DPB, Pin-Drop intra/inter block copy, 8-color palette,
  1,024-slot glyph patch cache, 4-sided checkerboard intra, 5K non-translational
  high-churn fast inter tier (`EF_HIGH_CHURN_FAST` for full-screen film grain),
  and 32-lane `packed_lut` rANS. `Metal.framework` is resolved dynamically via
  `dlopen`/`dlsym` inside `rust/gpu-codec` so `libglassact_rust.a` introduces
  zero static `_MTL*` symbols into `HostNetworkService.xpc`.
  **Shader loops have one exit:** in `gsc4_encode.metal`, a loop with barriers or
  SIMD ops that a block's commit depends on ends only by its own condition, never
  by `break` or `return`; on an M5 Ultra, half the threads leaving a loop with a
  second exit skip the code after it. Before writing a block's tokens the encoder
  checks that its decision is one this frame can have (`DecisionLimits`); if any
  isn't, the frame isn't sent, and the next one is a key frame.
  **Old detail is refused:** above `q` 39, a 32×32 motion match that a shortcut would
  take on error alone is split instead when a 16×16 quadrant has far more detail
  than the source, or old window text stays on the background it uncovered. At the
  same steps, steps between pixels that a match shows and the source doesn't (false
  edges) add to its cost, and a smooth block left with them is coded once more in the
  next frame if its content hasn't changed: otherwise the faint sharp lines a window's
  edge leaves on the background would stay until a refine pass. Also at those steps, a smooth 16×16 block with no good match skips the 8×8 search and goes straight
  to the checkerboard intra pass, when the frame has no coarse layer.
  `GSCRegionEncoder` runs on all `Apple7+` Apple-silicon Macs (M1+) using strictly
  32-bit `atomic_uint` Metal atomics (including 32-bit coordinate-ordered
  `ref_hash_tables`, `28 MiB` across 7 DPB slots), pairs 26 core BGRA compute
  pipelines (`SharedEncoderPipelines`, with `k_enc_pass3b_odd8` ordered ahead of
  `k_enc_sb32_inter` and `#pragma clang loop unroll(disable)` on `16×16`/`32×32`
  DCT/IDCT outer chunks, split fast-probe `8×8`/`16×16` helpers, unified
  `16×16`/`32×32` reconstruction, and fused pass loops to shrink AGX shader IR)
  compiled synchronously in parallel across scoped `.userInitiated` worker
  threads in longest-kernel-first order plus 16 `OnceLock` optional pipelines
  (key/inter Pin-Drop IBC, post-motion wake/score, dering, YCoCg ingest; 42 total,
  prewarmed asynchronously on `gsc4-pso-prewarm` via `HostVideoEncoders.prepare` /
  `GSCRegionEncoder.prepare`, surfacing any Metal compiler diagnostic via
  `GSCRegionEncoder.preparationError` into Host status logs and failing `start` in
  O(1) via `GSCRegionEncoder.preparationFailed` if compilation ever fails),
  pre-resolved Objective-C selectors with `Cell`-deduplicated PSO/buffer bindings,
  persistent `cost_lut_buf`, parallel `par_tree` / `local_ins` tokenization, and
  `static RCP_LUT` + `OnceLock<RansMathLuts>` with
  `recommendedMaxWorkingSetSize` DPB safety gating and `GSCRateController`
  (`q ∈ 1...63`, `referenceQ = 24`, `maxBaseBitrate = 36 Mbit/s` under a
  `40 Mbit/s` single-region `VideoRateController.gsc4MaxRate` ceiling for
  keyframes, UI/text, and discrete transitions, paired with a `350 ms`
  time-decaying continuous-motion churn tracker `motionChurnScreens` that holds
  detection across interleaved 60 Hz 1-tile UI/caret ticks and switches
  sustained dense motion / `≥ 50 %`-screen jumps onto a resolution-scaled
  `continuousMotionBaseBitrate` (`6 Mbit/s + 2.5 bps/px` up to `30 Mbit/s`
  Balanced / `1.20×` up to `36 Mbit/s` Prefer Sharpness) and a perceptual
  inter quantizer floor (`continuousMotionMinQ = 24` Balanced,
  `sharpContinuousMotionMinQ = 22` Prefer Sharpness, dropping to
  `highHeadroomContinuousMotionMinQ = 21` / `19` on unpressured Tier-0 GPUs once
  `vcap ≥ 22 Mbit/s` or uncapped, while
  preserving `minQ = 8` and dense-frame `lastInterQ` hysteresis across sparse
  `coded ≤ 4` UI/caret ticks and `180 ms` settle refinement passes), per-64×64
  coded-superblock exponential model, `interLinkUS = 85 ms` thin-link burst clamp
  (with low-debt discrete disocclusion and drag burst headroom
  `lowDebtInterBudgetUS = 150 ms` / `lowDebtInterLinkUS = 125 ms` on `≥ 6 Mbit/s`
  links when `coded > 4` and `debtBits < burstHorizonBits`, charging `debtBits`
  immediately on frame 1 so sustained motion paces at the steady leaky-bucket rate
  while `< 6 Mbit/s` thin links stay strictly at `85 ms`),
  tapered `highRateKeyLinkUS = 350 ms` above `6.0 Mbit` (and `max(6.0 Mbit,
  0.50 × rate)` when `linkBitsPerSecond == nil` so uncapped app-limited regions
  never emit untapered `2.5 s` multi-megabyte keyframes) and voluntary mid-session
  `refreshDue` `refreshKeyLinkUS = 350 ms` / `refreshKeyBudgetUS = 875 ms` via
  `noteRefreshSync()`, `qstep`-aligned high-churn, startup, and thin-link
  ceilings (`q = 38` on `≥ 50 %` Prefer Sharpness motion, `q = 46` on `< 6 Mbit/s`
  caps and high-churn Balanced motion or `q = 48` when bucket-pressured, `q = 48`
  below `2.9 Mbit/s`, `q = 52` below `1.5 Mbit/s`, `q = 55` below `350 kbps`) with
  `< 10 Mbit/s` keyframe boost suppression, `< 240 kbps` / Rung 1
  `setCompactSyncRecovery(true)` `EF_COMPACT_SYNC` keyframes (`q = 63`,
  `compactRecoveryMaxSyncBytes = 20 KB`), zero-alloc `YCoCg-R` keyframe
  complexity prior, and a `≥ 2.9 Mbit/s`-gated single non-sync post-motion inter
  settle pass after a `150–180 ms` pause following `q ≥ 20` motion — capping
  `maxQOverride ≤ 35` (`postMotionRefine444MaxQ`, below `q = 36`'s `CLAMP_CHROMA_420`
  cutover) on `≥ 6 Mbit/s` links so `k_enc_wake_refine_sbs` re-encodes high-error
  reference superblocks in full `4:4:4` even after `q = 41..48` 5K motion without
  sending a keyframe. A whole pass held coarser than that by a slower link is made up
  for once: again whole once the link proves `≥ 6 Mbit/s`, else in slices. That pass
  rides only on frames changing at most 1/24 of the screen, so while more keeps moving
  (up to 1/4, on `≥ 6 Mbit/s` links and Tiers `0–1`) `GSCBusyRefine` sweeps the still
  part instead: `150 ms` after `q ≥ 30` wide motion, slices of up to 256 (Tier 1: 96)
  `32×32` blocks, fewer below `30 Mbit/s`, at least `50 ms` apart and only once rate
  control has paid for the last, so the moving part keeps its quantizer. One pass down
  the screen, `ggsc_metal_encoder_set_refine_wake_budget`, whose cursor the encoder
  keeps; only the blocks a slice wakes lose their exact-match skips). Motion's bitrate
  aim is what continuous motion may cost, which left short animations (Show Desktop)
  coarse on links with room to spare: `GSCMotionBurst` lets the first `600 ms` of wide
  motion (over 1/8 of the screen) after a `500 ms` rest spend up to `3×` the aim, within
  60 % of the link, and lets the settle pass start `80 ms` after such an animation. Only
  at Tier 0, without Smooth Motion, and with a link estimate of `≥ 20 Mbit/s` (or
  none): below that the extra data queues and lowers the estimate. The encoder also runs bit-exact in-loop deblock/dering postfiltering on GPU
  (`allow_filter`-gated off sharp UI), wraps its 3-slot page-aligned input ring
  directly as external zero-copy `MTLBuffer`s (`GGSCExternalBuffer`,
  `ggsc_metal_encoder_encode_ext`) with a lazy `4 KiB` internal `bgra_in`
  placeholder (`112 B/px` working set, saving `59 MB` at 5K) and 2-slot `RansSlot`
  pipelining that overlaps frame $N$'s CPU `StripWorkerPool` rANS serialization
  with frame $N+1$'s GPU compute command buffers (a slot is reserved from before
  its frame is prepared until that frame's rANS stage is over, so frame $N+2$
  waits rather than overwrite a frame still queued; if that stage fails, the frame and
  any already prepared from it are delivered empty, and the next one is a key frame,
  because the encoder's reference holds a picture the Viewer never got; plus dynamic `pal_pool_cap`
  sizing and wrap-safe `bump_alloc_*` pool guards), and pools its `GGSCMetalEncoder`
  (`MetalEncoderSession::reset`, `< 10 µs`, zero allocations per `INV-7`) plus its
  3-slot page-aligned input ring across region dissolves and Rung 1 restarts at
  matching `(width, height)` (`GSCRegionEncoder.SharedSessionPool`, `< 0.2 ms`
  `start` on `encodeQueue`), evicting immediately on geometry change, after 60 s
  idle, or on session end (`HostVideoEncoders.releaseIdleResources`), with
  `StripWorkerPool` sized to P-cores (`hw.perflevel0.physicalcpu`) and scheduled
  via `AtomicUsize` work-stealing.
  - **Adaptive GPU effort & live overload step-down (`GSCAdaptiveEffortPolicy`,
    `GSCRegionEncoder`, `HostEngine.stepDownOverloadedGSC4`):** `GSCRegionEncoder`
    tracks encode latency across three effort tiers (`tier ∈ 0...2`) with zero
    wire-format changes (`GSCC_VERSION = 1`):
    - **Floor tier (`floorTier`):** base `MTLGPUFamilyApple7` GPUs
      (`ggsc_is_base_apple7_gpu`: `!supportsFamily(Apple8)` and `≤ 4` P-cores,
      i.e. 7/8-core GPU M1) seed directly at `tier = 2` on `≥ 1920×1080` regions
      (`tier = 1` below `1080p`), avoiding cold-start Tier-0 latency spikes;
      `Apple8+` and M1 Pro/Max/Ultra start at `tier = 0` (`floorTier = 0`),
      bit-identical to unthrottled `GSC4`.
    - **Tier pruning, `< 8 %` `4:4:4` partial-UI preservation, & post-motion `4:4:4`
      refine:** `maxPendingFrames` tightens `3 → 2 → 2/1` across Tiers `0 → 1 → 2`
      (holding `2` in Tier 2 while `interWorkMS < 85 ms`, `tier2SinglePendingFrameMS`,
      so `50–80 ms` PIP video never serializes subsequent scrolling down to 1 slot, and
      clamping to `1` at `≥ 85 ms` to prevent multi-frame GPU queueing), while
      `postMotionRefine` remains enabled across all tiers (`0...2`) once motion pauses
      and `framesPending == 0`.
      Tier 1 (`GGSC_RATE_FLAG_EFFORT_FAST`) and Tier 2 (`EFFORT_FAST | EFFORT_FASTEST`)
      skip key/inter Pin-Drop IBC (`28 MiB` hash-table sweeps) and prune
      `16×16 → 4×8×8` splits via the zero-barrier `tg_mb16_split8_ui_proxy_32`
      screen-edge proxy (guarding `effort_fast` early-outs with `multicolor_fast`
      in `tg_mb16_split8_ui_proxy_32` and `!dense_ui && quad_homog` on
      `hc_inter_accept` / `fast_intra_accept` without `non_bimodal_coarse` so
      equal-`qstep` Tier-1 window drags and disocclusions match Tier-0 R-D quality
      without cliffs, while Tier 2 additionally switches to integer-pel MV search
      and `DeblockOnly` postfiltering without deringing, with Tier 1's quantization).
      Small partial UI updates (`< 8 %` changed 64×64 superblocks) and post-motion
      `isRefinePass` wakeups (across Tiers `0...2`, armed via
      `GGSC_RATE_FLAG_CLAMP_CHROMA_420` after `4:2:0`-clamped `q < 36` keyframes
      or `< 20`-`q` updates on `≥ 6 Mbit/s` links — including via
      `armInitialStartupRefineIfNeeded()` once a cold-start sync flight proves
      clean `≥ 8 Mbit/s` delivery — as well as `q ≥ 20` motion updates on
      `≥ 2.9 Mbit/s` links, with `maxQOverride ≤ 35` on `≥ 6 Mbit/s`, retaining
      `EFFORT_FAST` / `EFFORT_FASTEST` in Tiers `1` and `2` while omitting
      `CLAMP_CHROMA_420`, clearing stale pending refines if `vcap` drops below
      threshold, and suppressing further refines in that stream if a refine pass
      exceeds `120 ms`) preserve full `4:4:4` transform chroma for crisp text and
      carets, whereas keyframes and `≥ 8 %` updates clamp transform residuals to
      `{Zero, Sub420}` while keeping `B8_PALETTE`, `B8_CACHE`, and `Solid` in
      full `4:4:4` (and keeping `high_churn_fast` strictly for genuine 5K
      full-screen non-translational grain so partial photo slides still emit
      `has_coarse` DC bases). In Tier `≥ 1`, `GSCRateController` also caps
      `motionChurnScreens` inter-frame decay `dt` at `50 ms` whenever
      `changedFrac ≥ 0.20` and engages `continuousMotionMinQ` (`22`/`24`) plus
      `motionAimedBitrate` for `inContinuousMotion || changedFrac ≥ 0.30`, so
      low-FPS sub-50%-screen video windows never decay back to `minQ = 8` bursts.
    - **Escalation, recovery, & hitless live codec step-down:** `observeKey` /
      `observeInter` (fed the 2-slot overlapped stage bound
      `overlappedInterWorkMilliseconds = max(prepareSeconds, ransSeconds) × 1000`
      rather than `prepareSeconds + ransSeconds` so concurrent Stage-1 GPU+tokenize
      and Stage-2 rANS work never falsely steps fast `Apple8+` GPUs out of Tier 0
      `4:4:4`) step up after 3 consecutive `≥ 20 %`-changed frames strictly
      above `36 / 52 ms` (jumping immediately at `≥ 90 / 120 ms` on `floorTier > 0`,
      or after `2` consecutive `≥ 90 / 120 ms` frames / a single `≥ 180 / 240 ms`
      emergency frame on `floorTier == 0` GPUs so isolated Metal command-queue spikes
      do not falsely drop `Apple8+` Macs out of Tier 0; keys at `≥ 180 ms` &
      `0.150 ms/SB64` or `≥ 320 ms` & `0.190 ms/SB64`), recover one tier down
      (`≥ floorTier`) only after `5 s` at the current tier and 8 consecutive
      `≥ 20 %` frames whose projected full-frame cost (`workMS / max(0.50, codedShare)`)
      clears the lower tier's ceiling with `0.78×` headroom, and persist across dissolves in
      `SharedSessionPool` (preserving `lastStepUpTime` and same-resolution
      `fastStreak` across dissolves so short `< 5 s` bursts recover normally,
      decaying step-ups on `floorTier == 0` GPUs by at most `1` tier per formation
      after `15 s` `idleDecaySeconds` of inactivity for transient spikes or `60 s`
      `sustainedIdleDecaySeconds` for sustained step-ups, and clearing completely on
      `releaseCachedResources()` and 60 s idle eviction; `AdaptiveEffortPolicy`
      for Hybrid AV1 mirrors the same `max(0.50, codedShare)` projection, `≥ 20 %`-filtered
      `lastObservedTime`, and 1-tier `15 s / 60 s` cross-dissolve decay rules). If 4 consecutive `≥ 20 %` Tier-2 frames still take `≥ 85 ms`
      with EWMA `≥ 85 ms` (or, on `< 4.50 MP` base `Apple7` `floorTier ≥ 2` regions,
      a rolling 3-of-5 continuous-motion window of `≥ 8 %`-changed Tier-2 frames
      without `> 400 ms` true idle pauses — `(now - prevObservedTime) - workSeconds ≤
      baseApple7OverloadMaxIdleGapSeconds`, so `1 Hz` discrete page/tab switches never
      accumulate an overload streak while back-to-back slow encodes of any duration
      still latch — takes `≥ 65 ms` with EWMA `≥ 65 ms`), `isComputeOverloaded`
      latches (`VideoRegionEncoder.isComputeOverloaded`),
      `GSCRegionEncoder.stop()` tears down the session immediately instead of
      pooling its `28+ MB` DPB, and — whenever `AV1` or `HEVC` is also negotiated —
      `HostEngine.stepDownOverloadedGSC4` (`HostStats.videoCodecStepDowns`) sets
      `gsc4UnavailableForCurrentGrid = true` with `gsc4StepDownAtUS = nowUS`
      (reset on `resize`, or retried on non-base-`Apple7` GPUs and `< 4.50 MP` base
      `Apple7` GPUs on a newly formed region once the `60 s`
      `gsc4StepDownCooldownUS` expires — clearing stale `interWorkMS` on `seed()` — so
      transient GPU contention or temporary full-screen video does not permanently
      disable `GSC4`, while permanent `start` refusals and `≥ 4.50 MP` base `Apple7`
      grids keep `gsc4UnavailableForCurrentGrid` latched) and swaps
      `regionSlots[0]` hitlessly in place via a new `VIDEO_START` generation to
      2-region spatial tandem (when `canFormTandem`) or hardware `HEVC` (preferred
      on base `Apple7`) / `AV1` without `VIDEO_STOP`, overlay dissolve, or tile repaint.
  `GSCRegionDecoder` (18 process-wide cached compute pipelines warmed in parallel
  at `.userInitiated` QoS at app launch via `ViewerVideoDecoders.prepareGSC4Metal`
  and on session connect) runs on all `Apple7+` Macs (M1+) and
  iPads (A14+/M-series, suppressed under iPadOS Low Power Mode and per-`HELLO`
  `fitsMetalWorkingSet` checks) with a bit-exact CPU `DecoderSession` fallback.
- **2-region spatial tandem (`WireCaps.videoMultiRegion`, bit 22; `GLASSACT_NO_TANDEM=1`
  to opt out):** a single 5K encoder peaks around 55–65 fps on Apple Silicon
  (either hardware VT HEVC on the Media Engine or Hybrid AV1 on GPU+CPU). When
  `allowedVideoCodecs.first == VideoCodec.av1` — yielding automatically while
  single-region 4:4:4 `VideoCodec.gsc4` leads `negotiatedVideoCodecs` and remains
  eligible for the current grid (`!gsc4UnavailableForCurrentGrid`), including at
  `t = 0` while `GSC4` pipelines are still compiling so 2-region tandem never
  blocks the `1 → 1` live `GSC4` upgrade once ready, while engaging immediately if
  `GSC4.start` refuses the current grid's working set or in 10-bit/HDR — and both sides negotiate `videoMultiRegion`, `highRefresh`, Glass Act Hybrid AV1,
  and HEVC on a display ≥ 8 MP (`defaultTandemMinPixels = 8_000_000`, ≥ 4 tile
  rows) over a fast link (`≥ 20 Mbit/s` measured/capped rate, or unmeasured cold
  start on LAN-class RTT `srttUS ≤ 15 ms`; higher-RTT WAN paths start on
  single-region AV1 and upgrade in place via `upgradeRegionCodec` once
  throughput proves `≥ 20 Mbit/s` or once Hybrid AV1 kernels finish compiling),
  `HostEngine` splits the pinned full-screen region horizontally at
  `splitRow = r0 + (r1 - r0 + 1) / 2` (at 5K `5120×2880`: region 0 top 22 tile
  rows = `5120×1408` on hardware VT HEVC + region 1 bottom 23 tile rows =
  `5120×1472` on Glass Act Hybrid AV1).
  - Both halves share one page-aligned `regionPixels` buffer (`slot1.pixelByteOffset = h0 * w * 4`,
    zero extra copy or allocation) and one parallel `diffAndUpdateRegion` pass;
    if only one half changes on a tick, only that half's encoder submits.
  - Each slot owns independent `generation`, `framesPending`, `claimsInFlight`,
    `syncRequestPending`, `refreshQuietSinceUS`, and proportional bitrate cap
    under a tandem `videoRate.maxRateBytesPerSecond = 2 × VideoRateController.maxRate`
    (40 Mbit/s). A stall in either slot drops that codec from
    `negotiatedVideoCodecs`, dissolves both slots cleanly, and re-forms on the
    surviving codec as a single region.
  - **High-refresh encoder tuning (`VideoRegionEncoder.setTargetFrameRate`):**
    `HostEngine` calls `setTargetFrameRate(highRefreshNegotiated ? 120 : 60)`
    before `start(...)`. For `hz > 60`, `HybridRegionEncoder` lowers `NewPictureEffort.standard.minSuperblocks`
    from `2400` to `900` (matching `learnedPruneMinSuperblocks`) so half-5K
    (`1,840` SBs) slices stay on fast inter effort rather than falling back to
    full RDOQ+CDEF; 60 Hz sessions stay bit-identical.
- **Whose AV1** (`HostVideoEncoders`, `ViewerVideoDecoders`; the table
  below):
  - The Host's AV1 is Glass Act's own encoder (`HybridRegionEncoder`, the
    hybrid), on any Apple-silicon Mac (macOS 14.4+, MSL 3.1). Elsewhere
    (Intel, a VM's GPU) the Host offers HEVC only. Its kernels
    compile once a process, every one of them, started at launch
    (`HybridRegionEncoder.prepare`; `AV1HybridEncoder.compileKernels(includeGeneral: false)`
    covers the fixed-setting analysis kernels the live `.turbo` encoder uses
    while skipping 25 unused general analysis variants and leaving the
    GPU-closed-loop `k_recon` pipeline lazy). Pipeline compilation runs in
    parallel across CPU cores at `.userInitiated` QoS, overlapping the
    post-filter and main encoder libraries. Cold, after an install or update,
    that's seconds (historically 36 s on an M5 Ultra and 101 s on an M1 iMac
    when serial on `.utility` E-cores); once Metal has cached them, well under
    1 s. Until they have, the factory has no AV1 encoder and regions
    start on HEVC, not on a stalled queue. (26.11.1 left the analysis
    kernels to the first picture: 10 s cold on the M5 Ultra, past the
    stall limit below.) The app's build also compiles them offline
    (`scripts/build-rust --xcode --shaders`, with the Metal toolchain), as
    a check that they compile; it doesn't carry those metallibs, which
    would add 8.5 MB to the Host's download for 5.5 s of a cold start
    (BENCHMARKS, 2026-11-18).
  - libaom (`GlassActLibaom`, `AOMRegionEncoder`/`AOMRegionDecoder`, below)
    is decoupled from all shipping products (`Host`, `Viewer`, iPad `Viewer`,
    and `glassact` CLI) and kept strictly in tests and `glassact-bench` as an
    independent AV1 spec oracle and comparison baseline.
  - A Viewer with VideoToolbox's AV1 (M3 and later) decodes any AV1 (8-bit
    and 10-bit, verified by `VTRegionDecoder.canDecodeAV1_10Bit` for P010 and
    `'l10r'` session creation) and offers caps bits 1 and 7 (stripping AV1
    bits on 10-bit `HELLO` only if `supportsAV1_10Bit` is false). One without
    hardware AV1 decodes with Glass Act's own decoder (`OwnAV1RegionDecoder`),
    which takes only the hybrid's toolset (both 8-bit and 10-bit), and offers
    bit 7 but not 1 (both offer bit 8, reduced frames, below, for 8-bit
    sessions). Its region decoder is VideoToolbox's whenever
    it has it, since only then can an older libaom Host's streams come.
  - A Host whose AV1 is Glass Act's sends it under bit 1 or 7; an older
    released Host whose AV1 is libaom's sends it only under bit 1. Released
    Hosts don't know bit 7, and released Viewers never send it.
- **Reduced frames** (`ReducedFramesPolicy`, `HybridRegionEncoder`; caps
  bit 8, `videoReducedFrames`): Glass Act's AV1 codes a run of video at
  half size each way when its content is softer than the region (video
  scaled up to fill it), as AV1 reduced frames (`frame_size_override_flag`,
  the region as the render size). The Viewer shows them scaled up to the
  region, and offers the bit with either AV1 decoder:
  - VideoToolbox: its session asks for the region's size (it otherwise
    outputs a reduced frame at its coded size, and the size check drops
    it), which scores as vImage's Lanczos and costs nothing.
  - Glass Act's decoder (`OwnAV1RegionDecoder`): its own upscaler
    (`av1g_upscaler`, `rust/av1`'s `upscale`) scales the decoded Y, U and V
    up to their sizes at the region's (Lanczos-5 in integers, SIMD, on the
    decoder's threads; as close to the source as vImage's high-quality
    Lanczos or closer), which are then converted as a full-size frame's
    are. A 5K frame: 8.7 ms against 14 at full size on 14 cores,
    15 against 28 on 4 (BENCHMARKS, 2026-11-20). The Host's coded size is
    exactly half a side that's a multiple of 4, and a little under half
    another (`HybridRegionEncoder.half`); the upscaler takes any size.
  - A run: from the fourth inter frame in a row coding more than half its
    64×64s (a switch of screens is one, or three at worst).
  - The margin: the half-size round trip (Lanczos down and up, 8 bands of
    the luma, off the engine's queue, every 30 pictures) must lose 5 dB less
    than the run's coding did (the encoder's luma MSE, every 8th row of
    its decoded picture, `measuresLumaError`).
  - **Compute overload (`entersReducedForCompute`):** when already at the
    fastest effort tier (`AdaptiveEffortPolicy.tier >= 2`) on a wide region
    (`width >= 2048`), a sustained full-screen motion run (`run > 3`) whose
    inter work stays `>= 45 ms` switches to half size (4× fewer superblocks)
    regardless of content sharpness, unless the viewer prefers sharpness
    (`setPreferSharpness` / tighter `maxFrameQP`). While reduced, effort
    step-down is suppressed (`allowRecovery: false`) and half-size timings do
    not overwrite `Shared`'s full-size effort memory. Fast Macs stay in Tier 0
    and never engage this path.
  - Back at the region's size once two inter frames in a row code half their
    64×64s or fewer (`leavesReduced`). Each switch starts a new stream (one
    size a stream; no scaled references), so its first frame is a key frame,
    whose sequence header may carry another level (the stream's tiles); the
    region's one config holds.
  - The engine tells the encoder once a region starts
    (`setReducedFrames`), only with both sides' bit; HEVC and libaom never
    code them.
- **Codec id 3 for both encoders.** Both streams are standard AV1 with an
  `av1C` config, and the Viewer picks its decoder by what it has, not by
  who encoded. A new id would cost released M3 Viewers their AV1: they
  offer only bit 1, and to them an unknown id maps to the HEVC bit, so a
  START with it reaches VideoToolbox's decoder, which refuses it, and the
  region shows nothing. Negotiation, not the id, keeps libaom's streams
  from Glass Act's decoder.

  | Host ↓ · Viewer → | new, AV1 hardware | new, no AV1 hardware | released, AV1 hardware, opted in | AV1 off, or released without the hardware |
  |---|---|---|---|---|
  | new, Glass Act's encoder runs | Glass Act's AV1, VideoToolbox | Glass Act's AV1, Glass Act's decoder | Glass Act's AV1, VideoToolbox | HEVC |
  | new, Intel or a VM's GPU | HEVC | HEVC | HEVC | HEVC |
  | new, switched back to libaom | libaom's AV1, VideoToolbox | HEVC | libaom's AV1, VideoToolbox | HEVC |
  | released, Apple silicon (libaom) | libaom's AV1, VideoToolbox | HEVC | libaom's AV1, VideoToolbox | HEVC |
  | released, Intel | HEVC | HEVC | HEVC | HEVC |

  `AV1PairingTests` and `GSCPairingMatrixTests` run every cell through the
  engines (across 8-bit, 10-bit/HDR, thin/roomy links, Low Power Mode, and
  working-set refusals), the released peers as the caps they send;
  `AV1SessionQUICTests` and `GSCSessionQUICTests` run the live pairings over
  real QUIC (including live `AV1 → GSC4` upgrade and native zero-copy `IOSurface`
  vs CPU fallback parity).
- **Link-room gate (`LinkRoomPolicy`):** Both 8-bit `GSC4` (`VideoCodec.gsc4`) and
  Glass Act's Hybrid AV1 (`videoAV1FromGlassAct`) run immediately from `t = 0`
  regardless of `LinkRoomPolicy` — with `< 6 Mbit/s` `{Zero, Sub420}` /
  `< 1.5 Mbit/s` LF-only transform chroma clamping, `< 10 Mbit/s` keyframe boost
  suppression, `EF_COMPACT_SYNC` Rung 1 recovery (`recoverVideoRung1` keeps `GSC4`
  in place at `14.5–22.5 KB` per 5K sync frame), and the `80 kbps`
  `VideoRateController.hybridMinRate` floor on unmeasured / `≤ 500 kbps` links,
  `GSC4` spans `200 kbit/s` through `200 Mbit/s` without needing a thin-link AV1
  or HEVC fallback. Legacy libaom AV1 (`!videoAV1FromGlassAct`) still runs only
  while the link has room, and **Prefer Smooth Motion** (`smoothFloor`) still
  follows `LinkRoomPolicy`, judged once a second on the link estimate (§4.9):
  - A libaom session starts on HEVC.
  - Room turns on once the link delivered ≥ 6 Mbit/s over a span in the
    last 10 s.
  - Room turns off after 3 s in a row in which queued spans of the last 10 s
    carried < 4 Mbit/s and nothing delivered 6.
  - A Viewer that sends no RECEIVED gets room after 3 s, as before the
    policy.
  - A Viewer that prefers smooth motion gets libaom AV1 with or without room.
    Under smooth motion's trade (below) AV1 delivers more frames on a thin
    link than HEVC does under its own.
- A change applies when the next region forms, with one exception: a live
  region moves *up* to a codec the link comes to allow ahead of its own
  (`upgradeRegionCodec`, judged once a second): `GSC4` or Glass Act's AV1 once
  their Metal kernels finish compiling (the Host offers each only once ready), or
  libaom once the link has room. A screen that never stops moving never dissolves,
  so without this the first region's HEVC would last as long as the motion.
  Live (26.11.2, 2026-11-18) a lock screen's video ran HEVC at 19 Mbit/s for
  as long as it was shown. The move is in place: a new generation's
  VIDEO_START (every Viewer rebuilds the region's decoder on one) and a
  sync frame, with no STOP and no repaint. A live region never moves down for
  link room alone (a whole-screen sync frame mid-motion on a link near the
  threshold costs more than either codec alone, so a region on libaom AV1 keeps
  it until it dissolves), whereas sustained Tier-2 GPU/CPU compute overload
  (`isComputeOverloaded`) steps a live `GSC4` or `AV1` stream down hitlessly in
  place (`stepDownOverloadedGSC4` / `stepDownOverloadedAV1`).

**Lifecycle:**
- Each region's stream is a *generation*: a region gets a new one when it
  forms and when it moves to another codec (above). The viewer drops
  stragglers from older generations. A region that dissolves right after
  a move, before the new stream's VIDEO_START went, stops the generation
  the Viewer still shows (`regionShownGeneration`).
- **A stalled encoder ends its codec for the session.** VideoToolbox's calls
  are XPC to the system's encoder service, so `VTHEVCRegionEncoder` makes all
  of them on its own queue: one that never answers can't hold the engine's
  queue. `start` waits for the service at most 2 s. A frame still in the
  encoder after `videoEncoderStallUS` (3 s) means it stopped answering: the
  region dissolves with a full repaint and its codec leaves the negotiated
  list (`stalledVideoCodecs`, kept across an in-session resize). The next
  region forms on the next codec, so a stalled AV1 leaves HEVC; with none
  left, no region forms again in that session and tiles carry the screen
  (churning tiles going lossy-first via `0x0C WEBP` when the viewer advertises
  `lossyTiles`, settling exact lossless once still, §4.3). (Live, 2026-10-26: the service went silent for minutes right after
  a virtual display came up, and the session went black, then stopped
  answering PINGs. Live, 2026-11-17: Glass Act's AV1 didn't deliver its
  first picture in time, and before this the session lost HEVC with it.)
- **Persistent `GSC4` across quiescence & progressive `q = 1` in-stream lossless
  settle (`keepsPersistentGSC4AcrossQuiescence`, `GLASSACT_NO_PERSISTENT_GSC4=1` to
  opt out):** single-region 8-bit SDR `GSC4` stays pinned across quiescence instead
  of dissolving after `2.1 s` quiet into `VP8L` tile datagrams (yielding to legacy
  quiescence dissolve + GPU-scored two-tier JND `VP8L` repaint only in
  `isUltraThinVideoRegime`, during `videoRecoveryRung != 0`, on encoder empty-delivery
  streaks, or on proven `< 6 Mbit/s` thin links where estimated full-grid `TX_IDTX`
  settle exceeds `15 s`, `keepsPersistentGSC4WithinThinLinkSettleBudget`).
  - After the `+180 ms` perceptual `4:4:4` refine pass and `gscLosslessSettleQuietUS = 700 ms`
    of complete stillness (`lastAnyChangeUS`, with zero pending frames, zero transport
    video backlog, and `videoNetworkQueueUS < 60 ms`), `HostEngine` arms progressive
    `q = 1` (`qstep = 4`, `chroma_qstep = 4`, `FilterMode::None`, full `4:4:4`,
    unquantized `8×8` `TX_IDTX`, exact `0-SSE` skip/solid/IBC/palette, zero wire
    change under `GSCC_VERSION = 1`) inter slices via
    `ggsc_metal_encoder_set_lossless_wake_budget`. Each slice targets `~160 ms` of
    wire flight (`gscLosslessSettleSliceTargetUS`, spaced `≥ 120 ms` apart and
    bounded by `3,600 / 1,600 / 768` `32×32` superblocks per slice across Tiers
    `0 / 1 / 2`) so resumed user motion preempts within a single short flight and
    immediately resumes lossy inter streaming without tearing down the region.
  - **Prefer Smooth Motion settles sooner** (`losslessSettleQuietUS`), as its
    motion is coded for speed: after 300 ms, in slices `≥ 60 ms` apart. A slice
    that leaves more than two others to send puts the 700 ms back for 4 s, or
    until a picture is exact (`settleLeftMuchUS`), as paging through photos
    would otherwise throw away a slice a page.
  - `q = 1` settle slices bypass `GSCRateController` and `GSCAdaptiveEffortPolicy`
    observation so lossless `TX_IDTX` bit counts and timings never inflate lossy
    `logBitsPerSuperblock` or step Tier-0 GPUs up while idle. Each delivery reports
    remaining non-exact `32×32` superblocks in `GGSCEncodeInfo.sb_non_exact`
    (`CNT_SB_NON_EXACT`), draining monotonically to `0`
    (`hasSettledPersistentVideoRegion`, `INV-8` 100 % byte-exact presented pixels,
    `INV-10` zero datagrams or video frames once settled; uncovered right/bottom
    odd-dimension edge tiles continue settling via lossless `VP8L` canvas datagrams).
  - **Honest `TileLedger.ackedHash` & idle `SYNC_REQUEST` flushing:** because
    `VIDEO_FRAME` writes `ViewerEngine.overlay` rather than `ViewerEngine.canvas`,
    `noteSlotSettledLosslessly` clears owed and pre-formation lossy-pending tile
    obligations (`TileLedger.clearLossyPendingForExactOverlay`) and syncs
    `lastObservedHash` while preserving `ackedHash == 0` on unwritten canvas tiles,
    guaranteeing any later forced dissolve, Rung-2 fallback, or stream reset repaints
    `ViewerEngine.canvas` 100 % byte-exact; while a persistent `GSC4` region sits
    idle without incoming capture frames, `HostEngine.tick(nowUS:)` flushes any
    pending `SYNC_REQUEST` directly on the timer path.
- A non-persistent region (`HEVC`, `AV1`, 2-region tandem, 10-bit/HDR, or thin-link /
  explicitly disabled `GSC4`) dissolves:
  - after 2.1 s of quiet (`200 ms` / `12` ticks in the `< 350 kbit/s` ultra-thin
    video regime once the region's initial sync flight has drained), extended to
    6.3 s for paging. With `highRefresh`,
    re-forming within 2 s of a motion dissolve triggers the extension.
    Ordinary capture, saturated capture and the timer use the same deadline.
    Without the bit, the re-form window stays at 120 ticks and quiet can
    also end the region at 90 ticks (270 for paging). A frame touching
    fewer than 32 tiles counts as quiet, so typing returns to tiles.
    Quiescence dissolve (`canDissolveForQuiescence`) holds while any active slot
    is still awaiting its initial `VIDEO_START` (`!startSent`, bounded by
    `videoStartGraceUS = 3.0 s` from `regionFormedAtUS`, covering `framesPending == 0`
    too) or has fresh trailing work — either an active in-flight encode
    (`framesPending > 0` for `< videoTrailingDrainGraceUS = 1.5 s`) or recent
    `unsubmittedChanges` (`< videoUnsubmittedMaxAgeUS = 1.25 s`, or `144 ms` in
    the ultra-thin regime, refreshed upon initial `VIDEO_START` delivery) — so a
    transition frame captured while the previous picture was still encoding lands
    on the Viewer overlay (and in `GSC4`'s `recon_dpb` before
    `scorePerceptualTiles`) before `VIDEO_STOP`, while multi-second rate-gated
    debt on a thin link expires cleanly without dumping a stale video frame right
    before dissolve.
  - after consecutive empty encodes spanning 500 ms with `highRefresh`,
    otherwise after 30 empty encodes. Frames before START without its
    required config also count as empty.
  - when a frame is too large for the wire;
  - when the video stream resets, or when the host's thin-link delivery
    time-budget escalates to Rung 2 tile fallback (below).
- **Delivery time-budget & two-rung `RESET_STREAM` recovery (`checkVideoDeliveryBudget`):**
  before the link is measured (`startupCap = 3 Mbit/s`), a 5K cold-start sync
  frame (`220–340 KB`) or a sudden mid-session shaper drop can queue 10–15 s of
  reliable stream bytes on a `200 kbit/s` path. The host resets flight tracking
  (`resetVideoFlightTracking`) across `formRegion`, `dissolveRegion` (after
  `VIDEO_STOP`), and `revokeMedia()` (with `XPCHostTransport` synchronously
  converging `videoInFlightBytes` and `videoBacklogBytes` on `abortVideoStream`
  and `revokeMedia`, and `HostNetworkService` pushing immediate `0`-transition
  `.transportStats` updates) and tracks FIFO stream
  turnover of `transport.videoInFlightBytes` (`pending + stream.unacked()`)
  against `clamp(1.2 s + 2 × baseRTT, 1.5 s, 3.0 s)` (`+1.0 s` residual-queue
  allowance on Rung 1), sparing flights within `650 ms` of finishing at their
  measured drain rate, `< 16 KB` residual flights on Rung 0 (or initial cold-start
  sync flights with `< 64 KB` unsent remaining), and empty-backlog
  (`videoBacklogBytes == 0`) app-limited sparse `< 125 KB/s` UI streaming or
  uncongested `< 10 ms` `minRTT` LANs (`srtt < minRTT + 30 ms`):
  - **Stall restart (proven LAN):** on a `< 10 ms` path whose `RECEIVED` reports
    show `≥ 6 Mbit/s` delivered within the last `60 s` and since the last abort,
    the flight stalled on a link that isn't thin. The host truncates the stream
    and restarts the same codec at Rung 0 with an ordinary sync frame, setting
    `VideoRateController` and clamping `SendGovernor` to half the proven rate
    rather than to what drained during the stall. A path that proves nothing
    after the restart takes Rung 1 at the next blown budget. Each blown budget
    reaches the Host's log with its readings (`HostEngine.onVideoRecovery`).
  - **Rung 1 (compact sync on replacement `'V'` stream):** truncates the queued
    stream via `abortVideoStream()` (QUIC `RESET_STREAM` error `1`), clamps
    `VideoRateController` and `SendGovernor` to the measured drain rate
    (clearing pre-abort ring history), bumps `regionGeneration`, and submits a
    one-shot compact sync frame (`setCompactSyncRecovery(true)`: ½×½
    `ReducedFrames` when negotiated, `maxKeyTargetBits = 160 kbit` / `20 KB`,
    `qindex ≤ 252`) on the replacement `'V'` stream. Once that flight turns
    over, `videoRecoveryRung` resets to `0`.
  - **Rung 2 (governor-paced tile fallback):** if Rung 1 also blows its budget
    (or `canAbortVideoStream` is false), the host aborts the video stream,
    suppresses video formation for `8 s` (lifted early once `LinkEstimate`
    proves `≥ 250 kbit/s`), dissolves the region (`revealUnchanged: false`),
    and falls back to `SendGovernor`-paced `64×64` tile datagrams (`lossyTiles`
    `0x0C WEBP` on churning rects → exact lossless `VP8L`/`DELTA` settle).
- **Ultra-thin `< 350 kbit/s` (`~200 kbit/s`) Hybrid AV1 regime (`isUltraThinVideoRegime`):**
  when `bitrateCap` or `LinkEstimate` sits `≤ 350 kbit/s` on a non-LAN path (never
  from transient rate dips on `< 10 ms` `minRTT` LANs unless Rung 1 is active or the
  host is explicitly bandwidth-capped `≤ 350 kbit/s`) on
  Glass Act's Hybrid AV1, `VideoRateController.minRateBytesPerSecond` drops from
  `37.5 KB/s` (`300 kbit/s`, kept for HEVC/`GSC4`) to `10 KB/s` (`80 kbit/s`,
  `AV1Rate.minBitrateCap = 64 kbit/s`), `submitSlotFrame` coalesces motion to
  `~12–14 fps` (`72 ms` minimum inter-submit interval), `HybridRegionEncoder`
  aims at `75 %` of `vcap` (`~1.2–1.8 KB/frame`), auto-engages ½×½
  `ReducedFrames` on sync frames and heavy churn (`keyLinkUS = 800 ms`, key
  `qindex ≤ 252`, inter `qindex ≤ 192` with `reducedCeilingOffset` suppressed),
  and quiescence dissolves after `200 ms` quiet (scaled `3×` to `600 ms` under
  paging anti-thrash escalation) once the initial sync flight has
  drained.
- While the viewer has paused content (§4.10) the region idles: nothing is
  encoded and it doesn't dissolve, so resuming continues it.

**AV1 encoder** (`HybridRegionEncoder`, Glass Act's own: the Metal kernels
and the Rust closed loop, `GlassActHybridVideo`). It aims at a link-adaptive
share of the same base bitrate (`AV1Rate.baseBitrate`: `20 Mbit/s` at `12 bps/px`
for 8-bit 4:2:0; `36 Mbit/s` at `14 bps/px` for 10-bit/HDR, shared with
`VTHEVCRegionEncoder`) and link cap as HEVC: 40 % at ≤ 3.5 Mbit/s cap
(keeping bursts tight on thin links where 40 % delivers more frames), ramping
linearly to 70 % at ≥ 10 Mbit/s or uncapped (so fast Wi-Fi / LAN isn't pinned
at 8 Mbit/s = 40 % of the 20 Mbit/s base; 60 % under smooth motion), the same
quality ladder, the frame-QP ceiling mapped to libaom's quantizer scale and on
to qindex (34 → 42 → 168; smooth motion's ceiling quantizer 60, qindex 240).
`HybridRateController` picks each picture's qindex, budgeting by capture
time: `debtBits` drains over the full capture gap, while inter frames clamp the
interval EMA (`maxInterIntervalUS = 100 ms`), scale debt correction by the
clamped interval, and cap single inter-frame targets at `interLinkUS` (`85 ms`)
of `linkBitsPerSecond` (`vcap`) so pauses or send-gate skip stretches never
emit multi-hundred-KB super-frames that lock into a 2–3 fps `vskips`
oscillation. An initial key frame may spend 2.5 s of the aim and at most 1 s of
the link up to `highRateKeyFloorBits` (`6.0 Mbit`, tapering above `6.0 Mbit` to
`highRateKeyLinkUS = 350 ms` of `vcap` like `GSCRateController`), while a
mid-session quiet-settle re-sharpen (`refreshDue` → `VideoRegionEncoder.noteRefreshSync`)
spends at most `refreshKeyBudgetUS = 875 ms` of the aim and
`refreshKeyLinkUS = 350 ms` of `vcap` across all link rates so a settle
re-sharpen on a `~4 Mbit/s` link stays compact (~`300 ms` drain instead of a
`1.0–1.5 s` burst that stalls incoming animations). Key-frame base cost is
predicted from the picture's spatial complexity
(`AV1HybridEncoder.Picture.keyComplexity`, strided 2D minimum gradient on
Y + 0.75 × (U + V)) and a bounded online residual so dense photos don't
overshoot a thin link while text stays crisp under the 3 Mbit/s startup cap.
BGRA → I420 (full range, BT.709, as its sequence header says) runs on the
engine's queue into ref-counted pooled shared `MTLBuffer` triples
(`HybridRegionEncoder.Shared.PlanePool`, cleared on `trimWhenIdle`) using
incremental 64×64 sub-rect conversion (`I420Converter.convertRect`, parallel
across changed bands; single full-frame `vImage` pass when `≥ 75 %` of
superblocks changed) driven by the engine's change map unioned across the
slot's held frame history. On 64×64-aligned 4:2:0 regions (5K, 4K, QHD),
`AV1MetalEncoder` binds the pooled shared `MTLBuffer`s directly as `image.src`
with zero CPU→GPU upload copy (retaining `sourceOwner` / `keptRefOwner` until
GPU and post-filter completion); unaligned and 4:4:4 regions fall back to
`AV1MetalEncoder.sourcePool` padding. The encode runs on the encoder's own
queues and threads, one delivery per submit, one encoder per process. It spends
a third to a half of libaom's bytes at PSNR within 1–2 dB of it, and more
frames get through a 6 Mbit/s link (BENCHMARKS "the hybrid as a live video
encoder").
- **The change map and fused region diff.** Each tick while a region is active,
  `HostEngine.diffAndUpdateRegion` compares the capture directly against the
  reusable 16 KB-aligned `regionPixels` buffer in parallel across tile-row
  bands (`DispatchQueue.concurrentPerform`), copying only differing tile runs
  in place (zero writes on unchanged rows, no `regionScratch`, preallocated
  `regionTileChangedBuf` / `regionBandCounts` for `INV-7`). Each frame goes
  with the resulting map of 64×64s that changed since the frame the engine
  passed before (`encode(…changed:)`; nil for a stream's first), OR-ing every
  tick's changed tiles until a frame is passed, so frames it skipped are
  covered. The engine builds it from the region's own tile comparison, not from
  dirty rects. Both `HybridRegionEncoder`'s incremental BGRA → I420 conversion
  and the AV1 encoder's copy finder (`AV1HybridEncoder.Picture.changed`)
  process only the marked 64×64s, relying on conversion locality checked by
  `ConversionLocalityTests`. The adapter drops the map after a frame that
  didn't reach the stream. A 64×64 wrongly marked unchanged would be copied
  stale until it changes again or its tile is handed off (debug builds of the
  encoder check every one). HEVC ignores it.
- **Adaptive effort & live overload step-down (`AdaptiveEffortPolicy`,
  `AV1HybridEncoder.EffortProfile`, `HostEngine.stepDownOverloadedAV1`).**
  Fast Apple-silicon GPUs (`Apple8+` and M1 Pro/Max/Ultra, `floorTier = 0`) stay
  at Tier 0 (`nil` profile, bit-identical to the encoder's fixed defaults),
  whereas base `MTLGPUFamilyApple7` GPUs (`AV1ShaderSource.isBaseApple7GPU`:
  `supportsFamily(.apple7) && !supportsFamily(.apple8)`, non-paravirtual, and
  `hw.perflevel0.physicalcpu ≤ 4`, i.e. 7/8-core GPU M1; Swift-only so
  `libglassact_rust.a` carries `0` `_MTL*` symbols) seed `floorTier = 2` on
  `≥ 1920×1080` regions (`maxPendingFrames = 1` immediately from frame 0 even
  before `interWorkMS` is measured) and `floorTier = 1` below `1080p`. When
  actual encode times on slower GPUs exceed real-time compute thresholds — tracked from the
  effective per-frame work `max(max(analysis + filtersGPU, closedLoop +
  filters, writer), 0.60 × (gpu + cpu + writer))` on substantial inter frames
  (`≥ 20 %` or `≥ 180` coded 64×64s) and total + per-superblock cost on key
  frames (`keyTier1MS = 100 ms` / `0.095 ms/SB`; `keyTier2MS = 220 ms` /
  `0.105 ms/SB`) — `HybridRegionEncoder` passes a per-picture `EffortProfile`
  by value into `AV1HybridEncoder.submit`:
  - Tier 1 (`.fast`): engages `NewPictureEffort` at any resolution
    (`minSuperblocks = 0`) and on sub-50 % active windows (`> 20 %` or
    `≥ 200` coded 64×64s), lowers `learnedPruneMinSuperblocks` from 900 to
    200 (covering 1840-wide and 720p), drops 4×4/8×8 after frame 1 of a run
    (`0x1240`), and codes fast square-only (`0x1249`) key frames without
    RDOQ/CDEF.
  - Tier 2 (`.fastest`): drops 4×4 on key frames and frame 1 (`0x1248`,
    keeping 8×8 so text IntraBC stays active) and drops 8×8 from frame 2 of a
    run (`0x1240`), loosens learned pruning (`eps 0.10`, `modeEps 0.60`),
    disables angle deltas and inter closed-loop luma tx search, and uses
    `qindexDelta +12` on fast inter frames (`0` on key frames).
  - Step-down (`≥ floorTier`) requires a 5 s hold and 8 consecutive fast
    substantial frames whose full-frame projected work
    (`workMS / max(0.50, codedShare)`) also stays under the recovery bar
    (preventing `20–35 %` partial-window updates from bouncing a slow GPU out of Tier 2),
    and is suppressed while coding reduced-size frames (`allowRecovery: false`);
    quiet updates never reset a slow-GPU tier. New regions inherit the last
    observed full-size tier scaled by pixel count (`Shared`, cleared on
    `trimWhenIdle`, clamped `≥ floorTier`). If 4 consecutive substantial frames
    encoded at Tier 2 (`encodedAtTier ≥ 2`) still take `≥ 85 ms` with
    `interWorkMS ≥ 85 ms`, `isComputeOverloaded` latches and — whenever
    `VideoCodec.hevc` is also negotiated — `HostEngine.stepDownOverloadedAV1`
    (`HostStats.videoCodecStepDowns`) sets `av1UnavailableForCurrentGrid = true`
    (filtered out of `allowedVideoCodecs` and `recoverVideoRung1` so the 1 Hz
    `upgradeRegionCodec` loop never bounces back to `AV1`, reset on `resize`)
    and swaps the overloaded slot (single-region slot 0 or tandem slot 1)
    hitlessly in place to hardware `HEVC` via a new `VIDEO_START` generation
    with no `VIDEO_STOP` or lossless tile repaint.
- **Rust worker QoS and P-core tile sizing (`rust/av1/src/pool.rs`).** Worker
  threads request `QOS_CLASS_USER_INTERACTIVE` on Apple targets so macOS does
  not demote them to E-cores under load. Coarse tile-level passes (`code_tiles`
  and decoder tile threads when `threads == 0`) size to P-core count
  (`hw.perflevel0.physicalcpu`) to eliminate E-core stragglers on 4P+4E Macs,
  while fine-grained `32×32` work-stealing in the closed loop keeps all cores.

**libaom** (`GlassActLibaom`, `AOMRegionEncoder`, vendored test/bench-only;
the Host's AV1 before Glass Act's, never linked into shipping binaries):
realtime speed 9 with screen tools, CBR with a one-second
rate buffer, no dropped frames, key frames on demand (up to 15 average
frames each), at most 8 threads, arm64 only. It aims as above (at 100 % CBR
spent the link exactly and bursts made the send gate drop frames). BGRA →
I420 on the engine's queue, the encode on its own queue; one delivery per
submit. Against HEVC it was a sharpness and latency choice, not a bandwidth
saving (BENCHMARKS "AV1 back, as a Viewer opt-in").

**HEVC encoder** (`VTHEVCRegionEncoder`):
- Realtime, no B-frames, IDR only on demand, capture-time PTS.
- Large region frames (`≥ 1 MiB`) copy BGRA into the pooled `CVPixelBuffer` in
  8 parallel bands (`DispatchQueue.concurrentPerform`, single contiguous
  `copyMemory` per band when `dstStride == width * 4`).
- `MaxAllowedFrameQP = 34` is the quality floor. VideoToolbox reads it at a
  stream's first frame only: set later, it returns success and changes nothing.
  When the ceiling moves (below), a live region follows within a second by
  restarting its encoder in place (`restartsForCeiling`): always for a looser
  ceiling, and for a sharper one only while the link hasn't shown itself under
  20 Mbit/s and never under Prefer Smooth Motion. Otherwise the region's next
  stream takes it.
- Bitrate is set by `VideoRateController` (§4.9). Quality levels 0–3 step it
  by about 0.66× each.

**Submission** (newest-wins): a frame is submitted only while the encoder has
fewer than its `maxPendingFrames` pending and the rate gate passes. The limit is
2 unless the encoder says otherwise (at most `videoPendingFramesCap`, 4).
Glass Act's AV1 and HEVC wait for 3: with 2, neither keeps its pipeline full at
5K with 60 fps of changes (BENCHMARKS "three frames waiting"). `HybridRegionEncoder`
lower its `maxPendingFrames` dynamically to 2 (Tier ≥ 1) and 1 (`floorTier ≥ 2`
immediately from frame 0, or Tier 2 with EWMA ≥ 75 ms)
via `AdaptiveEffortPolicy` so slower GPUs do not stack hundreds of milliseconds of
stale frames in flight. Each submitted slot entry records the capture timestamp
of the `regionPixels` snapshot it encodes (`submitCaptureUS` ring; `submitNowUS`
for static heal/refine passes) so asynchronous encoder deliveries stamp
`VideoMessage.frame.captureUS` with the exact picture's capture time even when
newer captures arrive before completion. A frame waiting is latency only while the encoder is behind.
When a frame with changed pixels (`slotChanged > 0`) is skipped because the
encoder is full or `VideoRateController` is pacing, `regionSlots[s].unsubmittedChanges`
stays armed (up to `1.25 s` normal / `144 ms` ultra-thin) so static drains and
pre-gated 100 Hz timer ticks (`canFlushUnsubmittedOnTimer` + non-mutating
`VideoRateController.wouldAllowFrame`, which projects token refill and
phantom-debt clearing without inflating skip counters or `qualityWindowAttempts`)
flush the trailing picture automatically as soon as the encoder and rate gate
clear.
- A backlog skip with the encoder *not* full counts as bandwidth pressure. It
  steps the quality ladder by one level if ≥ 1/3 of a window was pressured,
  and back after 4 healthy windows. Each window needs 30 attempts and,
  with `highRefresh`, at least 500 ms. The queue jitter filter retains a
  full second of readings at 120 Hz. The pending-frame limits stay fixed.
- The viewer's QUALITY message bounds the level: a downscaled presentation
  raises its minimum, and a quality floor of n (1–3) caps it at n.
- **Prefer sharpness** (QUALITY `preferSharpness` = 1):
  - On an eligible low-RTT LAN (`CrispMotionGate`, above), starts cold directly
    with lossy VP8 first paint + striped VP8L keyframe (0 % video from frame 0,
    falling back to video if incompressible) and raises the sustained lossless
    motion budgets (`80 Mbit/s` / `7,500` VP8L tiles per 0.5 s / 5 ticks) before
    handing off to video.
  - Under pressure, the level holds and frame rate absorbs it instead: the
    send gate skips frames, newest wins.
  - With headroom, the frame-QP ceiling drops from 34 to
    `sharpMaxFrameQP` (28). It goes on after `sharpHealthyNeeded`
    pressure-free quality windows in a row (4 at first) and comes off at the
    first pressured window.
  - Each fall-back doubles the next wait, up to 64 windows, so a link that
    can't carry it settles at 34 instead of flapping.
  - A re-formed region starts under whichever ceiling is in effect, and
    turning the preference off restores 34 and the first wait.
- **HEVC: quality or latency** (`VideoRegionEncoder.setLatencyPriority`):
  VideoToolbox trades one for the other, so the preference decides.
  - Balanced and Prefer Sharpness encode for quality, at any refresh rate.
  - Prefer Smooth Motion sets `ExpectedFrameRate` (at least 120) and
    `PrioritizeEncodingSpeedOverQuality`, on any link and at any refresh rate:
    full 5K takes 27 ms a frame instead of 38, for 1.4–3 dB on text and
    scrolls (BENCHMARKS "HEVC: quality or latency").
  - VideoToolbox only reads them at a stream's start. A live region follows a
    changed preference within a second by restarting its encoder in place
    (`followEncoderSettings`: a new VIDEO_START and sync frame, no dissolve).
  - `GSC4` follows the same call without a restart. With Prefer Smooth Motion at
    most 2 frames wait in its encoder, where Tier 0 allows 3, but only while it
    is behind (`GSCBacklog`: encode time over 16.7 ms a frame, summed; behind
    from 150 ms until it is back to 0). While it keeps up, the third frame
    carries it over bursts (BENCHMARKS "Prefer Smooth Motion: a shorter `GSC4`
    queue while behind").
- **Codec by content** (Prefer Smooth Motion only, `followContentCodec`,
  `ContentCodecPolicy`): `GSC4` shows light changes and short bursts sooner,
  fast HEVC dense motion. A live region moves between them in place (a new
  VIDEO_START and sync frame, no dissolve).
  - To HEVC after 0.5 s of motion that costs `GSC4` too much, by the median of
    its last 32 frames: more than 1.1 s of encoding for the captures of one
    second (it can't keep up), or more than 26 ms a frame, HEVC's own time at
    5K, at 20 captures a second or more. The real capture rate matters: photos
    paged at 20 a second suit `GSC4`, the same cost at 60 doesn't.
  - Only on a link with room (`LinkRoomPolicy`) whose video rate
    hasn't backed off from `GSC4`'s 40 Mbit/s ceiling (HEVC's dense 5K60 is
    about 35) and whose capacity hasn't read below it, and that has carried
    20 Mbit/s unless its RTT is a LAN's (15 ms).
  - HEVC keeps `GSC4`'s 40 Mbit/s send ceiling instead of 4:2:0's 20.
  - HEVC then runs at a looser frame-QP ceiling (42, not 34), set before its
    first frame: at 34 dense motion took up to twice `GSC4`'s bytes, and at 38
    it lost frames on 30–60 Mbit/s links.
  - Back to `GSC4` after 1 s in which no capture changed over 20 % of the
    region's 64×64s, before a still region would dissolve. The sync frame is
    then out of the way of motion, and `GSC4` can sharpen the picture.
  - Returning to HEVC within 5 s of leaving it doubles the shortest stay there,
    from 1 s up to 8 s.
- **Prefer smooth motion** (QUALITY preference 2, to a host advertising
  caps bit 3): while the link has no room (`LinkRoomPolicy`, the judgement
  the AV1 choice uses), the frame-QP ceiling loosens from 34 to
  `smoothMaxFrameQP` (38); once it has room, 34 again. On 2–3 Mbit/s links
  that delivers about 2× the frames on photos and cuts scrolling's queue
  delay, for softer moving content. It follows the link, not pressure, so
  the smaller frames can't switch it off themselves. A session starts
  without room, so the first second or two of a fast link runs at 38.
  - The encoder makes its own trade on top (`setSmoothMotion`). HEVC's is
    the ceiling alone. AV1 swaps the mapped ceiling for libaom quantizer 60
    and aims at 60 % of the target instead of 40 %: the looser ceiling
    shrinks frames so more get through, and the higher aim buys back most
    of the sharpness that costs.
  - With AV1 negotiated, the session runs AV1 on a thin link too (above).
    A region already formed on HEVC keeps it until it dissolves, so the
    viewer sends its stored QUALITY right behind HELLO_OK, before the
    first region forms, with scale 100 until its window lays out.

**Overlay:**
- The viewer decodes into an overlay buffer, never into the canvas.
- On dissolve, STOP carries a **reveal bitmap**: tiles whose last frame hash
  equals `ackedHash` return to the canvas for free. The rest are repainted
  through the tile path (`INV-8`).
- **Two-tier perceptual post-dissolve settle (`GSC4`, `GLASSACT_NO_PERCEPTUAL_SETTLE=1`
  to disable):** because the Viewer keeps holding the dissolved video overlay
  underneath unrevealed tiles until each tile's lossless record arrives, the
  order in which cold repaint tiles drain determines how quickly visible coding
  artifacts disappear. Before stopping a single-region `GSC4` encoder (`slot.encoder.stop()`),
  `dissolveRegion` invokes `VideoRegionEncoder.scorePerceptualTiles`
  (`GSCRegionEncoder` → `ggsc_metal_encoder_score_tiles_64` / `k_enc_score_tiles_64`,
  one 32-thread `Apple7+` Metal SIMD threadgroup per `64×64` tile comparing the
  GPU-resident `YCoCg-R` reference reconstruction `recon_dpb[prev_slots[0]]`
  against `regionPixels` via `score = clamp(0.70·rmse + 0.30·max_err, 0, 255)` in
  `4×` quarter-step `YCoCg` units, `0` steady-state heap allocations per `INV-7`
  under `StreamContext.encoderLock`), syncs `lastObservedHash` on cold repaint
  tiles against `regionHashes` so full-scan ticks distinguish fresh post-dissolve
  user input from unchanged dissolve debt, and assigns each cold tile's
  `TileLedger` repaint bucket (`4` for `> 96`, `3` for `49...96`, `2` for
  `25...48` in Tier 1, catching `4:2:0` colored-text chroma fringe and mild UI
  ringing immediately; `1` for HVS-masked sub-JND `1...24` and `0` for
  `score == 0` already-exact overlay tiles in Tier 2, `perceptualJNDScore = 24`).
  Every cold tile remains queued in
  `pendingRepaint` and drains to byte-exact lossless (`INV-8`) with zero wire or
  capability changes (`WireVersion.current` and `GSCC_VERSION = 1` unchanged),
  working transparently with every released Viewer.

**Per-tile handoff:**
- Frames carry claims (§3.7). A generation's first frame claims every tile.
- Persistent in-stream `GSC4` (`keepsPersistentGSC4AcrossQuiescence`, which settles
  the entire overlay to bit-exact RGB via progressive `q = 1` inter slices)
  suppresses `handOffStillTiles` mid-stream `REVEAL`s and record handoffs so still
  tiles never punch transient holes in the active overlay.
- For non-persistent regions, a claimed tile that has been still for 1 s hands back
  in one of two ways:
  - **REVEAL**, which is free when the canvas already holds its hash, gated on
    `slotRevealAllowed` (`!syncRequestPending`, `pendingSyncs == 0`,
    `framesPending == 0`, `!unsubmittedChanges`) and `!claimPending[idx]` /
    `!claimsInFlight` so `REVEAL` never races ahead of an unsubmitted or in-flight
    async video frame;
  - or a **lossless record** through the tile path, whose seq beats the claim
    stamp. This one is gated: no large update for 2 s, and a real change
    within the last 1 s.
- If a tile is re-claimed within 10 s, its backoff doubles.

**Re-sharpen:** a forced sync frame is sent once the region has been quiet for ≥ 1 s
and the last sync is ≥ 5 s old, provided either:
- the damage since that sync covers ≥ 1/10 of the region, or
- the bitrate cap has at least doubled.

…and only while something still keeps the region alive (an update of
≥ 32 tiles within the last 1 s, the record handoff's own test). A region
that nothing keeps alive is counting down to its dissolve, whose lossless
repaint makes it exact anyway; a keyframe then would be a full-screen
burst for a second or two of sharper video.

**Sync requests:** a SYNC_REQUEST (§3.5) from the viewer means its decoder
lost the stream (§5). The host answers with a forced sync frame on the next
serviced tick, even if the region didn't change.
- Only the live region's current generation counts. A request for another
  region, an older generation, or a region whose START hasn't gone out is
  ignored. A new generation starts on a sync frame anyway.
- At most one answer every 500 ms (`syncRequestMinIntervalUS`). A request
  inside that window isn't dropped: it waits, and any number of them
  coalesce into one sync frame when the window ends. Sync frames are the
  most expensive frames there are, and the request comes from the peer, so
  a viewer asking on every frame still costs at most 2 sync frames a second.
- Any sync frame answers a pending request, a re-sharpen included. The
  answer also counts as the region's last sync for the re-sharpen.
- The answer re-claims every tile the host believes shows video, because
  the viewer dropped the claims of the frames it couldn't decode. Tiles
  already back on their exact canvas copy stay there.
- The parameter sets don't change within a generation and travel only in
  START. The viewer rebuilds its decoder from them, so the sync frame alone
  is enough.

### 4.7 Lossless keyframes (`HostEngine+Keyframes`, `KeyframeApplier`)

**Encoding:** a rect is encoded as 8 parallel stripes (≤ 7 MB; effort 0 at
≥ 1.8 MB/s send rate, effort 1 below) and sent as KEYFRAME on the reliable
video stream: `KeyframeCodec.vp8lStriped` (1) in 8-bit sessions, or
`KeyframeCodec.webpl10Striped` (4, 8+2 bit-split `WebPL10Codec` per stripe) in
10-bit/HDR sessions (`WireCaps.color10Bit`; skipped only when `webpl10Enabled`
is disabled). The covered tiles
go in flight under the keyframe's seq.

**Applying:**
- The viewer validates codec vs active `colorMode` (`4`/`5` require 10-bit,
  `3` requires 8-bit), decodes the stripes in parallel into reusable scratch
  (`INV-7`), applies tile by tile under LWW, advances `tileSeq` (lossless
  codecs `1`/`4` only), and sends KEYFRAME_ACK.
- The host then commits through the seq guard.
- Timeout is `max(5·SRTT, 2 s) + serializationUS`, where `serializationUS` uses
  the known link throughput (`linkCapacityBytesPerSecond`, `.capped`,
  `videoRate.rate`, `LinkEstimate` delivered throughput, or post-slow-start
  non-encode-bound `governor.autoRate`, clamped to `125 KB/s...50 MB/s` and
  `≤ 13 s` over `kfSentBytes + lastLossyFirstPaintBytes`) when available and
  falls back to `streamBytes / 50` when unmeasured. A timed-out keyframe sends
  its tiles cold.

**Used for:**
- the cold start of video-less sessions (headless agents,
  `GLASSACT_TILE_ONLY`), behind a lossy first paint;
- the cold-start fallback when the video encoder fails to start.

**Transient lossy paints** (`KeyframeCodec` 3 in 8-bit, `KeyframeCodec` 5
MSB8-VP8 in 10-bit/HDR) are the cold-start first paint. They
blit without advancing `tileSeq` and are never ACKed; codec 5 decodes MSB8
VP8 into `'l10r'` RGB10A2 via `(c8 << 2) | (c8 >> 6)` (`a = 3`) so the
Viewer shows an immediate full-resolution picture while the lossless
`webpl10Striped` keyframe (or tile flood) converges bit-exact behind it.

### 4.8 Scroll, cache and DELTA

**SCROLL** (`HostEngine+Scroll`):
- **Detection** runs on heavy ticks only, over the churn bbox:
  - vertical: row-signature votes;
  - horizontal: column signatures;
  - 2-D drag: a 128×128 anchor probe, ±640 px.
- **Verification:** every destination is memcmp-verified against the ACKed
  shadow, and the sources must be settled (INV-3).
- **Emission:**
  - SCROLL goes on **control**, with its own seq. The residual batch gets a
    strictly newer seq.
  - The host mirrors the shift on its shadow, promotes the known destinations
    speculatively, and clears the in-flight slots in the rect.
- **On the viewer:** the shift is LWW-gated per tile.
- **Repair** comes in SCROLL_ACK:
  - destinations of skipped sources go cold;
  - a digest mismatch demotes the whole rect;
  - a scroll un-ACKed within 32 newer scrolls is demoted.
- Scrolls that overlap a video region are suppressed.

**Tile cache** (`HostTileCache` / `ViewerTileCache`, 4096 slots):
- Content-addressed by xxh64 on the host and memcmp-verified; slot-addressed
  on the wire.
- **Host side:**
  - A slot is reused only when it is quiescent.
  - A slot is REF-able only after its STORE commits.
  - A STORE commits on ACK, and only while the tile still owns its slot.
- **Viewer side:**
  - A STORE stores on receipt, regardless of whether it won the canvas LWW.
  - A REF is hash-guarded. A miss NACKs, and the host then unindexes the slot.

**DELTA:**
- The base must be ACKed with nothing in flight, and the payload carries the
  base hash.
- Two modes compete against full-tile encodings: mode 0 (whole-tile XOR:
  LZ4, LZBITMAP when not probing VP8L, and sparsity-/compressibility-gated
  VP8L at effort ≤ 1 on CPU-VP8L-probed tiles) and mode 1 (absolute
  changed-bbox sub-rect: RAW, LZ4, LZBITMAP, budgeted VP8L). Both modes use
  `exact = 1` VP8L so opaque XOR pixels (`alpha = 0`) preserve exact RGB.
- The viewer hashes its tile. On a mismatch it drops the record and sends
  DELTA_NACK.
- The host's `repairAfterDeltaNack` zeroes `ackedHash` and clears the slot
  under the seq guard, so the bitmap ACK for that send counts as stale.

### 4.9 Rate control and pacing

**`SendGovernor`** — a token bucket for tiles:
- The bucket holds 0.25 s of rate, clamped between `max(2 KB, min(16 KB, admissionEstimate))`
  and 16 MB. Starting at 16 KB admits one RAW tile immediately, while shrinking
  the burst floor with `tileEstimate` on compressed tiles keeps `< 256 kbit/s`
  paths from dumping multi-hundred-millisecond bursts; a 64 KB minimum alone
  queues 1.75 s at 0.3 Mbit/s.
- **Automatic** mode:
  - Slow start at 2 MB/s. When the final HELLO round trip is ≥ 150 ms,
    start at 32 KB / RTT (floored at 8 KB/s) and shrink the initial bucket
    before the first tile batch. The handshake also seeds the delay baseline
    on these long paths, before tile traffic can build a queue.
  - Double per growth step until the first backoff; after that, ×1.25 (or
    ×1.10 every `max(400 ms, pathDelayUS)` below 50 KB/s so ultra-thin links
    don't overshoot their queue sensor lag).
    Steps wait at least max(200 ms, the tile-path delay EWMA), and growth
    also observes the 400 ms hold after a queue/loss decrease. A LAN still
    reaches 100 MB/s in about 1.2 s.
  - Growth happens only while the governor is the limit and the standing
    queue is < 20 ms. Standing queue is the minimum path delay in the last
    two 200 ms windows minus its 10–20 s baseline. A gap longer than both
    recent windows expires the old clean sample. The baseline still ages
    so a route change can be learned.
  - A standing queue > 60 ms backs off to 0.9 × the measured delivery rate;
    > 200 ms halves the rate, or drops to 0.9 × delivery if that's lower.
    Delivery is a reading of the link only while the governor is the limit,
    so it's measured over the current limited stretch (decisions with
    tiles deferred since the last), its last second at most, plus any proven
    concurrent video throughput (`concurrentVideoBytesPerSecond`) sharing the
    same bottleneck (with active-video queue cuts floored at
    `concurrentHeadroomShare = 15 %` of concurrent video throughput, matching
    `1 − VideoRateController.capFraction`, so per-tile `handoff record`
    trickles sent alongside video's `60 ms` target queue never collapse
    `autoRate` into the `< 50 KB/s` ultra-thin crawl regime). An
    app-limited sender's delivery is what it chose to send, and over a
    quiet screen the old 16-sample window spanned minutes of it.
  - App-limited (nothing deferred), a queue > 60 ms backs off ×0.9 (and while
    concurrent video is active, `concurrentBytesPerSecond > 0`, a severe queue
    > 200 ms also holds instead of halving) only
    while the tiles delivered in the last second are at least half the
    rate; under that the queue isn't ours to drain and the rate holds (`queueHolds`, as
    `notOurs` does for video). On a jittery path, such as Wi-Fi power save
    where an idle path's latency swings 15–130 ms, cutting per reading
    walked a quiet screen's rate to the floor, which growth (limiting,
    < 20 ms) rarely wins back. A menu then went out over many ticks,
    torn (#143). A queue our own bursts build still shows as severe.
  - A large batch that times out mostly unconfirmed halves the rate and holds
    for 1 s.
  - Encode duty caps growth: none above 50 %, and ×0.85 above 75 %.
  - The floor is 8 KB/s (64 kbit/s), with queue thresholds below 50 KB/s
    accounting for 1–2 MTU serialization time onto the link.
  - The rate is an admission budget, not a capacity estimate: two open
    batches and other engine gates can limit actual traffic below it. The
    reliable cold-start keyframes (§4.7) do not use this tile bucket.
  - **Post-dissolve `ackDelayUS` clamp, WAN burst cap & floor restoration
    (`capForPostDissolve`, `restoreForPostDissolve`):**
    while a video region runs, `ackDelayUS` receives no fresh datagram-batch
    samples if `openBatchCount == 0`, so a pre-video multi-megabyte burst ACK
    delay (`≥ 1.5 s`) would otherwise leave the §4.4 batch timeout floored at
    `min(2·ackDelay, 3 s)` and stall the post-dissolve settle for 3 s on any
    dropped datagram; `dissolveRegion` clamps stale `ackDelayUS` when
    `openBatchCount == 0` to `min(ackDelayUS, max(srttUS, governor.minPathUS +
    governor.queueDelayUS))`. Meanwhile `SendGovernor` can either sit idle at
    `10–50 MB/s` (`80–400 Mbit/s`) with a full `0.25 s` burst bucket and a
    `tileEstimate` decayed to `256 B` by small `DELTA` / `CACHE REF` batches,
    or sit backed off near video's `15 %` spare headroom after background
    `handoff record`s shared the path with an active video stream. When
    `dissolveRegion` stops video and queues cold repaint tiles, `HostEngine`
    re-floors `tileEstimate` to `2 KB` (`VP8L`'s geometric mean), caps an
    over-link `autoRate` down to the link ceiling on any path with a
    `LinkEstimate` queued-capacity reading, a WAN SRTT (`> 15 ms`, using
    `max(vlink, link rx)` or `max(wanInitialFloor, link rx)` before
    `LinkEstimate` engages), or — on `≤ 15 ms` LAN when `LinkEstimate` is
    unmeasured — a measured `vlink` (`videoRate.linkMeasurements > 0` and
    recently link-pressured via `wasRecentlyLinkPressured`) below the active
    video ceiling, **and** restores a video-starved `autoRate` up to `0.9 ×` the
    proven clean link drain (`LinkEstimate` capacity or `max(vlink, link rx)`,
    skipped on Rung 2 aborts or active datagram loss hold). On measured/WAN paths
    (`capForPostDissolve`), it exits slow start and caps `tokens` to one `50 ms`
    (`owedBurstUS`) slice; on an uncongested low-RTT LAN without an upper ceiling
    (`restoreForPostDissolve`), it preserves `slowStart` and the quarter-second
    slow-start burst bucket whenever neither `LinkEstimate` nor `videoRate.rate`
    has proven a sub-`6.25 MB/s` (`50 Mbit/s`) link (`!provenSubCrisp`), so
    `CrispMotionGate` remains eligible after a calm `400 ms` cold-start dissolve
    (and `rearmUncongestedLANSlowStartIfNeeded` re-arms `slowStart` when no `60 s`
    `LinkEstimate` capacity `< 6.25 MB/s` exists, clamping re-armed `2×` probes at
    `lastSlowStartExitRate` before stepping `1.25×` to `6.25 MB/s` and backing off
    exponentially `10 → 20 → 40 → 60 s` across repeated sub-`6.25 MB/s` congestion
    cuts if an earlier transient backoff left `autoRate` stranded between
    `2 MB/s` and `6.25 MB/s` behind Point 1 pre-pack video formation). Unchanged
    full-scan `pendingRepaint` tiles count against `owedCap` while preserving full
    `governorBudget` priority for fresh user damage and leaving uncongested
    fast LANs unthrottled.
- **Capped** mode is a fixed 25, 50 or 100 Mbit/s (Host › Bandwidth).

**`PaceController`** sets the transport's datagram pacer, 10–120 MB/s, from
ACK-bitmap loss:
- loss > 10 % moves toward `rate × (1 − loss)`, at most halving;
- loss ≤ 2 % on a ≥ 2 MB batch probes up by 1/16.
- On real-QUIC WAN sessions (`tracksVideoInFlight` and `srttUS > 15 ms`),
  `HostEngine.effectiveDatagramPaceRate` shapes the transport pacer to
  `min(pace.rate, max(2.5 MB/s, 1.35 × governor + concurrentVideo))` so
  post-dissolve multi-fragment VP8L batches do not micro-burst at LAN speed
  into Tailscale `utun` or ISP uplinks while `< 15 Mbit/s` links still expose
  their bottleneck queue to `SendGovernor` slow-start probes, and LAN paths keep
  full `pace.rate`.

**`VideoRateController`:**
- Measures drain rate in 250 ms windows (`noteRegionBoundary()` resets the
  partial observation window across region formation and dissolve without
  inventing tokens or clearing `rate` / `startupCap`, and while `rate == 0`,
  `notOurs` ignores standing queues built by post-dissolve tile bursts whenever
  video offered `< 25 %` of `startupCap`).
- The send gate (`frameGate`) distinguishes real transport backlog
  (`backlogBytes >= rate × 60 ms`) from self-imposed pacing (token bucket
  debt or estimated bytes already in flight inside an async encoder pipeline,
  tracked via separate inter- and sync-frame EWMAs — with `frameBytesEWMA`
  clamping isolated 1-frame spikes to `1.35×` before fast-attacking at `0.5` on
  2 consecutive large frames and `pendingVideoBytes` scaling each pending inter
  submit by `submitChangedFraction / frameChangedFracEWMA` while pricing `q = 1`
  lossless settle slices from `lastLosslessSettleSB32Budget × estimatedLosslessBytesPerSB32` —
  so keyframes and single-frame window-close disocclusions don't inflate
  subsequent partial window-drag P-frame estimates into `vpace` throttling while
  a 3-frame full-screen pipeline still can't dump multi-frame
  bursts into a small cwnd/bucket). Only real transport backlog marks
  `hostLimited` and charges bandwidth pressure to the quality ladder;
  self-imposed pacing skips newest-wins without feeding the paced rate back
  into `LinkEstimate` or downgrading quality. The encoder cap is 0.85 × the
  estimate.
- It backs off when queueing delay is > 60 ms and probes when it is < 30 ms,
  with CUBIC-style recovery (seeding `pushbackRate` from `startupCap` and
  entering `recovering` even on an initial `rate == 0` connect-time stall, while
  ignoring unqueued `< 32 KB` initial-`cwnd` slow-start quanta on real QUIC
  transports when `networkQueueUS < 30 ms`). The delay is the transport's SRTT − min RTT.
  A cut also needs the latest PING's RTT − the minimum PING RTT (when a
  PONG came within 2 s of `max(lastEncodeNowUS, latestEngineNowUS)`) over 60 ms:
  SRTT stays high for ~20 s after a burst drains and would keep cutting a
  starved stream. Growth doesn't use the PING: one reading can land between
  bursts on a link that is filling.
- It starts capped at 3 Mbit/s until the link is measured (with
  `HostEngine.effectiveBitrateCap(for:)` lifting single-region `GSC4`'s encoder cap
  to a `6 Mbit/s` `gsc4LowRTTStartupFloorBps` floor — matching
  `GSCRegionEncoder.chroma420CapBps` and bounded by `RateLimit.capped` — on clean
  unmeasured `0 < srttUS ≤ 15 ms` paths while `videoNetworkQueueUS < 30 ms`,
  unpressured, and at Rung 0 so frame 0 opens in full `4:4:4` instead of `< 6 Mbit/s`
  `4:2:0`, dropping immediately to `3 Mbit/s` via per-slot `lastAppliedBitrateCap`
  if mid-window backlog or queue appears), then rises ×1.25 (`1.35×`
  `fastStartupProbeFactor` above `6 Mbit/s` when `backlogBytes == 0` and queue
  `< 15 ms`) per clean window once active sends utilize at least `25 %` of the
  current `startupCap` / `rate` — or, on an ultra-clean empty-backlog `< 15 ms`
  queue path below `partialStartupProbeCeilingBps = 12 Mbit/s`, once active
  partial-screen desktop motion (`≥ 150 kbit/s`) reaches `≥ 16.7 %` of `cap`
  (unlocking `4:4:4` and keyframe boost without ever clearing `startupCap` to
  `nil` before multi-megabit traffic is tested; on real QUIC, clean delivery of
  an initial `≥ 48 KB` sync flight at `≥ 8 Mbit/s` with `< 20 ms` queue also
  floors `startupCap` at `max(6 Mbit/s, 0.75 × provenBps)` up to `12 Mbit/s` via
  `noteProvenCleanDeliveryFloor`). The range is 300 kbit/s–20 Mbit/s (`80 kbit/s–20 Mbit/s`
  when running Glass Act Hybrid AV1, §4.6; up to 40 Mbit/s across 2 tandem
  slots, a single 4:4:4 `GSC4` region, or a `≥ 2.0 MP` 10-bit/HDR region, updated across formation, in-place
  codec upgrade, recovery, and dissolve). Once a keyframe burst has been
  fully QUIC-ACKed by the Viewer (`videoInFlightBytes == 0`) on a clean path
  (`min(networkQueueUS, freshQueueUS) < 30 ms`), `observe` (and
  `wouldAllowFrame`) clears leftover phantom negative token
  debt so resumed motion submits immediately instead of waiting out an
  underestimated drain rate. While unmeasured
  (`rate == 0`), `queueLimitBytes` starts at `initialQueueBytes` (64 KB) so a
  thin link never piles up startup lag, and widens to `targetQueueUS` (60 ms)
  of the proven clean `startupCap` ramp (up to uncapped 20 Mbit/s → 150 KB)
  once the ramp exceeds 8.7 Mbit/s so full-screen frames on fast Wi-Fi/LAN do
  not trip false `.backlog` skips.
- **Link ceiling:** the host's drain readings only see bytes leave it; on a
  deep-buffered path they leave 2–3× faster than the link carries them. With
  `deliveryReports`, `LinkEstimate` turns the viewer's RECEIVED reports into
  a delivered rate (each over ≥ 1 s of the viewer's clock, since bytes land
  in bursts, queried at `max(lastEncodeNowUS, latestEngineNowUS)` with an
  explicit `s.atUS <= nowUS` guard so control/timer timestamps leading the last
  capture never underflow the 60 s window). The capacity is the most delivered over the last 60 s in a
  span queued at both ends: only then is the bottleneck busy. Queued means
  SRTT − min RTT ≥ 30 ms (requiring `videoNetworkQueueUS ≥ 30 ms` on `< 10 ms`
  `minRTT` LAN paths, and once `videoBacklogBytes == 0` and
  `queuedDatagramBytes == 0` requiring active tile-path delay or
  `videoNetworkQueueUS ≥ 60 ms` alongside non-full encoders with
  `videoRate.linkMeasurements > 0`; on `< 10 ms` LANs whose outbound buffers
  are empty and `videoNetworkQueueUS < 15 ms`, `effectiveVideoLinkCapacity`
  also withholds stale cached ceilings so `VideoRateController` and
  post-dissolve repaints can probe out of a transient Wi-Fi scan dip, as well as
  on empty-queue unmeasured WAN startups before `videoRate` records a link
  measurement) and the host limited (`hostLimited`: within the
  last second the tile governor deferred for the network — excluding
  CPU/encode-duty-bound, user-capped, or clean-path loss/clamp-recovery and
  `isPostDissolveSelfCapped` token-bucket self-pacing deferrals — a tick waited
  on a genuinely queued pacer, the video gate skipped on real transport backlog, video backed off
  on a standing network queue, or video waited in the transport; not
  self-imposed video pacing and not a tick waiting on two open batches,
  which is latency), with no break in the limited stretch
  since the span's start. A span with room reads the sender's own rate back,
  and a ceiling built on it would ratchet down by 0.9 a minute. The path's
  delay alone isn't enough: on Wi-Fi in power save an idle path reads as
  queued, and a span reaching back across a pause reads close to nothing
  (#144). The capacity handed to `VideoRateController` (and `ScaleRecovery`)
  is floored by the last ~10 s delivered throughput (matching the resolution
  rung), so a stale or momentary low queued sample never pins video below
  recent proven delivery. The video rate and the startup cap stay ≤ 0.9 ×
  capacity (clamped after each clean startup-ramp probe so `startupCap` never
  probes `1.25×` past `0.9 × capacity` or clears to `nil` while
  `0.9 × capacity < maxRateBytesPerSecond × 8`). With no queued span, or no
  reports (an older viewer), there's no ceiling.

**Resolution rung:** `onScalePressureConstrained` asks the app to halve the
capture (`ScalePressure`) after any of:
- 6 s of severe ACK delay, counting only seconds with a fresh ACK-delay
  sample; or
- 5 s of measured video drain under 0.75 bit/s per captured pixel and under
  4 Mbit/s. Only seconds with a fresh link measurement count: a window in
  which video stayed backlogged, so the link set the pace. The absolute cap
  keeps a 5K capture on ordinary home Wi-Fi at native resolution. Pinned video can carry a thin
  link's motion while the tile path stays quiet, so the ACK-delay rule
  alone can take tens of seconds (45 s on plane Wi-Fi).
- 5 s of the viewer-reported link capacity (`LinkEstimate`, queued spans
  in the last ~10 s) under the same two bars, counting only seconds with a
  reading, and never under what the link delivered in the last ~10 s (a
  stall queues data while almost nothing arrives, and alone reads as a
  thin link). The video rule needs a window in which video stayed
  backlogged, and a send gate that skips frames keeps it from backing up:
  in an airport lounge at ~0.3 Mbit/s neither older rule fired.
- The link-capacity rule counts no app-limited second (the capacity needs
  the host limited, above, and ignores cached thin-link readings while an
  uncongested `< 10 ms` `minRTT` LAN path has zero transport backlog and clean
  instantaneous queue delay, holding transient video measurements and resetting
  partial streaks once the `< 10 ms` LAN path stays pressure-free for `≥ 1.5 s`), and the video rule none by construction. No
  rule counts a paused second: while the viewer is paused (§4.10) the rung
  isn't evaluated, and a pause or a resume starts every rule over (#144).

**Back up the rung:** the app arms the halved capture's engine with the full
capture's pixel count (`armScaleRecovery`), and `onLinkRoomForFullResolution`
brings the full capture back in session (`ScaleRecovery`) once:
- in 30 seconds the path wasn't queued and the link's capacity (queued
  spans, last ~60 s) was unmeasured or at least twice the full capture's
  thin bar (6.8 Mbit/s for 2900×1572); a queued second, or a capacity short
  of that, starts the count over. A half-size, quiet screen never sends
  enough to prove room, so absent evidence the link is thin the full
  capture is tried, and the rules above bring it back down if it was; and
- the capture has been halved at least 60 s. The wait doubles, up to 16 min,
  each time the rung comes down again after a recovery, so a link near the
  line settles instead of flapping.

**The rung holds through a resize:** a geometry change while the capture is
halved (the viewer's window resized, a virtual display re-made) is captured
halved too, and the size the rung comes back to follows it. A full-size
capture would undo the rung while it stayed latched, so it could never come
down again (#165).

### 4.10 Session, geometry and windows

**Watchdogs:**
- Host: the handshake times out at 15 s; PONG silence > 10 s resets the session.
- Viewer: connect timeout 5 s; 10 s with no control bytes means the host is
  unresponsive.

**Redial:** only a `.lost` session redials, up to 20 times at 1 s intervals. The
count resets once a canvas is configured. A `.stopped` or `.hostKeyChanged`
session never redials (`SignInClient` also flags `hostKeyMismatch` on TLS
`errSSLBadCert` `-9808` when a host pin is set, even if TLS rejected the peer
certificate before leaf extraction). `ViewerSessionEnd.classify` suppresses the
unapproved-viewer verification-code hint on local 5 s connect timeouts when a
host pin is already known or once `SignInClient` has confirmed `.approved`.

**Geometry:**
- HELLO_OK may request a GeometryMode (§3.8), resolved eagerly before `start()`
  or lazily on the initial `HELLO` (`ViewerEngine.resolveRequestedGeometry`)
  from the TLS-observed host fingerprint when connecting to a remembered host on
  a new IP address. The host applies it, then re-offers HELLO with
  `geometryFinal` (`HostDisplayController.endSession` resets `geometrySettled`
  so warm-capture sessions always wait for the next Viewer's `HELLO_OK`
  geometry). If the geometry already matches, it re-offers on the same
  connection.
- In-session changes rebuild the host engine with seq continuity, and the
  viewer reconfigures with `tileSeq` reset. Its new canvas starts as what was
  on screen scaled to the new size (the canvas, with the video overlay where
  it showed), not black: the host re-sends every tile, which
  on a thin link takes seconds (auto-scale, §4.9). On `pixfmt = 2` (`RGB10A2`),
  the temporary resize seed uses nearest-neighbor 32-bit word scaling instead
  of 8-bit `vImageScale_ARGB8888`, and cross-depth switches (`8-bit ↔ 10-bit`)
  start clean. Nothing references those
  pixels (DELTA checks the base's hash, the tile cache resets, SCROLL needs
  acked tiles), so the canvas still converges exactly.
- The rebuilt engine keeps what the session already settled
  (`HostEngine.continueSession`): that it's open (§14), and the viewer's
  last QUALITY (§3.5). The viewer sends QUALITY on connect and when its
  scale or preferences change, not on a re-HELLO, so a rebuild that
  dropped it lost the floor and the motion preference for the rest of the
  session.
- It keeps what the session learned of the link too: SRTT and the PING
  readings, the tile governor (§4.9), the datagram pacer, and the link's
  delivery readings — including across the initial cold-start virtual-display
  or color-mode rebuild before `sessionOpen` turns true (`seedInitialHandshakeRTT`
  seeds SRTT and the governor from `min(helloRTT, transportRTT.minUS)` on the
  first `HELLO_OK` before breaking out to create or switch the display). The
  re-HELLO's round trip doesn't seed them, because WindowServer switches modes
  and the viewer rebuilds its canvas before it answers. Seeded from it (205 ms on a
  LAN at ~10 ms), SRTT took ~20 s to decay and the governor restarted at a
  rate set by it (2.0 → 0.2 MB/s), so a resize's repaint took ~10 s (#165).
- **Virtual display** (mode 4):
  - Uses the CGVirtualDisplay SPI: HiDPI 2×, up to 3840×2400 pt, mirrored
    `.forAppOnly`, so macOS undoes it when the Host exits. The descriptor sets
    D65 Display P3 chromaticities (`red (0.68, 0.32)`, `green (0.265, 0.69)`,
    `blue (0.15, 0.06)`, `white (0.3127, 0.329)`) so WindowServer and creative
    apps recognize the virtual display as wide-gamut Display P3.
  - The Host reads `highRefresh` before handling the geometry request, pre-warms
    pooled `GSCRegionEncoder` resources (`GSCRegionEncoder.prewarmSession`) in
    parallel with WindowServer bring-up, verifies both `pixelWidth` and
    `pixelHeight` in `VirtualDisplay.selectMode()` (returning immediately when
    `isInMode` already holds), and polls readiness with `16 → 32 → 64 → 100 ms`
    backoff woken immediately by `displayReconfigured`.
    Creation and in-place resize request a 120 Hz mode when negotiated.
    If macOS refuses the mode or it has not appeared halfway through
    the 3 s startup deadline (1.5 s), the Host tries 60 Hz at the same size.
  - Falls back to client resolution, which switches the physical display
    mode.
- **Display changes the Host didn't make** (someone at the Mac picks another
  resolution, rearranges displays or makes another display main): half a
  second after the reconfiguration settles, the Host checks the full-display
  capture against the display it shares, which is the one capture started
  on, not whichever is main now.
  - A moved display: input and cursor follow its new origin.
  - A new size at native: capture rebuilds at the new mode, in session.
  - A new shape under Scale: capture re-fits the viewer's last request.
  - Under client resolution, the viewer's mode is re-applied, as when macOS
    reverts it (at most 3 times a minute).
  - The Host's own switches rebuild capture as they make them, so they
    already match by then and the check does nothing.

**Single window:**
- WINDOW_LIST and WINDOW_SELECT rebuild the SCK filter around one window.
- WINDOW_CONTROL drives the window's chrome.
- If the shared window closes, the session ends without a redial.
- **Behind the lock screen:** `SCContentFilter(desktopIndependentWindow:)` can
  capture a window even while macOS's Lock Screen is up, so the Host gates
  single-window sharing whenever the session's screen is locked (tracked via
  `com.apple.screenIsLocked` / `com.apple.screenIsUnlocked` and
  `CGSessionCopyCurrentDictionary`):
  - `WireCaps.windowList` is omitted from `HELLO` while locked (so older
    Viewers fall back directly to the full-display Lock Screen instead of an
    empty picker), and `HOST_NOTICE` carries `HostNotice.screenLocked` (2;
    `sessionOffScreen` takes precedence over `screenLocked`).
  - While locked, `WINDOW_SELECT` (0 returns `[]` with no enumeration or
    thumbnails; non-zero is refused), `UI_TREE_REQUEST` (`refused`),
    `WINDOW_CONTROL` resize/fullscreen, and outbound clipboard sync are
    blocked.
  - Locking mid-session while sharing a single window clears the enumerated
    list and reverts capture in session to the full display (the Lock Screen).
  - A Mac Viewer connecting in single-window mode to a locked Host (or locked
    while picking or viewing a window) presents the full-display Lock Screen
    with a non-blocking top banner; on `HOST_NOTICE(none)` after unlock it
    immediately closes that temporary canvas, requests `WINDOW_SELECT(0)`,
    opens the window picker, and waits for the picked window's first frame
    before presenting it.

**Display choice:** a host with several displays lists them and shares the
one the viewer picks, in session, as a resize does (re-HELLO, no reconnect).
The messages are Duo Desktop's (§3.5, 0x60–0x62, caps bit 31), taken byte
for byte so its iPhone app works with this Host.
- The viewer asks with DISPLAY_SELECT 0. The host answers with DISPLAY_LIST
  (each display's place, size, scale and a small picture, the one shown
  marked) and sends it again when displays are added, removed or moved.
- DISPLAY_SELECT n shares display n: the viewer's pick while the host offers
  it, else the display chosen at the Mac or the main one, never "the first
  listed" (`DisplayChoice.displayToShare`). With a point, the host puts the
  pointer there, inside the new display (`DisplayChoice.pointerPlacement`);
  else in its middle.
- DISPLAY_SELECTED answers each pick once the new session runs (or refuses
  it at once: not offered, not now, or failed). The viewer sends one pick at
  a time; a newer one waiting replaces an older waiting one, and those still
  waiting when the connection ends are answered "connection lost"
  (`ViewerSession.selectDisplay`).
- The Host offers every display ScreenCaptureKit lists but its own virtual
  one, and refuses a pick ("not now") in single-window mode, with a virtual
  display (it mirrors every display into one, so there's nothing to pick) or
  under Client Resolution (it has switched the shared display's own mode).
  Scale fits the picked display into the viewer's request; a halved capture
  (auto-scale's rung) stays halved. The display already shown only moves the
  pointer.
- The Viewers show a picker (the Mac's title-bar Displays pull-down and View ▸
  Displays; the iPad's Displays menu in its controls) only where a pick takes
  effect: the host has the caps bit, it lists two or more displays, and the
  viewer asked for Scale or Native, not a virtual display, Client Resolution or
  one window (`DisplayPicker.isVisible`). The viewer asks for the list itself
  (DISPLAY_SELECT 0) once the session runs, or when a RESIZE first makes picks
  work, so a host isn't asked for pictures of displays it can't switch to. The
  checkmark is the display the host says it shares; a pick waiting for its
  answer says "Switching…".
- The list shows, and a pick shares, displays the person at the Mac didn't
  choose to share: not for a View Only key, nor an agent whose control is off
  (§14).
- The pick lasts while capture runs: a reconnect within the grace keeps it,
  and the next capture starts on the display chosen at the Mac, or the main
  one.
- **Overview snapshots:** a viewer can ask for a fresh still of every offered
  physical display with `DISPLAY_SNAPSHOT_REQUEST` (`0x65`, `maxSide` clamped
  to 64–960 px) without switching the live display or changing its resolution.
  The host answers with one `DISPLAY_SNAPSHOT` (`0x66`) per display — lossy
  WebP (`format = 1`, encoded with `rust/webp`), or 10-bit Display P3 PQ HDR
  AVIF (`format = 2`, `WindowThumbFormat.avif`, via macOS `ImageIO`
  `public.avif`) when the live session is in `.p3HDR10` and the target
  physical display supports HDR (falling back automatically to lossy WebP if
  AVIF encoding is unavailable or exceeds the control body cap; inline
  `DISPLAY_LIST` display thumbnails follow the same HDR AVIF rule). At most
  one round runs in flight at a time, and requests are refused while the
  screen is locked, in single-window mode, for a View Only key, or for an
  agent without control. Both the Mac and iPad Viewers present offered
  displays in a spatial Display Overview popover (`DisplayOverviewLayout`),
  requesting fresh snapshots on open and decoding each still strictly as its
  wire-claimed codec (`DisplaySnapshotImage`: WebP, AVIF, or JPEG,
  dimension-bounded).
- **Text focus (`TEXT_FOCUS`, `0x64`):** while a controlling viewer is watching a
  full display (not locked, on console, not paused, not single-window mode, not
  View Only, capture active), the host reports focused text-field and caret
  geometry in global points (`TextFocusWatch`). Strictly numbers and roles only
  — no element value, title, description, or selected text is ever read or sent.
  Focus queries target the frontmost application's `AXUIElement` directly (never
  mutating the process-global system-wide AX timeout), fail closed on AX subrole
  errors, suppress `AXSecureTextField` and active Secure Event Input before
  reading selection or caret bounds, clip field and caret independently to the
  active captured display bounds (suppressing completely when a caret lies on an
  unshared monitor of a straddling window), tag deliveries with a monotonic
  capture-scope generation (invalidating cached geometry before re-HELLO on
  display/mode/window changes and dropping stale AX replies), re-check
  eligibility right before delivery, and store state on `HostEngine`
  (`setTextFocus`) while keeping same-display rebuilds `.inactive` to avoid
  flicker. On iPadOS, `CanvasView` maps `WireTextFocus` through the shared
  display's global bounds (`TextFocusMapper`) to keep the active caret/field
  above the on-screen keyboard, and `TextFocusKeyboardPolicy` auto-shows the
  software keyboard only on touch-initiated text focus when no hardware
  keyboard is attached (`GCKeyboard.coalesced == nil`), never overriding manual
  keyboard toggles or dismissals.
- **Remote unlock (`UNLOCK_TYPE` `0x67`, `UNLOCK_STATE` `0x68`):** advertised
  after handshake (`UnlockState.available`, computed live when the engine starts)
  only to explicitly confirmed, controlling human viewers (`approvedAs == .viewer`,
  never agents — including agent keys reissuing a viewer cert — never legacy
  `.unknown` entries until confirmed in Approved Viewers, and never View Only).
  `HostEngine` drops `UNLOCK_TYPE` when `!unlockAvailable` and buffers terminal
  unlock outcomes across in-session re-HELLO. The Host's parsed password lives
  in a reference-counted, redacted `SecretBytes` buffer wiped in place with
  `memset_s` (and transcoded directly into a wiped UTF-16 buffer without
  `String`); `TLVDeframer` scrubs consumed `0x67` frames and wipes buffered
  bytes on malformed streams / engine teardown; `RustQUICConnection` scrubs its
  reusable control-stream read buffer after delivery; `ViewerEngine` encodes
  `0x67` via a wiped raw scratch buffer (`ControlFrames.unlockType`, avoiding
  intermediate `[UInt8]` arrays); `GLASSACT_QUIC_DEBUG` redacts `0x67` sizes on
  both immediate sends and pending flushes; and C0 controls / DEL (including
  `\r`/`\n`) are rejected up front. (Foundation `Data` handoff slices and the
  QUIC/TLS crate's own stream buffers live outside `SecretBytes`.) On
  `UNLOCK_TYPE`, the host reserves a single in-flight slot on `encodeQueue`,
  enforces exponential backoff (4 s → 60 s) and a 5-per-15-min cap (charging
  only attempts that actually typed, and resetting only on a WindowServer-confirmed
  unlock), cancels immediately on `com.apple.screenIsUnlocked` (holding
  `ScreenLockState.unlockPendingClear` across lagging `CGSSessionScreenIsLocked`
  polls until confirmed unlock or a fresh lock), and runs a fail-closed
  `UnlockTypingGate` with no blind fallback (requiring `onConsole && locked`,
  display awake, `IsSecureEventInputEnabled()`, `kCGSSessionSecureInputPID`
  present and verified via `proc_pidpath` as Apple's system `loginwindow`
  executable, and an on-screen window owned by that PID at or above
  `CGWindowLevelForKey(.screenSaverWindow)`). All `CGEvent`s are pre-built on a
  dedicated main-thread `CGEventSource(.privateState)` and posted to
  `.cghidEventTap` (the HID-level path manual Screen Sharing typing uses, since
  `loginwindow` ignores user-space `CGEventPostToPid`), re-verifying the full
  lock-screen signal immediately before every Unicode chunk pair and before
  Return. On the Mac and iPad Viewers, an interactive Lock Screen banner appears
  only when both `HostNotice.screenLocked` and `UnlockState.available` hold
  (`RemoteUnlockState`). Viewers never silently transmit credentials: the person
  either enters a one-shot password or opts in to storing it in the Data
  Protection Keychain (`HostUnlockCredentials`), keyed strictly by the host's
  normalized 64-hex SPKI fingerprint (never hostname/IP), device-bound
  (`kSecAttrAccessibleWhenUnlockedThisDeviceOnly`, never iCloud-synced), and
  gated by OS-enforced `.userPresence` (Touch ID / Face ID / device passcode).
  Opt-in saves commit only after verification (`.approved` on Sign-In, or
  `HostNotice.none` confirming unlock in session), never write plaintext to
  disk on unentitled builds, and are deleted when forgetting a host's key or
  uninstalling the Viewer.
- Duo Desktop's other messages remain reserved, never reused: `0x63`
  SCREEN_LOCK (Glass Act uses `0x1D` HOST_NOTICE), `0x70` and `0x71` (SSH key
  install).

**Pause:** a viewer whose window can't be seen (minimized, hidden, fully
covered) for 3 s sends PAUSE_HINT 1, and PAUSE_HINT 0 the moment it is
visible again.
- While paused the host ships no pixels at all (no tile records, video
  frames or keyframes): encode ticks return before collecting candidates,
  and their damage carries forward (`missedDirty`), so it re-qualifies on
  the first tick after resume. Control keeps flowing: PING/PONG, the
  viewer's re-ACKs, cursor and clipboard.
- An active video region is kept, not dissolved, and its quiet timer
  doesn't run, so resuming is a plain continuation with no settle repaint.
- The resolution rung (§4.9) isn't evaluated while paused, and a pause or a
  resume starts its rules over; recovery's count holds. Nothing sent means
  nothing measured: a streak held through minutes of pause completed
  three seconds after the resume and halved a LAN session's capture (#144).
- The Host app drops capture to 1 fps while paused and restores the negotiated
  ceiling on resume, including across a resize. The Viewer releases its
  App Nap exemption. High-refresh quality and empty-encode windows restart
  on resume.

---

## 5. Viewer engine (`ViewerEngine`)

**Canvas:** a contiguous 4 B/px buffer `w×h×4` (`BGRA8` for `pixfmt = 1`,
`'l10r'` `RGB10A2` for `pixfmt = 2`), plus `tileSeq: [UInt32]`, the active
`colorMode`, and a dirty-tile set. `hostOfferedColorCaps` and
`hostOfferedVideoCaps` retain the union of color and video capability bits seen
across pre-finalization (8-bit) and final (10-bit/HDR) `HELLO`s so launcher UI
(`SavedHost.hostSupports10Bit` / `hostSupportsHDR` / `hostSupportsGSC4`) knows
what the Host supports regardless of the current session's negotiated color mode.

**Applying datagrams** (on `applyQueue`):
1. Parse with checked reads (§3.3).
2. Pre-gate each record with `newer(frame_seq, tileSeq[t])`. CACHE records
   bypass this so a STORE always stores.
3. Fragments go to the reassembler (§3.3). Completed records are re-gated.
4. Decode RAW, LZ4, LZBITMAP, VP8L (lossless-only decoder), DELTA or CACHE
   straight into the canvas rect.
5. `commitTile` sets `tileSeq` and marks the tile dirty.

**Received ≠ applied:** any record that would have won LWW but couldn't be
applied is NACKed (DELTA_NACK), so the host repairs it rather than trusting
the bitmap ACK. That covers records that were:
- malformed or undecodable;
- rejected by reassembly;
- expired in reassembly (250 ms).

**Video** (always an overlay; the canvas never holds video, INV-8):
- In the Mac and iPad apps, VideoToolbox decodes the pinned region (or up to
  two disjoint spatial tandem regions when `WireCaps.videoMultiRegion` is
  negotiated: slot 0 top HEVC + slot 1 bottom AV1, each on its own per-session
  VT decode queue and stall watchdog) into IOSurface-backed, two-plane 4:2:0 —
  8-bit (`420v` / `420f`) for `pixfmt = 1` or 10-bit P010 (`x420` / `xf20`,
  10-bit samples in the high bits of `UInt16`) for `pixfmt = 2`;
  `VTRegionDecoder.startAV1` attaches explicit `CMVideoFormatDescription` color
  primaries, transfer function, YCbCr matrix, and `FullRangeVideo` extensions
  matching `colorMode` and the `av1C` sequence header. For 8-bit 4:4:4 `GSC4`,
  `GSCRegionDecoder` (`NativeVideoRegionDecoder`) decodes off-queue on a dedicated
  `.userInteractive` serial queue (`glassact.gsc.decode.<id>`) directly into a
  pre-warmed 3-buffer `IOSurface`-backed `kCVPixelFormatType_32BGRA`
  `CVPixelBufferPool` wrapped via persistent page-aligned
  `MTLDevice.newBufferWithBytesNoCopy:` external buffers (`allocate_own_bgra: false`,
  zero steady-state allocations and zero CPU copy, bounding one-time cold shader,
  DPB, and `IOSurface`-pool initialization by `defaultInitTimeout` = 15 s before
  enforcing the per-frame 500 ms silent-stall watchdog + non-blocking `abandon()`
  like `VTRegionDecoder`, and falling back cleanly to synchronous CPU `BGRA8`
  overlay if pool creation ever fails). Each native slot covers
  its declared pixel rect (covering the whole canvas together except any edge
  tiles trimmed for even dimensions, §4.6). The engine retains the latest
  image per slot separately from the canvas, including across STOP until
  repaint. The software decoder (`OwnAV1RegionDecoder`, decoding 8-bit via
  vImage to `BGRA8` and 10-bit via zero-alloc SIMD `I420_10Converter` to
  `'l10r'`, with `av1g_upscaler_scale_16` for reduced 10-bit frames),
  CPU-fallback `GSCRegionDecoder`,
  other region shapes, and headless engines use the CPU overlay buffer (`BGRA8`
  or `'l10r'`). A screenshot, resize seed, switch to CPU overlay or IOSurface
  fallback can materialize all active native slots into that buffer (`BGRA8 → BGRA8`
  row copy for `GSC4`, `vImage` for 8-bit `420` → `BGRA8`, scalar YCbCr → `'l10r'`/`BGRA8`
  for 10-bit `P010`).
- Claimed tiles set `overlayOn` and `overlaySeq`.
- A tile shows the overlay iff `overlayOn && newer(overlaySeq, tileSeq)`.
- STOP and REVEAL bitmaps clear `overlayOn` for tiles whose canvas copy is
  exact.
- **An undecodable frame asks for a sync frame.** A decoder rebuilt after a
  failure (a hardware session invalidated by sleep/wake or a media-engine
  reset, or corrupt data) drops every frame until a sync frame arrives, and
  the host sends those only on demand. So the first undecodable frame sends
  SYNC_REQUEST at once, and the viewer asks again at most every 500 ms
  while the region stays undecodable. The region recovers in place: no new
  START, and the session carries on.
- **Off-queue VideoToolbox isolation and silent-stall watchdog
  (`VTRegionDecoder`, `VideoRegionTable.checkStalls`):** every VideoToolbox
  decompression call (create, decode, invalidate) runs on a per-session serial
  queue (`glassact.vt.decode.<id>`) with a CoreMedia-owned `CMBlockBuffer`
  copy that survives abandonment. BGRA callers wait up to 2 s for startup
  or 500 ms for decode. Native submission returns immediately. A single
  outstanding frame has a 500 ms deadline including pending session
  creation. While it decodes, tile application, ACKs and control continue.
  Later video messages stay in the ordered deframer, bounded to two
  maximum-sized TLVs, so REVEAL and STOP follow the frame they describe.
  The completion returns to `applyQueue` and checks the session identity
  before applying claims against **current** tile sequences. Stall recovery,
  stream reset and resize invalidate old completions. A resize discards
  complete queued messages for the old canvas and preserves partial framing.
  If a device refuses native output, the rebuilt session uses BGRA.
  Each decoder tracks submissions and deliveries (`VTRegionDecoder.Stats`).
  A decode timeout, `kVTDecodeInfo_FrameDropped`, or `noErr` with no image marks a
  silent stall, abandons the wedged session asynchronously on its own queue,
  pre-warms a fresh session on a new queue while `SYNC_REQUEST` flies to the
  host, and increments `videoDecoderStalls` (`video_decoder_stalls`).
  `ViewerEngine.tick` also polls `VideoRegionTable.checkStalls` so a stalled
  decoder keeps pacing `SYNC_REQUEST` (every 500 ms) and escalates past the
  2 s deadline even if no further video frames arrive.
- **After a video stream reset** (§3.7) every live region takes only a sync
  frame: frames the Host sent before it heard of the loss go out on the new
  stream under the same generation, after the ones lost with the old stream,
  and may predict from them (HEVC's DPB, AV1's reference slots), which no
  decoder can tell. The rest are undecodable, which asks for a sync frame
  (counted additively in `ViewerStats.videoResyncDrops` / `video_resync_drops`
  alongside `videoDecodeFailures` so normal post-reset / post-stall resync
  skips remain distinguishable from genuine codec errors); a Host that saw the
  loss dissolves the region anyway.
- **Every genuine failure is logged with its reason** (`ViewerEngine.onVideoLog`,
  a `video_failure` line in the Viewer's log, at most ten a second): what the
  decoder said, the frame's size and codec header, and how far it was from its
  key frame. Frames skipped while resynchronizing aren't; a stream reset is
  (`video_stream_reset`). Only `GSC4` gives a reason so far.
- **Last resort:** a region still undecodable 2 s after its first failed
  frame fails the session, and the app reconnects. That leaves room for the
  first answer (a round trip plus a sync frame, which on a thin link can
  take most of a second) and for a re-ask or two if it fails too.

**Audio playout.** The apps opt in through `ViewerController`. A bare
`ViewerSession` defaults to silent. The apply queue passes at most eight
pending packets to the playback queue. `SystemAudioReceiver` accepts only
negotiated IDs. It compares generations modulo 2¹⁶, rejecting a backward
or half-range jump and any codec change within a generation. It validates
the next codec and payload before resetting the previous decoder. Pauses
and Host lock notices stop output and preserve the generation cutoff.
If the Mac unlocks or returns to the console during a geometry rebuild,
the Host clears the previous notice after the final HELLO_OK.

`SystemAudioPlayout` runs an adaptive 16-slot jitter buffer on a dedicated
playback queue (retaining a fixed-delay 8-slot mode for legacy unit tests and
A/B benchmarks). The selected codec bounds slot size and checks each packet
before it can change playout state. On a clean LAN, the opening playout target
starts at **8 ms** for 10 ms packets and **5 ms** for 5 ms packets (vs. the
legacy fixed 20 ms), expanding smoothly up to 60 ms / 50 ms on arrival-lateness
jitter (`peakJitterUS` above a sliding minimum-transit baseline), active FEC
recovery span (`fecLookaheadUS`), or shared A/V sync alignment
(`avSyncExtraDelayUS`). Excess depth sheds instantaneously without clicks on
quiet frames (`< -40 dBFS`), and during continuous loud audio `AudioTimeScaler`
applies click-free ±0.2 % (`±1` PCM frame per 10 ms, endpoint-preserving linear
micro-resampling) while `nudgeDeadline(byFrames:)` keeps the timer phase-locked
to Core Audio's DAC clock (also tracking long-term Host/Viewer crystal drift).
When piggybacked RED blocks arrive inside `0x42` (`hasRedundancy`),
`SystemAudioPlayout` stores them in a separate fixed 16-slot RED ring (zero
allocations, `INV-7`) keyed by extrapolated sequence and Host capture timestamp,
so any reordered primary packet arriving before its playout deadline always wins
at full quality. If a primary packet is missing at its playout deadline, Stereo
streams decode the RED CELT block directly through the primary `RustOpusDecoder`
for seamless MDCT overlap-add continuity, while 5.1/7.1 streams decode the
stereo-downmix RED through a pre-allocated phase-locked `RustOpusDecoder`,
advance the primary multistream decoder via PLC (preserving surround history and
LFE), and blend smoothly with a click-free ≤ 1 ms cosine edge window. When
legacy `0x43` parity packets arrive, zero-allocation `AudioFECRecoverer`
(16-slot media ring + 8-slot parity ring with timestamp extrapolation and
cascaded recovery) reconstructs lost media payloads before their playout
deadline. A 64-packet direct-arrival bitmap audits true pre-FEC network loss
40 ms behind `highestDirectSeq` (past packet reordering and immune to RED/XOR
recovery) so `AUDIO_FEEDBACK` (`0x21`, 2 Hz active + 100 ms fast loss trigger,
0 idle) accurately separates pre-FEC `lossPermille` from post-FEC
`unrecoveredPermille` without flapping or false escalations.

**Shared A/V sync (`AVSyncClock` + `ClockOffsetEstimator`):** both video region
frames (`VideoMessage.frame.captureUS`) and enhanced `0x42` audio datagrams
(`capture_ts_us`) carry timestamps from the Host's monotonic clock. Comparing
`L_a = audioPlayoutUS - audioCaptureUS` (including queued PCM, HAL output
latency, and 2.5 ms Opus lookahead) against `L_v = videoPresentedUS - videoCaptureUS`
cancels any cross-machine clock offset identically (`L_a - L_v = D_audio - D_video`).
Interactive video is **never** delayed (`INV-4`); only while video regions are
actively presenting (within 500 ms of the last presented frame) does
`AVSyncClock` gently add up to 50 ms of audio playout delay when audio leads
video past an 8 ms deadband, returning immediately to minimum LAN audio latency
during static desktop work. `ViewerEngine`'s telemetry `ClockOffsetEstimator`
uses sliding 30 s minimum buckets rather than an all-time minimum so multi-hour
sessions track crystal drift accurately.

The Opus decoders (`RustOpusDecoder` for 2.0 and `RustOpusMultistreamDecoder`
for 5.1/7.1 via `rust/opus`) accept one 10 ms or 5 ms frame per packet across
all RFC 6716 / RFC 7845 modes (SILK, Hybrid, and CELT;
[RFC 6716 §3.1 and §3.2.2](https://www.rfc-editor.org/rfc/rfc6716.html#section-3.1),
[RFC 7845 §5.1](https://www.rfc-editor.org/rfc/rfc7845.html#section-5.1)).
A missing packet invokes in-house Opus loss concealment per substream (SILK
pitch/LPC + CNG or CELT pitch/LPC + comfort-noise PLC). After three consecutive
losses (six at 5 ms), playback waits for fresh audio. `SystemAudioOutput` feeds
an `AVAudioSourceNode` in `AVAudioEngine` (`2ch`, `kAudioChannelLayoutTag_MPEG_5_1_A`,
or `kAudioChannelLayoutTag_MPEG_7_1_C`, letting Core Audio route natively to
multichannel/Spatial Audio hardware or downmix to stereo) from a wrap-capable
30 ms (`1,440`-frame) N-channel ring that absorbs 480-frame, 240-frame, and
±1-frame micro-scaled blocks seamlessly without restarting `AVAudioEngine`
(rebuilding only on channel count changes). Each render pulls the requested
frames and zero-fills any shortfall. Offline tests render through the mixer
without a physical output device. A one-shot timer drives decode deadlines;
after playout goes silent it keeps `AVAudioEngine` warm (rendering silent zero
buffers) for 5 s so short sounds and pauses avoid cold-starting the audio HAL,
then stops the output during sustained idle. Explicit pause, lock, rebuild or
teardown stops output immediately.

**ACK generation:** per-batch receive bitmaps, at the cadence in §3.5.

**Present** (`CanvasPresenter`, shared by the Mac and iPad canvas views)
- Both views request a 30–120 Hz display-link range, preferring 120.
  The OS schedules the actual callbacks. At connect time the Mac uses
  the destination screen's maximum rate and the iPad uses its window
  scene's screen. Unknown screens and headless viewers default to 60 Hz.
- Each display-link tick can start one draw. The apply queue drains dirty
  tiles into a persistent canvas texture (`bgra8Unorm` for `pixfmt = 1`,
  `bgr10a2Unorm` for `pixfmt = 2`) and a byte per tile selecting its
  source. Adjacent CPU tiles in a row share an upload. A tile showing
  native video skips the upload until a new record or REVEAL exposes it.
  A new grid or color mode primes every tile. Idle ticks issue no draw, except
  to retry a missing drawable or redraw at a new display size.
- `MetalCanvasRenderer` imports up to two native slots' planes
  through `CVMetalTextureCache` (single-plane `.bgra8Unorm` with `Parameters.slotRGBMask`
  direct sampling and no YCbCr matrix math for 8-bit 4:4:4 `GSC4`; biplanar
  `.r8Unorm`/`.rg8Unorm` for 8-bit 4:2:0;
  `.r16Unorm`/`.rg16Unorm` with P010 10-in-16 bit normalization for 10-bit
  P010) and retains every slot's wrappers and pixel buffers through GPU
  completion. Each slot carries its own pixel-rect origin/extent, range, chroma
  location, and YCbCr matrix uniforms (BT.709 by default, also BT.601 and
  BT.2020), so a tandem frame composites mixed video-range HEVC (slot 0) and
  full-range AV1 (slot 1) in a single full-screen pass with seam-clean
  cross-tile bilinear filtering. The mask uses the same `overlayShows` gate as
  the CPU blit (INV-8). Across tile and slot edges each sample selects its
  source before interpolation. In HDR (`p3HDR10`), the fragment shader decodes
  ST 2084 PQ into display-referred linear EDR (`1.0` = 203-nit canonical SDR
  white, `10000 / 203` scale) before any 4-tap downscale average, preserving
  highlights above `1.0` unclamped.
- A dedicated queue acquires the double-buffered (`maximumDrawableCount = 2`,
  preventing 2-VSync triple-buffer swapchain queueing) `CAMetalLayer` drawable and
  encodes a full-screen triangle using a pipeline state cached per drawable pixel format:
  - `sRGB8`: `.bgra8Unorm`, `CGColorSpace.sRGB`;
  - `p3_8`: `.bgra8Unorm`, `CGColorSpace.displayP3`;
  - `p3_10`: `.bgr10a2Unorm` on macOS (`.rgba16Float` on iPadOS, where
    `CAMetalLayer` rejects `.bgr10a2Unorm`), `CGColorSpace.displayP3`;
  - `p3HDR10`: `.rgba16Float`, `CGColorSpace.extendedLinearDisplayP3`,
    `wantsExtendedDynamicRangeContent = true`, and
    `CAEDRMetadata.hdr10(displayInfo: nil, contentInfo: nil, opticalOutputScale: 203)`.
  The draw queue verifies the current grid generation, registers
  `drawable.addPresentedHandler` to retire in-flight present slots (even when
  `presentedTime == 0`) and record actual vsync presentation timestamps
  for non-dropped drawables (`presentedTime > 0`, using a preallocated 8-slot
  `PresentTimestampRing` so overlapping presentations never copy-on-write
  renderer timestamp buffers, and with `ViewerController.onConfigured`,
  `ViewerEngine.onFirstPictureAvailable`, and an edge-triggered
  `ViewerEngine.onPresentNeeded` dirty wakeup — armed only while a display link is
  active and `!blitInFlight && drawablesPendingPresent == 0`, with `0` idle timers
  or allocations per `INV-7`/`INV-10` — committing mid-VSync frames ahead of the next
  display refresh without waiting for the next `CADisplayLink` tick), and schedules
  `command.present(drawable)` before `command.commit()` so Core Animation presents
  on the first eligible display refresh upon GPU completion. The single-flight gate prevents
  writes to the texture or mask while the GPU reads them, while
  `CanvasPresenter.pendingStepAfterBlit` (and immediate post-`reconfigure` drain on
  grid/color adoption) coalesces frames arriving during an in-flight blit and drains
  the latest picture immediately on completion. Neither main nor the engine waits for
  a drawable or GPU completion.
- The drawable matches the displayed pixel size up to 1:1. Downscaling
  averages four bilinear taps offset by ±¼ of the source footprint along
  each axis (`dfdx` and `dfdy`). Above 1:1 Core Animation magnifies the
  native-size drawable, nearest at integer zoom and linear otherwise.
- Standalone and manual presenters, unavailable Metal, and failed texture
  imports or draws use `SurfacePresenter`. Its two IOSurfaces form a flip
  pool (`'BGRA'` for 8-bit, `'l10r'` for 10-bit), tagged via
  `kIOSurfaceColorSpace` (`sRGB`, `displayP3`, or `displayP3_PQ`). The apply
  queue blits the union of the last two dirty drains (buffer age), choosing
  canvas or overlay per tile. Main flips `layer.contents`.
- **Screenshots (`ScreenFrame.image()`):** 8-bit frames export 8-bit `CGImage`
  tagged sRGB or Display P3; 10-bit frames unpack `'l10r'` into 16-bit RGBA
  (`displayP3` or `displayP3_PQ`) so full 10-bit wide-gamut and HDR precision
  survives PNG export (`ImageEncoding` preserves 16-bit depth and color space
  when resizing). `HostThumbnail` down-converts 16-bit images to 8-bit sRGB
  JPEG for launcher cards and checks 10-bit channels in `isBlank`.

**Cursor:** with the `cursor` cap, the pointer is a separate layer positioned
from CURSOR_POS and drawn from CURSOR_IMAGE. It never touches the canvas.

**System shortcuts (macOS Viewer, `SystemShortcuts` / `SystemShortcutTap`):**
while a session window has focus, `CanvasView.performKeyEquivalent` already
forwards app key equivalents (⌘C, ⌘Q, ⌘W…) before the Viewer's menu bar sees
them. When **View › Send System Shortcuts** (or **Settings › Keyboard**) is
turned on, the Viewer also runs a session-scoped active `CGEventTap` on its
own run-loop thread to swallow and forward the same OS-level shortcuts as
built-in Screen Sharing (`RFBEventHelperd`): F1–F16, ⌘H, ⌘Tab, ⌘Space, ⌘`,
⌘Esc, ⇧⌘Q, ⇧⌘3–6, ⌥⌘D / ⌃⌘D, ⌥⌘T, ⌥⌘\, and the Zoom shortcuts (⌥⌘=, ⌥⌘-, and
⌥⌘8 without ⌃), while leaving Mission Control arrows (⌃↑ / ⌃↓ / ⌃← / ⌃→),
hardware media/brightness/volume keys, ⌘F5 when local VoiceOver is on, and
⌥⌘= / ⌥⌘- / ⌥⌘8 when local Zoom is on to this Mac. The tap disables itself
whenever the session window loses focus or a local menu opens, resets in-flight
captured keys and reconciles modifiers on `tapDisabledByTimeout`, tracks
captured key-downs so orphan key-ups pass through, reconciles held chord
modifiers against the tap event's flags before sending a captured key-down,
and releases any stale chord modifier against live `CGEventSource.flagsState(.hidSystemState)`
on captured key-up (guarding AppKit `flagsChanged` against reverse async
reordering when the tap's queued key-up drained ahead of an older `flagsChanged`
press). `GlassActCanvasView` also reconciles stale modifiers on every
mouse/scroll/key/flags event, runs an armed-only held-modifier watchdog (`0`
idle timers / `INV-10`) to catch `flagsChanged` releases swallowed by
non-activating overlays, and calls `releaseHeldInput()` on focus loss, menu
tracking, sheets, fullscreen, miniaturize, occlusion, Space switches, and
resigning first responder. On the Host, `HostInputInjector` shares its private
`CGEventSource` across keyboard, mouse, and scroll `CGEvent`s with authoritative
`keysDown` modifier flags (populating lower-16-bit `IOLLEvent.h` `NX_DEVICE*`
left/right masks alongside high-bit `CGEventFlags`, defaulting unheld synthetic
chord flags to left-side `NX_DEVICEL*` masks, and preserving intrinsic
`NumericPad` / `SecondaryFn` / `Help` key flags and CoreGraphics non-modifier
event bits), reconciles `keysDown` chord modifiers against non-modifier key
`rawFlags`, and releases held input (non-modifiers before modifiers) on
disconnect, view-only transitions, and `pauseAgent()`.

---

## 6. Transport

```swift
protocol GlassActTransport: AnyObject {
  var maxDatagramSize: Int { get }
  func sendControl(_ data: Data)          // reliable, ordered
  func sendDatagrams(_ batch: …)          // unreliable, paced
  func sendVideo(_ data: Data)            // reliable, ordered video stream
  var videoBacklogBytes: Int { get }
  var videoInFlightBytes: Int { get }     // pending + unacked on wire
  var canAbortVideoStream: Bool { get }
  func abortVideoStream()                 // QUIC RESET_STREAM(1) + fresh 'V' stream
}
// Session-level contracts extending GlassActTransport for embedders (#42):
// - HostSessionTransport + HostSessionListener (sender side: HostShareServer)
//   (also supports pre-validated ControlMessage delivery via onValidatedControl / onControlMalformed)
// - ViewerSessionTransport (receiver side: ViewerSession / ViewerController / GlassActShareView)
// QUICTransport, XPCHostTransport/XPCHostListener (#35), and InProcTransport conform;
// embedders can map onto WebRTC, custom QUIC, or an SFU.
```

`HostSessionTransport.sendAudioDatagram` defaults to ordinary datagram
delivery for custom transports. The built-in path carries the original
monotonic enqueue time across XPC and bypasses the Swift tile pacer.
The Rust scheduler serves control first, audio second, then video and
tiles. A separate eight-packet audio queue (`AUDIO_QUEUE = 8`, sizing for 5 ms
packetization plus adaptive FEC bursts) drops its oldest entry on
overflow. Packets expire after 20 ms including IPC time. Audio respects
the congestion window and control reserve even on a probe. Revoking media
discards queued audio.

**`XPCHostListener` / `XPCHostTransport` + `HostNetworkService`** (macOS, #35):
splits the Host's network stack across a flat C `libxpc` boundary (`HostXPCWire` —
zero `NSSecureCoding`/`NSKeyedArchiver`). `HostNetworkService` owns `QUICServer`,
UDP sockets, TLS 1.3 / post-quantum key exchange, cached approved fingerprints,
and inbound `ControlDeframer` parsing; it holds no keychain access or private key,
instead calling `XPCHostListener`'s domain-separated RFC 8446 §4.4.3 server
`CertificateVerify` signing oracle (`HostHandshakeSigner`, accepting only 32-byte
transcript hashes) and forwarding only allowlisted, validated `ControlMessage`s
over `onValidatedControl`. Outbound tile datagrams pack one tick per XPC message
via single-copy `DispatchData` (`xpc_data_create_with_dispatch_data`) and
decode into shared-storage slices on the service side; hot-path backlog/RTT
stats are cached lock-free from event-driven, coalesced monotonic drained-byte
counters pushed from `QUICTransport.onStatsActivity` (zero polling timers,
zero IPC when idle, INV-10), and service crashes
(`XPC_ERROR_CONNECTION_INTERRUPTED`) fail the active session cleanly before
auto-restarting the listener with a bounded crash-loop guard (at most 5 restarts
per 10 s).

**`QUICTransport`** (`rust/quic`, linked via `GlassActQUICC` / `libglassact_rust.a`,
over POSIX UDP sockets, keeping asymmetric crypto — hybrid post-quantum
`X25519MLKEM768` (`0x11ec`) on macOS 26+ / iPadOS 26+, classical P-256 ECDH, and
P-256 ECDSA — on Apple CryptoKit + Security.framework so Secure Enclave and
keychain identities stay native).
Negotiation is additive (§12):
- **One connection (`glassact-2` ALPN, default between new peers):** a single QUIC v1
  connection on `port` (default 4433) carries everything:
  - The host opens the control stream (bidirectional, `Control` priority — bypasses
    the congestion-window reserve) and sends HELLO first.
  - The host opens the video stream lazily on `sendVideo` (bidirectional, `Normal`
    priority, preamble `0x56` `'V'`, bidirectional so older Apple `NWConnectionGroup`
    viewers with 0 uni-stream credit accept it too).
  - Tile records ride RFC 9221 `DATAGRAM` frames on the same connection, paced by
    the sender token bucket (§4.9, with instant token burst scaled to `5 ms` of
    `rate` within `[4.8 KB, 256 KiB]` via `QUICTransport.effectiveBurstBytes`) and
    gated by `DeliveryRate` congestion window
    room above the control reserve (`Connection::datagram_room` subtracts
    per-packet QUIC header/AEAD overhead across queued tile and audio datagrams,
    unsent stream bytes, and a 64 B control-frame cushion; `pumpDatagrams` checks
    `datagramRoom >= next.count + 32` and configures a `30 ms` `dg_max_wait_us`
    congestion-window hold so admitted fragments never self-drop in `flush()`
    when a concurrent stream write briefly consumes `cwnd`, while `revokeMedia()`
    discards any held `dg_out` datagrams immediately before the final control
    flush per INV-4).
  - `DeliveryRate`'s window is 2 × the measured bandwidth × the path's minimum
    round trip, and at least four packets. That can't hold the rate once the
    round trip stays past twice its minimum (Wi-Fi's usual round trip is several
    times its best): the window limits the rate, and the rate shrinks the next
    window. So once 16 more window-limited rounds average past twice what the
    window allows for than don't, it allows for the usual round trip instead, and
    goes back unless the rate rises by a quarter within four rounds. It tries only
    if the rate has fallen by a quarter or the window is at four packets, since a
    link that is simply full has rounds as long; each miss doubles the wait, to
    128 rounds, until the round trip grows by half again. A raised round trip
    follows the usual one down, and after 10 s without a round near it that the
    window didn't limit, two rounds at four packets drain the path to measure it.
  - Limits: 64 bidirectional streams (dynamically replenished via reliable
    `MAX_STREAMS_BIDI` frames as remotely-initiated streams close or reset,
    clearing finished receive slots via `gq_stream_ack_end`; `gq_video_abort_credits`
    caps host `abortVideoStream()` resets at 24 against non-replenishing legacy
    peers and lifts the cap once dynamic `MAX_STREAMS_BIDI` arrives), 64 MiB of
    connection data, 24 MiB per stream, `maxDatagramFrameSize = 1400` (`1,232 B`
    default outer UDP payload on direct IPv4/LAN/general IPv6; `1,200 B`
    `tunnelMaxPacket` on all Tailscale peers — IPv4 `100.64.0.0/10`, dual-stack
    `::ffff:100.64.0.0/10`, and IPv6 `fd7a:115c:a1e0::/48` — via
    `RustQUICConnection.maxPacketSize(for:)`, leaving 32 B of outer WireGuard
    headroom inside `utun` `mtu 1280` and negotiating `max_udp_payload_size = 1200`
    on both peers).
  - Automatic RFC 9001 §6 key updates rotate 1-RTT keys before AES-128-GCM's $2^{23}$
    packet confidentiality limit.
- **Legacy two-tunnel fallback (`glassact` ALPN, interop with older releases on
  `Network.framework`):** when either peer only offers `glassact`, the session runs
  on two tunnels — `port` for control + video streams, and `port + 1` for datagrams.
  The server pairs the two tunnels by the viewer's address, or, under mutual TLS, by
  the viewer key both present (#164).

**Classification:** a connection's ALPN is only known once its handshake completes,
so `QUICServer` runs the handshake on `port` (demuxing concurrent connections by
QUIC DCID) and classifies once established:
- `glassact-2` → a one-connection session (immediately ready once confirmed).
- `glassact` → a legacy two-tunnel session (waits for the `port + 1` datagram
  tunnel). Only a classified session may displace one that is still establishing,
  so a dial refused at TLS can't cancel a viewer mid-connect.
- `glassact-signin` → one sign-in exchange (§3.9), at most 4 at once. It is
  never handed to the session code. `SignInClient` continues to interoperate with it.
- anything else → closed.

All connections:
- run full mutual TLS with the same SPKI key IDs (§13);
- idle out after 30 s, with QUIC keepalives (PING) every 5 s and a 10 s
  establishment timeout.

**Tailscale discovery, multi-endpoint failover, and live 1-RTT LAN cutover:**
- **Authenticated endpoint exchange (`HOST_ENDPOINTS`, `0x25`):** once a session
  negotiates `WireCaps.hostEndpoints` (bit 25), `HostShareServer` enumerates
  active Tailscale `utun*` (`100.64.0.0/10`, `fd7a:115c:a1e0::/48`) and physical
  LAN (`en*`, `bridge0`, plus `.local`) addresses via `getifaddrs()` and pushes
  them over the authenticated control stream after `HELLO_OK` and on `NWPathMonitor`
  interface changes (`0` idle traffic when unchanged, `INV-10`), keeping Tailnet
  addresses off unauthenticated local mDNS TXT. `SavedHostStore` merges advertised
  endpoints into `SavedHost.knownAddresses` (preserving cross-path diversity across
  Tailscale, `.local`, and LAN IPv4 slots).
- **Silent 1-RTT Tailnet launcher presence (`TailnetPresenceMonitor`):** while the
  Mac or iPad launcher is visible (stopped during active sessions, `INV-10`), saved
  Hosts not currently discovered via local Bonjour are probed silently on their
  Tailscale endpoints (ordering IPv4 `100.64.0.0/10` / `*.ts.net` ahead of
  `fd7a:115c:a1e0::/48` so saved Hosts self-heal away from 1280-MTU IPv6 tunnels)
  via `SignInClient(.query, padToFullMTU: true)` over `RustQUICConnection`
  (1-RTT stream payload padded via `SignInClient.paddedRequestBytes(forMaxPacket:)`
  to `1,199 B` → `1,232 B` UDP on direct IPv4/LAN or `1,167 B` → `1,200 B` UDP on
  Tailscale `100.64.0.0/10` and `fd7a:115c:a1e0::/48`, verifying both the pinned Host SPKI fingerprint and full session
  UDP payload PMTU without triggering any Host prompt or App Sandbox temporary exception).
- **Replies come from the address the packet was sent to.** The Host listens on
  every address with one socket, and the Viewer's connected socket drops anything
  that comes from an address it didn't dial. Left to itself, the system answers from
  the address of its preferred route, so a Host on Ethernet and Wi-Fi in one subnet
  was silent on one of them. `UDPSocket.listen` therefore asks for each packet's
  local address (`IPV6_RECVPKTINFO`), a connection keeps it beside `peerAddress`
  (updated only by authenticated packets, so it follows a migrating Viewer), and
  `send` names it as the source: `IP_PKTINFO` for IPv4 peers, which ignore the IPv6
  option, and `IPV6_PKTINFO` for the rest. The interface is left to the system's
  routing. If the system refuses the source, the packet goes out as before.
- **`IP_BOUND_IF` / `IPV6_BOUND_IF` physical NIC pinning & preflight dial race
  (`HostDialPlan`):** direct-LAN probes and sockets bind to the matching physical
  NIC index so local LAN checks bypass `utun*` VPN / Tailscale subnet-router
  default routes. On multi-NIC devices (e.g. Ethernet `en0` + Wi-Fi `en1`),
  `UDPAddress.resolve` prefers `getaddrinfo` records matching the requested
  physical NIC, `UDPSocket.dial` reconciles `IP_BOUND_IF` / `IPV6_BOUND_IF`
  against the resolved L2 IPv4 subnet or scoped link-local IPv6 `sin6_scope_id`
  (preventing `IPV6_BOUND_IF != sin6_scope_id` `EHOSTUNREACH` failures on `.local`
  mDNS dials), and session sockets auto-unbind if an initial transmit hits a dead
  routed-VLAN interface (`EHOSTUNREACH` / `ENETUNREACH`). When connecting or
  reconnecting to a pinned multi-address Host, same-L2-subnet direct-LAN IPv4
  literals order ahead of `.local` mDNS names, each probe runs on its own serial
  `DispatchQueue` (`EndpointProber.liveCancellable`), secondary direct-LAN
  candidates stagger inside the `150 ms` LAN head-start ahead of Tailscale
  probes (with Tailscale IPv4 / `*.ts.net` ordered ahead of `fd7a:115c:a1e0::/48`
  and given a `50 ms` `tailscaleIPv6DelaySeconds` head-start, advancing immediately
  if an earlier probe fails), and all losing
  in-flight probes and timers cancel immediately via
  `SignInClient.sendCancellable` once a winner finishes. The first answer wins,
  with one exception, because the order and timing of the probes can favour the
  slower of a Host's LAN paths: its Wi-Fi address may come first in the list, or
  the wired probe may be lost while the Host restarts (QUIC resends it only after
  1 s). When the first answer is from a LAN address with a round trip over 2 ms,
  every other LAN literal that hasn't answered is therefore probed, once more or
  for the first time, for at most 60 ms, and the shortest round trip wins. Each
  race writes one `dial_race` line to the Viewer's log. Across
  `ReconnectPolicy` attempts, fallback dials (no probe answered) rotate across all known
  candidates, starting with the address that carried the session just lost, and
  `QUICServer.adoptSession` lets the *same* authenticated Viewer certificate
  supersede its own stale established session immediately so walk-out-the-door
  `LAN → Tailnet` reconnects complete in 1 RTT without waiting out the dead LAN
  path's 30 s idle timeout.
- **Automatic mid-session `Tailnet → LAN` cutover (`SessionPathMonitor` &
  `QUICTransport.migratePath`):** active only while a session runs over a Tailscale
  endpoint (`0` timers on direct LAN, `INV-10`). When a physical NIC or Bonjour
  discovery offers a candidate LAN address (probed at most once per local physical
  network signature), an `IP_BOUND_IF` + full-LAN-MTU (`1,232 B`) `SignInClient(.query, padToFullMTU: true)` probe
  verifies the pinned Host at lower RTT. On success, `QUICTransport.migratePath`
  rebinds the 1-RTT UDP socket in place, sends a full-session-MTU
  (`max_packet.min(peer_max_udp_payload)`, `1,232 B` on direct LAN) padded 1-RTT `PING`
  (`gq_send_mtu_ping`), keeps the retiring Tailnet socket draining in-flight
  packets for `1.5 s`, and rolls back after `600 ms` without dropping the session
  if no authenticated packet returns. On the Host, `QUICServer` updates
  `peerAddress` strictly after AEAD packet authentication (`gq_recv`) and resets
  RTT estimators (`gq_note_path_migration`) when the peer's IP changes.

(Previously the transport ran on Apple's `NWConnectionGroup` / two-tunnel
workaround — see `BENCHMARKS.md` "One QUIC tunnel spike on macOS 27" and
"`NetworkConnection<QUIC>` spike" — tracked by issue #10.)

Tile records over QUIC streams (one stream per batch) stall under 1–3 %
random loss, so tile records stay on datagrams (BENCHMARKS "PROTOTYPE: tile
records over QUIC streams").

**`InProcTransport`** (tests and bench) has the same interface and runs in
process. It adds deterministic, seeded fault injection: drop %, dup %,
reorder %, and a latency distribution. Every test that involves loss uses a
fixed seed.
- An optional **bottleneck** (rate plus buffer) models a thin link. Tile
  datagrams that don't fit its buffer drop. The host's control and video
  share the same queue without dropping: video waits for room in a send
  buffer, which the transport reports as `videoBacklogBytes`, and the
  queueing shows in a modeled `transportRTT`. The video stream's
  congestion window is the whole buffer, the worst case for standing queue
  (`InProcLink.Bottleneck`).
- Optional **Wi-Fi power save** on the viewer's downlink models a jittery
  path with no bottleneck: once nothing has reached the viewer for a while
  (50 ms by default), the next packet waits a random 10–120 ms (say) for
  its radio to wake, and what arrives meanwhile goes with it. An idle
  path's delay swings and a busy one stays fast; the modeled
  `transportRTT` sees the waits. It draws from its own seeded stream, so
  the other faults' sequences don't change (`FaultConfig.powerSaveWakeMinUS`).

---

## 7. Trace rig and metrics

**Recorder** (Host › Settings › Developer › Record trace, or Record 30 seconds):
- Writes `.scap` files to `~/Library/Application Support/Glass Act/traces/`.
- Writes frames raw while it records (`ScapRawWriter`, a `.scapraw` file) and compresses them when it
  stops (`ScapRaw.finish`): a 5K frame of video takes ~55 ms of LZ4, which on the capture queue would
  drop frames. A raw file left by a quit or crash is compressed at the next launch.
  `glassact-bench record` is the same from a terminal.
- Header (11 B): `{magic "SCAP", ver u8, w u16, h u16, pixfmt u8, tile u8}`.
- Then, per frame: `{ts_us u64, rect_cnt u16, rects[(x,y,w,h) u16×4], lz4_len u32,
  lz4(full tightly-packed frame)}`. `rect_cnt = 0` means no dirty info, so the
  replay does a full scan.

**`glassact-bench`** feeds a `.scap` into the host engine as if it came from SCK:
the same inputs give the same outputs.
- `replay --mode encode`: bytes/frame and stage timings, with instant ACKs.
  `--count-allocs` adds the heap allocations made inside each tick.
- `replay --mode loop`: host → InProc faults → viewer, over virtual time.
  `--link-mbit` and `--link-buffer-ms` put everything the host sends through
  one bottleneck (§6), and the summary adds bytes by kind, the queueing
  delay, and how long each still screen took to become exact.
  `--power-save lo-hi` adds Wi-Fi power save (§6), `--pause-at`/`--pause-s`
  pause the viewer for a stretch, and `--repeat n` plays the trace n times
  as one session; the summary gives the tile governor's rate and its cuts.
- `synth`: synthetic traces.
- `audio --seed 255` compares immediate and buffered Opus playout on
  `stereo-10s`, a synthetic stereo tone followed by silence. The virtual
  clock measures packet age at decode and excludes device and codec delay.
- `glassact-bench help` lists the rest.

**`glassact-trace`** inspects and diffs traces.

**Golden divergence test:**
1. Replay a trace under seeded faults. The standard mix is 5 % drop, 1 % dup,
   10 % reorder and 20–80 ms jitter.
2. Keep ticking on the final frame until nothing is open and nothing
   qualifies.
3. Assert that the viewer canvas is **byte-identical** to the final capture.
   Zero tolerance.

Video is excluded from goldens; it is lossy by design, and the lossless
handoff is what converges.

**Signposts** (`os_signpost`, keyed by `frame_seq`):
- host: capture, diff, encode, pack, tx;
- viewer: rx, parse, apply, present.

`SessionTelemetry` keeps counters for bytes, tiles, dropped batches and lost
datagrams.

---

## 8. Swift performance rules

These apply to the hot paths: diff, encode, parse, apply and blit.

1. **Zero heap allocation per frame.** Use preallocated arenas and
   capacity-reserved, reused worklists (`removeAll(keepingCapacity: true)`).
   The known exceptions are listed under INV-7.
2. **No ARC in tile loops.** Use `Unsafe*BufferPointer` slices, hoist object
   access out of loops, and avoid capturing closures in loop bodies.
3. **No `String`, `Data` appends or dictionaries in per-tile paths.** Use flat
   arrays indexed by `tile_idx`.
4. **Plain `-O` everywhere, never `-Ounchecked`.** It was measured to gain
   nothing while stripping the bounds checks that guard canvas writes
   (BENCHMARKS "`-Ounchecked` on GlassActCodec"). Wire parsing stays checked
   regardless (INV-6).
5. **`@inline(__always)` on tiny helpers:** varint, hash rounds, pixel
   addressing.
6. **SIMD** (`SIMD16<UInt8>` / `SIMD4<UInt32>`) where natural. Otherwise trust
   the auto-vectorizer and check `-emit-assembly`.
7. **Measure before optimizing.** Every perf claim needs a `glassact-bench`
   number on a named trace, recorded in BENCHMARKS.md.
8. **Swift 6 strict concurrency.** Engines are queue-confined `final class`es
   marked `@unchecked Sendable`, with the queue documented. Never add actors
   or `await` to the pixel path to satisfy the checker; confine instead.
   Parallelism inside a tick uses `concurrentPerform` over disjoint per-tile
   writes.

---

## 9. Repository layout

```
Package.swift              tools 6.4, macOS 14.4 (the Host's floor; the Viewer app's is 15.5)
                           (+ iPadOS 27: the GlassActViewer product), warnings as errors
Sources/
  GlassActWire/            bytes: varint, TLV, datagrams, control, video, serial (checked)
  GlassActCodec/           xxh64, RAW/LZ4/LZBITMAP/VP8L tile codecs, arenas
  GlassActCore/            HostEngine(+Acks/Encode/Keyframes/Scroll/Video), ViewerEngine,
                           TileLedger, governor/pacing/video rate, VT HEVC, HostVideoEncoderSuite,
                           ViewerVideoDecoders, presenter, .scap
  GlassActTransport/       transport protocol, HostSessionTransport/HostSessionListener,
                           ViewerSessionTransport, QUICTransport, HostHandshakeSigner,
                           HostXPCWire / HostNetworkService / XPCHostListener (#35),
                           InProcTransport (+ InProcHostListener),
                           identity, known hosts, authorized viewers, AppPaths, crash reports
  GlassActSession/         ViewerSession, ViewerController (an app's session: telemetry,
                           clipboard, log upload), CanvasPresenter (view-independent §5 present
                           coordinator + geometry/cursor/click helpers), GlassActCanvasView
                           (AppKit + UIKit + iPad keyboard proxy) and SwiftUI GlassActShareView
                           (embeddable receiver view with optional input forwarding),
                           SavedHosts (cross-interface deduplicated history, thumbnails, per-host
                           settings), SessionLog, AgentDriver, HeadlessAgent, agent socket, MCP
                           (socket/MCP/daemon are macOS only)
  GlassActShare/           sharing: HostShareServer (embeddable capability-driven Host server),
                           HostFramePipeline (§8.8 encodeQueue drain, static ticks, telemetry, .scap),
                           ScreenCapture (lifecycle, recovery), SCK backend, latest slot,
                           SystemAudioCapture, VirtualAudioDriver (HAL + installer),
                           VirtualAudioOutputStore (crash-safe speaker restore), AudioPCMRingBuffer,
                           ProcessTapAudioCapture (Core Audio Process Tap surround),
                           VirtualDisplay, CaptureScopeState, ConsoleSession, DisplayAwakeAssertion,
                           NearbyAdvertiser/HostSystemInfo, AgentAudit, ChangeHotspots,
                           HostInputInjector, HostClipboardBridge, HostCursorPosition/ImageTracker,
                           AgentAccess, UITreeBuilder, TextFocusWatch, HostRemoteUnlock,
                           HostImageEncoder, HostDisplayController, HostWindowController
  GlassActAudioDriverC/    the output-only Core Audio AudioServerPlugIn C API (`GlassActAudio.driver`);
                           implemented by rust/audio-driver (built into the .driver bundle by Xcode
                           via libglassact_audio_driver.a and linked by ShareTests via libglassact_rust.a)
  GlassActSync/ …SyncC/    Mutex and Atomic for the macOS 14.4 floor (Synchronization's are 15+)
  AV1Core/ AV1Encoder/     the AV1 code's C API and the kernels' shared headers; implemented by
                           rust/av1 (linked via rust/native → .build/rust/libglassact_rust.a)
  GlassActQUICC/           the QUIC v1 transport C API; implemented by rust/quic (same archive)
  GlassActWebPC/           the RFC 9649 WebP codec C API; implemented by rust/webp (same archive)
  GlassActOpusC/           the RFC 6716 / RFC 8251 Opus codec C API; implemented by rust/opus (same archive)
  GlassActGSCC/            the GPU-native `GSC4` video codec C API; implemented by rust/gpu-codec (same archive)
  GlassActAV1/             the Metal AV1 encoder and the hybrid (AV1HybridEncoder), kernels in Shaders/
  GlassActHybridVideo/     the hybrid as the Host's AV1 (HybridRegionEncoder), HostVideoEncoders
  GlassActAV1Decode/       Glass Act's AV1 decoder as a Viewer's (OwnAV1RegionDecoder),
                           ViewerVideoDecoders.glassAct
  GlassActGSCVideo/        `GSCRegionEncoder` + `GSCRateController` (macOS Host `GSC4` encoder)
  GlassActGSCDecode/       `GSCRegionDecoder` (macOS + iPadOS 27 `GSC4` Metal/CPU decoder)
  glassact/                CLI + MCP server + headless daemon
  glassact-bench/          replay, synth, goldens, codec experiments
  glassact-testhost/       a Host with a synthetic screen that draws the input it gets, for
                           developing viewers (the iPad Viewer in the Simulator)
  glassact-trace/          .scap inspection and diff
Tests/                     WireTests CodecTests CoreTests TransportTests SessionTests ShareTests
                           AV1CoreTests GlassActAV1Tests AV1DecodeTests HybridVideoTests GSCVideoTests
                           (+ GlassActTestSupport)
ThirdParty/libaom/         vendored, BSD-2, arm64 only (AV1 test and bench oracle only)
rust/av1/                  the AV1 CPU code (std only), a port of av1gpu (BSD-2)
rust/quic/                 Glass Act's own QUIC v1 + TLS 1.3 transport (std only, §6)
rust/webp/                 Glass Act's own RFC 9649 WebP codec (decoder + VP8L lossless + VP8 lossy intra; std only, NEON/SSE2)
rust/opus/                 Glass Act's own RFC 6716 / RFC 8251 Opus codec (CELT/SILK/Hybrid + multistream; std only, NEON/SSE2)
rust/gpu-codec/            Glass Act's GPU-native 8-bit 4:4:4 `YCoCg-R` `GSC4` screen codec (std-only Rust + MSL 3.1)
rust/audio-driver/         Glass Act's output-only Core Audio `AudioServerPlugIn` (`GlassActAudio.driver`, std only)
rust/native/               umbrella staticlib merging rust/av1 + rust/quic + rust/webp + rust/opus + rust/gpu-codec + rust/audio-driver into libglassact_rust.a
scripts/vendor-libaom      re-vendors libaom from a checkout
Apps/GlassActApps.xcodeproj
  Host/                    thin menu-bar shell over HostShareServer + XPCHostListener: approvals, sign-in, picker, setup; the menu holds status and
                           stopping a session, `Settings/` everything else (debug builds: `--settings-gallery <dir>` saves every pane)
  HostNetworkService/      sandboxed XPC service (`Contents/XPCServices/HostNetworkService.xpc`, #35): links only GlassActHostNetwork
  GlassActAudio-Info.plist universal output-only HAL driver (`Contents/Library/Audio/Plug-Ins/HAL/GlassActAudio.driver`, empty entitlements/profile)
  Viewer/                  thin window shell over ViewerController + GlassActCanvasView: connect, HUD notices, settings
  iPad/                    thin iPad Viewer (iPadOS 27) over ViewerController + GlassActShareView: connect, HUD controls, sheets
  Shared/                  both apps: About panel, MetricKit crash reporter (§13)
  Signing.xcconfig         (+ git-ignored Signing.local.xcconfig), release.sh
scripts/symbolicate-crash  a crash report's stacks → function names (§13)
Justfile                   test, test-fast, test-asan, test-exhaustive, build, bench, release, install-cli
docs/                      this file
BENCHMARKS.md              the measurement record (§12)
AGENTS.md, CONTRIBUTING.md working guide and contributor setup
```

The apps stay thin, with UI and wiring only. Logic lives in the package, so
`swift test` covers it.

Three library products: `GlassAct` (everything, for the Mac apps),
`GlassActViewer` (Wire, Codec, Core, Transport, Session, AV1Decode and GSCDecode:
what a viewer needs), and `GlassActHostNetwork` (Wire, Transport, Sync: the minimal
network-only slice for the Host's sandboxed XPC service, #35). `GlassActViewer`
also builds for iPadOS 27, for an iPad Viewer: Mac-only code there (sign-in's
password check, the XPC network service bridge, the agent socket and MCP server,
the Mac's computer name) sits behind `#if os(macOS)`, and CI builds the product
for iPadOS so nothing slips past it.

Both link the Rust library (GlassActHybridVideo and GlassActAV1Decode, through
AV1Core); GlassActCore and GlassActSession don't, so the CLI and the
agents build without it, and an app hands its session the decoders
(`ViewerSession.Options.videoDecoders`). Xcode never runs `just`: each app
target's first build phase runs `scripts/build-rust --xcode`, which builds
the library for the platform and architectures it's building (universal
for the Mac apps; iPadOS and its Simulator into `.build/rust/iphoneos` and
`iphonesimulator`, found by the iPad target's `LIBRARY_SEARCH_PATHS`, since
both are arm64), and for the Host copies the kernels' sources into its
Resources (`--shaders`; `AV1ShaderSource` reads them there).

---

## 10. History

Glass Act started from a v1 spec: tiles, last-writer-wins, ACKs and QUIC
(§1–§6), with later work reserved as phases P2–P8 (§11). BENCHMARKS.md
names its entries by those phases. Each has the numbers for its step, and
its decisions table lists what was tried and dropped. The phases:

| phase | what it became |
|---|---|
| v1 (M0–M4) | the package, wire and engines; invariant, property and fuzz tests; goldens under seeded faults; capture, QUIC, the two apps and the acceptance run (§10.1) |
| P2′ | DELTA records and NACKs (§4.8) |
| P3, P3′, P3″ | scroll, then window-scoped and horizontal scroll, then 2-D drag (§4.8) |
| P3b | the session tile cache (§4.8) |
| P6, P6b–P6e | HEVC video regions, the send governor and automatic send rate (§4.6, §4.9) |
| P7, P7b | lossless keyframes and the lossy first paint (§4.7) |
| P8 | pinned full-screen video, then the overlay and per-tile handoff (§4.6) |

Alongside those: the LZBITMAP and VP8L tile codecs, the cursor as metadata,
remote input and clipboard, mutual TLS with sign-in and approvals (§13),
geometry modes and the virtual display, single-window mode, and agents
(§14). P2 (palette), P4 (DCT) and P5 (Metal) were not built; §11 says why.

### 10.1 v1 acceptance

These are the v1 acceptance bars. Their status is in BENCHMARKS "§10.1 acceptance
status".

- All invariant, property and fuzz tests green. Goldens byte-exact at
  5 %/1 %/10 % across 3 seeds.
- `typing`: encode p95 ≤ 300 µs/batch; sustained ≤ 120 KB/s.
- `idle`: 0 datagrams after settle.
- `scroll` (4K): no capture starvation on loopback at 60 Hz.
- Loopback glass-to-glass p50 ≤ 35 ms at 60 Hz (measured: 34.6 ms).

---

## 11. Roadmap status

| v1 reservation | outcome |
|---|---|
| P2 palette + rANS + YCoCg-R | not built. LZBITMAP and VP8L took the text/UI role; cursor-as-metadata shipped |
| P3 COPY + scroll + cache | built as SCROLL (control TLV, not opcode 0x03) and CACHE (0x07) |
| P4 DCT + REFINE | REFINE measured and rejected (the diff was larger than full lossless); DCT superseded by video regions |
| P5 Metal surge path | not built; hardware HEVC covers surges |
| P6 video regions | built on its own stream (not opcode 0x08); pinned full-screen HEVC with the overlay is the only mode |
| P6 partial regions and codec ladder | not kept: hot-map partial-screen regions (with in-place resize) and the CPU-pressure codec demote/promote ladder; pinned full-screen video supersedes both (BENCHMARKS decisions table). AV1 returned on 2026-10-25 as a Viewer opt-in (vendored libaom), through the codec-keyed factory |

Open work is in GitHub issues (labels: `performance`, `security`, `research`,
`macos`, `agents`).

---

## 12. Working agreements

- **Different releases work together.** The wire only grows: a new
  message type, or new behaviour, fields and enum values behind a caps bit
  with the old path kept for peers without it. Existing encodings never
  change; `WireCompatTests` pins each message type's bytes as released
  builds send them. Bumping `WireVersion.current` drops every older release:
  a deliberate, very rare break that needs the owner's sign-off.
- **No new dependencies.** System frameworks only (plus the vendored arm64-only `libaom` for tests/bench and Sparkle in the apps; see `ThirdParty/THIRD_PARTY.md`).
- Every invariant keeps an `INV_*` test, and a failing one blocks merge.
- Perf-relevant changes include before/after `glassact-bench` output on a
  named trace. A regression over 10 % needs a written justification.
- When SDK API shapes differ from this document (especially
  Network.framework), match the SDK and record the delta in a `## Deviations`
  note at the top of the file.
- Keep BENCHMARKS.md current. It is the project's memory.

---

## 13. Security model

**Encryption:** always on, with no way to turn it off.
- QUIC is the only network transport, and QUIC requires TLS 1.3
  (`TLS_AES_128_GCM_SHA256`, with automatic RFC 9001 §6 1-RTT key updates before
  the $2^{23}$-packet confidentiality limit).
- **Post-quantum key exchange:** on macOS 26+ and iPadOS 26+, both client and
  host prefer hybrid **X25519MLKEM768** (IANA group `0x11ec`,
  `draft-ietf-tls-ecdhe-mlkem`, FIPS 203 ML-KEM-768 + X25519 via Apple
  CryptoKit) to protect recorded traffic against harvest-now, decrypt-later
  quantum adversaries. Clients send both an `X25519MLKEM768` key share and a
  `secp256r1` key share in `ClientHello`, so peers running older Glass Act
  releases or macOS 14.4–15.x automatically fall back to classical `secp256r1`
  in 1-RTT without a `HelloRetryRequest`.
- That covers the control and video streams and the pixel and audio datagrams.
  QUIC datagrams get the same packet protection as streams.
- Both tunnels (and one-connection `glassact-2`) run full mutual TLS.
- Certificates travel after the handshake is encrypted, so a passive observer
  can't tell which Viewer key is connecting.

What an observer still sees:
- **Addresses and ports.**
- **That it's Glass Act.** QUIC Initial packets are encrypted with keys anyone
  can derive, so the `glassact` ALPN is effectively readable.
- **Traffic size and timing.** Because idle sends zero bytes (INV-10), when the
  screen changes, roughly how much, and possibly typing rhythm are all visible.
  This is a known limit: padding or cover traffic would cost the idle
  guarantee.
- **The Bonjour advertisement.** It's unencrypted and names the Mac.

**Identities:**
- Every key is P-256, in a self-signed certificate named `glassact-host`,
  `glassact-viewer` or `glassact-agent`.
- **Key ID:** the SHA-256 of the key's SubjectPublicKeyInfo DER (the standard
  SPKI pin), in lowercase hex. It names the key, not the certificate, so a
  re-issued certificate keeps the device's identity.
- **Key strings:** for people, a key ID is shown and copied as Bech32 with the
  prefix `ga` ("ga1" then 58 characters). The checksum catches typos instead
  of naming another key. Everything that takes a key accepts either form.
- **Host and Viewer** keep their identity in the data protection keychain
  (`KeychainIdentity`), in the app's own keychain access group:
  - The private key is made in the **Secure Enclave** when the Mac has one
    (Apple silicon, or an Intel Mac with a T2), so it can't be exported or
    copied to another Mac. Elsewhere it's a software key in the keychain.
  - Items are `…AfterFirstUnlockThisDeviceOnly` and never synchronized:
    each Mac has its own identity, so one can be revoked alone.
  - The access group comes from the `keychain-access-groups` entitlement,
    which needs the team's provisioning profile. It admits every build the
    team signs, Debug and Release alike, with no keychain prompts.
  - A build without that entitlement (no signing team) falls back to the
    file identity below. Any other keychain failure is an error, not a
    fallback: a silent switch would change the Mac's identity.
- **The `glassact` CLI** (headless agents), and unsigned builds, keep a file
  identity: PKCS#12 in `~/Library/Application Support/Glass Act` (directory
  0700, file 0600, written atomically), imported memory-only. A bare
  executable can't carry a provisioning profile. The PKCS#12 passphrase is a
  fixed constant, so the file's permissions are its only protection.
  - A key file that can be read but not imported (another passphrase,
    corruption) is replaced with a fresh identity. Peers then see a new key:
    a host refuses it as changed, and an agent is approved again.
  - Once an app's identity is in the keychain, its old key file is deleted.

**Viewer → host:**
- The viewer pins the host's fingerprint if one was given.
- Otherwise it trusts on first use and records `host:port <key ID>` in
  `known_host_keys`, with SSH accept-new semantics.
- A changed key is a hard refusal. The viewer never redials into it.

**Host → viewer:**
- Mutual TLS on both tunnels. The host's verify block admits only
  key IDs in `approved_viewers`, so everyone else is refused during the
  handshake, before any app data.
- What happens to an unknown key is the Host's **New Viewers** setting
  (`NewViewerPolicy`):
  - **Sign in** (default): refused with no dialog. The viewer then signs in
    over §3.9 with the name and password of the account running the Host
    (its short or full name). A match approves the key it presented, with
    full control. The Host posts a quiet notification.
  - **Ask**: an approval prompt, Don't Allow (the default) or Allow, with
    the verification code. Denials last for the current run.
  - **Don't allow**: refused, silently.
  - **Agents** never sign in. Their keys get the prompt (with View Only),
    unless new viewers aren't allowed at all.
- **Password checks** (`LocalAccountVerifier`) use OpenDirectory. A wrong
  name is refused without asking OpenDirectory. A wrong password counts
  toward the account's macOS `failedLoginCount`, so `SignInThrottle` keeps
  far below any lockout policy:
  - per address: free, then 5 s, 30 s and 2 min between tries;
  - for everyone: 5 failures per 15 minutes, then sign-in waits;
  - checks run one at a time, and every wrong answer takes at least 1 s.
- **The password only goes to the key the viewer trusts**: the pinned or
  known one, or on a first connection the key the refused dial just
  presented. A mismatch stops the exchange before anything is sent. A
  first-ever connection is still trust on first use: an active attacker on
  that very first exchange could capture the password. The viewer shows the
  host's key prefix so it can be compared.
- Both sides show a **verification code** for the pair of keys: 80 bits of
  SHA-256 over a domain separator (`…-v2`) plus both key IDs, as 16 Crockford
  base32 characters. Matching codes rule out a man in the middle, which also
  covers the viewer's first-use trust.
- `approved_viewers` has one line per key:
  `<key ID> [view] [kind=] [as=] [label=] [device=] [name=] [addr=] [approved=] [seen=]`.
  A bare key ID means full control. `kind=` records the certificate CN the key
  last presented, while `as=` (`approvedAs`) pins what the host's user approved
  the key as (`agent` or `viewer`) and is never loosened by `noteSeen` or
  re-`add` without `remove`; an approved agent key stays subject to agent
  controls even if it reissues a viewer certificate for the same public key.
  Legacy entries written before `as=` keep a recorded `kind=agent` or non-empty
  `label=` pinned as `agent` (and legacy `.unknown` entries pin monotonically
  to `agent` on first `noteSeen(..., kind: .agent)` or `noteLabel`) and leave
  others `.unknown`. Writes are serialized with persistence in commit order so
  a metadata update (`noteSeen`, `noteDevice`) can never overtake a `remove` or
  `setViewOnly` on disk.
- **Transport-bound control delivery & policy (`HostControlDelivery`, `HostSessionPolicy`):**
  inbound control bytes, video-channel resets, `AgentAccess` admission, and
  async Host continuations/replies (window/display lists, snapshots, UI trees,
  clipboard, display switches, resize/virtual-display retries, delayed close)
  are bound to the originating `QUICTransport`. At `.ready`, the Host requires
  an existing `AuthorizedViewers.Entry` atomically (cancelling the transport
  through normal teardown if revoked or already locally disconnected), revokes
  outbound media immediately (`HostEngine.revokeMedia` + `QUICTransport.revokeMedia`)
  during the local-disconnect / closed-window close grace while the close notice
  drains, and re-checks permissions, lock/off-console state, and capture scope
  immediately before delivering async replies. In-session engine rebuilds carry
  the stream deframer and `contentPaused` state across `continueSession`.
- **Legacy two-tunnel pairing (`QUICServer.legacyPeerMatches`):** when client
  authentication is active, pairing a legacy datagram tunnel or handing it off
  to a superseding dial requires matching authenticated fingerprints (never bare
  source IP equality, which could cross-pair peers behind the same NAT).

**The Host splits networking into a sandboxed XPC service (#35):**
`Glass Act Host.app` stays unsandboxed because ScreenCaptureKit, CGVirtualDisplay,
`SACLockScreenImmediate`, and desktop-wide input injection cannot run inside the
App Sandbox — but every untrusted network byte terminates inside its embedded
`Contents/XPCServices/HostNetworkService.xpc` (`$(GLASSACT_BUNDLE_PREFIX).host.network`,
linking only `GlassActHostNetwork`: `GlassActWire`, `GlassActTransport`,
`GlassActSync`, and `libglassact_rust.a`, with zero AppKit, ScreenCaptureKit,
Metal, VideoToolbox, or Sparkle).
- **Minimal entitlements:** `com.apple.security.app-sandbox`,
  `com.apple.security.network.server`, and `com.apple.security.network.client`
  only — zero keychain access, zero user-file access, zero mach-lookup
  exceptions, and no separate provisioning profile.
- **Signing oracle (`HostHandshakeSigner`):** the privileged Host app keeps
  `SecIdentity` and the Secure Enclave private key; during TLS 1.3 handshakes
  the sandboxed service sends only the 32-byte SHA-256 transcript hash over flat
  C `libxpc` (`HostXPCWire`, zero `NSSecureCoding`), and the Host app prepends
  the fixed 98-byte RFC 8446 §4.4.3 server `CertificateVerify` prefix before
  signing. A compromised network service cannot sign certificates, client
  proofs, or arbitrary payloads.
- **In-sandbox wire parsing & defense in depth:** `HostNetworkService` runs
  `QUICServer`, TLS 1.3 + post-quantum key exchange, cached fingerprint
  filtering, `glassact-signin` framing, and `ControlDeframer` inside the
  sandbox, forwarding only an explicit 25-case Viewer→Host `ControlMessage`
  allowlist (re-validated on the app side) to `HostEngine.handleControlMessage`.
  Outbound tile datagram batches pack one tick per XPC message via single-copy
  `DispatchData`, backlog/RTT stats push event-driven on drain (zero timers and
  zero IPC when idle, INV-10), and service crashes tear down the active session
  cleanly before `XPCHostListener` auto-restarts the listener (capped at 5
  restarts per 10 s). Release builds always use the sandboxed service; Debug
  builds honor `GLASSACT_IN_PROCESS_NETWORK=1` for A/B profiling.

**The Viewer is sandboxed** (App Sandbox, outgoing network only). It's the
app that decodes untrusted data from any Host it connects to (tile codecs,
video, the wire), so a flaw in its own code stays inside its container.
VideoToolbox's video is the exception: HEVC, and AV1 where the Mac has AV1
hardware, decode in a system service outside the sandbox. Glass Act's own
AV1 decoder (a Viewer without that hardware, §4.6) runs in the Viewer's
process, inside the sandbox: Rust, safe by default, capped at the region's
size before it allocates, and fuzzed (INV-6). So the Viewer decodes only
what it offered: a VIDEO_START for a codec it didn't advertise in HELLO_OK
is dropped (AV1 stays off unless the person opted in), and window
thumbnails go only through the WebP or AVIF decoder they claim, at most
1024 px a side. Its data
(known hosts, logs, the agent socket) lives in its container; its key is in
the keychain. It uses no private API. Its session log is mirrored to the
unified log (subsystem `app.glassact.viewer`), since other apps can't read
its container. Optional system-shortcut forwarding (**View › Send System
Shortcuts**, off by default) runs its `CGEventTap` inside the sandbox and
requests Accessibility ("Device Control and Data Access" on macOS 27) only
when turned on or allowed from the one-time optional permissions walkthrough
(**Glass Act Viewer › Permissions…**).

**Clipboard** (CLIPBOARD, §3.5): each app polls its pasteboard and sends a
text change to the other side while a session runs. An item a password
manager marks as concealed, transient or generated (the nspasteboard.org
markers, `ClipboardSync`) stays on its own Mac in either direction.

**Updates** (Sparkle 2.10.0, `Apps/Shared/AppUpdater.swift`, `UpdateChannel`; RELEASING.md):
- Stable updates (**Pre-release Updates = Off**) read GitHub's
  `/releases/latest/download/` redirect:
  `https://github.com/brianmario/glassact/releases/latest/download/host-appcast.xml`
  or `viewer-appcast.xml` (`SUFeedURL`, from `Apps/Updates.xcconfig`). Using
  `/releases/latest/download/` (`cache-control: no-cache` straight to the latest
  immutable stable release's asset blob) avoids `raw.githubusercontent.com`'s
  Fastly CDN cache and updates instantaneously when a full release is published.
- Pre-release modes (**Until Next Full Release** / **Always**) switch via
  `AppUpdater.feedURLString(for:)` (`UpdateChannel.feedURLString(for:prereleaseFeedURL:)`)
  to `GlassActPrereleaseFeedURL` on the orphan `appcast` branch
  (`https://raw.githubusercontent.com/brianmario/glassact/appcast/{host,viewer}-appcast.xml`).
  The Release workflow writes each release's signed appcast with Sparkle's
  `generate_appcast` (`--channel prerelease` for `-rc` tags) and attaches it to
  the release; `.github/workflows/appcast.yml` (`scripts/merge-appcast`) merges
  the newest published stable release (default channel) and, when newer, the
  newest published pre-release (`prerelease` channel) onto the `appcast` branch
  whenever a release is published, edited, or deleted — compatible with GitHub
  Immutable Releases because published release assets are never modified. Drafts
  never enter the feed.
- **Pre-release updates (`UpdateChannel.Preference`):** a 3-way setting in
  the Host (**Settings › General**) and Viewer (**Settings › Updates**):
  - **Off** (`.regular`): default (stable) channel only. Even on an `-rc`
    build, waits for the next full release instead of offering further RCs.
  - **Until Next Full Release** (`.prereleaseOnce`): subscribes to `prerelease`
    so `rc1` updates to `rc2`, and `bestValidUpdate(in:for:)` prefers the
    newest eligible stable release as soon as one ships — even if a newer RC
    for a later cycle is already in the feed. Once a newer full release
    launches, the setting returns to **Off** automatically. When no choice has
    been stored yet, launching an `-rc` build defaults to this mode (and
    launching a full release defaults to **Off**).
  - **Always** (`.prerelease`): subscribes to `prerelease` across release
    cycles.
- An update installs only if it carries an EdDSA signature from the release
  key (the public half is `SUPublicEDKey`; the private half is the
  `SPARKLE_ED_PRIVATE_KEY` secret) **and** its code signature matches the
  running app's team. A build without a public key never checks: a fork, or
  any build before the key exists.
- Sparkle asks once whether to check automatically. **Check for Updates…**
  (both apps' menus) works either way. Silent background download/staging
  (`SUAllowsAutomaticUpdates = false`) is disabled so Sparkle never stages an
  older archive behind the scenes that later hijacks manual **Check for
  Updates…** (Sparkle #2469); automatic checks still prompt when an update is
  available, and launching into a newly installed build runs one immediate
  background check so a newer release already live is never missed.
- Install and Relaunch goes ahead even with a viewer connected; Sparkle only
  relaunches when someone chose it, and often the viewer chose it. The session
  drops for the restart and the Viewer's redial (`ReconnectPolicy`) brings it
  back. Holding the relaunch until the viewer left made the button look dead
  from the Viewer.
- The sandboxed Viewer installs through Sparkle's Installer XPC service
  (`SUEnableInstallerLauncherService`, with mach-lookup exceptions for
  `<bundle ID>-spks` and `-spki`).
- Host and Viewer of different releases work together (§12); only a wire
  version break (very rare) separates them. A Viewer that reaches a Host on
  another wire version stops redialing, says which side is behind, and,
  when the Host is newer, offers Check for Updates… (`onIncompatibleHost`).
  The `glassact` CLI says the same and stops.
- `GLASSACT_UPDATE_FEED` overrides the feed in Debug builds, for testing an
  update from a local server; the update still has to be signed with the
  release key. A release ignores it: any process of the user's could set
  it and fill the update dialog with its own notes and links.

**No telemetry; crash reports stay on the Mac** (`CrashReportStore`,
`Apps/Shared/CrashReporter.swift`). Neither app sends anything anywhere on
its own: no analytics, no crash upload. The one thing either fetches by
itself is its update feed (below), and only once the person has agreed to
automatic checks.
- Both apps take MetricKit's diagnostics, which arrive on the launch after
  an app crashed or hung: from `MetricManager` on macOS 27 and later, from
  `MXMetricManager` before that. A macOS 27 report is turned into the JSON
  `MXDiagnosticPayload` writes (`MetricKitReports`), so the rest is one path
  and one file format. Each payload is
  saved as JSON in the app's `CrashReports` folder, next to its
  logs: `~/Library/Logs/Glass Act/CrashReports` for the Host, the same path
  in the Viewer's container. Files are named
  `<host|viewer>-<kind>-<UTC time>-<hash>.json`; the newest 20 are kept.
  Each also gets one summary line in the app's log (the Host's status log,
  the Viewer's session log).
- A crash or hang the person hasn't answered brings up a small, non-modal
  notice: "Glass Act Host quit unexpectedly last time" (or "…was
  unresponsive"). The Host shows it in a small window of its own, and offers
  it at the top of its menu until answered; the Viewer shows it at the top
  of its connect window. **Dismiss** forgets it. **Report…** opens a new
  GitHub issue in the person's browser, prefilled from the payload alone
  (app version and build, macOS version, the exception, signal or hang
  duration, and the top frames as binary + offset, cut to keep the link
  under 6000 characters), with the report's path (home folder shown as `~`)
  and the file shown in Finder to attach. Nothing is submitted until the
  person submits it. Answered reports are remembered (`.seen`, by hash), so
  a payload MetricKit hands over again isn't shown again.
- The Objective-C exception *message* (`composedMessage`) is left out of the
  issue, since it can carry whatever the app had in hand; it stays in the
  file, which the person can read before attaching.
- **Help › Send Logs to Host** (Viewer) sends this launch's log, earlier
  logs from the last 24 h whose sessions were all with this host (another
  host's address, key and details stay off it, `SessionLogUploadSelector`), and
  the crash reports, over the session (§3.5 VIEWER_LOG). They land in the Host's
  `from-viewer` folder, on a Mac the same person chose to connect to.
- That folder is bounded, since any approved viewer can send to it
  (`ViewerLogInbox`): the newest 100 files and 128 MB are kept, one upload
  is open at a time (starting another closes it), a failed write drops the
  file, and a session's end closes what it left open.
- **Unified Host-assembled diagnostics bundles** (`DiagnosticsBundleStore`,
  `ZipArchive`, `HostStatusLog`, `WireCaps.diagnosticsBundle`): **Settings ›
  Developer › Save diagnostics bundle** on the Host, **Help › Save Diagnostics Bundle on
  Host** on the Mac Viewer, and **Connection › Save Diagnostics on Mac** (or
  **Session › Save Diagnostics on Mac**) on the iPad Viewer assemble a single
  standard `.zip` archive in `~/Library/Logs/Glass Act/Diagnostics/` combining
  both sides of a session (`manifest.json`, `host-snapshot.json`,
  `host-events.log`, recent `host-*.log` files, Host MetricKit reports, the
  64 KB `agent-audit.log` tail, and the connected Viewer's
  `viewer-snapshot.json`, single-host 24 h `viewer-*.log` files, and Viewer
  MetricKit reports). Triggered from the Host while a `diagnosticsBundle`
  Viewer is live, the Host sends `DIAGNOSTICS_COLLECT` (`0x22`) with a one-shot
  chunk-refreshed inactivity timeout (falling back to a Host-side bundle if
  offline, timed out, or connected to an older Viewer); triggered from a Viewer,
  the Viewer uploads its snapshot and logs via `VIEWER_LOG` (`0x14`), sends
  `DIAGNOSTICS_BUNDLE` (`0x23`), and receives the saved archive name via
  `DIAGNOSTICS_RESULT` (`0x24`, falling back to `VIEWER_LOG`-only against older
  Hosts). Bundles contain strictly zero screen pixels, clipboard text,
  passwords, or keycodes (`heldKeyCount` records count only), keep at most the
  newest 20 `.zip` files and 128 MB on disk (`0600`), and are removed by
  **Uninstall Glass Act…** (`Uninstaller`).
- `scripts/symbolicate-crash` turns a report's stacks into function names
  with a release's dSYMs.

**Uninstall (#36):**
- macOS runs no hook when an app is dragged to the Trash, so both apps offer
  **Uninstall Glass Act…** (`Apps/Shared/UninstallView.swift`), backed by
  `Uninstaller` (`GlassActTransport`), and the CLI offers `glassact uninstall`
  (`--dry-run`, `--json`).
- Host and CLI share `~/Library/Application Support/Glass Act`, so each removes
  only its own files (and deletes parent directories only when empty). Both apps
  delete their data-protection keychain identity (`KeychainIdentity.delete`) and
  preferences; Host also unregisters `SMAppService.mainApp` and moves itself to
  the Trash (`NSWorkspace.recycle`, with Finder reveal fallback); the sandboxed
  Viewer clears its container data/logs/socket and reveals itself in Finder.
- Because apps can't reliably self-revoke TCC grants, the confirmation window
  explains which System Settings › Privacy & Security panes remain and opens the
  relevant pane on request.

**Known limits:**
- Any process running as the same user can read the CLI's key file (and an
  unsigned build's), and can use the agent sockets. The Host's and Viewer's
  keys can't be read; code signed by another team can't use them either.
- Agent status is self-declared, by certificate name or the input flag, so a
  modified client can avoid agent policy.
- Prompts are bounded, not prevented: any new key can ask under "Ask", and
  an agent's key under "Sign in" too. One is on screen at a time, and after
  a Don't Allow none goes up for 10 s, doubling with each further denial up
  to 10 min (an Allow resets it; `ApprovalPromptGate`). A key turned away
  meanwhile is refused as usual and asks again on its next retry.
- First contact is only as safe as the person comparing codes.
- The privileged Host app is unsandboxed (its network stack runs in the
  sandboxed `HostNetworkService.xpc` service above) and uses two private APIs:
  CGVirtualDisplay, and login.framework's `SACLockScreenImmediate` to lock the
  screen (below), plus system-wide event injection and window control across
  the desktop.
- **When a viewer leaves**, the Host puts the Mac back the way it was:
  - The display comes back first: its own mode, the virtual display gone,
    or the shared window back in place. That happens at once when the
    viewer left on purpose, or after 5 s when the connection dropped, in
    case it comes back. On purpose means its VIEWER_BYE said its user
    disconnected or quit; a goodbye from the viewer's watchdog or a failed
    session is a drop, although that stream closes cleanly too. With no
    goodbye (an older Viewer, or one lost on the way) a cleanly closed
    control stream counts as on purpose. The Host logs the reason
    ("viewer leaving — the user disconnected").
  - If discrete surround audio was active on `GlassActAudio.driver`, the
    Host tears down the Core Audio Process Tap, restores the persisted
    previous physical output device from `saved-audio-output.json` (unless
    the user already switched to another physical device), and hides
    `GlassActAudio.driver` immediately on disconnect or Host quit — and
    repeats this restoration at Host launch if a prior process crashed.
  - **Lock Screen When Viewer Leaves** then puts back a lock that was there:
    it locks only if the screen was locked when that run of sessions began
    (a reconnect within the grace keeps the first answer), so a Mac someone
    left unlocked stays unlocked. It locks 1 s after a leave on purpose, once the
    restore has settled (macOS refuses mode changes at the lock screen), or
    30 s after a dropped connection.
  - **A Host that restarts mid-session still owes that lock.** While a lock is
    owed, `lock-owed.json` (`LockDebtStore`) says so: written when the viewer
    arrives, refreshed every 30 s and on quit, so an update, a quit or a
    crash keeps it. The new Host takes the restart for a dropped connection:
    a viewer that reconnects within 30 s keeps the first answer, and otherwise
    it locks. The record counts for 5 min after the Host last ran, in the same
    login session of the same boot. It goes once the screen locks with
    no viewer connected (by the Host or by anyone) or is locked as the
    viewer leaves, when the setting is
    turned off, or when someone ends the session at the Host (a session that
    ends because capture failed still locks). An agent's
    session never owes a lock, but if one connects while a person's is owed,
    the screen locks when the agent leaves. A Host that quits and isn't opened again leaves the
    screen as it is.
  - It locks with login.framework's private `SACLockScreenImmediate`, what
    the Apple menu's Lock Screen calls, so no shortcut setting or keyboard
    layout changes it. ⌃⌘Q posted as keystrokes is the fallback, where the
    call is missing or hasn't locked within a second: alone it was fragile (a
    remapped shortcut, a remapper, the key's position on another layout) and
    didn't lock a macOS 14.8 Host (#166). The lock is confirmed from the
    `screenIsLocked` notification or the session's state within 3 s; if it
    doesn't lock, the Host reports it.
- Bonjour advertises the computer name.

---

## 14. Agents

`GlassActSession` exposes a session to programs. A session is either:
- a **headless** agent connection (`HeadlessAgent`, run by `glassact daemon`),
  or
- the Viewer's own live session (`viewer.sock`, opt-in in Viewer › Settings).
  The Viewer is sandboxed, so the socket sits at the top of its container,
  `~/Library/Containers/<viewer bundle ID>/Data/viewer.sock`: the
  container's Application Support path is past a Unix socket path's
  104-byte limit. Other processes reach it by that path without a privacy
  prompt; the CLI finds it from `app.glassact.viewer`, or
  `GLASSACT_VIEWER_BUNDLE_ID`.

**`AgentDriver`:**
- Uses a computer-use vocabulary: screenshot, zoom, click, drag, scroll, key,
  type, waits, UI tree, windows, clipboard.
- Agent coordinates use a space whose longest edge is ≤ 1568 px. With
  `--size`, a virtual display makes agent coordinates equal host points.
- Reads and actions return the picture's `version` (an action's from before its
  input). `wait_for_change` with that as `since` returns at once if a tile changed
  after it, so a change that lands before the wait isn't missed. Viewer-side only:
  no wire change.
- A screenshot waits for the screen to settle, tolerating 0.5 % of tiles still
  changing.
- Every operation but `status` marks the agent active, watching included
  (screenshots, the clipboard, the window list): the Viewer shows Agent
  active and the host hears AGENT_STATE, as for input.

**Socket protocol** (`AgentSocket`):
- Newline-delimited JSON, `{id, op, args}` → `{id, ok, result|error}`.
- Sockets live in `…/Glass Act/agent/`: directory 0700, sockets 0600, with a
  `getpeereid` uid check.
- A request buffer over 8 MB drops the client.
- Numbers must be finite and within ±1,000,000 (coordinates, regions,
  durations); a drag has at most 1000 points (`maxDragPoints`), its own
  steps included. Anything else is an error, not a trap.
- A UI tree answer is kept only for a request still waiting for it, so a
  host can't plant the answer to the next one or fill the viewer's memory.

**Front ends:** the `glassact` CLI, and an MCP server (`glassact mcp`,
hand-rolled JSON-RPC 2.0 over stdio) whose tools mirror computer use.

**Host policy** (`AgentAccess`):
- A connection is an agent if its certificate name is `glassact-agent`, or if
  its input carries the agent flag.
- View Only blocks input, the clipboard (both ways), window control (including
  expanding a single-window session back to full display via `WindowAction.endSession`),
  the window/display lists, and switching this Mac's display (Client Resolution or a
  virtual display; it gets native instead, or a scaled capture). A View Only human
  viewer may read the UI tree of the shared surface; a View Only agent is still
  subject to agent restrictions below.
- An agent whose control is off, paused or out of time is held the same way,
  and may not read the UI tree either (`refused`). That covers a person's
  viewer while its agent drives (AGENT_STATE active). Toggling `AGENT_STATE`
  never clears a host-imposed pause or resets accumulated active time within a
  session — only resuming at the Host (its menu or Settings › Sharing) does.
- **Nothing before the handshake:** the session's policy is loaded before
  the Host's HELLO goes out, and the engine acts on input, clipboard, text,
  window, UI tree, AGENT_STATE, RESIZE, DISPLAY_SELECT, DISPLAY_SNAPSHOT_REQUEST,
  and VIEWER_LOG messages only once HELLO_OK has answered it
  (`HostEngine.sessionOpen`; only releases pass before the handshake, while
  VIEWER_INFO arrives right after a geometry HELLO_OK and requires an active
  transport-bound policy). With no
  session loaded, or for any transport other than the bound session,
  `AgentAccess` admits nothing.
- **Lock-screen & UI-tree boundaries:** agents cannot inject non-release input,
  `TEXT_INPUT`, or display-pick pointer placement while the screen is locked or
  off console. `UI_TREE_REQUEST` is refused while locked, off console, or when
  capture is inactive/revoked, scoped strictly to the pinned shared `AXUIElement`
  in single-window mode or to on-screen windows intersecting the active captured
  display (including unmirrored virtual displays) with unambiguous size/title
  matching in full-display mode (`UITreeAccessScope`), re-checked for permissions
  and scope immediately before sending, and omits `kAXValueAttribute` before
  querying it on `AXSecureTextField`, focused live secure-input elements, or any
  AX metadata error.
- One UI tree read runs at a time; a request while one runs is dropped.
- "Allow agents to control this Mac" (Settings › Agents) is a global switch.
- Time limit: none, 15 min, 1 h (the default) or 4 h. When it runs out, agent
  input pauses until the user resumes it.
- **The human wins:** agent input is refused for 2 s after local HID input.
  Releasing a key or button the session holds always passes, so nothing
  sticks; a release of something it doesn't hold is input like any other
  (it would end the person's own drag). When a session ends, the Host lets
  go of every key and button it left held: a dropped connection never sends
  the ups.
- An audit log (`agent-audit.log`, 0600, rotated at 4 MB) records every action.
  Typed text is counted, not recorded, and so are key presses: only a
  shortcut (⌘, ⌃ or ⌥ held) is logged by key code. The agent's label has
  its control characters removed, so it can't forge a line.
- A headless agent leaving doesn't trigger the lock-on-leave.

A private display for agents is deferred (issue #7).
