# Working on Glass Act

Glass Act is macOS screen sharing built as state sync. The Viewer holds a
replica canvas of 64×64 last-writer-wins tiles. Static content travels as
lossless tile records over QUIC datagrams, and motion travels as HEVC in an
overlay. Loss is repaired by re-encoding current content, never by
retransmission.

## Where things are

- **[docs/DESIGN.md](docs/DESIGN.md)** is how it works: invariants, wire format,
  engines, transport, security and agents. Code comments cite it by section
  (`§3.5`, `§8.8`), so keep its numbering stable and update it in the same
  change as the code.
- **[BENCHMARKS.md](BENCHMARKS.md)** is the project's memory: every perf or
  loss-behaviour change, with before/after numbers, plus the experiments
  that were measured and rejected. Check it before re-trying an idea.
- **[CONTRIBUTING.md](CONTRIBUTING.md)** is setup for a new contributor:
  requirements, building, signing, permissions, tests and filing issues.
- **[RELEASING.md](RELEASING.md)** is versions, tagging a release, and the
  release workflow's one-time setup.
- **GitHub issues** hold the open work.
- **[rust/av1](rust/av1)** is the AV1 encoder's CPU code in Rust (the bitstream
  writer, post-filters, the hybrid encoder's closed loop) and the AV1 decoder;
  the apps link it. Swift reaches it through the C API in `Sources/AV1Core`,
  `AV1Encoder` and `AV1CoreTestSupport`; the Metal kernels are in
  `Sources/GlassActAV1`.
- **[rust/webp](rust/webp)** is Glass Act's in-house RFC 9649 WebP codec
  (Stage 1 decoder: VP8L lossless + VP8 intra-only + `VP8X`/`ALPH`; Stage 2
  encoder: VP8L `exact = 1` lossless tiles & keyframes; Stage 3 encoder: VP8
  intra-only lossy first paints, thumbnails & overview snapshots; std-only Rust
  with NEON/SSE2 SIMD), linked into the same umbrella archive (`rust/native`)
  and exposed to Swift via `Sources/GlassActWebPC` and `RustWebP`.
- **[rust/opus](rust/opus)** is Glass Act's in-house RFC 6716 / RFC 8251 Opus
  codec (Stage 1: 48 kHz mono/stereo CELT decoder + PLC and `RESTRICTED_LOWDELAY`
  CELT encoder with 2.5 ms lookahead; Stage 2: full SILK + Hybrid + CELT decoder
  with redundancy framing, mode-switch cross-fades, and PLC; std-only Rust with
  NEON/SSE2 SIMD), linked into the same umbrella archive (`rust/native`) and
  exposed to Swift via `Sources/GlassActOpusC` and `RustOpus`. Both Host Opus
  encoding (`SystemAudioCodec.opus.makeEncoder` → `RustOpusEncoder`) and Viewer
  Opus decoding (`SystemAudioCodec.opus.makeDecoder` → `RustOpusDecoder`,
  retaining §12 SILK/Hybrid compatibility with older Hosts) run in `rust/opus`
  with zero AudioToolbox dependency.
- **[rust/gpu-codec](rust/gpu-codec)** is Glass Act's in-house GPU-native 8-bit
  4:4:4 reversible `YCoCg-R` `GSC4` screen video codec (`VideoCodec.gsc4 = 4`,
  `WireCaps.videoGSC4` bit 24; std-only Rust + MSL 3.1 compute encoder/decoder
  with bit-exact CPU `DecoderSession` fallback and dynamic `dlopen`/`dlsym`
  `Metal.framework` resolution so `libglassact_rust.a` carries zero static
  `_MTL*` symbols into `HostNetworkService.xpc`), linked into `rust/native` and
  exposed to Swift via `Sources/GlassActGSCC`, `GlassActGSCVideo`
  (`GSCRegionEncoder`, `GSCRateController`), and `GlassActGSCDecode`
  (`GSCRegionDecoder`).
- **[rust/audio-driver](rust/audio-driver)** is Glass Act's output-only Core Audio
  `AudioServerPlugIn` (`GlassActAudio.driver`, std-only Rust, `panic = "abort"`):
  48 kHz Float32 2.0 Stereo / 5.1 `MPEG_5_1_A` / 7.1 `MPEG_7_1_C` layouts, lock-free
  `AtomicU64` real-time IO clock, zero input streams (no fake microphone, zero
  Microphone TCC prompts), hidden by default until activated by the Host, and
  per-instance heap state. Built into the universal `GlassActAudio.driver` bundle
  by Xcode (`libglassact_audio_driver.a`) and linked into `ShareTests`
  (`VirtualAudioDriverTests`) via `rust/native` (`libglassact_rust.a`) and
  `Sources/GlassActAudioDriverC`.
- **Dual VP8L 64×64 tile encoders (CPU + Metal):** `rust/webp` (`vp8l_enc*.rs`)
  is the primary CPU VP8L encoder (used for small/medium ticks, partial edge
  tiles, DELTA sub-rects, keyframes, and Intel/non-GPU hosts). On Apple-silicon
  macOS Hosts (`MetalVP8LTileEncoder` + `MetalVP8LShaderSource` in
  `Sources/GlassActCodec`), large ticks (`>= 768` full 64×64 VP8L tiles,
  including post-dissolve settles) offload full-tile VP8L asynchronously to an
  MSL 3.1 GPU encoder overlapped with CPU `extract + LZ4 + LZBITMAP + DELTA`.
  **Keep both implementations synchronized:** any change to RFC 9649 framing,
  `exact = 1` semantics, VP8L transform behaviour, or tile wire rules in
  `rust/webp/src/vp8l_enc*.rs` MUST be mirrored in
  `Sources/GlassActCodec/MetalVP8LShaderSource.swift` + `MetalVP8LTileEncoder.swift`
  (and vice versa), with `MetalVP8LTileEncoderTests` and
  `MetalVP8LHostIntegrationTests` verifying bit-exact decode parity against
  `RustWebPDecoder` and Apple `ImageIO`.
- `## Deviations` notes at the top of a file (e.g. `QUICTransport.swift`)
  explain where the code departs from the SDK docs or the design.

## Constraints

- The Host runs on macOS 14.4+ and the Viewer on 15.5+, Apple silicon and
  Intel (universal Release builds). Built with Xcode 27 / Swift 6.4, Swift 6
  strict concurrency, warnings as errors. The package targets 14.4: anything
  newer goes behind `#available` with a sensible fallback, and the CI build
  at the 14.4 target catches misses. Synchronization's `Mutex` and `Atomic`
  are macOS 15: import `GlassActSync` for its stand-ins instead.
- The `GlassActViewer` product (everything but GlassActShare) also builds
  for iPadOS 27+ (the latest only: the older macOS floor is for Intel Macs,
  which iPads don't need). Mac-only APIs in it go behind `#if os(macOS)`,
  and `#available` checks name iOS as well as macOS. CI builds it for
  iPadOS.
- Perf work is measured on Apple silicon; check that big changes don't
  regress on Intel, where the Host's tile encoding costs more CPU.
- System frameworks only. The exceptions are the vendored libaom (AV1, arm64
  only, test and bench oracle only — never linked into shipping apps or the
  `glassact` CLI) and, in the apps only, Sparkle for updates (all in
  `ThirdParty/THIRD_PARTY.md`). Add no dependencies.
- **Use Rust everywhere we can instead of C.** Native low-level components
  (codecs, QUIC transport, HAL drivers, and new CPU code for the AV1 encoder)
  are written in std-only Rust (`rust/*`, zero external crates, `panic = "abort"`),
  keeping C targets strictly to minimal header/modulemap shims (`Sources/*C`)
  for Swift interop. Building the package needs a Rust toolchain (rustup);
  `scripts/build-rust` makes the static libraries the package and apps link, and
  `just` runs it first. The AV1 crate's rules (bit-exact, SIMD with a scalar
  reference, safe by default) are in `rust/av1/README.md`.
- The apps (`Apps/Host`, `Apps/Viewer`) are thin: UI and wiring only. Logic
  lives in the package, where `swift test` covers it.

## Rules

- **Changes land through pull requests.** `main` is protected: CI (the
  tests in a release build, which assert the allocation counts too; the Rust
  crate's tests; both app builds and the Intel build) must pass, and the
  branch must be up to date with `main`.
- **Invariants are frozen** (DESIGN §1). Each keeps an `INV_*` test, and a
  failing one blocks the change. Don't weaken an invariant to make something
  work; ask instead.
- **Pixel path:** the engines are serial-queue-confined `final class`es
  marked `@unchecked Sendable`. No actors or `async`/`await` between capture
  and present (§8.8).
- **Hot paths** (diff, encode, parse, apply, blit): no per-frame allocation,
  ARC, `String`, `Data` appends or dictionaries. Plain `-O`, never
  `-Ounchecked`. Wire parsing is always checked (§8, INV-6).
- **Perf claims** need a `glassact-bench` number on a named trace, recorded in
  BENCHMARKS.md. A regression over 10 % needs a written reason.
- **Wire changes are additive.** A Host and Viewer of different releases
  must work together (DESIGN §12). Add a new message type, or put new
  behaviour, fields and enum values behind a caps bit (§3.8) and keep the
  old path for peers without it. Never change how an existing message is
  encoded: `WireCompatTests` pins every type's bytes as released builds
  send them. Bumping `WireVersion.current` drops every older release, so it
  needs the owner's sign-off and should be very rare.
- **Loss tests** use fixed seeds. Goldens are byte-exact.
- **Stranded-tile tests** drive explicit dirty rects. `Harness.settle()`
  full-scans every tick (nil dirty rects), which re-volunteers every tile
  and hides a tile the engine forgot to re-send
  (see `Tests/CoreTests/StrandedTileTests.swift`).
- **No personal or local-network identifiers:** never commit real computer or
  Bonjour names (`*-iMac.local`, `<Name>’s Mac`), hardcoded `/Users/<name>`
  paths, real LAN/Tailnet IPs, MAC-derived EUI-64 `fe80::…ff:fe…` link-local
  addresses, or real host-key fingerprints in code, tests, `BENCHMARKS.md`,
  commit messages, or PRs. Use generic hardware descriptions,
  `FileManager.default.homeDirectoryForCurrentUser` / `$HOME`, and synthetic
  test literals (`192.168.1.x`, `10.0.0.x`, `100.64.0.x`, `fe80::1`,
  `studio.local`).

## Commands

```sh
just test-fast        # skips real-QUIC and slow tests (~40 s); run this while iterating
just test-rust        # the Rust AV1 crate's tests, including the snapshots that pin its outputs
just test             # everything; must be green before landing
just test-asan        # AddressSanitizer
just bench <args>     # release glassact-bench (replay, synth, goldens)
just install-cli      # glassact → ~/.local/bin
scripts/train-pruner all   # retrain the AV1 encoder's learned pruning from scripts/pruner-traces.txt; then `install`
just release [Host|Viewer]   # Developer ID archive → notarize → staple → zip
xcodebuild -project Apps/GlassActApps.xcodeproj -scheme Host build   # or Viewer; "(Release)" schemes for perf
```

## Gotchas

- **TCC follows the code signature.** Run the Host from `/Applications` (the
  notarized release). Debug builds sign as Apple Development, which is a
  different identity, so Screen Recording and Device Control grants don't
  carry over. A frozen canvas usually means a missing grant, not an engine
  bug.
- **Quit the Host gracefully** (`osascript -e 'tell application "Glass Act Host" to quit'`),
  never with SIGKILL. That way the virtual display and session state unwind.
- **Replacing a signed binary:** `rm` it before `cp`. Overwriting it in place
  gets the new process killed (exit 137).
- **Logs:** use `/usr/bin/log`, because zsh has a `log` builtin. The subsystem
  is `app.glassact.host`. The Viewer is sandboxed: its log files are in its
  container, which a terminal can't read without a prompt, so read it from
  the unified log instead (subsystem `app.glassact.viewer`).
- **Releases** notarize through the Apple ID signed in to Xcode. Xcode 27's
  xcodebuild sometimes drops that account ("No Accounts", or a notarization
  timeout). Check `defaults read com.apple.dt.Xcode DVTDeveloperAccountManagerAppleIDLists`;
  if it's empty, re-sign in to Xcode and re-run.
- **Signing setup:** `Apps/Signing.local.xcconfig` (git-ignored) sets
  `DEVELOPMENT_TEAM` and optionally `GLASSACT_BUNDLE_PREFIX`. With a team,
  the apps carry a keychain entitlement and need a provisioning profile:
  the first signed build after a profile change needs
  `-allowProvisioningUpdates` and the Xcode account. Builds signed by the
  team, Debug and Release alike, share the apps' keychain keys, so
  rebuilding never prompts or changes a key.
- **Env flags** (Host): `GLASSACT_TILE_ONLY=1` disables video (no video caps
  are offered; tiles only). `GLASSACT_NO_METAL_WEBP=1` forces all VP8L tile
  encoding onto CPU `rust/webp` (disabling `MetalVP8LTileEncoder`).
  `GLASSACT_NO_CRISP_LAN=1` disables `CrispMotionGate` (LAN lossless-first
  motion gating) for A/B profiling.
  `GLASSACT_NO_TANDEM=1` disables 2-region spatial VT HEVC + Hybrid AV1 tandem
  (`HostEngine.tandemEnabled`) for A/B profiling.
  `GLASSACT_NO_GSC4=1` disables GPU-native 8-bit 4:4:4 `GSC4` video encoding
  (`HostVideoEncoders.gsc4Available`) for A/B profiling.
  `GLASSACT_IN_PROCESS_NETWORK=1` (Debug builds only) bypasses the sandboxed
  `HostNetworkService.xpc` service to run `QUICServer` in-process for A/B
  profiling. The `*_DEBUG` flags add logging, and `GLASSACT_TRACE_TILE=<idx>`
  logs every change to one tile.
