# Third-party dependencies

Dependencies are adopted deliberately: pinned version, recorded provenance,
license review, and a written rationale with the measurements that justified
the exception to the default no-dependencies posture.

## libaom, main at 9ace39e (`ThirdParty/libaom`, arm64 only)

- **Upstream:** https://aomedia.googlesource.com/aom, commit
  `9ace39e02a34992b83fc7f7f2bfbbd2e79348c74` (main, 2026-10-24; recorded
  in `ThirdParty/libaom/glassact/COMMIT`). Main, not a release: the
  latest release, 3.15.2, and 3.15.3-rc1 lack three realtime IntraBC fixes
  (b57fd44, 3ca3bea, fb357ae). With screen content past 2048 px they
  corrupted or drifted frames in Homebrew's 3.15.2 build (BENCHMARKS "AV2
  on screen text"). Move to the first release that has them.
- **License:** BSD-2-Clause (`LICENSE`), plus the Alliance for Open Media
  Patent License 1.0 (`PATENTS`).
- **Scope used:** **test and benchmark oracle only** (`GlassActLibaom` and
  `libaom` targets, linked only by `glassact-bench`, `CoreTests`,
  `AV1CoreTests`, `GlassActAV1Tests`, and `HybridVideoTests`; never compiled
  or linked into `GlassAct`, `GlassActViewer`, macOS `Host`, macOS `Viewer`,
  iPad `Viewer`, or the `glassact` CLI). Until 2026-11-17 libaom was the
  Host's AV1 encoder; Glass Act's own Metal+Rust AV1 encoder and Rust AV1
  decoder replaced it across all shipping binaries. The vendored decoder
  stays as an independent AV1 specification oracle verifying bit-exact
  reconstruction for `AV1CoreTests` and `GlassActAV1Tests`, and the encoder
  stays for head-to-head `glassact-bench` comparisons. Swift calls only Glass
  Act's C API (`glassact/include/glassact_aom.h`,
  `glassact/shim/glassact_aom.c`).
- **Build:** a SwiftPM C target of the files `scripts/vendor-libaom`
  copies: exactly the sources an arm64 build of `libaom.a` compiles
  (realtime only, 8-bit, NEON without the dotprod/i8mm/SVE extensions, no
  CRC32 instructions, no runtime CPU detection) and the files they include.
  The script also generates the config and dispatch headers
  (`glassact/config`), and one wrapper per source (`glassact/wrappers`)
  that compiles it on arm64 only. On Intel the C API reports libaom
  unavailable and the Host doesn't offer AV1: software AV1 at these sizes
  is for Apple silicon.
- **Why:** with screen tools, libaom's realtime AV1 at 5K is 3.6–4× smaller
  than the hardware HEVC encoder at 7–9 dB higher PSNR, at 60 fps on an M4
  Pro (BENCHMARKS "AV2 on screen text"). No Apple chip encodes AV1 in
  hardware, and VideoToolbox has no software AV1 encoder. It's an opt-in
  the Viewer chooses; hardware HEVC stays the default. Statically linked,
  it needs no library-validation exemption (the reason AV1 was retired on
  2026-10-10, when the Host loaded Homebrew's libaom at runtime).
- **Update procedure:** check out the new commit or tag, run
  `scripts/vendor-libaom <checkout>`, and record the commit here. Then run
  `swift test` (`LibaomTests` round-trips screen content through the
  encoder and decoder) and the same check on a real 5K recording:
  `GLASSACT_AOM_Y4M=<file.y4m> swift test --filter LibaomTests`, with
  the y4m from `glassact-bench y4m`. If `LICENSE` or `PATENTS` changed,
  update `Apps/Shared/Acknowledgements.txt`.

## Sparkle 2.10.0 (apps only, through Swift Package Manager)

- **Upstream:** https://github.com/sparkle-project/Sparkle, tag `2.10.0`
  (revision `eef1a539a373c1f1a320624b1130fc5de7b2e100`, published
  2026-09-13). Not vendored: the Xcode project depends on it at that exact
  version, and `Apps/GlassActApps.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved`
  pins it. Its Swift package ships a checksummed binary `Sparkle.xcframework`
  (universal) and the `generate_appcast` / `generate_keys` tools.
- **License:** MIT, plus the licenses of code it bundles (bsdiff, sais-lite,
  an Ed25519 implementation, SUSignatureVerifier). All of it is reproduced
  in `Apps/Shared/Acknowledgements.txt`, shown in both apps' About panels.
- **Scope used:** the Host and Viewer apps only (`Apps/Shared/AppUpdater.swift`);
  the Swift package and the `glassact` CLI don't link it. The Viewer, being
  sandboxed, uses Sparkle's Installer XPC service
  (`SUEnableInstallerLauncherService`, and the `-spks` / `-spki` mach-lookup
  exceptions in `Apps/Shared/Viewer*.entitlements`).
- **Why:** updates for apps distributed outside the App Store. Sparkle
  verifies every update twice: an EdDSA signature from the release key
  (the public half in `SUPublicEDKey`), and Apple's code signature, which
  must match the running app's team. It replaces a running app and relaunches
  it, from a sandboxed app as well. Writing that ourselves is
  security-sensitive work with no upside; there's no system framework for it.
  Chosen by the project owner as the second exception to the
  no-dependencies rule (2026-10-20).
- **Update procedure:** change the version in the Xcode project (the
  `XCRemoteSwiftPackageReference "Sparkle"`), resolve
  (`xcodebuild -resolvePackageDependencies`), and commit the new
  `Package.resolved`. Replace the Sparkle section of
  `Apps/Shared/Acknowledgements.txt` with the new `LICENSE`. Build both apps
  and run the local update test in RELEASING.md before landing.

## av1gpu at a30b4e8 (`Sources/AV1Core`, `Sources/AV1CoreTestSupport`, `Sources/AV1Encoder`, `Sources/GlassActAV1/Shaders`, `rust/av1`)

- **Upstream:** https://github.com/maddog107/av1gpu, commit `a30b4e8`
  (main, 2026-10-30). A CUDA AV1 still-image encoder; its CPU core is
  plain C++.
- **License:** BSD-2-Clause (`Sources/AV1Core/LICENSE`). Parts derive from
  libaom (the range encoder in `entenc.h`, and the `tune=iq` decisions not
  yet ported), under libaom's BSD-2-Clause; see
  `Sources/AV1Core/THIRD_PARTY_NOTICES.md`.
- **Scope used:** ported to Metal, owner's decision (2026-10-30): still
  images first, then video. Since 2026-11-17 the apps' AV1 is built on it
  (DESIGN §4.6): the Host's encoder (Metal kernels and the Rust CPU half,
  `rust/av1`) and the Viewers' decoder (`rust/av1`); its license is in
  `Apps/Shared/Acknowledgements.txt`. `AV1Core` is av1gpu's `av1core`: the DecisionRecord interface, the CPU
  bitstream writer with the decoder's exact reconstruction, the AVIF muxer,
  and the spec-mirroring DSP headers that the CPU and the GPU kernels share
  (`include/av1g`). `AV1CoreTestSupport` is its fuzzer's record generator
  and its CPU reference engine, for tests. Their tests ran dav1d and aomdec
  through `system()`; ours decode in-process with the vendored libaom.
  `AV1Encoder` and `Sources/GlassActAV1/Shaders` port its CUDA encoder
  (`encoder/src`) and GPU entropy coder (`av1core/src/gpu_entropy.cu`,
  `encoder/src/entropy_gpu.cpp`) to Metal and C++ hosts.
- **Changes:** `internal.h` moved into `include/av1g`; module maps expose
  only the C API to Swift; the tests' tool paths, file I/O and JPEG input
  dropped. Files changed beyond include paths say so at the top. The CPU
  C++ is ported to Rust (`rust/av1`, behind the same C API); the C++ itself
  was kept frozen in `rust/av1/oracle/cpp` as the port's test reference
  until 2026-11-17, when snapshot tests replaced it (BENCHMARKS). The C
  headers in `Sources/*/include`, the Metal kernels and the Rust port stay
  derived from av1gpu, under its license.
- **Update procedure:** none while it's a fork in progress. Record here
  which upstream commit a change was taken from.

## Duo Desktop's keyboard layout lookup (`Sources/GlassActShare/LayoutKeyResolver.swift`, `LiveKeyboardLayout.swift`)

- **Upstream:** https://github.com/Stratechery/duo-desktop, commit `b41e329`
  (2026-12-18), `patches/host-any-layout-keys-v26.12.7.patch`. An iPhone
  viewer that builds a patched Glass Act Host; this code began there.
- **License:** MIT, Copyright (c) 2026 Ben Thompson; its text is in
  `Apps/Shared/Acknowledgements.txt`.
- **Scope used:** the two files, their part of `HostInputInjector.swift` and
  their tests. No dependency: the code is ours to change from here.
- **Changes:** merged with the Host's stuck-key handling; ⌃ falls back to the
  Command table on layouts without Latin letters; digits fall back to their
  position; agents' keys and modifier keys ignore the character.

## Retired dependencies

- **libwebp v1.6.0 (`ThirdParty/libwebp`, removed 2026-12-05):** replaced
  across all live decode, lossless VP8L encode, and lossy VP8 encode paths by
  Glass Act's in-house `std`-only Rust RFC 9649 WebP codec (`rust/webp`,
  Stages 1–4; see `BENCHMARKS.md`). Differential tests now verify `rust/webp`
  against Apple's system `ImageIO` decoder plus pinned `libwebp` v1.6.0 golden
  vectors (`Tests/CodecTests/WebPGoldenVectors.swift`).
