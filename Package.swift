// swift-tools-version: 6.4
import PackageDescription

// Swift 7-track features, adopted early (Swift 6 language mode stays), and
// warnings as errors for all our Swift code — the tree builds clean on the
// 6.4 toolchain, so a new warning is a build break, not background noise.
// (Vendored C — libaom — keeps its own warning policy.)
let strict: [SwiftSetting] = [
    .enableUpcomingFeature("MemberImportVisibility"),
    .enableUpcomingFeature("ExistentialAny"),
    .enableUpcomingFeature("ImmutableWeakCaptures"),
    .treatAllWarnings(as: .error),
]
// Libraries also make every import internal unless declared `public
// import`: what a module re-exposes through its API is then explicit.
let strictLibrary: [SwiftSetting] = strict + [
    .enableUpcomingFeature("InternalImportsByDefault"),
]

let package = Package(
    name: "glassact",
    platforms: [.macOS("14.4"), .iOS("27")],
    products: [
        // The Mac apps': the Host's AV1 encoder (GlassActHybridVideo) and the Viewer's AV1
        // decoder (GlassActAV1Decode) link the Rust library (scripts/build-rust, which the apps'
        // Xcode targets run).
        .library(name: "GlassAct", targets: ["GlassActWire", "GlassActCodec", "GlassActCore", "GlassActTransport", "GlassActSession",
                                             "GlassActShare", "GlassActHybridVideo", "GlassActAV1Decode",
                                             "GlassActGSCVideo", "GlassActGSCDecode"]),
        // What a viewer needs, without the Host's screen capture and video encoders
        // (GlassActShare, GlassActHybridVideo, GlassActGSCVideo: macOS only): the iPad Viewer links this.
        .library(name: "GlassActViewer", targets: ["GlassActWire", "GlassActCodec", "GlassActCore", "GlassActTransport", "GlassActSession",
                                                   "GlassActAV1Decode", "GlassActGSCDecode"]),
        // Minimal library for the Host's sandboxed network XPC service (#35):
        // QUIC/TLS, wire deframing & validation, and flat C libxpc IPC — no AppKit,
        // ScreenCaptureKit, Sparkle, codecs, or capture/input logic.
        .library(name: "GlassActHostNetwork", targets: ["GlassActWire", "GlassActTransport", "GlassActSync"]),
        .executable(name: "glassact", targets: ["glassact"]),
        .executable(name: "glassact-bench", targets: ["glassact-bench"]),
        .executable(name: "glassact-trace", targets: ["glassact-trace"]),
        .executable(name: "glassact-testhost", targets: ["glassact-testhost"]),
    ],
    targets: [
        // Wire format: varint, TLV, records, serial arithmetic, checked parser.
        // Stays at normal -O: all parsing is explicitly bounds-checked (INV-6).
        .target(name: "GlassActWire", swiftSettings: strictLibrary + [.strictMemorySafety()]),
        // Vendored libaom (AV1), arm64 only — test and bench oracle only (never linked into
        // Host, Viewer, iPad Viewer, or the `glassact` CLI); see ThirdParty/THIRD_PARTY.md.
        // `scripts/vendor-libaom` copies the sources and generates the
        // config headers and the per-file wrappers compiled here; Swift
        // sees only Glass Act's C API (glassact/include).
        .target(
            name: "libaom",
            path: "ThirdParty/libaom",
            sources: ["glassact/wrappers", "glassact/shim"],
            publicHeadersPath: "glassact/include",
            cSettings: [
                .headerSearchPath("."),
                .headerSearchPath("glassact"),
                // Optimized in debug builds too: unoptimized, libaom is
                // several times slower, and its tests then compete with the
                // timing-sensitive QUIC tests for the CI machine.
                .unsafeFlags(["-O2"], .when(configuration: .debug)),
            ]
        ),
        // The AV1 CPU code's C API (a port of av1gpu, BSD-2, Sources/AV1Core/LICENSE):
        // the DecisionRecord, the bitstream writer with the exact reconstruction,
        // the post-filters, the decoder. Implemented in Rust (rust/av1) and linked via
        // the umbrella static library .build/rust/libglassact_rust.a (rust/native, built
        // by scripts/build-rust; `just` and the apps' Xcode targets run it). The Mac's is
        // found in .build/rust; iPadOS's and its Simulator's (both arm64, so not one
        // universal file) are in .build/rust/iphoneos and iphonesimulator, and the iPad
        // app's LIBRARY_SEARCH_PATHS picks one by PLATFORM_NAME (SwiftPM refuses
        // build-setting macros in unsafeFlags). include/av1g also holds the
        // decoder-mirroring DSP headers the Metal kernels compile.
        .target(
            name: "AV1Core",
            exclude: ["LICENSE", "THIRD_PARTY_NOTICES.md"],
            linkerSettings: [
                .unsafeFlags(["-L", Context.packageDirectory + "/.build/rust"], .when(platforms: [.macOS])),
                .linkedLibrary("glassact_rust"),
            ]
        ),
        // Glass Act's own QUIC v1 transport C API (rust/quic, linked via the same
        // umbrella static library libglassact_rust.a so one Rust std is shared).
        .target(
            name: "GlassActQUICC",
            linkerSettings: [
                .unsafeFlags(["-L", Context.packageDirectory + "/.build/rust"], .when(platforms: [.macOS])),
                .linkedLibrary("glassact_rust"),
            ]
        ),
        // Glass Act's own RFC 9649 WebP codec C API (rust/webp, linked via the same
        // umbrella static library libglassact_rust.a).
        .target(
            name: "GlassActWebPC",
            linkerSettings: [
                .unsafeFlags(["-L", Context.packageDirectory + "/.build/rust"], .when(platforms: [.macOS])),
                .linkedLibrary("glassact_rust"),
            ]
        ),
        // Glass Act's own RFC 6716 / RFC 8251 Opus codec C API (rust/opus, linked via
        // the same umbrella static library libglassact_rust.a).
        .target(
            name: "GlassActOpusC",
            linkerSettings: [
                .unsafeFlags(["-L", Context.packageDirectory + "/.build/rust"], .when(platforms: [.macOS])),
                .linkedLibrary("glassact_rust"),
            ]
        ),
        // Glass Act's GPU-native 8-bit 4:4:4 YCoCg-R screen video codec (`GSC4`,
        // rust/gpu-codec, linked via the same umbrella static library libglassact_rust.a).
        .target(
            name: "GlassActGSCC",
            linkerSettings: [
                .unsafeFlags(["-L", Context.packageDirectory + "/.build/rust"], .when(platforms: [.macOS])),
                .linkedLibrary("glassact_rust"),
            ]
        ),
        // The host half of the Metal encoder and the hybrid encoder's CPU closed
        // loop (also Rust): the structures the host fills for the kernels
        // (include/av1enc/gp.h).
        .target(
            name: "AV1Encoder",
            dependencies: ["AV1Core"]
        ),
        // The Metal port of av1gpu's encoder: kernels compiled at run time
        // from Shaders/ and AV1Core's shared headers.
        .target(
            name: "GlassActAV1",
            dependencies: ["AV1Core", "AV1Encoder", "GlassActSync"],
            exclude: ["Shaders"],
            swiftSettings: strictLibrary
        ),
        // The hybrid as a video region encoder (VideoRegionEncoder) with bitrate targeting: the
        // Host's AV1 (macOS 14.4+, an Apple-silicon GPU), and the Host's choice of video encoders
        // (`HostVideoEncoders`). macOS only: in no product the iPad Viewer links.
        .target(
            name: "GlassActHybridVideo",
            dependencies: ["GlassActAV1", "AV1Core", "GlassActGSCVideo", "GlassActCore", "GlassActWire"],
            swiftSettings: strictLibrary
        ),
        // Software AV1 region encoder/decoder over vendored libaom, strictly for tests and
        // `glassact-bench` (not in `GlassAct`, `GlassActViewer`, or `glassact` CLI products).
        .target(
            name: "GlassActLibaom",
            dependencies: ["GlassActCore", "GlassActWire", "libaom"],
            swiftSettings: strictLibrary
        ),
        // Glass Act's own AV1 decoder (rust/av1's, through AV1Core) as a video region decoder
        // (VideoRegionDecoder), for a Viewer with no other decoder for the hybrid's streams:
        // 4:4:4, M1/M2, Intel, older iPads; and the Viewer's choice of decoders
        // (ViewerVideoDecoders.glassAct). Kept out of GlassActCore and GlassActSession, which
        // don't link the Rust library: the apps hand the choice to their session.
        .target(
            name: "GlassActAV1Decode",
            dependencies: ["AV1Core", "GlassActGSCDecode", "GlassActCore", "GlassActWire"],
            swiftSettings: strictLibrary
        ),
        // GPU-native 8-bit 4:4:4 YCoCg-R `GSC4` region encoder (`GSCRegionEncoder`) and leaky-bucket
        // rate controller (`GSCRateController`) for macOS Hosts (`Apple7+` Metal 3.1 GPUs).
        .target(
            name: "GlassActGSCVideo",
            dependencies: ["GlassActGSCC", "GlassActCore", "GlassActWire", "GlassActSync"],
            swiftSettings: strictLibrary
        ),
        // Viewer-side `GSC4` region decoder (`GSCRegionDecoder`, Metal GPU with bit-exact CPU
        // fallback) for macOS 14.4+ and iPadOS 27+.
        .target(
            name: "GlassActGSCDecode",
            dependencies: ["GlassActGSCC", "GlassActCore", "GlassActWire", "GlassActSync"],
            swiftSettings: strictLibrary
        ),
        // av1gpu's random legal records and CPU reference engine, for tests (Rust too).
        .target(
            name: "AV1CoreTestSupport",
            dependencies: ["AV1Core"]
        ),
        // Hot-path codec: xxh64, RAW/LZ4/LZBITMAP/WEBPL tile codecs, arenas.
        // Plain -O: -Ounchecked (§8.4) gains nothing measurable and would
        // strip the bounds preconditions guarding canvas writes (BENCHMARKS
        // "-Ounchecked on GlassActCodec").
        .target(
            name: "GlassActCodec",
            dependencies: ["GlassActWebPC"],
            swiftSettings: strictLibrary
        ),
        .target(name: "GlassActCore", dependencies: ["GlassActWire", "GlassActCodec", "GlassActTransport", "GlassActSync", "GlassActOpusC"],
                swiftSettings: strictLibrary),
        .target(name: "GlassActTransport", dependencies: ["GlassActWire", "GlassActSync", "GlassActQUICC"], swiftSettings: strictLibrary),
        // Mutex and Atomic for the macOS 14.4 floor (Synchronization's need 15).
        .target(name: "GlassActSync", dependencies: ["GlassActSyncC"], swiftSettings: strictLibrary),
        .target(name: "GlassActSyncC"),
        // Receiver-side session and presentation (#42): ViewerSession, ViewerController,
        // view-independent CanvasPresenter, embeddable GlassActCanvasView / GlassActShareView,
        // and everything that lets an agent drive a session (screenshots, agent socket, MCP).
        // Shared by the Mac/iPad Viewer apps and the `glassact` CLI.
        .target(name: "GlassActSession", dependencies: ["GlassActWire", "GlassActCore", "GlassActTransport", "GlassActSync"],
                swiftSettings: strictLibrary),
        // Output-only Core Audio AudioServerPlugIn (`GlassActAudio.driver`) C ABI,
        // implemented in Rust (`rust/audio-driver`). Built into the `.driver` bundle by
        // Xcode (`Apps/GlassActApps.xcodeproj` via `libglassact_audio_driver.a`) and linked
        // by `ShareTests` via `libglassact_rust.a` for deterministic unit + ASan testing;
        // never linked into `Host`, `Viewer`, `iPad`, or CLI executables.
        .target(
            name: "GlassActAudioDriverC",
            linkerSettings: [
                .unsafeFlags(["-L", Context.packageDirectory + "/.build/rust"], .when(platforms: [.macOS])),
                .linkedLibrary("glassact_rust", .when(platforms: [.macOS])),
            ]
        ),
        // Sender-side screen sharing (#42): HostShareServer, HostFramePipeline,
        // ScreenCaptureKit capture and recovery, display/window geometry, input
        // injection, clipboard, cursor metadata, agent access, and remote unlock.
        .target(name: "GlassActShare", dependencies: ["GlassActCodec", "GlassActCore", "GlassActTransport", "GlassActWire", "GlassActSync"], swiftSettings: strictLibrary),
        // `glassact`: drive a remote Mac from a shell or an MCP client —
        // through the Viewer app's live session, or a headless one of its own.
        .executableTarget(
            name: "glassact",
            dependencies: ["GlassActWire", "GlassActCore", "GlassActTransport", "GlassActSession"],
            swiftSettings: strict
        ),
        .executableTarget(
            name: "glassact-bench",
            dependencies: ["GlassActWire", "GlassActCodec", "GlassActCore", "GlassActTransport", "GlassActShare",
                           "GlassActAV1", "AV1Core", "libaom", "GlassActLibaom", "GlassActHybridVideo", "GlassActAV1Decode",
                           "GlassActGSCVideo", "GlassActGSCDecode", "GlassActSession", "GlassActSync"],
            swiftSettings: strict
        ),
        // A Host with a synthetic screen, for developing a viewer (the iPad
        // Viewer in the Simulator) without sharing a real one. Mac only.
        .executableTarget(
            name: "glassact-testhost",
            dependencies: ["GlassActWire", "GlassActCore", "GlassActTransport", "GlassActHybridVideo"],
            swiftSettings: strict
        ),
        .executableTarget(
            name: "glassact-trace",
            dependencies: ["GlassActCore"],
            swiftSettings: strict
        ),
        // Shared test helpers (one seeded PRNG instead of a copy per target).
        .target(name: "GlassActTestSupport", dependencies: ["GlassActWire"], path: "Tests/GlassActTestSupport",
                swiftSettings: strictLibrary),
        .testTarget(name: "WireTests", dependencies: ["GlassActWire", "GlassActTestSupport"], swiftSettings: strict),
        .testTarget(name: "CodecTests", dependencies: ["GlassActCodec", "GlassActTestSupport"], swiftSettings: strict),
        .testTarget(name: "CoreTests", dependencies: ["GlassActSync", "GlassActCore", "GlassActTransport", "GlassActWire", "GlassActCodec", "GlassActTestSupport", "GlassActLibaom", "libaom"], swiftSettings: strict),
        .testTarget(name: "SessionTests", dependencies: ["GlassActSync", "GlassActSession", "GlassActCore", "GlassActTransport", "GlassActWire", "GlassActTestSupport"], swiftSettings: strict),
        .testTarget(name: "ShareTests", dependencies: ["GlassActShare", "GlassActSession", "GlassActCodec", "GlassActCore", "GlassActTransport", "GlassActWire", "GlassActSync", "GlassActAudioDriverC", "GlassActTestSupport"], swiftSettings: strict),
        .testTarget(name: "AV1CoreTests", dependencies: ["AV1Core", "AV1CoreTestSupport", "GlassActTestSupport", "libaom"], swiftSettings: strict),
        .testTarget(name: "GlassActAV1Tests", dependencies: ["GlassActSync", "GlassActAV1", "AV1Core", "AV1CoreTestSupport", "AV1Encoder", "GlassActCore", "GlassActWire", "GlassActTestSupport", "libaom"],
                    exclude: ["Shaders"], swiftSettings: strict),
        .testTarget(name: "AV1DecodeTests", dependencies: ["GlassActAV1Decode", "GlassActGSCDecode", "GlassActGSCVideo", "GlassActAV1", "AV1Core", "GlassActCore", "GlassActWire", "GlassActTestSupport",
                                                         "GlassActHybridVideo", "GlassActTransport", "GlassActCodec"],
                    swiftSettings: strict),
        .testTarget(name: "HybridVideoTests", dependencies: ["GlassActHybridVideo", "GlassActGSCVideo", "GlassActCore", "GlassActWire", "AV1Core", "GlassActAV1Decode", "GlassActLibaom", "GlassActTestSupport"],
                    swiftSettings: strict),
        .testTarget(name: "GSCVideoTests", dependencies: ["GlassActGSCVideo", "GlassActGSCDecode", "GlassActGSCC", "GlassActHybridVideo", "GlassActAV1Decode", "GlassActSession", "GlassActCore", "GlassActTransport", "GlassActWire", "GlassActCodec", "GlassActSync", "GlassActTestSupport"],
                    swiftSettings: strict),
        .testTarget(name: "TransportTests", dependencies: ["GlassActTransport", "GlassActWire", "GlassActCodec", "GlassActCore", "GlassActSync", "GlassActTestSupport"], swiftSettings: strict),
    ]
)
