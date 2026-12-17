import Foundation
import GlassActAV1Decode
@testable import GlassActCore
import GlassActGSCDecode
import GlassActGSCVideo
import GlassActHybridVideo
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import Testing

/// Exhaustive in-process pairing, color-mode, working-set, Low Power Mode, and live-upgrade matrix
/// for `VideoCodec.gsc4` (§3.7, §3.8, §4.6, §12):
/// - Every `HostKind` (new Apple silicon `[GSC4, AV1, HEVC]`, `GLASSACT_NO_GSC4=1` `[AV1, HEVC]`,
///   5K working-set-refused `GSC4`, new Intel `[HEVC]`, released 26.10–26.11 Apple silicon
///   `[libaom AV1, HEVC]`, released Intel `[HEVC]`)
/// - × Every `ViewerKind` (new `GSC4 + AV1` with/without VT AV1 hardware, `GSC4` only, `AV1` only,
///   default `HEVC`, iPad Low Power Mode, tight working-set rejecting oversized canvas, released
///   26.10–26.11 hardware-AV1 Viewer `0x03`, released `HEVC`-only Viewer `0x01`)
/// - × Every `ColorMode` (`.sRGB8`, `.p3_8`, `.p3_10`, `.p3HDR10`)
/// - Across both `t = 0` (`!linkRoom.hasRoom`, `< 6 Mbit/s` thin-link protection) and `t = 1 s`
///   (`linkRoom.hasRoom`, live `1 → 1` `GSC4` upgrade or `1 → 2` 2-region spatial tandem upgrade
///   when `GSC4` refuses the current grid's working set).
@Suite struct GSCPairingMatrixTests {
    enum Maker: UInt8, Equatable, Sendable {
        case hevc = 0
        case av1GlassAct = 1
        case av1Libaom = 2
        case gsc4 = 4

        var codecID: UInt8 {
            switch self {
            case .hevc: VideoCodec.hevc
            case .av1GlassAct, .av1Libaom: VideoCodec.av1
            case .gsc4: VideoCodec.gsc4
            }
        }
    }

    final class Shown: @unchecked Sendable {
        var started: [Maker] = []
        var refused: [Maker] = []
        var frames = 0
    }

    /// Lightweight deterministic mock encoder carrying `Maker` in its config and frame header.
    final class TaggedEncoder: VideoRegionEncoder {
        let codecID: UInt8
        let maker: Maker
        let allowStart: Bool
        private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
        private var sentConfig = false
        private var colorMode: ColorMode = .sRGB8

        init(codecID: UInt8, maker: Maker, allowStart: Bool = true) {
            self.codecID = codecID
            self.maker = maker
            self.allowStart = allowStart
        }

        func setColorMode(_ mode: ColorMode) {
            colorMode = mode
        }

        func start(width: Int, height: Int, onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
            guard allowStart else { return false }
            if maker == .gsc4 && colorMode.is10Bit { return false }
            self.onFrame = onFrame
            sentConfig = false
            return true
        }

        func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
            guard let onFrame else { return }
            let first = !sentConfig
            sentConfig = true
            let sample = Array(bgra.prefix(min(16, bgra.count)))
            let cfg: [UInt8]? = first ? ([maker.rawValue] + GSCRegionEncoder.makeConfig()) : nil
            onFrame([maker.rawValue] + sample, first || forceSync, cfg)
        }

        func stop() {
            onFrame = nil
        }
    }

    /// Lightweight deterministic mock decoder accepting only `accepts` makers.
    final class TaggedDecoder: VideoRegionDecoder {
        let accepts: Set<Maker>
        let shown: Shown
        private var width = 0
        private var height = 0
        private var activeMaker: Maker?
        private var colorMode: ColorMode = .sRGB8
        private var scratch: [UInt8] = []

        init(accepts: Set<Maker>, shown: Shown) {
            self.accepts = accepts
            self.shown = shown
        }

        func setColorMode(_ mode: ColorMode) {
            colorMode = mode
        }

        func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
            guard let raw = config.first, let tag = Maker(rawValue: raw) else { return false }
            if tag == .gsc4 && colorMode.is10Bit {
                shown.refused.append(tag)
                return false
            }
            guard accepts.contains(tag), tag.codecID == codec else {
                shown.refused.append(tag)
                return false
            }
            self.width = width
            self.height = height
            self.activeMaker = tag
            self.scratch = [UInt8](repeating: 0, count: width * height * 4)
            shown.started.append(tag)
            return true
        }

        func decode(
            _ data: [UInt8],
            sync: Bool,
            onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void
        ) -> Bool {
            guard let activeMaker, data.first == activeMaker.rawValue else { return false }
            let pattern = Array(data.dropFirst())
            if !pattern.isEmpty {
                for i in 0..<scratch.count {
                    scratch[i] = pattern[i % pattern.count]
                }
            }
            shown.frames += 1
            scratch.withUnsafeBytes { onPixels($0, width * 4) }
            return true
        }

        func stop() {
            activeMaker = nil
        }
    }

    final class DirectEnd: GlassActTransport, @unchecked Sendable {
        var maxDatagramSize: Int { 1452 }
        var videoBacklogBytes: Int { 0 }
        var onControl: ((Data) -> Void)?
        var onDatagram: ((Data) -> Void)?
        var onVideo: ((Data) -> Void)?
        weak var peer: DirectEnd?

        func sendControl(_ data: Data) { peer?.onControl?(data) }
        func sendDatagram(_ data: Data) { peer?.onDatagram?(data) }
        func sendVideo(_ data: Data) { peer?.onVideo?(data) }
    }

    enum HostKind: CaseIterable, Sendable {
        /// New Apple-silicon Host (`[GSC4, AV1, HEVC]`).
        case newAppleSilicon
        /// New Apple-silicon Host with `GLASSACT_NO_GSC4=1` (`[AV1, HEVC]`).
        case newNoGSC4
        /// New Apple-silicon Host whose current grid exceeds `GSCRegionEncoder.fitsWorkingSet`.
        case newWorkingSetRefused
        /// New Intel / VM Host (`[HEVC]`).
        case newIntel
        /// Released 26.10–26.11 Apple-silicon Host (`[libaom AV1, HEVC]`).
        case oldReleasedAppleSilicon
        /// Released 26.10–26.11 Intel Host (`[HEVC]`).
        case oldReleasedIntel

        var isOldRelease: Bool {
            self == .oldReleasedAppleSilicon || self == .oldReleasedIntel
        }

        var preference: [UInt8] {
            switch self {
            case .newAppleSilicon, .newWorkingSetRefused:
                [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc]
            case .newNoGSC4, .oldReleasedAppleSilicon:
                [VideoCodec.av1, VideoCodec.hevc]
            case .newIntel, .oldReleasedIntel:
                [VideoCodec.hevc]
            }
        }

        var av1FromGlassAct: Bool {
            switch self {
            case .newAppleSilicon, .newNoGSC4, .newWorkingSetRefused: true
            case .newIntel, .oldReleasedAppleSilicon, .oldReleasedIntel: false
            }
        }

        var av1Maker: Maker {
            av1FromGlassAct ? .av1GlassAct : .av1Libaom
        }

        var gsc4AllowsStart: Bool {
            self == .newAppleSilicon
        }
    }

    enum ViewerKind: CaseIterable, Sendable {
        /// New Viewer (`av1: true, gsc4: true`) on M3+ / M4 iPad (VT AV1 hardware + Metal 3.1 GPU).
        case newGSC4AndAV1_HW
        /// New Viewer (`av1: true, gsc4: true`) on M1/M2 / A14+ iPad (own AV1 decoder + Metal 3.1 GPU).
        case newGSC4AndAV1_NoHW
        /// New Viewer (`av1: false, gsc4: true`).
        case newGSC4Only
        /// New Viewer (`av1: true, gsc4: false`) on M3+.
        case newAV1Only_HW
        /// New Viewer default (`av1: false, gsc4: false` -> HEVC).
        case newDefaultHEVC
        /// New iPad Viewer with Low Power Mode enabled (`gsc4: true`, suppressed to AV1/HEVC).
        case newIPadLowPower
        /// New Viewer whose Metal working-set fits 1080p (`192×128`) but rejects oversized (`256×256`).
        case newTightWorkingSetOversized
        /// Released 26.10–26.11 Viewer with AV1 hardware (`0x03`).
        case oldReleasedHW
        /// Released 26.10–26.11 Viewer without AV1 (`0x01`).
        case oldReleasedHEVC

        var isOldRelease: Bool {
            self == .oldReleasedHW || self == .oldReleasedHEVC
        }

        func decoders(_ shown: Shown) -> ViewerVideoDecoders {
            let hw: @Sendable () -> any VideoRegionDecoder = {
                TaggedDecoder(accepts: [.hevc, .av1GlassAct, .av1Libaom], shown: shown)
            }
            let ownAV1: @Sendable () -> any VideoRegionDecoder = {
                TaggedDecoder(accepts: [.av1GlassAct], shown: shown)
            }
            let gsc4Dec: @Sendable () -> any VideoRegionDecoder = {
                TaggedDecoder(accepts: [.gsc4], shown: shown)
            }
            switch self {
            case .newGSC4AndAV1_HW:
                return .offer(av1: true, hardwareAV1: true, hardware: hw, glassActAV1: ownAV1,
                              glassActReducedFrames: true, gsc4: true, gsc4Decoder: gsc4Dec)
            case .newGSC4AndAV1_NoHW:
                return .offer(av1: true, hardwareAV1: false, hardware: hw, glassActAV1: ownAV1,
                              glassActReducedFrames: true, gsc4: true, gsc4Decoder: gsc4Dec)
            case .newGSC4Only:
                return .offer(av1: false, hardwareAV1: true, hardware: hw, glassActAV1: ownAV1,
                              gsc4: true, gsc4Decoder: gsc4Dec)
            case .newAV1Only_HW:
                return .offer(av1: true, hardwareAV1: true, hardware: hw, glassActAV1: ownAV1,
                              glassActReducedFrames: true, gsc4: false, gsc4Decoder: gsc4Dec)
            case .newDefaultHEVC:
                return .offer(av1: false, hardwareAV1: true, hardware: hw, glassActAV1: ownAV1)
            case .newIPadLowPower:
                // Mirrors `ViewerVideoDecoders.glassAct(av1: true, gsc4: true, ..., lowPowerMode: true)`.
                return .offer(av1: true, hardwareAV1: true, hardware: hw, glassActAV1: ownAV1,
                              glassActReducedFrames: true, gsc4: false, gsc4Decoder: nil)
            case .newTightWorkingSetOversized:
                return .offer(av1: true, hardwareAV1: true, hardware: hw, glassActAV1: ownAV1,
                              glassActReducedFrames: true, gsc4: true, gsc4Decoder: gsc4Dec,
                              gsc4FitsSize: { w, _ in w < 200 })
            case .oldReleasedHW:
                return ViewerVideoDecoders(caps: 0x03) { _ in hw() }
            case .oldReleasedHEVC:
                return ViewerVideoDecoders(caps: 0x01) { _ in hw() }
            }
        }
    }

    struct ExpectedOutcome: Equatable {
        let initialRegions: Int
        let initialCodec: UInt8
        let roomyRegions: Int
        let roomyCodec: UInt8
    }

    static func expected(host: HostKind, viewer: ViewerKind, mode: ColorMode) -> ExpectedOutcome {
        let is8Bit = !mode.is10Bit
        let viewerOffersGSC4: Bool = switch viewer {
        case .newGSC4AndAV1_HW, .newGSC4AndAV1_NoHW, .newGSC4Only: true
        case .newAV1Only_HW, .newDefaultHEVC, .newIPadLowPower, .newTightWorkingSetOversized,
             .oldReleasedHW, .oldReleasedHEVC: false
        }
        let viewerOffersHWAV1: Bool = switch viewer {
        case .newGSC4AndAV1_HW, .newAV1Only_HW, .newIPadLowPower, .newTightWorkingSetOversized,
             .oldReleasedHW: true
        case .newGSC4AndAV1_NoHW, .newGSC4Only, .newDefaultHEVC, .oldReleasedHEVC: false
        }
        let viewerOffersGlassActAV1: Bool = switch viewer {
        case .newGSC4AndAV1_HW, .newGSC4AndAV1_NoHW, .newAV1Only_HW, .newIPadLowPower,
             .newTightWorkingSetOversized: true
        case .newGSC4Only, .newDefaultHEVC, .oldReleasedHW, .oldReleasedHEVC: false
        }
        let viewerOffersAV1_10Bit: Bool = switch viewer {
        case .newGSC4AndAV1_HW, .newGSC4AndAV1_NoHW, .newAV1Only_HW, .newIPadLowPower,
             .newTightWorkingSetOversized: true
        case .newGSC4Only, .newDefaultHEVC, .oldReleasedHW, .oldReleasedHEVC: false
        }
        let viewerOffersMultiRegion: Bool = switch viewer {
        case .newGSC4AndAV1_HW, .newAV1Only_HW, .newIPadLowPower, .newTightWorkingSetOversized: true
        case .newGSC4AndAV1_NoHW, .newGSC4Only, .newDefaultHEVC, .oldReleasedHW, .oldReleasedHEVC: false
        }

        let gsc4Negotiated = is8Bit
            && (host == .newAppleSilicon || host == .newWorkingSetRefused)
            && viewerOffersGSC4

        let av1Negotiated: Bool = switch host {
        case .newAppleSilicon, .newNoGSC4, .newWorkingSetRefused:
            (viewerOffersHWAV1 || viewerOffersGlassActAV1) && (is8Bit || viewerOffersAV1_10Bit)
        case .oldReleasedAppleSilicon:
            is8Bit && viewerOffersHWAV1
        case .newIntel, .oldReleasedIntel:
            false
        }

        let canTandemBase = !host.isOldRelease && !viewer.isOldRelease
            && host.av1FromGlassAct && av1Negotiated && viewerOffersMultiRegion

        // At t = 0 (`!linkRoom.hasRoom`, thin-link safe start):
        // - GSC4 is held back whenever AV1 or HEVC is also negotiated.
        // - If GSC4 is negotiated, tandem yields at t = 0 (`!gsc4UnavailableForCurrentGrid`)
        //   so the `t = 1 s` `1 → 1` GSC4 upgrade remains open!
        // - If GSC4 is NOT negotiated (e.g. 10-bit/HDR, GLASSACT_NO_GSC4=1, Low Power Mode,
        //   tight working set, or GSC4 toggle off), tandem engages immediately at t = 0 when eligible.
        let initialRegions: Int
        let initialCodec: UInt8
        if canTandemBase && !gsc4Negotiated {
            initialRegions = 2
            initialCodec = VideoCodec.av1
        } else if av1Negotiated && host.av1FromGlassAct {
            initialRegions = 1
            initialCodec = VideoCodec.av1
        } else {
            initialRegions = 1
            initialCodec = VideoCodec.hevc
        }

        // At t = 1 s (`linkRoom.hasRoom`, >= 20 Mbit/s proven):
        // - If GSC4 was negotiated and `gsc4AllowsStart`, live region upgrades `1 → 1` to GSC4!
        // - If GSC4 was negotiated and refused the grid (`newWorkingSetRefused`), `gsc4UnavailableForCurrentGrid`
        //   latches and `upgradeRegionCodec` immediately upgrades `1 → 2` to 2-region tandem (if `canTandemBase`)
        //   or stays on 1-region AV1/HEVC!
        // - Legacy libaom AV1 (`oldReleasedAppleSilicon`) upgrades `1 → 1` from HEVC to AV1.
        let roomyRegions: Int
        let roomyCodec: UInt8
        if gsc4Negotiated && host.gsc4AllowsStart {
            roomyRegions = 1
            roomyCodec = VideoCodec.gsc4
        } else if canTandemBase {
            roomyRegions = 2
            roomyCodec = VideoCodec.av1
        } else if av1Negotiated {
            roomyRegions = 1
            roomyCodec = VideoCodec.av1
        } else {
            roomyRegions = 1
            roomyCodec = VideoCodec.hevc
        }

        return ExpectedOutcome(
            initialRegions: initialRegions,
            initialCodec: initialCodec,
            roomyRegions: roomyRegions,
            roomyCodec: roomyCodec
        )
    }

    static let allHostViewerPairs: [(HostKind, ViewerKind)] =
        HostKind.allCases.flatMap { h in ViewerKind.allCases.map { (h, $0) } }

    @Test(arguments: allHostViewerPairs)
    func exhaustivePairingMatrixAcrossAllColorModesAndLinkPhases(hostKind: HostKind, viewerKind: ViewerKind) {
        let modes: [ColorMode] = (hostKind.isOldRelease || viewerKind.isOldRelease)
            ? [.sRGB8]
            : [.sRGB8, .p3_8, .p3_10, .p3HDR10]

        for mode in modes {
            let width = 256, height = 256 // 4×4 = 16 tiles (`rows >= 4` for tandem split)
            let shown = Shown()
            let hostSide = DirectEnd()
            let viewerSide = DirectEnd()
            hostSide.peer = viewerSide
            viewerSide.peer = hostSide

            let host = HostEngine(
                width: width,
                height: height,
                transport: hostSide,
                videoEncoderFactory: { codec in
                    switch codec {
                    case VideoCodec.gsc4:
                        TaggedEncoder(codecID: codec, maker: .gsc4, allowStart: hostKind.gsc4AllowsStart)
                    case VideoCodec.av1:
                        TaggedEncoder(codecID: codec, maker: hostKind.av1Maker)
                    case VideoCodec.hevc:
                        TaggedEncoder(codecID: codec, maker: .hevc)
                    default:
                        nil
                    }
                },
                videoCodecPreference: hostKind.preference,
                videoAV1FromGlassAct: hostKind.av1FromGlassAct,
                colorMode: mode
            )
            if !hostKind.isOldRelease {
                host.extraHelloCaps |= WireCaps.highRefresh
            }
            host.tandemMinPixels = 0
            host.crispLANMotionGating = false
            host.assumeFastLinkForTests()

            let viewer = ViewerEngine(transport: viewerSide, videoDecoders: viewerKind.decoders(shown))
            if !viewerKind.isOldRelease {
                viewer.requestedColorCaps = mode.requiredCaps
                viewer.requestHighRefresh = true
            } else {
                viewer.requestHighRefresh = false
            }

            var clockUS: UInt64 = 1_000
            hostSide.onControl = { [weak host] d in host?.handleControl(d, nowUS: clockUS) }
            viewerSide.onControl = { [weak viewer] d in viewer?.handleControl(d, nowUS: clockUS) }
            viewerSide.onDatagram = { [weak viewer] d in viewer?.handleDatagram(d, nowUS: clockUS) }
            viewerSide.onVideo = { [weak viewer] d in viewer?.handleVideo(d, nowUS: clockUS) }

            host.start(nowUS: clockUS)
            #expect(host.state == .running && viewer.state == .running,
                    "handshake failed for (\(hostKind), \(viewerKind), \(mode))")

            let want = Self.expected(host: hostKind, viewer: viewerKind, mode: mode)

            // Phase A (`t = 0`, `!linkRoom.hasRoom`): drive 4 motion frames to form video region(s).
            var rng = SplitMix64(seed: 0x65C4_01)
            var frame = [UInt8](repeating: 255, count: width * height * 4)
            for tick in 0..<4 {
                for i in 0..<(width * height) {
                    let v = rng.next()
                    frame[i * 4] = UInt8(truncatingIfNeeded: v)
                    frame[i * 4 + 1] = UInt8(truncatingIfNeeded: v >> 8)
                    frame[i * 4 + 2] = UInt8(truncatingIfNeeded: v >> 16)
                    frame[i * 4 + 3] = mode.is10Bit ? 0xC0 : 0xFF
                }
                clockUS = UInt64(10_000 + tick * 8_333)
                frame.withUnsafeBytes {
                    host.encodeTick(frame: $0, bytesPerRow: width * 4, dirtyRects: nil,
                                    captureTimestampUS: clockUS, nowUS: clockUS)
                }
            }

            #expect(host.activeVideoRegionCount == want.initialRegions,
                    "t=0 regions for (\(hostKind), \(viewerKind), \(mode)): got \(host.activeVideoRegionCount), want \(want.initialRegions)")
            #expect(host.activeVideoCodec == want.initialCodec,
                    "t=0 codec for (\(hostKind), \(viewerKind), \(mode)): got \(String(describing: host.activeVideoCodec)), want \(want.initialCodec)")
            #expect(shown.refused.isEmpty, "decoder refused stream at t=0 for (\(hostKind), \(viewerKind), \(mode))")
            #expect(viewer.stats.videoDropped == 0)

            // Phase B (`t = 1 s`, `linkRoom.hasRoom`, >= 24 Mbit/s delivered): evaluate 1 Hz upgrade!
            clockUS = 1_050_000
            _ = host.linkRoom.noteSecond(
                deliveredBytesPerSecond: 3_000_000,
                recentCapacityBytesPerSecond: 3_000_000,
                reports: 1
            )
            host.upgradeRegionCodec(nowUS: clockUS)

            // Drive one more motion frame after upgrade so the upgraded region delivers and applies.
            for i in 0..<(width * height) {
                let v = rng.next()
                frame[i * 4] = UInt8(truncatingIfNeeded: v)
                frame[i * 4 + 1] = UInt8(truncatingIfNeeded: v >> 8)
                frame[i * 4 + 2] = UInt8(truncatingIfNeeded: v >> 16)
                frame[i * 4 + 3] = mode.is10Bit ? 0xC0 : 0xFF
            }
            clockUS = 1_066_667
            frame.withUnsafeBytes {
                host.encodeTick(frame: $0, bytesPerRow: width * 4, dirtyRects: nil,
                                captureTimestampUS: clockUS, nowUS: clockUS)
            }

            #expect(host.activeVideoRegionCount == want.roomyRegions,
                    "roomy regions for (\(hostKind), \(viewerKind), \(mode)): got \(host.activeVideoRegionCount), want \(want.roomyRegions)")
            #expect(host.activeVideoCodec == want.roomyCodec,
                    "roomy codec for (\(hostKind), \(viewerKind), \(mode)): got \(String(describing: host.activeVideoCodec)), want \(want.roomyCodec)")
            if hostKind == .newWorkingSetRefused && !mode.is10Bit
                && (viewerKind == .newGSC4AndAV1_HW || viewerKind == .newGSC4AndAV1_NoHW || viewerKind == .newGSC4Only) {
                #expect(host.gsc4UnavailableForCurrentGrid,
                        "refused GSC4.start must latch gsc4UnavailableForCurrentGrid on current grid")
            }
            #expect(shown.refused.isEmpty, "decoder refused stream after upgrade for (\(hostKind), \(viewerKind), \(mode))")
            #expect(shown.frames > 0)
            #expect(viewer.stats.videoDropped == 0,
                    "unexpected dropped video frames for (\(hostKind), \(viewerKind), \(mode))")
        }
    }

    @Test func twoHelloTenBitUpgradePreservesHostOfferedGSC4Capability() {
        let hostSide = DirectEnd()
        let viewerSide = DirectEnd()
        hostSide.peer = viewerSide
        viewerSide.peer = hostSide

        let shown = Shown()
        let viewer = ViewerEngine(
            transport: viewerSide,
            videoDecoders: ViewerKind.newGSC4AndAV1_HW.decoders(shown)
        )
        viewer.requestedColorCaps = ColorMode.p3HDR10.requiredCaps

        // 1. Initial 8-bit HELLO from Host advertises `videoGSC4` + 10-bit/HDR color capability.
        let hello8 = ControlMessage.hello(
            ver: WireVersion.current,
            width: 1920,
            height: 1080,
            tileSize: 64,
            pixfmt: PixelFormat.bgra8sRGB,
            caps: WireCaps.colorP3 | WireCaps.color10Bit | WireCaps.colorHDR
                | WireCaps.videoGSC4 | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct
                | WireCaps.videoAV1_10Bit | WireCaps.videoHEVC
        )
        viewer.handleControl(Data(hello8.encoded()), nowUS: 1_000)
        #expect(viewer.hostOfferedVideoCaps & WireCaps.videoGSC4 != 0)

        // 2. Host rebuilds into 10-bit HDR (`continueSession`) and sends second HELLO omitting `videoGSC4`.
        let hello10 = ControlMessage.hello(
            ver: WireVersion.current,
            width: 1920,
            height: 1080,
            tileSize: 64,
            pixfmt: ColorMode.p3HDR10.pixelFormat,
            caps: WireCaps.colorP3 | WireCaps.color10Bit | WireCaps.colorHDR
                | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct | WireCaps.videoAV1_10Bit | WireCaps.videoHEVC
        )
        viewer.handleControl(Data(hello10.encoded()), nowUS: 2_000)
        #expect(viewer.colorMode == .p3HDR10)
        #expect(viewer.hostOfferedVideoCaps & WireCaps.videoGSC4 != 0,
                "initial 8-bit HELLO's videoGSC4 advertisement must survive 10-bit second HELLO")
    }
}
