import Foundation
import Testing
import GlassActWire
@testable import GlassActCore
import GlassActTransport
import GlassActTestSupport

/// Thin-link delivery time-budget (`RESET_STREAM` two-rung recovery), `< 350 kbps`
/// Hybrid AV1 pacing & dissolve regime, and cursor-foveated lossless settle (§3.7, §4.6, §4.9).
@Suite struct ThinLinkRecoveryTests {
    /// Smooth photographic gradient so lossy VP8 beats LZ4 and lossless VP8L settles quickly in Debug.
    private static func paintPhotoRect(_ frame: inout TestFrame, x: Int, y: Int, w: Int, h: Int, phase: Int) {
        for row in y..<min(y + h, frame.height) {
            for col in x..<min(x + w, frame.width) {
                let o = (row * frame.width + col) * 4
                frame.bytes[o] = UInt8((col &* 5 &+ row &* 3 &+ phase &* 17) & 0xFF)
                frame.bytes[o + 1] = UInt8((col &* 3 &+ row &* 7 &+ phase &* 29) & 0xFF)
                frame.bytes[o + 2] = UInt8(((col ^ row) &+ phase &* 13) & 0xFF)
                frame.bytes[o + 3] = 255
            }
        }
    }

    /// Deterministic mock AV1 encoder with controllable normal-sync, compact-recovery-sync,
    /// and inter frame byte sizes so delivery time-budget transitions are exact and fast.
    private final class SizedVideoEncoder: VideoRegionEncoder {
        static let magic: UInt8 = 0xA7
        let codecID: UInt8
        let normalSyncBytes: Int
        let compactSyncBytes: Int
        let interBytes: Int
        private var width = 0
        private var height = 0
        private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
        private(set) var compactRecovery = false
        private(set) var compactSyncCount = 0
        private(set) var lastBitrateCap: Int?

        init(normalSyncBytes: Int, compactSyncBytes: Int, interBytes: Int = 1_500, codecID: UInt8 = VideoCodec.av1) {
            self.codecID = codecID
            self.normalSyncBytes = normalSyncBytes
            self.compactSyncBytes = compactSyncBytes
            self.interBytes = interBytes
        }

        func start(width: Int, height: Int,
                   onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
            self.width = width
            self.height = height
            self.onFrame = onFrame
            return true
        }

        func setBitrateCap(_ bitsPerSecond: Int?) {
            lastBitrateCap = bitsPerSecond
        }

        func setCompactSyncRecovery(_ on: Bool) {
            compactRecovery = on
        }

        func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
            guard let onFrame, bgra.count >= 4 else { return }
            let ultraThinCap = (lastBitrateCap ?? Int.max) <= HostEngine.ultraThinVideoCapBps
            let useCompact = forceSync && (compactRecovery || ultraThinCap)
            if forceSync && compactRecovery {
                compactRecovery = false
                compactSyncCount += 1
            }
            let targetBytes = max(16, forceSync ? (useCompact ? compactSyncBytes : normalSyncBytes) : interBytes)
            var payload = [UInt8](repeating: 0, count: targetBytes)
            payload[0] = Self.magic
            // Sample top-left pixel quantized to 5 bits so overlay diverges from exact BGRA until settle.
            payload[1] = bgra[0] & 0xF8
            payload[2] = bgra[1] & 0xF8
            payload[3] = bgra[2] & 0xF8
            onFrame(payload, forceSync, forceSync ? [1, 2, 3, 4] : nil)
        }

        func stop() {
            onFrame = nil
        }
    }

    private final class SizedVideoDecoder: VideoRegionDecoder {
        private var width = 0
        private var height = 0
        private var buffer: [UInt8] = []

        func start(codec: UInt8, config: [UInt8], width: Int, height: Int) -> Bool {
            guard codec == VideoCodec.av1, !config.isEmpty else { return false }
            self.width = width
            self.height = height
            buffer = [UInt8](repeating: 0, count: width * height * 4)
            return true
        }

        @discardableResult
        func decode(_ data: [UInt8], sync: Bool,
                    onPixels: (_ pixels: UnsafeRawBufferPointer, _ bytesPerRow: Int) -> Void) -> Bool {
            guard data.count >= 4, data[0] == SizedVideoEncoder.magic, width > 0, height > 0 else {
                return false
            }
            let b = data[1], g = data[2], r = data[3]
            for px in 0..<(width * height) {
                let off = px * 4
                buffer[off] = b
                buffer[off + 1] = g
                buffer[off + 2] = r
                buffer[off + 3] = 0xFF
            }
            let w = width
            buffer.withUnsafeBytes { raw in onPixels(raw, w * 4) }
            return true
        }

        func stop() {
            buffer = []
        }
    }

    @Test func oversizedColdStartSyncFrameTruncatesAndRecoversOnRung1() {
        var createdEncoders: [SizedVideoEncoder] = []
        var faults = FaultConfig()
        faults.dropPermille = 10
        faults.latencyMinUS = 75_000
        faults.latencyMaxUS = 100_000
        faults.seed = 42
        let h = Harness(
            width: 384, height: 384,
            faults: faults,
            video: true,
            hostCodecs: [VideoCodec.av1],
            viewerCodecs: [VideoCodec.av1],
            encoderFactory: { codec in
                guard codec == VideoCodec.av1 else { return nil }
                let enc = SizedVideoEncoder(normalSyncBytes: 260_000, compactSyncBytes: 14_000, interBytes: 1_800)
                createdEncoders.append(enc)
                return enc
            },
            decoderFactory: { SizedVideoDecoder() },
            hostAV1FromGlassAct: true,
            sendClock: true
        )
        // 200 kbps bottleneck with 2 s (50 KB) buffer.
        h.link.bottleneck = .init(bytesPerSecond: 25_000, bufferBytes: 50_000)

        Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 384, h: 384, phase: 1)
        h.encodeFrame()
        #expect(h.host.activeVideoRegionCount == 1)

        // Advance past the ~1.55 s delivery time budget: the 260 KB cold-start frame (~10.4 s at 200 kbps)
        // must be truncated via RESET_STREAM and replaced on Rung 1 by the 14 KB compact sync frame.
        h.run(untilUS: h.now + 1_800_000)
        #expect(h.host.stats.videoStreamAborts == 1)
        #expect(h.host.stats.videoRung1Recoveries == 1)
        #expect(h.host.stats.videoRung2Fallbacks == 0)
        #expect(createdEncoders.count >= 2 && createdEncoders[1].compactSyncCount == 1)
        #expect(h.host.videoRate.minRateBytesPerSecond == VideoRateController.hybridMinRate)
        #expect(h.host.videoRate.rate > 0 && h.host.videoRate.rate <= 25_000)

        // Let the compact Rung 1 sync frame finish draining (~750 ms, before the 200 ms post-drain
        // quiescence timer expires) and verify the Viewer applied it while Region 1 remains live.
        h.run(untilUS: h.now + 850_000)
        #expect(h.viewer.stats.videoFramesApplied >= 1)
        #expect(h.host.activeVideoRegionCount == 1)
        #expect(h.host.videoRecoveryRung == 0, "drained Rung 1 sync frame graduates recovery rung back to 0")

        // Drive 60 Hz motion for 0.6 s (36 ticks at 16.7 ms across all 36 tiles):
        // ultra-thin pacing (~72 ms interval) must coalesce to ~12–15 fps.
        let box = DirtyRect(x: 0, y: 0, width: 384, height: 384)
        for step in 2..<38 {
            Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 384, h: 384, phase: step)
            h.encodeFrame(dirtyRects: [box])
            h.run(untilUS: h.now + 16_667)
        }
        #expect(h.host.stats.videoPacingSkips >= 20,
                "60 Hz motion in < 350 kbps regime coalesces to ~12–15 fps (got \(h.host.stats.videoPacingSkips))")

        // Once motion stops and in-flight inter frames drain, ultra-thin quiescence (~200 ms) dissolves
        // well ahead of the standard 2.1 s quiet limit.
        h.run(untilUS: h.now + 600_000)
        #expect(h.host.activeVideoRegionCount == 0, "ultra-thin region dissolves promptly after ~200 ms quiet")

        // Settle the 36-tile canvas to byte-exact lossless (INV-8).
        #expect(h.settle(maxSimMS: 20_000))
        #expect(h.canvasMatchesFrame())
    }

    @Test func chokedRung1EscalatesToRung2LossyThenLosslessTileFallback() {
        var faults = FaultConfig()
        faults.latencyMinUS = 60_000
        faults.latencyMaxUS = 60_000
        faults.seed = 7
        let h = Harness(
            width: 384, height: 384,
            faults: faults,
            video: true,
            hostCodecs: [VideoCodec.av1],
            viewerCodecs: [VideoCodec.av1],
            encoderFactory: { codec in
                codec == VideoCodec.av1
                    ? SizedVideoEncoder(normalSyncBytes: 200_000, compactSyncBytes: 30_000, interBytes: 2_000)
                    : nil
            },
            decoderFactory: { SizedVideoDecoder() },
            hostAV1FromGlassAct: true,
            sendClock: true
        )
        // Severely choked 32 kbps (4 KB/s) shaper: even the 30 KB Rung 1 sync frame (~7.5 s) blows Rung 1's budget.
        h.link.bottleneck = .init(bytesPerSecond: 4_000, bufferBytes: 32_000)

        Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 384, h: 384, phase: 1)
        h.encodeFrame()
        h.run(untilUS: h.now + 1_700_000)
        #expect(h.host.stats.videoRung1Recoveries == 1)

        h.run(untilUS: h.now + 3_000_000)
        #expect(h.host.stats.videoRung2Fallbacks == 1)
        #expect(h.host.stats.videoStreamAborts == 2)
        #expect(h.host.videoRecoveryRung == 2)
        #expect(h.host.activeVideoRegionCount == 0, "Rung 2 dissolves video and falls back to tile datagrams")

        // Lift shaper while still inside Rung 2's 8 s video suppression: churning >= 32 tiles uses
        // transient lossy VP8 (`Opcode.webp`) first, then settles byte-exact once still.
        h.link.bottleneck = nil
        h.host.assumeFastLinkForTests()
        let churnRect = DirtyRect(x: 0, y: 0, width: 384, height: 384)
        for step in 2..<8 {
            Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 384, h: 384, phase: step * 11)
            h.encodeFrame(dirtyRects: [churnRect])
            h.run(untilUS: h.now + 40_000)
        }
        #expect(h.host.activeVideoRegionCount == 0, "video stays suppressed during Rung 2 hold window")
        #expect(h.host.stats.lossyTilesSent > 0, "Rung 2 suppression enables lossy VP8 tiles on churning regions")

        #expect(h.settle(maxSimMS: 15_000))
        #expect(h.canvasMatchesFrame())
    }

    @Test func exhaustedAbortCreditsSkipDirectlyToRung2WithoutReset() {
        var faults = FaultConfig()
        faults.latencyMinUS = 50_000
        faults.latencyMaxUS = 50_000
        faults.seed = 9
        let h = Harness(
            width: 384, height: 384,
            faults: faults,
            video: true,
            hostCodecs: [VideoCodec.av1],
            viewerCodecs: [VideoCodec.av1],
            encoderFactory: { _ in SizedVideoEncoder(normalSyncBytes: 240_000, compactSyncBytes: 15_000) },
            decoderFactory: { SizedVideoDecoder() },
            hostAV1FromGlassAct: true,
            sendClock: true
        )
        h.link.bottleneck = .init(bytesPerSecond: 20_000, bufferBytes: 48_000)
        h.link.maxVideoAborts = 0

        Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 384, h: 384, phase: 1)
        h.encodeFrame()
        h.run(untilUS: h.now + 1_800_000)

        #expect(h.host.stats.videoStreamAborts == 0)
        #expect(h.host.stats.videoRung1Recoveries == 0)
        #expect(h.host.stats.videoRung2Fallbacks == 1)
        #expect(h.host.activeVideoRegionCount == 0)
    }

    @Test func cursorFoveatedOwedTilesSettlePointerNeighborhoodFirst() {
        // 1. Direct TileLedger fovea ordering check on a 16×12 grid (192 tiles).
        let grid = TileGrid(width: 1024, height: 768)
        var ledger = TileLedger(count: grid.count)
        for idx in 0..<grid.count {
            ledger.scheduleRepaint(idx)
        }
        let cursorCol = 12, cursorRow = 9, radius = 2
        var firstPopped: [Int] = []
        _ = ledger.popOwedAround(col: cursorCol, row: cursorRow, cols: grid.cols, rows: grid.rows,
                                 radius: radius, limit: 25, skip: { _ in false }, drop: { _ in false },
                                 into: { firstPopped.append($0) })
        #expect(firstPopped.count == 25)
        for idx in firstPopped {
            let col = idx % grid.cols
            let row = idx / grid.cols
            #expect(abs(col - cursorCol) <= radius && abs(row - cursorRow) <= radius,
                    "expected cursor-fovea tile near (\(cursorCol),\(cursorRow)), got (\(col),\(row))")
        }
        // Remaining tiles drain cleanly in row-major order with zero stranding.
        var remaining = 0
        _ = ledger.popOwed(limit: grid.count, from: 0, skip: { _ in false }, drop: { _ in false },
                           into: { _ in remaining += 1 })
        #expect(firstPopped.count + remaining == grid.count)

        // 2. End-to-end HostEngine cursor update + settle + INV-10 idle silence.
        let h = Harness(width: 512, height: 384, video: false)
        h.host.rateLimit = .capped(bytesPerSecond: 25_000)
        h.host.coldStartKeyframes = false
        h.host.publishCursor(x: 6 * 64 + 16, y: 4 * 64 + 16, visible: true)
        #expect(h.host.cursorTile?.col == 6 && h.host.cursorTile?.row == 4)

        Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 512, h: 384, phase: 3)
        h.encodeFrame()
        #expect(h.settle(maxSimMS: 15_000))
        #expect(h.canvasMatchesFrame())

        // INV-10: once settled, idle screen sends 0 datagrams and 0 video bytes.
        let dgramsBefore = h.host.stats.datagramsSent
        let videoBefore = h.host.stats.videoBytesSent
        h.encodeFrame(dirtyRects: [])
        h.run(untilUS: h.now + 500_000)
        #expect(h.host.stats.datagramsSent == dgramsBefore)
        #expect(h.host.stats.videoBytesSent == videoBefore)
    }

    @Test func ultraThinRateControllersClearPreAbortHistoryAndScaleBurstFloor() {
        var vrc = VideoRateController()
        vrc.minRateBytesPerSecond = VideoRateController.hybridMinRate
        // Simulate pre-abort oversized burst + bloated queue samples.
        vrc.noteHanded(300_000)
        _ = vrc.observe(nowUS: 250_000, backlogBytes: 250_000, networkQueueUS: 1_500_000,
                        freshQueueUS: 1_500_000, linkCapacity: 0)
        // Clamp to a 200 kbps (25 KB/s) drain measurement after RESET_STREAM.
        vrc.clampToMeasuredDrain(bytesPerSecond: 25_000, nowUS: 1_550_000)
        let clampedRate = vrc.rate
        #expect(clampedRate >= VideoRateController.hybridMinRate && clampedRate <= 25_000)

        // Immediately after backoffHoldUS (350 ms later) with 0 new offered bytes, stale pre-abort
        // queue readings must NOT trigger a second 0.5× backoff down to the 80 kbps floor.
        _ = vrc.observe(nowUS: 1_900_000, backlogBytes: 0, networkQueueUS: 400_000,
                        freshQueueUS: 400_000, linkCapacity: 25_000)
        #expect(vrc.rate == clampedRate, "pre-abort ring history was cleared; idle post-abort window must not double-cut")

        var gov = SendGovernor()
        gov.clampToMeasuredDrain(bytesPerSecond: 20_000, nowUS: 1_000_000)
        #expect(gov.autoRate >= SendGovernor.minAutoRate && gov.autoRate <= 20_000)
        // Learn ~2 KB compressed tiles; bucketCapacity scales below 16 KB to prevent multi-packet queue spikes.
        for _ in 0..<40 {
            gov.settle(batchBytes: 2_000, tilesSent: 1)
        }
        #expect(gov.bucketCapacity(.auto) < SendGovernor.minBucket)
        #expect(gov.bucketCapacity(.auto) >= gov.admissionEstimate)
    }

    /// A 24 Mbit/s LAN that stops carrying video for ~2 s mid-session.
    private func stalledLAN(width: Int = 384, height: Int = 384, baseApple7: Bool = false,
                            codecs: [UInt8] = [VideoCodec.av1]) -> (h: Harness, encoders: () -> [SizedVideoEncoder], recoveries: () -> [HostEngine.VideoRecovery]) {
        final class Log { var encoders: [SizedVideoEncoder] = []; var recoveries: [HostEngine.VideoRecovery] = [] }
        let log = Log()
        var faults = FaultConfig()
        faults.latencyMinUS = 1_000
        faults.latencyMaxUS = 2_000
        faults.seed = 7
        let h = Harness(
            width: width, height: height, faults: faults, video: true,
            hostCodecs: codecs, viewerCodecs: codecs,
            encoderFactory: { codec in
                guard codecs.contains(codec) else { return nil }
                let enc = SizedVideoEncoder(normalSyncBytes: 120_000, compactSyncBytes: 14_000, interBytes: 25_000,
                                            codecID: codec)
                log.encoders.append(enc)
                return enc
            },
            decoderFactory: { SizedVideoDecoder() },
            hostAV1FromGlassAct: true, sendClock: true)
        h.host.crispLANMotionGating = false
        h.host.hostIsBaseApple7GPU = baseApple7
        h.host.onVideoRecovery = { log.recoveries.append($0) }
        h.link.bottleneck = .init(bytesPerSecond: 3_000_000, bufferBytes: 150_000)
        return (h, { log.encoders }, { log.recoveries })
    }

    private func move(_ h: Harness, frames: Int, phase: Int, until stop: () -> Bool = { false }) {
        let box = DirtyRect(x: 0, y: 0, width: 384, height: 384)
        for step in 0..<frames where !stop() {
            Self.paintPhotoRect(&h.frame, x: 0, y: 0, w: 384, h: 384, phase: phase + step)
            h.encodeFrame(dirtyRects: [box])
            h.run(untilUS: h.now + 16_667)
        }
    }

    /// The stall's own drain (~0) must not become the session's rate, nor its picture a compact one.
    @Test func stallOnAProvenLANRestartsAtFullQuality() throws {
        let (h, encoders, recoveries) = stalledLAN()
        move(h, frames: 240, phase: 1)
        #expect(recoveries().isEmpty)
        h.link.bottleneck = .init(bytesPerSecond: 20_000, bufferBytes: 3_000)
        move(h, frames: 240, phase: 300, until: { !recoveries().isEmpty })
        let recovery = try #require(recoveries().first)
        h.link.bottleneck = .init(bytesPerSecond: 3_000_000, bufferBytes: 150_000)

        #expect(recovery.action == .restart)
        #expect(recovery.drainedRate < HostEngine.videoDeliveryAbortMaxDrainBytesPerSecond)
        #expect(recovery.provenRate >= HostEngine.videoStallRestartMinBytesPerSecond)
        #expect(h.host.videoRecoveryRung == 0)
        #expect(h.host.stats.videoStallRestarts == 1 && h.host.stats.videoRung1Recoveries == 0)
        #expect(encoders().reduce(0) { $0 + $1.compactSyncCount } == 0)
        #expect(h.host.videoRate.rate >= recovery.provenRate / 4)
        #expect(h.host.governor.autoRate >= recovery.provenRate / 4)

        let applied = h.viewer.stats.videoFramesApplied
        move(h, frames: 60, phase: 700)
        #expect(h.viewer.stats.videoFramesApplied > applied)
        #expect(recoveries().count == 1)
        #expect(h.settle(maxSimMS: 20_000))
    }

    /// Reading quietly for longer than the short window must not forget what the path carried.
    @Test func stallAfterAQuietSpellStillRestarts() throws {
        let (h, _, recoveries) = stalledLAN()
        move(h, frames: 240, phase: 1)
        h.run(untilUS: h.now + 20_000_000)
        h.link.bottleneck = .init(bytesPerSecond: 5_000, bufferBytes: 150_000)
        move(h, frames: 240, phase: 300, until: { !recoveries().isEmpty })
        #expect(try #require(recoveries().first).action == .restart)
    }

    /// A base M1 on hardware HEVC keeps it through a stall (the compact rung swaps it for GSC4,
    /// and nothing brings HEVC back).
    @Test(arguments: [true, false]) func baseApple7KeepsHEVCThroughAStallOnAProvenLAN(restarts: Bool) throws {
        let (h, _, recoveries) = stalledLAN(width: 2240, height: 2048, baseApple7: true,
                                            codecs: [VideoCodec.gsc4, VideoCodec.hevc])
        h.host.restartsStalledVideo = restarts
        // Fast enough that nothing queues: no capacity reading, as on the live Mac.
        h.link.bottleneck = .init(bytesPerSecond: 60_000_000, bufferBytes: 1_000_000)
        move(h, frames: 240, phase: 1)
        #expect(h.host.activeVideoCodec == VideoCodec.hevc && h.host.linkCapacityBytesPerSecond == 0)
        h.link.bottleneck = .init(bytesPerSecond: 20_000, bufferBytes: 3_000)
        move(h, frames: 240, phase: 300, until: { !recoveries().isEmpty })
        #expect(try #require(recoveries().first).codec == VideoCodec.hevc)
        #expect(h.host.activeVideoCodec == (restarts ? VideoCodec.hevc : VideoCodec.gsc4))
    }

    /// A LAN that stays thin proves nothing after the restart: the compact rung follows.
    @Test func lanThatStaysThinStillReachesTheCompactRung() {
        let (h, _, recoveries) = stalledLAN()
        move(h, frames: 240, phase: 1)
        h.link.bottleneck = .init(bytesPerSecond: 20_000, bufferBytes: 3_000)
        move(h, frames: 600, phase: 300, until: { recoveries().count >= 2 })
        #expect(recoveries().map(\.action) == [.restart, .compactSync])
        #expect(h.host.stats.videoRung1Recoveries == 1)
    }

    @Test func sparseAppLimitedStreamingAndDissolveReformDoNotFalseTripRung1() {
        ///Controllable transport exposing `tracksVideoInFlight = true`, `canAbortVideoStream = true`,
        /// `videoBacklogBytes = 0`, controllable `videoInFlightBytes`, and a `2.6 ms` LAN `transportRTT`.
        final class LANFlightTransport: GlassActTransport, @unchecked Sendable {
            var maxDatagramSize: Int { 1200 }
            var videoBacklogBytes = 0
            var videoInFlightBytes = 0
            var tracksVideoInFlight: Bool { true }
            var canAbortVideoStream: Bool { true }
            var transportRTT: (smoothedUS: UInt64, minUS: UInt64)? = (3_200, 2_600)
            var aborts = 0
            var onControl: ((Data) -> Void)?
            var onDatagram: ((Data) -> Void)?
            var onVideo: ((Data) -> Void)?
            var onState: ((TransportState) -> Void)?
            func sendControl(_ data: Data) {}
            func sendDatagram(_ data: Data) {}
            func sendVideo(_ data: Data) {
                videoInFlightBytes += data.count
            }
            func abortVideoStream() {
                aborts += 1
                videoInFlightBytes = 0
                videoBacklogBytes = 0
            }
        }

        /// Deferred async encoder so we can tick `2–4 ms` after `formRegion` before Frame 0 delivers.
        final class DeferredEncoder: VideoRegionEncoder {
            let codecID: UInt8 = VideoCodec.gsc4
            var deferDelivery = false
            private var onFrame: (([UInt8], Bool, [UInt8]?) -> Void)?
            private var pending: [(bytes: Int, sync: Bool)] = []

            func start(width: Int, height: Int,
                       onFrame: @escaping ([UInt8], Bool, [UInt8]?) -> Void) -> Bool {
                self.onFrame = onFrame
                self.pending.removeAll()
                return true
            }

            func encode(bgra: UnsafeRawBufferPointer, forceSync: Bool, timeUS: UInt64) {
                let size = forceSync ? 45_000 : 400 // ~80 Kbps at 25 fps
                if deferDelivery {
                    pending.append((size, forceSync))
                } else {
                    deliver(bytes: size, sync: forceSync)
                }
            }

            func flushOne() {
                guard !pending.isEmpty else { return }
                let next = pending.removeFirst()
                deliver(bytes: next.bytes, sync: next.sync)
            }

            private func deliver(bytes: Int, sync: Bool) {
                let cfg: [UInt8]? = sync ? [0x47, 0x53, 0x43, 0x34, 1, 8, 1, 0] : nil
                onFrame?([UInt8](repeating: 0x42, count: bytes), sync, cfg)
            }

            func stop() {
                onFrame = nil
                pending.removeAll()
            }
        }

        let transport = LANFlightTransport()
        let encoder = DeferredEncoder()
        let host = HostEngine(
            width: 384,
            height: 384,
            transport: transport,
            videoEncoderFactory: { $0 == VideoCodec.gsc4 ? encoder : nil },
            videoCodecPreference: [VideoCodec.gsc4]
        )
        host.crispLANMotionGating = false
        var now: UInt64 = 100_000
        host.start(nowUS: now)
        let helloOK = ControlMessage.helloOK(
            ver: WireVersion.current,
            caps: WireCaps.videoGSC4 | WireCaps.videoHEVC,
            geoMode: 0, geoWidth: 384, geoHeight: 384, geoScale: 1
        ).encoded()
        host.handleControl(Data(helloOK), nowUS: now)

        // 1. Form initial GSC4 region on a 2.6 ms LAN; Frame 0 (45 KB) drains in 3 ms, followed by
        //    sparse 25 fps `400 B` UI inter frames (`10 KB/s = 80 Kbps < 125 KB/s`) where 1 packet
        //    (`400 B`) lingers in flight across > 1.6 s with `videoBacklogBytes == 0`.
        var frame = TestFrame(width: 384, height: 384)
        Self.paintPhotoRect(&frame, x: 0, y: 0, w: 384, h: 384, phase: 1)
        frame.encode(host: host, dirtyRects: nil, nowUS: now)
        #expect(host.activeVideoRegionCount == 1)
        now += 3_000
        transport.videoInFlightBytes = 0 // Frame 0 ACKed in 3 ms on LAN
        host.tick(nowUS: now)

        let tile0 = DirtyRect(x: 0, y: 0, width: 64, height: 64)
        for step in 0..<45 { // 1.8 s at 25 fps (40 ms/frame, 400 B/frame = 10 KB/s)
            now += 40_000
            Self.paintPhotoRect(&frame, x: 0, y: 0, w: 64, h: 64, phase: step + 2)
            frame.encode(host: host, dirtyRects: [tile0], nowUS: now)
            // Keep 800 B unacked (`videoBacklogBytes == 0`) so flight never hits exact 0.
            transport.videoInFlightBytes = 800
            host.tick(nowUS: now)
        }
        #expect(host.stats.videoRung1Recoveries == 0,
                "sparse 80 Kbps app-limited UI streaming on a 2.6 ms LAN must never trip Rung 1")
        #expect(transport.aborts == 0)

        // 2. Dissolve region (`VIDEO_STOP` leaves 200 B in flight across 3.0 s of idle screen),
        //    then re-form a new region with async Frame 0 still encoding on GPU: ticking `3 ms`
        //    into the new region must NOT inherit stale `videoFlightStartUS` and trip Rung 1!
        host.dissolveRegion(nowUS: now)
        #expect(host.activeVideoRegionCount == 0)
        transport.videoInFlightBytes = 200 // unacked VIDEO_STOP / residual bytes
        for step in 1...3 {
            now += 1_000_000
            frame.encode(host: host, dirtyRects: [], nowUS: now + UInt64(step))
        }

        encoder.deferDelivery = true
        let fullBox = DirtyRect(x: 0, y: 0, width: 384, height: 384)
        now += 16_667
        Self.paintPhotoRect(&frame, x: 0, y: 0, w: 384, h: 384, phase: 99)
        frame.encode(host: host, dirtyRects: [fullBox], nowUS: now)
        #expect(host.activeVideoRegionCount == 1)

        // Tick 3 ms after `formRegion` BEFORE Frame 0 finishes encoding on `workerQueue`!
        now += 3_000
        host.tick(nowUS: now)
        #expect(host.stats.videoRung1Recoveries == 0,
                "ticking 3 ms after formRegion must not trip Rung 1 from prior VIDEO_STOP flight timestamp")
        #expect(transport.aborts == 0)

        encoder.flushOne()
        #expect(host.stats.videoRung1Recoveries == 0)

        // 3. Transient single-frame Mach XPC `videoBacklogBytes > 0` (`4 KB..48 KB` while 1 frame
        //    crosses `XPCHostTransport` to `HostNetworkService.xpc`) during sparse `< 125 KB/s`
        //    UI streaming or on an uncongested `< 10 ms` LAN must NEVER false-trip Rung 1 (`q = 63`)
        //    or clamp `videoRate` / `SendGovernor`.
        encoder.deferDelivery = false
        now += 3_000
        transport.videoInFlightBytes = 0
        transport.videoBacklogBytes = 0
        host.tick(nowUS: now)
        let rateBeforeXPC = host.videoRate.rate
        let govBeforeXPC = host.governor.autoRate
        for step in 0..<50 { // 2.0 s (> 1.6 s delivery budget) with transient 8 KB XPC backlog on every tick
            now += 40_000
            Self.paintPhotoRect(&frame, x: 0, y: 0, w: 64, h: 64, phase: step + 200)
            frame.encode(host: host, dirtyRects: [tile0], nowUS: now)
            transport.videoInFlightBytes = 8_400
            transport.videoBacklogBytes = 8_000
            host.tick(nowUS: now)
        }
        #expect(host.stats.videoRung1Recoveries == 0,
                "transient single-frame Mach XPC videoBacklogBytes on a LAN must not false-trip Rung 1")
        #expect(transport.aborts == 0)
        #expect(host.videoRate.rate >= rateBeforeXPC)
        #expect(host.governor.autoRate >= govBeforeXPC)
    }
}
