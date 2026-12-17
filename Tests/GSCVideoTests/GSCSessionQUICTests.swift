import Foundation
import GlassActAV1Decode
import GlassActCodec
@testable import GlassActCore
@testable import GlassActGSCDecode
import GlassActGSCVideo
import GlassActHybridVideo
import GlassActSession
import GlassActSync
import GlassActTestSupport
import GlassActTransport
import GlassActWire
import Metal
import Testing

/// End-to-end real-QUIC loopback session test for Stage 5D (`HostVideoEncoders` + `QUICServer` ↔
/// `ViewerSession` + `ViewerVideoDecoders.glassAct(av1: true, gsc4: true)`):
/// - Verifies `ViewerSession.hostSupportsGSC4() == true` over real TLS/QUIC `HELLO` / `HELLO_OK`.
/// - Verifies `t = 0` thin-link protection starts motion on single-region `AV1` (yielding 2-region
///   tandem) and upgrades live in place (`1 → 1`) via `upgradeRegionCodec` to 8-bit 4:4:4 `GSC4`
///   once `linkRoom` proves `>= 6 Mbit/s`.
/// - Exercises both native zero-copy 3-buffer `BGRA8` `IOSurface` Metal presentation (`true`) and
///   CPU fallback decoding (`false`) over real QUIC, plus byte-exact lossless dissolve settle.
@Suite(.serialized, .tags(.quic), .notInFastLane,
       .enabled(if: HostVideoEncoders.gsc4Available && HostVideoEncoders.glassActAvailable,
                "needs an Apple-silicon Metal 3.1 GPU"))
struct GSCSessionQUICTests {
    static let width = 640, height = 384

    static func paint(_ frame: inout [UInt8], step: Int) {
        let w = width
        frame.withUnsafeMutableBufferPointer { p in
            for y in 0..<height {
                for x in 0..<w {
                    let i = (y * w + x) * 4
                    let stripe = (x + step * 11) % 128 < 20
                    let textEdge = ((x + y + step * 3) % 17 == 0)
                    if stripe {
                        p[i] = 32
                        p[i + 1] = 220
                        p[i + 2] = 250
                    } else if textEdge {
                        p[i] = 240
                        p[i + 1] = 24
                        p[i + 2] = 200
                    } else {
                        p[i] = UInt8(truncatingIfNeeded: x &+ step &* 5)
                        p[i + 1] = UInt8(truncatingIfNeeded: y &* 2 &+ step)
                        p[i + 2] = UInt8(truncatingIfNeeded: (x ^ y) &+ step &* 7)
                    }
                    p[i + 3] = 255
                }
            }
        }
    }

    static func waitUntil(_ seconds: Double, _ condition: () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if condition() { return true }
            Thread.sleep(forTimeInterval: 0.015)
        }
        return condition()
    }

    @Test(arguments: [true, false])
    func hostAndViewerSessionUpgradeLiveToGSC4AndSettleExact(nativeMetalDecode: Bool) throws {
        if nativeMetalDecode && MetalCanvasRenderer.device == nil { return }

        // Warm both GPU encoder pipelines at launch, mirroring `HostVideoEncoderSuite.glassAct()`.
        HostVideoEncoders.prepare(.glassAct, gsc4: .glassAct)
        try #require(Self.waitUntil(180) {
            HybridRegionEncoder.isReady && GSCRegionEncoder.isReady
        })

        let dir = FileManager.default.temporaryDirectory
            .appending(path: "glassact-gsc4-quic-\(UInt64.random(in: 0...UInt64.max))")
        defer { try? FileManager.default.removeItem(at: dir) }
        let hostID = try QUICIdentity.loadOrCreate(directory: dir, name: "host", commonName: "glassact-host")
        let hostFP = try QUICIdentity.fingerprint(of: hostID)
        let viewerID = try QUICIdentity.loadOrCreate(directory: dir, name: "viewer", commonName: "glassact-viewer")

        let serverQueue = DispatchQueue(label: "test.gsc4.quic.server")
        let server = try QUICServer(port: 0, identity: hostID, queue: serverQueue, authorizeViewer: { _ in true })
        let listening = DispatchSemaphore(value: 0)
        server.onReady = { listening.signal() }

        final class HostHolder: @unchecked Sendable {
            var engine: HostEngine?
            var transport: QUICTransport?
        }
        let holder = HostHolder()

        server.onTransport = { transport in
            let encoders = HostVideoEncoders(choice: .glassAct, gsc4: .glassAct, callbackQueue: serverQueue)
            let engine = HostEngine(
                width: Self.width,
                height: Self.height,
                transport: transport,
                videoEncoderFactory: { encoders.encoder(forCodec: $0) },
                videoCodecPreference: encoders.preference,
                videoAV1FromGlassAct: encoders.av1FromGlassAct,
                colorMode: .p3_8,
                clock: { MonotonicClock.nowUS }
            )
            engine.extraHelloCaps |= WireCaps.highRefresh
            engine.tandemMinPixels = 0
            engine.crispLANMotionGating = false
            holder.engine = engine
            holder.transport = transport
            transport.onControl = { engine.handleControl($0, nowUS: MonotonicClock.nowUS) }
            transport.onVideoReset = { engine.videoChannelReset() }
            transport.start()
            engine.start(nowUS: MonotonicClock.nowUS)
        }
        server.start()
        try #require(listening.wait(timeout: .now() + 5) == .success)
        let port = try #require(server.port)

        let baseDecoders = ViewerVideoDecoders.glassAct(av1: true, gsc4: true)
        let gscDecodersBox = Mutex<[GSCRegionDecoder]>([])
        let viewerDecoders: ViewerVideoDecoders
        if nativeMetalDecode {
            viewerDecoders = ViewerVideoDecoders(
                caps: baseDecoders.caps,
                capsForSize: { baseDecoders.caps(forWidth: $0, height: $1) },
                decoder: { codec in
                    let d = baseDecoders.decoder(forCodec: codec)
                    if let gsc = d as? GSCRegionDecoder {
                        gscDecodersBox.withLock { $0.append(gsc) }
                    }
                    return d
                }
            )
        } else {
            // Exercise CPU fallback `GSCRegionDecoder(backend: .cpu)` over real QUIC against
            // real GPU `GSCRegionEncoder` bitstreams.
            viewerDecoders = ViewerVideoDecoders(
                caps: baseDecoders.caps,
                capsForSize: { baseDecoders.caps(forWidth: $0, height: $1) },
                decoder: { codec in
                    if codec == VideoCodec.gsc4 {
                        let cpu = GSCRegionDecoder(backend: .cpu)
                        gscDecodersBox.withLock { $0.append(cpu) }
                        return cpu
                    }
                    return baseDecoders.decoder(forCodec: codec)
                }
            )
        }

        let session = ViewerSession(
            host: "127.0.0.1",
            port: port,
            fingerprint: hostFP,
            identity: viewerID,
            datagramPort: server.datagramPort,
            options: .init(
                cursorMetadata: true,
                video: true,
                videoDecoders: viewerDecoders,
                deviceName: "Test Viewer",
                requestedColorCaps: WireCaps.colorP3
            )
        )
        if nativeMetalDecode {
            session.queue.sync {
                session.engine.enableNativeVideo(on: session.queue)
            }
        }
        session.start()
        defer {
            session.stop()
            serverQueue.sync { holder.transport?.cancel() }
            server.cancel()
        }

        // 1. Handshake completes over real QUIC; Host advertises `videoGSC4` and negotiates
        //    `[GSC4, AV1, HEVC]` in 8-bit Display P3.
        try #require(Self.waitUntil(10) {
            serverQueue.sync { holder.engine?.state == .running }
                && session.queue.sync { session.engine.state == .running }
        })
        let host = try #require(serverQueue.sync { holder.engine })
        #expect(session.hostSupportsGSC4(), "ViewerSession must observe Host's WireCaps.videoGSC4")
        #expect(serverQueue.sync { host.negotiatedVideoCodecs } == [VideoCodec.gsc4, VideoCodec.av1, VideoCodec.hevc])

        var frame = [UInt8](repeating: 0, count: Self.width * Self.height * 4)
        var step = 0
        func stepHost(moving: Bool) {
            if moving {
                step += 1
                Self.paint(&frame, step: step)
            }
            serverQueue.sync {
                let now = MonotonicClock.nowUS
                frame.withUnsafeBytes {
                    host.encodeTick(frame: $0, bytesPerRow: Self.width * 4, dirtyRects: nil,
                                    captureTimestampUS: now, nowUS: now)
                }
                host.tick(nowUS: now)
            }
            Thread.sleep(forTimeInterval: 0.016)
        }

        // 2. Before `linkRoom.hasRoom`, motion forms on single-region AV1 (yielding 2-region tandem
        //    so the `1 → 1` GSC4 upgrade remains open).
        var sawInitialAV1 = false
        let formDeadline = Date().addingTimeInterval(8)
        while Date() < formDeadline && !sawInitialAV1 {
            stepHost(moving: true)
            sawInitialAV1 = serverQueue.sync {
                host.activeVideoRegionCount == 1 && !host.isVideoTandem && host.activeVideoCodec == VideoCodec.av1
            }
        }
        #expect(sawInitialAV1, "motion before linkRoom must start on single-region AV1 without tandem")

        // 3. Prove >= 6 Mbit/s link room and trigger the 1 Hz live `1 → 1` upgrade to `VideoCodec.gsc4`.
        serverQueue.sync {
            _ = host.linkRoom.noteSecond(
                deliveredBytesPerSecond: LinkRoomPolicy.roomyBitsPerSecond / 8,
                recentCapacityBytesPerSecond: 0,
                reports: 1
            )
            host.upgradeRegionCodec(nowUS: MonotonicClock.nowUS)
        }
        #expect(serverQueue.sync { host.activeVideoCodec == VideoCodec.gsc4 && host.stats.videoCodecUpgrades >= 1 })

        // 4. Stream live `GSC4` motion frames over QUIC and verify presentation + zero drops.
        let renderer = nativeMetalDecode
            ? MetalCanvasRenderer(grid: TileGrid(width: Self.width, height: Self.height), colorMode: .p3_8)
            : nil
        var sawNativeZeroCopy = false
        let baseApplied = session.queue.sync { session.engine.stats.videoFramesApplied }
        let streamDeadline = Date().addingTimeInterval(20)
        while Date() < streamDeadline {
            stepHost(moving: true)
            let done = session.queue.sync { () -> Bool in
                if let renderer, session.engine.activeVideoCodec == VideoCodec.gsc4 {
                    if renderer.prepare(from: session.engine) == .ready, renderer.hasNativeVideo {
                        let zeroCopy = session.engine.withMetalSources { _, overlay, n0, n1, _ in
                            overlay == nil && n0?.isBGRA == true && n1 == nil
                        }
                        if zeroCopy == true { sawNativeZeroCopy = true }
                    }
                }
                return session.engine.activeVideoCodec == VideoCodec.gsc4
                    && session.engine.stats.videoFramesApplied >= baseApplied + 15
            }
            if done && (!nativeMetalDecode || sawNativeZeroCopy) { break }
        }

        #expect(session.queue.sync { session.engine.activeVideoCodec } == VideoCodec.gsc4)
        let totalApplied = session.queue.sync { session.engine.stats.videoFramesApplied }
        #expect(totalApplied >= baseApplied + 15, "applied \(totalApplied - baseApplied) GSC4 frames over QUIC")
        #expect(session.queue.sync { session.engine.stats.videoDropped } == 0)
        #expect(session.queue.sync { session.engine.stats.videoDecodeFailures } == 0)

        let gscDecoders = gscDecodersBox.withLock { $0 }
        #expect(gscDecoders.count == 1)
        if let gscDec = gscDecoders.first {
            if nativeMetalDecode {
                #expect(gscDec.isUsingMetal)
                #expect(sawNativeZeroCopy, "MetalCanvasRenderer must composite zero-copy BGRA8 IOSurface")
                #expect(gscDec.activeNativePoolSurfaceCount <= GSCRegionDecoder.nativePoolBufferCount)
            } else {
                #expect(!gscDec.isUsingMetal)
            }
        }

        // 5. Quiescence dissolves the GSC4 region and repaints lossless tiles byte-exact (INV-8).
        var settledExact = false
        let settleDeadline = Date().addingTimeInterval(20)
        while Date() < settleDeadline && !settledExact {
            stepHost(moving: false)
            settledExact = serverQueue.sync { host.activeVideoRegionCount == 0 }
                && session.queue.sync {
                    session.engine.overlayVisibleTileCount == 0
                        && session.engine.withCanvas { canvas in
                            frame.withUnsafeBytes {
                                canvas.count == $0.count
                                    && memcmp(canvas.baseAddress, $0.baseAddress, $0.count) == 0
                            }
                        } == true
                }
        }
        #expect(settledExact, "canvas must settle byte-exact once GSC4 motion stops")
    }
}
