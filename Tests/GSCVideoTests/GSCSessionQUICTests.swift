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
/// - Verifies `t = 0` motion forms immediately on single-region 8-bit 4:4:4 `GSC4` (`VideoCodec.gsc4`)
///   without waiting for `LinkRoomPolicy.hasRoom`.
/// - Exercises both native zero-copy 3-buffer `BGRA8` `IOSurface` Metal presentation (`true`) and
///   CPU fallback decoding (`false`) over real QUIC, persistent in-stream `q = 1` bit-exact settle
///   (`INV-8`, `0 B/s` `INV-10` at idle), and explicit dissolve canvas repaint.
@Suite(.serialized, .usesSharedSessionPool, .tags(.quic), .notInFastLane,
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

    static func presentedMatches(_ engine: ViewerEngine, expected: [UInt8]) -> Bool {
        guard let grid = engine.grid else { return false }
        return engine.withPresentSources { canvas, overlay, showsOverlay in
            expected.withUnsafeBytes { exp -> Bool in
                guard canvas.count == exp.count,
                      let expBase = exp.baseAddress?.assumingMemoryBound(to: UInt8.self),
                      let canvasBase = canvas.baseAddress?.assumingMemoryBound(to: UInt8.self)
                else { return false }
                guard let overlayBase = overlay?.baseAddress?.assumingMemoryBound(to: UInt8.self) else {
                    return memcmp(canvasBase, expBase, exp.count) == 0
                }
                if engine.overlayVisibleTileCount == grid.count {
                    return memcmp(overlayBase, expBase, exp.count) == 0
                }
                let rowBytes = grid.width * 4
                for idx in 0..<grid.count {
                    let (x0, y0, tw, th) = grid.rect(of: idx)
                    let shownBase = showsOverlay(idx) ? overlayBase : canvasBase
                    let spanBytes = tw * 4
                    for r in 0..<th {
                        let off = (y0 + r) * rowBytes + x0 * 4
                        if memcmp(shownBase + off, expBase + off, spanBytes) != 0 {
                            return false
                        }
                    }
                }
                return true
            }
        } == true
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

        // 2. Motion forms immediately on single-region `VideoCodec.gsc4` (yielding 2-region tandem
        //    without waiting for `linkRoom.hasRoom`).
        var sawImmediateGSC4 = false
        let formDeadline = Date().addingTimeInterval(8)
        while Date() < formDeadline && !sawImmediateGSC4 {
            stepHost(moving: true)
            sawImmediateGSC4 = serverQueue.sync {
                host.activeVideoRegionCount == 1 && !host.isVideoTandem && host.activeVideoCodec == VideoCodec.gsc4
            }
        }
        #expect(sawImmediateGSC4, "motion must start immediately on single-region GSC4 without waiting for linkRoom")
        #expect(serverQueue.sync { host.stats.videoCodecUpgrades == 0 })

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

        // 5. Quiescence keeps single-region GSC4 pinned and settles in-stream at `q = 1`
        //    (`sb_non_exact == 0`, `INV-8`), with 0 B/s on subsequent idle ticks (`INV-10`),
        //    before an explicit `dissolveRegion` repaints `ViewerEngine.canvas` byte-exact.
        var settledPersistent = false
        let settleDeadline = Date().addingTimeInterval(20)
        while Date() < settleDeadline && !settledPersistent {
            stepHost(moving: false)
            let hostState = serverQueue.sync {
                (active: host.activeVideoRegionCount,
                 dissolved: host.stats.videoRegionsDissolved,
                 settled: host.hasSettledPersistentVideoRegion,
                 settleFrames: host.stats.gscLosslessSettleFrames,
                 settlesCompleted: host.stats.gscLosslessSettlesCompleted,
                 sentFrames: host.stats.videoFramesSent)
            }
            if hostState.active == 1,
               hostState.dissolved == 0,
               hostState.settled,
               hostState.settleFrames >= 1,
               hostState.settlesCompleted >= 1 {
                settledPersistent = session.queue.sync {
                    session.engine.activeVideoRegionCount == 1
                        && session.engine.stats.videoFramesApplied == hostState.sentFrames
                        && session.engine.overlayVisibleTileCount == (session.engine.grid?.count ?? -1)
                }
            }
        }
        #expect(settledPersistent, "GSC4 must stay pinned and settle in-stream to q=1 exactness on quiescence")
        #expect(serverQueue.sync {
            host.activeVideoRegionCount == 1
                && host.stats.videoRegionsDissolved == 0
                && host.hasSettledPersistentVideoRegion
        })

        if let renderer, let device = MetalCanvasRenderer.device {
            let outDesc = MTLTextureDescriptor.texture2DDescriptor(
                pixelFormat: .bgra8Unorm,
                width: Self.width,
                height: Self.height,
                mipmapped: false
            )
            outDesc.usage = [.renderTarget, .shaderRead]
            outDesc.storageMode = .shared
            let outTex = try #require(device.makeTexture(descriptor: outDesc))
            let prepared = session.queue.sync { () -> Bool in
                let stillZeroCopy = session.engine.withMetalSources { _, overlay, n0, n1, _ in
                    overlay == nil && n0?.isBGRA == true && n1 == nil
                }
                #expect(stillZeroCopy == true, "native Metal GSC4 settle must stay zero-copy before CPU readback")
                return renderer.prepare(from: session.engine, redraw: true) == .ready && renderer.hasNativeVideo
            }
            #expect(prepared, "MetalCanvasRenderer must prepare settled q=1 native IOSurface")
            let cb = try #require(renderer.encode(into: outTex))
            cb.commit()
            cb.waitUntilCompleted()
            #expect(cb.status == .completed)
            var rendered = [UInt8](repeating: 0, count: frame.count)
            rendered.withUnsafeMutableBytes { dst in
                outTex.getBytes(
                    dst.baseAddress!,
                    bytesPerRow: Self.width * 4,
                    from: MTLRegionMake2D(0, 0, Self.width, Self.height),
                    mipmapLevel: 0
                )
            }
            #expect(rendered == frame, "native IOSurface Metal presentation must be 100% byte-exact at q=1 settle")
        }

        let presentExact = session.queue.sync {
            Self.presentedMatches(session.engine, expected: frame)
        }
        #expect(presentExact, "withPresentSources must be 100% byte-exact once persistent GSC4 settles at q=1")

        // INV-10: subsequent idle ticks emit 0 video frames, 0 datagrams, and 0 media bytes.
        let settledSnapshot = serverQueue.sync {
            (bytesOut: host.stats.bytesOut,
             videoFrames: host.stats.videoFramesSent,
             datagrams: host.stats.datagramsSent)
        }
        for _ in 0..<20 {
            stepHost(moving: false)
        }
        let postIdleSnapshot = serverQueue.sync {
            (active: host.activeVideoRegionCount,
             dissolved: host.stats.videoRegionsDissolved,
             settled: host.hasSettledPersistentVideoRegion,
             bytesOut: host.stats.bytesOut,
             videoFrames: host.stats.videoFramesSent,
             datagrams: host.stats.datagramsSent)
        }
        #expect(postIdleSnapshot.active == 1 && postIdleSnapshot.dissolved == 0 && postIdleSnapshot.settled)
        #expect(postIdleSnapshot.bytesOut == settledSnapshot.bytesOut, "INV-10: settled persistent GSC4 must emit 0 B/s at idle")
        #expect(postIdleSnapshot.videoFrames == settledSnapshot.videoFrames)
        #expect(postIdleSnapshot.datagrams == settledSnapshot.datagrams)

        // 6. Explicit dissolve repaints `ViewerEngine.canvas` 100% byte-exact (INV-8).
        serverQueue.sync {
            host.dissolveRegion(nowUS: MonotonicClock.nowUS)
        }
        var canvasRepaintedExact = false
        let dissolveDeadline = Date().addingTimeInterval(20)
        while Date() < dissolveDeadline && !canvasRepaintedExact {
            stepHost(moving: false)
            canvasRepaintedExact = serverQueue.sync {
                host.activeVideoRegionCount == 0
                    && host.stats.videoRegionsDissolved == 1
                    && host.pendingRepaintTiles == 0
            } && session.queue.sync {
                session.engine.activeVideoRegionCount == 0
                    && session.engine.overlayVisibleTileCount == 0
                    && session.engine.withCanvas { canvas in
                        frame.withUnsafeBytes {
                            canvas.count == $0.count
                                && memcmp(canvas.baseAddress, $0.baseAddress, $0.count) == 0
                        }
                    } == true
            }
        }
        #expect(canvasRepaintedExact, "explicit dissolveRegion must repaint ViewerEngine.canvas 100% byte-exact")
    }
}
