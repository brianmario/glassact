import Foundation
import Testing
import GlassActCore
import GlassActTransport
import GlassActTestSupport

/// Real QUIC over loopback: TLS with a freshly generated self-signed identity,
/// fingerprint pinning, control stream + datagram flow, and the engines
/// converging end-to-end. Uses real time and real sockets — assertions are
/// deadline-based.
@Suite(.serialized, .tags(.quic), .notInFastLane) struct QUICLoopbackTests {
    // MARK: - Test identity (openssl ships with macOS; dev-only posture, §6)

    static func makeTestIdentity() throws -> (SecIdentity, String) {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("glassact-quic-\(UInt64.random(in: 0...UInt64.max))")
        defer { try? FileManager.default.removeItem(at: dir) }
        let identity = try QUICIdentity.loadOrCreate(directory: dir, name: "id", commonName: "glassact-test")
        return (identity, try QUICIdentity.fingerprint(of: identity))
    }

    struct Session {
        let server: QUICServer
        let host: QUICTransport
        let client: QUICTransport
        let serverQueue: DispatchQueue
        let clientQueue: DispatchQueue
    }

    /// Brings up listener + client and waits for both transports to be ready.
    static func makeSession(
        fingerprint: String, identity: SecIdentity,
        clientIdentity: SecIdentity? = nil,
        authorizeViewer: (@Sendable (String) -> Bool)? = nil,
        clientHost: String = "127.0.0.1",
        configureHost: @escaping (QUICTransport) -> Void,
        configureClient: @escaping (QUICTransport) -> Void
    ) throws -> Session? {
        let serverQueue = DispatchQueue(label: "test.quic.server")
        let clientQueue = DispatchQueue(label: "test.quic.client")
        let server = try QUICServer(port: 0, identity: identity, queue: serverQueue,
                                    authorizeViewer: authorizeViewer)

        let listening = DispatchSemaphore(value: 0)
        var hostTransport: QUICTransport?
        let hostReady = DispatchSemaphore(value: 0)
        server.onReady = { listening.signal() }
        server.onTransport = { transport in
            hostTransport = transport
            configureHost(transport)
            let userState = transport.onState
            transport.onState = { state in
                userState(state)
                if state == .ready { hostReady.signal() }
            }
            transport.start()
        }
        server.start()
        guard listening.wait(timeout: .now() + 5) == .success,
              let port = server.port, let datagramPort = server.datagramPort else {
            return nil
        }

        let client = QUICTransport.connect(host: clientHost, port: port,
                                           fingerprint: fingerprint,
                                           datagramPort: datagramPort, identity: clientIdentity,
                                           queue: clientQueue)
        configureClient(client)
        let clientReady = DispatchSemaphore(value: 0)
        let userState = client.onState
        client.onState = { state in
            userState(state)
            if state == .ready { clientReady.signal() }
        }
        client.start()

        guard clientReady.wait(timeout: .now() + 10) == .success,
              hostReady.wait(timeout: .now() + 10) == .success,
              let host = hostTransport else { return nil }
        return Session(server: server, host: host, client: client,
                       serverQueue: serverQueue, clientQueue: clientQueue)
    }

    // MARK: - Tests

    /// Host speaks first on both paths — that is the protocol's shape (HELLO,
    /// then pixels) and the transport's contract: the viewer's control stream
    /// only materializes once the host's first bytes arrive.
    @Test func controlStreamAndDatagramsRoundTrip() throws {
        let (identity, fingerprint) = try Self.makeTestIdentity()
        let controlEchoed = DispatchSemaphore(value: 0)
        let datagramArrived = DispatchSemaphore(value: 0)
        var echoPayload = Data()
        var datagramPayload = Data()

        var hostRef: QUICTransport?
        var clientRef: QUICTransport?
        guard let session = try Self.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { host in
                hostRef = host
                host.onControl = { data in // viewer's reply comes back here
                    echoPayload = data
                    controlEchoed.signal()
                }
            },
            configureClient: { client in
                clientRef = client
                client.onControl = { clientRef?.sendControl($0) } // echo host → viewer → host
                client.onDatagram = { data in
                    datagramPayload = data
                    datagramArrived.signal()
                }
            }
        ) else {
            Issue.record("QUIC loopback session failed to become ready")
            return
        }
        defer {
            session.client.cancel()
            session.host.cancel()
            session.server.cancel()
        }
        _ = hostRef

        #expect(session.client.maxDatagramSize > 0)
        #expect(session.host.maxDatagramSize > 0)

        session.host.sendControl(Data("glassact-hello".utf8))
        #expect(controlEchoed.wait(timeout: .now() + 5) == .success)
        #expect(echoPayload == Data("glassact-hello".utf8))

        // Datagrams are unreliable by contract; send a burst, require delivery.
        for i in 0..<20 {
            session.host.sendDatagram(Data([0xAB, UInt8(i)]))
        }
        #expect(datagramArrived.wait(timeout: .now() + 5) == .success)
        #expect(datagramPayload.first == 0xAB)
    }

    /// The video stream (§3.7): host-opened second stream in the control
    /// group, demuxed at the viewer by preamble. Control must keep flowing
    /// alongside it (HoL isolation is the whole point), ordering within the
    /// video channel must hold, and backlog accounting must drain to zero.
    @Test func videoStreamDeliversInOrderAlongsideControl() throws {
        let (identity, fingerprint) = try Self.makeTestIdentity()
        let allVideoArrived = DispatchSemaphore(value: 0)
        let controlArrived = DispatchSemaphore(value: 0)
        let lock = NSLock()
        var videoBytes = Data()
        let expectedTotal = 300_000 + 40_000 + 8

        guard let session = try Self.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { _ in },
            configureClient: { client in
                client.onVideo = { data in
                    lock.lock()
                    videoBytes.append(data)
                    let done = videoBytes.count >= expectedTotal
                    lock.unlock()
                    if done { allVideoArrived.signal() }
                }
                client.onControl = { _ in controlArrived.signal() }
            }
        ) else {
            Issue.record("QUIC loopback session failed to become ready")
            return
        }
        defer {
            session.client.cancel()
            session.host.cancel()
            session.server.cancel()
        }

        // A large frame, then a control message, then more video: the channels
        // must not block each other and video must arrive intact and ordered.
        var rng = SystemRandomNumberGenerator()
        let big = Data((0..<300_000).map { _ in UInt8.random(in: 0...255, using: &rng) })
        let small = Data((0..<40_000).map { _ in UInt8.random(in: 0...255, using: &rng) })
        session.host.sendVideo(big)
        session.host.sendControl(Data("mid-video-control".utf8))
        session.host.sendVideo(small)
        session.host.sendVideo(Data([1, 2, 3, 4, 5, 6, 7, 8]))

        #expect(controlArrived.wait(timeout: .now() + 5) == .success)
        #expect(allVideoArrived.wait(timeout: .now() + 10) == .success)
        lock.lock()
        let received = videoBytes
        lock.unlock()
        #expect(received.count == expectedTotal)
        #expect(received.prefix(300_000) == big)
        #expect(received.dropFirst(300_000).prefix(40_000) == small)
        #expect(received.suffix(8) == Data([1, 2, 3, 4, 5, 6, 7, 8]))

        // Backlog drains once the network accepted everything.
        let deadline = Date().addingTimeInterval(5)
        while session.host.videoBacklogBytes > 0 && Date() < deadline {
            usleep(20_000)
        }
        #expect(session.host.videoBacklogBytes == 0)
    }

    @Test func wrongFingerprintIsRejected() throws {
        let (identity, _) = try Self.makeTestIdentity()
        let bogus = String(repeating: "ab", count: 32)
        let session = try Self.makeSession(fingerprint: bogus, identity: identity,
                                           configureHost: { _ in }, configureClient: { _ in })
        #expect(session == nil, "pinning must reject a mismatched certificate")
        // (listener cleanup happens via process teardown; makeSession owns no
        // reference we can cancel when setup fails partway)
    }

    /// The real thing: HostEngine → QUIC loopback → ViewerEngine, canvas
    /// byte-identical. Engines are confined to the transport queues.
    @Test func enginesConvergeOverRealQUIC() throws {
        let (identity, fingerprint) = try Self.makeTestIdentity()
        let width = 128, height = 128
        var host: HostEngine?
        var viewer: ViewerEngine?

        guard let session = try Self.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { transport in
                let engine = HostEngine(width: width, height: height, transport: transport,
                                        clock: { MonotonicClock.nowUS })
                host = engine
                transport.onControl = { engine.handleControl($0, nowUS: MonotonicClock.nowUS) }
            },
            configureClient: { transport in
                let engine = ViewerEngine(transport: transport)
                viewer = engine
                transport.onControl = { engine.handleControl($0, nowUS: MonotonicClock.nowUS) }
                transport.onDatagram = { engine.handleDatagram($0, nowUS: MonotonicClock.nowUS) }
            }
        ) else {
            Issue.record("QUIC loopback session failed to become ready")
            return
        }
        defer {
            session.client.cancel()
            session.host.cancel()
            session.server.cancel()
        }
        guard let host, let viewer else {
            Issue.record("engines not created")
            return
        }

        var rngState: UInt64 = 90
        var frame = [UInt8](repeating: 0, count: width * height * 4)
        for i in 0..<frame.count {
            rngState = rngState &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            frame[i] = UInt8(truncatingIfNeeded: rngState >> 33)
        }

        session.serverQueue.sync { host.start(nowUS: MonotonicClock.nowUS) }

        let deadline = Date().addingTimeInterval(15)
        var matched = false
        while Date() < deadline && !matched {
            session.serverQueue.sync {
                let now = MonotonicClock.nowUS
                if host.state == .running {
                    frame.withUnsafeBytes { raw in
                        host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                        captureTimestampUS: now, nowUS: now)
                    }
                }
                host.tick(nowUS: now)
            }
            session.clientQueue.sync { viewer.tick(nowUS: MonotonicClock.nowUS) }
            matched = session.clientQueue.sync {
                viewer.withCanvas { canvas in
                    frame.withUnsafeBytes { expected in
                        canvas.count == expected.count
                            && memcmp(canvas.baseAddress, expected.baseAddress, expected.count) == 0
                    }
                } ?? false
            }
            Thread.sleep(forTimeInterval: 0.016)
        }
        #expect(matched, "viewer canvas did not converge over real QUIC within 15 s")
    }

    /// Real QUIC `RESET_STREAM` video truncation and bidirectional stream-credit replenishment:
    /// aborts an oversized in-flight video stream queued behind a 200 kbps relay, delivers
    /// `onVideoReset` without dropping the session, and sustains 45 consecutive stream resets
    /// past the initial 32-stream limit (`MAX_STREAMS_BIDI` replenishment + `gq_stream_ack_end`).
    @Test func abortVideoStreamTruncatesAndReplenishesAcrossFortyFiveResets() throws {
        let (identity, fingerprint) = try Self.makeTestIdentity()
        let serverQueue = DispatchQueue(label: "test.quic.abort.server")
        let clientQueue = DispatchQueue(label: "test.quic.abort.client")
        let server = try QUICServer(port: 0, identity: identity, queue: serverQueue)
        defer { server.cancel() }

        let listening = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var hostTransport: QUICTransport?
        let hostReady = DispatchSemaphore(value: 0)
        server.onReady = { listening.signal() }
        server.onTransport = { t in
            hostTransport = t
            t.onState = { if $0 == .ready { hostReady.signal() } }
            t.start()
        }
        server.start()
        guard listening.wait(timeout: .now() + 5) == .success,
              let port = server.port, let dport = server.datagramPort else {
            Issue.record("QUICServer did not listen")
            return
        }

        // 200 kbps (25 KB/s) relay on the session connection so a 384 KB frame queues heavily in flight.
        let relay = try LossyRelay(targetPort: port, dropPermille: 0, oneWayDelayMS: 10, seed: 3,
                                   rateBytesPerSecond: 25_000, queueBytes: 64_000)
        defer { relay.cancel() }

        let client = QUICTransport.connect(host: "127.0.0.1", port: relay.port,
                                           fingerprint: fingerprint, datagramPort: dport,
                                           queue: clientQueue)
        let clientReady = DispatchSemaphore(value: 0)
        let resetObserved = DispatchSemaphore(value: 0)
        let replacementArrived = DispatchSemaphore(value: 0)
        let lock = NSLock()
        nonisolated(unsafe) var resets = 0
        nonisolated(unsafe) var videoBuf = Data()
        let marker = Data([0xDE, 0xAD, 0xBE, 0xEF, 0x42, 0x99])

        client.onState = { if $0 == .ready { clientReady.signal() } }
        client.onVideoReset = {
            lock.withLock {
                resets += 1
                videoBuf.removeAll()
            }
            resetObserved.signal()
        }
        client.onVideo = { chunk in
            let hit = lock.withLock { () -> Bool in
                videoBuf.append(chunk)
                return videoBuf.range(of: marker) != nil
            }
            if hit { replacementArrived.signal() }
        }
        client.start()
        defer { client.cancel() }

        guard clientReady.wait(timeout: .now() + 10) == .success,
              hostReady.wait(timeout: .now() + 10) == .success,
              let host = hostTransport else {
            Issue.record("QUIC session did not reach .ready")
            return
        }
        defer { host.cancel() }

        // 1. Queue 384 KB (~15 s at 200 kbps), verify videoInFlightBytes reflects unacked bytes, then abort.
        host.sendVideo(Data(repeating: 0x11, count: 384 * 1024))
        Thread.sleep(forTimeInterval: 0.08)
        #expect(host.videoInFlightBytes > 100_000)
        #expect(host.canAbortVideoStream)

        host.abortVideoStream()
        #expect(resetObserved.wait(timeout: .now() + 3) == .success, "viewer must observe onVideoReset")

        var compact = Data(repeating: 0x22, count: 2_048)
        compact.append(marker)
        host.sendVideo(compact)
        #expect(replacementArrived.wait(timeout: .now() + 3) == .success,
                "compact replacement frame must arrive within seconds instead of waiting 15 s behind aborted stream")

        // 2. Lift relay rate by exercising 45 consecutive stream resets on a direct loopback session
        // (well past initial_max_streams_bidi = 32 and maxPolledStreams = 32).
        var directHost: QUICTransport?
        let finalMarker = Data([0xCA, 0xFE, 0xBA, 0xBE, 0x77])
        let finalArrived = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var directResets = 0
        nonisolated(unsafe) var directBuf = Data()
        guard let direct = try Self.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { directHost = $0 },
            configureClient: { c in
                c.onVideoReset = {
                    lock.withLock {
                        directResets += 1
                        directBuf.removeAll()
                    }
                }
                c.onVideo = { chunk in
                    let ok = lock.withLock { () -> Bool in
                        directBuf.append(chunk)
                        return directBuf == finalMarker
                    }
                    if ok { finalArrived.signal() }
                }
            }
        ), let dHost = directHost else {
            Issue.record("direct QUIC session failed")
            return
        }
        defer {
            direct.client.cancel()
            direct.host.cancel()
            direct.server.cancel()
        }

        for i in 0..<45 {
            #expect(dHost.canAbortVideoStream, "abort credit ran out at reset \(i)")
            dHost.sendVideo(Data(repeating: UInt8(truncatingIfNeeded: i), count: 4_096))
            Thread.sleep(forTimeInterval: 0.008)
            dHost.abortVideoStream()
            Thread.sleep(forTimeInterval: 0.008)
        }
        dHost.sendVideo(finalMarker)
        #expect(finalArrived.wait(timeout: .now() + 5) == .success,
                "46th video stream must deliver cleanly after 45 RESET_STREAM cycles")
        #expect(lock.withLock { directResets } >= 40)
    }
}
