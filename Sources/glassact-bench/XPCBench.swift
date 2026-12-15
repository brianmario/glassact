// xpc — A/B loopback benchmark comparing direct QUICServer against the
// sandboxed Mach XPC network boundary (XPCHostListener + HostNetworkService,
// #35) across four workloads:
//   1. Control PING/PONG RTT (p50/p95/p99 µs)
//   2. 60 Hz tile datagram batch bursts (sendDatagrams caller cost + delivery)
//   3. Sustained 64 KB video stream frames (sendVideo caller cost + MB/s)
//   4. Full HostEngine ↔ ViewerEngine 2048×2048 sustained noise convergence
//      (the QUICSustainedSessionTests scenario in BENCHMARKS.md).
import Foundation
import GlassActCore
import GlassActSync
import GlassActTransport
import GlassActWire
import Security

let xpcCommand = Command(
    name: "xpc",
    summary: "A/B loopback benchmark: direct QUICServer vs Mach XPC HostNetworkService (#35)",
    flags: [
        .int("pings", "<n>", 10...5000, "control PING/PONG rounds (default 300)"),
        .int("sustained", "<n>", 1...12, "2048×2048 full-frame noise convergence rounds (default 4)"),
    ],
    run: { opts in try runXPCBench(opts) }
)

private func percentile(_ sorted: [UInt64], _ p: Double) -> UInt64 {
    guard !sorted.isEmpty else { return 0 }
    let idx = min(sorted.count - 1, max(0, Int(Double(sorted.count - 1) * p)))
    return sorted[idx]
}

private func makeBenchIdentity(name: String) throws -> (SecIdentity, String) {
    let dir = FileManager.default.temporaryDirectory
        .appendingPathComponent("glassact-xpcbench-\(name)-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: dir) }
    let id = try QUICIdentity.loadOrCreate(directory: dir, name: name, commonName: "glassact-\(name)")
    return (id, try QUICIdentity.fingerprint(of: id))
}

private struct LoopbackPair {
    let service: HostNetworkService?
    let listener: any HostSessionListener
    let host: any HostSessionTransport
    let client: QUICTransport
    let hostQueue: DispatchQueue
    let clientQueue: DispatchQueue

    func teardown() {
        client.cancel()
        host.cancel()
        listener.cancel()
        service?.stop()
    }
}

private func makeLoopbackPair(
    useXPC: Bool,
    hostID: SecIdentity,
    hostFP: String,
    viewerID: SecIdentity,
    viewerFP: String,
    configureHost: @escaping @Sendable (any HostSessionTransport) -> Void,
    configureClient: @escaping @Sendable (QUICTransport) -> Void
) throws -> LoopbackPair {
    let hostQueue = DispatchQueue(label: "bench.xpc.host.\(useXPC ? "xpc" : "direct")", qos: .userInteractive)
    let clientQueue = DispatchQueue(label: "bench.xpc.client.\(useXPC ? "xpc" : "direct")", qos: .userInteractive)

    var service: HostNetworkService?
    let listener: any HostSessionListener
    if useXPC {
        let svc = HostNetworkService()
        service = svc
        listener = try XPCHostListener(
            endpoint: svc.makeAnonymousEndpoint(),
            port: 0,
            identity: hostID,
            approvedFingerprints: [viewerFP]
        )
    } else {
        listener = try QUICServer(
            port: 0,
            identity: hostID,
            queue: hostQueue,
            authorizeViewer: { $0 == viewerFP }
        )
    }

    let listening = DispatchSemaphore(value: 0)
    let hostReady = DispatchSemaphore(value: 0)
    let hostBox = Mutex<(any HostSessionTransport)?>(nil)

    listener.onReady = { listening.signal() }
    listener.onSessionTransport = { transport in
        hostBox.withLock { $0 = transport }
        configureHost(transport)
        let prev = transport.onState
        transport.onState = { st in
            prev(st)
            if st == .ready { hostReady.signal() }
        }
        transport.start()
    }
    listener.start()
    guard listening.wait(timeout: .now() + 5) == .success,
          let port = listener.port,
          let dgramPort = listener.datagramPort else {
        listener.cancel()
        service?.stop()
        throw BenchError("listener failed to start (useXPC=\(useXPC))")
    }

    let client = QUICTransport.connect(
        host: "127.0.0.1",
        port: port,
        fingerprint: hostFP,
        datagramPort: dgramPort,
        identity: viewerID,
        queue: clientQueue
    )
    configureClient(client)
    let clientReady = DispatchSemaphore(value: 0)
    let prevClientState = client.onState
    client.onState = { st in
        prevClientState(st)
        if st == .ready { clientReady.signal() }
    }
    client.start()

    guard clientReady.wait(timeout: .now() + 10) == .success,
          hostReady.wait(timeout: .now() + 10) == .success,
          let host = hostBox.withLock({ $0 }) else {
        client.cancel()
        listener.cancel()
        service?.stop()
        throw BenchError("loopback session failed to establish (useXPC=\(useXPC))")
    }
    return LoopbackPair(
        service: service,
        listener: listener,
        host: host,
        client: client,
        hostQueue: hostQueue,
        clientQueue: clientQueue
    )
}

private struct BenchMetrics {
    let pingP50US: UInt64
    let pingP95US: UInt64
    let pingP99US: UInt64
    let dgramCallP50US: UInt64
    let dgramCallP95US: UInt64
    let dgramWallMS: Double
    let dgramReceived: Int
    let dgramTotal: Int
    let dgramMBps: Double
    let videoCallP50US: UInt64
    let videoCallP95US: UInt64
    let videoWallMS: Double
    let videoMBps: Double
    let sustainedSec: Double
    let sustainedEncodeP50US: UInt64
    let sustainedEncodeP95US: UInt64
    let sustainedDatagrams: Int
    let sustainedAcks: Int
}

private func runOneMode(
    useXPC: Bool,
    hostID: SecIdentity,
    hostFP: String,
    viewerID: SecIdentity,
    viewerFP: String,
    pingRounds: Int,
    sustainedRounds: Int
) throws -> BenchMetrics {
    // 1. Control PING/PONG RTT + 2. Datagram bursts + 3. Video stream
    let pongSem = DispatchSemaphore(value: 0)
    let hostDeframer = Mutex(ControlDeframer())
    let clientDeframer = Mutex(ControlDeframer())
    let dgramRecvCount = Atomic<Int>(0)
    let videoRecvBytes = Atomic<Int>(0)
    let videoDoneSem = DispatchSemaphore(value: 0)
    let videoFrames = 200
    let videoFrameBytes = 64 * 1024
    let videoTargetBytes = videoFrames * videoFrameBytes
    let videoSignalled = Atomic<Int>(0)

    let pair = try makeLoopbackPair(
        useXPC: useXPC,
        hostID: hostID,
        hostFP: hostFP,
        viewerID: viewerID,
        viewerFP: viewerFP,
        configureHost: { transport in
            if useXPC {
                transport.onValidatedControl = { msg in
                    if case .pong = msg { pongSem.signal() }
                }
            } else {
                transport.onControl = { data in
                    let got = hostDeframer.withLock { d -> Bool in
                        d.append(data)
                        var hit = false
                        while let ev = d.next() {
                            if case .message(.pong) = ev { hit = true }
                        }
                        return hit
                    }
                    if got { pongSem.signal() }
                }
            }
        },
        configureClient: { client in
            client.onControl = { [weak client] data in
                let pings = clientDeframer.withLock { d -> [(UInt64, UInt64)] in
                    d.append(data)
                    var out: [(UInt64, UInt64)] = []
                    while let ev = d.next() {
                        if case let .message(.ping(nonce, tUS)) = ev { out.append((nonce, tUS)) }
                    }
                    return out
                }
                for (n, t) in pings {
                    client?.sendControl(Data(ControlMessage.pong(nonce: n, tUS: t, recvTUS: MonotonicClock.nowUS).encoded()))
                }
            }
            client.onDatagram = { _ in
                _ = dgramRecvCount.add(1, ordering: .relaxed)
            }
            client.onVideo = { data in
                let total = videoRecvBytes.add(data.count, ordering: .relaxed).newValue
                if total >= videoTargetBytes, videoSignalled.add(1, ordering: .sequentiallyConsistent).oldValue == 0 {
                    videoDoneSem.signal()
                }
            }
        }
    )

    // 1. Control PING/PONG RTT
    let warmup = 20
    var pingSamples: [UInt64] = []
    pingSamples.reserveCapacity(pingRounds)
    for i in 0..<(warmup + pingRounds) {
        let t0 = MonotonicClock.nowUS
        pair.host.sendControl(Data(ControlMessage.ping(nonce: UInt64(i + 1), tUS: t0).encoded()))
        guard pongSem.wait(timeout: .now() + 5) == .success else {
            pair.teardown()
            throw BenchError("PING/PONG timeout (useXPC=\(useXPC))")
        }
        let dt = MonotonicClock.nowUS &- t0
        if i >= warmup { pingSamples.append(dt) }
    }
    pingSamples.sort()

    // 2. 60 Hz tile datagram bursts: 120 ticks × 64 datagrams × 1150 B (8.83 MB)
    let dgramTicks = 120
    let batchSize = 64
    let dgramSize = 1150
    let totalDgrams = dgramTicks * batchSize
    let templateBatch = (0..<batchSize).map { i in Data(repeating: UInt8(i & 0xFF), count: dgramSize) }
    pair.host.setDatagramPaceRate(bytesPerSecond: 200_000_000)

    var dgramCallSamples: [UInt64] = []
    dgramCallSamples.reserveCapacity(dgramTicks)
    let dgramStart = MonotonicClock.nowUS
    for _ in 0..<dgramTicks {
        let t0 = MonotonicClock.nowUS
        pair.host.sendDatagrams(templateBatch)
        dgramCallSamples.append(MonotonicClock.nowUS &- t0)
        // Brief pause so UDP loopback socket buffer drains cleanly like paced ticks.
        while pair.host.queuedDatagramBytes > 256 * 1024 {
            usleep(200)
        }
    }
    // Wait up to 1.5 s for all/final datagrams to arrive.
    let drainDeadline = MonotonicClock.nowUS &+ 1_500_000
    var lastCount = dgramRecvCount.load(ordering: .relaxed)
    var quietSince = MonotonicClock.nowUS
    while MonotonicClock.nowUS < drainDeadline {
        let cur = dgramRecvCount.load(ordering: .relaxed)
        if cur >= totalDgrams { break }
        if cur != lastCount {
            lastCount = cur
            quietSince = MonotonicClock.nowUS
        } else if MonotonicClock.nowUS &- quietSince > 80_000 {
            break
        }
        usleep(500)
    }
    let dgramElapsedUS = MonotonicClock.nowUS &- dgramStart
    let dgramRecv = dgramRecvCount.load(ordering: .relaxed)
    dgramCallSamples.sort()

    // 3. Sustained video stream: 200 × 64 KB = 12.8 MB
    let videoChunk = Data(repeating: 0x5A, count: videoFrameBytes)
    var videoCallSamples: [UInt64] = []
    videoCallSamples.reserveCapacity(videoFrames)
    let videoStart = MonotonicClock.nowUS
    for _ in 0..<videoFrames {
        let t0 = MonotonicClock.nowUS
        pair.host.sendVideo(videoChunk)
        videoCallSamples.append(MonotonicClock.nowUS &- t0)
        while pair.host.videoBacklogBytes > 2 * 1024 * 1024 {
            usleep(200)
        }
    }
    guard videoDoneSem.wait(timeout: .now() + 10) == .success else {
        pair.teardown()
        throw BenchError("video stream timeout (useXPC=\(useXPC), recv=\(videoRecvBytes.load(ordering: .relaxed))/\(videoTargetBytes))")
    }
    let videoElapsedUS = MonotonicClock.nowUS &- videoStart
    videoCallSamples.sort()
    pair.teardown()

    // 4. Full HostEngine ↔ ViewerEngine 2048×2048 sustained noise convergence
    let width = 2048, height = 2048
    let engineHostBox = Mutex<HostEngine?>(nil)
    let engineViewerBox = Mutex<ViewerEngine?>(nil)
    let encodeQueue = DispatchQueue(label: "bench.xpc.encode.\(useXPC ? "xpc" : "direct")", qos: .userInteractive)

    let sustainedPair = try makeLoopbackPair(
        useXPC: useXPC,
        hostID: hostID,
        hostFP: hostFP,
        viewerID: viewerID,
        viewerFP: viewerFP,
        configureHost: { transport in
            let engine = HostEngine(width: width, height: height, transport: transport, clock: { MonotonicClock.nowUS })
            engineHostBox.withLock { $0 = engine }
            if useXPC {
                transport.onValidatedControl = { msg in
                    let t = MonotonicClock.nowUS
                    encodeQueue.async { engine.handleControlMessage(msg, nowUS: t) }
                }
            } else {
                transport.onControl = { data in
                    let t = MonotonicClock.nowUS
                    encodeQueue.async { engine.handleControl(data, nowUS: t) }
                }
            }
        },
        configureClient: { transport in
            let engine = ViewerEngine(transport: transport)
            engineViewerBox.withLock { $0 = engine }
            transport.onControl = { engine.handleControl($0, nowUS: MonotonicClock.nowUS) }
            transport.onDatagram = { engine.handleDatagram($0, nowUS: MonotonicClock.nowUS) }
        }
    )
    defer { sustainedPair.teardown() }

    guard let hostEngine = engineHostBox.withLock({ $0 }),
          let viewerEngine = engineViewerBox.withLock({ $0 }) else {
        throw BenchError("failed to initialize engines")
    }

    var rngState: UInt64 = 4242
    func fill(_ frame: inout [UInt8]) {
        for i in 0..<frame.count {
            rngState = rngState &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            frame[i] = UInt8(truncatingIfNeeded: rngState >> 33)
        }
    }
    var frame = [UInt8](repeating: 0, count: width * height * 4)
    fill(&frame)

    encodeQueue.sync { hostEngine.start(nowUS: MonotonicClock.nowUS) }

    func canvasMatches() -> Bool {
        sustainedPair.clientQueue.sync {
            viewerEngine.withCanvas { canvas in
                frame.withUnsafeBytes { expected in
                    canvas.count == expected.count
                        && memcmp(canvas.baseAddress, expected.baseAddress, expected.count) == 0
                }
            } ?? false
        }
    }

    var encodeSamples: [UInt64] = []
    let sustainedStart = MonotonicClock.nowUS
    for round in 0..<sustainedRounds {
        if round > 0 { fill(&frame) }
        let deadline = MonotonicClock.nowUS &+ 60_000_000
        while !canvasMatches() {
            guard MonotonicClock.nowUS < deadline else {
                throw BenchError("sustained convergence timeout at round \(round) (useXPC=\(useXPC))")
            }
            let encUS: UInt64 = encodeQueue.sync {
                let now = MonotonicClock.nowUS
                guard hostEngine.state == .running else { return 0 }
                let t0 = MonotonicClock.nowUS
                frame.withUnsafeBytes { raw in
                    hostEngine.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                          captureTimestampUS: now, nowUS: now)
                }
                let dt = MonotonicClock.nowUS &- t0
                hostEngine.tick(nowUS: MonotonicClock.nowUS)
                return dt
            }
            if encUS > 0 { encodeSamples.append(encUS) }
            usleep(4_000)
        }
    }
    let sustainedElapsedUS = MonotonicClock.nowUS &- sustainedStart
    let (dgramsSent, acksRecv) = encodeQueue.sync { (hostEngine.stats.datagramsSent, hostEngine.stats.acksReceived) }
    encodeSamples.sort()

    let dgramWallMS = Double(dgramElapsedUS) / 1000.0
    let dgramMBps = (Double(dgramRecv * dgramSize) / (1024.0 * 1024.0)) / max(0.0001, Double(dgramElapsedUS) / 1_000_000.0)
    let videoWallMS = Double(videoElapsedUS) / 1000.0
    let videoMBps = (Double(videoTargetBytes) / (1024.0 * 1024.0)) / max(0.0001, Double(videoElapsedUS) / 1_000_000.0)

    return BenchMetrics(
        pingP50US: percentile(pingSamples, 0.50),
        pingP95US: percentile(pingSamples, 0.95),
        pingP99US: percentile(pingSamples, 0.99),
        dgramCallP50US: percentile(dgramCallSamples, 0.50),
        dgramCallP95US: percentile(dgramCallSamples, 0.95),
        dgramWallMS: dgramWallMS,
        dgramReceived: dgramRecv,
        dgramTotal: totalDgrams,
        dgramMBps: dgramMBps,
        videoCallP50US: percentile(videoCallSamples, 0.50),
        videoCallP95US: percentile(videoCallSamples, 0.95),
        videoWallMS: videoWallMS,
        videoMBps: videoMBps,
        sustainedSec: Double(sustainedElapsedUS) / 1_000_000.0,
        sustainedEncodeP50US: percentile(encodeSamples, 0.50),
        sustainedEncodeP95US: percentile(encodeSamples, 0.95),
        sustainedDatagrams: dgramsSent,
        sustainedAcks: acksRecv
    )
}

func runXPCBench(_ opts: Options) throws {
    let pings = opts.int("pings", 300)
    let sustained = opts.int("sustained", 4)
    let (hostID, hostFP) = try makeBenchIdentity(name: "host")
    let (viewerID, viewerFP) = try makeBenchIdentity(name: "viewer")

    print("Running A/B loopback benchmark (pings=\(pings), sustained=\(sustained) × 2048×2048 noise)...")
    let direct = try runOneMode(
        useXPC: false, hostID: hostID, hostFP: hostFP, viewerID: viewerID, viewerFP: viewerFP,
        pingRounds: pings, sustainedRounds: sustained
    )
    let xpc = try runOneMode(
        useXPC: true, hostID: hostID, hostFP: hostFP, viewerID: viewerID, viewerFP: viewerFP,
        pingRounds: pings, sustainedRounds: sustained
    )

    func fmt(_ v: Double, _ digits: Int = 2) -> String { String(format: "%.\(digits)f", v) }

    print("")
    print("=== Direct QUICServer vs Mach XPC (XPCHostListener + HostNetworkService) ===")
    print("1. Control PING/PONG RTT (n=\(pings)):")
    print("   direct : p50 \(direct.pingP50US) µs  p95 \(direct.pingP95US) µs  p99 \(direct.pingP99US) µs")
    print("   xpc    : p50 \(xpc.pingP50US) µs  p95 \(xpc.pingP95US) µs  p99 \(xpc.pingP99US) µs")
    print("   delta  : p50 \(Int64(xpc.pingP50US) - Int64(direct.pingP50US)) µs  p95 \(Int64(xpc.pingP95US) - Int64(direct.pingP95US)) µs")
    print("")
    print("2. Tile datagram bursts (120 × 64 × 1150 B = 8.42 MiB):")
    print("   direct : call p50 \(direct.dgramCallP50US) µs p95 \(direct.dgramCallP95US) µs | recv \(direct.dgramReceived)/\(direct.dgramTotal) | \(fmt(direct.dgramWallMS, 1)) ms (\(fmt(direct.dgramMBps, 1)) MiB/s)")
    print("   xpc    : call p50 \(xpc.dgramCallP50US) µs p95 \(xpc.dgramCallP95US) µs | recv \(xpc.dgramReceived)/\(xpc.dgramTotal) | \(fmt(xpc.dgramWallMS, 1)) ms (\(fmt(xpc.dgramMBps, 1)) MiB/s)")
    print("")
    print("3. Video stream (200 × 64 KiB = 12.5 MiB):")
    print("   direct : call p50 \(direct.videoCallP50US) µs p95 \(direct.videoCallP95US) µs | \(fmt(direct.videoWallMS, 1)) ms (\(fmt(direct.videoMBps, 1)) MiB/s)")
    print("   xpc    : call p50 \(xpc.videoCallP50US) µs p95 \(xpc.videoCallP95US) µs | \(fmt(xpc.videoWallMS, 1)) ms (\(fmt(xpc.videoMBps, 1)) MiB/s)")
    print("")
    print("4. HostEngine ↔ ViewerEngine 2048×2048 noise (\(sustained) full-frame rounds, byte-exact):")
    print("   direct : \(fmt(direct.sustainedSec, 2)) s | encodeTick p50 \(direct.sustainedEncodeP50US) µs p95 \(direct.sustainedEncodeP95US) µs | dgrams \(direct.sustainedDatagrams) | acks \(direct.sustainedAcks)")
    print("   xpc    : \(fmt(xpc.sustainedSec, 2)) s | encodeTick p50 \(xpc.sustainedEncodeP50US) µs p95 \(xpc.sustainedEncodeP95US) µs | dgrams \(xpc.sustainedDatagrams) | acks \(xpc.sustainedAcks)")
}
