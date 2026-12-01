import Foundation
import Testing
import GlassActCore
import GlassActTransport
import GlassActTestSupport

/// Guards against a control path that dies after the handshake: the session
/// establishes and HELLO / HELLO_OK flow, but every subsequent control
/// message (viewer ACKs, host PINGs) vanishes until the stream times out. A
/// sustained session with a realistic cold-start datagram burst and multiple
/// control exchanges in both directions must keep converging.
@Suite(.serialized, .tags(.quic), .notInFastLane) struct QUICSustainedSessionTests {
    @Test func sustainedSessionKeepsConverging() throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let width = 2048, height = 2048 // 1024 tiles; noise → RAW → ~14k datagrams per full batch
        var host: HostEngine?
        var viewer: ViewerEngine?

        guard let session = try QUICLoopbackTests.makeSession(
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

        var rngState: UInt64 = 4242
        func fill(_ frame: inout [UInt8]) {
            for i in 0..<frame.count {
                rngState = rngState &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                frame[i] = UInt8(truncatingIfNeeded: rngState >> 33)
            }
        }
        var frame = [UInt8](repeating: 0, count: width * height * 4)
        fill(&frame)

        session.serverQueue.sync { host.start(nowUS: MonotonicClock.nowUS) }

        func canvasMatches() -> Bool {
            session.clientQueue.sync {
                viewer.withCanvas { canvas in
                    frame.withUnsafeBytes { expected in
                        canvas.count == expected.count
                            && memcmp(canvas.baseAddress, expected.baseAddress, expected.count) == 0
                    }
                } ?? false
            }
        }

        // Multiple rounds: each mutates the frame, then drives real time until
        // the viewer's canvas is byte-identical. Round 1 exercises the
        // cold-start burst; later rounds only work if control (ACKs) keeps
        // flowing both ways.
        //
        // Detect what this test is for directly (#123): fail when ACKs stop
        // advancing (a dead control path), not on a fixed wall-clock deadline
        // per round that flakes when a busy CI runner starves the loop while
        // ACKs are still flowing. Requiring both wall time and tick count
        // guards against a single long OS scheduler pause false-failing before
        // the host can observe ACKs flushed on the wake-up tick.
        let stallLimit: TimeInterval = 10
        let minStalledTicks = 10
        let hardRoundLimit: TimeInterval = 180
        var completedRounds = 0
        var failureDetail = ""
        for round in 0..<4 {
            if round > 0 {
                fill(&frame) // full-frame change: another ~900-datagram burst
            }
            let roundStart = Date()
            var lastProgress = roundStart
            var lastAcks = session.serverQueue.sync { host.stats.acksReceived }
            var stalledTicks = 0
            var matched = false
            while !matched {
                let (acks, hostFailed) = session.serverQueue.sync { () -> (Int, Bool) in
                    let now = MonotonicClock.nowUS
                    if host.state == .running {
                        frame.withUnsafeBytes { raw in
                            host.encodeTick(frame: raw, bytesPerRow: width * 4, dirtyRects: nil,
                                            captureTimestampUS: now, nowUS: now)
                        }
                    }
                    host.tick(nowUS: now)
                    return (host.stats.acksReceived, host.state == .failed)
                }
                let viewerFailed = session.clientQueue.sync { () -> Bool in
                    viewer.tick(nowUS: MonotonicClock.nowUS)
                    return viewer.state == .failed
                }
                matched = canvasMatches()
                if matched { break }
                let nowDate = Date()
                if acks > lastAcks {
                    lastAcks = acks
                    lastProgress = nowDate
                    stalledTicks = 0
                } else {
                    stalledTicks += 1
                }
                if hostFailed || viewerFailed {
                    failureDetail = "engine failed (host=\(hostFailed), viewer=\(viewerFailed))"
                    break
                }
                let stalledFor = nowDate.timeIntervalSince(lastProgress)
                if stalledFor >= stallLimit && stalledTicks >= minStalledTicks {
                    failureDetail = String(format: "no ACK progress for %.1f s", stalledFor)
                    break
                }
                if nowDate.timeIntervalSince(roundStart) >= hardRoundLimit {
                    failureDetail = String(format: "did not converge within %.0f s despite ACKs advancing", hardRoundLimit)
                    break
                }
                Thread.sleep(forTimeInterval: 0.016)
            }
            if matched {
                completedRounds += 1
            } else {
                break
            }
        }
        let ackCount = session.serverQueue.sync { host.stats.acksReceived }
        #expect(completedRounds == 4,
                "session stopped converging after round \(completedRounds) — \(failureDetail) (acks received by host: \(ackCount))")
        #expect(ackCount >= 4, "host must keep receiving viewer ACKs (got \(ackCount))")
    }
}
