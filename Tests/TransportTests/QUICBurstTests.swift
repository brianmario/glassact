import Foundation
import GlassActSync
import Testing
import GlassActTransport
import GlassActTestSupport

/// A batch the governor admits whole (its bucket holds one full-screen
/// change, up to ~14k datagrams) must reach the viewer, not the floor.
/// Unpaced, the whole batch would leave in ~0.01 ms and the viewer's UDP
/// receive buffer (~768 KB on macOS) would keep ~675 datagrams of it: 83 %
/// of a 4000-datagram burst lost on loopback, recovered only by timeout +
/// re-send.
@Suite(.serialized, .tags(.quic), .notInFastLane) struct QUICBurstTests {
    @Test(arguments: [4_000, 12_000])
    func largeBurstArrivesNearlyWhole(count: Int) throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let received = Atomic<Int>(0)
        guard let session = try QUICLoopbackTests.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { _ in },
            configureClient: { client in
                client.onDatagram = { _ in received.add(1, ordering: .relaxed) }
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
        let payload = Data(repeating: 0xAB, count: min(1150, session.host.maxDatagramSize))
        session.host.sendDatagrams([Data](repeating: payload, count: count))

        let deadline = Date().addingTimeInterval(10)
        var last = -1
        while Date() < deadline { // until delivery stops moving
            Thread.sleep(forTimeInterval: 0.25)
            let now = received.load(ordering: .relaxed)
            if now == count || now == last { break }
            last = now
        }
        let got = received.load(ordering: .relaxed)
        let dropped = session.serverQueue.sync { session.host.pacingDroppedDatagrams }
        #expect(dropped == 0, "the pacing queue must hold a whole governor-sized batch")
        // Unpaced, about a third arrives (1347/4000, 4202/12000 on an M4 Pro,
        // 2026-10-26). GitHub's macOS VMs lose a few percent of a
        // paced burst now and then, with other QUIC suites running alongside
        // (94.1–98.1 % in 3 of 100 CI runs, 2026-10-23..26; 89.9 %, 10789/12000,
        // on main 2026-11-24, with two more failures that day; 100 % locally,
        // even with every core busy), so the bar sits at twice unpaced, under
        // that noise.
        #expect(got * 100 >= count * 70, "delivered \(got)/\(count)")
    }

    /// Regression for WAN dissolve multi-fragment tile loss: when a concurrent reliable video
    /// stream burst (`cwnd`-filling `sendVideo`) shares a single `glassact-2` QUIC connection with
    /// a WAN-paced datagram batch (`setDatagramPaceRate(2_500_000)`), `pumpDatagrams` must check
    /// packet-sized `datagramRoom >= count + 32` and hold `dg_out` up to 30 ms so zero admitted
    /// datagrams self-drop inside `flush()`.
    @Test func concurrentVideoStreamAndWanPacedDatagramsSufferZeroSelfDrops() throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let receivedDatagrams = Atomic<Int>(0)
        let receivedVideoBytes = Atomic<Int>(0)
        let totalDatagrams = 160
        let videoChunk = Data(repeating: 0x5C, count: 131_072) // 4 * 128 KiB = 512 KiB
        let totalVideoBytes = videoChunk.count * 4

        guard let session = try QUICLoopbackTests.makeSession(
            fingerprint: fingerprint, identity: identity,
            configureHost: { host in
                host.setDatagramPaceRate(bytesPerSecond: 2_500_000)
            },
            configureClient: { client in
                client.onDatagram = { _ in receivedDatagrams.add(1, ordering: .relaxed) }
                client.onVideo = { data in receivedVideoBytes.add(data.count, ordering: .relaxed) }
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

        let dgPayload = Data(repeating: 0xCD, count: min(1150, session.host.maxDatagramSize))
        session.host.sendVideo(videoChunk)
        session.host.sendVideo(videoChunk)
        session.host.sendDatagrams([Data](repeating: dgPayload, count: totalDatagrams / 2))
        session.host.sendVideo(videoChunk)
        session.host.sendDatagrams([Data](repeating: dgPayload, count: totalDatagrams / 2))
        session.host.sendVideo(videoChunk)

        let deadline = Date().addingTimeInterval(8.0)
        while Date() < deadline {
            if receivedDatagrams.load(ordering: .relaxed) == totalDatagrams
                && receivedVideoBytes.load(ordering: .relaxed) == totalVideoBytes {
                break
            }
            Thread.sleep(forTimeInterval: 0.02)
        }
        let gotDG = receivedDatagrams.load(ordering: .relaxed)
        let gotVideo = receivedVideoBytes.load(ordering: .relaxed)
        let (pacingDropped, nativeDropped) = session.serverQueue.sync {
            (session.host.pacingDroppedDatagrams, session.host.nativeDatagramsDroppedSend)
        }
        #expect(pacingDropped == 0)
        #expect(nativeDropped == 0, "native QUIC dg_out self-dropped \(nativeDropped) datagrams")
        #expect(gotVideo == totalVideoBytes, "delivered video \(gotVideo)/\(totalVideoBytes)")
        #expect(gotDG == totalDatagrams, "concurrent video + WAN-paced datagrams lost \(totalDatagrams - gotDG)/\(totalDatagrams)")
    }
}
