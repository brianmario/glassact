import Foundation
import GlassActTestSupport
import GlassActTransport
import Testing

@Suite(.serialized, .tags(.quic), .notInFastLane) struct SystemAudioTransportTests {
    @Test func bypassesPacedTilesOnLoopback() throws {
        let (identity, fingerprint) = try QUICLoopbackTests.makeTestIdentity()
        let received = DispatchSemaphore(value: 0)
        let audio = Data([0x41, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0xf4, 1])
        let session = try #require(try QUICLoopbackTests.makeSession(
            fingerprint: fingerprint, identity: identity, configureHost: { _ in },
            configureClient: { client in
                client.onDatagram = { if $0 == audio { received.signal() } }
            }))
        defer {
            session.client.cancel()
            session.host.cancel()
            session.server.cancel()
        }
        let host: any HostSessionTransport = session.host
        host.setDatagramPaceRate(bytesPerSecond: 1_000_000)
        host.sendDatagrams([Data](repeating: Data(repeating: 0, count: 1100), count: 3_000))
        for _ in 0..<10 {
            host.sendAudioDatagram(audio)
            if received.wait(timeout: .now() + .milliseconds(50)) == .success {
                #expect(host.queuedDatagramBytes > 0)
                return
            }
        }
        Issue.record("audio was held behind the tile backlog")
    }
}
