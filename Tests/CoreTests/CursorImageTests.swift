import Foundation
import Testing
@testable import GlassActCore
import GlassActTestSupport
import GlassActTransport
import GlassActWire

/// CURSOR_IMAGE (0x0C) bounds (§3.5): the host must never emit a cursor image
/// whose scale (> 4) or payload size (> maxBodyLength - 9) would cause the
/// viewer's TLVDeframer to tear down the control stream as malformed.
@Suite struct CursorImageTests {
    private func handshakeWithCursor(_ host: HostEngine) {
        let helloOK = ControlMessage.helloOK(ver: WireVersion.current, caps: WireCaps.cursor,
                                             geoMode: 0, geoWidth: 0, geoHeight: 0, geoScale: 0)
        host.handleControl(Data(helloOK.encoded()), nowUS: 1_000)
    }

    private func decodeCursorImages(_ capture: CaptureTransport) -> (images: [(Int, Int, Int)], malformed: Bool) {
        var d = ControlDeframer()
        for data in capture.sentControl { d.append(Array(data)) }
        var out: [(Int, Int, Int)] = []
        while let event = d.next() {
            if case let .message(.cursorImage(w, h, _, _, scale, _)) = event {
                out.append((Int(w), Int(h), Int(scale)))
            }
        }
        return (out, d.isMalformed)
    }

    @Test func publishCursorImageDropsOutOfRangeScaleAndOversizePayload() {
        let capture = CaptureTransport()
        let host = HostEngine(width: 256, height: 192, transport: capture)
        host.start(nowUS: 0)
        handshakeWithCursor(host)
        #expect(host.cursorNegotiated)

        // Scale 0, 5, and 10 (the macOS Accessibility-zoom 280×400@10x case) must be dropped.
        host.publishCursorImage(width: 28, height: 40, hotspotX: 4, hotspotY: 4,
                                scale: 0, bgra: [UInt8](repeating: 0, count: 28 * 40 * 4))
        host.publishCursorImage(width: 140, height: 200, hotspotX: 20, hotspotY: 20,
                                scale: 5, bgra: [UInt8](repeating: 0, count: 140 * 200 * 4))
        host.publishCursorImage(width: 280, height: 400, hotspotX: 40, hotspotY: 40,
                                scale: 10, bgra: [UInt8](repeating: 0, count: 280 * 400 * 4))

        // 512×512 BGRA is 1 MiB, which + 9-byte header exceeds maxBodyLength (1 MiB).
        host.publishCursorImage(width: 512, height: 512, hotspotX: 0, hotspotY: 0,
                                scale: 1, bgra: [UInt8](repeating: 0, count: 512 * 512 * 4))

        // A valid 2× cursor afterward still arrives cleanly with no malformed stream.
        host.publishCursorImage(width: 56, height: 80, hotspotX: 8, hotspotY: 8,
                                scale: 2, bgra: [UInt8](repeating: 0xFF, count: 56 * 80 * 4))

        let decoded = decodeCursorImages(capture)
        #expect(!decoded.malformed)
        #expect(decoded.images.count == 1)
        #expect(decoded.images.first?.0 == 56)
        #expect(decoded.images.first?.1 == 80)
        #expect(decoded.images.first?.2 == 2)
    }

    @Test func validAndInvalidCursorImagesKeepViewerRunningEndToEnd() {
        let link = InProcLink(faults: .none)
        let host = HostEngine(width: 256, height: 192, transport: link.a)
        let viewer = ViewerEngine(transport: link.b, advertiseCursor: true)
        var seen: [(Int, Int, Int, Int, Int)] = []
        var failedReason: String?
        viewer.onCursorImage = { w, h, hx, hy, scale, _ in seen.append((w, h, hx, hy, scale)) }
        viewer.onFailed = { failedReason = $0 }
        link.a.onControl = { host.handleControl($0, nowUS: link.nowUS) }
        link.b.onControl = { viewer.handleControl($0, nowUS: link.nowUS) }
        host.start(nowUS: 0)
        link.advance(toUS: 300_000)
        #expect(host.state == .running && viewer.state == .running && host.cursorNegotiated)

        // Attempting to publish scale 10 must not poison the viewer's control stream.
        host.publishCursorImage(width: 280, height: 400, hotspotX: 40, hotspotY: 40,
                                scale: 10, bgra: [UInt8](repeating: 1, count: 280 * 400 * 4))
        // Publishing a valid 2× cursor succeeds and reaches the viewer.
        host.publishCursorImage(width: 56, height: 80, hotspotX: 10, hotspotY: 12,
                                scale: 2, bgra: [UInt8](repeating: 2, count: 56 * 80 * 4))
        link.advance(toUS: 600_000)

        #expect(failedReason == nil)
        #expect(viewer.state == .running)
        #expect(seen.count == 1)
        #expect(seen.first?.0 == 56 && seen.first?.1 == 80
                && seen.first?.2 == 10 && seen.first?.3 == 12 && seen.first?.4 == 2)
    }
}
