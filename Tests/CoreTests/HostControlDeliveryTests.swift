import Foundation
import Testing
@testable import GlassActCore
import GlassActWire

/// Control bytes and resets are authorized by the transport that delivered
/// them, not by whichever session happens to be current when a queued block
/// runs (`HostControlDelivery`).
@Suite struct HostControlDeliveryTests {
    static func running(on transport: CaptureTransport) -> HostEngine {
        let host = HostEngine(width: 64, height: 64, transport: transport)
        host.start(nowUS: 0)
        host.handleControl(Data(ControlMessage.helloOK(ver: WireVersion.current, caps: 0, geoMode: 0,
                                                       geoWidth: 0, geoHeight: 0, geoScale: 0).encoded()),
                           nowUS: 1_000)
        return host
    }

    /// Viewer A's control callback fires and is delayed before reaching
    /// `encodeQueue`; Viewer B is adopted and handshakes; A's bytes arrive now.
    /// Nothing from A may reach B's engine or handlers.
    @Test func anEarlierViewersDelayedBytesNeverReachTheNewViewersEngine() {
        let tA = CaptureTransport(), tB = CaptureTransport()
        let delayedFromA: [Data] = [
            Data(ControlMessage.input(kind: 5, x: 0, y: 0, a: 36, b: 0).encoded()),
            Data(ControlMessage.clipboard(format: 1, data: Array("from-a".utf8)).encoded()),
            Data(ControlMessage.displaySelect(displayID: 2, placePointer: false, pointerX: 0, pointerY: 0).encoded()),
            Data(ControlMessage.displaySnapshotRequest(maxSide: 480).encoded()),
            Data(ControlMessage.uiTreeRequest(requestID: 9, windowID: 0, maxNodes: 100).encoded()),
        ]
        var engine: HostEngine? = Self.running(on: tA)
        var sessionTransport: AnyObject? = tA

        let engineB = Self.running(on: tB)
        var heardByB: [String] = []
        engineB.onInput = { k, _, _, _, _ in heardByB.append("input \(k)") }
        engineB.onClipboard = { _, _ in heardByB.append("clipboard") }
        engineB.onDisplaySelect = { id, _, _, _ in heardByB.append("display \(id)") }
        engineB.onDisplaySnapshotRequest = { side in heardByB.append("snapshot \(side)") }
        engineB.onUITreeRequest = { id, _, _ in heardByB.append("uitree \(id)") }
        engine = engineB
        sessionTransport = tB

        for bytes in delayedFromA {
            HostControlDelivery.engine(current: engine, sessionTransport: sessionTransport, deliveredBy: tA)?
                .handleControl(bytes, nowUS: 2_000)
        }
        #expect(heardByB.isEmpty)
        #expect(HostControlDelivery.engine(current: engine, sessionTransport: sessionTransport, deliveredBy: tA) == nil)

        // B's own messages still reach B.
        HostControlDelivery.engine(current: engine, sessionTransport: sessionTransport, deliveredBy: tB)?
            .handleControl(Data(ControlMessage.displaySelect(displayID: 3, placePointer: false,
                                                             pointerX: 0, pointerY: 0).encoded()),
                           nowUS: 3_000)
        #expect(heardByB == ["display 3"])
    }

    /// An in-session geometry rebuild replaces the engine on the SAME
    /// transport: bytes from that transport transparently flow to the new
    /// engine, while the superseded engine is rejected if checked against it.
    @Test func inSessionRebuildOnSameTransportKeepsReceivingBytes() {
        let tB = CaptureTransport()
        let first = Self.running(on: tB)
        let rebuilt = Self.running(on: tB)
        var seen: [UInt16] = []
        rebuilt.onDisplaySnapshotRequest = { seen.append($0) }

        #expect(HostControlDelivery.engine(current: rebuilt, sessionTransport: tB, deliveredBy: tB) === rebuilt)
        #expect(first.isBound(to: tB) && rebuilt.isBound(to: tB))
        HostControlDelivery.engine(current: rebuilt, sessionTransport: tB, deliveredBy: tB)?
            .handleControl(Data(ControlMessage.displaySnapshotRequest(maxSide: 320).encoded()), nowUS: 2_000)
        #expect(seen == [320])
    }

    @Test func anEngineNotBoundToTheDeliveringTransportReadsNothing() {
        let tA = CaptureTransport(), tB = CaptureTransport()
        let engineA = Self.running(on: tA)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: tB, deliveredBy: tB) == nil)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: tB, deliveredBy: tA) == nil)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: tA, deliveredBy: tB) == nil)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: tA, deliveredBy: tA) === engineA)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: tA, deliveredBy: nil) == nil)
        #expect(HostControlDelivery.engine(current: nil, sessionTransport: tA, deliveredBy: tA) == nil)
        #expect(HostControlDelivery.engine(current: engineA, sessionTransport: nil, deliveredBy: tA) == nil)
    }
}
