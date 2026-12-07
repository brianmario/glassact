import Foundation
import GlassActShare
import Testing

/// `HostClipboardBridge`: outbound polling, concealed password-manager filtering,
/// inbound write echo suppression, and screen-lock change-count resync.
@Suite struct HostClipboardBridgeTests {
    private final class FakePasteboard: HostPasteboard {
        var changeCount = 10
        var typeIdentifiers: [String] = ["public.utf8-plain-text"]
        var stringValue: String? = "initial"

        func setLocal(_ text: String, types: [String] = ["public.utf8-plain-text"]) {
            stringValue = text
            typeIdentifiers = types
            changeCount += 1
        }

        func readString() -> String? { stringValue }
        func writeString(_ string: String) {
            stringValue = string
            typeIdentifiers = ["public.utf8-plain-text"]
            changeCount += 1
        }
    }

    @Test func outboundSendsOnChangeAndSuppressesRepeats() {
        let pb = FakePasteboard()
        let bridge = HostClipboardBridge(pasteboard: pb, pollInterval: 60)
        defer { bridge.stop() }

        var sent: [(UInt8, String)] = []
        bridge.start(canSend: { true }, send: { fmt, bytes in
            sent.append((fmt, String(bytes: bytes, encoding: .utf8) ?? ""))
        })

        // Initial snapshot must not send pre-existing pasteboard content.
        bridge.pollOnce()
        #expect(sent.isEmpty)

        // New local copy sends once.
        pb.setLocal("hello world")
        bridge.pollOnce()
        bridge.pollOnce()
        #expect(sent.count == 1)
        #expect(sent[0].0 == 1 && sent[0].1 == "hello world")
    }

    @Test func concealedPasswordManagerItemIsNeverSent() {
        let pb = FakePasteboard()
        let bridge = HostClipboardBridge(pasteboard: pb, pollInterval: 60)
        defer { bridge.stop() }

        var sentCount = 0
        bridge.start(canSend: { true }, send: { _, _ in sentCount += 1 })

        pb.setLocal("s3cr3t!", types: ["public.utf8-plain-text", "org.nspasteboard.ConcealedType"])
        bridge.pollOnce()
        #expect(sentCount == 0)

        pb.setLocal("temp-otp", types: ["public.utf8-plain-text", "org.nspasteboard.TransientType"])
        bridge.pollOnce()
        #expect(sentCount == 0)
    }

    @Test func inboundApplyWritesPasteboardWithoutEchoingOutbound() {
        let pb = FakePasteboard()
        let bridge = HostClipboardBridge(pasteboard: pb, pollInterval: 60)
        defer { bridge.stop() }

        var sent: [String] = []
        bridge.start(canSend: { true }, send: { _, bytes in
            sent.append(String(bytes: bytes, encoding: .utf8) ?? "")
        })

        // Unsupported format is ignored.
        bridge.applyInbound(format: 2, data: Array("ignored".utf8))
        #expect(pb.stringValue == "initial")

        let beforeCount = pb.changeCount
        bridge.applyInbound(format: 1, data: Array("from-viewer".utf8))
        #expect(pb.stringValue == "from-viewer")
        #expect(pb.changeCount == beforeCount + 1)

        // Polling right after inbound apply must not echo back to the viewer.
        bridge.pollOnce()
        #expect(sent.isEmpty)

        // Duplicate inbound payload does not rewrite the pasteboard.
        bridge.applyInbound(format: 1, data: Array("from-viewer".utf8))
        #expect(pb.changeCount == beforeCount + 1)
    }

    @Test func lockedGateAndSyncChangeCountPreventLeakingLockedCopies() {
        let pb = FakePasteboard()
        let bridge = HostClipboardBridge(pasteboard: pb, pollInterval: 60)
        defer { bridge.stop() }

        var locked = true
        var sent: [String] = []
        bridge.start(canSend: { !locked }, send: { _, bytes in
            sent.append(String(bytes: bytes, encoding: .utf8) ?? "")
        })

        pb.setLocal("copied-while-locked")
        bridge.pollOnce()
        #expect(sent.isEmpty)

        // Unlock resyncs the pasteboard counter so the locked copy never ships.
        bridge.syncChangeCount()
        locked = false
        bridge.pollOnce()
        #expect(sent.isEmpty)

        // Subsequent unlocked copy ships normally.
        pb.setLocal("copied-after-unlock")
        bridge.pollOnce()
        #expect(sent == ["copied-after-unlock"])
    }
}
