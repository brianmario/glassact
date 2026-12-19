import GlassActWire
import Testing

@Suite("HOST_ENDPOINTS wire format (§3.5, §3.8, §6, §12)")
struct HostEndpointsWireTests {
    @Test func roundTripsValidEndpointsAndPreservesUnknownFutureKind() {
        let endpoints = [
            WireHostEndpoint(kind: HostEndpointKind.tailscale, port: 4433, host: "100.88.12.4"),
            WireHostEndpoint(kind: HostEndpointKind.tailscale, port: 4433, host: "fd7a:115c:a1e0::abcd:1234"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4433, host: "192.168.1.42"),
            WireHostEndpoint(kind: HostEndpointKind.lan, port: 4434, host: "Studio-Mac.local"),
            WireHostEndpoint(kind: 0x7F, port: 4500, host: "future.example.net"),
        ]
        let msg = ControlMessage.hostEndpoints(endpoints: endpoints)
        let bytes = msg.encoded()

        var d = ControlDeframer()
        d.append(bytes)
        #expect(d.next() == .message(msg))
        #expect(!d.isMalformed)

        // Empty list is valid (e.g. all external interfaces temporarily down).
        let empty = ControlMessage.hostEndpoints(endpoints: [])
        d.append(empty.encoded())
        #expect(d.next() == .message(empty))

        // §12 forward-compatibility: trailing bytes appended inside body by a newer Host are ignored.
        var bodyWithExtra = Array(bytes.dropFirst(2)) // 1B type + 1B varint length
        bodyWithExtra.append(contentsOf: [0xAA, 0xBB])
        let extendedFrame = [UInt8(0x25), UInt8(bodyWithExtra.count)] + bodyWithExtra
        d.append(extendedFrame)
        #expect(d.next() == .message(msg))
        #expect(!d.isMalformed)
    }

    @Test func rejectsMalformedHostEndpointsPayloads_INV6() {
        func parses(_ rawBody: [UInt8]) -> Bool {
            var frame: [UInt8] = [0x25]
            var n = UInt32(rawBody.count)
            while n >= 0x80 {
                frame.append(UInt8((n & 0x7F) | 0x80))
                n >>= 7
            }
            frame.append(UInt8(n))
            frame.append(contentsOf: rawBody)
            var d = ControlDeframer()
            d.append(frame)
            _ = d.next()
            return !d.isMalformed
        }

        // 1. Count > maxHostEndpoints (17 > 16)
        var tooMany: [UInt8] = [17]
        for i in 0..<17 {
            let h = Array("10.0.0.\(i)".utf8)
            tooMany += [1, 0x51, 0x11, UInt8(h.count)] + h
        }
        #expect(!parses(tooMany))

        // 2. Port == 0
        let zeroPort: [UInt8] = [1, 1, 0x00, 0x00, 4] + Array("host".utf8)
        #expect(!parses(zeroPort))

        // 3. Empty hostLen == 0
        let emptyHost: [UInt8] = [1, 1, 0x51, 0x11, 0]
        #expect(!parses(emptyHost))

        // 4. Host > 253 bytes (254)
        let oversizeHost: [UInt8] = [1, 1, 0x51, 0x11, 254] + Array(repeating: UInt8(ascii: "a"), count: 254)
        #expect(!parses(oversizeHost))

        // 5. Host containing ASCII whitespace or control bytes
        let whitespaceHost: [UInt8] = [1, 1, 0x51, 0x11, 7] + Array("bad ip ".utf8)
        #expect(!parses(whitespaceHost))
        let newlineHost: [UInt8] = [1, 1, 0x51, 0x11, 5] + Array("a.b\nc".utf8)
        #expect(!parses(newlineHost))

        // 6. Invalid UTF-8
        let badUTF8: [UInt8] = [1, 1, 0x51, 0x11, 2, 0xFF, 0xFE]
        #expect(!parses(badUTF8))

        // 7. Count claims 10 entries in a 4-byte body
        #expect(!parses([10, 1, 2, 3]))
    }
}
