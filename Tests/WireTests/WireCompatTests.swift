import Testing
import GlassActWire

/// Cross-version compatibility (§12): a Host and Viewer of different
/// releases must work together, so the wire only grows.
///
/// The fixtures are the bytes released builds (wire v4, 26.10.0 on) send for
/// one message of each type. Their parsers are strict, so a message they
/// know must keep exactly these bytes. Change an encoding and this fails:
/// add a new message type, or a caps bit (§3.8), instead.
@Suite struct WireCompatTests {
    static let control = [
        "010b047c0b78074001710e0000",
        "020b041100000004be05bc0302",
        "0308d20400000a00ff03",
        "0410080706050403020140420f0000000000",
        "0518080706050403020140420f00000000003a430f0000000000",
        "06104d000000000080007c0b4006000040ff",
        "07124d000000020003008403feca0df0efbeadde",
        "080101",
        "09042a000000",
        "0a0c630000000300010002000300",
        "0b058002900101",
        "0c110200010000000000020102030405060708",
        "0d0601be05bc0302",
        "0f060168656c6c6f",
        "1003640101",
        "0e0d057c0000000000180000000000",
        "111e010007000000054e6f7465730947726f6365726965730102000200020909",
        "120407000000",
        "13050220035802",
        "14160a7669657765722e6c6f670000000003000000414243",
        "150668c3a96c6c6f",
        "16080106436c61756465",
        "170a0500000007000000c800",
        "180705000000007b7d",
        "19080006706175736564",
        "1a0b4d6163426f6f6b20416972",
        "1b050109000000",
        "1c1040420f000000000080841e0000000000",
        "1d0101",
        "1e0101",
        "1f040014400b",
        "20080071020001000000",
        "210e030032000500a00f0000e02e0000",
        "220407000000",
        "232507000000020a7669657765722e6c6f67147669657765722d736e617073686f742e6a736f6e",
        "241007000000000a62756e646c652e7a6970",
        "2520020151110c3139322e3136382e312e31300251110b3130302e36342e302e3130",
        // display choice, text focus, overview snapshots & remote unlock, as Duo Desktop's builds send them
        // (github.com/Stratechery/duo-desktop); 0x63 remains reserved (Glass Act uses 0x1D HOST_NOTICE)
        "602401010000000653747564696fffffffff00000000000aa005c80000000301020001000107",
        "610d0300000001f6ffffff14000000",
        "622203000000000300000080f8ffff0000000080073804000f700801f6ffffff14000000",
        "64190194f8ffff7600000090028001df0000008200000001000d00",
        "6502e001",
        "660e0300000001e0010e010452494646",
        "6703027077",
        "680100",
    ]
    static let video = [
        "01120102000000000000000005d0020103010203",
        "02170102000000030000000140e20100000000000000000001",
        "030701020000000405",
        "041308000000000000004000400001020201020103",
        "050701020000000607",
    ]
    static let signInRequest = "010204616c6578020070770b4d6163426f6f6b20416972"
    static let signInResponse = "01040000"

    static func bytes(_ hex: String) -> [UInt8] {
        var out: [UInt8] = []
        var i = hex.startIndex
        while i < hex.endIndex {
            let j = hex.index(i, offsetBy: 2)
            out.append(UInt8(hex[i..<j], radix: 16)!)
            i = j
        }
        return out
    }

    @Test func everyTypeIsPinned() {
        #expect(WireCompatSamples.control.count == Self.control.count)
        #expect(Set(Self.control.map { Self.bytes($0)[0] })
                == Set(UInt8(0x01)...UInt8(0x25)).union(0x60...0x62).union(0x64...0x68),
                "a control type without a fixture; add one")
        #expect(WireCompatSamples.video.count == Self.video.count)
    }

    /// This build sends what released builds expect…
    @Test func encodingsAreUnchanged() {
        for (m, hex) in zip(WireCompatSamples.control, Self.control) {
            #expect(m.encoded() == Self.bytes(hex), "\(m)")
        }
        for (m, hex) in zip(WireCompatSamples.video, Self.video) {
            #expect(m.encodedForSend() == Self.bytes(hex), "\(m)")
        }
        #expect(WireCompatSamples.signInRequest.encoded() == Self.bytes(Self.signInRequest))
        #expect(WireCompatSamples.signInResponse.encoded() == Self.bytes(Self.signInResponse))
    }

    /// …and understands what they send.
    @Test func releasedMessagesParse() {
        for (m, hex) in zip(WireCompatSamples.control, Self.control) {
            var d = ControlDeframer()
            d.append(Self.bytes(hex))
            #expect(d.next() == .message(m))
        }
        for (m, hex) in zip(WireCompatSamples.video, Self.video) {
            var d = VideoDeframer()
            d.append(Self.bytes(hex))
            #expect(d.next() == .message(m))
        }
        #expect(SignInRequest.parse(Self.bytes(Self.signInRequest)) == WireCompatSamples.signInRequest)
        #expect(SignInResponse.parse(Self.bytes(Self.signInResponse)) == WireCompatSamples.signInResponse)
    }

    /// Every caps bit keeps its value (§3.8): a released peer reads a bit by its number. Bit 7,
    /// `videoAV1GlassAct`, is new in this release: released peers never send it (it was
    /// `videoOverlay` only before wire version 4) and ignore it; its pairings are AV1PairingTests'.
    @Test func capsBitsArePinned() {
        #expect(WireCaps.videoHEVC == 1 << 0)
        #expect(WireCaps.videoAV1 == 1 << 1)
        #expect(WireCaps.deliveryReports == 1 << 2)
        #expect(WireCaps.smoothnessPreference == 1 << 3)
        #expect(WireCaps.cursor == 1 << 4)
        #expect(WireCaps.geometryFinal == 1 << 5)
        #expect(WireCaps.windowList == 1 << 6)
        #expect(WireCaps.videoAV1GlassAct == 1 << 7)
        #expect(WireCaps.videoReducedFrames == 1 << 8)
        #expect(WireCaps.logUpload == 1 << 9)
        #expect(WireCaps.virtualDisplay == 1 << 10)
        #expect(WireCaps.agentControl == 1 << 11)
        #expect(WireCaps.hostDisplaySize == 1 << 12)
        #expect(WireCaps.lossyTiles == 1 << 13)
        #expect(WireCaps.highRefresh == 1 << 14)
        #expect(WireCaps.systemAudio == 1 << 15)
        #expect(WireCaps.audioOpus == 1 << 16)
        #expect(WireCaps.colorP3 == 1 << 17)
        #expect(WireCaps.color10Bit == 1 << 18)
        #expect(WireCaps.colorHDR == 1 << 19)
        #expect(WireCaps.audioOpus51 == 1 << 20)
        #expect(WireCaps.audioOpus71 == 1 << 21)
        #expect(WireCaps.videoMultiRegion == 1 << 22)
        #expect(WireCaps.diagnosticsBundle == 1 << 23)
        #expect(WireCaps.videoGSC4 == 1 << 24)
        #expect(WireCaps.hostEndpoints == 1 << 25)
        #expect(WireCaps.displayList == 1 << 31) // Duo Desktop's, as its builds send it
        #expect(PixelFormat.bgra8sRGB == 1)
        #expect(PixelFormat.rgb10a2 == 2)
        // Bits 26..30 remain unassigned after allocating bit 25 (`hostEndpoints`).
        let allDefinedCaps: UInt32 = WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.deliveryReports
            | WireCaps.smoothnessPreference | WireCaps.cursor | WireCaps.geometryFinal
            | WireCaps.windowList | WireCaps.videoAV1GlassAct | WireCaps.videoReducedFrames
            | WireCaps.logUpload | WireCaps.virtualDisplay | WireCaps.agentControl
            | WireCaps.hostDisplaySize | WireCaps.lossyTiles | WireCaps.highRefresh
            | WireCaps.systemAudio | WireCaps.audioOpus | WireCaps.colorP3
            | WireCaps.color10Bit | WireCaps.colorHDR | WireCaps.audioOpus51
            | WireCaps.audioOpus71 | WireCaps.videoMultiRegion | WireCaps.diagnosticsBundle
            | WireCaps.videoGSC4 | WireCaps.hostEndpoints | WireCaps.displayList
        #expect(allDefinedCaps & 0x7C00_0000 == 0)
        // the released fixtures' caps (26.10.0–26.12.7) are made of known bits only, and none of them is bit 7, 8, 13, or 14..25
        #expect(0x0E71 & WireCaps.videoAV1GlassAct == 0 && 0x0011 & WireCaps.videoAV1GlassAct == 0)
        #expect(0x0E71 & WireCaps.videoReducedFrames == 0 && 0x0011 & WireCaps.videoReducedFrames == 0)
        #expect(0x0E71 & WireCaps.lossyTiles == 0 && 0x0011 & WireCaps.lossyTiles == 0)
        #expect(0x0E71 & WireCaps.videoMultiRegion == 0 && 0x0011 & WireCaps.videoMultiRegion == 0)
        #expect(0x0E71 & WireCaps.diagnosticsBundle == 0 && 0x0011 & WireCaps.diagnosticsBundle == 0)
        #expect(0x0E71 & WireCaps.videoGSC4 == 0 && 0x0011 & WireCaps.videoGSC4 == 0)
        #expect(0x0E71 & WireCaps.hostEndpoints == 0 && 0x0011 & WireCaps.hostEndpoints == 0)
        // Transient lossy VP8 (`0x0C`) is never valid inside DELTA or CACHE (INV-3, INV-8);
        // lossless 10-bit bit-split VP8L (`0x0D`) is valid both top-level and inside DELTA / CACHE.
        #expect(Opcode.webp == 0x0C)
        #expect(!InnerOpcode.isValid(Opcode.webp))
        #expect(Opcode.webpl10 == 0x0D)
        #expect(InnerOpcode.isValid(Opcode.webpl10))
        #expect(KeyframeCodec.webpl10Striped == 4)
        #expect(KeyframeCodec.webpLossy10Striped == 5)
        // AV1 stays codec 3 under both AV1 bits; GSC4 is codec 4 under bit 24; a codec's own bit is unchanged
        #expect(VideoCodec.gsc4 == 4)
        #expect(VideoCodec.name(VideoCodec.gsc4) == "GSC4")
        #expect(WireCaps.bit(forVideoCodec: VideoCodec.av1) == WireCaps.videoAV1)
        #expect(WireCaps.bit(forVideoCodec: VideoCodec.gsc4) == WireCaps.videoGSC4)
        #expect(WireCaps.viewerBits(forVideoCodec: VideoCodec.av1, glassActAV1: true)
                == WireCaps.videoAV1 | WireCaps.videoAV1GlassAct)
        #expect(WireCaps.viewerBits(forVideoCodec: VideoCodec.av1, glassActAV1: false) == WireCaps.videoAV1)
        #expect(WireCaps.viewerBits(forVideoCodec: VideoCodec.hevc, glassActAV1: true) == WireCaps.videoHEVC)
        #expect(WireCaps.viewerBits(forVideoCodec: VideoCodec.gsc4, glassActAV1: true) == WireCaps.videoGSC4)
        #expect(WireCaps.viewerBits(forVideoCodec: VideoCodec.gsc4, glassActAV1: false) == WireCaps.videoGSC4)
    }

    /// A HELLO_OK carrying the new bit parses as any caps do (a u32, unknown bits kept).
    @Test func aHelloOKWithTheNewBitParses() {
        let message = ControlMessage.helloOK(ver: 4, caps: 0x0011 | WireCaps.videoAV1GlassAct, geoMode: 0,
                                             geoWidth: 0, geoHeight: 0, geoScale: 0)
        var d = ControlDeframer()
        d.append(message.encoded())
        #expect(d.next() == .message(message))
    }

    /// A newer peer's message types are skipped, and the stream carries on.
    @Test func unknownTypesAreSkipped() {
        var d = ControlDeframer()
        d.append([0x7F, 0x03, 1, 2, 3] + Self.bytes(Self.control[8]))
        #expect(d.next() == .skippedUnknown(type: 0x7F))
        #expect(d.next() == .message(WireCompatSamples.control[8]))
        #expect(!d.isMalformed)
    }

    /// A newer peer's fields appended to a fixed-layout message are ignored.
    @Test func appendedFieldsAreIgnored() {
        let hello = WireCompatSamples.control[0]
        var frame = hello.encoded()
        frame[1] += 2 // the one-byte length
        var d = ControlDeframer()
        d.append(frame + [0xAB, 0xCD])
        #expect(d.next() == .message(hello))
        #expect(!d.isMalformed)
        #expect(SignInRequest.parse(Self.bytes(Self.signInRequest) + [0, 0]) == WireCompatSamples.signInRequest)
        #expect(SignInResponse.parse(Self.bytes(Self.signInResponse) + [0, 0]) == WireCompatSamples.signInResponse)
    }
}
