import GlassActWire
import Testing

@Suite struct ColorTests {
    @Test func colorModeMetadataAndFallbackChain() {
        #expect(ColorMode.sRGB8.pixelFormat == PixelFormat.bgra8sRGB)
        #expect(!ColorMode.sRGB8.is10Bit && !ColorMode.sRGB8.isWideGamut && !ColorMode.sRGB8.isHDR)
        #expect(ColorMode.sRGB8.requiredCaps == 0)
        #expect(ColorMode.sRGB8.fallback == nil)

        #expect(ColorMode.p3_8.pixelFormat == PixelFormat.bgra8sRGB)
        #expect(!ColorMode.p3_8.is10Bit && ColorMode.p3_8.isWideGamut && !ColorMode.p3_8.isHDR)
        #expect(ColorMode.p3_8.requiredCaps == WireCaps.colorP3)
        #expect(ColorMode.p3_8.fallback == .sRGB8)

        #expect(ColorMode.p3_10.pixelFormat == PixelFormat.rgb10a2)
        #expect(ColorMode.p3_10.is10Bit && ColorMode.p3_10.isWideGamut && !ColorMode.p3_10.isHDR)
        #expect(ColorMode.p3_10.requiredCaps == (WireCaps.colorP3 | WireCaps.color10Bit))
        #expect(ColorMode.p3_10.fallback == .p3_8)

        #expect(ColorMode.p3HDR10.pixelFormat == PixelFormat.rgb10a2)
        #expect(ColorMode.p3HDR10.is10Bit && ColorMode.p3HDR10.isWideGamut && ColorMode.p3HDR10.isHDR)
        #expect(ColorMode.p3HDR10.requiredCaps == WireCaps.colorAll)
        #expect(ColorMode.p3HDR10.fallback == .p3_10)
    }

    @Test func negotiateIntersectsAndEnforcesHierarchy() {
        // Legacy peers (0 caps on either side) stay sRGB8.
        #expect(ColorMode.negotiate(hostCaps: 0, viewerCaps: WireCaps.colorAll) == .sRGB8)
        #expect(ColorMode.negotiate(hostCaps: WireCaps.colorAll, viewerCaps: 0) == .sRGB8)

        // Exact intersection tiers.
        #expect(ColorMode.negotiate(hostCaps: WireCaps.colorAll, viewerCaps: WireCaps.colorP3) == .p3_8)
        #expect(ColorMode.negotiate(hostCaps: WireCaps.colorAll,
                                    viewerCaps: WireCaps.colorP3 | WireCaps.color10Bit) == .p3_10)
        #expect(ColorMode.negotiate(hostCaps: WireCaps.colorAll, viewerCaps: WireCaps.colorAll) == .p3HDR10)
        #expect(ColorMode.negotiate(hostCaps: WireCaps.colorP3 | WireCaps.color10Bit,
                                    viewerCaps: WireCaps.colorAll) == .p3_10)

        // Malformed / non-hierarchical caps: 10-bit requires P3; HDR requires P3 + 10-bit.
        #expect(ColorMode.negotiate(hostCaps: WireCaps.color10Bit, viewerCaps: WireCaps.color10Bit) == .sRGB8)
        #expect(ColorMode.negotiate(hostCaps: WireCaps.colorHDR, viewerCaps: WireCaps.colorHDR) == .sRGB8)
        #expect(ColorMode.negotiate(hostCaps: WireCaps.colorP3 | WireCaps.colorHDR,
                                    viewerCaps: WireCaps.colorP3 | WireCaps.colorHDR) == .p3_8)
    }

    @Test func fromHelloValidatesPixfmtAgainstNegotiatedCaps() {
        #expect(ColorMode.fromHello(pixfmt: PixelFormat.bgra8sRGB, hostCaps: 0, viewerRequestedCaps: 0) == .sRGB8)
        #expect(ColorMode.fromHello(pixfmt: PixelFormat.bgra8sRGB, hostCaps: WireCaps.colorAll,
                                    viewerRequestedCaps: 0) == .sRGB8)
        #expect(ColorMode.fromHello(pixfmt: PixelFormat.bgra8sRGB, hostCaps: WireCaps.colorAll,
                                    viewerRequestedCaps: WireCaps.colorP3) == .p3_8)
        // Initial pre-finalization HELLO (pixfmt=1, caps=colorAll) resolves to p3_8 even when viewer wants HDR.
        #expect(ColorMode.fromHello(pixfmt: PixelFormat.bgra8sRGB, hostCaps: WireCaps.colorAll,
                                    viewerRequestedCaps: WireCaps.colorAll) == .p3_8)

        // pixfmt = 2 requires both peers to have colorP3 | color10Bit.
        #expect(ColorMode.fromHello(pixfmt: PixelFormat.rgb10a2,
                                    hostCaps: WireCaps.colorP3 | WireCaps.color10Bit,
                                    viewerRequestedCaps: WireCaps.colorP3 | WireCaps.color10Bit) == .p3_10)
        #expect(ColorMode.fromHello(pixfmt: PixelFormat.rgb10a2,
                                    hostCaps: WireCaps.colorAll,
                                    viewerRequestedCaps: WireCaps.colorP3 | WireCaps.color10Bit) == .p3_10)
        #expect(ColorMode.fromHello(pixfmt: PixelFormat.rgb10a2,
                                    hostCaps: WireCaps.colorAll,
                                    viewerRequestedCaps: WireCaps.colorAll) == .p3HDR10)

        // Unnegotiated or unknown pixel formats are rejected.
        #expect(ColorMode.fromHello(pixfmt: PixelFormat.rgb10a2, hostCaps: WireCaps.colorAll,
                                    viewerRequestedCaps: WireCaps.colorP3) == nil)
        #expect(ColorMode.fromHello(pixfmt: PixelFormat.rgb10a2, hostCaps: WireCaps.colorP3,
                                    viewerRequestedCaps: WireCaps.colorAll) == nil)
        #expect(ColorMode.fromHello(pixfmt: PixelFormat.rgb10a2, hostCaps: WireCaps.color10Bit,
                                    viewerRequestedCaps: WireCaps.color10Bit) == nil)
        #expect(ColorMode.fromHello(pixfmt: 3, hostCaps: WireCaps.colorAll,
                                    viewerRequestedCaps: WireCaps.colorAll) == nil)
        #expect(ColorMode.fromHello(pixfmt: 0, hostCaps: 0, viewerRequestedCaps: 0) == nil)
    }

    @Test func colorPreferenceGatesCapsByDisplayCapabilities() {
        // sRGB display never advertises P3, 10-bit, or HDR.
        for pref in ColorPreference.allCases {
            #expect(pref.requestedCaps(displaySupportsP3: false, displaySupportsEDR: false) == 0)
            #expect(pref.requestedCaps(displaySupportsP3: false, displaySupportsEDR: true) == 0)
        }
        // P3 SDR display: Automatic -> P3, 10-bit -> P3|10-bit, HDR -> degrades to P3|10-bit.
        #expect(ColorPreference.automatic.requestedCaps(displaySupportsP3: true, displaySupportsEDR: false)
                == WireCaps.colorP3)
        #expect(ColorPreference.tenBit.requestedCaps(displaySupportsP3: true, displaySupportsEDR: false)
                == (WireCaps.colorP3 | WireCaps.color10Bit))
        #expect(ColorPreference.hdr.requestedCaps(displaySupportsP3: true, displaySupportsEDR: false)
                == (WireCaps.colorP3 | WireCaps.color10Bit))

        // P3 + EDR display: Automatic stays P3 (opt-in for 10-bit/HDR), HDR adds colorHDR.
        #expect(ColorPreference.automatic.requestedCaps(displaySupportsP3: true, displaySupportsEDR: true)
                == WireCaps.colorP3)
        #expect(ColorPreference.tenBit.requestedCaps(displaySupportsP3: true, displaySupportsEDR: true)
                == (WireCaps.colorP3 | WireCaps.color10Bit))
        #expect(ColorPreference.hdr.requestedCaps(displaySupportsP3: true, displaySupportsEDR: true)
                == WireCaps.colorAll)
    }
}
