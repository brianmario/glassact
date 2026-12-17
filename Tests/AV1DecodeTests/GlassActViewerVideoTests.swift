import Foundation
import Testing
import GlassActAV1Decode
import GlassActCore
import GlassActGSCDecode
import GlassActWire

/// The apps' decoders (`ViewerVideoDecoders.glassAct`): VideoToolbox for HEVC, and for AV1
/// wherever it decodes AV1 in hardware; Glass Act's own decoder for AV1 where it doesn't; and
/// `GSCRegionDecoder` when opted in (`gsc4: true`) and hardware/working-set/Low-Power-Mode rules pass.
@Suite struct GlassActViewerVideoTests {
    @Test func withAV1HardwareVideoToolboxDecodesEverything() {
        let d = ViewerVideoDecoders.glassAct(av1: true, hardwareAV1: true)
        #expect(d.caps == WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct
                | WireCaps.videoReducedFrames | WireCaps.videoMultiRegion)
        #expect(d.supportsAV1_10Bit)
        #expect(d.decoder(forCodec: VideoCodec.av1) is VTRegionDecoder)
        #expect(d.decoder(forCodec: VideoCodec.hevc) is VTRegionDecoder)
        #expect(d.decoder(forCodec: VideoCodec.gsc4) == nil, "gsc4 defaults to false")

        let no10 = ViewerVideoDecoders.glassAct(av1: true, hardwareAV1: true, hardwareAV1TenBit: false)
        #expect(no10.caps == WireCaps.videoHEVC | WireCaps.videoAV1 | WireCaps.videoAV1GlassAct
                | WireCaps.videoReducedFrames | WireCaps.videoMultiRegion)
        #expect(!no10.supportsAV1_10Bit)
        #expect(no10.caps(forWidth: 1920, height: 1080, tenBit: true) == WireCaps.videoHEVC)
    }

    /// Reduced frames too, where Glass Act's decoder shows them for less than a full-size frame.
    @Test func withoutItGlassActsDecoderTakesAV1UnderItsOwnBit() {
        let d = ViewerVideoDecoders.glassAct(av1: true, hardwareAV1: false)
        let reduced = OwnAV1RegionDecoder.showsReducedFramesCheaply ? WireCaps.videoReducedFrames : 0
        #expect(d.caps == WireCaps.videoHEVC | WireCaps.videoAV1GlassAct | reduced)
        #expect(d.supportsAV1_10Bit)
        #expect(d.decoder(forCodec: VideoCodec.av1) is OwnAV1RegionDecoder)
        #expect(d.decoder(forCodec: VideoCodec.hevc) is VTRegionDecoder)
    }

    @Test(arguments: [true, false])
    func withAV1OffHEVCAlone(hardwareAV1: Bool) {
        let d = ViewerVideoDecoders.glassAct(av1: false, hardwareAV1: hardwareAV1)
        #expect(d.caps == WireCaps.videoHEVC)
        #expect(d.decoder(forCodec: VideoCodec.av1) == nil)
        #expect(d.decoder(forCodec: VideoCodec.gsc4) == nil)
    }

    @Test func gsc4OptInHonorsGPUWorkingSetAndLowPowerModeGates() {
        // 1. Capable GPU + ample working set (4 GiB) + Low Power Mode off -> offers videoGSC4 at 1080p & 5K.
        let full = ViewerVideoDecoders.glassAct(
            av1: true, gsc4: true, hardwareAV1: false,
            gsc4GPU: true, maxWorkingSetBytes: 4 << 30, lowPowerMode: false
        )
        #expect(full.caps & WireCaps.videoGSC4 != 0)
        #expect(full.caps(forWidth: 1920, height: 1080) & WireCaps.videoGSC4 != 0)
        #expect(full.caps(forWidth: 5120, height: 2880) & WireCaps.videoGSC4 != 0)
        #expect(full.decoder(forCodec: VideoCodec.gsc4) is GSCRegionDecoder)

        // 2. GSC4 alone (`av1: false, gsc4: true`).
        let gscOnly = ViewerVideoDecoders.glassAct(
            av1: false, gsc4: true, hardwareAV1: true,
            gsc4GPU: true, maxWorkingSetBytes: 4 << 30, lowPowerMode: false
        )
        #expect(gscOnly.caps == (WireCaps.videoHEVC | WireCaps.videoGSC4))
        #expect(gscOnly.decoder(forCodec: VideoCodec.av1) == nil)
        #expect(gscOnly.decoder(forCodec: VideoCodec.gsc4) is GSCRegionDecoder)

        // 3. No capable Apple7+ GPU (Intel / paravirtual VM) -> omits videoGSC4.
        let noGPU = ViewerVideoDecoders.glassAct(
            av1: false, gsc4: true, hardwareAV1: false,
            gsc4GPU: false, maxWorkingSetBytes: 4 << 30, lowPowerMode: false
        )
        #expect(noGPU.caps == WireCaps.videoHEVC)
        #expect(noGPU.decoder(forCodec: VideoCodec.gsc4) == nil)

        // 4. iPad Low Power Mode enabled -> omits videoGSC4 even on capable GPU.
        let lowPower = ViewerVideoDecoders.glassAct(
            av1: true, gsc4: true, hardwareAV1: true,
            gsc4GPU: true, maxWorkingSetBytes: 4 << 30, lowPowerMode: true
        )
        #expect(lowPower.caps & WireCaps.videoGSC4 == 0)
        #expect(lowPower.decoder(forCodec: VideoCodec.gsc4) == nil)

        // 5. Tiny working set (< 215 MiB) -> omits videoGSC4 everywhere.
        let tinyMem = ViewerVideoDecoders.glassAct(
            av1: false, gsc4: true, hardwareAV1: false,
            gsc4GPU: true, maxWorkingSetBytes: 128 << 20, lowPowerMode: false
        )
        #expect(tinyMem.caps & WireCaps.videoGSC4 == 0)
        #expect(tinyMem.decoder(forCodec: VideoCodec.gsc4) == nil)

        // 6. Medium working set (1 GiB: half = 512 MiB) -> fits 1080p (107 MiB) and iPad Retina (276 MiB),
        //    but strips videoGSC4 from HELLO_OK on a 5K Native canvas (716 MiB > 512 MiB)!
        let midMem = ViewerVideoDecoders.glassAct(
            av1: true, gsc4: true, hardwareAV1: false,
            gsc4GPU: true, maxWorkingSetBytes: 1 << 30, lowPowerMode: false
        )
        #expect(midMem.caps(forWidth: 1920, height: 1080) & WireCaps.videoGSC4 != 0)
        #expect(midMem.caps(forWidth: 2732, height: 2048) & WireCaps.videoGSC4 != 0)
        #expect(midMem.caps(forWidth: 5120, height: 2880) & WireCaps.videoGSC4 == 0)
    }

    /// The default asks this Mac: VideoToolbox's answer decides, and GSC4 stays off unless opted in.
    @Test func theDefaultAsksVideoToolbox() {
        let d = ViewerVideoDecoders.glassAct(av1: true)
        #expect((d.caps & WireCaps.videoAV1 != 0) == VTRegionDecoder.canDecodeAV1)
        #expect(d.caps & WireCaps.videoAV1GlassAct != 0)
        #expect(d.caps & WireCaps.videoGSC4 == 0)
        #expect((d.caps & WireCaps.videoReducedFrames != 0)
                == (VTRegionDecoder.canDecodeAV1 || OwnAV1RegionDecoder.showsReducedFramesCheaply))
        #expect(d.supportsAV1_10Bit == (VTRegionDecoder.canDecodeAV1 ? VTRegionDecoder.canDecodeAV1_10Bit : true))
    }
}
