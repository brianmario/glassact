import Foundation
public import GlassActCore
import GlassActGSCDecode

public extension ViewerVideoDecoders {
    /// Default Low Power Mode guard: iPadOS Low Power Mode suppresses GPU-decoded `GSC4`
    /// in favor of Media Engine hardware HEVC/AV1; macOS keeps `GSC4` available.
    static var isIPadLowPowerModeEnabled: Bool {
        #if os(iOS)
        ProcessInfo.processInfo.isLowPowerModeEnabled
        #else
        false
        #endif
    }

    /// Pre-warms `GSC4` Metal decoder compute pipelines asynchronously on `.userInitiated` QoS
    /// when this Mac or iPad has an `Apple7+` GPU whose working set fits 1080p+ `GSC4` (and iPad
    /// Low Power Mode is off), so opting into `GSC4` later in the session starts warm.
    static func prepareGSC4Metal(done: (@Sendable (_ ready: Bool) -> Void)? = nil) {
        let maxWorkingSet = GSCRegionDecoder.recommendedMaxWorkingSetSize
        guard GSCRegionDecoder.hasCapableGPU,
              !isIPadLowPowerModeEnabled,
              GSCRegionDecoder.fitsMetalWorkingSet(
                  width: 1920,
                  height: 1080,
                  maxWorkingSetBytes: maxWorkingSet
              )
        else {
            done?(false)
            return
        }
        GSCRegionDecoder.prepareMetal(done: done)
    }

    /// A Viewer's decoders with Glass Act's own AV1 and `GSC4` decoders (§4.6):
    /// - HEVC from VideoToolbox.
    /// - AV1 when the user opted in (`av1`), from VideoToolbox where this Mac or iPad decodes AV1
    ///   in hardware, else from `OwnAV1RegionDecoder`.
    /// - 8-bit 4:4:4 `GSC4` when the user opted in (`gsc4`, default `false`), this device has an
    ///   `Apple7+` Metal 3.1 GPU whose `recommendedMaxWorkingSetSize` fits the session's DPB +
    ///   3-buffer `IOSurface` ring (`fitsMetalWorkingSet`), and (on iPad) Low Power Mode is off.
    static func glassAct(av1: Bool, gsc4: Bool = false) -> ViewerVideoDecoders {
        let gsc4GPU = GSCRegionDecoder.hasCapableGPU
        let maxWorkingSet = GSCRegionDecoder.recommendedMaxWorkingSetSize
        let lowPower = isIPadLowPowerModeEnabled
        if gsc4 && gsc4GPU && !lowPower
            && GSCRegionDecoder.fitsMetalWorkingSet(width: 1920, height: 1080, maxWorkingSetBytes: maxWorkingSet) {
            GSCRegionDecoder.prepareMetal()
        }
        return glassAct(
            av1: av1,
            gsc4: gsc4,
            hardwareAV1: VTRegionDecoder.canDecodeAV1,
            hardwareAV1TenBit: VTRegionDecoder.canDecodeAV1_10Bit,
            gsc4GPU: gsc4GPU,
            maxWorkingSetBytes: maxWorkingSet,
            lowPowerMode: lowPower
        )
    }

    /// With hardware, working-set, and Low Power Mode answers given (tests).
    static func glassAct(
        av1: Bool,
        gsc4: Bool = false,
        hardwareAV1: Bool,
        hardwareAV1TenBit: Bool? = nil,
        gsc4GPU: Bool = false,
        maxWorkingSetBytes: UInt64 = 0,
        lowPowerMode: Bool = false
    ) -> ViewerVideoDecoders {
        let canOfferGSC4 = gsc4
            && gsc4GPU
            && !lowPowerMode
            && GSCRegionDecoder.fitsMetalWorkingSet(
                width: 1920,
                height: 1080,
                maxWorkingSetBytes: maxWorkingSetBytes
            )
        return offer(
            av1: av1,
            hardwareAV1: hardwareAV1,
            hardwareAV1TenBit: hardwareAV1TenBit,
            hardware: { VTRegionDecoder() },
            glassActAV1: { OwnAV1RegionDecoder() },
            glassActReducedFrames: OwnAV1RegionDecoder.showsReducedFramesCheaply,
            gsc4: canOfferGSC4,
            gsc4Decoder: { GSCRegionDecoder(backend: .auto) },
            gsc4FitsSize: { w, h in
                GSCRegionDecoder.fitsMetalWorkingSet(
                    width: w,
                    height: h,
                    maxWorkingSetBytes: maxWorkingSetBytes
                )
            }
        )
    }
}
