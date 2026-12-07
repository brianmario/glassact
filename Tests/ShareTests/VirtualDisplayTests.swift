import GlassActCore
import GlassActShare
import Testing

/// `VirtualDisplay`: wire-bounded max-point calculations.
@Suite struct VirtualDisplayTests {
    @Test func clampedMaxPointsBoundsToWireLimit() {
        let std2x = VirtualDisplay.clampedMaxPoints(widthPoints: 1470, heightPoints: 918, scale: 2)
        #expect(std2x.scale == 2)
        #expect(std2x.width == min(TileGrid.maxDimension / 2, 3840))
        #expect(std2x.height == min(TileGrid.maxDimension / 2, 2400))
        #expect(std2x.width * std2x.scale <= TileGrid.maxDimension)
        #expect(std2x.height * std2x.scale <= TileGrid.maxDimension)

        let std1x = VirtualDisplay.clampedMaxPoints(widthPoints: 1920, heightPoints: 1080, scale: 1)
        #expect(std1x.scale == 1)
        #expect(std1x.width == min(TileGrid.maxDimension, 3840))
        #expect(std1x.height == min(TileGrid.maxDimension, 2400))

        // Out-of-range scales clamp to 1...2.
        #expect(VirtualDisplay.clampedMaxPoints(widthPoints: 1280, heightPoints: 800, scale: 0).scale == 1)
        #expect(VirtualDisplay.clampedMaxPoints(widthPoints: 1280, heightPoints: 800, scale: 4).scale == 2)

        // Oversized requested points clamp cleanly to the wire ceiling.
        let huge = VirtualDisplay.clampedMaxPoints(widthPoints: 10_000, heightPoints: 10_000, scale: 2)
        #expect(huge.width == TileGrid.maxDimension / 2)
        #expect(huge.height == TileGrid.maxDimension / 2)
    }
}
