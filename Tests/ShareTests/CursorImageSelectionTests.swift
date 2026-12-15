import CoreGraphics
import Testing
import GlassActShare

@Suite struct CursorImageSelectionTests {
    /// Real macOS `NSCursor.currentSystem.image` ships 1×, 2×, 5×, and 10×
    /// Accessibility-zoom bitmaps (e.g. 280×400@10x = 448 KB). Picking 10×
    /// violates CURSOR_IMAGE's scale ≤ 4 bound and disconnects every Viewer.
    @Test func macOSSystemCursorPicksRetina2xAndSkipsZoomReps() {
        let choice = CursorImageSelection.pick(
            pointWidth: 28,
            representations: [
                (28, 40),    // 1×
                (56, 80),    // 2×
                (140, 200),  // 5× (Accessibility zoom)
                (280, 400),  // 10× (Accessibility zoom)
            ]
        )
        #expect(choice == CursorImageSelection.Choice(index: 1, width: 56, height: 80, scale: 2))
    }

    @Test func prefers2xOver3xAnd4xWhenAvailable() {
        let choice = CursorImageSelection.pick(
            pointWidth: 32,
            representations: [
                (32, 32),    // 1×
                (64, 64),    // 2×
                (96, 96),    // 3×
                (128, 128),  // 4×
            ]
        )
        #expect(choice == CursorImageSelection.Choice(index: 1, width: 64, height: 64, scale: 2))
    }

    @Test func fallsBackToWireValid3xOr4xWhenNo2xExists() {
        let choice = CursorImageSelection.pick(
            pointWidth: 32,
            representations: [
                (128, 128),  // 4×
                (96, 96),    // 3×
                (320, 320),  // 10×
            ]
        )
        #expect(choice == CursorImageSelection.Choice(index: 1, width: 96, height: 96, scale: 3))
    }

    @Test func rejects512x512BecauseHeaderPlusPayloadExceedsMaxBodyLength() {
        // 512×512×4 = 1 MiB, plus 9-byte CURSOR_IMAGE header exceeds maxBodyLength (1 MiB).
        #expect(!CursorImageSelection.isWireValid(width: 512, height: 512, scale: 1))
        #expect(CursorImageSelection.isWireValid(width: 512, height: 511, scale: 1))
        #expect(!CursorImageSelection.isWireValid(width: 513, height: 64, scale: 1))
        #expect(!CursorImageSelection.isWireValid(width: 56, height: 80, scale: 5))
        #expect(!CursorImageSelection.isWireValid(width: 56, height: 80, scale: 0))
    }

    @Test func oversizedOnlyRepsFallBackToWireValidRasterizationSize() {
        let choice = CursorImageSelection.pick(
            pointWidth: 28,
            representations: [(140, 200), (280, 400)]
        )
        #expect(choice == nil)

        let target = CursorImageSelection.fallbackTargetSize(pointSize: CGSize(width: 28, height: 40))
        #expect(target == CursorImageSelection.TargetSize(width: 56, height: 80, scale: 2))
    }

    @Test func fallbackTargetSizeClampsHugePointSizesToWireBounds() {
        // At 2× this would be 600×600 (> 512), so it drops to 1× (300×300).
        let medium = CursorImageSelection.fallbackTargetSize(pointSize: CGSize(width: 300, height: 300))
        #expect(medium == CursorImageSelection.TargetSize(width: 300, height: 300, scale: 1))

        // Even at 1×, 600×600 exceeds 512 and 512×512 exceeds maxCursorImageBytes.
        let huge = CursorImageSelection.fallbackTargetSize(pointSize: CGSize(width: 600, height: 600))
        #expect(huge != nil)
        if let huge {
            #expect(huge.scale == 1)
            #expect(CursorImageSelection.isWireValid(width: huge.width, height: huge.height, scale: huge.scale))
        }
    }

    @Test func invalidInputsReturnNil() {
        #expect(CursorImageSelection.pick(pointWidth: 0, representations: [(32, 32)]) == nil)
        #expect(CursorImageSelection.pick(pointWidth: .nan, representations: [(32, 32)]) == nil)
        #expect(CursorImageSelection.pick(pointWidth: 32, representations: [(0, 32), (32, 0)]) == nil)
        #expect(CursorImageSelection.fallbackTargetSize(pointSize: CGSize(width: 0, height: 32)) == nil)
        #expect(CursorImageSelection.fallbackTargetSize(pointSize: CGSize(width: CGFloat.infinity, height: 32)) == nil)
    }
}
