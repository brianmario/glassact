import CoreGraphics
import GlassActCore
@testable import GlassActShare
import GlassActWire
import Testing

/// `UITreeBuilder`: fail-closed trust/scope gates and finite-frame clamping.
@Suite struct UITreeBuilderTests {
    @Test func clampedFrameIntsRoundsClampsAndRejectsNonFinite() {
        #expect(UITreeBuilder.clampedFrameInts(CGRect(x: 10.6, y: -4.2, width: 100.4, height: 200.5))
                == [11, -4, 100, 201])
        #expect(UITreeBuilder.clampedFrameInts(CGRect(x: -5_000_000, y: 5_000_000, width: 9_000_000, height: 10))
                == [-1_000_000, 1_000_000, 1_000_000, 10])
        #expect(UITreeBuilder.clampedFrameInts(CGRect(x: CGFloat.nan, y: 0, width: 10, height: 10)) == nil)
        #expect(UITreeBuilder.clampedFrameInts(CGRect(x: 0, y: CGFloat.infinity, width: 10, height: 10)) == nil)
    }

    @Test func buildFailsClosedOnTrustScopeAndMissingPinnedWindow() {
        let untrusted = UITreeBuilder.build(
            windowID: 0,
            scope: .display(minX: 0, minY: 0, width: 1920, height: 1080),
            maxNodes: 100,
            isTrusted: false,
            toCanvas: { $0 }
        )
        #expect(untrusted.status == UITreeStatus.notPermitted)
        #expect(untrusted.json.isEmpty)

        // Single-window scope refuses a different requested window ID.
        let refused = UITreeBuilder.build(
            windowID: 99,
            scope: .window(42),
            maxNodes: 100,
            isTrusted: true,
            toCanvas: { $0 }
        )
        #expect(refused.status == UITreeStatus.refused)
        #expect(refused.json.isEmpty)

        // Single-window scope without a pinned AX window fails closed with .noWindow.
        let unpinned = UITreeBuilder.build(
            windowID: 42,
            scope: .window(42),
            pinnedWindow: nil,
            maxNodes: 100,
            isTrusted: true,
            toCanvas: { $0 }
        )
        #expect(unpinned.status == UITreeStatus.noWindow)
        #expect(unpinned.json.isEmpty)
    }
}
