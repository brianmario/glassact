import AppKit
import SwiftUI

/// Window sizing for SwiftUI-hosted AppKit windows below macOS 27.
///
/// On macOS 27 SwiftUI sizes fixed-width, full-size-content windows to their
/// content (`.preferredContentSize`). Below 27 that can crash in an AppKit
/// update-constraints loop: on macOS 15.7.5 (Host first launch) and macOS
/// 26.6.2 (Viewer #173), resizing the window from constraints inside
/// `NSDisplayCycleFlush` (`_changeWindowFrameFromConstraintsIfNecessary`)
/// makes `NSHostingView` invalidate its safe-area / corner insets and post
/// `_postWindowNeedsUpdateConstraints` again until AppKit aborts.
///
/// Below macOS 27 we clear `sizingOptions` so `NSHostingController` never
/// drives `NSWindow` frame changes from Auto Layout constraints, and instead
/// size the window explicitly from `sizeThatFits(in:)` outside the display
/// cycle.
@MainActor
enum HostedWindowSizing {
    static var swiftUISizesWindows: Bool {
        if #available(macOS 27, *) { return true }
        return false
    }

    static var sizingOptions: NSHostingSizingOptions {
        swiftUISizesWindows ? [.preferredContentSize] : []
    }

    /// Initial content size before `window.center()`. On macOS 27
    /// `fittingSize` already reflects the content; below 27 `sizingOptions` is
    /// empty so `fittingSize` is zero and the first `sizeThatFits` runs before
    /// a `.fullSizeContentView` window's title-bar safe area is applied — two
    /// passes let that safe area settle before centering.
    static func fitInitial<V: View>(_ window: NSWindow, _ hosting: NSHostingController<V>) {
        if swiftUISizesWindows {
            window.setContentSize(hosting.view.fittingSize)
            return
        }
        for _ in 0..<2 {
            if !applyFit(window, hosting, pinTopLeft: false) { break }
        }
    }

    /// Below macOS 27: resize `window` to what `hosting` asks for, keeping the
    /// top-left corner fixed so the title bar stays put as content grows or
    /// shrinks. No-op on macOS 27 (where SwiftUI owns the size) or while the
    /// size already fits.
    static func fit<V: View>(_ window: NSWindow, _ hosting: NSHostingController<V>) {
        guard !swiftUISizesWindows else { return }
        _ = applyFit(window, hosting, pinTopLeft: true)
    }

    @discardableResult
    private static func applyFit<V: View>(_ window: NSWindow, _ hosting: NSHostingController<V>,
                                          pinTopLeft: Bool) -> Bool {
        window.layoutIfNeeded()
        let raw = hosting.sizeThatFits(in: NSSize(width: 10_000, height: 10_000))
        guard raw.width.isFinite, raw.height.isFinite else { return false }
        let fit = NSSize(width: ceil(raw.width), height: ceil(raw.height))
        let now = window.contentRect(forFrameRect: window.frame).size
        guard fit.width >= 1, fit.height >= 1,
              abs(fit.width - now.width) >= 1 || abs(fit.height - now.height) >= 1 else {
            return false
        }
        if pinTopLeft {
            let old = window.frame
            var next = window.frameRect(forContentRect: NSRect(origin: .zero, size: fit))
            next.origin.x = old.origin.x
            next.origin.y = old.maxY - next.height
            window.setFrame(next, display: true)
        } else {
            window.setContentSize(fit)
        }
        return true
    }
}
