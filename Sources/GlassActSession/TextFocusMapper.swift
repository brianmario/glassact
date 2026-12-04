public import CoreGraphics
public import Foundation
public import GlassActWire

/// Result of mapping a `WireTextFocus` (macOS global points) into normalized `[0, 1] × [0, 1]`
/// canvas coordinates for the shared display (§4.10).
public struct MappedTextFocus: Equatable, Sendable {
    /// Caret rectangle in normalized `[0, 1]` canvas space (top-left origin), if reported.
    public var caretNormalized: CGRect?
    /// Focused text-field rectangle in normalized `[0, 1]` canvas space (top-left origin), if reported.
    public var fieldNormalized: CGRect?
    /// Vertical fraction (`0...1`, top to bottom) that should stay visible above an on-screen keyboard.
    public var targetBottomFraction: CGFloat

    public init(caretNormalized: CGRect?, fieldNormalized: CGRect?, targetBottomFraction: CGFloat) {
        self.caretNormalized = caretNormalized
        self.fieldNormalized = fieldNormalized
        self.targetBottomFraction = targetBottomFraction
    }
}

/// Pure coordinate mapper for `TEXT_FOCUS` (`0x64`) geometry.
public enum TextFocusMapper {
    /// Tall text areas without a reported caret (e.g. Electron / web views) shouldn't yank the
    /// canvas to the bottom of the whole window; prefer the pointer if it lies inside the field.
    public static let tallFieldThresholdPoints: CGFloat = 100
    /// Margin allowed slightly outside `[0, 1]` before rejecting a rect as off-display.
    private static let boundsTolerance: CGFloat = 0.05

    /// Maps `focus` from macOS global points into normalized canvas space using `displayBounds`.
    /// Returns `nil` when `!focus.hasText` or no reported rect intersects `displayBounds`.
    public static func map(
        _ focus: WireTextFocus,
        displayBounds: CGRect,
        pointerNormalizedY: CGFloat? = nil
    ) -> MappedTextFocus? {
        guard focus.hasText, displayBounds.width > 0, displayBounds.height > 0 else { return nil }

        let caretNorm = normalizeRect(
            x: focus.caretX, y: focus.caretY, w: focus.caretW, h: focus.caretH,
            within: displayBounds
        )
        let fieldNorm = normalizeRect(
            x: focus.fieldX, y: focus.fieldY, w: focus.fieldW, h: focus.fieldH,
            within: displayBounds
        )

        let targetBottom: CGFloat
        if let caret = caretNorm {
            targetBottom = clamp01(caret.maxY)
        } else if let field = fieldNorm {
            if CGFloat(focus.fieldH) <= tallFieldThresholdPoints {
                targetBottom = clamp01(field.maxY)
            } else if let ptrY = pointerNormalizedY, ptrY >= field.minY, ptrY <= field.maxY {
                targetBottom = clamp01(ptrY)
            } else {
                let topBand = field.minY + min(field.height, 60 / displayBounds.height)
                targetBottom = clamp01(topBand)
            }
        } else {
            return nil
        }

        return MappedTextFocus(
            caretNormalized: caretNorm,
            fieldNormalized: fieldNorm,
            targetBottomFraction: targetBottom
        )
    }

    private static func normalizeRect(
        x: Int32, y: Int32, w: UInt16, h: UInt16, within display: CGRect
    ) -> CGRect? {
        guard w > 0, h > 0 else { return nil }
        let nx = (CGFloat(x) - display.minX) / display.width
        let ny = (CGFloat(y) - display.minY) / display.height
        let nw = CGFloat(w) / display.width
        let nh = CGFloat(h) / display.height
        let rect = CGRect(x: nx, y: ny, width: nw, height: nh)
        let allowed = CGRect(
            x: -boundsTolerance, y: -boundsTolerance,
            width: 1 + 2 * boundsTolerance, height: 1 + 2 * boundsTolerance
        )
        guard rect.intersects(allowed) else { return nil }
        return rect
    }

    private static func clamp01(_ v: CGFloat) -> CGFloat {
        min(1, max(0, v))
    }
}

/// Pure policy deciding when `TEXT_FOCUS` (`0x64`) should raise or dismiss the iPad on-screen
/// keyboard. Designed to feel natural without ever fighting a hardware keyboard, a manual
/// keyboard toggle, or background Mac focus changes:
/// - Only auto-shows after a recent direct touch (within `touchWindow` s) when no hardware
///   keyboard is attached.
/// - Never auto-dismisses a keyboard the user opened manually from the toolbar.
/// - If the user explicitly taps Hide Keyboard, stays hidden until their next direct touch.
public struct TextFocusKeyboardPolicy: Equatable, Sendable {
    public enum Action: Equatable, Sendable {
        case none
        case showKeyboard
        case hideKeyboard
    }

    public static let defaultTouchWindow: TimeInterval = 1.5

    public var touchWindow: TimeInterval
    public private(set) var hasText = false
    public private(set) var autoShown = false
    public private(set) var suppressAutoShowUntilNextTouch = false
    private var lastDirectTouchAt: TimeInterval?

    public init(touchWindow: TimeInterval = defaultTouchWindow) {
        self.touchWindow = touchWindow
    }

    /// Record a direct finger/pencil tap on the canvas. Returns `.showKeyboard` if the user
    /// re-tapped while a remote text field is already focused and the keyboard was hidden.
    @discardableResult
    public mutating func noteDirectTouch(
        at now: TimeInterval,
        keyboardVisible: Bool,
        hasHardwareKeyboard: Bool
    ) -> Action {
        lastDirectTouchAt = now
        suppressAutoShowUntilNextTouch = false
        if hasText, !keyboardVisible, !hasHardwareKeyboard {
            autoShown = true
            return .showKeyboard
        }
        return .none
    }

    /// The user tapped the toolbar Keyboard button manually: never auto-dismiss it.
    public mutating func keyboardOpenedManually() {
        autoShown = false
        suppressAutoShowUntilNextTouch = false
    }

    /// The user tapped Hide Keyboard on the accessory bar: don't immediately pop back up
    /// until they tap the screen again.
    public mutating func keyboardDismissedByUser() {
        autoShown = false
        suppressAutoShowUntilNextTouch = true
    }

    /// Process a `TEXT_FOCUS` transition from the host.
    public mutating func receivedTextFocus(
        hasText newHasText: Bool,
        at now: TimeInterval,
        keyboardVisible: Bool,
        hasHardwareKeyboard: Bool
    ) -> Action {
        let wasText = hasText
        hasText = newHasText
        let recentTouch = lastDirectTouchAt.map { now >= $0 && (now - $0) <= touchWindow } ?? false

        if newHasText {
            guard !hasHardwareKeyboard, !keyboardVisible, !suppressAutoShowUntilNextTouch, recentTouch else {
                return .none
            }
            autoShown = true
            return .showKeyboard
        } else {
            guard wasText, autoShown, keyboardVisible, recentTouch else {
                return .none
            }
            autoShown = false
            return .hideKeyboard
        }
    }

    public mutating func sessionEnded() {
        hasText = false
        autoShown = false
        suppressAutoShowUntilNextTouch = false
        lastDirectTouchAt = nil
    }
}
