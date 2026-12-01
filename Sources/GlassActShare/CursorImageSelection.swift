public import CoreGraphics
import GlassActWire

/// Picks or sizes a host cursor bitmap representation within `CURSOR_IMAGE`
/// (0x0C) wire bounds (§3.5: 1–512 px per side, scale 1–4, BGRA payload within
/// `ControlMessage.maxCursorImageBytes`).
///
/// macOS's `NSCursor.currentSystem.image` ships Accessibility-zoom bitmaps at
/// 5× and 10× (e.g. 280×400 = 448 KB) alongside 1× and 2×. Picking the widest
/// bitmap unbounded sends `scale = 10`, which every Viewer rejects as a
/// malformed control stream.
public enum CursorImageSelection {
    /// Preferred maximum scale when picking a bitmap representation: 2× stays
    /// native Retina crisp on every Mac and iPad Viewer without sending 4×
    /// larger bitmaps when an app provides 3×/4× assets.
    public static let preferredMaxScale = 2

    public struct Choice: Equatable, Sendable {
        /// Index into the supplied representations array.
        public var index: Int
        public var width: Int
        public var height: Int
        public var scale: Int

        public init(index: Int, width: Int, height: Int, scale: Int) {
            self.index = index
            self.width = width
            self.height = height
            self.scale = scale
        }
    }

    public struct TargetSize: Equatable, Sendable {
        public var width: Int
        public var height: Int
        public var scale: Int

        public init(width: Int, height: Int, scale: Int) {
            self.width = width
            self.height = height
            self.scale = scale
        }
    }

    /// True if `(width, height, scale)` fits every `CURSOR_IMAGE` wire bound.
    public static func isWireValid(width: Int, height: Int, scale: Int) -> Bool {
        guard width >= 1, height >= 1,
              width <= ControlMessage.maxCursorDimension,
              height <= ControlMessage.maxCursorDimension,
              scale >= 1, scale <= ControlMessage.maxCursorScale else { return false }
        let (pixels, overflow1) = width.multipliedReportingOverflow(by: height)
        guard !overflow1 else { return false }
        let (bytes, overflow2) = pixels.multipliedReportingOverflow(by: 4)
        return !overflow2 && bytes <= ControlMessage.maxCursorImageBytes
    }

    /// Integer pixel-to-point scale for `pixelsWide` against `pointWidth`, or
    /// `nil` if inputs are invalid or the rounded scale exceeds `maxCursorScale`.
    public static func wireScale(pixelsWide: Int, pointWidth: CGFloat) -> Int? {
        guard pixelsWide >= 1, pointWidth.isFinite, pointWidth > 0 else { return nil }
        let ratio = (CGFloat(pixelsWide) / pointWidth).rounded()
        guard ratio.isFinite, ratio <= CGFloat(ControlMessage.maxCursorScale) else { return nil }
        let scale = max(1, Int(ratio))
        return scale <= ControlMessage.maxCursorScale ? scale : nil
    }

    /// Picks the best wire-valid bitmap representation for a cursor whose logical
    /// width is `pointWidth` points:
    /// 1. Sharpest wire-valid representation with `scale <= preferredMaxScale` (2×).
    /// 2. Otherwise, smallest wire-valid representation with `scale <= maxCursorScale` (4×).
    /// 3. `nil` if none is wire-valid (caller should rasterize at `fallbackTargetSize`).
    public static func pick(
        pointWidth: CGFloat,
        representations: [(pixelsWide: Int, pixelsHigh: Int)],
        preferredMaxScale: Int = Self.preferredMaxScale
    ) -> Choice? {
        guard pointWidth.isFinite, pointWidth > 0 else { return nil }
        var bestPreferred: Choice?
        var bestHigher: Choice?
        for (idx, rep) in representations.enumerated() {
            guard let scale = wireScale(pixelsWide: rep.pixelsWide, pointWidth: pointWidth),
                  isWireValid(width: rep.pixelsWide, height: rep.pixelsHigh, scale: scale) else {
                continue
            }
            let candidate = Choice(index: idx, width: rep.pixelsWide, height: rep.pixelsHigh, scale: scale)
            if scale <= preferredMaxScale {
                if let current = bestPreferred {
                    if candidate.width > current.width
                        || (candidate.width == current.width && candidate.height > current.height) {
                        bestPreferred = candidate
                    }
                } else {
                    bestPreferred = candidate
                }
            } else {
                if let current = bestHigher {
                    if candidate.width < current.width
                        || (candidate.width == current.width && candidate.height < current.height) {
                        bestHigher = candidate
                    }
                } else {
                    bestHigher = candidate
                }
            }
        }
        return bestPreferred ?? bestHigher
    }

    /// Wire-valid rasterization size when no bitmap representation fits directly
    /// (e.g. vector cursors or images that only have 5×/10× bitmaps). Picks the
    /// sharpest scale from `preferredMaxScale` down to 1× that fits, shrinking at
    /// 1× if the logical point size itself exceeds the wire limits.
    public static func fallbackTargetSize(
        pointSize: CGSize,
        preferredMaxScale: Int = Self.preferredMaxScale
    ) -> TargetSize? {
        guard pointSize.width.isFinite, pointSize.height.isFinite,
              pointSize.width > 0, pointSize.height > 0 else { return nil }
        let capScale = min(max(1, preferredMaxScale), ControlMessage.maxCursorScale)
        for scale in stride(from: capScale, through: 1, by: -1) {
            let w = max(1, Int((pointSize.width * CGFloat(scale)).rounded()))
            let h = max(1, Int((pointSize.height * CGFloat(scale)).rounded()))
            if isWireValid(width: w, height: h, scale: scale) {
                return TargetSize(width: w, height: h, scale: scale)
            }
        }
        let maxDim = CGFloat(ControlMessage.maxCursorDimension)
        let dimFactor = min(maxDim / pointSize.width, maxDim / pointSize.height)
        let maxPixels = CGFloat(ControlMessage.maxCursorImageBytes / 4)
        let areaFactor = (maxPixels / (pointSize.width * pointSize.height)).squareRoot()
        let factor = min(dimFactor, areaFactor)
        guard factor.isFinite, factor > 0 else { return nil }
        var w = max(1, min(ControlMessage.maxCursorDimension, Int((pointSize.width * factor).rounded(.down))))
        var h = max(1, min(ControlMessage.maxCursorDimension, Int((pointSize.height * factor).rounded(.down))))
        while !isWireValid(width: w, height: h, scale: 1) && (w > 1 || h > 1) {
            if w >= h { w -= 1 } else { h -= 1 }
        }
        return isWireValid(width: w, height: h, scale: 1) ? TargetSize(width: w, height: h, scale: 1) : nil
    }
}
