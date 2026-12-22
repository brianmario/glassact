public import CoreGraphics
import Foundation
import GlassActCore

/// A virtual display at a viewer's exact size, so the shared picture fills a
/// screen whose shape no physical display mode matches (e.g. a 1470×918
/// MacBook Air full-screen area vs a Studio Display that only offers 16:9
/// modes, where Client Resolution leaves ~50 pt bars). The physical
/// displays mirror it while it exists, so the whole desktop lives at the
/// viewer's size.
///
/// Resizable in place (the viewer's window drives its size): new settings
/// on the same display keep its id and the mirroring — measured ~0.9 s, no
/// teardown. With a maximum larger than the mode macOS may pick the 1×
/// variant, so the 2× mode is selected explicitly (`selectMode`).
///
/// Uses CoreGraphics' CGVirtualDisplay family — SPI (present since macOS 11,
/// what Sidecar-style tools use), declared here as @objc protocols and bound
/// to the runtime classes; absent classes → `make` returns nil and the host
/// falls back to Client Resolution. Recipe measured on macOS 27: modes are
/// given in POINTS with `hiDPI = 1` and maxPixels at 2× — the display then
/// comes up in the HiDPI mode (1470×918 pt, 2940×1836 px); pixel-sized modes
/// produce no usable display.
///
/// The display lives as long as this object (and the process).
/// Main-thread confined; `@unchecked Sendable` only so main-actor Tasks can hold it.
public final class VirtualDisplay: @unchecked Sendable {
    public let displayID: CGDirectDisplayID
    public private(set) var widthPoints: Int
    public private(set) var heightPoints: Int
    public let scale: Int
    public private(set) var refreshRate: Int
    /// Largest size (points) this display can be resized to in place.
    public let maxWidthPoints: Int
    public let maxHeightPoints: Int
    private let display: NSObject

    public static var isAvailable: Bool {
        ["CGVirtualDisplayDescriptor", "CGVirtualDisplayMode", "CGVirtualDisplaySettings", "CGVirtualDisplay"]
            .allSatisfy { NSClassFromString($0) != nil }
    }

    /// Room to grow in place (a window going full screen): 3840×2400 pt
    /// at 2×, bounded by the wire canvas limit (`TileGrid.maxDimension`).
    public static func clampedMaxPoints(widthPoints: Int, heightPoints: Int, scale: Int) -> (width: Int, height: Int, scale: Int) {
        let s = max(1, min(2, scale))
        let maxW = min(TileGrid.maxDimension / s, max(widthPoints, 3840))
        let maxH = min(TileGrid.maxDimension / s, max(heightPoints, 2400))
        return (maxW, maxH, s)
    }

    private init(display: NSObject, id: CGDirectDisplayID, width: Int, height: Int, scale: Int,
                 maxWidth: Int, maxHeight: Int, refreshRate: Int) {
        self.display = display
        displayID = id
        widthPoints = width
        heightPoints = height
        self.scale = scale
        self.refreshRate = refreshRate
        maxWidthPoints = maxWidth
        maxHeightPoints = maxHeight
    }

    /// nil when the SPI is missing or the display couldn't be created.
    public static func make(widthPoints: Int, heightPoints: Int, scale: Int, highRefresh: Bool = false) -> VirtualDisplay? {
        guard isAvailable,
              let descriptorClass = NSClassFromString("CGVirtualDisplayDescriptor"),
              let displayClass = NSClassFromString("CGVirtualDisplay") else { return nil }
        let (maxW, maxH, s) = clampedMaxPoints(widthPoints: widthPoints, heightPoints: heightPoints, scale: scale)
        let descriptor = unsafeBitCast(descriptorClass, to: (any VirtualDisplayDescriptor.Type).self).init()
        descriptor.queue = DispatchQueue(label: "glassact.host.virtual-display")
        descriptor.name = "Glass Act Virtual Display"
        descriptor.maxPixelsWide = UInt32(maxW * s)
        descriptor.maxPixelsHigh = UInt32(maxH * s)
        // ~220 ppi at 2× — Retina-class, so macOS treats it as HiDPI.
        descriptor.sizeInMillimeters = CGSize(width: Double(maxW * s) / 220 * 25.4,
                                              height: Double(maxH * s) / 220 * 25.4)
        descriptor.vendorID = 0x5343 // "SC"
        descriptor.productID = 0x5644 // "VD"
        descriptor.serialNum = UInt32(widthPoints << 16 | heightPoints)
        // Advertise D65 Display P3 chromaticities so WindowServer and NLEs
        // recognize the virtual display as wide-gamut P3 (§4.10).
        descriptor.redPrimary = CGPoint(x: 0.68, y: 0.32)
        descriptor.greenPrimary = CGPoint(x: 0.265, y: 0.69)
        descriptor.bluePrimary = CGPoint(x: 0.15, y: 0.06)
        descriptor.whitePoint = CGPoint(x: 0.3127, y: 0.329)
        guard let descriptorObject = descriptor as? NSObject else { return nil }
        let display = unsafeBitCast(displayClass, to: (any VirtualDisplayObject.Type).self)
            .init(descriptor: descriptorObject)
        guard let displayObject = display as? NSObject,
              let rate = configure(display, width: widthPoints, height: heightPoints, scale: s, highRefresh: highRefresh),
              display.displayID != 0 else { return nil }
        return VirtualDisplay(display: displayObject, id: display.displayID, width: widthPoints, height: heightPoints,
                              scale: s, maxWidth: maxW, maxHeight: maxH, refreshRate: rate)
    }

    /// Install one mode at the requested size. Supplying two modes with
    /// identical dimensions lets WindowServer pick the slower one.
    static func applyRefreshRate(highRefresh: Bool, apply: (Int) -> Bool) -> Int? {
        if highRefresh && apply(120) { return 120 }
        return apply(60) ? 60 : nil
    }

    private static func configure(_ display: any VirtualDisplayObject, width: Int, height: Int,
                                  scale: Int, highRefresh: Bool) -> Int? {
        guard let modeClass = NSClassFromString("CGVirtualDisplayMode"),
              let settingsClass = NSClassFromString("CGVirtualDisplaySettings") else { return nil }
        return applyRefreshRate(highRefresh: highRefresh) { hz in
            let settings = unsafeBitCast(settingsClass, to: (any VirtualDisplaySettings.Type).self).init()
            let mode = unsafeBitCast(modeClass, to: (any VirtualDisplayMode.Type).self)
                .init(width: UInt32(width), height: UInt32(height), refreshRate: Double(hz))
            guard let modeObject = mode as? NSObject, let settingsObject = settings as? NSObject else { return false }
            settings.modes = [modeObject]
            settings.hiDPI = scale > 1 ? 1 : 0
            return display.applySettings(settingsObject)
        }
    }

    public func canResize(toWidth w: Int, height h: Int) -> Bool { w <= maxWidthPoints && h <= maxHeightPoints }

    /// New size in place (same display id; mirroring follows). The mode
    /// appears a moment later — then `selectMode()`.
    public func resize(widthPoints w: Int, heightPoints h: Int, highRefresh: Bool? = nil) -> Bool {
        guard canResize(toWidth: w, height: h),
              let rate = Self.configure(unsafeBitCast(display, to: (any VirtualDisplayObject).self),
                                        width: w, height: h, scale: scale,
                                        highRefresh: highRefresh ?? (refreshRate == 120)) else { return false }
        widthPoints = w
        heightPoints = h
        refreshRate = rate
        return true
    }

    private func matches(_ mode: CGDisplayMode) -> Bool {
        mode.width == widthPoints
            && mode.height == heightPoints
            && mode.pixelWidth == widthPoints * scale
            && mode.pixelHeight == heightPoints * scale
            && (mode.refreshRate == 0 || abs(mode.refreshRate - Double(refreshRate)) < 1)
    }

    /// Currently in its w×h mode at `scale`. macOS can move it to the 1×
    /// variant with the same pixels (e.g. after the Mac locks and its
    /// display sleeps, 1450×778@2x can come back as 2900×1556@1x —
    /// everything half-size for the viewer).
    public var isInMode: Bool {
        guard let cur = CGDisplayCopyDisplayMode(displayID) else { return false }
        return matches(cur)
    }

    /// The display is in its w×h mode at `scale` (selecting it if it is
    /// offered but not current). False until the mode exists and is set.
    @discardableResult
    public func selectMode() -> Bool {
        if isInMode { return true }
        let modes = (CGDisplayCopyAllDisplayModes(displayID, [kCGDisplayShowDuplicateLowResolutionModes: true]
                                                  as CFDictionary) as? [CGDisplayMode]) ?? []
        guard let target = modes.first(where: matches) else { return false }
        var config: CGDisplayConfigRef?
        guard CGBeginDisplayConfiguration(&config) == .success, let config else { return false }
        guard CGConfigureDisplayWithDisplayMode(config, displayID, target, nil) == .success else {
            CGCancelDisplayConfiguration(config)
            return false
        }
        guard CGCompleteDisplayConfiguration(config, .forAppOnly) == .success else {
            return false
        }
        return isInMode
    }

    /// The display is online (it appears a few hundred ms after creation).
    public var isOnline: Bool {
        var ids = [CGDirectDisplayID](repeating: 0, count: 16)
        var count: UInt32 = 0
        guard CGGetOnlineDisplayList(16, &ids, &count) == .success else { return false }
        return ids.prefix(Int(count)).contains(displayID)
    }

    /// Every other online display, i.e. the ones that should mirror it.
    public var physicalDisplays: [CGDirectDisplayID] {
        var ids = [CGDirectDisplayID](repeating: 0, count: 16)
        var count: UInt32 = 0
        guard CGGetOnlineDisplayList(16, &ids, &count) == .success else { return [] }
        return ids.prefix(Int(count)).filter { $0 != displayID }
    }

    /// Whether every physical display mirrors this one.
    public var isMirrored: Bool {
        let physical = physicalDisplays
        return !physical.isEmpty && physical.allSatisfy { CGDisplayMirrorsDisplay($0) == displayID }
    }

    /// Point the physical displays at this one (or back, `on: false`).
    /// `.forAppOnly`: macOS undoes it if the host exits, crash included.
    @discardableResult
    public func mirror(_ on: Bool) -> Bool {
        var config: CGDisplayConfigRef?
        guard CGBeginDisplayConfiguration(&config) == .success, let config else { return false }
        for id in physicalDisplays {
            CGConfigureDisplayMirrorOfDisplay(config, id, on ? displayID : kCGNullDirectDisplay)
        }
        return CGCompleteDisplayConfiguration(config, .forAppOnly) == .success
    }
}

// The SPI's shapes, bound with unsafeBitCast to the runtime classes. Swift
// derives the selectors (initWithWidth:height:refreshRate:, setHiDPI:, …).
@objc private protocol VirtualDisplayDescriptor: NSObjectProtocol {
    init()
    var queue: DispatchQueue { get set }
    var name: String { get set }
    var maxPixelsWide: UInt32 { get set }
    var maxPixelsHigh: UInt32 { get set }
    var sizeInMillimeters: CGSize { get set }
    var productID: UInt32 { get set }
    var vendorID: UInt32 { get set }
    var serialNum: UInt32 { get set }
    var redPrimary: CGPoint { get set }
    var greenPrimary: CGPoint { get set }
    var bluePrimary: CGPoint { get set }
    var whitePoint: CGPoint { get set }
}

@objc private protocol VirtualDisplayMode: NSObjectProtocol {
    init(width: UInt32, height: UInt32, refreshRate: Double)
}

@objc private protocol VirtualDisplaySettings: NSObjectProtocol {
    init()
    var modes: [NSObject] { get set }
    var hiDPI: UInt32 { get set }
}

@objc private protocol VirtualDisplayObject: NSObjectProtocol {
    init(descriptor: NSObject)
    @objc(applySettings:) func applySettings(_ settings: NSObject) -> Bool
    var displayID: UInt32 { get }
}
