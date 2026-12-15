public import CoreGraphics
import Foundation
public import GlassActWire
import ImageIO
import UniformTypeIdentifiers

/// Spatial layout of the host's offered displays for the Display Overview popover (§4.10).
/// Pure value type shared by the Mac and iPad Viewers.
public struct DisplayOverviewLayout: Equatable, Sendable {
    public struct Tile: Equatable, Sendable, Identifiable {
        public var id: UInt32
        public var name: String
        public var detail: String
        public var isMain: Bool
        public var isShown: Bool
        public var isPending: Bool
        /// Position and size inside `[0, 1] × [0, 1]` (top-left origin, matching SwiftUI & macOS
        /// global display coordinates).
        public var normalizedFrame: CGRect
        public var pointWidth: Int
        public var pointHeight: Int

        public init(
            id: UInt32, name: String, detail: String,
            isMain: Bool, isShown: Bool, isPending: Bool,
            normalizedFrame: CGRect, pointWidth: Int, pointHeight: Int
        ) {
            self.id = id
            self.name = name
            self.detail = detail
            self.isMain = isMain
            self.isShown = isShown
            self.isPending = isPending
            self.normalizedFrame = normalizedFrame
            self.pointWidth = pointWidth
            self.pointHeight = pointHeight
        }
    }

    /// Width / height of the union of all display frames (clamped to a reasonable UI range).
    public var aspectRatio: CGFloat
    public var tiles: [Tile]

    public init(aspectRatio: CGFloat = 16.0 / 9.0, tiles: [Tile] = []) {
        self.aspectRatio = aspectRatio
        self.tiles = tiles
    }

    /// Computes a normalized spatial arrangement from `picker`'s display list.
    public static func layout(for picker: DisplayPicker) -> DisplayOverviewLayout {
        let displays = picker.displays
        let itemsByID = Dictionary(uniqueKeysWithValues: picker.items.map { ($0.id, $0) })
        guard !displays.isEmpty else { return DisplayOverviewLayout() }

        let validBounds = displays.allSatisfy { $0.width > 0 && $0.height > 0 }
        if !validBounds {
            // Degenerate geometry fallback: evenly spaced horizontal strip.
            let n = CGFloat(displays.count)
            let tiles = displays.enumerated().map { idx, d in
                let item = itemsByID[d.displayID]
                return Tile(
                    id: d.displayID,
                    name: item?.name ?? (d.name.isEmpty ? "Display" : d.name),
                    detail: item?.detail ?? "\(d.width) × \(d.height)",
                    isMain: d.isMain,
                    isShown: item?.isShown ?? (d.displayID == picker.shownID),
                    isPending: item?.isPending ?? (d.displayID == picker.pendingID),
                    normalizedFrame: CGRect(x: CGFloat(idx) / n, y: 0, width: 1 / n, height: 1),
                    pointWidth: Int(d.width),
                    pointHeight: Int(d.height)
                )
            }
            return DisplayOverviewLayout(aspectRatio: max(1.2, n * 16.0 / 9.0), tiles: tiles)
        }

        var minX = Double.greatestFiniteMagnitude
        var minY = Double.greatestFiniteMagnitude
        var maxX = -Double.greatestFiniteMagnitude
        var maxY = -Double.greatestFiniteMagnitude
        for d in displays {
            let x0 = Double(d.x)
            let y0 = Double(d.y)
            let x1 = x0 + Double(d.width)
            let y1 = y0 + Double(d.height)
            minX = min(minX, x0)
            minY = min(minY, y0)
            maxX = max(maxX, x1)
            maxY = max(maxY, y1)
        }
        let totalW = max(1, maxX - minX)
        let totalH = max(1, maxY - minY)

        let tiles = displays.map { d -> Tile in
            let item = itemsByID[d.displayID]
            let frame = CGRect(
                x: (Double(d.x) - minX) / totalW,
                y: (Double(d.y) - minY) / totalH,
                width: Double(d.width) / totalW,
                height: Double(d.height) / totalH
            )
            return Tile(
                id: d.displayID,
                name: item?.name ?? (d.name.isEmpty ? "Display" : d.name),
                detail: item?.detail ?? ("\(d.width) × \(d.height)" + (d.isMain ? " · Main" : "")),
                isMain: d.isMain,
                isShown: item?.isShown ?? (d.displayID == picker.shownID),
                isPending: item?.isPending ?? (d.displayID == picker.pendingID),
                normalizedFrame: frame,
                pointWidth: Int(d.width),
                pointHeight: Int(d.height)
            )
        }

        return DisplayOverviewLayout(aspectRatio: CGFloat(totalW / totalH), tiles: tiles)
    }
}

/// Hardened ImageIO decoder for host-supplied display thumbnails and overview snapshots (§4.10).
/// Decodes strictly as the codec claimed on the wire (WebP, AVIF, or JPEG) and enforces pixel
/// dimension bounds so untrusted host bytes never traverse arbitrary ImageIO decoders (PDF, TIFF…).
public enum DisplaySnapshotImage {
    public static let defaultMaxDimension = 1024

    public static func decodeCGImage(
        bytes: [UInt8],
        format: UInt8,
        maxDimension: Int = defaultMaxDimension
    ) -> CGImage? {
        guard !bytes.isEmpty, maxDimension > 0 else { return nil }
        let expected: UTType
        switch format {
        case WindowThumbFormat.webpLossy:
            expected = .webP
        case WindowThumbFormat.avif:
            expected = UTType("public.avif") ?? .heif
        case WindowThumbFormat.jpeg:
            expected = .jpeg
        default:
            return nil
        }
        let hint: [CFString: Any] = [kCGImageSourceTypeIdentifierHint: expected.identifier]
        guard let source = CGImageSourceCreateWithData(Data(bytes) as CFData, hint as CFDictionary),
              let actualType = CGImageSourceGetType(source) as String?,
              actualType == expected.identifier,
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = props[kCGImagePropertyPixelWidth] as? Int,
              let height = props[kCGImagePropertyPixelHeight] as? Int,
              (1...maxDimension).contains(width),
              (1...maxDimension).contains(height) else {
            return nil
        }
        return CGImageSourceCreateImageAtIndex(source, 0, nil)
    }
}

/// Caches overview snapshots (`0x66 DISPLAY_SNAPSHOT`) and inline `0x60 DISPLAY_LIST` thumbnails
/// per display ID, pruning removed displays and tracking in-flight refresh progress.
public struct DisplaySnapshotCache: Equatable, Sendable {
    public struct Entry: Equatable, Sendable {
        public var format: UInt8
        public var width: UInt16
        public var height: UInt16
        public var bytes: [UInt8]
        /// True when populated from a fresh `DISPLAY_SNAPSHOT` rather than `DISPLAY_LIST.thumb`.
        public var isFreshSnapshot: Bool

        public init(format: UInt8, width: UInt16, height: UInt16, bytes: [UInt8], isFreshSnapshot: Bool) {
            self.format = format
            self.width = width
            self.height = height
            self.bytes = bytes
            self.isFreshSnapshot = isFreshSnapshot
        }
    }

    public private(set) var entries: [UInt32: Entry] = [:]
    public private(set) var revision: Int = 0
    public private(set) var isRefreshing: Bool = false
    private var pendingRefreshIDs: Set<UInt32> = []

    public init() {}

    /// Reconcile cached entries with an updated `DisplayPicker` list, seeding any missing entries
    /// from inline `WireDisplay.thumb` bytes and pruning displays that disappeared.
    public mutating func sync(with displays: [WireDisplay]) {
        let validIDs = Set(displays.map(\.displayID))
        var changed = false
        for existingID in Array(entries.keys) where !validIDs.contains(existingID) {
            entries.removeValue(forKey: existingID)
            changed = true
        }
        for d in displays {
            if entries[d.displayID] == nil, d.thumbFormat != WindowThumbFormat.none, !d.thumb.isEmpty {
                entries[d.displayID] = Entry(
                    format: d.thumbFormat, width: d.thumbWidth, height: d.thumbHeight,
                    bytes: d.thumb, isFreshSnapshot: false
                )
                changed = true
            }
        }
        pendingRefreshIDs.formIntersection(validIDs)
        if pendingRefreshIDs.isEmpty { isRefreshing = false }
        if changed { revision &+= 1 }
    }

    /// Record that a `DISPLAY_SNAPSHOT_REQUEST` went out for `displayIDs`.
    public mutating func beginRefresh(for displayIDs: [UInt32]) {
        pendingRefreshIDs = Set(displayIDs)
        isRefreshing = !pendingRefreshIDs.isEmpty
    }

    /// Store an incoming `DISPLAY_SNAPSHOT` and update refresh progress.
    public mutating func record(_ snapshot: WireDisplaySnapshot) {
        if snapshot.format != WindowThumbFormat.none, !snapshot.bytes.isEmpty {
            entries[snapshot.displayID] = Entry(
                format: snapshot.format, width: snapshot.width, height: snapshot.height,
                bytes: snapshot.bytes, isFreshSnapshot: true
            )
            revision &+= 1
        }
        pendingRefreshIDs.remove(snapshot.displayID)
        if pendingRefreshIDs.isEmpty { isRefreshing = false }
    }

    /// End an in-flight refresh after a timeout (e.g. host locked or older host that ignores 0x65).
    public mutating func finishRefresh() {
        pendingRefreshIDs.removeAll()
        isRefreshing = false
    }

    public mutating func clear() {
        entries.removeAll()
        pendingRefreshIDs.removeAll()
        isRefreshing = false
        revision &+= 1
    }
}
