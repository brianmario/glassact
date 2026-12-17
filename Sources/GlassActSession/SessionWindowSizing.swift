public import CoreGraphics
public import Foundation
import GlassActTransport
import GlassActWire

/// Display-mode scope under which the Mac Viewer remembers its session window's content size.
/// Modes with different sizing semantics keep separate entries so they don't clobber each other.
/// Single-window mode stays host-window-driven and is not tracked here.
public enum SessionWindowMode: String, CaseIterable, Equatable, Hashable, Sendable {
    /// Entire Display › Match This Mac (`GeometryMode.clientResolution`).
    case matchThisMac = "matchThisMac"
    /// Entire Display › Scale Down (`GeometryMode.scale`).
    case scale = "scale"
    /// Entire Display › Native (`GeometryMode.native`).
    case native = "native"
    /// Entire Display › Fit to Window (`GeometryMode.virtualDisplay`).
    case virtualDisplay = "virtualDisplay"

    public init?(geometryMode: UInt8) {
        switch geometryMode {
        case GeometryMode.clientResolution: self = .matchThisMac
        case GeometryMode.scale: self = .scale
        case GeometryMode.native: self = .native
        case GeometryMode.virtualDisplay: self = .virtualDisplay
        default: return nil
        }
    }

    /// Minimum content size (points) recorded or restored for this mode.
    /// Virtual Display matches the session window's `contentMinSize` (320×200).
    public var minimumContentSize: CGSize {
        switch self {
        case .virtualDisplay: CGSize(width: 320, height: 200)
        case .matchThisMac, .scale, .native: CGSize(width: 160, height: 120)
        }
    }

    /// Whether `connect()` sends the remembered content size in the initial handshake geometry
    /// (`setRequestedGeometry`), so the host negotiates the right size on the first frame.
    public var requestsWindowSizeAtHandshake: Bool {
        self == .virtualDisplay || self == .scale
    }
}

/// Pure geometry calculations for sizing and clamping Viewer session windows across displays,
/// aspect ratios, and connection modes.
public enum SessionWindowSizing {
    /// The largest size with `natural`'s aspect that fits `bound`, never past 1:1 unless
    /// `allowUpscale`. The height follows the rounded width, so the aspect is exact to the
    /// point and no sliver of the window goes uncovered.
    public static func aspectFitSize(_ natural: CGSize, within bound: CGSize, allowUpscale: Bool = false) -> CGSize {
        guard natural.width > 0, natural.height > 0, bound.width > 0, bound.height > 0 else {
            return CGSize(width: max(1, bound.width.rounded(.down)), height: max(1, bound.height.rounded(.down)))
        }
        let fit = min(allowUpscale ? .greatestFiniteMagnitude : 1,
                      min(bound.width / natural.width, bound.height / natural.height))
        let width = max(1, floor(natural.width * fit))
        let height = max(1, (width * natural.height / natural.width).rounded())
        return CGSize(width: width, height: height)
    }

    /// Clamp a content size (points) into `[minSize, maxSize]` as whole points, keeping
    /// `minSize <= maxSize` even on unusually small screens.
    public static func clampedSize(_ size: CGSize, minSize: CGSize, maxSize: CGSize) -> CGSize {
        let maxW = max(1, maxSize.width.rounded(.down))
        let maxH = max(1, maxSize.height.rounded(.down))
        let minW = min(max(1, minSize.width.rounded(.up)), maxW)
        let minH = min(max(1, minSize.height.rounded(.up)), maxH)
        let w = min(max(size.width.rounded(), minW), maxW)
        let h = min(max(size.height.rounded(), minH), maxH)
        return CGSize(width: w, height: h)
    }

    /// Handshake content size (points) for Fit to Window (`virtualDisplay`) and Scale Down (`scale`):
    /// the remembered size clamped to `[mode.minimumContentSize, screenMax]`, or `screenMax` when
    /// none is remembered for this host and mode.
    public static func handshakeContentSize(
        remembered: CGSize?,
        mode: SessionWindowMode,
        screenMax: CGSize
    ) -> CGSize {
        guard let remembered, remembered.width.isFinite, remembered.height.isFinite,
              remembered.width > 0, remembered.height > 0 else {
            return CGSize(width: max(1, screenMax.width.rounded(.down)),
                          height: max(1, screenMax.height.rounded(.down)))
        }
        return clampedSize(remembered, minSize: mode.minimumContentSize, maxSize: screenMax)
    }

    /// Fit `natural` into `bound` for an aspect-locked window restored from a remembered size.
    /// Avoids 1-point rounding drift when `bound` already matches `natural`'s aspect ratio,
    /// while cleanly aspect-fitting when the host's display shape changed (e.g. Displays menu
    /// switch) or `bound` was clamped on a smaller screen.
    public static func aspectFitRemembered(
        _ natural: CGSize,
        within bound: CGSize,
        screenMax: CGSize?
    ) -> CGSize {
        guard natural.width > 0, natural.height > 0 else { return bound }
        let width = max(1, bound.width.rounded())
        let idealHeight = max(1, (width * natural.height / natural.width).rounded())
        let maxWidth = screenMax.map { max(1, $0.width.rounded(.down)) } ?? .greatestFiniteMagnitude
        let maxHeight = screenMax.map { max(1, $0.height.rounded(.down)) } ?? .greatestFiniteMagnitude
        if width <= maxWidth, idealHeight <= maxHeight, abs(idealHeight - bound.height.rounded()) <= 1 {
            return CGSize(width: width, height: idealHeight)
        }
        return aspectFitSize(natural, within: bound, allowUpscale: true)
    }

    /// Initial content size (points) for the session window (`openCanvasWindow`).
    /// Pass `mode: nil` for single-window sessions and the temporary Lock Screen before window
    /// selection so remembered display sizes are never applied to them.
    public static func initialContentSize(
        natural: CGSize,
        visibleFrameSize: CGSize?,
        screenMax: CGSize?,
        mode: SessionWindowMode?,
        virtualMode: Bool,
        panMode: Bool,
        remembered: CGSize?,
        handshakeAppliedRemembered: Bool
    ) -> CGSize {
        let activeRemembered: CGSize? = {
            guard mode != nil, let r = remembered,
                  r.width.isFinite, r.height.isFinite, r.width > 0, r.height > 0 else { return nil }
            return r
        }()

        if virtualMode {
            // Normally connect() already requested the clamped remembered size so `natural` is 1:1.
            // If connect() didn't have the host's fingerprint yet (TOFU on a new address for a
            // known host) and the observed fingerprint already has a saved size, open at it here.
            if let r = activeRemembered, !handshakeAppliedRemembered, let screenMax {
                return clampedSize(r, minSize: SessionWindowMode.virtualDisplay.minimumContentSize,
                                   maxSize: screenMax)
            }
            if let screenMax, natural.width > screenMax.width || natural.height > screenMax.height {
                return clampedSize(natural, minSize: SessionWindowMode.virtualDisplay.minimumContentSize,
                                   maxSize: screenMax)
            }
            return natural
        }

        if panMode {
            if let r = activeRemembered {
                let maxW = min(screenMax?.width ?? natural.width, natural.width)
                let maxH = min(screenMax?.height ?? natural.height, natural.height)
                return clampedSize(r, minSize: (mode ?? .native).minimumContentSize,
                                   maxSize: CGSize(width: maxW, height: maxH))
            }
            if let vis = visibleFrameSize {
                return CGSize(width: floor(vis.width * 0.9), height: floor(vis.height * 0.9))
            }
            return natural
        }

        if let r = activeRemembered, let mode {
            let bound: CGSize
            if let screenMax {
                bound = clampedSize(r, minSize: mode.minimumContentSize, maxSize: screenMax)
            } else {
                bound = CGSize(width: max(r.width.rounded(), mode.minimumContentSize.width),
                               height: max(r.height.rounded(), mode.minimumContentSize.height))
            }
            return aspectFitRemembered(natural, within: bound, screenMax: screenMax)
        }

        if let vis = visibleFrameSize {
            return aspectFitSize(natural, within: CGSize(width: vis.width - 40, height: vis.height - 40))
        }
        return natural
    }
}

/// Bounded LRU ledger of remembered session window content sizes, keyed by host identity
/// (normalized 64-hex fingerprint preferred, `host:port` address fallback before TOFU) and
/// display mode. Pure value type; `SessionWindowSizeStore` persists it in `UserDefaults`.
public struct SessionWindowSizes: Equatable, Sendable {
    public static let defaultMaxEntries = 100

    public struct Entry: Equatable, Sendable {
        public var hostKey: String
        public var mode: SessionWindowMode
        public var width: Int
        public var height: Int

        public init(hostKey: String, mode: SessionWindowMode, width: Int, height: Int) {
            self.hostKey = hostKey
            self.mode = mode
            self.width = width
            self.height = height
        }

        public var size: CGSize { CGSize(width: width, height: height) }
    }

    /// Most recently used first.
    public private(set) var entries: [Entry]
    public let maxEntries: Int

    public init(entries: [Entry] = [], maxEntries: Int = defaultMaxEntries) {
        self.maxEntries = max(1, maxEntries)
        self.entries = Array(entries.prefix(self.maxEntries))
    }

    /// Decode from the property-list array stored in `UserDefaults`, skipping corrupt or
    /// unrecognized entries without discarding valid ones.
    public init(plist: Any?, maxEntries: Int = defaultMaxEntries) {
        self.maxEntries = max(1, maxEntries)
        guard let raw = plist as? [[String: Any]] else {
            self.entries = []
            return
        }
        var loaded: [Entry] = []
        var seen = Set<String>()
        for item in raw {
            guard let host = item["host"] as? String, !host.isEmpty,
                  let modeRaw = item["mode"] as? String,
                  let mode = SessionWindowMode(rawValue: modeRaw),
                  let width = item["width"] as? Int,
                  let height = item["height"] as? Int,
                  width >= Int(mode.minimumContentSize.width),
                  height >= Int(mode.minimumContentSize.height)
            else { continue }
            let dedupeKey = "\(host)\u{0}\(mode.rawValue)"
            guard seen.insert(dedupeKey).inserted else { continue }
            loaded.append(Entry(hostKey: host, mode: mode, width: width, height: height))
            if loaded.count >= self.maxEntries { break }
        }
        self.entries = loaded
    }

    public func plistRepresentation() -> [[String: Any]] {
        entries.map { entry in
            [
                "host": entry.hostKey,
                "mode": entry.mode.rawValue,
                "width": entry.width,
                "height": entry.height,
            ]
        }
    }

    /// Canonical host key from a fingerprint (`"fp:<64 lowercase hex>"`), or nil if empty/invalid.
    public static func fingerprintHostKey(_ fingerprint: String?) -> String? {
        guard let fingerprint, !fingerprint.isEmpty else { return nil }
        let normalized = QUICIdentity.normalize(fingerprint)
        guard normalized.count == 64, normalized.allSatisfy(\.isHexDigit) else { return nil }
        return "fp:\(normalized)"
    }

    /// Canonical host key from an address (`"addr:<lowercased host:port>"`), or nil if empty.
    public static func addressHostKey(_ addressKey: String?) -> String? {
        guard let addressKey else { return nil }
        let trimmed = addressKey.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !trimmed.isEmpty else { return nil }
        return "addr:\(trimmed)"
    }

    /// Look up the remembered content size for a host and mode (fingerprint preferred, address fallback).
    public func size(fingerprint: String?, addressKey: String?, mode: SessionWindowMode) -> CGSize? {
        if let fpKey = Self.fingerprintHostKey(fingerprint),
           let match = entries.first(where: { $0.hostKey == fpKey && $0.mode == mode }) {
            return match.size
        }
        if let addrKey = Self.addressHostKey(addressKey),
           let match = entries.first(where: { $0.hostKey == addrKey && $0.mode == mode }) {
            return match.size
        }
        return nil
    }

    /// Move the matching entry to the front of the LRU list. Returns true if the order changed.
    @discardableResult
    public mutating func promote(fingerprint: String?, addressKey: String?, mode: SessionWindowMode) -> Bool {
        let index: Int? = {
            if let fpKey = Self.fingerprintHostKey(fingerprint),
               let i = entries.firstIndex(where: { $0.hostKey == fpKey && $0.mode == mode }) {
                return i
            }
            if let addrKey = Self.addressHostKey(addressKey),
               let i = entries.firstIndex(where: { $0.hostKey == addrKey && $0.mode == mode }) {
                return i
            }
            return nil
        }()
        guard let index, index > 0 else { return false }
        let entry = entries.remove(at: index)
        entries.insert(entry, at: 0)
        return true
    }

    /// Record a user-chosen content size (whole points) for a host and mode.
    /// When a fingerprint is known, also drops any stale pre-TOFU address entry for the same mode.
    /// Returns true if the stored entries changed.
    @discardableResult
    public mutating func record(
        _ size: CGSize,
        fingerprint: String?,
        addressKey: String?,
        mode: SessionWindowMode
    ) -> Bool {
        guard size.width.isFinite, size.height.isFinite else { return false }
        let width = Int(size.width.rounded())
        let height = Int(size.height.rounded())
        let minSize = mode.minimumContentSize
        guard width >= Int(minSize.width), height >= Int(minSize.height) else { return false }
        let fpKey = Self.fingerprintHostKey(fingerprint)
        let addrKey = Self.addressHostKey(addressKey)
        guard let primaryKey = fpKey ?? addrKey else { return false }

        let newEntry = Entry(hostKey: primaryKey, mode: mode, width: width, height: height)
        let before = entries
        entries.removeAll { entry in
            entry.mode == mode && (entry.hostKey == primaryKey || (fpKey != nil && entry.hostKey == addrKey))
        }
        entries.insert(newEntry, at: 0)
        if entries.count > maxEntries {
            entries.removeSubrange(maxEntries...)
        }
        return entries != before
    }

    /// Promote any pre-TOFU `addr:` entries for `addressKey` to `fp:` once the host's key is known.
    /// Existing `fp:` entries for the same mode win over stale `addr:` entries.
    @discardableResult
    public mutating func migrateAddressToFingerprint(addressKey: String?, fingerprint: String?) -> Bool {
        guard let addrKey = Self.addressHostKey(addressKey),
              let fpKey = Self.fingerprintHostKey(fingerprint) else { return false }
        let before = entries
        var existingFpModes = Set(entries.filter { $0.hostKey == fpKey }.map(\.mode))
        var updated: [Entry] = []
        updated.reserveCapacity(entries.count)
        for var entry in entries {
            if entry.hostKey == addrKey {
                if existingFpModes.contains(entry.mode) { continue }
                entry.hostKey = fpKey
                existingFpModes.insert(entry.mode)
            }
            updated.append(entry)
        }
        entries = updated
        return entries != before
    }

    /// Remove all remembered sizes for the given fingerprint and/or address key.
    @discardableResult
    public mutating func forget(fingerprint: String? = nil, addressKey: String? = nil) -> Bool {
        let fpKey = Self.fingerprintHostKey(fingerprint)
        let addrKey = Self.addressHostKey(addressKey)
        guard fpKey != nil || addrKey != nil else { return false }
        let beforeCount = entries.count
        entries.removeAll { entry in
            (fpKey != nil && entry.hostKey == fpKey) || (addrKey != nil && entry.hostKey == addrKey)
        }
        return entries.count != beforeCount
    }
}

/// `UserDefaults`-backed store for remembered session window sizes.
@MainActor
public final class SessionWindowSizeStore {
    public static let defaultKey = "glassact.viewer.windowSizes"

    private let defaults: UserDefaults
    private let key: String
    private var ledger: SessionWindowSizes

    public init(
        defaults: UserDefaults = .standard,
        key: String = defaultKey,
        maxEntries: Int = SessionWindowSizes.defaultMaxEntries
    ) {
        self.defaults = defaults
        self.key = key
        self.ledger = SessionWindowSizes(plist: defaults.array(forKey: key), maxEntries: maxEntries)
    }

    public var entries: [SessionWindowSizes.Entry] { ledger.entries }

    /// Thread-safe value snapshot of the remembered window sizes for lazy handshake resolution.
    public func snapshot() -> SessionWindowSizes { ledger }

    public func size(fingerprint: String?, addressKey: String?, mode: SessionWindowMode) -> CGSize? {
        ledger.size(fingerprint: fingerprint, addressKey: addressKey, mode: mode)
    }

    public func promote(fingerprint: String?, addressKey: String?, mode: SessionWindowMode) {
        if ledger.promote(fingerprint: fingerprint, addressKey: addressKey, mode: mode) {
            persist()
        }
    }

    public func save(_ size: CGSize, fingerprint: String?, addressKey: String?, mode: SessionWindowMode) {
        if ledger.record(size, fingerprint: fingerprint, addressKey: addressKey, mode: mode) {
            persist()
        }
    }

    public func migrateAddressToFingerprint(addressKey: String?, fingerprint: String?) {
        if ledger.migrateAddressToFingerprint(addressKey: addressKey, fingerprint: fingerprint) {
            persist()
        }
    }

    public func forget(fingerprint: String? = nil, addressKey: String? = nil) {
        if ledger.forget(fingerprint: fingerprint, addressKey: addressKey) {
            persist()
        }
    }

    private func persist() {
        if ledger.entries.isEmpty {
            defaults.removeObject(forKey: key)
        } else {
            defaults.set(ledger.plistRepresentation(), forKey: key)
        }
    }
}
