import AppKit
import GlassActSession
import GlassActWire
import Observation
import SwiftUI

/// Observable state backing the Mac Viewer's spatial Display Overview popover (§4.10).
@MainActor @Observable
final class DisplayOverviewModel {
    var picker = DisplayPicker()
    var cache = DisplaySnapshotCache()
    var hostScreenLocked = false
    var decodedImages: [UInt32: CGImage] = [:]

    private var decodeGenerations: [UInt32: Int] = [:]

    func update(picker: DisplayPicker) {
        self.picker = picker
        let oldEntries = cache.entries
        cache.sync(with: picker.displays)
        // Drop decoded images for displays that disappeared.
        let validIDs = Set(picker.displays.map(\.displayID))
        for id in Array(decodedImages.keys) where !validIDs.contains(id) {
            decodedImages.removeValue(forKey: id)
            decodeGenerations.removeValue(forKey: id)
        }
        // Decode any newly seeded inline thumbnails from DISPLAY_LIST.
        for (id, entry) in cache.entries where oldEntries[id] != entry {
            decodeInBackground(displayID: id, bytes: entry.bytes, format: entry.format)
        }
    }

    func beginRefresh() {
        cache.beginRefresh(for: picker.displays.map(\.displayID))
    }

    func finishRefresh() {
        cache.finishRefresh()
    }

    func record(snapshot: WireDisplaySnapshot) {
        cache.record(snapshot)
        guard let entry = cache.entries[snapshot.displayID] else { return }
        decodeInBackground(displayID: snapshot.displayID, bytes: entry.bytes, format: entry.format)
    }

    func clear() {
        cache.clear()
        decodedImages.removeAll()
        decodeGenerations.removeAll()
        hostScreenLocked = false
    }

    private func decodeInBackground(displayID: UInt32, bytes: [UInt8], format: UInt8) {
        let gen = (decodeGenerations[displayID] ?? 0) &+ 1
        decodeGenerations[displayID] = gen
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let image = DisplaySnapshotImage.decodeCGImage(bytes: bytes, format: format)
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self, self.decodeGenerations[displayID] == gen else { return }
                    if let image {
                        self.decodedImages[displayID] = image
                    }
                }
            }
        }
    }
}

/// Display choice (§4.10): which of the Mac's displays the session shows, when it has more
/// than one and the session's mode lets a pick take effect (`DisplayPicker.isVisible`).
/// A title-bar button opens a spatial Display Overview popover with live snapshots (0x65/0x66),
/// and the same display list stays in View ▸ Displays for menu-bar and full-screen access.
@MainActor final class DisplaysMenu: NSObject, NSPopoverDelegate {
    /// The person picked a display.
    var onPick: ((UInt32) -> Void)?
    /// Ask the host for fresh overview snapshots (DISPLAY_SNAPSHOT_REQUEST 0x65).
    var onRequestSnapshots: (() -> Void)?
    /// Called right before the popover opens so the viewer releases held remote input.
    var onWillShowPopover: (() -> Void)?

    /// View ▸ Displays (hidden while there's nothing to pick).
    let viewMenuItem = NSMenuItem(title: "Displays", action: nil, keyEquivalent: "")

    private let button = NSButton(frame: NSRect(x: 0, y: 3, width: 38, height: 22))
    private let accessory = NSTitlebarAccessoryViewController()
    private weak var window: NSWindow?
    private let overviewModel = DisplayOverviewModel()
    private var popover: NSPopover?
    private var refreshTimeout: DispatchWorkItem?

    override init() {
        super.init()
        viewMenuItem.submenu = NSMenu(title: "Displays")
        viewMenuItem.isHidden = true
        button.bezelStyle = .toolbar
        button.controlSize = .regular
        button.image = NSImage(systemSymbolName: "display.2", accessibilityDescription: "Displays")
        button.imagePosition = .imageOnly
        button.toolTip = "Choose which of the Mac’s displays to show"
        button.setAccessibilityLabel("Displays")
        button.target = self
        button.action = #selector(togglePopover(_:))
        let holder = NSView(frame: NSRect(x: 0, y: 0, width: 46, height: 28))
        holder.addSubview(button)
        accessory.view = holder
        accessory.layoutAttribute = .trailing
    }

    /// The session window, once it opens (and again when it's replaced).
    func attach(to window: NSWindow?) {
        guard window !== self.window else { return }
        closePopover()
        showAccessory(false)
        self.window = window
        update(overviewModel.picker)
    }

    /// In the title bar only while there's something to pick: an accessory's `isHidden` set
    /// before it joins a window doesn't hide it.
    private func showAccessory(_ show: Bool) {
        guard let window else { return }
        let index = window.titlebarAccessoryViewControllers.firstIndex(of: accessory)
        if show, index == nil {
            window.addTitlebarAccessoryViewController(accessory)
        } else if !show, let index {
            window.removeTitlebarAccessoryViewController(at: index)
        }
    }

    func update(_ picker: DisplayPicker) {
        overviewModel.update(picker: picker)
        let visible = picker.isVisible && window != nil
        showAccessory(visible)
        viewMenuItem.isHidden = !visible
        if !visible { closePopover() }

        let submenu = viewMenuItem.submenu!
        submenu.removeAllItems()
        for item in picker.items { submenu.addItem(menuItem(item)) }
    }

    func receiveSnapshot(_ snapshot: WireDisplaySnapshot) {
        overviewModel.record(snapshot: snapshot)
        if !overviewModel.cache.isRefreshing {
            refreshTimeout?.cancel()
            refreshTimeout = nil
        }
    }

    func setHostScreenLocked(_ locked: Bool) {
        overviewModel.hostScreenLocked = locked
        if locked {
            refreshTimeout?.cancel()
            refreshTimeout = nil
            overviewModel.finishRefresh()
        }
    }

    func clearSnapshots() {
        refreshTimeout?.cancel()
        refreshTimeout = nil
        closePopover()
        overviewModel.clear()
    }

    private func requestSnapshots() {
        guard !overviewModel.hostScreenLocked, !overviewModel.picker.displays.isEmpty else { return }
        overviewModel.beginRefresh()
        onRequestSnapshots?()
        refreshTimeout?.cancel()
        let work = DispatchWorkItem { [weak self] in
            MainActor.assumeIsolated { self?.overviewModel.finishRefresh() }
        }
        refreshTimeout = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5, execute: work)
    }

    private func closePopover() {
        popover?.performClose(nil)
        popover = nil
    }

    @objc private func togglePopover(_ sender: NSButton) {
        if let popover, popover.isShown {
            popover.performClose(sender)
            return
        }
        guard overviewModel.picker.isVisible else { return }
        onWillShowPopover?()
        requestSnapshots()
        let view = MacDisplayOverviewPopover(
            model: overviewModel,
            onPick: { [weak self] id in
                self?.closePopover()
                self?.onPick?(id)
            },
            onRefresh: { [weak self] in
                self?.requestSnapshots()
            }
        )
        let hosting = NSHostingController(rootView: view)
        let pop = NSPopover()
        pop.behavior = .transient
        pop.delegate = self
        pop.contentViewController = hosting
        popover = pop
        pop.show(relativeTo: sender.bounds, of: sender, preferredEdge: .minY)
    }

    func popoverDidClose(_ notification: Notification) {
        if (notification.object as? NSPopover) === popover {
            popover = nil
        }
    }

    private func menuItem(_ item: DisplayPicker.Item) -> NSMenuItem {
        let menuItem = NSMenuItem(title: item.name, action: #selector(picked(_:)), keyEquivalent: "")
        menuItem.target = self
        menuItem.tag = Int(item.id)
        menuItem.state = item.isShown ? .on : .off
        menuItem.subtitle = item.isPending ? "Switching…" : item.detail
        menuItem.image = NSImage(systemSymbolName: "display", accessibilityDescription: nil)
        return menuItem
    }

    @objc private func picked(_ sender: NSMenuItem) {
        onPick?(UInt32(truncatingIfNeeded: sender.tag))
    }
}

private struct MacDisplayOverviewPopover: View {
    let model: DisplayOverviewModel
    let onPick: (UInt32) -> Void
    let onRefresh: () -> Void
    @State private var hoveredID: UInt32?

    var body: some View {
        let layout = DisplayOverviewLayout.layout(for: model.picker)
        let canvasWidth: CGFloat = 460
        let rawHeight = canvasWidth / max(0.6, layout.aspectRatio)
        let canvasHeight = min(300, max(170, rawHeight))

        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                Label("Displays", systemImage: "display.2")
                    .font(.headline)
                Spacer()
                if model.cache.isRefreshing {
                    ProgressView()
                        .controlSize(.small)
                }
                Button {
                    onRefresh()
                } label: {
                    Label("Refresh", systemImage: "arrow.clockwise")
                        .labelStyle(.iconOnly)
                }
                .buttonStyle(.borderless)
                .disabled(model.hostScreenLocked || model.cache.isRefreshing)
                .help("Refresh display previews")
                .accessibilityLabel("Refresh display previews")
            }

            GeometryReader { geo in
                let aspect = max(0.25, layout.aspectRatio)
                let fitW = min(geo.size.width, geo.size.height * aspect)
                let fitH = fitW / aspect
                let originX = (geo.size.width - fitW) / 2
                let originY = (geo.size.height - fitH) / 2
                ZStack(alignment: .topLeading) {
                    ForEach(layout.tiles) { tile in
                        let rect = CGRect(
                            x: originX + tile.normalizedFrame.minX * fitW,
                            y: originY + tile.normalizedFrame.minY * fitH,
                            width: tile.normalizedFrame.width * fitW,
                            height: tile.normalizedFrame.height * fitH
                        ).insetBy(dx: 4, dy: 4)
                        displayTile(tile, size: rect.size)
                            .frame(width: max(48, rect.width), height: max(48, rect.height))
                            .position(x: rect.midX, y: rect.midY)
                    }
                }
            }
            .frame(width: canvasWidth, height: canvasHeight)
            .padding(6)
            .background(Color.black.opacity(0.14), in: RoundedRectangle(cornerRadius: 12))
            .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(.separator.opacity(0.5)))

            if model.hostScreenLocked {
                Label("Live previews are paused while this Mac is locked.", systemImage: "lock.fill")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                Text("Click a display to switch to it without interrupting the session.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .frame(width: canvasWidth + 44)
    }

    @ViewBuilder
    private func displayTile(_ tile: DisplayOverviewLayout.Tile, size: CGSize) -> some View {
        let isHovered = hoveredID == tile.id
        Button {
            onPick(tile.id)
        } label: {
            ZStack {
                if let cgImage = model.decodedImages[tile.id] {
                    Image(decorative: cgImage, scale: 1)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(width: max(48, size.width), height: max(48, size.height))
                        .clipped()
                } else {
                    LinearGradient(
                        colors: [Color(nsColor: .controlBackgroundColor), Color.black.opacity(0.45)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                    Image(systemName: "display")
                        .font(.system(size: min(32, max(16, size.height * 0.28)), weight: .light))
                        .foregroundStyle(.secondary)
                }

                VStack(spacing: 0) {
                    HStack {
                        Spacer()
                        if tile.isPending {
                            HStack(spacing: 4) {
                                ProgressView().controlSize(.mini)
                                Text("Switching…")
                                    .font(.caption2.weight(.semibold))
                            }
                            .padding(.horizontal, 7)
                            .padding(.vertical, 3)
                            .background(.ultraThinMaterial, in: Capsule())
                        } else if tile.isShown {
                            Label("Shown", systemImage: "checkmark.circle.fill")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(Color.accentColor, in: Capsule())
                        }
                    }
                    .padding(6)

                    Spacer(minLength: 0)

                    VStack(alignment: .leading, spacing: 1) {
                        Text(tile.name)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.white)
                            .lineLimit(1)
                        Text(tile.detail)
                            .font(.caption2)
                            .foregroundStyle(.white.opacity(0.82))
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 5)
                    .background(
                        LinearGradient(
                            colors: [.clear, .black.opacity(0.72)],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 8))
            .overlay(
                RoundedRectangle(cornerRadius: 8)
                    .strokeBorder(
                        tile.isShown
                            ? Color.accentColor
                            : (isHovered ? Color.white.opacity(0.8) : Color.white.opacity(0.22)),
                        lineWidth: tile.isShown ? 2.5 : (isHovered ? 1.5 : 1)
                    )
            )
            .shadow(color: .black.opacity(0.24), radius: 4, y: 2)
        }
        .buttonStyle(.plain)
        .onHover { hovering in
            hoveredID = hovering ? tile.id : (hoveredID == tile.id ? nil : hoveredID)
        }
        .accessibilityLabel("\(tile.name), \(tile.detail)\(tile.isShown ? ", currently shown" : "")")
    }
}
