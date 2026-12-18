import AppKit
import GlassActSession
import GlassActTransport
import GlassActWire
import SwiftUI

/// The Viewer's host launcher: visual cards for saved/recent hosts (deduplicated with
/// live Bonjour presence across interfaces, with last-screen thumbnails and per-host
/// settings), nearby unvisited hosts, and a New Connection sheet. While connecting,
/// signing in, or awaiting approval, a centered frosted card overlays the grid.
struct ConnectView: View {
    @Bindable var model: ConnectModel
    var onContentSizeChanged: () -> Void = {}

    private let columns = [GridItem(.adaptive(minimum: 224, maximum: 280), spacing: 16)]

    var body: some View {
        let lists = model.resolvedLists
        let pinned = lists.saved.filter(\.host.isPinned)
        let recent = lists.saved.filter { !$0.host.isPinned }
        let hasAnyHosts = !model.savedHosts.hosts.isEmpty || !model.nearby.hosts.isEmpty

        ZStack {
            ambientBackdrop

            VStack(spacing: 0) {
                headerBar(showSearch: hasAnyHosts)
                Divider()

                ScrollView {
                    VStack(alignment: .leading, spacing: 24) {
                        if let crash = model.crashNotice {
                            Card {
                                CrashNoticeContent(
                                    notice: crash,
                                    onReport: model.onReportCrash,
                                    onDismiss: model.onDismissCrash
                                )
                                .padding(12)
                            }
                            .transition(.opacity)
                        }

                        if let notice = model.notice {
                            NoticeBanner(notice: notice) {
                                withAnimation(.smooth(duration: 0.2)) { model.notice = nil }
                            }
                            .transition(.opacity)
                        }

                        if !pinned.isEmpty {
                            VStack(alignment: .leading, spacing: 10) {
                                SectionHeader(title: "Pinned", symbol: "star.fill", symbolColor: .orange, count: pinned.count)
                                LazyVGrid(columns: columns, alignment: .leading, spacing: 16) {
                                    ForEach(pinned) { item in
                                        SavedHostCard(
                                            item: item,
                                            store: model.savedHosts,
                                            onConnect: { model.connectToSaved(item) },
                                            onConnectMode: { mode in model.connectToSaved(item, shareModeOverride: mode) },
                                            onEdit: { model.editingHost = item.host },
                                            onTogglePin: { withAnimation(.smooth(duration: 0.2)) { model.savedHosts.togglePinned(id: item.id) } },
                                            onRemove: { withAnimation(.smooth(duration: 0.2)) { model.removeSavedHost(item.host, forgetKey: false) } },
                                            onForgetAll: { withAnimation(.smooth(duration: 0.2)) { model.removeSavedHost(item.host, forgetKey: true) } }
                                        )
                                    }
                                }
                            }
                        }

                        if !recent.isEmpty {
                            VStack(alignment: .leading, spacing: 10) {
                                SectionHeader(title: pinned.isEmpty ? "Recent Connections" : "Recent",
                                              symbol: "clock", symbolColor: .secondary, count: recent.count)
                                LazyVGrid(columns: columns, alignment: .leading, spacing: 16) {
                                    ForEach(recent) { item in
                                        SavedHostCard(
                                            item: item,
                                            store: model.savedHosts,
                                            onConnect: { model.connectToSaved(item) },
                                            onConnectMode: { mode in model.connectToSaved(item, shareModeOverride: mode) },
                                            onEdit: { model.editingHost = item.host },
                                            onTogglePin: { withAnimation(.smooth(duration: 0.2)) { model.savedHosts.togglePinned(id: item.id) } },
                                            onRemove: { withAnimation(.smooth(duration: 0.2)) { model.removeSavedHost(item.host, forgetKey: false) } },
                                            onForgetAll: { withAnimation(.smooth(duration: 0.2)) { model.removeSavedHost(item.host, forgetKey: true) } }
                                        )
                                    }
                                }
                            }
                        }

                        nearbySection(unvisited: lists.unvisitedNearby, hasSaved: !lists.saved.isEmpty)

                        if !model.searchQuery.trimmingCharacters(in: .whitespaces).isEmpty
                            && lists.saved.isEmpty && lists.unvisitedNearby.isEmpty {
                            emptySearchState
                        }
                    }
                    .padding(24)
                }
            }
            .blur(radius: isBusyOverlayVisible ? 2 : 0)
            .allowsHitTesting(!isBusyOverlayVisible)
            .accessibilityHidden(isBusyOverlayVisible)

            if isBusyOverlayVisible {
                Color.black.opacity(0.22)
                    .ignoresSafeArea()
                    .transition(.opacity)
                ConnectProgressOverlay(model: model)
                    .transition(.opacity.combined(with: .scale(scale: 0.96)))
            }
        }
        .animation(.smooth(duration: 0.22), value: model.phase)
        .animation(.smooth(duration: 0.2), value: model.notice)
        .animation(.smooth(duration: 0.2), value: model.crashNotice)
        .frame(minWidth: 580, idealWidth: 780, minHeight: 440, idealHeight: 560)
        .onGeometryChange(for: CGSize.self) { $0.size } action: { _ in onContentSizeChanged() }
        .onAppear { model.nearby.start() }
        .sheet(isPresented: $model.showingNewConnection) {
            NewConnectionSheet(model: model)
        }
        .sheet(item: $model.editingHost) { host in
            HostEditorSheet(
                host: host,
                permissions: model.permissions,
                onSave: { updated in
                    model.savedHosts.update(updated)
                    model.editingHost = nil
                },
                onCancel: { model.editingHost = nil }
            )
        }
    }

    private var isBusyOverlayVisible: Bool {
        model.phase != .idle && model.phase != .inSession
    }

    private var ambientBackdrop: some View {
        ZStack(alignment: .topLeading) {
            Color(nsColor: .windowBackgroundColor)
            LinearGradient(
                colors: [Color.accentColor.opacity(0.06), Color.clear],
                startPoint: .topLeading,
                endPoint: .center
            )
        }
        .ignoresSafeArea()
    }

    // MARK: - Header Bar

    private func headerBar(showSearch: Bool) -> some View {
        HStack(spacing: 12) {
            Image(nsImage: NSApp.applicationIconImage)
                .resizable()
                .frame(width: 28, height: 28)
                .accessibilityHidden(true)
            Text("Glass Act")
                .font(.title3.weight(.semibold))
            Spacer()
            if showSearch {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                    TextField("Filter hosts", text: $model.searchQuery)
                        .textFieldStyle(.plain)
                        .frame(width: 150)
                    if !model.searchQuery.isEmpty {
                        Button {
                            model.searchQuery = ""
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("Clear search")
                    }
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 5)
                .background(.quaternary.opacity(0.65), in: Capsule())
            }
            Button {
                model.showingNewConnection = true
            } label: {
                Label("New Connection", systemImage: "plus")
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut("n", modifiers: .command)
            .disabled(model.phase != .idle)

            Button {
                model.onOpenSettings()
            } label: {
                Image(systemName: "gearshape")
            }
            .buttonStyle(.bordered)
            .help("Settings… (⌘,)")
            .accessibilityLabel("Settings")
        }
        .padding(.leading, 80) // clear window traffic lights in full-size content view
        .padding(.trailing, 20)
        .padding(.top, 12)
        .padding(.bottom, 12)
    }

    // MARK: - Nearby Section

    @ViewBuilder
    private func nearbySection(unvisited: [NearbyHost], hasSaved: Bool) -> some View {
        let isSearching = !model.searchQuery.trimmingCharacters(in: .whitespaces).isEmpty
        if model.nearby.isBlocked {
            VStack(alignment: .leading, spacing: 10) {
                SectionHeader(title: "Nearby", symbol: "wifi.exclamationmark", symbolColor: .orange, count: nil)
                Card {
                    HStack(alignment: .center, spacing: 12) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.title3)
                            .foregroundStyle(.orange)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Glass Act Viewer can’t see your network")
                                .fontWeight(.medium)
                            Text("Turn on Local Network for Glass Act Viewer in Privacy & Security to find and reach "
                                 + "hosts nearby.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer()
                        Button("Open Settings…") { NearbyHosts.openPrivacySettings() }
                    }
                    .padding(14)
                }
            }
        } else if !unvisited.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                SectionHeader(title: "Nearby", symbol: "dot.radiowaves.left.and.right", symbolColor: .green, count: unvisited.count)
                LazyVGrid(columns: columns, alignment: .leading, spacing: 16) {
                    ForEach(unvisited) { host in
                        NearbyHostCard(
                            host: host,
                            onConnect: { model.connectToNearby(host) },
                            onConnectMode: { mode in model.connectToNearby(host, shareModeOverride: mode) },
                            onSaveAndEdit: { model.saveAndEditNearby(host) }
                        )
                    }
                }
            }
        } else if !hasSaved && !isSearching {
            VStack(spacing: 14) {
                Image(systemName: "display.2")
                    .font(.system(size: 40, weight: .light))
                    .foregroundStyle(.secondary)
                    .symbolRenderingMode(.hierarchical)
                Text("No Saved Connections Yet")
                    .font(.title3.weight(.semibold))
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Looking for hosts on this network…")
                        .foregroundStyle(.secondary)
                }
                Text("Open Glass Act Host on a Mac on this network, or connect directly by hostname or IP address.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: 380)
                Button {
                    model.showingNewConnection = true
                } label: {
                    Label("Connect to an Address…", systemImage: "plus")
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .padding(.top, 4)
            }
            .frame(maxWidth: .infinity)
            .padding(.vertical, 54)
            .background(.background.secondary.opacity(0.65), in: RoundedRectangle(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(.separator.opacity(0.5)))
        }
    }

    private var emptySearchState: some View {
        VStack(spacing: 10) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 28))
                .foregroundStyle(.secondary)
            Text("No hosts match “\(model.searchQuery)”")
                .font(.headline)
            Button("Clear Filter") { model.searchQuery = "" }
                .buttonStyle(.bordered)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 44)
    }
}

// MARK: - Section Header

private struct SectionHeader: View {
    let title: String
    let symbol: String
    let symbolColor: Color
    let count: Int?

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: symbol)
                .font(.caption.weight(.semibold))
                .foregroundStyle(symbolColor)
            Text(title)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.secondary)
            if let count {
                Text("\(count)")
                    .font(.caption2.weight(.medium))
                    .foregroundStyle(.tertiary)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 1)
                    .background(.quaternary.opacity(0.7), in: Capsule())
            }
        }
        .padding(.leading, 2)
        .accessibilityAddTraits(.isHeader)
    }
}

// MARK: - Saved Host Card

private struct SavedHostCard: View {
    let item: ResolvedSavedHost
    let store: SavedHostStore
    let onConnect: () -> Void
    let onConnectMode: (ConnectModel.ShareMode) -> Void
    let onEdit: () -> Void
    let onTogglePin: () -> Void
    let onRemove: () -> Void
    let onForgetAll: () -> Void

    @State private var hovering = false
    @State private var thumbnail: NSImage?

    private static let relativeFormatter: RelativeDateTimeFormatter = {
        let f = RelativeDateTimeFormatter()
        f.unitsStyle = .abbreviated
        return f
    }()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            heroArea
            footerArea
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 14))
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .strokeBorder(hovering ? Color.accentColor.opacity(0.55) : Color.primary.opacity(0.09), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 14))
        .shadow(color: .black.opacity(hovering ? 0.14 : 0.06), radius: hovering ? 10 : 4, y: hovering ? 4 : 2)
        .scaleEffect(hovering ? 1.012 : 1.0)
        .animation(.smooth(duration: 0.16), value: hovering)
        .contentShape(RoundedRectangle(cornerRadius: 14))
        .onHover { hovering = $0 }
        .onTapGesture(perform: onConnect)
        .contextMenu { cardMenuItems }
        .help(tooltipText)
        .task(id: "\(item.id.uuidString)-\(store.thumbnailRevision)") {
            thumbnail = store.thumbnailData(for: item.id).flatMap(NSImage.init(data:))
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(item.displayName)
        .accessibilityValue(item.effectiveEndpoint.displayAddress + (item.isNearby ? ", nearby" : ""))
        .accessibilityAddTraits(.isButton)
        .accessibilityAction(named: "Connect", onConnect)
        .accessibilityAction(named: "Host Settings", onEdit)
    }

    private var heroArea: some View {
        ZStack {
            if let thumbnail {
                // Keep layout width strictly bound to the grid column: `.aspectRatio(.fill)`
                // directly in the ZStack reports its unclipped width (`height * aspect`),
                // expanding the card past its LazyVGrid cell and colliding with neighbors.
                Color.clear
                    .overlay {
                        Image(nsImage: thumbnail)
                            .resizable()
                            .aspectRatio(contentMode: .fill)
                    }
                    .clipped()
                LinearGradient(
                    colors: [.clear, .black.opacity(0.28)],
                    startPoint: .center,
                    endPoint: .bottom
                )
            } else {
                deviceGradient(for: item.host.deviceKind)
                Image(systemName: item.symbol)
                    .font(.system(size: 38, weight: .light))
                    .symbolRenderingMode(.hierarchical)
                    .foregroundStyle(.white.opacity(0.9))
            }

            VStack {
                HStack(spacing: 6) {
                    if item.host.isPinned {
                        Image(systemName: "star.fill")
                            .font(.caption2)
                            .foregroundStyle(.yellow)
                            .padding(.horizontal, 7)
                            .padding(.vertical, 4)
                            .background(.black.opacity(0.45), in: Capsule())
                    }
                    Spacer()
                    if item.isNearby {
                        HStack(spacing: 5) {
                            Circle()
                                .fill(Color.green)
                                .frame(width: 7, height: 7)
                            Text("Nearby")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.white)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(.black.opacity(0.48), in: Capsule())
                        .accessibilityElement(children: .ignore)
                        .accessibilityLabel("Nearby on local network")
                    } else if item.isOnTailnet {
                        HStack(spacing: 5) {
                            Circle()
                                .fill(Color.cyan)
                                .frame(width: 7, height: 7)
                            Text("Tailscale")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.white)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(.black.opacity(0.52), in: Capsule())
                        .accessibilityElement(children: .ignore)
                        .accessibilityLabel("Reachable via Tailscale")
                    }
                }
                Spacer()
                HStack(alignment: .bottom, spacing: 6) {
                    settingBadges
                    Spacer()
                    Menu {
                        cardMenuItems
                    } label: {
                        Image(systemName: "ellipsis")
                            .font(.caption.weight(.bold))
                            .foregroundStyle(.white)
                            .frame(width: 24, height: 24)
                            .background(.black.opacity(hovering ? 0.58 : 0.35), in: Circle())
                    }
                    .menuStyle(.borderlessButton)
                    .menuIndicator(.hidden)
                    .fixedSize()
                    .opacity(hovering ? 1 : 0.72)
                    .help("Host options and per-host settings")
                }
            }
            .padding(9)
        }
        .frame(maxWidth: .infinity)
        .frame(height: 128)
        .clipped()
    }

    @ViewBuilder
    private var settingBadges: some View {
        let s = item.host.settings
        let colorPref = ColorPreference(rawValue: s.colorPreference) ?? .automatic
        let audioPref = AudioChannelLayout(rawValue: s.audioChannelLayout) ?? .stereo
        HStack(spacing: 4) {
            if s.shareMode == 1 {
                MicroBadge(text: "Window")
            }
            if colorPref == .hdr && item.host.hostSupportsHDR != false {
                MicroBadge(text: "HDR")
            } else if colorPref == .tenBit && item.host.hostSupports10Bit != false {
                MicroBadge(text: "10-bit")
            }
            if s.videoGSC4 && colorPref == .automatic && item.host.hostSupportsGSC4 != false {
                MicroBadge(text: "GSC4")
            }
            if s.videoAV1 && item.host.hostSupportsAV1 != false {
                MicroBadge(text: "AV1")
            }
            if audioPref == .surround71 && item.host.hostSupportsSurround71 != false {
                MicroBadge(text: "7.1")
            } else if audioPref == .surround51 && item.host.hostSupportsSurround51 != false {
                MicroBadge(text: "5.1")
            }
            if s.sendSystemShortcuts {
                MicroBadge(text: "⌘")
            }
        }
    }

    private var footerArea: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Text(item.displayName)
                    .font(.headline)
                    .lineLimit(1)
                Spacer(minLength: 4)
                if hovering {
                    Image(systemName: "arrow.up.forward.circle.fill")
                        .font(.callout)
                        .foregroundStyle(Color.accentColor)
                        .transition(.opacity.combined(with: .scale(scale: 0.85)))
                }
            }
            HStack(spacing: 6) {
                Text(item.effectiveEndpoint.displayAddress)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer(minLength: 4)
                if let date = item.host.lastConnectedAt {
                    Text(Self.relativeFormatter.localizedString(for: date, relativeTo: Date()))
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                        .lineLimit(1)
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
    }

    @ViewBuilder
    private var cardMenuItems: some View {
        Button("Connect", systemImage: "play.fill", action: onConnect)
        if item.host.settings.shareMode == 1 {
            Button("Connect to Entire Display", systemImage: "display") { onConnectMode(.display) }
        } else {
            Button("Connect to One Window", systemImage: "macwindow") { onConnectMode(.window) }
        }
        Divider()
        Button("Host Settings…", systemImage: "slider.horizontal.3", action: onEdit)
        Button(item.host.isPinned ? "Unpin" : "Pin to Top",
               systemImage: item.host.isPinned ? "star.slash" : "star",
               action: onTogglePin)
        Divider()
        Button("Remove from List", systemImage: "xmark.circle", action: onRemove)
        Button("Forget Host & Key", systemImage: "trash", role: .destructive, action: onForgetAll)
    }

    private var tooltipText: String {
        let s = item.host.settings
        let mode = s.shareMode == 1 ? "One Window" : (ConnectModel.Resolution(rawValue: s.resolution)?.title ?? "Display")
        let colorPref = ColorPreference(rawValue: s.colorPreference) ?? .automatic
        let codec: String
        if s.videoGSC4 && colorPref == .automatic {
            if item.host.hostSupportsGSC4 == false {
                codec = s.videoAV1
                    ? (item.host.hostSupportsAV1 == false ? "HEVC (host offers HEVC only)" : "AV1 (host didn't offer GSC4)")
                    : "HEVC (host didn't offer GSC4)"
            } else {
                codec = s.videoAV1 ? "GSC4 4:4:4 / AV1" : "GSC4 4:4:4"
            }
        } else if s.videoAV1 {
            codec = item.host.hostSupportsAV1 == false ? "HEVC (host offers HEVC only)" : "AV1"
        } else {
            codec = "HEVC"
        }
        let colorLabel: String? = switch colorPref {
        case .automatic: nil
        case .tenBit: item.host.hostSupports10Bit == false ? "10-bit (host offered 8-bit)" : "10-bit"
        case .hdr: item.host.hostSupportsHDR == false ? "HDR (host offered SDR)" : "HDR"
        }
        let audioPref = AudioChannelLayout(rawValue: s.audioChannelLayout) ?? .stereo
        let audioLabel: String? = switch audioPref {
        case .stereo: nil
        case .surround51:
            item.host.hostSupportsSurround51 == false ? "5.1 (host offered stereo)" : "5.1"
        case .surround71:
            item.host.hostSupportsSurround71 == false ? "7.1 (host offered stereo)" : "7.1"
        }
        let presenceNote = item.isNearby ? " (Nearby)" : (item.isOnTailnet ? " (Tailscale)" : "")
        var lines = ["\(item.displayName) — \(item.effectiveEndpoint.displayAddress)\(presenceNote)"]
        if item.host.knownAddresses.count > 1 {
            let others = item.host.knownAddresses
                .filter { $0.normalizedKey != item.effectiveEndpoint.normalizedKey }
                .map(\.displayAddress)
            if !others.isEmpty { lines.append("Also seen at: \(others.joined(separator: ", "))") }
        }
        let parts = [mode, codec, colorLabel, audioLabel, s.sendSystemShortcuts ? "System Shortcuts" : nil].compactMap { $0 }
        lines.append(parts.joined(separator: " · "))
        return lines.joined(separator: "\n")
    }
}

// MARK: - Nearby (Unvisited) Host Card

private struct NearbyHostCard: View {
    let host: NearbyHost
    let onConnect: () -> Void
    let onConnectMode: (ConnectModel.ShareMode) -> Void
    let onSaveAndEdit: () -> Void

    @State private var hovering = false

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ZStack {
                deviceGradient(for: host.isLaptop ? .macLaptop : .macDesktop)
                Image(systemName: host.symbol)
                    .font(.system(size: 38, weight: .light))
                    .symbolRenderingMode(.hierarchical)
                    .foregroundStyle(.white.opacity(0.92))
                VStack {
                    HStack {
                        Spacer()
                        HStack(spacing: 5) {
                            Circle().fill(Color.green).frame(width: 7, height: 7)
                            Text("Nearby")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.white)
                        }
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(.black.opacity(0.42), in: Capsule())
                    }
                    Spacer()
                    HStack {
                        Spacer()
                        Menu {
                            nearbyMenuItems
                        } label: {
                            Image(systemName: "ellipsis")
                                .font(.caption.weight(.bold))
                                .foregroundStyle(.white)
                                .frame(width: 24, height: 24)
                                .background(.black.opacity(hovering ? 0.55 : 0.32), in: Circle())
                        }
                        .menuStyle(.borderlessButton)
                        .menuIndicator(.hidden)
                        .fixedSize()
                        .opacity(hovering ? 1 : 0.72)
                    }
                }
                .padding(9)
            }
            .frame(height: 128)

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(host.name)
                        .font(.headline)
                        .lineLimit(1)
                    Spacer(minLength: 4)
                    if hovering {
                        Image(systemName: "arrow.up.forward.circle.fill")
                            .font(.callout)
                            .foregroundStyle(Color.accentColor)
                    }
                }
                Text(host.host)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 10)
        }
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 14))
        .overlay(
            RoundedRectangle(cornerRadius: 14)
                .strokeBorder(hovering ? Color.accentColor.opacity(0.55) : Color.primary.opacity(0.09), lineWidth: 1)
        )
        .clipShape(RoundedRectangle(cornerRadius: 14))
        .shadow(color: .black.opacity(hovering ? 0.14 : 0.06), radius: hovering ? 10 : 4, y: hovering ? 4 : 2)
        .scaleEffect(hovering ? 1.012 : 1.0)
        .animation(.smooth(duration: 0.16), value: hovering)
        .contentShape(RoundedRectangle(cornerRadius: 14))
        .onHover { hovering = $0 }
        .onTapGesture(perform: onConnect)
        .contextMenu { nearbyMenuItems }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(host.name)
        .accessibilityValue("\(host.host), nearby")
        .accessibilityAddTraits(.isButton)
        .accessibilityAction(named: "Connect", onConnect)
    }

    @ViewBuilder
    private var nearbyMenuItems: some View {
        Button("Connect", systemImage: "play.fill", action: onConnect)
        Button("Connect to Entire Display", systemImage: "display") { onConnectMode(.display) }
        Button("Connect to One Window", systemImage: "macwindow") { onConnectMode(.window) }
        Divider()
        Button("Save & Edit Settings…", systemImage: "slider.horizontal.3", action: onSaveAndEdit)
    }
}

private struct MicroBadge: View {
    let text: String
    var body: some View {
        Text(text)
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(.black.opacity(0.52), in: Capsule())
    }
}

private func deviceGradient(for kind: SavedHostDeviceKind) -> LinearGradient {
    switch kind {
    case .macDesktop:
        LinearGradient(
            colors: [Color(red: 0.15, green: 0.24, blue: 0.36), Color(red: 0.11, green: 0.17, blue: 0.27)],
            startPoint: .topLeading, endPoint: .bottomTrailing
        )
    case .macLaptop:
        LinearGradient(
            colors: [Color(red: 0.20, green: 0.22, blue: 0.38), Color(red: 0.13, green: 0.15, blue: 0.28)],
            startPoint: .topLeading, endPoint: .bottomTrailing
        )
    case .linux:
        LinearGradient(
            colors: [Color(red: 0.13, green: 0.30, blue: 0.28), Color(red: 0.09, green: 0.20, blue: 0.22)],
            startPoint: .topLeading, endPoint: .bottomTrailing
        )
    case .other:
        LinearGradient(
            colors: [Color(red: 0.22, green: 0.24, blue: 0.27), Color(red: 0.14, green: 0.16, blue: 0.19)],
            startPoint: .topLeading, endPoint: .bottomTrailing
        )
    }
}

// MARK: - New Connection Sheet

private struct NewConnectionSheet: View {
    @Bindable var model: ConnectModel
    @State private var address = ""
    @State private var port = "4433"
    @State private var hostKey = ""
    @State private var settings: ConnectionSettings = ViewerSettings.shared.defaultConnectionSettings
    @State private var showAdvanced = false
    @State private var showOverrides = false
    @FocusState private var addressFocused: Bool

    private var trimmedAddress: String { address.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var canConnect: Bool {
        !trimmedAddress.isEmpty && (UInt16(port.trimmingCharacters(in: .whitespaces)) ?? 0) > 0
    }
    private var isCustomizedFromDefaults: Bool {
        let d = ViewerSettings.shared.defaultConnectionSettings
        return settings.qualityFloor != d.qualityFloor
            || settings.motionPreference != d.motionPreference
            || settings.colorPreference != d.colorPreference
            || settings.audioChannelLayout != d.audioChannelLayout
            || settings.audioBitratePreset != d.audioBitratePreset
            || settings.audioFrameDuration != d.audioFrameDuration
            || settings.videoAV1 != d.videoAV1
            || settings.videoGSC4 != d.videoGSC4
            || settings.fullScreenReshapesHost != d.fullScreenReshapesHost
            || settings.sendSystemShortcuts != d.sendSystemShortcuts
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text("New Connection")
                    .font(.title3.weight(.semibold))
                Spacer()
            }
            .padding(.horizontal, 20)
            .padding(.top, 18)
            .padding(.bottom, 12)

            Divider()

            Form {
                Section("Address") {
                    TextField("Address", text: $address, prompt: Text("Hostname or IP address"))
                        .focused($addressFocused)
                        .onSubmit { if canConnect { submit() } }
                        .textInputSuggestions {
                            ForEach(model.addressSuggestions(for: address), id: \.self) { suggestion in
                                Text(suggestion).textInputCompletion(suggestion)
                            }
                        }
                    DisclosureGroup("Port & Host Key", isExpanded: $showAdvanced) {
                        TextField("Port", text: $port, prompt: Text("4433"))
                        TextField("Host Key", text: $hostKey, prompt: Text("Optional (ga1… or hex)"))
                            .font(.body.monospaced())
                    }
                }

                Section("Display") {
                    Picker("Show", selection: $settings.shareMode) {
                        Text("Entire Display").tag(0)
                        Text("One Window").tag(1)
                    }
                    .pickerStyle(.segmented)

                    if settings.shareMode == 0 {
                        Picker("Resolution", selection: $settings.resolution) {
                            ForEach(ConnectModel.Resolution.ordered) { option in
                                Text(option.title).tag(option.rawValue)
                            }
                        }
                        if let res = ConnectModel.Resolution(rawValue: settings.resolution) {
                            Text(res.explanation)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    } else {
                        Text("After connecting, choose which of the host’s windows to show.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }

                Section {
                    DisclosureGroup(isExpanded: $showOverrides) {
                        ConnectionOverridesFields(settings: $settings, permissions: model.permissions)
                    } label: {
                        HStack {
                            Text("Connection Settings")
                            Spacer()
                            Text(isCustomizedFromDefaults ? "Customized" : "Global Defaults")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                }
            }
            .formStyle(.grouped)

            Divider()

            HStack {
                if isCustomizedFromDefaults {
                    Button("Reset to Defaults") {
                        settings = ViewerSettings.shared.defaultConnectionSettings
                    }
                }
                Spacer()
                Button("Cancel") { model.showingNewConnection = false }
                    .keyboardShortcut(.cancelAction)
                Button("Connect") { submit() }
                    .keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent)
                    .disabled(!canConnect)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
        }
        .frame(width: 470, height: 470)
        .onAppear { addressFocused = true }
    }

    private func submit() {
        model.connectNew(address: address, port: port, hostKey: hostKey, settings: settings)
    }
}

// MARK: - Per-Host Settings Editor Sheet

private struct HostEditorSheet: View {
    let original: SavedHost
    let permissions: ViewerPermissions
    let onSave: (SavedHost) -> Void
    let onCancel: () -> Void

    @State private var name: String
    @State private var deviceKind: SavedHostDeviceKind
    @State private var address: String
    @State private var port: String
    @State private var pinnedKey: String
    @State private var isPinned: Bool
    @State private var settings: ConnectionSettings
    @State private var knownAddresses: [HostEndpoint]
    @State private var hasSavedUnlockPassword: Bool

    init(
        host: SavedHost,
        permissions: ViewerPermissions,
        onSave: @escaping (SavedHost) -> Void,
        onCancel: @escaping () -> Void
    ) {
        self.original = host
        self.permissions = permissions
        self.onSave = onSave
        self.onCancel = onCancel
        _name = State(initialValue: host.name)
        _deviceKind = State(initialValue: host.deviceKind)
        _address = State(initialValue: host.preferredAddress.host)
        _port = State(initialValue: String(host.preferredAddress.port))
        _pinnedKey = State(initialValue: host.pinnedKey)
        _isPinned = State(initialValue: host.isPinned)
        _settings = State(initialValue: host.settings)
        _knownAddresses = State(initialValue: host.knownAddresses)
        _hasSavedUnlockPassword = State(initialValue: HostUnlockCredentials.hasSavedPassword(forFingerprint: host.fingerprint))
    }

    private var canSave: Bool {
        !address.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && (UInt16(port.trimmingCharacters(in: .whitespaces)) ?? 0) > 0
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 10) {
                Image(systemName: deviceKind.symbol)
                    .font(.title2)
                    .foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 1) {
                    Text("Host Settings")
                        .font(.title3.weight(.semibold))
                    Text(original.preferredAddress.displayAddress)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                Spacer()
            }
            .padding(.horizontal, 20)
            .padding(.top, 16)
            .padding(.bottom, 12)

            Divider()

            Form {
                Section("Host") {
                    TextField("Name", text: $name, prompt: Text(address.isEmpty ? "Host name" : address))
                    Picker("Type", selection: $deviceKind) {
                        ForEach(SavedHostDeviceKind.allCases) { kind in
                            Label(kind.title, systemImage: kind.symbol).tag(kind)
                        }
                    }
                    TextField("Address", text: $address, prompt: Text("Hostname or IP"))
                    TextField("Port", text: $port, prompt: Text("4433"))
                    TextField("Host Key", text: $pinnedKey, prompt: Text("Optional (uses remembered key)"))
                        .font(.body.monospaced())
                    Toggle("Pin to top of host list", isOn: $isPinned)
                    if hasSavedUnlockPassword, let fp = original.fingerprint {
                        LabeledContent("Remote Unlock Password") {
                            Button("Remove from Keychain", role: .destructive) {
                                HostUnlockCredentials.deletePassword(forFingerprint: fp)
                                hasSavedUnlockPassword = false
                            }
                        }
                    }

                    if knownAddresses.count > 1 {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Seen on \(knownAddresses.count) addresses")
                                .font(.caption.weight(.medium))
                                .foregroundStyle(.secondary)
                            ForEach(knownAddresses, id: \.normalizedKey) { ep in
                                HStack {
                                    Text(ep.displayAddress)
                                        .font(.caption.monospaced())
                                    Spacer()
                                    if ep.normalizedKey == HostEndpoint(host: address, port: UInt16(port) ?? 4433).normalizedKey {
                                        Text("Primary")
                                            .font(.caption2)
                                            .foregroundStyle(.secondary)
                                    } else {
                                        Button("Use as Primary") {
                                            address = ep.host
                                            port = String(ep.port)
                                        }
                                        .font(.caption)
                                        .buttonStyle(.link)
                                    }
                                }
                            }
                        }
                        .padding(.vertical, 2)
                    }
                }

                Section {
                    Picker("Show", selection: $settings.shareMode) {
                        Text("Entire Display").tag(0)
                        Text("One Window").tag(1)
                    }
                    .pickerStyle(.segmented)
                    if settings.shareMode == 0 {
                        Picker("Resolution", selection: $settings.resolution) {
                            ForEach(ConnectModel.Resolution.ordered) { option in
                                Text(option.title).tag(option.rawValue)
                            }
                        }
                        if let res = ConnectModel.Resolution(rawValue: settings.resolution) {
                            Text(res.explanation)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                    }
                } header: {
                    Text("Display")
                }

                Section {
                    ConnectionOverridesFields(settings: $settings, permissions: permissions,
                                              hostSupportsAV1: original.hostSupportsAV1,
                                              hostSupportsGSC4: original.hostSupportsGSC4,
                                              hostSupports10Bit: original.hostSupports10Bit,
                                              hostSupportsHDR: original.hostSupportsHDR,
                                              hostSupportsSurround51: original.hostSupportsSurround51,
                                              hostSupportsSurround71: original.hostSupportsSurround71)
                } header: {
                    Text("Picture & Keyboard")
                } footer: {
                    Text("These settings apply only to this host and override global defaults.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .formStyle(.grouped)

            Divider()

            HStack {
                Button("Reset to Defaults") {
                    settings = ViewerSettings.shared.defaultConnectionSettings
                }
                Spacer()
                Button("Cancel", action: onCancel)
                    .keyboardShortcut(.cancelAction)
                Button("Save") { save() }
                    .keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent)
                    .disabled(!canSave)
            }
            .padding(.horizontal, 20)
            .padding(.vertical, 14)
        }
        .frame(width: 490, height: 590)
    }

    private func save() {
        let trimmedAddress = address.trimmingCharacters(in: .whitespacesAndNewlines)
        let parsedPort = UInt16(port.trimmingCharacters(in: .whitespaces)) ?? HostEndpoint.defaultPort
        let trimmedName = name.trimmingCharacters(in: .whitespacesAndNewlines)
        let newEndpoint = HostEndpoint(host: trimmedAddress, port: parsedPort)
        var updated = original
        updated.name = trimmedName.isEmpty ? trimmedAddress : trimmedName
        updated.hasCustomName = original.hasCustomName || trimmedName != original.name
        updated.deviceKind = deviceKind
        updated.preferredAddress = newEndpoint
        updated.knownAddresses = SavedHost.deduplicatedEndpoints([newEndpoint] + knownAddresses)
        updated.pinnedKey = pinnedKey.trimmingCharacters(in: .whitespacesAndNewlines)
        updated.isPinned = isPinned
        updated.settings = settings
        onSave(updated)
    }
}

/// Reusable per-host picture & keyboard controls shared by `NewConnectionSheet` and `HostEditorSheet`.
private struct ConnectionOverridesFields: View {
    @Binding var settings: ConnectionSettings
    let permissions: ViewerPermissions
    var hostSupportsAV1: Bool? = nil
    var hostSupportsGSC4: Bool? = nil
    var hostSupports10Bit: Bool? = nil
    var hostSupportsHDR: Bool? = nil
    var hostSupportsSurround51: Bool? = nil
    var hostSupportsSurround71: Bool? = nil

    var body: some View {
        Picker("When the network is slow", selection: $settings.qualityFloor) {
            Text("Adjust Quality Automatically").tag(0)
            Divider()
            Text("Keep Quality High").tag(1)
            Text("Keep Quality Medium").tag(2)
            Text("Keep Quality Low").tag(3)
        }
        Picker("Moving content", selection: $settings.motionPreference) {
            Text("Balanced").tag(0)
            Text("Prefer Sharpness").tag(1)
            Text("Prefer Smooth Motion").tag(2)
        }
        Picker("Color", selection: $settings.colorPreference) {
            ForEach(ColorPreference.allCases) { option in
                Text(option.title).tag(option.rawValue)
            }
        }
        if settings.colorPreference == ColorPreference.tenBit.rawValue && hostSupports10Bit == false {
            Text("This host did not offer 10-bit color on the last connection.")
                .font(.caption)
                .foregroundStyle(.secondary)
        } else if settings.colorPreference == ColorPreference.hdr.rawValue && hostSupportsHDR == false {
            Text("This host did not offer HDR on the last connection (requires an HDR display on Apple silicon).")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        Toggle("Fill the screen in full screen", isOn: $settings.fullScreenReshapesHost)
        Toggle("Use AV1 video", isOn: $settings.videoAV1)
        if settings.videoAV1 && hostSupportsAV1 == false {
            Text("This host offered HEVC only on the last connection.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        Toggle("Use GSC4 4:4:4 video", isOn: $settings.videoGSC4)
        if settings.videoGSC4 && (settings.colorPreference == ColorPreference.tenBit.rawValue
            || settings.colorPreference == ColorPreference.hdr.rawValue) {
            Text("GSC4 4:4:4 runs in 8-bit color (Automatic); 10-bit and HDR sessions use AV1 or HEVC.")
                .font(.caption)
                .foregroundStyle(.secondary)
        } else if settings.videoGSC4 && hostSupportsGSC4 == false {
            Text("This host did not offer GSC4 4:4:4 video on the last connection.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        let selectedLayout = AudioChannelLayout(rawValue: settings.audioChannelLayout) ?? .stereo
        Picker("Audio channels", selection: $settings.audioChannelLayout) {
            ForEach(AudioChannelLayout.allCases) { option in
                Text(option.title).tag(option.rawValue)
            }
        }
        if settings.audioChannelLayout == AudioChannelLayout.surround51.rawValue && hostSupportsSurround51 == false {
            Text("This host did not offer 5.1 surround audio on the last connection.")
                .font(.caption)
                .foregroundStyle(.secondary)
        } else if settings.audioChannelLayout == AudioChannelLayout.surround71.rawValue && hostSupportsSurround71 == false {
            Text("This host did not offer 7.1 surround audio on the last connection.")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        Picker("Audio quality", selection: $settings.audioBitratePreset) {
            ForEach(AudioBitratePreset.allCases) { preset in
                Text(preset.label(for: selectedLayout)).tag(preset.rawValue)
            }
        }
        Picker("Audio latency", selection: $settings.audioFrameDuration) {
            ForEach(AudioFrameDuration.allCases) { option in
                Text(option.title).tag(option.rawValue)
            }
        }
        Toggle("Send system shortcuts", isOn: $settings.sendSystemShortcuts)
        if settings.sendSystemShortcuts && !permissions.accessibility {
            LabeledContent(ViewerPermissions.PaneName.deviceControl) {
                HStack(spacing: 8) {
                    Text("Not Allowed")
                        .foregroundStyle(.secondary)
                    Button(permissions.askedAccessibility ? "Open Settings…" : "Allow…") {
                        permissions.requestAccessibility()
                    }
                }
            }
        }
    }
}

// MARK: - Progress & Sign-In Overlay

private struct ConnectProgressOverlay: View {
    @Bindable var model: ConnectModel

    var body: some View {
        VStack(spacing: 18) {
            if model.phase == .signingIn {
                SignInPanel(model: model)
            } else {
                ProgressPanel(model: model)
            }
            HStack {
                Spacer()
                if model.phase == .signingIn {
                    Button("Cancel") { model.onCancel() }
                        .keyboardShortcut(.cancelAction)
                        .controlSize(.large)
                    Button("Sign In") { model.onSignIn() }
                        .keyboardShortcut(.defaultAction)
                        .buttonStyle(.borderedProminent)
                        .controlSize(.large)
                        .disabled(!model.canSignIn)
                } else {
                    Button("Cancel") { model.onCancel() }
                        .keyboardShortcut(.cancelAction)
                        .controlSize(.large)
                }
            }
        }
        .padding(24)
        .frame(width: 420)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 18))
        .overlay(RoundedRectangle(cornerRadius: 18).strokeBorder(.separator.opacity(0.7)))
        .shadow(color: .black.opacity(0.24), radius: 24, y: 10)
    }
}

/// The host's account, in place of the form: what a Mac's own Screen
/// Sharing asks for. The host never shows a dialog for this.
private struct SignInPanel: View {
    @Bindable var model: ConnectModel
    @FocusState private var focus: Field?
    private enum Field { case user, password }

    var body: some View {
        VStack(spacing: 12) {
            Image(systemName: "person.crop.circle.badge.checkmark")
                .font(.system(size: 40))
                .foregroundStyle(.tint)
            Text("Sign In to “\(model.displayName)”")
                .font(.title3.weight(.semibold))
                .multilineTextAlignment(.center)
            Text("Enter the name and password of the user signed in on that Mac. You only need to do this once.")
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
            VStack(spacing: 8) {
                TextField("Name", text: $model.signInUser, prompt: Text("Name"))
                    .textContentType(.username)
                    .focused($focus, equals: .user)
                    .onSubmit { focus = .password }
                SecureField("Password", text: $model.signInPassword, prompt: Text("Password"))
                    .textContentType(.password)
                    .focused($focus, equals: .password)
                    .onSubmit { if model.canSignIn { model.onSignIn() } }
            }
            .textFieldStyle(.roundedBorder)
            .controlSize(.large)
            .labelsHidden()
            .disabled(model.signInBusy)
            .padding(.top, 4)
            if HostUnlockCredentials.isAvailable {
                let biometry = HostUnlockCredentials.currentBiometryKind().label
                Toggle(isOn: $model.signInSaveUnlockPassword) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Save password for Remote Unlock (\(biometry))")
                            .font(.callout)
                        Text("Stored in Keychain on this Mac only; requires \(biometry) to unlock.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .toggleStyle(.checkbox)
                .frame(maxWidth: .infinity, alignment: .leading)
                .disabled(model.signInBusy)
            }
            ZStack {
                if model.signInBusy {
                    ProgressView().controlSize(.small)
                } else if let error = model.signInError {
                    Label(error, systemImage: "exclamationmark.triangle.fill")
                        .font(.callout)
                        .foregroundStyle(.orange)
                        .multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(minHeight: 20)
            if let key = model.signInHostKey {
                Text("First time connecting to this Mac. Its key starts \(String(key.prefix(16)).uppercased()). "
                     + "If you’re not on your own network, check it matches Glass Act Host › Copy Host Key.")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
        }
        .onAppear { focus = model.signInUser.isEmpty ? .user : .password }
        .onChange(of: model.signInBusy) { _, busy in
            if !busy, model.phase == .signingIn { focus = .password }
        }
    }
}

/// Connecting / approval / reconnecting status inside the modal overlay.
private struct ProgressPanel: View {
    let model: ConnectModel

    var body: some View {
        VStack(spacing: 12) {
            switch model.phase {
            case let .awaitingApproval(code):
                Image(systemName: "person.badge.key.fill")
                    .font(.system(size: 40))
                    .foregroundStyle(.tint)
                    .symbolEffect(.pulse, options: .repeating)
                Text("Waiting for Approval")
                    .font(.title3.weight(.semibold))
                Text("On “\(model.displayName)”, click Allow if it shows this code:")
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
                Text(code)
                    .font(.system(.title2, design: .monospaced).weight(.semibold))
                    .textSelection(.enabled)
                    .padding(.horizontal, 18)
                    .padding(.vertical, 10)
                    .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.separator))
                    .accessibilityLabel("Verification code \(code.map(String.init).joined(separator: " "))")
                Text("You only need to do this once.")
                    .font(.caption)
                    .foregroundStyle(.tertiary)
            case let .reconnecting(attempt):
                Image(systemName: "wifi.exclamationmark")
                    .font(.system(size: 40))
                    .foregroundStyle(.orange)
                    .symbolEffect(.pulse, options: .repeating)
                Text("Reconnecting to “\(model.displayName)”…")
                    .font(.title3.weight(.semibold))
                    .multilineTextAlignment(.center)
                Text(attempt > 1 ? "The connection dropped. Still trying (attempt \(attempt))."
                                 : "The connection dropped. Trying again.")
                    .foregroundStyle(.secondary)
                ProgressView().controlSize(.small).padding(.top, 4)
            case .loadingPicture:
                ProgressView().controlSize(.large)
                    .padding(.bottom, 4)
                Text("Loading “\(model.displayName)”’s screen…")
                    .font(.title3.weight(.semibold))
                    .multilineTextAlignment(.center)
                Text("Connected. The picture is on its way.")
                    .foregroundStyle(.secondary)
            case .choosingWindow:
                Image(systemName: "macwindow.on.rectangle")
                    .font(.system(size: 40))
                    .foregroundStyle(.tint)
                Text("Choose a Window")
                    .font(.title3.weight(.semibold))
                Text("Pick one of “\(model.displayName)”’s windows to show.")
                    .foregroundStyle(.secondary)
            default:
                ProgressView().controlSize(.large)
                    .padding(.bottom, 4)
                Text("Connecting to “\(model.displayName)”…")
                    .font(.title3.weight(.semibold))
                    .multilineTextAlignment(.center)
                if !model.trimmedHost.isEmpty, model.displayName != model.trimmedHost {
                    Text(model.trimmedHost)
                        .foregroundStyle(.secondary)
                }
                if let hint = model.connectHint {
                    Text(hint)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.top, 6)
                        .transition(.opacity)
                }
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 8)
        .accessibilityElement(children: .combine)
    }
}

private struct NoticeBanner: View {
    let notice: ConnectModel.Notice
    let onDismiss: () -> Void

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            Image(systemName: notice.kind == .problem ? "exclamationmark.triangle.fill" : "info.circle.fill")
                .foregroundStyle(notice.kind == .problem ? AnyShapeStyle(.orange) : AnyShapeStyle(.secondary))
            Text(notice.text)
                .font(.callout)
                .foregroundStyle(.primary)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            Spacer(minLength: 8)
            Button("Dismiss", systemImage: "xmark", action: onDismiss)
                .labelStyle(.iconOnly)
                .buttonStyle(.plain)
                .foregroundStyle(.secondary)
        }
        .padding(12)
        .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.separator.opacity(0.6)))
        .help(notice.detail ?? "")
    }
}

/// A grouped-list section, like System Settings.
struct Card<Content: View>: View {
    @ViewBuilder var content: Content

    var body: some View {
        VStack(spacing: 0) { content }
            .background(.background.secondary, in: RoundedRectangle(cornerRadius: 10))
            .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(.separator.opacity(0.6)))
            .clipShape(RoundedRectangle(cornerRadius: 10))
    }
}

struct SectionLabel: View {
    let text: String
    init(_ text: String) { self.text = text }

    var body: some View {
        Text(text)
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.secondary)
            .padding(.leading, 2)
    }
}
