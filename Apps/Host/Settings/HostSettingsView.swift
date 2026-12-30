import SwiftUI

/// The settings window's panes, in sidebar order.
enum HostSettingsPane: String, CaseIterable, Identifiable {
    case sharing, viewers, agents, media, permissions, general, developer

    var id: String { rawValue }

    /// The sidebar's groups: what's shared and with whom, then the app itself.
    static let groups: [[HostSettingsPane]] = [[.sharing, .viewers, .agents, .media],
                                               [.permissions, .general, .developer]]

    var title: String {
        switch self {
        case .sharing: "Sharing"
        case .viewers: "Viewers"
        case .agents: "Agents"
        case .media: "Picture & Sound"
        case .permissions: "Permissions"
        case .general: "General"
        case .developer: "Developer"
        }
    }

    var symbol: String {
        switch self {
        case .sharing: "display"
        case .viewers: "person.2.fill"
        case .agents: "cursorarrow"
        case .media: "speaker.wave.2.fill"
        case .permissions: "hand.raised.fill"
        case .general: "gearshape.fill"
        case .developer: "hammer.fill"
        }
    }

    var tint: Color {
        switch self {
        case .sharing: .green
        case .viewers: .blue
        case .agents: .purple
        case .media: .pink
        case .permissions: .indigo
        case .general: .gray
        case .developer: Color(white: 0.32)
        }
    }
}

/// Which pane is showing: remembered between launches, and the window's title.
@MainActor @Observable
final class HostSettingsNavigation {
    private static let key = "glassact.host.settingsPane"
    var pane: HostSettingsPane {
        didSet {
            UserDefaults.standard.set(pane.rawValue, forKey: Self.key)
            onPaneChanged(pane)
        }
    }
    @ObservationIgnored var onPaneChanged: (HostSettingsPane) -> Void = { _ in }

    init(pane: HostSettingsPane? = nil) {
        self.pane = pane ?? UserDefaults.standard.string(forKey: Self.key).flatMap(HostSettingsPane.init) ?? .sharing
    }
}

/// Settings…: everything about the Host that isn't needed at a glance. The
/// menu keeps what is: the status, and stopping whoever is connected.
struct HostSettingsView: View {
    let model: HostSettingsModel
    @Bindable var navigation: HostSettingsNavigation

    var body: some View {
        NavigationSplitView {
            List(selection: Binding(get: { navigation.pane }, set: { if let pane = $0 { navigation.pane = pane } })) {
                ForEach(HostSettingsPane.groups, id: \.self) { group in
                    Section {
                        ForEach(group) { pane in
                            row(pane).tag(pane) // an Optional tag never matches: clicks do nothing
                        }
                    }
                }
            }
            .listStyle(.sidebar)
            .toolbar(removing: .sidebarToggle)
            .navigationSplitViewColumnWidth(min: 190, ideal: 205, max: 240)
        } detail: {
            detail
                .formStyle(.grouped)
        }
        .navigationSplitViewStyle(.balanced)
    }

    private func row(_ pane: HostSettingsPane) -> some View {
        HStack {
            Label {
                Text(pane.title)
            } icon: {
                SettingsIcon(symbol: pane.symbol, tint: pane.tint, size: 22)
            }
            if let warning = warning(pane) {
                Spacer()
                Image(systemName: "exclamationmark")
                    .font(.system(size: 9, weight: .heavy))
                    .foregroundStyle(.white)
                    .frame(width: 16, height: 16)
                    .background(Color.orange.gradient, in: Circle())
                    .help(warning)
                    .accessibilityLabel(warning)
            }
        }
    }

    private func warning(_ pane: HostSettingsPane) -> String? {
        switch pane {
        case .permissions where !model.permissions.requiredGranted: "Something Glass Act Host needs is off"
        case .viewers where model.failedSignIns > 0 && model.newViewers == .signIn: "Wrong passwords were entered"
        default: nil
        }
    }

    @ViewBuilder private var detail: some View {
        switch navigation.pane {
        case .sharing: SharingPane(model: model, navigation: navigation)
        case .viewers: ViewersPane(model: model)
        case .agents: AgentsPane(model: model)
        case .media: MediaPane(model: model)
        case .permissions: PermissionsPane(permissions: model.permissions)
        case .general: GeneralPane(model: model)
        case .developer: DeveloperPane(model: model)
        }
    }
}

// MARK: - Shared pieces

/// A white symbol on a colored tile, as System Settings draws them.
struct SettingsIcon: View {
    let symbol: String
    let tint: Color
    var size: CGFloat = 28

    var body: some View {
        let tile = RoundedRectangle(cornerRadius: size * 0.26, style: .continuous)
        // Fitted to a box, not set by font size: a sidebar enlarges symbols
        // that have one, and wide symbols would reach the tile's edges.
        Image(systemName: symbol)
            .resizable()
            .fontWeight(.semibold)
            .scaledToFit()
            .foregroundStyle(.white)
            .frame(width: size * 0.66, height: size * 0.57)
            .frame(width: size, height: size)
            .background {
                // The light palette in dark mode too, as in System Settings:
                // the dark one is brighter, and white symbols wash out on it.
                tile.fill(tint.gradient).environment(\.colorScheme, .light)
            }
            .overlay {
                tile.strokeBorder(LinearGradient(colors: [.white.opacity(0.35), .white.opacity(0.05)],
                                                 startPoint: .top, endPoint: .bottom), lineWidth: 0.5)
            }
            .accessibilityHidden(true)
    }
}

/// A row's title with a line of explanation under it.
struct SettingsLabel: View {
    let title: String
    let detail: String

    init(_ title: String, _ detail: String) {
        self.title = title
        self.detail = detail
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
            Text(detail)
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// Copies, and says so for a moment.
struct CopyButton: View {
    let what: String
    let text: String
    @State private var copied = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Button {
            HostSettingsModel.copy(text)
            AccessibilityNotification.Announcement("\(what) copied").post()
            withAnimation(reduceMotion ? nil : .snappy) { copied = true }
        } label: {
            Image(systemName: copied ? "checkmark" : "doc.on.doc")
                .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                .foregroundStyle(copied ? AnyShapeStyle(.green) : AnyShapeStyle(.secondary))
                .frame(width: 18, height: 18)
                .contentShape(.rect)
        }
        .buttonStyle(.borderless)
        .disabled(text.isEmpty)
        .help(copied ? "Copied" : "Copy \(what)")
        .accessibilityLabel("Copy \(what)")
        .task(id: copied) {
            guard copied, (try? await Task.sleep(for: .seconds(1.6))) != nil else { return }
            withAnimation(reduceMotion ? nil : .snappy) { copied = false }
        }
    }
}

/// Something that needs attention, with the button that deals with it.
struct AttentionRow: View {
    let symbol: String
    let title: String
    let detail: String
    let button: String
    let action: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            SettingsIcon(symbol: symbol, tint: .orange)
            SettingsLabel(title, detail)
            Spacer(minLength: 12)
            Button(button, action: action)
        }
        .padding(.vertical, 2)
        .accessibilityElement(children: .contain)
    }
}

/// A warning in a row: the color is on the symbol, the words stay readable.
struct WarningLabel: View {
    let text: String

    var body: some View {
        Label {
            Text(text)
        } icon: {
            Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
        }
    }
}
