import GlassActShare
import GlassActTransport
import SwiftUI

/// Settings › Viewers: how someone new gets in, and everyone who already can.
struct ViewersPane: View {
    let model: HostSettingsModel
    @State private var editing = ApprovalEditing()

    var body: some View {
        Form {
            Section {
                Picker("New viewers", selection: Binding(get: { model.newViewers }, set: model.setNewViewers)) {
                    SettingsLabel("Sign in with this Mac’s password",
                                  "They enter this Mac’s user name and password. Nothing appears here.")
                        .tag(NewViewerPolicy.signIn)
                    SettingsLabel("Ask me each time", "This Mac shows a code to compare with theirs.")
                        .tag(NewViewerPolicy.ask)
                    SettingsLabel("Don’t allow", "Only viewers you’ve already approved can connect.")
                        .tag(NewViewerPolicy.closed)
                }
                .pickerStyle(.radioGroup)
                .labelsHidden()
                if model.failedSignIns > 0 && model.newViewers == .signIn {
                    WarningLabel(text: "\(model.failedSignIns) wrong password\(model.failedSignIns == 1 ? "" : "s") since "
                                 + "Glass Act Host opened, last from \(model.lastFailedSignInAddress)")
                }
            } header: {
                Text("New Viewers")
            }

            Section {
                if model.viewers.isEmpty {
                    Text("No one yet. A viewer appears here once it has connected.").foregroundStyle(.secondary)
                } else {
                    ForEach(model.viewers, id: \.fingerprint) { ApprovedRow(entry: $0, model: model, editing: $editing) }
                }
            } header: {
                Text("Approved Viewers")
            } footer: {
                ForgetAllButton(entries: model.viewers, editing: $editing)
            }

            Section {
                Toggle(isOn: Binding(get: { model.lockWhenViewerLeaves }, set: model.setLockWhenViewerLeaves)) {
                    SettingsLabel("Lock screen when a viewer leaves",
                                  "After \(HostController.lockGraceSeconds) seconds, unless it reconnects.")
                }
            }
        }
        .approvalDialogs(model: model, editing: $editing)
    }
}

/// Settings › Agents: whether agents may take control, for how long, which
/// ones are approved, and the record of what they did.
struct AgentsPane: View {
    let model: HostSettingsModel
    @State private var editing = ApprovalEditing()

    var body: some View {
        Form {
            Section {
                Toggle(isOn: Binding(get: { model.agentsMayControl }, set: model.setAgentsMayControl)) {
                    SettingsLabel("Allow agents to control this Mac",
                                  model.agentsMayControl
                                      ? "Approved agents can use the mouse and keyboard. Yours always win."
                                      : "Approved agents can see the screen, but not use the mouse or keyboard.")
                }
                Picker(selection: Binding(get: { model.agentTimeLimit }, set: model.setAgentTimeLimit)) {
                    ForEach(timeLimits, id: \.self) { Text(Self.title(minutes: $0)).tag($0) }
                } label: {
                    SettingsLabel("Time limit", "Then an agent pauses until you resume it.")
                }
                .disabled(!model.agentsMayControl)
            }

            Section {
                if model.agents.isEmpty {
                    Text("None yet. A new agent always asks here first.").foregroundStyle(.secondary)
                } else {
                    ForEach(model.agents, id: \.fingerprint) { ApprovedRow(entry: $0, model: model, editing: $editing) }
                }
            } header: {
                Text("Approved Agents")
            } footer: {
                HStack(alignment: .firstTextBaseline) {
                    Text("Agents are programs that use this Mac on their own. They never get its password.")
                        .settingsFooter()
                    ForgetAllButton(entries: model.agents, editing: $editing)
                }
            }

            Section {
                LabeledContent {
                    Button("Show", action: model.showAgentActivity)
                } label: {
                    SettingsLabel("Activity log", "Every action an agent took. Typed text is counted, not recorded.")
                }
            }
        }
        .approvalDialogs(model: model, editing: $editing)
    }

    /// The offered limits, plus one set some other way so the picker can show it.
    private var timeLimits: [Int] {
        let choices = AgentAccess.timeLimitChoices
        return choices.contains(model.agentTimeLimit) ? choices : choices + [model.agentTimeLimit]
    }

    static func title(minutes: Int) -> String {
        if minutes == 0 { return "No Limit" }
        if minutes == 60 { return "1 Hour" }
        return minutes % 60 == 0 ? "\(minutes / 60) Hours" : "\(minutes) Minutes"
    }
}

/// The rename and forget questions a pane is asking, if any.
struct ApprovalEditing {
    var renaming: AuthorizedViewers.Entry?
    var newName = ""
    var forgetting: AuthorizedViewers.Entry?
    /// Everyone a pane lists, when asked to forget them all.
    var forgettingAll: [AuthorizedViewers.Entry] = []
}

private struct ForgetAllButton: View {
    let entries: [AuthorizedViewers.Entry]
    @Binding var editing: ApprovalEditing

    var body: some View {
        if entries.count > 1 {
            HStack {
                Spacer()
                Button("Forget All…") { editing.forgettingAll = entries }
            }
        }
    }
}

private struct ApprovalDialogs: ViewModifier {
    let model: HostSettingsModel
    @Binding var editing: ApprovalEditing

    func body(content: Content) -> some View {
        content
            .alert("Rename", isPresented: Binding(get: { editing.renaming != nil },
                                                  set: { if !$0 { editing.renaming = nil } }),
                   presenting: editing.renaming) { entry in
                TextField("Name", text: $editing.newName)
                Button("Rename") { model.rename(entry, to: editing.newName) }
                Button("Cancel", role: .cancel) {}
            } message: { entry in
                Text("A name for this \(entry.isAgent ? "agent" : "viewer") on this Mac. "
                     + "Leave it empty to use the name it reports.")
            }
            .confirmationDialog("Forget “\(editing.forgetting?.displayName ?? "")”?",
                                isPresented: Binding(get: { editing.forgetting != nil },
                                                     set: { if !$0 { editing.forgetting = nil } }),
                                presenting: editing.forgetting) { entry in
                Button(entry.isAgent ? "Forget Agent" : "Forget Viewer", role: .destructive) { model.forget(entry) }
            } message: { entry in
                Text((entry.isAgent ? "It will need your approval again before it can see or use this Mac."
                                    : "It will need approval again the next time it connects.")
                     + (entry.fingerprint == model.connected ? " It’s connected now and will be disconnected." : ""))
            }
            .confirmationDialog("Forget all approved \(editing.forgettingAll.first?.isAgent == true ? "agents" : "viewers")?",
                                isPresented: Binding(get: { !editing.forgettingAll.isEmpty },
                                                     set: { if !$0 { editing.forgettingAll = [] } }),
                                presenting: editing.forgettingAll) { entries in
                Button("Forget All", role: .destructive) { entries.forEach(model.forget) }
            } message: { _ in
                Text("Each will need approval again the next time it connects. One that’s connected now "
                     + "is disconnected.")
            }
    }
}

private extension View {
    func approvalDialogs(model: HostSettingsModel, editing: Binding<ApprovalEditing>) -> some View {
        modifier(ApprovalDialogs(model: model, editing: editing))
    }
}

/// One approved viewer or agent: what it is, when it was last here, and a way
/// to rename, limit or forget it.
private struct ApprovedRow: View {
    let entry: AuthorizedViewers.Entry
    let model: HostSettingsModel
    @Binding var editing: ApprovalEditing

    private var isConnected: Bool { entry.fingerprint == model.connected }

    var body: some View {
        HStack(spacing: 12) {
            SettingsIcon(symbol: entry.symbol, tint: entry.isAgent ? .purple : .blue)
                .overlay(alignment: .bottomTrailing) {
                    if isConnected {
                        Circle().fill(.green)
                            .frame(width: 10, height: 10)
                            .overlay(Circle().stroke(Color(nsColor: .controlBackgroundColor), lineWidth: 2))
                            .offset(x: 3, y: 3)
                    }
                }
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(entry.displayName)
                Text(entry.details(connected: isConnected))
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .help(QUICIdentity.keyString(entry.fingerprint))
            Spacer(minLength: 8)
            if entry.isAgent || entry.viewOnly {
                Picker("Access for \(entry.displayName)",
                       selection: Binding(get: { entry.viewOnly }, set: { model.setViewOnly(entry, $0) })) {
                    Text("Control").tag(false)
                    Text("View Only").tag(true)
                }
                .labelsHidden()
                .fixedSize()
            } else if entry.approvedAs == .unknown {
                Button("Allow Unlock") { model.allowUnlock(entry) }
                    .help("Approved by an older version. Confirm it’s a person’s viewer so it may unlock this Mac.")
            }
            Menu {
                actions
            } label: {
                Image(systemName: "ellipsis.circle")
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .accessibilityLabel("More for \(entry.displayName)")
        }
        .padding(.vertical, 2)
        .contentShape(.rect)
        .contextMenu { actions }
        .accessibilityElement(children: .contain)
    }

    @ViewBuilder private var actions: some View {
        Button("Rename…") {
            editing.newName = entry.name
            editing.renaming = entry
        }
        Button("Copy Key") { HostSettingsModel.copy(QUICIdentity.keyString(entry.fingerprint)) }
        Divider()
        Button(entry.isAgent ? "Forget Agent…" : "Forget Viewer…", role: .destructive) { editing.forgetting = entry }
    }
}

extension AuthorizedViewers.Entry {
    /// What to call it: the user's name, else what it reported, else where it
    /// connected from.
    var displayName: String {
        if !name.isEmpty { return name }
        if isAgent {
            if !label.isEmpty && label != "agent" { return label }
            return device.isEmpty ? "Agent" : "Agent on \(device)"
        }
        if !device.isEmpty { return device }
        // An address makes a poor name (a LAN viewer's is a long IPv6 one):
        // it goes in the details line instead.
        return "Viewer"
    }

    var symbol: String {
        if viewOnly { return "eye" }
        return isAgent ? "cursorarrow.rays" : "laptopcomputer"
    }

    @MainActor func details(connected: Bool) -> String {
        var parts: [String] = []
        // The reported computer, when the title is something else.
        if !device.isEmpty, displayName != device {
            parts.append(isAgent ? "on \(device)" : device)
        }
        if !address.isEmpty { parts.append(Self.place(address)) }
        if !isAgent, device.isEmpty, name.isEmpty {
            parts.append("named once it connects with an up-to-date Viewer")
        }
        if connected {
            parts.append("connected now")
        } else if let seen = lastSeenAt {
            parts.append("last connected " + Self.relative.localizedString(for: seen, relativeTo: Date()))
        } else if let approved = approvedAt {
            parts.append("approved " + Self.relative.localizedString(for: approved, relativeTo: Date()))
        } else {
            parts.append("not connected since this list began keeping details")
        }
        return parts.joined(separator: " · ")
    }

    /// "100.64.0.7" as is; loopback is "this Mac".
    static func place(_ address: String) -> String {
        let bare = address.split(separator: "%").first.map(String.init) ?? address
        return ["127.0.0.1", "::1", "localhost"].contains(bare) ? "this Mac" : bare
    }

    @MainActor private static let relative: RelativeDateTimeFormatter = {
        let f = RelativeDateTimeFormatter()
        f.unitsStyle = .full
        return f
    }()
}

extension View {
    func settingsFooter() -> some View {
        font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
}
