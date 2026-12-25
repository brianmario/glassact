import GlassActCore
import GlassActSession
import GlassActTransport
import GlassActWire
import SwiftUI

/// Pick a Mac and connect. Nearby Macs (Bonjour) come first as large
/// targets; recents and a typed address follow. While a connection is on its
/// way, a card over the screen says what's happening: connecting, the code
/// the Mac shows while its user decides, or a sign-in form.
struct ConnectScreen: View {
    @Bindable var model: SessionModel
    @State private var showingSettings = false
    @State private var showingAddress = false
    @FocusState private var addressFocused: Bool

    private let columns = [GridItem(.adaptive(minimum: 220, maximum: 320), spacing: 16)]
    /// The Mac side, for anyone who doesn't have it yet.
    private static let hostDownload = URL(string: "https://github.com/brianmario/glassact/releases/latest")!

    var body: some View {
        let lists = model.resolvedLists
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 32) {
                    header
                    if let notice = model.notice { NoticeBanner(notice: notice, model: model) }
                    if !lists.saved.isEmpty { savedSection(lists.saved) }
                    nearbySection(unvisited: lists.unvisitedNearby, hasSaved: !lists.saved.isEmpty)
                    addressSection
                }
                .frame(maxWidth: 880)
                .padding(.horizontal, 32)
                .padding(.vertical, 24)
                .frame(maxWidth: .infinity)
            }
            .scrollDismissesKeyboard(.interactively)
            .background(Backdrop())
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("Settings", systemImage: "gearshape") { showingSettings = true }
                        .keyboardShortcut(",", modifiers: .command)
                }
            }
            .sheet(isPresented: $showingSettings) { SettingsSheet(model: model) }
            .sheet(item: $model.editingHost) { host in
                IPadHostEditorSheet(host: host, defaultSettings: model.defaultConnectionSettings) { updated in
                    model.savedHosts.update(updated)
                    model.editingHost = nil
                } onCancel: {
                    model.editingHost = nil
                }
            }
        }
        .accessibilityHidden(model.phase.isBusy) // the card is modal
        .overlay {
            if model.phase.isBusy {
                ProgressCard(model: model)
                    .transition(.opacity.combined(with: .scale(scale: 0.96)))
            }
        }
        .animation(.smooth(duration: 0.3), value: model.phase)
        .animation(.smooth(duration: 0.3), value: model.notice)
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Glass Act")
                .font(.system(.largeTitle, design: .rounded, weight: .bold))
            Text("Use a Mac from this iPad.")
                .font(.title3)
                .foregroundStyle(.secondary)
        }
        .padding(.top, 8)
        .accessibilityElement(children: .combine)
    }

    // MARK: Saved & Recent

    private func savedSection(_ saved: [ResolvedSavedHost]) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            SectionTitle("Recent")
            GlassEffectContainer(spacing: 16) {
                LazyVGrid(columns: columns, spacing: 16) {
                    ForEach(saved) { item in
                        SavedMacCard(
                            item: item,
                            store: model.savedHosts,
                            onConnect: { model.choose(saved: item) },
                            onEdit: { model.editingHost = item.host },
                            onTogglePin: { withAnimation { model.savedHosts.togglePinned(id: item.id) } },
                            onRemove: { withAnimation { model.removeSavedHost(item.host, forgetKey: false) } },
                            onForgetAll: { withAnimation { model.removeSavedHost(item.host, forgetKey: true) } }
                        )
                    }
                }
            }
        }
    }

    // MARK: Nearby

    @ViewBuilder
    private func nearbySection(unvisited: [NearbyHost], hasSaved: Bool) -> some View {
        if model.nearby.isBlocked {
            VStack(alignment: .leading, spacing: 14) {
                SectionTitle("Nearby")
                ContentUnavailableView {
                    Label("Local Network Is Off", systemImage: "wifi.exclamationmark")
                } description: {
                    Text("To find Macs nearby, allow Glass Act to use the local network in Settings.")
                } actions: {
                    Button("Open Settings") {
                        if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
                    }
                    .buttonStyle(.glassProminent)
                }
                .frame(maxWidth: .infinity)
                .glassEffect(.regular, in: .rect(cornerRadius: 28))
            }
        } else if !unvisited.isEmpty {
            VStack(alignment: .leading, spacing: 14) {
                SectionTitle("Nearby")
                GlassEffectContainer(spacing: 16) {
                    LazyVGrid(columns: columns, spacing: 16) {
                        ForEach(unvisited) { host in
                            MacCard(host: host) { model.choose(host) }
                        }
                    }
                }
            }
        } else if !hasSaved {
            VStack(alignment: .leading, spacing: 14) {
                SectionTitle("Nearby")
                HStack(spacing: 14) {
                    ProgressView()
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Looking for Macs…").font(.headline)
                        Text("Open Glass Act Host on a Mac on this network, or type its address below.")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                        Link("Get Glass Act Host for Mac", destination: Self.hostDownload)
                            .font(.subheadline.weight(.medium))
                            .padding(.top, 4)
                    }
                }
                .padding(20)
                .frame(maxWidth: .infinity, alignment: .leading)
                .glassEffect(.regular, in: .rect(cornerRadius: 24))
            }
        }
    }

    // MARK: Address

    private var addressSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            SectionTitle("Connect to an Address")
            VStack(spacing: 0) {
                HStack(spacing: 12) {
                    Image(systemName: "network")
                        .foregroundStyle(.secondary)
                        .accessibilityHidden(true)
                    TextField("Mac name or address", text: $model.host)
                        .textContentType(.URL)
                        .keyboardType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .submitLabel(.go)
                        .focused($addressFocused)
                        .onSubmit { model.connect() }
                    Button("Connect") { model.connect() }
                        .buttonStyle(.glassProminent)
                        .disabled(model.trimmedHost.isEmpty)
                        // Return belongs to the card while one is up (Sign In).
                        .keyboardShortcut(model.phase.isBusy ? nil : .defaultAction)
                }
                .padding(.horizontal, 18)
                .padding(.vertical, 12)
                DisclosureGroup("Port and host key", isExpanded: $showingAddress) {
                    VStack(spacing: 12) {
                        LabeledContent("Port") {
                            TextField("4433", text: $model.port)
                                .keyboardType(.numberPad)
                                .multilineTextAlignment(.trailing)
                                .frame(maxWidth: 120)
                        }
                        LabeledContent("Host key") {
                            TextField("Optional: ga1…", text: $model.hostKey)
                                .textInputAutocapitalization(.never)
                                .autocorrectionDisabled()
                                .multilineTextAlignment(.trailing)
                                .font(.callout.monospaced())
                        }
                        Text("Leave the key empty to trust the Mac the first time you connect; Glass Act remembers it and warns you if it ever changes.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(.top, 8)
                }
                .font(.subheadline)
                .padding(.horizontal, 18)
                .padding(.bottom, 14)
            }
            .glassEffect(.regular, in: .rect(cornerRadius: 24))
        }
    }
}

private struct SectionTitle: View {
    let text: String
    init(_ text: String) { self.text = text }
    var body: some View {
        Text(text)
            .font(.title3.weight(.semibold))
            .accessibilityAddTraits(.isHeader)
    }
}

/// A saved host card with optional last-screen thumbnail, live Nearby indicator,
/// and per-host settings via context menu.
private struct SavedMacCard: View {
    let item: ResolvedSavedHost
    let store: SavedHostStore
    let onConnect: () -> Void
    let onEdit: () -> Void
    let onTogglePin: () -> Void
    let onRemove: () -> Void
    let onForgetAll: () -> Void

    @State private var thumbnail: UIImage?

    var body: some View {
        Button(action: onConnect) {
            VStack(alignment: .leading, spacing: 0) {
                ZStack {
                    if let thumbnail {
                        // Keep layout width strictly bound to the grid column so wide display
                        // thumbnails never expand the card past its LazyVGrid cell.
                        Color.clear
                            .overlay {
                                Image(uiImage: thumbnail)
                                    .resizable()
                                    .aspectRatio(contentMode: .fill)
                            }
                            .clipped()
                    } else {
                        Rectangle()
                            .fill(Color.accentColor.opacity(0.14))
                        Image(systemName: item.symbol)
                            .font(.system(size: 38, weight: .light))
                            .symbolRenderingMode(.hierarchical)
                            .foregroundStyle(.tint)
                    }
                    VStack {
                        HStack {
                            if item.host.isPinned {
                                Image(systemName: "star.fill")
                                    .font(.caption2)
                                    .foregroundStyle(.yellow)
                                    .padding(5)
                                    .background(.black.opacity(0.45), in: Circle())
                            }
                            Spacer()
                            if item.isNearby {
                                HStack(spacing: 4) {
                                    Circle().fill(Color.green).frame(width: 7, height: 7)
                                    Text("Nearby")
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(.white)
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(.black.opacity(0.48), in: Capsule())
                            } else if item.isOnTailnet {
                                HStack(spacing: 4) {
                                    Circle().fill(Color.cyan).frame(width: 7, height: 7)
                                    Text("Tailscale")
                                        .font(.caption2.weight(.semibold))
                                        .foregroundStyle(.white)
                                }
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(.black.opacity(0.52), in: Capsule())
                            }
                        }
                        Spacer()
                    }
                    .padding(10)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 112)
                .clipped()

                VStack(alignment: .leading, spacing: 2) {
                    Text(item.displayName)
                        .font(.headline)
                        .lineLimit(1)
                    Text(item.effectiveEndpoint.displayAddress)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .clipShape(.rect(cornerRadius: 28))
            .contentShape(.rect(cornerRadius: 28))
        }
        .buttonStyle(.plain)
        .glassEffect(.regular.interactive(), in: .rect(cornerRadius: 28))
        .hoverEffect(.lift)
        .contextMenu {
            Button("Connect", systemImage: "play.fill", action: onConnect)
            Button("Host Settings…", systemImage: "slider.horizontal.3", action: onEdit)
            Button(item.host.isPinned ? "Unpin" : "Pin to Top",
                   systemImage: item.host.isPinned ? "star.slash" : "star",
                   action: onTogglePin)
            Divider()
            Button("Remove from Recents", systemImage: "xmark.circle", action: onRemove)
            Button("Forget Host & Key", systemImage: "trash", role: .destructive, action: onForgetAll)
        }
        .task(id: "\(item.id.uuidString)-\(store.thumbnailRevision)") {
            thumbnail = store.thumbnailData(for: item.id).flatMap(UIImage.init(data:))
        }
        .accessibilityLabel(
            item.isNearby
                ? "Connect to \(item.displayName), nearby"
                : (item.isOnTailnet ? "Connect to \(item.displayName), reachable via Tailscale" : "Connect to \(item.displayName)")
        )
    }
}

private struct IPadHostEditorSheet: View {
    let original: SavedHost
    let defaultSettings: ConnectionSettings
    let onSave: (SavedHost) -> Void
    let onCancel: () -> Void

    @State private var name: String
    @State private var address: String
    @State private var port: String
    @State private var isPinned: Bool
    @State private var settings: ConnectionSettings
    @State private var hasSavedUnlockPassword: Bool

    init(
        host: SavedHost,
        defaultSettings: ConnectionSettings,
        onSave: @escaping (SavedHost) -> Void,
        onCancel: @escaping () -> Void
    ) {
        self.original = host
        self.defaultSettings = defaultSettings
        self.onSave = onSave
        self.onCancel = onCancel
        _name = State(initialValue: host.name)
        _address = State(initialValue: host.preferredAddress.host)
        _port = State(initialValue: String(host.preferredAddress.port))
        _isPinned = State(initialValue: host.isPinned)
        _settings = State(initialValue: host.settings)
        _hasSavedUnlockPassword = State(initialValue: HostUnlockCredentials.hasSavedPassword(forFingerprint: host.fingerprint))
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("Host") {
                    TextField("Name", text: $name)
                    TextField("Address", text: $address)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                    TextField("Port", text: $port)
                        .keyboardType(.numberPad)
                    Toggle("Pin to Top", isOn: $isPinned)
                }
                if hasSavedUnlockPassword, let fp = original.fingerprint {
                    Section("Remote Unlock") {
                        Button("Remove Saved Unlock Password", role: .destructive) {
                            HostUnlockCredentials.deletePassword(forFingerprint: fp)
                            hasSavedUnlockPassword = false
                        }
                    }
                }
                Section("Display & Picture") {
                    Picker("Resolution", selection: $settings.resolution) {
                        ForEach(SessionModel.Resolution.allCases) { r in
                            Text(r.title).tag(r.rawValue)
                        }
                    }
                    Picker("On a Slow Network", selection: $settings.motionPreference) {
                        ForEach(SessionModel.MotionPreference.allCases) { m in
                            Text(m.title).tag(m.rawValue)
                        }
                    }
                    Picker("Color", selection: $settings.colorPreference) {
                        ForEach(ColorPreference.allCases) { option in
                            Text(option.title).tag(option.rawValue)
                        }
                    }
                    if settings.colorPreference == ColorPreference.tenBit.rawValue && original.hostSupports10Bit == false {
                        Text("This host did not offer 10-bit color on the last connection.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    } else if settings.colorPreference == ColorPreference.hdr.rawValue && original.hostSupportsHDR == false {
                        Text("This host did not offer HDR on the last connection (requires an HDR display on Apple silicon).")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                    Toggle("Use AV1 Video", isOn: $settings.videoAV1)
                    if settings.videoAV1 && original.hostSupportsAV1 == false {
                        Text("This host offered HEVC only on the last connection.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                    Toggle("Use GSC4 4:4:4 Video", isOn: $settings.videoGSC4)
                    if settings.videoGSC4 && (settings.colorPreference == ColorPreference.tenBit.rawValue
                        || settings.colorPreference == ColorPreference.hdr.rawValue) {
                        Text("GSC4 4:4:4 runs in 8-bit color (Automatic); 10-bit and HDR sessions use AV1 or HEVC.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    } else if settings.videoGSC4 && original.hostSupportsGSC4 == false {
                        Text("This host did not offer GSC4 4:4:4 video on the last connection.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                    let selectedLayout = AudioChannelLayout(rawValue: settings.audioChannelLayout) ?? .stereo
                    Picker("Audio Channels", selection: $settings.audioChannelLayout) {
                        ForEach(AudioChannelLayout.allCases) { option in
                            Text(option.title).tag(option.rawValue)
                        }
                    }
                    if settings.audioChannelLayout == AudioChannelLayout.surround51.rawValue && original.hostSupportsSurround51 == false {
                        Text("This host did not offer 5.1 surround audio on the last connection.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    } else if settings.audioChannelLayout == AudioChannelLayout.surround71.rawValue && original.hostSupportsSurround71 == false {
                        Text("This host did not offer 7.1 surround audio on the last connection.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                    Picker("Audio Quality", selection: $settings.audioBitratePreset) {
                        ForEach(AudioBitratePreset.allCases) { preset in
                            Text(preset.label(for: selectedLayout)).tag(preset.rawValue)
                        }
                    }
                    Picker("Audio Latency", selection: $settings.audioFrameDuration) {
                        ForEach(AudioFrameDuration.allCases) { option in
                            Text(option.title).tag(option.rawValue)
                        }
                    }
                }
                Section {
                    Button("Reset to Global Defaults") {
                        settings = defaultSettings
                    }
                }
            }
            .navigationTitle("Host Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel", action: onCancel) }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        let trimmedAddr = address.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !trimmedAddr.isEmpty, let p = UInt16(port.trimmingCharacters(in: .whitespaces)), p > 0 else { return }
                        var updated = original
                        let trimmedName = name.trimmingCharacters(in: .whitespacesAndNewlines)
                        updated.name = trimmedName.isEmpty ? trimmedAddr : trimmedName
                        updated.hasCustomName = original.hasCustomName || trimmedName != original.name
                        updated.preferredAddress = HostEndpoint(host: trimmedAddr, port: p)
                        updated.knownAddresses = SavedHost.deduplicatedEndpoints([updated.preferredAddress] + original.knownAddresses)
                        updated.isPinned = isPinned
                        updated.settings = settings
                        onSave(updated)
                    }
                    .disabled(address.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                }
            }
        }
    }
}

/// A nearby Mac: a large target with its kind of computer.
private struct MacCard: View {
    let host: NearbyHost
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            VStack(alignment: .leading, spacing: 14) {
                Image(systemName: host.symbol)
                    .font(.system(size: 40, weight: .light))
                    .symbolRenderingMode(.hierarchical)
                    .foregroundStyle(.tint)
                    .frame(height: 44)
                VStack(alignment: .leading, spacing: 2) {
                    Text(host.name)
                        .font(.headline)
                        .lineLimit(2)
                        .multilineTextAlignment(.leading)
                    Text(host.host)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(20)
            .contentShape(.rect(cornerRadius: 28))
        }
        .buttonStyle(.plain)
        .glassEffect(.regular.interactive(), in: .rect(cornerRadius: 28))
        .hoverEffect(.lift)
        .accessibilityLabel("Connect to \(host.name)")
        .accessibilityHint(host.isLaptop ? "MacBook" : "Mac")
    }
}

/// A soft wash behind the glass, in the app's green.
private struct Backdrop: View {
    var body: some View {
        ZStack {
            Color(uiColor: .systemGroupedBackground)
            LinearGradient(colors: [Color.green.opacity(0.16), Color.teal.opacity(0.08), .clear],
                           startPoint: .topLeading, endPoint: .center)
        }
        .ignoresSafeArea()
    }
}

/// What went wrong last, with the way forward.
private struct NoticeBanner: View {
    let notice: SessionModel.Notice
    let model: SessionModel

    var body: some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: notice.kind == .problem ? "exclamationmark.triangle.fill" : "info.circle.fill")
                .font(.title2)
                .foregroundStyle(notice.kind == .problem ? .orange : .accentColor)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 4) {
                Text(notice.title).font(.headline)
                Text(notice.text).font(.subheadline).foregroundStyle(.secondary)
                if notice.offersForgetKey {
                    Button("Forget Saved Key", role: .destructive) { model.forgetSavedKey() }
                        .buttonStyle(.glass)
                        .padding(.top, 6)
                }
            }
            Spacer(minLength: 0)
            Button("Dismiss", systemImage: "xmark") { model.notice = nil }
                .labelStyle(.iconOnly)
                .buttonStyle(.glass)
        }
        .padding(18)
        .glassEffect(.regular, in: .rect(cornerRadius: 24))
        .accessibilityElement(children: .contain)
    }
}

/// Over the connect screen while a connection is on its way.
private struct ProgressCard: View {
    @Bindable var model: SessionModel
    @FocusState private var focus: Field?
    @State private var shakes = 0
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private enum Field { case name, password }

    var body: some View {
        // Centered when it fits; scrolling when large text or the keyboard
        // leaves too little room, so its buttons stay reachable.
        ViewThatFits(in: .vertical) {
            card
            ScrollView { card }.scrollBounceBehavior(.basedOnSize)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background { Rectangle().fill(.black.opacity(0.25)).ignoresSafeArea() }
    }

    private var card: some View {
        VStack(spacing: 22) {
            content
        }
        .padding(32)
        .frame(maxWidth: 440)
        .glassEffect(.regular, in: .rect(cornerRadius: 36))
        .padding(24)
    }

    @ViewBuilder private var content: some View {
        switch model.phase {
        case let .awaitingApproval(code):
            Image(systemName: "person.badge.shield.checkmark")
                .font(.system(size: 44))
                .foregroundStyle(.tint)
                .symbolEffect(.pulse)
            Text("Waiting for “\(model.sessionName)”").font(.title2.bold()).multilineTextAlignment(.center)
            Text("On the Mac, click Allow. Check that it shows this code:")
                .multilineTextAlignment(.center)
                .foregroundStyle(.secondary)
            // One line when it fits, else two groups a line: never broken
            // inside a group, so it reads like the Mac's.
            ViewThatFits(in: .horizontal) {
                Text(code)
                Text(Self.halves(of: code)).multilineTextAlignment(.center)
            }
            .font(.system(size: 44, weight: .semibold, design: .monospaced))
            .tracking(6)
            .accessibilityLabel("Code \(code.map(String.init).joined(separator: " "))")
            cancelButton
        case .signingIn:
            Image(systemName: "lock.laptopcomputer")
                .font(.system(size: 44))
                .foregroundStyle(.tint)
            Text("Sign in to “\(model.sessionName)”").font(.title2.bold()).multilineTextAlignment(.center)
            Text("Use the name and password of the account on that Mac.")
                .multilineTextAlignment(.center)
                .foregroundStyle(.secondary)
            VStack(spacing: 10) {
                TextField("Name", text: $model.signInUser)
                    .textContentType(.username)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .submitLabel(.next)
                    .focused($focus, equals: .name)
                    .onSubmit { focus = .password }
                SecureField("Password", text: $model.signInPassword)
                    .textContentType(.password)
                    .submitLabel(.go)
                    .focused($focus, equals: .password)
                    .onSubmit { model.signIn() }
            }
            .textFieldStyle(.roundedBorder)
            // A wrong password shakes the fields, as the Mac's login window
            // does, and puts the cursor back in the password.
            .keyframeAnimator(initialValue: 0.0, trigger: shakes) { fields, x in
                fields.offset(x: reduceMotion ? 0 : x)
            } keyframes: { _ in
                KeyframeTrack {
                    SpringKeyframe(-12.0, duration: 0.06)
                    SpringKeyframe(10.0, duration: 0.06)
                    SpringKeyframe(-7.0, duration: 0.06)
                    SpringKeyframe(4.0, duration: 0.06)
                    SpringKeyframe(0.0, duration: 0.08)
                }
            }
            .onAppear { focus = model.signInUser.isEmpty ? .name : .password }
            .onChange(of: model.signInError) { _, error in
                guard error != nil else { return }
                shakes += 1
                focus = .password
            }
            if HostUnlockCredentials.isAvailable {
                let biometry = HostUnlockCredentials.currentBiometryKind().label
                Toggle(isOn: $model.signInSaveUnlockPassword) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Save for Remote Unlock (\(biometry))")
                            .font(.subheadline)
                        Text("Stored in Keychain on this iPad only; requires \(biometry) to unlock.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .disabled(model.signInBusy)
            }
            if let error = model.signInError {
                Label(error, systemImage: "exclamationmark.circle.fill")
                    .font(.callout)
                    .foregroundStyle(.red)
                    .transition(.opacity)
            }
            HStack(spacing: 12) {
                cancelButton
                Button {
                    model.signIn()
                } label: {
                    if model.signInBusy { ProgressView() } else { Text("Sign In") }
                }
                .buttonStyle(.glassProminent)
                .disabled(!model.canSignIn)
                .keyboardShortcut(.defaultAction)
            }
        case let .reconnecting(attempt):
            ProgressView().controlSize(.large)
            Text("Reconnecting to “\(model.sessionName)”…").font(.title3.bold()).multilineTextAlignment(.center)
            Text("Attempt \(attempt)").foregroundStyle(.secondary).monospacedDigit()
            cancelButton
        case .loadingPicture:
            ProgressView().controlSize(.large)
            Text("Loading “\(model.sessionName)”’s screen…").font(.title3.bold()).multilineTextAlignment(.center)
            Text("Connected. The picture is on its way.").foregroundStyle(.secondary)
            cancelButton
        default:
            ProgressView().controlSize(.large)
            Text("Connecting to “\(model.sessionName)”…").font(.title3.bold()).multilineTextAlignment(.center)
            if let hint = model.connectHint {
                Text(hint).font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            cancelButton
        }
    }

    /// "ABCD-EFGH-IJKL-MNOP" → "ABCD-EFGH\nIJKL-MNOP".
    static func halves(of code: String) -> String {
        let groups = code.split(separator: "-")
        guard groups.count > 1 else { return code }
        let mid = (groups.count + 1) / 2
        return groups[..<mid].joined(separator: "-") + "\n" + groups[mid...].joined(separator: "-")
    }

    private var cancelButton: some View {
        Button("Cancel", role: .cancel) { model.cancel() }
            .buttonStyle(.glass)
            .keyboardShortcut(.cancelAction)
    }
}

/// What applies to every connection.
struct SettingsSheet: View {
    @Bindable var model: SessionModel
    @Environment(\.dismiss) private var dismiss
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("Resolution", selection: $model.resolution) {
                        ForEach(SessionModel.Resolution.allCases) { r in
                            Label(r.title, systemImage: r.symbol).tag(r)
                        }
                    }
                    .pickerStyle(.inline)
                    .labelsHidden()
                } header: {
                    Text("New Connection Defaults — Resolution")
                } footer: {
                    Text("Applied to new connections; long-press any saved host card to customize its settings individually. " + model.resolution.explanation)
                }
                Section {
                    // Segments don't grow with the text size, so the
                    // largest sizes get a list.
                    if typeSize.isAccessibilitySize {
                        Picker("Picture", selection: $model.motion) {
                            ForEach(SessionModel.MotionPreference.allCases) { m in Text(m.title).tag(m) }
                        }
                        .pickerStyle(.inline)
                        .labelsHidden()
                    } else {
                        Picker("Picture", selection: $model.motion) {
                            ForEach(SessionModel.MotionPreference.allCases) { m in Text(m.title).tag(m) }
                        }
                        .pickerStyle(.segmented)
                    }
                    Picker("Color", selection: $model.colorPreference) {
                        ForEach(ColorPreference.allCases) { option in
                            Text(option.title).tag(option)
                        }
                    }
                    Toggle("Use AV1 Video", isOn: $model.av1)
                    Toggle("Use GSC4 4:4:4 Video", isOn: $model.gsc4)
                } header: {
                    Text("Picture & Slow Network")
                } footer: {
                    Text("Color automatically uses Display P3 on wide-gamut displays with no extra bandwidth; 10-bit Color and HDR use more bandwidth (works with HEVC Main10 or 10-bit AV1 on up-to-date hosts). Balanced keeps text crisp at fewer frames per second. Sharp Text also keeps moving content sharper when the network has room. Smooth Motion lets moving content soften so it arrives sooner and more frames get through. AV1 is experimental. "
                         // (with AV1 hardware, older Macs' AV1 decodes here too; without, only an up-to-date Mac's)
                         + (VTRegionDecoder.canDecodeAV1
                            ? "AV1 keeps text sharper than HEVC and needs a Mac with Apple silicon; from an up-to-date one, it also uses less bandwidth."
                            : "AV1 keeps text sharper than HEVC on less bandwidth, and needs an up-to-date Mac with Apple silicon.")
                         + " GSC4 4:4:4 is experimental: on Apple silicon Macs, it keeps colored text and fine UI edges full-chroma sharp in 8-bit color once the network has room (paused automatically in Low Power Mode or 10-bit/HDR).")
                }
                Section {
                    Picker("Audio Channels", selection: $model.audioChannelLayout) {
                        ForEach(AudioChannelLayout.allCases) { option in
                            Text(option.title).tag(option)
                        }
                    }
                    Picker("Audio Quality", selection: $model.audioBitratePreset) {
                        ForEach(AudioBitratePreset.allCases) { preset in
                            Text(preset.label(for: model.audioChannelLayout)).tag(preset)
                        }
                    }
                    Picker("Audio Latency", selection: $model.audioFrameDuration) {
                        ForEach(AudioFrameDuration.allCases) { option in
                            Text(option.title).tag(option)
                        }
                    }
                } header: {
                    Text("Audio")
                } footer: {
                    Text("Stereo is used by default. 5.1 and 7.1 Surround use more audio bandwidth and require a host offering surround audio; hosts without it fall back to stereo automatically. Low Latency (5 ms) halves packetization delay on fast links. Adaptive playout buffering and adaptive FEC run automatically with zero overhead on clean LANs.")
                }
                Section {
                    LabeledContent("This iPad’s key") {
                        Text(QUICIdentity.abbreviatedKeyString(model.viewerFingerprint))
                            .font(.callout.monospaced())
                            .textSelection(.enabled)
                    }
                } footer: {
                    Text("Macs you allow remember this key. It stays on this iPad.")
                }
                Section {
                    LabeledContent("Version", value: Bundle.main.versionDescription)
                }
            }
            .navigationTitle("Settings")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
    }
}

extension Bundle {
    /// "26.10.6 (202610300638, 1516547)", as the Mac apps' About panel.
    var versionDescription: String {
        let version = infoDictionary?["CFBundleShortVersionString"] as? String ?? "?"
        let build = infoDictionary?["CFBundleVersion"] as? String ?? "?"
        let commit = (infoDictionary?["GlassActCommit"] as? String).flatMap { $0.isEmpty ? nil : $0 }
        return "\(version) (\(build)\(commit.map { ", \($0)" } ?? ""))"
    }
}
