import AppKit
import GlassActSession
import Observation
import SwiftUI

/// Observable state for the Mac Viewer's Remote Unlock sheet (§4.10).
@MainActor @Observable
final class RemoteUnlockModel {
    var hostName = ""
    var hostFingerprint: String?
    var state = RemoteUnlockState()
    var hasSavedPassword = false
    var biometry: HostUnlockCredentials.BiometryKind = HostUnlockCredentials.currentBiometryKind()
    var passwordInput = ""
    var saveInKeychain = false
    var isAuthenticatingBiometry = false

    @ObservationIgnored var onSubmitPassword: ((_ password: String, _ saveInKeychain: Bool) -> Void)?
    @ObservationIgnored var onUnlockWithSaved: (() -> Void)?
    @ObservationIgnored var onRemoveSaved: (() -> Void)?
    @ObservationIgnored var onCancel: (() -> Void)?

    var canSaveInKeychain: Bool {
        HostUnlockCredentials.isAvailable && HostUnlockCredentials.accountKey(forFingerprint: hostFingerprint) != nil
    }

    var isBusy: Bool {
        state.isSending || isAuthenticatingBiometry
    }

    func refreshSavedStatus() {
        biometry = HostUnlockCredentials.currentBiometryKind()
        hasSavedPassword = HostUnlockCredentials.hasSavedPassword(forFingerprint: hostFingerprint)
    }

    func reset() {
        state.sessionEnded()
        hostFingerprint = nil
        hasSavedPassword = false
        passwordInput = ""
        saveInKeychain = false
        isAuthenticatingBiometry = false
    }
}

/// Modal sheet attached to the session window for typing (or using a Touch ID–protected Keychain)
/// Mac login password to unlock the remote host (§4.10).
struct UnlockSheetView: View {
    @Bindable var model: RemoteUnlockModel
    @FocusState private var passwordFocused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                Image(systemName: "lock.open.desktopcomputer")
                    .font(.system(size: 32))
                    .foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Unlock “\(model.hostName)”")
                        .font(.title3.weight(.semibold))
                    Text("Your password is typed into the remote Mac’s Lock Screen only while it’s locked.")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            if model.hasSavedPassword {
                VStack(spacing: 8) {
                    Button {
                        model.onUnlockWithSaved?()
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: model.biometry.symbolName)
                            Text("Unlock with \(model.biometry.label)")
                        }
                        .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.large)
                    .disabled(model.isBusy)

                    HStack {
                        Rectangle().fill(.separator.opacity(0.6)).frame(height: 1)
                        Text("or enter password")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Rectangle().fill(.separator.opacity(0.6)).frame(height: 1)
                    }
                    .padding(.top, 2)
                }
            }

            VStack(alignment: .leading, spacing: 10) {
                SecureField("Mac Password", text: $model.passwordInput, prompt: Text("Password"))
                    .textFieldStyle(.roundedBorder)
                    .controlSize(.large)
                    .focused($passwordFocused)
                    .disabled(model.isBusy)
                    .onSubmit { submitPassword() }

                if model.canSaveInKeychain {
                    Toggle(isOn: $model.saveInKeychain) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Save in Keychain (\(model.biometry.label))")
                                .font(.callout)
                            Text("Stored on this Mac only and protected by \(model.biometry.label). Saved once unlock succeeds.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .toggleStyle(.checkbox)
                    .disabled(model.isBusy)
                }
            }

            if model.isBusy {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text(model.isAuthenticatingBiometry ? "Authenticating…" : "Sending unlock…")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            } else if let feedback = model.state.feedback {
                Label(feedback.text, systemImage: feedback.isError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                    .font(.callout)
                    .foregroundStyle(feedback.isError ? AnyShapeStyle(.orange) : AnyShapeStyle(.secondary))
                    .fixedSize(horizontal: false, vertical: true)
            }

            Divider()

            HStack {
                if model.hasSavedPassword {
                    Button("Remove Saved Password", role: .destructive) {
                        model.onRemoveSaved?()
                    }
                    .buttonStyle(.link)
                    .disabled(model.isBusy)
                }
                Spacer()
                Button("Cancel") { model.onCancel?() }
                    .keyboardShortcut(.cancelAction)
                Button("Unlock") { submitPassword() }
                    .keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent)
                    .disabled(model.isBusy || model.passwordInput.isEmpty)
            }
        }
        .padding(20)
        .frame(width: 420)
        .onAppear {
            model.refreshSavedStatus()
            passwordFocused = !model.hasSavedPassword
        }
    }

    private func submitPassword() {
        guard !model.isBusy, !model.passwordInput.isEmpty else { return }
        let pw = model.passwordInput
        let save = model.saveInKeychain
        model.passwordInput = ""
        model.onSubmitPassword?(pw, save)
    }
}
