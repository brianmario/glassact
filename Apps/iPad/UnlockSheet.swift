import GlassActSession
import SwiftUI

/// Sheet for Remote Unlock (§4.10) on iPadOS: Face ID / Touch ID saved Keychain unlock or a
/// one-shot Mac login password prompt with opt-in Keychain storage after confirmed unlock.
struct IPadUnlockSheet: View {
    @Bindable var model: SessionModel
    @State private var password = ""
    @State private var saveInKeychain = false
    @FocusState private var passwordFocused: Bool
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        let biometry = model.unlockBiometry
        NavigationStack {
            Form {
                if model.hasSavedUnlockPassword {
                    Section {
                        Button {
                            model.unlockWithSavedPassword()
                        } label: {
                            HStack(spacing: 10) {
                                Image(systemName: biometry.symbolName)
                                Text("Unlock with \(biometry.label)")
                                    .fontWeight(.semibold)
                            }
                            .frame(maxWidth: .infinity)
                        }
                        .disabled(model.isUnlockBusy)
                    } header: {
                        Text("Saved Password")
                    }
                }

                Section {
                    SecureField("Mac Password", text: $password)
                        .textContentType(.password)
                        .submitLabel(.go)
                        .focused($passwordFocused)
                        .disabled(model.isUnlockBusy)
                        .onSubmit { submit() }

                    if model.canSaveUnlockPassword {
                        Toggle(isOn: $saveInKeychain) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("Save in Keychain (\(biometry.label))")
                                Text("Stored on this iPad only and protected by \(biometry.label). Saved once unlock succeeds.")
                                    .font(.caption)
                                    .foregroundStyle(.secondary)
                            }
                        }
                        .disabled(model.isUnlockBusy)
                    }
                } header: {
                    Text(model.hasSavedUnlockPassword ? "Or Enter Password" : "Password for “\(model.sessionName)”")
                } footer: {
                    Text("Your password is typed into the remote Mac’s Lock Screen only while it’s locked on console.")
                }

                if model.isUnlockBusy {
                    Section {
                        HStack(spacing: 10) {
                            ProgressView()
                            Text(model.isAuthenticatingUnlock ? "Authenticating…" : "Sending unlock…")
                                .foregroundStyle(.secondary)
                        }
                    }
                } else if let feedback = model.unlockState.feedback {
                    Section {
                        Label(feedback.text, systemImage: feedback.isError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                            .foregroundStyle(feedback.isError ? AnyShapeStyle(.orange) : AnyShapeStyle(.secondary))
                    }
                }

                if model.hasSavedUnlockPassword {
                    Section {
                        Button("Remove Saved Unlock Password", role: .destructive) {
                            model.removeSavedUnlockPassword()
                        }
                        .disabled(model.isUnlockBusy)
                    }
                }
            }
            .navigationTitle("Unlock Mac")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") {
                        password = ""
                        dismiss()
                    }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Unlock") { submit() }
                        .disabled(model.isUnlockBusy || password.isEmpty)
                }
            }
        }
        .onAppear {
            model.refreshSavedUnlockPassword()
            passwordFocused = !model.hasSavedUnlockPassword
        }
        .onDisappear {
            password = ""
        }
    }

    private func submit() {
        guard !model.isUnlockBusy, !password.isEmpty else { return }
        let pw = password
        let save = saveInKeychain
        password = ""
        model.submitUnlockPassword(pw, saveInKeychain: save)
    }
}
