public import Foundation
import GlassActTransport
public import GlassActWire
import LocalAuthentication
import Security

/// Opt-in per-host Mac unlock password storage in the Data Protection Keychain (§4.10, §13).
///
/// - **Host-key bound:** every entry is keyed strictly by the host's normalized 64-hex SPKI
///   fingerprint (never by hostname or IP), so a spoofed address can never reuse another Mac's
///   saved password.
/// - **Device-bound & user-presence gated:** stored with
///   `kSecAttrAccessibleWhenUnlockedThisDeviceOnly` and `SecAccessControl` `.userPresence`
///   (Touch ID / Face ID / device passcode enforced by the OS on every read; never synced to
///   iCloud Keychain).
/// - **No plaintext disk fallback:** on unsigned / no-team builds without a Data Protection
///   Keychain access group (`isAvailable == false`), saving is simply unavailable and the Viewer
///   falls back to a one-shot prompt.
public enum HostUnlockCredentials {
    public static let service = "app.glassact.viewer.unlock-password"

    public enum BiometryKind: Equatable, Sendable {
        case faceID
        case touchID
        case opticID
        case passcode

        public var label: String {
            switch self {
            case .faceID: "Face ID"
            case .touchID: "Touch ID"
            case .opticID: "Optic ID"
            case .passcode: "Passcode"
            }
        }

        public var symbolName: String {
            switch self {
            case .faceID: "faceid"
            case .touchID: "touchid"
            case .opticID: "opticid"
            case .passcode: "lock.open.fill"
            }
        }
    }

    public enum ValidationError: Error, Equatable, Sendable {
        case empty
        case tooLong
        case controlCharacters

        public var userMessage: String {
            switch self {
            case .empty:
                "Enter the password for this Mac."
            case .tooLong:
                "Passwords longer than \(UnlockState.maxPasswordBytes) bytes can’t be sent for Remote Unlock."
            case .controlCharacters:
                "The password contains unsupported control characters."
            }
        }
    }

    public enum Failure: Error, Equatable, Sendable {
        /// This build has no Data Protection Keychain access group (no signing team).
        case unavailable
        /// Host fingerprint is missing or malformed.
        case invalidHostKey
        case validation(ValidationError)
        case notFound
        case cancelled
        case authFailed
        case keychain(OSStatus)

        public var userMessage: String? {
            switch self {
            case .cancelled:
                nil
            case .unavailable:
                "Keychain storage isn’t available in this build."
            case .invalidHostKey:
                "Can’t verify this Mac’s identity key yet."
            case let .validation(err):
                err.userMessage
            case .notFound:
                "No saved unlock password was found for this Mac."
            case .authFailed:
                "Authentication failed."
            case let .keychain(status):
                "Keychain error (\(status))."
            }
        }
    }

    /// True when this build has a Data Protection Keychain access group.
    public static var isAvailable: Bool {
        KeychainIdentity.appAccessGroup != nil
    }

    /// The device's active local-authentication method (for UI labels/icons).
    public static func currentBiometryKind() -> BiometryKind {
        let context = LAContext()
        var error: NSError?
        guard context.canEvaluatePolicy(.deviceOwnerAuthenticationWithBiometrics, error: &error) else {
            return .passcode
        }
        switch context.biometryType {
        case .faceID: return .faceID
        case .touchID: return .touchID
        case .opticID: return .opticID
        case .none: return .passcode
        @unknown default: return .passcode
        }
    }

    /// Canonical Keychain account key for a host fingerprint (64 lowercase hex chars), or nil
    /// if the fingerprint is empty or invalid. Never falls back to hostnames.
    public static func accountKey(forFingerprint raw: String?) -> String? {
        SavedHost.normalizeFingerprint(raw)
    }

    /// Validates raw password UTF-8 bytes against the Host's `UNLOCK_TYPE` rules (§4.10):
    /// 1...256 UTF-8 bytes, no C0 controls (`0x00...0x1F`, incl. `\r`/`\n`) or DEL (`0x7F`).
    public static func validatePasswordBytes(_ raw: UnsafeRawBufferPointer) -> ValidationError? {
        guard !raw.isEmpty else { return .empty }
        guard raw.count <= UnlockState.maxPasswordBytes else { return .tooLong }
        for b in raw {
            if b < 0x20 || b == 0x7F { return .controlCharacters }
        }
        return nil
    }

    /// Validates a Swift `String` password and copies its UTF-8 bytes into a wiped `SecretBytes`.
    public static func secretBytes(fromPassword password: String) -> Result<SecretBytes, ValidationError> {
        var mutable = password
        return mutable.withUTF8 { utf8 in
            let raw = UnsafeRawBufferPointer(utf8)
            if let err = validatePasswordBytes(raw) {
                return .failure(err)
            }
            return .success(SecretBytes(copying: raw))
        }
    }

    /// Non-prompting existence check: returns true if a saved unlock password exists in Keychain
    /// for `fingerprint`, without triggering Touch ID / Face ID.
    public static func hasSavedPassword(forFingerprint fingerprint: String?) -> Bool {
        guard let group = KeychainIdentity.appAccessGroup,
              let account = accountKey(forFingerprint: fingerprint) else { return false }
        let context = LAContext()
        context.interactionNotAllowed = true
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecAttrAccessGroup as String: group,
            kSecUseDataProtectionKeychain as String: true,
            kSecUseAuthenticationContext as String: context,
            kSecReturnData as String: false,
            kSecReturnAttributes as String: false,
        ]
        let status = SecItemCopyMatching(query as CFDictionary, nil)
        return status == errSecSuccess || status == errSecInteractionNotAllowed
    }

    /// Saves `secret` in the Data Protection Keychain for `fingerprint`, gated by `.userPresence`
    /// (Touch ID / Face ID / device passcode) and bound to this device only.
    @discardableResult
    public static func savePassword(_ secret: SecretBytes, forFingerprint fingerprint: String?) -> Result<Void, Failure> {
        guard let group = KeychainIdentity.appAccessGroup else { return .failure(.unavailable) }
        guard let account = accountKey(forFingerprint: fingerprint) else { return .failure(.invalidHostKey) }
        let validationError: ValidationError? = secret.withUnsafeBytes { validatePasswordBytes($0) }
        if let validationError { return .failure(.validation(validationError)) }

        var cfError: Unmanaged<CFError>?
        guard let access = SecAccessControlCreateWithFlags(
            kCFAllocatorDefault,
            kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
            .userPresence,
            &cfError
        ) else {
            let code = cfError.map { OSStatus(CFErrorGetCode($0.takeRetainedValue())) } ?? errSecInternalError
            return .failure(code == errSecMissingEntitlement ? .unavailable : .keychain(code))
        }

        // Replace any existing password for this host fingerprint.
        deletePassword(forFingerprint: account)

        let status: OSStatus = secret.withUnsafeBytes { raw in
            let data = Data(raw)
            let attrs: [String: Any] = [
                kSecClass as String: kSecClassGenericPassword,
                kSecAttrService as String: service,
                kSecAttrAccount as String: account,
                kSecAttrAccessGroup as String: group,
                kSecAttrLabel as String: "Glass Act Remote Unlock",
                kSecUseDataProtectionKeychain as String: true,
                kSecAttrAccessControl as String: access,
                kSecValueData as String: data,
            ]
            return SecItemAdd(attrs as CFDictionary, nil)
        }
        if status == errSecSuccess { return .success(()) }
        return .failure(status == errSecMissingEntitlement ? .unavailable : .keychain(status))
    }

    /// Authenticates the user (Touch ID / Face ID / passcode) off the main thread and returns
    /// the stored password in a wiped `SecretBytes` container. `completion` runs on the main queue.
    public static func loadPassword(
        forFingerprint fingerprint: String?,
        reason: String,
        completion: @escaping @Sendable @MainActor (Result<SecretBytes, Failure>) -> Void
    ) {
        guard let group = KeychainIdentity.appAccessGroup else {
            DispatchQueue.main.async { completion(.failure(.unavailable)) }
            return
        }
        guard let account = accountKey(forFingerprint: fingerprint) else {
            DispatchQueue.main.async { completion(.failure(.invalidHostKey)) }
            return
        }
        DispatchQueue.global(qos: .userInitiated).async {
            let context = LAContext()
            context.localizedReason = reason
            let query: [String: Any] = [
                kSecClass as String: kSecClassGenericPassword,
                kSecAttrService as String: service,
                kSecAttrAccount as String: account,
                kSecAttrAccessGroup as String: group,
                kSecUseDataProtectionKeychain as String: true,
                kSecUseAuthenticationContext as String: context,
                kSecReturnData as String: true,
                kSecMatchLimit as String: kSecMatchLimitOne,
            ]
            var result: CFTypeRef?
            let status = SecItemCopyMatching(query as CFDictionary, &result)
            let outcome: Result<SecretBytes, Failure>
            switch status {
            case errSecSuccess:
                if let data = result as? Data {
                    let secret: Result<SecretBytes, ValidationError> = data.withUnsafeBytes { raw in
                        if let err = validatePasswordBytes(raw) { return .failure(err) }
                        return .success(SecretBytes(copying: raw))
                    }
                    switch secret {
                    case let .success(bytes): outcome = .success(bytes)
                    case let .failure(err): outcome = .failure(.validation(err))
                    }
                } else {
                    outcome = .failure(.notFound)
                }
            case errSecItemNotFound:
                outcome = .failure(.notFound)
            case errSecUserCanceled:
                outcome = .failure(.cancelled)
            case errSecAuthFailed:
                outcome = .failure(.authFailed)
            case errSecMissingEntitlement:
                outcome = .failure(.unavailable)
            default:
                outcome = .failure(.keychain(status))
            }
            DispatchQueue.main.async {
                completion(outcome)
            }
        }
    }

    /// Removes the saved unlock password for `fingerprint`, if any.
    public static func deletePassword(forFingerprint fingerprint: String?) {
        guard let group = KeychainIdentity.appAccessGroup,
              let account = accountKey(forFingerprint: fingerprint) else { return }
        SecItemDelete([
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecAttrAccessGroup as String: group,
            kSecUseDataProtectionKeychain as String: true,
        ] as CFDictionary)
    }

    /// Removes every saved Remote Unlock password stored by this app (called on Uninstall).
    public static func deleteAllPasswords() {
        guard let group = KeychainIdentity.appAccessGroup else { return }
        SecItemDelete([
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccessGroup as String: group,
            kSecUseDataProtectionKeychain as String: true,
        ] as CFDictionary)
    }
}

/// Pure Remote Unlock UI state machine (§4.10), shared by the Mac and iPad Viewers.
public struct RemoteUnlockState: Equatable, Sendable {
    public enum Feedback: Equatable, Sendable {
        case info(String)
        case error(String)

        public var text: String {
            switch self {
            case let .info(s), let .error(s): s
            }
        }

        public var isError: Bool {
            if case .error = self { true } else { false }
        }
    }

    public enum StateOutcome: Equatable, Sendable {
        case available
        case typed
        case notLocked
        case failed
        case ignored
    }

    public private(set) var isHostScreenLocked = false
    public private(set) var isHostUnlockAvailable = false
    public private(set) var isSending = false
    public private(set) var feedback: Feedback?

    public init() {}

    /// Show the compact Unlock Mac banner/button when the host is locked and advertised support.
    public var canShowUnlockBanner: Bool {
        isHostScreenLocked && isHostUnlockAvailable
    }

    /// Apply a `HOST_NOTICE` code. Returns `true` when the screen transitioned from locked to
    /// unlocked (so callers can commit a pending Keychain save and close the unlock sheet).
    @discardableResult
    public mutating func receivedHostNotice(_ code: UInt8) -> Bool {
        let wasLocked = isHostScreenLocked
        switch code {
        case HostNotice.screenLocked:
            isHostScreenLocked = true
            return false
        case HostNotice.none:
            isHostScreenLocked = false
            isSending = false
            feedback = nil
            return wasLocked
        case HostNotice.sessionOffScreen:
            isHostScreenLocked = false
            isSending = false
            feedback = nil
            return false
        default:
            return false
        }
    }

    /// Apply an `UNLOCK_STATE` code from the host.
    @discardableResult
    public mutating func receivedUnlockState(_ state: UInt8) -> StateOutcome {
        switch state {
        case UnlockState.available:
            isHostUnlockAvailable = true
            return .available
        case UnlockState.typed:
            isSending = false
            feedback = .info("Unlock sent — waiting for the Mac to unlock…")
            return .typed
        case UnlockState.notLocked:
            isSending = false
            isHostScreenLocked = false
            feedback = nil
            return .notLocked
        case UnlockState.failed:
            isSending = false
            feedback = .error("Couldn’t unlock right now. Wait a moment if you tried recently, or make sure the Lock Screen is ready.")
            return .failed
        default:
            return .ignored
        }
    }

    public mutating func beginSend() {
        isSending = true
        feedback = nil
    }

    public mutating func showError(_ message: String) {
        isSending = false
        feedback = .error(message)
    }

    public mutating func sendTimedOut() {
        guard isSending else { return }
        isSending = false
        feedback = .error("No response from the Mac. Try again.")
    }

    public mutating func clearFeedback() {
        feedback = nil
    }

    public mutating func sessionEnded() {
        isHostScreenLocked = false
        isHostUnlockAvailable = false
        isSending = false
        feedback = nil
    }
}
