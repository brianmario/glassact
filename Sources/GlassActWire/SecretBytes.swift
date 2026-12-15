import Darwin
import os

/// Reference-counted, non-copy-on-write secret byte container wiped with
/// `memset_s` on explicit `wipe()` and in `deinit`.
///
/// Redacts itself in `CustomStringConvertible`, `CustomDebugStringConvertible`,
/// and `CustomReflectable` so string interpolation, `dump`, and assertion
/// failures never print plaintext bytes or their length.
public final class SecretBytes: Equatable, CustomStringConvertible, CustomDebugStringConvertible,
                                CustomReflectable, @unchecked Sendable {
    @safe
    private struct Storage: @unchecked Sendable {
        @unsafe var base: UnsafeMutablePointer<UInt8>?
        var count: Int

        init() {
            unsafe self.base = nil
            self.count = 0
        }

        init(copying bytes: [UInt8]) {
            let n = bytes.count
            guard n > 0 else {
                unsafe self.base = nil
                self.count = 0
                return
            }
            let ptr = UnsafeMutablePointer<UInt8>.allocate(capacity: n)
            bytes.withUnsafeBytes { raw in
                if let src = raw.baseAddress {
                    unsafe _ = memcpy(ptr, src, n)
                }
            }
            unsafe self.base = ptr
            self.count = n
        }

        init(copying raw: UnsafeRawBufferPointer) {
            let n = raw.count
            guard n > 0, let src = raw.baseAddress else {
                unsafe self.base = nil
                self.count = 0
                return
            }
            let ptr = UnsafeMutablePointer<UInt8>.allocate(capacity: n)
            unsafe _ = memcpy(ptr, src, n)
            unsafe self.base = ptr
            self.count = n
        }

        var isWiped: Bool { unsafe base == nil }

        mutating func wipe() {
            if let ptr = unsafe base {
                if count > 0 {
                    unsafe _ = memset_s(ptr, count, 0, count)
                }
                unsafe ptr.deallocate()
                unsafe base = nil
            }
            count = 0
        }

        func withBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
            let buf = unsafe UnsafeRawBufferPointer(start: base, count: count)
            return try unsafe body(buf)
        }

        func equalBytes(to other: Storage) -> Bool {
            guard count == other.count else { return false }
            guard count > 0 else { return true }
            guard let pa = unsafe base, let pb = unsafe other.base else { return false }
            var diff: UInt8 = 0
            for i in 0 ..< count {
                diff |= unsafe pa[i] ^ pb[i]
            }
            return diff == 0
        }
    }

    private let storage: OSAllocatedUnfairLock<Storage>

    public init(copying bytes: [UInt8]) {
        storage = OSAllocatedUnfairLock(uncheckedState: Storage(copying: bytes))
    }

    public init(copying raw: UnsafeRawBufferPointer) {
        storage = OSAllocatedUnfairLock(uncheckedState: unsafe Storage(copying: raw))
    }

    deinit {
        wipe()
    }

    /// Securely zeroes and releases the owned byte buffer in place.
    public func wipe() {
        storage.withLockUnchecked { $0.wipe() }
    }

    public var count: Int {
        storage.withLockUnchecked { $0.count }
    }

    public var isEmpty: Bool { count == 0 }

    public var isWiped: Bool {
        storage.withLockUnchecked { $0.isWiped }
    }

    /// Borrows the raw bytes without copying them into a Swift `Array` or `String`.
    public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
        try storage.withLockUnchecked { try unsafe $0.withBytes(body) }
    }

    public var description: String { "<redacted>" }
    public var debugDescription: String { "<redacted>" }
    public var customMirror: Mirror { Mirror(self, children: ["redacted": true]) }

    public static func == (lhs: SecretBytes, rhs: SecretBytes) -> Bool {
        if lhs === rhs { return true }
        let (first, second) = ObjectIdentifier(lhs) < ObjectIdentifier(rhs) ? (lhs, rhs) : (rhs, lhs)
        return first.storage.withLockUnchecked { a in
            second.storage.withLockUnchecked { b in
                a.equalBytes(to: b)
            }
        }
    }
}
