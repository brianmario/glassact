import GlassActSync
import Testing

/// Runs the suites that start real `GSCRegionEncoder`s one at a time.
///
/// The encoders share a process-wide session pool: its cached Metal session, the effort tier a new
/// region starts from, and its encode and rANS queues. `.serialized` only orders the tests within
/// one suite, so another suite starting or releasing an encoder in the middle of a test changed
/// what that test found in the pool. Put this on every suite that starts one.
struct SharedSessionPoolTrait: SuiteTrait, TestScoping {
    /// One suite at a time, first come first served. Waiting suspends, so it holds no thread.
    private final class Gate: Sendable {
        private struct State {
            var held = false
            var waiting: [CheckedContinuation<Void, Never>] = []
        }
        private let state = Mutex(State())

        func enter() async {
            await withCheckedContinuation { c in
                let free = state.withLock { s in
                    if s.held {
                        s.waiting.append(c)
                        return false
                    }
                    s.held = true
                    return true
                }
                if free { c.resume() }
            }
        }

        func leave() {
            // (handed straight to the next in line: `held` stays true)
            let next = state.withLock { s -> CheckedContinuation<Void, Never>? in
                guard !s.waiting.isEmpty else {
                    s.held = false
                    return nil
                }
                return s.waiting.removeFirst()
            }
            next?.resume()
        }
    }

    private static let gate = Gate()

    /// (not recursive, so this is once around the whole suite, never again for a test inside it)
    func provideScope(for test: Test, testCase: Test.Case?,
                      performing function: @Sendable () async throws -> Void) async throws {
        await Self.gate.enter()
        defer { Self.gate.leave() }
        try await function()
    }
}

extension Trait where Self == SharedSessionPoolTrait {
    static var usesSharedSessionPool: Self { Self() }
}
