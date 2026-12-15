import Foundation
import IOKit.pwr_mgt

/// Holds the Mac's display awake while a remote viewer is connected (capture fails
/// while the display sleeps), and releases the assertion when the viewer leaves so
/// normal idle sleep resumes. Main-thread confined.
public final class DisplayAwakeAssertion {
    private let reason: String
    private var assertionID: IOPMAssertionID = 0

    public init(reason: String = "Glass Act viewer connected") {
        self.reason = reason
    }

    deinit {
        setHeld(false)
    }

    public var isHeld: Bool { assertionID != 0 }

    /// Wakes the display immediately and holds it awake while `hold` is true;
    /// releases the assertion when false.
    public func setHeld(_ hold: Bool) {
        if hold {
            var activity: IOPMAssertionID = 0
            IOPMAssertionDeclareUserActivity(reason as CFString, kIOPMUserActiveLocal, &activity)
            guard assertionID == 0 else { return }
            IOPMAssertionCreateWithName(kIOPMAssertionTypePreventUserIdleDisplaySleep as CFString,
                                        IOPMAssertionLevel(kIOPMAssertionLevelOn),
                                        reason as CFString, &assertionID)
        } else if assertionID != 0 {
            IOPMAssertionRelease(assertionID)
            assertionID = 0
        }
    }
}
