import AppKit
import GlassActShare

/// What the Host is doing right now, in words, a symbol and a tint. The menu's
/// first row and the top of Settings › Sharing both show it.
struct HostStatus: Equatable {
    enum Activity: Equatable { case idle, ready, sharing, agent, attention }

    var activity: Activity
    var symbol: String
    var tint: NSColor
    var title: String
    var subtitle: String

    static let starting = HostStatus(activity: .idle, symbol: "ellipsis", tint: .systemGray,
                                     title: "Starting…", subtitle: "Getting ready for viewers")

    @MainActor
    static func current(_ controller: HostController, identityError: String?) -> HostStatus {
        if let identityError {
            return HostStatus(activity: .attention, symbol: "exclamationmark", tint: .systemRed,
                              title: "Can’t Start", subtitle: identityError)
        }
        switch controller.phase {
        case .starting:
            return .starting
        case .needsScreenRecording:
            return HostStatus(activity: .attention, symbol: "exclamationmark", tint: .systemOrange,
                              title: "Screen Recording Is Off",
                              subtitle: "Allow Glass Act Host in Privacy & Security")
        case .listening:
            let reach = HostPresence.visibleNearby ? "Viewers nearby can connect to “\(HostPresence.computerName)”"
                                                   : "Viewers can connect to \(HostPresence.localAddress)"
            return HostStatus(activity: .ready, symbol: "rectangle.on.rectangle", tint: .controlAccentColor,
                              title: "Ready to Share", subtitle: reach + " · nothing is recorded until one does")
        case .viewerConnected where controller.agentAccess.snapshot.agentActive:
            let agent = controller.agentAccess.snapshot
            let name = agent.label.isEmpty || agent.label == "agent" ? "An agent" : "“\(agent.label)”"
            if agent.viewOnly {
                return HostStatus(activity: .agent, symbol: "eye", tint: .systemPurple, title: "An Agent Is Watching",
                                  subtitle: "\(name) can see this screen but not control it")
            }
            if agent.paused {
                return HostStatus(activity: .attention, symbol: "pause.fill", tint: .systemOrange,
                                  title: "Agent Paused", subtitle: agent.pauseReason)
            }
            return HostStatus(activity: .agent, symbol: "cursorarrow.rays", tint: .systemPurple,
                              title: "An Agent Is Using This Mac",
                              subtitle: "\(name) started \(ago(agent.since)) · your mouse and keyboard always win")
        case .viewerConnected:
            let entry = controller.connectedViewerFingerprint.flatMap { controller.authorizedViewers.entry(for: $0) }
            let name = entry.flatMap { $0.name.isEmpty && $0.device.isEmpty ? nil : "“\($0.displayName)”" }
            return HostStatus(activity: .sharing, symbol: "rectangle.fill.on.rectangle.fill", tint: .systemGreen,
                              title: "Sharing This Screen",
                              subtitle: "\(name ?? "A viewer") connected \(ago(controller.viewerConnectedAt))")
        case .stopped:
            return HostStatus(activity: .idle, symbol: "pause.fill", tint: .systemGray, title: "Not Listening",
                              subtitle: "Quit and reopen Glass Act Host to let viewers connect")
        }
    }

    @MainActor private static func ago(_ date: Date?) -> String {
        date.map { relative.localizedString(for: $0, relativeTo: Date()) } ?? "just now"
    }

    @MainActor private static let relative: RelativeDateTimeFormatter = {
        let f = RelativeDateTimeFormatter()
        f.unitsStyle = .full
        return f
    }()
}
