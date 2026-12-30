import AppKit
import Darwin
import GlassActShare
import GlassActTransport
import SwiftUI

/// Debug builds only: `Glass Act Host --settings-gallery <folder>` draws every
/// settings pane with made-up data in light and dark, saves a picture of each,
/// checks that clicking each sidebar row shows its pane, and quits. No
/// controller is made, so nothing listens, no permission is asked for, and
/// this Mac's name, addresses and approved viewers never appear.
@MainActor
enum HostSettingsGallery {
    private(set) static var isRunning = false

    static func runIfAsked() -> Bool {
        #if DEBUG
        let arguments = CommandLine.arguments
        guard let flag = arguments.firstIndex(of: "--settings-gallery"), flag + 1 < arguments.count else { return false }
        isRunning = true
        let folder = URL(fileURLWithPath: arguments[flag + 1], isDirectory: true)
        NSApplication.shared.setActivationPolicy(.accessory)
        Task { @MainActor in
            await run(into: folder)
            await clickSidebar()
            exit(0)
        }
        NSApplication.shared.run()
        return true
        #else
        return false
        #endif
    }

    /// Drawn as the active window even on a locked Mac.
    static func makeWindow(_ content: NSViewController) -> NSWindow { ActiveWindow(contentViewController: content) }

    private final class ActiveWindow: NSWindow {
        override var isKeyWindow: Bool { true }
        override var isMainWindow: Bool { true }
    }

    #if DEBUG
    private enum Scene: String, CaseIterable { case ready, sharing, agent, attention }

    private static func run(into folder: URL) async {
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        for dark in [false, true] {
            NSApp.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            for scene in Scene.allCases {
                for pane in HostSettingsPane.allCases where scene == .sharing || shows(pane, in: scene) {
                    let settings = HostSettingsWindow(model: sample(scene), navigation: HostSettingsNavigation(pane: pane))
                    settings.show()
                    NSApp.activate(ignoringOtherApps: true) // from a terminal, a polite request is refused
                    try? await Task.sleep(for: .milliseconds(700))
                    if let window = settings.window {
                        capture(window, to: folder.appendingPathComponent(
                            "\(pane.rawValue)-\(scene.rawValue)-\(dark ? "dark" : "light").png"))
                    }
                    settings.close()
                }
            }
        }
    }

    /// Clicks every sidebar row in an ordinary window, as a mouse would.
    private static func clickSidebar() async {
        NSApp.appearance = nil
        let navigation = HostSettingsNavigation(pane: .sharing)
        let settings = HostSettingsWindow(model: sample(.sharing), navigation: navigation)
        settings.show()
        try? await Task.sleep(for: .seconds(1))
        guard let window = settings.window, let root = window.contentView?.superview, let table = firstTable(in: root)
        else { return print("clicks: no sidebar") }
        for pane in HostSettingsPane.allCases.reversed() {
            let rows = (0..<table.numberOfRows).filter { table.rect(ofRow: $0).height > 20 }
            guard let index = HostSettingsPane.allCases.firstIndex(of: pane), index < rows.count else { continue }
            let rect = table.rect(ofRow: rows[index])
            let point = table.convert(NSPoint(x: rect.minX + 60, y: rect.midY), to: nil)
            let hit = root.hitTest(root.convert(point, from: nil)).map { String(describing: type(of: $0)) } ?? "nothing"
            for type in [NSEvent.EventType.leftMouseDown, .leftMouseUp] {
                if let event = NSEvent.mouseEvent(with: type, location: point, modifierFlags: [],
                                                  timestamp: ProcessInfo.processInfo.systemUptime,
                                                  windowNumber: window.windowNumber, context: nil, eventNumber: 0,
                                                  clickCount: 1, pressure: 1) { NSApp.postEvent(event, atStart: false) }
            }
            try? await Task.sleep(for: .milliseconds(400))
            print("click \(pane): shows \(navigation.pane), row \(rows[index]) of \(table.numberOfRows), hit \(hit)",
                  navigation.pane == pane ? "ok" : "FAILED")
        }
        settings.close()
    }

    /// Beyond the full set in `sharing`, only the panes a scene changes.
    private static func shows(_ pane: HostSettingsPane, in scene: Scene) -> Bool {
        switch scene {
        case .sharing: true
        case .ready: pane == .sharing || pane == .media
        case .agent: pane == .sharing || pane == .agents
        case .attention: [.sharing, .viewers, .agents, .permissions].contains(pane)
        }
    }

    /// The window as the window server composites it, sidebar material and
    /// all. An app may always read its own windows, but the call is gone from
    /// the SDK, so it's looked up. On a locked Mac that comes back empty, and
    /// the views draw themselves on a plain background instead.
    private static func capture(_ window: NSWindow, to url: URL) {
        typealias CreateImage = @convention(c) (CGRect, UInt32, UInt32, UInt32) -> Unmanaged<CGImage>?
        let session = CGSessionCopyCurrentDictionary() as? [String: Any]
        let isLocked = session?["CGSSessionScreenIsLocked"] as? Bool == true
        if !isLocked, let symbol = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "CGWindowListCreateImage"),
           let image = unsafeBitCast(symbol, to: CreateImage.self)(.null, 1 << 3, UInt32(window.windowNumber), 1 << 3) {
            save(NSBitmapImageRep(cgImage: image.takeRetainedValue()), to: url)
        } else if let view = window.contentView?.superview,
                  let bitmap = view.bitmapImageRepForCachingDisplay(in: view.bounds) {
            view.cacheDisplay(in: view.bounds, to: bitmap)
            NSGraphicsContext.saveGraphicsState()
            NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
            NSApp.effectiveAppearance.performAsCurrentDrawingAppearance {
                NSColor.underPageBackgroundColor.setFill()
                NSGraphicsContext.current?.compositingOperation = .destinationOver
                view.bounds.fill(using: .destinationOver)
                // The sidebar's list sits inside a material, which doesn't draw this way.
                guard let list = firstTable(in: view) else { return }
                list.appearance = NSApp.effectiveAppearance
                guard var rows = list.bitmapImageRepForCachingDisplay(in: list.bounds) else { return }
                list.cacheDisplay(in: list.bounds, to: rows)
                if NSApp.effectiveAppearance.name == .darkAqua { rows = lightenedText(in: rows) ?? rows }
                var frame = list.convert(list.bounds, to: view)
                if view.isFlipped { frame.origin.y = view.bounds.height - frame.maxY }
                rows.draw(in: frame, from: .zero, operation: .sourceOver, fraction: 1, respectFlipped: false, hints: nil)
            }
            NSGraphicsContext.restoreGraphicsState()
            save(bitmap, to: url)
        }
    }

    /// Sidebar text is black in dark mode too until the window server puts it
    /// through the material's color filter. This stands in for that filter.
    private static func lightenedText(in rows: NSBitmapImageRep) -> NSBitmapImageRep? {
        guard let image = rows.cgImage, let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: image.width, height: image.height, bitsPerComponent: 8,
                                      bytesPerRow: image.width * 4, space: space,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue),
              let data = context.data else { return nil }
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        let count = image.width * image.height * 4
        let bytes = data.bindMemory(to: UInt8.self, capacity: count)
        for i in stride(from: 0, to: count, by: 4) where max(bytes[i], bytes[i + 1], bytes[i + 2]) < 6 {
            // White, premultiplied by the pixel's own alpha.
            for channel in 0..<3 { bytes[i + channel] = bytes[i + 3] }
        }
        guard let lightened = context.makeImage() else { return nil }
        let result = NSBitmapImageRep(cgImage: lightened)
        result.size = rows.size
        return result
    }

    /// Breadth first, so the sidebar's list comes before anything inside a pane.
    private static func firstTable(in root: NSView) -> NSTableView? {
        var queue = [root]
        while !queue.isEmpty {
            let view = queue.removeFirst()
            if let table = view as? NSTableView { return table }
            queue += view.subviews
        }
        return nil
    }

    private static func save(_ bitmap: NSBitmapImageRep, to url: URL) {
        try? bitmap.representation(using: .png, properties: [:])?.write(to: url)
    }

    private static func sample(_ scene: Scene) -> HostSettingsModel {
        let model = HostSettingsModel(controller: nil, permissions: .sample(granted: scene != .attention))
        model.computerName = "Example Mac"
        model.address = "example-mac.local"
        model.fingerprint = String(repeating: "5e1a", count: 16)
        model.opensAtLogin = true
        model.updatesEnabled = true
        model.checksAutomatically = true
        model.lastUpdateCheck = Date(timeIntervalSinceNow: -7200)
        model.sharesSystemAudio = true
        model.audioDriver = scene == .ready ? .notInstalled : .ready(version: "1.0")
        model.latestEvent = "listening on port 4433"
        var laptop = AuthorizedViewers.Entry(fingerprint: String(repeating: "a1", count: 32))
        (laptop.device, laptop.kind, laptop.approvedAs) = ("MacBook Air", .viewer, .viewer)
        (laptop.address, laptop.lastSeenAt) = ("192.0.2.12", Date(timeIntervalSinceNow: -300))
        var tablet = AuthorizedViewers.Entry(fingerprint: String(repeating: "b2", count: 32))
        (tablet.name, tablet.device, tablet.viewOnly) = ("Living Room", "iPad Pro", true)
        (tablet.kind, tablet.approvedAs, tablet.lastSeenAt) = (.viewer, .viewer, Date(timeIntervalSinceNow: -260_000))
        var agent = AuthorizedViewers.Entry(fingerprint: String(repeating: "c3", count: 32))
        (agent.label, agent.device, agent.kind, agent.approvedAs) = ("release-checks", "Mac mini", .agent, .agent)
        agent.lastSeenAt = Date(timeIntervalSinceNow: -4000)
        model.entries = [laptop, tablet, agent]
        switch scene {
        case .ready:
            model.status = HostStatus(activity: .ready, symbol: "rectangle.on.rectangle", tint: .controlAccentColor,
                                      title: "Ready to Share",
                                      subtitle: "Viewers nearby can connect to “Example Mac” · nothing is recorded until one does")
        case .sharing:
            (model.hasViewer, model.isCapturing, model.connected) = (true, true, laptop.fingerprint)
            model.status = HostStatus(activity: .sharing, symbol: "rectangle.fill.on.rectangle.fill", tint: .systemGreen,
                                      title: "Sharing This Screen", subtitle: "“MacBook Air” connected 5 minutes ago")
        case .agent:
            (model.hasViewer, model.isCapturing, model.connected) = (true, true, agent.fingerprint)
            model.agentControls = true
            model.status = HostStatus(activity: .agent, symbol: "cursorarrow.rays", tint: .systemPurple,
                                      title: "An Agent Is Using This Mac",
                                      subtitle: "“release-checks” started 5 minutes ago · your mouse and keyboard always win")
        case .attention:
            model.entries = []
            (model.failedSignIns, model.lastFailedSignInAddress) = (3, "192.0.2.40")
            model.agentsMayControl = false
            model.crashNoticeTitle = "Glass Act Host quit unexpectedly yesterday."
            model.status = HostStatus(activity: .ready, symbol: "rectangle.on.rectangle", tint: .controlAccentColor,
                                      title: "Ready to Share", subtitle: "Viewers can connect to example-mac.local")
        }
        return model
    }
    #endif
}
