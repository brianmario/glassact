import AppKit
import SwiftUI

/// Owns the settings window. The Host is a hand-run accessory app, so there's
/// no `Settings` scene to do it.
///
/// The window has a size of its own and the panes scroll inside it: SwiftUI
/// never sizes it, which below macOS 27 is what crashes (`HostedWindowSizing`).
@MainActor
final class HostSettingsWindow: NSObject, NSWindowDelegate {
    let model: HostSettingsModel
    let navigation: HostSettingsNavigation
    private(set) var window: NSWindow?

    init(model: HostSettingsModel, navigation: HostSettingsNavigation = HostSettingsNavigation()) {
        self.model = model
        self.navigation = navigation
    }

    func show() {
        model.refreshAll()
        let window = window ?? makeWindow()
        self.window = window
        window.makeKeyAndOrderFront(nil)
        NSApp.activate()
    }

    func close() { window?.close() }

    /// Once a second and on every change; free while the window is closed.
    func refresh() {
        guard let window, window.isVisible else { return }
        model.refresh()
    }

    private func makeWindow() -> NSWindow {
        let hosting = NSHostingController(rootView: HostSettingsView(model: model, navigation: navigation))
        hosting.sizingOptions = []
        hosting.sceneBridgingOptions = [.toolbars]
        let window = HostSettingsGallery.isRunning ? HostSettingsGallery.makeWindow(hosting)
                                                   : NSWindow(contentViewController: hosting)
        window.styleMask = [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView]
        window.toolbarStyle = .unified
        window.title = navigation.pane.title
        navigation.onPaneChanged = { [weak window] pane in window?.title = pane.title }
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.contentMinSize = NSSize(width: 700, height: 440)
        window.setContentSize(NSSize(width: 780, height: 620))
        window.center()
        if !HostSettingsGallery.isRunning { window.setFrameAutosaveName("glassact.host.settings") }
        return window
    }

    func windowDidBecomeKey(_ notification: Notification) {
        model.refreshAll() // Login Items or a permission may have changed in System Settings
    }

    func windowWillClose(_ notification: Notification) {
        window?.delegate = nil
        window = nil
    }

    /// An accessory app shows no menu bar, but its main menu still answers the
    /// keyboard: without one, ⌘W and ⌘V do nothing in the Host's windows.
    /// ⌘Q is left out on purpose. It would end sharing for whoever is
    /// connected; Quit is in the status menu.
    static func mainMenu(target: AnyObject, settings: Selector) -> NSMenu {
        func menu(_ title: String, _ items: [(String, Selector, String)]) -> NSMenuItem {
            let holder = NSMenuItem()
            let menu = NSMenu(title: title)
            for (title, action, key) in items { menu.addItem(withTitle: title, action: action, keyEquivalent: key) }
            holder.submenu = menu
            return holder
        }
        let main = NSMenu()
        let app = menu("Glass Act Host", [("Settings…", settings, ",")])
        app.submenu?.items.first?.target = target
        main.addItem(app)
        main.addItem(menu("Edit", [("Undo", Selector(("undo:")), "z"), ("Redo", Selector(("redo:")), "Z"),
                                   ("Cut", #selector(NSText.cut(_:)), "x"), ("Copy", #selector(NSText.copy(_:)), "c"),
                                   ("Paste", #selector(NSText.paste(_:)), "v"),
                                   ("Select All", #selector(NSText.selectAll(_:)), "a")]))
        main.addItem(menu("Window", [("Close", #selector(NSWindow.performClose(_:)), "w"),
                                     ("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m")]))
        return main
    }
}
