import AppKit
import GlassActSession

/// Placement of a Viewer app HUD notice over the canvas.
enum CanvasNoticePlacement: Equatable {
    /// Centered over a frozen picture (`HostNotice.sessionOffScreen`).
    case center
    /// Non-blocking banner near the top, clear of macOS's Lock Screen password field.
    case topBanner
}

struct CanvasNoticeAction {
    var title: String
    var symbolName: String?
    var isPrimary: Bool
    var isEnabled: Bool = true
    var handler: @MainActor () -> Void
}

struct CanvasNotice {
    var text: String
    var detail: String? = nil
    var detailIsError: Bool = false
    var placement: CanvasNoticePlacement
    var actions: [CanvasNoticeAction] = []
}

/// Visual-effect HUD that passes pointer events straight through to the remote
/// Mac's canvas when it has no interactive controls, and accepts clicks only
/// while showing action buttons (e.g. Remote Unlock on the Lock Screen banner).
private final class NoticeOverlayView: NSVisualEffectView {
    var isInteractive = false
    override func hitTest(_ point: NSPoint) -> NSView? {
        isInteractive ? super.hitTest(point) : nil
    }
}

/// Mac Viewer app canvas: inherits §5 presentation, fit/pan geometry, cursor
/// metadata compositing, and input forwarding from `GlassActCanvasView` and
/// adds the app's HUD notice / Remote Unlock banner overlay.
final class CanvasView: GlassActCanvasView {
    /// A message over the picture (the host's HOST_NOTICE); nil hides it.
    private var noticeView: NoticeOverlayView?
    private var noticeActionHandlers: [@MainActor () -> Void] = []

    func showNotice(_ notice: CanvasNotice?) {
        noticeView?.removeFromSuperview()
        noticeView = nil
        noticeActionHandlers = []
        guard let notice else { return }

        let box = NoticeOverlayView()
        box.isInteractive = !notice.actions.isEmpty
        box.material = .hudWindow
        box.blendingMode = .withinWindow
        box.state = .active
        box.wantsLayer = true
        box.layer?.cornerRadius = notice.placement == .topBanner ? 12 : 14
        box.translatesAutoresizingMaskIntoConstraints = false

        let label = NSTextField(wrappingLabelWithString: notice.text)
        label.alignment = notice.placement == .topBanner ? .natural : .center
        label.font = .systemFont(ofSize: notice.placement == .topBanner ? 13 : 14, weight: .medium)
        label.preferredMaxLayoutWidth = notice.placement == .topBanner ? 440 : 380
        label.translatesAutoresizingMaskIntoConstraints = false

        let textColumn: NSView
        if let detail = notice.detail, !detail.isEmpty {
            let detailLabel = NSTextField(wrappingLabelWithString: detail)
            detailLabel.alignment = notice.placement == .topBanner ? .natural : .center
            detailLabel.font = .systemFont(ofSize: 11.5)
            detailLabel.textColor = notice.detailIsError ? .systemOrange : .secondaryLabelColor
            detailLabel.preferredMaxLayoutWidth = notice.placement == .topBanner ? 440 : 380
            let vStack = NSStackView(views: [label, detailLabel])
            vStack.orientation = .vertical
            vStack.alignment = notice.placement == .topBanner ? .leading : .centerX
            vStack.spacing = 2
            vStack.translatesAutoresizingMaskIntoConstraints = false
            textColumn = vStack
        } else {
            textColumn = label
        }

        let hPad: CGFloat = notice.placement == .topBanner ? 14 : 20
        let vPad: CGFloat = notice.placement == .topBanner ? 9 : 14
        let content: NSView
        if notice.placement == .topBanner {
            var views: [NSView] = []
            if let iconImage = NSImage(systemSymbolName: "lock.fill", accessibilityDescription: nil) {
                let icon = NSImageView(image: iconImage)
                icon.contentTintColor = .secondaryLabelColor
                icon.symbolConfiguration = .init(pointSize: 13, weight: .medium)
                views.append(icon)
            }
            views.append(textColumn)
            for (idx, action) in notice.actions.enumerated() {
                noticeActionHandlers.append(action.handler)
                let button = NSButton(title: action.title, target: self, action: #selector(noticeActionClicked(_:)))
                button.tag = idx
                button.controlSize = .small
                button.bezelStyle = .rounded
                button.isEnabled = action.isEnabled
                if let symbolName = action.symbolName,
                   let img = NSImage(systemSymbolName: symbolName, accessibilityDescription: nil) {
                    button.image = img
                    button.imagePosition = .imageLeading
                }
                if action.isPrimary {
                    button.keyEquivalent = ""
                    button.bezelColor = .controlAccentColor
                }
                views.append(button)
            }
            let stack = NSStackView(views: views)
            stack.orientation = .horizontal
            stack.alignment = .centerY
            stack.spacing = 8
            stack.translatesAutoresizingMaskIntoConstraints = false
            content = stack
        } else {
            content = textColumn
        }

        box.addSubview(content)
        addSubview(box)
        var constraints: [NSLayoutConstraint] = [
            content.leadingAnchor.constraint(equalTo: box.leadingAnchor, constant: hPad),
            content.trailingAnchor.constraint(equalTo: box.trailingAnchor, constant: -hPad),
            content.topAnchor.constraint(equalTo: box.topAnchor, constant: vPad),
            content.bottomAnchor.constraint(equalTo: box.bottomAnchor, constant: -vPad),
            box.centerXAnchor.constraint(equalTo: centerXAnchor),
            box.widthAnchor.constraint(lessThanOrEqualTo: widthAnchor, constant: -32),
        ]
        switch notice.placement {
        case .center:
            constraints.append(box.centerYAnchor.constraint(equalTo: centerYAnchor))
        case .topBanner:
            constraints.append(box.topAnchor.constraint(equalTo: topAnchor, constant: 14))
        }
        NSLayoutConstraint.activate(constraints)
        noticeView = box
    }

    @objc private func noticeActionClicked(_ sender: NSButton) {
        let idx = sender.tag
        guard noticeActionHandlers.indices.contains(idx) else { return }
        noticeActionHandlers[idx]()
    }
}
