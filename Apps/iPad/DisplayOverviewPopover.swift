import GlassActSession
import SwiftUI

/// Spatial Display Overview popover for iPadOS (§4.10), showing the host Mac's displays
/// arranged by global coordinates with live snapshots from `DISPLAY_SNAPSHOT_REQUEST` (0x65/0x66).
struct IPadDisplayOverviewPopover: View {
    let model: SessionModel
    let onPick: (UInt32) -> Void
    let onRefresh: () -> Void

    var body: some View {
        let layout = DisplayOverviewLayout.layout(for: model.displayPicker)
        let canvasWidth: CGFloat = 460
        let rawHeight = canvasWidth / max(0.6, layout.aspectRatio)
        let canvasHeight = min(300, max(170, rawHeight))

        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 10) {
                Label("Displays", systemImage: "display.2")
                    .font(.headline)
                Spacer()
                if model.displaySnapshotCache.isRefreshing {
                    ProgressView()
                        .controlSize(.small)
                }
                Button("Refresh", systemImage: "arrow.clockwise") {
                    onRefresh()
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.glass)
                .disabled(model.unlockState.isHostScreenLocked || model.displaySnapshotCache.isRefreshing)
                .accessibilityLabel("Refresh display previews")
            }

            GeometryReader { geo in
                let aspect = max(0.25, layout.aspectRatio)
                let fitW = min(geo.size.width, geo.size.height * aspect)
                let fitH = fitW / aspect
                let originX = (geo.size.width - fitW) / 2
                let originY = (geo.size.height - fitH) / 2
                ZStack(alignment: .topLeading) {
                    ForEach(layout.tiles) { tile in
                        let rect = CGRect(
                            x: originX + tile.normalizedFrame.minX * fitW,
                            y: originY + tile.normalizedFrame.minY * fitH,
                            width: tile.normalizedFrame.width * fitW,
                            height: tile.normalizedFrame.height * fitH
                        ).insetBy(dx: 4, dy: 4)
                        displayTile(tile, size: rect.size)
                            .frame(width: max(56, rect.width), height: max(56, rect.height))
                            .position(x: rect.midX, y: rect.midY)
                    }
                }
            }
            .frame(width: canvasWidth, height: canvasHeight)
            .padding(6)
            .background(Color.black.opacity(0.16), in: .rect(cornerRadius: 16))
            .overlay(RoundedRectangle(cornerRadius: 16).strokeBorder(.separator.opacity(0.5)))

            if model.unlockState.isHostScreenLocked {
                Label("Live previews are paused while this Mac is locked.", systemImage: "lock.fill")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                Text("Tap a display to switch without interrupting the session.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(18)
        .frame(width: canvasWidth + 48)
    }

    @ViewBuilder
    private func displayTile(_ tile: DisplayOverviewLayout.Tile, size: CGSize) -> some View {
        Button {
            onPick(tile.id)
        } label: {
            ZStack {
                if let cgImage = model.decodedDisplayImages[tile.id] {
                    Image(decorative: cgImage, scale: 1)
                        .resizable()
                        .aspectRatio(contentMode: .fill)
                        .frame(width: max(56, size.width), height: max(56, size.height))
                        .clipped()
                } else {
                    LinearGradient(
                        colors: [Color(uiColor: .secondarySystemBackground), Color.black.opacity(0.45)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                    Image(systemName: "display")
                        .font(.system(size: min(32, max(18, size.height * 0.28)), weight: .light))
                        .foregroundStyle(.secondary)
                }

                VStack(spacing: 0) {
                    HStack {
                        Spacer()
                        if tile.isPending {
                            HStack(spacing: 4) {
                                ProgressView().controlSize(.mini)
                                Text("Switching…")
                                    .font(.caption2.weight(.semibold))
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(.ultraThinMaterial, in: Capsule())
                        } else if tile.isShown {
                            Label("Shown", systemImage: "checkmark.circle.fill")
                                .font(.caption2.weight(.semibold))
                                .foregroundStyle(.white)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 4)
                                .background(Color.accentColor, in: Capsule())
                        }
                    }
                    .padding(6)

                    Spacer(minLength: 0)

                    VStack(alignment: .leading, spacing: 1) {
                        Text(tile.name)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.white)
                            .lineLimit(1)
                        Text(tile.detail)
                            .font(.caption2)
                            .foregroundStyle(.white.opacity(0.84))
                            .lineLimit(1)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 6)
                    .background(
                        LinearGradient(
                            colors: [.clear, .black.opacity(0.72)],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                }
            }
            .clipShape(.rect(cornerRadius: 10))
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(
                        tile.isShown ? Color.accentColor : Color.white.opacity(0.24),
                        lineWidth: tile.isShown ? 2.5 : 1
                    )
            )
            .shadow(color: .black.opacity(0.22), radius: 4, y: 2)
        }
        .buttonStyle(.plain)
        .hoverEffect(.lift)
        .accessibilityLabel("\(tile.name), \(tile.detail)\(tile.isShown ? ", currently shown" : "")")
    }
}
