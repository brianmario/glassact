/// Display choice (§4.10) — one of the host's displays, in DISPLAY_LIST (0x60). Place and
/// size are in global points (macOS display space: the main display's top-left is 0,0;
/// others may be negative). `pixelsPerPoint100` is the backing scale × 100 (200 = Retina);
/// `rotation` in degrees; the thumbnail as WireWindow's. The wire form is Duo Desktop's
/// (github.com/Stratechery/duo-desktop), byte for byte.
public struct WireDisplay: Equatable, Sendable {
    public var displayID: UInt32
    public var name: String
    public var x: Int32
    public var y: Int32
    public var width: UInt16
    public var height: UInt16
    public var pixelsPerPoint100: UInt16
    public var rotation: UInt16
    public var isMain: Bool
    /// The screen being shared right now.
    public var isShown: Bool
    public var thumbFormat: UInt8
    public var thumbWidth: UInt16
    public var thumbHeight: UInt16
    public var thumb: [UInt8]

    public init(displayID: UInt32, name: String, x: Int32, y: Int32, width: UInt16, height: UInt16,
                pixelsPerPoint100: UInt16 = 100, rotation: UInt16 = 0, isMain: Bool, isShown: Bool,
                thumbFormat: UInt8 = 0, thumbWidth: UInt16 = 0, thumbHeight: UInt16 = 0, thumb: [UInt8] = []) {
        self.displayID = displayID
        self.name = name
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.pixelsPerPoint100 = pixelsPerPoint100
        self.rotation = rotation
        self.isMain = isMain
        self.isShown = isShown
        self.thumbFormat = thumbFormat
        self.thumbWidth = thumbWidth
        self.thumbHeight = thumbHeight
        self.thumb = thumb
    }
}

/// Display choice (§4.10) — the host's answer to one DISPLAY_SELECT
/// (DISPLAY_SELECTED, type 0x62). Sent once the switch is committed (the new
/// session is running at the new screen's size) or refused. It says which
/// screen is now shared (on a refusal: the one still shared), where it sits
/// (global points), the picture size it is sent at (pixels; the mapping is
/// picture → that rect), and where the host put the pointer (global points).
/// Picture-ready is separate: the first frame of the new screen.
public struct WireDisplaySelection: Equatable, Sendable {
    public enum Status: UInt8, Sendable {
        case ok = 0
        /// The screen is not offered (unknown, gone, or hidden): nothing changed.
        case notOffered = 1
        /// Not now (window sharing, no capture): nothing changed.
        case notNow = 2
        /// The host tried and the capture could not be rebuilt.
        case failed = 3
        /// Viewer-side only: the connection ended before an answer.
        case connectionLost = 255
    }
    public var requestedID: UInt32
    public var status: Status
    public var displayID: UInt32
    public var x: Int32
    public var y: Int32
    public var width: UInt16
    public var height: UInt16
    public var pictureWidth: UInt16
    public var pictureHeight: UInt16
    public var pointerPlaced: Bool
    public var pointerX: Int32
    public var pointerY: Int32

    public init(requestedID: UInt32, status: Status, displayID: UInt32, x: Int32 = 0, y: Int32 = 0,
                width: UInt16 = 0, height: UInt16 = 0, pictureWidth: UInt16 = 0, pictureHeight: UInt16 = 0,
                pointerPlaced: Bool = false, pointerX: Int32 = 0, pointerY: Int32 = 0) {
        self.requestedID = requestedID
        self.status = status
        self.displayID = displayID
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.pictureWidth = pictureWidth
        self.pictureHeight = pictureHeight
        self.pointerPlaced = pointerPlaced
        self.pointerX = pointerX
        self.pointerY = pointerY
    }
    public var succeeded: Bool { status == .ok }
}

/// Single-window mode (§4.10) — one pickable window in a WINDOW_LIST. `appName`
/// and `title` are UTF-8 for display; `thumb` is a small lossy image in
/// `thumbFormat` (1 = WebP-lossy, 2 = AVIF-still, 0 = none) at
/// `thumbWidth`×`thumbHeight`. All fields are advisory display metadata — the
/// only load-bearing value is `windowID`, echoed back in WINDOW_SELECT.
public struct WireWindow: Equatable, Sendable {
    public var windowID: UInt32
    public var appName: String
    public var title: String
    public var thumbFormat: UInt8
    public var thumbWidth: UInt16
    public var thumbHeight: UInt16
    public var thumb: [UInt8]

    public init(windowID: UInt32, appName: String, title: String,
                thumbFormat: UInt8, thumbWidth: UInt16, thumbHeight: UInt16, thumb: [UInt8]) {
        self.windowID = windowID
        self.appName = appName
        self.title = title
        self.thumbFormat = thumbFormat
        self.thumbWidth = thumbWidth
        self.thumbHeight = thumbHeight
        self.thumb = thumb
    }
}

/// Overview snapshots (§4.10) — DISPLAY_SNAPSHOT (type 0x66), host → viewer:
/// one still picture of one offered display, sent in answer to
/// DISPLAY_SNAPSHOT_REQUEST (0x65). `format` uses `WindowThumbFormat`
/// (1 = WebP-lossy, 2 = AVIF, 3 = JPEG); advisory display data only.
/// Wire format matches Duo Desktop (github.com/Stratechery/duo-desktop), byte for byte.
public struct WireDisplaySnapshot: Equatable, Sendable {
    public var displayID: UInt32
    public var format: UInt8
    public var width: UInt16
    public var height: UInt16
    public var bytes: [UInt8]

    public init(displayID: UInt32, format: UInt8, width: UInt16, height: UInt16, bytes: [UInt8]) {
        self.displayID = displayID
        self.format = format
        self.width = width
        self.height = height
        self.bytes = bytes
    }

    /// JPEG format byte (`WindowThumbFormat.jpeg`).
    public static let jpeg: UInt8 = WindowThumbFormat.jpeg
}

/// Thumbnail and display-snapshot codecs (`WireWindow.thumbFormat`, `WireDisplay.thumbFormat`,
/// `WireDisplaySnapshot.format`).
public enum WindowThumbFormat {
    public static let none: UInt8 = 0
    public static let webpLossy: UInt8 = 1
    public static let avif: UInt8 = 2
    public static let jpeg: UInt8 = 3
}

/// Text focus (§4.10) — host → viewer, TEXT_FOCUS (type 0x64): where typing
/// goes on the host. Numbers only: no text, value, title, or selection of the
/// element ever crosses the wire. `hasText` false = no text field is focused
/// (or focus reporting is suppressed). Frames are in global points (top-left
/// of the menu-bar screen); width 0 = unknown. Wire format matches Duo Desktop
/// (github.com/Stratechery/duo-desktop), byte for byte.
public struct WireTextFocus: Equatable, Sendable {
    public var hasText: Bool
    public var fieldX: Int32, fieldY: Int32, fieldW: UInt16, fieldH: UInt16
    public var caretX: Int32, caretY: Int32, caretW: UInt16, caretH: UInt16

    public init(hasText: Bool, fieldX: Int32 = 0, fieldY: Int32 = 0, fieldW: UInt16 = 0, fieldH: UInt16 = 0,
                caretX: Int32 = 0, caretY: Int32 = 0, caretW: UInt16 = 0, caretH: UInt16 = 0) {
        self.hasText = hasText
        self.fieldX = fieldX; self.fieldY = fieldY; self.fieldW = fieldW; self.fieldH = fieldH
        self.caretX = caretX; self.caretY = caretY; self.caretW = caretW; self.caretH = caretH
    }

    public static let none = WireTextFocus(hasText: false)
    /// Body is always this many bytes: 1 flag + 2 × (4 + 4 + 2 + 2).
    public static let bodyLength = 25
}

/// Remote unlock (§4.10) — UNLOCK_STATE (type 0x68), host → viewer.
/// `available` is sent once after the handshake when the host accepts
/// UNLOCK_TYPE (0x67) for this session; an older host or one refusing unlock
/// never sends it. Wire format matches Duo Desktop
/// (github.com/Stratechery/duo-desktop), byte for byte.
public enum UnlockState {
    public static let available: UInt8 = 0
    /// The host verified this session is on console and still locked, then
    /// typed the password and Return.
    public static let typed: UInt8 = 1
    /// The screen was not locked when checked: nothing was typed.
    public static let notLocked: UInt8 = 2
    /// The host refused or could not type (not permitted, off console, no
    /// Accessibility, busy/cooldown, or lock screen did not become ready).
    public static let failed: UInt8 = 3
    /// Longest password accepted on the wire, in UTF-8 bytes.
    public static let maxPasswordBytes = 256
}

/// Single-window mode: WINDOW_CONTROL actions.
public enum WindowAction {
    public static let fullscreen: UInt8 = 1
    public static let resize: UInt8 = 2
    public static let endSession: UInt8 = 3
}

/// UI_TREE status codes.
public enum UITreeStatus {
    public static let ok: UInt8 = 0
    /// The host lacks Device Control and Data Access (Accessibility).
    public static let notPermitted: UInt8 = 1
    /// No such window, or nothing focused.
    public static let noWindow: UInt8 = 2
    /// This session isn't allowed to read it (view-only agents may; an
    /// agent with control switched off may not).
    public static let refused: UInt8 = 3
    /// The tree didn't fit in one control message.
    public static let tooLarge: UInt8 = 4
    public static let maxKnown: UInt8 = 4
}

/// Flags OR'd into INPUT's `kind`: the low 7 bits are the kind.
public enum InputFlags {
    /// Sent by an agent, not the person at the viewer: the host applies its
    /// agent policy (scope, "you always win", time limit) and audits it.
    public static let agent: UInt8 = 0x80
    public static let kindMask: UInt8 = 0x7F
}

/// QUALITY's `floor`: the lowest video quality the user accepts (Viewer ›
/// Settings › "When the network is slow"). The host's bandwidth loop steps
/// through quality levels 0 (best) to 3; a floor of n (1–3) caps it at
/// level n.
public enum QualityFloor {
    /// No floor: the bandwidth loop may use every level.
    public static let automatic: UInt8 = 0
    public static let high: UInt8 = 1
    public static let medium: UInt8 = 2
    public static let low: UInt8 = 3
    public static let maxKnown: UInt8 = 3
}

/// HELLO_OK geometry modes (geoMode).
public enum GeometryMode {
    public static let none: UInt8 = 0
    public static let clientResolution: UInt8 = 1
    public static let scale: UInt8 = 2
    public static let native: UInt8 = 3
    /// The host shares a virtual display made at the viewer's size.
    public static let virtualDisplay: UInt8 = 4
}

/// §3.5 — control-stream messages (reliable, ordered). TLV framing:
/// `{type u8, len varint, body}`.
/// HOST_NOTICE codes (§3.5).
public enum HostNotice {
    /// Nothing in force: clear what was shown.
    public static let none: UInt8 = 0
    /// The host's login session is off the screen (another user, or the
    /// login window, has it): the host can't capture, so the picture stays
    /// frozen until it comes back.
    public static let sessionOffScreen: UInt8 = 1
    /// The host's screen is locked: single-window sharing and window/UI-tree
    /// inspection are refused until the screen is unlocked.
    public static let screenLocked: UInt8 = 2

    /// Effective notice to advertise: `sessionOffScreen` takes precedence over
    /// `screenLocked`, which takes precedence over `none`.
    public static func effective(sessionOffScreen: Bool, screenLocked: Bool) -> UInt8 {
        if sessionOffScreen { return self.sessionOffScreen }
        if screenLocked { return self.screenLocked }
        return none
    }
}

/// VIEWER_BYE reasons (§3.5): why the viewer is closing the session.
public enum ViewerBye {
    /// Its user ended the session: Disconnect, or the session window closed.
    public static let disconnected: UInt8 = 1
    /// Its user quit the Viewer.
    public static let quit: UInt8 = 2
    /// Nothing arrived from the host for the liveness timeout; redialing.
    public static let hostUnresponsive: UInt8 = 3
    /// The session failed at the viewer (a protocol or decode error); redialing.
    public static let sessionFailed: UInt8 = 4

    /// Whether the viewer left on purpose: what its VIEWER_BYE said, else
    /// (an older viewer, a code this build doesn't know, or the goodbye
    /// lost) whether it closed the control stream cleanly.
    public static func leftOnPurpose(bye: UInt8?, closedCleanly: Bool) -> Bool {
        switch bye {
        case disconnected?, quit?: true
        case hostUnresponsive?, sessionFailed?: false
        default: closedCleanly
        }
    }

    public static func describe(_ reason: UInt8) -> String {
        switch reason {
        case disconnected: "the user disconnected"
        case quit: "the user quit the Viewer"
        case hostUnresponsive: "nothing from the host, reconnecting"
        case sessionFailed: "the session failed at the viewer, reconnecting"
        default: "reason \(reason)"
        }
    }
}

/// DIAGNOSTICS_RESULT status codes (§3.5, §13). Unknown codes are treated as
/// non-fatal failures by older Viewers (§12).
public enum DiagnosticsStatus {
    /// Bundle assembled and written to `~/Library/Logs/Glass Act/Diagnostics/<message>`.
    public static let ok: UInt8 = 0
    /// Another diagnostics bundle is already assembling on the Host.
    public static let busy: UInt8 = 1
    /// Writing or assembling the bundle failed on the Host.
    public static let failed: UInt8 = 2
}

/// Network path category for a `WireHostEndpoint` in `HOST_ENDPOINTS` (`0x25`, §3.5, §6).
/// Unknown codes are accepted and treated as `.other` by older Viewers (§12).
public enum HostEndpointKind {
    public static let other: UInt8 = 0
    /// Direct physical LAN address (unicast IPv4/IPv6 or `.local` mDNS).
    public static let lan: UInt8 = 1
    /// Tailscale address (`100.64.0.0/10` CGNAT, `fd7a:115c:a1e0::/48` ULA, or `.ts.net`).
    public static let tailscale: UInt8 = 2
}

/// One dialable endpoint advertised by the Host in `HOST_ENDPOINTS` (`0x25`, §3.5, §6).
public struct WireHostEndpoint: Equatable, Hashable, Sendable {
    public var kind: UInt8
    public var port: UInt16
    public var host: String

    public init(kind: UInt8, port: UInt16, host: String) {
        self.kind = kind
        self.port = port
        self.host = host
    }
}

public enum ControlMessage: Equatable, Sendable {
    case hello(ver: UInt8, width: UInt16, height: UInt16, tileSize: UInt8, pixfmt: UInt8, caps: UInt32)
    /// geoMode 0 = no geometry request; 1 Client Resolution, 2 Scale,
    /// 3 Native, 4 virtual display (only to a host advertising
    /// WireCaps.virtualDisplay) — see `GeometryMode`; requested
    /// IN the handshake so no pixel data ever flows at a geometry the
    /// viewer is about to reject (the host holds streaming, applies, and
    /// re-offers with WireCaps.geometryFinal set).
    case helloOK(ver: UInt8, caps: UInt32,
                 geoMode: UInt8, geoWidth: UInt16, geoHeight: UInt16, geoScale: UInt8)
    /// `bitmap` must be exactly `ceil(dgramCnt/8)` bytes; bit set = datagram received.
    case ack(frameSeq: UInt32, dgramCnt: UInt16, bitmap: [UInt8])
    case ping(nonce: UInt64, tUS: UInt64)
    case pong(nonce: UInt64, tUS: UInt64, recvTUS: UInt64)
    /// SCROLL (§4.8) — reliable, ordered scroll op: content of `rect` becomes the
    /// previous content at `+ (dx, dy)` (per destination pixel), gated
    /// per-tile by `frameSeq` under the same LWW rule as records. Residual
    /// tiles follow as ordinary absolute records under a newer seq.
    case scroll(frameSeq: UInt32, x: UInt16, y: UInt16, width: UInt16, height: UInt16, dx: Int16, dy: Int16)
    /// SCROLL_ACK (§4.8) — viewer → host, after applying a SCROLL: the tiles the op
    /// LWW-skipped (their tileSeq was already ≥ the scroll's seq, i.e. a
    /// newer record beat the TLV). The host invalidates destinations that
    /// sourced from these, closing the record-vs-scroll arrival race with a
    /// one-RTT repair. `digest` is an order-independent XOR fold of
    /// mix(tileIdx, post-scroll tile hash) over the tiles the viewer WROTE:
    /// the host compares it against its emit-time mirror marks and demotes
    /// the whole rect on mismatch — scroll promotion is verified, never
    /// trusted (the host's optimistic shifted-shadow promotion is only sound
    /// while its beliefs are true; a scroll racing a mid-heal window can
    /// promote a wrong hash with no later heal path). Sent for EVERY applied
    /// scroll.
    case scrollAck(frameSeq: UInt32, skipped: [UInt16], digest: UInt64)
    /// Viewer → host: the viewer can't be seen (occluded, hidden,
    /// minimized) — `paused` stops all content; false resumes it. While
    /// paused the host sends keep-alives only (PING) and keeps any video
    /// region alive, so resuming is a plain continuation. Changed pixels
    /// are never lost: they still differ from the ACKed shadow and
    /// re-qualify on the first tick after resume.
    case pauseHint(paused: Bool)
    /// Lossless keyframes (§4.7) — viewer → host: a keyframe with this seq
    /// was applied (per-tile LWW permitting). Sent on the reliable control
    /// stream; because the keyframe itself rode a reliable stream, this
    /// acknowledges *application*, and the host promotes acked hashes/shadow
    /// for the covered tiles exactly as a datagram ACK would.
    case keyframeAck(seq: UInt32)
    /// DELTA repair (§4.8) — viewer → host: DELTA records from `frameSeq` whose
    /// pinned base hash did not match the canvas, so they were received but
    /// NOT applied. Receipt does not imply application for hash-pinned
    /// residuals — the host must clear the in-flight slot WITHOUT promoting
    /// the acked hash (and drop any belief already promoted by the bitmap
    /// ACK), so the tile re-qualifies and heals with an absolute record.
    /// Without this, one base-miss cements a permanently wrong acked hash:
    /// every later delta pins to a base the viewer never had (the photos
    /// loop replay diverges). Sent only when non-empty.
    case deltaNack(frameSeq: UInt32, tiles: [UInt16])
    /// Cursor as metadata (§5) — host → viewer, pointer position
    /// in canvas pixels. Rides the control tunnel (measured to stay snappy
    /// even when the datagram path is saturated), so the composited cursor
    /// moves at control latency, independent of frames.
    case cursorPos(x: UInt16, y: UInt16, visible: Bool)
    /// Cursor as metadata — host → viewer, the pointer image: BGRA, `scale` backing
    /// pixels per point (Retina cursors are 2), hotspot in image pixels.
    /// Sent only when the shape changes.
    case cursorImage(width: UInt16, height: UInt16, hotspotX: UInt16, hotspotY: UInt16,
                     scale: UInt8, bgra: [UInt8])
    /// Viewer → host: request a session
    /// geometry. mode 1 = "Client Resolution" (switch the HOST DISPLAY to
    /// the viewer's logical size — Apple High-Performance style; the host
    /// is assumed personal/unattended), mode 2 = "Scale" (host display
    /// stays native; capture output downscales to the viewer's pixel size).
    /// width/height are the viewer's logical points; scale its backing
    /// factor. The host applies it in session and re-HELLOs on the same
    /// connection with the new dimensions (§4.10).
    case resize(mode: UInt8, width: UInt16, height: UInt16, scale: UInt8)
    /// Bidirectional clipboard sync (either side → the other, reliable).
    /// format 1 = UTF-8 plain text (more types later). Each side watches its
    /// pasteboard and pushes on change; an echo guard (content hash) prevents
    /// a received update from bouncing back. On by default,
    /// gate-able. Bounded by maxBodyLength (1 MB) — big/image types deferred.
    case clipboard(format: UInt8, data: [UInt8])
    /// Client quality policy (§3.5 QUALITY), viewer → host — bounds the
    /// host's automatic bandwidth loop with things only the client knows.
    /// presentedScalePct: how the viewer displays the canvas (100 = 1:1,
    /// <100 = downscaled → host may shed detail for free; 0 = unknown).
    /// floor: the lowest video quality the user accepts, a `QualityFloor`
    /// (0 = automatic, 1–3 = keep high / medium / low).
    /// preferSharpness: 1 = under pressure drop FRAMERATE not quality;
    /// 2 = prefer smooth motion on a thin link (only to a host advertising
    /// `WireCaps.smoothnessPreference`).
    case quality(presentedScalePct: UInt8, floor: UInt8, preferSharpness: UInt8)
    /// Remote input (viewer → host, reliable — a dropped keystroke is
    /// unacceptable). One TLV, internally discriminated by `kind`:
    ///   1 mouseMove   x,y (canvas px)
    ///   2 mouseDown   x,y, a = click count (1 single, 2 double…), b = button
    ///                 (0 L, 1 R, 2 other)
    ///   3 mouseUp     x,y, a = click count, b = button
    ///                 The click count is the viewer's (its own double-click
    ///                 speed and slop); a = 0 reads as 1. Without it every
    ///                 click would post as a first click — no double-click
    ///                 anywhere.
    ///   4 scroll      x,y, dx,dy (i16, line-ish units)
    ///   5 keyDown     keycode u16 (CGKeyCode), flags u32 (CGEventFlags subset)
    ///   6 keyUp       keycode, flags
    ///   7 scroll (px) x,y, dx,dy in points — precise devices (trackpad,
    ///                 Magic Mouse). Kind 4's line units would turn every
    ///                 pixel of a trackpad swipe into a line (~10× overscroll).
    ///                 Additive: receivers parse any non-zero kind and
    ///                 ignore unknown ones.
    /// Coordinates are canvas pixels; the host maps to its display. Both ends
    /// are macOS so CGKeyCodes match directly.
    case input(kind: UInt8, x: UInt16, y: UInt16, a: Int32, b: Int32)
    /// Single-window mode — host → viewer: the pickable on-screen windows,
    /// each with an app name, title, and small lossy thumbnail. Sent once when
    /// the viewer enters single-window mode (a HELLO cap gates it — the host
    /// must hold Screen Recording to enumerate). The list is a snapshot; the
    /// viewer picks one with WINDOW_SELECT. Bounded by maxBodyLength: the host
    /// caps window count and thumbnail size so the whole TLV stays under 1 MB.
    case windowList(windows: [WireWindow])
    /// Single-window mode — viewer → host: the chosen window id from a
    /// WINDOW_LIST. The host rebuilds its capture filter around that single
    /// window; the pinned-video path takes over unchanged. `windowID == 0`
    /// reverts to full-display.
    case windowSelect(windowID: UInt32)
    /// host → viewer: every screen the host
    /// offers, with place, size and a small picture. Sent on DISPLAY_SELECT 0
    /// and again whenever screens are added, removed or moved. Type 0x60.
    case displayList(displays: [WireDisplay])
    /// viewer → host: share this screen
    /// (`displayID` from DISPLAY_LIST); 0 = just send the list. When `placePointer`
    /// is set the host, as part of the switch, puts the pointer at (`pointerX`,
    /// `pointerY`) in global points, clamped inside the new screen (a drag if a
    /// button is held). Type 0x61.
    case displaySelect(displayID: UInt32, placePointer: Bool, pointerX: Int32, pointerY: Int32)
    /// host → viewer: the answer to one
    /// DISPLAY_SELECT (not to 0, which is answered by DISPLAY_LIST). Type 0x62.
    case displaySelected(WireDisplaySelection)
    /// Overview snapshots (§4.10) — viewer → host: send a still of every offered
    /// display, long side at most `maxSide` pixels (64–960). Type 0x65. Older
    /// hosts skip unknown TLVs with no error.
    case displaySnapshotRequest(maxSide: UInt16)
    /// Overview snapshots (§4.10) — host → viewer: one display's still
    /// (`WireDisplaySnapshot`). Type 0x66.
    case displaySnapshot(WireDisplaySnapshot)
    /// Text focus (§4.10) — host → viewer: where typing goes (`WireTextFocus`).
    /// Numbers only, never text content. Type 0x64.
    case textFocus(WireTextFocus)
    /// Remote unlock (§4.10) — viewer → host: UTF-8 Mac password (1...256
    /// bytes), typed with Return only if this session is on console and still
    /// locked. Carried in `SecretBytes` (non-COW, `memset_s`-wiped, redacted).
    /// Type 0x67.
    case unlockType(password: SecretBytes)
    /// Remote unlock (§4.10) — host → viewer (`UnlockState`). Type 0x68.
    case unlockState(state: UInt8)
    /// Single-window mode — viewer → host: a window-chrome action on the
    /// shared window:
    ///   1 fullscreen  — toggle the host window full-screen (via Accessibility);
    ///                   capture follows to the new geometry
    ///   2 resize      — commit the host window to (width, height) points, after
    ///                   a live viewer resize-drag settles (mouse-up)
    ///   3 endSession  — the viewer closed its window; stop single-window capture
    /// Minimize is viewer-local (hide + pause) and sends nothing — minimizing
    /// the host window would App-Nap the content away. width/height are 0 unless
    /// action == 2.
    case windowControl(action: UInt8, width: UInt16, height: UInt16)
    /// Viewer → host: one chunk of a viewer session-log file,
    /// so a remote user can hand their logs over the live session instead of
    /// a side channel. `name` is a bare file name (1–64 of [A-Za-z0-9._-],
    /// no leading dot); chunks arrive in order (`offset` = bytes already
    /// sent), `total` ≤ 16 MB, one chunk ≤ `maxViewerLogChunk`. Gated on the
    /// host's WireCaps.logUpload.
    case viewerLog(name: String, offset: UInt32, total: UInt32, data: [UInt8])
    /// Agents (§14), viewer → host: type this text as-is (the host
    /// posts it as Unicode keyboard input, so it doesn't depend on either
    /// side's keyboard layout). 1–`maxTextInputBytes` bytes of UTF-8.
    /// Gated on the host's WireCaps.agentControl.
    case textInput(text: String)
    /// Agents, viewer → host: an agent started (`active`) or stopped driving
    /// this session — headless or through a person's viewer. The host shows
    /// it, audits it, and applies its agent policy to input flagged
    /// `InputFlags.agent`. `label` names the agent for the indicator (≤ 64
    /// bytes UTF-8).
    case agentState(active: Bool, label: String)
    /// Agents, viewer → host: describe the accessibility tree of a window
    /// (`windowID` 0 = the focused window), at most `maxNodes` elements.
    /// Answered by UI_TREE with the same `requestID`.
    case uiTreeRequest(requestID: UInt32, windowID: UInt32, maxNodes: UInt16)
    /// Agents, host → viewer: the answer to a UI_TREE_REQUEST. `status` is a
    /// `UITreeStatus`; `json` (UTF-8, empty unless `.ok`) is the tree in
    /// canvas pixels — a JSON document, not parsed on any hot path.
    case uiTree(requestID: UInt32, status: UInt8, json: [UInt8])
    /// Agents, host → viewer: whether this session's agent input is accepted
    /// right now (`control`), and if not, why — view-only approval, agent
    /// control switched off at the host, the agent time limit. Sent when
    /// an agent becomes active and whenever the answer changes.
    case agentScope(control: Bool, reason: String)
    /// Viewer → host, once after its first HELLO_OK: the computer it runs on
    /// ("Alex’s MacBook Air"), so the host can name it in its approved-
    /// viewers list. 1–`maxViewerNameBytes` bytes of UTF-8. Display only —
    /// approval is by key, never by name.
    case viewerInfo(name: String)
    /// Video (§4.6, §5), viewer → host: the decoder of video region
    /// (`region`, `generation`) can't decode (a rebuilt hardware session
    /// waiting for a sync frame, or corrupt data) — send a fresh sync frame
    /// so the region recovers in place instead of the session failing. The
    /// host ignores it unless (region, generation) is its live region and
    /// answers at most one every 500 ms (requests inside that window
    /// coalesce into the next allowed sync); the viewer re-asks at most
    /// every 500 ms while the region stays undecodable.
    case syncRequest(region: UInt8, generation: UInt32)
    /// Viewer → host, every 250 ms while the host asks for it
    /// (`WireCaps.deliveryReports`): the bytes received so far, tile
    /// datagrams and video together, at the viewer's clock `tUS`. Between two
    /// reports, the rate the link actually delivered — what the host's own
    /// send-side readings can't see on a deep-buffered path.
    case received(bytes: UInt64, tUS: UInt64)
    /// Host → viewer: something about the host the viewer should show its
    /// user (`HostNotice`). Sent when it changes, and on connect while one is
    /// in force. Viewers ignore codes they don't know.
    case hostNotice(code: UInt8)
    /// Viewer → host, last on the control stream before the viewer closes
    /// it: why it's leaving (`ViewerBye`). Lets the host tell its user
    /// leaving from a drop, which a closed stream alone can't (the viewer's
    /// watchdog closes it cleanly too). Hosts ignore codes they don't know.
    case viewerBye(reason: UInt8)
    /// Host → viewer (`WireCaps.hostDisplaySize`): the pixel size of the display the host shares,
    /// its current mode's (a 5K display at 5120 × 2880 however its picture is scaled). Sent after
    /// the handshake and whenever it changes, to a viewer whose HELLO_OK carries the bit; never in
    /// single-window mode. Display only.
    case hostDisplay(width: UInt16, height: UInt16)
    /// Viewer → host (`WireCaps.systemAudio` + `audioCodecs`, `0x20`): live audio configuration.
    /// `bitrateBPS == 0` selects the active codec's default bitrate; non-zero is clamped by
    /// the host to safe bounds for the active layout. `frameDuration` (`0` = 10 ms, `1` = 5 ms)
    /// and `fecMode` (`0` = automatic, `1` = off, `2` = always on); unknown values fall back
    /// to defaults (§12).
    case audioConfig(bitrateBPS: UInt32, frameDuration: UInt8, fecMode: UInt8)
    /// Viewer → host (`WireCaps.systemAudio` + `audioCodecs`, `0x21`): periodic / loss-triggered audio path
    /// telemetry driving adaptive audio FEC (0 % overhead on clean LAN). Never sent while audio
    /// is idle (INV-10).
    case audioFeedback(generation: UInt16, lossPermille: UInt16, unrecoveredPermille: UInt16,
                       jitterUS: UInt32, playoutDelayUS: UInt32)
    /// Host → viewer (`WireCaps.diagnosticsBundle`, `0x22`, §13): ask the connected
    /// Viewer to flush `SessionLog`, upload `viewer-snapshot.json`, eligible logs, and
    /// crash reports via `VIEWER_LOG` (`0x14`), and finish with `DIAGNOSTICS_BUNDLE`
    /// echoing `requestID` (`>= 1`).
    case diagnosticsCollect(requestID: UInt32)
    /// Viewer → host (`WireCaps.diagnosticsBundle`, `0x23`, §13): trigger or complete
    /// a unified Host-assembled diagnostics `.zip` bundle incorporating the uploaded
    /// safe bare filenames in `files` (`0...maxDiagnosticsBundleFiles`). `requestID == 0`
    /// indicates a Viewer-initiated trigger; `requestID >= 1` answers a Host
    /// `DIAGNOSTICS_COLLECT`.
    case diagnosticsBundle(requestID: UInt32, files: [String])
    /// Host → viewer (`WireCaps.diagnosticsBundle`, `0x24`, §13): completion status
    /// (`DiagnosticsStatus`) for `requestID`. On `.ok`, `message` carries the saved
    /// `.zip` filename; on failure, a short human-readable reason (`<= maxDiagnosticsMessageBytes`).
    case diagnosticsResult(requestID: UInt32, status: UInt8, message: String)
    /// Host → viewer (`WireCaps.hostEndpoints`, `0x25`, §3.5, §6): dialable LAN and
    /// Tailscale endpoints (`0...maxHostEndpoints`) advertised over the authenticated
    /// control stream after `HELLO_OK` and on local interface changes.
    case hostEndpoints(endpoints: [WireHostEndpoint])

    public static let maxViewerLogChunk = 64 << 10
    public static let maxTextInputBytes = 4096
    public static let maxAgentLabelBytes = 64
    public static let maxAgentReasonBytes = 160
    public static let maxViewerNameBytes = 64
    public static let maxViewerLogTotal: UInt32 = 16 << 20
    public static let maxDiagnosticsBundleFiles = 32
    public static let maxDiagnosticsMessageBytes = 160
    public static let maxHostEndpoints = 16
    public static let maxEndpointHostBytes = 253

    /// Valid non-empty host literal or DNS name (`1...maxEndpointHostBytes` UTF-8 bytes,
    /// free of ASCII whitespace and control characters).
    public static func isSafeEndpointHost(_ host: String) -> Bool {
        let u = Array(host.utf8)
        guard (1...maxEndpointHostBytes).contains(u.count) else { return false }
        return u.allSatisfy { c in c > 0x20 && c != 0x7F }
    }

    /// A bare, safe file name — the host writes it under its own directory.
    public static func isSafeLogName(_ name: String) -> Bool {
        let u = Array(name.utf8)
        guard (1...64).contains(u.count), u[0] != UInt8(ascii: ".") else { return false }
        return u.allSatisfy { c in
            (c >= 0x30 && c <= 0x39) || (c >= 0x41 && c <= 0x5A) || (c >= 0x61 && c <= 0x7A)
                || c == UInt8(ascii: ".") || c == UInt8(ascii: "_") || c == UInt8(ascii: "-")
        }
    }

    public var tlvType: UInt8 {
        switch self {
        case .hello: 0x01
        case .helloOK: 0x02
        case .ack: 0x03
        case .ping: 0x04
        case .pong: 0x05
        case .scroll: 0x06
        case .scrollAck: 0x07
        case .pauseHint: 0x08
        case .keyframeAck: 0x09
        case .deltaNack: 0x0A
        case .cursorPos: 0x0B
        case .cursorImage: 0x0C
        case .resize: 0x0D
        case .input: 0x0E
        case .clipboard: 0x0F
        case .quality: 0x10
        case .windowList: 0x11
        case .windowSelect: 0x12
        case .windowControl: 0x13
        case .viewerLog: 0x14
        case .textInput: 0x15
        case .agentState: 0x16
        case .uiTreeRequest: 0x17
        case .uiTree: 0x18
        case .agentScope: 0x19
        case .viewerInfo: 0x1A
        case .syncRequest: 0x1B
        case .received: 0x1C
        case .hostNotice: 0x1D
        case .viewerBye: 0x1E
        case .hostDisplay: 0x1F
        case .audioConfig: 0x20
        case .audioFeedback: 0x21
        case .diagnosticsCollect: 0x22
        case .diagnosticsBundle: 0x23
        case .diagnosticsResult: 0x24
        case .hostEndpoints: 0x25
        case .displayList: 0x60
        case .displaySelect: 0x61
        case .displaySelected: 0x62
        case .textFocus: 0x64
        case .displaySnapshotRequest: 0x65
        case .displaySnapshot: 0x66
        case .unlockType: 0x67
        case .unlockState: 0x68
        }
    }

    /// Full TLV encoding (type + varint length + body). Total: encodes any
    /// message, including one whose body exceeds `maxBodyLength` — which the
    /// receiver treats as a malformed stream and tears the session down.
    /// Senders use `encodedForSend()`.
    public func encoded() -> [UInt8] {
        Self.frame(type: tlvType, body: encodedBody())
    }

    /// The TLV encoding, or nil when the body exceeds `maxBodyLength` (the
    /// receiver's bound). Every engine send path goes through this: an
    /// oversize message is dropped or handled at the sender instead of
    /// killing the stream at the receiver.
    public func encodedForSend() -> [UInt8]? {
        let body = encodedBody()
        guard body.count <= Int(Self.maxBodyLength) else { return nil }
        return Self.frame(type: tlvType, body: body)
    }

    private static func frame(type: UInt8, body: [UInt8]) -> [UInt8] {
        var out = ByteWriter(reserving: body.count + 5)
        out.writeU8(type)
        out.writeVarint(UInt32(body.count))
        out.writeBytes(body)
        return out.bytes
    }

    private func encodedBody() -> [UInt8] {
        var body = ByteWriter(reserving: 32)
        switch self {
        case let .hello(ver, width, height, tileSize, pixfmt, caps):
            body.writeU8(ver)
            body.writeU16(width)
            body.writeU16(height)
            body.writeU8(tileSize)
            body.writeU8(pixfmt)
            body.writeU32(caps)
        case let .helloOK(ver, caps, geoMode, geoWidth, geoHeight, geoScale):
            body.writeU8(ver)
            body.writeU32(caps)
            body.writeU8(geoMode)
            body.writeU16(geoWidth)
            body.writeU16(geoHeight)
            body.writeU8(geoScale)
        case let .ack(frameSeq, dgramCnt, bitmap):
            precondition(dgramCnt >= 1 && bitmap.count == (Int(dgramCnt) + 7) / 8,
                         "ACK bitmap must be ceil(dgramCnt/8) bytes")
            body.writeU32(frameSeq)
            body.writeU16(dgramCnt)
            body.writeBytes(bitmap)
        case let .ping(nonce, tUS):
            body.writeU64(nonce)
            body.writeU64(tUS)
        case let .pong(nonce, tUS, recvTUS):
            body.writeU64(nonce)
            body.writeU64(tUS)
            body.writeU64(recvTUS)
        case let .scroll(frameSeq, x, y, width, height, dx, dy):
            body.writeU32(frameSeq)
            body.writeU16(x)
            body.writeU16(y)
            body.writeU16(width)
            body.writeU16(height)
            body.writeU16(UInt16(bitPattern: dx))
            body.writeU16(UInt16(bitPattern: dy))
        case let .scrollAck(frameSeq, skipped, digest):
            precondition(skipped.count <= 65_535)
            body.writeU32(frameSeq)
            body.writeU16(UInt16(skipped.count))
            for idx in skipped {
                body.writeU16(idx)
            }
            body.writeU64(digest)
        case let .pauseHint(paused):
            body.writeU8(paused ? 1 : 0)
        case let .keyframeAck(seq):
            body.writeU32(seq)
        case let .deltaNack(frameSeq, tiles):
            precondition(tiles.count <= 65_535)
            body.writeU32(frameSeq)
            body.writeU16(UInt16(tiles.count))
            for idx in tiles {
                body.writeU16(idx)
            }
        case let .cursorPos(x, y, visible):
            body.writeU16(x)
            body.writeU16(y)
            body.writeU8(visible ? 1 : 0)
        case let .cursorImage(width, height, hotspotX, hotspotY, scale, bgra):
            precondition(bgra.count == Int(width) * Int(height) * 4)
            body.writeU16(width)
            body.writeU16(height)
            body.writeU16(hotspotX)
            body.writeU16(hotspotY)
            body.writeU8(scale)
            body.writeBytes(bgra)
        case let .resize(mode, width, height, scale):
            body.writeU8(mode)
            body.writeU16(width)
            body.writeU16(height)
            body.writeU8(scale)
        case let .input(kind, x, y, a, b):
            body.writeU8(kind)
            body.writeU16(x)
            body.writeU16(y)
            body.writeU32(UInt32(bitPattern: a))
            body.writeU32(UInt32(bitPattern: b))
        case let .clipboard(format, data):
            body.writeU8(format)
            body.writeBytes(data)
        case let .quality(presentedScalePct, floor, preferSharpness):
            body.writeU8(presentedScalePct)
            body.writeU8(floor)
            body.writeU8(preferSharpness)
        case let .windowList(windows):
            precondition(windows.count <= 65_535)
            body.writeU16(UInt16(windows.count))
            for wnd in windows {
                let app = Array(wnd.appName.utf8)
                let ttl = Array(wnd.title.utf8)
                body.writeU32(wnd.windowID)
                body.writeVarint(UInt32(app.count))
                body.writeBytes(app)
                body.writeVarint(UInt32(ttl.count))
                body.writeBytes(ttl)
                body.writeU8(wnd.thumbFormat)
                body.writeU16(wnd.thumbWidth)
                body.writeU16(wnd.thumbHeight)
                body.writeVarint(UInt32(wnd.thumb.count))
                body.writeBytes(wnd.thumb)
            }
        case let .windowSelect(windowID):
            body.writeU32(windowID)
        case let .windowControl(action, width, height):
            body.writeU8(action)
            body.writeU16(width)
            body.writeU16(height)
        case let .viewerLog(name, offset, total, data):
            let n = Array(name.utf8)
            precondition(n.count <= 255)
            body.writeU8(UInt8(n.count))
            body.writeBytes(n)
            body.writeU32(offset)
            body.writeU32(total)
            body.writeBytes(data)
        case let .textInput(text):
            body.writeBytes(Array(text.utf8))
        case let .agentState(active, label):
            let l = Array(label.utf8)
            precondition(l.count <= Self.maxAgentLabelBytes)
            body.writeU8(active ? 1 : 0)
            body.writeU8(UInt8(l.count))
            body.writeBytes(l)
        case let .uiTreeRequest(requestID, windowID, maxNodes):
            body.writeU32(requestID)
            body.writeU32(windowID)
            body.writeU16(maxNodes)
        case let .uiTree(requestID, status, json):
            body.writeU32(requestID)
            body.writeU8(status)
            body.writeBytes(json)
        case let .agentScope(control, reason):
            let r = Array(reason.utf8)
            precondition(r.count <= Self.maxAgentReasonBytes)
            body.writeU8(control ? 1 : 0)
            body.writeU8(UInt8(r.count))
            body.writeBytes(r)
        case let .viewerInfo(name):
            body.writeBytes(Array(name.utf8))
        case let .syncRequest(region, generation):
            body.writeU8(region)
            body.writeU32(generation)
        case let .received(bytes, tUS):
            body.writeU64(bytes)
            body.writeU64(tUS)
        case let .hostNotice(code):
            body.writeU8(code)
        case let .viewerBye(reason):
            body.writeU8(reason)
        case let .hostDisplay(width, height):
            body.writeU16(width)
            body.writeU16(height)
        case let .audioConfig(bitrateBPS, frameDuration, fecMode):
            body.writeU32(bitrateBPS)
            body.writeU8(frameDuration)
            body.writeU8(fecMode)
            body.writeU16(0)
        case let .audioFeedback(generation, lossPermille, unrecoveredPermille, jitterUS, playoutDelayUS):
            body.writeU16(generation)
            body.writeU16(lossPermille)
            body.writeU16(unrecoveredPermille)
            body.writeU32(jitterUS)
            body.writeU32(playoutDelayUS)
        case let .diagnosticsCollect(requestID):
            precondition(requestID >= 1)
            body.writeU32(requestID)
        case let .diagnosticsBundle(requestID, files):
            precondition(files.count <= Self.maxDiagnosticsBundleFiles)
            body.writeU32(requestID)
            body.writeU8(UInt8(files.count))
            for name in files {
                let n = Array(name.utf8)
                precondition(Self.isSafeLogName(name) && n.count <= 255)
                body.writeU8(UInt8(n.count))
                body.writeBytes(n)
            }
        case let .diagnosticsResult(requestID, status, message):
            let m = Array(message.utf8)
            precondition(m.count <= Self.maxDiagnosticsMessageBytes)
            body.writeU32(requestID)
            body.writeU8(status)
            body.writeU8(UInt8(m.count))
            body.writeBytes(m)
        case let .hostEndpoints(endpoints):
            precondition(endpoints.count <= Self.maxHostEndpoints)
            body.writeU8(UInt8(endpoints.count))
            for ep in endpoints {
                let h = Array(ep.host.utf8)
                precondition(ep.port > 0 && Self.isSafeEndpointHost(ep.host) && h.count <= Self.maxEndpointHostBytes)
                body.writeU8(ep.kind)
                body.writeU16(ep.port)
                body.writeU8(UInt8(h.count))
                body.writeBytes(h)
            }
        case let .displayList(displays):
            precondition(displays.count <= 255)
            body.writeU8(UInt8(displays.count))
            for d in displays {
                let n = Array(d.name.utf8)
                body.writeU32(d.displayID)
                body.writeVarint(UInt32(n.count))
                body.writeBytes(n)
                body.writeU32(UInt32(bitPattern: d.x))
                body.writeU32(UInt32(bitPattern: d.y))
                body.writeU16(d.width)
                body.writeU16(d.height)
                body.writeU16(d.pixelsPerPoint100)
                body.writeU16(d.rotation)
                body.writeU8((d.isMain ? 1 : 0) | (d.isShown ? 2 : 0))
                body.writeU8(d.thumbFormat)
                body.writeU16(d.thumbWidth)
                body.writeU16(d.thumbHeight)
                body.writeVarint(UInt32(d.thumb.count))
                body.writeBytes(d.thumb)
            }
        case let .displaySelect(displayID, placePointer, pointerX, pointerY):
            body.writeU32(displayID)
            body.writeU8(placePointer ? 1 : 0)
            body.writeU32(UInt32(bitPattern: pointerX))
            body.writeU32(UInt32(bitPattern: pointerY))
        case let .displaySelected(r):
            body.writeU32(r.requestedID)
            body.writeU8(r.status.rawValue)
            body.writeU32(r.displayID)
            body.writeU32(UInt32(bitPattern: r.x))
            body.writeU32(UInt32(bitPattern: r.y))
            body.writeU16(r.width)
            body.writeU16(r.height)
            body.writeU16(r.pictureWidth)
            body.writeU16(r.pictureHeight)
            body.writeU8(r.pointerPlaced ? 1 : 0)
            body.writeU32(UInt32(bitPattern: r.pointerX))
            body.writeU32(UInt32(bitPattern: r.pointerY))
        case let .displaySnapshotRequest(maxSide):
            body.writeU16(maxSide)
        case let .displaySnapshot(s):
            body.writeU32(s.displayID)
            body.writeU8(s.format)
            body.writeU16(s.width)
            body.writeU16(s.height)
            body.writeVarint(UInt32(s.bytes.count))
            body.writeBytes(s.bytes)
        case let .textFocus(f):
            body.writeU8(f.hasText ? 1 : 0)
            body.writeU32(UInt32(bitPattern: f.fieldX)); body.writeU32(UInt32(bitPattern: f.fieldY))
            body.writeU16(f.fieldW); body.writeU16(f.fieldH)
            body.writeU32(UInt32(bitPattern: f.caretX)); body.writeU32(UInt32(bitPattern: f.caretY))
            body.writeU16(f.caretW); body.writeU16(f.caretH)
        case let .unlockType(password):
            unsafe password.withUnsafeBytes { raw in
                body.writeVarint(UInt32(raw.count))
                unsafe body.writeBytes(raw)
            }
        case let .unlockState(state):
            body.writeU8(state)
        }
        return body.bytes
    }

    /// Body parse for a known TLV type. Bytes after the fields this build
    /// knows are ignored: a newer peer may append fields (§12). Returns nil
    /// for unknown types or any structural mismatch.
    public static func parseBody(type: UInt8, _ buf: UnsafeRawBufferPointer) -> ControlMessage? {
        var r = unsafe ByteReader(buf)
        switch type {
        case 0x01:
            guard let ver = r.readU8(), let width = r.readU16(), let height = r.readU16(),
                  let tileSize = r.readU8(), let pixfmt = r.readU8(), let caps = r.readU32() else { return nil }
            return .hello(ver: ver, width: width, height: height, tileSize: tileSize, pixfmt: pixfmt, caps: caps)
        case 0x02:
            guard let ver = r.readU8(), let caps = r.readU32(),
                  let geoMode = r.readU8(), geoMode <= GeometryMode.virtualDisplay,
                  let gw = r.readU16(), let gh = r.readU16(), let gs = r.readU8() else { return nil }
            return .helloOK(ver: ver, caps: caps,
                            geoMode: geoMode, geoWidth: gw, geoHeight: gh, geoScale: gs)
        case 0x03:
            var bitmap: [UInt8] = []
            guard let (seq, cnt) = unsafe ControlFrames.decodeAck(buf, bitmap: &bitmap) else { return nil }
            return .ack(frameSeq: seq, dgramCnt: cnt, bitmap: bitmap)
        case 0x04:
            guard let nonce = r.readU64(), let t = r.readU64() else { return nil }
            return .ping(nonce: nonce, tUS: t)
        case 0x05:
            guard let nonce = r.readU64(), let t = r.readU64(), let recv = r.readU64() else { return nil }
            return .pong(nonce: nonce, tUS: t, recvTUS: recv)
        case 0x06:
            guard let seq = r.readU32(), let x = r.readU16(), let y = r.readU16(),
                  let w = r.readU16(), let h = r.readU16(), w >= 1, h >= 1,
                  let dx = r.readU16(), let dy = r.readU16() else { return nil }
            return .scroll(frameSeq: seq, x: x, y: y, width: w, height: h,
                           dx: Int16(bitPattern: dx), dy: Int16(bitPattern: dy))
        case 0x07:
            var skipped: [UInt16] = []
            guard let (seq, digest) = unsafe ControlFrames.decodeScrollAck(buf, skipped: &skipped) else { return nil }
            return .scrollAck(frameSeq: seq, skipped: skipped, digest: digest)
        case 0x08:
            guard let paused = r.readU8(), paused <= 1 else { return nil }
            return .pauseHint(paused: paused == 1)
        case 0x09:
            guard let seq = r.readU32() else { return nil }
            return .keyframeAck(seq: seq)
        case 0x0A:
            var tiles: [UInt16] = []
            guard let seq = unsafe ControlFrames.decodeDeltaNack(buf, tiles: &tiles) else { return nil }
            return .deltaNack(frameSeq: seq, tiles: tiles)
        case 0x0B:
            guard let x = r.readU16(), let y = r.readU16(), let v = r.readU8(), v <= 1 else { return nil }
            return .cursorPos(x: x, y: y, visible: v == 1)
        case 0x0C:
            guard let w = r.readU16(), let h = r.readU16(),
                  let hx = r.readU16(), let hy = r.readU16(), let scale = r.readU8(),
                  w >= 1, h >= 1, Int(w) <= Self.maxCursorDimension, Int(h) <= Self.maxCursorDimension,
                  scale >= 1, Int(scale) <= Self.maxCursorScale,
                  let bgra = unsafe r.readBytes(Int(w) * Int(h) * 4) else { return nil }
            return unsafe .cursorImage(width: w, height: h, hotspotX: hx, hotspotY: hy,
                                scale: scale, bgra: [UInt8](bgra))
        case 0x0D:
            // 1 Client Resolution, 2 Scale, 4 virtual display (sent only to a
            // host advertising WireCaps.virtualDisplay: the viewer's window
            // size changed).
            guard let mode = r.readU8(), mode == 1 || mode == 2 || mode == GeometryMode.virtualDisplay,
                  let w = r.readU16(), let h = r.readU16(), w >= 1, h >= 1,
                  let scale = r.readU8(), scale >= 1, scale <= 4 else { return nil }
            return .resize(mode: mode, width: w, height: h, scale: scale)
        case 0x0E:
            // Any non-zero kind parses; receivers ignore kinds they don't
            // know. A range check here would make a newly added kind (e.g.
            // 7, pixel scroll) a "malformed control stream" that kills the
            // session on first use — additive kinds must stay additive.
            guard let kind = r.readU8(), kind >= 1,
                  let x = r.readU16(), let y = r.readU16(),
                  let a = r.readU32(), let b = r.readU32() else { return nil }
            return .input(kind: kind, x: x, y: y,
                          a: Int32(bitPattern: a), b: Int32(bitPattern: b))
        case 0x0F:
            guard let format = r.readU8() else { return nil }
            let bytes = unsafe r.readBytes(r.remaining).map { unsafe [UInt8]($0) } ?? []
            return .clipboard(format: format, data: bytes)
        case 0x10:
            guard let scale = r.readU8(), let floor = r.readU8(), floor <= QualityFloor.maxKnown,
                  let pref = r.readU8(), pref <= 2 else { return nil }
            return .quality(presentedScalePct: scale, floor: floor, preferSharpness: pref)
        case 0x11:
            // Every window is ≥ 12 bytes (id 4, three empty varints 3, fmt 1,
            // thumb dims 4): bound the reservation by what the body can hold.
            guard let count = r.readU16(), Int(count) <= r.remaining / 12 else { return nil }
            var windows: [WireWindow] = []
            windows.reserveCapacity(Int(count))
            for _ in 0..<count {
                guard let windowID = r.readU32(),
                      let appLen = r.readVarint(), let app = unsafe r.readBytes(Int(appLen)),
                      let ttlLen = r.readVarint(), let ttl = unsafe r.readBytes(Int(ttlLen)),
                      let fmt = r.readU8(), fmt <= 2,
                      let tw = r.readU16(), let th = r.readU16(),
                      let thumbLen = r.readVarint(), let thumb = unsafe r.readBytes(Int(thumbLen))
                else { return nil }
                unsafe windows.append(WireWindow(
                    windowID: windowID,
                    appName: String(decoding: app, as: UTF8.self),
                    title: String(decoding: ttl, as: UTF8.self),
                    thumbFormat: fmt, thumbWidth: tw, thumbHeight: th, thumb: [UInt8](thumb)))
            }
            return .windowList(windows: windows)
        case 0x12:
            guard let windowID = r.readU32() else { return nil }
            return .windowSelect(windowID: windowID)
        case 0x13:
            guard let action = r.readU8(), action >= 1, action <= 3,
                  let w = r.readU16(), let h = r.readU16() else { return nil }
            return .windowControl(action: action, width: w, height: h)
        case 0x14:
            guard let nameLen = r.readU8(), let nameBytes = unsafe r.readBytes(Int(nameLen)),
                  let offset = r.readU32(), let total = r.readU32(),
                  total <= Self.maxViewerLogTotal,
                  r.remaining <= Self.maxViewerLogChunk,
                  UInt64(offset) + UInt64(r.remaining) <= UInt64(total),
                  let data = unsafe r.readBytes(r.remaining) else { return nil }
            let name = unsafe String(decoding: nameBytes, as: UTF8.self)
            guard Self.isSafeLogName(name) else { return nil }
            return unsafe .viewerLog(name: name, offset: offset, total: total, data: [UInt8](data))
        case 0x15:
            guard (1...Self.maxTextInputBytes).contains(r.remaining),
                  let bytes = unsafe r.readBytes(r.remaining),
                  let text = unsafe UTF8Text.string(bytes) else { return nil }
            return .textInput(text: text)
        case 0x16:
            guard let active = r.readU8(), active <= 1,
                  let len = r.readU8(), Int(len) <= Self.maxAgentLabelBytes,
                  let bytes = unsafe r.readBytes(Int(len)),
                  let label = unsafe UTF8Text.string(bytes) else { return nil }
            return .agentState(active: active == 1, label: label)
        case 0x17:
            guard let requestID = r.readU32(), let windowID = r.readU32(),
                  let maxNodes = r.readU16(), maxNodes >= 1 else { return nil }
            return .uiTreeRequest(requestID: requestID, windowID: windowID, maxNodes: maxNodes)
        case 0x18:
            guard let requestID = r.readU32(), let status = r.readU8(),
                  status <= UITreeStatus.maxKnown,
                  let json = unsafe r.readBytes(r.remaining) else { return nil }
            return unsafe .uiTree(requestID: requestID, status: status, json: [UInt8](json))
        case 0x19:
            guard let control = r.readU8(), control <= 1,
                  let len = r.readU8(), Int(len) <= Self.maxAgentReasonBytes,
                  let bytes = unsafe r.readBytes(Int(len)),
                  let reason = unsafe UTF8Text.string(bytes) else { return nil }
            return .agentScope(control: control == 1, reason: reason)
        case 0x1A:
            guard (1...Self.maxViewerNameBytes).contains(r.remaining),
                  let bytes = unsafe r.readBytes(r.remaining),
                  let name = unsafe UTF8Text.string(bytes) else { return nil }
            return .viewerInfo(name: name)
        case 0x1B:
            guard let region = r.readU8(), let generation = r.readU32() else { return nil }
            return .syncRequest(region: region, generation: generation)
        case 0x1C:
            guard let bytes = r.readU64(), let tUS = r.readU64() else { return nil }
            return .received(bytes: bytes, tUS: tUS)
        case 0x1D:
            guard let code = r.readU8() else { return nil }
            return .hostNotice(code: code)
        case 0x1E:
            guard let reason = r.readU8() else { return nil }
            return .viewerBye(reason: reason)
        case 0x1F:
            guard let w = r.readU16(), let h = r.readU16() else { return nil }
            return .hostDisplay(width: w, height: h)
        case 0x20:
            guard let bitrateBPS = r.readU32(), let frameDuration = r.readU8(),
                  let fecMode = r.readU8(), r.readU16() != nil else { return nil }
            return .audioConfig(bitrateBPS: bitrateBPS, frameDuration: frameDuration, fecMode: fecMode)
        case 0x21:
            guard let gen = r.readU16(),
                  let loss = r.readU16(), loss <= 1_000,
                  let unrec = r.readU16(), unrec <= 1_000,
                  let jitter = r.readU32(), let delay = r.readU32() else { return nil }
            return .audioFeedback(generation: gen, lossPermille: loss, unrecoveredPermille: unrec,
                                  jitterUS: jitter, playoutDelayUS: delay)
        case 0x22:
            guard let requestID = r.readU32(), requestID >= 1 else { return nil }
            return .diagnosticsCollect(requestID: requestID)
        case 0x23:
            guard let requestID = r.readU32(),
                  let count = r.readU8(),
                  Int(count) <= Self.maxDiagnosticsBundleFiles,
                  Int(count) <= r.remaining / 2 else { return nil }
            var files: [String] = []
            files.reserveCapacity(Int(count))
            for _ in 0..<count {
                guard let nameLen = r.readU8(),
                      let nameBytes = unsafe r.readBytes(Int(nameLen)),
                      let name = unsafe UTF8Text.string(nameBytes),
                      Self.isSafeLogName(name) else { return nil }
                files.append(name)
            }
            return .diagnosticsBundle(requestID: requestID, files: files)
        case 0x24:
            guard let requestID = r.readU32(),
                  let status = r.readU8(),
                  let msgLen = r.readU8(),
                  Int(msgLen) <= Self.maxDiagnosticsMessageBytes,
                  let msgBytes = unsafe r.readBytes(Int(msgLen)),
                  let message = unsafe UTF8Text.string(msgBytes) else { return nil }
            return .diagnosticsResult(requestID: requestID, status: status, message: message)
        case 0x25:
            // Every endpoint entry is >= 5 bytes (`kind u8 | port u16 | hostLen u8 | host >=1B`).
            guard let count = r.readU8(),
                  Int(count) <= Self.maxHostEndpoints,
                  Int(count) <= r.remaining / 5 else { return nil }
            var endpoints: [WireHostEndpoint] = []
            endpoints.reserveCapacity(Int(count))
            for _ in 0..<count {
                guard let kind = r.readU8(),
                      let port = r.readU16(), port > 0,
                      let hostLen = r.readU8(),
                      Int(hostLen) <= Self.maxEndpointHostBytes,
                      let hostBytes = unsafe r.readBytes(Int(hostLen)),
                      let host = unsafe UTF8Text.string(hostBytes),
                      Self.isSafeEndpointHost(host) else { return nil }
                endpoints.append(WireHostEndpoint(kind: kind, port: port, host: host))
            }
            return .hostEndpoints(endpoints: endpoints)
        case 0x60:
            // Every screen is ≥ 26 bytes: bound the reservation by the body.
            guard let count = r.readU8(), Int(count) <= r.remaining / 26 else { return nil }
            var displays: [WireDisplay] = []
            displays.reserveCapacity(Int(count))
            for _ in 0..<count {
                guard let id = r.readU32(),
                      let nameLen = r.readVarint(), let name = unsafe r.readBytes(Int(nameLen)),
                      let x = r.readU32(), let y = r.readU32(),
                      let w = r.readU16(), let h = r.readU16(),
                      let ppp = r.readU16(), let rot = r.readU16(),
                      let flags = r.readU8(), let fmt = r.readU8(), fmt <= 2,
                      let tw = r.readU16(), let th = r.readU16(),
                      let thumbLen = r.readVarint(), let thumb = unsafe r.readBytes(Int(thumbLen))
                else { return nil }
                unsafe displays.append(WireDisplay(
                    displayID: id, name: String(decoding: name, as: UTF8.self),
                    x: Int32(bitPattern: x), y: Int32(bitPattern: y), width: w, height: h,
                    pixelsPerPoint100: ppp, rotation: rot,
                    isMain: flags & 1 != 0, isShown: flags & 2 != 0,
                    thumbFormat: fmt, thumbWidth: tw, thumbHeight: th, thumb: [UInt8](thumb)))
            }
            return .displayList(displays: displays)
        case 0x61:
            guard let id = r.readU32(), let place = r.readU8(), place <= 1,
                  let x = r.readU32(), let y = r.readU32() else { return nil }
            return .displaySelect(displayID: id, placePointer: place == 1,
                                  pointerX: Int32(bitPattern: x), pointerY: Int32(bitPattern: y))
        case 0x62:
            guard let req = r.readU32(), let raw = r.readU8(), let status = WireDisplaySelection.Status(rawValue: raw),
                  status != .connectionLost, let id = r.readU32(),
                  let x = r.readU32(), let y = r.readU32(), let w = r.readU16(), let h = r.readU16(),
                  let pw = r.readU16(), let ph = r.readU16(), let placed = r.readU8(), placed <= 1,
                  let px = r.readU32(), let py = r.readU32() else { return nil }
            return .displaySelected(WireDisplaySelection(
                requestedID: req, status: status, displayID: id, x: Int32(bitPattern: x), y: Int32(bitPattern: y),
                width: w, height: h, pictureWidth: pw, pictureHeight: ph, pointerPlaced: placed == 1,
                pointerX: Int32(bitPattern: px), pointerY: Int32(bitPattern: py)))
        case 0x64:
            guard let flag = r.readU8(), flag <= 1,
                  let fx = r.readU32(), let fy = r.readU32(), let fw = r.readU16(), let fh = r.readU16(),
                  let cx = r.readU32(), let cy = r.readU32(), let cw = r.readU16(), let ch = r.readU16()
            else { return nil }
            return .textFocus(WireTextFocus(
                hasText: flag == 1, fieldX: Int32(bitPattern: fx), fieldY: Int32(bitPattern: fy),
                fieldW: fw, fieldH: fh, caretX: Int32(bitPattern: cx), caretY: Int32(bitPattern: cy),
                caretW: cw, caretH: ch))
        case 0x65:
            guard let side = r.readU16() else { return nil }
            return .displaySnapshotRequest(maxSide: side)
        case 0x66:
            guard let id = r.readU32(), let fmt = r.readU8(), let w = r.readU16(), let h = r.readU16(),
                  let len = r.readVarint(), Int(len) <= r.remaining, let bytes = unsafe r.readBytes(Int(len))
            else { return nil }
            return unsafe .displaySnapshot(WireDisplaySnapshot(
                displayID: id, format: fmt, width: w, height: h, bytes: [UInt8](bytes)))
        case 0x67:
            guard let len = r.readVarint(), len > 0, Int(len) <= UnlockState.maxPasswordBytes,
                  Int(len) <= r.remaining, let bytes = unsafe r.readBytes(Int(len))
            else { return nil }
            return unsafe .unlockType(password: SecretBytes(copying: bytes))
        case 0x68:
            guard let state = r.readU8() else { return nil }
            return .unlockState(state: state)
        default:
            return nil
        }
    }

    /// Known TLV types. Everything beyond is skipped by the deframer
    /// using its declared length.
    public static func isKnownType(_ t: UInt8) -> Bool {
        (0x01...0x25).contains(t) || (0x60...0x62).contains(t) || (0x64...0x68).contains(t)
    }

    public static func isSensitiveType(_ t: UInt8) -> Bool {
        t == 0x67
    }
}

extension ControlMessage: TLVMessage {
    /// Upper bound on a single TLV body. The largest legitimate body is an
    /// ACK bitmap for 65 535 datagrams (≈ 8 KB); 1 MB leaves headroom without
    /// permitting unbounded buffering (INV-6).
    public static let maxBodyLength: UInt32 = 1 << 20
    /// CLIPBOARD body = 1 format byte + data, so the data gets one byte
    /// less: an exactly-1 MiB clipboard would be one byte over the bound
    /// and tear the session down.
    public static let maxClipboardBytes = Int(maxBodyLength) - 1
    /// CURSOR_IMAGE (0x0C) bounds (§3.5): width/height 1–512 px, scale 1–4,
    /// and 9-byte header + BGRA payload within `maxBodyLength` (a 512×512
    /// bitmap is 1 MiB + 9 B and would exceed `maxBodyLength`).
    public static let maxCursorDimension = 512
    public static let maxCursorScale = 4
    public static let cursorImageHeaderBytes = 9
    public static let maxCursorImageBytes = Int(maxBodyLength) - cursorImageHeaderBytes
}

/// Incremental TLV deframer for the reliable control stream (shared framing
/// core in `TLVDeframer`; the video stream uses `VideoDeframer`).
public typealias ControlDeframer = TLVDeframer<ControlMessage>

extension String {
    /// The longest prefix whose UTF-8 encoding fits in `maxBytes`, cut at a
    /// character boundary.
    public func utf8Prefix(_ maxBytes: Int) -> Substring {
        guard utf8.count > maxBytes else { return self[...] }
        var end = startIndex, used = 0
        for i in indices {
            let n = self[i].utf8.count
            guard used + n <= maxBytes else { break }
            used += n
            end = index(after: i)
        }
        return self[..<end]
    }

    /// Consecutive pieces, each at most `maxBytes` of UTF-8, cut at character
    /// boundaries. A single character larger than `maxBytes` is dropped
    /// (no grapheme cluster comes close to TEXT_INPUT's 4 KB bound).
    public func utf8Chunks(maxBytes: Int) -> [String] {
        var out: [String] = [], current = "", used = 0
        for ch in self {
            let n = ch.utf8.count
            guard n <= maxBytes else { continue }
            if used + n > maxBytes {
                out.append(current)
                current = ""
                used = 0
            }
            current.append(ch)
            used += n
        }
        if !current.isEmpty { out.append(current) }
        return out
    }
}
