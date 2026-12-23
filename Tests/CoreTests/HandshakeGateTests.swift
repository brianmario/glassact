import Foundation
import Testing
import GlassActCore
import GlassActTestSupport
import GlassActWire

/// Input and the changes like it wait for the handshake (§13): the Host app
/// loads a session's policy (View Only, agent access) as it comes up, so
/// anything acted on before then would run under no policy at all. A viewer
/// sends none of these before its HELLO_OK; a modified one that does is
/// ignored until the handshake completes.
@Suite struct HandshakeGateTests {
    /// Every callback the gate covers, counted.
    private final class Calls {
        var inputs: [Int] = []
        var clipboard = 0, text = 0, windowSelect = 0, windowControl: [UInt8] = [], uiTree = 0, agentState = 0, resize = 0
        var viewerLog = 0, viewerInfo = 0, unlock = 0
    }

    private func wire(_ host: HostEngine) -> Calls {
        let calls = Calls()
        host.onInput = { kind, _, _, _, _ in calls.inputs.append(kind) }
        host.onClipboard = { _, _ in calls.clipboard += 1 }
        host.onTextInput = { _ in calls.text += 1 }
        host.onWindowSelect = { _ in calls.windowSelect += 1 }
        host.onWindowControl = { action, _, _ in calls.windowControl.append(action) }
        host.onUITreeRequest = { _, _, _ in calls.uiTree += 1 }
        host.onAgentState = { _, _ in calls.agentState += 1 }
        host.onResizeRequested = { _, _, _, _ in calls.resize += 1 }
        host.onViewerLog = { _, _, _, _ in calls.viewerLog += 1 }
        host.onViewerInfo = { _ in calls.viewerInfo += 1 }
        host.onUnlockType = { _ in calls.unlock += 1 }
        return calls
    }

    private func sendAll(_ host: HostEngine, nowUS: UInt64) {
        let messages: [ControlMessage] = [
            .input(kind: 2, x: 10, y: 10, a: 1, b: 0), // mouse down
            .input(kind: 3, x: 10, y: 10, a: 1, b: 0), // mouse up
            .input(kind: 5, x: 55, y: 0, a: 0, b: 0),  // key down (⌘)
            .input(kind: 6, x: 55, y: 0, a: 0, b: 0),  // key up
            .clipboard(format: 1, data: Array("secret".utf8)),
            .textInput(text: "hello"),
            .windowSelect(windowID: 7),
            .windowControl(action: 1, width: 0, height: 0),
            .windowControl(action: WindowAction.endSession, width: 0, height: 0),
            .uiTreeRequest(requestID: 1, windowID: 0, maxNodes: 100),
            .agentState(active: true, label: "x"),
            .resize(mode: GeometryMode.virtualDisplay, width: 800, height: 600, scale: 2),
            .viewerLog(name: "viewer.log", offset: 0, total: 3, data: [65, 66, 67]),
            .viewerInfo(name: "MacBook"),
            .unlockType(password: SecretBytes(copying: Array("pw".utf8))),
        ]
        for message in messages { host.handleControl(Data(message.encoded()), nowUS: nowUS) }
    }

    @Test func nothingActsBeforeHelloOK() {
        let host = HostEngine(width: 128, height: 128, transport: CaptureTransport())
        host.unlockAvailable = true
        let calls = wire(host)
        host.start(nowUS: 0)
        sendAll(host, nowUS: 500)
        #expect(calls.inputs == [3, 6], "only releases pass before the handshake")
        #expect(calls.windowControl.isEmpty, "endSession expands single-window capture and must wait for handshake")
        #expect(calls.clipboard == 0 && calls.text == 0 && calls.windowSelect == 0)
        #expect(calls.uiTree == 0 && calls.agentState == 0 && calls.resize == 0)
        #expect(calls.viewerLog == 0 && calls.unlock == 0)
        #expect(calls.viewerInfo == 1, "VIEWER_INFO arrives right after a geometry HELLO_OK on normal first connections")
        #expect(!host.sessionOpen)

        let helloOK = ControlMessage.helloOK(ver: WireVersion.current, caps: 0, geoMode: 0,
                                             geoWidth: 0, geoHeight: 0, geoScale: 0)
        host.handleControl(Data(helloOK.encoded()), nowUS: 1_000)
        #expect(host.sessionOpen)
        sendAll(host, nowUS: 2_000)
        #expect(calls.inputs == [3, 6, 2, 3, 5, 6])
        #expect(calls.windowControl == [1, WindowAction.endSession])
        #expect(calls.clipboard == 1 && calls.text == 1 && calls.windowSelect == 1)
        #expect(calls.uiTree == 1 && calls.agentState == 1 && calls.resize == 1)
        #expect(calls.viewerLog == 1 && calls.viewerInfo == 2 && calls.unlock == 1)

        // Spurious HELLO_OK while already running must be ignored (no failure, no resize).
        let bogusVer = ControlMessage.helloOK(ver: 0x7F, caps: 0, geoMode: 0,
                                              geoWidth: 0, geoHeight: 0, geoScale: 0)
        let bogusGeo = ControlMessage.helloOK(ver: WireVersion.current, caps: 0,
                                              geoMode: GeometryMode.virtualDisplay,
                                              geoWidth: 800, geoHeight: 600, geoScale: 2)
        host.handleControl(Data(bogusVer.encoded()), nowUS: 3_000)
        host.handleControl(Data(bogusGeo.encoded()), nowUS: 3_100)
        #expect(host.state == .running)
        #expect(calls.resize == 1)
    }

    /// A geometry request in HELLO_OK holds the engine out of `.running`
    /// until the re-offered HELLO: still closed.
    @Test func aGeometryHandshakeStaysClosed() {
        let host = HostEngine(width: 128, height: 128, transport: CaptureTransport())
        let calls = wire(host)
        host.start(nowUS: 0)
        let helloOK = ControlMessage.helloOK(ver: WireVersion.current, caps: 0, geoMode: GeometryMode.native,
                                             geoWidth: 0, geoHeight: 0, geoScale: 0)
        host.handleControl(Data(helloOK.encoded()), nowUS: 1_000)
        #expect(calls.resize == 1, "the handshake's own geometry request is answered")
        sendAll(host, nowUS: 2_000)
        #expect(calls.inputs == [3, 6] && calls.clipboard == 0 && calls.resize == 1 && calls.viewerLog == 0)
        #expect(calls.viewerInfo == 1, "device name sent immediately after geometry HELLO_OK must not be dropped")
    }

    /// An in-session rebuild (§4.10) carries the open session over, so input
    /// keeps flowing while the viewer answers the re-offered HELLO.
    @Test func anInSessionRebuildStaysOpen() {
        let (old, _) = makeRunningHost(width: 128, height: 128)
        let rebuilt = HostEngine(width: 256, height: 128, transport: CaptureTransport())
        rebuilt.sessionOpen = old.sessionOpen
        let calls = wire(rebuilt)
        rebuilt.start(nowUS: 0)
        sendAll(rebuilt, nowUS: 500)
        #expect(calls.inputs == [2, 3, 5, 6] && calls.clipboard == 1)
    }

    /// Lazy handshake geometry resolution: when the Viewer learns the host's key during TLS
    /// and resolves a remembered `Scale Down` size on the initial `HELLO`, `HELLO_OK` requests
    /// that size immediately (holding all host pixel data until `reofferHelloFinal`).
    @Test func lazyRequestedGeometryResolverAppliesInInitialHelloOKOnly() {
        let hostOut = CaptureTransport()
        let viewerOut = CaptureTransport()
        let host = HostEngine(width: 256, height: 192, transport: hostOut)
        let viewer = ViewerEngine(transport: viewerOut)

        var resolverCalls = 0
        viewer.resolveRequestedGeometry = {
            resolverCalls += 1
            return (mode: GeometryMode.scale, widthPoints: 128, heightPoints: 96, scale: 1)
        }
        var resizeReq: (mode: Int, w: Int, h: Int, s: Int)?
        host.onResizeRequested = { mode, w, h, s in resizeReq = (mode, w, h, s) }

        host.start(nowUS: 0)
        #expect(hostOut.sentControl.count == 1)
        viewer.handleControl(hostOut.sentControl[0], nowUS: 100)
        #expect(resolverCalls == 1)
        #expect(viewer.state == .awaitingHello, "viewer stays unconfigured while waiting for geometryFinal HELLO")
        #expect(viewerOut.sentControl.count == 1)

        // Host receives HELLO_OK carrying the resolved Scale Down size and holds pixel frames.
        host.handleControl(viewerOut.sentControl[0], nowUS: 200)
        #expect(resizeReq?.mode == Int(GeometryMode.scale))
        #expect(resizeReq?.w == 128 && resizeReq?.h == 96 && resizeReq?.s == 1)
        #expect(host.state != .running, "host holds pixels until geometryFinal HELLO completes")

        // Host re-offers geometryFinal HELLO; resolver must NOT fire again, and session enters `.running`.
        let resizedHostOut = CaptureTransport()
        let resizedHost = HostEngine(width: 128, height: 96, transport: resizedHostOut)
        resizedHost.extraHelloCaps |= WireCaps.geometryFinal
        resizedHost.start(nowUS: 300)
        viewer.handleControl(resizedHostOut.sentControl[0], nowUS: 400)
        #expect(resolverCalls == 1, "geometryFinal HELLO accepts the finalized geometry without re-resolving")
        #expect(viewer.state == .running)
        #expect(viewer.grid?.width == 128 && viewer.grid?.height == 96)
    }

    @Test func agentStateSentDuringColorUpgradeRebuildFiresOnceSessionOpens() {
        let hostOut = CaptureTransport()
        let host = HostEngine(width: 128, height: 128, transport: hostOut, colorMode: .sRGB8)
        host.offeredColorCaps = WireCaps.colorP3
        var colorReq: ColorMode?
        host.onColorModeRequested = { colorReq = $0 }
        let calls = wire(host)
        host.start(nowUS: 0)

        // Viewer enters `.running` on the initial sRGB HELLO (geoMode == none) and immediately
        // sends HELLO_OK(colorP3) followed by AGENT_STATE before the Host finishes restarting
        // ScreenCaptureKit in Display P3.
        let p3HelloOK = ControlMessage.helloOK(
            ver: WireVersion.current, caps: WireCaps.colorP3,
            geoMode: GeometryMode.none, geoWidth: 0, geoHeight: 0, geoScale: 0
        )
        host.handleControl(Data(p3HelloOK.encoded()), nowUS: 100)
        #expect(colorReq == .p3_8)
        #expect(!host.sessionOpen)

        host.handleControl(Data(ControlMessage.agentState(active: true, label: "claude").encoded()), nowUS: 110)
        #expect(calls.agentState == 0, "must remain held while !sessionOpen")

        let rebuilt = HostEngine(width: 128, height: 128, transport: CaptureTransport(), colorMode: .p3_8)
        rebuilt.offeredColorCaps = WireCaps.colorP3
        var agentStates: [(Bool, String)] = []
        rebuilt.onAgentState = { active, label in agentStates.append((active, label)) }
        rebuilt.continueSession(from: host)
        rebuilt.start(nowUS: 200)
        rebuilt.handleControl(Data(p3HelloOK.encoded()), nowUS: 300)
        #expect(rebuilt.sessionOpen)
        #expect(agentStates.count == 1 && agentStates[0].0 == true && agentStates[0].1 == "claude")
    }
}
