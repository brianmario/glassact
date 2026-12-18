import Foundation
import GlassActAV1
import GlassActCore
@testable import GlassActHybridVideo
import Testing

/// The hybrid's rate controller against synthetic encoders: a picture's true cost is
/// header + coded 64×64s × exp(a − slope × (qindex − 80)) at the frame's own qindex (a fast
/// picture costs what a normal one does at the base, as the encoder's offset was chosen).
struct HybridRateControllerTests {
    struct Encoder {
        var a = log(500.0), slope = 0.010, header = 440.0, keyFactor = 2.0, fastDelta = 7
        func bits(key: Bool, fast: Bool, coded: Int, finalQindex: Int) -> Double {
            let q = fast ? finalQindex - fastDelta : finalQindex
            return header + Double(coded) * exp(a + (key ? log(keyFactor) : 0) - slope * Double(q - 80))
        }
    }

    struct Picture {
        var key = false
        var fast = false
        var coded: Int
        var timeUS: UInt64
    }

    /// Runs pictures through the controller with sizes arriving `lag` decisions late; returns each
    /// picture's base and final qindex and its bits.
    static func run(_ c: inout HybridRateController, _ e: Encoder, _ pictures: [Picture], lag: Int)
        -> [(qindex: Int, finalQindex: Int, bits: Double)] {
        var out: [(Int, Int, Double)] = []
        var waiting: [Double] = []
        for p in pictures {
            let q = c.decide(key: p.key, coded: p.coded, fast: p.fast, timeUS: p.timeUS)
            let final = p.key ? q + c.keyQindexDelta : p.fast ? q + c.fastQindexDelta : q
            let bits = e.bits(key: p.key, fast: p.fast, coded: p.coded, finalQindex: final)
            out.append((q, final, bits))
            waiting.append(bits)
            while waiting.count > lag { c.wrote(bytes: Int(waiting.removeFirst() / 8)) }
        }
        while !waiting.isEmpty { c.wrote(bytes: Int(waiting.removeFirst() / 8)) }
        return out
    }

    static func stream(_ n: Int, coded: Int, everyUS: UInt64 = 16_667, from t0: UInt64 = 1_000_000, key: Bool = true) -> [Picture] {
        (0..<n).map { Picture(key: key && $0 == 0, coded: coded, timeUS: t0 + UInt64($0) * everyUS) }
    }

    static func rate(_ frames: ArraySlice<(qindex: Int, finalQindex: Int, bits: Double)>, everyUS: UInt64) -> Double {
        frames.map(\.bits).reduce(0, +) / (Double(frames.count) * Double(everyUS) / 1e6)
    }

    /// Steady content at a rate the qindex range can meet: the rate settles within 10 % of the aim
    /// whether sizes come back at once or one or two pictures late (bits in flight), and the
    /// qindex holds still.
    @Test(arguments: [0, 1, 2])
    func settlesOnTheAimWithSizesInFlight(lag: Int) {
        let e = Encoder(a: log(300))
        // 600 coded 64×64s a picture at 60 a second: qindex 80 costs ~10.8 Mbit/s
        for aim in [6_000_000, 12_000_000] {
            var c = HybridRateController(bitsPerSecond: aim)
            c.maxQindex = 255
            c.minQindex = 1
            let frames = Self.run(&c, e, Self.stream(300, coded: 600), lag: lag)
            let tail = frames.suffix(120)
            let achieved = Self.rate(tail, everyUS: 16_667)
            #expect(abs(achieved / Double(aim) - 1) < 0.10, "lag \(lag), aim \(aim): \(achieved)")
            let qs = Set(tail.map(\.qindex))
            #expect(qs.count <= 3, "lag \(lag): the qindex wanders: \(qs.sorted())")
            #expect(c.inFlight.isEmpty)
        }
    }

    /// The encoder's real cost 4× or ¼ of the model's seed: learned within a second (aims each
    /// would meet near qindex 125).
    @Test(arguments: [(log(2000.0), 30_000_000), (log(125.0), 2_000_000)])
    func learnsWhatTheContentCosts(a: Double, aim: Int) {
        let e = Encoder(a: a)
        var c = HybridRateController(bitsPerSecond: aim)
        c.maxQindex = 255
        c.minQindex = 1
        let frames = Self.run(&c, e, Self.stream(240, coded: 400), lag: 1)
        let achieved = Self.rate(frames.suffix(120), everyUS: 16_667)
        #expect(abs(achieved / Double(aim) - 1) < 0.12, "a \(a): \(achieved)")
    }

    /// The coded 64×64s are known before the qindex is: a switch from copies to an all-new picture
    /// is priced as one at once, not 100× over its share.
    @Test func pricesAnAllNewPictureBeforeItsAnalysis() {
        let e = Encoder(a: log(300))
        var c = HybridRateController(bitsPerSecond: 12_000_000)
        c.minQindex = 1
        c.maxQindex = 255
        var pictures = Self.stream(120, coded: 20)
        for i in 120..<180 { pictures.append(Picture(coded: 1200, timeUS: 1_000_000 + UInt64(i) * 16_667)) }
        let frames = Self.run(&c, e, pictures, lag: 2)
        let share = 12e6 / 60
        let first = frames[120]
        #expect(first.bits < 2 * share, "the first all-new picture: \(first.bits / share)× its share")
        #expect(first.finalQindex > frames[119].finalQindex + 30, "qindex \(frames[119].finalQindex) → \(first.finalQindex)")
        #expect(abs(Self.rate(frames.suffix(40), everyUS: 16_667) / 12e6 - 1) < 0.10)
    }

    /// Budget by time: pictures arriving every 50 ms (frames skipped upstream) each get 50 ms of
    /// the rate, not a frame's.
    @Test func budgetsByTimeNotByFrame() {
        let e = Encoder()
        var c = HybridRateController(bitsPerSecond: 6_000_000)
        c.minQindex = 1
        c.maxQindex = 255
        let frames = Self.run(&c, e, Self.stream(120, coded: 800, everyUS: 50_000), lag: 1)
        let achieved = Self.rate(frames.suffix(60), everyUS: 50_000)
        #expect(abs(achieved / 6e6 - 1) < 0.10, "\(achieved)")
    }

    /// Film in a 60 Hz capture: pictures 33 and 50 ms apart in turn. The rate holds and the qindex
    /// doesn't swing from one picture to the next with the interval.
    @Test func filmCadenceDoesNotSwingTheQindex() {
        let e = Encoder(a: log(300))
        var c = HybridRateController(bitsPerSecond: 20_000_000)
        c.minQindex = 1
        c.maxQindex = 255
        var t: UInt64 = 1_000_000
        let pictures = (0..<240).map { i -> Picture in
            t += i % 2 == 0 ? 33_333 : 50_000
            return Picture(coded: 3600, timeUS: t)
        }
        let frames = Self.run(&c, e, pictures, lag: 1)
        let tail = frames.suffix(100)
        let qs = tail.map(\.qindex)
        #expect(qs.max()! - qs.min()! <= 12, "qindex \(qs.min()!)…\(qs.max()!)")
        let achieved = tail.map(\.bits).reduce(0, +) / (Double(pictures.last!.timeUS - pictures[139].timeUS) / 1e6)
        #expect(abs(achieved / 20e6 - 1) < 0.10, "\(achieved)")
    }

    /// The ceiling bounds the final qindex, a fast picture's (+7) included; the floor holds.
    @Test func theCeilingBoundsTheFinalQindex() {
        let e = Encoder(a: log(5000))
        var c = HybridRateController(bitsPerSecond: 500_000)
        c.maxQindex = 168
        var pictures = Self.stream(60, coded: 3600)
        for i in pictures.indices where i % 2 == 1 { pictures[i].fast = true }
        for f in Self.run(&c, e, pictures, lag: 1) { #expect(f.finalQindex <= 168) }
        var d = HybridRateController(bitsPerSecond: 50_000_000)
        d.minQindex = 40
        for f in Self.run(&d, e, Self.stream(60, coded: 4, key: false), lag: 0) { #expect(f.finalQindex >= 40) }
    }

    /// A key frame at 2 Mbit/s spends at most its budget and isn't
    /// charged past its time's share: the send gate pays for its burst, and the inter frames after
    /// it are back at their steady qindex within a few pictures.
    @Test(arguments: [0, 2])
    func aKeyFrameDoesNotStarveThePicturesAfterIt(lag: Int) {
        let e = Encoder(a: log(300), keyFactor: 3)
        var c = HybridRateController(bitsPerSecond: 2_000_000)
        c.minQindex = 1
        c.maxQindex = 255
        var pictures = Self.stream(200, coded: 200, key: false)
        pictures[100].key = true
        pictures[100].coded = 3600
        let frames = Self.run(&c, e, pictures, lag: lag)
        let steady = frames[90].qindex
        #expect(frames[100].bits <= 2e6 * Double(c.keyBudgetUS) / 1e6 * 1.5, "the key frame: \(frames[100].bits) bits")
        let back = (101..<200).first { abs(frames[$0].qindex - steady) <= 4 } ?? 200
        #expect(back - 100 <= 3, "the inter frames took \(back - 100) pictures to come back to qindex \(steady)")
    }

    /// With a link cap, a key frame spends no more than `keyLinkUS` of the link, however large its
    /// budget at the aim: its burst mustn't fill a thin link's buffer.
    @Test func aKeyFrameFitsTheLink() {
        let e = Encoder(a: log(1000), keyFactor: 1)  // (as the key model's seed predicts)
        var c = HybridRateController(bitsPerSecond: 3_000_000)
        c.minQindex = 1
        c.maxQindex = 255
        let free = Self.run(&c, e, [Picture(key: true, coded: 3600, timeUS: 0)], lag: 0)[0]
        var d = HybridRateController(bitsPerSecond: 3_000_000)
        d.minQindex = 1
        d.maxQindex = 255
        d.linkBitsPerSecond = 2_000_000
        let linked = Self.run(&d, e, [Picture(key: true, coded: 3600, timeUS: 0)], lag: 0)[0]
        #expect(free.bits > 2e6 * Double(d.keyLinkUS) / 1e6 * 2, "the free key frame: \(free.bits) bits")
        #expect(linked.bits <= 2e6 * Double(d.keyLinkUS) / 1e6 * 1.1, "the key frame on the link: \(linked.bits) bits")
    }

    /// 4:4:4's models (`HybridRegionEncoder.chroma444`) price a coded 64×64 above 4:2:0's at every
    /// qindex, by the measured ratio, on the same slope; a 4:4:4 stream whose content costs what
    /// they seed settles on its aim, and its first all-new picture is priced near its share.
    @Test func the444ModelsPriceTheFullChroma() {
        for (m444, m420) in [(HybridRateController.defaultInter444, HybridRateController.defaultInter),
                             (HybridRateController.defaultKey444, HybridRateController.defaultKey)] {
            #expect(m444.slope == m420.slope && m444.overheadBits == m420.overheadBits)
            for q in [40, 80, 168] {
                let r = (m444.bits(coded: 1000, qindex: q) - m444.overheadBits) / (m420.bits(coded: 1000, qindex: q) - m420.overheadBits)
                #expect(r > 1.1 && r < 1.4, "qindex \(q): \(r)")
            }
        }
        let e = Encoder(a: HybridRateController.defaultInter444.logBitsPerSuperblock)
        var c = HybridRateController(bitsPerSecond: 12_000_000, inter: HybridRateController.defaultInter444,
                                     key: HybridRateController.defaultKey444)
        c.minQindex = 1
        c.maxQindex = 255
        var pictures = Self.stream(120, coded: 20)
        for i in 120..<180 { pictures.append(Picture(coded: 1200, timeUS: 1_000_000 + UInt64(i) * 16_667)) }
        let frames = Self.run(&c, e, pictures, lag: 2)
        #expect(frames[120].bits < 1.5 * 12e6 / 60, "the first all-new picture: \(frames[120].bits / (12e6 / 60))× its share")
        #expect(abs(Self.rate(frames.suffix(40), everyUS: 16_667) / 12e6 - 1) < 0.10)
    }

    /// A failed picture's charge comes back; a restart leaves nothing in flight.
    @Test func aFailureRefundsItsCharge() {
        var c = HybridRateController(bitsPerSecond: 6_000_000)
        _ = c.decide(key: true, coded: 3600, fast: false, timeUS: 0)
        _ = c.decide(key: false, coded: 100, fast: false, timeUS: 16_667)
        let before = c.debtBits
        let charged = c.inFlight[0].chargedBits
        c.failed()
        #expect(abs(c.debtBits - max(0, before - charged)) < 1e-6)
        c.restart()
        #expect(c.inFlight.isEmpty)
    }

    /// Key-frame complexity prior: under the 3 Mbit/s startup cap, a dense photo frame
    /// (complexity ~2.7) lands near the ceiling so it fits the link, while text (~1.1) stays
    /// much sharper and a smooth film (~0.3) hits the floor — and switching from text to photo
    /// after `wrote` doesn't carry stale text bits into the photo's qindex.
    @Test func keyComplexitySeparatesContentAndLearnsResidual() {
        var c = HybridRateController(bitsPerSecond: 1_200_000)
        c.linkBitsPerSecond = 3_000_000
        let qMovie = c.decide(key: true, coded: 3600, fast: false, timeUS: 0, complexity: 0.3) + c.keyQindexDelta
        c.failed()
        let qText = c.decide(key: true, coded: 3600, fast: false, timeUS: 16_667, complexity: 1.1) + c.keyQindexDelta
        c.failed()
        let qPhoto = c.decide(key: true, coded: 3600, fast: false, timeUS: 33_334, complexity: 2.7) + c.keyQindexDelta
        c.failed()
        #expect(qMovie == c.minQindex, "smooth film stays at floor: \(qMovie)")
        #expect(qText > qMovie && qText < 140, "text stays crisp under startup cap: \(qText)")
        #expect(qPhoto == c.maxQindex, "dense photo hits ceiling to fit thin link: \(qPhoto)")

        // Write a real text key frame, then immediately switch to a dense photo key frame:
        // the photo still gets priced by its own complexity (not the text's learned model).
        _ = c.decide(key: true, coded: 3600, fast: false, timeUS: 50_000, complexity: 1.0)
        c.wrote(bytes: 320_000)
        let qPhotoAfterText = c.decide(key: true, coded: 3600, fast: false, timeUS: 1_000_000, complexity: 2.7) + c.keyQindexDelta
        c.failed()
        #expect(qPhotoAfterText >= 155, "photo after text still priced high: \(qPhotoAfterText)")

        // Residual offset is bounded even on extreme outliers.
        for i in 0..<20 {
            _ = c.decide(key: true, coded: 3600, fast: false, timeUS: UInt64(2 + i) * 1_000_000, complexity: 1.0)
            c.wrote(bytes: 5_000_000)
        }
        #expect(c.keyComplexityOffset <= HybridRateController.keyComplexityOffsetBound + 1e-9)
        #expect(c.keyComplexityOffset >= -HybridRateController.keyComplexityOffsetBound - 1e-9)
    }

    /// 4:4:4 shifts the complexity prior up by `defaultKey444 / defaultKey`.
    @Test func keyComplexityRespects444Shift() {
        let c420 = HybridRateController(bitsPerSecond: 6_000_000)
        let c444 = HybridRateController(bitsPerSecond: 6_000_000, inter: HybridRateController.defaultInter444,
                                        key: HybridRateController.defaultKey444)
        let diff = c444.keyComplexityBaseLogBits(complexity: 1.5) - c420.keyComplexityBaseLogBits(complexity: 1.5)
        let expected = log(1220.0 / 1000.0)
        #expect(abs(diff - expected) < 1e-6)
    }

    /// `AV1HybridEncoder.Picture.keyComplexity`: flat and pure H/V stripes read 0,
    /// while 2D texture reads high; 4:4:4 chroma stays on the same spatial scale as 4:2:0.
    @Test func pictureKeyComplexityRanksFlatStripesAndTexture() {
        let (w, h) = (128, 128)
        let flatY = [UInt8](repeating: 120, count: w * h)
        let flatC = [UInt8](repeating: 128, count: (w / 2) * (h / 2))
        let flat = AV1HybridEncoder.Picture(y: flatY, u: flatC, v: flatC, width: w, height: h)
        #expect(flat.keyComplexity == 0)

        // Pure vertical stripes: dx is large, dy is 0 → min(|dx|, |dy|) == 0.
        var stripesY = [UInt8](repeating: 0, count: w * h)
        for r in 0..<h { for c in 0..<w { stripesY[r * w + c] = c % 4 < 2 ? 20 : 220 } }
        let stripes = AV1HybridEncoder.Picture(y: stripesY, u: flatC, v: flatC, width: w, height: h)
        #expect(stripes.keyComplexity == 0)

        // 2D checkerboard: both dx and dy are 100 everywhere.
        var checkerY = [UInt8](repeating: 0, count: w * h)
        for r in 0..<h { for c in 0..<w { checkerY[r * w + c] = (r + c) & 1 == 0 ? 80 : 180 } }
        let checker = AV1HybridEncoder.Picture(y: checkerY, u: flatC, v: flatC, width: w, height: h)
        #expect(abs(checker.keyComplexity - 100.0) < 1e-6)

        // Chroma detail adds 0.75 * (g_U + g_V).
        var checkerC = [UInt8](repeating: 128, count: (w / 2) * (h / 2))
        for r in 0..<(h / 2) { for c in 0..<(w / 2) { checkerC[r * (w / 2) + c] = (r + c) & 1 == 0 ? 118 : 138 } }
        let colorful = AV1HybridEncoder.Picture(y: flatY, u: checkerC, v: checkerC, width: w, height: h)
        #expect(abs(colorful.keyComplexity - 0.75 * (20.0 + 20.0)) < 1e-6)
    }

    /// Link-adaptive `targetPercent`: stays at 40 % on thin links (≤ 3.5 Mbit/s cap),
    /// ramps linearly to 70 % at ≥ 10 Mbit/s or uncapped, and yields to explicit overrides
    /// and `smoothMotion`.
    @Test func adaptiveTargetPercentFollowsLinkCap() {
        #expect(HybridRegionEncoder.adaptiveTargetPercent(forCap: 1_500_000) == 40)
        #expect(HybridRegionEncoder.adaptiveTargetPercent(forCap: 3_000_000) == 40)
        #expect(HybridRegionEncoder.adaptiveTargetPercent(forCap: 3_500_000) == 40)
        #expect(HybridRegionEncoder.adaptiveTargetPercent(forCap: 6_750_000) == 55)
        #expect(HybridRegionEncoder.adaptiveTargetPercent(forCap: 10_000_000) == 70)
        #expect(HybridRegionEncoder.adaptiveTargetPercent(forCap: 20_000_000) == 70)
        #expect(HybridRegionEncoder.adaptiveTargetPercent(forCap: nil) == 70)

        let encoder = HybridRegionEncoder(callbackQueue: DispatchQueue(label: "test.aim"))
        // Uncapped default (baseBitrate 20 Mbit/s → 70 % = 14 Mbit/s).
        #expect(encoder.aimedBitrate == 14_000_000)
        // Thin-link cap (3 Mbit/s → 40 % = 1.2 Mbit/s).
        encoder.setBitrateCap(3_000_000)
        #expect(encoder.aimedBitrate == 1_200_000)
        // Midpoint cap (6.75 Mbit/s → 55 %).
        encoder.setBitrateCap(6_750_000)
        #expect(encoder.aimedBitrate == 6_750_000 * 55 / 100)
        // Explicit override wins over adaptive ramp.
        encoder.targetPercent = 50
        #expect(encoder.aimedBitrate == 6_750_000 * 50 / 100)
        // Smooth motion takes precedence over both.
        encoder.setSmoothMotion(true)
        #expect(encoder.aimedBitrate == 6_750_000 * encoder.smoothTargetPercent / 100)
    }

    /// After a long capture gap or send-gate skip stretch (e.g. 350 ms), `debtBits` drains over the
    /// full gap, but `intervalUS` and `interLinkUS` cap the next single inter frame so it fits under
    /// `VideoRateController.queueLimitBytes` (~60 ms of `vlink`) instead of dropping to `minQindex`
    /// and emitting a super-frame that re-trips `vskips` into a 2–3 fps oscillation.
    @Test func interFrameBudgetCapsPostSkipAndLinkBurst() {
        let e = Encoder(a: log(1400)) // heavy full-screen 2944×1600 motion (~1150 SBs)
        var c = HybridRateController(bitsPerSecond: 7_455_000) // 70 % of 10.65 Mbit/s vcap
        c.linkBitsPerSecond = 10_650_000                       // 85 % of 12.53 Mbit/s vlink
        c.minQindex = 40
        c.maxQindex = 168

        // Warm up the inter model at 30 fps so it knows the scene's bits/SB.
        var t: UInt64 = 1_000_000
        var pictures: [Picture] = [Picture(key: true, coded: 1150, timeUS: t)]
        for _ in 0..<20 {
            t += 33_333
            pictures.append(Picture(coded: 1150, timeUS: t))
        }
        // Simulate 6 back-to-back 350 ms skip gaps (as during a 2–3 fps `vskips` spiral).
        for _ in 0..<6 {
            t += 350_000
            pictures.append(Picture(coded: 1150, timeUS: t))
        }
        let frames = Self.run(&c, e, pictures, lag: 0)
        let postSkip = frames.suffix(6)
        // VideoRateController.queueLimitBytes at 12.53 Mbit/s = 94 KB (752,000 bits).
        let queueLimitBits = 12_530_000.0 * 0.060
        for f in postSkip {
            #expect(f.qindex > c.minQindex, "must not drop to minQindex=40 after a 350 ms gap (got \(f.qindex))")
            #expect(f.bits <= queueLimitBits * 1.15,
                    "post-skip inter frame (\(Int(f.bits / 8)) B) must stay near/under 60 ms send-gate limit (\(Int(queueLimitBits / 8)) B)")
        }
    }

    /// Closed-loop simulation of `HybridRateController` feeding `VideoRateController` over a
    /// 12.53 Mbit/s link (`vcap = 10.65 Mbit/s`, `queueLimitBytes = 94 KB`) on heavy 2944×1600
    /// (`1,150` SBs) full-screen motion: with the interval/link cap, a transient backlog skip
    /// recovers cleanly at smooth fps instead of oscillating into 150 KB `qindex = 40` super-frames
    /// at 2–3 fps.
    @Test func closedLoopAvoidsPostSkipTwoFpsSpiral() {
        let e = Encoder(a: log(1400))
        let linkBytesPerSec = 12_530_000 / 8 // 1,566,250 B/s
        var gate = VideoRateController()
        // Seed the gate at 12.53 Mbit/s measured rate with empty backlog.
        var t: UInt64 = 1_000_000
        gate.observe(nowUS: t, backlogBytes: 10_000, networkQueueUS: 1_000)
        for _ in 0..<20 {
            t += 16_667
            gate.noteHanded(linkBytesPerSec / 60)
            gate.observe(nowUS: t, backlogBytes: 10_000, networkQueueUS: 1_000)
        }
        let vcap = gate.bitrateCap ?? 10_650_000
        var c = HybridRateController(bitsPerSecond: vcap * 70 / 100)
        c.linkBitsPerSecond = vcap
        c.minQindex = 40
        c.maxQindex = 168

        // Warm up model and send an initial key frame + a large backlog bump to trigger skips.
        var backlog = 0
        var delivered = 0
        var postSkipMinQ = 255
        var maxInterBytes = 0
        var lastTickUS = t

        for i in 0..<90 { // 3 s at 30 Hz
            t += 33_333
            let dt = t - lastTickUS
            lastTickUS = t
            backlog = max(0, backlog - Int(UInt64(linkBytesPerSec) * dt / 1_000_000))
            gate.observe(nowUS: t, backlogBytes: backlog, networkQueueUS: 1_000)
            if i == 15 {
                // Inject a 250 KB burst into the transport backlog to force a skip stretch.
                backlog += 250_000
                gate.noteHanded(250_000)
                continue
            }
            guard gate.allowsFrame(backlogBytes: backlog) else { continue }
            let isKey = i == 0
            let q = c.decide(key: isKey, coded: 1150, fast: !isKey, timeUS: t)
            let d = c.inFlight.last!
            let bytes = Int((e.bits(key: isKey, fast: d.fast, coded: 1150, finalQindex: d.finalQindex) / 8).rounded())
            c.wrote(bytes: bytes)
            backlog += bytes
            gate.noteHanded(bytes)
            if i > 15 {
                delivered += 1
                postSkipMinQ = min(postSkipMinQ, q)
                maxInterBytes = max(maxInterBytes, bytes)
            }
        }
        // Over the 2.5 s after the injected skip stretch (74 ticks), must sustain high frame rate
        // rather than locking at 2–3 fps (5–8 frames), never drop to minQindex=40, and keep inter
        // frames well below burstUS (~156 KB).
        #expect(delivered >= 40, "expected smooth post-skip delivery (got \(delivered) frames in 2.5 s)")
        #expect(postSkipMinQ > c.minQindex, "must not drop to minQindex=40 after skips (got \(postSkipMinQ))")
        #expect(maxInterBytes <= 120_000, "inter frame burst (\(maxInterBytes) B) must stay bounded")
    }

    /// Mid-session `refreshDue` (`RE-SHARPENED`) keyframes taper to `350 ms` of `vcap` (`875 ms`
    /// of `aim`) across all link rates — preventing a `425 KB` (`1.0–1.5 s`) stall on a `~4 Mbps`
    /// link — while initial cold-start keyframes (`refresh: false`) preserve their full `1.0 s`
    /// text budget up to `6.0 Mbit` and taper to `350 ms` of `vcap` on faster WAN links.
    @Test func refreshKeyFramesTaperOnFourMegabitLinkWhileColdStartKeepsTextFloor() {
        // ~4.0 Mbps link -> vcap = 3.40 Mbps, adaptive 40% aim = 1.36 Mbps.
        var cold = HybridRateController(bitsPerSecond: 1_360_000)
        cold.linkBitsPerSecond = 3_400_000
        var refresh = cold

        let qCold = cold.decide(key: true, coded: 1600, fast: false, timeUS: 0, complexity: 1.0, refresh: false)
        let qRefresh = refresh.decide(key: true, coded: 1600, fast: false, timeUS: 0, complexity: 1.0, refresh: true)
        #expect(qRefresh > qCold,
                "4 Mbps mid-session refresh keyframe must quantize more compactly than cold start (\(qRefresh) vs \(qCold))")
        #expect(refresh.inFlight[0].predictedBits <= 3_400_000 * 0.35 * 1.15,
                "refresh predicted bits (\(refresh.inFlight[0].predictedBits)) must stay near 350 ms of vcap")
        #expect(cold.inFlight[0].predictedBits > refresh.inFlight[0].predictedBits * 1.8,
                "cold-start 4 Mbps text keyframe retains full 1.0 s budget")

        // 3 Mbps startup cap cold-start keyframe stays bit-identical to untapered 1.0 s budget.
        var startup = HybridRateController(bitsPerSecond: 1_200_000)
        startup.linkBitsPerSecond = 3_000_000
        var startupUntapered = startup
        startupUntapered.highRateKeyLinkUS = startupUntapered.keyLinkUS
        #expect(startup.decide(key: true, coded: 3600, fast: false, timeUS: 0, complexity: 1.1)
                == startupUntapered.decide(key: true, coded: 3600, fast: false, timeUS: 0, complexity: 1.1))

        // High-rate WAN (25.5 Mbps vcap on 30 Mbps Tailscale): initial keyframe also tapers to 350 ms.
        var wan = HybridRateController(bitsPerSecond: 14_000_000)
        wan.linkBitsPerSecond = 25_500_000
        var wanUntapered = wan
        wanUntapered.highRateKeyLinkUS = wanUntapered.keyLinkUS
        let qWan = wan.decide(key: true, coded: 3600, fast: false, timeUS: 0, complexity: 2.2)
        let qWanFull = wanUntapered.decide(key: true, coded: 3600, fast: false, timeUS: 0, complexity: 2.2)
        #expect(qWan > qWanFull)
        #expect(wan.inFlight[0].predictedBits <= 25_500_000 * 0.35 * 1.15)
    }
}
