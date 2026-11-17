import AppKit
import CoreImage
import SwiftUI
import XCTest
@testable import FlowLLMKit

/// Renders the main screens for design review.
///
/// Numbers are not filled in. The footer on each PNG says the image is a
/// layout fixture. Speeds stay an em dash because no stats event was supplied.
@MainActor
final class SnapshotTests: XCTestCase {
    /// Names written as `<name>-light.png` and `<name>-dark.png`.
    private static let screens = [
        "chat-empty", "chat-thread", "models", "models-confirm", "images",
        "bench", "selftest", "tune", "jobs", "reports", "system", "settings", "palette",
    ]

    func testMainScreens() throws {
        // A child xctest process owns the windows. Creating NSApplication in
        // this process and returning to XCTest ends in a segfault during teardown.
        guard ProcessInfo.processInfo.environment["FLOWLLM_SNAPSHOT"] == nil else { return }
        Self.prepareDisplay()
        let root = URL(fileURLWithPath: ProcessInfo.processInfo.environment["SNAPSHOT_DIR"] ?? "build/snapshots", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        var written: [URL] = []
        for name in Self.screens {
            for scheme in ["light", "dark"] {
                let label = "\(name)-\(scheme)"
                let url = root.appendingPathComponent("\(label).png")
                try Self.launchCapture(name: name, scheme: scheme, to: url)
                let data = try Data(contentsOf: url)
                XCTAssertGreaterThan(data.count, 8_000, label)
            let yellow = try Self.placeholderYellowFraction(url)
            XCTAssertLessThan(yellow, 0.30, "\(label) is \(yellow) placeholder yellow")
            try Self.assertWallpaperShows(url, name: label)
                written.append(url)
            }
        }
        try Self.assertDistinctAndNotPlaceholder(written)
    }

    /// One screen, then leave. `_exit` skips AppKit's teardown, which crashes inside xctest.
    func testCaptureChild() throws {
        guard let name = ProcessInfo.processInfo.environment["FLOWLLM_SNAPSHOT"],
              let schemeName = ProcessInfo.processInfo.environment["FLOWLLM_SNAPSHOT_SCHEME"],
              let path = ProcessInfo.processInfo.environment["FLOWLLM_SNAPSHOT_PATH"] else {
            return
        }
        let scheme: ColorScheme = schemeName == "dark" ? .dark : .light
        do {
            Self.note("start \(name)-\(schemeName)")
            try render(name, scheme: scheme, to: URL(fileURLWithPath: path))
            fflush(stderr)
            _exit(0)
        } catch {
            fputs("snapshot \(name)-\(schemeName): \(error)\n", stderr)
            fflush(stderr)
            _exit(1)
        }
    }

    private func render(_ name: String, scheme: ColorScheme, to url: URL) throws {
        let model = AppModel(
            autostart: false,
            defaults: UserDefaults(suiteName: "flowllm.snapshots.\(UUID().uuidString)")!,
            ledgerURL: FileManager.default.temporaryDirectory.appendingPathComponent("flowllm-snapshots-\(UUID().uuidString).json")
        )
        switch name {
        case "chat-empty":
            model.catalog = SnapshotTestsData.catalog
            model.conversations = [SnapshotTestsData.chat]
            model.system = SnapshotTestsData.system
            model.section = .chat
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "chat-thread":
            model.conversations = [SnapshotTestsData.chat]
            model.selectedChatID = SnapshotTestsData.chat.id
            model.selectedModel = SnapshotTestsData.local.ref
            model.catalog = SnapshotTestsData.catalog
            model.section = .chat
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "models":
            model.catalog = SnapshotTestsData.catalog
            model.system = SnapshotTestsData.system
            model.section = .models
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "models-confirm":
            model.catalog = SnapshotTestsData.catalog
            model.system = SnapshotTestsData.system
            model.section = .models
            model.downloadOffer = SnapshotTestsData.offer
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "images":
            model.section = .images
            model.imagePrompt = "a red fox in the snow"
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "bench":
            model.benchModel = SnapshotTestsData.local.ref
            model.section = .bench
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "selftest":
            model.section = .selftest
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "tune":
            model.tuneModel = SnapshotTestsData.local.ref
            model.section = .tune
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "jobs":
            model.downloads = [SnapshotTestsData.download]
            model.section = .jobs
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "reports":
            model.reports = SnapshotTestsData.reports
            model.selectedReportID = SnapshotTestsData.reports.first?.id
            model.section = .reports
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "system":
            model.system = SnapshotTestsData.system
            model.phase = .ready
            model.section = .system
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "settings":
            model.section = .settings
            try Self.capture(RootView().environment(model), scheme: scheme, to: url)
        case "palette":
            try Self.capture(CommandPalette().environment(model), scheme: scheme, to: url)
        default:
            throw NSError(domain: "Snapshot", code: 3, userInfo: [NSLocalizedDescriptionKey: "unknown screen \(name)"])
        }
    }

    private static func launchCapture(name: String, scheme: String, to url: URL) throws {
        let runner = URL(fileURLWithPath: CommandLine.arguments[0])
        let bundle = Bundle(for: SnapshotTests.self).bundleURL
        let logURL = url.deletingPathExtension().appendingPathExtension("log")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        let log = try FileHandle(forWritingTo: logURL)
        let proc = Process()
        proc.executableURL = runner
        proc.arguments = ["-XCTest", "FlowLLMSnapshotTests.SnapshotTests/testCaptureChild", bundle.path]
        var env = ProcessInfo.processInfo.environment
        env["FLOWLLM_SNAPSHOT"] = name
        env["FLOWLLM_SNAPSHOT_SCHEME"] = scheme
        env["FLOWLLM_SNAPSHOT_PATH"] = url.path
        env["XCTestSessionIdentifier"] = nil
        proc.environment = env
        proc.standardOutput = log
        proc.standardError = log
        try proc.run()
        proc.waitUntilExit()
        try log.close()
        let output = (try? String(contentsOf: logURL, encoding: .utf8)) ?? ""
        let tail = output.split(separator: "\n").suffix(30).joined(separator: "\n")
        if proc.terminationReason == .uncaughtSignal {
            XCTFail("\(name)-\(scheme) capture died with signal \(proc.terminationStatus)\n\(tail)")
            return
        }
        XCTAssertEqual(proc.terminationStatus, 0, "\(name)-\(scheme) capture failed\n\(tail)")
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path), "\(name)-\(scheme) missing\n\(tail)")
    }

    /// The app window is 1200×780 (`defaultSize` on the `WindowGroup`).
    private static let windowSize = NSSize(width: 1200, height: 780)

    /// ImageRenderer draws `NSViewRepresentable` as a yellow "unsupported" tile, so materials never appear.
    /// Behind-window vibrancy is composited by the window server. `cacheDisplay` and `screencapture -l`
    /// read the window's own buffer and miss that blur, so the shot is the on-screen rectangle: the glass
    /// over the desktop picture.
    private static func capture<V: View>(_ view: V, scheme: ColorScheme, to url: URL) throws {
        let canvas = VStack(spacing: 0) {
            view.frame(width: windowSize.width, height: windowSize.height)
            Text("Layout fixture for review. Figures in this image are not measurements.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, minHeight: 22, maxHeight: 22)
        }
        .frame(width: windowSize.width, height: windowSize.height + 22)
        .preferredColorScheme(scheme)

        // `NSApp` stays nil until the shared application exists. The test host
        // is xctest, which does not create one on its own.
        Self.note("application")
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        RunLoop.current.run(until: Date().addingTimeInterval(0.05))

        guard let screen = NSScreen.main else {
            throw NSError(domain: "Snapshot", code: 4, userInfo: [NSLocalizedDescriptionKey: "no display"])
        }
        let visible = screen.visibleFrame
        Self.note("screen \(NSStringFromRect(screen.frame)) visible \(NSStringFromRect(visible)) scale \(screen.backingScaleFactor)")
        guard visible.width >= windowSize.width, visible.height >= windowSize.height + 22 else {
            throw NSError(domain: "Snapshot", code: 5, userInfo: [
                NSLocalizedDescriptionKey: "display \(NSStringFromRect(visible)) cannot hold \(windowSize.width)x\(windowSize.height)",
            ])
        }
        let backdrop = desktopWindow(covering: screen.frame)
        backdrop.orderFrontRegardless()

        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: windowSize),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.isReleasedWhenClosed = false
        window.titlebarAppearsTransparent = true
        window.titleVisibility = .hidden
        window.titlebarSeparatorStyle = .none
        window.isOpaque = false
        window.backgroundColor = .clear
        window.hasShadow = false
        window.level = .floating
        window.sharingType = .readOnly
        window.appearance = NSAppearance(named: scheme == .dark ? .darkAqua : .aqua)
        let shotSize = NSSize(width: windowSize.width, height: windowSize.height + 22)
        let hosting = NSHostingView(rootView: canvas)
        hosting.sizingOptions = []
        hosting.wantsLayer = true
        hosting.layer?.isOpaque = false
        hosting.layer?.backgroundColor = NSColor.clear.cgColor
        hosting.frame = NSRect(origin: .zero, size: shotSize)
        // The window server's vibrancy often is not in the captured bitmap, so a
        // sharp desktop shows through clear pixels. A blurred copy sits in this
        // window; the material above it is within-window and tints that blur.
        let backdropImage = NSImageView(frame: NSRect(origin: .zero, size: shotSize))
        backdropImage.image = Self.blurred(desktopImage(size: shotSize), radius: 48)
        backdropImage.imageScaling = .scaleAxesIndependently
        backdropImage.autoresizingMask = [.width, .height]
        let frost = NSVisualEffectView(frame: NSRect(origin: .zero, size: shotSize))
        frost.material = .underWindowBackground
        frost.blendingMode = .withinWindow
        frost.state = .active
        frost.autoresizingMask = [.width, .height]
        let container = NSView(frame: NSRect(origin: .zero, size: shotSize))
        container.addSubview(backdropImage)
        container.addSubview(frost)
        hosting.autoresizingMask = [.width, .height]
        container.addSubview(hosting)
        window.contentView = container
        window.setFrame(NSRect(
            x: visible.midX - shotSize.width / 2,
            y: visible.midY - shotSize.height / 2,
            width: shotSize.width,
            height: shotSize.height
        ), display: true)
        window.makeKeyAndOrderFront(nil)
        window.orderFrontRegardless()
        app.activate()
        hosting.layoutSubtreeIfNeeded()
        window.display()
        // One beat so the window server samples the desktop behind the glass.
        for _ in 0..<10 {
            RunLoop.current.run(until: Date().addingTimeInterval(0.05))
            hosting.layoutSubtreeIfNeeded()
            window.displayIfNeeded()
        }
        Self.note("window \(window.windowNumber) frame \(NSStringFromRect(window.frame))")
        guard window.windowNumber > 0 else {
            throw NSError(domain: "Snapshot", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "window is not on screen (screen \(NSStringFromRect(screen.frame)))",
            ])
        }

        let scale = screen.backingScaleFactor
        let frame = window.frame
        let originX = (frame.minX - screen.frame.minX) * scale
        let originY = (screen.frame.maxY - frame.maxY) * scale
        let rect = "\(Int(originX.rounded())),\(Int(originY.rounded())),\(Int((frame.width * scale).rounded())),\(Int((frame.height * scale).rounded()))"
        let capture = Process()
        capture.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        // Region, not -l. A window capture omits the samples behind the glass.
        capture.arguments = ["-R", rect, "-x", url.path]
        let stderr = Pipe()
        capture.standardError = stderr
        capture.standardOutput = Pipe()
        Self.note("screencapture -R \(rect) window \(window.windowNumber)")
        try capture.run()
        let deadline = Date().addingTimeInterval(20)
        while capture.isRunning && Date() < deadline {
            RunLoop.current.run(until: Date().addingTimeInterval(0.05))
        }
        if capture.isRunning {
            capture.terminate()
            throw NSError(domain: "Snapshot", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "screencapture timed out for window \(window.windowNumber)",
            ])
        }
        let errorText = String(data: stderr.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        window.orderOut(nil)
        window.close()
        backdrop.orderOut(nil)
        backdrop.close()
        Self.note("screencapture status \(capture.terminationStatus) \(errorText)")
        if capture.terminationStatus != 0 || !FileManager.default.fileExists(atPath: url.path) {
            throw NSError(domain: "Snapshot", code: Int(capture.terminationStatus), userInfo: [
                NSLocalizedDescriptionKey: "screencapture failed (\(capture.terminationStatus)) window \(window.windowNumber): \(errorText)",
            ])
        }
        let data = try Data(contentsOf: url)
        guard let rep = NSBitmapImageRep(data: data) else {
            throw NSError(domain: "Snapshot", code: 6, userInfo: [NSLocalizedDescriptionKey: "png is not an image"])
        }
        let expectedW = Int((frame.width * scale).rounded())
        let expectedH = Int((frame.height * scale).rounded())
        if abs(rep.pixelsWide - expectedW) > 4 || abs(rep.pixelsHigh - expectedH) > 4 {
            throw NSError(domain: "Snapshot", code: 7, userInfo: [
                NSLocalizedDescriptionKey: "captured \(rep.pixelsWide)x\(rep.pixelsHigh), expected \(expectedW)x\(expectedH)",
            ])
        }
    }

    /// Hosted runners boot on a display smaller than the app window, which clips the glass.
    /// Pick a 1x mode that can hold 1120×768. The change lasts for this login session.
    private static func prepareDisplay() {
        let display = CGMainDisplayID()
        let bounds = CGDisplayBounds(display)
        FileHandle.standardError.write(Data("snapshot: display \(Int(bounds.width))x\(Int(bounds.height))\n".utf8))
        guard bounds.width < windowSize.width + 80 || bounds.height < windowSize.height + 80 else { return }
        let modes = CGDisplayCopyAllDisplayModes(display, nil) as? [CGDisplayMode] ?? []
        let listed = modes.map { "\($0.width)x\($0.height)/\($0.pixelWidth)x\($0.pixelHeight)" }.joined(separator: ", ")
        FileHandle.standardError.write(Data("snapshot: modes \(listed)\n".utf8))
        let mode = modes.first { $0.width == 1920 && $0.height == 1080 && $0.pixelWidth == 1920 }
            ?? modes.first { $0.width >= 1440 && $0.height >= 900 && $0.pixelWidth == $0.width }
            ?? modes.max { ($0.width * $0.height) < ($1.width * $1.height) }
        guard let mode else { return }
        var config: CGDisplayConfigRef?
        guard CGBeginDisplayConfiguration(&config) == .success, let config else { return }
        guard CGConfigureDisplayWithDisplayMode(config, display, mode, nil) == .success else {
            CGCancelDisplayConfiguration(config)
            return
        }
        guard CGCompleteDisplayConfiguration(config, .forSession) == .success else { return }
        Thread.sleep(forTimeInterval: 1.5)
        let after = CGDisplayBounds(display)
        FileHandle.standardError.write(Data("snapshot: display now \(Int(after.width))x\(Int(after.height)) mode \(mode.width)x\(mode.height)\n".utf8))
    }

    private static func note(_ message: String) {
        FileHandle.standardError.write(Data("snapshot: \(message)\n".utf8))
    }

    private static func desktopWindow(covering screen: NSRect) -> NSWindow {
        let window = NSWindow(
            contentRect: screen,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        window.level = .normal
        window.isOpaque = true
        window.hasShadow = false
        window.ignoresMouseEvents = true
        let image = desktopImage(size: screen.size)
        let view = NSImageView(frame: NSRect(origin: .zero, size: screen.size))
        view.imageScaling = .scaleAxesIndependently
        view.image = image
        view.autoresizingMask = [.width, .height]
        window.contentView = view
        window.setFrame(screen, display: true)
        return window
    }

    /// A simple desktop: sky, a horizon, and a couple of pale windows, so the blur has something to show.
    private static func desktopImage(size: NSSize) -> NSImage {
        let image = NSImage(size: size)
        image.lockFocus()
        let gradient = NSGradient(colors: [
            NSColor(calibratedRed: 0.10, green: 0.28, blue: 0.85, alpha: 1),
            NSColor(calibratedRed: 0.55, green: 0.18, blue: 0.72, alpha: 1),
            NSColor(calibratedRed: 0.95, green: 0.35, blue: 0.28, alpha: 1),
            NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.22, alpha: 1),
        ])
        gradient?.draw(in: NSRect(origin: .zero, size: size), angle: -35)
        NSColor(calibratedRed: 0.20, green: 0.85, blue: 0.72, alpha: 0.85).setFill()
        NSBezierPath(ovalIn: NSRect(x: size.width * 0.08, y: size.height * 0.45, width: size.width * 0.42, height: size.height * 0.42)).fill()
        NSColor(calibratedRed: 0.95, green: 0.25, blue: 0.55, alpha: 0.75).setFill()
        NSBezierPath(ovalIn: NSRect(x: size.width * 0.48, y: size.height * 0.12, width: size.width * 0.46, height: size.height * 0.40)).fill()
        NSColor(calibratedRed: 1, green: 0.85, blue: 0.25, alpha: 0.7).setFill()
        NSBezierPath(ovalIn: NSRect(x: size.width * 0.62, y: size.height * 0.55, width: size.width * 0.30, height: size.height * 0.28)).fill()
        image.unlockFocus()
        return image
    }

    /// Soften the desktop so a capture shows bleed instead of the ellipse edges.
    private static func blurred(_ image: NSImage, radius: CGFloat) -> NSImage {
        guard let tiff = image.tiffRepresentation, let input = CIImage(data: tiff) else { return image }
        let filter = CIFilter.gaussianBlur()
        filter.inputImage = input
        filter.radius = Float(radius)
        guard let output = filter.outputImage else { return image }
        let context = CIContext(options: nil)
        guard let cg = context.createCGImage(output, from: input.extent) else { return image }
        return NSImage(cgImage: cg, size: image.size)
    }

    private static func assertDistinctAndNotPlaceholder(_ urls: [URL]) throws {
        XCTAssertEqual(urls.count, Self.screens.count * 2)
        var seen: [String: Data] = [:]
        for url in urls {
            let data = try Data(contentsOf: url)
            let yellow = try placeholderYellowFraction(url)
            XCTAssertLessThan(yellow, 0.30, "\(url.lastPathComponent) is \(yellow) placeholder yellow")
            if let match = seen.first(where: { $0.value == data }) {
                XCTFail("\(url.lastPathComponent) is identical to \(match.key)")
            }
            seen[url.lastPathComponent] = data
        }
    }

    /// A flat grey or white pane means the desktop is not showing through.
    /// The wallpaper changes color across the window, so the blurred glass must too.
    private static func assertWallpaperShows(_ url: URL, name: String) throws {
        let data = try Data(contentsOf: url)
        guard let rep = NSBitmapImageRep(data: data) else {
            XCTFail("\(name) is not a bitmap")
            return
        }
        let width = rep.pixelsWide
        let height = rep.pixelsHigh
        let top = min(height - 1, Int(Double(height) * 0.22))
        let bottom = max(top + 1, Int(Double(height) * 0.78))
        let content = colorDelta(
            rep,
            left: (Int(Double(width) * 0.34), Int(Double(width) * 0.55), top, bottom),
            right: (Int(Double(width) * 0.62), Int(Double(width) * 0.90), top, bottom)
        )
        XCTAssertGreaterThan(content, 0.035, "\(name) content is a flat color (delta \(content))")
        let edges = edgeEnergy(
            rep,
            x0: Int(Double(width) * 0.34),
            x1: Int(Double(width) * 0.90),
            y0: top,
            y1: bottom
        )
        XCTAssertLessThan(edges, 0.16, "\(name) content shows a sharp wallpaper (edge \(edges))")
        if !name.hasPrefix("palette") {
            let side = max(24, Int(Double(width) * 0.16))
            let sidebar = colorDelta(
                rep,
                left: (8, side, top, (top + bottom) / 2),
                right: (8, side, (top + bottom) / 2, bottom)
            )
            XCTAssertGreaterThan(sidebar, 0.025, "\(name) sidebar is a flat color (delta \(sidebar))")
        }
    }

    /// Mean difference between a pixel and the one a few steps to its right.
    /// A hard ellipse edge is large. Frosted glass knocks that down. Text is skipped.
    private static func edgeEnergy(_ rep: NSBitmapImageRep, x0: Int, x1: Int, y0: Int, y1: Int) -> Double {
        var sum = 0.0
        var count = 0.0
        var y = max(0, y0)
        let yLimit = min(rep.pixelsHigh - 1, y1)
        let xLimit = min(rep.pixelsWide - 4, x1)
        while y < yLimit {
            var x = max(0, x0)
            while x < xLimit {
                if let here = pixel(rep, x, y), let next = pixel(rep, x + 3, y), !ink(here), !ink(next) {
                    sum += abs(here.0 - next.0) + abs(here.1 - next.1) + abs(here.2 - next.2)
                    count += 1
                }
                x += 6
            }
            y += 6
        }
        return count == 0 ? 0 : sum / count
    }

    private static func pixel(_ rep: NSBitmapImageRep, _ x: Int, _ y: Int) -> (Double, Double, Double)? {
        guard let color = rep.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { return nil }
        var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
        color.getRed(&r, green: &g, blue: &b, alpha: &a)
        return (Double(r), Double(g), Double(b))
    }

    private static func ink(_ sample: (Double, Double, Double)) -> Bool {
        let hi = max(sample.0, sample.1, sample.2)
        let lo = min(sample.0, sample.1, sample.2)
        if hi < 0.16 { return true }
        if lo > 0.84 && hi - lo < 0.08 { return true }
        return false
    }

    private static func colorDelta(_ rep: NSBitmapImageRep, left: (Int, Int, Int, Int), right: (Int, Int, Int, Int)) -> Double {
        let a = meanColor(rep, x0: left.0, x1: left.1, y0: left.2, y1: left.3)
        let b = meanColor(rep, x0: right.0, x1: right.1, y0: right.2, y1: right.3)
        return abs(a.0 - b.0) + abs(a.1 - b.1) + abs(a.2 - b.2)
    }

    private static func meanColor(_ rep: NSBitmapImageRep, x0: Int, x1: Int, y0: Int, y1: Int) -> (Double, Double, Double) {
        var r = 0.0, g = 0.0, b = 0.0, n = 0.0
        var y = max(0, y0)
        let yLimit = min(rep.pixelsHigh, y1)
        let xStart = max(0, x0)
        let xLimit = min(rep.pixelsWide, x1)
        while y < yLimit {
            var x = xStart
            while x < xLimit {
                if let color = rep.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) {
                    var rr: CGFloat = 0, gg: CGFloat = 0, bb: CGFloat = 0, aa: CGFloat = 0
                    color.getRed(&rr, green: &gg, blue: &bb, alpha: &aa)
                    r += Double(rr)
                    g += Double(gg)
                    b += Double(bb)
                    n += 1
                }
                x += 8
            }
            y += 8
        }
        guard n > 0 else { return (0, 0, 0) }
        return (r / n, g / n, b / n)
    }

    /// The ImageRenderer stand-in is a saturated yellow field. Real glass and the grey UI are not.
    private static func placeholderYellowFraction(_ url: URL) throws -> Double {
        let data = try Data(contentsOf: url)
        guard let rep = NSBitmapImageRep(data: data) else { return 1 }
        var yellow = 0
        var total = 0
        let width = rep.pixelsWide
        let height = rep.pixelsHigh
        for y in stride(from: 0, to: height, by: 2) {
            for x in stride(from: 0, to: width, by: 2) {
                guard let color = rep.colorAt(x: x, y: y)?.usingColorSpace(.sRGB) else { continue }
                var r: CGFloat = 0, g: CGFloat = 0, b: CGFloat = 0, a: CGFloat = 0
                color.getRed(&r, green: &g, blue: &b, alpha: &a)
                total += 1
                if r > 0.90 && g > 0.70 && b < 0.25 {
                    yellow += 1
                }
            }
        }
        return total == 0 ? 1 : Double(yellow) / Double(total)
    }
}

@MainActor
private enum SnapshotTestsData {
    static let fourGB: Int64 = 4_294_967_296
    static let sixteenGB: Int64 = 17_179_869_184
    static let twentyGB: Int64 = 21_474_836_480

    static let local = LocalModel(
        path: "/Users/example/FlowLLM/models/example-7b",
        ref: "/Users/example/FlowLLM/models/example-7b",
        name: "Example 7B Instruct",
        size: fourGB,
        sizeSpelling: nil,
        quant: "Q4_K_M",
        backend: "llama.cpp",
        parameterCount: "7B",
        reportedFit: "resident"
    )

    static let registry = RegistryModel(
        repoID: "example/example-7b",
        name: "Example 7B Instruct",
        parameterCount: "7B",
        quant: "Q4_K_M",
        downloadSize: fourGB,
        documentedSize: nil,
        remainingBytes: fourGB,
        needsDownload: true,
        targetPath: "/Users/example/FlowLLM/models/example-7b",
        reportedFit: "resident",
        prepareSupported: true,
        prepareReason: nil,
        fake: false,
        kind: nil
    )

    static let larger = RegistryModel(
        repoID: "example/example-32b",
        name: "Example 32B Instruct",
        parameterCount: "32B",
        quant: "Q4_K_M",
        downloadSize: twentyGB,
        documentedSize: "19.85 GB",
        remainingBytes: twentyGB,
        needsDownload: true,
        targetPath: nil,
        reportedFit: "streamed",
        prepareSupported: true,
        prepareReason: nil,
        fake: false,
        kind: nil
    )

    static var catalog: ModelCatalog {
        ModelCatalog(local: [local], registry: [registry, larger])
    }

    static let download = DownloadRecord(
        repoID: registry.repoID,
        name: registry.name,
        confirmed: true,
        prepare: .none,
        targetPath: registry.targetPath,
        byteSize: fourGB,
        state: .running,
        jobID: "job",
        updated: Date(timeIntervalSince1970: 1_763_000_000)
    )

    static let chat = Conversation(
        id: "chat-1",
        title: "Example",
        model: local.ref,
        messages: [
            ChatTurn(id: "u", role: "user", content: "Explain what a transformer layer does."),
            ChatTurn(id: "a", role: "assistant", content: "A transformer layer mixes the tokens that are already in the context.\n\n```text\nattention, then the feed-forward\n```"),
        ],
        created: "",
        updated: ""
    )

    static let offer = DownloadOffer(
        repoID: registry.repoID,
        name: registry.name,
        parameterCount: nil,
        quant: nil,
        byteSize: fourGB,
        sizeSpelling: nil,
        diskNeeded: fourGB,
        diskSpelling: nil,
        targetPath: "/Users/example/FlowLLM/models/example-7b",
        residence: .resident,
        diskFree: 40 * 1_073_741_824,
        prepare: .none,
        needsDownload: true,
        documentedSize: nil,
        prepareSupported: true,
        prepareReason: nil,
        fake: false
    )

    static var reports: [StoredReport] {
        let json = try! JSONText.parse(#"""
        {"id":"example","model":"Example 7B","date":"2026-11-11T21:37:00Z","numbers":{"tokens_per_second":30.6,"environment":{"ram_total_bytes":17179869184}},"samples":[12.0,18.5,22.0,30.6]}
        """#)
        return [StoredReport.decode(json, fallback: "example")].compactMap { $0 }
    }

    static let system = SystemSnapshot(
        chip: "Example chip",
        memoryTotal: sixteenGB,
        memoryFree: sixteenGB / 2,
        swapUsed: 0,
        memoryPressure: "normal",
        thermal: #"{"source":"sysctl machdep.xcpm.cpu_thermal_level","value":0}"#,
        diskFree: 40 * 1_073_741_824,
        backends: [
            BackendStatus(id: "native", available: true, reason: nil),
            BackendStatus(id: "mlx", available: false, reason: "not installed"),
        ]
    )
}
