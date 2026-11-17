import AppKit
import SwiftUI
import XCTest
@testable import FlowLLMKit

/// Renders the main screens for design review.
///
/// Numbers are not filled in. The footer on each PNG says the image is a
/// layout fixture. Speeds stay an em dash because no stats event was supplied.
@MainActor
final class SnapshotTests: XCTestCase {
    func testMainScreens() throws {
        let root = URL(fileURLWithPath: ProcessInfo.processInfo.environment["SNAPSHOT_DIR"] ?? "build/snapshots", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let model = AppModel(
            autostart: false,
            defaults: UserDefaults(suiteName: "flowllm.snapshots.\(UUID().uuidString)")!,
            ledgerURL: FileManager.default.temporaryDirectory.appendingPathComponent("flowllm-snapshots-\(UUID().uuidString).json")
        )
        // Render immediately. Every screen reads the same model, so the shot
        // has to be taken before the next mutation.
        var written: [URL] = []
        written += try shoot(root, "chat-empty", RootView().environment(model))

        model.conversations = [SnapshotTestsData.chat]
        model.selectedChatID = SnapshotTestsData.chat.id
        model.selectedModel = SnapshotTestsData.local.ref
        model.catalog = SnapshotTestsData.catalog
        model.section = .chat
        written += try shoot(root, "chat-thread", RootView().environment(model))

        model.section = .models
        written += try shoot(root, "models", RootView().environment(model))

        model.downloadOffer = SnapshotTestsData.offer
        written += try shoot(root, "models-confirm", DownloadSheet().environment(model))
        model.downloadOffer = nil

        model.section = .images
        model.imagePrompt = "a red fox in the snow"
        written += try shoot(root, "images", RootView().environment(model))

        model.section = .bench
        written += try shoot(root, "bench", RootView().environment(model))

        model.reports = SnapshotTestsData.reports
        model.selectedReportID = SnapshotTestsData.reports.first?.id
        model.section = .reports
        written += try shoot(root, "reports", RootView().environment(model))

        model.system = SnapshotTestsData.system
        model.phase = .ready
        model.section = .system
        written += try shoot(root, "system", RootView().environment(model))

        written += try shoot(root, "settings", SettingsView().environment(model))
        written += try shoot(root, "palette", CommandPalette().environment(model))
        try Self.assertDistinctAndNotPlaceholder(written)
    }

    @discardableResult
    private func shoot(_ root: URL, _ name: String, _ view: some View) throws -> [URL] {
        var urls: [URL] = []
        for scheme in [ColorScheme.light, ColorScheme.dark] {
            let label = "\(name)-\(scheme == .light ? "light" : "dark")"
            let url = root.appendingPathComponent("\(label).png")
            try Self.capture(view, scheme: scheme, to: url)
            let data = try Data(contentsOf: url)
            XCTAssertGreaterThan(data.count, 8_000, label)
            let yellow = try Self.placeholderYellowFraction(url)
            XCTAssertLessThan(yellow, 0.30, "\(label) is \(yellow) placeholder yellow")
            urls.append(url)
        }
        return urls
    }

    /// ImageRenderer draws `NSViewRepresentable` as a yellow "unsupported" tile, so materials never appear.
    /// Behind-window vibrancy is composited by the window server. `cacheDisplay` reads the view backing and misses that blur.
    /// The screen is hosted in a real window over a desktop picture and captured with `screencapture -l`.
    private static func capture<V: View>(_ view: V, scheme: ColorScheme, to url: URL) throws {
        let canvas = VStack(spacing: 0) {
            view.frame(width: 1120, height: 700)
            Text("Layout fixture for review. Figures in this image are not measurements.")
                .font(.system(size: 11))
                .frame(maxWidth: .infinity, minHeight: 28, maxHeight: 28)
        }
        .frame(width: 1120, height: 728)
        .preferredColorScheme(scheme)

        // `NSApp` stays nil until the shared application exists. The test host
        // is xctest, which does not create one on its own.
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        RunLoop.current.run(until: Date().addingTimeInterval(0.05))

        let screen = NSScreen.main?.frame ?? NSRect(x: 0, y: 0, width: 1600, height: 1000)
        let backdrop = desktopWindow(covering: screen)
        backdrop.orderFrontRegardless()

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1120, height: 728),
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
        let hosting = NSHostingView(rootView: canvas)
        hosting.sizingOptions = []
        hosting.frame = NSRect(x: 0, y: 0, width: 1120, height: 728)
        window.contentView = hosting
        window.setContentSize(NSSize(width: 1120, height: 728))
        if let visible = NSScreen.main?.visibleFrame {
            window.setFrameOrigin(NSPoint(
                x: visible.midX - window.frame.width / 2,
                y: visible.midY - window.frame.height / 2
            ))
        }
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
        guard window.windowNumber > 0 else {
            throw NSError(domain: "Snapshot", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "window is not on screen (screen \(NSStringFromRect(screen)))",
            ])
        }

        let capture = Process()
        capture.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
        capture.arguments = ["-l", String(window.windowNumber), "-o", "-x", url.path]
        let stderr = Pipe()
        capture.standardError = stderr
        capture.standardOutput = Pipe()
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
        if capture.terminationStatus != 0 || !FileManager.default.fileExists(atPath: url.path) {
            throw NSError(domain: "Snapshot", code: Int(capture.terminationStatus), userInfo: [
                NSLocalizedDescriptionKey: "screencapture failed (\(capture.terminationStatus)) window \(window.windowNumber): \(errorText)",
            ])
        }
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
            NSColor(calibratedRed: 0.36, green: 0.55, blue: 0.78, alpha: 1),
            NSColor(calibratedRed: 0.76, green: 0.82, blue: 0.86, alpha: 1),
            NSColor(calibratedRed: 0.45, green: 0.55, blue: 0.40, alpha: 1),
        ])
        gradient?.draw(in: NSRect(origin: .zero, size: size), angle: -90)
        NSColor.white.withAlphaComponent(0.55).setFill()
        NSBezierPath(roundedRect: NSRect(x: size.width * 0.08, y: size.height * 0.28, width: size.width * 0.28, height: size.height * 0.34), xRadius: 16, yRadius: 16).fill()
        NSColor(calibratedWhite: 0.12, alpha: 0.35).setFill()
        NSBezierPath(roundedRect: NSRect(x: size.width * 0.55, y: size.height * 0.18, width: size.width * 0.30, height: size.height * 0.42), xRadius: 16, yRadius: 16).fill()
        image.unlockFocus()
        return image
    }

    private static func assertDistinctAndNotPlaceholder(_ urls: [URL]) throws {
        XCTAssertEqual(urls.count, 20)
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
    static let local = LocalModel(
        path: "/Users/example/FlowLLM/models/example",
        ref: "/Users/example/FlowLLM/models/example",
        name: "Example",
        size: nil,
        sizeSpelling: nil,
        quant: nil,
        backend: nil,
        parameterCount: nil,
        reportedFit: nil
    )

    static let registry = RegistryModel(
        repoID: "example/repo",
        name: "Example repo",
        parameterCount: nil,
        quant: nil,
        downloadSize: nil,
        documentedSize: nil,
        remainingBytes: nil,
        needsDownload: true,
        targetPath: nil,
        reportedFit: nil,
        prepareSupported: true,
        prepareReason: nil,
        fake: false,
        kind: nil
    )

    static var catalog: ModelCatalog {
        ModelCatalog(local: [local], registry: [registry])
    }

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
        byteSize: nil,
        sizeSpelling: nil,
        diskNeeded: nil,
        diskSpelling: nil,
        targetPath: nil,
        residence: .unknown,
        diskFree: nil,
        prepare: .none,
        needsDownload: true,
        documentedSize: nil,
        prepareSupported: true,
        prepareReason: nil,
        fake: true
    )

    static var reports: [StoredReport] {
        let json = try! JSONText.parse(#"{"id":"example","model":"Example","note":"no measured numbers"}"#)
        return [StoredReport.decode(json, fallback: "example")].compactMap { $0 }
    }

    static let system = SystemSnapshot(
        chip: nil,
        memoryTotal: nil,
        memoryFree: nil,
        swapUsed: nil,
        memoryPressure: nil,
        thermal: nil,
        diskFree: nil,
        backends: [BackendStatus(id: "native", available: nil, reason: nil)]
    )
}
