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
        try shoot(root, "chat-empty", RootView().environment(model))

        model.conversations = [SnapshotTestsData.chat]
        model.selectedChatID = SnapshotTestsData.chat.id
        model.selectedModel = SnapshotTestsData.local.ref
        model.catalog = SnapshotTestsData.catalog
        model.section = .chat
        try shoot(root, "chat-thread", RootView().environment(model))

        model.section = .models
        try shoot(root, "models", RootView().environment(model))

        model.downloadOffer = SnapshotTestsData.offer
        try shoot(root, "models-confirm", DownloadSheet().environment(model))
        model.downloadOffer = nil

        model.section = .images
        model.imagePrompt = "a red fox in the snow"
        try shoot(root, "images", RootView().environment(model))

        model.section = .bench
        try shoot(root, "bench", RootView().environment(model))

        model.reports = SnapshotTestsData.reports
        model.selectedReportID = SnapshotTestsData.reports.first?.id
        model.section = .reports
        try shoot(root, "reports", RootView().environment(model))

        model.system = SnapshotTestsData.system
        model.phase = .ready
        model.section = .system
        try shoot(root, "system", RootView().environment(model))

        try shoot(root, "settings", SettingsView().environment(model))
        try shoot(root, "palette", CommandPalette().environment(model))
    }

    private func shoot(_ root: URL, _ name: String, _ view: some View) throws {
        for scheme in [ColorScheme.light, ColorScheme.dark] {
            let label = "\(name)-\(scheme == .light ? "light" : "dark")"
            let data = try Self.png(view, scheme: scheme)
            XCTAssertGreaterThan(data.count, 2_000, label)
            try data.write(to: root.appendingPathComponent("\(label).png"))
        }
    }

    private static func png<V: View>(_ view: V, scheme: ColorScheme) throws -> Data {
        let canvas = VStack(spacing: 0) {
            view.frame(width: 1120, height: 700)
            Text("Layout fixture for review. Figures in this image are not measurements.")
                .font(.system(size: 11))
                .frame(maxWidth: .infinity, minHeight: 28, maxHeight: 28)
        }
        .frame(width: 1120, height: 728)
        .preferredColorScheme(scheme)
        let renderer = ImageRenderer(content: canvas)
        renderer.scale = 2
        renderer.proposedSize = ProposedViewSize(width: 1120, height: 728)
        guard let image = renderer.nsImage,
              let tiff = image.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff),
              let data = rep.representation(using: .png, properties: [:]) else {
            XCTFail("The screen did not render")
            return Data()
        }
        return data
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
