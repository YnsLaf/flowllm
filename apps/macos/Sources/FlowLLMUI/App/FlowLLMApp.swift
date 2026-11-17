import AppKit
import FlowLLMCore
import SwiftUI

@main
struct FlowLLMApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var delegate
    @State private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            RootView()
                .environment(model)
        }
        .defaultSize(width: 1120, height: 740)
        .commands {
            FlowCommands(model: model)
        }

        Settings {
            SettingsView()
                .environment(model)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationWillTerminate(_ notification: Notification) {
        EngineHandle.shared.terminate()
    }
}

@MainActor
struct FlowCommands: Commands {
    var model: AppModel

    var body: some Commands {
        CommandGroup(replacing: .newItem) {
            Button("New Chat") { Task { await model.newChat() } }
                .keyboardShortcut("n", modifiers: .command)
        }
        CommandMenu("Chat") {
            Button("Stop") { Task { await model.stop() } }
                .keyboardShortcut(".", modifiers: .command)
                .disabled(!model.streaming)
            Button("Regenerate") { Task { await model.regenerate() } }
                .keyboardShortcut("r", modifiers: .command)
            Button("Delete Chat") {
                model.deleteTarget = model.selectedChatID
            }
            .keyboardShortcut(.delete, modifiers: .command)
            .disabled(model.selectedChatID == nil)
        }
        CommandMenu("Navigate") {
            Button("Command Palette") { model.palettePresented.toggle() }
                .keyboardShortcut("k", modifiers: .command)
            Divider()
            Button("Chat") { model.section = .chat }
                .keyboardShortcut("1", modifiers: .command)
            Button("Models") { model.section = .models }
                .keyboardShortcut("2", modifiers: .command)
            Button("Images") { model.section = .images }
                .keyboardShortcut("3", modifiers: .command)
            Button("Bench") { model.section = .bench }
                .keyboardShortcut("4", modifiers: .command)
            Button("Reports") { model.section = .reports }
                .keyboardShortcut("5", modifiers: .command)
            Button("System") { model.section = .system }
                .keyboardShortcut("6", modifiers: .command)
        }
    }
}
