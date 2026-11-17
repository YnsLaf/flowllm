import AppKit
import FlowLLMKit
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
        .defaultSize(width: 1200, height: 800)
        .commands {
            FlowCommands(model: model)
        }

        Settings {
            SettingsView()
                .environment(model)
        }
    }
}

private final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationWillTerminate(_ notification: Notification) {
        EngineHandle.shared.terminate()
    }
}
