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

private final class AppDelegate: NSObject, NSApplicationDelegate {
    func applicationWillTerminate(_ notification: Notification) {
        EngineHandle.shared.terminate()
    }
}
