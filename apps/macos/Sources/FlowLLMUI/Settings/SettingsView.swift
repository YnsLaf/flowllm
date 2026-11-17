import SwiftUI

public struct SettingsView: View {
    public init() {}

    @Environment(AppModel.self) private var model

    public var body: some View {
        @Bindable var model = model
        Form {
            Section("Engine") {
                TextField("Python", text: $model.settings.pythonPath)
                    .font(.system(size: 12, design: .monospaced))
                Text("Default is ~/FlowLLM/repo/.venv/bin/python. The app does not create the venv and does not install packages.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                Toggle("Launch with --fake-engine", isOn: $model.settings.fakeEngine)
                Text("On the first launch this is on, so the app can be tried without downloading a model. Events are marked fake and speeds stay empty. Turn it off for the real engine.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                Button("Restart engine") {
                    model.saveSettings()
                    model.restartEngine()
                }
            }
            Section("Chat") {
                Picker("Backend", selection: $model.settings.backend) {
                    ForEach(BackendPreference.allCases) { backend in
                        Text(backend.title).tag(backend)
                    }
                }
                TextField("Temperature", value: $model.settings.temperature, format: .number)
                TextField("Max tokens", value: $model.settings.maxTokens, format: .number)
                Text("These are the request defaults, matching the chat command. They are not measured speeds.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            Section("Files") {
                LabeledContent("Chats") {
                    Text("~/Library/Application Support/FlowLLM/chats")
                        .font(.system(size: 12, design: .monospaced))
                        .textSelection(.enabled)
                }
                LabeledContent("Downloads") {
                    Text(model.ledgerURL.path)
                        .font(.system(size: 12, design: .monospaced))
                        .textSelection(.enabled)
                }
            }
        }
        .formStyle(.grouped)
        .frame(width: 520)
        .padding(Space.md)
        .onChange(of: model.settings) { _, _ in
            model.saveSettings()
        }
    }
}
