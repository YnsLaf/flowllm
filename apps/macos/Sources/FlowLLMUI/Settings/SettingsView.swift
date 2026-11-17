import SwiftUI

public struct SettingsView: View {
    public init() {}

    @Environment(AppModel.self) private var model

    public var body: some View {
        TabView {
            general.tabItem { Label("General", systemImage: "gearshape") }
            engine.tabItem { Label("Engine", systemImage: "cpu") }
            models.tabItem { Label("Models", systemImage: "square.stack") }
            appearance.tabItem { Label("Appearance", systemImage: "paintpalette") }
            about.tabItem { Label("About", systemImage: "info.circle") }
        }
        .frame(minWidth: 640, minHeight: 460)
        .frost()
        .flowWindow()
        .onChange(of: model.settings) { _, _ in
            model.saveSettings()
        }
    }

    private var general: some View {
        @Bindable var model = model
        return Form {
            Section {
                TextField("Temperature", value: $model.settings.temperature, format: .number)
                TextField("Max tokens", value: $model.settings.maxTokens, format: .number)
            } header: {
                Text("Chat defaults")
            } footer: {
                Text("Request defaults, matching the chat command. They are not measured speeds.")
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
    }

    private var engine: some View {
        @Bindable var model = model
        return Form {
            Section {
                TextField("Python", text: $model.settings.pythonPath)
                    .font(.body.monospaced())
                Picker("Backend", selection: $model.settings.backend) {
                    ForEach(BackendPreference.allCases) { backend in
                        Text(backend.title).tag(backend)
                    }
                }
                Toggle("Launch with --fake-engine", isOn: $model.settings.fakeEngine)
            } footer: {
                Text("Default Python is ~/FlowLLM/repo/.venv/bin/python. The app does not create the venv. Fake engine is on until you turn it off, so the first launch does not download a model. Restart after these changes.")
            }
            Section {
                Button("Restart engine") {
                    model.saveSettings()
                    model.restartEngine()
                }
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
    }

    private var models: some View {
        @Bindable var model = model
        return Form {
            Section {
                TextField("Models folder", text: $model.settings.modelsPath)
                    .font(.body.monospaced())
            } footer: {
                Text("Passed as FLOWLLM_MODELS the next time the engine starts. Default is ~/FlowLLM/models.")
            }
            Section {
                TextField("Default model", text: $model.settings.defaultModel)
                if !model.catalog.local.isEmpty {
                    Picker("On this Mac", selection: $model.settings.defaultModel) {
                        Text("None").tag("")
                        ForEach(model.catalog.local) { item in
                            Text(item.pickerTitle).tag(item.ref)
                        }
                    }
                }
                Picker("Prepare after download", selection: $model.settings.defaultPrepare) {
                    ForEach(PrepareChoice.allCases, id: \.self) { choice in
                        Text(choice.title).tag(choice)
                    }
                }
            } footer: {
                Text("Prepare only preselects the confirmation sheet. The download still waits for you.")
            }
            Section {
                TextField("Memory budget (GB)", text: $model.settings.memoryBudgetGB, prompt: Text("No ceiling"))
            } footer: {
                Text("When set, fit labels treat a larger model as streamed. It does not change the memory the server reports. Leave it blank to use that reading alone.")
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
    }

    private var appearance: some View {
        @Bindable var model = model
        return Form {
            Section {
                Picker("Appearance", selection: $model.settings.appearance) {
                    ForEach(AppearancePreference.allCases) { choice in
                        Text(choice.title).tag(choice)
                    }
                }
                .pickerStyle(.inline)
            } footer: {
                Text("System follows the menu bar appearance. The accent color is the one chosen in System Settings.")
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
    }

    private var about: some View {
        Form {
            Section {
                LabeledContent("App", value: Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.2.0")
                LabeledContent("Engine", value: model.version.isEmpty ? "Not reported" : model.version)
                LabeledContent("Chats", value: "~/Library/Application Support/FlowLLM/chats")
                LabeledContent("Download ledger", value: model.ledgerURL.path)
            }
        }
        .formStyle(.grouped)
        .scrollContentBackground(.hidden)
    }
}
