import SwiftUI

public struct SettingsView: View {
    public init() {}

    @Environment(AppModel.self) private var model

    public var body: some View {
        @Bindable var model = model
        ScrollView {
            VStack(alignment: .leading, spacing: Space.lg) {
                PageHeader(title: "Settings", subtitle: "These are the app's choices. Restart the engine after the Python path, the fake-engine switch, or the models folder.")
                engine
                models
                chat
                appearance
                about
            }
            .padding(Space.lg)
            .frame(maxWidth: 760)
            .frame(maxWidth: .infinity, alignment: .center)
        }
        .frame(minWidth: 680, minHeight: 560)
        .onChange(of: model.settings) { _, _ in
            model.saveSettings()
        }
    }

    private var engine: some View {
        @Bindable var model = model
        return MaterialCard {
            VStack(alignment: .leading, spacing: Space.md) {
                Text("Engine")
                    .font(.system(size: 18, weight: .semibold))
                labeled("Python") {
                    TextField("~/FlowLLM/repo/.venv/bin/python", text: $model.settings.pythonPath)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 13, design: .monospaced))
                        .controlSize(.large)
                }
                Text("Default is ~/FlowLLM/repo/.venv/bin/python. The app does not create the venv and does not install packages.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                Toggle("Launch with --fake-engine", isOn: $model.settings.fakeEngine)
                    .toggleStyle(.switch)
                    .controlSize(.large)
                Text("On first launch this is on, so the app can be tried without a download. Events are marked fake and speeds stay empty.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                labeled("Backend") {
                    Picker("Backend", selection: $model.settings.backend) {
                        ForEach(BackendPreference.allCases) { backend in
                            Text(backend.title).tag(backend)
                        }
                    }
                    .pickerStyle(.menu)
                    .controlSize(.large)
                    .labelsHidden()
                }
                AccentButton(title: "Restart engine", systemImage: "arrow.clockwise") {
                    model.saveSettings()
                    model.restartEngine()
                }
            }
        }
    }

    private var models: some View {
        @Bindable var model = model
        return MaterialCard {
            VStack(alignment: .leading, spacing: Space.md) {
                Text("Models")
                    .font(.system(size: 18, weight: .semibold))
                labeled("Models folder") {
                    TextField("~/FlowLLM/models", text: $model.settings.modelsPath)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 13, design: .monospaced))
                        .controlSize(.large)
                }
                Text("Passed as FLOWLLM_MODELS the next time the engine starts. The running process keeps the folder it was given.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                labeled("Default model") {
                    TextField("Path or repo id", text: $model.settings.defaultModel)
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.large)
                    if !model.catalog.local.isEmpty {
                        Picker("On this Mac", selection: $model.settings.defaultModel) {
                            Text("None").tag("")
                            ForEach(model.catalog.local) { item in
                                Text(item.pickerTitle).tag(item.ref)
                            }
                        }
                        .controlSize(.large)
                    }
                }
                labeled("Prepare after download") {
                    Picker("Prepare", selection: $model.settings.defaultPrepare) {
                        ForEach(PrepareChoice.allCases, id: \.self) { choice in
                            Text(choice.title).tag(choice)
                        }
                    }
                    .pickerStyle(.segmented)
                    .controlSize(.large)
                    .labelsHidden()
                }
                Text("The confirmation sheet still has to be accepted. This only preselects int4 or int8.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                labeled("Memory budget (GB)") {
                    TextField("No ceiling", text: $model.settings.memoryBudgetGB)
                        .textFieldStyle(.roundedBorder)
                        .controlSize(.large)
                }
                Text("Fit badges treat a model as streamed when it is larger than this. Leave it blank to use only the memory the server reports. It does not change that reading.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var chat: some View {
        @Bindable var model = model
        return MaterialCard {
            VStack(alignment: .leading, spacing: Space.md) {
                Text("Chat defaults")
                    .font(.system(size: 18, weight: .semibold))
                HStack(spacing: Space.md) {
                    labeled("Temperature") {
                        TextField("0.7", value: $model.settings.temperature, format: .number)
                            .textFieldStyle(.roundedBorder)
                            .controlSize(.large)
                    }
                    labeled("Max tokens") {
                        TextField("256", value: $model.settings.maxTokens, format: .number)
                            .textFieldStyle(.roundedBorder)
                            .controlSize(.large)
                    }
                }
                Text("Request defaults, matching the chat command. They are not measured speeds.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var appearance: some View {
        @Bindable var model = model
        return MaterialCard {
            VStack(alignment: .leading, spacing: Space.md) {
                Text("Appearance")
                    .font(.system(size: 18, weight: .semibold))
                Picker("Appearance", selection: $model.settings.appearance) {
                    ForEach(AppearancePreference.allCases) { choice in
                        Text(choice.title).tag(choice)
                    }
                }
                .pickerStyle(.segmented)
                .controlSize(.large)
                .labelsHidden()
            }
        }
    }

    private var about: some View {
        MaterialCard {
            VStack(alignment: .leading, spacing: Space.sm) {
                Text("About")
                    .font(.system(size: 18, weight: .semibold))
                row("App", Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.2.0")
                row("Engine", model.version.isEmpty ? "Not reported" : model.version)
                row("Chats", "~/Library/Application Support/FlowLLM/chats")
                row("Download ledger", model.ledgerURL.path)
            }
        }
    }

    private func row(_ title: String, _ value: String) -> some View {
        HStack(alignment: .firstTextBaseline) {
            Text(title)
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
                .frame(width: 140, alignment: .leading)
            Text(value)
                .font(.system(size: 13, design: .monospaced))
                .textSelection(.enabled)
        }
    }

    private func labeled(_ title: String, @ViewBuilder content: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: Space.xs) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
            content()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
