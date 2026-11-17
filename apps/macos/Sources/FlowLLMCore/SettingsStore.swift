import Foundation
import SwiftUI

enum BackendPreference: String, Codable, CaseIterable, Sendable, Identifiable {
    case auto
    case native
    case mlx
    case llamaCpp = "llama.cpp"

    var id: String { rawValue }

    var title: String {
        switch self {
        case .auto: "Automatic"
        case .native: "Native"
        case .mlx: "MLX"
        case .llamaCpp: "llama.cpp"
        }
    }

    /// Omitted from the chat body when automatic, so the server keeps its own default.
    var wireValue: String? {
        self == .auto ? nil : rawValue
    }
}

enum AppearancePreference: String, Codable, CaseIterable, Sendable, Identifiable {
    case system
    case light
    case dark

    var id: String { rawValue }

    var title: String {
        switch self {
        case .system: "System"
        case .light: "Light"
        case .dark: "Dark"
        }
    }

    var colorScheme: ColorScheme? {
        switch self {
        case .system: nil
        case .light: .light
        case .dark: .dark
        }
    }
}

struct SettingsStore: Equatable, Sendable {
    var pythonPath: String
    var backend: BackendPreference
    var temperature: Double
    var maxTokens: Int
    var fakeEngine: Bool
    var modelsPath: String
    var defaultModel: String
    var defaultPrepare: PrepareChoice
    /// Empty means no ceiling. A number is gigabytes the user typed, not a reading.
    var memoryBudgetGB: String
    var appearance: AppearancePreference

    static let pythonKey = "flowllm.pythonPath"
    static let backendKey = "flowllm.backend"
    static let temperatureKey = "flowllm.temperature"
    static let maxTokensKey = "flowllm.maxTokens"
    static let fakeEngineKey = "flowllm.fakeEngine"
    static let modelsKey = "flowllm.modelsPath"
    static let defaultModelKey = "flowllm.defaultModel"
    static let prepareKey = "flowllm.defaultPrepare"
    static let budgetKey = "flowllm.memoryBudgetGB"
    static let appearanceKey = "flowllm.appearance"

    /// Chat's `--temperature` default. This is the request, not a measured speed.
    static let defaultTemperature = 0.7
    /// Chat's `--max-new-tokens` default.
    static let defaultMaxTokens = 256

    static func defaultPython(home: URL) -> String {
        home.appendingPathComponent("FlowLLM/repo/.venv/bin/python").path
    }

    static func defaultModels(home: URL) -> String {
        home.appendingPathComponent("FlowLLM/models").path
    }

    static func load(defaults: UserDefaults = .standard, home: URL = FileManager.default.homeDirectoryForCurrentUser) -> SettingsStore {
        let python = defaults.string(forKey: pythonKey) ?? defaultPython(home: home)
        let backend = BackendPreference(rawValue: defaults.string(forKey: backendKey) ?? "") ?? .auto
        let temperature = defaults.object(forKey: temperatureKey) as? Double ?? defaultTemperature
        let maxTokens = defaults.object(forKey: maxTokensKey) as? Int ?? defaultMaxTokens
        // First launch passes --fake-engine so the app can be tried without a
        // hub download. The server marks those events `"fake": true` and leaves
        // speeds null. A stored false is respected.
        let fake = defaults.object(forKey: fakeEngineKey) == nil ? true : defaults.bool(forKey: fakeEngineKey)
        let models = defaults.string(forKey: modelsKey) ?? defaultModels(home: home)
        let prepare = PrepareChoice(rawValue: defaults.string(forKey: prepareKey) ?? "") ?? .none
        let appearance = AppearancePreference(rawValue: defaults.string(forKey: appearanceKey) ?? "") ?? .system
        return SettingsStore(
            pythonPath: python,
            backend: backend,
            temperature: temperature,
            maxTokens: max(1, maxTokens),
            fakeEngine: fake,
            modelsPath: models,
            defaultModel: defaults.string(forKey: defaultModelKey) ?? "",
            defaultPrepare: prepare,
            memoryBudgetGB: defaults.string(forKey: budgetKey) ?? "",
            appearance: appearance
        )
    }

    func save(defaults: UserDefaults = .standard) {
        defaults.set(pythonPath, forKey: Self.pythonKey)
        defaults.set(backend.rawValue, forKey: Self.backendKey)
        defaults.set(temperature, forKey: Self.temperatureKey)
        defaults.set(maxTokens, forKey: Self.maxTokensKey)
        defaults.set(fakeEngine, forKey: Self.fakeEngineKey)
        defaults.set(modelsPath, forKey: Self.modelsKey)
        defaults.set(defaultModel, forKey: Self.defaultModelKey)
        defaults.set(defaultPrepare.rawValue, forKey: Self.prepareKey)
        defaults.set(memoryBudgetGB, forKey: Self.budgetKey)
        defaults.set(appearance.rawValue, forKey: Self.appearanceKey)
    }

    var pythonURL: URL {
        URL(fileURLWithPath: (pythonPath as NSString).expandingTildeInPath)
    }

    var modelsURL: URL {
        URL(fileURLWithPath: (modelsPath as NSString).expandingTildeInPath)
    }

    /// Gigabytes the user typed, as bytes. Empty or unreadable is no ceiling.
    var memoryBudgetBytes: Int64? {
        let text = memoryBudgetGB.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let gigabytes = Double(text), gigabytes > 0, gigabytes < 10_000 else { return nil }
        return Int64(gigabytes * 1_073_741_824)
    }
}
