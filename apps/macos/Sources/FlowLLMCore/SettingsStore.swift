import Foundation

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

struct SettingsStore: Equatable, Sendable {
    var pythonPath: String
    var backend: BackendPreference
    var temperature: Double
    var maxTokens: Int
    var fakeEngine: Bool

    static let pythonKey = "flowllm.pythonPath"
    static let backendKey = "flowllm.backend"
    static let temperatureKey = "flowllm.temperature"
    static let maxTokensKey = "flowllm.maxTokens"
    static let fakeEngineKey = "flowllm.fakeEngine"

    /// Chat's `--temperature` default. This is the request, not a measured speed.
    static let defaultTemperature = 0.7
    /// Chat's `--max-new-tokens` default.
    static let defaultMaxTokens = 256

    static func defaultPython(home: URL) -> String {
        home.appendingPathComponent("FlowLLM/repo/.venv/bin/python").path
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
        return SettingsStore(
            pythonPath: python,
            backend: backend,
            temperature: temperature,
            maxTokens: max(1, maxTokens),
            fakeEngine: fake
        )
    }

    func save(defaults: UserDefaults = .standard) {
        defaults.set(pythonPath, forKey: Self.pythonKey)
        defaults.set(backend.rawValue, forKey: Self.backendKey)
        defaults.set(temperature, forKey: Self.temperatureKey)
        defaults.set(maxTokens, forKey: Self.maxTokensKey)
        defaults.set(fakeEngine, forKey: Self.fakeEngineKey)
    }

    var pythonURL: URL {
        URL(fileURLWithPath: (pythonPath as NSString).expandingTildeInPath)
    }
}
