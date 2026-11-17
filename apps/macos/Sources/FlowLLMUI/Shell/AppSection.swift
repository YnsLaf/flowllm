import SwiftUI

enum AppSection: String, CaseIterable, Identifiable, Hashable {
    case chat
    case models
    case images
    case bench
    case selftest
    case tune
    case reports
    case system
    case jobs
    case settings

    /// Main column. Settings sits in the sidebar footer.
    static let sidebar: [AppSection] = [
        .chat, .models, .images, .bench, .selftest, .tune, .reports, .system, .jobs,
    ]

    var id: String { rawValue }

    var title: String {
        switch self {
        case .chat: "Chat"
        case .models: "Models"
        case .images: "Images"
        case .bench: "Bench"
        case .selftest: "Self-test"
        case .tune: "Tune"
        case .reports: "Reports"
        case .system: "System"
        case .jobs: "Downloads"
        case .settings: "Settings"
        }
    }

    var symbol: String {
        switch self {
        case .chat: "bubble.left.and.bubble.right"
        case .models: "square.stack.3d.up"
        case .images: "photo"
        case .bench: "speedometer"
        case .selftest: "checkmark.seal"
        case .tune: "slider.horizontal.3"
        case .reports: "chart.bar.xaxis"
        case .system: "gauge.with.dots.needle.67percent"
        case .jobs: "arrow.down.circle"
        case .settings: "gearshape"
        }
    }

    var shortcutLabel: String {
        switch self {
        case .chat: "⌘1"
        case .models: "⌘2"
        case .images: "⌘3"
        case .bench: "⌘4"
        case .reports: "⌘5"
        case .system: "⌘6"
        case .settings: "⌘,"
        default: ""
        }
    }

    var shortcut: KeyEquivalent? {
        switch self {
        case .chat: "1"
        case .models: "2"
        case .images: "3"
        case .bench: "4"
        case .reports: "5"
        case .system: "6"
        default: nil
        }
    }
}

enum FocusField: Hashable {
    case composer
    case modelSearch
    case palette
    case prompt
}

enum EnginePhase: Equatable {
    case stopped
    case starting
    case ready
    case failed
}

enum LookupState: Equatable {
    case idle
    case loading
    case found(RegistryModel)
    case failed(String)
}
