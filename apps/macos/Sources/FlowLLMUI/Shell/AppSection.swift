import FlowLLMCore
import SwiftUI

enum AppSection: String, CaseIterable, Identifiable, Hashable {
    case chat
    case models
    case images
    case bench
    case reports
    case system

    var id: String { rawValue }

    var title: String {
        switch self {
        case .chat: "Chat"
        case .models: "Models"
        case .images: "Images"
        case .bench: "Bench"
        case .reports: "Reports"
        case .system: "System"
        }
    }

    var symbol: String {
        switch self {
        case .chat: "bubble.left.and.bubble.right"
        case .models: "internaldrive"
        case .images: "photo"
        case .bench: "speedometer"
        case .reports: "chart.bar"
        case .system: "desktopcomputer"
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
        }
    }

    var shortcut: KeyEquivalent {
        switch self {
        case .chat: "1"
        case .models: "2"
        case .images: "3"
        case .bench: "4"
        case .reports: "5"
        case .system: "6"
        }
    }
}

enum FocusField: Hashable {
    case composer
    case modelSearch
    case palette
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
