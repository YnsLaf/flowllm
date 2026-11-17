import SwiftUI

/// Spacing only. Color comes from the system accent and the semantic labels.
enum Space {
    static let xxs: CGFloat = 4
    static let xs: CGFloat = 8
    static let sm: CGFloat = 12
    static let md: CGFloat = 16
    static let lg: CGFloat = 24
    static let xl: CGFloat = 32
}

enum Known {
    static func text(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty || trimmed == "—" || trimmed == "-" { return nil }
        return trimmed
    }
}

enum ModelTitle {
    static func line(name: String, quant: String?) -> String {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let quant = Known.text(quant) else { return trimmed.isEmpty ? "Model" : trimmed }
        if trimmed.isEmpty { return quant }
        if trimmed.localizedCaseInsensitiveContains(quant) { return trimmed }
        return "\(trimmed) · \(quant)"
    }
}

struct FitLabel: View {
    var residence: Residence

    var body: some View {
        if residence != .unknown {
            Label(residence.title, systemImage: residence == .resident ? "memorychip" : "externaldrive")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .symbolRenderingMode(.hierarchical)
                .help(residence.detail)
                .labelStyle(.titleAndIcon)
        }
    }
}
