import SwiftUI

/// Grey surfaces, one teal. The teal is the mark's `#2EC4B6`; on a light
/// window the deeper `#1F6F78` from the same banner is used for controls so
/// the accent still reads on white.
enum Theme {
    static let teal = Color(red: 46.0 / 255, green: 196.0 / 255, blue: 182.0 / 255)
    static let tealDeep = Color(red: 31.0 / 255, green: 111.0 / 255, blue: 120.0 / 255)
    static let warn = Color(red: 224.0 / 255, green: 164.0 / 255, blue: 90.0 / 255)
    static let ink = Color(red: 242.0 / 255, green: 245.0 / 255, blue: 246.0 / 255)
    static let night = Color(red: 11.0 / 255, green: 15.0 / 255, blue: 16.0 / 255)
    static let noise = Color(red: 11.0 / 255, green: 46.0 / 255, blue: 49.0 / 255)

    static func accent(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? teal : tealDeep
    }
}

enum Space {
    static let xxs: CGFloat = 4
    static let xs: CGFloat = 8
    static let sm: CGFloat = 12
    static let md: CGFloat = 16
    static let lg: CGFloat = 24
    static let xl: CGFloat = 32
    static let xxl: CGFloat = 40
}

struct Hairline: View {
    var vertical = false

    var body: some View {
        Rectangle()
            .fill(Color.primary.opacity(0.08))
            .frame(width: vertical ? 1 : nil, height: vertical ? nil : 1)
    }
}

enum Motion {
    static func gentle(_ reduce: Bool) -> Animation? {
        reduce ? nil : .easeOut(duration: 0.18)
    }
}

struct MaterialCard<Content: View>: View {
    var content: Content

    init(@ViewBuilder content: () -> Content) {
        self.content = content()
    }

    var body: some View {
        content
            .padding(Space.md)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
}

struct PageHeader: View {
    var title: String
    var subtitle: String?

    var body: some View {
        VStack(alignment: .leading, spacing: Space.xs) {
            Text(title)
                .font(.system(size: 26, weight: .semibold))
            if let subtitle, !subtitle.isEmpty {
                Text(subtitle)
                    .font(.system(size: 14))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct AccentButton: View {
    var title: String
    var systemImage: String?
    var enabled: Bool = true
    var action: () -> Void
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        Button(action: action) {
            HStack(spacing: Space.xs) {
                if let systemImage {
                    Image(systemName: systemImage)
                        .symbolRenderingMode(.hierarchical)
                }
                Text(title)
            }
            .font(.system(size: 14, weight: .semibold))
            .foregroundStyle(scheme == .dark ? Color.black : Color.white)
            .padding(.horizontal, 18)
            .padding(.vertical, 10)
            .frame(minHeight: 36)
            .background(Theme.accent(scheme), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
        }
        .buttonStyle(PressStyle())
        .opacity(enabled ? 1 : 0.38)
        .disabled(!enabled)
    }
}

struct PressStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.98 : 1)
            .animation(.easeOut(duration: 0.12), value: configuration.isPressed)
    }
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
