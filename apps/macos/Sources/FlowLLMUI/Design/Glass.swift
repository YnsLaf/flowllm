import SwiftUI

extension View {
    /// Clear window, behind-window vibrancy, and Liquid Glass where the OS has it.
    /// macOS 26 draws the floating glass sidebar itself. A full-window
    /// material here replaces that glass with a flat well, so it is not added.
    @ViewBuilder
    func flowWindow() -> some View {
        if #available(macOS 15, *) {
            self.toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
                .background(WindowChrome())
        } else {
            self.background(WindowChrome())
        }
    }

    @ViewBuilder
    func primaryAction() -> some View {
        if #available(macOS 26, *) {
            self.buttonStyle(.glassProminent)
                .controlSize(.large)
                .tint(.accentColor)
        } else {
            self.buttonStyle(.borderedProminent)
                .controlSize(.large)
        }
    }

    @ViewBuilder
    func flowSubtitle(_ text: String) -> some View {
        if #available(macOS 15, *) {
            self.navigationSubtitle(text)
        } else {
            self
        }
    }

    @ViewBuilder
    func glassCapsule() -> some View {
        if #available(macOS 26, *) {
            self.glassEffect(.regular.interactive(), in: Capsule())
        } else {
            self.background(.thinMaterial, in: Capsule())
        }
    }

    @ViewBuilder
    func glassPanel() -> some View {
        if #available(macOS 26, *) {
            self.glassEffect(.regular, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        } else {
            self.background(.thinMaterial, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        }
    }
}

struct ProminentAction: ViewModifier {
    func body(content: Content) -> some View {
        Group {
            if #available(macOS 26, *) {
                content.buttonStyle(.glassProminent).controlSize(.large)
            } else {
                content.buttonStyle(.borderedProminent).controlSize(.large)
            }
        }
    }
}

struct ProminentIcon: ViewModifier {
    func body(content: Content) -> some View {
        Group {
            if #available(macOS 26, *) {
                content.buttonStyle(.glassProminent)
            } else {
                content.buttonStyle(.borderedProminent)
            }
        }
    }
}

struct GlassChip: ViewModifier {
    func body(content: Content) -> some View {
        Group {
            if #available(macOS 26, *) {
                content.buttonStyle(.glass)
            } else {
                content.buttonStyle(.bordered)
            }
        }
    }
}

struct GlassGroup<Content: View>: View {
    var spacing: CGFloat = 8
    @ViewBuilder var content: () -> Content

    var body: some View {
        if #available(macOS 26, *) {
            GlassEffectContainer(spacing: spacing, content: content)
        } else {
            content()
        }
    }
}
