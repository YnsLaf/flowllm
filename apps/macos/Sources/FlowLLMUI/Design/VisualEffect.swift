import AppKit
import SwiftUI

/// AppKit vibrancy. SwiftUI `Material` is used for small chrome; this view is
/// for the window and the command palette, where the material has to sample
/// what is actually behind the glass.
///
/// `followsWindowActiveState` lets an inactive window quiet down the way a
/// system sidebar does. Reduce Transparency is applied by AppKit for these
/// materials; the caller also substitutes a flat fill when the setting is on
/// so the window does not depend on that fallback.
struct VisualEffect: NSViewRepresentable {
    var material: NSVisualEffectView.Material
    var blending: NSVisualEffectView.BlendingMode = .behindWindow
    var emphasized = false

    func makeNSView(context: Context) -> NSVisualEffectView {
        let view = NSVisualEffectView()
        apply(view)
        return view
    }

    func updateNSView(_ view: NSVisualEffectView, context: Context) {
        apply(view)
    }

    private func apply(_ view: NSVisualEffectView) {
        view.material = material
        view.blendingMode = blending
        view.state = .followsWindowActiveState
        view.isEmphasized = emphasized
    }
}

struct WindowChrome: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        DispatchQueue.main.async { Self.apply(view.window) }
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {
        DispatchQueue.main.async { Self.apply(view.window) }
    }

    /// Transparent title bar, content under the traffic lights. The title
    /// string stays for Mission Control; the sidebar already says the name.
    static func apply(_ window: NSWindow?) {
        guard let window else { return }
        window.titlebarAppearsTransparent = true
        window.styleMask.insert(.fullSizeContentView)
        window.titlebarSeparatorStyle = .none
        window.isOpaque = false
        window.backgroundColor = .clear
        window.toolbarStyle = .unified
        window.titleVisibility = .hidden
        window.isMovableByWindowBackground = true
        window.title = "FlowLLM"
    }
}

struct WindowBackground: View {
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        if reduceTransparency {
            (scheme == .dark ? Color(white: 0.12) : Color(white: 0.96))
                .ignoresSafeArea()
        } else {
            VisualEffect(material: .underWindowBackground, blending: .behindWindow)
                .ignoresSafeArea()
        }
    }
}
