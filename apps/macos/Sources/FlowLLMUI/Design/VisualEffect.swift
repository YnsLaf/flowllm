import AppKit
import SwiftUI

/// AppKit vibrancy. SwiftUI `Material` is used for small chrome; this view is
/// for the window and the command palette, where the material has to sample
/// what is actually behind the glass.
///
/// `.active` keeps the blur sampling the desktop even when the window is not
/// key, which is what the snapshots and an unfocused window need.
/// Reduce Transparency is applied by AppKit; the caller also uses the system
/// window background when that setting is on.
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
        view.state = .active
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

    var body: some View {
        if reduceTransparency {
            Color(nsColor: .windowBackgroundColor)
                .ignoresSafeArea()
        } else {
            VisualEffect(material: .underWindowBackground, blending: .behindWindow)
                .ignoresSafeArea()
        }
    }
}
