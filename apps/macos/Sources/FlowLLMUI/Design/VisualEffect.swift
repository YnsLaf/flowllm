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
        quiet(window.contentView)
    }

    /// NavigationSplitView paints an opaque well over the visual-effect view,
    /// which is why the window read as flat dark grey. Scrollers and the
    /// divider are cleared; materials are left alone.
    private static func quiet(_ view: NSView?) {
        guard let view else { return }
        let name = NSStringFromClass(type(of: view))
        if let scroll = view as? NSScrollView {
            scroll.drawsBackground = false
        }
        if let clip = view as? NSClipView {
            clip.drawsBackground = false
        }
        if name.contains("Divider") {
            view.alphaValue = 0
        }
        if name.contains("NSSplitView") || name.contains("Titlebar") || name.contains("NSThemeFrame") {
            view.wantsLayer = true
            view.layer?.backgroundColor = NSColor.clear.cgColor
        }
        for child in view.subviews {
            quiet(child)
        }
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
