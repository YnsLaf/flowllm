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
        if let content = window.contentView {
            content.wantsLayer = true
            content.layer?.isOpaque = false
            content.layer?.backgroundColor = NSColor.clear.cgColor
            revealDesktop(in: content, sidebarMaxX: 260)
        }
    }

    /// The detail column paints `windowBackgroundColor`, which is why the
    /// panes looked solid. The sidebar's own glass is left alone.
    static func revealDesktop(in view: NSView, sidebarMaxX: CGFloat) {
        let frame = view.convert(view.bounds, to: nil)
        let sidebar = frame.width > 40 && frame.maxX <= sidebarMaxX && frame.minX < 40
        if !sidebar {
            if let effect = view as? NSVisualEffectView {
                effect.material = .underWindowBackground
                effect.blendingMode = .behindWindow
                effect.state = .active
            } else if let box = view as? NSBox {
                box.fillColor = .clear
                box.borderWidth = 0
            } else {
                let name = NSStringFromClass(type(of: view))
                if name.contains("Split") || name.contains("Background") || name.contains("Effect") || view.layer?.backgroundColor != nil {
                    view.wantsLayer = true
                    view.layer?.isOpaque = false
                    view.layer?.backgroundColor = NSColor.clear.cgColor
                }
            }
            if let scroll = view as? NSScrollView {
                scroll.drawsBackground = false
            }
            if let clip = view as? NSClipView {
                clip.drawsBackground = false
            }
        }
        for child in view.subviews {
            revealDesktop(in: child, sidebarMaxX: sidebarMaxX)
        }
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
