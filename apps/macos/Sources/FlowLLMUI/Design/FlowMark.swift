import SwiftUI

/// Neutral stand-in. The flowllm mark is not drawn here; it will replace
/// this rounded rectangle when the logo is ready.
struct FlowMark: View {
    var barsOnly = false
    var highlight: Double? = nil
    var ink: Color = .secondary

    var body: some View {
        RoundedRectangle(cornerRadius: barsOnly ? 2 : 6, style: .continuous)
            .stroke(ink.opacity(0.55), lineWidth: barsOnly ? 1 : 1.5)
            .background(
                RoundedRectangle(cornerRadius: barsOnly ? 2 : 6, style: .continuous)
                    .fill(Color.primary.opacity(0.04))
            )
            .opacity(highlight == nil ? 1 : 0.72)
            .accessibilityLabel("Placeholder")
    }
}

struct Wordmark: View {
    var size: CGFloat = 15

    var body: some View {
        Text("flowllm")
            .font(.system(size: size, weight: .semibold))
            .tracking(0.2)
    }
}
