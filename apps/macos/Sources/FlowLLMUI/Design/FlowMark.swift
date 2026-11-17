import SwiftUI

/// Neutral monogram until the logo exists. It is a letter, not the brand mark.
struct FlowMark: View {
    var body: some View {
        GeometryReader { geo in
            let side = min(geo.size.width, geo.size.height)
            ZStack {
                RoundedRectangle(cornerRadius: side * 0.28, style: .continuous)
                    .fill(Color.primary.opacity(0.08))
                Text("F")
                    .font(.system(size: side * 0.52, weight: .semibold, design: .rounded))
                    .foregroundStyle(.primary)
            }
            .frame(width: geo.size.width, height: geo.size.height)
        }
        .accessibilityLabel("FlowLLM")
    }
}

struct Wordmark: View {
    var size: CGFloat = 15

    var body: some View {
        Text("FlowLLM")
            .font(.system(size: size, weight: .semibold))
    }
}
