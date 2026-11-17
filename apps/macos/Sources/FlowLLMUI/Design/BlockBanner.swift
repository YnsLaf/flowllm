import SwiftUI

/// Loading stand-in. The terminal's block-letter banner is not drawn yet.
struct BlockBanner: View {
    var started: Date
    var playIntro: Bool

    var body: some View {
        let _ = (started, playIntro)
        VStack(alignment: .leading, spacing: Space.xs) {
            FlowMark()
                .frame(width: 44, height: 32)
            Text("flowllm")
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(.secondary)
        }
        .accessibilityLabel("Loading")
    }
}
