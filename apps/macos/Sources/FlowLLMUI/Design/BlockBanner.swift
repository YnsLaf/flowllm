import SwiftUI

/// Loading stand-in. The terminal banner is not drawn.
struct BlockBanner: View {
    var started: Date
    var playIntro: Bool

    var body: some View {
        let _ = (started, playIntro)
        HStack(spacing: Space.sm) {
            FlowMark()
                .frame(width: 36, height: 36)
            Text("Loading the model")
                .font(.system(size: 14, weight: .medium))
                .foregroundStyle(.secondary)
        }
        .accessibilityLabel("Loading")
    }
}
