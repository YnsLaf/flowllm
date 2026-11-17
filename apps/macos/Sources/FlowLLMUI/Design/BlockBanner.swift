import SwiftUI

/// Shown while a reply has not produced tokens yet.
struct BlockBanner: View {
    var started: Date
    var playIntro: Bool

    var body: some View {
        let _ = (started, playIntro)
        HStack(spacing: Space.sm) {
            ProgressView()
                .controlSize(.small)
            Text("Loading the model")
                .foregroundStyle(.secondary)
        }
        .accessibilityLabel("Loading")
    }
}
