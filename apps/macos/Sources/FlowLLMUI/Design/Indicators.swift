import SwiftUI

/// Byte progress. The arc length is the fraction the job reported. It does not spin.
struct LogoProgressRing: View {
    var fraction: Double?
    var indeterminate: Bool
    var lineWidth: CGFloat = 2.5

    var body: some View {
        Group {
            if let fraction {
                ProgressView(value: min(1, max(0, fraction)))
            } else if indeterminate {
                ProgressView()
            } else {
                ProgressView(value: 0)
            }
        }
        .controlSize(.small)
    }
}

struct LayerStrip: View {
    var resident: Int?
    var streamed: Int?

    private let cap = 24

    var body: some View {
        HStack(spacing: 8) {
            capsules(count: resident, filled: true)
            capsules(count: streamed, filled: false)
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
    }

    private var label: String {
        "\(LiveNumber.count(resident)) resident · \(LiveNumber.count(streamed)) streamed"
    }

    @ViewBuilder
    private func capsules(count: Int?, filled: Bool) -> some View {
        if let count, count > 0 {
            let shown = min(count, cap)
            HStack(spacing: 2) {
                ForEach(0..<shown, id: \.self) { _ in
                    Capsule()
                        .strokeBorder(Color.secondary, lineWidth: filled ? 0 : 1)
                        .background(Capsule().fill(filled ? Color.secondary : Color.clear))
                        .frame(width: 5, height: 12)
                }
            }
        }
    }
}
