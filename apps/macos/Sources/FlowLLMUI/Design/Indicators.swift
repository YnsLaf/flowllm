import FlowLLMCore
import SwiftUI

/// Download and prepare progress. The arc length is the byte fraction.
/// It does not spin: a spinning stroke would be a stock indicator, and this
/// one has to be the mark plus the bytes the job reported.
struct LogoProgressRing: View {
    var fraction: Double?
    var indeterminate: Bool
    var lineWidth: CGFloat = 2.5
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: !indeterminate || reduceMotion)) { timeline in
            let time = timeline.date.timeIntervalSinceReferenceDate
            ZStack {
                Circle()
                    .stroke(Color.primary.opacity(0.10), lineWidth: lineWidth)
                if let fraction {
                    Circle()
                        .trim(from: 0, to: min(1, max(0, fraction)))
                        .stroke(Theme.accent(scheme), style: StrokeStyle(lineWidth: lineWidth, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                }
                FlowMark(highlight: indeterminate && !reduceMotion ? time : nil)
                    .padding(lineWidth + 3)
                if indeterminate && !reduceMotion {
                    settle(time: time)
                        .allowsHitTesting(false)
                }
            }
        }
    }

    /// Specks that clear left to right, the small form of the banner settle.
    private func settle(time: TimeInterval) -> some View {
        let phase = time.truncatingRemainder(dividingBy: 1.4) / 1.4
        return Canvas { context, size in
            for index in 0..<14 {
                let column = Double(index % 7) / 7
                guard column > phase else { continue }
                let x = size.width * (0.12 + 0.76 * Double(index % 7) / 6)
                let y = size.height * (0.18 + 0.64 * Double(index / 7) / 1)
                let rect = CGRect(x: x, y: y, width: 2, height: 2)
                context.fill(Path(ellipseIn: rect), with: .color(Theme.teal.opacity(0.35 + 0.4 * (column - phase))))
            }
        }
    }
}

struct LayerStrip: View {
    var resident: Int?
    var streamed: Int?
    @Environment(\.colorScheme) private var scheme

    private let cap = 24

    var body: some View {
        HStack(spacing: 8) {
            capsules(count: resident, filled: true)
            capsules(count: streamed, filled: false)
            Text(label)
                .font(.system(size: 11, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
    }

    private var label: String {
        let residentText = LiveNumber.count(resident)
        let streamedText = LiveNumber.count(streamed)
        return "\(residentText) resident · \(streamedText) streamed"
    }

    @ViewBuilder
    private func capsules(count: Int?, filled: Bool) -> some View {
        if let count, count > 0 {
            let shown = min(count, cap)
            HStack(spacing: 2) {
                ForEach(0..<shown, id: \.self) { _ in
                    Capsule()
                        .fill(filled ? Theme.accent(scheme) : Color.clear)
                        .overlay(Capsule().stroke(Theme.accent(scheme).opacity(filled ? 0 : 0.85), lineWidth: 1))
                        .frame(width: 5, height: 12)
                }
            }
        }
    }
}

struct StatChip: View {
    var title: String
    var value: String

    var body: some View {
        HStack(spacing: 4) {
            Text(title)
                .foregroundStyle(.tertiary)
            Text(value)
                .foregroundStyle(.primary)
        }
        .font(.system(size: 11, design: .monospaced))
        .lineLimit(1)
    }
}
