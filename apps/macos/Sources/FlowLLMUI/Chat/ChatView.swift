import FlowLLMCore
import SwiftUI

struct ChatView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var scheme
    var focus: FocusState<FocusField?>.Binding

    var body: some View {
        VStack(spacing: 0) {
            if let chat = model.selectedChat, !chat.messages.isEmpty {
                transcript(chat)
            } else {
                empty
            }
            StatsStrip()
            composer
        }
    }

    private func transcript(_ chat: Conversation) -> some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: Space.lg) {
                    ForEach(chat.messages) { message in
                        MessageRow(
                            message: message,
                            streaming: model.streaming && message.id == chat.messages.last?.id && message.role == "assistant",
                            phase: model.generationPhase,
                            onCopy: { Pasteboard.copy(message.content) },
                            onRegenerate: message.id == chat.messages.last?.id && message.role == "assistant" && !model.streaming
                                ? { Task { await model.regenerate() } }
                                : nil
                        )
                        .id(message.id)
                    }
                }
                .padding(.horizontal, Space.xl)
                .padding(.vertical, Space.lg)
                .frame(maxWidth: 820, alignment: .center)
                .frame(maxWidth: .infinity)
            }
            .onChange(of: chat.messages.last?.content) { _, _ in
                if let id = chat.messages.last?.id {
                    if reduceMotion {
                        proxy.scrollTo(id, anchor: .bottom)
                    } else {
                        withAnimation(.easeOut(duration: 0.18)) {
                            proxy.scrollTo(id, anchor: .bottom)
                        }
                    }
                }
            }
        }
    }

    private var empty: some View {
        VStack(spacing: Space.md) {
            Spacer()
            FlowMark()
                .frame(width: 88, height: 64)
            Wordmark(size: 22)
            Text("open models, ordinary hardware")
                .font(.system(size: 13))
                .foregroundStyle(.secondary)
            Text("stream layers  ·  keep what fits  ·  fetch only what fires")
                .font(.system(size: 12))
                .foregroundStyle(.tertiary)
            if model.catalog.local.isEmpty {
                Button("Choose a model") { model.section = .models }
                    .padding(.top, Space.xs)
            }
            Spacer()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var composer: some View {
        @Bindable var model = model
        return HStack(alignment: .bottom, spacing: Space.xs) {
            TextField("Message", text: $model.draft, axis: .vertical)
                .textFieldStyle(.plain)
                .font(.system(size: 14))
                .lineLimit(1...6)
                .focused(focus, equals: .composer)
                .onSubmit { Task { await model.send() } }
            Button {
                if model.streaming {
                    Task { await model.stop() }
                } else {
                    Task { await model.send() }
                }
            } label: {
                Image(systemName: model.streaming ? "stop.fill" : "arrow.up")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(scheme == .dark ? Color.black : Color.white)
                    .frame(width: 28, height: 28)
                    .background(Circle().fill(Theme.accent(scheme)))
            }
            .buttonStyle(.plain)
            .disabled(!model.streaming && (model.selectedModel.isEmpty || model.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty))
            .accessibilityLabel(model.streaming ? "Stop" : "Send")
            .keyboardShortcut(.return, modifiers: .command)
        }
        .padding(Space.sm)
        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Color.primary.opacity(0.08), lineWidth: 1))
        .padding(.horizontal, Space.lg)
        .padding(.bottom, Space.md)
        .padding(.top, Space.xs)
    }
}

struct MessageRow: View {
    var message: ChatTurn
    var streaming: Bool
    var phase: PhaseState?
    var onCopy: () -> Void
    var onRegenerate: (() -> Void)?
    @State private var hovered = false
    @State private var bannerStart = Date()
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        HStack(alignment: .top, spacing: Space.xs) {
            if message.role == "user" { Spacer(minLength: 80) }
            VStack(alignment: message.role == "user" ? .trailing : .leading, spacing: Space.xs) {
                bubble
                if hovered || streaming {
                    HStack(spacing: Space.xs) {
                        Button("Copy", action: onCopy)
                            .buttonStyle(.borderless)
                            .font(.system(size: 11))
                        if let onRegenerate {
                            Button("Regenerate", action: onRegenerate)
                                .buttonStyle(.borderless)
                                .font(.system(size: 11))
                        }
                    }
                }
            }
            if message.role != "user" { Spacer(minLength: 48) }
        }
        .onHover { hovered = $0 }
    }

    @ViewBuilder
    private var bubble: some View {
        if message.role == "user" {
            Text(message.content)
                .font(.system(size: 14))
                .textSelection(.enabled)
                .padding(.horizontal, Space.sm)
                .padding(.vertical, Space.xs)
                .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).stroke(Color.primary.opacity(0.08), lineWidth: 1))
        } else if message.content.isEmpty && streaming {
            VStack(alignment: .leading, spacing: Space.sm) {
                BlockBanner(started: bannerStart, playIntro: true)
                Text(phaseLabel)
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
            }
            .accessibilityLabel("Loading the model")
        } else {
            VStack(alignment: .leading, spacing: Space.xs) {
                MarkdownView(text: message.content)
                if streaming {
                    StreamTick()
                        .frame(width: 36, height: 14)
                }
            }
        }
    }

    private var phaseLabel: String {
        switch phase?.name {
        case "loading": "Loading"
        case "prefill": "Prefill"
        case "decode": "Decode"
        case let name?: name
        default: "Waiting"
        }
    }
}

/// A quiet pulse on the placeholder while tokens are arriving.
struct StreamTick: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: reduceMotion)) { timeline in
            FlowMark(barsOnly: true, highlight: reduceMotion ? nil : timeline.date.timeIntervalSinceReferenceDate)
        }
        .allowsHitTesting(false)
    }
}

struct StatsStrip: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        VStack(spacing: 0) {
            Hairline()
            HStack(spacing: Space.md) {
                StatChip(title: "tok/s", value: LiveNumber.tokensPerSecond(model.stats?.tokPerS))
                StatChip(title: "backend", value: model.stats?.backend ?? "—")
                LayerStrip(resident: model.stats?.layersResident, streamed: model.stats?.layersStreamed)
                StatChip(title: "prefetch", value: LiveNumber.decimal(model.stats?.prefetchHitRate, digits: 2))
                StatChip(title: "free", value: model.stats?.memoryFree.map { ByteFormat.string(from: $0) } ?? "—")
                StatChip(title: "thermal", value: model.system.thermal ?? "—")
                if model.stats?.fake == true || model.settings.fakeEngine {
                    Text("fake engine")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
                if let phase = model.generationPhase {
                    Text(phase.name)
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundStyle(.secondary)
                    if let progress = phase.progress {
                        ProgressFraction(fraction: progress)
                            .frame(width: 64)
                    }
                }
            }
            .padding(.horizontal, Space.lg)
            .padding(.vertical, Space.xs)
        }
    }
}

struct ProgressFraction: View {
    var fraction: Double
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        GeometryReader { geo in
            ZStack(alignment: .leading) {
                Capsule().fill(Color.primary.opacity(0.08))
                Capsule()
                    .fill(Theme.accent(scheme))
                    .frame(width: geo.size.width * min(1, max(0, fraction)))
            }
        }
        .frame(height: 3)
        .accessibilityLabel("Progress \(Int((min(1, max(0, fraction)) * 100).rounded())) percent")
    }
}
