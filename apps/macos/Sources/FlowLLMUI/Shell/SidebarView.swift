import SwiftUI

struct SidebarView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        VStack(spacing: 0) {
            brand
            nav
            chats
            Spacer(minLength: Space.xs)
            DownloadFooter()
            settings
        }
        .padding(.bottom, Space.xs)
        .searchable(text: $model.chatQuery, placement: .sidebar, prompt: "Search chats")
    }

    private var brand: some View {
        HStack(spacing: Space.xs) {
            FlowMark()
                .frame(width: 28, height: 28)
            Wordmark(size: 14)
            Spacer()
        }
        .padding(.horizontal, Space.sm)
        .padding(.top, Space.sm)
        .padding(.bottom, Space.sm)
    }

    private var nav: some View {
        VStack(spacing: 2) {
            ForEach(AppSection.sidebar) { section in
                Button {
                    model.section = section
                } label: {
                    NavRow(title: section.title, symbol: section.symbol, selected: model.section == section)
                }
                .buttonStyle(PressStyle())
            }
        }
        .padding(.horizontal, Space.xs)
    }

    private var chats: some View {
        @Bindable var model = model
        return Group {
            if !model.visibleChats.isEmpty {
                Text("Recents")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, Space.md)
                    .padding(.top, Space.md)
                    .padding(.bottom, Space.xxs)
                ScrollView {
                    VStack(spacing: 2) {
                        ForEach(model.visibleChats) { chat in
                            Button {
                                model.selectedChatID = chat.id
                                model.section = .chat
                            } label: {
                                NavRow(
                                    title: chat.displayTitle,
                                    symbol: "bubble.left",
                                    selected: model.section == .chat && model.selectedChatID == chat.id
                                )
                            }
                            .buttonStyle(PressStyle())
                            .contextMenu {
                                Button("Rename") { model.renameTarget = chat.id }
                                Button("Delete", role: .destructive) { model.deleteTarget = chat.id }
                            }
                        }
                    }
                    .padding(.horizontal, Space.xs)
                }
                .frame(maxHeight: 220)
            }
        }
    }

    private var settings: some View {
        Button {
            model.section = .settings
        } label: {
            NavRow(title: "Settings", symbol: "gearshape", selected: model.section == .settings)
        }
        .buttonStyle(PressStyle())
        .padding(.horizontal, Space.xs)
        .padding(.top, Space.xs)
        .help("Settings (⌘,)")
    }
}

struct NavRow: View {
    var title: String
    var symbol: String
    var selected: Bool
    @State private var hovered = false

    var body: some View {
        HStack(spacing: Space.xs) {
            Image(systemName: symbol)
                .font(.system(size: 14, weight: .medium))
                .symbolRenderingMode(.hierarchical)
                .frame(width: 20)
            Text(title)
                .font(.system(size: 13, weight: selected ? .semibold : .regular))
                .lineLimit(1)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity, minHeight: 32, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(selected ? Color.primary.opacity(0.10) : (hovered ? Color.primary.opacity(0.05) : Color.clear))
        )
        .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .onHover { hovered = $0 }
    }
}
