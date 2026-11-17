import SwiftUI

struct SidebarView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme
    var focus: FocusState<FocusField?>.Binding

    var body: some View {
        @Bindable var model = model
        VStack(spacing: 0) {
            header
            sections
            Hairline()
            chatList
            DownloadFooter()
        }
        .searchable(text: $model.chatQuery, placement: .sidebar, prompt: "Search chats")
    }

    private var header: some View {
        HStack(spacing: Space.xs) {
            FlowMark()
                .frame(width: 28, height: 22)
            VStack(alignment: .leading, spacing: 0) {
                Wordmark(size: 14)
                Text("stream layers")
                    .font(.system(size: 10))
                    .foregroundStyle(.tertiary)
            }
            Spacer()
        }
        .padding(.horizontal, Space.sm)
        .padding(.top, Space.xs)
        .padding(.bottom, Space.sm)
    }

    private var sections: some View {
        VStack(spacing: 2) {
            ForEach(AppSection.allCases) { section in
                Button {
                    model.section = section
                } label: {
                    HStack(spacing: Space.xs) {
                        Image(systemName: section.symbol)
                            .frame(width: 16)
                        Text(section.title)
                            .font(.system(size: 13))
                        Spacer()
                    }
                    .padding(.horizontal, Space.xs)
                    .padding(.vertical, 5)
                    .background(
                        model.section == section ? Theme.accent(scheme).opacity(0.16) : Color.clear,
                        in: RoundedRectangle(cornerRadius: 6, style: .continuous)
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }
        .padding(.horizontal, Space.xs)
        .padding(.bottom, Space.xs)
    }

    private var chatList: some View {
        @Bindable var model = model
        return List(selection: $model.selectedChatID) {
            ForEach(model.visibleChats) { chat in
                Text(chat.displayTitle)
                    .font(.system(size: 13))
                    .lineLimit(1)
                    .tag(chat.id)
                    .contextMenu {
                        Button("Rename") { model.renameTarget = chat.id }
                        Button("Delete", role: .destructive) { model.deleteTarget = chat.id }
                    }
            }
        }
        .listStyle(.sidebar)
        .scrollContentBackground(.hidden)
        .onChange(of: model.selectedChatID) { _, _ in
            model.section = .chat
        }
    }
}
