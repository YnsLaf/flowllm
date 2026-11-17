import FlowLLMCore
import Foundation

extension AppModel {
    func refreshChats() async {
        guard let client else { return }
        do {
            conversations = try await client.listChats()
            if let selectedChatID, !conversations.contains(where: { $0.id == selectedChatID }) {
                self.selectedChatID = conversations.first?.id
            }
            chatError = nil
        } catch {
            chatError = error.localizedDescription
        }
    }

    func newChat() async {
        guard let client else { return }
        do {
            let chat = try await client.createChat(title: "New chat", model: selectedModel)
            conversations.insert(chat, at: 0)
            selectedChatID = chat.id
            section = .chat
            chatError = nil
        } catch {
            chatError = error.localizedDescription
        }
    }

    func renameChat(id: String, title: String) async {
        guard let client, var chat = conversations.first(where: { $0.id == id }) else { return }
        chat.title = title
        replace(chat)
        do {
            let saved = try await client.updateChat(chat)
            replace(saved)
        } catch {
            chatError = error.localizedDescription
        }
    }

    func deleteChat(id: String) async {
        guard let client else { return }
        conversations.removeAll { $0.id == id }
        if selectedChatID == id {
            selectedChatID = conversations.first?.id
        }
        do {
            try await client.deleteChat(id: id)
        } catch {
            chatError = error.localizedDescription
            await refreshChats()
        }
    }

    func send() async {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return }
        draft = ""
        await send(text: text)
    }

    func send(text: String) async {
        let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, !streaming, !selectedModel.isEmpty, let client else { return }
        if selectedChatID == nil {
            await newChat()
        }
        guard var chat = selectedChat else { return }
        chat.messages.append(ChatTurn(id: UUID().uuidString, role: "user", content: text))
        chat.model = selectedModel
        if chat.title == "New chat" || chat.title.isEmpty {
            chat.title = String(text.prefix(48))
        }
        let assistant = ChatTurn(id: UUID().uuidString, role: "assistant", content: "")
        chat.messages.append(assistant)
        replace(chat)
        streaming = true
        stats = nil
        generationPhase = nil
        chatError = nil
        activeChatID = nil
        let history = chat.messages.dropLast().map { ChatTurn(id: $0.id, role: $0.role, content: $0.content) }
        let request = ChatRequest(
            model: selectedModel,
            messages: history,
            maxTokens: settings.maxTokens,
            temperature: settings.temperature,
            backend: settings.backend.wireValue
        )
        let assistantID = assistant.id
        let chatID = chat.id
        streamTask = Task {
            do {
                for try await event in client.chat(request) {
                    if Task.isCancelled { break }
                    apply(event, chatID: chatID, assistantID: assistantID)
                }
            } catch is CancellationError {
            } catch {
                chatError = error.localizedDescription
            }
            streaming = false
            await persist(chatID)
        }
    }

    func stop() async {
        streamTask?.cancel()
        streaming = false
        if let activeChatID, let client {
            try? await client.cancelChat(id: activeChatID)
        }
        if let id = selectedChatID {
            await persist(id)
        }
    }

    func regenerate() async {
        guard var chat = selectedChat, !streaming else { return }
        if chat.messages.last?.role == "assistant" {
            chat.messages.removeLast()
        }
        guard let last = chat.messages.last, last.role == "user" else { return }
        let text = last.content
        chat.messages.removeLast()
        replace(chat)
        await send(text: text)
    }

    private func apply(_ event: ChatEvent, chatID: String, assistantID: String) {
        switch event {
        case .token(let text):
            appendToken(text, chatID: chatID, assistantID: assistantID)
        case .stats(let next):
            stats = next
            Task { await refreshSystemIfDue() }
        case .phase(let phase):
            generationPhase = phase
        case .meta(let id):
            activeChatID = id
        case .done:
            streaming = false
        case .error(let message):
            chatError = message
            streaming = false
        }
    }

    private func appendToken(_ text: String, chatID: String, assistantID: String) {
        guard var chat = conversations.first(where: { $0.id == chatID }),
              let index = chat.messages.firstIndex(where: { $0.id == assistantID }) else { return }
        chat.messages[index].content += text
        replace(chat)
    }

    private func persist(_ id: String) async {
        guard let client, let chat = conversations.first(where: { $0.id == id }) else { return }
        do {
            let saved = try await client.updateChat(chat)
            replace(saved)
        } catch {
            chatError = error.localizedDescription
        }
    }

    private func refreshSystemIfDue() async {
        let now = Date()
        guard now.timeIntervalSince(lastSystemRefresh) > 2 else { return }
        lastSystemRefresh = now
        await refreshSystem()
    }

    func replace(_ chat: Conversation) {
        if let index = conversations.firstIndex(where: { $0.id == chat.id }) {
            conversations[index] = chat
        } else {
            conversations.insert(chat, at: 0)
        }
    }
}
