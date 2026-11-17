import Foundation
import Observation

/// Owns the engine process and the screens that talk to it.
///
/// The process is `python -m flowllm serve` from the venv in Settings.
/// Downloads the user has confirmed are kept in Application Support so a
/// relaunch can post them again; the child process itself does not survive quit.
@MainActor
@Observable
public final class AppModel {
    var section: AppSection = .chat
    var phase: EnginePhase = .stopped
    var version = ""
    var engineError: String?
    var commandLine = ""
    var engineLog: [String] = []
    var settings: SettingsStore

    var conversations: [Conversation] = []
    var selectedChatID: String?
    var chatQuery = ""
    var draft = ""
    var streaming = false
    var stats: ChatStats?
    var generationPhase: PhaseState?
    var chatError: String?
    var selectedModel = ""
    var activeChatID: String?

    var catalog = ModelCatalog.empty
    var system = SystemSnapshot.empty
    var lookupText = ""
    var lookup: LookupState = .idle
    var downloadOffer: DownloadOffer?
    var downloads: [DownloadRecord] = []
    var downloadJob: JobSession?
    var libraryError: String?

    var reports: [StoredReport] = []
    var selectedReportID: String?

    var imagePrompt = ""
    var imageSteps = 20
    var imageSize = 1024
    var pendingWarning: PendingWarning?

    var benchModel = ""
    var benchTokens = ""
    var benchRepeats = ""
    var tuneModel = ""
    var selftestMode = "quick"
    var selftestSize = "14b"

    var toolJob: JobSession?
    var toolKind: ToolKind?
    var palettePresented = false
    var requestedFocus: FocusField?
    var renameTarget: String?
    var deleteTarget: String?

    private let engines = EngineSupervisor()
    var client: (any FlowLLMClient)?
    private var booted = false
    private var listenTask: Task<Void, Never>?
    var streamTask: Task<Void, Never>?
    var downloadTask: Task<Void, Never>?
    var cancelDownloadRequested = false
    var ledger: DownloadLedger
    let ledgerURL: URL
    var lastSystemRefresh = Date.distantPast
    var toolTask: Task<Void, Never>?
    private let launchesEngine: Bool

    public init(autostart: Bool = true, defaults: UserDefaults = .standard, ledgerURL: URL? = nil) {
        launchesEngine = autostart
        settings = SettingsStore.load(defaults: defaults)
        let url = ledgerURL ?? DownloadLedger.defaultURL
        self.ledgerURL = url
        ledger = DownloadLedger.load(from: url)
        downloads = ledger.records
        if autostart {
            boot()
        }
    }

    func boot() {
        guard launchesEngine, !booted else { return }
        booted = true
        commandLine = ServeCommand.display(python: settings.pythonURL.path, fakeEngine: settings.fakeEngine)
        listenTask = Task { [weak self] in
            guard let self else { return }
            for await event in await self.engines.events() {
                await self.handle(event)
            }
        }
        phase = .starting
        let python = settings.pythonURL
        let fake = settings.fakeEngine
        let models = settings.modelsPath
        Task { await engines.start(python: python, fakeEngine: fake, modelsPath: models) }
    }

    func restartEngine() {
        let python = settings.pythonURL
        let fake = settings.fakeEngine
        let models = settings.modelsPath
        commandLine = ServeCommand.display(python: python.path, fakeEngine: fake)
        phase = .starting
        engineError = nil
        client = nil
        Task {
            await engines.stop()
            await engines.start(python: python, fakeEngine: fake, modelsPath: models)
        }
    }

    func shutdownEngine() async {
        await engines.stop()
    }

    private func handle(_ event: EngineEvent) async {
        switch event {
        case .ready(let session):
            client = LiveClient(baseURL: session.baseURL, token: session.token)
            version = session.version
            phase = .ready
            engineError = nil
            await refreshAll()
            await pumpDownloads()
        case .log(let line):
            appendLog(line)
        case .failed(let message):
            phase = .failed
            engineError = message
            appendLog(message)
        }
    }

    private func appendLog(_ line: String) {
        engineLog.append(line)
        if engineLog.count > 200 {
            engineLog.removeFirst(engineLog.count - 200)
        }
    }

    func refreshAll() async {
        await refreshChats()
        await refreshModels(keeping: nil)
        await refreshSystem()
        await refreshReports()
    }

    func refreshSystem() async {
        guard let client else { return }
        do {
            system = try await client.system()
        } catch {
            libraryError = error.localizedDescription
        }
    }

    func refreshReports() async {
        guard let client else { return }
        do {
            reports = try await client.reports()
            if selectedReportID == nil {
                selectedReportID = reports.first?.id
            }
        } catch {
            libraryError = error.localizedDescription
        }
    }

    var visibleChats: [Conversation] {
        let query = chatQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return conversations }
        return conversations.filter { chat in
            chat.displayTitle.localizedCaseInsensitiveContains(query)
                || chat.messages.contains { $0.content.localizedCaseInsensitiveContains(query) }
        }
    }

    var selectedChat: Conversation? {
        conversations.first { $0.id == selectedChatID }
    }

    var reportedLocalBytes: String {
        let sizes = catalog.local.compactMap(\.size)
        guard !sizes.isEmpty else { return "—" }
        let sum = sizes.reduce(Int64(0), +)
        let partial = sizes.count == catalog.local.count ? "" : " reported"
        return ByteFormat.string(from: sum) + partial
    }

    /// Server memory, capped by the budget in Settings when the user set one.
    /// The system page still shows the server's own total.
    var memoryCeiling: Int64? {
        switch (system.memoryTotal, settings.memoryBudgetBytes) {
        case let (reported?, budget?):
            min(reported, budget)
        case let (reported?, nil):
            reported
        case let (nil, budget?):
            budget
        default:
            nil
        }
    }

    func residence(for model: RegistryModel) -> Residence {
        model.residence(memoryTotal: memoryCeiling)
    }

    func residence(for model: LocalModel) -> Residence {
        Residence.resolve(reported: model.reportedFit, byteSize: model.size, memoryTotal: memoryCeiling)
    }

    func saveSettings() {
        settings.save()
    }
}

enum ToolKind: String {
    case image
    case bench
    case tune
    case selftest
    case prepare
}

struct PendingWarning: Identifiable, Equatable {
    var id: String
    var title: String
    var message: String
    var confirm: String
    var kind: WarningKind
}

enum WarningKind: Equatable {
    case image
    case bench
    case tune
    case selftest
    case prepare(path: String, quant: String)
}
