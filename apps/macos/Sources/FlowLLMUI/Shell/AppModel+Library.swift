import Foundation

extension AppModel {
    func refreshModels(keeping path: String?) async {
        guard let client else { return }
        let optimistic = catalog.local
        do {
            var fresh = try await client.models()
            if let path, !fresh.local.contains(where: { $0.path == path }),
               let kept = optimistic.first(where: { $0.path == path }) {
                fresh.local.insert(kept, at: 0)
            }
            catalog = fresh
            if !selectedModel.isEmpty, !fresh.local.contains(where: { $0.path == selectedModel }), path == nil {
                selectedModel = ""
            }
            if selectedModel.isEmpty, fresh.local.contains(where: { $0.ref == settings.defaultModel }) {
                selectedModel = settings.defaultModel
            }
            libraryError = nil
        } catch {
            libraryError = error.localizedDescription
        }
    }

    func matchesRegistry(_ model: RegistryModel) -> Bool {
        let query = lookupText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return true }
        return model.repoID.localizedCaseInsensitiveContains(query) || model.name.localizedCaseInsensitiveContains(query)
    }

    func matchesLocal(_ model: LocalModel) -> Bool {
        let query = lookupText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return true }
        return model.path.localizedCaseInsensitiveContains(query)
            || model.name.localizedCaseInsensitiveContains(query)
            || (model.quant?.localizedCaseInsensitiveContains(query) ?? false)
    }

    func lookupModel() async {
        let id = lookupText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !id.isEmpty else { return }
        guard let client else {
            lookup = .failed("The engine is not running.")
            return
        }
        lookup = .loading
        do {
            lookup = .found(try await client.resolve(id: id))
        } catch {
            lookup = .failed(error.localizedDescription)
        }
    }

    func presentDownload(_ item: RegistryModel) async {
        guard let client else {
            libraryError = "The engine is not running."
            return
        }
        lookupText = item.repoID
        lookup = .loading
        do {
            let resolved = try await client.resolve(id: item.repoID)
            lookup = .found(resolved)
            var offer = resolved.offer(memoryTotal: memoryCeiling, diskFree: system.diskFree)
            if resolved.prepareSupported, settings.defaultPrepare != .none {
                offer.prepare = settings.defaultPrepare
            }
            downloadOffer = offer
            libraryError = nil
        } catch {
            lookup = .failed(error.localizedDescription)
            libraryError = error.localizedDescription
        }
    }

    func dismissOffer() {
        downloadOffer = nil
    }

    func confirmDownload(prepare: PrepareChoice) async {
        guard let offer = downloadOffer, offer.canConfirm else { return }
        downloadOffer = nil
        let record = DownloadRecord(
            repoID: offer.repoID,
            name: offer.name,
            confirmed: true,
            prepare: prepare,
            targetPath: offer.targetPath,
            byteSize: offer.byteSize,
            state: .queued,
            jobID: nil,
            updated: Date()
        )
        store(record)
        await pumpDownloads()
    }

    func pumpDownloads() async {
        guard downloadTask == nil else { return }
        guard let next = ledger.pending().first else { return }
        downloadTask = Task {
            await self.runDownload(next)
            self.downloadTask = nil
            await self.pumpDownloads()
        }
    }

    func cancelActiveDownload() async {
        cancelDownloadRequested = true
        guard let repo = downloadJobRepo, var record = ledger.records.first(where: { $0.repoID == repo }) else { return }
        record.state = .cancelled
        record.updated = Date()
        store(record)
        if let jobID = record.jobID, let client {
            try? await client.cancelJob(id: jobID)
        }
        downloadTask?.cancel()
        downloadJob?.error = "Cancelled."
        downloadJob?.finished = true
    }

    private var downloadJobRepo: String? {
        ledger.records.first { $0.state == .running }?.repoID
    }

    private func runDownload(_ incoming: DownloadRecord) async {
        guard let client else { return }
        var record = incoming
        record.state = .running
        record.updated = Date()
        store(record)
        let session = JobSession(title: "Downloading")
        downloadJob = session
        defer { cancelDownloadRequested = false }
        do {
            if let existing = record.jobID {
                let attached = try await consume(job: existing, session: session)
                if attached {
                    try await finishDownload(record: &record, session: session)
                    return
                }
                session.resetProgress(title: "Downloading")
            }
            let job = try await client.download(id: record.repoID, confirmed: true, prepare: record.prepare)
            record.jobID = job.id
            session.jobID = job.id
            store(record)
            _ = try await consume(job: job.id, session: session)
            try await finishDownload(record: &record, session: session)
        } catch is CancellationError {
            record.state = .cancelled
            store(record)
        } catch {
            record.state = .failed
            store(record)
            session.error = error.localizedDescription
            session.finished = true
        }
    }

    /// `false` when the old job id is already gone, so the caller posts again.
    func consume(job id: String, session: JobSession) async throws -> Bool {
        guard let client else { return false }
        var saw = false
        do {
            for try await event in client.jobEvents(id: id) {
                if Task.isCancelled || cancelDownloadRequested { throw CancellationError() }
                saw = true
                session.apply(event)
                if case .error = event { return true }
                if case .done = event { return true }
            }
            session.finished = true
            return true
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            if !saw { return false }
            session.error = error.localizedDescription
            session.finished = true
            return true
        }
    }

    private func finishDownload(record: inout DownloadRecord, session: JobSession) async throws {
        if cancelDownloadRequested { throw CancellationError() }
        if let error = session.error {
            record.state = .failed
            store(record)
            session.error = error
            return
        }
        let path = adoptedPath(from: session.result) ?? record.targetPath
        if let path {
            adopt(path: path, name: record.name, size: record.byteSize, quant: record.prepare == .none ? nil : record.prepare.quant)
            selectedModel = path
        }
        if let quant = record.prepare.quant {
            guard let client else { return }
            session.resetProgress(title: "Preparing \(quant)")
            let job = try await client.prepare(id: record.repoID, path: path, quant: quant)
            record.jobID = job.id
            store(record)
            _ = try await consume(job: job.id, session: session)
            if let prepared = adoptedPath(from: session.result) {
                adopt(path: prepared, name: record.name, size: nil, quant: quant)
                selectedModel = prepared
                record.targetPath = prepared
            }
            if session.error != nil {
                record.state = .failed
                store(record)
                await refreshModels(keeping: path)
                return
            }
        }
        record.state = .finished
        record.updated = Date()
        store(record)
        session.finished = true
        await refreshModels(keeping: record.targetPath)
        if let path = record.targetPath, catalog.local.contains(where: { $0.path == path }) {
            selectedModel = path
        }
    }

    private func adoptedPath(from result: JSONText?) -> String? {
        guard let result else { return nil }
        let nested = result.key("result") ?? result
        return JSONFields.text(nested, names: ["path", "target_path", "destination", "model_path"])
            ?? JSONFields.text(result, names: ["path", "target_path", "destination", "model_path"])
    }

    private func adopt(path: String, name: String, size: Int64?, quant: String?) {
        let model = LocalModel(
            path: path,
            ref: path,
            name: name,
            size: size,
            sizeSpelling: nil,
            quant: quant,
            backend: nil,
            parameterCount: nil,
            reportedFit: nil
        )
        catalog.local.removeAll { $0.path == path }
        catalog.local.insert(model, at: 0)
    }

    func presentPrepare(path: String, quant: String) {
        pendingWarning = PendingWarning(
            id: "prepare",
            title: "Prepare \(quant)",
            message: "This writes a sharded checkpoint for \(path). The extra disk it uses is reported by the job, not ahead of time.",
            confirm: "Prepare",
            kind: .prepare(path: path, quant: quant)
        )
    }

    func runPrepare(path: String, quant: String) async {
        guard let client else { return }
        guard toolTask == nil else {
            libraryError = "A job is already running."
            return
        }
        let session = JobSession(title: "Preparing \(quant)")
        toolJob = session
        toolKind = .prepare
        toolTask = Task {
            do {
                let job = try await client.prepare(id: nil, path: path, quant: quant)
                session.jobID = job.id
                _ = try await self.consume(job: job.id, session: session)
                if let prepared = self.adoptedPath(from: session.result) {
                    self.adopt(path: prepared, name: URL(fileURLWithPath: path).lastPathComponent, size: nil, quant: quant)
                    self.selectedModel = prepared
                }
                session.finished = true
                await self.refreshModels(keeping: path)
            } catch is CancellationError {
            } catch {
                session.error = error.localizedDescription
                session.finished = true
            }
            self.toolTask = nil
        }
    }

    private func store(_ record: DownloadRecord) {
        ledger.upsert(record)
        downloads = ledger.records
        try? ledger.save(to: ledgerURL)
    }

    var activeDownload: DownloadRecord? {
        ledger.records.first { $0.state == .running || $0.state == .queued }
    }
}
