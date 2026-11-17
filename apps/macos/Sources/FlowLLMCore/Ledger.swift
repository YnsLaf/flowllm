import Foundation

/// A download the user has already confirmed.
///
/// The engine process is a child of the app and dies on quit, so the job id
/// does not survive a restart. The ledger does. On the next launch the app
/// posts the same confirmed download again; Hugging Face continues a partial
/// file. A download that was never confirmed is not stored, and is not started.
struct DownloadRecord: Codable, Equatable, Sendable, Identifiable {
    var repoID: String
    var id: String { repoID }
    var name: String
    var confirmed: Bool
    var prepare: PrepareChoice
    var targetPath: String?
    var byteSize: Int64?
    var state: DownloadState
    var jobID: String?
    var updated: Date

    enum CodingKeys: String, CodingKey {
        case repoID, name, confirmed, prepare, targetPath, byteSize, state, jobID, updated
    }
}

enum DownloadState: String, Codable, Equatable, Sendable {
    case queued
    case running
    case finished
    case cancelled
    case failed
}

enum PrepareChoice: String, Codable, Equatable, Sendable, CaseIterable {
    case none
    case int4
    case int8

    var quant: String? {
        switch self {
        case .none: nil
        case .int4: "int4"
        case .int8: "int8"
        }
    }

    var title: String {
        switch self {
        case .none: "Off"
        case .int4: "int4"
        case .int8: "int8"
        }
    }
}

struct DownloadLedger: Equatable, Sendable {
    var records: [DownloadRecord]

    static func load(from url: URL) -> DownloadLedger {
        guard let data = try? Data(contentsOf: url) else {
            return DownloadLedger(records: [])
        }
        do {
            let records = try JSONDecoder().decode([DownloadRecord].self, from: data)
            return DownloadLedger(records: records)
        } catch {
            // A torn file must not crash the launch, and must not be parsed
            // as an empty ledger on every later launch either.
            let broken = url.appendingPathExtension("bad")
            try? FileManager.default.removeItem(at: broken)
            try? FileManager.default.moveItem(at: url, to: broken)
            return DownloadLedger(records: [])
        }
    }

    func save(to url: URL) throws {
        let directory = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let data = try JSONEncoder().encode(records)
        try data.write(to: url, options: .atomic)
    }

    mutating func upsert(_ record: DownloadRecord) {
        records.removeAll { $0.repoID == record.repoID }
        records.insert(record, at: 0)
    }

    /// Confirmed downloads that have not finished, oldest first.
    /// Cancelled and failed rows stay in the file so a restart does not
    /// treat them as still approved work.
    func pending() -> [DownloadRecord] {
        records
            .filter { $0.confirmed && ($0.state == .queued || $0.state == .running) }
            .sorted { $0.updated < $1.updated }
    }

    static var defaultURL: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        return base.appendingPathComponent("FlowLLM/downloads.json")
    }
}

/// What the confirmation sheet is allowed to approve.
///
/// The size is `download_bytes` from resolve, or, when that is null, the
/// registry string the server sent. A missing size stays unconfirmed.
/// `documented_size` is shown beside the byte count and is not added to it.
struct DownloadOffer: Equatable, Sendable, Identifiable {
    var repoID: String
    var id: String { repoID }
    var name: String
    var parameterCount: String?
    var quant: String?
    var byteSize: Int64?
    var sizeSpelling: String?
    var diskNeeded: Int64?
    var diskSpelling: String?
    var targetPath: String?
    var residence: Residence
    var diskFree: Int64?
    var prepare: PrepareChoice
    var needsDownload: Bool
    var documentedSize: String?
    var prepareSupported: Bool
    var prepareReason: String?
    var fake: Bool

    var canConfirm: Bool {
        guard needsDownload else { return false }
        if byteSize != nil { return true }
        if let documentedSize, !documentedSize.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return true
        }
        return false
    }

    var sizeText: String {
        if let byteSize { return ByteFormat.string(from: byteSize) }
        if let documentedSize, !documentedSize.isEmpty { return documentedSize }
        return "—"
    }

    var remainingText: String {
        diskNeeded.map { ByteFormat.string(from: $0) } ?? "—"
    }
}
