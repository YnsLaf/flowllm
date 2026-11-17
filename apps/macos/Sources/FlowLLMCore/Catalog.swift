import Foundation

struct Health: Equatable, Sendable {
    var ok: Bool
    var version: String

    static func decode(_ json: JSONText) -> Health {
        let ok = json.bool("ok") ?? true
        let version = json.string("version") ?? json.numberSpelling("version") ?? ""
        return Health(ok: ok, version: version)
    }
}

struct LocalModel: Equatable, Sendable, Identifiable {
    var path: String
    /// What `/v1/chat` accepts. The server calls this `ref`.
    var ref: String
    var id: String { path }
    var name: String
    var size: Int64?
    var sizeSpelling: String?
    var quant: String?
    var backend: String?
    var parameterCount: String?
    var reportedFit: String?

    var pickerTitle: String {
        name.isEmpty ? URL(fileURLWithPath: path).lastPathComponent : name
    }

    var sizeText: String {
        DisplayedBytes.text(spelling: sizeSpelling, bytes: size)
    }
}

struct RegistryModel: Equatable, Sendable, Identifiable {
    var repoID: String
    var id: String { repoID }
    var name: String
    var parameterCount: String?
    var quant: String?
    var downloadSize: Int64?
    var documentedSize: String?
    var remainingBytes: Int64?
    var needsDownload: Bool
    var targetPath: String?
    var reportedFit: String?
    var prepareSupported: Bool
    var prepareReason: String?
    var fake: Bool
    var kind: String?

    func residence(memoryTotal: Int64?) -> Residence {
        Residence.resolve(reported: reportedFit, byteSize: downloadSize, memoryTotal: memoryTotal)
    }

    /// Byte total from resolve, or the registry's own string. The string is
    /// never parsed into a byte count.
    var sizeText: String {
        if let downloadSize { return ByteFormat.string(from: downloadSize) }
        if let documentedSize, !documentedSize.isEmpty { return documentedSize }
        return "—"
    }

    var remainingText: String {
        remainingBytes.map { ByteFormat.string(from: $0) } ?? "—"
    }
}

struct ModelCatalog: Equatable, Sendable {
    var local: [LocalModel]
    var registry: [RegistryModel]

    static let empty = ModelCatalog(local: [], registry: [])

    static func decode(_ json: JSONText) -> ModelCatalog {
        let root = unwrap(json)
        let local = array(root, names: ["local", "installed", "local_models", "models"]).compactMap(LocalModel.decode)
        let registry = array(root, names: ["registry", "remote", "catalog", "available"]).compactMap { try? RegistryModel.decode($0) }
        return ModelCatalog(local: local, registry: registry)
    }

    private static func unwrap(_ json: JSONText) -> JSONText {
        if let inner = json.key("catalog") ?? json.key("data"), case .object = inner {
            return inner
        }
        return json
    }

    private static func array(_ json: JSONText, names: [String]) -> [JSONText] {
        for name in names {
            if case .array(let values) = json.key(name) {
                return values
            }
        }
        return []
    }
}

extension LocalModel {
    static func decode(_ json: JSONText) -> LocalModel? {
        let path = json.string("path") ?? json.string("target_path") ?? json.string("location")
        guard let path, !path.isEmpty else { return nil }
        let name = json.string("name") ?? json.string("title") ?? URL(fileURLWithPath: path).lastPathComponent
        let (size, spelling) = JSONFields.bytes(json, names: ["size_bytes", "size", "bytes", "bytes_on_disk"])
        return LocalModel(
            path: path,
            ref: json.string("ref") ?? path,
            name: name,
            size: size,
            sizeSpelling: spelling,
            quant: JSONFields.text(json, names: ["quant", "quantization"]),
            backend: JSONFields.text(json, names: ["backend", "engine"]),
            parameterCount: JSONFields.countText(json),
            reportedFit: JSONFields.text(json, names: ["fit", "placement", "backend_fit"])
        )
    }
}

extension RegistryModel {
    static func decode(_ json: JSONText) throws -> RegistryModel {
        let root = json.key("model") ?? json.key("result") ?? json
        let repoID = JSONFields.text(root, names: ["id", "repo", "repo_id", "model_id"])
        guard let repoID, !repoID.isEmpty else {
            throw ClientError.decoding("The model id was missing.")
        }
        let (bytes, _) = JSONFields.bytes(root, names: ["download_bytes"])
        let (remaining, _) = JSONFields.bytes(root, names: ["remaining_bytes"])
        let documented = root.string("documented_size") ?? root.string("download_size")
        let needs = root.bool("needs_download") ?? root.bool("needsDownload") ?? true
        return RegistryModel(
            repoID: repoID,
            name: JSONFields.text(root, names: ["name", "title", "display_name"]) ?? repoID,
            parameterCount: JSONFields.countText(root),
            quant: JSONFields.text(root, names: ["quant", "quantization"]),
            downloadSize: bytes,
            documentedSize: documented,
            remainingBytes: remaining,
            needsDownload: needs,
            targetPath: JSONFields.text(root, names: ["target_path", "destination", "dest"]),
            reportedFit: JSONFields.text(root, names: ["fit", "placement", "backend_fit"]),
            prepareSupported: root.bool("prepare_supported") ?? false,
            prepareReason: root.string("prepare_reason"),
            fake: root.bool("fake") ?? false,
            kind: root.string("kind")
        )
    }

    func offer(memoryTotal: Int64?, diskFree: Int64?, prepare: PrepareChoice = .none) -> DownloadOffer {
        DownloadOffer(
            repoID: repoID,
            name: name,
            parameterCount: parameterCount,
            quant: quant,
            byteSize: downloadSize,
            sizeSpelling: downloadSize.map { String($0) },
            diskNeeded: remainingBytes,
            diskSpelling: nil,
            targetPath: targetPath,
            residence: residence(memoryTotal: memoryTotal),
            diskFree: diskFree,
            prepare: prepareSupported ? prepare : .none,
            needsDownload: needsDownload,
            documentedSize: documentedSize,
            prepareSupported: prepareSupported,
            prepareReason: prepareReason,
            fake: fake
        )
    }
}

enum JSONFields {
    static func text(_ json: JSONText, names: [String]) -> String? {
        for name in names {
            if let value = json.string(name), !value.isEmpty { return value }
            if let spelling = json.numberSpelling(name), !spelling.isEmpty { return spelling }
        }
        return nil
    }

    static func bytes(_ json: JSONText, names: [String]) -> (Int64?, String?) {
        for name in names {
            if let bytes = json.int64(name) {
                return (bytes, json.numberSpelling(name))
            }
            if let spelling = json.string(name), !spelling.isEmpty {
                return (nil, spelling)
            }
        }
        return (nil, nil)
    }

    static func countText(_ json: JSONText) -> String? {
        text(json, names: ["parameters", "parameter_count", "params", "n_params"])
    }
}

struct BackendStatus: Equatable, Sendable, Identifiable {
    var id: String
    var available: Bool?
    var reason: String?
}

struct SystemSnapshot: Equatable, Sendable {
    var chip: String?
    var memoryTotal: Int64?
    var memoryFree: Int64?
    var swapUsed: Int64?
    var memoryPressure: String?
    var thermal: String?
    var diskFree: Int64?
    var backends: [BackendStatus]

    static let empty = SystemSnapshot(
        chip: nil,
        memoryTotal: nil,
        memoryFree: nil,
        swapUsed: nil,
        memoryPressure: nil,
        thermal: nil,
        diskFree: nil,
        backends: []
    )

    static func decode(_ json: JSONText) -> SystemSnapshot {
        let memory = json.key("memory")
        let disk = json.key("disk")
        return SystemSnapshot(
            chip: JSONFields.text(json, names: ["chip", "processor", "cpu", "name"]),
            memoryTotal: firstInt(json, memory, names: ["memory_total_bytes", "memory_total", "total_memory", "ram_total", "total"]),
            memoryFree: firstInt(json, memory, names: ["memory_free_bytes", "memory_free", "free_memory", "ram_free", "free"]),
            swapUsed: firstInt(json, json.key("swap"), names: ["swap_used_bytes", "swap_used", "swap", "used"]),
            memoryPressure: JSONFields.text(json, names: ["memory_pressure", "pressure"]),
            thermal: thermalText(json.key("thermal_state") ?? json.key("thermal")),
            diskFree: firstInt(json, disk, names: ["disk_free_bytes", "disk_free", "free"]),
            backends: backends(json.key("backends") ?? json.key("available_backends"))
        )
    }

    /// An object is kept as JSON so a thermal reading is not renamed.
    private static func thermalText(_ node: JSONText?) -> String? {
        guard let node else { return nil }
        if case .null = node { return nil }
        if let text = node.stringValue { return text }
        return node.serialized()
    }

    private static func firstInt(_ json: JSONText, _ nested: JSONText?, names: [String]) -> Int64? {
        for name in names {
            if let value = json.int64(name) { return value }
            if let value = nested?.int64(name) { return value }
        }
        return nil
    }

    private static func backends(_ json: JSONText?) -> [BackendStatus] {
        guard let json else { return [] }
        switch json {
        case .array(let items):
            return items.compactMap(backend)
        case .object(let fields):
            return fields.map { field in
                switch field.value {
                case .bool(let available):
                    return BackendStatus(id: field.key, available: available, reason: nil)
                case .string(let reason):
                    return BackendStatus(id: field.key, available: false, reason: reason)
                case .object:
                    var status = backend(field.value) ?? BackendStatus(id: field.key, available: nil, reason: nil)
                    if status.id.isEmpty { status.id = field.key }
                    if status.id == field.key || JSONFields.text(field.value, names: ["id", "name", "backend"]) == nil {
                        status = BackendStatus(id: field.key, available: status.available, reason: status.reason)
                    }
                    return status
                default:
                    return BackendStatus(id: field.key, available: nil, reason: nil)
                }
            }
        default:
            return []
        }
    }

    private static func backend(_ json: JSONText) -> BackendStatus? {
        let id = JSONFields.text(json, names: ["id", "name", "backend"]) ?? ""
        guard !id.isEmpty else { return nil }
        let available = json.bool("available") ?? json.bool("ok") ?? json.bool("enabled")
        let reason = JSONFields.text(json, names: ["reason", "message", "detail"])
        return BackendStatus(id: id, available: available, reason: reason)
    }
}
