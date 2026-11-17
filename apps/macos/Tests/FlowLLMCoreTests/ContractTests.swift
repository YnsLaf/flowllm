import XCTest
@testable import FlowLLMCore

final class ContractTests: XCTestCase {
    func testDownloadRefusesUntilConfirmed() {
        XCTAssertThrowsError(try APIRequest.download(id: "org/name", confirmed: false, prepare: .none)) { error in
            XCTAssertEqual(error as? ClientError, .notConfirmed)
        }
    }

    func testDownloadBodyCarriesConfirmedAndPrepare() throws {
        let plain = try APIRequest.download(id: "org/name", confirmed: true, prepare: .none)
        XCTAssertEqual(String(data: plain.body ?? Data(), encoding: .utf8), #"{"id":"org/name","confirmed":true,"prepare":false}"#)
        let prepared = try APIRequest.download(id: "org/name", confirmed: true, prepare: .int4)
        XCTAssertEqual(
            String(data: prepared.body ?? Data(), encoding: .utf8),
            #"{"id":"org/name","confirmed":true,"prepare":true,"quant":"int4"}"#
        )
        let request = try plain.urlRequest(base: URL(string: "http://127.0.0.1:9")!, token: "secret")
        XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer secret")
    }

    func testResolveKeepsRegistryTextOffTheByteCount() throws {
        let listed = try RegistryModel.decode(JSONText.parse(#"{"id":"org/file.gguf","download_size":"19.85 GB","needs_download":true}"#))
        XCTAssertNil(listed.downloadSize)
        XCTAssertEqual(listed.documentedSize, "19.85 GB")
        XCTAssertEqual(listed.sizeText, "19.85 GB")

        let resolved = try RegistryModel.decode(JSONText.parse(#"""
        {"id":"org/name","download_bytes":1000,"documented_size":"19.85 GB","remaining_bytes":600,"prepare_supported":true,"fake":false}
        """#))
        XCTAssertEqual(resolved.downloadSize, 1000)
        XCTAssertEqual(resolved.documentedSize, "19.85 GB")
        XCTAssertEqual(resolved.remainingBytes, 600)
        XCTAssertFalse(resolved.sizeText.contains("19.85"))
        let offer = resolved.offer(memoryTotal: 16, diskFree: 50)
        XCTAssertTrue(offer.canConfirm)
        XCTAssertEqual(offer.documentedSize, "19.85 GB")
        XCTAssertEqual(offer.byteSize, 1000)
    }

    func testOfferWithoutASizeCannotBeConfirmed() throws {
        let model = try RegistryModel.decode(JSONText.parse(#"{"id":"org/name","needs_download":true}"#))
        XCTAssertFalse(model.offer(memoryTotal: nil, diskFree: nil).canConfirm)
    }

    func testSystemUsesByteFieldsAndKeepsThermalJSON() throws {
        let system = SystemSnapshot.decode(try JSONText.parse(#"""
        {"chip":"Apple M5","memory_total_bytes":16,"memory_free_bytes":8,"swap_used_bytes":0,"disk_free_bytes":40,"thermal_state":{"source":"sysctl machdep.xcpm.cpu_thermal_level","value":0},"backends":[{"id":"native","available":true,"reason":null}]}
        """#))
        XCTAssertEqual(system.memoryTotal, 16)
        XCTAssertEqual(system.memoryFree, 8)
        XCTAssertEqual(system.diskFree, 40)
        XCTAssertEqual(system.thermal, #"{"source":"sysctl machdep.xcpm.cpu_thermal_level","value":0}"#)
        XCTAssertEqual(system.backends.first?.available, true)
        XCTAssertNil(system.backends.first?.reason)
    }

    func testProgressSpeedAndNullTokens() throws {
        let progress = JobEvent.decode(try JSONText.parse(#"""
        {"type":"progress","phase":"download","fraction":0.4,"label":"model.safetensors","bytes_done":400,"bytes_total":1000,"speed":250.0}
        """#))
        guard case .progress(let value) = progress else {
            return XCTFail("expected progress")
        }
        XCTAssertEqual(value.bytesDone, 400)
        XCTAssertEqual(value.bytesTotal, 1000)
        XCTAssertEqual(value.bytesPerSecond, 250)

        let stats = ChatEvent.decode(try JSONText.parse(#"{"type":"stats","tok_per_s":null,"backend":"fake","fake":true,"chat_id":"c"}"#))
        XCTAssertEqual(stats.first, .meta(chatID: "c"))
        guard case .stats(let parsed) = stats.last else {
            return XCTFail("expected stats")
        }
        XCTAssertNil(parsed.tokPerS)
        XCTAssertTrue(parsed.fake)
        XCTAssertEqual(LiveNumber.tokensPerSecond(parsed.tokPerS), "—")
    }

    func testReadyLineSkipsNoise() {
        XCTAssertNil(ReadyLine.parse("loading"))
        let ready = ReadyLine.parse(#"{"port":53117,"version":"0.2.0"}"#)
        XCTAssertEqual(ready, ReadyInfo(port: 53117, version: "0.2.0"))
    }

    func testServeArgumentsKeepTheBannerOffStdinClean() {
        let args = ServeCommand.arguments(token: "abc", fakeEngine: true)
        XCTAssertEqual(args, ["-m", "flowllm", "serve", "--no-banner", "--port", "0", "--token", "abc", "--fake-engine"])
        XCTAssertTrue(ServeCommand.display(python: "python", fakeEngine: true).contains("<redacted>"))
        XCTAssertFalse(ServeCommand.display(python: "python", fakeEngine: false).contains("abc"))
    }

    func testByteFormatMatchesTheTerminal() {
        XCTAssertEqual(ByteFormat.string(from: 0), "0 B")
        XCTAssertEqual(ByteFormat.string(from: 1536), "1.5 KB")
    }

    func testResidenceUsesTotalMemoryOnlyWhenTheServerIsSilent() {
        XCTAssertEqual(Residence.resolve(reported: "streamed", byteSize: 1, memoryTotal: 100), .streamed)
        XCTAssertEqual(Residence.resolve(reported: nil, byteSize: 20, memoryTotal: 16), .streamed)
        XCTAssertEqual(Residence.resolve(reported: nil, byteSize: 4, memoryTotal: 16), .resident)
        XCTAssertEqual(Residence.resolve(reported: nil, byteSize: nil, memoryTotal: 16), .unknown)
    }

    func testSpeedNeedsTwoSamples() {
        var meter = ByteRate()
        let start = Date(timeIntervalSince1970: 0)
        XCTAssertNil(meter.observe(bytes: 0, at: start))
        XCTAssertNil(meter.observe(bytes: 1000, at: start.addingTimeInterval(0.2)))
        let rate = meter.observe(bytes: 5_000_000, at: start.addingTimeInterval(1.2))
        XCTAssertEqual(rate ?? 0, 5_000_000 / 1.2, accuracy: 1)
    }

    func testLedgerResumesOnlyConfirmedWork() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("flowllm-ledger-\(UUID().uuidString).json")
        var ledger = DownloadLedger(records: [])
        ledger.upsert(DownloadRecord(
            repoID: "org/name",
            name: "name",
            confirmed: true,
            prepare: .int4,
            targetPath: nil,
            byteSize: 1000,
            state: .running,
            jobID: "job",
            updated: Date(timeIntervalSince1970: 10)
        ))
        ledger.upsert(DownloadRecord(
            repoID: "org/other",
            name: "other",
            confirmed: true,
            prepare: .none,
            targetPath: nil,
            byteSize: nil,
            state: .cancelled,
            jobID: nil,
            updated: Date(timeIntervalSince1970: 11)
        ))
        try ledger.save(to: url)
        let loaded = DownloadLedger.load(from: url)
        XCTAssertEqual(loaded.pending().map(\.repoID), ["org/name"])
        XCTAssertEqual(loaded.pending().first?.prepare, .int4)
    }

    func testMarkdownPullsOutFences() {
        let blocks = MarkdownBlocks.parse("Hello\n\n```swift\nlet x = 1\n```\n")
        XCTAssertEqual(blocks.count, 2)
        guard case .code(let language, let text) = blocks[1] else {
            return XCTFail("expected code")
        }
        XCTAssertEqual(language, "swift")
        XCTAssertEqual(text, "let x = 1")
    }

    func testNumberSpellingSurvivesAReport() throws {
        let json = try JSONText.parse(#"{"id":"r","model":"m","numbers":{"tokens_per_second":30.607}}"#)
        XCTAssertEqual(json.serialized(), #"{"id":"r","model":"m","numbers":{"tokens_per_second":30.607}}"#)
        let report = StoredReport.decode(json, fallback: "r")
        XCTAssertEqual(report?.scalars.first { $0.path == "numbers.tokens_per_second" }?.spelling, "30.607")
    }

    func testDefaultPythonAndFakeEngine() {
        let suite = "flowllm.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        let home = URL(fileURLWithPath: "/Users/younes")
        let settings = SettingsStore.load(defaults: defaults, home: home)
        XCTAssertEqual(settings.pythonPath, "/Users/younes/FlowLLM/repo/.venv/bin/python")
        XCTAssertTrue(settings.fakeEngine)
        defaults.set(false, forKey: SettingsStore.fakeEngineKey)
        XCTAssertFalse(SettingsStore.load(defaults: defaults, home: home).fakeEngine)
    }

    func testSSEIgnoresComments() {
        let payloads = SSEParser.payloads(in: ": keep-alive\ndata: {\"type\":\"done\"}\n\n")
        XCTAssertEqual(payloads, [#"{"type":"done"}"#])
    }
}
