import FlowLLMCore
import Foundation
import Observation

@MainActor
@Observable
final class JobSession {
    var title: String
    var jobID: String?
    var fraction: Double?
    var bytesDone: Int64?
    var bytesTotal: Int64?
    var label: String = ""
    var rate: Double?
    var logs: [String] = []
    var result: JSONText?
    var error: String?
    var finished = false
    private var meter = ByteRate()

    init(title: String) {
        self.title = title
    }

    var indeterminate: Bool {
        !finished && bytesTotal == nil && fraction == nil
    }

    func apply(_ event: JobEvent, now: Date = Date()) {
        switch event {
        case .progress(let progress):
            if let label = progress.label, !label.isEmpty {
                self.label = label
            }
            if let done = progress.bytesDone { bytesDone = done }
            if let total = progress.bytesTotal { bytesTotal = total }
            if let done = bytesDone, let total = bytesTotal, total > 0 {
                fraction = min(1, max(0, Double(done) / Double(total)))
            } else if let fraction = progress.fraction {
                self.fraction = fraction
            }
            if let serverRate = progress.bytesPerSecond {
                rate = serverRate
            } else if let done = progress.bytesDone {
                rate = meter.observe(bytes: done, at: now)
            }
        case .log(let line):
            guard !line.isEmpty else { return }
            logs.append(line)
            if logs.count > 400 {
                logs.removeFirst(logs.count - 400)
            }
        case .result(let json):
            result = json
        case .done:
            finished = true
        case .error(let message):
            error = message
            finished = true
        }
    }

    var byteLine: String {
        switch (bytesDone, bytesTotal) {
        case let (done?, total?):
            "\(ByteFormat.string(from: done)) / \(ByteFormat.string(from: total))"
        case let (done?, nil):
            ByteFormat.string(from: done)
        default:
            "—"
        }
    }

    var rateLine: String {
        guard let rate, rate.isFinite, rate >= 0 else { return "—" }
        return ByteFormat.string(from: Int64(rate.rounded(.down))) + "/s"
    }

    func resetProgress(title: String) {
        self.title = title
        fraction = nil
        bytesDone = nil
        bytesTotal = nil
        label = ""
        rate = nil
        finished = false
        error = nil
        meter = ByteRate()
    }
}
