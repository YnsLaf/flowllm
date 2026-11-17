import Foundation

struct NumberLeaf: Equatable, Sendable, Identifiable {
    var path: String
    var spelling: String
    var value: Double
    var id: String { path }
}

struct NumberSeries: Equatable, Sendable, Identifiable {
    var path: String
    var id: String { path }
    var points: [Point]

    struct Point: Equatable, Sendable, Identifiable {
        var index: Int
        var spelling: String
        var value: Double
        var id: Int { index }
    }
}

struct StoredReport: Equatable, Sendable, Identifiable {
    var id: String
    var date: String
    var model: String
    var body: JSONText
    var scalars: [NumberLeaf]
    var series: [NumberSeries]

    static func list(from json: JSONText) -> [StoredReport] {
        let items: [JSONText]
        if case .array(let values) = json {
            items = values
        } else if case .array(let values) = json.key("reports") ?? json.key("results") {
            items = values
        } else if case .object = json, json.string("id") != nil || json.string("report") != nil {
            items = [json]
        } else {
            items = []
        }
        return items.enumerated().compactMap { index, item in
            decode(item, fallback: "report-\(index)")
        }
    }

    static func decode(_ json: JSONText, fallback: String) -> StoredReport? {
        guard case .object = json else { return nil }
        let id = JSONFields.text(json, names: ["id", "report", "name"]) ?? fallback
        let date = JSONFields.text(json, names: ["date", "started", "created", "time"]) ?? ""
        let model = JSONFields.text(json, names: ["model", "label"]) ?? ""
        let walked = walk(json, path: "")
        return StoredReport(id: id, date: date, model: model, body: json, scalars: walked.scalars, series: walked.series)
    }

    private static func walk(_ json: JSONText, path: String) -> (scalars: [NumberLeaf], series: [NumberSeries]) {
        switch json {
        case .number(let spelling, let value):
            guard !path.isEmpty else { return ([], []) }
            return ([NumberLeaf(path: path, spelling: spelling, value: value)], [])
        case .array(let values):
            if let series = numberSeries(values, path: path) {
                return ([], [series])
            }
            let fromObjects = objectSeries(values, path: path)
            if !fromObjects.isEmpty {
                var scalars: [NumberLeaf] = []
                var series = fromObjects
                for (index, value) in values.enumerated() {
                    let nested = walk(value, path: path.isEmpty ? "\(index)" : "\(path).\(index)")
                    scalars.append(contentsOf: nested.scalars)
                    series.append(contentsOf: nested.series.filter { candidate in
                        !fromObjects.contains { $0.path == candidate.path }
                    })
                }
                return (scalars, series)
            }
            var scalars: [NumberLeaf] = []
            var series: [NumberSeries] = []
            for (index, value) in values.enumerated() {
                let nested = walk(value, path: path.isEmpty ? "\(index)" : "\(path).\(index)")
                scalars.append(contentsOf: nested.scalars)
                series.append(contentsOf: nested.series)
            }
            return (scalars, series)
        case .object(let fields):
            var scalars: [NumberLeaf] = []
            var series: [NumberSeries] = []
            for field in fields {
                let child = path.isEmpty ? field.key : "\(path).\(field.key)"
                let nested = walk(field.value, path: child)
                scalars.append(contentsOf: nested.scalars)
                series.append(contentsOf: nested.series)
            }
            return (scalars, series)
        default:
            return ([], [])
        }
    }

    private static func numberSeries(_ values: [JSONText], path: String) -> NumberSeries? {
        guard values.count >= 2 else { return nil }
        var points: [NumberSeries.Point] = []
        for (index, value) in values.enumerated() {
            if case .null = value { continue }
            guard let spelling = value.numberSpelling, let number = value.doubleValue else { return nil }
            points.append(NumberSeries.Point(index: index, spelling: spelling, value: number))
        }
        guard points.count >= 2 else { return nil }
        return NumberSeries(path: path.isEmpty ? "values" : path, points: points)
    }

    /// An array of objects that share a numeric key becomes one series per key.
    /// Nulls are omitted and the original index is kept, so a gap stays a gap.
    private static func objectSeries(_ values: [JSONText], path: String) -> [NumberSeries] {
        guard values.count >= 2, values.allSatisfy({ if case .object = $0 { return true }; return false }) else {
            return []
        }
        var keys: [String] = []
        for value in values {
            guard case .object(let fields) = value else { continue }
            for field in fields where field.value.doubleValue != nil && !keys.contains(field.key) {
                keys.append(field.key)
            }
        }
        return keys.compactMap { key in
            var points: [NumberSeries.Point] = []
            for (index, value) in values.enumerated() {
                guard let spelling = value.numberSpelling(key), let number = value.double(key) else { continue }
                points.append(NumberSeries.Point(index: index, spelling: spelling, value: number))
            }
            guard points.count >= 2 else { return nil }
            let seriesPath = path.isEmpty ? key : "\(path).\(key)"
            return NumberSeries(path: seriesPath, points: points)
        }
    }
}
