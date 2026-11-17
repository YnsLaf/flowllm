import Charts
import SwiftUI

struct ReportsView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        @Bindable var model = model
        HStack(spacing: 0) {
            List(selection: $model.selectedReportID) {
                if model.reports.isEmpty {
                    Text("No reports stored yet.")
                        .font(.system(size: 13))
                        .foregroundStyle(.secondary)
                }
                ForEach(model.reports) { report in
                    VStack(alignment: .leading, spacing: 4) {
                        Text(Reading.headline(model: report.model, id: report.id))
                            .font(.system(size: 13, weight: .semibold))
                            .lineLimit(2)
                        let when = Reading.when(report.date, fallbackID: report.id)
                        if !when.isEmpty {
                            Text(when)
                                .font(.system(size: 12))
                                .foregroundStyle(.secondary)
                        }
                    }
                    .padding(.vertical, 6)
                    .tag(report.id)
                }
            }
            .listStyle(.sidebar)
            .scrollContentBackground(.hidden)
            .frame(minWidth: 240, idealWidth: 280, maxWidth: 320)
            detail
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    @ViewBuilder
    private var detail: some View {
        if let report = model.reports.first(where: { $0.id == model.selectedReportID }) {
            ScrollView {
                ReportSummary(report: report)
                    .padding(Space.lg)
                    .frame(maxWidth: 860)
                    .frame(maxWidth: .infinity, alignment: .center)
            }
        } else {
            VStack(spacing: Space.md) {
                FlowMark()
                    .frame(width: 64, height: 64)
                Text(model.reports.isEmpty ? "No reports stored yet." : "Select a report.")
                    .font(.system(size: 18, weight: .semibold))
                Text("Charts are drawn only for a numeric series the file contains.")
                    .font(.system(size: 14))
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }
}

struct ReportSummary: View {
    var report: StoredReport
    @Environment(\.colorScheme) private var scheme
    @State private var seriesID: String?
    @State private var showJSON = false

    var body: some View {
        VStack(alignment: .leading, spacing: Space.lg) {
            VStack(alignment: .leading, spacing: Space.xs) {
                Text(Reading.headline(model: report.model, id: report.id))
                    .font(.system(size: 26, weight: .semibold))
                let when = Reading.when(report.date, fallbackID: report.id)
                if !when.isEmpty {
                    Text(when)
                        .font(.system(size: 14))
                        .foregroundStyle(.secondary)
                }
            }
            if !highlights.isEmpty {
                LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: Space.sm) {
                    ForEach(highlights) { leaf in
                        MaterialCard {
                            VStack(alignment: .leading, spacing: 4) {
                                Text(Reading.title(for: leaf.path))
                                    .font(.system(size: 12))
                                    .foregroundStyle(.secondary)
                                Text(Reading.value(path: leaf.path, spelling: leaf.spelling, number: leaf.value))
                                    .font(.system(size: 22, weight: .semibold))
                                    .minimumScaleFactor(0.7)
                                    .lineLimit(1)
                            }
                        }
                    }
                }
            }
            if !report.series.isEmpty {
                chart
            }
            DisclosureGroup(isExpanded: $showJSON) {
                Text(report.body.pretty())
                    .font(.system(size: 11, design: .monospaced))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.top, Space.sm)
            } label: {
                Text("Stored JSON")
                    .font(.system(size: 13, weight: .semibold))
            }
        }
    }

    private var highlights: [NumberLeaf] {
        let rows = report.scalars.filter { leaf in
            !leaf.path.split(separator: ".").contains { Int($0) != nil }
        }
        let preferred = rows.filter { leaf in
            let path = leaf.path.lowercased()
            return path.contains("tok") || path.contains("bytes") || path.contains("latency") || path.contains("score")
        }
        let chosen = preferred.isEmpty ? rows : preferred
        return Array(chosen.prefix(4))
    }

    private var chart: some View {
        let chosen = report.series.first { $0.id == seriesID } ?? report.series.first
        return MaterialCard {
            VStack(alignment: .leading, spacing: Space.sm) {
                if report.series.count > 1, let chosen {
                    Picker("Series", selection: Binding(
                        get: { seriesID ?? chosen.id },
                        set: { seriesID = $0 }
                    )) {
                        ForEach(report.series) { series in
                            Text(Reading.title(for: series.path)).tag(series.id)
                        }
                    }
                    .labelsHidden()
                    .controlSize(.large)
                }
                if let chosen {
                    Text(Reading.title(for: chosen.path))
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Chart(chosen.points) { point in
                        LineMark(
                            x: .value("Index", point.index),
                            y: .value(chosen.path, point.value)
                        )
                        .foregroundStyle(Theme.accent(scheme))
                        PointMark(
                            x: .value("Index", point.index),
                            y: .value(chosen.path, point.value)
                        )
                        .foregroundStyle(Theme.accent(scheme))
                    }
                    .chartYAxis { AxisMarks(position: .leading) }
                    .frame(height: 220)
                }
            }
        }
    }
}
