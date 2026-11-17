import Charts
import SwiftUI

struct ReportsView: View {
    @Environment(AppModel.self) private var model

    var body: some View {
        @Bindable var model = model
        Table(model.reports, selection: $model.selectedReportID) {
            TableColumn("Report") { report in
                Text(Reading.headline(model: report.model, id: report.id))
            }
            TableColumn("When") { report in
                Text(Reading.when(report.date, fallbackID: report.id))
            }
        }
        .scrollContentBackground(.hidden)
        .frame(maxHeight: .infinity, alignment: .top)
        .navigationTitle("Reports")
        .flowSubtitle("Charts use only a numeric series stored in the file.")
        .inspector(isPresented: showingDetail) {
            if let report = model.reports.first(where: { $0.id == model.selectedReportID }) {
                ScrollView {
                    ReportBody(report: report)
                        .padding()
                }
                .inspectorColumnWidth(min: 280, ideal: 360, max: 480)
            } else {
                ContentUnavailableView("No report selected", systemImage: "chart.bar", description: Text("Stored reports show up in the table."))
            }
        }
        .overlay {
            if model.reports.isEmpty {
                ContentUnavailableView("No reports", systemImage: "chart.bar", description: Text("Nothing has been stored yet."))
            }
        }
    }

    private var showingDetail: Binding<Bool> {
        Binding(
            get: { model.selectedReportID != nil },
            set: { if !$0 { model.selectedReportID = nil } }
        )
    }
}

struct ReportBody: View {
    var report: StoredReport
    @State private var seriesID: String?
    @State private var showJSON = false

    var body: some View {
        VStack(alignment: .leading, spacing: Space.md) {
            Text(Reading.headline(model: report.model, id: report.id))
                .font(.title2)
            let when = Reading.when(report.date, fallbackID: report.id)
            if !when.isEmpty {
                Text(when)
                    .foregroundStyle(.secondary)
            }
            ForEach(highlights) { leaf in
                LabeledContent(Reading.title(for: leaf.path)) {
                    Text(Reading.value(path: leaf.path, spelling: leaf.spelling, number: leaf.value))
                        .textSelection(.enabled)
                }
            }
            if let chosen = report.series.first(where: { $0.id == seriesID }) ?? report.series.first {
                if report.series.count > 1 {
                    Picker("Series", selection: Binding(get: { seriesID ?? chosen.id }, set: { seriesID = $0 })) {
                        ForEach(report.series) { series in
                            Text(Reading.title(for: series.path)).tag(series.id)
                        }
                    }
                    .labelsHidden()
                }
                Chart(chosen.points) { point in
                    LineMark(x: .value("Index", point.index), y: .value(chosen.path, point.value))
                    PointMark(x: .value("Index", point.index), y: .value(chosen.path, point.value))
                }
                .foregroundStyle(Color.accentColor)
                .frame(height: 200)
            }
            DisclosureGroup("Stored JSON", isExpanded: $showJSON) {
                Text(report.body.pretty())
                    .font(.caption.monospaced())
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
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
        return Array((preferred.isEmpty ? rows : preferred).prefix(4))
    }
}
