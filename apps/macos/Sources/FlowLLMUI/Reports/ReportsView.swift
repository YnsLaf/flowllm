import Charts
import FlowLLMCore
import SwiftUI

struct ReportsView: View {
    @Environment(AppModel.self) private var model
    @Environment(\.colorScheme) private var scheme
    @State private var seriesID: String?

    var body: some View {
        @Bindable var model = model
        HSplitView {
            List(selection: $model.selectedReportID) {
                ForEach(model.reports) { report in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(report.model.isEmpty ? report.id : report.model)
                            .font(.system(size: 13))
                            .lineLimit(1)
                        Text(report.date.isEmpty ? report.id : report.date)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    .tag(report.id)
                    .padding(.vertical, 2)
                }
            }
            .listStyle(.inset)
            .frame(minWidth: 220, idealWidth: 260)
            detail
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    @ViewBuilder
    private var detail: some View {
        if let report = model.reports.first(where: { $0.id == model.selectedReportID }) {
            ScrollView {
                VStack(alignment: .leading, spacing: Space.lg) {
                    VStack(alignment: .leading, spacing: Space.xxs) {
                        Text(report.model.isEmpty ? "Report" : report.model)
                            .font(.system(size: 20, weight: .semibold))
                        Text(report.id)
                            .font(.system(size: 12, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .textSelection(.enabled)
                        if !report.date.isEmpty {
                            Text(report.date)
                                .font(.system(size: 12))
                                .foregroundStyle(.secondary)
                        }
                    }
                    if !report.series.isEmpty {
                        chart(report)
                    }
                    scalars(report)
                    Text("Stored JSON")
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Text(report.body.pretty())
                        .font(.system(size: 11, design: .monospaced))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(Space.sm)
                        .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                }
                .padding(Space.lg)
            }
        } else {
            VStack(spacing: Space.sm) {
                Spacer()
                FlowMark()
                    .frame(width: 64, height: 48)
                Text(model.reports.isEmpty ? "No reports stored yet." : "Select a report.")
                    .font(.system(size: 13))
                    .foregroundStyle(.secondary)
                Spacer()
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func chart(_ report: StoredReport) -> some View {
        let chosen = report.series.first { $0.id == seriesID } ?? report.series.first
        return VStack(alignment: .leading, spacing: Space.sm) {
            if report.series.count > 1, let chosen {
                Picker("Series", selection: Binding(
                    get: { seriesID ?? chosen.id },
                    set: { seriesID = $0 }
                )) {
                    ForEach(report.series) { series in
                        Text(series.path).tag(series.id)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 320)
            }
            if let chosen {
                Text(chosen.path)
                    .font(.system(size: 12, design: .monospaced))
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
                .chartYAxis {
                    AxisMarks(position: .leading)
                }
                .frame(height: 220)
                Text(chosen.points.map(\.spelling).joined(separator: "  "))
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        }
    }

    private func scalars(_ report: StoredReport) -> some View {
        let rows = report.scalars.filter { leaf in
            !leaf.path.split(separator: ".").contains { Int($0) != nil }
        }
        return VStack(alignment: .leading, spacing: Space.xs) {
            if rows.isEmpty {
                EmptyView()
            } else {
                ForEach(rows) { leaf in
                    HStack(alignment: .firstTextBaseline) {
                        Text(leaf.path)
                            .font(.system(size: 12))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(leaf.spelling)
                            .font(.system(size: 12, design: .monospaced))
                            .textSelection(.enabled)
                    }
                }
            }
        }
    }
}
