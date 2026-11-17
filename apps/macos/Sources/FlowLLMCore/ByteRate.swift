import Foundation

/// Bytes per second from the byte counts a job actually reported.
///
/// One sample is not a rate. The meter waits until two counts are at least
/// 0.4 seconds apart, then divides the difference by the time between them.
/// Nothing is extrapolated.
struct ByteRate: Equatable, Sendable {
    private struct Sample: Equatable, Sendable {
        var time: Date
        var bytes: Int64
    }

    private var samples: [Sample] = []

    mutating func observe(bytes: Int64, at time: Date) -> Double? {
        samples.append(Sample(time: time, bytes: bytes))
        samples.removeAll { time.timeIntervalSince($0.time) > 4 }
        guard let first = samples.first, let last = samples.last else { return nil }
        let elapsed = last.time.timeIntervalSince(first.time)
        guard elapsed >= 0.4, last.bytes >= first.bytes else { return nil }
        return Double(last.bytes - first.bytes) / elapsed
    }
}
