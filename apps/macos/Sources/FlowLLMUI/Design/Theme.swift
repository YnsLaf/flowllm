import SwiftUI

/// Grey surfaces, one teal. The teal is the mark's `#2EC4B6`; on a light
/// window the deeper `#1F6F78` from the same banner is used for controls so
/// the accent still reads on white.
enum Theme {
    static let teal = Color(red: 46.0 / 255, green: 196.0 / 255, blue: 182.0 / 255)
    static let tealDeep = Color(red: 31.0 / 255, green: 111.0 / 255, blue: 120.0 / 255)
    static let warn = Color(red: 224.0 / 255, green: 164.0 / 255, blue: 90.0 / 255)
    static let ink = Color(red: 242.0 / 255, green: 245.0 / 255, blue: 246.0 / 255)
    static let night = Color(red: 11.0 / 255, green: 15.0 / 255, blue: 16.0 / 255)
    static let noise = Color(red: 11.0 / 255, green: 46.0 / 255, blue: 49.0 / 255)

    static func accent(_ scheme: ColorScheme) -> Color {
        scheme == .dark ? teal : tealDeep
    }
}

enum Space {
    static let xxs: CGFloat = 4
    static let xs: CGFloat = 8
    static let sm: CGFloat = 12
    static let md: CGFloat = 16
    static let lg: CGFloat = 24
    static let xl: CGFloat = 32
    static let xxl: CGFloat = 40
}

struct Hairline: View {
    var vertical = false

    var body: some View {
        Rectangle()
            .fill(Color.primary.opacity(0.08))
            .frame(width: vertical ? 1 : nil, height: vertical ? nil : 1)
    }
}

enum Motion {
    static func gentle(_ reduce: Bool) -> Animation? {
        reduce ? nil : .easeOut(duration: 0.18)
    }
}
