// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "FlowLLM",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "FlowLLM", targets: ["FlowLLM"]),
    ],
    targets: [
        .target(
            name: "FlowLLMCore",
            path: "Sources/FlowLLMCore",
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .executableTarget(
            name: "FlowLLM",
            dependencies: ["FlowLLMCore"],
            path: "Sources/FlowLLMUI",
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .testTarget(
            name: "FlowLLMCoreTests",
            dependencies: ["FlowLLMCore"],
            path: "Tests/FlowLLMCoreTests"
        ),
    ]
)
