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
            name: "FlowLLMKit",
            path: "Sources",
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .executableTarget(
            name: "FlowLLM",
            dependencies: ["FlowLLMKit"],
            path: "App",
            swiftSettings: [.swiftLanguageMode(.v6)]
        ),
        .testTarget(
            name: "FlowLLMCoreTests",
            dependencies: ["FlowLLMKit"],
            path: "Tests/FlowLLMCoreTests"
        ),
        .testTarget(
            name: "FlowLLMSnapshotTests",
            dependencies: ["FlowLLMKit"],
            path: "Tests/FlowLLMSnapshotTests"
        ),
    ]
)
