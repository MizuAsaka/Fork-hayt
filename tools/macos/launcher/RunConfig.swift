import Foundation

/// Typed representation of `hayt config --effective --format json`.
struct EffectiveConfig: Decodable, Equatable {
    struct Host: Decodable, Equatable {
        let gpu_family: Int
        let ram_gb: Int
        let macos_major: Int
        let runtime: String
        let fsr4_installed: Bool
    }

    struct Fallback: Decodable, Equatable, Identifiable {
        let key: String
        let value: String
        let rule: String
        var id: String { "\(key)=\(value):\(rule)" }
    }

    struct Diagnostic: Decodable, Equatable, Identifiable {
        let severity: String
        let key: String
        let message: String
        var id: String { "\(severity):\(key):\(message)" }
    }

    let profile: String
    let intent_hash: String
    let effective_hash: String
    let manifest: String
    let host: Host
    let env: [String: String]
    let sources: [String: String]
    let fallbacks: [Fallback]
    let diagnostics: [Diagnostic]
}

/// Bridge between SwiftUI `Hayt.app` and the native Rust `hayt` CLI (`apps/hayt-cli`).
/// Ensures GUI previews and launches share one source of truth with zero duplicated defaults.
enum RunConfigBridge {
    /// Locate the compiled native macOS `hayt` CLI binary.
    static func cliBinary(root: URL) -> URL? {
        let fm = FileManager.default
        let candidates = [
            root.appendingPathComponent("target/release/hayt"),
            root.appendingPathComponent("target/debug/hayt"),
        ]
        for url in candidates where fm.isExecutableFile(atPath: url.path) {
            return url
        }
        return nil
    }

    /// Discover declarative TOML profiles in `<root>/profiles/*.toml`.
    static func availableProfiles(root: URL) -> [String] {
        let dir = root.appendingPathComponent("profiles")
        guard let items = try? FileManager.default.contentsOfDirectory(
            at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
        ) else {
            return ["default"]
        }
        let names = items
            .filter { $0.pathExtension == "toml" }
            .map { $0.deletingPathExtension().lastPathComponent }
            .sorted()
        return names.isEmpty ? ["default"] : names
    }

    /// Decode JSON output from `hayt config --effective --format json`.
    static func decode(_ data: Data) throws -> EffectiveConfig {
        try JSONDecoder().decode(EffectiveConfig.self, from: data)
    }

    /// Invoke `hayt config --effective --profile <name> --format json` and parse the result.
    static func resolve(
        root: URL,
        profile: String,
        overrides: [String: String] = [:],
        hostOverride: String? = nil
    ) -> EffectiveConfig? {
        guard let bin = cliBinary(root: root) else { return nil }
        let p = Process()
        p.currentDirectoryURL = root
        p.executableURL = bin
        var args = ["config", "--effective", "--profile", profile.isEmpty ? "default" : profile, "--format", "json"]
        if let host = hostOverride, !host.isEmpty {
            args += ["--host", host]
        }
        for (k, v) in overrides.sorted(by: { $0.key < $1.key }) where k.hasPrefix("HAYT_") && !v.isEmpty {
            args += ["--set", "\(k)=\(v)"]
        }
        p.arguments = args
        var env = ProcessInfo.processInfo.environment
        env["HAYT_REPO_ROOT"] = root.path
        p.environment = env
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        do {
            try p.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            guard !data.isEmpty else { return nil }
            return try decode(data)
        } catch {
            return nil
        }
    }
}
