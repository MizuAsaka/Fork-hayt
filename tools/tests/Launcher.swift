// swiftc apps/launcher/{RunConfig,Launch}.swift tools/tests/Launcher.swift -o target/test-launcher && target/test-launcher
import Foundation

@main
struct LauncherTests {
    static func peHeader(
        offset: Int = 0x80,
        machine: UInt16 = 0x8664,
        optionalSize: UInt16 = 0xf0,
        magic: UInt16 = 0x020b
    ) -> Data {
        var bytes = Data(count: max(offset + 24 + Int(optionalSize), 0x200))
        func put(_ v: UInt16, at i: Int) {
            bytes[i] = UInt8(v & 0xff)
            bytes[i + 1] = UInt8((v >> 8) & 0xff)
        }
        put(0x5a4d, at: 0)
        put(UInt16(offset), at: 0x3c)
        bytes.replaceSubrange(offset..<(offset + 4), with: [0x50, 0x45, 0, 0])
        put(machine, at: offset + 4)
        put(optionalSize, at: offset + 20)
        put(magic, at: offset + 24)
        return bytes
    }

    static func main() throws {
        // 1. Custom key validation
        precondition(Settings.validCustomKey("HAYT_OVERRIDE_2"))
        precondition(!Settings.validCustomKey("HAYT_BAD; echo"))
        precondition(!Settings.validCustomKey("PATH"))

        let fm = FileManager.default
        let temp = fm.temporaryDirectory.appendingPathComponent("hayt-launcher-test-" + UUID().uuidString)
        let repo = temp.appendingPathComponent("TestRepo")
        let cliDir = repo.appendingPathComponent("target/debug")
        try fm.createDirectory(at: cliDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: temp) }

        // Stub `hayt` CLI binary for process/problem checks
        let stubCli = cliDir.appendingPathComponent("hayt")
        try "#!/bin/sh\nprintf '%s\\n' \"$@\"\n".write(to: stubCli, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: stubCli.path)

        // 2. PE executable header validation (valid AMD64 PE32+ vs invalid PE32/ARM64/corrupt)
        let exe = temp.appendingPathComponent("Title.exe")
        try peHeader().write(to: exe)
        var settings = Settings(exe: exe.path, folder: temp.path)
        precondition(settings.problem(root: repo) == nil, "valid exe rejected: \(settings.problem(root: repo) ?? "")")

        let pe32 = temp.appendingPathComponent("pe32.exe")
        try peHeader(machine: 0x014c, optionalSize: 96, magic: 0x010b).write(to: pe32)
        var bad = settings
        bad.exe = pe32.path
        precondition(bad.problem(root: repo)?.contains("32-bit") == true)

        let armExe = temp.appendingPathComponent("arm64.exe")
        try peHeader(machine: 0xaa64).write(to: armExe)
        bad.exe = armExe.path
        precondition(bad.problem(root: repo)?.contains("ARM64") == true)

        let inside = repo.appendingPathComponent("inside.exe")
        try peHeader().write(to: inside)
        bad.exe = inside.path
        precondition(bad.problem(root: repo)?.contains("outside the Hayt folder") == true)

        // 3. ARM64-only runtime selection & declarative profile routing
        precondition(settings.wineArm64, "Hayt is ARM64-only")
        precondition(settings.arm64Translator == "crossarch")
        precondition(settings.selectedProfile == "default")
        precondition(settings.arguments == ["hayt", "run", "--profile", "default", exe.path])
        precondition(settings.environment["HAYT_WINE_ARM64"] == "1")
        precondition(settings.environment["HAYT_ARM64_TRANSLATOR"] == "crossarch")

        settings.values[runProfile.id] = "seriesx-1440p-rt"
        settings.values[wineRuntime.id] = "arm64-fex"
        precondition(settings.selectedProfile == "seriesx-1440p-rt")
        precondition(settings.arm64Translator == "fex")
        precondition(settings.arguments == ["hayt", "run", "--profile", "seriesx-1440p-rt", exe.path])
        precondition(settings.environment["HAYT_ARM64_TRANSLATOR"] == "fex")

        settings.values[wineRuntime.id] = "arm64-mast"
        precondition(settings.arm64Translator == "mast")
        precondition(settings.environment["HAYT_ARM64_TRANSLATOR"] == "mast")
        settings.values[wineRuntime.id] = "arm64-fex"

        // 4. Process invocation targets native `hayt` CLI binary
        let proc = settings.process(root: repo)
        precondition(proc.executableURL?.path == stubCli.path)
        precondition(proc.arguments == ["run", "--profile", "seriesx-1440p-rt", exe.path])
        precondition(proc.environment?["HAYT_REPO_ROOT"] == repo.path)
        precondition(proc.environment?["HAYT_GPU"] == "metal")

        // 5. ARM64 Wine + CrossArchitecture + bridge install detection
        let arm64Cache = temp.appendingPathComponent("arm64-cache")
        precondition(!Settings.arm64Installed(root: repo, cache: arm64Cache))
        let arm64Wine = arm64Cache.appendingPathComponent("target/wine-arm64")
        for exeRel in ["bin/wine", "lib/wine/aarch64-unix/wine.app/Contents/MacOS/wine"] {
            let f = arm64Wine.appendingPathComponent(exeRel)
            try fm.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
            try "#!/bin/sh\n".write(to: f, atomically: true, encoding: .utf8)
            try fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: f.path)
        }
        precondition(!Settings.arm64Installed(root: repo, cache: arm64Cache))
        for part in ["aarch64-windows/hayt_metal.dll", "aarch64-unix/hayt_metal.so"] {
            let f = repo.appendingPathComponent("target/metal-arm64/" + part)
            try fm.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: f)
        }
        precondition(Settings.arm64Installed(root: repo, cache: arm64Cache))
        precondition(!Settings.arm64CrossArchInstalled(root: repo, cache: arm64Cache))
        try fm.createDirectory(
            at: arm64Wine.appendingPathComponent("lib/external/CrossArchitecture.framework"),
            withIntermediateDirectories: true
        )
        for part in ["lib/wine/aarch64-unix/libcrossarchitecture.so", "lib/wine/aarch64-windows/libcrossarchitecture.dll"] {
            let f = arm64Wine.appendingPathComponent(part)
            try fm.createDirectory(at: f.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data().write(to: f)
        }
        precondition(Settings.arm64CrossArchInstalled(root: repo, cache: arm64Cache))

        // 6. Live RunConfigBridge JSON decode against real workspace profiles & hayt CLI
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        if RunConfigBridge.cliBinary(root: cwd) != nil {
            let resolved = RunConfigBridge.resolve(
                root: cwd,
                profile: "16gb-safe",
                hostOverride: "gpu=apple7,ram=16,macos=15,runtime=fex"
            )
            precondition(resolved != nil)
            precondition(resolved!.env["HAYT_METAL_GOVERNOR"] == "1")
            precondition(resolved!.env["HAYT_METAL_BOUNDS"] == "1")
            precondition(resolved!.env["HAYT_METALFX_FG"] == "0")
            precondition(resolved!.fallbacks.contains { $0.key == "HAYT_METALFX_FG" })
        }

        // 7. Visual polish & title quality composition into HAYT_TITLE_SET
        var gfx = Settings(exe: exe.path, folder: temp.path)
        gfx.values["HAYT_HAIR_BLUR"] = "0.35"
        gfx.values["HAYT_METALFX_UNCOVERED"] = "1"
        gfx.values["HAYT_TITLE_FIELD_reflection_quality"] = "2"
        gfx.values["HAYT_TITLE_FIELD_global_illumination_quality"] = "2"
        gfx.values["HAYT_TITLE_FIELD_rt_directional_shadows"] = "2"
        gfx.values["HAYT_TITLE_FIELD_water_res"] = "1024x512"
        let gfxEnv = gfx.environment
        precondition(gfxEnv["HAYT_HAIR_BLUR"] == "0.35")
        precondition(gfxEnv["HAYT_METALFX_UNCOVERED"] == "1")
        precondition(
            gfxEnv["HAYT_TITLE_SET"] == "global_illumination_quality=2,reflection_quality=2,rt_directional_shadows=2,water_reflection_res_x=1024,water_reflection_res_y=512",
            "unexpected HAYT_TITLE_SET: \(gfxEnv["HAYT_TITLE_SET"] ?? "nil")"
        )
        precondition(!gfxEnv.keys.contains { $0.hasPrefix("HAYT_TITLE_FIELD_") }, "synthetic key leaked")
        // Explicit Advanced HAYT_TITLE_SET merges and wins on duplicates
        gfx.extra["HAYT_TITLE_SET"] = "reflection_quality=1,sharpen_intensity=0.5"
        precondition(
            gfx.environment["HAYT_TITLE_SET"] == "global_illumination_quality=2,reflection_quality=1,rt_directional_shadows=2,sharpen_intensity=0.5,water_reflection_res_x=1024,water_reflection_res_y=512",
            "unexpected merged HAYT_TITLE_SET: \(gfx.environment["HAYT_TITLE_SET"] ?? "nil")"
        )

        print("Launcher tests passed (ARM64-only + RunConfig JSON)")
    }
}
