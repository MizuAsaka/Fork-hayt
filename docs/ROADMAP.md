# Hayt Roadmap

## Completed in Initial Bootstrap (`v0.1.0`)

- Clean-room ARM64-only Apple Silicon foundation (Rosetta 2 / CrossOver paths removed; Native ARM64 Wine 12 + ARM64EC CrossArch/FEX).
- Modular ARM64 Metal 3 / Metal 4 bridge (`tools/metal/bridge/`) with Settle FG, `#633` one-way refusal latch fix, M3/M4 simdgroup FSR 4 kernels (`#607`), opt-in Metal 4 present/stall controls (`#617`), and native opt-in `visual-shot.h` capture.
- Full `#604` configuration overhaul: typed `run_config.rs`, Apple 7–10 / RAM / macOS `HardwarePolicy`, 7 declarative `profiles/*.toml`, `hayt-run:` startup manifest with `blake3` hashes, `shader_cache.rs` decoupling, and `BridgeConfig` ABI 41 with Rust ↔ Obj-C layout parity checks.
- Native host CLI (`hayt`) and ARM64-only SwiftUI launcher (`Hayt.app`) with live JSON config resolution, pre-flight fallback banner, and safe offline config import/export (`#506` + `#640`).
- Clean-room `tools/bench/` (`scenario.jsonl` protocol + interleaved A/B harness + visual/flicker tools) and `#488` CI + PR triage governance.

## Deferred / Post-Bootstrap Items

### 1. Exclusive Fullscreen / Display Mode Rewrite (Upstream PR `#615`)
- **Status:** Intentionally deferred from the initial bootstrap.
- **Reason:** Upstream `#615` touches +2,691 lines across 23 files, modifies Metal bridge ABI structs, and was explicitly marked *"No gameplay was run for this update"*.
- **Plan:** Rebase onto Hayt's `BridgeConfig` ABI 41 in an isolated feature branch, run Tier 1–3 tests, and require live interleaved Tier 4 A/B gameplay + visual verification (windowed, borderless, fullscreen, HDR10, and Settle FG) before merging.

### 2. Self-Hosted Apple Silicon GPU Runner (Tier 3 Live Metal + Tier 4 Nightly)
- GitHub-hosted `macos-latest` runners are virtualized and lack an AGX Metal GPU device; Tier 3 scripts compile and validate everything possible and cleanly skip GPU-dispatch assertions when `MTLCreateSystemDefaultDevice()` is nil.
- Adding an optional self-hosted Apple Silicon runner (M1/M2 + M4/M5) will run full Metal GPU dispatch tests (`fg-settle`, `fg-settle-hud`, `mtl4-cmd`, `residency-partition`, `residency-teardown`, `visual-shot-roundtrip`) on every PR.

### 3. Further Metal 4 & ARM64EC Optimizations
- Investigate direct-indirect compute stability on Apple 9/10 with reproducible `hayt bench ab` passes.
- Extend `BridgeConfig` coverage to migrate remaining read-only bridge tuning knobs off runtime `getenv()` calls.
- Package signed `hayt` CLI + `Hayt.app` release artifacts via GitHub Actions release workflows.
