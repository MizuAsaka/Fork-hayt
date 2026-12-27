# Hayt Roadmap

## Completed

- **ARM64-only Apple Silicon foundation & modular workspace:** Rosetta 2 and CrossOver paths removed; workspace split cleanly across `hayt-audio`, `hayt-input`, `hayt-metal-proto`, `hayt-metal-bridge`, `hayt-mast-bridge`, `hayt-deflate`, `hayt-replay`, `hayt-ultrawide`, `apps/hayt`, `apps/hayt-cli`, and `apps/launcher` (`Hayt.app`).
- **Direct-AIR 2.7 (`MTLB` v2.8) shader compiler:** Built-in SSA → Apple AIR 2.7 lowering in `crates/hayt-shader/src/emit/air/` reaching full coverage and retiring Apple's `libmetalirconverter` (MSC), the GPTK `.dmg` shader requirement, and the legacy DXIL emitter.
- **Post-MSC AGX & Metal 4 GPU optimizations:** Native 64-bit atomics, native `f16` / `superopt`, counted loops, typed fusion, first-lane optimization, TBDR `MTLStoreActionDontCare` lookahead, Metal 4 pass merge and compute lookahead, MetalFX direct output, occlusion queries, Settle Frame Generation, and M3/M4 simdgroup FSR 4 kernels.
- **External Mast Framework runtime (`arm64-mast`):** Dual-entry Metal bridge (`hayt_metal_mast.dll`), native ARM64 MBI helper (`hayt-mast-bridge`), automatic Team ID bridge signing, zero-signing detection for Mast 1.0.2+ external-bridge helpers, and `PTHREAD_YIELD_TO_ZERO=0` launch default.
- **Memory, configuration & UX polish:** RAM-tiered idle texture reclamation (`30s` on `<=24 GB`, `60s` on `>=36 GB`), Series S pool fitting, container deduplication, typed 6-layer `run_config.rs` with 7 `profiles/*.toml` and `BridgeConfig` ABI 41, decluttered SwiftUI `Hayt.app` with 1:1 Retina `F9` HUD, clean-room `tools/bench/` suite, and 4-tier CI + PR triage governance.

## Planned / In Progress

### 1. Exclusive Fullscreen & Display Mode Rewrite
- **Plan:** Implement on top of Hayt's `BridgeConfig` ABI 41 in an isolated feature branch, pass Tier 1–3 tests, and require live interleaved Tier 4 A/B gameplay and visual verification across windowed, borderless, fullscreen, HDR10, and Settle FG modes before merging.

### 2. Self-Hosted Apple Silicon GPU Runner (Tier 3 Live Metal + Tier 4 Nightly)
- GitHub-hosted `macos-latest` runners are virtualized and lack an AGX Metal GPU device; Tier 3 scripts compile and validate everything possible and cleanly skip GPU-dispatch assertions when `MTLCreateSystemDefaultDevice()` is nil.
- Adding an optional self-hosted Apple Silicon runner (M1/M2 + M4/M5) will execute full Metal GPU dispatch tests (`fg-settle`, `fg-settle-hud`, `mtl4-cmd`, `residency-partition`, `residency-teardown`, `visual-shot-roundtrip`) on every PR and nightly Tier 4 benchmarks.

### 3. Further Metal 4, Mast & ARM64 Optimizations
- Evaluate direct-indirect compute stability on Apple 9/10 with reproducible `hayt bench ab` passes.
- Migrate remaining read-only bridge tuning knobs off runtime `getenv()` calls into `BridgeConfig`.
- Track upstream Mast scheduler backoff for `Sleep(0)` / `SwitchToThread()` spin-polling (`metalsharp/mast#68`) to cut idle polling CPU burn under `PTHREAD_YIELD_TO_ZERO=0`.
- Publish signed and notarized `hayt` CLI + `Hayt.app` release artifacts via GitHub Actions release workflows.
