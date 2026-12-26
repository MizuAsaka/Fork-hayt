# Hayt

**Hayt** is a clean-room, GPL-3.0-or-later **ARM64/Metal** compatibility layer for Apple Silicon (M1–M5, Apple GPU families 7–10, 16 GB+ unified memory).

Hayt runs natively on Apple Silicon via **ARM64 Wine 12 + ARM64EC** (Apple `CrossArchitecture.framework` default, FEX-darwin optional) with a modular native Metal 3 / Metal 4 bridge, typed hardware-aware configuration, a single native macOS host CLI (`hayt`), a SwiftUI launcher (`Hayt.app`), and a clean-room benchmarking and 4-tier regression testing suite.

## Key Architecture Highlights

- **ARM64-Only Native Pipeline:** No Rosetta 2, x86_64 Wine shim layers, or external Apple Metal Shader Converter (`libmetalirconverter.dylib`) dependency. Built-in Direct-AIR 2.7 (`MTLB`) compilation, native `arm64` Metal bridge (`bridge/metal/`), native ARM64 Wine 12 host, and `arm64ec-pc-windows-msvc` runtime (`hayt-rt.exe`).
- **Unified Typed Configuration (`crates/hayt-core/src/run_config.rs`):**
  - 5-layer linear precedence (`Built-in Defaults → Declarative Profile → Hardware Policy → F10 settings.ini → Explicit CLI / Env Overrides`).
  - Deterministic `HardwarePolicy` covering Apple GPU families 7–10, 16 GB–64 GB+ unified memory tiers, and macOS 15/26/27+ safety clamps.
  - Declarative profiles under `profiles/*.toml` (`default`, `16gb-safe`, `series-s-1080p-rt`, `seriesx-1440p-rt`, `seriesx-1440p-high-rt`, `seriesx-4k-rt`, `bench-seriesx-1440p-nofg`).
  - Single-line `hayt-run:` startup manifest with `blake3` `intent=` and `effective=` hashes for reproducible bug reports and A/B runs.
  - Strict unknown-variable validation with Levenshtein typo suggestions (`--strict`, `--allow-var`).
- **Typed Rust ↔ Obj-C Bridge ABI (`BridgeConfig`, ABI 41):**
  - Shared `#[repr(C)]` configuration block (`crates/hayt-metal-proto/src/config.rs` ↔ `bridge/metal/bridge-config.h`) transmitted via `Call::Configure` and verified in CI by `tools/tests/bridge-abi-parity.sh`.
  - Modular Metal bridge headers (`bridge-{preamble,init,present,pipelines,submit,resources}.h`) with Settle Frame Generation, partitioned `MTLResidencySet`s, M3/M4 simdgroup FSR 4 kernels, opt-in Metal 4 present/stall controls, and native opt-in `visual-shot.h` frame capture.
- **Single Native Host CLI (`hayt`) & SwiftUI Launcher (`Hayt.app`):**
  - `hayt run`, `hayt config`, `hayt prewarm`, `hayt doctor`, `hayt bench`, `hayt test`.
  - `Hayt.app` resolves effective settings and diagnostics live via `hayt config --effective --format json`.
- **Clean-Room Standardized Benchmarking (`tools/bench/`):**
  - Speaks the generic `scenario.jsonl` benchmark protocol so user-supplied benchmark mod packs plug in externally via `--bench-dir` / `HAYT_BENCH_DIR` without committing third-party binaries or tracks.

## Quickstart (Apple Silicon macOS)

```bash
# 1. Guided ARM64 Wine 12 + ARM64EC + Metal bridge + CLI setup
./setup.sh

# 2. Verify host environment, ARM64 Wine, SDK, bridge, and contention checks
./target/release/hayt doctor

# 3. Inspect effective configuration for your Mac or simulate another Apple GPU family
./target/release/hayt config --effective --profile seriesx-1440p-rt --explain
./target/release/hayt config --effective --profile default --host gpu=apple7,ram=16,macos=26

# 4. Launch a title with a declarative profile
./target/release/hayt run --profile seriesx-1440p-rt "/path/to/title.exe"

# 5. Build and open the SwiftUI launcher (optional)
bash "./Build Launcher.command"
open Hayt.app
```

## Documentation

- [Configuration & HardwarePolicy Architecture](docs/config-architecture.md)
- [Clean-Room Benchmarking & Visual A/B Guide](docs/BENCHMARKING.md)
- [Contributing, Clean-Room Policy & 4-Tier Testing](CONTRIBUTING.md)
- [Roadmap & Deferred Work](docs/ROADMAP.md)
- [Asset Policy](docs/asset-policy.md)

## License & Attribution

Hayt is licensed under the **GNU General Public License v3.0 or later** ([LICENSE](LICENSE)). Upstream provenance and third-party copyright/license notices are documented in [NOTICE](NOTICE).
