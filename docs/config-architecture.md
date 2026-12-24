# Configuration & HardwarePolicy Architecture

Hayt replaces scattered shell defaults and implicit environment sentinel flags with a single typed resolver in `crates/hayt-core/src/run_config.rs` shared by the host CLI (`hayt`), the SwiftUI launcher (`Hayt.app`), and the ARM64EC runtime (`hayt-rt.exe`).

## 5-Layer Linear Precedence

Every run resolves settings in deterministic order (later layers win, while safety clamps emit explicit fallback diagnostics):

1. **Built-in Defaults:** Registry defaults in `crates/hayt-core/src/run_config.rs`.
2. **Declarative Profile (`profiles/*.toml`):** Intent-oriented profiles (`default`, `16gb-safe`, `series-s-1080p-rt`, `seriesx-1440p-rt`, `seriesx-1440p-high-rt`, `seriesx-4k-rt`, `bench-seriesx-1440p-nofg`).
3. **Hardware Policy (`HardwarePolicy`):** Deterministic rules keyed by detected or simulated `HostCaps` (`gpu_family` 7–10, `ram_gb`, `macos_major`, `runtime`, `fsr4_installed`).
4. **F10 `settings.ini`:** Title-local user preferences when present.
5. **Explicit CLI / Environment Overrides:** `--output`, `--rays`, `--fg`, `--hdr`, `--runtime`, `--set KEY=VAL`, and `HAYT_*` environment variables.

## Apple Silicon HardwarePolicy Matrix (Families 7–10)

| Host Dimension | Policy Effect |
|---|---|
| **Apple 7–8 (M1 / M2)** | Disables Apple 9+/10-only paths (`HAYT_AGX_FAST_VALU=0`, `HAYT_METALFX_FG_PROJECT=0`), uses port FSR 4 kernels. |
| **Apple 9 (M3 / M4)** | Enables M3/M4 simdgroup FSR 4 kernels (`HAYT_FSR4_KERNELS=hayt`), async FG queue on macOS 26+, and Series X RT headroom on 24 GB+ Macs. |
| **Apple 10 (M5+)** | Enables Apple 10 hardware projection (`HAYT_METALFX_FG_PROJECT=1`) and native ML/tensor paths where configured. |
| **16 GB RAM** | Clamps DirectStorage memcache (`HAYT_DSTORAGE_MEMCACHE_MB=256`) and conservative Metal heap budgets. |
| **24–36 GB RAM** | Mid-tier memcache (`HAYT_DSTORAGE_MEMCACHE_MB=512`). |
| **48–64 GB+ RAM** | High-headroom memcache (`HAYT_DSTORAGE_MEMCACHE_MB=1024+`) and generous RT/heap budgets. |
| **macOS 15** | Clamps Metal 4 (`HAYT_METAL4_CMD=0`) and Frame Generation (`HAYT_METALFX_FG=0`) off with fallback diagnostics. |
| **macOS 26** | Applies `HAYT_METAL_MTL4_COMPILER=0` fallback (`fallback:macos26-mtl4-compiler-crash`) while keeping Metal 4 command queues active. |
| **macOS 27+** | Full Native ARM64 Wine 12 + Metal 4 compiler + CrossArchitecture.framework support. |

## Startup Manifest & Reproducibility Hashes

Every launch logs a single-line manifest:

```text
hayt-run: profile=seriesx-1440p-rt intent=31f108ec effective=692a9da9 | console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=1 hdr=0 | host=apple9/64g/macos27/arm64-crossarch | overrides=0 fallbacks=0 warnings=0
```

- `intent=` (`blake3`, 8 hex chars): hashes the user/profile workload intent. Two A/B arms must share the same `intent=` hash unless `--allow-intent-diff` is passed.
- `effective=` (`blake3`, 8 hex chars): hashes the full post-policy resolved configuration.

## Validation & Typos (`--strict` / `--allow-var`)

Inspect or validate any configuration without launching Wine:

```bash
hayt config profiles
hayt config --effective --profile seriesx-1440p-rt --explain
hayt config --effective --host gpu=apple7,ram=16,macos=26 --format json
hayt config --effective --strict --allow-var HAYT_EXPERIMENTAL_KNOB
```

Unknown `HAYT_*` variables produce a Levenshtein typo suggestion and fail under `--strict` unless explicitly opted in via `--allow-var` or `HAYT_ALLOW_UNKNOWN`.

## Shader Cache Decoupling & BridgeConfig ABI 41

- `crates/hayt-gpu/src/shader_cache.rs` keys cache buckets on explicit `SHADER_CACHE_FORMAT_VERSION` and `shader_option_bitmask()` rather than `include_bytes!("shader_cache.rs")`, avoiding spurious cache invalidations on unrelated edits.
- `BridgeConfig` (`crates/hayt-metal-proto/src/config.rs` ↔ `tools/metal/bridge/bridge-config.h`) defines 38 explicit `u64` fields (ABI 41) sent to the Metal bridge via `Call::Configure = 31` right after `Call::Init`. Exact struct size and field offsets are verified by `tools/tests/bridge-abi-parity.sh`.
