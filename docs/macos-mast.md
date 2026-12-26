# Running Hayt on Mast Framework (Experimental)

Hayt includes experimental support for running its guest runtime (`hayt-rt.exe`, built as `x86_64-pc-windows-gnullvm`) under an externally installed **Mast Framework** (`mast.framework`) on Apple Silicon Macs running macOS 27+, bypassing Wine, `wineserver`, Rosetta 2, CrossArchitecture.framework, and FEX.

> **Status:** Experimental development branch (`feat/mast-runtime`). ARM64 Wine 12 + ARM64EC (`crossarch` / `fex`) remains the default runtime.

## Architecture & Clean-Room Licensing

- **External runtime:** Mast Framework is AGPL-3.0-only and is never vendored or linked into Hayt. Users install it separately.
- **Clean-room ABI boundary:** `bridge/metal/mast-abi.h` declares only minimal GPL-3.0-or-later C ABI structs matching Mast's public MBI ABI v1 layout (`mbi_bridge_entry`).
- **Dual-entry Metal bridge:** `tools/macos/build-metal-bridge.sh` builds a single native `arm64` library exporting both Wine's `__wine_unix_call_funcs` and Mast's `mbi_bridge_entry` (`hayt_metal_mast.dll` → `hayt_metal_call`), packaged under `<bridge_dir>/mast-bridges/hayt-metal/`.
- **In-process native calls:** When running under Mast (`HAYT_MAST=1`), `hayt-metal-bridge` invokes `hayt_metal_call(code, args)` directly on the same thread instead of going through `ntdll!__wine_unix_call`.
- **Environment forwarding:** `hayt run --runtime mast` forwards guest `HAYT_*` settings via Mast's `--env KEY=VAL` flags (before `hayt-rt.exe`), while passing `MAST_BRIDGE_FOLDER` and `HAYT_METAL_CACHE` in the host process environment so native bridges see them via `getenv()`.
- **Direct-AIR 2.7:** Shaders continue to compile directly from SSA IR to Apple AIR 2.7 (`MTLB` v2.8) with no MSC or GPTK dependency.

## Prerequisites

1. **Install Mast Framework** (signed prebuilt binary):
   ```sh
   brew install --cask metalsharp/tap/mast
   ```
   Or point Hayt at a custom checkout/bundle with `HAYT_MAST_DIR=/path/to/mast.framework`.

2. **Add the x86-64 Windows Rust target** (Mast does not run mixed ARM64EC binaries):
   ```sh
   rustup target add x86_64-pc-windows-gnullvm
   ```

3. **Verify detection:**
   ```sh
   cargo run -p hayt-cli -- doctor
   ```

## Launch

```sh
# Dry run (prints resolved manifest, drive mapping, and Mast bridge layout)
cargo run -p hayt-cli -- run --runtime mast --dry-run /path/to/title.exe

# Live launch
cargo run -p hayt-cli -- run --runtime mast --profile seriesx-1440p-rt /path/to/title.exe
```

## Drive Layout & Paths

Mast maps drives differently than Wine (there is no `Z:` drive):

| Drive | Contents |
|---|---|
| `E:` | Game folder passed via `mast run --in <game_dir>`; guest exe launched as `E:\<exe_name>` |
| `C:\hayt\saves` | Persistent saves and `controls.ini` inside the Mast container |
| `C:\hayt\cache` | Shader translation cache inside the Mast container |
| `HAYT_METAL_CACHE` | Optional POSIX path override passed to the native Metal bridge for archive/pipeline caching |

## Known Caveats to Test

- Multi-view `MapViewOfFile3` physical-page aliasing (`xmem`) across placeholder ranges.
- Static TLS slot-0 redirection inside Mast's PE/TEB loader.
- Audio pacing accuracy (Mast's audio engine period vs Hayt's 187.5 Hz / 5.33 ms mixer pacing).
- Fast-driving 1% lows and frame pacing vs ARM64 Wine 12 + CrossArchitecture.framework.
