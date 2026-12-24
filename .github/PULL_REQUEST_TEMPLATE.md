## Summary
<!-- Describe what changed and why. -->

## Hardware & Run Manifest
- **Apple GPU family / chip / RAM / macOS:** <!-- e.g. Apple 9 (M4 Max, 64 GB, macOS 27) -->
- **Affected families:** <!-- e.g. Apple 7–10, or Apple 10 only -->
- **`hayt-run:` manifest:**
```text
<!-- Paste the hayt-run: line from `hayt config --effective` or session log -->
```

## Verification
- [ ] Tier 1 (`cargo xtask policy`, `cargo clippy`, `cargo test --workspace --exclude hayt-gpu`)
- [ ] Tier 2 (`hayt-core` `HostCaps` matrix & `hayt-shader` lowering tests)
- [ ] Tier 3 (`sh tools/tests/run-host.sh` on macOS)
- [ ] Tier 4 (`hayt bench ab` interleaved A/B + visual/flicker check, if performance or rendering changed)

### A/B Results (if applicable)
<!-- Paste Markdown output from `hayt bench ab` or `hayt bench score --compare`. -->

## Clean-Room & Policy Checklist
- [ ] Zero copyrighted game assets, binaries, shaders, hashes, retail build numbers, or screenshots included.
- [ ] Zero local user paths (`/Users/<name>/...`) leaked into tracked files.
- [ ] Any new `HAYT_*` environment variable is registered in `crates/hayt-core/src/run_config.rs` (and `BridgeConfig` if bridge-visible).
