#!/usr/bin/env python3
"""Pure-stdlib unit tests for Hayt's clean-room benchmark suite (`tools/bench/`).

Uses synthetic in-memory logs and fixture dicts only (zero game data or screenshots).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ab_pr  # noqa: E402
import score_log  # noqa: E402


SAMPLE_MANIFEST_A = (
    "hayt-run: profile=bench-seriesx-1440p-nofg intent=11223344 effective=aabbccdd | "
    "console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=0 hdr=0 | "
    "host=apple9/64g/macos27/arm64-crossarch | overrides=0 fallbacks=0 warnings=0"
)
SAMPLE_MANIFEST_B_MATCH = (
    "hayt-run: profile=bench-seriesx-1440p-nofg intent=11223344 effective=eeff0011 | "
    "console=series-x out=2560x1440 up=metalfx/balanced rays=1 fg=0 hdr=0 | "
    "host=apple9/64g/macos27/arm64-crossarch | overrides=1 fallbacks=0 warnings=0"
)
SAMPLE_MANIFEST_B_DRIFT = (
    "hayt-run: profile=bench-seriesx-1440p-nofg intent=deadbeef effective=eeff0011 | "
    "console=series-x out=1920x1080 up=metalfx/balanced rays=1 fg=0 hdr=0 | "
    "host=apple9/64g/macos27/arm64-crossarch | overrides=1 fallbacks=0 warnings=0"
)


class BenchManifestAndAbTests(unittest.TestCase):
    def test_parse_manifest_extracts_fields(self) -> None:
        log = f"2026-12-23T00:00:00Z INFO {SAMPLE_MANIFEST_A}\nother line\n"
        m = ab_pr.parse_manifest(log)
        self.assertIsNotNone(m)
        assert m is not None
        self.assertEqual(m.profile, "bench-seriesx-1440p-nofg")
        self.assertEqual(m.intent, "11223344")
        self.assertEqual(m.effective, "aabbccdd")
        self.assertEqual(m.host, "apple9/64g/macos27/arm64-crossarch")
        self.assertEqual(m.overrides, 0)
        self.assertEqual(m.fallbacks, 0)

    def test_ab_validation_accepts_matching_intent_and_rejects_drift(self) -> None:
        ma = ab_pr.parse_manifest(SAMPLE_MANIFEST_A)
        mb_ok = ab_pr.parse_manifest(SAMPLE_MANIFEST_B_MATCH)
        mb_bad = ab_pr.parse_manifest(SAMPLE_MANIFEST_B_DRIFT)
        self.assertEqual(ab_pr.validate_ab_manifests(ma, mb_ok), [])
        errs = ab_pr.validate_ab_manifests(ma, mb_bad)
        self.assertTrue(any("intent hash mismatch" in e for e in errs), errs)
        self.assertEqual(ab_pr.validate_ab_manifests(ma, mb_bad, allow_intent_diff=True), [])

    def test_regression_threshold_enforcement(self) -> None:
        baseline = {
            "max_gpu_errors": 0,
            "max_unmap_waits": 0,
            "max_hitches": 1,
            "min_fps_med": 33.0,
            "min_fps_p5": 31.0,
            "require_warm_cache": True,
        }
        good = {
            "gpu_errors": 0,
            "unmap_waits": 0,
            "hitches": 0,
            "fps_med": 34.2,
            "fps_p5": 32.6,
            "warm_cache": True,
        }
        self.assertEqual(ab_pr.check_regression_thresholds(good, baseline), [])

        regressed = {
            "gpu_errors": 1,
            "unmap_waits": 2,
            "hitches": 4,
            "fps_med": 29.5,
            "fps_p5": 25.0,
            "warm_cache": False,
        }
        fails = ab_pr.check_regression_thresholds(regressed, baseline)
        self.assertEqual(len(fails), 6, fails)

    def test_markdown_report_contains_deltas_and_manifests(self) -> None:
        ma = ab_pr.parse_manifest(SAMPLE_MANIFEST_A)
        mb = ab_pr.parse_manifest(SAMPLE_MANIFEST_B_MATCH)
        md = ab_pr.format_markdown_report(
            "main",
            "pr-test",
            [{"fps_med": 33.4, "gpu_ms": 31.8}],
            [{"fps_med": 34.2, "gpu_ms": 30.9}],
            ma,
            mb,
            [],
        )
        self.assertIn("+0.80", md)
        self.assertIn("intent=11223344", md)

    def test_score_log_slices_synthetic_pass_and_extracts_manifest(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hayt-bench-test-") as td:
            run_dir = Path(td)
            markers = [
                {"event": "pass", "name": "1", "qpc_ticks": 1000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:00Z"},
                {"event": "phase", "name": "flight", "qpc_ticks": 2000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:00Z"},
                {"event": "finish", "name": "flyover", "qpc_ticks": 22000, "qpc_hz": 1000, "wall_utc": "2026-12-23T01:00:20Z"},
            ]
            (run_dir / "phase-markers.json").write_text(json.dumps(markers), encoding="utf-8")
            log_lines = [
                f"2026-12-23T00:59:55Z INFO {SAMPLE_MANIFEST_A}",
                "2026-12-23T00:59:56Z hayt_metal: shader cache /tmp/cache (compiler=metal3.2, 8 shards read)",
                "2026-12-23T00:59:58Z INFO shaders from the cache and translated so far hits=1200 misses=3",
                "2026-12-23T01:00:08Z INFO metal frame summary frame=300 fps=34.2 frame_ms=29.2 gpu_ms=27.5 upload_ms=0.4 present_ms=0.2 worst_ms=33 hitches=0 gpu_errors=0 skipped=0",
                "2026-12-23T01:00:14Z INFO metal frame summary frame=500 fps=35.0 frame_ms=28.6 gpu_ms=26.9 upload_ms=0.3 present_ms=0.2 worst_ms=31 hitches=0 gpu_errors=0 skipped=0",
                "2026-12-23T01:00:15Z INFO metal cpu breakdown frame=500 sync_ms=0.1 sub_ms=1.1 p50_ms=28.5 p95_ms=30.2 p99_ms=31.0 max_ms=32.0 over_100ms=0",
            ]
            (run_dir / "hayt.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
            res = score_log.score_run(run_dir)
            self.assertEqual(res["manifest"], SAMPLE_MANIFEST_A)
            self.assertTrue(res["cache"]["warm"], res["cache"])
            self.assertEqual(res["overall"]["windows"], 2)
            self.assertAlmostEqual(res["overall"]["fps_med"], 34.6, places=2)
            self.assertEqual(res["overall"]["gpu_errors"], 0)
            self.assertEqual(res["overall"]["hitches"], 0)

    def test_ab_pr_dry_run_exits_zero(self) -> None:
        rc = ab_pr.main(["--dry-run", "--pairs", "2", "--profile", "bench-seriesx-1440p-nofg"])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
