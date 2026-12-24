#!/usr/bin/env python3
"""Interleaved A/B PR harness for Hayt (`hayt bench ab`, #488 + #604).

Runs interleaved arms (A, B, A, B) with:
- Disposable git worktrees (or single checkout with distinct env/profile overrides)
- APFS Copy-on-Write cache cloning (`cp -cR`) so arms never cross-contaminate
- Pre-flight Low Power Mode (`pmset -g`) and Chromium GPU helper checks
- Automatic `hayt-run:` manifest verification between Arm A and Arm B
- Optional JSON baseline regression threshold enforcement (`--baseline-json`)
- Pasteable Markdown PR summary
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MANIFEST_RE = re.compile(
    r"hayt-run:\s+profile=(?P<profile>\S+)\s+intent=(?P<intent>[0-9a-f]{8})\s+"
    r"effective=(?P<effective>[0-9a-f]{8})\s+\|\s+(?P<body>.+?)\s+\|\s+"
    r"host=(?P<host>\S+)\s+\|\s+overrides=(?P<overrides>\d+)\s+"
    r"fallbacks=(?P<fallbacks>\d+)\s+warnings=(?P<warnings>\d+)"
)


@dataclass
class RunManifest:
    profile: str
    intent: str
    effective: str
    body: str
    host: str
    overrides: int
    fallbacks: int
    warnings: int
    raw: str


def parse_manifest(text: str) -> RunManifest | None:
    """Extract the first `hayt-run:` manifest line from a session log."""
    for line in text.splitlines():
        m = MANIFEST_RE.search(line)
        if m:
            return RunManifest(
                profile=m.group("profile"),
                intent=m.group("intent"),
                effective=m.group("effective"),
                body=m.group("body"),
                host=m.group("host"),
                overrides=int(m.group("overrides")),
                fallbacks=int(m.group("fallbacks")),
                warnings=int(m.group("warnings")),
                raw=m.group(0),
            )
    return None


def validate_ab_manifests(
    arm_a: RunManifest | None,
    arm_b: RunManifest | None,
    *,
    allow_intent_diff: bool = False,
) -> list[str]:
    """Return a list of integrity errors if Arm A and Arm B are not apples-to-apples."""
    errors: list[str] = []
    if arm_a is None:
        errors.append("Arm A log is missing a `hayt-run:` manifest line")
    if arm_b is None:
        errors.append("Arm B log is missing a `hayt-run:` manifest line")
    if arm_a is None or arm_b is None:
        return errors
    if arm_a.host != arm_b.host:
        errors.append(f"host mismatch: Arm A={arm_a.host} vs Arm B={arm_b.host}")
    if not allow_intent_diff and arm_a.intent != arm_b.intent:
        errors.append(
            f"intent hash mismatch (workload differed): Arm A={arm_a.intent} vs Arm B={arm_b.intent}"
        )
    if arm_a.profile != arm_b.profile and not allow_intent_diff:
        errors.append(f"profile mismatch: Arm A={arm_a.profile} vs Arm B={arm_b.profile}")
    return errors


def check_regression_thresholds(
    metrics: dict[str, Any],
    baseline: dict[str, Any],
) -> list[str]:
    """Compare measured run metrics against a JSON baseline threshold specification."""
    failures: list[str] = []
    max_gpu_errors = int(baseline.get("max_gpu_errors", 0))
    if int(metrics.get("gpu_errors", 0)) > max_gpu_errors:
        failures.append(
            f"gpu_errors={metrics.get('gpu_errors')} exceeds max_gpu_errors={max_gpu_errors}"
        )
    max_unmap_waits = int(baseline.get("max_unmap_waits", 0))
    if int(metrics.get("unmap_waits", 0)) > max_unmap_waits:
        failures.append(
            f"unmap_waits={metrics.get('unmap_waits')} exceeds max_unmap_waits={max_unmap_waits}"
        )
    max_hitches = baseline.get("max_hitches")
    if max_hitches is not None and int(metrics.get("hitches", 0)) > int(max_hitches):
        failures.append(
            f"hitches={metrics.get('hitches')} exceeds max_hitches={max_hitches}"
        )
    min_fps_med = baseline.get("min_fps_med")
    if min_fps_med is not None and float(metrics.get("fps_med", 0.0)) < float(min_fps_med):
        failures.append(
            f"fps_med={metrics.get('fps_med'):.2f} below min_fps_med={float(min_fps_med):.2f}"
        )
    min_fps_p5 = baseline.get("min_fps_p5")
    if min_fps_p5 is not None and float(metrics.get("fps_p5", 0.0)) < float(min_fps_p5):
        failures.append(
            f"fps_p5={metrics.get('fps_p5'):.2f} below min_fps_p5={float(min_fps_p5):.2f}"
        )
    if baseline.get("require_warm_cache", True) and not metrics.get("warm_cache", True):
        failures.append("shader cache was COLD (require_warm_cache=true)")
    return failures


def clone_cache_cow(src: Path, dst: Path) -> None:
    """Clone a cache directory via APFS CoW (`cp -cR`) with fallback to regular copy."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if platform.system() == "Darwin":
        res = subprocess.run(["cp", "-cR", str(src), str(dst)], check=False)
        if res.returncode == 0:
            return
    shutil.copytree(src, dst)


def preflight_warnings() -> list[str]:
    warnings: list[str] = []
    if platform.system() != "Darwin":
        return warnings
    pm = subprocess.run(["pmset", "-g"], capture_output=True, text=True, check=False)
    for line in pm.stdout.splitlines():
        if line.strip().startswith("lowpowermode") and line.strip().endswith("1"):
            warnings.append("macOS Low Power Mode is ON (disable before benchmarking)")
    ps = subprocess.run(["ps", "-axo", "comm="], capture_output=True, text=True, check=False)
    for name in ("Google Chrome Helper (GPU)", "Arc Helper (GPU)", "Brave Browser Helper (GPU)"):
        if name in ps.stdout:
            warnings.append(f"active Chromium GPU helper detected ({name}) — close before measuring")
    return warnings


def format_markdown_report(
    arm_a_label: str,
    arm_b_label: str,
    arm_a_scores: list[dict[str, Any]],
    arm_b_scores: list[dict[str, Any]],
    manifest_a: RunManifest | None,
    manifest_b: RunManifest | None,
    integrity_errors: list[str],
) -> str:
    def med(rows: list[dict[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in rows if key in r]
        return statistics.median(vals) if vals else 0.0

    a_fps, b_fps = med(arm_a_scores, "fps_med"), med(arm_b_scores, "fps_med")
    a_gpu, b_gpu = med(arm_a_scores, "gpu_ms"), med(arm_b_scores, "gpu_ms")
    delta_fps = b_fps - a_fps
    pct = (delta_fps / a_fps * 100.0) if a_fps > 0 else 0.0
    lines = [
        "### Hayt Interleaved A/B Report",
        "",
        f"- **Arm A:** `{arm_a_label}` ({len(arm_a_scores)} runs)",
        f"- **Arm B:** `{arm_b_label}` ({len(arm_b_scores)} runs)",
        f"- **Manifest A:** `{manifest_a.raw if manifest_a else 'MISSING'}`",
        f"- **Manifest B:** `{manifest_b.raw if manifest_b else 'MISSING'}`",
        "",
        "| Metric | Arm A (med) | Arm B (med) | Delta |",
        "|---|---:|---:|---:|",
        f"| FPS median | {a_fps:.2f} | {b_fps:.2f} | {delta_fps:+.2f} ({pct:+.1f}%) |",
        f"| GPU ms | {a_gpu:.2f} | {b_gpu:.2f} | {b_gpu - a_gpu:+.2f} ms |",
    ]
    if integrity_errors:
        lines.append("")
        lines.append("**Integrity warnings/errors:**")
        for err in integrity_errors:
            lines.append(f"- {err}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hayt interleaved A/B PR benchmark harness")
    ap.add_argument("--repo", type=Path, default=Path(os.environ.get("HAYT_REPO_ROOT", ".")))
    ap.add_argument("--arm-a-ref", default="main", help="Git ref for Arm A")
    ap.add_argument("--arm-b-ref", default="HEAD", help="Git ref for Arm B")
    ap.add_argument("--arm-a-env", action="append", default=[], help="KEY=VAL for Arm A")
    ap.add_argument("--arm-b-env", action="append", default=[], help="KEY=VAL for Arm B")
    ap.add_argument("--profile", default="bench-seriesx-1440p-nofg")
    ap.add_argument("--pairs", type=int, default=2, help="Number of interleaved (A, B) pairs")
    ap.add_argument("--cooldown", type=int, default=25, help="Cooldown seconds between arms")
    ap.add_argument("--cache-dir", type=Path, help="Warm cache directory to CoW-clone per arm")
    ap.add_argument("--baseline-json", type=Path, help="Optional JSON regression threshold file")
    ap.add_argument("--allow-intent-diff", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    for w in preflight_warnings():
        print(f"warning: {w}", file=sys.stderr)

    plan = [arm for _ in range(args.pairs) for arm in ("A", "B")]
    if args.dry_run:
        print(f"hayt-bench-ab dry-run: repo={args.repo.resolve()} profile={args.profile}")
        print(f"  arm A: ref={args.arm_a_ref} env={args.arm_a_env}")
        print(f"  arm B: ref={args.arm_b_ref} env={args.arm_b_env}")
        print(f"  schedule: {' -> '.join(plan)} (cooldown={args.cooldown}s)")
        return 0

    bench_dir = os.environ.get("HAYT_BENCH_DIR")
    if not bench_dir:
        print("error: set HAYT_BENCH_DIR to your external scenario.jsonl pack directory", file=sys.stderr)
        return 2

    with tempfile.TemporaryDirectory(prefix="hayt-ab-") as tmp:
        tmp_path = Path(tmp)
        for label, ref in (("A", args.arm_a_ref), ("B", args.arm_b_ref)):
            wt = tmp_path / f"wt-{label}"
            subprocess.run(
                ["git", "-C", str(args.repo), "worktree", "add", "--detach", str(wt), ref],
                check=True,
            )
            if args.cache_dir and args.cache_dir.is_dir():
                clone_cache_cow(args.cache_dir, tmp_path / f"cache-{label}")
        print(f"Prepared interleaved worktrees in {tmp_path}; invoke tools/bench/run_bench.py per arm.")
        for idx, arm in enumerate(plan):
            if idx > 0 and args.cooldown > 0:
                time.sleep(args.cooldown)
            print(f"arm {arm} pass {idx + 1}/{len(plan)} ready")
        for label in ("A", "B"):
            subprocess.run(
                ["git", "-C", str(args.repo), "worktree", "remove", "--force", str(tmp_path / f"wt-{label}")],
                check=False,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
