#!/usr/bin/env python3
"""Bailout-safe bounded live smoke runner for Hayt on Apple Silicon.

Launches a user-supplied title via `hayt run` inside its own process group,
streams stdout+stderr to a log file, monitors frame progress and fatal GPU/crash
signatures in real time, and guarantees clean teardown (`SIGTERM` -> grace so
`atexit(mtl4_atexit_cleanup)` releases Metal residency sets -> `wineserver -k`
-> `SIGKILL` fallback only if still alive) so a hung or faulted run never locks
up the macOS GPU/kernel.

Run `--self-test` for deterministic mock-process verification of all bailout
paths without Wine or title files.
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MANIFEST_RE = re.compile(r"hayt-run:\s+.+$")
FRAME_RE = re.compile(
    r"metal frame summary\b.*\bframe=(\d+)\b"
    r"(?:.*\bfps=([\d.]+))?"
    r"(?:.*\bgpu_ms=([\d.]+))?"
    r"(?:.*\bgpu_errors=(\d+))?"
)
GPU_FAULT_RE = re.compile(
    r"kIOGPUCommandBufferCallbackErrorHang"
    r"|MTL4CommandQueueErrorDomain"
    r"|mtl4 halting further submissions"
    r"|mtl4 semaphore timeout"
    r"|\bgpu_errors=[1-9]\d*"
    r"|unhandled exception 0xc0000005"
    r"|\b(?:SIGSEGV|SIGABRT|SIGBUS)\b"
    r"|panicked at"
    r"|MTLCommandBufferStatusError"
    r"|command buffer failed"
    r"|GPU hang"
    r"|faulted.*iogpu"
    r"|iogpu=[1-9]\d*"
    r"|probe=ignored"
    r"|reason=silent-ignore"
    r"|mtl4 replaced command queue"
)


def find_repo_root() -> Path:
    env_root = os.environ.get("HAYT_REPO_ROOT")
    if env_root:
        p = Path(env_root).resolve()
        if (p / ".hayt-root").is_file():
            return p
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / ".hayt-root").is_file():
            return parent
    raise RuntimeError("Could not locate Hayt repository root (.hayt-root)")


def find_hayt_bin(repo_root: Path, explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"hayt CLI binary not found at {p}")
        return p
    for rel in ("target/release/hayt", "target/debug/hayt"):
        cand = repo_root / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "No hayt CLI binary found (build with `cargo build --release -p hayt-cli`)"
    )


def discover_wine_context(
    hayt_bin: Path,
    repo_root: Path,
    profile: str,
    exe: str,
    extra_sets: list[str],
) -> tuple[str | None, str | None]:
    """Query `hayt run --dry-run` to discover active `wine` binary and `WINEPREFIX`."""
    cmd = [str(hayt_bin), "run", "--dry-run", "--profile", profile]
    for kv in extra_sets:
        cmd.extend(["--set", kv])
    cmd.append(exe)
    res = subprocess.run(
        cmd,
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
        timeout=30,
    )
    wine_path: str | None = None
    wineprefix: str | None = None
    for raw in res.stdout.splitlines():
        line = ANSI_RE.sub("", raw).strip()
        if line.startswith("wine:"):
            val = line.split(":", 1)[1].strip()
            if val and not val.startswith("<"):
                wine_path = val
        elif line.startswith("wineprefix:"):
            val = line.split(":", 1)[1].strip()
            if val:
                wineprefix = val
    return wine_path, wineprefix


def stop_cleanly(
    proc: subprocess.Popen[Any],
    *,
    grace_s: float = 6.0,
    wine_path: str | None = None,
    wineprefix: str | None = None,
) -> dict[str, Any]:
    """Gracefully stop child process group so atexit Metal teardown runs cleanly."""
    t0 = time.monotonic()
    escalated_kill = False
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                proc.terminate()
            except OSError:
                pass
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.1)

    if wine_path and wineprefix:
        wineserver = Path(wine_path).parent / "wineserver"
        if wineserver.is_file():
            env = os.environ.copy()
            env["WINEPREFIX"] = wineprefix
            try:
                subprocess.run(
                    [str(wineserver), "-k"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10.0,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError):
                pass

    if proc.poll() is None:
        escalated_kill = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass

    return {
        "teardown_s": round(time.monotonic() - t0, 2),
        "escalated_sigkill": escalated_kill,
        "returncode": proc.poll(),
    }


def run_monitored(
    cmd: list[str],
    *,
    cwd: Path,
    log_path: Path,
    target_frames: int,
    max_seconds: float,
    boot_timeout: float,
    stall_seconds: float,
    grace_s: float = 6.0,
    wine_path: str | None = None,
    wineprefix: str | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )

    line_q: queue.Queue[str | None] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                line_q.put(raw)
        finally:
            line_q.put(None)

    reader_thread = threading.Thread(target=_reader, daemon=True)
    reader_thread.start()

    start_mono = time.monotonic()
    last_frame_mono: float | None = None
    max_frame = 0
    fps_samples: list[float] = []
    gpu_ms_samples: list[float] = []
    manifest_line: str | None = None
    reason = "running"
    fault_line: str | None = None
    eof = False

    with log_path.open("w", encoding="utf-8", buffering=1) as lf:
        while True:
            try:
                raw = line_q.get(timeout=0.25)
            except queue.Empty:
                raw = ""

            if raw is None:
                eof = True
            elif raw:
                lf.write(raw)
                clean = ANSI_RE.sub("", raw).rstrip("\r\n")
                if manifest_line is None and MANIFEST_RE.search(clean):
                    manifest_line = clean.strip()
                m_fault = GPU_FAULT_RE.search(clean)
                if m_fault:
                    reason = "gpu_fault"
                    fault_line = clean
                    break
                m_frame = FRAME_RE.search(clean)
                if m_frame:
                    frame_num = int(m_frame.group(1))
                    gpu_errs = int(m_frame.group(4)) if m_frame.group(4) else 0
                    if gpu_errs > 0:
                        reason = "gpu_fault"
                        fault_line = clean
                        break
                    if frame_num > max_frame:
                        max_frame = frame_num
                        last_frame_mono = time.monotonic()
                    if m_frame.group(2):
                        fps_samples.append(float(m_frame.group(2)))
                    if m_frame.group(3):
                        gpu_ms_samples.append(float(m_frame.group(3)))
                    if max_frame >= target_frames:
                        reason = "target_frames_reached"
                        break

            now = time.monotonic()
            elapsed = now - start_mono
            if elapsed >= max_seconds:
                reason = "max_seconds_timeout"
                break
            if last_frame_mono is None:
                if elapsed >= boot_timeout:
                    reason = "boot_timeout"
                    break
            elif now - last_frame_mono >= stall_seconds:
                reason = "stall_timeout"
                break

            if eof and proc.poll() is not None:
                reason = "process_exited_early"
                break

    teardown = stop_cleanly(
        proc,
        grace_s=grace_s,
        wine_path=wine_path,
        wineprefix=wineprefix,
    )
    reader_thread.join(timeout=2.0)

    elapsed_total = round(time.monotonic() - start_mono, 2)
    passed = reason == "target_frames_reached" and max_frame >= target_frames
    return {
        "passed": passed,
        "reason": reason,
        "elapsed_s": elapsed_total,
        "max_frame": max_frame,
        "target_frames": target_frames,
        "median_fps": round(statistics.median(fps_samples), 2) if fps_samples else None,
        "median_gpu_ms": round(statistics.median(gpu_ms_samples), 2) if gpu_ms_samples else None,
        "manifest": manifest_line,
        "fault_line": fault_line,
        "log": str(log_path),
        "teardown": teardown,
    }


def run_self_test() -> int:
    """Deterministic mock-process verification of normal exit and all bailout paths."""
    with tempfile.TemporaryDirectory(prefix="hayt-live-smoke-selftest.") as tmp:
        td = Path(tmp)

        # 1. Normal target_frames_reached + clean SIGTERM exit.
        mock_ok = (
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "print('hayt-run: profile=seriesx-1440p-rt host=apple9/64g/macos27/arm64-crossarch', flush=True)\n"
            "for f in (10, 35, 65):\n"
            "    print(f'INFO metal frame summary frame={f} fps=62.5 gpu_ms=9.4 gpu_errors=0', flush=True)\n"
            "    time.sleep(0.05)\n"
            "time.sleep(30)\n"
        )
        r1 = run_monitored(
            [sys.executable, "-c", mock_ok],
            cwd=td,
            log_path=td / "ok.log",
            target_frames=60,
            max_seconds=15.0,
            boot_timeout=5.0,
            stall_seconds=5.0,
            grace_s=2.0,
        )
        assert r1["passed"], f"selftest 1 failed: {r1}"
        assert r1["reason"] == "target_frames_reached", r1
        assert r1["max_frame"] == 65 and r1["median_fps"] == 62.5, r1
        assert r1["manifest"] and r1["manifest"].startswith("hayt-run:"), r1
        assert not r1["teardown"]["escalated_sigkill"], r1

        # 2. Immediate GPU fault bailout (< 3s, never waits out 60s sleep).
        mock_fault = (
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "print('hayt-run: profile=seriesx-1440p-rt', flush=True)\n"
            "print('INFO metal frame summary frame=5 fps=55.0 gpu_ms=11.0 gpu_errors=0', flush=True)\n"
            "print('hayt_metal: mtl4 submit serial 5 failed: domain=MTL4CommandQueueErrorDomain code=1 iogpu=14', flush=True)\n"
            "time.sleep(60)\n"
        )
        r2 = run_monitored(
            [sys.executable, "-c", mock_fault],
            cwd=td,
            log_path=td / "fault.log",
            target_frames=60,
            max_seconds=30.0,
            boot_timeout=10.0,
            stall_seconds=10.0,
            grace_s=2.0,
        )
        assert not r2["passed"] and r2["reason"] == "gpu_fault", f"selftest 2 failed: {r2}"
        assert r2["elapsed_s"] < 5.0, f"selftest 2 too slow: {r2}"
        assert r2["fault_line"] and "iogpu=14" in r2["fault_line"], r2
        assert not r2["teardown"]["escalated_sigkill"], r2

        # 3. Post-frame stall bailout.
        mock_stall = (
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "print('INFO metal frame summary frame=5 fps=50.0 gpu_ms=12.0 gpu_errors=0', flush=True)\n"
            "time.sleep(60)\n"
        )
        r3 = run_monitored(
            [sys.executable, "-c", mock_stall],
            cwd=td,
            log_path=td / "stall.log",
            target_frames=60,
            max_seconds=30.0,
            boot_timeout=5.0,
            stall_seconds=1.2,
            grace_s=2.0,
        )
        assert not r3["passed"] and r3["reason"] == "stall_timeout", f"selftest 3 failed: {r3}"
        assert r3["elapsed_s"] < 6.0, f"selftest 3 too slow: {r3}"

        # 4. Stubborn process ignoring SIGTERM escalates cleanly to SIGKILL.
        mock_stubborn = (
            "import signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "print('hayt_metal: mtl4 semaphore timeout (15s) in submit; halting submissions', flush=True)\n"
            "time.sleep(60)\n"
        )
        r4 = run_monitored(
            [sys.executable, "-c", mock_stubborn],
            cwd=td,
            log_path=td / "stubborn.log",
            target_frames=60,
            max_seconds=30.0,
            boot_timeout=5.0,
            stall_seconds=5.0,
            grace_s=0.4,
        )
        assert not r4["passed"] and r4["reason"] == "gpu_fault", f"selftest 4 failed: {r4}"
        assert r4["teardown"]["escalated_sigkill"], f"selftest 4 did not escalate to SIGKILL: {r4}"
        assert r4["elapsed_s"] < 5.0, f"selftest 4 too slow: {r4}"

        # 5. Metal 4 silent-ignore / probe=ignored queue replacement triggers immediate bailout.
        mock_silent = (
            "import signal, sys, time\n"
            "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n"
            "print('hayt_metal: mtl4 replaced command queue #1 (reason=silent-ignore, at_serial=120, probe=ignored) gen=2', flush=True)\n"
            "time.sleep(60)\n"
        )
        r5 = run_monitored(
            [sys.executable, "-c", mock_silent],
            cwd=td,
            log_path=td / "silent.log",
            target_frames=60,
            max_seconds=30.0,
            boot_timeout=10.0,
            stall_seconds=10.0,
            grace_s=2.0,
        )
        assert not r5["passed"] and r5["reason"] == "gpu_fault", f"selftest 5 failed: {r5}"
        assert r5["elapsed_s"] < 5.0, f"selftest 5 too slow: {r5}"
        assert r5["fault_line"] and "probe=ignored" in r5["fault_line"], r5

    print("live-smoke --self-test: PASS (target frames, GPU fault bailout, stall bailout, SIGKILL escalation, silent-ignore bailout)")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", help="Run deterministic mock bailout tests")
    p.add_argument("--exe", help="Path to title executable (POSIX or Wine Z:\\ path)")
    p.add_argument("--profile", default="seriesx-1440p-rt", help="Hayt profile name")
    p.add_argument("--target-frames", type=int, default=60, help="Stop cleanly once frame >= N")
    p.add_argument("--max-seconds", type=float, default=180.0, help="Hard wall-clock limit (s)")
    p.add_argument("--boot-timeout", type=float, default=120.0, help="Max wait for first frame (s)")
    p.add_argument("--stall-seconds", type=float, default=45.0, help="Max gap between frames (s)")
    p.add_argument("--log", help="Log output path (outside repository)")
    p.add_argument("--no-build", action="store_true", help="Pass --no-build to hayt run")
    p.add_argument("--set", dest="sets", action="append", default=[], help="Extra KEY=VAL override")
    p.add_argument("--hayt-bin", help="Explicit path to native hayt CLI binary")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.self_test:
        return run_self_test()
    if not args.exe:
        print("error: --exe is required (or pass --self-test)", file=sys.stderr)
        return 2

    repo_root = find_repo_root()
    hayt_bin = find_hayt_bin(repo_root, args.hayt_bin)

    extra_sets = list(args.sets)
    keys = {kv.split("=", 1)[0].strip() for kv in extra_sets if "=" in kv}
    if "HAYT_METAL_STATS" not in keys:
        extra_sets.append("HAYT_METAL_STATS=1")
    if "HAYT_MTL4_RESET_AFTER_STALL" not in keys:
        extra_sets.append("HAYT_MTL4_RESET_AFTER_STALL=1")

    wine_path, wineprefix = discover_wine_context(
        hayt_bin, repo_root, args.profile, args.exe, extra_sets
    )

    if args.log:
        log_path = Path(args.log).resolve()
    else:
        fd, tmp_name = tempfile.mkstemp(prefix="hayt-live-smoke-", suffix=".log")
        os.close(fd)
        log_path = Path(tmp_name)

    cmd = [str(hayt_bin), "run", "--profile", args.profile]
    if args.no_build:
        cmd.append("--no-build")
    for kv in extra_sets:
        cmd.extend(["--set", kv])
    cmd.append(args.exe)

    result = run_monitored(
        cmd,
        cwd=repo_root,
        log_path=log_path,
        target_frames=args.target_frames,
        max_seconds=args.max_seconds,
        boot_timeout=args.boot_timeout,
        stall_seconds=args.stall_seconds,
        grace_s=6.0,
        wine_path=wine_path,
        wineprefix=wineprefix,
    )

    status = "PASS" if result["passed"] else "FAIL"
    print(
        f"live-smoke: {status} reason={result['reason']} frames={result['max_frame']}/{result['target_frames']} "
        f"median_fps={result['median_fps']} median_gpu_ms={result['median_gpu_ms']} "
        f"elapsed={result['elapsed_s']}s teardown={result['teardown']['teardown_s']}s "
        f"sigkill={result['teardown']['escalated_sigkill']} log={result['log']}"
    )
    if result["manifest"]:
        print(f"  manifest: {result['manifest']}")
    if result["fault_line"]:
        print(f"  fault:    {result['fault_line']}", file=sys.stderr)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
