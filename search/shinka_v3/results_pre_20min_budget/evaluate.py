"""
Shinka evaluator for shinka_v3.

Shinka invokes:
    python evaluate.py --program_path <patched_initial.py> --results_dir <subdir>

Behavior:
  * Shells out to runner.py in a subprocess with all 17 IBM benchmarks
    (ibm01..ibm04, ibm06..ibm18) for crash isolation. Per-evaluation hard
    wall is 600s (10 minutes); over budget => candidate is failed.
  * Reads runner's JSONL stdout: one record per benchmark plus a final
    summary line (`{"summary": true, ...}`).
  * Writes Shinka-shaped metrics.json + correct.json into <results_dir>.
    combined_score = -avg_proxy across benchmarks the candidate completed
    validly (no overlaps). Failed/invalid candidates land at FAILURE_SCORE.

We bypass shinka.core.run_shinka_eval intentionally — Shinka would import
the candidate in-process, defeating the C-extension crash isolation that
runner.py provides.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple


# Full 17-benchmark IBM suite (ICCAD04 has no ibm05).
ALL_BENCHMARKS = [
    "ibm01", "ibm02", "ibm03", "ibm04",
    "ibm06", "ibm07", "ibm08", "ibm09", "ibm10",
    "ibm11", "ibm12", "ibm13", "ibm14", "ibm15", "ibm16", "ibm17", "ibm18",
]

# Hard wall-clock cap for the runner subprocess. Strict per-iteration timeout
# the user requested; bad candidates eat this and we move on.
SUBPROCESS_TIMEOUT_S = 600

# Penalty score returned for any failure. Negative because higher = better;
# this guarantees a failing candidate ranks below any valid one.
FAILURE_SCORE = -1e6
# Penalty added for overlapping placements (per "valid" candidate that still
# managed to produce numbers). Lifted from smoke_test_2/3.
OVERLAP_PENALTY = 100.0


def _resolve_runner() -> Tuple[str, str]:
    """
    Find runner.py and the repo root.

    Shinka copies this file into <results_dir>/evaluate.py before running it,
    so __file__-relative lookups find the results dir, NOT the task dir. We
    rely on SHINKA_V3_TASK_DIR (set by run.sh) to point back to the task dir
    and walk up two levels for the repo root. Fall back to the directory next
    to this file (works when evaluate.py is invoked directly during local
    sanity checks).
    """
    task_dir = os.environ.get("SHINKA_V3_TASK_DIR")
    if not task_dir:
        task_dir = os.path.dirname(os.path.abspath(__file__))
    runner = os.path.join(task_dir, "runner.py")
    repo_root = os.path.abspath(os.path.join(task_dir, "..", ".."))
    return runner, repo_root


def _run_candidate(program_path: str) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], str]:
    """
    Run runner.py in a subprocess with all 17 benchmarks.
    Returns (summary_dict_or_none, per_benchmark_records, stderr_tail).

    Streaming read: we Popen the runner and read its stdout line-by-line so
    if we have to kill it on the 600s wall, the per-benchmark records it
    already emitted are PRESERVED. This is critical for shinka — instead
    of "timeout_600s with 0 records", a slow candidate now scores its
    partially-completed benchmarks (overlap penalty + n_valid<17 path) and
    feeds back richer signal to the next LLM proposal.
    """
    import time as _time
    import threading

    runner, repo_root = _resolve_runner()
    if not os.path.exists(runner):
        return None, [], (
            f"runner.py not found at {runner}. "
            "Set SHINKA_V3_TASK_DIR to the task directory."
        )

    bench_csv = ",".join(ALL_BENCHMARKS)

    summary: Optional[Dict[str, Any]] = None
    per_benchmark: List[Dict[str, Any]] = []
    stderr_chunks: List[str] = []

    try:
        proc = subprocess.Popen(
            [sys.executable, runner, program_path, bench_csv],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # line-buffered
            cwd=repo_root,
        )
    except Exception as exc:
        return (
            {"summary": True, "error": f"subprocess_failure: {exc}"},
            [],
            "",
        )

    # Drain stderr in a background thread so the runner doesn't block on a
    # full pipe if it spews tracebacks. We cap stored stderr at ~16 KB.
    def _drain_stderr() -> None:
        try:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_chunks.append(line)
                if sum(len(s) for s in stderr_chunks) > 16384:
                    # Drop the oldest chunks; keep the tail.
                    while sum(len(s) for s in stderr_chunks) > 16384:
                        stderr_chunks.pop(0)
        except Exception:
            pass

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()

    deadline = _time.monotonic() + SUBPROCESS_TIMEOUT_S
    timed_out = False
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if _time.monotonic() > deadline:
                timed_out = True
                break
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("summary"):
                summary = rec
            else:
                per_benchmark.append(rec)
        # Loop exits either on EOF (runner done) or at the wall.
    except Exception:
        # Treat read errors like a timeout — keep what we have.
        timed_out = True

    if timed_out or proc.poll() is None:
        # Wall-clock fired or we bailed out — kill the runner.
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        except Exception:
            pass
        timed_out = True
    else:
        # Normal exit — give the runner a moment to flush any final lines.
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    # Drain any remaining stdout (lines buffered after the loop exit) so we
    # don't lose a summary line emitted just before EOF.
    try:
        assert proc.stdout is not None
        leftover = proc.stdout.read() or ""
    except Exception:
        leftover = ""
    for line in leftover.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("summary"):
            summary = rec
        else:
            per_benchmark.append(rec)

    err_thread.join(timeout=1.0)
    stderr_tail = ("".join(stderr_chunks))[-2000:]

    if timed_out and summary is None:
        # We killed it before it emitted a summary, but we may still have
        # per-benchmark records. Synthesize a summary so the scorer can
        # award partial credit.
        valid = [r for r in per_benchmark if r.get("valid")]
        invalid = [r for r in per_benchmark
                   if "proxy_cost" in r and not r.get("valid")]
        errored = [r for r in per_benchmark if "error" in r]
        avg = (sum(r["proxy_cost"] for r in valid) / len(valid)) if valid else float("inf")
        summary = {
            "summary": True,
            "n_requested": len(ALL_BENCHMARKS),
            "n_valid": len(valid),
            "n_invalid": len(invalid),
            "n_errored": len(errored),
            "avg_proxy": avg,
            "total_runtime_s": sum(r.get("runtime_s", 0.0) for r in per_benchmark),
            "killed_at_wall_s": SUBPROCESS_TIMEOUT_S,
            "wall_timeout": True,
        }

    if summary is None:
        # Clean exit but no summary line — runner died before emitting it.
        summary = {
            "summary": True,
            "error": f"no_summary_runner_exit_{proc.returncode}",
        }

    return summary, per_benchmark, stderr_tail


def _build_outputs(
    summary: Optional[Dict[str, Any]],
    per_benchmark: List[Dict[str, Any]],
    stderr_tail: str,
) -> Tuple[Dict[str, Any], bool, Optional[str]]:
    """Translate runner output into (metrics_dict, correct_bool, error_msg)."""
    if summary is None:
        # Truly nothing came back.
        return (
            {
                "combined_score": FAILURE_SCORE,
                "public": {"valid": False, "error": "no_runner_output"},
                "private": {"stderr_tail": stderr_tail},
                "text_feedback": "evaluator: runner produced no output\n" + stderr_tail,
            },
            False,
            "no_runner_output",
        )

    if "error" in summary:
        err = summary["error"]
        text = (
            f"evaluator: runner failed with `{err}`.\n"
            f"per_benchmark partial: {len(per_benchmark)} records.\n"
            f"stderr tail:\n{stderr_tail}"
        )
        return (
            {
                "combined_score": FAILURE_SCORE,
                "public": {
                    "valid": False,
                    "error": err,
                    "n_benchmarks_attempted": len(per_benchmark),
                },
                "private": {
                    "per_benchmark": per_benchmark,
                    "stderr_tail": stderr_tail,
                },
                "text_feedback": text[:4000],
            },
            False,
            err,
        )

    # Success path: runner emitted a clean summary.
    n_requested = int(summary.get("n_requested", len(ALL_BENCHMARKS)))
    n_valid = int(summary.get("n_valid", 0))
    n_invalid = int(summary.get("n_invalid", 0))
    n_errored = int(summary.get("n_errored", 0))

    # Average proxy across the benchmarks that produced ANY valid number
    # (overlap=0). If none, treat as failure.
    valid_costs = [
        r["proxy_cost"] for r in per_benchmark
        if "proxy_cost" in r and r.get("valid")
    ]
    invalid_costs = [
        r["proxy_cost"] for r in per_benchmark
        if "proxy_cost" in r and not r.get("valid")
    ]

    avg_proxy_valid = (sum(valid_costs) / len(valid_costs)) if valid_costs else float("inf")
    avg_proxy_all = (
        sum([r["proxy_cost"] for r in per_benchmark if "proxy_cost" in r])
        / max(1, sum(1 for r in per_benchmark if "proxy_cost" in r))
    )

    public = {
        "valid": n_valid == n_requested,
        "n_requested": n_requested,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "n_errored": n_errored,
        "avg_proxy": float(avg_proxy_valid),
        "total_runtime_s": float(summary.get("total_runtime_s", 0.0)),
    }
    private = {
        "per_benchmark": per_benchmark,
        "avg_proxy_all_with_overlaps": float(avg_proxy_all),
    }

    if n_valid == 0:
        wall_killed = bool(summary.get("wall_timeout"))
        prefix = (
            f"evaluator: WALL-CLOCK TIMEOUT at {SUBPROCESS_TIMEOUT_S}s. "
            "0/{n_requested} valid before kill. "
            if wall_killed else ""
        )
        text = (
            prefix +
            "evaluator: 0/{n_requested} benchmarks produced a valid (overlap=0) "
            "placement. errored={n_errored}, invalid={n_invalid}.\n"
            "First few errors:\n{errs}"
        ).format(
            n_requested=n_requested,
            n_errored=n_errored,
            n_invalid=n_invalid,
            errs="\n".join(
                f"  {r.get('benchmark', '?')}: {r.get('error', '<no error>')[:200]}"
                for r in per_benchmark if "error" in r
            )[:2000],
        )
        return (
            {
                "combined_score": FAILURE_SCORE,
                "public": public,
                "private": private,
                "text_feedback": text,
            },
            False,
            "no_valid_benchmarks",
        )

    if n_valid < n_requested:
        # Partial credit: score the valid ones, but apply overlap penalty so
        # full-clean candidates rank above partials of equivalent avg.
        wall_killed = bool(summary.get("wall_timeout"))
        if wall_killed:
            text = (
                f"evaluator: WALL-CLOCK TIMEOUT at {SUBPROCESS_TIMEOUT_S}s. "
                f"Got {n_valid}/{n_requested} valid benchmarks before kill; "
                f"avg_proxy(valid) = {avg_proxy_valid:.4f}. "
                f"Your place() must finish ALL 17 IBMs within {SUBPROCESS_TIMEOUT_S}s "
                f"total. Use the place_budget_s the runner passes you and the "
                f"`while time.time() < t_deadline` pattern. Avoid O(N^2) helpers "
                f"in inner loops on large benchmarks (ibm17/18 have 500-1000 macros)."
            )
        else:
            text = (
                f"evaluator: {n_valid}/{n_requested} benchmarks valid. "
                f"avg_proxy(valid) = {avg_proxy_valid:.4f}. "
                f"{n_invalid} had overlaps, {n_errored} errored.\n"
                f"Make placements clean across ALL benchmarks, not just easy ones."
            )
        return (
            {
                "combined_score": -float(avg_proxy_valid) - OVERLAP_PENALTY,
                "public": public,
                "private": private,
                "text_feedback": text,
            },
            False,
            f"only_{n_valid}_of_{n_requested}_valid",
        )

    # Full success across all 17 benchmarks.
    return (
        {
            "combined_score": -float(avg_proxy_valid),
            "public": public,
            "private": private,
        },
        True,
        None,
    )


def main(program_path: str, results_dir: str) -> None:
    os.makedirs(results_dir, exist_ok=True)
    summary, per_benchmark, stderr_tail = _run_candidate(program_path)
    metrics, correct, err = _build_outputs(summary, per_benchmark, stderr_tail)

    metrics_path = os.path.join(results_dir, "metrics.json")
    correct_path = os.path.join(results_dir, "correct.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(correct_path, "w") as f:
        json.dump({"correct": correct, "error": err}, f, indent=2)

    print(
        f"correct={correct} combined_score={metrics['combined_score']:.4f} "
        f"n_valid={metrics['public'].get('n_valid', 0)}/"
        f"{metrics['public'].get('n_requested', len(ALL_BENCHMARKS))}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shinka evaluator for shinka_v3")
    parser.add_argument("--program_path", required=True,
                        help="Path to candidate program emitted by Shinka")
    parser.add_argument("--results_dir", required=True,
                        help="Where to write metrics.json and correct.json")
    args = parser.parse_args()
    main(args.program_path, args.results_dir)
