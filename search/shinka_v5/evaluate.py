"""
Shinka evaluator for shinka_v5.

Shinka invokes:
    python evaluate.py --program_path <patched_initial.py> --results_dir <subdir>

Behavior:
  * Shells out to runner.py in a subprocess with all 17 IBM benchmarks
    (ibm01..ibm04, ibm06..ibm18) for crash isolation. Per-evaluation hard
    wall is 1200s (20 minutes); over budget => candidate is failed.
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

# Hard wall-clock cap for the runner subprocess. Bumped from 600s to 1200s
# (20 min) so the LLM's SA candidates have room to actually finish all 17
# IBMs without the runner self-stopping at sweep_deadline. Bad candidates
# eat this full budget and we move on.
SUBPROCESS_TIMEOUT_S = 1200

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
    rely on SHINKA_V5_TASK_DIR (set by run.sh) to point back to the task dir
    and walk up two levels for the repo root. Fall back to the directory next
    to this file (works when evaluate.py is invoked directly during local
    sanity checks).
    """
    task_dir = os.environ.get("SHINKA_V5_TASK_DIR")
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
    if we have to kill it on the wall, the per-benchmark records it already
    emitted are PRESERVED. This is critical for shinka — instead of a hard
    timeout with 0 records, a slow candidate now scores its partially-
    completed benchmarks (overlap penalty + n_valid<17 path) and feeds
    back richer signal to the next LLM proposal.
    """
    import time as _time
    import threading

    runner, repo_root = _resolve_runner()
    if not os.path.exists(runner):
        return None, [], (
            f"runner.py not found at {runner}. "
            "Set SHINKA_V5_TASK_DIR to the task directory."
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


def _aggregate_components(per_benchmark: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate per-benchmark records into per-component means and per-error
    bucket lists. Used to render rich text_feedback for the LLM.

    Returns dict with: hpwl_mean, density_mean, congestion_mean, proxy_mean
    (all over valid records); valid_records (sorted by proxy asc); overlap_records,
    sweep_killed, errored_records (each a list of {benchmark, ...}).
    """
    valid = [r for r in per_benchmark if r.get("valid") and "proxy_cost" in r]
    overlap = [
        r for r in per_benchmark
        if "proxy_cost" in r and not r.get("valid")
    ]
    sweep_killed = [
        r for r in per_benchmark
        if r.get("error") == "sweep_deadline_exceeded"
    ]
    errored_other = [
        r for r in per_benchmark
        if "error" in r and r.get("error") != "sweep_deadline_exceeded"
    ]

    def _mean(rs, key):
        xs = [r[key] for r in rs if key in r]
        return (sum(xs) / len(xs)) if xs else float("nan")

    return {
        "valid_records": sorted(valid, key=lambda r: r["proxy_cost"]),
        "overlap_records": overlap,
        "sweep_killed": sweep_killed,
        "errored_other": errored_other,
        "hpwl_mean": _mean(valid, "wirelength"),
        "density_mean": _mean(valid, "density"),
        "congestion_mean": _mean(valid, "congestion"),
        "proxy_mean": _mean(valid, "proxy_cost"),
    }


def _format_component_breakdown(agg: Dict[str, Any]) -> str:
    """Multi-line summary of component means + dominant cost driver."""
    if not agg["valid_records"]:
        return "no valid benchmarks — cannot break down components."

    hpwl, dens, cong = agg["hpwl_mean"], agg["density_mean"], agg["congestion_mean"]
    # proxy_cost = 1.0*wl + 0.5*dens + 0.5*cong → contributions to proxy:
    contrib = {
        "wirelength": hpwl,
        "density": 0.5 * dens,
        "congestion": 0.5 * cong,
    }
    dominant = max(contrib, key=contrib.get)
    return (
        f"Component means (over {len(agg['valid_records'])} valid benchmarks): "
        f"wirelength={hpwl:.4f}, density={dens:.4f}, congestion={cong:.4f}; "
        f"avg_proxy={agg['proxy_mean']:.4f}.\n"
        f"Dominant cost contributor: {dominant} "
        f"(contrib to proxy: wl={contrib['wirelength']:.4f}, "
        f"0.5*dens={contrib['density']:.4f}, 0.5*cong={contrib['congestion']:.4f})."
    )


def _format_top_bottom(agg: Dict[str, Any], k: int = 3) -> str:
    """Best/worst benchmarks by proxy among the valid set."""
    valid = agg["valid_records"]
    if not valid:
        return ""
    best = valid[:k]
    worst = list(reversed(valid[-k:])) if len(valid) >= k else list(reversed(valid))
    fmt = lambda r: (
        f"{r['benchmark']}={r['proxy_cost']:.3f} "
        f"(wl={r['wirelength']:.3f},d={r['density']:.3f},c={r['congestion']:.3f})"
    )
    return (
        f"Best benchmarks: {', '.join(fmt(r) for r in best)}\n"
        f"Worst benchmarks: {', '.join(fmt(r) for r in worst)}"
    )


def _format_errored(agg: Dict[str, Any]) -> str:
    """Explicitly call out which benchmarks were dropped and why."""
    parts = []
    if agg["sweep_killed"]:
        names = [r["benchmark"] for r in agg["sweep_killed"]]
        parts.append(
            f"Skipped (sweep_deadline_exceeded — never ran because earlier "
            f"benchmarks consumed the 540s sweep budget): {', '.join(names)}. "
            f"These are typically the largest IBMs; allocate budget tighter on "
            f"smaller benchmarks so big ones get a fair share."
        )
    if agg["overlap_records"]:
        names = [r["benchmark"] for r in agg["overlap_records"]]
        parts.append(
            f"Had overlaps (placement returned but not legal): {', '.join(names)}."
        )
    if agg["errored_other"]:
        lines = [
            f"  {r.get('benchmark', '?')}: {str(r.get('error',''))[:200]}"
            for r in agg["errored_other"]
        ]
        parts.append("Errored with exception:\n" + "\n".join(lines))
    return "\n".join(parts)


def _locate_parent_metrics(
    program_path: str,
    results_dir: str,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """
    Find the parent program by byte-matching `original.py` (sibling of
    program_path) against `code` in `<results_root>/programs.sqlite`.

    Returns ("gen_M / id=...", metrics_dict) or None.

    Shinka writes the parent's full source to `<gen_N>/original.py` before
    invoking the LLM; the parent's metrics live in the `programs` table
    (combined_score, public_metrics, private_metrics) of the run's SQLite
    DB. We synthesize a metrics-shaped dict from those columns so the
    delta formatter doesn't need to know about the DB layer.
    """
    try:
        program_dir = os.path.dirname(os.path.abspath(program_path))
        original = os.path.join(program_dir, "original.py")
        if not os.path.exists(original):
            return None
        with open(original, "r") as f:
            parent_code = f.read()
        results_root = os.path.dirname(os.path.dirname(os.path.abspath(results_dir)))
        db_path = os.path.join(results_root, "programs.sqlite")
        if not os.path.exists(db_path):
            return None
        import sqlite3
        # Shinka stores `code` with the trailing newline included; the
        # `original.py` file Shinka writes can drop it. Match on rstrip()
        # of both sides via a length-bounded prefix scan to avoid loading
        # every program into Python.
        parent_normalized = parent_code.rstrip()
        # Read-only, short timeout — Shinka holds a write lock during
        # generation but reads are fine via WAL.
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=2.0)
        try:
            row = None
            # Cheap path: exact match against either form.
            cur = con.execute(
                "SELECT id, generation, combined_score, public_metrics, "
                "private_metrics FROM programs WHERE code = ? OR code = ? "
                "ORDER BY generation ASC LIMIT 1",
                (parent_code, parent_code + "\n"),
            )
            row = cur.fetchone()
            if row is None:
                # Fallback: scan candidate-length rows (±2 chars) and rstrip-compare.
                pl = len(parent_normalized)
                cur = con.execute(
                    "SELECT id, generation, combined_score, public_metrics, "
                    "private_metrics, code FROM programs "
                    "WHERE length(code) BETWEEN ? AND ? "
                    "ORDER BY generation ASC",
                    (pl - 2, pl + 2),
                )
                for r in cur:
                    if r[5].rstrip() == parent_normalized:
                        row = r[:5]
                        break
        finally:
            con.close()
        if row is None:
            return None
        parent_id, gen, score, pub_json, priv_json = row
        try:
            public = json.loads(pub_json) if pub_json else {}
        except Exception:
            public = {}
        try:
            private = json.loads(priv_json) if priv_json else {}
        except Exception:
            private = {}
        label = f"gen_{gen} (id={parent_id[:8]})"
        return label, {
            "combined_score": score,
            "public": public,
            "private": private,
        }
    except Exception:
        # Best-effort — never let parent lookup break the eval.
        return None


def _format_parent_delta(
    candidate_agg: Dict[str, Any],
    parent_metrics: Optional[Tuple[str, Dict[str, Any]]],
) -> str:
    """Render `vs. parent: ...` with per-component deltas, if available."""
    if parent_metrics is None:
        return ""
    parent_name, pm = parent_metrics
    p_priv = pm.get("private") or {}
    p_pub = pm.get("public") or {}
    p_per = p_priv.get("per_benchmark") or []
    p_agg = _aggregate_components(p_per)
    if not p_agg["valid_records"] or not candidate_agg["valid_records"]:
        return f"vs. {parent_name} (score {pm.get('combined_score', 'n/a')}): " \
               "cannot compare (one side has no valid benchmarks)."

    d_hpwl = candidate_agg["hpwl_mean"] - p_agg["hpwl_mean"]
    d_dens = candidate_agg["density_mean"] - p_agg["density_mean"]
    d_cong = candidate_agg["congestion_mean"] - p_agg["congestion_mean"]
    d_proxy = candidate_agg["proxy_mean"] - p_agg["proxy_mean"]
    direction = "WORSE" if d_proxy > 0 else ("BETTER" if d_proxy < 0 else "SAME")
    # 0.5x weights for density/congestion in proxy_cost
    contrib = {
        "wirelength": d_hpwl,
        "density (×0.5)": 0.5 * d_dens,
        "congestion (×0.5)": 0.5 * d_cong,
    }
    biggest_axis = max(contrib, key=lambda k: abs(contrib[k]))
    sign = "+" if contrib[biggest_axis] > 0 else ""
    return (
        f"vs. parent {parent_name} (parent avg_proxy={p_agg['proxy_mean']:.4f}, "
        f"n_valid={len(p_agg['valid_records'])}/17): "
        f"Δhpwl={d_hpwl:+.4f}, Δdensity={d_dens:+.4f}, Δcongestion={d_cong:+.4f} "
        f"→ Δavg_proxy={d_proxy:+.4f} ({direction}). "
        f"Biggest axis: {biggest_axis} ({sign}{contrib[biggest_axis]:.4f} into proxy)."
    )


def _build_text_feedback(
    *,
    n_valid: int,
    n_requested: int,
    avg_proxy_valid: float,
    agg: Dict[str, Any],
    parent_metrics: Optional[Tuple[str, Dict[str, Any]]],
    headline: str,
    extra: str = "",
    max_chars: int = 3000,
) -> str:
    """
    Compose the rich text_feedback blob.

    Always emitted (even on full success) so the LLM sees per-benchmark and
    per-component context for every program in the archive. Truncated to
    max_chars from the tail (preserve the headline + per-component sections).
    """
    sections: List[str] = []
    sections.append(headline)
    sections.append(
        f"Result: {n_valid}/{n_requested} valid; avg_proxy(valid) = "
        f"{avg_proxy_valid:.4f}."
    )
    sections.append(_format_component_breakdown(agg))
    tb = _format_top_bottom(agg)
    if tb:
        sections.append(tb)
    err_block = _format_errored(agg)
    if err_block:
        sections.append(err_block)
    pd = _format_parent_delta(agg, parent_metrics)
    if pd:
        sections.append(pd)
    if extra:
        sections.append(extra)
    text = "\n\n".join(s for s in sections if s)
    if len(text) > max_chars:
        text = text[: max_chars - 20] + "\n[...truncated]"
    return text


def _build_outputs(
    summary: Optional[Dict[str, Any]],
    per_benchmark: List[Dict[str, Any]],
    stderr_tail: str,
    program_path: str = "",
    results_dir: str = "",
) -> Tuple[Dict[str, Any], bool, Optional[str]]:
    """Translate runner output into (metrics_dict, correct_bool, error_msg)."""
    parent_metrics = (
        _locate_parent_metrics(program_path, results_dir)
        if program_path and results_dir else None
    )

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

    agg = _aggregate_components(per_benchmark)

    if n_valid == 0:
        wall_killed = bool(summary.get("wall_timeout"))
        headline = (
            f"evaluator: WALL-CLOCK TIMEOUT at {SUBPROCESS_TIMEOUT_S}s. "
            f"0/{n_requested} valid before kill."
            if wall_killed else
            f"evaluator: 0/{n_requested} benchmarks produced a valid "
            f"(overlap=0) placement."
        )
        text = _build_text_feedback(
            n_valid=0,
            n_requested=n_requested,
            avg_proxy_valid=float("inf"),
            agg=agg,
            parent_metrics=parent_metrics,
            headline=headline,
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
        # Partial credit: score the valid ones, but apply a per-missing
        # benchmark penalty so full-clean candidates rank above partials.
        # correct=True so shinka treats this as evolvable instead of routing
        # it into FIX MODE — a partial program is a valid evolution target,
        # the LLM just needs to improve it. (Mirrors mononoke_v6/openevolve's
        # partial-credit behavior at evaluator.py:658-671.)
        wall_killed = bool(summary.get("wall_timeout"))
        if wall_killed:
            headline = (
                f"evaluator: WALL-CLOCK TIMEOUT at {SUBPROCESS_TIMEOUT_S}s. "
                f"Got {n_valid}/{n_requested} valid before kill. Your place() "
                f"must finish ALL 17 IBMs within {SUBPROCESS_TIMEOUT_S}s total. "
                f"Use the place_budget_s the runner passes you and the "
                f"`while time.time() < t_deadline` pattern."
            )
        else:
            headline = (
                f"evaluator: {n_valid}/{n_requested} benchmarks valid. "
                f"{n_invalid} had overlaps, {n_errored} errored."
            )
        n_missing = n_requested - n_valid
        return (
            {
                "combined_score": (
                    -float(avg_proxy_valid) - OVERLAP_PENALTY * n_missing
                ),
                "public": public,
                "private": private,
                "text_feedback": _build_text_feedback(
                    n_valid=n_valid,
                    n_requested=n_requested,
                    avg_proxy_valid=avg_proxy_valid,
                    agg=agg,
                    parent_metrics=parent_metrics,
                    headline=headline,
                ),
            },
            True,
            None,
        )

    # Full success across all 17 benchmarks.
    headline = (
        f"evaluator: full success — {n_valid}/{n_requested} valid, "
        f"avg_proxy={avg_proxy_valid:.4f}."
    )
    text = _build_text_feedback(
        n_valid=n_valid,
        n_requested=n_requested,
        avg_proxy_valid=avg_proxy_valid,
        agg=agg,
        parent_metrics=parent_metrics,
        headline=headline,
    )
    return (
        {
            "combined_score": -float(avg_proxy_valid),
            "public": public,
            "private": private,
            "text_feedback": text,
        },
        True,
        None,
    )


def main(program_path: str, results_dir: str) -> None:
    os.makedirs(results_dir, exist_ok=True)
    summary, per_benchmark, stderr_tail = _run_candidate(program_path)
    metrics, correct, err = _build_outputs(
        summary, per_benchmark, stderr_tail,
        program_path=program_path, results_dir=results_dir,
    )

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
    parser = argparse.ArgumentParser(description="Shinka evaluator for shinka_v5")
    parser.add_argument("--program_path", required=True,
                        help="Path to candidate program emitted by Shinka")
    parser.add_argument("--results_dir", required=True,
                        help="Where to write metrics.json and correct.json")
    args = parser.parse_args()
    main(args.program_path, args.results_dir)
