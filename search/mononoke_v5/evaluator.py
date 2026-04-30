"""
mononoke_v5 evaluator — single-stage all-17 evaluation + richer artifacts.

Differences from v4:

  CHANGE 1 — Cascade DROPPED. v4 had a 3-stage cascade
  (ibm01 → 4 IBMs → 17 IBMs); ~43% of candidates had their fitness decided
  on ≤4 benchmarks and only ~57% reached the full sweep, but MAP-Elites
  used those partial fitnesses interchangeably. So the search selected for
  ibm01 specialists rather than generalists.

  In v5 every candidate runs ALL 17 IBM benchmarks every iteration, and
  combined_score = -avg_proxy_over_all_17 always. evaluate_stage1 and
  evaluate_stage2 are kept as aliases of the all-17 path so existing
  OpenEvolve config that calls them by name continues to work, but with
  cascade_evaluation=false (config.yaml) only `evaluate()` is called.

  CHANGE 3 — Stronger artifact feedback to the LLM:
    * per_benchmark_trajectory: running-best proxy_cost per benchmark
      across all iterations of the current run. Tells the LLM which
      benchmarks have stagnated.
    * movement_diagnostic: how many macros the candidate actually moved
      vs. the initial legalized layout, per benchmark. Catches the
      "overlap-rejection wall" failure mode.
    * weakness_focus: now includes top-3 weakest AND top-2 strongest
      benchmarks (was top-2 weakest only).

(combined_score = -avg_proxy; OpenEvolve maximizes; lower avg_proxy wins.)

Per-benchmark leaderboard
-------------------------
After every evaluation, we update `best_per_benchmark.json` (in this
run dir) with the best score we have ever seen on each IBM benchmark.
Subsequent evaluations compare against this elite and surface the
delta in `weakness_focus` for the next LLM prompt.

Failures (timeouts, crashes, validation errors) return EvaluationResult
with artifacts populated so OpenEvolve shows the message in the next
mutation prompt — closing the feedback loop on common LLM bugs.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple, Union

from openevolve.evaluation_result import EvaluationResult


# ─── Benchmark configuration ──────────────────────────────────────────────
# v5: every candidate runs ALL 17 IBMs every iteration. The STAGE1/2 names
# below remain only as aliases pointing at the same all-17 list, so
# OpenEvolve's stage entrypoints (called by name when cascade_evaluation is
# accidentally re-enabled) collapse onto the all-17 path.

ALL_17_BENCHMARKS = [
    "ibm01", "ibm02", "ibm03", "ibm04", "ibm06", "ibm07", "ibm08", "ibm09",
    "ibm10", "ibm11", "ibm12", "ibm13", "ibm14", "ibm15", "ibm16", "ibm17",
    "ibm18",
]
# Aliases retained for backwards compatibility — all point at all 17.
STAGE1_BENCHMARKS = ALL_17_BENCHMARKS
STAGE2_BENCHMARKS = ALL_17_BENCHMARKS
STAGE3_BENCHMARKS = ALL_17_BENCHMARKS

# Single subprocess timeout for the all-17 sweep. v4 had separate
# 120/600/2400s timeouts for the 3 cascade stages; v5 uses only the long
# one because every candidate now does the full sweep.
EVAL_TIMEOUT_S = 2400   # 40 min — generous for the full 17-benchmark sweep
# Aliases retained so existing code referencing STAGE*_TIMEOUT_S keeps working.
STAGE1_TIMEOUT_S = EVAL_TIMEOUT_S
STAGE2_TIMEOUT_S = EVAL_TIMEOUT_S
STAGE3_TIMEOUT_S = EVAL_TIMEOUT_S

# Penalty score for any failure mode. Negative because higher = better.
FAILURE_SCORE = -1e6
# Smaller penalty for a placement that has overlaps but didn't crash —
# preserves the proxy signal so the LLM can still learn from a near-miss.
OVERLAP_PENALTY = -100.0

# Cost log: one JSONL row per evaluator call. Written to the run dir.
COST_LOG = os.environ.get(
    "MONONOKE_COST_LOG",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "cost_log.jsonl"),
)

# Per-benchmark elite leaderboard: {ibmNN: best_proxy_score}.
LEADERBOARD_PATH = os.environ.get(
    "MONONOKE_LEADERBOARD",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "best_per_benchmark.json"),
)

# v5 CHANGE 3: per-benchmark running-best trajectory across all iterations
# in this run. {ibmNN: [(timestamp, proxy_cost), ...]}. Kept short (last N
# improvement events per benchmark) so the artifact stays small.
TRAJECTORY_PATH = os.environ.get(
    "MONONOKE_TRAJECTORY",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "per_benchmark_trajectory.json"),
)
TRAJECTORY_MAX_PER_BENCH = 8  # only keep the last 8 improvements per bench

# Where OpenEvolve writes program checkpoints (parsed for search_progress).
RUN_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINTS_DIR = os.path.join(RUN_DIR, "openevolve_output", "checkpoints")

# NOTE on Change B (per-island strategy bias):
# An earlier iteration of this evaluator injected hardcoded strategy
# directives ("try analytical", "try SA", etc.) via the artifacts channel.
# That was REMOVED because it deviates from the AlphaEvolve paper, which
# relies on emergent diversity from MAP-Elites + islands + LLM stochasticity
# rather than prescriptive directives. The faithful approach is to tune the
# diversity knobs in config.yaml — num_islands, migration_rate,
# migration_interval, num_diverse_programs, temperature, archive_size — and
# trust the framework. See config.yaml for those settings.


# ─── Per-benchmark elite leaderboard ──────────────────────────────────────


def _load_leaderboard() -> Dict[str, float]:
    if not os.path.exists(LEADERBOARD_PATH):
        return {}
    try:
        with open(LEADERBOARD_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_leaderboard(lb: Dict[str, float]) -> None:
    try:
        os.makedirs(os.path.dirname(LEADERBOARD_PATH), exist_ok=True)
        tmp = LEADERBOARD_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(lb, f, indent=2, sort_keys=True)
        os.replace(tmp, LEADERBOARD_PATH)
    except Exception:
        pass


def _update_leaderboard(per_benchmark: List[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, float], bool]:
    """
    Given the per-benchmark results from a candidate, update the elite
    leaderboard with any new bests.

    Returns (lb_after, improvements_with_finite_deltas, is_initial_population)
      - improvements_with_finite_deltas: only benchmarks where prev existed
        AND new < prev. (First-ever entries are tracked separately as
        is_initial_population=True so we don't claim spurious "records".)
    """
    before = _load_leaderboard()
    after = dict(before)
    improved: Dict[str, float] = {}
    new_entries = 0
    for r in per_benchmark:
        if "error" in r:
            continue
        if not r.get("valid"):
            continue
        bench = r.get("benchmark")
        proxy = r.get("proxy_cost")
        if bench is None or proxy is None:
            continue
        prev = before.get(bench)
        if prev is None:
            after[bench] = float(proxy)
            new_entries += 1
        elif float(proxy) < float(prev):
            after[bench] = float(proxy)
            improved[bench] = float(prev) - float(proxy)
    if improved or new_entries:
        _save_leaderboard(after)
    is_initial = (len(before) == 0) and new_entries > 0
    return after, improved, is_initial


# ─── v5 CHANGE 3: Per-benchmark trajectory ────────────────────────────────


def _load_trajectory() -> Dict[str, List[List[float]]]:
    """Trajectory: {bench: [[ts, proxy], ...] sorted by ts ascending}."""
    if not os.path.exists(TRAJECTORY_PATH):
        return {}
    try:
        with open(TRAJECTORY_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_trajectory(traj: Dict[str, List[List[float]]]) -> None:
    try:
        os.makedirs(os.path.dirname(TRAJECTORY_PATH), exist_ok=True)
        tmp = TRAJECTORY_PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(traj, f, indent=2, sort_keys=True)
        os.replace(tmp, TRAJECTORY_PATH)
    except Exception:
        pass


def _update_trajectory(per_benchmark: List[Dict[str, Any]]) -> Dict[str, List[List[float]]]:
    """
    Append (ts, proxy) for any benchmark where this candidate set a NEW
    running-best for the run. Trajectory only records improvements; flat
    plateaus produce no entries.
    """
    traj = _load_trajectory()
    now = time.time()
    changed = False
    for r in per_benchmark:
        if "error" in r or not r.get("valid"):
            continue
        bench = r.get("benchmark")
        proxy = r.get("proxy_cost")
        if bench is None or proxy is None:
            continue
        history = traj.get(bench, [])
        prev_best = history[-1][1] if history else float("inf")
        if float(proxy) < prev_best - 1e-6:
            history.append([now, float(proxy)])
            # Keep only the last N improvements per bench so the artifact
            # stays small.
            if len(history) > TRAJECTORY_MAX_PER_BENCH:
                history = history[-TRAJECTORY_MAX_PER_BENCH:]
            traj[bench] = history
            changed = True
    if changed:
        _save_trajectory(traj)
    return traj


def _build_trajectory_artifact(traj: Dict[str, List[List[float]]]) -> str:
    """
    Render the trajectory as a compact text table for the LLM. Each row:
       ibm07: 1.62 → 1.55 → 1.51   (3 improvements, latest at iter ~42)
    """
    if not traj:
        return ""
    lines = ["Per-benchmark running-best trajectory (proxy_cost, lower=better):"]
    for bench in sorted(traj.keys()):
        history = traj[bench]
        if not history:
            continue
        proxies = [h[1] for h in history]
        chain = " → ".join(f"{p:.4f}" for p in proxies)
        n_imp = len(proxies) - 1
        lines.append(f"  {bench}: {chain}   ({n_imp} improvement{'s' if n_imp != 1 else ''})")
    # Highlight stagnant benchmarks.
    stagnant = [b for b, h in traj.items() if len(h) <= 1]
    if stagnant:
        lines.append("")
        lines.append(
            f"STAGNANT benchmarks (no improvement yet this run): "
            f"{', '.join(sorted(stagnant))}. Target these in your next mutation."
        )
    return "\n".join(lines)


# ─── v5 CHANGE 3: Movement diagnostic ─────────────────────────────────────


def _build_movement_artifact(per_benchmark: List[Dict[str, Any]]) -> str:
    """
    Per-benchmark report of how much the candidate's placement *moved* the
    initial layout. The runner.py records `n_moved_macros` and
    `frac_moved_macros` if it can compute them; if absent, this returns "".
    """
    rows = []
    for r in per_benchmark:
        if "error" in r or not r.get("valid"):
            continue
        bench = r.get("benchmark")
        n_moved = r.get("n_moved_macros")
        frac = r.get("frac_moved_macros")
        n_hard = r.get("n_hard_macros")
        if n_moved is None or frac is None:
            continue
        flag = ""
        if frac < 0.05:
            flag = "  <-- STUCK (likely overlap-rejection wall)"
        elif frac < 0.20:
            flag = "  <-- low movement"
        rows.append(
            f"  {bench}: moved {n_moved}/{n_hard} macros ({frac*100:.1f}%){flag}"
        )
    if not rows:
        return ""
    header = (
        "Movement diagnostic — how many macros your placer moved vs the "
        "initial legalized layout. <5% almost always means your inner "
        "optimizer is rejecting moves on overlap; consider swap-moves or "
        "temporary-overlap-then-legalize."
    )
    return header + "\n" + "\n".join(rows)


# ─── Search progress summary (whole-run history for the LLM) ──────────────


def _summarize_program_approach(code: str, max_chars: int = 240) -> str:
    """
    Pull a short human-readable signature of a program's optimization
    approach from its source code: looks for the EVOLVE-BLOCK and grabs
    the first comment line + a few lines of code.
    """
    try:
        start = code.find("# EVOLVE-BLOCK-START")
        end = code.find("# EVOLVE-BLOCK-END")
        if start < 0 or end < 0:
            return "(no EVOLVE-BLOCK)"
        block = code[start:end]
        # Take the first non-marker, non-blank comment to label the approach.
        for line in block.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") and "EVOLVE-BLOCK" in stripped:
                continue
            if stripped.startswith("#") and len(stripped) > 3:
                return stripped[:max_chars]
        # Fall back to first non-empty code line.
        for line in block.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                return stripped[:max_chars]
        return "(empty EVOLVE-BLOCK)"
    except Exception:
        return "(unreadable)"


def _build_search_progress_artifact() -> str:
    """
    Walk the latest OpenEvolve checkpoint and produce a summary string for
    the LLM showing:
      - top 5 programs (best avg_proxy on stage 3 if any, else stage 2)
      - recent 5 failures with their error type
      - plateau status: how long the running-best has been unchanged
      - per-island best score
      - total iterations + valid/invalid/failed counts

    This goes into every mutation prompt so the LLM has WHOLE-RUN context,
    not just the parent's metrics. Helps escape plateaus.
    """
    if not os.path.isdir(CHECKPOINTS_DIR):
        return ""

    # Pick the highest-numbered checkpoint dir.
    try:
        cps = sorted(
            (d for d in os.listdir(CHECKPOINTS_DIR) if d.startswith("checkpoint_")),
            key=lambda d: int(d.split("_")[1]),
        )
    except Exception:
        return ""
    if not cps:
        return ""
    latest = os.path.join(CHECKPOINTS_DIR, cps[-1])
    progs_dir = os.path.join(latest, "programs")
    if not os.path.isdir(progs_dir):
        return ""

    programs: List[Dict[str, Any]] = []
    for name in os.listdir(progs_dir):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(progs_dir, name)) as f:
                programs.append(json.load(f))
        except Exception:
            continue
    if not programs:
        return ""

    programs.sort(key=lambda p: p.get("iteration_found", 0))

    # Bucket programs.
    def is_failure(p: Dict[str, Any]) -> bool:
        m = p.get("metrics", {})
        return m.get("valid", 0.0) < 1.0 or m.get("avg_proxy", 0.0) >= 1e5

    successes = [p for p in programs if not is_failure(p)]
    failures = [p for p in programs if is_failure(p)]

    # Sort successes by stage depth (more benchmarks ⇒ stronger signal),
    # then by avg_proxy ascending (lower = better).
    def success_key(p: Dict[str, Any]) -> Tuple[int, float]:
        m = p.get("metrics", {})
        return (-int(m.get("n_valid", 0)), float(m.get("avg_proxy", 1e9)))

    successes.sort(key=success_key)
    top5 = successes[:5]

    # Plateau detection: best avg_proxy on stage-3 results ordered by iteration.
    stage3 = [
        p for p in programs
        if p.get("metrics", {}).get("n_valid", 0) >= 17
        and not is_failure(p)
    ]
    stage3.sort(key=lambda p: p.get("iteration_found", 0))
    plateau_lines = []
    if stage3:
        running_best = float("inf")
        last_improved_at = stage3[0].get("iteration_found", 0)
        for p in stage3:
            ap = p["metrics"].get("avg_proxy", float("inf"))
            if ap < running_best - 1e-6:
                running_best = ap
                last_improved_at = p.get("iteration_found", 0)
        latest_iter = programs[-1].get("iteration_found", 0)
        plateau_lines.append(
            f"Best stage-3 (all 17 IBMs) avg_proxy = {running_best:.4f} "
            f"(set at iter {last_improved_at})."
        )
        if latest_iter - last_improved_at >= 5:
            plateau_lines.append(
                f"PLATEAU: no improvement for {latest_iter - last_improved_at} "
                f"iterations. Try a STRUCTURALLY DIFFERENT approach, not a tweak."
            )

    # Per-island bests (read from checkpoint metadata.json if present).
    per_island = []
    meta_path = os.path.join(latest, "metadata.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            islands = meta.get("islands") or []
            for i, isl in enumerate(islands[:8]):
                # Different OpenEvolve versions store island state under
                # different keys; defensively try a few.
                best = isl.get("best_score") or isl.get("best") or "?"
                size = isl.get("size") or len(isl.get("programs", []) or []) or "?"
                per_island.append(f"  island {i}: {size} programs, best={best}")
        except Exception:
            pass

    # Build the report.
    lines: List[str] = []
    lines.append(
        f"Total programs in DB: {len(programs)}  "
        f"(successes: {len(successes)}, failures: {len(failures)})"
    )
    if plateau_lines:
        lines.extend(plateau_lines)
    if per_island:
        lines.append("Per-island bests:")
        lines.extend(per_island)

    if top5:
        lines.append("")
        lines.append(
            "TOP 5 SUCCESSFUL PROGRAMS so far (use these as inspiration; "
            "vary the approach, don't just tweak constants):"
        )
        for rank, p in enumerate(top5, start=1):
            m = p["metrics"]
            n_v = int(m.get("n_valid", 0))
            ap = m.get("avg_proxy", float("inf"))
            it = p.get("iteration_found", "?")
            approach = _summarize_program_approach(p.get("code", ""))
            lines.append(
                f"  #{rank}: iter {it}, n_valid={n_v}, avg_proxy={ap:.4f}\n"
                f"      approach: {approach}"
            )

    if failures:
        recent_fails = failures[-5:]
        lines.append("")
        lines.append(
            f"LAST {len(recent_fails)} FAILURES (avoid repeating these patterns):"
        )
        for p in recent_fails:
            it = p.get("iteration_found", "?")
            # Try to read artifacts_json for the error type.
            err = "?"
            aj = p.get("artifacts_json")
            if aj:
                try:
                    a = json.loads(aj)
                    err = a.get("error_type") or a.get("stage") or err
                except Exception:
                    pass
            lines.append(f"  iter {it}: {err}")

    text = "\n".join(lines)
    # Hard cap at 6 KB so we don't exceed OpenEvolve's 20 KB artifact budget
    # and leave room for per_benchmark_report + weakness_focus.
    if len(text) > 6000:
        text = text[:6000] + "\n... [truncated]"
    return text


def _build_weakness_artifact(per_benchmark: List[Dict[str, Any]],
                              leaderboard: Dict[str, float]) -> str:
    """
    For each benchmark this candidate ran, compare to the elite leaderboard.
    v5 CHANGE 3: report top-3 weakest AND top-2 strongest, so the LLM sees
    BOTH where it's losing ground (where to focus) and where it's winning
    (which mutations to preserve).
    """
    deltas: List[Tuple[str, float, float, float]] = []
    for r in per_benchmark:
        if "error" in r or not r.get("valid"):
            continue
        bench = r.get("benchmark")
        proxy = r.get("proxy_cost")
        elite = leaderboard.get(bench)
        if bench is None or proxy is None or elite is None:
            continue
        delta = float(proxy) - float(elite)
        deltas.append((bench, float(proxy), float(elite), delta))

    if not deltas:
        return ""

    # Sort by largest gap (most room to improve).
    deltas.sort(key=lambda x: -x[3])
    worst = deltas[:3]
    best = list(reversed(deltas))[:2]  # most-negative deltas = strongest
    n_strict_worse = sum(1 for d in deltas if d[3] > 1e-6)
    n_strict_better = sum(1 for d in deltas if d[3] < -1e-6)
    n_tied = len(deltas) - n_strict_worse - n_strict_better

    summary_lines = [
        f"You ran {len(deltas)} benchmark(s) and produced valid placements.",
        f"  better than elite on: {n_strict_better}",
        f"  worse than elite on:  {n_strict_worse}",
        f"  tied with elite on:   {n_tied}",
    ]
    if worst and worst[0][3] > 1e-6:
        summary_lines.append("")
        summary_lines.append("Your weakest benchmarks vs. the per-benchmark elite:")
        for b, p, e, d in worst:
            if d <= 1e-6:
                continue
            summary_lines.append(
                f"  {b}: you={p:.4f}, elite={e:.4f}, gap=+{d:.4f} (room to improve)"
            )
    if best and best[0][3] < -1e-6:
        summary_lines.append("")
        summary_lines.append("Your strongest benchmarks (you beat the elite — keep doing what worked):")
        for b, p, e, d in best:
            if d >= -1e-6:
                continue
            summary_lines.append(
                f"  {b}: you={p:.4f}, elite={e:.4f}, beat by {-d:.4f}"
            )
    if worst and worst[0][3] > 1e-6:
        summary_lines.append("")
        summary_lines.append(
            "Try variations that specifically help your weak benchmarks. "
            "Larger benchmarks (ibm10/14/15/17/18 have 400-540 macros) need "
            "vectorized inner loops; smaller (ibm01/02/03 ~250 macros) tolerate "
            "more iterations per move. Don't break what's working on your strong "
            "benchmarks — narrow the gap instead of swinging wildly."
        )
    elif worst and worst[0][3] <= 1e-6:
        summary_lines.append("")
        summary_lines.append(
            "You match or beat the elite on every benchmark you ran. "
            "Push further: consider larger move-set diversity, longer SA cooling, "
            "or rip-up-and-reinsert on the worst-wirelength macros."
        )
    return "\n".join(summary_lines)


# ─── Subprocess wrapper ───────────────────────────────────────────────────


def _run_candidate(
    program_path: str, benchmarks: List[str], timeout_s: int
) -> Tuple[Dict[str, Any], str]:
    """
    Run runner.py in a subprocess with the given benchmark list.

    Uses Popen + communicate(timeout) so we can recover PARTIAL stdout when
    the timeout fires. That partial output usually contains per-benchmark
    JSON lines — invaluable for the LLM, because it shows which benchmark
    was slow and what proxy it achieved before the kill.

    Returns (summary_dict, stderr_tail). On success the summary has keys
    summary=True, avg_proxy, n_valid, n_invalid, n_errored, per_benchmark, ...
    On failure the summary has key 'error' with a short message AND any
    per-benchmark lines we managed to capture before the kill.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    runner = os.path.join(here, "runner.py")
    repo_root = os.path.abspath(os.path.join(here, "..", ".."))

    bench_csv = ",".join(benchmarks)
    proc = subprocess.Popen(
        [sys.executable, runner, program_path, bench_csv],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=repo_root,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except Exception:
            stdout = ""
            stderr = ""
    except Exception as exc:
        proc.kill()
        return {"summary": True, "error": f"subprocess_failure: {exc}"}, ""

    # Parse JSONL stdout — find the LAST summary line.
    summary = None
    per_bench_lines: List[Dict[str, Any]] = []
    for line in (stdout or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("summary"):
            summary = obj
        else:
            per_bench_lines.append(obj)

    if timed_out:
        # Build a synthetic summary that includes any per-bench results we
        # captured before the kill, plus a tally of benchmarks NOT REACHED.
        completed = {r.get("benchmark") for r in per_bench_lines}
        not_reached = [b for b in benchmarks if b not in completed]
        return (
            {
                "summary": True,
                "error": f"timeout_after_{timeout_s}s",
                "n_requested": len(benchmarks),
                "per_benchmark": per_bench_lines,
                "not_reached": not_reached,
            },
            (stderr or "")[-2000:],
        )

    if summary is None:
        return (
            {
                "summary": True,
                "error": f"no_summary_rc{proc.returncode}",
                "per_benchmark": per_bench_lines,
            },
            (stderr or "")[-2000:],
        )
    return summary, (stderr or "")[-2000:]


# ─── Cost log ─────────────────────────────────────────────────────────────


def _log_call(stage: str, summary: Dict[str, Any], wall_s: float) -> None:
    try:
        os.makedirs(os.path.dirname(COST_LOG), exist_ok=True)
        avg_proxy = summary.get("avg_proxy")
        # Clamp Infinity / NaN so the JSONL stays valid.
        if avg_proxy is None or not isinstance(avg_proxy, (int, float)):
            avg_proxy = None
        elif avg_proxy != avg_proxy or abs(avg_proxy) == float("inf"):  # NaN/Inf
            avg_proxy = None
        with open(COST_LOG, "a") as f:
            f.write(json.dumps({
                "ts": time.time(),
                "stage": stage,
                "wall_s": wall_s,
                "n_valid": summary.get("n_valid", 0),
                "n_invalid": summary.get("n_invalid", 0),
                "n_errored": summary.get("n_errored", 0),
                "avg_proxy": avg_proxy,
                "error": summary.get("error"),
            }) + "\n")
    except Exception:
        # Never let logging fail the eval.
        pass


# ─── Result construction ──────────────────────────────────────────────────


def _result_from_summary(
    summary: Dict[str, Any], stderr: str, stage: str
) -> EvaluationResult:
    """
    Convert runner summary into an EvaluationResult with metrics + artifacts.

    Metrics MUST contain 'combined_score' for OpenEvolve to use it for guidance.
    Artifacts (str/bytes <10KB) are shown to the LLM in the NEXT mutation
    prompt — this is how we close the feedback loop on bugs.
    """
    artifacts: Dict[str, Union[str, bytes]] = {"stage": stage}

    # WHOLE-RUN history summary, attached to EVERY result (success or failure)
    # so the LLM always has cross-iteration context.
    sp = _build_search_progress_artifact()
    if sp:
        artifacts["search_progress"] = sp

    # If the run timed out, surface that prominently so the LLM sees it.
    if "error" in summary and "timeout_after_" in summary["error"]:
        artifacts["performance_warning"] = (
            "Your previous version was TOO SLOW and was killed by the cascade "
            f"timeout ({summary['error']}). Consider:\n"
            "  - Vectorize overlap checks with numpy broadcasting (avoid Python\n"
            "    nested loops over O(N) macros).\n"
            "  - Reduce iteration count or use a coarser inner loop.\n"
            "  - Use spatial hashing / KD-tree for neighbor queries when N>200.\n"
            "Benchmarks NOT reached: " + ", ".join(summary.get("not_reached", [])) + "."
        )

    # Hard error: runner couldn't produce any benchmark results.
    if "error" in summary and not summary.get("per_benchmark"):
        artifacts["error_type"] = summary["error"]
        if stderr:
            artifacts["stderr_tail"] = stderr[-1500:]
        # Always emit ALL feature_dimensions keys so MAP-Elites can place us.
        return EvaluationResult(
            metrics={
                "combined_score": FAILURE_SCORE,
                "valid": 0.0,
                "n_valid": 0.0,
                "n_invalid": 0.0,
                "n_errored": 0.0,
                "avg_proxy": 1e6,
                "total_runtime_s": 0.0,
                "stage_failed": 1.0,
            },
            artifacts=artifacts,
        )

    per_bench = summary.get("per_benchmark", [])
    n_requested = summary.get("n_requested", len(per_bench))
    n_valid = summary.get("n_valid", 0)
    n_invalid = summary.get("n_invalid", 0)
    n_errored = summary.get("n_errored", 0)
    avg_proxy = summary.get("avg_proxy", float("inf"))

    # Build a compact per-benchmark report for the LLM artifact.
    bench_lines = []
    error_examples = []
    for r in per_bench:
        if "error" in r:
            bench_lines.append(f"  {r.get('benchmark', '?')}: ERROR {r['error']}")
            if len(error_examples) < 2 and "traceback" in r:
                error_examples.append(
                    f"--- {r.get('benchmark','?')} traceback ---\n{r['traceback']}"
                )
        else:
            valid = r.get("valid", False)
            tag = "ok" if valid else "INVALID"
            bench_lines.append(
                f"  {r.get('benchmark', '?')}: {tag} proxy={r.get('proxy_cost', 0):.4f} "
                f"wl={r.get('wirelength', 0):.3f} den={r.get('density', 0):.3f} "
                f"cong={r.get('congestion', 0):.3f} "
                f"overlaps={r.get('overlap_count', 0)} t={r.get('runtime_s', 0):.2f}s"
            )

    artifacts["per_benchmark_report"] = "\n".join(bench_lines)[:8000]
    if error_examples:
        artifacts["error_traceback_excerpt"] = "\n\n".join(error_examples)[:8000]

    # ── Per-benchmark elite leaderboard + weakness focus ────────────────
    # v5: every candidate runs all 17, so always update the leaderboard
    # AND the trajectory.
    leaderboard, improved, is_initial = _update_leaderboard(per_bench)
    if is_initial:
        artifacts["new_leaderboard_records"] = (
            "Your run populated the per-benchmark leaderboard for the first "
            "time (no prior elite to compare against). Future runs will have "
            "concrete deltas to chase."
        )
    elif improved:
        improvements_str = ", ".join(
            f"{b}: -{d:.4f}" for b, d in sorted(improved.items())
        )
        artifacts["new_leaderboard_records"] = (
            f"Your candidate set new per-benchmark records on: {improvements_str}. "
            f"This is a real improvement on those benchmarks. "
            f"Carry whatever you did forward."
        )

    if per_bench and leaderboard:
        wf = _build_weakness_artifact(per_bench, leaderboard)
        if wf:
            artifacts["weakness_focus"] = wf

    # v5 CHANGE 3: per-benchmark trajectory and movement diagnostic
    traj = _update_trajectory(per_bench)
    traj_artifact = _build_trajectory_artifact(traj)
    if traj_artifact:
        artifacts["per_benchmark_trajectory"] = traj_artifact[:6000]
    movement_artifact = _build_movement_artifact(per_bench)
    if movement_artifact:
        artifacts["movement_diagnostic"] = movement_artifact[:4000]

    # No valid placements -> failure
    if n_valid == 0:
        if avg_proxy == float("inf"):
            avg_proxy = 1e6
        return EvaluationResult(
            metrics={
                "combined_score": FAILURE_SCORE,
                "valid": 0.0,
                "n_valid": 0.0,
                "n_invalid": float(n_invalid),
                "n_errored": float(n_errored),
                "avg_proxy": float(avg_proxy),
                "total_runtime_s": float(summary.get("total_runtime_s", 0.0)),
                "stage_failed": 1.0,
            },
            artifacts=artifacts,
        )

    # Mixed: some valid, some invalid/errored — partial credit but penalized.
    if n_valid < n_requested:
        return EvaluationResult(
            metrics={
                "combined_score": -float(avg_proxy) + OVERLAP_PENALTY,
                "valid": 0.0,
                "n_valid": float(n_valid),
                "n_invalid": float(n_invalid),
                "n_errored": float(n_errored),
                "avg_proxy": float(avg_proxy),
                "total_runtime_s": float(summary.get("total_runtime_s", 0.0)),
            },
            artifacts=artifacts,
        )

    # All valid — clean win. combined_score = -avg_proxy.
    return EvaluationResult(
        metrics={
            "combined_score": -float(avg_proxy),
            "valid": 1.0,
            "n_valid": float(n_valid),
            "n_invalid": 0.0,
            "n_errored": 0.0,
            "avg_proxy": float(avg_proxy),
            "total_runtime_s": float(summary.get("total_runtime_s", 0.0)),
        },
        artifacts=artifacts,
    )


# ─── Entry points (what OpenEvolve calls) ────────────────────────────────
# v5: cascade is disabled in config.yaml so OpenEvolve calls evaluate()
# directly. The stage-named functions are kept as aliases pointing at the
# same all-17 path, so re-enabling cascade by accident still produces a
# valid (if slower) all-17 fitness rather than a partial-benchmark fitness.


def _evaluate_all_17(program_path: str, stage_label: str) -> EvaluationResult:
    """Run a candidate on all 17 IBM benchmarks; return EvaluationResult."""
    t0 = time.time()
    summary, stderr = _run_candidate(program_path, ALL_17_BENCHMARKS, EVAL_TIMEOUT_S)
    wall = time.time() - t0
    _log_call(stage_label, summary, wall)
    # We pass "stage3" as the stage label inside _result_from_summary so the
    # leaderboard-update branch (which was gated on stage3 in v4) keeps
    # firing. With v5 the gating is gone but the label is preserved for
    # compatibility with code that reads the cost log.
    return _result_from_summary(summary, stderr, "stage3")


def evaluate_stage1(program_path: str) -> EvaluationResult:
    """v5 alias: runs all 17 (cascade is off; this is identical to evaluate())."""
    return _evaluate_all_17(program_path, "stage1")


def evaluate_stage2(program_path: str) -> EvaluationResult:
    """v5 alias: runs all 17 (cascade is off; this is identical to evaluate())."""
    return _evaluate_all_17(program_path, "stage2")


def evaluate_stage3(program_path: str) -> EvaluationResult:
    """v5: runs all 17. Cost-log label is 'stage3'."""
    return _evaluate_all_17(program_path, "stage3")


def evaluate(program_path: str) -> EvaluationResult:
    """
    Primary entrypoint. v5 always runs all 17 IBM benchmarks and returns
    combined_score = -avg_proxy_over_all_17.
    """
    return _evaluate_all_17(program_path, "all17")
