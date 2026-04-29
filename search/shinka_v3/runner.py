"""
Subprocess child for mononoke_v1.

Loads a candidate placer, runs it on N benchmarks, computes proxy cost via
macro_place.objective, prints ONE JSON line per benchmark to stdout plus a
final SUMMARY line. Never propagates exceptions — always emits JSON.

Invoked as:
    python runner.py <program_path> <bench1>[,<bench2>,...]

Where each `<benchN>` is a benchmark dir name (e.g. ibm01).
"""
from __future__ import annotations

import importlib.util
import json
import os
import resource
import sys
import time
import traceback
from typing import Dict


def _set_resource_limits(mem_mb: int = 12288, cpu_s: int = 3600) -> None:
    """
    Cap memory and CPU so a runaway candidate cannot take down the host.

    cpu_s = 3600 is large enough that the evaluator-level subprocess timeout
    (max 2400s for stage 3) always fires first. The rlimit is a safety net
    for genuine runaways the evaluator timeout misses (forked children,
    syscall hangs the timeout can't preempt).
    """
    try:
        soft = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (soft, soft))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    except (ValueError, OSError):
        pass


def _emit(payload: Dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _load_module(program_path: str):
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("spec_failure")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    if len(sys.argv) < 3:
        _emit({"summary": True, "error": "usage: runner.py <program_path> <bench1>[,<bench2>,...]"})
        return 1

    program_path = sys.argv[1]
    bench_csv = sys.argv[2]
    bench_names = [b.strip() for b in bench_csv.split(",") if b.strip()]

    _set_resource_limits()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    try:
        from macro_place.loader import load_benchmark_from_dir
        from macro_place.objective import compute_proxy_cost
    except Exception as exc:
        _emit({"summary": True, "error": f"import_failure: {exc}",
               "traceback": traceback.format_exc()})
        return 1

    # Load candidate module ONCE so we don't re-import per benchmark.
    try:
        module = _load_module(program_path)
    except Exception as exc:
        _emit({"summary": True, "error": f"compile_failure: {exc}",
               "traceback": traceback.format_exc()})
        return 1

    if not hasattr(module, "MyPlacer"):
        _emit({"summary": True, "error": "no_MyPlacer_class"})
        return 1

    # Wall-clock budgeting across the benchmark sweep.
    # The evaluator gives us 1200s total (20 min). We leave ~20s of headroom
    # for benchmark loading, proxy cost computation, and process tear-down.
    # The remaining ~1180s is split across benchmarks proportional to
    # n_hard_macros, with a per-benchmark floor of MIN_BENCH_BUDGET so tiny
    # IBMs still get usable time.
    #
    # GLOBAL_DEADLINE is the hard wall for the whole sweep — we enforce
    # it from the runner side so a single runaway benchmark cannot eat
    # the budget meant for the rest. Each per-benchmark `share` is also
    # clamped to (remaining_global_budget - tail_reserve) so an over-
    # running benchmark cannot push the sweep past the wall.
    GLOBAL_BUDGET_S = 1180.0
    MIN_BENCH_BUDGET_S = 15.0
    TAIL_RESERVE_S = 5.0  # Headroom for cost computation + summary emit.

    # Two-pass: first peek at each benchmark's n_hard_macros to compute
    # the proportional budget. The peek requires loading the benchmark,
    # which is the same I/O the main loop does — so we cache the loaded
    # benchmarks here and re-use below.
    loaded: list = []
    bench_weights: list = []
    for bench_name in bench_names:
        bench_dir = os.path.join(
            repo_root, "external", "MacroPlacement", "Testcases", "ICCAD04", bench_name
        )
        try:
            b, plc = load_benchmark_from_dir(bench_dir)
            loaded.append((bench_name, b, plc))
            bench_weights.append(float(b.num_hard_macros))
        except Exception as exc:
            loaded.append((bench_name, None, None))
            bench_weights.append(0.0)
            r = {"benchmark": bench_name, "error": f"load_failure: {exc}",
                 "traceback": traceback.format_exc()[:2000]}
            # Don't emit here yet — we'll emit in the main loop below for
            # consistent ordering with per_benchmark_results.

    total_w = sum(bench_weights)
    if total_w <= 0:
        bench_budgets = [GLOBAL_BUDGET_S / max(1, len(bench_names))] * len(bench_names)
    else:
        bench_budgets = [
            max(MIN_BENCH_BUDGET_S, GLOBAL_BUDGET_S * (w / total_w))
            for w in bench_weights
        ]

    per_benchmark_results = []
    sweep_start = time.time()
    sweep_deadline = sweep_start + GLOBAL_BUDGET_S
    for (bench_name, benchmark, plc), budget_s in zip(loaded, bench_budgets):
        if benchmark is None:
            r = {"benchmark": bench_name, "error": "load_failure (see earlier)"}
            per_benchmark_results.append(r)
            _emit(r)
            continue

        # Hard global wall: if we've already exhausted the sweep budget,
        # stop attempting and emit explicit `sweep_deadline_exceeded`
        # records for the remaining benchmarks. This converts a runaway
        # candidate from "0/17 valid" into "k/17 valid" — much richer
        # feedback for the LLM than `timeout_600s`.
        now = time.time()
        if now >= sweep_deadline - TAIL_RESERVE_S:
            r = {"benchmark": bench_name,
                 "error": "sweep_deadline_exceeded",
                 "elapsed_s": float(now - sweep_start)}
            per_benchmark_results.append(r)
            _emit(r)
            continue

        # Adaptive per-benchmark share. Two clamps:
        #   1. proportional share (`budget_s`) — fair allocation by size
        #   2. remaining global budget minus tail reserve — so we never
        #      push past 600s even if an earlier benchmark overshot.
        # On the last benchmark, give it most of what's left.
        remaining = sweep_deadline - now
        is_last = (bench_name == loaded[-1][0])
        if is_last:
            share = max(MIN_BENCH_BUDGET_S, remaining - TAIL_RESERVE_S)
        else:
            share = min(budget_s, max(MIN_BENCH_BUDGET_S,
                                      remaining - TAIL_RESERVE_S))
        # Never offer more time than the global wall actually has left.
        share = min(share, max(MIN_BENCH_BUDGET_S, remaining - TAIL_RESERVE_S))

        try:
            placer = module.MyPlacer()
            t0 = time.time()
            try:
                placement = placer.place(benchmark, place_budget_s=share)
            except TypeError:
                # Backwards-compat: legacy candidates may not accept the
                # second arg. Fall back to the no-budget call so they still
                # run; they were the slow ones we are trying to retire.
                placement = placer.place(benchmark)
            runtime_s = time.time() - t0
        except Exception as exc:
            r = {"benchmark": bench_name, "error": f"place_failure: {exc}",
                 "traceback": traceback.format_exc()[:2000]}
            per_benchmark_results.append(r)
            _emit(r)
            continue

        try:
            costs = compute_proxy_cost(placement, benchmark, plc)
        except Exception as exc:
            r = {"benchmark": bench_name, "error": f"cost_failure: {exc}",
                 "traceback": traceback.format_exc()[:2000]}
            per_benchmark_results.append(r)
            _emit(r)
            continue

        overlaps = int(costs.get("overlap_count", 0))
        valid = overlaps == 0
        r = {
            "benchmark": bench_name,
            "proxy_cost": float(costs["proxy_cost"]),
            "wirelength": float(costs["wirelength_cost"]),
            "density": float(costs["density_cost"]),
            "congestion": float(costs["congestion_cost"]),
            "overlap_count": overlaps,
            "total_overlap_area": float(costs.get("total_overlap_area", 0.0)),
            "runtime_s": runtime_s,
            "place_budget_s": float(share),
            "budget_overshoot_s": float(max(0.0, runtime_s - share)),
            "valid": valid,
        }
        per_benchmark_results.append(r)
        _emit(r)

    # Aggregate summary line so the evaluator can read one record cleanly.
    valid_costs = [r["proxy_cost"] for r in per_benchmark_results
                   if "proxy_cost" in r and r.get("valid")]
    invalid_costs = [r["proxy_cost"] for r in per_benchmark_results
                     if "proxy_cost" in r and not r.get("valid")]
    errored = [r for r in per_benchmark_results if "error" in r]
    avg_proxy = (sum(valid_costs) / len(valid_costs)) if valid_costs else float("inf")
    total_runtime = sum(r.get("runtime_s", 0.0) for r in per_benchmark_results)
    summary = {
        "summary": True,
        "n_requested": len(bench_names),
        "n_valid": len(valid_costs),
        "n_invalid": len(invalid_costs),
        "n_errored": len(errored),
        "avg_proxy": avg_proxy,
        "total_runtime_s": total_runtime,
        "per_benchmark": per_benchmark_results,
    }
    _emit(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
