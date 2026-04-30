"""
Subprocess child for shinka_v5.

Loads a candidate placer, runs it on N benchmarks, computes proxy cost via
macro_place.objective, prints ONE JSON line per benchmark to stdout plus a
final SUMMARY line. Never propagates exceptions — always emits JSON.

Two modes:
  * coordinator (default): `python runner.py <program_path> <bench1>,<bench2>,...`
    Forks one fresh subprocess per benchmark so each gets its own 12 GB AS
    budget. The coordinator handles wall-clock budgeting (proportional to
    n_hard_macros, with a per-benchmark floor) and passes a `place_budget_s`
    to each child.
  * single (`--single <program_path> <bench_name> <place_budget_s>`):
    runs ONE benchmark and emits one JSON line, then exits. This is what
    the coordinator forks. Also usable standalone for debugging.

Where each `<benchN>` is a benchmark dir name (e.g. ibm01).
"""
from __future__ import annotations

import importlib.util
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from typing import Dict, List, Tuple


def _set_resource_limits(mem_mb: int = 32768, cpu_s: int = 3600) -> None:
    """
    Cap memory and CPU so a runaway candidate cannot take down the host.

    mem_mb=32 GB: torch 2.10 reserves ~7.3 GB of VIRTUAL address space at
    import (CUDA/cuBLAS lazy regions, even on a CPU run), so a 12 GB cap
    only leaves ~4.7 GB working memory — enough for ibm01 but not ibm03+.
    32 GB gives ~24 GB working room, fits ibm14/18, and still leaves the
    743 GB host nearly untouched. The host has plenty; the bottleneck was
    a per-process AS cap that was set without accounting for torch's
    baseline.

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


def _eval_one_benchmark(program_path: str, bench_name: str,
                        place_budget_s: float) -> int:
    """Single-benchmark evaluator. Emits ONE JSON line and exits.

    Runs in its own forked process so the 12 GB AS budget is fresh: prior
    benchmarks' Benchmark/PlacementCost/autograd state cannot starve this one.
    """
    _set_resource_limits()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    try:
        from macro_place.loader import load_benchmark_from_dir
        from macro_place.objective import compute_proxy_cost
    except Exception as exc:
        _emit({"benchmark": bench_name, "error": f"import_failure: {exc}",
               "traceback": traceback.format_exc()[:2000]})
        return 1

    try:
        module = _load_module(program_path)
    except Exception as exc:
        _emit({"benchmark": bench_name, "error": f"compile_failure: {exc}",
               "traceback": traceback.format_exc()[:2000]})
        return 1

    if not hasattr(module, "MyPlacer"):
        _emit({"benchmark": bench_name, "error": "no_MyPlacer_class"})
        return 1

    bench_dir = os.path.join(
        repo_root, "external", "MacroPlacement", "Testcases", "ICCAD04", bench_name
    )
    try:
        benchmark, plc = load_benchmark_from_dir(bench_dir)
    except Exception as exc:
        _emit({"benchmark": bench_name, "error": f"load_failure: {exc}",
               "traceback": traceback.format_exc()[:2000]})
        return 1

    try:
        placer = module.MyPlacer()
        t0 = time.time()
        try:
            placement = placer.place(benchmark, place_budget_s=place_budget_s)
        except TypeError:
            # Backwards-compat: legacy candidates may not accept the second arg.
            placement = placer.place(benchmark)
        runtime_s = time.time() - t0
    except Exception as exc:
        _emit({"benchmark": bench_name, "error": f"place_failure: {exc}",
               "traceback": traceback.format_exc()[:2000]})
        return 1

    try:
        costs = compute_proxy_cost(placement, benchmark, plc)
    except Exception as exc:
        _emit({"benchmark": bench_name, "error": f"cost_failure: {exc}",
               "traceback": traceback.format_exc()[:2000]})
        return 1

    overlaps = int(costs.get("overlap_count", 0))
    valid = overlaps == 0
    _emit({
        "benchmark": bench_name,
        "proxy_cost": float(costs["proxy_cost"]),
        "wirelength": float(costs["wirelength_cost"]),
        "density": float(costs["density_cost"]),
        "congestion": float(costs["congestion_cost"]),
        "overlap_count": overlaps,
        "total_overlap_area": float(costs.get("total_overlap_area", 0.0)),
        "runtime_s": runtime_s,
        "place_budget_s": float(place_budget_s),
        "budget_overshoot_s": float(max(0.0, runtime_s - place_budget_s)),
        "valid": valid,
    })
    return 0


def _peek_n_hard_macros(repo_root: str, bench_name: str) -> int:
    """Read num_hard_macros from the processed .pt without parsing the netlist.

    Returns 0 on any failure — the coordinator falls back to equal-share
    budgeting in that case.
    """
    pt_path = os.path.join(repo_root, "benchmarks", "processed", "public",
                           f"{bench_name}.pt")
    if not os.path.exists(pt_path):
        return 0
    try:
        import torch
        d = torch.load(pt_path, weights_only=False)
        return int(d.get("num_hard_macros", 0))
    except Exception:
        return 0


def _run_subprocess(program_path: str, bench_name: str, place_budget_s: float,
                    timeout_s: float) -> Dict:
    """Fork a fresh subprocess for one benchmark and parse its JSON line.

    The child process inherits a clean address space, so the 12 GB AS rlimit
    set inside it is not contaminated by prior benchmark state.

    `timeout_s` is the subprocess wall-clock cap; should be > place_budget_s
    by a few seconds so legalize/cost/teardown can complete.
    """
    cmd = [sys.executable, os.path.abspath(__file__),
           "--single", program_path, bench_name, str(place_budget_s)]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"benchmark": bench_name,
                "error": f"subprocess_timeout_{int(timeout_s)}s",
                "place_budget_s": float(place_budget_s)}
    except Exception as exc:
        return {"benchmark": bench_name,
                "error": f"subprocess_spawn_failure: {exc}",
                "place_budget_s": float(place_budget_s)}

    stdout_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    for line in reversed(stdout_lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue

    err_tail = proc.stderr[-1000:] if proc.stderr else ""
    return {
        "benchmark": bench_name,
        "error": f"subprocess_no_output (rc={proc.returncode})",
        "stderr_tail": err_tail,
        "place_budget_s": float(place_budget_s),
    }


def main() -> int:
    # Mode 1: single-benchmark child (forked from the coordinator).
    if len(sys.argv) >= 5 and sys.argv[1] == "--single":
        program_path = sys.argv[2]
        bench_name = sys.argv[3]
        try:
            place_budget_s = float(sys.argv[4])
        except ValueError:
            place_budget_s = 60.0
        return _eval_one_benchmark(program_path, bench_name, place_budget_s)

    # Mode 2: coordinator. Fork one child per benchmark.
    if len(sys.argv) < 3:
        _emit({"summary": True,
               "error": "usage: runner.py <program_path> <bench1>[,<bench2>,...]"})
        return 1

    program_path = sys.argv[1]
    bench_csv = sys.argv[2]
    bench_names = [b.strip() for b in bench_csv.split(",") if b.strip()]

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

    # Wall-clock budgeting across the benchmark sweep.
    # The evaluator gives us 1200s total (20 min). We leave ~20s of headroom
    # for subprocess spawn overhead, summary emit, and process tear-down.
    # The remaining ~1180s is split across benchmarks proportional to
    # n_hard_macros (peeked from the processed .pt), with a per-benchmark
    # floor of MIN_BENCH_BUDGET so tiny IBMs still get usable time.
    GLOBAL_BUDGET_S = 1180.0
    MIN_BENCH_BUDGET_S = 15.0
    TAIL_RESERVE_S = 5.0
    SUBPROCESS_OVERHEAD_S = 25.0  # spawn + torch import + load_benchmark + cost
    # Was 10s. Bumped after gen_0 ibm16 ran 9.2s of placement but the
    # subprocess timed out at 88s vs an 78.7s place_budget — only 9.3s of
    # margin, eaten by spawn + import + benchmark load + compute_proxy_cost.
    # 25s leaves plenty of headroom on every benchmark.

    # Peek at n_hard_macros for proportional weighting. This is a cheap
    # `.pt` read — no full netlist parse, no PlacementCost construction.
    bench_weights: List[float] = [
        float(_peek_n_hard_macros(repo_root, b)) for b in bench_names
    ]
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
    for i, (bench_name, budget_s) in enumerate(zip(bench_names, bench_budgets)):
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
        #      push past the wall even if an earlier benchmark overshot.
        remaining = sweep_deadline - now
        is_last = (i == len(bench_names) - 1)
        if is_last:
            share = max(MIN_BENCH_BUDGET_S, remaining - TAIL_RESERVE_S)
        else:
            share = min(budget_s, max(MIN_BENCH_BUDGET_S,
                                      remaining - TAIL_RESERVE_S))
        share = min(share, max(MIN_BENCH_BUDGET_S, remaining - TAIL_RESERVE_S))

        # Subprocess timeout: place budget + overhead. Cap by remaining wall.
        sub_timeout = min(remaining - 1.0,
                          share + SUBPROCESS_OVERHEAD_S)
        sub_timeout = max(sub_timeout, MIN_BENCH_BUDGET_S + SUBPROCESS_OVERHEAD_S)

        r = _run_subprocess(program_path, bench_name, share, sub_timeout)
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
