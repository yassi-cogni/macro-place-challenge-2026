"""
Subprocess child for mononoke_v5.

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

    per_benchmark_results = []
    for bench_name in bench_names:
        bench_dir = os.path.join(
            repo_root, "external", "MacroPlacement", "Testcases", "ICCAD04", bench_name
        )
        try:
            benchmark, plc = load_benchmark_from_dir(bench_dir)
        except Exception as exc:
            r = {"benchmark": bench_name, "error": f"load_failure: {exc}",
                 "traceback": traceback.format_exc()[:2000]}
            per_benchmark_results.append(r)
            _emit(r)
            continue

        try:
            placer = module.MyPlacer()
            # Snapshot initial hard-macro positions BEFORE place() so we can
            # measure how many macros the placer actually moved (v5 movement
            # diagnostic).
            n_hard = int(getattr(benchmark, "num_hard_macros", benchmark.num_macros))
            initial_hard_pos = benchmark.macro_positions[:n_hard].clone().detach().cpu().numpy()
            t0 = time.time()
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

        # v5 CHANGE 3: movement diagnostic — how many hard macros actually
        # moved compared to their initial position. Cheap (one numpy diff).
        try:
            final_hard_pos = placement[:n_hard].detach().cpu().numpy()
            deltas = final_hard_pos - initial_hard_pos
            per_macro_dist = (deltas[:, 0] ** 2 + deltas[:, 1] ** 2) ** 0.5
            n_moved = int((per_macro_dist > 0.01).sum())
            frac_moved = float(n_moved / max(n_hard, 1))
        except Exception:
            n_moved = -1
            frac_moved = -1.0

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
            "valid": valid,
            # v5 CHANGE 3: movement diagnostic.
            "n_hard_macros": n_hard,
            "n_moved_macros": n_moved,
            "frac_moved_macros": frac_moved,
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
