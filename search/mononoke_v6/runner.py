"""
Subprocess child for mononoke_v1.

Loads a candidate placer, runs it on N benchmarks, computes proxy cost via
macro_place.objective, prints ONE JSON line per benchmark to stdout plus a
final SUMMARY line. Never propagates exceptions — always emits JSON.

Two modes:
  * coordinator (default): `python runner.py <program_path> <bench1>,<bench2>,...`
    Forks one fresh subprocess per benchmark so each gets its own 12 GB AS
    budget — leftover state from one benchmark cannot poison the next.
  * single (`--single <bench_name>`): runs ONE benchmark and emits one JSON
    line, then exits. This is what the coordinator forks. Also usable
    standalone for debugging.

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
from typing import Dict


def _set_resource_limits(mem_mb: int = 32768, cpu_s: int = 3600) -> None:
    """
    Cap memory and CPU so a runaway candidate cannot take down the host.

    mem_mb=32 GB: torch 2.10 reserves ~7.3 GB of VIRTUAL address space at
    import (CUDA/cuBLAS lazy regions, even on a CPU run), so a 12 GB cap
    only leaves ~4.7 GB working memory — enough for ibm01 but not ibm03+.
    32 GB gives ~24 GB working room, fits ibm14/18, and still leaves the
    743 GB host nearly untouched.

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


def _eval_one_benchmark(program_path: str, bench_name: str) -> int:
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
        "valid": valid,
    })
    return 0


def _run_subprocess(program_path: str, bench_name: str,
                    timeout_s: float = 2400.0) -> Dict:
    """Fork a fresh subprocess for one benchmark and parse its JSON line.

    The child process inherits a clean address space, so the 12 GB AS rlimit
    set inside it is not contaminated by prior benchmark state. This is the
    fix for the cross-benchmark AS-fragmentation bug that made every
    benchmark beyond ibm01 fail with MemoryError.
    """
    cmd = [sys.executable, os.path.abspath(__file__),
           "--single", program_path, bench_name]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {"benchmark": bench_name,
                "error": f"subprocess_timeout_{int(timeout_s)}s"}
    except Exception as exc:
        return {"benchmark": bench_name, "error": f"subprocess_spawn_failure: {exc}"}

    # Parse the LAST non-empty JSON line from stdout. The child emits exactly
    # one JSON record on success; on a hard crash (segfault, OOM kill) stdout
    # may be empty and we synthesize an error record.
    stdout_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    for line in reversed(stdout_lines):
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue

    # No parseable record. Synthesize from exit code + stderr tail.
    err_tail = proc.stderr[-1000:] if proc.stderr else ""
    return {
        "benchmark": bench_name,
        "error": f"subprocess_no_output (rc={proc.returncode})",
        "stderr_tail": err_tail,
    }


def main() -> int:
    # Mode 1: single-benchmark child (forked from the coordinator).
    if len(sys.argv) >= 4 and sys.argv[1] == "--single":
        program_path = sys.argv[2]
        bench_name = sys.argv[3]
        return _eval_one_benchmark(program_path, bench_name)

    # Mode 2: coordinator. Fork one child per benchmark.
    if len(sys.argv) < 3:
        _emit({"summary": True,
               "error": "usage: runner.py <program_path> <bench1>[,<bench2>,...]"})
        return 1

    program_path = sys.argv[1]
    bench_csv = sys.argv[2]
    bench_names = [b.strip() for b in bench_csv.split(",") if b.strip()]

    per_benchmark_results = []
    for bench_name in bench_names:
        r = _run_subprocess(program_path, bench_name)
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
