"""
Subprocess child for smoke test #3 (Shinka).

Loads an evolved candidate placer, runs it on a single benchmark (ibm01 by
default), computes proxy cost via macro_place.objective, and prints ONE JSON
line to stdout. Never propagates exceptions — always emits JSON so the
parent evaluator can parse it.

Identical in spirit to search/smoke_test_2/runner.py. Keeping a per-run-dir
copy so reproducing this run only requires the files in this directory.

Invoked as:
    python runner.py <program_path> [<benchmark_dir>]
"""
from __future__ import annotations

import importlib.util
import json
import os
import resource
import sys
import time
import traceback


def _set_resource_limits(mem_mb: int = 8192, cpu_s: int = 600) -> None:
    """Cap memory and CPU so a runaway candidate can't take down the host."""
    try:
        soft = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (soft, soft))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    except (ValueError, OSError):
        pass


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> int:
    if len(sys.argv) < 2:
        _emit({"error": "usage: runner.py <program_path> [<benchmark_dir>]"})
        return 1

    program_path = sys.argv[1]
    benchmark_dir = (
        sys.argv[2] if len(sys.argv) > 2
        else "external/MacroPlacement/Testcases/ICCAD04/ibm01"
    )

    _set_resource_limits()

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    try:
        from macro_place.loader import load_benchmark_from_dir
        from macro_place.objective import compute_proxy_cost
    except Exception as exc:
        _emit({"error": f"import_failure: {exc}", "trace": traceback.format_exc()})
        return 1

    try:
        benchmark, plc = load_benchmark_from_dir(
            os.path.join(repo_root, benchmark_dir)
        )
    except Exception as exc:
        _emit({"error": f"load_failure: {exc}", "trace": traceback.format_exc()})
        return 1

    try:
        spec = importlib.util.spec_from_file_location("candidate", program_path)
        if spec is None or spec.loader is None:
            _emit({"error": "spec_failure"})
            return 1
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:
        _emit({"error": f"compile_failure: {exc}", "trace": traceback.format_exc()})
        return 1

    if not hasattr(module, "MyPlacer"):
        _emit({"error": "no_MyPlacer_class"})
        return 1

    try:
        placer = module.MyPlacer()
        t0 = time.time()
        placement = placer.place(benchmark)
        runtime_s = time.time() - t0
    except Exception as exc:
        _emit({"error": f"place_failure: {exc}", "trace": traceback.format_exc()})
        return 1

    try:
        costs = compute_proxy_cost(placement, benchmark, plc)
    except Exception as exc:
        _emit({"error": f"cost_failure: {exc}", "trace": traceback.format_exc()})
        return 1

    overlaps = int(costs.get("overlap_count", 0))
    valid = overlaps == 0
    _emit(
        {
            "benchmark": benchmark.name,
            "proxy_cost": float(costs["proxy_cost"]),
            "wirelength": float(costs["wirelength_cost"]),
            "density": float(costs["density_cost"]),
            "congestion": float(costs["congestion_cost"]),
            "overlap_count": overlaps,
            "total_overlap_area": float(costs.get("total_overlap_area", 0.0)),
            "runtime_s": runtime_s,
            "valid": valid,
        }
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
