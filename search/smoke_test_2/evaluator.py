"""
OpenEvolve evaluator for smoke test #2.

Runs the candidate placer in a SUBPROCESS via runner.py so crashes (segfaults,
OOM, infinite loops in C extensions) cannot take down the OpenEvolve worker.
Parses one JSON line from runner stdout. Returns metrics dict including
`combined_score = -proxy_cost` (higher = better, OpenEvolve maximizes).

Smoke test scope: ibm01 only, no cascade. Larger runs will define
evaluate_stage1/2/3 to gate progressively more benchmarks.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Dict


# Smoke test runs only on ibm01 (smallest, fastest)
DEFAULT_BENCHMARK_DIR = "external/MacroPlacement/Testcases/ICCAD04/ibm01"

# Hard wall-clock cap for the runner subprocess. If it exceeds this we kill it
# and treat it as an invalid candidate. ibm01 should be << 30s normally.
SUBPROCESS_TIMEOUT_S = 60

# Penalty score returned for any failure. Negative because higher = better;
# this guarantees a failing candidate ranks below any valid one.
FAILURE_SCORE = -1e6


def _run_candidate(program_path: str, benchmark_dir: str) -> Dict[str, Any]:
    """Run runner.py in a subprocess. Returns parsed JSON or an error dict."""
    here = os.path.dirname(os.path.abspath(__file__))
    runner = os.path.join(here, "runner.py")
    repo_root = os.path.abspath(os.path.join(here, "..", ".."))

    try:
        proc = subprocess.run(
            [sys.executable, runner, program_path, benchmark_dir],
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_S,
            cwd=repo_root,
        )
    except subprocess.TimeoutExpired:
        return {"error": "timeout", "stderr": ""}
    except Exception as exc:
        return {"error": f"subprocess_failure: {exc}", "stderr": ""}

    if proc.returncode != 0 and not proc.stdout.strip():
        return {
            "error": f"runner_exit_{proc.returncode}",
            "stderr": proc.stderr[-1000:],
        }

    # Find the last JSON line in stdout (allows debug prints above it).
    last_json = None
    for line in proc.stdout.strip().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            last_json = json.loads(line)
        except json.JSONDecodeError:
            continue

    if last_json is None:
        return {"error": "no_json_output", "stderr": proc.stderr[-1000:]}
    return last_json


def evaluate(program_path: str) -> Dict[str, float]:
    """
    OpenEvolve calls this with a path to a temp file containing the candidate.
    Returns a metrics dict with combined_score (the only key OpenEvolve uses
    for guidance) plus diagnostic fields.
    """
    result = _run_candidate(program_path, DEFAULT_BENCHMARK_DIR)

    if "error" in result:
        return {
            "combined_score": FAILURE_SCORE,
            "valid": 0.0,
            "error": result["error"],
        }

    if not result.get("valid", False):
        # Overlapping placement — invalid but we still return the proxy so
        # OpenEvolve can see "you almost made it" rather than just FAILURE.
        return {
            "combined_score": -float(result["proxy_cost"]) - 100.0,  # -100 = overlap penalty
            "valid": 0.0,
            "proxy_cost": float(result["proxy_cost"]),
            "overlap_count": int(result["overlap_count"]),
            "runtime_s": float(result["runtime_s"]),
        }

    proxy = float(result["proxy_cost"])
    return {
        "combined_score": -proxy,         # negate: lower proxy = higher score
        "valid": 1.0,
        "proxy_cost": proxy,
        "wirelength": float(result["wirelength"]),
        "density": float(result["density"]),
        "congestion": float(result["congestion"]),
        "runtime_s": float(result["runtime_s"]),
    }
