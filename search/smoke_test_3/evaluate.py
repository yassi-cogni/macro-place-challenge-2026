"""
Shinka evaluator for smoke test #3.

Shinka invokes:
    python evaluate.py --program_path <patched_initial.py> --results_dir <subdir>

We bypass shinka.core.run_shinka_eval and do the work directly so we can keep
the same subprocess-isolation pattern smoke_test_2 already uses: candidate
placer code runs inside runner.py (a child process) so segfaults / OOMs /
runaway loops in C extensions can't take down the Shinka worker.

Files this script writes into <results_dir> (Shinka reads these):
  metrics.json   — { combined_score, public, private }
  correct.json   — { correct: bool, error: str|None }
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, Optional, Tuple


# Smoke test runs only on ibm01 (smallest, fastest). Path is relative to the
# repo root; runner.py joins it with its own computed repo_root.
DEFAULT_BENCHMARK_DIR = "external/MacroPlacement/Testcases/ICCAD04/ibm01"

# Hard wall-clock cap for the runner subprocess. ibm01 should be << 30s.
SUBPROCESS_TIMEOUT_S = 60

# Penalty score returned for any failure. Negative because higher = better;
# this guarantees a failing candidate ranks below any valid one.
FAILURE_SCORE = -1e6


def _resolve_runner() -> Tuple[str, str]:
    """
    Find runner.py and the repo root.

    Shinka copies this file into <results_dir>/evaluate.py before running it,
    so __file__-relative lookups find the results dir, NOT the task dir.
    We rely on SMOKE3_TASK_DIR (set by run.sh) to point back to the task dir
    and then walk up two levels for the repo root. Fall back to the directory
    next to this file (works when evaluate.py is invoked directly, e.g.
    during local sanity checks).
    """
    task_dir = os.environ.get("SMOKE3_TASK_DIR")
    if not task_dir:
        task_dir = os.path.dirname(os.path.abspath(__file__))
    runner = os.path.join(task_dir, "runner.py")
    repo_root = os.path.abspath(os.path.join(task_dir, "..", ".."))
    return runner, repo_root


def _run_candidate(program_path: str, benchmark_dir: str) -> Dict[str, Any]:
    """Run runner.py in a subprocess. Returns parsed JSON or an error dict."""
    runner, repo_root = _resolve_runner()
    if not os.path.exists(runner):
        return {
            "error": "runner_not_found",
            "stderr": (
                f"runner.py not found at {runner}. "
                "Set SMOKE3_TASK_DIR to the task directory."
            ),
        }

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
    last_json["_stderr_tail"] = proc.stderr[-1000:]
    return last_json


def _build_outputs(result: Dict[str, Any]) -> Tuple[Dict[str, Any], bool, Optional[str]]:
    """Translate runner's JSON into (metrics, correct, error_msg)."""
    if "error" in result:
        err = f"{result['error']}\n{result.get('stderr', '')}\n{result.get('trace', '')}".strip()
        metrics = {
            "combined_score": FAILURE_SCORE,
            "public": {"valid": False, "error": result["error"]},
            "private": {"stderr_tail": result.get("stderr", "")},
            "text_feedback": err[:4000],  # surfaces back to the LLM next iter
        }
        return metrics, False, result["error"]

    proxy = float(result["proxy_cost"])
    overlaps = int(result["overlap_count"])
    valid = bool(result["valid"])

    public = {
        "valid": valid,
        "proxy_cost": proxy,
        "wirelength": float(result["wirelength"]),
        "density": float(result["density"]),
        "congestion": float(result["congestion"]),
        "overlap_count": overlaps,
        "runtime_s": float(result["runtime_s"]),
        "benchmark": result.get("benchmark", "ibm01"),
    }
    private = {
        "total_overlap_area": float(result.get("total_overlap_area", 0.0)),
    }

    if valid:
        metrics = {
            "combined_score": -proxy,  # Shinka maximizes; we want low proxy
            "public": public,
            "private": private,
        }
        return metrics, True, None

    # Overlapping placement — invalid but we still surface the proxy so the
    # LLM can see "you almost made it" rather than just FAILURE.
    metrics = {
        "combined_score": -proxy - 100.0,  # -100 = overlap penalty
        "public": public,
        "private": private,
        "text_feedback": (
            f"Placement is invalid: {overlaps} hard-macro overlaps. Hard "
            "macros must not overlap. proxy_cost was "
            f"{proxy:.4f} (would have been the score if valid)."
        ),
    }
    return metrics, False, f"{overlaps}_overlaps"


def main(program_path: str, results_dir: str) -> None:
    os.makedirs(results_dir, exist_ok=True)
    raw = _run_candidate(program_path, DEFAULT_BENCHMARK_DIR)
    metrics, correct, err = _build_outputs(raw)

    metrics_path = os.path.join(results_dir, "metrics.json")
    correct_path = os.path.join(results_dir, "correct.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(correct_path, "w") as f:
        json.dump({"correct": correct, "error": err}, f, indent=2)

    print(f"correct={correct} combined_score={metrics['combined_score']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shinka evaluator for smoke test #3")
    parser.add_argument("--program_path", required=True,
                        help="Path to candidate program emitted by Shinka")
    parser.add_argument("--results_dir", required=True,
                        help="Where to write metrics.json and correct.json")
    args = parser.parse_args()
    main(args.program_path, args.results_dir)
