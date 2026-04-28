"""
Smoke test #3 — Shinka task-contract version of smoke_test_2's seed.

Same idea as search/smoke_test_2/initial_program.py: legalize hard macros and
expose an EVOLVE-BLOCK for the LLM to add a refinement step.

Differences vs smoke_test_2:
  - Adds `run_experiment(...)` (Shinka entry point) that constructs MyPlacer,
    loads the benchmark, computes proxy_cost, and returns a dict the
    evaluator can validate. Subprocess isolation moves up into evaluate.py
    (which calls runner.py) — this file is imported in-process by the runner
    only, never by Shinka itself.
  - Filename `initial.py` (Shinka's task-contract requires `initial.<ext>`).

Standalone proxy on ibm01 (legalize-only, no LLM mutation): ~1.225, matching
smoke_test_2's seed.
"""
from __future__ import annotations

import numpy as np
import torch
from macro_place.benchmark import Benchmark


def _legalize(pos: np.ndarray, sizes: np.ndarray, movable: np.ndarray,
              cw: float, ch: float) -> np.ndarray:
    """Greedy spiral legalization. Snap each movable macro to nearest free spot."""
    n = pos.shape[0]
    half_w = sizes[:, 0] / 2.0
    half_h = sizes[:, 1] / 2.0
    sep_x = (sizes[:, 0:1] + sizes[:, 0:1].T) / 2.0
    sep_y = (sizes[:, 1:2] + sizes[:, 1:2].T) / 2.0
    order = sorted(range(n), key=lambda i: -sizes[i, 0] * sizes[i, 1])
    placed = np.zeros(n, dtype=bool)
    legal = pos.copy()
    GAP = 0.05
    for idx in order:
        if not movable[idx]:
            placed[idx] = True
            continue
        if placed.any():
            dx = np.abs(legal[idx, 0] - legal[:, 0])
            dy = np.abs(legal[idx, 1] - legal[:, 1])
            c = (dx < sep_x[idx] + GAP) & (dy < sep_y[idx] + GAP) & placed
            c[idx] = False
            if not c.any():
                placed[idx] = True
                continue
        step = max(sizes[idx, 0], sizes[idx, 1]) * 0.25
        best_p = legal[idx].copy()
        best_d = float("inf")
        for r in range(1, 100):
            found = False
            for dxm in range(-r, r + 1):
                for dym in range(-r, r + 1):
                    if abs(dxm) != r and abs(dym) != r:
                        continue
                    cx = float(np.clip(pos[idx, 0] + dxm * step, half_w[idx], cw - half_w[idx]))
                    cy = float(np.clip(pos[idx, 1] + dym * step, half_h[idx], ch - half_h[idx]))
                    if placed.any():
                        dx2 = np.abs(cx - legal[:, 0])
                        dy2 = np.abs(cy - legal[:, 1])
                        c2 = (dx2 < sep_x[idx] + GAP) & (dy2 < sep_y[idx] + GAP) & placed
                        c2[idx] = False
                        if c2.any():
                            continue
                    d = (cx - pos[idx, 0]) ** 2 + (cy - pos[idx, 1]) ** 2
                    if d < best_d:
                        best_d = d
                        best_p = np.array([cx, cy])
                        found = True
            if found:
                break
        legal[idx] = best_p
        placed[idx] = True
    return legal


class MyPlacer:
    """Minimal placer with an EVOLVE-BLOCK for the LLM to fill in."""

    def place(self, benchmark: Benchmark) -> torch.Tensor:
        n_hard = benchmark.num_hard_macros
        sizes_np = benchmark.macro_sizes[:n_hard].numpy().astype(np.float64)
        cw = float(benchmark.canvas_width)
        ch = float(benchmark.canvas_height)
        movable = benchmark.get_movable_mask()[:n_hard].numpy()

        pos = benchmark.macro_positions[:n_hard].numpy().copy().astype(np.float64)
        pos = _legalize(pos, sizes_np, movable, cw, ch)

        # EVOLVE-BLOCK-START
        # The LLM may add an optimization step here that improves `pos`.
        # Inputs available: pos (np.ndarray [n_hard,2]), sizes_np ([n_hard,2]),
        # movable (bool [n_hard]), cw, ch (canvas), benchmark (full Benchmark
        # object — has macro_positions, net_nodes, num_hard_macros, etc.).
        #
        # Constraints:
        #  - Hard macros [0, n_hard) must NOT overlap each other.
        #  - All macros must stay inside [0, cw] x [0, ch] (positions are centers).
        #  - movable[i] == False => pos[i] must not change.
        #
        # Ideas: simulated annealing with SHIFT/SWAP moves, force-directed
        # gradient steps minimizing wirelength, rip-up-and-reinsert worst macros.
        # Whatever you do, keep total runtime well under 60s on ibm01.
        pass
        # EVOLVE-BLOCK-END

        full_pos = benchmark.macro_positions.clone()
        full_pos[:n_hard] = torch.tensor(pos, dtype=torch.float32)
        return full_pos


def run_experiment(benchmark_dir: str = "external/MacroPlacement/Testcases/ICCAD04/ibm01",
                   **_kwargs) -> dict:
    """
    Shinka entry point. Loads the benchmark, runs MyPlacer, computes proxy
    cost. Returns a dict consumed by evaluate.py's validate_fn / aggregate_fn.

    NOTE: This function is invoked by runner.py (subprocess) — Shinka itself
    never imports this file directly. evaluate.py is the Shinka-facing entry
    point and shells out to runner.py for crash isolation.
    """
    import os
    import time
    from macro_place.loader import load_benchmark_from_dir
    from macro_place.objective import compute_proxy_cost

    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )
    benchmark, plc = load_benchmark_from_dir(os.path.join(repo_root, benchmark_dir))

    placer = MyPlacer()
    t0 = time.time()
    placement = placer.place(benchmark)
    runtime_s = time.time() - t0

    costs = compute_proxy_cost(placement, benchmark, plc)
    overlaps = int(costs.get("overlap_count", 0))
    return {
        "benchmark": benchmark.name,
        "proxy_cost": float(costs["proxy_cost"]),
        "wirelength": float(costs["wirelength_cost"]),
        "density": float(costs["density_cost"]),
        "congestion": float(costs["congestion_cost"]),
        "overlap_count": overlaps,
        "total_overlap_area": float(costs.get("total_overlap_area", 0.0)),
        "runtime_s": runtime_s,
        "valid": overlaps == 0,
    }
