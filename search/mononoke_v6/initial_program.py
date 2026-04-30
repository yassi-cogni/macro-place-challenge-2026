"""
mononoke_v6 seed: DREAMPlace-style analytical placer (smoothed-HPWL +
density penalty + Nesterov gradient descent + Tetris legalization), then
LLM-evolvable post-DREAMPlace polish.

History:
  * mononoke_v1–v4 seeded from a legalize+SA pipeline (v1 iter-98 winner,
    avg_proxy ≈ 1.50 on all 17). v4 plateaued near 1.50 — the SA basin is
    exhausted under any local-edit policy.
  * v5 jumps to a DIFFERENT basin: analytical global placement à la
    DREAMPlace. Standalone, the seed scores ibm01 = 1.2288 (v4 was 1.21
    on ibm01 alone but couldn't carry that to the all-17 average). The
    LLM's job is to keep the analytical solution and improve the polish
    on top of it — NOT to replace the global placement.

Why this should evolve better than v4:
  * The fixed (non-evolvable) global placement consumes the bulk of the
    runtime budget producing a placement at the right scale of fitness
    (proxy ~1.2-1.4 across IBMs). The LLM only mutates the polish step,
    which is small enough to evolve quickly without destabilizing the
    base optimum.
  * Different basin from v4 → MAP-Elites cells will not collide with v4
    history; you can run v5 alongside v4's checkpoint to compare.

The class name `MyPlacer` and method `place(benchmark) -> Tensor[N,2]` are
the submission contract — DO NOT change them.
"""

import math
import random
import time

import numpy as np
import torch

from macro_place.benchmark import Benchmark
from macro_place.dreamplace_seed import DreamPlaceSeed, DreamPlaceConfig


# ─── Fixed infrastructure (outside the EVOLVE-BLOCK) ──────────────────────


def overlaps_vectorized(pos: np.ndarray, sizes: np.ndarray,
                        idx: int, gap: float = 0.05) -> bool:
    """Fast O(N) overlap check for one macro vs all others, via numpy broadcasting."""
    dx = np.abs(pos[idx, 0] - pos[:, 0])
    dy = np.abs(pos[idx, 1] - pos[:, 1])
    sep_x = (sizes[idx, 0] + sizes[:, 0]) / 2.0 + gap
    sep_y = (sizes[idx, 1] + sizes[:, 1]) / 2.0 + gap
    overlapping = (dx < sep_x) & (dy < sep_y)
    overlapping[idx] = False
    return bool(overlapping.any())


def all_overlaps_vectorized(pos: np.ndarray, sizes: np.ndarray,
                            gap: float = 0.05) -> np.ndarray:
    """Full O(N^2) pairwise overlap matrix via numpy broadcasting (fast in C)."""
    n = pos.shape[0]
    dx = np.abs(pos[:, 0:1] - pos[:, 0:1].T)
    dy = np.abs(pos[:, 1:2] - pos[:, 1:2].T)
    sep_x = (sizes[:, 0:1] + sizes[:, 0:1].T) / 2.0 + gap
    sep_y = (sizes[:, 1:2] + sizes[:, 1:2].T) / 2.0 + gap
    o = (dx < sep_x) & (dy < sep_y)
    np.fill_diagonal(o, False)
    return o


def run_dreamplace_global(benchmark: Benchmark,
                          time_budget_s: float = 45.0,
                          gp_iters: int = 600,
                          sa_polish_iters: int = 0,
                          seed: int = 42) -> np.ndarray:
    """
    Run the analytical (gradient-based) part of the DREAMPlace seed.

    By default we DISABLE the seed's internal SA polish (sa_polish_iters=0)
    so the EVOLVE-BLOCK can supply its own polish strategy (SA, rip-up, FD,
    etc.) without doubling work.
    """
    cfg = DreamPlaceConfig(
        time_budget_s=time_budget_s,
        gp_iters=gp_iters,
        sa_polish_iters=sa_polish_iters,
        seed=seed,
    )
    placer = DreamPlaceSeed(cfg)
    out = placer.place(benchmark)
    n_hard = benchmark.num_hard_macros
    return out[:n_hard].numpy().astype(np.float64)


# ─── The submission entry point ───────────────────────────────────────────


class MyPlacer:
    """Macro placer. Submission contract: `place(benchmark) -> Tensor[N,2]`."""

    def place(self, benchmark: Benchmark) -> torch.Tensor:
        n_hard = benchmark.num_hard_macros
        sizes_np = benchmark.macro_sizes[:n_hard].numpy().astype(np.float64)
        cw = float(benchmark.canvas_width)
        ch = float(benchmark.canvas_height)
        movable = benchmark.get_movable_mask()[:n_hard].numpy()

        # Step 1: DREAMPlace-style analytical global placement (fixed).
        # Time budget split: ~70% to global placement, remainder to polish.
        # The runner's evaluator caps total wall time at ~120s/600s/2400s
        # per cascade stage; we use 45s here as a conservative single-bench
        # default and let the EVOLVE-BLOCK consume what's left.
        _t0 = time.time()
        pos = run_dreamplace_global(benchmark, time_budget_s=45.0,
                                    gp_iters=600, sa_polish_iters=0, seed=42)

        # EVOLVE-BLOCK-START
        # The LLM may add a polish step here that improves `pos`. The starting
        # point is already a good analytical placement (~1.2-1.4 on most IBMs);
        # micro-optimizations matter here, NOT structural rewrites.
        #
        # Available inputs:
        #   pos          : np.ndarray [n_hard, 2], current center positions
        #                  (coming from DREAMPlace global placement).
        #   sizes_np     : np.ndarray [n_hard, 2], (width, height) per macro
        #   movable      : np.ndarray [n_hard] bool, False => macro must NOT move
        #   cw, ch       : float, canvas width and height
        #   n_hard       : int, number of hard macros
        #   benchmark    : full Benchmark — has macro_positions [N,2], net_nodes,
        #                  num_hard_macros, port_positions, etc.
        #   _t0          : float, time.time() at entry to place()
        #
        # Hard constraints (violations score combined_score = -1e6):
        #   - Hard macros [0, n_hard) must NOT overlap each other.
        #   - All centers stay inside [half_w, cw-half_w] x [half_h, ch-half_h].
        #   - movable[i] == False  =>  pos[i] unchanged.
        #
        # Pre-imported at module scope: math, random, time, np, torch.
        #
        # Helpers: overlaps_vectorized(pos, sizes_np, idx),
        #          all_overlaps_vectorized(pos, sizes_np)
        #
        # Approaches that work well from this starting point:
        #   * Short SA polish on real HPWL (small displacement scale, ~1000-3000
        #     iters) to close the smoothed-vs-real surrogate gap.
        #   * Rip-up & reinsert: pick worst-k macros by per-net HPWL contribution,
        #     remove, re-place at net centroid, relegalize via overlap rejection.
        #   * Quadratic legalization sweep: after DREAMPlace, the layout is
        #     usually close to legal but has small-margin violations. A second
        #     Tetris pass with a tighter gap can squeeze HPWL a bit.
        #
        # NOTE: do NOT redo DREAMPlace global placement here — it has already run.
        #       The aim is to refine `pos` from its analytical starting point.
        pass
        # EVOLVE-BLOCK-END

        # Build full placement output (soft macros stay at initial positions).
        full_pos = benchmark.macro_positions.clone()
        full_pos[:n_hard] = torch.tensor(pos, dtype=torch.float32)
        return full_pos
