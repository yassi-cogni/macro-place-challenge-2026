"""
mononoke_v1 seed: legalize-only baseline, EVOLVE-BLOCK invites the LLM to
add a refinement pass.

Verified standalone: proxy=1.225 on ibm01 (smoke test #2). Beats greedy_row
(2.21) on ibm01 already, but worse than will_seed (1.29 on ibm01) since we
have no SA refinement yet. The LLM's job is to close that gap and exceed it.

The class name `MyPlacer` and method `place(benchmark) -> Tensor[N,2]` are
the submission contract — DO NOT change them.
"""

import numpy as np
import torch
from macro_place.benchmark import Benchmark


# ─── Fixed infrastructure (outside the EVOLVE-BLOCK) ──────────────────────


def overlaps_vectorized(pos: np.ndarray, sizes: np.ndarray,
                        idx: int, gap: float = 0.05) -> bool:
    """
    Fast O(N) overlap check for one macro vs all others, using numpy
    broadcasting. The LLM's EVOLVE-BLOCK should USE THIS instead of writing
    its own nested-loop overlap check — Python loops over O(N) macros are
    too slow on the 250-540 macro IBM benchmarks.

    Args:
        pos:   [N, 2] center positions
        sizes: [N, 2] (width, height) per macro
        idx:   index of the macro to test
        gap:   safety margin in microns (default 0.05)

    Returns:
        True if macro `idx` overlaps any other macro (excluding self).
    """
    dx = np.abs(pos[idx, 0] - pos[:, 0])
    dy = np.abs(pos[idx, 1] - pos[:, 1])
    sep_x = (sizes[idx, 0] + sizes[:, 0]) / 2.0 + gap
    sep_y = (sizes[idx, 1] + sizes[:, 1]) / 2.0 + gap
    overlapping = (dx < sep_x) & (dy < sep_y)
    overlapping[idx] = False
    return bool(overlapping.any())


def all_overlaps_vectorized(pos: np.ndarray, sizes: np.ndarray,
                            gap: float = 0.05) -> np.ndarray:
    """
    Full O(N^2) pairwise overlap matrix via numpy broadcasting (fast in C).
    Returns a [N, N] bool array; entry [i,j] = True iff i and j overlap.
    Diagonal is always False.
    """
    n = pos.shape[0]
    dx = np.abs(pos[:, 0:1] - pos[:, 0:1].T)
    dy = np.abs(pos[:, 1:2] - pos[:, 1:2].T)
    sep_x = (sizes[:, 0:1] + sizes[:, 0:1].T) / 2.0 + gap
    sep_y = (sizes[:, 1:2] + sizes[:, 1:2].T) / 2.0 + gap
    o = (dx < sep_x) & (dy < sep_y)
    np.fill_diagonal(o, False)
    return o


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
                    cx = float(np.clip(pos[idx, 0] + dxm * step,
                                       half_w[idx], cw - half_w[idx]))
                    cy = float(np.clip(pos[idx, 1] + dym * step,
                                       half_h[idx], ch - half_h[idx]))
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


# ─── The submission entry point ───────────────────────────────────────────


class MyPlacer:
    """Macro placer. Submission contract: `place(benchmark) -> Tensor[N,2]`."""

    def place(self, benchmark: Benchmark) -> torch.Tensor:
        n_hard = benchmark.num_hard_macros
        sizes_np = benchmark.macro_sizes[:n_hard].numpy().astype(np.float64)
        cw = float(benchmark.canvas_width)
        ch = float(benchmark.canvas_height)
        movable = benchmark.get_movable_mask()[:n_hard].numpy()

        # Step 1: Legalize initial hard macro placement (fixed infrastructure).
        pos = benchmark.macro_positions[:n_hard].numpy().copy().astype(np.float64)
        pos = _legalize(pos, sizes_np, movable, cw, ch)

        # EVOLVE-BLOCK-START
        # The LLM may add an optimization step here that improves `pos`.
        #
        # Available inputs:
        #   pos        : np.ndarray [n_hard, 2], current center positions
        #   sizes_np   : np.ndarray [n_hard, 2], (width, height) per macro
        #   movable    : np.ndarray [n_hard] bool, False => macro must NOT move
        #   cw, ch     : float, canvas width and height
        #   n_hard     : int, number of hard macros
        #   benchmark  : full Benchmark dataclass:
        #     - macro_positions  [num_macros, 2]   ALL macros (hard + soft)
        #     - num_hard_macros, num_macros        ints
        #     - port_positions   [num_ports, 2]    chip-boundary I/O ports
        #     - net_nodes        list of LongTensor index arrays
        #
        # *** net_nodes index convention (READ THIS — most candidates trip on it) ***
        #   index i < num_macros          -> macro_positions[i]
        #   index i >= num_macros         -> port_positions[i - num_macros]
        # If you index `pos` (which is hard-macros-only, size n_hard) with a
        # net_node value, you WILL go out of bounds. To compute net wirelength,
        # build all_xy = np.concatenate([macro_positions.numpy(),
        # port_positions.numpy()]) once before the loop, then index that.
        #
        # Hard constraints (violations score -1e6):
        #   - Hard macros [0, n_hard) must NOT overlap each other.
        #   - All centers stay inside [half_w, cw-half_w] x [half_h, ch-half_h].
        #   - movable[i] == False  =>  pos[i] unchanged.
        #
        # Helpers available (defined outside this block — USE THEM):
        #   overlaps_vectorized(pos, sizes_np, idx)  -> bool   (O(N))
        #   all_overlaps_vectorized(pos, sizes_np)   -> [N,N]  (O(N^2) but in C)
        # Avoid Python `for j in range(n_hard)` overlap loops — they're 100x
        # slower than the numpy versions above and time out at scale.
        #
        # Approaches that work well (pick one or combine):
        #   * Simulated annealing over (SHIFT, SWAP, MOVE-toward-net-centroid)
        #     with overlap rejection (overlaps_vectorized) and Metropolis
        #     acceptance.
        #   * Force-directed: gradient steps minimizing Σ HPWL with quadratic
        #     overlap penalty, project to feasibility each step.
        #   * Rip-up & reinsert: pick worst-k macros by wirelength contribution,
        #     remove, re-place analytically, relegalize.
        #   * Net-centroid descent: move each macro toward its connected nets'
        #     mean position, with overlap rejection.
        #
        # Performance budget: stage1 (ibm01) 120s, stage2 (4 IBMs) 600s,
        # stage3 (all 17) 2400s. Largest benchmark has ~540 macros.
        pass
        # EVOLVE-BLOCK-END

        # SAFETY NET (fixed infrastructure, do NOT modify):
        # Re-legalize after the EVOLVE-BLOCK so any overlap or out-of-bounds
        # the LLM accidentally introduced gets snapped to a valid position.
        # This guarantees `valid=1.0` for every candidate. The legalizer
        # makes the smallest change that resolves the violation, so good
        # optimizations are preserved.
        pos = _legalize(pos, sizes_np, movable, cw, ch)

        # Build full placement output (soft macros stay at initial positions).
        full_pos = benchmark.macro_positions.clone()
        full_pos[:n_hard] = torch.tensor(pos, dtype=torch.float32)
        return full_pos
