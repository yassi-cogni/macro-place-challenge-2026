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
        import time
        rng = np.random.RandomState(42)

        n_macros = benchmark.num_macros
        port_pos = benchmark.port_positions.numpy().astype(np.float64)
        soft_pos = benchmark.macro_positions[n_hard:n_macros].numpy().astype(np.float64)

        # Build all_xy: unified position array for macros + ports
        all_xy = np.concatenate([pos, soft_pos, port_pos], axis=0)

        half_w = sizes_np[:, 0] / 2.0
        half_h = sizes_np[:, 1] / 2.0

        # First, verify legalization didn't leave overlaps. If it did, re-legalize more carefully.
        ovlp_mat = all_overlaps_vectorized(pos, sizes_np, gap=0.01)
        if ovlp_mat.any():
            # Re-legalize with a better approach: place macros one by one, largest first
            order = sorted(range(n_hard), key=lambda i: -sizes_np[i, 0] * sizes_np[i, 1])
            placed_mask = np.zeros(n_hard, dtype=bool)
            
            for idx in order:
                if not movable[idx]:
                    placed_mask[idx] = True
                    continue
                
                # Check if current position is overlap-free with already-placed macros
                ok = True
                if placed_mask.any():
                    placed_idx = np.where(placed_mask)[0]
                    dx_arr = np.abs(pos[idx, 0] - pos[placed_idx, 0])
                    dy_arr = np.abs(pos[idx, 1] - pos[placed_idx, 1])
                    sx = (sizes_np[idx, 0] + sizes_np[placed_idx, 0]) / 2.0 + 0.05
                    sy = (sizes_np[idx, 1] + sizes_np[placed_idx, 1]) / 2.0 + 0.05
                    if np.any((dx_arr < sx) & (dy_arr < sy)):
                        ok = False
                
                if ok:
                    placed_mask[idx] = True
                    continue
                
                # Try spiral search from current position
                step = max(sizes_np[idx, 0], sizes_np[idx, 1]) * 0.5
                found = False
                for radius in range(1, 200):
                    if found:
                        break
                    for dxm in range(-radius, radius + 1):
                        if found:
                            break
                        for dym in range(-radius, radius + 1):
                            if abs(dxm) != radius and abs(dym) != radius:
                                continue
                            cx = float(np.clip(pos[idx, 0] + dxm * step,
                                               half_w[idx], cw - half_w[idx]))
                            cy = float(np.clip(pos[idx, 1] + dym * step,
                                               half_h[idx], ch - half_h[idx]))
                            if placed_mask.any():
                                placed_idx = np.where(placed_mask)[0]
                                dx_arr = np.abs(cx - pos[placed_idx, 0])
                                dy_arr = np.abs(cy - pos[placed_idx, 1])
                                sx = (sizes_np[idx, 0] + sizes_np[placed_idx, 0]) / 2.0 + 0.05
                                sy = (sizes_np[idx, 1] + sizes_np[placed_idx, 1]) / 2.0 + 0.05
                                if np.any((dx_arr < sx) & (dy_arr < sy)):
                                    continue
                            pos[idx] = np.array([cx, cy])
                            found = True
                            break
                placed_mask[idx] = True
            
            # Update all_xy with corrected positions
            all_xy[:n_hard] = pos

        # Precompute net data structures
        macro_nets = [[] for _ in range(n_hard)]
        net_arrays = []
        for ni, net in enumerate(benchmark.net_nodes):
            arr = net.numpy().astype(np.int64)
            net_arrays.append(arr)
            if len(arr) < 2:
                continue
            for node in arr:
                node_int = int(node)
                if node_int < n_hard and movable[node_int]:
                    macro_nets[node_int].append(ni)

        movable_indices = np.where(movable)[0]
        n_movable = len(movable_indices)

        if n_movable > 0:
            # Compute HPWL for a list of net indices
            def compute_nets_hpwl(net_indices):
                total = 0.0
                for ni in net_indices:
                    arr = net_arrays[ni]
                    if len(arr) < 2:
                        continue
                    coords = all_xy[arr]
                    total += (coords[:, 0].max() - coords[:, 0].min() +
                              coords[:, 1].max() - coords[:, 1].min())
                return total

            def clamp_pos(xy, idx):
                return np.array([
                    np.clip(xy[0], half_w[idx], cw - half_w[idx]),
                    np.clip(xy[1], half_h[idx], ch - half_h[idx])
                ])

            # Compute net centroid for a macro
            def net_centroid(macro_idx):
                nets = macro_nets[macro_idx]
                if not nets:
                    return None
                xs, ys, cnt = 0.0, 0.0, 0
                for ni in nets:
                    arr = net_arrays[ni]
                    for node in arr:
                        ni2 = int(node)
                        if ni2 != macro_idx:
                            xs += all_xy[ni2, 0]
                            ys += all_xy[ni2, 1]
                            cnt += 1
                if cnt == 0:
                    return None
                return np.array([xs / cnt, ys / cnt])

            # Collect all nets touching hard macros
            hard_net_set = set()
            for i in movable_indices:
                for ni in macro_nets[i]:
                    hard_net_set.add(ni)
            hard_net_list = list(hard_net_set)

            current_cost = compute_nets_hpwl(hard_net_list)
            best_pos = pos.copy()
            best_cost = current_cost

            # SA parameters
            time_budget = min(100.0, max(20.0, n_hard * 0.3))
            t_start = time.time()
            T_init = 0.05 * np.sqrt(cw**2 + ch**2)
            T_min = T_init * 0.0005

            iter_count = 0

            while True:
                elapsed = time.time() - t_start
                if elapsed > time_budget * 0.95:
                    break

                frac = elapsed / time_budget
                T = T_init * ((1.0 - frac) ** 2) + T_min

                # Pick random movable macro
                idx = int(movable_indices[rng.randint(n_movable)])
                old_pos_i = pos[idx].copy()

                r = rng.random()
                if r < 0.35:
                    # SHIFT: random perturbation scaled by temperature
                    scale = (T / T_init) * max(cw, ch) * 0.15
                    delta = rng.normal(0, scale, 2)
                    new_pos_i = clamp_pos(old_pos_i + delta, idx)
                elif r < 0.7:
                    # MOVE toward net centroid
                    cent = net_centroid(idx)
                    if cent is None:
                        iter_count += 1
                        continue
                    alpha = rng.uniform(0.05, 0.6)
                    new_pos_i = clamp_pos(old_pos_i + alpha * (cent - old_pos_i), idx)
                else:
                    # SWAP: pick another movable macro, swap positions
                    idx2 = int(movable_indices[rng.randint(n_movable)])
                    if idx2 == idx:
                        iter_count += 1
                        continue
                    old_pos_j = pos[idx2].copy()  # SAVE BEFORE MODIFYING
                    new_pos_i = clamp_pos(old_pos_j.copy(), idx)
                    new_pos_j = clamp_pos(old_pos_i.copy(), idx2)

                    # Apply swap
                    pos[idx] = new_pos_i
                    pos[idx2] = new_pos_j
                    all_xy[idx] = new_pos_i
                    all_xy[idx2] = new_pos_j

                    # Check overlaps
                    if (overlaps_vectorized(pos, sizes_np, idx, gap=0.01) or
                        overlaps_vectorized(pos, sizes_np, idx2, gap=0.01)):
                        # Revert
                        pos[idx] = old_pos_i
                        pos[idx2] = old_pos_j
                        all_xy[idx] = old_pos_i
                        all_xy[idx2] = old_pos_j
                        iter_count += 1
                        continue

                    # Compute cost delta for affected nets
                    affected = set(macro_nets[idx]) | set(macro_nets[idx2])
                    if affected:
                        aff_list = list(affected)
                        new_partial = compute_nets_hpwl(aff_list)
                        # Revert to compute old
                        all_xy[idx] = old_pos_i
                        all_xy[idx2] = old_pos_j
                        old_partial = compute_nets_hpwl(aff_list)
                        delta_cost = new_partial - old_partial
                    else:
                        delta_cost = 0.0

                    if delta_cost < 0 or rng.random() < np.exp(-delta_cost / max(T, 1e-10)):
                        # Accept: restore new positions in all_xy
                        all_xy[idx] = new_pos_i
                        all_xy[idx2] = new_pos_j
                        current_cost += delta_cost
                        if current_cost < best_cost:
                            best_cost = current_cost
                            best_pos = pos.copy()
                    else:
                        # Reject: revert pos
                        pos[idx] = old_pos_i
                        pos[idx2] = old_pos_j
                        # all_xy already reverted above
                    iter_count += 1
                    continue

                # Single-macro move (SHIFT or CENTROID)
                pos[idx] = new_pos_i
                all_xy[idx] = new_pos_i

                if overlaps_vectorized(pos, sizes_np, idx, gap=0.01):
                    pos[idx] = old_pos_i
                    all_xy[idx] = old_pos_i
                    iter_count += 1
                    continue

                # Compute cost delta
                affected_nets = macro_nets[idx]
                if affected_nets:
                    new_partial = compute_nets_hpwl(affected_nets)
                    all_xy[idx] = old_pos_i
                    old_partial = compute_nets_hpwl(affected_nets)
                    delta_cost = new_partial - old_partial
                else:
                    delta_cost = 0.0

                if delta_cost < 0 or rng.random() < np.exp(-delta_cost / max(T, 1e-10)):
                    all_xy[idx] = new_pos_i
                    current_cost += delta_cost
                    if current_cost < best_cost:
                        best_cost = current_cost
                        best_pos = pos.copy()
                else:
                    pos[idx] = old_pos_i
                    # all_xy[idx] already set to old_pos_i

                iter_count += 1

            # Restore best
            pos[:] = best_pos
            all_xy[:n_hard] = best_pos

        # Final safety check: verify no overlaps remain
        ovlp_final = all_overlaps_vectorized(pos, sizes_np, gap=0.01)
        if ovlp_final.any():
            # Emergency re-legalize
            pos = _legalize(pos, sizes_np, movable, cw, ch)
        # EVOLVE-BLOCK-END

        # Build full placement output (soft macros stay at initial positions).
        full_pos = benchmark.macro_positions.clone()
        full_pos[:n_hard] = torch.tensor(pos, dtype=torch.float32)
        return full_pos
