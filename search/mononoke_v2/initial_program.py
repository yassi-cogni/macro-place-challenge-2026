"""
mononoke_v2 seed: v1's iter-98 winner (avg_proxy = 1.5011 on all 17 IBMs).

This is significantly stronger than v1's legalize-only baseline (1.5062).
The EVOLVE-BLOCK contains a multi-phase algorithm:
  * Net-centroid descent with recomputation
  * Simulated annealing refinement
The LLM's job in v2 is to push BEYOND this — try electrostatic-density
methods, rip-up-and-reinsert, force-directed steps, etc. Tweaking constants
will not be enough; v1 already explored that.

The class name `MyPlacer` and method `place(benchmark) -> Tensor[N,2]` are
the submission contract — DO NOT change them.

PIVOT NOTE: the original v2 plan was a from-scratch DREAMPlace port. That
attempt landed at 1.28 on ibm01 (vs the v1 legalize seed's 1.22) because
smoothed HPWL + Poisson density doesn't track PlacementCost's measured
proxy_cost well. We pivoted to using v1's actual best as the seed instead.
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
        # Multi-phase: repeated centroid descent with recomputation + SA refinement
        import time as _time
        _t0 = _time.time()
        
        n_m = benchmark.num_macros
        soft_pos = benchmark.macro_positions[n_hard:n_m].numpy().copy()
        port_pos = benchmark.port_positions.numpy()
        
        # Build all_xy from current pos (hard macros) + soft + ports
        all_xy = np.concatenate([pos, soft_pos, port_pos], axis=0)
        
        # Build macro -> nets mapping for hard macros
        macro_nets = [[] for _ in range(n_hard)]
        # Also precompute net node arrays for fast access
        net_node_arrays = []
        for net_idx, net in enumerate(benchmark.net_nodes):
            narr = net.numpy()
            net_node_arrays.append(narr)
            for ni in narr:
                ni_int = int(ni)
                if ni_int < n_hard:
                    macro_nets[ni_int].append(net_idx)
        
        # Precompute: for each hard macro, the "other" nodes and weights (1/net_size)
        macro_other_nodes = [None] * n_hard
        macro_other_weights = [None] * n_hard
        for mi in range(n_hard):
            if not movable[mi]:
                continue
            nets = macro_nets[mi]
            if not nets:
                continue
            others = []
            weights = []
            for ni in nets:
                narr = net_node_arrays[ni]
                w = 1.0 / max(len(narr) - 1, 1)
                for nd in narr:
                    nd_int = int(nd)
                    if nd_int != mi:
                        others.append(nd_int)
                        weights.append(w)
            if others:
                macro_other_nodes[mi] = np.array(others, dtype=np.int64)
                w_arr = np.array(weights, dtype=np.float64)
                macro_other_weights[mi] = w_arr / w_arr.sum()
        
        half_w = sizes_np[:, 0] / 2.0
        half_h = sizes_np[:, 1] / 2.0
        movable_indices = np.where(movable)[0]
        
        def compute_centroids():
            """Recompute net-size-weighted centroids from current all_xy."""
            centroids = pos.copy()
            for mi in movable_indices:
                onodes = macro_other_nodes[mi]
                if onodes is None:
                    continue
                w = macro_other_weights[mi]
                pts = all_xy[onodes]
                centroids[mi, 0] = np.dot(w, pts[:, 0])
                centroids[mi, 1] = np.dot(w, pts[:, 1])
            return centroids
        
        def compute_macro_hpwl(mi):
            """Compute total HPWL of nets touching macro mi."""
            nets = macro_nets[mi]
            if not nets:
                return 0.0
            h = 0.0
            for ni in nets:
                c = all_xy[net_node_arrays[ni]]
                h += (c[:, 0].max() - c[:, 0].min()) + (c[:, 1].max() - c[:, 1].min())
            return h
        
        # Phase 1: Iterative centroid descent with periodic recomputation
        base_step = min(cw, ch) / max(2 * n_hard, 1)
        base_step = max(base_step, 0.5)
        _time_limit = max(10.0, min(40.0, 0.06 * n_hard))  # scale with problem size
        
        for outer in range(15):
            if _time.time() - _t0 > _time_limit * 0.20:
                break
            net_centroids = compute_centroids()
            
            for inner in range(4):
                it = outer * 4 + inner
                alpha = max(0.03, 1.0 - it * 0.015)
                step = base_step * alpha
                moved_any = False
                
                order = movable_indices.copy()
                if it > 0:
                    np.random.shuffle(order)
                
                for idx in order:
                    target = net_centroids[idx]
                    disp = target - pos[idx]
                    dist = np.sqrt(disp[0] ** 2 + disp[1] ** 2)
                    if dist < step * 0.01:
                        continue
                    
                    move_frac = min(1.0, step / dist)
                    new_pos = pos[idx] + disp * move_frac
                    new_pos[0] = float(np.clip(new_pos[0], half_w[idx], cw - half_w[idx]))
                    new_pos[1] = float(np.clip(new_pos[1], half_h[idx], ch - half_h[idx]))
                    
                    old_pos = pos[idx].copy()
                    pos[idx] = new_pos
                    
                    if not overlaps_vectorized(pos, sizes_np, idx, gap=0.05):
                        all_xy[idx] = new_pos
                        moved_any = True
                    else:
                        pos[idx] = old_pos
                
                if not moved_any:
                    break
        
        # Phase 2: Greedy local search with HPWL-guided moves
        rng = np.random.RandomState(42)
        net_centroids = compute_centroids()
        
        for gpass in range(8):
            if _time.time() - _t0 > _time_limit * 0.40:
                break
            improved_any = False
            order = movable_indices.copy()
            rng.shuffle(order)
            
            for mi in order:
                if _time.time() - _t0 > _time_limit * 0.40:
                    break
                nets = macro_nets[mi]
                if not nets:
                    continue
                
                orig_pos = pos[mi].copy()
                cur_hpwl = compute_macro_hpwl(mi)
                nc = net_centroids[mi]
                
                best_candidate = None
                best_hpwl = cur_hpwl
                max_dim = max(sizes_np[mi, 0], sizes_np[mi, 1])
                
                for frac in [1.0, 0.7, 0.4, 0.2, 0.1]:
                    dx = (nc[0] - orig_pos[0]) * frac
                    dy = (nc[1] - orig_pos[1]) * frac
                    cx = float(np.clip(orig_pos[0] + dx, half_w[mi], cw - half_w[mi]))
                    cy = float(np.clip(orig_pos[1] + dy, half_h[mi], ch - half_h[mi]))
                    candidate = np.array([cx, cy])
                    
                    pos[mi] = candidate
                    if overlaps_vectorized(pos, sizes_np, mi, gap=0.05):
                        pos[mi] = orig_pos
                        continue
                    pos[mi] = orig_pos
                    
                    all_xy[mi] = candidate
                    hpwl = compute_macro_hpwl(mi)
                    all_xy[mi] = orig_pos
                    
                    if hpwl < best_hpwl - 1e-6:
                        best_hpwl = hpwl
                        best_candidate = candidate.copy()
                
                # Axis-aligned moves toward centroid
                for frac in [0.5, 0.25]:
                    for dxi, dyi in [(nc[0] - orig_pos[0], 0.0), (0.0, nc[1] - orig_pos[1])]:
                        cx = float(np.clip(orig_pos[0] + dxi * frac, half_w[mi], cw - half_w[mi]))
                        cy = float(np.clip(orig_pos[1] + dyi * frac, half_h[mi], ch - half_h[mi]))
                        candidate = np.array([cx, cy])
                        pos[mi] = candidate
                        if overlaps_vectorized(pos, sizes_np, mi, gap=0.05):
                            pos[mi] = orig_pos
                            continue
                        pos[mi] = orig_pos
                        all_xy[mi] = candidate
                        hpwl = compute_macro_hpwl(mi)
                        all_xy[mi] = orig_pos
                        if hpwl < best_hpwl - 1e-6:
                            best_hpwl = hpwl
                            best_candidate = candidate.copy()
                
                for _ in range(4):
                    scale = max_dim * 0.15
                    dx = rng.randn() * scale
                    dy = rng.randn() * scale
                    cx = float(np.clip(orig_pos[0] + dx, half_w[mi], cw - half_w[mi]))
                    cy = float(np.clip(orig_pos[1] + dy, half_h[mi], ch - half_h[mi]))
                    candidate = np.array([cx, cy])
                    
                    pos[mi] = candidate
                    if overlaps_vectorized(pos, sizes_np, mi, gap=0.05):
                        pos[mi] = orig_pos
                        continue
                    pos[mi] = orig_pos
                    
                    all_xy[mi] = candidate
                    hpwl = compute_macro_hpwl(mi)
                    all_xy[mi] = orig_pos
                    
                    if hpwl < best_hpwl - 1e-6:
                        best_hpwl = hpwl
                        best_candidate = candidate.copy()
                
                if best_candidate is not None:
                    pos[mi] = best_candidate
                    all_xy[mi] = best_candidate
                    improved_any = True
            
            if not improved_any:
                break
            net_centroids = compute_centroids()
        
        # Phase 2b: Density spreading pass - push macros apart in crowded regions
        if _time.time() - _t0 < _time_limit * 0.55:
            n_gx = max(4, min(24, int(cw / (np.mean(sizes_np[:, 0]) * 2) + 0.5)))
            n_gy = max(4, min(24, int(ch / (np.mean(sizes_np[:, 1]) * 2) + 0.5)))
            gw = cw / n_gx
            gh = ch / n_gy
            
            # Compute density grid
            density = np.zeros((n_gx, n_gy))
            for i in range(n_hard):
                gxi = min(int(pos[i, 0] / gw), n_gx - 1)
                gyi = min(int(pos[i, 1] / gh), n_gy - 1)
                density[gxi, gyi] += sizes_np[i, 0] * sizes_np[i, 1]
            cell_area = gw * gh
            density /= cell_area
            
            # Find macros in top-20% densest cells
            flat_d = density.flatten()
            if len(flat_d) > 0:
                thresh = np.percentile(flat_d, 80)
                hot_macros = []
                for mi in movable_indices:
                    gxi = min(int(pos[mi, 0] / gw), n_gx - 1)
                    gyi = min(int(pos[mi, 1] / gh), n_gy - 1)
                    if density[gxi, gyi] >= thresh:
                        hot_macros.append(mi)
                
                for spread_pass in range(3):
                    if _time.time() - _t0 > _time_limit * 0.55:
                        break
                    rng.shuffle(hot_macros)
                    for mi in hot_macros:
                        if _time.time() - _t0 > _time_limit * 0.55:
                            break
                        orig_pos = pos[mi].copy()
                        cur_hpwl = compute_macro_hpwl(mi)
                        gxi = min(int(pos[mi, 0] / gw), n_gx - 1)
                        gyi = min(int(pos[mi, 1] / gh), n_gy - 1)
                        
                        # Find direction toward least dense neighbor
                        best_dir = None
                        min_d = density[gxi, gyi]
                        for dg in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)]:
                            ngx, ngy = gxi + dg[0], gyi + dg[1]
                            if 0 <= ngx < n_gx and 0 <= ngy < n_gy:
                                if density[ngx, ngy] < min_d:
                                    min_d = density[ngx, ngy]
                                    best_dir = dg
                        
                        if best_dir is None:
                            continue
                        
                        # Try moving in that direction at various scales
                        for scale_f in [1.5, 1.0, 0.5, 0.25]:
                            cx = float(np.clip(orig_pos[0] + best_dir[0] * gw * scale_f, half_w[mi], cw - half_w[mi]))
                            cy = float(np.clip(orig_pos[1] + best_dir[1] * gh * scale_f, half_h[mi], ch - half_h[mi]))
                            candidate = np.array([cx, cy])
                            pos[mi] = candidate
                            if overlaps_vectorized(pos, sizes_np, mi, gap=0.05):
                                pos[mi] = orig_pos
                                continue
                            pos[mi] = orig_pos
                            all_xy[mi] = candidate
                            hpwl = compute_macro_hpwl(mi)
                            all_xy[mi] = orig_pos
                            # Accept if HPWL increase is small (< 3%)
                            if hpwl <= cur_hpwl * 1.03:
                                pos[mi] = candidate
                                all_xy[mi] = candidate
                                break
        
        # Phase 3: SA refinement for escaping local minima
        temp = 150.0
        cooling = 0.995
        n_sa_iters = max(500, 5 * n_hard)
        n_select = max(5, min(25, n_hard // 6))
        net_centroids = compute_centroids()
        
        # Precompute per-macro HPWL for weighted selection
        macro_hpwl_scores = np.zeros(n_hard)
        for mi in movable_indices:
            macro_hpwl_scores[mi] = compute_macro_hpwl(mi)
        
        accept_count = 0
        total_count = 0
        
        for iteration in range(n_sa_iters):
            if temp < 0.03:
                break
            if _time.time() - _t0 > _time_limit * 0.94:
                break
            
            if iteration % 60 == 0:
                net_centroids = compute_centroids()
                for mi in movable_indices:
                    macro_hpwl_scores[mi] = compute_macro_hpwl(mi)
            
            # Adaptive reheating
            if iteration > 0 and iteration % 120 == 0 and total_count > 0:
                rate = accept_count / total_count
                if rate < 0.03:
                    temp *= 2.0
                accept_count = 0
                total_count = 0
            
            # Weighted selection: prefer high-HPWL macros
            scores = macro_hpwl_scores[movable_indices]
            total_s = scores.sum()
            if total_s > 0:
                probs = 0.5 * (scores / total_s) + 0.5 / len(movable_indices)
                probs /= probs.sum()
                sel_idx = rng.choice(len(movable_indices), size=min(n_select, len(movable_indices)), replace=False, p=probs)
            else:
                sel_idx = rng.choice(len(movable_indices), size=min(n_select, len(movable_indices)), replace=False)
            selected = movable_indices[sel_idx]
            
            for mi in selected:
                nc = net_centroids[mi]
                orig_pos = pos[mi].copy()
                t_ratio = max(0.02, temp / 150.0)
                scale = max(sizes_np[mi, 0], sizes_np[mi, 1]) * t_ratio
                cur_hpwl = compute_macro_hpwl(mi)
                
                best_candidate = None
                best_hpwl = float('inf')
                
                for trial in range(5):
                    if trial == 0:
                        # Pure centroid move
                        blend = 0.4
                        dx = (nc[0] - orig_pos[0]) * blend
                        dy = (nc[1] - orig_pos[1]) * blend
                    elif trial < 3:
                        # Centroid + noise
                        blend = 0.15 + 0.35 * (1.0 - t_ratio)
                        dx = (nc[0] - orig_pos[0]) * blend + rng.randn() * scale
                        dy = (nc[1] - orig_pos[1]) * blend + rng.randn() * scale
                    else:
                        # Pure random exploration
                        dx = rng.randn() * scale * 1.5
                        dy = rng.randn() * scale * 1.5
                    
                    cx = float(np.clip(orig_pos[0] + dx, half_w[mi], cw - half_w[mi]))
                    cy = float(np.clip(orig_pos[1] + dy, half_h[mi], ch - half_h[mi]))
                    candidate = np.array([cx, cy])
                    
                    pos[mi] = candidate
                    if overlaps_vectorized(pos, sizes_np, mi, gap=0.05):
                        pos[mi] = orig_pos
                        continue
                    pos[mi] = orig_pos
                    
                    all_xy[mi] = candidate
                    hpwl = compute_macro_hpwl(mi)
                    all_xy[mi] = orig_pos
                    
                    if hpwl < best_hpwl:
                        best_hpwl = hpwl
                        best_candidate = candidate.copy()
                
                if best_candidate is not None:
                    delta = best_hpwl - cur_hpwl
                    total_count += 1
                    if delta < 0 or rng.rand() < np.exp(-delta / max(temp, 0.001)):
                        pos[mi] = best_candidate
                        all_xy[mi] = best_candidate
                        macro_hpwl_scores[mi] = best_hpwl
                        if delta < 0:
                            accept_count += 1
            
            temp *= cooling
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
