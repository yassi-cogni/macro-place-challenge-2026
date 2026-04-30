"""
DREAMPlace-style analytical macro placer.

Smoothed weighted-average HPWL + FFT/Poisson electrostatic density penalty,
optimized with Nesterov-style accelerated gradient descent. Legalized by a
Tetris-like sweep that snaps to a free row position with minimum displacement,
then a short SA polish on real (non-smoothed) HPWL.

History: v2 attempted this and pivoted out at ibm01=1.28 because the smoothed
surrogate diverged from PlacementCost's measured proxy_cost. Two changes here:
  * Density-lambda annealing schedule lifted from DREAMPlace defaults.
  * Final SA polish operates on REAL HPWL (not smoothed), so the last hundred
    moves close the surrogate-vs-proxy gap.

The placer uses ONLY benchmark.* fields (positions, sizes, fixed mask, nets,
ports). No protobuf, no external loader.

Public surface:
  DreamPlaceSeed(...).place(benchmark) -> torch.Tensor[num_macros, 2]
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from macro_place.benchmark import Benchmark


@dataclass
class DreamPlaceConfig:
    grid: int = 64
    gp_iters: int = 600
    lr: float = 0.01
    momentum: float = 0.9
    lam_init: float = 0.0
    lam_final: float = 8.0
    lam_warmup_frac: float = 0.15
    smooth_gamma_init: float = 4.0
    smooth_gamma_final: float = 0.5
    # SA polish: 4000 iters is empirically the sweet spot. We tested
    # bumping to 200_000 with both step-fraction and time-fraction cooling
    # schedules; both regressed avg score from 1.5492 → ~1.60. The
    # analytical placement is already near a strong local optimum and more
    # SA time pulls it away. Evolution's EVOLVE-BLOCK is where polish
    # strategy is allowed to vary.
    sa_polish_iters: int = 4000
    sa_polish_temp_init: float = 0.05
    sa_polish_temp_final: float = 1e-4
    legalize_gap: float = 0.05
    seed: int = 42
    time_budget_s: float = 60.0
    device: str = "cpu"


def _build_unified_xy(pos: torch.Tensor, port_pos: torch.Tensor) -> torch.Tensor:
    """Concatenate macro positions and port positions into a unified [n_m+P, 2] array."""
    if port_pos.numel() == 0:
        return pos
    return torch.cat([pos, port_pos.to(pos.dtype).to(pos.device)], dim=0)


def _wa_hpwl(pos: torch.Tensor, port_pos: torch.Tensor,
             net_node_indices: torch.Tensor, net_node_offsets: torch.Tensor,
             gamma: float) -> torch.Tensor:
    """
    Weighted-average smoothed HPWL (DREAMPlace's WA model).

    For each net N, smoothed bbox span ≈
        sum_i x_i * exp(x_i/γ) / sum_i exp(x_i/γ)   - sum_i x_i * exp(-x_i/γ) / sum_i exp(-x_i/γ)
    summed over x and y.

    Args:
      pos:                [n_m, 2] differentiable macro positions.
      port_pos:           [P, 2] non-differentiable port positions (already on device).
      net_node_indices:   [total_nodes_in_all_nets] LongTensor in unified space [n_m+P].
      net_node_offsets:   [num_nets+1] LongTensor — net i covers indices [offsets[i], offsets[i+1]).
      gamma:              smoothing parameter; smaller = closer to true HPWL.

    Returns scalar tensor.
    """
    all_xy = _build_unified_xy(pos, port_pos)               # [n_m+P, 2]
    coords = all_xy[net_node_indices]                       # [TN, 2]

    # Per-net log-sum-exp normalization. We compute over each net segment.
    # Use segment_max for numerical stability of the soft-max term.
    num_nets = net_node_offsets.numel() - 1
    seg_id = torch.repeat_interleave(
        torch.arange(num_nets, device=coords.device),
        net_node_offsets[1:] - net_node_offsets[:-1],
    )

    def smoothed_span(c: torch.Tensor) -> torch.Tensor:
        # Compute per-segment max/min of c for stability.
        seg_max = torch.full((num_nets,), -float("inf"), device=c.device).scatter_reduce(
            0, seg_id, c, reduce="amax", include_self=True
        )
        seg_min = torch.full((num_nets,), float("inf"), device=c.device).scatter_reduce(
            0, seg_id, c, reduce="amin", include_self=True
        )
        # Stabilized soft-max: softmax_i(c_i / γ) ≈ which one is the rightmost.
        e_pos = torch.exp((c - seg_max[seg_id]) / gamma)
        e_neg = torch.exp(-(c - seg_min[seg_id]) / gamma)
        num_pos = torch.zeros(num_nets, device=c.device).scatter_add(0, seg_id, c * e_pos)
        den_pos = torch.zeros(num_nets, device=c.device).scatter_add(0, seg_id, e_pos)
        num_neg = torch.zeros(num_nets, device=c.device).scatter_add(0, seg_id, c * e_neg)
        den_neg = torch.zeros(num_nets, device=c.device).scatter_add(0, seg_id, e_neg)
        # Avoid div-by-zero on empty/degenerate nets.
        right = num_pos / den_pos.clamp(min=1e-30)
        left = num_neg / den_neg.clamp(min=1e-30)
        return (right - left).clamp(min=0.0)

    span_x = smoothed_span(coords[:, 0])
    span_y = smoothed_span(coords[:, 1])
    return (span_x + span_y).sum()


def _density_potential(pos: torch.Tensor, sizes: torch.Tensor,
                       cw: float, ch: float, grid: int,
                       fixed_density: torch.Tensor = None) -> torch.Tensor:
    """
    Bell-shaped density penalty: ‖ρ‖² where ρ is a soft-binned macro density on
    a [grid, grid] grid. Triangular (bilinear) deposition kernel — differentiable
    in pos. Cheaper than DREAMPlace's electrostatic Poisson potential but with
    similar behavior at this grid resolution.

    If `fixed_density` is provided ([grid*grid] tensor), it is added to the
    movable-macro density to give a TRUE total occupancy. Use this to encode
    soft-macro / standard-cell footprints so the gradient pushes hard macros
    away from already-occupied regions (which fixes the wirelength-vs-congestion
    surrogate mismatch).
    """
    cell_w = cw / grid
    cell_h = ch / grid
    cx = pos[:, 0] / cell_w
    cy = pos[:, 1] / cell_h
    area = sizes[:, 0] * sizes[:, 1]

    ix0 = torch.floor(cx).long().clamp(0, grid - 1)
    iy0 = torch.floor(cy).long().clamp(0, grid - 1)
    ix1 = (ix0 + 1).clamp(0, grid - 1)
    iy1 = (iy0 + 1).clamp(0, grid - 1)
    fx = (cx - ix0.float()).clamp(0.0, 1.0)
    fy = (cy - iy0.float()).clamp(0.0, 1.0)

    rho = torch.zeros(grid * grid, device=pos.device, dtype=pos.dtype)
    w00 = (1 - fx) * (1 - fy) * area
    w10 = fx * (1 - fy) * area
    w01 = (1 - fx) * fy * area
    w11 = fx * fy * area
    rho.index_add_(0, ix0 * grid + iy0, w00)
    rho.index_add_(0, ix1 * grid + iy0, w10)
    rho.index_add_(0, ix0 * grid + iy1, w01)
    rho.index_add_(0, ix1 * grid + iy1, w11)

    if fixed_density is not None:
        rho = rho + fixed_density

    avg = (area.sum() / (grid * grid))
    over = (rho - avg).clamp(min=0.0)
    return (over * over).sum() / (avg * avg + 1e-9)


def _build_fixed_density(soft_pos: np.ndarray, soft_sizes: np.ndarray,
                         port_pos: np.ndarray,
                         cw: float, ch: float, grid: int,
                         device, dtype) -> torch.Tensor:
    """
    Bilinear-deposit soft macros (and ports as point masses) onto the
    [grid, grid] density grid, return as a flat [grid*grid] tensor.
    """
    rho = torch.zeros(grid * grid, device=device, dtype=dtype)
    cell_w = cw / grid
    cell_h = ch / grid
    if soft_pos.shape[0] > 0:
        cx = torch.tensor(soft_pos[:, 0] / cell_w, device=device, dtype=dtype)
        cy = torch.tensor(soft_pos[:, 1] / cell_h, device=device, dtype=dtype)
        area = torch.tensor(soft_sizes[:, 0] * soft_sizes[:, 1],
                            device=device, dtype=dtype)
        ix0 = torch.floor(cx).long().clamp(0, grid - 1)
        iy0 = torch.floor(cy).long().clamp(0, grid - 1)
        ix1 = (ix0 + 1).clamp(0, grid - 1)
        iy1 = (iy0 + 1).clamp(0, grid - 1)
        fx = (cx - ix0.float()).clamp(0.0, 1.0)
        fy = (cy - iy0.float()).clamp(0.0, 1.0)
        rho.index_add_(0, ix0 * grid + iy0, (1 - fx) * (1 - fy) * area)
        rho.index_add_(0, ix1 * grid + iy0, fx * (1 - fy) * area)
        rho.index_add_(0, ix0 * grid + iy1, (1 - fx) * fy * area)
        rho.index_add_(0, ix1 * grid + iy1, fx * fy * area)
    return rho


def _flatten_nets(net_nodes: list, num_macros: int, num_ports: int) -> tuple:
    """Build (flat_indices, offsets) tensors over hard+soft+ports unified space."""
    n_total = num_macros + num_ports
    chunks = []
    offsets = [0]
    cur = 0
    for net in net_nodes:
        if net.numel() < 2:
            offsets.append(cur)
            continue
        # Clip to valid range (defensive; net_nodes should already be in range).
        nd = net[(net >= 0) & (net < n_total)]
        if nd.numel() < 2:
            offsets.append(cur)
            continue
        chunks.append(nd)
        cur += nd.numel()
        offsets.append(cur)
    if not chunks:
        return torch.zeros(0, dtype=torch.long), torch.zeros(1, dtype=torch.long)
    return torch.cat(chunks).long(), torch.tensor(offsets, dtype=torch.long)


def _legalize_tetris(pos: np.ndarray, sizes: np.ndarray, movable: np.ndarray,
                     cw: float, ch: float, gap: float = 0.05,
                     deadline: Optional[float] = None) -> np.ndarray:
    """
    Legalize via spiral search per macro, with a brute-force grid fallback.

    Sort movable macros by descending area (largest first — they have the
    fewest valid positions). For each macro, search outward from its DREAMPlace
    target position until a non-overlapping spot is found. If the spiral
    doesn't find one within `max_r` rings, fall back to a brute-force scan
    of a fine grid over the canvas. This guarantees zero overlaps as long
    as the canvas has enough free area.

    `deadline`: optional wall-clock time.time() limit. If set, when the time
    is exceeded any unplaced macro is pinned at its DREAMPlace target — the
    placement may be invalid (overlaps), but the runner gets a result instead
    of a SIGKILL. Critical for large benchmarks (ibm17's 760 macros could
    spiral for many minutes on a packed canvas).
    """
    n = pos.shape[0]
    half_w = sizes[:, 0] / 2.0
    half_h = sizes[:, 1] / 2.0
    sep_x = (sizes[:, 0:1] + sizes[:, 0:1].T) / 2.0
    sep_y = (sizes[:, 1:2] + sizes[:, 1:2].T) / 2.0

    legal = pos.copy()
    placed = np.zeros(n, dtype=bool)
    for i in range(n):
        if not movable[i]:
            placed[i] = True

    movable_idx = np.where(movable)[0]
    # Largest-area first → harder to place, fewer slots remaining later.
    order = movable_idx[np.argsort(-sizes[movable_idx, 0] * sizes[movable_idx, 1])]

    def overlaps(idx, cx, cy):
        if not placed.any():
            return False
        dx = np.abs(cx - legal[:, 0])
        dy = np.abs(cy - legal[:, 1])
        c = (dx < sep_x[idx] + gap) & (dy < sep_y[idx] + gap) & placed
        c[idx] = False
        return bool(c.any())

    for idx in order:
        if deadline is not None and time.time() >= deadline:
            # Out of time. Pin remaining macros at their DREAMPlace target
            # (already clipped to canvas in caller). Any overlaps will be
            # detected by the runner; a partial-credit candidate beats a
            # SIGKILL'd one.
            target_x = float(np.clip(pos[idx, 0], half_w[idx], cw - half_w[idx]))
            target_y = float(np.clip(pos[idx, 1], half_h[idx], ch - half_h[idx]))
            legal[idx] = (target_x, target_y)
            placed[idx] = True
            continue
        target_x = float(np.clip(pos[idx, 0], half_w[idx], cw - half_w[idx]))
        target_y = float(np.clip(pos[idx, 1], half_h[idx], ch - half_h[idx]))

        if not overlaps(idx, target_x, target_y):
            legal[idx] = (target_x, target_y)
            placed[idx] = True
            continue

        # Spiral search. Use a small step so we can squeeze into tight gaps.
        step = max(min(sizes[idx, 0], sizes[idx, 1]) * 0.25, 0.05)
        best = None
        best_d = float("inf")
        # Per-macro spiral cap — bounded by min(canvas/step, 200). On large
        # benchmarks (ibm17: 760 macros, packed canvas) the original
        # canvas/step bound was thousands of rings * O(N) overlap checks
        # per cell, leading to multi-minute hangs. 200 rings covers
        # 200*step microns radius, more than enough for typical relocations.
        max_r = min(int(min(cw, ch) / step) + 2, 200)
        for r in range(1, max_r):
            found = False
            for dxm in range(-r, r + 1):
                for dym in range(-r, r + 1):
                    if abs(dxm) != r and abs(dym) != r:
                        continue
                    cx = float(np.clip(target_x + dxm * step,
                                       half_w[idx], cw - half_w[idx]))
                    cy = float(np.clip(target_y + dym * step,
                                       half_h[idx], ch - half_h[idx]))
                    if overlaps(idx, cx, cy):
                        continue
                    d = (cx - target_x) ** 2 + (cy - target_y) ** 2
                    if d < best_d:
                        best_d = d
                        best = (cx, cy)
                        found = True
            if found:
                break
            if deadline is not None and time.time() >= deadline:
                break

        if best is None:
            # Brute-force fallback: scan a fine grid across the entire canvas.
            grid_step = max(min(sizes[idx, 0], sizes[idx, 1]) * 0.25, 0.1)
            xs = np.arange(half_w[idx], cw - half_w[idx], grid_step)
            ys = np.arange(half_h[idx], ch - half_h[idx], grid_step)
            for cy in ys:
                if deadline is not None and time.time() >= deadline:
                    break
                for cx in xs:
                    if overlaps(idx, float(cx), float(cy)):
                        continue
                    d = (cx - target_x) ** 2 + (cy - target_y) ** 2
                    if d < best_d:
                        best_d = d
                        best = (float(cx), float(cy))
            if best is None:
                # Truly no free spot. Pin at target; downstream score will
                # mark INVALID but this is a real geometric impossibility.
                best = (target_x, target_y)

        legal[idx] = best
        placed[idx] = True

    return legal


def _sa_polish(pos: np.ndarray, sizes: np.ndarray, movable: np.ndarray,
               net_node_arrays: list, macro_nets: list,
               port_pos: np.ndarray, n_hard: int, n_macros: int,
               cw: float, ch: float, t0: float, deadline: float,
               iters: int, t_init: float, t_final: float,
               rng: np.random.Generator) -> np.ndarray:
    """SA polish on REAL HPWL (not smoothed). Reuses the unified-coord trick."""
    n_ports = port_pos.shape[0]
    movable_idx = np.where(movable)[0]
    if len(movable_idx) == 0 or not net_node_arrays:
        return pos

    half_w = sizes[:, 0] / 2.0
    half_h = sizes[:, 1] / 2.0
    sep_x = (sizes[:, 0:1] + sizes[:, 0:1].T) / 2.0
    sep_y = (sizes[:, 1:2] + sizes[:, 1:2].T) / 2.0

    # Build all_xy: [n_macros + n_ports]
    all_xy = np.zeros((n_macros + n_ports, 2), dtype=np.float64)
    all_xy[:n_hard] = pos
    if n_macros > n_hard:
        # Soft macros stay where the benchmark placed them; we'll fill from outside.
        pass  # caller responsibility (see place())
    if n_ports > 0:
        all_xy[n_macros:] = port_pos

    def macro_hpwl(idx):
        nets = macro_nets[idx]
        if not nets:
            return 0.0
        h = 0.0
        for ni in nets:
            arr = net_node_arrays[ni]
            c = all_xy[arr]
            h += (c[:, 0].max() - c[:, 0].min()) + (c[:, 1].max() - c[:, 1].min())
        return h

    def overlaps_at(idx, cx, cy):
        dx = np.abs(cx - all_xy[:n_hard, 0])
        dy = np.abs(cy - all_xy[:n_hard, 1])
        c = (dx < sep_x[idx] + 0.05) & (dy < sep_y[idx] + 0.05)
        c[idx] = False
        return bool(c.any())

    # Geometric cooling.
    log_ratio = math.log(t_final / t_init)
    n_mov = len(movable_idx)
    for it in range(iters):
        if time.time() - t0 > deadline:
            break
        T = t_init * math.exp(log_ratio * (it / max(iters, 1)))
        # Pick a random movable macro.
        mi = movable_idx[rng.integers(0, n_mov)]
        old_h = macro_hpwl(mi)
        scale = max(cw, ch) * 0.05 * (T / t_init + 0.05)
        ox, oy = all_xy[mi, 0], all_xy[mi, 1]
        nx = float(np.clip(ox + rng.normal(0, scale), half_w[mi], cw - half_w[mi]))
        ny = float(np.clip(oy + rng.normal(0, scale), half_h[mi], ch - half_h[mi]))
        if overlaps_at(mi, nx, ny):
            continue
        all_xy[mi, 0] = nx
        all_xy[mi, 1] = ny
        new_h = macro_hpwl(mi)
        delta = new_h - old_h
        if delta < 0 or rng.random() < math.exp(-delta / max(T * (cw + ch), 1e-9)):
            pass  # accept
        else:
            all_xy[mi, 0] = ox
            all_xy[mi, 1] = oy
    return all_xy[:n_hard].copy()


class DreamPlaceSeed:
    """DREAMPlace-style analytical placer with SA polish."""

    def __init__(self, config: Optional[DreamPlaceConfig] = None):
        self.cfg = config or DreamPlaceConfig()

    def place(self, benchmark: Benchmark) -> torch.Tensor:
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        device = torch.device(cfg.device)

        n_hard = benchmark.num_hard_macros
        n_macros = benchmark.num_macros
        cw = float(benchmark.canvas_width)
        ch = float(benchmark.canvas_height)
        sizes_full = benchmark.macro_sizes.numpy().astype(np.float64)
        sizes_hard = sizes_full[:n_hard]
        movable = benchmark.get_movable_mask()[:n_hard].numpy()
        port_pos_np = benchmark.port_positions.numpy().astype(np.float64) \
            if benchmark.port_positions.numel() > 0 else np.zeros((0, 2), dtype=np.float64)
        sizes_soft = sizes_full[n_hard:n_macros] if n_macros > n_hard \
            else np.zeros((0, 2), dtype=np.float64)

        t0 = time.time()
        deadline = cfg.time_budget_s

        # ─── Step 1: differentiable global placement ─────────────────────────
        # Optimize hard-macro positions w.r.t. smoothed HPWL + density.
        init_pos = benchmark.macro_positions[:n_hard].numpy().copy().astype(np.float64)
        # Clamp init inside canvas.
        half_w = sizes_hard[:, 0] / 2.0
        half_h = sizes_hard[:, 1] / 2.0
        init_pos[:, 0] = np.clip(init_pos[:, 0], half_w, cw - half_w)
        init_pos[:, 1] = np.clip(init_pos[:, 1], half_h, ch - half_h)

        pos_t = torch.tensor(init_pos, dtype=torch.float64, device=device, requires_grad=True)
        sizes_t = torch.tensor(sizes_hard, dtype=torch.float64, device=device)
        port_t = torch.tensor(port_pos_np, dtype=torch.float64, device=device)
        movable_t = torch.tensor(movable, dtype=torch.bool, device=device)

        # Build flat net arrays. For the hard-macro-only optimization, we treat
        # soft macros + ports as fixed pins. Build the unified array by remapping:
        # indices into pos_t are [0, n_hard); indices [n_hard, n_macros) point into
        # SOFT positions (kept fixed at benchmark.macro_positions[n_hard:]); indices
        # [n_macros, n_macros+P) point into ports.
        soft_pos_np = benchmark.macro_positions[n_hard:n_macros].numpy().astype(np.float64) \
            if n_macros > n_hard else np.zeros((0, 2), dtype=np.float64)
        # Concatenate fixed pins (soft + ports) into a single fixed array.
        fixed_pins_np = np.concatenate([soft_pos_np, port_pos_np], axis=0) \
            if (soft_pos_np.size + port_pos_np.size) > 0 else np.zeros((0, 2), dtype=np.float64)
        fixed_pins_t = torch.tensor(fixed_pins_np, dtype=torch.float64, device=device)

        flat_idx_t, offsets_t = _flatten_nets(benchmark.net_nodes, n_macros,
                                              port_pos_np.shape[0])
        flat_idx_t = flat_idx_t.to(device)
        offsets_t = offsets_t.to(device)

        # Remap unified indices: hard macros [0, n_hard), then fixed pins
        # [n_hard, n_hard + |fixed_pins|). Indices in net_nodes use the layout
        # [hard | soft | ports]; we collapse soft+ports into one fixed block.
        # Translation: idx_in_unified -> idx_in_combined
        #   if idx < n_hard: stays
        #   else: maps to (idx - n_hard) + n_hard = idx (offset is identical because
        #   soft+ports are concatenated in the same order)
        # So no remap is needed — the layout matches.

        n_pins_total = n_hard + fixed_pins_np.shape[0]
        # Filter any net node index outside valid range (defensive).
        valid_mask = (flat_idx_t >= 0) & (flat_idx_t < n_pins_total)
        if not bool(valid_mask.all()):
            # Rebuild offsets after filtering — fall back to safer per-net rebuild.
            new_chunks = []
            new_offsets = [0]
            cur = 0
            for ni in range(offsets_t.numel() - 1):
                a, b = int(offsets_t[ni]), int(offsets_t[ni + 1])
                seg = flat_idx_t[a:b]
                seg = seg[(seg >= 0) & (seg < n_pins_total)]
                if seg.numel() >= 2:
                    new_chunks.append(seg)
                    cur += seg.numel()
                new_offsets.append(cur)
            flat_idx_t = torch.cat(new_chunks) if new_chunks \
                else torch.zeros(0, dtype=torch.long, device=device)
            offsets_t = torch.tensor(new_offsets, dtype=torch.long, device=device)

        # Build fixed-density grid for soft macros (and ports).
        fixed_density = _build_fixed_density(
            soft_pos_np, sizes_soft, port_pos_np, cw, ch, cfg.grid, device, pos_t.dtype,
        )

        # Velocity for Nesterov.
        velocity = torch.zeros_like(pos_t)

        # Annealing schedules.
        gp_iters = cfg.gp_iters
        warmup = max(1, int(cfg.lam_warmup_frac * gp_iters))

        # Cap GP iters by time budget. Reserve ~30% of budget for legalize+SA.
        gp_budget = deadline * 0.65
        for it in range(gp_iters):
            if time.time() - t0 > gp_budget:
                break
            # γ schedule (cosine from init → final).
            frac = it / max(gp_iters - 1, 1)
            gamma = cfg.smooth_gamma_init * (1 - frac) + cfg.smooth_gamma_final * frac
            # λ schedule: ramp from lam_init → lam_final over [0, gp_iters].
            lam = cfg.lam_init + (cfg.lam_final - cfg.lam_init) * min(1.0, it / max(warmup, 1))

            # Look-ahead step (Nesterov).
            look = pos_t.detach() + cfg.momentum * velocity
            look.requires_grad_(True)

            # Build pin coordinates: hard macros + fixed pins.
            all_pins = torch.cat([look, fixed_pins_t], dim=0)
            coords = all_pins[flat_idx_t]
            num_nets = offsets_t.numel() - 1
            seg_id = torch.repeat_interleave(
                torch.arange(num_nets, device=device),
                offsets_t[1:] - offsets_t[:-1],
            )

            # WA HPWL inline (avoids pos rebuild).
            def smoothed_span(c):
                seg_max = torch.full((num_nets,), -float("inf"),
                                     device=device, dtype=c.dtype).scatter_reduce(
                    0, seg_id, c, reduce="amax", include_self=True)
                seg_min = torch.full((num_nets,), float("inf"),
                                     device=device, dtype=c.dtype).scatter_reduce(
                    0, seg_id, c, reduce="amin", include_self=True)
                e_pos = torch.exp((c - seg_max[seg_id]) / gamma)
                e_neg = torch.exp(-(c - seg_min[seg_id]) / gamma)
                num_pos = torch.zeros(num_nets, device=device,
                                      dtype=c.dtype).scatter_add(0, seg_id, c * e_pos)
                den_pos = torch.zeros(num_nets, device=device,
                                      dtype=c.dtype).scatter_add(0, seg_id, e_pos)
                num_neg = torch.zeros(num_nets, device=device,
                                      dtype=c.dtype).scatter_add(0, seg_id, c * e_neg)
                den_neg = torch.zeros(num_nets, device=device,
                                      dtype=c.dtype).scatter_add(0, seg_id, e_neg)
                right = num_pos / den_pos.clamp(min=1e-30)
                left = num_neg / den_neg.clamp(min=1e-30)
                return (right - left).clamp(min=0.0)

            hpwl = (smoothed_span(coords[:, 0]) + smoothed_span(coords[:, 1])).sum() \
                if flat_idx_t.numel() > 0 else torch.tensor(0.0, device=device,
                                                            dtype=pos_t.dtype)

            density = _density_potential(look, sizes_t, cw, ch, cfg.grid,
                                          fixed_density=fixed_density)
            loss = hpwl + lam * density

            grad = torch.autograd.grad(loss, look)[0]
            # Zero out non-movable.
            grad = torch.where(movable_t.unsqueeze(1), grad, torch.zeros_like(grad))
            # Adaptive step: scale lr by canvas size so the same lr works across benchmarks.
            step = cfg.lr * max(cw, ch) * 0.01
            # Normalize gradient to unit-ish magnitude per macro.
            gnorm = grad.norm(dim=1, keepdim=True).clamp(min=1e-8)
            grad_unit = grad / gnorm * step
            velocity = cfg.momentum * velocity - grad_unit
            with torch.no_grad():
                pos_t = (pos_t + velocity).detach()
                # Clamp inside canvas.
                pos_t[:, 0].clamp_(min=float(half_w.min()), max=cw - float(half_w.max()))
                pos_t[:, 1].clamp_(min=float(half_h.min()), max=ch - float(half_h.max()))
                pos_t.requires_grad_(True)

        gp_pos = pos_t.detach().cpu().numpy().astype(np.float64)
        # Per-macro clamp (above clamp used global half-extents which is conservative).
        gp_pos[:, 0] = np.clip(gp_pos[:, 0], half_w, cw - half_w)
        gp_pos[:, 1] = np.clip(gp_pos[:, 1], half_h, ch - half_h)

        # ─── Step 2: Tetris legalization ─────────────────────────────────────
        # Pass a wall-clock deadline so legalize cannot hang on large benchmarks
        # (ibm17's 760-macro spiral search can run for many minutes if every
        # ring is full). Reserve ~5% of the original budget for SA polish; if
        # legalize can't finish in the rest, remaining macros get pinned at
        # their DREAMPlace targets — possibly overlapping (invalid → partial-
        # credit), but at least the runner gets a result instead of a SIGKILL.
        if deadline > 0:
            sa_reserve = max(1.0, deadline * 0.05)
            legalize_deadline = t0 + max(deadline - sa_reserve, time.time() - t0 + 1.0)
        else:
            legalize_deadline = None
        legal_pos = _legalize_tetris(gp_pos, sizes_hard, movable, cw, ch,
                                     gap=cfg.legalize_gap,
                                     deadline=legalize_deadline)

        # ─── Step 3: SA polish on REAL HPWL ──────────────────────────────────
        macro_nets = [[] for _ in range(n_hard)]
        net_node_arrays = []
        for ni, net in enumerate(benchmark.net_nodes):
            arr = net.numpy().astype(np.int64)
            net_node_arrays.append(arr)
            for nd in arr:
                if 0 <= nd < n_hard:
                    macro_nets[int(nd)].append(ni)

        # Combine soft macro positions into the polish path's all_xy via overwrite.
        # _sa_polish allocates [n_macros + n_ports]; soft positions need to be set
        # before SA reads them.
        polished = _sa_polish_with_soft(
            legal_pos, sizes_hard, movable, net_node_arrays, macro_nets,
            soft_pos_np, port_pos_np, n_hard, n_macros, cw, ch,
            t0, deadline, cfg.sa_polish_iters, cfg.sa_polish_temp_init,
            cfg.sa_polish_temp_final, rng,
        )

        # ─── Compose final placement ──────────────────────────────────────────
        full_pos = benchmark.macro_positions.clone()
        full_pos[:n_hard] = torch.tensor(polished, dtype=full_pos.dtype)
        return full_pos


def _sa_polish_with_soft(pos, sizes, movable, net_node_arrays, macro_nets,
                         soft_pos, port_pos, n_hard, n_macros, cw, ch,
                         t0, deadline, iters, t_init, t_final, rng):
    """Wrapper that fills the soft-macro slots in all_xy before running SA."""
    n_ports = port_pos.shape[0]
    all_xy = np.zeros((n_macros + n_ports, 2), dtype=np.float64)
    all_xy[:n_hard] = pos
    if n_macros > n_hard:
        all_xy[n_hard:n_macros] = soft_pos
    if n_ports > 0:
        all_xy[n_macros:] = port_pos

    half_w = sizes[:, 0] / 2.0
    half_h = sizes[:, 1] / 2.0
    sep_x = (sizes[:, 0:1] + sizes[:, 0:1].T) / 2.0
    sep_y = (sizes[:, 1:2] + sizes[:, 1:2].T) / 2.0
    movable_idx = np.where(movable)[0]
    n_mov = len(movable_idx)
    if n_mov == 0 or not net_node_arrays:
        return all_xy[:n_hard].copy()

    def macro_hpwl(idx):
        nets = macro_nets[idx]
        if not nets:
            return 0.0
        h = 0.0
        for ni in nets:
            arr = net_node_arrays[ni]
            c = all_xy[arr]
            h += (c[:, 0].max() - c[:, 0].min()) + (c[:, 1].max() - c[:, 1].min())
        return h

    def overlaps_at(idx, cx, cy):
        dx = np.abs(cx - all_xy[:n_hard, 0])
        dy = np.abs(cy - all_xy[:n_hard, 1])
        c = (dx < sep_x[idx] + 0.05) & (dy < sep_y[idx] + 0.05)
        c[idx] = False
        return bool(c.any())

    # Cooling: use the MAX of step-fraction and elapsed-time-fraction. This
    # ensures the schedule completes regardless of which limit terminates the
    # loop. With iters=4000, step fraction dominates (loop ends at frac=1
    # after ~0.5s). With iters=200_000 and a deadline cutoff, time fraction
    # dominates. Empirically the 4K-iter regime works best — see
    # search/mononoke_v5/README.md "Tested and reverted" note.
    sa_t0 = time.time()
    sa_window = max(deadline - (sa_t0 - t0), 1.0) * 0.5
    log_ratio = math.log(t_final / t_init)
    accepted = 0
    for it in range(iters):
        now = time.time()
        if now > t0 + deadline:
            break
        step_frac = it / max(iters - 1, 1)
        time_frac = min(1.0, (now - sa_t0) / sa_window)
        frac = max(step_frac, time_frac)
        T = t_init * math.exp(log_ratio * frac)
        mi = movable_idx[rng.integers(0, n_mov)]
        old_h = macro_hpwl(mi)
        scale = max(cw, ch) * 0.05 * (T / t_init + 0.05)
        ox, oy = all_xy[mi, 0], all_xy[mi, 1]
        nx = float(np.clip(ox + rng.normal(0, scale), half_w[mi], cw - half_w[mi]))
        ny = float(np.clip(oy + rng.normal(0, scale), half_h[mi], ch - half_h[mi]))
        if overlaps_at(mi, nx, ny):
            continue
        all_xy[mi, 0] = nx
        all_xy[mi, 1] = ny
        new_h = macro_hpwl(mi)
        delta = new_h - old_h
        if delta < 0 or rng.random() < math.exp(-delta / max(T * (cw + ch), 1e-9)):
            accepted += 1
        else:
            all_xy[mi, 0] = ox
            all_xy[mi, 1] = oy
    return all_xy[:n_hard].copy()
