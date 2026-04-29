"""
shinka_v1 seed: legalize-only baseline, EVOLVE-BLOCK invites the LLM to
add a refinement pass.

Verified standalone: proxy=1.225 on ibm01 (smoke test #2/#3). Beats greedy_row
(2.21) already, but worse than will_seed (1.5338 avg) since we have no SA
refinement yet. The LLM's job is to close that gap and exceed it across the
full 17-benchmark IBM suite.

Search contract for this run (Shinka):
  * Each candidate is evaluated on ALL 17 IBM benchmarks per call (no
    cascade).
  * Hard 600s wall-clock cap per evaluator subprocess. Bad candidates eat
    that time; budget accordingly.
  * combined_score = -mean(proxy_cost across the benchmarks the candidate
    completed validly). Higher is better.

The class name `MyPlacer` and method `place(benchmark) -> Tensor[N,2]` are
the submission contract — DO NOT change them.
"""

from typing import List, Optional, Tuple

# Pre-imported stdlib so the EVOLVE-BLOCK can use these without re-importing.
# (LLM-generated code that says `time.time()` without `import time` has been
# a recurring failure mode — solve once.)
import math
import random
import time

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


# ─── Net wirelength helpers (use these — do NOT roll your own) ────────────
#
# benchmark.net_nodes is a list of LongTensors. Each tensor holds indices
# in a UNIFIED macro+port space:
#   [0, num_macros)                       -> macro_positions[i]
#   [num_macros, num_macros + num_ports)  -> port_positions[i - num_macros]
#
# The classic bug: doing `pos[net_node]` where `pos` only has n_hard rows.
# The indices reach past num_macros into ports. The helpers below build the
# correct unified coordinate array. ANY code in the EVOLVE-BLOCK that needs
# wirelength or net centroids MUST go through these helpers.
#
# All helpers below are FULLY VECTORIZED in numpy. They scale to the
# largest IBM benchmark (~16K nets, 540 macros) without timing out.
# `compute_total_hpwl` runs in ~5ms on ibm18 — call it freely in inner loops.
#
# IMPORTANT: build the cached NetIndex once per benchmark (in place()), then
# pass it to compute_total_hpwl / incremental_hpwl_delta / etc. Recomputing
# it inside an inner loop wastes O(sum_of_net_sizes) every call.


class NetIndex:
    """
    One-time precomputed indexing structure for fast net-based wirelength
    computations. Build via build_net_index(benchmark). Re-use across the
    whole place() call.

    Fields used by the helpers below (you can also use them directly):
      flat_nodes: np.int64 [total_pins]    concatenated node indices, all nets
      net_starts: np.int64 [num_nets+1]    flat_nodes[net_starts[k]:net_starts[k+1]] = net k
      net_lens:   np.int64 [num_nets]      pin count per net
      multi_pin:  np.bool_ [num_nets]      True if net_lens[k] >= 2
      multi_starts/multi_lens: arrays restricted to multi-pin nets only.
      macro_to_nets: list[np.int64] of length num_macros. The net indices
                     containing each macro. Vectorized lookups are fine.
      n_macros, n_ports:  ints, sizes of the macro and port partitions.
    """

    __slots__ = ("flat_nodes", "net_starts", "net_lens", "multi_pin",
                 "multi_starts", "multi_lens", "macro_to_nets",
                 "n_macros", "n_ports")

    def __init__(self, flat_nodes, net_starts, net_lens, multi_pin,
                 multi_starts, multi_lens, macro_to_nets,
                 n_macros, n_ports):
        self.flat_nodes = flat_nodes
        self.net_starts = net_starts
        self.net_lens = net_lens
        self.multi_pin = multi_pin
        self.multi_starts = multi_starts
        self.multi_lens = multi_lens
        self.macro_to_nets = macro_to_nets
        self.n_macros = n_macros
        self.n_ports = n_ports


def build_net_index(benchmark) -> NetIndex:
    """
    One-time per-benchmark precompute. Returns a NetIndex you should keep
    for the entire place() call.

    Cost: O(sum_of_net_sizes), microseconds-to-low-milliseconds.
    """
    n_macros = benchmark.num_macros
    n_ports = benchmark.port_positions.shape[0]
    nets = benchmark.net_nodes

    # Materialize each net once as int64 numpy.
    arrs = []
    for net in nets:
        a = net.numpy() if hasattr(net, "numpy") else np.asarray(net)
        arrs.append(a.astype(np.int64, copy=False))

    net_lens = np.fromiter((a.size for a in arrs), dtype=np.int64,
                           count=len(arrs))
    flat_nodes = np.concatenate(arrs) if arrs else np.zeros(0, dtype=np.int64)
    net_starts = np.concatenate(([0], np.cumsum(net_lens))).astype(np.int64)
    multi_pin = net_lens >= 2
    multi_starts = net_starts[:-1][multi_pin]
    multi_lens = net_lens[multi_pin]

    # Inverted macro -> net-indices index. Each macro_to_nets[i] is an int64
    # numpy array (vector ops friendly). Ports are not represented.
    per_macro_lists: List[List[int]] = [[] for _ in range(n_macros)]
    for net_idx, a in enumerate(arrs):
        # Pins that are macro nodes (idx < n_macros) — append this net once
        # per macro that appears.
        macro_pins = a[a < n_macros]
        # If a macro appears multiple times in the same net (rare but
        # possible), only append the net once.
        for m in np.unique(macro_pins):
            per_macro_lists[int(m)].append(net_idx)
    macro_to_nets = [np.asarray(lst, dtype=np.int64)
                     for lst in per_macro_lists]

    return NetIndex(flat_nodes=flat_nodes,
                    net_starts=net_starts,
                    net_lens=net_lens,
                    multi_pin=multi_pin,
                    multi_starts=multi_starts,
                    multi_lens=multi_lens,
                    macro_to_nets=macro_to_nets,
                    n_macros=n_macros,
                    n_ports=n_ports)


def build_full_xy(pos: np.ndarray, benchmark) -> np.ndarray:
    """
    Build the full [num_macros + num_ports, 2] coordinate array that
    benchmark.net_nodes indices reference.

    Args:
        pos:       np.ndarray [n_hard, 2], the (possibly mutated) hard-macro
                   positions you've been working with.
        benchmark: the Benchmark object passed to MyPlacer.place().

    Returns:
        all_xy:    np.ndarray [num_macros + num_ports, 2]. Safe to index with
                   any value in any benchmark.net_nodes entry.
    """
    n_hard = benchmark.num_hard_macros
    macro_xy = benchmark.macro_positions.numpy().copy().astype(np.float64)
    macro_xy[:n_hard] = pos  # splice in our movable hard-macro positions
    port_xy = benchmark.port_positions.numpy().astype(np.float64)
    return np.concatenate([macro_xy, port_xy], axis=0)


def _per_net_minmax(coords: np.ndarray,
                    flat_nodes: np.ndarray,
                    multi_starts: np.ndarray,
                    multi_lens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each multi-pin net, return (min_xy, max_xy), each shape [num_multi, 2].

    Uses np.minimum.reduceat / np.maximum.reduceat on the gathered coordinate
    array: a single C-level pass over all pins regardless of net count.
    """
    if multi_starts.size == 0:
        return (np.zeros((0, 2), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64))
    # Gather the [total_pins_in_multi, 2] coordinate stream.
    # We want only the pins of multi-pin nets, contiguous, in order.
    # Easiest: index into coords[flat_nodes], then reduceat with
    # adjusted offsets within that gathered array.
    multi_total = int(multi_lens.sum())
    if multi_total == flat_nodes.size:
        # All nets are multi-pin: avoid the gather copy.
        gathered_starts = multi_starts
        gathered = coords[flat_nodes]
    else:
        # Build a contiguous slice covering only multi-pin nets.
        # Concatenate the per-net slices with an offset map.
        # Vectorized: construct an index array with np.repeat over each net's
        # arange. This is O(total_pins) once — still fully vectorized in C.
        per_net_offsets = np.repeat(multi_starts, multi_lens)
        within_net_idx = (np.arange(multi_total)
                          - np.repeat(np.cumsum(np.concatenate(([0],
                                                                multi_lens[:-1]))),
                                      multi_lens))
        flat_idx = flat_nodes[per_net_offsets + within_net_idx]
        gathered = coords[flat_idx]
        # Recompute the segment starts inside the gathered array.
        gathered_starts = np.concatenate(
            ([0], np.cumsum(multi_lens[:-1]))
        ).astype(np.int64)

    mins = np.minimum.reduceat(gathered, gathered_starts, axis=0)
    maxs = np.maximum.reduceat(gathered, gathered_starts, axis=0)
    return mins, maxs


def compute_total_hpwl(pos: np.ndarray, benchmark,
                       net_index: Optional["NetIndex"] = None) -> float:
    """
    Total HPWL across all nets, using correct macro+port coordinates.

    HPWL per net = (max_x - min_x) + (max_y - min_y) over all node coords.
    Single-pin nets contribute 0. Same definition the TILOS proxy_cost uses
    for the wirelength term.

    Vectorized: O(total_pins) in numpy. Pass `net_index` (build once via
    build_net_index(benchmark)) to skip rebuilding the index every call —
    that's the expected fast-path for inner loops.
    """
    if net_index is None:
        net_index = build_net_index(benchmark)
    all_xy = build_full_xy(pos, benchmark)
    mins, maxs = _per_net_minmax(all_xy,
                                 net_index.flat_nodes,
                                 net_index.multi_starts,
                                 net_index.multi_lens)
    spans = (maxs - mins).sum()
    return float(spans)


def per_net_hpwl(pos: np.ndarray, benchmark,
                 net_index: Optional["NetIndex"] = None) -> np.ndarray:
    """
    Per-net HPWL contribution, indexed by ORIGINAL net index (not the
    multi-pin filtered index). Single-pin nets are 0.0. Useful for
    incremental delta computations and for prioritizing rip-up moves.

    Returns: np.ndarray shape [num_nets].
    """
    if net_index is None:
        net_index = build_net_index(benchmark)
    out = np.zeros(net_index.net_lens.size, dtype=np.float64)
    if net_index.multi_starts.size == 0:
        return out
    all_xy = build_full_xy(pos, benchmark)
    mins, maxs = _per_net_minmax(all_xy,
                                 net_index.flat_nodes,
                                 net_index.multi_starts,
                                 net_index.multi_lens)
    out[net_index.multi_pin] = (maxs - mins).sum(axis=1)
    return out


def incremental_hpwl_delta(old_pos: np.ndarray, new_pos: np.ndarray,
                           benchmark, macro_idx: int,
                           net_index: "NetIndex") -> float:
    """
    Cost change in TOTAL HPWL when macro `macro_idx` moves from old_pos to
    new_pos. Only recomputes nets that touch that macro — typically O(degree)
    of the macro times O(net_size), all vectorized.

    Args:
        old_pos, new_pos: [n_hard, 2] positions BEFORE and AFTER the move.
        macro_idx:        index in [0, n_hard) of the moved macro.
        net_index:        NetIndex built once for the benchmark.

    Returns:
        new_total_hpwl_for_affected_nets - old_total_hpwl_for_affected_nets.
        ADD this to your running total to update; positive means HPWL grew.
    """
    affected = net_index.macro_to_nets[macro_idx]
    if affected.size == 0:
        return 0.0

    # Build BEFORE and AFTER coord arrays.
    old_xy = build_full_xy(old_pos, benchmark)
    new_xy = build_full_xy(new_pos, benchmark)

    # Subset multi_starts / multi_lens to only the affected nets.
    # Boolean mask over the multi-pin filtered set: which of those are affected?
    # Easier: we want to compute HPWL only for `affected` nets that are
    # multi-pin. Use the original-indexed net_starts/net_lens.
    starts = net_index.net_starts[:-1][affected]
    lens = net_index.net_lens[affected]
    keep = lens >= 2
    if not keep.any():
        return 0.0
    starts = starts[keep]
    lens = lens[keep]

    old_min, old_max = _per_net_minmax(old_xy, net_index.flat_nodes,
                                       starts, lens)
    new_min, new_max = _per_net_minmax(new_xy, net_index.flat_nodes,
                                       starts, lens)
    old_total = float((old_max - old_min).sum())
    new_total = float((new_max - new_min).sum())
    return new_total - old_total


def net_centroid_for_macro(pos: np.ndarray, benchmark,
                           macro_idx: int,
                           net_index: "NetIndex") -> np.ndarray:
    """
    Centroid of all nodes in nets that contain `macro_idx`, EXCLUDING
    macro_idx itself. Useful for "move toward connected mean" SA moves.

    Vectorized: gathers all pin coords across affected nets into one array
    and takes the mean (filtering out the macro itself).

    Args:
        pos:        [n_hard, 2] current hard-macro positions.
        benchmark:  Benchmark.
        macro_idx:  int, must be in [0, n_hard).
        net_index:  NetIndex built once for the benchmark.

    Returns:
        np.ndarray shape (2,). If the macro is in no nets, returns pos[macro_idx].
    """
    affected = net_index.macro_to_nets[macro_idx]
    if affected.size == 0:
        return pos[macro_idx].copy()

    all_xy = build_full_xy(pos, benchmark)

    # Concatenate all pin index arrays from the affected nets.
    starts = net_index.net_starts[:-1][affected]
    lens = net_index.net_lens[affected]
    # Build a flat index: for each affected net k, take flat_nodes[starts[k] : starts[k]+lens[k]].
    # Vectorize via np.repeat trick:
    total = int(lens.sum())
    if total == 0:
        return pos[macro_idx].copy()
    repeats = np.repeat(starts, lens)
    within = (np.arange(total)
              - np.repeat(np.cumsum(np.concatenate(([0], lens[:-1]))),
                          lens))
    pin_idx = net_index.flat_nodes[repeats + within]
    coords = all_xy[pin_idx]
    # Mask out the macro itself.
    mask = pin_idx != macro_idx
    if not mask.any():
        return pos[macro_idx].copy()
    return coords[mask].mean(axis=0)


def build_macro_to_nets(benchmark) -> list:
    """
    Backwards-compat alias. Prefer `build_net_index(benchmark).macro_to_nets`
    so the index can be reused across helpers.

    Returns list[np.ndarray int64] of length num_macros.
    """
    return build_net_index(benchmark).macro_to_nets


def compute_density_proxy(pos: np.ndarray,
                          sizes: np.ndarray,
                          cw: float, ch: float,
                          grid_x: int = 16,
                          grid_y: int = 16) -> float:
    """
    A coarse-grid macro-occupancy proxy for density. Higher = more clustered.

    Vectorized. ~0.5 ms even on the largest IBM. Use this in your SA
    acceptance test as a density penalty so HPWL-only optimization doesn't
    blow up density (and through it, the proxy_cost average).

    Approach: bin macros onto a `grid_x × grid_y` grid by their CENTER
    location, weighted by macro area. Returns the mean of the top-10%
    most occupied cells (matches the spirit of TILOS' density metric,
    which scores top-10% densest grid cells).

    Args:
        pos:    [N, 2] center positions (typically the hard-macro slice).
        sizes:  [N, 2] (width, height) per macro.
        cw, ch: canvas dimensions.
        grid_x, grid_y: grid resolution. Defaults match TILOS' coarseness.

    Returns:
        float: mean occupancy of top-10% most filled cells, normalized by
               total canvas area divided by grid cells. Strictly nonneg.
    """
    n = pos.shape[0]
    if n == 0:
        return 0.0
    cell_w = cw / grid_x
    cell_h = ch / grid_y
    # Snap each macro's center to a grid cell, accumulate macro area.
    gx = np.clip((pos[:, 0] / cell_w).astype(np.int64), 0, grid_x - 1)
    gy = np.clip((pos[:, 1] / cell_h).astype(np.int64), 0, grid_y - 1)
    areas = sizes[:, 0] * sizes[:, 1]
    grid = np.zeros((grid_x, grid_y), dtype=np.float64)
    np.add.at(grid, (gx, gy), areas)
    # Top-10% mean.
    flat = grid.ravel()
    flat.sort()
    top_k = max(1, int(flat.size * 0.1))
    return float(flat[-top_k:].mean())


def compute_proxy_estimate(pos: np.ndarray,
                           sizes: np.ndarray,
                           benchmark,
                           net_index: "NetIndex",
                           cw: float, ch: float) -> Tuple[float, float, float]:
    """
    Cheap stand-in for the real proxy_cost. Returns (hpwl, density, total)
    where total is hpwl + 0.5*density (we drop congestion since it requires
    routing and is too expensive to compute inside a search loop).

    NOT bit-exact with TILOS' proxy_cost — the goal is to give your inner
    loop a reasonable signal that's directionally aligned. Use the
    `total` value for SA acceptance. Wirelength is in canvas units;
    density is normalized as in compute_density_proxy. The final ranking
    Shinka sees comes from the actual proxy_cost evaluator.

    Vectorized. Suitable for inner-loop calls.

    Returns:
        (hpwl, density, total)  all floats.
    """
    h = compute_total_hpwl(pos, benchmark, net_index)
    d = compute_density_proxy(pos, sizes, cw, ch)
    # Match the proxy_cost weighting roughly: 1.0*WL + 0.5*density.
    return float(h), float(d), float(h + 0.5 * d)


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
    """Macro placer. Submission contract: `place(benchmark) -> Tensor[N,2]`.

    Optional second arg: `place(benchmark, place_budget_s)` — when the runner
    calls with a budget, code in the EVOLVE-BLOCK MUST honor it via the
    `t_deadline` variable set up below. When called without a budget (e.g.
    directly from a notebook), `t_deadline=None` and the EVOLVE-BLOCK can
    run until completion. The submission contract is unchanged: a Tensor[N,2]
    placement is returned regardless.
    """

    def place(self, benchmark: Benchmark,
              place_budget_s: Optional[float] = None) -> torch.Tensor:
        # Hard wall set by the runner. EVOLVE-BLOCK code MUST exit before
        # this deadline or the whole evaluation times out and the candidate
        # is failed (-1e6). The runner allocates roughly 30s/benchmark
        # across the 17-benchmark sweep — the largest IBMs (ibm17/18) need
        # most of it.
        t_start = time.time()
        t_deadline = (t_start + place_budget_s) if place_budget_s else None

        n_hard = benchmark.num_hard_macros
        sizes_np = benchmark.macro_sizes[:n_hard].numpy().astype(np.float64)
        cw = float(benchmark.canvas_width)
        ch = float(benchmark.canvas_height)
        movable = benchmark.get_movable_mask()[:n_hard].numpy()

        # Step 1: Legalize initial hard macro placement (fixed infrastructure).
        pos = benchmark.macro_positions[:n_hard].numpy().copy().astype(np.float64)
        pos = _legalize(pos, sizes_np, movable, cw, ch)

        # EVOLVE-BLOCK-START
        net_index = build_net_index(benchmark)
        movable_idx = np.where(movable)[0]
        n_movable = len(movable_idx)

        if n_movable > 0:
            half_w = sizes_np[:, 0] / 2.0
            half_h = sizes_np[:, 1] / 2.0
            lo_x = half_w
            hi_x = cw - half_w
            lo_y = half_h
            hi_y = ch - half_h

            # Current best
            _, _, best_est = compute_proxy_estimate(pos, sizes_np, benchmark, net_index, cw, ch)
            best_pos = pos.copy()
            legalized_pos = pos.copy()

            # ── Phase 1: Centroid warm-start with multiple strengths ──
            for alpha in [0.3, 0.5, 0.7, 0.9]:
                if t_deadline and time.time() > t_deadline - 3.0:
                    break
                trial = legalized_pos.copy()
                for mi in movable_idx:
                    mi_int = int(mi)
                    c = net_centroid_for_macro(legalized_pos, benchmark, mi_int, net_index)
                    nx = legalized_pos[mi_int, 0] + alpha * (c[0] - legalized_pos[mi_int, 0])
                    ny = legalized_pos[mi_int, 1] + alpha * (c[1] - legalized_pos[mi_int, 1])
                    trial[mi_int] = [np.clip(nx, lo_x[mi_int], hi_x[mi_int]),
                                     np.clip(ny, lo_y[mi_int], hi_y[mi_int])]
                trial = _legalize(trial, sizes_np, movable, cw, ch)
                _, _, trial_est = compute_proxy_estimate(trial, sizes_np, benchmark, net_index, cw, ch)
                if trial_est < best_est:
                    best_est = trial_est
                    best_pos = trial.copy()

            # Also try a second round of centroid from the best so far
            if t_deadline is None or time.time() < t_deadline - 2.0:
                for alpha in [0.3, 0.5]:
                    if t_deadline and time.time() > t_deadline - 2.0:
                        break
                    trial = best_pos.copy()
                    for mi in movable_idx:
                        mi_int = int(mi)
                        c = net_centroid_for_macro(best_pos, benchmark, mi_int, net_index)
                        nx = best_pos[mi_int, 0] + alpha * (c[0] - best_pos[mi_int, 0])
                        ny = best_pos[mi_int, 1] + alpha * (c[1] - best_pos[mi_int, 1])
                        trial[mi_int] = [np.clip(nx, lo_x[mi_int], hi_x[mi_int]),
                                         np.clip(ny, lo_y[mi_int], hi_y[mi_int])]
                    trial = _legalize(trial, sizes_np, movable, cw, ch)
                    _, _, trial_est = compute_proxy_estimate(trial, sizes_np, benchmark, net_index, cw, ch)
                    if trial_est < best_est:
                        best_est = trial_est
                        best_pos = trial.copy()

            pos = best_pos.copy()
            hpwl, dens, est = compute_proxy_estimate(pos, sizes_np, benchmark, net_index, cw, ch)
            best_est = est

            # ── Phase 2: Simulated Annealing ──
            time_remaining = (t_deadline - time.time() - 0.5) if t_deadline else 60.0
            if time_remaining > 1.0:
                sa_start = time.time()
                sa_budget = time_remaining

                # Calibrate temperature: sample a few random moves
                deltas_sample = []
                for _ in range(min(50, n_movable * 3)):
                    mi = movable_idx[random.randint(0, n_movable - 1)]
                    mi = int(mi)
                    trial_pos = pos.copy()
                    scale = max(cw, ch) * 0.1
                    nx = np.clip(pos[mi, 0] + random.gauss(0, scale), lo_x[mi], hi_x[mi])
                    ny = np.clip(pos[mi, 1] + random.gauss(0, scale), lo_y[mi], hi_y[mi])
                    trial_pos[mi] = [nx, ny]
                    if not overlaps_vectorized(trial_pos, sizes_np, mi):
                        dh = incremental_hpwl_delta(pos, trial_pos, benchmark, mi, net_index)
                        deltas_sample.append(abs(dh))

                if deltas_sample:
                    median_delta = float(np.median(deltas_sample))
                    T_init = max(median_delta * 2.0, 1.0)
                else:
                    T_init = max(cw, ch) * 0.5

                T_min = T_init * 0.001

                step = 0
                accepted = 0
                rejected_overlap = 0

                while time.time() < (sa_start + sa_budget):
                    elapsed = time.time() - sa_start
                    frac = min(elapsed / max(sa_budget, 0.01), 1.0)
                    T = T_init * ((T_min / T_init) ** frac)

                    r = random.random()

                    if r < 0.15 and n_movable >= 2:
                        # ── SWAP move ──
                        idx1 = random.randint(0, n_movable - 1)
                        idx2 = random.randint(0, n_movable - 2)
                        if idx2 >= idx1:
                            idx2 += 1
                        m1 = int(movable_idx[idx1])
                        m2 = int(movable_idx[idx2])

                        new_pos = pos.copy()
                        nx1 = np.clip(pos[m2, 0], lo_x[m1], hi_x[m1])
                        ny1 = np.clip(pos[m2, 1], lo_y[m1], hi_y[m1])
                        nx2 = np.clip(pos[m1, 0], lo_x[m2], hi_x[m2])
                        ny2 = np.clip(pos[m1, 1], lo_y[m2], hi_y[m2])
                        new_pos[m1] = [nx1, ny1]
                        new_pos[m2] = [nx2, ny2]

                        if overlaps_vectorized(new_pos, sizes_np, m1) or overlaps_vectorized(new_pos, sizes_np, m2):
                            step += 1
                            rejected_overlap += 1
                            continue

                        # For swap, compute full cost change
                        new_hpwl = compute_total_hpwl(new_pos, benchmark, net_index)
                        new_dens = compute_density_proxy(new_pos, sizes_np, cw, ch)
                        new_est_val = new_hpwl + 0.5 * new_dens
                        d_total = new_est_val - est

                        if d_total < 0 or random.random() < math.exp(-d_total / max(T, 1e-12)):
                            pos = new_pos
                            hpwl = new_hpwl
                            dens = new_dens
                            est = new_est_val
                            accepted += 1
                            if est < best_est:
                                best_est = est
                                best_pos = pos.copy()
                        step += 1
                        continue

                    # ── Single macro move ──
                    mi = int(movable_idx[random.randint(0, n_movable - 1)])

                    if r < 0.55:
                        # Move toward net centroid with noise
                        c = net_centroid_for_macro(pos, benchmark, mi, net_index)
                        alpha_move = random.uniform(0.05, 0.6)
                        noise_scale = T / T_init * max(cw, ch) * 0.05
                        nx = pos[mi, 0] + alpha_move * (c[0] - pos[mi, 0]) + random.gauss(0, noise_scale)
                        ny = pos[mi, 1] + alpha_move * (c[1] - pos[mi, 1]) + random.gauss(0, noise_scale)
                    elif r < 0.85:
                        # Random shift proportional to temperature
                        scale = (T / T_init) * max(cw, ch) * 0.15
                        nx = pos[mi, 0] + random.gauss(0, scale)
                        ny = pos[mi, 1] + random.gauss(0, scale)
                    else:
                        # Large random jump (exploration)
                        nx = random.uniform(lo_x[mi], hi_x[mi])
                        ny = random.uniform(lo_y[mi], hi_y[mi])

                    nx = float(np.clip(nx, lo_x[mi], hi_x[mi]))
                    ny = float(np.clip(ny, lo_y[mi], hi_y[mi]))

                    new_pos = pos.copy()
                    new_pos[mi] = [nx, ny]

                    if overlaps_vectorized(new_pos, sizes_np, mi):
                        step += 1
                        rejected_overlap += 1
                        continue

                    d_hpwl = incremental_hpwl_delta(pos, new_pos, benchmark, mi, net_index)

                    # Compute density change periodically or when HPWL improves
                    if step % 4 == 0 or d_hpwl < 0:
                        new_dens = compute_density_proxy(new_pos, sizes_np, cw, ch)
                        d_dens = new_dens - dens
                    else:
                        d_dens = 0.0
                        new_dens = dens

                    d_total = d_hpwl + 0.5 * d_dens

                    if d_total < 0 or random.random() < math.exp(-d_total / max(T, 1e-12)):
                        pos = new_pos
                        hpwl += d_hpwl
                        dens = new_dens
                        est += d_total
                        accepted += 1
                        if est < best_est:
                            best_est = est
                            best_pos = pos.copy()

                    step += 1

                # Restore best
                pos = best_pos.copy()

                # ── Phase 3: Final greedy refinement with centroid moves ──
                time_left = (t_deadline - time.time() - 0.3) if t_deadline else 5.0
                if time_left > 0.5:
                    improved = True
                    hpwl_cur, dens_cur, est_cur = compute_proxy_estimate(
                        pos, sizes_np, benchmark, net_index, cw, ch)
                    while improved and (t_deadline is None or time.time() < t_deadline - 0.3):
                        improved = False
                        # Sort macros by their net HPWL contribution (worst first)
                        net_hpwls = per_net_hpwl(pos, benchmark, net_index)
                        macro_cost = np.zeros(n_hard, dtype=np.float64)
                        for mi_idx in movable_idx:
                            mi_int = int(mi_idx)
                            affected = net_index.macro_to_nets[mi_int]
                            if affected.size > 0:
                                macro_cost[mi_int] = net_hpwls[affected].sum()
                        worst_order = np.argsort(-macro_cost[movable_idx])
                        for wi in worst_order:
                            if t_deadline and time.time() > t_deadline - 0.3:
                                break
                            mi_int = int(movable_idx[wi])
                            c = net_centroid_for_macro(pos, benchmark, mi_int, net_index)
                            # Try several positions: centroid, halfway, quarter
                            for af in [1.0, 0.5, 0.25, 0.1]:
                                nx = pos[mi_int, 0] + af * (c[0] - pos[mi_int, 0])
                                ny = pos[mi_int, 1] + af * (c[1] - pos[mi_int, 1])
                                nx = float(np.clip(nx, lo_x[mi_int], hi_x[mi_int]))
                                ny = float(np.clip(ny, lo_y[mi_int], hi_y[mi_int]))
                                new_pos = pos.copy()
                                new_pos[mi_int] = [nx, ny]
                                if overlaps_vectorized(new_pos, sizes_np, mi_int):
                                    continue
                                d_hpwl = incremental_hpwl_delta(pos, new_pos, benchmark, mi_int, net_index)
                                new_dens = compute_density_proxy(new_pos, sizes_np, cw, ch)
                                d_dens = new_dens - dens_cur
                                d_total = d_hpwl + 0.5 * d_dens
                                if d_total < -1e-6:
                                    pos = new_pos
                                    est_cur += d_total
                                    dens_cur = new_dens
                                    improved = True
                                    break
        # EVOLVE-BLOCK-END

        # Build full placement output (soft macros stay at initial positions).
        full_pos = benchmark.macro_positions.clone()
        full_pos[:n_hard] = torch.tensor(pos, dtype=torch.float32)
        return full_pos