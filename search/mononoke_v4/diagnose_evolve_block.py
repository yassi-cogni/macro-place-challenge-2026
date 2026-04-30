"""
Diagnose: does the EVOLVE-BLOCK actually move macros on ibm01?

Strategy: monkey-patch macro_place's _legalize-equivalents at runtime so we
can capture `pos` at three points:
  T0  = pos right BEFORE the EVOLVE-BLOCK runs (i.e. after the initial
        legalize in the placer's own _legalize() call at line 143)
  T1  = pos right AFTER the EVOLVE-BLOCK ends (i.e. as the input to the
        final _legalize() call at the end of place())
  T2  = pos AFTER the final legalize (= the placer's actual output)

We patch the placer module's local `_legalize` symbol AFTER importing the
candidate, so each call records its argument. Two calls per place(): the
1st is initial-legalize (input -> T0_in, output -> T0_out=T0), the 2nd is
final-legalize (input -> T1, output -> T2).

For each of the 3 distinct programs we report:
  ||T1 - T0||         = how far the EVOLVE-BLOCK moved things
  ||T2 - T1||         = how much the final legalize changed things
  ||T2 - T0||         = net change attributable to the placer
  byte-equality of T2 = whether outputs collapse to the same legal placement

This is read-only: doesn't touch the candidate source.
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

from macro_place.benchmark import Benchmark


CHECKPOINTS = {
    "ckpt_010 (md5 a882a2cd)": "search/mononoke_v4/openevolve_output/checkpoints/checkpoint_10/best_program.py",
    "ckpt_030 (md5 e2357436)": "search/mononoke_v4/openevolve_output/checkpoints/checkpoint_30/best_program.py",
    "ckpt_070 (md5 36f921dc)": "search/mononoke_v4/openevolve_output/checkpoints/checkpoint_70/best_program.py",
}


def load_with_capture(path: str, name: str):
    """Load module, then patch its _legalize so we can capture pre/post calls."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)

    captured = []  # list of (input_pos.copy(), output_pos.copy())
    real_legalize = mod._legalize

    def patched_legalize(pos, sizes, movable, cw, ch):
        in_copy = pos.copy()
        out = real_legalize(pos, sizes, movable, cw, ch)
        captured.append((in_copy, out.copy()))
        return out

    mod._legalize = patched_legalize
    return mod, captured


def summary(label, pos):
    return (
        f"{label}: shape={pos.shape}, "
        f"mean=({pos[:,0].mean():.3f},{pos[:,1].mean():.3f}), "
        f"md5={hashlib.md5(pos.tobytes()).hexdigest()[:8]}"
    )


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("benchmark", nargs="?", default="ibm01")
    args = p.parse_args()
    bench = Benchmark.load(f"benchmarks/processed/public/{args.benchmark}.pt")
    n_hard = bench.num_hard_macros
    print(f"benchmark: {args.benchmark}, n_hard={n_hard}, canvas={bench.canvas_width:.2f}x{bench.canvas_height:.2f}")
    print()

    finals = {}  # label -> T2
    for label, path in CHECKPOINTS.items():
        print(f"=== {label} ===")
        mod, captured = load_with_capture(path, f"diag_{abs(hash(label))}")
        placer = mod.MyPlacer()
        out = placer.place(bench).numpy()

        if len(captured) != 2:
            print(f"  WARN: expected 2 _legalize calls, got {len(captured)}")
            continue

        # Call 1 = initial legalize at line 143. Its output is T0.
        # Call 2 = final legalize at end of place(). Its input is T1, output is T2.
        T0 = captured[0][1][:n_hard]
        T1 = captured[1][0][:n_hard]
        T2 = captured[1][1][:n_hard]

        d_evolve = np.linalg.norm(T1 - T0)
        d_legalize = np.linalg.norm(T2 - T1)
        d_total = np.linalg.norm(T2 - T0)
        max_evolve = float(np.abs(T1 - T0).max())
        max_legalize = float(np.abs(T2 - T1).max())

        # Per-macro: how many actually moved during the EVOLVE-BLOCK?
        per_macro_evolve = np.linalg.norm(T1 - T0, axis=1)
        n_moved = int((per_macro_evolve > 0.01).sum())

        print(f"  {summary('T0 post-init-legalize', T0)}")
        print(f"  {summary('T1 post-EVOLVE-BLOCK ', T1)}")
        print(f"  {summary('T2 post-final-legalize', T2)}")
        print(f"  ||T1-T0||  EVOLVE-BLOCK movement   : {d_evolve:.4f}  (max per-coord: {max_evolve:.3f})")
        print(f"  ||T2-T1||  final-legalize movement : {d_legalize:.4f}  (max per-coord: {max_legalize:.3f})")
        print(f"  ||T2-T0||  net placer movement     : {d_total:.4f}")
        print(f"  macros moved by EVOLVE-BLOCK (>0.01): {n_moved}/{n_hard}")
        print()

        finals[label] = T2

    # Cross-checkpoint comparison of T2 (the actual placer outputs).
    print("=== cross-checkpoint comparison of FINAL outputs (T2) ===")
    labels = list(finals.keys())
    for i, a in enumerate(labels):
        for b in labels[i+1:]:
            d = np.linalg.norm(finals[a] - finals[b])
            print(f"  ||{a} - {b}||  =  {d:.6f}")


if __name__ == "__main__":
    main()
