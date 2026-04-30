"""
Run mononoke_v4's best_program.py on a benchmark and save a placement viz.

Usage:
    python visualize_best.py [benchmark_name] [--out path.png]

Default benchmark: ibm01. Default out: ./best_placement_<bench>.png
"""

import argparse
import importlib.util
import sys
from pathlib import Path

from macro_place.benchmark import Benchmark
from macro_place.utils import visualize_placement


HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
BENCH_DIR = REPO / "benchmarks" / "processed" / "public"
BEST_PROG = HERE / "openevolve_output" / "best" / "best_program.py"


def load_placer(path: Path):
    spec = importlib.util.spec_from_file_location("best_program", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["best_program"] = mod
    spec.loader.exec_module(mod)
    return mod.MyPlacer()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("benchmark", nargs="?", default="ibm01")
    p.add_argument("--out", default=None)
    p.add_argument("--program", default=None,
                   help="path to a best_program.py (default: openevolve_output/best/best_program.py)")
    args = p.parse_args()

    bench_path = BENCH_DIR / f"{args.benchmark}.pt"
    if not bench_path.exists():
        print(f"benchmark not found: {bench_path}", file=sys.stderr)
        sys.exit(1)

    program_path = Path(args.program) if args.program else BEST_PROG
    out = Path(args.out) if args.out else HERE / f"best_placement_{args.benchmark}.png"

    print(f"loading {bench_path}")
    bench = Benchmark.load(str(bench_path))
    print(f"  canvas={bench.canvas_width:.2f}x{bench.canvas_height:.2f}, "
          f"hard={bench.num_hard_macros}, total={bench.num_macros}")

    print(f"running placer from {program_path}")
    placer = load_placer(program_path)
    placement = placer.place(bench)
    print(f"  placement shape={tuple(placement.shape)}")

    print(f"saving viz to {out}")
    visualize_placement(placement, bench, save_path=str(out))


if __name__ == "__main__":
    main()
