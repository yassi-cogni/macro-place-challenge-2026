"""
Run mononoke_v6's best_program.py from each checkpoint on a benchmark, save a
placement viz per checkpoint, and stitch them into an animated GIF.

Each checkpoint runs in a fresh subprocess so DREAMPlace / RNG / module-level
state cannot leak between placers.

Usage:
    python visualize_best.py [benchmark_name] [--out-dir DIR] [--gif PATH]
                             [--duration MS] [--checkpoints N N ...]

Default benchmark: ibm01.
Default out dir: ./checkpoint_viz_<bench>/
Default gif:     ./checkpoint_evolution_<bench>.gif
"""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
BENCH_DIR = REPO / "benchmarks" / "processed" / "public"
CKPT_ROOT = HERE / "openevolve_output" / "checkpoints"


# ── child mode ───────────────────────────────────────────────────────────────
# When invoked with --child, render a single checkpoint and exit. This runs in
# a fresh interpreter so module-level state (DREAMPlace, RNG seeds, torch
# threads) can't carry over between checkpoints.
def _run_child(program_path: Path, bench_path: Path, out_path: Path) -> int:
    import importlib.util
    from macro_place.benchmark import Benchmark
    from macro_place.utils import visualize_placement

    bench = Benchmark.load(str(bench_path))
    spec = importlib.util.spec_from_file_location("best_program", str(program_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["best_program"] = mod
    spec.loader.exec_module(mod)
    placer = mod.MyPlacer()
    placement = placer.place(bench)
    print(f"  placement shape={tuple(placement.shape)}")
    visualize_placement(placement, bench, save_path=str(out_path))
    return 0


def discover_checkpoints(root: Path):
    if not root.exists():
        return []
    pat = re.compile(r"checkpoint_(\d+)$")
    found = []
    for d in root.iterdir():
        m = pat.match(d.name)
        if m and (d / "best_program.py").exists():
            found.append((int(m.group(1)), d))
    found.sort(key=lambda x: x[0])
    return found


def make_gif(frames, gif_path: Path, duration_ms: int):
    try:
        from PIL import Image
    except ImportError:
        print("Pillow not installed; skipping gif. Install: pip install Pillow",
              file=sys.stderr)
        return
    if not frames:
        print("no frames to gif", file=sys.stderr)
        return
    imgs = [Image.open(f).convert("RGB") for f in frames]
    imgs[0].save(
        str(gif_path),
        save_all=True,
        append_images=imgs[1:],
        duration=duration_ms,
        loop=0,
    )
    print(f"wrote gif: {gif_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("benchmark", nargs="?", default="ibm01")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--gif", default=None)
    p.add_argument("--duration", type=int, default=600,
                   help="gif frame duration in ms (default 600)")
    p.add_argument("--checkpoints", type=int, nargs="*", default=None,
                   help="only render these checkpoint numbers (default: all)")
    # Internal: render a single checkpoint in this process.
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--program", default=None, help=argparse.SUPPRESS)
    p.add_argument("--bench-path", default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.child:
        return _run_child(Path(args.program), Path(args.bench_path), Path(args.out))

    bench_path = BENCH_DIR / f"{args.benchmark}.pt"
    if not bench_path.exists():
        print(f"benchmark not found: {bench_path}", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.out_dir) if args.out_dir else HERE / f"checkpoint_viz_{args.benchmark}"
    gif_path = Path(args.gif) if args.gif else HERE / f"checkpoint_evolution_{args.benchmark}.gif"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"benchmark: {bench_path}")

    ckpts = discover_checkpoints(CKPT_ROOT)
    if args.checkpoints:
        wanted = set(args.checkpoints)
        ckpts = [(n, d) for n, d in ckpts if n in wanted]
    if not ckpts:
        print(f"no checkpoints found under {CKPT_ROOT}", file=sys.stderr)
        sys.exit(1)
    print(f"found {len(ckpts)} checkpoints: {[n for n, _ in ckpts]}")

    frames = []
    for n, d in ckpts:
        prog = d / "best_program.py"
        out = out_dir / f"checkpoint_{n:04d}_{args.benchmark}.png"
        print(f"\n[checkpoint {n}] {prog}")
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--child",
            "--program", str(prog),
            "--bench-path", str(bench_path),
            "--out", str(out),
        ]
        # Make sure the child can import macro_place even if PYTHONPATH wasn't set.
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO) + (":" + env["PYTHONPATH"] if "PYTHONPATH" in env else "")
        try:
            subprocess.run(cmd, check=True, env=env)
            frames.append(out)
        except subprocess.CalledProcessError as e:
            print(f"  FAILED checkpoint {n}: exit {e.returncode}", file=sys.stderr)

    if frames:
        make_gif(frames, gif_path, args.duration)
    else:
        print("no frames produced; skipping gif", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main() or 0)
