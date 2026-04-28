"""
Static HTML/PNG plot for mononoke_v1 evolution progress.

Reads:
  search/mononoke_v1/openevolve_output/checkpoints/checkpoint_*/programs/*.json
  search/mononoke_v1/cost_log.jsonl

Writes:
  search/mononoke_v1/openevolve_output/progress.html
  search/mononoke_v1/openevolve_output/progress.png

Re-run anytime — it reads everything fresh:
    python search/mononoke_v1/plot.py
For continuous refresh during a run (every 10 iters), use plot_watch.sh.

The competition metric is avg_proxy: LOWER IS BETTER.
The plot's y-axis shows avg_proxy directly so you don't have to flip signs
in your head. (combined_score = -avg_proxy is OpenEvolve's internal
maximization signal — we never plot that.)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from glob import glob
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Public reference points on the avg_proxy axis (lower is better).
# Numbers come from README.md leaderboard table + macro_place/evaluate.py.
LEADERBOARD = [
    ("greedy_row baseline", 2.2109, "#888888"),
    ("SA baseline",         2.1251, "#bf6f00"),
    ("will_seed (in repo)", 1.5338, "#7a3f9d"),
    ("RePlAce baseline",    1.4578, "#c43539"),
    ("Cezar #1 (current)",  1.2224, "#1f8a3a"),
]
INVALID_PLOT_VALUE = 1e5  # programs that failed get pushed off the top


# ─── Loaders ──────────────────────────────────────────────────────────────


def _load_programs(run_dir: str) -> List[Dict[str, Any]]:
    """Find all program JSONs across all checkpoints, dedup by id."""
    pattern = os.path.join(
        run_dir, "openevolve_output", "checkpoints",
        "checkpoint_*", "programs", "*.json",
    )
    seen: Dict[str, Dict[str, Any]] = {}
    for path in glob(pattern):
        try:
            with open(path) as f:
                obj = json.load(f)
        except Exception:
            continue
        pid = obj.get("id")
        if not pid or pid in seen:
            continue
        seen[pid] = obj
    return sorted(seen.values(), key=lambda p: p.get("iteration_found", -1))


def _load_cost_log(run_dir: str) -> List[Dict[str, Any]]:
    path = os.path.join(run_dir, "cost_log.jsonl")
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


# ─── Categorize programs ──────────────────────────────────────────────────


def _categorize(programs: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    """
    Split programs into three buckets keyed by iteration:
      valid    : valid==1, finite avg_proxy
      invalid  : valid==0 but produced a finite avg_proxy (overlap penalty)
      failed   : crashed/timeout, no usable proxy
    Returns dict of {bucket: dict(iters, proxies)}.
    """
    valid_iters, valid_proxies = [], []
    invalid_iters, invalid_proxies = [], []
    failed_iters = []

    for p in programs:
        m = p.get("metrics", {})
        it = p.get("iteration_found", 0)
        proxy = m.get("avg_proxy")
        if proxy is None:
            proxy = m.get("proxy_cost")
        valid = m.get("valid", 0.0) >= 1.0
        if proxy is None or proxy >= INVALID_PLOT_VALUE:
            failed_iters.append(it)
        elif valid:
            valid_iters.append(it)
            valid_proxies.append(proxy)
        else:
            invalid_iters.append(it)
            invalid_proxies.append(proxy)

    return {
        "valid": (np.array(valid_iters), np.array(valid_proxies)),
        "invalid": (np.array(invalid_iters), np.array(invalid_proxies)),
        "failed": np.array(failed_iters),
    }


# ─── Figure ──────────────────────────────────────────────────────────────


def _make_figure(programs: List[Dict[str, Any]], cost_rows: List[Dict[str, Any]]) -> plt.Figure:
    cats = _categorize(programs)
    valid_iters, valid_proxies = cats["valid"]
    invalid_iters, invalid_proxies = cats["invalid"]
    failed_iters = cats["failed"]

    # Top axis: avg_proxy over iteration. Bottom axis: failure rate. Right axis
    # on top plot: cumulative count of programs evaluated (so empty plots
    # still show something useful).
    fig, axes = plt.subplots(2, 1, figsize=(12, 9), height_ratios=[3, 1])
    ax0, ax1 = axes

    # ─ Top plot: avg_proxy vs iteration ───────────────────────────────
    # Determine y-axis range
    all_proxies = list(valid_proxies) + list(invalid_proxies) + [v for _, v, _ in LEADERBOARD]
    if all_proxies:
        ymin = max(0.5, min(all_proxies) * 0.92)
        ymax = max(all_proxies) * 1.08
    else:
        ymin, ymax = 1.0, 2.5

    # Determine x-axis range
    all_iters_arr: List[int] = []
    for arr in (valid_iters, invalid_iters, failed_iters):
        if len(arr):
            all_iters_arr.extend(arr.tolist())
    if all_iters_arr:
        xmin = -0.5
        xmax = max(all_iters_arr) + 0.5
    else:
        xmin, xmax = -0.5, 0.5

    ax0.set_xlim(xmin, xmax)
    ax0.set_ylim(ymin, ymax)

    # Reference lines — placed BEFORE scatter so points sit on top.
    # Stagger label x-positions to avoid overlap.
    label_x = xmin + (xmax - xmin) * 0.02
    for label, val, color in LEADERBOARD:
        if val < ymin or val > ymax:
            continue
        ax0.axhline(val, color=color, linestyle="--", linewidth=1.2, alpha=0.55, zorder=1)
        ax0.text(
            label_x, val,
            f" {label} = {val:.3f}",
            color=color, fontsize=9, fontweight="bold",
            va="center", ha="left",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5),
            zorder=2,
        )

    # Failed programs: render as red ×s pinned at the top of the visible range
    # so the eye sees "we tried these but they crashed" without distorting axes.
    if len(failed_iters):
        fail_y = ymax - (ymax - ymin) * 0.04
        ax0.scatter(
            failed_iters, [fail_y] * len(failed_iters),
            marker="x", c="#c43539", s=44, alpha=0.7, zorder=3,
            label=f"failed/timeout ({len(failed_iters)})",
        )

    # Invalid (overlapping) programs: orange triangles
    if len(invalid_iters):
        ax0.scatter(
            invalid_iters, invalid_proxies,
            marker="^", c="#bf6f00", s=42, alpha=0.7, zorder=3,
            label=f"invalid/overlaps ({len(invalid_iters)})",
        )

    # Valid programs: blue dots
    if len(valid_iters):
        ax0.scatter(
            valid_iters, valid_proxies,
            marker="o", c="#1f5fbf", s=46, alpha=0.75, zorder=4,
            label=f"valid ({len(valid_iters)})",
        )

        # Running best (over valid only).
        order = np.argsort(valid_iters)
        iv = valid_iters[order]
        pv = valid_proxies[order]
        running_best = np.minimum.accumulate(pv)
        ax0.plot(iv, running_best, color="#1f5fbf", linewidth=2.5,
                 alpha=0.9, zorder=5, label="running best")

    ax0.set_xlabel("iteration", fontsize=11)
    ax0.set_ylabel("avg_proxy  (LOWER = BETTER)", fontsize=11)
    ax0.set_title("mononoke_v1 — evolution progress vs. public leaderboard",
                  fontsize=13, fontweight="bold")
    ax0.grid(alpha=0.25, zorder=0)
    ax0.legend(loc="upper right", fontsize=9, framealpha=0.9)

    # ─ Bottom plot: success/failure ratio over time, binned ──────────
    # Cumulative success-rate plot is more useful than the boxplot we had.
    if len(programs):
        bin_size = max(1, len(programs) // 20)
        sorted_progs = sorted(programs, key=lambda p: p.get("iteration_found", 0))
        bins_iter, bins_pct_valid = [], []
        for i in range(0, len(sorted_progs), bin_size):
            chunk = sorted_progs[i: i + bin_size]
            n = len(chunk)
            n_valid = sum(
                1 for p in chunk
                if p.get("metrics", {}).get("valid", 0.0) >= 1.0
            )
            bins_iter.append(chunk[len(chunk) // 2].get("iteration_found", 0))
            bins_pct_valid.append(100.0 * n_valid / n)
        ax1.plot(bins_iter, bins_pct_valid, marker="o",
                 color="#1f5fbf", linewidth=2)
        ax1.fill_between(bins_iter, 0, bins_pct_valid, alpha=0.15, color="#1f5fbf")
        ax1.set_ylim(-2, 102)
        ax1.set_xlim(xmin, xmax)
        ax1.set_xlabel("iteration", fontsize=11)
        ax1.set_ylabel("% valid (binned)", fontsize=11)
        ax1.set_title("Candidate success rate over time", fontsize=11)
        ax1.grid(alpha=0.25)
    else:
        ax1.text(0.5, 0.5, "No programs evaluated yet",
                 ha="center", va="center", transform=ax1.transAxes,
                 fontsize=11, color="gray")
        ax1.set_xticks([])
        ax1.set_yticks([])

    fig.tight_layout()
    return fig


# ─── HTML report ──────────────────────────────────────────────────────────


def _render_html(
    fig: plt.Figure,
    programs: List[Dict[str, Any]],
    cost_rows: List[Dict[str, Any]],
    png_path: str,
) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    fig.savefig(png_path, dpi=110, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")

    cats = _categorize(programs)
    valid_iters, valid_proxies = cats["valid"]
    invalid_iters, invalid_proxies = cats["invalid"]
    failed_iters = cats["failed"]
    n_total = len(programs)
    n_valid = len(valid_iters)
    n_invalid = len(invalid_iters)
    n_failed = len(failed_iters)

    best_program = None
    best_proxy = None
    if n_valid:
        i_best = int(np.argmin(valid_proxies))
        best_proxy = float(valid_proxies[i_best])
        best_iter = int(valid_iters[i_best])
        for p in programs:
            m = p.get("metrics", {})
            ip = m.get("avg_proxy", m.get("proxy_cost"))
            if (ip is not None and abs(ip - best_proxy) < 1e-9
                    and p.get("iteration_found") == best_iter
                    and m.get("valid", 0.0) >= 1.0):
                best_program = p
                break

    # Stage breakdown from cost log.
    stage_stats: Dict[str, Dict[str, float]] = {}
    for r in cost_rows:
        s = r.get("stage", "?")
        st = stage_stats.setdefault(s, {"n": 0, "wall_total": 0.0, "errors": 0})
        st["n"] += 1
        st["wall_total"] += r.get("wall_s", 0.0) or 0.0
        if r.get("error"):
            st["errors"] += 1

    # ── HTML ────────────────────────────────────────────────────────────
    parts = [f"""<!doctype html>
<html><head><meta charset="utf-8"><title>mononoke_v1 progress</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif;
          max-width: 1200px; margin: 24px auto; padding: 0 20px;
          background: #fafafa; color: #222; }}
  h1 {{ margin-bottom: 4px; }}
  .muted {{ color: #888; font-size: 0.9em; margin-top: 0; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 24px;
           margin: 16px 0 28px 0; }}
  .card {{ background: white; border: 1px solid #e3e3e3;
           border-radius: 6px; padding: 14px 18px; }}
  .card h2 {{ margin: 0 0 8px 0; font-size: 1.1em; color: #333; }}
  table {{ border-collapse: collapse; font-size: 0.95em; }}
  td, th {{ padding: 4px 12px 4px 0; text-align: left; }}
  .num {{ font-variant-numeric: tabular-nums; font-weight: 600; }}
  .delta-good {{ color: #1f8a3a; font-weight: 600; }}
  .delta-bad  {{ color: #c43539; font-weight: 600; }}
  code {{ background: #f1f1f1; padding: 1px 6px; border-radius: 3px;
          font-size: 0.9em; }}
  img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px;
         background: white; }}
</style></head>
<body>
<h1>mononoke_v1 — evolution progress</h1>
<p class="muted">Static report. Re-run <code>python search/mononoke_v1/plot.py</code>
to refresh, or <code>./search/mononoke_v1/plot_watch.sh</code> for auto-refresh.</p>
<p class="muted"><b>Scoring:</b> <code>avg_proxy = 1.0·wirelength + 0.5·density + 0.5·congestion</code>
across the IBM benchmarks. <b>Lower is better.</b> The plot's y-axis shows
avg_proxy directly. OpenEvolve internally maximizes
<code>combined_score = -avg_proxy</code> — we don't plot that.</p>

<div class="grid">
  <div class="card">
    <h2>Overall</h2>
    <table>
      <tr><th>Programs evaluated</th><td class="num">{n_total}</td></tr>
      <tr><th>Valid (no overlaps)</th><td class="num">{n_valid}</td></tr>
      <tr><th>Invalid (overlaps)</th><td class="num">{n_invalid}</td></tr>
      <tr><th>Failed (crash/timeout)</th><td class="num">{n_failed}</td></tr>
"""]
    if best_proxy is not None and best_program is not None:
        bm = best_program.get("metrics", {})
        parts.append(
            f"      <tr><th>Best avg_proxy</th>"
            f"<td class=\"num\" style=\"font-size:1.15em;color:#1f8a3a\">"
            f"{best_proxy:.4f}</td></tr>\n"
            f"      <tr><th>Best iter</th><td class=\"num\">"
            f"{best_program.get('iteration_found','?')}</td></tr>\n"
            f"      <tr><th>Best id</th><td><code>"
            f"{best_program.get('id','?')[:12]}</code></td></tr>\n"
            f"      <tr><th>Total runtime</th><td class=\"num\">"
            f"{bm.get('total_runtime_s', 0):.1f}s</td></tr>\n"
        )
    parts.append("""    </table>
  </div>

  <div class="card">
    <h2>vs. public leaderboard</h2>
    <table>
      <tr><th>Reference</th><th>avg_proxy</th><th>Δ vs us</th></tr>
""")
    for label, val, _ in LEADERBOARD:
        if best_proxy is not None:
            diff = val - best_proxy
            cls = "delta-good" if diff > 0 else "delta-bad"
            text = f"{'we beat by' if diff > 0 else 'they beat by'} {abs(diff):.4f}"
            cell = f"<span class=\"{cls}\">{text}</span>"
        else:
            cell = "<i>no valid program yet</i>"
        parts.append(
            f"      <tr><td>{label}</td>"
            f"<td class=\"num\">{val:.4f}</td><td>{cell}</td></tr>\n"
        )
    parts.append("    </table>\n  </div>\n</div>\n\n")

    # Cascade stage breakdown.
    if stage_stats:
        parts.append("""<div class="card">
  <h2>Cascade stage breakdown</h2>
  <table>
    <tr><th>Stage</th><th>n calls</th><th>avg wall (s)</th><th>errors</th></tr>
""")
        for s in ("stage1", "stage2", "stage3"):
            if s not in stage_stats:
                continue
            st = stage_stats[s]
            avg = st["wall_total"] / max(st["n"], 1)
            parts.append(
                f"    <tr><td>{s}</td>"
                f"<td class=\"num\">{int(st['n'])}</td>"
                f"<td class=\"num\">{avg:.1f}</td>"
                f"<td class=\"num\">{int(st['errors'])}</td></tr>\n"
            )
        parts.append("  </table>\n</div>\n\n")

    parts.append(f"""<h2>Plots</h2>
<img src="data:image/png;base64,{b64}"/>
</body></html>
""")
    return "".join(parts)


# ─── Main ────────────────────────────────────────────────────────────────


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Static plot for mononoke_v1 progress.")
    parser.add_argument(
        "--run-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="Run directory (default: this script's parent).",
    )
    args = parser.parse_args(argv)

    programs = _load_programs(args.run_dir)
    cost_rows = _load_cost_log(args.run_dir)

    out_dir = os.path.join(args.run_dir, "openevolve_output")
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "progress.png")
    html_path = os.path.join(out_dir, "progress.html")

    fig = _make_figure(programs, cost_rows)
    html = _render_html(fig, programs, cost_rows, png_path)
    with open(html_path, "w") as f:
        f.write(html)
    plt.close(fig)

    print(f"Programs:  {len(programs)}")
    print(f"Cost rows: {len(cost_rows)}")
    print(f"HTML:      {html_path}")
    print(f"PNG:       {png_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
