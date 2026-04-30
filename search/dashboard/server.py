"""
Live experiment dashboard for search/* runs.

Supports two run formats:
  * OpenEvolve runs    (search/<name>/openevolve_output/checkpoints/.../*.json)
  * ShinkaEvolve runs  (search/<name>/results/programs.sqlite)

The Shinka loader translates each SQLite row into the OpenEvolve-shaped dict
the rest of the server already expects, so summary, plotting, and the HTML
template work uniformly across run types.

Stdlib-only HTTP server. Serves:
  GET /                        → dashboard.html with live data
  GET /api/experiments         → JSON summary of every experiment
  GET /api/plot/<exp>.png      → matplotlib PNG (regenerated on demand)
  GET /api/best                → JSON for the current best experiment

Run:
    .venv/bin/python search/dashboard/server.py --port 8080

Then open http://<host>:8080/. Page polls /api/experiments every 5s.
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.request
from glob import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # …/search
DASHBOARD_DIR = os.path.dirname(os.path.abspath(__file__))  # this script's dir

# Multi-root support: ROOTS is the authoritative list. ROOT stays as an alias
# for the first root so older single-root call sites keep working.
ROOTS: List[str] = [DEFAULT_ROOT]
ROOT = DEFAULT_ROOT  # overridden by main()


def _repo_label(root: str) -> str:
    """Human label for a root, used as the tab namespace.
    e.g. /fsx/yassi/macro-place-challenge-2026/search → 'macro-place-challenge-2026'
         /fsx/.../macro-place-challenge-2026.shinka/search → 'shinka'.
    """
    parent = os.path.basename(os.path.dirname(os.path.abspath(root)))
    if parent.endswith(".shinka"):
        return "shinka"
    return parent


def _root_for_repo(repo: str) -> Optional[str]:
    for r in ROOTS:
        if _repo_label(r) == repo:
            return r
    return None


def _default_roots() -> List[str]:
    """Default to scanning both the canonical repo and its .shinka sibling
    (if either is present). Falls back to whichever one exists."""
    here = DEFAULT_ROOT
    parent_repo = os.path.dirname(os.path.abspath(here))
    candidates = [here]
    # Look for sibling repos: foo and foo.shinka.
    repo_name = os.path.basename(parent_repo)
    if repo_name.endswith(".shinka"):
        sibling = os.path.join(os.path.dirname(parent_repo),
                               repo_name[:-len(".shinka")], "search")
    else:
        sibling = os.path.join(os.path.dirname(parent_repo),
                               repo_name + ".shinka", "search")
    if os.path.isdir(sibling) and os.path.abspath(sibling) != os.path.abspath(here):
        candidates.append(sibling)
    return [os.path.abspath(c) for c in candidates if os.path.isdir(c)]

# How long a generated PNG is considered fresh before we regenerate.
PNG_TTL_SECONDS = 10.0

# avg_proxy values >= this are treated as "failed/crashed" — don't plot.
INVALID_PLOT_VALUE = 1e5


# ─── Data loading ─────────────────────────────────────────────────────────


# ─── Leaderboard fetcher (GitHub README, cached 24h) ─────────────────────

LEADERBOARD_README_URL = (
    "https://raw.githubusercontent.com/partcleda/"
    "macro-place-challenge-2026/main/README.md"
)
LEADERBOARD_TTL_SECONDS = 24 * 3600

# Fallback used when GitHub fetch fails — last-known top entries.
FALLBACK_LEADERBOARD = [
    {"rank": 1, "team": "Cezar (ReFine)",          "value": 1.2224, "verified": True},
    {"rank": 2, "team": "MTK (DreamPlace++)",      "value": 1.2818, "verified": True},
    {"rank": 3, "team": "RoRa (RipPlace)",         "value": 1.3241, "verified": False},
    {"rank": 4, "team": "UToronto (MOSAIC)",       "value": 1.3323, "verified": True},
    {"rank": 5, "team": "Shoom (MultiDREAMPlace)", "value": 1.3381, "verified": False},
]

# In-process cache. Threading lock keeps concurrent requests from racing.
_leaderboard_cache_lock = threading.Lock()
_leaderboard_cache: Dict[str, Any] = {"fetched_at": 0.0, "data": None}


def _parse_leaderboard_md(md: str) -> List[Dict[str, Any]]:
    """Parse the markdown leaderboard table into a list of {rank, team, value, verified}."""
    # Find the leaderboard section and the table rows after it.
    section_re = re.compile(r"##\s+\S*\s*Leaderboard\b", re.IGNORECASE)
    m = section_re.search(md)
    if not m:
        return []
    body = md[m.end():]
    # Stop at the next H2 to keep parsing scoped.
    next_h2 = re.search(r"\n##\s", body)
    if next_h2:
        body = body[: next_h2.start()]
    rows: List[Dict[str, Any]] = []
    # Each leaderboard row: | rank | team | **value** | best | worst | overlaps | runtime | verified | notes |
    row_re = re.compile(
        r"^\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*\**([\d.]+)\**\s*\|"
        r"\s*[^|]*\|\s*[^|]*\|\s*[^|]*\|\s*[^|]*\|\s*([^|]*)\|",
        re.MULTILINE,
    )
    for m in row_re.finditer(body):
        rank = int(m.group(1))
        team = m.group(2).strip()
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        verified_cell = m.group(4).strip().lower()
        verified = ":white_check_mark:" in verified_cell or "✅" in verified_cell
        # Strip "(approach name)" suffix from team for compact display, keep both.
        rows.append({
            "rank": rank,
            "team": team,
            "value": value,
            "verified": verified,
        })
    return rows


def _fetch_leaderboard_uncached() -> Optional[List[Dict[str, Any]]]:
    try:
        req = urllib.request.Request(
            LEADERBOARD_README_URL,
            headers={"User-Agent": "macro-place-dashboard/1.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"leaderboard fetch failed: {e}", file=sys.stderr)
        return None
    rows = _parse_leaderboard_md(body)
    if not rows:
        print("leaderboard parse returned 0 rows", file=sys.stderr)
        return None
    return rows


def get_leaderboard() -> Dict[str, Any]:
    """Return cached leaderboard. Refreshes every LEADERBOARD_TTL_SECONDS."""
    with _leaderboard_cache_lock:
        now = time.time()
        cached = _leaderboard_cache.get("data")
        age = now - _leaderboard_cache.get("fetched_at", 0)
        if cached and age < LEADERBOARD_TTL_SECONDS:
            return {"entries": cached, "fetched_at": _leaderboard_cache["fetched_at"], "source": "cache"}
        rows = _fetch_leaderboard_uncached()
        if rows is None:
            # Use fallback but don't cache it as if it were fresh — keep retrying.
            return {
                "entries": FALLBACK_LEADERBOARD,
                "fetched_at": _leaderboard_cache.get("fetched_at", 0),
                "source": "fallback",
            }
        _leaderboard_cache["data"] = rows
        _leaderboard_cache["fetched_at"] = now
        return {"entries": rows, "fetched_at": now, "source": "live"}


def _shinka_db_path(run_dir: str) -> str:
    return os.path.join(run_dir, "results", "programs.sqlite")


def _is_shinka_run(run_dir: str) -> bool:
    return os.path.exists(_shinka_db_path(run_dir))


def _is_openevolve_run(run_dir: str) -> bool:
    return os.path.isdir(os.path.join(run_dir, "openevolve_output", "checkpoints"))


# A run is "alive" if it looks like an experiment dir AND something has
# touched its output area recently — even if no checkpoints/programs exist
# yet. This catches the early-startup window where a run is initializing.
ALIVE_RECENT_SECONDS = 600.0  # 10 minutes


def _looks_like_experiment_dir(run_dir: str) -> bool:
    """An experiment dir has both a config and a runner script."""
    has_config = (os.path.exists(os.path.join(run_dir, "config.yaml")) or
                  os.path.exists(os.path.join(run_dir, "config.yml")))
    has_runner = os.path.exists(os.path.join(run_dir, "runner.py"))
    return has_config and has_runner


def _is_alive_run(run_dir: str) -> bool:
    """True iff the experiment looks like it's currently starting up.

    Returns True when (a) the dir has the experiment shape (config + runner)
    AND (b) some output-area path has mtime within ALIVE_RECENT_SECONDS.
    """
    if not _looks_like_experiment_dir(run_dir):
        return False
    candidates = [
        os.path.join(run_dir, "cost_log.jsonl"),
        os.path.join(run_dir, "run.log"),
        os.path.join(run_dir, "openevolve_output"),
        os.path.join(run_dir, "openevolve_output", "logs"),
        os.path.join(run_dir, "results"),
    ]
    now = time.time()
    for p in candidates:
        if not os.path.exists(p):
            continue
        try:
            mt = os.path.getmtime(p)
        except OSError:
            continue
        if now - mt < ALIVE_RECENT_SECONDS:
            return True
    return False


def discover_experiments() -> List[Tuple[str, str, str]]:
    """Every search/<name>/ that looks like a run (OpenEvolve or Shinka),
    across every configured ROOT.

    Includes runs that have started up but not produced output yet
    (status will be 'empty' but they appear as tabs).

    Returns list of (repo_label, exp_name, run_dir). Excludes smoke_test*.
    Deduplicates by realpath so symlinks across repos don't double-count.
    When an experiment dir is a symlink, the tab is labeled with the *real*
    repo (where it actually lives), not the link's location.
    """
    out: List[Tuple[str, str, str]] = []
    seen_realpaths: set[str] = set()
    real_roots = {os.path.realpath(r): _repo_label(r) for r in ROOTS}
    for root in ROOTS:
        if not os.path.isdir(root):
            continue
        for entry in sorted(os.listdir(root)):
            if entry.startswith("smoke_test"):
                continue
            run_dir = os.path.join(root, entry)
            real = os.path.realpath(run_dir)
            if real in seen_realpaths:
                continue
            is_run = (_is_openevolve_run(run_dir)
                      or _is_shinka_run(run_dir)
                      or _is_alive_run(run_dir))
            if not is_run:
                continue
            real_parent = os.path.dirname(real)
            repo = real_roots.get(real_parent, _repo_label(root))
            seen_realpaths.add(real)
            out.append((repo, entry, run_dir))
    return out


def _resolve_run_dir(repo: str, name: str) -> Optional[str]:
    """Locate the run directory for a given (repo, name) pair."""
    for r, n, d in discover_experiments():
        if r == repo and n == name:
            return d
    return None


def _load_programs_openevolve(run_dir: str) -> List[Dict[str, Any]]:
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


def _load_programs_shinka(run_dir: str) -> List[Dict[str, Any]]:
    """Read Shinka's programs.sqlite and reshape each row into the OpenEvolve
    dict shape the rest of the dashboard expects:
        {id, iteration_found, timestamp, metrics: {...}}.

    Shinka stores metrics in two JSON columns (public_metrics, private_metrics)
    plus a top-level combined_score column. We merge them into one dict. The
    OpenEvolve `metrics.valid` flag is reproduced from the `correct` column.
    """
    db_path = _shinka_db_path(run_dir)
    if not os.path.exists(db_path):
        return []
    out: List[Dict[str, Any]] = []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT id, generation, timestamp, combined_score, "
            "public_metrics, private_metrics, correct, metadata "
            "FROM programs ORDER BY generation ASC"
        )
        for row in cur:
            pub = {}
            priv = {}
            try:
                pub = json.loads(row["public_metrics"] or "{}")
            except (TypeError, json.JSONDecodeError):
                pass
            try:
                priv = json.loads(row["private_metrics"] or "{}")
            except (TypeError, json.JSONDecodeError):
                pass

            # Pull api_costs (and friends) out of the metadata blob so the
            # summarizer can sum them. Shinka stores cost per program here.
            api_cost = 0.0
            embed_cost = 0.0
            try:
                md = json.loads(row["metadata"] or "{}")
                if isinstance(md, dict):
                    api_cost = float(md.get("api_costs") or 0.0)
                    embed_cost = float(md.get("embed_cost") or 0.0)
            except (TypeError, json.JSONDecodeError, ValueError):
                pass

            metrics: Dict[str, Any] = {}
            metrics.update(pub)
            metrics.update(priv)
            if row["combined_score"] is not None:
                metrics["combined_score"] = float(row["combined_score"])
            metrics["valid"] = 1.0 if row["correct"] else 0.0
            # Surface cost on the metrics dict so summarize() can read it
            # without knowing about Shinka internals.
            metrics["api_cost_usd"] = api_cost
            metrics["embed_cost_usd"] = embed_cost

            out.append({
                "id": row["id"],
                "iteration_found": int(row["generation"]),
                "timestamp": float(row["timestamp"] or 0.0),
                "metrics": metrics,
            })
        conn.close()
    except sqlite3.Error:
        return []
    return out


def _load_programs(run_dir: str) -> List[Dict[str, Any]]:
    """Unified loader. Picks Shinka or OpenEvolve format based on what's there."""
    if _is_shinka_run(run_dir):
        return _load_programs_shinka(run_dir)
    return _load_programs_openevolve(run_dir)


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


def _score_value(metrics: Dict[str, Any]) -> Tuple[Optional[float], bool]:
    """Return (score_to_plot, is_proxy_cost).

    is_proxy_cost=True means the score is a real macro_place avg_proxy/proxy_cost
    (lower=better, comparable across experiments and to the leaderboard).
    is_proxy_cost=False means it's some other fitness — plot it but don't roll
    it up into the cross-experiment "best" KPI.
    """
    for k in ("avg_proxy", "proxy_cost"):
        v = metrics.get(k)
        if isinstance(v, (int, float)):
            return float(v), True
    cs = metrics.get("combined_score")
    if isinstance(cs, (int, float)):
        # In macro_place runs, combined_score = -avg_proxy. Detect that case
        # (negative values) and flip; otherwise leave as a generic fitness.
        if cs < 0:
            return float(-cs), True
        return float(cs), False
    return None, False


def _proxy_value(metrics: Dict[str, Any]) -> Optional[float]:
    """Backwards-compatible: just the numeric score for plotting."""
    v, _ = _score_value(metrics)
    return v


def _summarize(repo: str, exp_name: str, run_dir: str) -> Dict[str, Any]:
    programs = _load_programs(run_dir)
    cost_rows = _load_cost_log(run_dir)

    n_total = len(programs)
    n_valid = 0
    n_invalid = 0
    n_failed = 0
    # Pool of strictly-valid programs used to pick "best".
    # An invalid program (some benchmarks errored) reports an avg_proxy that
    # only averages the successful ones — not comparable to a fully-valid run
    # and definitely not a real "best".
    valid_only: List[Tuple[int, float, Dict[str, Any]]] = []
    iterations_seen: List[int] = []
    is_proxy_cost_run = False  # any program reported a real avg_proxy/proxy_cost

    for p in programs:
        m = p.get("metrics", {})
        score, is_proxy = _score_value(m)
        if is_proxy:
            is_proxy_cost_run = True
        valid = m.get("valid", 1.0) >= 1.0
        has_valid_flag = "valid" in m
        it = p.get("iteration_found", 0)
        iterations_seen.append(it)
        if score is None or score >= INVALID_PLOT_VALUE:
            n_failed += 1
            continue
        if has_valid_flag and not valid:
            n_invalid += 1
            continue
        n_valid += 1
        valid_only.append((it, score, p))

    best = None
    best_proxy = None
    best_iter = None
    if valid_only:
        ix = min(range(len(valid_only)), key=lambda i: valid_only[i][1])
        best_iter, best_proxy, best = valid_only[ix]

    # Status: "running" if any program added in last 60s, else "done".
    last_mtime = _last_activity_mtime(run_dir)
    status = "running" if (last_mtime and time.time() - last_mtime < 60) else "done"
    if n_total == 0:
        status = "empty"

    # Cost log stats.
    total_wall = sum(r.get("wall_s", 0.0) or 0.0 for r in cost_rows)
    n_cost_rows = len(cost_rows)
    n_cost_errors = sum(1 for r in cost_rows if r.get("error"))

    started_ts = None
    if iterations_seen:
        # Earliest program timestamp = experiment start.
        ts_list = [p.get("timestamp", 0) for p in programs if p.get("timestamp")]
        if ts_list:
            started_ts = min(ts_list)
    last_activity_ts = last_mtime or None

    max_iter = max(iterations_seen) if iterations_seen else 0

    framework = "shinka" if _is_shinka_run(run_dir) else "openevolve"

    # API cost (USD): only Shinka tracks it per program. OpenEvolve doesn't
    # record token/cost data anywhere we can find — leave as None and the UI
    # will render "not tracked".
    total_cost_usd: Optional[float] = None
    if framework == "shinka":
        total_cost_usd = 0.0
        for p in programs:
            m = p.get("metrics", {})
            total_cost_usd += float(m.get("api_cost_usd") or 0.0)
            total_cost_usd += float(m.get("embed_cost_usd") or 0.0)

    return {
        "repo": repo,
        "name": exp_name,
        "framework": framework,
        "tab_id": f"{repo}/{exp_name}",
        "status": status,
        "n_total": n_total,
        "n_valid": n_valid,
        "n_invalid": n_invalid,
        "n_failed": n_failed,
        "best_proxy": best_proxy,
        "best_iter": best_iter,
        "best_id": (best.get("id")[:12] if best else None),
        "max_iter": max_iter,
        "total_wall_s": total_wall,
        "n_cost_rows": n_cost_rows,
        "n_cost_errors": n_cost_errors,
        "started_ts": started_ts,
        "last_activity_ts": last_activity_ts,
        "is_proxy_cost": is_proxy_cost_run,
        "total_cost_usd": total_cost_usd,
        "cost_tracked": total_cost_usd is not None,
    }


def aggregate() -> Dict[str, Any]:
    experiments = [
        _summarize(repo, name, run_dir)
        for repo, name, run_dir in discover_experiments()
    ]
    # Best across all — only among runs reporting real avg_proxy/proxy_cost.
    best = None
    for e in experiments:
        if e["best_proxy"] is None or not e.get("is_proxy_cost"):
            continue
        if best is None or e["best_proxy"] < best["best_proxy"]:
            best = e
    return {
        "experiments": experiments,
        "best_tab_id": best["tab_id"] if best else None,
        "best_experiment": best["name"] if best else None,
        "best_repo": best["repo"] if best else None,
        "best_proxy": best["best_proxy"] if best else None,
        "n_experiments": len(experiments),
        "n_running": sum(1 for e in experiments if e["status"] == "running"),
        "total_iters": sum(e["max_iter"] for e in experiments),
        "total_programs": sum(e["n_total"] for e in experiments),
        "total_valid": sum(e["n_valid"] for e in experiments),
        "total_failed": sum(e["n_failed"] for e in experiments),
        "total_wall_s": sum(e["total_wall_s"] for e in experiments),
        "roots": [{"repo": _repo_label(r), "path": r} for r in ROOTS],
        "generated_at": time.time(),
    }


# ─── Series for client-side plotting ──────────────────────────────────────


# Leaderboard reference values (mirrors plot.py LEADERBOARD).
LEADERBOARD = [
    {"label": "greedy_row baseline", "value": 2.2109, "color": "#888888"},
    {"label": "SA baseline",         "value": 2.1251, "color": "#bf6f00"},
    {"label": "will_seed (in repo)", "value": 1.5338, "color": "#7a3f9d"},
    {"label": "RePlAce baseline",    "value": 1.4578, "color": "#c43539"},
    {"label": "Cezar #1 (current)",  "value": 1.2224, "color": "#1f8a3a"},
]


def build_series(repo: str, name: str, run_dir: str) -> Dict[str, Any]:
    """Plot-ready data points for the client to render with Plotly."""
    programs = _load_programs(run_dir)

    valid_iters: List[int] = []
    valid_scores: List[float] = []
    valid_ids: List[str] = []
    invalid_iters: List[int] = []
    invalid_scores: List[float] = []
    invalid_ids: List[str] = []
    failed_iters: List[int] = []
    failed_ids: List[str] = []
    is_proxy_cost_run = False

    for p in programs:
        m = p.get("metrics", {})
        score, is_proxy = _score_value(m)
        if is_proxy:
            is_proxy_cost_run = True
        it = int(p.get("iteration_found", 0))
        pid = (p.get("id") or "")[:12]
        has_valid_flag = "valid" in m
        valid = m.get("valid", 1.0) >= 1.0
        if score is None or score >= INVALID_PLOT_VALUE:
            failed_iters.append(it)
            failed_ids.append(pid)
        elif has_valid_flag and not valid:
            invalid_iters.append(it)
            invalid_scores.append(score)
            invalid_ids.append(pid)
        else:
            valid_iters.append(it)
            valid_scores.append(score)
            valid_ids.append(pid)

    # Running-best curve over valid points only (sorted by iteration).
    rb_iters: List[int] = []
    rb_scores: List[float] = []
    if valid_iters:
        order = sorted(range(len(valid_iters)), key=lambda i: valid_iters[i])
        cur_best = float("inf")
        for i in order:
            it = valid_iters[i]
            sc = valid_scores[i]
            if sc < cur_best:
                cur_best = sc
            rb_iters.append(it)
            rb_scores.append(cur_best)

    return {
        "repo": repo,
        "name": name,
        "tab_id": f"{repo}/{name}",
        "is_proxy_cost": is_proxy_cost_run,
        "valid":   {"iters": valid_iters,   "scores": valid_scores,   "ids": valid_ids},
        "invalid": {"iters": invalid_iters, "scores": invalid_scores, "ids": invalid_ids},
        "failed":  {"iters": failed_iters,  "ids": failed_ids},
        "running_best": {"iters": rb_iters, "scores": rb_scores},
        # Only show leaderboard refs for runs whose score is comparable to it.
        "leaderboard": LEADERBOARD if is_proxy_cost_run else [],
    }


# ─── Plot generation ──────────────────────────────────────────────────────

# Lock to keep matplotlib (not threadsafe) on a single render at a time.
_plot_lock = threading.Lock()


def _import_plot_module(run_dir: str):
    """Each experiment may have its own plot.py (mononoke_v1 does).
    Use it if available so visuals match what the user already approved."""
    plot_path = os.path.join(run_dir, "plot.py")
    if not os.path.exists(plot_path):
        return None
    exp_name = os.path.basename(run_dir)
    spec = importlib.util.spec_from_file_location(f"_plot_{exp_name}", plot_path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    except Exception:
        return None
    return mod


def _generic_figure(exp_name: str, programs: List[Dict[str, Any]]):
    """Fallback plot for experiments without their own plot.py.
    Same dark-friendly look as the per-exp plot but generic."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(12, 6))

    valid_iters, valid_proxies = [], []
    failed_iters = []
    for p in programs:
        m = p.get("metrics", {})
        proxy = _proxy_value(m)
        it = p.get("iteration_found", 0)
        if proxy is None or proxy >= INVALID_PLOT_VALUE:
            failed_iters.append(it)
        else:
            valid_iters.append(it)
            valid_proxies.append(proxy)

    if not valid_iters and not failed_iters:
        ax.text(0.5, 0.5, "No programs evaluated yet",
                ha="center", va="center", transform=ax.transAxes,
                fontsize=12, color="gray")
        ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        return fig

    if valid_iters:
        ax.scatter(valid_iters, valid_proxies, marker="o", c="#1f5fbf",
                   s=46, alpha=0.75, label=f"valid ({len(valid_iters)})", zorder=3)
        order = np.argsort(valid_iters)
        iv = np.array(valid_iters)[order]
        pv = np.array(valid_proxies)[order]
        running_best = np.minimum.accumulate(pv)
        ax.plot(iv, running_best, color="#1f5fbf", linewidth=2.5,
                alpha=0.9, label="running best", zorder=4)
    if failed_iters:
        if valid_proxies:
            fail_y = max(valid_proxies) * 1.04
        else:
            fail_y = 1.0
        ax.scatter(failed_iters, [fail_y] * len(failed_iters),
                   marker="x", c="#c43539", s=44, alpha=0.7,
                   label=f"failed ({len(failed_iters)})", zorder=3)

    ax.set_xlabel("iteration")
    ax.set_ylabel("score (lower better)")
    ax.set_title(f"{exp_name} — evolution progress")
    ax.grid(alpha=0.25, zorder=0)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    return fig


# Cache of (exp_name → (mtime_of_freshness_signal, png_bytes)).
_png_cache: Dict[str, Tuple[float, bytes]] = {}


def _last_activity_mtime(run_dir: str) -> float:
    """Latest mtime that signals fresh data, regardless of run type.
    Used both for run status (running/done) and PNG cache invalidation.
    """
    if _is_shinka_run(run_dir):
        # Shinka writes WAL alongside the .sqlite — check both so the dashboard
        # picks up activity even when the page-cache hasn't checkpointed yet.
        latest = 0.0
        for fname in ("programs.sqlite", "programs.sqlite-wal"):
            p = os.path.join(run_dir, "results", fname)
            if os.path.exists(p):
                m = os.path.getmtime(p)
                if m > latest:
                    latest = m
        return latest
    pat = os.path.join(run_dir, "openevolve_output", "checkpoints",
                       "checkpoint_*", "programs", "*.json")
    latest = 0.0
    for p in glob(pat):
        m = os.path.getmtime(p)
        if m > latest:
            latest = m
    return latest


def _checkpoint_signal(run_dir: str) -> float:
    """Backwards-compat alias for the PNG cache."""
    return _last_activity_mtime(run_dir)


def render_png(repo: str, name: str, run_dir: str) -> bytes:
    """Generate (or return cached) PNG bytes for an experiment."""
    cache_key = f"{repo}/{name}"
    sig = _checkpoint_signal(run_dir)
    cached = _png_cache.get(cache_key)
    if cached and abs(cached[0] - sig) < 1e-6 and (time.time() - sig) > PNG_TTL_SECONDS:
        return cached[1]

    with _plot_lock:
        # Re-check after acquiring lock.
        cached = _png_cache.get(cache_key)
        if cached and abs(cached[0] - sig) < 1e-6 and (time.time() - sig) > PNG_TTL_SECONDS:
            return cached[1]

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_mod = _import_plot_module(run_dir)
        programs = _load_programs(run_dir)
        cost_rows = _load_cost_log(run_dir)

        if plot_mod and hasattr(plot_mod, "_make_figure"):
            try:
                fig = plot_mod._make_figure(programs, cost_rows)
            except Exception:
                fig = _generic_figure(name, programs)
        else:
            fig = _generic_figure(name, programs)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight",
                    facecolor="white")
        plt.close(fig)
        png = buf.getvalue()
        _png_cache[cache_key] = (sig, png)
        return png


# ─── HTTP server ──────────────────────────────────────────────────────────


def _read_template() -> str:
    """Read dashboard.html and inline uPlot JS+CSS so the browser gets one
    self-contained response. Avoids the slow-tunnel staircase of separate
    fetches we used to depend on for Plotly."""
    with open(os.path.join(DASHBOARD_DIR, "dashboard.html")) as f:
        html = f.read()
    for marker, fname, tag in [
        ("/* {{UPLOT_CSS}} */", "uplot.min.css", None),
        ("// {{UPLOT_JS}}",      "uplot.min.js",  None),
    ]:
        path = os.path.join(DASHBOARD_DIR, fname)
        if marker in html and os.path.exists(path):
            with open(path) as f:
                html = html.replace(marker, f.read(), 1)
    return html


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # quieter logs
        sys.stderr.write(f"[{self.log_date_time_string()}] {fmt % args}\n")

    def _send(self, code: int, body: bytes, content_type: str,
              cache: bool = False) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if not cache:
            self.send_header("Cache-Control", "no-store, max-age=0")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path

        try:
            if path in ("/", "/index.html"):
                html = _read_template()
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
                return

            if path == "/api/experiments":
                data = aggregate()
                self._send(200, json.dumps(data, indent=2).encode("utf-8"),
                           "application/json")
                return

            if path == "/api/leaderboard":
                data = get_leaderboard()
                self._send(200, json.dumps(data, indent=2).encode("utf-8"),
                           "application/json")
                return

            # /api/plot/<repo>/<name>.png  (new shape — supports both repos)
            # /api/plot/<name>.png          (legacy — first matching experiment)
            if path.startswith("/api/plot/") and path.endswith(".png"):
                tail = path[len("/api/plot/"):-len(".png")]
                segs = tail.split("/")
                if len(segs) == 2:
                    repo, name = segs
                    run_dir = _resolve_run_dir(repo, name)
                elif len(segs) == 1:
                    name = segs[0]
                    repo = None
                    run_dir = None
                    for r, n, d in discover_experiments():
                        if n == name:
                            repo, run_dir = r, d
                            break
                else:
                    self._send(404, b"bad path", "text/plain")
                    return
                if not run_dir:
                    self._send(404, b"unknown experiment", "text/plain")
                    return
                png = render_png(repo, name, run_dir)
                self._send(200, png, "image/png", cache=False)
                return

            # /api/series/<repo>/<name>  → JSON data points for client-side plot
            if path.startswith("/api/series/"):
                tail = path[len("/api/series/"):]
                segs = tail.split("/")
                if len(segs) != 2:
                    self._send(404, b"bad path", "text/plain")
                    return
                repo, name = segs
                run_dir = _resolve_run_dir(repo, name)
                if not run_dir:
                    self._send(404, b"unknown experiment", "text/plain")
                    return
                data = build_series(repo, name, run_dir)
                self._send(200, json.dumps(data).encode("utf-8"),
                           "application/json")
                return

            if path == "/healthz":
                self._send(200, b"ok", "text/plain")
                return

            self._send(404, b"not found", "text/plain")
        except (ConnectionResetError, BrokenPipeError):
            # Client disconnected mid-response — normal during refresh/navigation.
            return
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            sys.stderr.write(tb)
            try:
                self._send(500, f"error: {e}\n\n{tb}".encode("utf-8"), "text/plain")
            except (ConnectionResetError, BrokenPipeError):
                pass


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--root",
        action="append",
        default=None,
        help="search/ directory to scan (repeatable). "
             "Defaults to scanning this repo + its .shinka sibling if present.",
    )
    args = parser.parse_args(argv)

    global ROOT, ROOTS
    if args.root:
        ROOTS = [os.path.abspath(r) for r in args.root]
    else:
        ROOTS = _default_roots()
    bad = [r for r in ROOTS if not os.path.isdir(r)]
    if bad:
        print(f"error: --root not a directory: {bad}", file=sys.stderr)
        return 2
    if not ROOTS:
        print("error: no roots to scan", file=sys.stderr)
        return 2
    ROOT = ROOTS[0]  # legacy alias

    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Dashboard serving on http://{args.host}:{args.port}/")
    for r in ROOTS:
        print(f"  scanning [{_repo_label(r)}]  {r}")
    found = discover_experiments()
    print(f"Experiments found ({len(found)}):")
    for repo, name, _ in found:
        print(f"  - {repo}/{name}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
